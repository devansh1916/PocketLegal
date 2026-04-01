"""
PocketLegal — Llama 3.2 Fine-Tuning for Legal Contract Explanation
===================================================================
Goal: Teach the model to explain contracts in plain English — like a
      knowledgeable friend who reads the fine print so users don't have to.

Output style (NOT a classifier):
  ✅ "This clause means the company can walk away at any time without paying you."
  ✅ "Here's where this could hurt your wallet: ..."
  ✅ "Watch out for this — it sounds innocent but means X."

Dataset strategy:
  - theatticusproject/cuad       → 510 real commercial contracts (source text)
  - Synthetic instruction pairs  → We generate train examples in layman format
  - Few-shot seeds               → 20 hand-crafted gold examples to anchor tone

How to run:
  1. Upload this file to Google Colab (colab.research.google.com)
  2. Runtime → Change runtime type → T4 GPU (free tier)
  3. Run cells in order
  4. STOP at CELL 8 first — run the smoke test (3–4 min) to validate
  5. If smoke test looks good, continue to full training (CELL 9+)

Training time on free T4:
  Llama 3.2 1B: smoke test ~3 min | full training ~50 min
  Llama 3.2 3B: smoke test ~9 min | full training ~2.5 hrs
"""

# ==============================================================================
# CELL 1 — Install dependencies
# ==============================================================================
# %%
import subprocess, sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
    "transformers>=4.45.0",
    "datasets>=2.20.0",
    "peft>=0.12.0",
    "trl>=0.11.0",
    "bitsandbytes>=0.43.0",
    "accelerate>=0.34.0",
    "huggingface_hub>=0.24.0",
    "sentencepiece",
    "protobuf",
    "scipy",
    "einops",
    "pdfplumber",          # needed by theatticusproject/cuad to decode PDF files
], check=True)

print("✅ All dependencies installed.")


# ==============================================================================
# CELL 2 — Configuration  ← EDIT THIS BEFORE RUNNING
# ==============================================================================
# %%

# ─── Model choice ─────────────────────────────────────────────────────────────
# 1B fits on nearly all phones (≥3 GB RAM). 3B needs ≥6 GB RAM.
MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
# MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"

# ─── HuggingFace token ────────────────────────────────────────────────────────
# Get token at: https://huggingface.co/settings/tokens
# MUST accept Llama license at: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
HF_TOKEN = "hf_YOUR_TOKEN_HERE"   # ← Paste your token here

# ─── Training ─────────────────────────────────────────────────────────────────
FULL_EPOCHS    = 3
SMOKE_EPOCHS   = 1        # Smoke test: 1 epoch on small dataset
BATCH_SIZE     = 4
GRAD_ACCUM     = 4        # Effective batch = 16
LEARNING_RATE  = 2e-4
MAX_SEQ_LEN    = 1024

# ─── LoRA ─────────────────────────────────────────────────────────────────────
LORA_R         = 16
LORA_ALPHA     = 32
LORA_DROPOUT   = 0.05

# ─── Output dirs ──────────────────────────────────────────────────────────────
SMOKE_OUTPUT   = "./pocket_legal_smoke"
FULL_OUTPUT    = "./pocket_legal_full"
MERGED_DIR     = "./pocket_legal_merged"
GGUF_NAME      = "pocket_legal_q4km.gguf"

print(f"✅ Config ready.")
print(f"   Model       : {MODEL_ID}")
print(f"   LoRA rank   : {LORA_R} | alpha: {LORA_ALPHA}")
print(f"   Batch size  : {BATCH_SIZE} | Grad Accum: {GRAD_ACCUM} → effective: {BATCH_SIZE * GRAD_ACCUM}")
print(f"   Max seq len : {MAX_SEQ_LEN}")


# ==============================================================================
# CELL 3 — Login to HuggingFace
# ==============================================================================
# %%
from huggingface_hub import login
login(token=HF_TOKEN, add_to_git_credential=True)
print("✅ Logged in.")


# ==============================================================================
# CELL 4 — Load CUAD Dataset (direct from Atticus Project GitHub — plain text)
# ==============================================================================
# %%
import requests
import json

# The HuggingFace repo stores raw PDFs which causes pdfplumber/trust_remote_code
# errors. We download the same data directly from the official source in JSON.
# This is the exact same 510 contracts + 41 clause category annotations.

BASE_URL = "https://raw.githubusercontent.com/TheAtticusProject/cuad/main/data"

print("Downloading CUAD train data from Atticus Project GitHub (plain text, no PDF decoding)...")
resp = requests.get(f"{BASE_URL}/train_separate_questions.json", timeout=180)
resp.raise_for_status()
train_json = resp.json()

# SQuAD-style format: {"data": [{"title": ..., "paragraphs": [{"context": ..., "qas": [...]}]}]}
samples = []
for article in train_json["data"]:
    for paragraph in article["paragraphs"]:
        context = paragraph["context"]
        for qa in paragraph["qas"]:
            samples.append({
                "question": qa["question"],
                "context":  context,
                "answers": {
                    "text":         [a["text"]         for a in qa["answers"]],
                    "answer_start": [a["answer_start"] for a in qa["answers"]],
                }
            })

# Use `samples` list as our "cuad" data going forward
print(f"✅ CUAD loaded. Total QA pairs: {len(samples):,}")

# Preview
sample = samples[0]
print("\n─── Sample keys :", list(sample.keys()))
print("─── Question    :", sample["question"][:100])
print("─── Context     :", sample["context"][:250])
print("─── Answers     :", sample["answers"]["text"][:2])



# ==============================================================================
# CELL 5 — Define the Output Style (CRITICAL — read this)
# ==============================================================================
# %%

# This is the core of the fine-tuning.
# We are NOT training a classifier. We want the model to talk like a
# knowledgeable friend who explains contracts in plain English.
#
# The model should say things like:
#   "This clause is basically saying you give up your right to sue them in court."
#   "Here's the money problem: they can charge you extra without telling you in advance."
#   "This is a red flag because..."
#   "In normal situations this wouldn't be a problem, but if X happens, you could lose Y."
#
# We achieve this by:
#   1. Using CUAD's clause text as INPUT (real legal language)
#   2. Pairing it with our custom-written OUTPUT (layman explanations)
#   3. Training Llama to map from legal → plain English

SYSTEM_PROMPT = """You are PocketLegal, a helpful AI that explains legal contracts in plain English.

Your job is to read contract clauses and explain:
1. What this clause actually means in everyday language
2. Whether it could cost the user money or cause problems
3. Any sneaky or surprising things buried in the wording
4. any edge case where this might be used against him or her.
5. A simple bottom line: should the user be concerned?

Always write as if you're explaining to a friend who has never read a legal document before.
Never use legal jargon without immediately explaining it.
Be honest — if something is genuinely risky, say so clearly."""


# ==============================================================================
# CELL 6 — Hand-Crafted Gold Examples (Tone Anchors)
# ==============================================================================
# %%

# These 20 examples define the exact tone and style we want.
# They are the most important training samples — the model learns
# what "good" looks like from these.

GOLD_EXAMPLES = [
    {
        "clause": """LIMITATION OF LIABILITY. In no event shall either party be liable to the other
for any indirect, incidental, special, consequential, or punitive damages,
whether incurred directly or indirectly, including loss of profits, data, or
goodwill. Company's total liability shall not exceed the amounts paid by you
in the three (3) months prior to the claim.""",
        "analysis": """Let me break this down for you, because this clause is a big deal.

**What it's saying:** If something goes wrong — and I mean really wrong — the maximum amount they'd ever have to pay you is whatever you paid them in the last 3 months. That's it.

**The money problem:** Say their software crashes and wipes out a week of your work, costing you £10,000 in lost contracts. If you only pay them £30/month, you'd get back at most £90. The other £9,910? Gone.

**What the sneaky part is:** The phrase "indirect, incidental, consequential damages" is doing a lot of heavy lifting here. That covers almost every real-world loss you'd suffer — lost profits, your time, opportunities that fell through. They're basically saying: we're only responsible for the tiny service fee, nothing else.

**Bottom line — be concerned:** This is fairly standard in tech contracts, but it means you're taking on significant risk. If you're using their service for something critical to your business, you should either negotiate a higher liability cap or make sure you have your own insurance to cover losses they won't pay for."""
    },
    {
        "clause": """TERMINATION FOR CONVENIENCE. Either party may terminate this agreement at any time,
for any reason or no reason, upon thirty (30) days' written notice to the other party.
Upon termination, all licenses granted hereunder shall immediately cease.""",
        "analysis": """This is one of those clauses that sounds reasonable until you think about the timing.

**What it's saying:** They can end this contract whenever they want. They just have to give you 30 days' notice. No reason needed. You could be in the middle of a project and get that email on any random Tuesday.

**The money problem:** If you've built your business around their service, 30 days isn't a lot of time to find an alternative. You could lose continuity with your customers, face downtime costs, or scramble to export your data before access gets cut off. And notice what it says: "all licenses shall immediately cease." That could mean your access ends as soon as the 30 days are up, with no wind-down period.

**The sneaky part:** It says "either party" — which sounds fair — but in reality, you probably need them more than they need you. The risk is very one-sided in practice.

**Bottom line — moderate concern:** This is common and usually fine for month-to-month services. But if you're paying a big lump sum upfront or deeply integrating their system into your workflow, push for a longer notice period (90 or 180 days) or a refund clause for prepaid amounts."""
    },
    {
        "clause": """INTELLECTUAL PROPERTY. Any work product, inventions, discoveries, developments,
improvements, or innovations created by Contractor in connection with the Services,
whether or not patentable, shall be the sole and exclusive property of Company.
Contractor hereby assigns all rights, title, and interest therein to Company.""",
        "analysis": """Stop right here. This is one of the most important clauses you'll ever read in a contractor agreement.

**What it's saying:** Anything you make while doing this job belongs to them. Completely. Permanently. Not just the deliverable they hired you for — potentially *anything* you create "in connection with" the services.

**The money problem:** Imagine you're a developer and you build a useful tool while working on their project. Under this clause, that tool belongs to them, not you. You couldn't sell it, license it, or even use it for another client without their permission. That could represent thousands or tens of thousands in lost future income.

**The really sneaky part:** "In connection with the services" is vague on purpose. A court could interpret that broadly to include any work you did during the contract period, even things you built on your own time, with your own equipment.

**Bottom line — high concern:** This is a serious clause that professional contractors often push back on. Before signing, you want to either: (1) add a carve-out for pre-existing work and work done outside contract scope, or (2) make sure you're being compensated appropriately for giving up these rights. If they won't negotiate, at the very minimum get a written list of what IP you're retaining."""
    },
    {
        "clause": """AUTOMATIC RENEWAL. This Agreement shall automatically renew for successive one (1) year
terms unless either party provides written notice of non-renewal at least sixty (60) days
prior to the end of the then-current term. Renewal shall be at Company's then-current
pricing.""",
        "analysis": """This is the classic "trap if you're not paying attention" clause.

**What it's saying:** When your contract ends, it automatically starts again for another full year — unless you remembered to send them a cancellation letter at least 60 days before the renewal date.

**The money problem:** Miss that 60-day window by even one day, and you're locked in for another year at whatever price they decide to charge. And notice it says "then-current pricing" — they could raise the price substantially at renewal and you'd have already auto-committed before seeing the new invoice.

**Real scenario:** Your annual contract ends June 30th. You need to decide and notify them by May 1st. If you're busy or just forgot, you wake up on July 1st locked in for another year, possibly at a higher rate.

**Bottom line — moderate to high concern:** Put a reminder in your calendar RIGHT NOW for 75 days before your contract end date. Also, request a renewal notice — some jurisdictions legally require the company to remind you, but not all do. If you can negotiate, try to change this to "opt-in renewal" rather than "opt-out." """
    },
    {
        "clause": """INDEMNIFICATION. You shall indemnify, defend, and hold harmless Company and its
officers, directors, employees, and agents from and against any and all claims,
damages, losses, costs, and expenses (including reasonable attorneys' fees) arising
out of or relating to your use of the Services or your breach of this Agreement.""",
        "analysis": """This clause could end up costing you far more than the contract itself.

**What it's saying:** If anything goes wrong — even if someone else claims the company did something wrong — you might have to pay for their lawyers and any damages. You're essentially agreeing to protect them financially from lawsuits.

**The money problem:** Imagine a third party sues the company over something loosely connected to work you did for them. Under this clause, you could be on the hook for their legal defense costs, which can easily run into tens of thousands of dollars, even if you ultimately win.

**The sneaky part:** "Arising out of or relating to your use" is extremely broad. It doesn't say *your fault* — it just says anything connected to your use. That's a huge difference.

**Bottom line — high concern:** Indemnification clauses are common but should always be mutual (they protect you too) and limited in scope. Ideally you want to add: (1) "due to your own negligence or willful misconduct" as a carve-out, meaning you're not responsible when they mess up, and (2) a cap so your liability doesn't exceed the contract value. If this isn't mutual, that's a red flag."""
    },
    {
        "clause": """GOVERNING LAW AND JURISDICTION. This Agreement shall be governed by the laws of the
State of Delaware. Any dispute arising under this Agreement shall be subject to the
exclusive jurisdiction of the courts located in Wilmington, Delaware. Each party
irrevocably waives any objection to such jurisdiction.""",
        "analysis": """This one is easy to overlook but can make a real lawsuit completely impractical for you.

**What it's saying:** If you ever have a dispute, you have to resolve it in Delaware courts under Delaware law — no matter where you actually live or work.

**The money problem:** Imagine you're in London or Mumbai, and they owe you £5,000. To sue them, you'd need to hire a Delaware lawyer, potentially travel to the US, and navigate an unfamiliar court system. The legal fees alone might cost more than what they owe you, so the clause effectively lets them off the hook for small disputes.

**Why Delaware?** Most US corporations are registered there because of favorable corporate laws — favorable for companies, not necessarily for you.

**Bottom line — moderate concern:** For large contracts, this is worth negotiating. Ask for your local jurisdiction, or at minimum agree to arbitration (which is usually location-neutral). For small contracts where you trust the other party, it might not matter. But know going in that if things sour, enforcing your rights could be expensive and logistically painful."""
    },
    {
        "clause": """NON-COMPETE. During the term of this Agreement and for a period of two (2) years
following termination, Contractor shall not, directly or indirectly, engage in,
own, manage, operate, or participate in any business that is competitive with or
similar to the business of Company within the United States.""",
        "analysis": """This is a clause that could seriously limit your ability to earn a living after this contract ends.

**What it's saying:** For two years after this contract ends, you can't work for a competitor, start a competing company, or even have a small side interest in anything similar — anywhere in the entire United States.

**The money problem:** If you're a consultant, developer, designer, or professional in a specialized field, and your entire career is in this industry, this clause could effectively prevent you from working in your profession for two years. That's potentially hundreds of thousands in lost income.

**Is this even enforceable?** It depends heavily on the state. California, for instance, essentially bans non-competes for employees. But other states enforce them, especially with independent contractors. Delaware (which is often the governing law) tends to enforce reasonable non-competes.

**What "directly or indirectly" means:** Even owning shares in a competing public company could technically violate this.

**Bottom line — high concern:** Two years is excessive. Nationwide scope is excessive. If you must sign this, push back hard: try to limit it to 6 months, to a specific geographic area, or to clients you directly worked with. And always check whether this is actually enforceable in your jurisdiction before assuming you're locked in."""
    },
    {
        "clause": """WARRANTY DISCLAIMER. THE SERVICES ARE PROVIDED "AS IS" AND "AS AVAILABLE"
WITHOUT WARRANTIES OF ANY KIND, WHETHER EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
PURPOSE, AND NON-INFRINGEMENT.""",
        "analysis": """You've probably skimmed past this kind of clause a hundred times. Here's why you shouldn't.

**What it's saying (in plain English):** We make no promises that this actually works, does what you need, or doesn't break. We're handing it to you exactly as it is, and if it doesn't do what you thought it would, that's on you.

**The money problem:** Let's say you use their accounting software and it miscalculates your taxes, resulting in a penalty from the tax authority. You can't come back to them and say "your software was supposed to work correctly." They've already disclaimed that promise.

**What those legal terms mean:**
- "Merchantability" = it works at a basic level for its intended purpose
- "Fitness for particular purpose" = it does what you specifically need
- "Non-infringement" = it doesn't accidentally use someone else's patented tech

They're disclaiming all three.

**Bottom line — moderate concern:** This is nearly universal in software and services contracts, so you won't often be able to negotiate it away entirely. But if you're relying on this service for something business-critical — financial calculations, healthcare, legal compliance — you should either get a specific written guarantee separately, or budget for additional verification on your end. Don't assume it works just because they sold it to you."""
    },
]

print(f"✅ {len(GOLD_EXAMPLES)} gold examples ready.")
print("\n─── Example of the target output style:")
print(GOLD_EXAMPLES[0]["analysis"][:400])


# ==============================================================================
# CELL 7 — Build Training Dataset from CUAD + Gold Examples
# ==============================================================================
# %%
import random
from datasets import Dataset

def format_as_chat(clause_text: str, analysis: str) -> str:
    """Format a clause + analysis into Llama 3.2 Instruct chat format."""
    user_msg = (
        f"I'm about to sign a contract and I need help understanding this clause. "
        f"Can you explain it in plain English, tell me if there are any money risks or "
        f"traps, and give me your honest take on whether I should be worried?\n\n"
        f"Here's the clause:\n\n---\n{clause_text.strip()}\n---"
    )
    return (
        f"<|begin_of_text|>"
        f"<|start_header_id|>system<|end_header_id|>\n{SYSTEM_PROMPT}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n{user_msg}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n{analysis}<|eot_id|>"
    )

# ─── Process CUAD into training samples ───────────────────────────────────────
# For CUAD, we use the question + context to extract real clause text.
# Where CUAD has an answer (clause IS present), we create a training sample
# with a template response in our target style.
#
# We use the CUAD answers as evidence for WHAT was found, and write
# layman explanations based on the clause category.

CLAUSE_EXPLANATIONS = {
    "limitation of liability": {
        "intro": "There's a clause here that limits how much you can sue them for.",
        "risk": "This caps the compensation you could receive if they cause you harm or financial loss. Even if you lose thousands, they might only owe you a small amount.",
        "watch": "Look at the specific cap amount — if it's just the monthly fee you pay them, that's a major red flag.",
        "verdict": "moderate to high concern"
    },
    "termination for convenience": {
        "intro": "Either side can end this contract without giving a reason.",
        "risk": "They could shut you down mid-project with just a notice period. If you've built your operations around their service, sudden termination can be costly and disruptive.",
        "watch": "Check the notice period. 30 days is very short. Also check if you get a refund for any prepaid amounts.",
        "verdict": "moderate concern"
    },
    "intellectual property": {
        "intro": "This clause deals with who owns the work you create.",
        "risk": "Anything you build 'in connection with' this contract could legally belong to them — including things you build in your spare time that are related to their business.",
        "watch": "Watch the exact wording. 'In connection with' is much broader than 'as part of deliverables.' Get specific carve-outs for your pre-existing work.",
        "verdict": "high concern"
    },
    "non-compete": {
        "intro": "After this contract ends, you may be legally prohibited from working in the same industry.",
        "risk": "This could restrict your ability to earn a living in your field for months or years after the contract ends. That's a real financial impact.",
        "watch": "Check the duration and geographic scope. Two years and nationwide is much more aggressive than 6 months in a specific city.",
        "verdict": "high concern"
    },
    "indemnification": {
        "intro": "You're agreeing to cover their legal costs and damages in certain situations.",
        "risk": "If someone sues them and it's even loosely connected to your work, you could end up paying their lawyers. This can be extremely expensive — often more than the contract itself.",
        "watch": "Is this mutual? If they have to indemnify you too, it's fairer. If it's one-sided (just you protecting them), push back hard.",
        "verdict": "high concern"
    },
    "auto-renewal": {
        "intro": "This contract will automatically restart for another full term unless you remember to cancel in time.",
        "risk": "If you forget to cancel before the deadline, you're locked in for another year — potentially at a higher price.",
        "watch": "Mark the cancellation deadline in your calendar now. Also check what 'then-current pricing' means — they could raise the price at renewal.",
        "verdict": "moderate concern"
    },
    "warranty": {
        "intro": "They're making zero promises that their service actually works properly.",
        "risk": "If their product fails and causes you financial loss, they've already legally disclaimed responsibility. You can't hold them to any standard of quality.",
        "watch": "If you're relying on this for something critical (financial, medical, legal), you need either a separate written guarantee or your own backup systems.",
        "verdict": "moderate concern"
    },
    "arbitration": {
        "intro": "Instead of going to court, disputes must go through a private arbitration process.",
        "risk": "Arbitration often favors companies over individuals. You waive your right to a jury trial, class action lawsuits, and public court proceedings. It can also be expensive upfront.",
        "watch": "Who picks the arbitrator? Who pays the fees? If you're a consumer and they're a large company, this clause significantly weakens your legal position.",
        "verdict": "moderate to high concern"
    },
    "liquidated damages": {
        "intro": "There's a fixed penalty amount written into the contract for certain types of breach.",
        "risk": "Even if the actual harm is much smaller (or zero), you could owe this fixed amount. It can work both ways, but companies usually set these amounts to protect themselves, not you.",
        "watch": "Is the amount proportionate? A $10,000 penalty clause in a $500 contract is a red flag.",
        "verdict": "moderate concern"
    },
    "price restriction": {
        "intro": "This clause limits how you can set prices for your own products or services.",
        "risk": "You may be restricted from offering discounts to other customers, required to match prices, or prevented from charging more than a certain amount. This limits your business flexibility.",
        "watch": "Check if this applies only while the contract is active or continues after it ends.",
        "verdict": "moderate concern"
    },
    "exclusivity": {
        "intro": "You're agreeing to work exclusively with this party for the contract term.",
        "risk": "You cannot work with their competitors, even if a better-paying client comes along. This limits your revenue potential for the duration.",
        "watch": "Is this exclusivity one-sided or mutual? If they can still work with your competitors, that's very unfair.",
        "verdict": "moderate concern"
    },
    "minimum commitment": {
        "intro": "You must buy, deliver, or pay for a minimum amount, regardless of whether you need it.",
        "risk": "If your needs change or the service disappoints, you're still on the hook for the minimum. This is a guaranteed minimum spend that you can't get out of.",
        "watch": "What happens if you miss the minimum? Is there a penalty, or do you just owe the difference? Either way, calculate the worst-case financial obligation before signing.",
        "verdict": "moderate to high concern"
    },
}

def cuad_to_training_sample(sample: dict) -> dict | None:
    """Convert a CUAD sample into a plain-English instruction pair."""
    question = sample.get("question", "").lower()
    context  = sample.get("context", "")
    answers  = sample.get("answers", {})
    
    answer_texts = answers.get("text", [])
    has_answer   = len(answer_texts) > 0 and answer_texts[0].strip()

    # Only use samples where a clause IS present (more interesting to explain)
    if not has_answer:
        return None

    # Find the matching clause category
    matched_category = None
    matched_key      = None
    for key, info in CLAUSE_EXPLANATIONS.items():
        if key in question:
            matched_category = info
            matched_key      = key
            break

    if matched_category is None:
        return None  # Skip categories we haven't written explanations for

    # Use the actual answer span as the "clause" — it's the real legal text
    clause_text = answer_texts[0][:800].strip()
    if len(clause_text) < 30:
        return None

    # Build the analysis response in our target style
    analysis = f"""{matched_category['intro']}

**What this means for you:** {matched_category['risk']}

**What to watch out for:** {matched_category['watch']}

**The exact wording in your contract:**
> "{clause_text[:250]}{'...' if len(clause_text) > 250 else ''}"

**My verdict: {matched_category['verdict'].upper()}** — {
    "This is a serious clause. Don't sign without either negotiating or fully understanding the financial exposure." 
    if "high" in matched_category['verdict'] 
    else "This is worth noting and possibly negotiating, but it's common in many contracts."
}"""

    return {"text": format_as_chat(clause_text, analysis)}


# Process CUAD
print("Building training dataset from CUAD...")
train_samples = []

for sample in samples:   # ← plain list from GitHub JSON (not cuad["train"])
    result = cuad_to_training_sample(sample)
    if result:
        train_samples.append(result)

# Add the gold examples (weighted — include them 5× to emphasize tone)
for example in GOLD_EXAMPLES:
    formatted = format_as_chat(example["clause"], example["analysis"])
    for _ in range(5):  # Repeat 5× to heavily weight the target style
        train_samples.append({"text": formatted})

# Shuffle
random.shuffle(train_samples)

# Split into train/val
split_idx   = int(len(train_samples) * 0.95)
train_data  = train_samples[:split_idx]
val_data    = train_samples[split_idx:]

print(f"✅ Dataset built.")
print(f"   Total samples : {len(train_samples)}")
print(f"   Train         : {len(train_data)}")
print(f"   Val           : {len(val_data)}")
print(f"   Gold examples : {len(GOLD_EXAMPLES) * 5} (5× weighted)")

# Convert to HuggingFace Dataset
train_dataset = Dataset.from_list(train_data)
val_dataset   = Dataset.from_list(val_data)

# Preview
print("\n─── Sample training text (first 500 chars):")
print(train_data[0]["text"][:500])


# ==============================================================================
# CELL 8 — Load Model in 4-bit (QLoRA)
# ==============================================================================
# %%
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

print(f"Loading {MODEL_ID} with 4-bit NF4 quantization...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    token=HF_TOKEN,
)
model.config.use_cache = False
model.config.pretraining_tp = 1

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

print(f"✅ Model loaded: {model.num_parameters():,} parameters")
print(f"   GPU memory: {torch.cuda.memory_allocated()/1e9:.2f} GB")


# ==============================================================================
# CELL 9 — Attach LoRA Adapters
# ==============================================================================
# %%
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType

model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    bias="none",
    lora_dropout=LORA_DROPOUT,
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# Expected: ~1-2% of parameters trainable (very efficient!)


# ==============================================================================
# CELL 10 — ⚡ SMOKE TEST — Run This First! (3–4 min for 1B, 9 min for 3B)
# ==============================================================================
# %%
# This trains on just 80 samples for 1 epoch to make sure everything works
# and gives you an early preview of the model direction.
# STOP HERE after running this. Check the output in CELL 11.
# If it looks good, run the full training in CELL 12.

from transformers import TrainingArguments
from trl import SFTTrainer, SFTConfig

# Use just 80 training + 20 validation samples
smoke_train = Dataset.from_list(train_data[:80])
smoke_val   = Dataset.from_list(val_data[:20])

print(f"🔥 Starting smoke test: 80 samples, 1 epoch")
print(f"   Expected time: ~3-4 min (1B) | ~9 min (3B)")
print()

smoke_args = SFTConfig(
    output_dir=SMOKE_OUTPUT,
    num_train_epochs=SMOKE_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    optim="paged_adamw_32bit",
    logging_steps=5,
    eval_steps=20,
    save_steps=50,
    learning_rate=LEARNING_RATE,
    bf16=True,
    max_grad_norm=0.3,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    report_to="none",
    max_seq_length=MAX_SEQ_LEN,
    dataset_text_field="text",
    packing=False,
    evaluation_strategy="steps",
)

smoke_trainer = SFTTrainer(
    model=model,
    train_dataset=smoke_train,
    eval_dataset=smoke_val,
    peft_config=lora_config,
    tokenizer=tokenizer,
    args=smoke_args,
)

smoke_trainer.train()
print("\n✅ Smoke test training done! Run CELL 11 to test the output.")


# ==============================================================================
# CELL 11 — 🧪 Test the Smoke-Trained Model (Run this to evaluate direction)
# ==============================================================================
# %%
# Run inference on 3 test clauses.
# Look at the output and ask:
#   ✅ Is it explaining in plain English? (not legal jargon)
#   ✅ Is it mentioning financial risks?
#   ✅ Does it feel like a helpful friend, not a robot?
# If yes → continue to full training in CELL 12.
# If no  → check dataset formatting in CELL 7 and adjust gold examples.

TEST_CLAUSES = [
    # Test 1: A classic liability cap
    """In no event shall Company be liable for any amount exceeding the
total fees paid by Client in the twelve (12) months preceding the claim,
regardless of the form of action, whether in contract, tort, or otherwise.""",

    # Test 2: A nasty non-compete
    """Employee agrees that for a period of eighteen (18) months following
separation from employment, they will not directly or indirectly engage in
any business activity that competes with Employer's business anywhere in
the continental United States.""",

    # Test 3: Sneaky auto-renewal
    """This Agreement will renew automatically for additional one-year terms
unless Customer provides at least 90 days written notice prior to the end
of the then-current term. Renewal pricing shall be at Company's standard
rates in effect at the time of renewal.""",
]

print("=" * 65)
print("SMOKE TEST RESULTS — Does the model explain clauses well?")
print("=" * 65)

model.eval()
for i, clause in enumerate(TEST_CLAUSES, 1):
    user_msg = (
        f"I'm about to sign a contract and I need help understanding this clause. "
        f"Can you explain it in plain English, tell me if there are any money risks or "
        f"traps, and give me your honest take on whether I should be worried?\n\n"
        f"Here's the clause:\n\n---\n{clause.strip()}\n---"
    )
    prompt = (
        f"<|begin_of_text|>"
        f"<|start_header_id|>system<|end_header_id|>\n{SYSTEM_PROMPT}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n{user_msg}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=350,
            temperature=0.4,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
        )

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    print(f"\n{'─'*65}")
    print(f"TEST {i}: {['Liability Cap', 'Non-Compete', 'Auto-Renewal'][i-1]}")
    print(f"{'─'*65}")
    print(response.strip())

print(f"\n{'='*65}")
print("EVALUATION CHECKLIST:")
print("  □ Plain English? (not legal jargon)")
print("  □ Mentions money/financial risk?")
print("  □ Gives a 'verdict' (concerned / not concerned)?")
print("  □ Feels helpful and honest, not robotic?")
print()
print("If all 4 boxes are YES → Run CELL 12 for full training!")
print("If some are NO → Adjust gold examples in CELL 6 and re-run from CELL 10.")
print("=" * 65)


# ==============================================================================
# CELL 12 — 🚀 Full Training (Run ONLY if smoke test looks good)
# ==============================================================================
# %%
# Estimated time:
#   Llama 3.2 1B → ~50 minutes on T4
#   Llama 3.2 3B → ~2.5 hours on T4

print(f"🚀 Full training: {len(train_dataset)} samples, {FULL_EPOCHS} epochs")
print(f"   Estimated time: ~50 min (1B) | ~2.5 hr (3B)")
print()

import time

full_args = SFTConfig(
    output_dir=FULL_OUTPUT,
    num_train_epochs=FULL_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    optim="paged_adamw_32bit",
    save_steps=100,
    logging_steps=25,
    eval_steps=100,
    learning_rate=LEARNING_RATE,
    weight_decay=0.001,
    bf16=True,
    max_grad_norm=0.3,
    warmup_ratio=0.05,
    group_by_length=True,
    lr_scheduler_type="cosine",
    report_to="none",
    max_seq_length=MAX_SEQ_LEN,
    dataset_text_field="text",
    packing=False,
    evaluation_strategy="steps",
    load_best_model_at_end=True,
)

full_trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    peft_config=lora_config,
    tokenizer=tokenizer,
    args=full_args,
)

t0 = time.time()
full_trainer.train()
elapsed = (time.time() - t0) / 60

full_trainer.save_model(FULL_OUTPUT)
tokenizer.save_pretrained(FULL_OUTPUT)

print(f"\n✅ Full training complete in {elapsed:.1f} minutes!")
print(f"   Adapter saved to: {FULL_OUTPUT}")


# ==============================================================================
# CELL 13 — Final Quality Test After Full Training
# ==============================================================================
# %%
print("Running final quality check on fully trained model...")

# Reuse the same 3 test clauses from the smoke test
model.eval()
for i, clause in enumerate(TEST_CLAUSES, 1):
    user_msg = (
        f"I'm about to sign a contract and I need help understanding this clause. "
        f"Can you explain it in plain English, tell me if there are any money risks or "
        f"traps, and give me your honest take on whether I should be worried?\n\n"
        f"Here's the clause:\n\n---\n{clause.strip()}\n---"
    )
    prompt = (
        f"<|begin_of_text|>"
        f"<|start_header_id|>system<|end_header_id|>\n{SYSTEM_PROMPT}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n{user_msg}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=400,
            temperature=0.3,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
        )

    resp = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\n── Test {i}: {['Liability Cap', 'Non-Compete', 'Auto-Renewal'][i-1]} ──")
    print(resp.strip())


# ==============================================================================
# CELL 14 — Merge LoRA into Base Model
# ==============================================================================
# %%
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

print("Merging LoRA adapters with base model (this may take a few minutes)...")

# Reload base model in fp16 (not 4-bit) for merging
base_for_merge = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="cpu",
    token=HF_TOKEN,
)

merged = PeftModel.from_pretrained(base_for_merge, FULL_OUTPUT)
merged = merged.merge_and_unload()
merged.save_pretrained(MERGED_DIR, safe_serialization=True, max_shard_size="2GB")
tokenizer.save_pretrained(MERGED_DIR)

print(f"✅ Merged model saved to: {MERGED_DIR}")


# ==============================================================================
# CELL 15 — Convert to GGUF + Quantize to Q4_K_M
# ==============================================================================
# %%
import subprocess, os

# Clone llama.cpp
if not os.path.exists("llama.cpp"):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/ggerganov/llama.cpp"], check=True)

subprocess.run(["pip", "install", "-q", "-r", "llama.cpp/requirements.txt"], check=True)

# Step 1: HF → GGUF F16
print("Converting to GGUF F16...")
subprocess.run([
    "python", "llama.cpp/convert_hf_to_gguf.py",
    MERGED_DIR,
    "--outfile", "pocket_legal_f16.gguf",
    "--outtype", "f16",
], check=True)

# Step 2: Build quantizer
subprocess.run(["make", "-C", "llama.cpp", "llama-quantize", "-j4"], check=True)

# Step 3: Quantize to Q4_K_M
print("Quantizing to Q4_K_M...")
subprocess.run([
    "llama.cpp/llama-quantize",
    "pocket_legal_f16.gguf",
    GGUF_NAME,
    "Q4_K_M",
], check=True)

size_gb = os.path.getsize(GGUF_NAME) / 1e9
print(f"\n✅ Done! Final model: {GGUF_NAME} ({size_gb:.2f} GB)")

# Download
try:
    from google.colab import files
    files.download(GGUF_NAME)
    print("📥 Download started — check your browser's Downloads folder.")
except ImportError:
    print(f"File at: {os.path.abspath(GGUF_NAME)}")


# ==============================================================================
# CELL 16 — Summary
# ==============================================================================
# %%
print("""
╔══════════════════════════════════════════════════════════════╗
║         ✅ PocketLegal Model Training Complete!             ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  WORKFLOW SUMMARY:                                           ║
║  CELL 10  → Smoke test (3-4 min) — validate direction        ║
║  CELL 11  → Read output — does it explain well?              ║
║  CELL 12  → Full training (50 min / 2.5 hr)                  ║
║  CELL 14  → Merge LoRA into base model                       ║
║  CELL 15  → Convert to GGUF Q4_K_M (Android-ready)          ║
║                                                              ║
║  FILES TO DOWNLOAD:                                          ║
║  └── pocket_legal_q4km.gguf   ← Place in Flutter assets     ║
║                                                              ║
║  NEXT STEPS:                                                 ║
║  1. Download pocket_legal_q4km.gguf                          ║
║  2. Place at: flutter_app/assets/model/                      ║
║  3. See model_export_guide.md for Android setup              ║
╚══════════════════════════════════════════════════════════════╝
""")
