"""
PocketLegal — FastAPI Backend
==============================
Optional companion server. Useful for:
- Desktop/web access
- Older Android phones that can't run the GGUF locally
- Rapid testing without building the APK

Run with: uvicorn main:app --reload --host 0.0.0.0 --port 8000
Flutter app connects to: http://<YOUR_PC_IP>:8000
"""

import os
import io
import json
import time
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import PyPDF2

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s │ %(levelname)s │ %(message)s")
logger = logging.getLogger(__name__)

# ─── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="PocketLegal API",
    description="Legal document risk analysis powered by Llama 3.2",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Configuration ────────────────────────────────────────────────────────────
MODEL_PATH = Path(os.getenv("MODEL_PATH", "./model/pocket_legal_q4km.gguf"))
CHUNK_SIZE = 600          # Characters per analysis chunk
CHUNK_OVERLAP = 50        # Overlap between chunks
MAX_TOKENS = 400          # Max tokens in model response
TEMPERATURE = 0.3         # Low temperature for consistent legal analysis

# ─── Risk Categories ──────────────────────────────────────────────────────────
RISK_CATEGORIES = [
    {
        "id": "limitation_of_liability",
        "name": "Limitation of Liability",
        "description": "This contract caps how much compensation you can receive if harmed.",
        "severity": "HIGH",
        "question": "Does this clause limit the amount of liability or damages that can be recovered?"
    },
    {
        "id": "indemnification",
        "name": "Indemnification",
        "description": "You may be required to pay the other party's legal costs or losses.",
        "severity": "HIGH",
        "question": "Does this clause require one party to indemnify or compensate the other for losses?"
    },
    {
        "id": "non_compete",
        "name": "Non-Compete",
        "description": "Restricts you from competing or working in your field after the contract ends.",
        "severity": "HIGH",
        "question": "Does this clause restrict one party from competing with the other party?"
    },
    {
        "id": "termination_convenience",
        "name": "Termination for Convenience",
        "description": "The other party can end this contract at any time without cause.",
        "severity": "HIGH",
        "question": "Does this clause allow termination of the contract without cause or reason?"
    },
    {
        "id": "ip_assignment",
        "name": "IP Ownership Assignment",
        "description": "Your intellectual property may be transferred to the other party.",
        "severity": "HIGH",
        "question": "Does this clause assign ownership of intellectual property to the counterparty?"
    },
    {
        "id": "auto_renewal",
        "name": "Auto-Renewal",
        "description": "The contract renews automatically — you could be locked in without noticing.",
        "severity": "MEDIUM",
        "question": "Does this clause cause the contract to automatically renew?"
    },
    {
        "id": "warranty_disclaimer",
        "name": "Warranty Disclaimer",
        "description": "No guarantees are made about product or service quality.",
        "severity": "MEDIUM",
        "question": "Does this clause disclaim warranties or guarantees about the product or service?"
    },
    {
        "id": "arbitration",
        "name": "Mandatory Arbitration",
        "description": "Disputes must go to arbitration — your right to sue in court is waived.",
        "severity": "MEDIUM",
        "question": "Does this clause require disputes to be resolved through arbitration?"
    },
    {
        "id": "liquidated_damages",
        "name": "Liquidated Damages",
        "description": "Fixed penalties apply for breach, which could be disproportionate.",
        "severity": "MEDIUM",
        "question": "Does this clause specify predetermined damage amounts for breach of contract?"
    },
    {
        "id": "non_solicitation",
        "name": "Non-Solicitation",
        "description": "You're restricted from hiring certain people or working with certain clients.",
        "severity": "MEDIUM",
        "question": "Does this clause restrict soliciting employees or clients from the other party?"
    },
    {
        "id": "exclusivity",
        "name": "Exclusivity",
        "description": "You're locked into working exclusively with this party.",
        "severity": "MEDIUM",
        "question": "Does this clause create an exclusive relationship restricting work with others?"
    },
    {
        "id": "uncapped_liability",
        "name": "Uncapped Liability",
        "description": "You could owe unlimited damages with no upper limit.",
        "severity": "HIGH",
        "question": "Does this clause impose unlimited or uncapped liability on one party?"
    },
]

SYSTEM_PROMPT = """You are PocketLegal, an expert legal document analyzer.
Analyze contract clauses and identify risks to the user.
Be concise and always respond in this exact format:

STATUS: [DETECTED or NOT FOUND]
RISK: [HIGH, MEDIUM, or LOW]
EXPLANATION: [2-3 sentences explaining the risk in plain English for a non-lawyer]
ADVICE: [One actionable sentence on what the user should do]"""

# ─── Model State ──────────────────────────────────────────────────────────────
_model = None
_model_loaded = False

def load_model_if_available():
    """Try to load the GGUF model. Gracefully skip if not found."""
    global _model, _model_loaded
    
    if not MODEL_PATH.exists():
        logger.warning(f"Model not found at {MODEL_PATH}. Running in mock mode.")
        logger.warning("Place pocket_legal_q4km.gguf at ./model/ to enable AI analysis.")
        return False
    
    try:
        from llama_cpp import Llama
        logger.info(f"Loading model: {MODEL_PATH} ...")
        _model = Llama(
            model_path=str(MODEL_PATH),
            n_ctx=2048,        # Context window
            n_threads=4,       # CPU threads (adjust for server)
            n_gpu_layers=0,    # 0 = CPU only; set higher if server has GPU
            verbose=False,
        )
        _model_loaded = True
        logger.info("✅ Model loaded successfully!")
        return True
    except ImportError:
        logger.warning("llama-cpp-python not installed. Run: pip install llama-cpp-python")
        return False
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return False

@app.on_event("startup")
async def startup_event():
    load_model_if_available()

# ─── Pydantic Models ──────────────────────────────────────────────────────────
class AnalyzeTextRequest(BaseModel):
    text: str
    filename: Optional[str] = "document.pdf"

class RiskResult(BaseModel):
    id: str
    name: str
    description: str
    severity: str
    detected: bool
    confidence: float
    explanation: Optional[str] = None
    advice: Optional[str] = None
    evidence_snippet: Optional[str] = None

class AnalysisResponse(BaseModel):
    filename: str
    total_text_length: int
    analysis_time_seconds: float
    risks_detected: int
    risk_results: list[RiskResult]
    model_used: str

# ─── Helpers ──────────────────────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def analyze_clause(text: str, category: dict) -> dict:
    """Run model inference for a single risk category."""
    if not _model_loaded or _model is None:
        # Mock response for testing without model
        import random
        detected = random.random() > 0.6
        return {
            "detected": detected,
            "confidence": round(random.uniform(0.5, 0.95) if detected else random.uniform(0.1, 0.4), 2),
            "explanation": f"[Mock] {'Clause detected' if detected else 'Clause not found'} — run with real model for accurate analysis.",
            "advice": "Load the GGUF model for production analysis.",
            "evidence_snippet": text[:150] if detected else None,
        }
    
    # Format prompt using Llama 3.2 Instruct chat template
    truncated = text[:700]
    prompt = (
        f"<|begin_of_text|>"
        f"<|start_header_id|>system<|end_header_id|>\n{SYSTEM_PROMPT}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n"
        f"Question: {category['question']}\n\n"
        f"Contract text:\n---\n{truncated}\n---"
        f"<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n"
    )
    
    response = _model(
        prompt,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        top_p=0.9,
        repeat_penalty=1.1,
        stop=["<|eot_id|>", "<|end_of_text|>"],
    )
    
    output = response["choices"][0]["text"].strip()
    
    # Parse structured response
    detected = "STATUS: DETECTED" in output.upper()
    
    # Extract confidence from RISK level
    risk_line = [l for l in output.split("\n") if l.startswith("RISK:")]
    risk_level = risk_line[0].replace("RISK:", "").strip() if risk_line else "MEDIUM"
    confidence_map = {"HIGH": 0.90, "MEDIUM": 0.70, "LOW": 0.45}
    confidence = confidence_map.get(risk_level, 0.60) if detected else 0.20
    
    # Extract explanation
    explanation_lines = [l for l in output.split("\n") if l.startswith("EXPLANATION:")]
    explanation = explanation_lines[0].replace("EXPLANATION:", "").strip() if explanation_lines else output[:200]
    
    # Extract advice
    advice_lines = [l for l in output.split("\n") if l.startswith("ADVICE:")]
    advice = advice_lines[0].replace("ADVICE:", "").strip() if advice_lines else None
    
    return {
        "detected": detected,
        "confidence": round(confidence, 2),
        "explanation": explanation,
        "advice": advice,
        "evidence_snippet": truncated[:200] if detected else None,
    }

def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract text from PDF bytes."""
    reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text.strip())
    return "\n\n".join(pages)

# ─── Routes ───────────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return {
        "name": "PocketLegal API",
        "version": "1.0.0",
        "model_loaded": _model_loaded,
        "model_path": str(MODEL_PATH),
        "endpoints": ["/analyze/text", "/analyze/pdf", "/health"]
    }

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": _model_loaded}

@app.post("/analyze/text", response_model=AnalysisResponse)
async def analyze_text(request: AnalyzeTextRequest):
    """Analyze raw text for legal risks."""
    if not request.text or len(request.text) < 50:
        raise HTTPException(status_code=400, detail="Text too short. Provide at least 50 characters.")
    
    start_time = time.time()
    logger.info(f"Analyzing text: {len(request.text)} chars, {len(RISK_CATEGORIES)} categories")
    
    # Chunk the document
    chunks = chunk_text(request.text)
    
    # For each risk category, find the most relevant chunk and analyze it
    risk_results = []
    for category in RISK_CATEGORIES:
        # Simple keyword-based chunk selection (finds most relevant chunk)
        keywords = category["name"].lower().split()
        best_chunk = max(chunks, key=lambda c: sum(c.lower().count(kw) for kw in keywords))
        
        result = analyze_clause(best_chunk, category)
        
        risk_results.append(RiskResult(
            id=category["id"],
            name=category["name"],
            description=category["description"],
            severity=category["severity"],
            detected=result["detected"],
            confidence=result["confidence"],
            explanation=result.get("explanation"),
            advice=result.get("advice"),
            evidence_snippet=result.get("evidence_snippet"),
        ))
    
    detected_count = sum(1 for r in risk_results if r.detected)
    elapsed = round(time.time() - start_time, 2)
    
    # Sort: detected first, then by severity
    severity_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    risk_results.sort(key=lambda r: (not r.detected, severity_order.get(r.severity, 3)))
    
    logger.info(f"Analysis complete: {detected_count} risks detected in {elapsed}s")
    
    return AnalysisResponse(
        filename=request.filename or "document",
        total_text_length=len(request.text),
        analysis_time_seconds=elapsed,
        risks_detected=detected_count,
        risk_results=risk_results,
        model_used="pocket_legal_q4km.gguf" if _model_loaded else "mock_mode",
    )

@app.post("/analyze/pdf", response_model=AnalysisResponse)
async def analyze_pdf(file: UploadFile = File(...)):
    """Upload and analyze a PDF contract."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    pdf_bytes = await file.read()
    
    if len(pdf_bytes) > 20 * 1024 * 1024:  # 20 MB limit
        raise HTTPException(status_code=400, detail="PDF too large. Maximum size is 20 MB.")
    
    logger.info(f"Extracting text from PDF: {file.filename} ({len(pdf_bytes)/1024:.1f} KB)")
    
    text = extract_pdf_text(pdf_bytes)
    if not text or len(text) < 50:
        raise HTTPException(status_code=422, detail="Could not extract text from PDF. Is it a scanned image?")
    
    logger.info(f"Extracted {len(text)} chars from {file.filename}")
    
    request = AnalyzeTextRequest(text=text, filename=file.filename)
    return await analyze_text(request)