# Model Export & Android Deployment Guide
## PocketLegal — Llama 3.2 → GGUF → Flutter Android

---

## Overview

This guide walks you through every step of converting your fine-tuned Llama model into a format that runs locally on an Android phone inside the Flutter app.

```
Fine-tuned HuggingFace model
         │
         ▼
   GGUF F16 (full precision)   ← convert_hf_to_gguf.py
         │
         ▼
   GGUF Q4_K_M (quantized)     ← llama-quantize  (~0.7GB for 1B, ~1.9GB for 3B)
         │
         ▼
   Flutter Assets               ← copy to assets/model/
         │
         ▼
   On-device inference          ← flutter_llama / llama_cpp_dart
```

---

## Step 1: Run the Colab Notebook

Open `colab_finetune/cuad_finetune.py` and run it cell by cell in Google Colab:

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Click **File → Upload notebook** → upload `cuad_finetune.py`
   > Or paste it into a new notebook, cell by cell.
3. Set runtime: **Runtime → Change runtime type → T4 GPU**
4. Edit Cell 2 — set `HF_TOKEN` and choose your model size
5. Run all cells in order (Ctrl+F9)

### HuggingFace Token Setup

You need a HuggingFace token to download Llama 3.2 (it's gated):

1. Create account at [huggingface.co](https://huggingface.co)
2. Visit [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) → **New token** → Read permission
3. Visit [huggingface.co/meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) → **Accept License**
4. Paste token into `HF_TOKEN = "hf_..."` in Cell 2

### Expected Training Times (Free Colab T4 GPU)

| Model | Training Time | Final GGUF Size |
|-------|--------------|-----------------|
| Llama 3.2 1B | ~45–60 min | ~0.7 GB |
| Llama 3.2 3B | ~2–3 hours | ~1.9 GB |

> **Tip:** Use Colab Pro if you need more GPU time or want A100 GPU (3× faster).

---

## Step 2: Download the GGUF File

At the end of Cell 15, the notebook automatically calls `files.download()` to download `pocket_legal_q4km.gguf` to your computer.

If that fails, manually download from the Colab file browser:
- Click the 📁 folder icon on the left sidebar
- Find `pocket_legal_q4km.gguf`
- Right-click → Download

---

## Step 3: Place Model in Flutter Project

```
PocketLegal/
└── flutter_app/
    └── assets/
        └── model/
            ├── pocket_legal_q4km.gguf   ← Place your downloaded file HERE
            └── .gitkeep
```

> ⚠️ **Important:** The GGUF file is large (0.7–1.9 GB). It is NOT committed to Git (see `.gitignore`). Each developer must download it from Colab and place it manually, OR the app can download it from a URL on first launch.

---

## Step 4: Android Setup — Native Build Dependencies

The `flutter_llama` package wraps `llama.cpp` for Android. Before building:

### 4a. Install Android NDK in Android Studio

1. Open Android Studio → SDK Manager
2. SDK Tools tab → Check **NDK (Side by side)** → Apply
3. Note the NDK path (e.g., `C:\Users\Sudhit\AppData\Local\Android\Sdk\ndk\27.x.x`)

### 4b. Set NDK version in `android/app/build.gradle`

```gradle
android {
    ndkVersion "27.0.12077973"
    // ... rest of config
}
```

### 4c. Set minimum SDK version

`flutter_llama` requires Android API 26+. In `android/app/build.gradle`:

```gradle
android {
    defaultConfig {
        minSdkVersion 26    // ← Change from 21 to 26
        targetSdkVersion 34
    }
}
```

---

## Step 5: Build the APK

```bash
# Navigate to flutter_app directory
cd flutter_app

# Get dependencies
flutter pub get

# Build debug APK (for testing)
flutter build apk --debug

# Build release APK (for distribution)
flutter build apk --release --split-per-abi

# Install directly on connected Android device
flutter install
```

The release APK will be at:
```
flutter_app/build/app/outputs/flutter-apk/app-arm64-v8a-release.apk
```

> Use the `arm64-v8a` variant — it's for 64-bit Android phones (all modern phones).

---

## Step 6: Configure Model Loading in the App

The app's `LlamaService` loads the model from one of two places:

### Option A: Bundled in APK (smaller phones, model ≤ ~700MB)

For Llama 3.2 1B, the GGUF file can be bundled as a Flutter asset. The app copies it to internal storage on first launch.

**Note:** APK stores become very large. Use `flutter build apk` (not AAB) for direct install.

### Option B: Download on First Launch (recommended for 3B)

The app shows an onboarding screen that downloads `pocket_legal_q4km.gguf` from a URL you control (HuggingFace Hub, Google Drive, etc.) and saves it to `/data/data/<app>/files/model.gguf`.

To use Option B, upload your GGUF to HuggingFace Hub (Cell 16 in the notebook) and set the URL in `lib/services/llama_service.dart`.

---

## Understanding GGUF Quantization Levels

| Level | Size (1B) | Size (3B) | Quality | RAM Needed |
|-------|-----------|-----------|---------|------------|
| Q2_K  | ~0.4 GB   | ~1.1 GB   | ⭐⭐     | ~1.5 GB   |
| Q4_0  | ~0.6 GB   | ~1.7 GB   | ⭐⭐⭐   | ~2 GB     |
| **Q4_K_M** | **~0.7 GB** | **~1.9 GB** | **⭐⭐⭐⭐** | **~2.5 GB** |
| Q5_K_M| ~0.8 GB   | ~2.2 GB   | ⭐⭐⭐⭐⭐ | ~3 GB    |

**Recommendation:**
- Entry-level Android phones (3–4 GB RAM) → Use **1B Q4_K_M**
- Mid-range phones (6–8 GB RAM) → Use **3B Q4_K_M**
- Flag-ship phones (12+ GB RAM) → Use **3B Q5_K_M**

---

## What Happens on Each Analysis

When you upload a PDF, PocketLegal:

1. **Extracts text** from the PDF (using syncfusion_flutter_pdf)
2. **Splits into chunks** of 600 characters with 50-char overlap
3. **For each risk category** (Non-Compete, Liability Cap, etc.):
   - Formats the chunk as a Llama chat prompt
   - Runs inference via llama.cpp on-device
   - Parses the response for DETECTED / NOT FOUND
4. **Aggregates results** into a Risk Report
5. **Displays** risk cards sorted by severity

Total inference time: ~15–30 seconds for a 5-page contract on a modern Android phone.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| OOM during training | Reduce `BATCH_SIZE` to 2, `MAX_SEQ_LEN` to 512 |
| GGUF conversion fails | Make sure llama.cpp is freshly cloned; try `make clean` |
| App crashes on model load | Check device has enough free RAM; use Q2_K quantization |
| NDK build fails | Verify NDK version matches in `build.gradle` |
| Model too slow | Use 1B instead of 3B; enable GPU layers in `LlamaService` |
| Colab disconnects | Save checkpoints frequently; re-run from Cell 11 onward |

---

## Files Created by the Colab Notebook

```
Colab runtime /
├── pocket_legal_q4km.gguf          ← Main deliverable (download this)
├── pocket_legal_f16.gguf           ← Full precision version (optional)
├── pocket_legal_llama/             ← LoRA adapter weights (HuggingFace format)
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── ...
└── pocket_legal_llama_merged/      ← Full merged model (HuggingFace format)
    ├── config.json
    ├── model-00001-of-00002.safetensors
    └── ...
```
