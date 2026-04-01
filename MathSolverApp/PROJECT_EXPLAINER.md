# Project Explainer: The Intelligent Whiteboard

## What is this?
An entirely **100% Offline Handwritten Math Solver** built as a premium extension for a "Notes" application. It allows users to scribble complex mathematical equations on a digital canvas and receive instantaneous, deterministic solutions without any cloud processing.

## The Problem
Standard calculator apps require tedious button-pressing for long expressions, and current OCR apps often require an internet connection to process handwriting.

## The Solution: "RunAnywhere" Architecture
This app demonstrates an advanced 3-layer on-device AI pipeline:
1. **The Strokes (Digital Ink)**: Captures fluid handwriting using high-performance SVG stroke tracking.
2. **The Brain (SLM)**: Uses a local **Qwen2.5-0.5B-Instruct** (SLM) running via `llama.rn` to parse messy handwriting data into structured mathematical strings.
3. **The Hands (Deterministic Solver)**: Uses `mathjs` to compute the result, ensuring 100% mathematical accuracy without LLM "hallucinations."

## Tech Stack
- **Framework**: React Native CLI
- **On-Device AI**: `llama.rn` (C++ bindings for GGUF models)
- **Ink Recognition**: Google ML Kit Digital Ink Recognition
- **Design System**: Premium Dark Mode "Notes" Aesthetic

## Why it wins:
- **Zero Latency**: Everything happens on the silicon of the device.
- **Privacy First**: No data ever leaves the phone. 
- **Deterministic**: Combines the linguistic power of an LLM with the precision of a math engine.
