# Walkthrough: Offline Math Solver

Built entirely offline for the "RunAnywhere" Hackathon. This app digitizes handwritten math and solves it without any cloud interaction.

## UI Aesthetic (Notes Style)
The UI has been built to match the requested premium "Notes" aesthetic:
- **Dashboard**: A dark-mode grid of past solved equations.
- **Card Components**: Quick previews of the expression and its evaluated answer.
- **FAB**: A high-visibility Floating Action Button to launch the camera instantly.

## The Hybrid ML Pipeline
To ensure 100% reliability and zero latency:
1. **The Eyes (OCR)**: `ML Kit` extracts raw text blocks from the camera frame.
2. **The Brain (LLM)**: `llama.rn` runs `Qwen2.5-0.5B` locally to parse the messy OCR text into a clean mathematical string (e.g., "sqrt(16) + 5").
3. **The Hands (Solver)**: `mathjs` evaluates the string deterministically.

## Implementation Details
- **Location**: [`MathSolverApp/`](file:///c:/Users/Sudhit/Documents/Study%20Material/Projects/PocketLegal/MathSolverApp)
- **Core Logic**: [`App.tsx`](file:///c:/Users/Sudhit/Documents/Study%20Material/Projects/PocketLegal/MathSolverApp/App.tsx)
- **Services**: Found in `src/services/` ([OcrService.ts](file:///c:/Users/Sudhit/Documents/Study%20Material/Projects/PocketLegal/MathSolverApp/src/services/OcrService.ts), [LlmService.ts](file:///c:/Users/Sudhit/Documents/Study%20Material/Projects/PocketLegal/MathSolverApp/src/services/LlmService.ts), [SolverService.ts](file:///c:/Users/Sudhit/Documents/Study%20Material/Projects/PocketLegal/MathSolverApp/src/services/SolverService.ts)).

## Debugging & Verification
Every step of the process is logged to the console with the prefix `[MATH_SOLVER_DEBUG]`. You can verify:
- Raw OCR text output.
- The LLM's sanitized equation string.
- The final mathematical result.

> [!TIP]
> Use `adb logcat | grep MATH_SOLVER_DEBUG` to monitor the pipeline live on your device during the presentation.
