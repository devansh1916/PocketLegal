# Walkthrough: Running the Handwritten Math Solver

The dependencies are installed! Follow these final steps to launch the "Intelligent Whiteboard".

### Step 1: Place the Model Asset (The "Brain")
1. **Download**: [Qwen2.5-0.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf).
2. **Move to Project**: Place the file in:
   `MathSolverApp/android/app/src/main/assets/`

### Step 2: Launch the Prototype
Ensure your Android phone is connected via USB (with Debugging enabled) or your emulator is running.
```cmd
npx react-native run-android
```

### Step 3: Proving "100% Offline"
To wow the judges, demonstrate the app in **Airplane Mode**:
1. Open the "Math Notes" app.
2. Scribble a math equation (e.g., `(22 + 8) * 4`) in the Smart Whiteboard Area.
3. Wait 1 second—the result `120` will appear in a gold-tinted badge.

### Step 4: Live Debugging
If judges ask how the AI works, run this in your terminal to show the data flow:
```cmd
adb logcat | findstr MATH_SOLVER_DEBUG
```
This traces:
- **[INK]**: Raw stroke capture.
- **[LLM]**: The sanitized equation string parsed by Qwen.
- **[SOLVER]**: The final result computed by mathjs.

---
**Hackathon Status**: Build Environment Ready. Logic Complete.
