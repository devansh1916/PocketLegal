import { OcrService } from './OcrService';
import { LlmService } from './LlmService';
import { SolverService } from './SolverService';
import { Logger } from './Logger';

export interface FinalResult {
  rawText: string;
  equation: string;
  answer: string;
}

export const MainPipeline = {
  processImage: async (imageUri: string): Promise<FinalResult> => {
    Logger.trace('PIPELINE', `Processing new image ${imageUri}`);
    
    // 1. OCR Stage
    const ocr = await OcrService.recognizeFromImage(imageUri);
    Logger.trace('PIPELINE', `OCR Step Complete: ${ocr.text}`);

    // 2. LLM Stage (Brain)
    const equation = await LlmService.parseEquation(ocr.text);
    Logger.trace('PIPELINE', `LLM Step Complete: ${equation}`);

    // 3. Solver Stage (Hands)
    const result = SolverService.calculate(equation);
    Logger.trace('PIPELINE', `Solver Step Complete: ${result}`);

    return {
      rawText: ocr.text,
      equation: equation,
      answer: result,
    };
  }
};
