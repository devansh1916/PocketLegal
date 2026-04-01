import { initLlama } from 'llama.rn';
import { Logger } from './Logger';

export interface LlmParserResult {
  equation: string;
  confidence: number;
}

const PROMPT_TEMPLATE = (ocrText: string) => `
You are a mathematical expression parser. Your job is to extract a single valid math equation from messy OCR text.
Return ONLY the equation string. No explanation, no markdown, no words.

OCR TEXT: "${ocrText}"
EQUATION:
`;

export const LlmService = {
  context: null as any,

  initialize: async (modelPath: string) => {
    Logger.trace('LLM', `Initializing model from ${modelPath}`);
    try {
      this.context = await initLlama({
        model: modelPath,
        n_ctx: 512,
        n_gpu_layers: 0, // 0 for CPU-only (safer for RAM), higher for GPU if available
      });
      Logger.debug('LLM Initialized Successfully');
    } catch (error) {
      Logger.error('LLM Initialization Failed', error);
      throw error;
    }
  },

  parseEquation: async (ocrText: string): Promise<string> => {
    if (!this.context) {
      Logger.error('LLM called before initialization');
      throw new Error('LLM Not Initialized');
    }

    const fullPrompt = PROMPT_TEMPLATE(ocrText);
    Logger.debug('LLM Prompt Prepared', { prompt: fullPrompt });

    try {
      const { text } = await this.context.completion({
        prompt: fullPrompt,
        n_predict: 32,
        stop: ['\n', ' '],
      });

      const cleanEquation = text.trim();
      Logger.debug('LLM Equation Parsed', { equation: cleanEquation });
      
      return cleanEquation;
    } catch (error) {
      Logger.error('LLM Inference Failed', error);
      return '';
    }
  },

  release: async () => {
    if (this.context) {
      await this.context.release();
      this.context = null;
    }
  }
};
