import TextRecognition from '@react-native-ml-kit/text-recognition';
import { Logger } from './Logger';

export interface OcrResult {
  text: string;
  blocks: string[];
}

export const OcrService = {
  recognizeFromImage: async (imageUri: string): Promise<OcrResult> => {
    Logger.trace('OCR', `Starting text recognition for ${imageUri}`);
    
    try {
      const result = await TextRecognition.recognize(imageUri);
      
      const rawText = result.text.replace(/\n/g, ' ').trim();
      const blocks = result.blocks.map(block => block.text);

      Logger.debug('OCR Raw Result Captured', { text: rawText, blockCount: blocks.length });
      
      return {
        text: rawText,
        blocks: blocks
      };
    } catch (error) {
      Logger.error('OCR Recognition Failed', error);
      throw error;
    }
  }
};
