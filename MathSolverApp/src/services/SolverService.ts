import { evaluate } from 'mathjs';
import { Logger } from './Logger';

export const SolverService = {
  calculate: (equation: string): string => {
    Logger.trace('SOLVER', `Calculating ${equation}`);
    
    try {
      const result = evaluate(equation);
      const resultStr = result.toString();
      
      Logger.debug('Calculation Success', { equation, result: resultStr });
      return resultStr;
    } catch (error) {
      Logger.error('Calculation Failed', error);
      return 'Error';
    }
  }
};
