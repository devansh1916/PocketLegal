const LOG_PREFIX = '[MATH_SOLVER_DEBUG]';

export const Logger = {
  debug: (message: string, data?: any) => {
    const timestamp = new Date().toISOString().split('T')[1].split('.')[0];
    console.log(`${LOG_PREFIX} [${timestamp}] DEBUG: ${message}`);
    if (data) {
      console.log(`${LOG_PREFIX} Data:`, JSON.stringify(data, null, 2));
    }
  },
  error: (message: string, error?: any) => {
    const timestamp = new Date().toISOString().split('T')[1].split('.')[0];
    console.error(`${LOG_PREFIX} [${timestamp}] ERROR: ${message}`);
    if (error) {
      console.error(`${LOG_PREFIX} Error Info:`, error);
    }
  },
  trace: (step: string, info: string) => {
    console.log(`${LOG_PREFIX} >>> TRACE [${step}]: ${info}`);
  }
};
