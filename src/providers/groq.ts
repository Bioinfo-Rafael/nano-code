import { createOpenAI } from './openai';
import type { Provider } from '../types';

export const GROQ_DEFAULT_MODEL = 'llama-3.1-8b-instant';

/** Groq の OpenAI 互換 Chat Completions API を利用する Provider。 */
export function createGroq(config: { apiKey?: string } = {}): Provider {
    const apiKey = config.apiKey ?? process.env.GROQ_API_KEY;

    if (!apiKey) {
        throw new Error('GROQ_API_KEY 環境変数が設定されていません');
    }

    return createOpenAI({
        apiKey,
        baseURL: 'https://api.groq.com/openai/v1',
        providerName: 'groq',
    });
}
