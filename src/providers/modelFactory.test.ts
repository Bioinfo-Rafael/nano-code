import { afterEach, describe, expect, mock, test } from 'bun:test';

const mockCreate = mock();
const openAIClientOptions: Array<{ apiKey?: string; baseURL?: string }> = [];
mock.module('openai', () => ({
    default: class MockOpenAI {
        chat = { completions: { create: mockCreate } };

        constructor(options: { apiKey?: string; baseURL?: string }) {
            openAIClientOptions.push(options);
        }
    },
}));
import { createModelFromEnv } from './modelFactory';

const savedEnv = {
    LLM_PROVIDER: process.env.LLM_PROVIDER,
    LLM_MODEL: process.env.LLM_MODEL,
    LLM_API_KEY: process.env.LLM_API_KEY,
    GOOGLE_API_KEY: process.env.GOOGLE_API_KEY,
    GEMINI_API_KEY: process.env.GEMINI_API_KEY,
    GROQ_API_KEY: process.env.GROQ_API_KEY,
};

function restoreEnv() {
    for (const [key, value] of Object.entries(savedEnv)) {
        if (value === undefined) {
            delete process.env[key];
        } else {
            process.env[key] = value;
        }
    }
}

describe('createModelFromEnv', () => {
    afterEach(() => {
        restoreEnv();
    });

    test('maps LLM_API_KEY to GEMINI_API_KEY for Google provider', () => {
        const env = process.env as Record<string, string | undefined>;
        env.LLM_PROVIDER = 'google';
        env.LLM_MODEL = 'gemini-test';
        env.LLM_API_KEY = 'test-google-key';
        delete env.GOOGLE_API_KEY;
        delete env.GEMINI_API_KEY;

        createModelFromEnv();

        expect(process.env.GOOGLE_API_KEY).toBeUndefined();
        expect(process.env.GEMINI_API_KEY).toBe('test-google-key');
    });

    test('creates Groq provider with its default model', async () => {
        const env = process.env as Record<string, string | undefined>;
        env.LLM_PROVIDER = 'groq';
        delete env.LLM_MODEL;
        delete env.LLM_API_KEY;
        env.GROQ_API_KEY = 'test-groq-key';
        mockCreate.mockResolvedValue({
            choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }],
        });

        const model = createModelFromEnv();
        await model.doGenerate({ messages: [{ role: 'user', content: 'hello' }] });

        const [params] = mockCreate.mock.calls.at(-1) as any;
        expect(params.model).toBe('llama-3.1-8b-instant');
        expect(openAIClientOptions.at(-1)).toMatchObject({
            apiKey: 'test-groq-key',
            baseURL: 'https://api.groq.com/openai/v1',
        });
    });

    test('reports a clear error when GROQ_API_KEY is missing', () => {
        const env = process.env as Record<string, string | undefined>;
        env.LLM_PROVIDER = 'groq';
        delete env.LLM_MODEL;
        delete env.GROQ_API_KEY;

        expect(() => createModelFromEnv()).toThrow('GROQ_API_KEY 環境変数が設定されていません');
    });
});
