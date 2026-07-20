import { mock, describe, it, expect, spyOn } from 'bun:test';

// OpenAI モジュールのモック設定
const mockCreate = mock();
class MockAPIError extends Error {
    constructor(
        public status: number,
        public code: string,
        message: string,
        public error: object = {},
        public headers?: Headers
    ) {
        super(message);
    }
}
mock.module('openai', () => {
    return {
        default: class MockOpenAI {
            static APIError = MockAPIError;

            chat = {
                completions: {
                    create: mockCreate,
                },
            };
        },
    };
});

import { createOpenAI } from './openai';
import type { Message } from '../types';

describe('OpenAI Provider', () => {
    it('doGenerate works with text response', async () => {
        mockCreate.mockResolvedValue({
            choices: [
                {
                    message: { role: 'assistant', content: 'こんにちは' },
                    finish_reason: 'stop',
                },
            ],
            usage: {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
            },
        });

        const provider = createOpenAI({ apiKey: 'test-key' });
        const model = provider('gpt-5-mini');

        const messages: Message[] = [{ role: 'user', content: 'こんにちは' }];
        const result = await model.doGenerate({ messages });

        expect(result.text).toBe('こんにちは');
        expect(result.finishReason).toBe('stop');
        expect(result.usage).toEqual({
            promptTokens: 10,
            completionTokens: 5,
            totalTokens: 15,
        });

        // SDKが受け取ったパラメータの検証
        const [calledParams] = mockCreate.mock.calls[0] as any;
        expect(calledParams.model).toBe('gpt-5-mini');
        expect(calledParams.messages).toEqual([{ role: 'user', content: 'こんにちは' }]);
        expect(calledParams.tool_choice).toBeUndefined();
        expect(calledParams.parallel_tool_calls).toBeUndefined();
    });

    it('doGenerate works with tool calls', async () => {
        mockCreate.mockResolvedValue({
            choices: [
                {
                    message: {
                        role: 'assistant',
                        content: null,
                        tool_calls: [
                            {
                                id: 'call_123',
                                type: 'function',
                                function: {
                                    name: 'readFile',
                                    arguments: '{"path":"test.txt"}',
                                },
                            },
                        ],
                    },
                    finish_reason: 'tool_calls',
                },
            ],
        });

        const provider = createOpenAI({ apiKey: 'test-key' });
        const model = provider('gpt-5-mini');

        const messages: Message[] = [{ role: 'user', content: 'ファイル読んで' }];
        const result = await model.doGenerate({ messages });

        expect(result.text).toBe('');
        expect(result.finishReason).toBe('tool_calls');
        expect(result.toolCalls).toEqual([
            {
                toolCallId: 'call_123',
                name: 'readFile',
                args: { path: 'test.txt' },
            },
        ]);
    });

    it('doGenerate handles malformed JSON in tool calls', async () => {
        mockCreate.mockResolvedValue({
            choices: [
                {
                    message: {
                        role: 'assistant',
                        content: null,
                        tool_calls: [
                            {
                                id: 'call_123',
                                type: 'function',
                                function: {
                                    name: 'readFile',
                                    arguments: 'malformed_json_here',
                                },
                            },
                        ],
                    },
                    finish_reason: 'tool_calls',
                },
            ],
        });

        const provider = createOpenAI({ apiKey: 'test-key' });
        const model = provider('gpt-5-mini');

        const messages: Message[] = [{ role: 'user', content: 'ファイルを読んで' }];
        const result = await model.doGenerate({ messages });

        expect(result.toolCalls).toBeDefined();
        expect(result.toolCalls![0]!.args).toEqual({});
    });

    it('uses conservative tool settings only for Groq', async () => {
        mockCreate.mockResolvedValue({
            choices: [
                {
                    message: { role: 'assistant', content: 'ok' },
                    finish_reason: 'stop',
                },
            ],
        });

        const provider = createOpenAI({ apiKey: 'test-key', providerName: 'groq' });
        const model = provider('llama-3.3-70b-versatile');
        await model.doGenerate({
            messages: [{ role: 'user', content: 'ファイルを読んで' }],
            tools: [
                {
                    name: 'readFile',
                    description: 'ファイルを読み込む',
                    parameters: { type: 'object' },
                    execute: async () => '',
                },
            ],
        });

        const [calledParams] = mockCreate.mock.calls.at(-1) as any;
        expect(calledParams.tool_choice).toBe('auto');
        expect(calledParams.parallel_tool_calls).toBe(false);
        expect(calledParams.temperature).toBe(0.2);
    });

    it('retries Groq tool_use_failed up to a successful response', async () => {
        const warning = spyOn(console, 'warn').mockImplementation(() => {});
        const callsBeforeTest = mockCreate.mock.calls.length;
        mockCreate
            .mockRejectedValueOnce(new MockAPIError(400, 'tool_use_failed', 'invalid tool call'))
            .mockRejectedValueOnce(new MockAPIError(400, 'tool_use_failed', 'invalid tool call'))
            .mockResolvedValueOnce({
                choices: [
                    {
                        message: { role: 'assistant', content: 'ok' },
                        finish_reason: 'stop',
                    },
                ],
            });

        const provider = createOpenAI({ apiKey: 'test-key', providerName: 'groq' });
        const model = provider('llama-3.3-70b-versatile');
        await model.doGenerate({
            messages: [{ role: 'user', content: 'ファイルを読んで' }],
            tools: [
                {
                    name: 'readFile',
                    description: 'ファイルを読み込む',
                    parameters: { type: 'object' },
                    execute: async () => '',
                },
            ],
        });

        const retryCalls = mockCreate.mock.calls.slice(callsBeforeTest);
        expect(retryCalls).toHaveLength(3);
        expect((retryCalls[0] as any)[0].temperature).toBe(0.2);
        expect((retryCalls[1] as any)[0].temperature).toBe(0.1);
        expect((retryCalls[2] as any)[0].temperature).toBe(0.1);
        expect(warning).toHaveBeenCalledTimes(2);
        warning.mockRestore();
    });

    it('does not retry a different Groq API error', async () => {
        const callsBeforeTest = mockCreate.mock.calls.length;
        mockCreate.mockRejectedValueOnce(
            new MockAPIError(429, 'other_rate_error', 'rate limited')
        );

        const provider = createOpenAI({ apiKey: 'test-key', providerName: 'groq' });
        const model = provider('llama-3.3-70b-versatile');
        const request = model.doGenerate({
            messages: [{ role: 'user', content: 'ファイルを読んで' }],
            tools: [
                {
                    name: 'readFile',
                    description: 'ファイルを読み込む',
                    parameters: { type: 'object' },
                    execute: async () => '',
                },
            ],
        });

        await expect(request).rejects.toMatchObject({ status: 429, code: 'other_rate_error' });
        expect(mockCreate.mock.calls.length - callsBeforeTest).toBe(1);
    });

    it('retries Groq rate_limit_exceeded using server-provided delays', async () => {
        const warning = spyOn(console, 'warn').mockImplementation(() => {});
        const callsBeforeTest = mockCreate.mock.calls.length;
        mockCreate
            .mockRejectedValueOnce(
                new MockAPIError(
                    429,
                    'rate_limit_exceeded',
                    'rate limited',
                    {},
                    new Headers({ 'retry-after': '0' })
                )
            )
            .mockRejectedValueOnce(
                new MockAPIError(
                    429,
                    'rate_limit_exceeded',
                    'Please try again in 0s'
                )
            )
            .mockResolvedValueOnce({
                choices: [
                    {
                        message: { role: 'assistant', content: 'ok' },
                        finish_reason: 'stop',
                    },
                ],
            });

        const messages: Message[] = [
            { role: 'user', content: 'calculator.tsを読んで' },
            {
                role: 'assistant',
                content: '',
                toolCalls: [
                    { toolCallId: 'call_1', name: 'readFile', args: { path: 'calculator.ts' } },
                ],
            },
            {
                role: 'tool',
                toolCallId: 'call_1',
                name: 'readFile',
                content: 'export const sum = (a: number, b: number) => a + b;',
            },
            { role: 'user', content: '続けて' },
        ];
        const provider = createOpenAI({ apiKey: 'test-key', providerName: 'groq' });
        const model = provider('llama-3.3-70b-versatile');
        await model.doGenerate({ messages });

        const retryCalls = mockCreate.mock.calls.slice(callsBeforeTest);
        expect(retryCalls).toHaveLength(3);
        expect((retryCalls[0] as any)[0].messages).toEqual((retryCalls[1] as any)[0].messages);
        expect((retryCalls[1] as any)[0].messages).toEqual((retryCalls[2] as any)[0].messages);
        expect(warning).toHaveBeenCalledTimes(2);
        expect(warning.mock.calls[0]?.[0]).toContain('待機 0秒');
        expect(warning.mock.calls[1]?.[0]).toContain('待機 0秒');
        warning.mockRestore();
    });

    it('stops Groq rate_limit_exceeded retries after three retries', async () => {
        const warning = spyOn(console, 'warn').mockImplementation(() => {});
        const callsBeforeTest = mockCreate.mock.calls.length;
        for (let i = 0; i < 4; i++) {
            mockCreate.mockRejectedValueOnce(
                new MockAPIError(
                    429,
                    'rate_limit_exceeded',
                    'rate limited',
                    {},
                    new Headers({ 'retry-after': '0' })
                )
            );
        }

        const provider = createOpenAI({ apiKey: 'test-key', providerName: 'groq' });
        const model = provider('llama-3.3-70b-versatile');
        const request = model.doGenerate({
            messages: [{ role: 'user', content: '続けて' }],
        });

        await expect(request).rejects.toMatchObject({ status: 429, code: 'rate_limit_exceeded' });
        expect(mockCreate.mock.calls.length - callsBeforeTest).toBe(4);
        expect(warning).toHaveBeenCalledTimes(4);
        warning.mockRestore();
    });
});
