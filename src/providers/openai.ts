import OpenAI, { type APIError } from 'openai';
import type {
    FinishReason,
    GenerateParams,
    GenerateTextResult,
    LanguageModel,
    Message,
    Provider,
    StreamChunk,
    ToolCall,
} from '../types';
import { LLMApiError } from '../types';


// modelId->LanguageModelという関数を返すのがcreateOpenAI (SDKの初期化はここで行う)
export function createOpenAI(config?: {
    apiKey?: string;
    baseURL?: string;
    maxRetries?: number;
    providerName?: string;
}): Provider {
    // SDK初期化（認証はSDKが担当）
    // createOpenAIの引数は全てここに使う
    const client = new OpenAI({
        apiKey: config?.apiKey, // 省略時は環境変数OPENAI_API_KEYを自動参照
        baseURL: config?.baseURL,
        maxRetries: config?.maxRetries ?? 0, // nano-code-coreがリトライを制御
    });
    const providerName = config?.providerName ?? 'openai';
    const GROQ_TOOL_RETRY_LIMIT = 3;
    const GROQ_RATE_LIMIT_RETRY_LIMIT = 3;

    function redactKnownSecrets(value: string): string {
        let redacted = value;
        const secrets = [
            config?.apiKey,
            process.env.OPENAI_API_KEY,
            process.env.GROQ_API_KEY,
            process.env.LLM_API_KEY,
        ];
        for (const secret of secrets) {
            if (secret) {
                redacted = redacted.split(secret).join('***');
            }
        }
        return redacted;
    }

    function getRateLimitDelayMs(error: APIError, retryCount: number): number {
        const retryAfter = error.headers?.get('retry-after');
        if (retryAfter) {
            const retryAfterSeconds = Number(retryAfter);
            if (Number.isFinite(retryAfterSeconds) && retryAfterSeconds >= 0) {
                return retryAfterSeconds * 1000;
            }

            const retryAt = Date.parse(retryAfter);
            if (Number.isFinite(retryAt)) {
                return Math.max(0, retryAt - Date.now());
            }
        }

        let errorText = error.message;
        try {
            errorText += `\n${JSON.stringify(error.error)}`;
        } catch {
            // エラー本文がシリアライズできない場合はmessageだけで判定する。
        }
        const waitMatch = errorText.match(
            /(?:try again in|retry after)\s+([\d.]+)\s*(ms|s(?:ec(?:ond)?s?)?)/i
        );
        if (waitMatch?.[1]) {
            const value = Number(waitMatch[1]);
            if (Number.isFinite(value) && value >= 0) {
                return waitMatch[2]?.toLowerCase() === 'ms' ? value : value * 1000;
            }
        }

        return 1000 * (2 ** retryCount);
    }

    async function requestWithGroqRetry<T>(
        request: (attemptCount: number) => Promise<T>
    ): Promise<T> {
        let attemptCount = 0;
        let toolRetryCount = 0;
        let rateLimitRetryCount = 0;

        while (true) {
            try {
                return await request(attemptCount);
            } catch (error) {
                if (providerName !== 'groq' || !(error instanceof OpenAI.APIError)) {
                    throw error;
                }

                if (error.status === 400 && error.code === 'tool_use_failed') {
                    const reason = redactKnownSecrets(error.message);
                    if (toolRetryCount >= GROQ_TOOL_RETRY_LIMIT) {
                        console.warn(
                            `[Groq] tool_use_failed: リトライ上限に到達しました ` +
                            `(${toolRetryCount}/${GROQ_TOOL_RETRY_LIMIT}, status=${error.status}, code=${error.code}). ` +
                            `理由: ${reason}`
                        );
                        throw error;
                    }

                    toolRetryCount++;
                    attemptCount++;
                    console.warn(
                        `[Groq] tool_use_failed: リトライ ${toolRetryCount}/${GROQ_TOOL_RETRY_LIMIT} ` +
                        `(status=${error.status}, code=${error.code}). 理由: ${reason}`
                    );
                    continue;
                }

                if (error.status === 429 && error.code === 'rate_limit_exceeded') {
                    if (rateLimitRetryCount >= GROQ_RATE_LIMIT_RETRY_LIMIT) {
                        console.warn(
                            `[Groq] rate_limit_exceeded: リトライ上限に到達しました ` +
                            `(${rateLimitRetryCount}/${GROQ_RATE_LIMIT_RETRY_LIMIT}, ` +
                            `status=${error.status}, code=${error.code}).`
                        );
                        throw error;
                    }

                    const delayMs = getRateLimitDelayMs(error, rateLimitRetryCount);
                    rateLimitRetryCount++;
                    attemptCount++;
                    console.warn(
                        `[Groq] rate_limit_exceeded: リトライ ` +
                        `${rateLimitRetryCount}/${GROQ_RATE_LIMIT_RETRY_LIMIT}, ` +
                        `待機 ${delayMs / 1000}秒 (status=${error.status}, code=${error.code}).`
                    );
                    await new Promise((resolve) => setTimeout(resolve, delayMs));
                    continue;
                }

                throw error;
            }
        }
    }

    function toLLMApiError(error: APIError): LLMApiError {
        const details = {
            message: error.message,
            status: error.status ?? null,
            code: error.code ?? null,
            error: error.error ?? null,
        };
        let serializedDetails: string;

        try {
            serializedDetails = JSON.stringify(details, null, 2);
        } catch {
            serializedDetails = JSON.stringify({
                message: error.message,
                status: error.status ?? null,
                code: error.code ?? null,
                error: '[レスポンス本文をシリアライズできませんでした]',
            }, null, 2);
        }

        // SDKのエラー本文だけを出力し、既知のAPIキーが含まれていた場合はマスクする。
        serializedDetails = redactKnownSecrets(serializedDetails);

        return new LLMApiError(
            error.status ?? 500,
            providerName,
            error.code ?? undefined,
            `APIエラー詳細:\n${serializedDetails}`,
            error.error
        );
    }

    // Nano Code Message → OpenAI形式へ変換
    function convertMessages(messages: Message[]) {
        // 履歴圧縮後も、ツール呼び出しと結果の対応が壊れないように補正する。
        const cleaned = cleanMessages(messages); // cleanMessageの中身は見なくてもok
        return cleaned.map((m) => { // mapでcleanedの各要素に対して以下の関数を適用
            // cleanedのroleによってobjectの形をOpenAI形式に変換する
            // 中身の詳細は一回とばす
            if (m.role === 'tool') {
                return {
                    role: 'tool' as const,
                    tool_call_id: m.toolCallId,
                    content: m.content,
                };
            }
            if (m.role === 'assistant' && m.toolCalls) {
                return {
                    role: 'assistant' as const,
                    content: m.content,
                    tool_calls: m.toolCalls.map((tc) => ({
                        id: tc.toolCallId,
                        type: 'function' as const,
                        function: { name: tc.name, arguments: JSON.stringify(tc.args) },
                    })),
                };
            }
            return { role: m.role, content: m.content };
        });
    }

    // finishReasonマッピング
    // 生成がどういう理由で終了したかを表す値を、共通の形式に揃える関数
    function mapFinishReason(
        reason: string | null
    ): FinishReason {
        switch (reason) {
            case 'stop':
                return 'stop';
            case 'length':
                return 'length';
            case 'content_filter':
                return 'content_filter';
            case 'tool_calls':
                return 'tool_calls';
            default:
                return 'stop';
        }
    }

    // 読まなくていい
    // OpenAI API が返すツール引数を安全にパースし、壊れた JSON では空オブジェクトにフォールバックする。
    function parseToolCallArgs(argsText: string | undefined): Record<string, unknown> {
        if (!argsText) return {};
        try {
            return JSON.parse(argsText);
        } catch {
            // 不正な JSON では SyntaxError を伝播させない。
            return {};
        }
    }

    return (modelId: string): LanguageModel => ({
        async doGenerate(params: GenerateParams): Promise<GenerateTextResult> {
            // ツール定義をOpenAI形式に変換
            const tools = params.tools?.map((tool) => ({
                type: 'function' as const,
                function: {
                    name: tool.name,
                    description: tool.description,
                    parameters: tool.parameters,
                },
            }));
            const isGroqToolRequest = providerName === 'groq' && Boolean(tools?.length);

            try {
                // 1. SDKで生成を実行
                // これがOpenAIのAPIを呼び出す部分で、SDKが内部でHTTPリクエストを送信する。
                const completion = await requestWithGroqRetry((attemptCount) =>
                    client.chat.completions.create(
                        {
                            model: modelId,
                            messages: convertMessages(params.messages) as OpenAI.ChatCompletionMessageParam[],
                            temperature: isGroqToolRequest
                                ? (attemptCount === 0 ? 0.2 : 0.1)
                                : params.temperature,
                            max_completion_tokens: params.maxTokens,
                            ...(tools && tools.length > 0 && { tools }),
                            ...(isGroqToolRequest && {
                                tool_choice: 'auto' as const,
                                parallel_tool_calls: false,
                            }),
                        },
                        { signal: params.signal }
                    )
                );

                // 3. SDKの応答を統一型に変換
                const choice = completion.choices[0];
                if (!choice) {
                    throw new LLMApiError(
                        500,
                        providerName,
                        undefined,
                        'APIからの応答がありません'
                    );
                }
                const message = choice.message;

                const toolCalls: ToolCall[] | undefined = message.tool_calls?.map(
                    (tc: any) => ({
                        toolCallId: tc.id,
                        name: tc.function.name,
                        args: parseToolCallArgs(tc.function.arguments),
                    })
                );

                return {
                    text: message.content ?? '',
                    finishReason: mapFinishReason(choice.finish_reason),
                    toolCalls,
                    usage: completion.usage // ３項演算子でcompletion.usageが存在する場合にオブジェクトを返す
                        ? {
                              promptTokens: completion.usage.prompt_tokens,
                              completionTokens: completion.usage.completion_tokens,
                              totalTokens: completion.usage.total_tokens,
                          }
                        : undefined,
                };
            } catch (error) {
                // 2. SDKの例外をLLMApiErrorに変換
                if (error instanceof OpenAI.APIError) {
                    throw toLLMApiError(error);
                }
                throw error;
            }
        },
        
        // ========================================================================
        // ここより下は3章では読まなくていい
        // ========================================================================

        // Appendix Aで実装
        async *doStream(params: GenerateParams): AsyncIterable<StreamChunk> {
            const tools = params.tools?.map((tool) => ({
                type: 'function' as const,
                function: {
                    name: tool.name,
                    description: tool.description,
                    parameters: tool.parameters,
                },
            }));
            const isGroqToolRequest = providerName === 'groq' && Boolean(tools?.length);

            try {
                const stream = await requestWithGroqRetry((attemptCount) =>
                    client.chat.completions.create(
                        {
                            model: modelId,
                            messages: convertMessages(params.messages) as OpenAI.ChatCompletionMessageParam[],
                            temperature: isGroqToolRequest
                                ? (attemptCount === 0 ? 0.2 : 0.1)
                                : params.temperature,
                            ...(params.maxTokens !== undefined && {
                                max_completion_tokens: params.maxTokens,
                            }),
                            stream: true,
                            stream_options: { include_usage: true },
                            ...(tools && tools.length > 0 && { tools }),
                            ...(isGroqToolRequest && {
                                tool_choice: 'auto' as const,
                                parallel_tool_calls: false,
                            }),
                        },
                        { signal: params.signal }
                    )
                );

                const toolCallBuffer: Record<
                    string,
                    { id: string; name: string; argsText: string }
                > = {};
                let toolCallIndex = 0;
                let finishReason: StreamChunk['finishReason'];
                let usage: StreamChunk['usage'];

                for await (const chunk of stream) {
                    const choice = chunk.choices?.[0];

                    if (choice?.delta?.content) {
                        yield { kind: 'delta', text: choice.delta.content };
                    }

                    if (choice?.delta?.tool_calls) {
                        for (const tc of choice.delta.tool_calls) {
                            const key = tc.id || String(tc.index ?? toolCallIndex++);
                            const existing = toolCallBuffer[key] || {
                                id: tc.id || key,
                                name: '',
                                argsText: '',
                            };

                            if (tc.function?.name) existing.name = tc.function.name;
                            if (tc.function?.arguments) {
                                existing.argsText += tc.function.arguments;
                            }

                            toolCallBuffer[key] = existing;
                        }
                    }

                    if (choice?.finish_reason) {
                        finishReason = mapFinishReason(choice.finish_reason);
                    }

                    if (chunk.usage) {
                        usage = {
                            promptTokens: chunk.usage.prompt_tokens,
                            completionTokens: chunk.usage.completion_tokens,
                            totalTokens: chunk.usage.total_tokens,
                        };
                    }
                }

                const toolCalls = Object.values(toolCallBuffer).map((tc) => ({
                    toolCallId: tc.id,
                    name: tc.name,
                    args: parseToolCallArgs(tc.argsText),
                }));

                yield {
                    kind: 'done',
                    finishReason,
                    usage,
                    toolCalls: toolCalls.length > 0 ? toolCalls : undefined,
                };
            } catch (error) {
                if (error instanceof OpenAI.APIError) {
                    throw toLLMApiError(error);
                }
                throw error;
            }
        },
    });
}

function cleanMessages(messages: Message[]): Message[] {
    const existingToolCallIds = new Set(
        messages
            .filter((m) => m.role === 'tool')
            .map((m) => (m as any).toolCallId)
    );

    const finalMessages: Message[] = [];
    for (const msg of messages) {
        if (msg.role === 'tool') {
            let foundAssistant = false;
            for (let j = finalMessages.length - 1; j >= 0; j--) {
                const prev = finalMessages[j];
                if (
                    prev &&
                    prev.role === 'assistant' &&
                    'toolCalls' in prev &&
                    prev.toolCalls
                ) {
                    if (
                        prev.toolCalls.some(
                            (tc: any) => tc.toolCallId === msg.toolCallId
                        )
                    ) {
                        foundAssistant = true;
                        break;
                    }
                }
            }
            if (foundAssistant) {
                finalMessages.push(msg);
            }
        } else if (
            msg.role === 'assistant' &&
            'toolCalls' in msg &&
            msg.toolCalls
        ) {
            const validToolCalls = msg.toolCalls.filter((tc: any) =>
                existingToolCallIds.has(tc.toolCallId)
            );
            if (validToolCalls.length > 0) {
                finalMessages.push({
                    role: 'assistant',
                    content: msg.content,
                    toolCalls: validToolCalls,
                } as Message);
            } else {
                finalMessages.push({
                    role: 'assistant',
                    content: msg.content,
                } as Message);
            }
        } else {
            finalMessages.push(msg);
        }
    }

    // system メッセージを除いた結果が空になるのを防ぐ
    const nonSystemMessages = finalMessages.filter(m => m.role !== 'system');
    if (nonSystemMessages.length === 0) {
        finalMessages.push({
            role: 'user',
            content: '続けてください。'
        });
    }

    return finalMessages;
}
