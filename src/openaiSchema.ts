export type Dict = Record<string, unknown>;
export type Schema = Dict;
export type Fetch = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;
export type Parse<T> = (value: unknown) => T;

export interface Shape<T extends object> {
  readonly name: string;
  readonly schema: Schema;
  readonly parse?: Parse<T>;
  readonly description?: string;
  readonly strict?: boolean;
}

export type ShapeDef<T extends object> = Shape<T> | Schema;

export interface Retry {
  readonly attempt: number;
  readonly maxAttempts: number;
  readonly rawText: string;
  readonly error: string;
  readonly input: unknown;
}

export interface Usage {
  readonly inputTokens: number;
  readonly outputTokens: number;
  readonly totalTokens: number;
  readonly cachedTokens: number;
  readonly reasoningTokens: number;
}

export interface Send {
  readonly body: Dict & { model: string };
  readonly signal?: AbortSignal;
  readonly retries?: number;
  readonly retryDelayMs?: number;
  readonly compaction?: boolean;
  readonly onRetry?: (info: Retry) => unknown | void | Promise<unknown | void>;
  readonly onUsage?: (usage: Usage) => unknown | void | Promise<unknown | void>;
}

export type ToolFn = (params: Dict) => unknown | Promise<unknown>;

export interface Tool {
  readonly name: string;
  readonly description: string;
  readonly parameters: Schema;
  readonly handler: string | ToolFn;
}

export interface Init {
  readonly fetch?: Fetch;
  readonly base?: string;
  readonly headers?: Readonly<Record<string, string>>;
  readonly conversation?: boolean;
  readonly name?: string;
}

export class OpenAIError extends Error {
  public readonly status: number;
  public readonly body: string;

  public constructor(status: number, body: string) {
    super(`OpenAI request failed with status ${status}`);
    this.name = "OpenAIError";
    this.status = status;
    this.body = body;
  }
}

export class OutputError extends Error {
  public readonly rawText: string;
  public readonly attempts: number;

  public constructor(message: string, rawText: string, attempts: number) {
    super(message);
    this.name = "OutputError";
    this.rawText = rawText;
    this.attempts = attempts;
  }
}

function rec(value: unknown): value is Dict {
  return typeof value === "object" && value !== null;
}

type JsonValue = string | number | boolean | null | JsonValue[] | JsonObject;
interface JsonObject { [key: string]: JsonValue }

function jsonArray(value: JsonValue): value is JsonValue[] {
  return Array.isArray(value);
}

function jsonObject(value: JsonValue): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Validate the native decoder's output at the JSON boundary. */
function decoded(value: unknown): JsonValue {
  if (value === null || typeof value === "string" || typeof value === "boolean" || typeof value === "number") return value;
  if (Array.isArray(value)) return value.map(decoded);
  if (!rec(value)) throw new TypeError("Expected JSON value");
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, decoded(item)]));
}

async function responseJson(response: Response): Promise<JsonValue> {
  return decoded(await response.json());
}

function text(value: JsonValue): string | null {
  if (!jsonObject(value)) return null;
  const direct = value["output_text"] ?? null;
  if (typeof direct === "string") return direct;
  const output = value["output"] ?? null;
  if (!jsonArray(output)) return null;

  for (const item of output) {
    if (!jsonObject(item)) continue;
    const content = item["content"] ?? null;
    if (!jsonArray(content)) continue;
    for (const part of content) {
      if (!jsonObject(part)) continue;
      const result = part["text"] ?? null;
      if (typeof result === "string") return result;
    }
  }
  return null;
}

function usage(value: JsonValue): Usage | null {
  if (!jsonObject(value)) return null;
  const raw = value["usage"] ?? null;
  if (!jsonObject(raw)) return null;
  const input = raw["input_tokens"] ?? null;
  const output = raw["output_tokens"] ?? null;
  const total = raw["total_tokens"] ?? null;
  if (typeof input !== "number" || typeof output !== "number" || typeof total !== "number") {
    return null;
  }

  const inputDetails = raw["input_tokens_details"] ?? null;
  const outputDetails = raw["output_tokens_details"] ?? null;
  const cached = jsonObject(inputDetails) ? inputDetails["cached_tokens"] ?? null : null;
  const reasoning = jsonObject(outputDetails) ? outputDetails["reasoning_tokens"] ?? null : null;

  return {
    inputTokens: input,
    outputTokens: output,
    totalTokens: total,
    cachedTokens: typeof cached === "number" ? cached : 0,
    reasoningTokens: typeof reasoning === "number" ? reasoning : 0,
  };
}

function pause(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function safeName(name: string): string {
  const clean = name.replace(/[^a-zA-Z0-9_-]/gu, "_").slice(0, 64);
  return clean || "DynamicSchema";
}

function asShape<T extends object>(def: ShapeDef<T>, name = "DynamicSchema"): Shape<T> {
  if (rec(def) && typeof def["name"] === "string" && rec(def["schema"])) {
    return def as unknown as Shape<T>;
  }
  return { name: safeName(name), schema: def as Schema };
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function responseInput(value: unknown): string | unknown[] {
  if (typeof value === "string" || Array.isArray(value)) return value;

  try {
    const encoded = JSON.stringify(value);
    if (encoded === undefined) throw new TypeError();
    return encoded;
  } catch {
    throw new TypeError(
      "OpenAI input must be a string, an array of input items, or JSON-serialisable",
    );
  }
}

function inputItems(value: unknown): unknown[] {
  const input = responseInput(value);
  return Array.isArray(input) ? input : [{ role: "user", content: input }];
}

function contextExceeded(status: number, body: string): boolean {
  if (status !== 400) return false;
  const lower = body.toLowerCase();
  return lower.includes("context_length_exceeded")
    || lower.includes("maximum context length")
    || lower.includes("context window")
    || lower.includes("input exceeds the model's context")
    || lower.includes("input size will exceed");
}

function sinceCompaction(items: JsonValue[]): JsonValue[] {
  let last = -1;
  for (const [index, item] of items.entries()) {
    if (jsonObject(item) && (item["type"] ?? null) === "compaction") last = index;
  }
  return last < 0 ? items : items.slice(last);
}

export class OpenAISchema<T extends object> {
  private readonly apiKey: string;
  private readonly fetcher: Fetch;
  private readonly base: string;
  private readonly headers: Readonly<Record<string, string>>;
  private readonly managedConversation: boolean;
  private current: Shape<object>;
  private conversationId: string | null;
  private responseUsage: Usage | null = null;
  private tools: Record<string, Tool> = {};
  private tail: Promise<void> = Promise.resolve();
  private busyCount = 0;
  private pendingCount = 0;

  public constructor(
    apiKey: string,
    schema: ShapeDef<T>,
    conversationId?: string,
    init: Init = {},
  ) {
    this.apiKey = apiKey;
    this.fetcher = init.fetch ?? globalThis.fetch.bind(globalThis);
    this.base = (init.base ?? "https://api.openai.com/v1").replace(/\/+$/u, "");
    this.headers = init.headers ?? {};
    this.managedConversation = init.conversation ?? true;
    this.conversationId = conversationId ?? null;
    this.current = asShape(schema, init.name) as Shape<object>;
  }

  public get key(): string {
    return this.apiKey;
  }

  public get id(): string | undefined {
    return this.conversationId ?? undefined;
  }

  public get lastUsage(): Usage | undefined {
    return this.responseUsage ?? undefined;
  }

  public get isBusy(): boolean {
    return this.busyCount > 0;
  }

  public get queued(): number {
    return this.pendingCount;
  }

  public get registeredTools(): Readonly<Record<string, Tool>> {
    return this.tools;
  }

  public async updateSchema<U extends object>(
    schema: ShapeDef<U>,
    name = "DynamicSchema",
  ): Promise<OpenAISchema<U>> {
    return this.push(async () => {
      this.current = asShape(schema, name) as Shape<object>;
      return this as unknown as OpenAISchema<U>;
    });
  }

  public async registerTool(tool: Tool): Promise<void> {
    await this.push(async () => {
      this.tools = { ...this.tools, [tool.name]: tool };
    });
  }

  public async send(input: unknown, opts: Send): Promise<T> {
    return this.push(() => this.call(this.current as Shape<T>, input, opts));
  }

  public async run<U extends object>(
    schema: ShapeDef<U>,
    input: unknown,
    opts: Send,
    name = "DynamicSchema",
  ): Promise<U> {
    return this.push(async () => {
      const next = asShape(schema, name);
      this.current = next as Shape<object>;
      return this.call(next, input, opts);
    });
  }

  private push<R>(fn: () => Promise<R>): Promise<R> {
    this.pendingCount += 1;

    const run = async (): Promise<R> => {
      this.busyCount += 1;
      try {
        return await fn();
      } finally {
        this.busyCount -= 1;
        this.pendingCount -= 1;
      }
    };

    const start = this.tail.catch(() => {});
    const out = start.then(run);
    this.tail = out.then(() => {}, () => {});
    return out;
  }

  private headersFor(): HeadersInit {
    return {
      authorization: `Bearer ${this.apiKey}`,
      "content-type": "application/json",
      ...this.headers,
    };
  }

  private async createConversation(): Promise<string> {
    const response = await this.fetcher(`${this.base}/conversations`, {
      method: "POST",
      headers: this.headersFor(),
      body: "{}",
    });

    if (!response.ok) throw new OpenAIError(response.status, await response.text());
    const value = await responseJson(response);
    const id = jsonObject(value) ? value["id"] ?? null : null;
    if (typeof id !== "string" || !id) {
      throw new OutputError("OpenAI did not return a conversation id", "", 1);
    }
    return id;
  }

  private async initConversation(): Promise<void> {
    if (!this.managedConversation || this.conversationId) return;
    this.conversationId = await this.createConversation();
  }

  private async conversationItems(id: string, signal: AbortSignal | null): Promise<JsonValue[]> {
    const items: JsonValue[] = [];
    let after: string | null = null;

    while (true) {
      const query = new URLSearchParams({ limit: "100", order: "asc" });
      if (after !== null) query.set("after", after);
      const response = await this.fetcher(
        `${this.base}/conversations/${encodeURIComponent(id)}/items?${query.toString()}`,
        {
          method: "GET",
          headers: this.headersFor(),
          ...(signal === null ? {} : { signal }),
        },
      );
      if (!response.ok) throw new OpenAIError(response.status, await response.text());

      const value = await responseJson(response);
      if (!jsonObject(value)) throw new OutputError("OpenAI did not return conversation items", "", 1);
      const data = value["data"] ?? null;
      if (!jsonArray(data)) throw new OutputError("OpenAI did not return conversation items", "", 1);
      items.push(...data);
      if ((value["has_more"] ?? null) !== true) return items;

      const next = value["last_id"] ?? null;
      if (typeof next !== "string" || !next || next === after) {
        throw new OutputError("OpenAI returned an invalid conversation-items cursor", "", 1);
      }
      after = next;
    }
  }

  private async rollover(input: unknown, opts: Send): Promise<{ id: string; input: unknown[] }> {
    const oldId = this.conversationId;
    if (!this.managedConversation || oldId === null) {
      throw new OutputError("Managed conversation rollover is unavailable", "", 1);
    }

    const items = sinceCompaction(await this.conversationItems(oldId, opts.signal ?? null));
    const compactBody: Dict = {
      model: opts.body.model,
      input: items,
    };
    if (typeof opts.body["instructions"] === "string") {
      compactBody["instructions"] = opts.body["instructions"];
    }

    const response = await this.fetcher(`${this.base}/responses/compact`, {
      method: "POST",
      headers: this.headersFor(),
      body: JSON.stringify(compactBody),
      ...(opts.signal === undefined ? {} : { signal: opts.signal }),
    });
    if (!response.ok) throw new OpenAIError(response.status, await response.text());

    const value = await responseJson(response);
    this.responseUsage = usage(value);
    if (this.responseUsage !== null && opts.onUsage) {
      await opts.onUsage(this.responseUsage);
    }
    const output = jsonObject(value) ? value["output"] ?? null : null;
    if (!jsonArray(output)) {
      throw new OutputError("OpenAI did not return compacted conversation state", "", 1);
    }

    const compact = [...output].reverse().find(
      item => jsonObject(item) && (item["type"] ?? null) === "compaction",
    ) ?? null;
    if (compact === null) {
      throw new OutputError("OpenAI compaction returned no compaction item", "", 1);
    }

    return {
      id: await this.createConversation(),
      input: [compact, ...inputItems(input)],
    };
  }

  private async call<U extends object>(shape: Shape<U>, input: unknown, opts: Send): Promise<U> {
    await this.initConversation();

    const retries = Math.max(0, Math.floor(opts.retries ?? 0));
    const attempts = retries + 1;
    const delay = Math.max(0, Math.floor(opts.retryDelayMs ?? 450));
    let currentInput = input;
    let raw = "";
    let last = "Structured output was unavailable";

    for (let attempt = 1; attempt <= attempts; attempt += 1) {
      const existingText = rec(opts.body["text"]) ? opts.body["text"] : {};
      const body: Dict = {
        ...opts.body,
        input: responseInput(currentInput),
        text: {
          ...existingText,
          format: {
            type: "json_schema",
            name: safeName(shape.name),
            ...(shape.description === undefined ? {} : { description: shape.description }),
            strict: shape.strict ?? true,
            schema: shape.schema,
          },
        },
      };

      if (opts.compaction === true && body["context_management"] === undefined) {
        body["context_management"] = [{ type: "compaction" }];
      }

      if (this.managedConversation && this.conversationId) {
        body["conversation"] = { id: this.conversationId };
      }

      let requestBody = body;
      let rolledId: string | null = null;
      let rolled = false;
      let value: JsonValue = null;

      while (true) {
        const response = await this.fetcher(`${this.base}/responses`, {
          method: "POST",
          headers: this.headersFor(),
          body: JSON.stringify(requestBody),
          ...(opts.signal === undefined ? {} : { signal: opts.signal }),
        });

        if (response.ok) {
          value = await responseJson(response);
          this.conversationId = rolledId ?? this.conversationId;
          break;
        }

        const errorBody = await response.text();
        if (
          rolled
          || opts.compaction !== true
          || !this.managedConversation
          || this.conversationId === null
          || !contextExceeded(response.status, errorBody)
        ) {
          throw new OpenAIError(response.status, errorBody);
        }
        try {
          const recovery = await this.rollover(currentInput, opts);
          requestBody = {
            ...body,
            input: recovery.input,
            conversation: { id: recovery.id },
          };
          rolledId = recovery.id;
          rolled = true;
        } catch {
          throw new OpenAIError(response.status, errorBody);
        }
      }

      this.responseUsage = usage(value);
      if (this.responseUsage !== null && opts.onUsage) {
        await opts.onUsage(this.responseUsage);
      }
      raw = text(value) ?? "";

      try {
        if (!raw) throw new Error("OpenAI returned no output text");
        const parsed: unknown = JSON.parse(raw);
        return shape.parse ? shape.parse(parsed) : parsed as U;
      } catch (error: unknown) {
        last = errorText(error);
        if (attempt >= attempts) break;

        const retry = opts.onRetry ?? null;
        if (retry === null) {
          await pause(delay + (attempt - 1) * 250);
          continue;
        }
        const next = await retry({
          attempt,
          maxAttempts: attempts,
          rawText: raw,
          error: last,
          input: currentInput,
        });
        // Preserve a deliberate null or falsy replacement.
        if (next !== undefined) currentInput = next;
        await pause(delay + (attempt - 1) * 250);
      }
    }

    throw new OutputError(
      `Could not parse the expected output after ${attempts} attempt${attempts === 1 ? "" : "s"}: ${last}`,
      raw,
      attempts,
    );
  }
}

export function openaiSchema<T extends object>(
  apiKey: string,
  schema: ShapeDef<T>,
  conversationId?: string,
  init?: Init,
): OpenAISchema<T> {
  return new OpenAISchema(apiKey, schema, conversationId, init);
}

export function shape<T extends object>(
  name: string,
  schema: Schema,
  parse?: Parse<T>,
): Shape<T> {
  return {
    name: safeName(name),
    schema,
    ...(parse === undefined ? {} : { parse }),
  };
}

export function object(
  properties: Record<string, Schema>,
  required: readonly string[] = Object.keys(properties),
): Schema {
  return {
    type: "object",
    additionalProperties: false,
    properties,
    required: [...required],
  };
}

export function string(values?: readonly string[]): Schema {
  return values ? { type: "string", enum: [...values] } : { type: "string" };
}

export function integer(): Schema {
  return { type: "integer" };
}

export function number(): Schema {
  return { type: "number" };
}

export function boolean(): Schema {
  return { type: "boolean" };
}

export function array(items: Schema, minItems = 0, maxItems?: number): Schema {
  return {
    type: "array",
    items,
    minItems,
    ...(maxItems === undefined ? {} : { maxItems }),
  };
}

export function nullable(item: Schema): Schema {
  return { anyOf: [item, { type: "null" }] };
}
