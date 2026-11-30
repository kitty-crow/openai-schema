import { jsonArray, jsonObject, parseJson, responseJson, type JsonValue } from "./json.js";

// The public option dictionary accepts future API fields and arbitrary JSON-serialisable caller values; serialization or explicit checks consume them.
//@cg-expect-error
export type Dict = Record<string, unknown>;
export type Schema = Dict;
// The injectable transport must retain the standard Fetch signature, whose init argument may be omitted.
//@cg-expect-error
export type Fetch = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;
// A caller validator must accept untrusted decoded output and narrow it to T rather than assert its type.
//@cg-expect-error
export type Parse<T> = (value: unknown) => T;

export interface Shape<T extends object> {
  readonly name: string;
  readonly schema: Schema;
  // Existing callers may omit a custom parser and rely on the server schema; omission is part of the public shape contract.
  //@cg-expect-error
  readonly parse?: Parse<T>;
  // An omitted schema description is meaningful: the request must not invent a description.
  //@cg-expect-error
  readonly description?: string;
  // Strict output defaults to true only when the caller omits this option; explicit false remains supported.
  //@cg-expect-error
  readonly strict?: boolean;
}

export type ShapeDef<T extends object> = Shape<T> | Schema;

export interface Retry {
  readonly attempt: number;
  readonly maxAttempts: number;
  readonly rawText: string;
  readonly error: string;
  // Retry callbacks receive the original caller input before normalisation, including arbitrary JSON-serialisable values.
  //@cg-expect-error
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
  // Cancellation is optional in the public request options and normalised to null internally.
  //@cg-expect-error
  readonly signal?: AbortSignal;
  // Omitted retry count uses the documented zero-retry default.
  //@cg-expect-error
  readonly retries?: number;
  // Omitted retry delay uses the documented default; zero remains a valid explicit value.
  //@cg-expect-error
  readonly retryDelayMs?: number;
  // Compaction is opt-in; an absent option must preserve the original request shape.
  //@cg-expect-error
  readonly compaction?: boolean;
  // Retry hooks are optional and may return any serialisable replacement, including null, or no replacement; normalisation validates before sending.
  //@cg-expect-error
  readonly onRetry?: (info: Retry) => unknown | void | Promise<unknown | void>;
  // Usage observation is optional; the callback return is deliberately ignored.
  //@cg-expect-error
  readonly onUsage?: (usage: Usage) => void;
}

// Tool handlers are host metadata, not executed by this wrapper; their host-defined return type is intentionally unrestricted.
//@cg-expect-error
export type ToolFn = (params: Dict) => unknown | Promise<unknown>;

export interface Tool {
  readonly name: string;
  readonly description: string;
  readonly parameters: Schema;
  readonly handler: string | ToolFn;
}

export interface Init {
  // The transport override may be omitted to use global Fetch.
  //@cg-expect-error
  readonly fetch?: Fetch;
  // The endpoint override may be omitted to use the standard API base.
  //@cg-expect-error
  readonly base?: string;
  // Additional headers may be omitted; internal storage uses a concrete empty record.
  //@cg-expect-error
  readonly headers?: Readonly<Record<string, string>>;
  // Managed conversation mode defaults to true; an explicit false opts out.
  //@cg-expect-error
  readonly conversation?: boolean;
  // The default schema name applies when this caller option is omitted.
  //@cg-expect-error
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

// This type predicate is the checked boundary for arbitrary caller-supplied request fields.
//@cg-expect-error
function rec(value: unknown): value is Dict {
  return typeof value === "object" && value !== null;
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

function isShape<T extends object>(def: ShapeDef<T>): def is Shape<T> {
  // Validate the caller's structural shape discriminators before treating the dictionary as a typed shape.
  //@cg-expect-error
  if (!rec(def) || typeof def["name"] !== "string" || !rec(def["schema"])) return false;
  // Check the optional caller-supplied parser with typeof before accepting the shape.
  //@cg-expect-error
  const parse = def["parse"];
  // Validate the unknown caller-supplied description before accepting the shape.
  //@cg-expect-error
  const description = def["description"];
  // Validate the unknown caller-supplied strict flag before accepting the shape.
  //@cg-expect-error
  const strict = def["strict"];
  if (typeof parse !== "undefined" && typeof parse !== "function") throw new TypeError("Invalid shape parser");
  if (typeof description !== "undefined" && typeof description !== "string") throw new TypeError("Invalid shape description");
  if (typeof strict !== "undefined" && typeof strict !== "boolean") throw new TypeError("Invalid shape strict flag");
  return true;
}

function asShape<T extends object>(def: ShapeDef<T>, name = "DynamicSchema"): Shape<T> {
  return isShape(def) ? def : { name: safeName(name), schema: def };
}

// JavaScript can throw any value; this helper narrows Error or converts the rejection to diagnostic text.
//@cg-expect-error
function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

type RequestInput = string | JsonValue[];

// Accept the public serialisable-input contract at this boundary; stringify and validate arrays before constructing the request.
//@cg-expect-error
function responseInput(value: unknown): RequestInput {
  if (typeof value === "string") return value;

  try {
    const encoded = JSON.stringify(value);
    if (typeof encoded !== "string") throw new TypeError();
    if (!Array.isArray(value)) return encoded;
    const items = parseJson(encoded);
    if (!jsonArray(items)) throw new TypeError();
    return items;
  } catch {
    throw new TypeError(
      "OpenAI input must be a string, an array of input items, or JSON-serialisable",
    );
  }
}

function inputItems(input: RequestInput): JsonValue[] {
  return typeof input === "string" ? [{ role: "user", content: input }] : input;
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
    conversationId: string | null = null,
    init: Init = {},
  ) {
    this.apiKey = apiKey;
    this.fetcher = init.fetch ?? globalThis.fetch.bind(globalThis);
    this.base = (init.base ?? "https://api.openai.com/v1").replace(/\/+$/u, "");
    this.headers = init.headers ?? {};
    this.managedConversation = init.conversation ?? true;
    this.conversationId = conversationId ?? null;
    this.current = asShape(schema, init.name ?? "DynamicSchema") as Shape<object>;
  }

  public get key(): string {
    return this.apiKey;
  }

  // The public getter historically returns undefined before a conversation has been created or in stateless mode.
  //@cg-expect-error
  public get id(): string | undefined {
    // Translate internal null to the documented absent conversation ID without changing callers' checks.
    //@cg-expect-error
    return this.conversationId ?? undefined;
  }

  // The public getter returns undefined when no usage record is available.
  //@cg-expect-error
  public get lastUsage(): Usage | undefined {
    // Translate internal null to the established absent-usage contract.
    //@cg-expect-error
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
      // The same mutable instance has just adopted U's shape in the serial queue; the generic transition cannot be expressed by TypeScript without this assertion.
      //@cg-expect-error
      return this as unknown as OpenAISchema<U>;
    });
  }

  public async registerTool(tool: Tool): Promise<void> {
    await this.push(async () => {
      this.tools = { ...this.tools, [tool.name]: tool };
    });
  }

  // The public send method accepts arbitrary JSON-serialisable values; responseInput checks them before a request.
  //@cg-expect-error
  public async send(input: unknown, opts: Send): Promise<T> {
    return this.push(() => this.call(this.current as Shape<T>, input, opts));
  }

  public async run<U extends object>(
    schema: ShapeDef<U>,
    // The atomic run method accepts the same serialisable caller input as send.
    //@cg-expect-error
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

  private async rollover(input: RequestInput, opts: Send): Promise<{ id: string; input: JsonValue[] }> {
    const oldId = this.conversationId;
    if (!this.managedConversation || oldId === null) {
      throw new OutputError("Managed conversation rollover is unavailable", "", 1);
    }

    const signal = opts.signal ?? null;
    const items = sinceCompaction(await this.conversationItems(oldId, signal));
    const value = await this.requestCompaction(items, opts, signal);
    await this.recordUsage(value, opts.onUsage ?? null);
    const compact = this.compactionItem(value);

    return {
      id: await this.createConversation(),
      input: [compact, ...inputItems(input)],
    };
  }

  private async requestCompaction(items: JsonValue[], opts: Send, signal: AbortSignal | null): Promise<JsonValue> {
    const compactBody: Dict = {
      model: opts.body.model,
      input: items,
    };
    // Narrow the caller-supplied dictionary field before copying optional compaction instructions.
    //@cg-expect-error
    if (typeof opts.body["instructions"] === "string") {
      compactBody["instructions"] = opts.body["instructions"];
    }

    const response = await this.fetcher(`${this.base}/responses/compact`, {
      method: "POST",
      headers: this.headersFor(),
      body: JSON.stringify(compactBody),
      ...(signal === null ? {} : { signal }),
    });
    if (!response.ok) throw new OpenAIError(response.status, await response.text());
    return responseJson(response);
  }

  private compactionItem(value: JsonValue): JsonValue {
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
    return compact;
  }

  private async recordUsage(value: JsonValue, notify: ((usage: Usage) => void) | null): Promise<void> {
    this.responseUsage = usage(value);
    if (this.responseUsage === null || notify === null) return;
    await notify(this.responseUsage);
  }

  // The request lifecycle owns validation of the arbitrary caller input, retaining the original for retry callbacks.
  //@cg-expect-error
  private async call<U extends object>(shape: Shape<U>, input: unknown, opts: Send): Promise<U> {
    await this.initConversation();

    const signal = opts.signal ?? null;
    const compaction = opts.compaction ?? false;
    const description = shape.description ?? null;
    const parse = shape.parse ?? null;
    const retries = Math.max(0, Math.floor(opts.retries ?? 0));
    const attempts = retries + 1;
    const delay = Math.max(0, Math.floor(opts.retryDelayMs ?? 450));
    // Preserve the original caller value for retry hooks; every attempted request normalises it before constructing the wire body.
    //@cg-expect-error
    let currentInput = input;
    let raw = "";
    let last = "Structured output was unavailable";

    for (let attempt = 1; attempt <= attempts; attempt += 1) {
      const normalised = responseInput(currentInput);
      // Only a checked object is spread into caller text options; the schema format is replaced by the wrapper.
      //@cg-expect-error
      const existingText = rec(opts.body["text"]) ? opts.body["text"] : {};
      const body: Dict = {
        ...opts.body,
        input: normalised,
        text: {
          ...existingText,
          format: {
            type: "json_schema",
            name: safeName(shape.name),
            ...(description === null ? {} : { description }),
            strict: shape.strict ?? true,
            schema: shape.schema,
          },
        },
      };

      // Distinguish an absent or explicitly undefined caller field from a caller-provided compaction configuration.
      //@cg-expect-error
      if (compaction && typeof body["context_management"] === "undefined") {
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
          ...(signal === null ? {} : { signal }),
        });

        if (response.ok) {
          value = await responseJson(response);
          this.conversationId = rolledId ?? this.conversationId;
          break;
        }

        const errorBody = await response.text();
        if (
          rolled
          || !compaction
          || !this.managedConversation
          || this.conversationId === null
          || !contextExceeded(response.status, errorBody)
        ) {
          throw new OpenAIError(response.status, errorBody);
        }
        try {
          const recovery = await this.rollover(normalised, opts);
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

      await this.recordUsage(value, opts.onUsage ?? null);
      raw = text(value) ?? "";

      try {
        if (!raw) throw new Error("OpenAI returned no output text");
        const parsed = parseJson(raw);
        return parse === null ? parsed as U : parse(parsed);
      } catch (error) {
        // Pass an arbitrary JavaScript rejection to the checked error formatter rather than asserting it is an Error.
        //@cg-expect-error
        last = errorText(error);
        if (attempt >= attempts) break;

        const retry = opts.onRetry ?? null;
        if (retry === null) {
          await pause(delay + (attempt - 1) * 250);
          continue;
        }
        // A retry callback may return any serialisable replacement or no value; the next request validates it.
        //@cg-expect-error
        const next = await retry({
          attempt,
          maxAttempts: attempts,
          rawText: raw,
          error: last,
          // The retry callback receives the original caller value, not a fabricated concrete type.
          //@cg-expect-error
          input: currentInput,
        });
        // Preserve a deliberate null or falsy replacement.
        if (typeof next !== "undefined") currentInput = next;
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
  conversationId: string | null = null,
  init: Init = {},
): OpenAISchema<T> {
  return new OpenAISchema(apiKey, schema, conversationId, init);
}

export function shape<T extends object>(
  name: string,
  schema: Schema,
  parse: Parse<T> | null = null,
): Shape<T> {
  return {
    name: safeName(name),
    schema,
    ...(parse === null ? {} : { parse }),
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

export function string(values: readonly string[] | null = null): Schema {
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

export function array(items: Schema, minItems = 0, maxItems: number | null = null): Schema {
  return {
    type: "array",
    items,
    minItems,
    ...(maxItems === null ? {} : { maxItems }),
  };
}

export function nullable(item: Schema): Schema {
  return { anyOf: [item, { type: "null" }] };
}
