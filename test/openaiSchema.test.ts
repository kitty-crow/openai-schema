import assert from "node:assert/strict";
import test from "node:test";
import {
  OpenAISchema,
  array,
  object,
  shape,
  string,
  type Fetch,
  type Usage,
} from "../src/openaiSchema.js";

import { jsonObject, parseJson, type JsonObject, type JsonValue } from "../src/json.js";

type Out = { text: string };
type Next = { items: string[] };

function response(value: JsonValue, status = 200): Response {
  return new Response(typeof value === "string" ? value : JSON.stringify(value), {
    status,
    headers: { "content-type": "application/json" },
  });
}

function required<T>(value: T | null): T {
  if (value === null) throw new Error("Missing expected request or response");
  return value;
}

function requireObject(value: JsonValue): JsonObject {
  if (!jsonObject(value)) throw new Error("Expected JSON object");
  return value;
}

async function requestBody(init: RequestInit): Promise<JsonObject> {
  const request = new Request("https://fixture.invalid", init);
  return requireObject(parseJson(await request.text()));
}

const out = shape<Out>("out", object({ text: string() }));
const next = shape<Next>("next", object({ items: array(string(), 2, 2) }));

test("creates and reuses a managed conversation", async () => {
  const calls: Array<{ url: string; body: JsonObject }> = [];
  const fetcher: Fetch = async (input, init: RequestInit = {}) => {
    const url = String(input);
    const body = await requestBody(init);
    calls.push({ url, body });
    if (url.endsWith("/conversations")) return response({ id: "conv_1" });
    return response({ output_text: JSON.stringify({ text: "hello" }) });
  };

  const client = new OpenAISchema("secret", out, null, { fetch: fetcher });
  const value = await client.send([{ role: "user", content: "hi" }], {
    body: { model: "model-a", store: false },
  });

  assert.deepEqual(value, { text: "hello" });
  assert.equal(client.id ?? null, "conv_1");
  assert.equal(calls.length, 2);
  assert.deepEqual(required(calls[1] ?? null).body.conversation ?? null, { id: "conv_1" });
  assert.equal(jsonObject(requireObject(required(calls[1] ?? null).body.text ?? null).format ?? null), true);
});

test("can remain stateless and leaves model settings to the caller", async () => {
  const calls: JsonObject[] = [];
  const fetcher: Fetch = async (_input, init: RequestInit = {}) => {
    calls.push(await requestBody(init));
    return response({ output: [{ content: [{ text: JSON.stringify({ text: "ok" }) }] }] });
  };

  const client = new OpenAISchema("secret", out, null, {
    fetch: fetcher,
    conversation: false,
  });
  const value = await client.send("prompt", {
    body: {
      model: "model-b",
      reasoning: { effort: "low" },
      max_output_tokens: 40,
      store: false,
    },
  });

  assert.equal(value.text, "ok");
  assert.equal(calls.length, 1);
  assert.equal(required(calls[0] ?? null).model ?? null, "model-b");
  assert.equal("conversation" in required(calls[0] ?? null), false);
});

test("compaction is request-level opt-in and false preserves legacy requests", async () => {
  const calls: JsonObject[] = [];
  const fetcher: Fetch = async (_input, init: RequestInit = {}) => {
    calls.push(await requestBody(init));
    return response({ output_text: JSON.stringify({ text: "ok" }) });
  };

  const client = new OpenAISchema("secret", out, null, {
    fetch: fetcher,
    conversation: false,
  });

  await client.send("legacy", { body: { model: "model-b" } });
  await client.send("explicit-off", { body: { model: "model-b" }, compaction: false });
  await client.send("on", { body: { model: "model-b" }, compaction: true });
  await client.send("caller-configured", {
    body: {
      model: "model-b",
      context_management: [{ type: "compaction", compact_threshold: 1234 }],
    },
    compaction: true,
  });

  assert.equal("context_management" in required(calls[0] ?? null), false);
  assert.equal("context_management" in required(calls[1] ?? null), false);
  assert.deepEqual(required(calls[2] ?? null).context_management ?? null, [{ type: "compaction" }]);
  assert.deepEqual(required(calls[3] ?? null).context_management ?? null, [{ type: "compaction", compact_threshold: 1234 }]);
});

test("exposes usage from every Responses API result", async () => {
  const seen: Usage[] = [];
  let count = 0;
  const fetcher: Fetch = async () => {
    count += 1;
    return count === 1
      ? response({
          output_text: "not json",
          usage: {
            input_tokens: 100,
            output_tokens: 5,
            total_tokens: 105,
            input_tokens_details: { cached_tokens: 80 },
            output_tokens_details: { reasoning_tokens: 2 },
          },
        })
      : response({
          output_text: JSON.stringify({ text: "fixed" }),
          usage: {
            input_tokens: 120,
            output_tokens: 8,
            total_tokens: 128,
          },
        });
  };

  const client = new OpenAISchema("secret", out, null, {
    fetch: fetcher,
    conversation: false,
  });
  const value = await client.send("prompt", {
    body: { model: "model-b" },
    retries: 1,
    retryDelayMs: 0,
    onUsage: stats => seen.push(stats),
  });

  assert.equal(value.text, "fixed");
  assert.deepEqual(seen, [
    {
      inputTokens: 100,
      outputTokens: 5,
      totalTokens: 105,
      cachedTokens: 80,
      reasoningTokens: 2,
    },
    {
      inputTokens: 120,
      outputTokens: 8,
      totalTokens: 128,
      cachedTokens: 0,
      reasoningTokens: 0,
    },
  ]);
  assert.deepEqual(client.lastUsage ?? null, required(seen[1] ?? null));
});

test("rolls over a managed conversation after a genuine context-window failure", async () => {
  const calls: Array<{ url: string; method: string; body: JsonObject | null }> = [];
  let responseCalls = 0;
  const fetcher: Fetch = async (input, init: RequestInit = {}) => {
    const url = String(input);
    const method = init.method ?? "GET";
    calls.push({ url, method, body: method === "POST" ? await requestBody(init) : null });

    if (url.includes("/conversations/conv_old/items?")) {
      return response({
        object: "list",
        data: [
          { type: "message", role: "user", content: "old question" },
          { type: "message", role: "assistant", content: [{ type: "output_text", text: "old answer" }] },
        ],
        first_id: "item_1",
        last_id: "item_2",
        has_more: false,
      });
    }
    if (url.endsWith("/responses/compact")) {
      return response({
        id: "cmp_1",
        object: "response.compaction",
        output: [
          { type: "message", role: "user", content: "old question" },
          { type: "compaction", id: "cmp_item", encrypted_content: "opaque" },
        ],
        usage: { input_tokens: 400, output_tokens: 20, total_tokens: 420 },
      });
    }
    if (url.endsWith("/conversations")) return response({ id: "conv_new" });
    if (!url.endsWith("/responses")) return response({ error: { message: "unexpected" } }, 500);
    responseCalls += 1;
    if (responseCalls === 1) {
      return response({
        error: {
          code: "context_length_exceeded",
          message: "Maximum context length exceeded",
        },
      }, 400);
    }
    return response({
      id: "resp_new",
      output_text: JSON.stringify({ text: "recovered" }),
      usage: { input_tokens: 90, output_tokens: 5, total_tokens: 95 },
    });
  };

  const seen: Usage[] = [];
  const client = new OpenAISchema("secret", out, "conv_old", { fetch: fetcher });
  const value = await client.send("new turn", {
    body: { model: "model-a", instructions: "Keep continuity." },
    compaction: true,
    onUsage: stats => seen.push(stats),
  });

  assert.equal(value.text, "recovered");
  assert.equal(client.id ?? null, "conv_new");
  assert.deepEqual(seen, [
    { inputTokens: 400, outputTokens: 20, totalTokens: 420, cachedTokens: 0, reasoningTokens: 0 },
    { inputTokens: 90, outputTokens: 5, totalTokens: 95, cachedTokens: 0, reasoningTokens: 0 },
  ]);

  const compact = required(calls.find(call => call.url.endsWith("/responses/compact")) ?? null);
  assert.equal(required(compact.body).model ?? null, "model-a");
  assert.equal(required(compact.body).instructions ?? null, "Keep continuity.");

  const retried = required(calls.filter(call => call.url.endsWith("/responses"))[1] ?? null);
  assert.deepEqual(required(retried.body).conversation ?? null, { id: "conv_new" });
  assert.deepEqual(required(retried.body).input ?? null, [
    { type: "compaction", id: "cmp_item", encrypted_content: "opaque" },
    { role: "user", content: "new turn" },
  ]);
});

test("does not rollover on unrelated HTTP 400 errors", async () => {
  const urls: string[] = [];
  const fetcher: Fetch = async (input) => {
    urls.push(String(input));
    return response({ error: { code: "invalid_request_error", message: "Schema is invalid" } }, 400);
  };

  const client = new OpenAISchema("secret", out, "conv_old", { fetch: fetcher });
  await assert.rejects(client.send("prompt", { body: { model: "model-a" }, compaction: true }), Error);
  assert.equal(urls.length, 1);
  assert.equal(required(urls[0] ?? null).endsWith("/responses"), true);
  assert.equal(client.id ?? null, "conv_old");
});

test("normalises generic input for the Responses API", async () => {
  const inputs: JsonValue[] = [];
  const fetcher: Fetch = async (_input, init: RequestInit = {}) => {
    const body = await requestBody(init);
    inputs.push(body.input ?? null);
    return response({ output_text: JSON.stringify({ text: "ok" }) });
  };

  const client = new OpenAISchema("secret", out, null, {
    fetch: fetcher,
    conversation: false,
  });

  await client.send({ topic: "astrology", count: 2 }, { body: { model: "model-b" } });
  await client.send([{ role: "user", content: "hello" }], { body: { model: "model-b" } });
  await client.send(42, { body: { model: "model-b" } });

  assert.deepEqual(inputs, [
    JSON.stringify({ topic: "astrology", count: 2 }),
    [{ role: "user", content: "hello" }],
    "42",
  ]);
});

test("rejects input that cannot be represented by the Responses API", async () => {
  let calls = 0;
  const fetcher: Fetch = async () => {
    calls += 1;
    return response({ output_text: JSON.stringify({ text: "unreachable" }) });
  };

  const client = new OpenAISchema("secret", out, null, {
    fetch: fetcher,
    conversation: false,
  });

  const circular: { self: object | null } = { self: null };
  circular.self = circular;

  await assert.rejects(client.send(circular, { body: { model: "model-b" } }), {
    name: "TypeError",
    message: "OpenAI input must be a string, an array of input items, or JSON-serialisable",
  });
  assert.equal(calls, 0);
});

test("mutates T with updateSchema", async () => {
  const fetcher: Fetch = async () => response({ output_text: JSON.stringify({ items: ["a", "b"] }) });
  const client = new OpenAISchema("secret", out, null, { fetch: fetcher, conversation: false });
  const changed = await client.updateSchema(next);
  const value = await changed.send("prompt", { body: { model: "model-c" } });
  assert.deepEqual(value, { items: ["a", "b"] });
});

test("run changes schema and request atomically", async () => {
  const names: string[] = [];
  const fetcher: Fetch = async (_input, init: RequestInit = {}) => {
    const body = await requestBody(init);
    const format = requireObject(requireObject(body.text ?? null).format ?? null);
    const name = String(format.name ?? null);
    names.push(name);
    await new Promise<void>(resolve => setTimeout(resolve, name === "first" ? 20 : 0));
    return response({
      output_text: name === "first"
        ? JSON.stringify({ text: "one" })
        : JSON.stringify({ items: ["two", "three"] }),
    });
  };

  const client = new OpenAISchema("secret", out, null, { fetch: fetcher, conversation: false });
  const first = shape<Out>("first", object({ text: string() }));
  const second = shape<Next>("second", object({ items: array(string(), 2, 2) }));

  const [a, b] = await Promise.all([
    client.run(first, "a", { body: { model: "model-d" } }),
    client.run(second, "b", { body: { model: "model-d" } }),
  ]);

  assert.deepEqual(a, { text: "one" });
  assert.deepEqual(b, { items: ["two", "three"] });
  assert.deepEqual(names, ["first", "second"]);
});

test("retries parsing and normalises generic input replacement", async () => {
  let count = 0;
  const inputs: JsonValue[] = [];
  const fetcher: Fetch = async (_input, init: RequestInit = {}) => {
    const body = await requestBody(init);
    inputs.push(body.input ?? null);
    count += 1;
    return count === 1
      ? response({ output_text: "not json" })
      : response({ output_text: JSON.stringify({ text: "fixed" }) });
  };

  const client = new OpenAISchema("secret", out, null, { fetch: fetcher, conversation: false });
  const value = await client.send({ attempt: "first" }, {
    body: { model: "model-e" },
    retries: 1,
    retryDelayMs: 0,
    onRetry: () => ({ attempt: "second" }),
  });

  assert.equal(value.text, "fixed");
  assert.deepEqual(inputs, [
    JSON.stringify({ attempt: "first" }),
    JSON.stringify({ attempt: "second" }),
  ]);
});

test("preserves a null retry replacement and missing usage contract", async () => {
  const bodies: JsonObject[] = [];
  const fetcher: Fetch = async (_input, init: RequestInit = {}) => {
    bodies.push(await requestBody(init));
    return response({ output_text: bodies.length === 1 ? "invalid" : JSON.stringify({ text: "ok" }) });
  };
  const client = new OpenAISchema("secret", out, null, { fetch: fetcher, conversation: false });
  const result = await client.send("first", { body: { model: "model-a" }, retries: 1, retryDelayMs: 0, onRetry: () => null });
  assert.equal(result.text, "ok");
  assert.equal(required(bodies[1] ?? null).input ?? null, "null");
  // Assert the exact legacy absence contract instead of normalising it away in this regression.
  //@cg-expect-error
  assert.equal(typeof client.lastUsage, "undefined");
});

test("validates input array serialisation before sending and preserves JSON values", async () => {
  const bodies: JsonObject[] = [];
  const fetcher: Fetch = async (_input, init: RequestInit = {}) => {
    bodies.push(await requestBody(init));
    return response({ output_text: JSON.stringify({ text: "ok" }) });
  };
  const client = new OpenAISchema("secret", out, null, { fetch: fetcher, conversation: false });
  const input = [{ role: "user", content: "hello" }, null, 42];
  await client.send(input, { body: { model: "model-a" } });
  assert.deepEqual(required(bodies[0] ?? null).input ?? null, input);
  const circular: object[] = [];
  circular.push(circular);
  await assert.rejects(client.send(circular, { body: { model: "model-a" } }), {
    name: "TypeError",
    message: "OpenAI input must be a string, an array of input items, or JSON-serialisable",
  });
  assert.equal(bodies.length, 1);
});
