# Responses client and schema builders

`OpenAISchema<T>` and `openaiSchema` accept an API key, a result shape, an optional conversation ID and transport settings. `send` uses the current shape; `run` queues a shape change and request atomically. `updateSchema` changes the current shape. `registerTool` stores host metadata without executing tools. Requests are serialised per instance. `id`, `lastUsage`, `isBusy` and `queued` expose conversation and request state.

`shape`, `object`, `string`, `integer`, `number`, `boolean`, `array` and `nullable` construct structured-output schema fragments. A caller-provided parser can validate the decoded output beyond the server's schema. `OpenAIError` carries HTTP failure details; `OutputError` describes malformed or missing results. Opt-in compaction can replace the conversation ID after context exhaustion. Network requests incur API costs; callers control model, reasoning and storage.
