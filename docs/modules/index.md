# Package entry point

`src/index.ts` re-exports the public API from [openaiSchema.ts](openaiSchema.md). Import `OpenAISchema`, `openaiSchema`, `shape`, `object`, `string`, `integer`, `number`, `boolean`, `array` and `nullable` from `openai-schema`. Types describe request options, callbacks, schemas and usage. Importing the entry point does not start requests or create conversations.

Public types: `Dict` and `Schema` represent caller-supplied configuration and schema fragments; `Fetch` is the Web Fetch-compatible transport and `Parse` is a caller validator. `Shape` and `ShapeDef` describe the expected result; `Retry` and `Usage` carry callback metadata. `Send` controls request settings, `ToolFn` and `Tool` describe host tools, and `Init` controls the client transport and conversation.

`OpenAIError` reports unsuccessful HTTP responses and `OutputError` reports malformed output.
