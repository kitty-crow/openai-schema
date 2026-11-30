# Package entry point

`src/index.ts` re-exports the public API from [openaiSchema.ts](openaiSchema.md). Import `OpenAISchema`, `openaiSchema`, `shape`, `object`, `string`, `integer`, `number`, `boolean`, `array` and `nullable` from `openai-schema`. Types describe request options, callbacks, schemas and usage. Importing the entry point does not start requests or create conversations.
