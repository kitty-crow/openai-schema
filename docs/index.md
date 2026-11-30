# OpenAI Schema documentation

[Responses client and schema builders](modules/openaiSchema.md) describe the request lifecycle and structured result contract. [Package entry point](modules/index.md) describes the supported imports.

Development: install locked dependencies with `npm ci`, then run `npm run ci` for type checks, mocked API tests and the package build. Tests need no API key. The published client uses Web Fetch and supports Node.js and Bun.

[JSON response validation](modules/json.md) covers the internal boundary shared by the client and test fixtures.
