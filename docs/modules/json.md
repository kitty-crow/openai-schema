# JSON response boundary

`JsonValue` and `JsonObject` describe recursively validated JSON. `jsonArray` and `jsonObject` narrow a concrete value; `parseJson` validates native decoder output, and `responseJson` reads and validates a Fetch response body. Invalid JSON rejects rather than producing a fabricated result. These exports are internal to the package and its tests, not part of the public entry point.
