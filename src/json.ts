// The native JSON decoder result is untrusted until this predicate verifies it is a non-array object.
//@cg-expect-error
function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export type JsonValue = string | number | boolean | null | JsonValue[] | JsonObject;
export interface JsonObject { [key: string]: JsonValue }

export function jsonArray(value: JsonValue): value is JsonValue[] {
  return Array.isArray(value);
}

export function jsonObject(value: JsonValue): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Validate the native decoder's output at the JSON boundary. */
// Validate every native decoded value recursively before exposing the concrete JSON type.
//@cg-expect-error
function decoded(value: unknown): JsonValue {
  if (value === null || typeof value === "string" || typeof value === "boolean" || typeof value === "number") return value;
  if (Array.isArray(value)) return value.map(decoded);
  if (!record(value)) throw new TypeError("Expected JSON value");
  // Every unknown object member is passed to the recursive runtime validator before constructing a concrete record.
  //@cg-expect-error
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, decoded(item)]));
}

export function parseJson(raw: string): JsonValue {
  // JSON.parse has an ambient any return; pass it immediately through recursive validation rather than asserting its type.
  //@cg-expect-error
  return decoded(JSON.parse(raw));
}

export async function responseJson(response: Response): Promise<JsonValue> {
  return parseJson(await response.text());
}

