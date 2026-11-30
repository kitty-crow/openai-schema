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
function decoded(value: unknown): JsonValue {
  if (value === null || typeof value === "string" || typeof value === "boolean" || typeof value === "number") return value;
  if (Array.isArray(value)) return value.map(decoded);
  if (!record(value)) throw new TypeError("Expected JSON value");
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, decoded(item)]));
}

export function parseJson(raw: string): JsonValue {
  return decoded(JSON.parse(raw));
}

export async function responseJson(response: Response): Promise<JsonValue> {
  return parseJson(await response.text());
}

