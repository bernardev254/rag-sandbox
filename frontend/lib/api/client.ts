import { toApiError } from "./errors";

const DEFAULT_API_URL = "http://localhost:8000";
const USER_ID_STORAGE_KEY = "rag-sandbox.devUserId";

export function getApiBaseUrl(): string {
  const raw = process.env.NEXT_PUBLIC_API_URL?.trim();
  return (raw || DEFAULT_API_URL).replace(/\/$/, "");
}

export function getStoredUserId(): string {
  if (typeof window === "undefined") return "local-admin";
  return window.localStorage.getItem(USER_ID_STORAGE_KEY)?.trim() || "local-admin";
}

export function setStoredUserId(userId: string): void {
  if (typeof window === "undefined") return;
  const normalized = userId.trim() || "local-admin";
  window.localStorage.setItem(USER_ID_STORAGE_KEY, normalized);
}

export type RequestOptions = {
  method?: "GET" | "POST" | "PATCH" | "PUT" | "DELETE";
  body?: unknown;
  userId?: string;
  headers?: HeadersInit;
  signal?: AbortSignal;
  cache?: RequestCache;
};

export async function apiRequest<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const url = `${getApiBaseUrl()}${path.startsWith("/") ? path : `/${path}`}`;
  const headers = new Headers(options.headers);
  const userId = options.userId?.trim() || getStoredUserId();
  if (userId) headers.set("X-User-ID", userId);

  let body: BodyInit | undefined;
  if (options.body !== undefined) {
    if (options.body instanceof FormData) {
      body = options.body;
    } else {
      headers.set("Content-Type", "application/json");
      body = JSON.stringify(options.body);
    }
  }

  const response = await fetch(url, {
    method: options.method ?? "GET",
    headers,
    body,
    signal: options.signal,
    cache: options.cache ?? "no-store",
  });

  if (!response.ok) {
    throw await toApiError(response);
  }

  if (response.status === 204) return undefined as T;
  const contentType = response.headers.get("content-type") ?? "";
  if (!contentType.includes("application/json")) {
    return (await response.text()) as T;
  }
  return (await response.json()) as T;
}
