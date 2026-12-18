import type { ApiErrorBody } from "./types";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: unknown;
  readonly requestId: string | null;

  constructor(input: {
    status: number;
    code: string;
    message: string;
    details?: unknown;
    requestId?: string | null;
  }) {
    super(input.message);
    this.name = "ApiError";
    this.status = input.status;
    this.code = input.code;
    this.details = input.details;
    this.requestId = input.requestId ?? null;
  }
}

export function isApiError(error: unknown): error is ApiError {
  return error instanceof ApiError;
}

export async function toApiError(response: Response): Promise<ApiError> {
  let body: ApiErrorBody | null = null;
  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) {
    body = (await response.json().catch(() => null)) as ApiErrorBody | null;
  } else {
    const text = await response.text().catch(() => "");
    if (text) body = { error: { message: text } };
  }

  const code = body?.error?.code ?? fallbackCode(response.status);
  const message =
    body?.error?.message ?? fallbackMessage(response.status);
  return new ApiError({
    status: response.status,
    code,
    message,
    details: body?.error?.details,
    requestId: body?.error?.request_id ?? null,
  });
}

function fallbackCode(status: number): string {
  if (status === 401) return "unauthorized";
  if (status === 404) return "not_found";
  if (status === 409) return "conflict";
  if (status === 422) return "validation_error";
  if (status === 503) return "service_unavailable";
  return "http_error";
}

function fallbackMessage(status: number): string {
  if (status === 401) return "Authentication is required.";
  if (status === 404) return "The requested resource was not found.";
  if (status === 409) return "The request conflicts with the current state.";
  if (status === 422) return "The request was invalid.";
  if (status === 503) return "The service is temporarily unavailable.";
  return "The request failed.";
}
