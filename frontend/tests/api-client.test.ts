import { afterEach, describe, expect, it, vi } from "vitest";
import { apiRequest, getApiBaseUrl } from "@/lib/api/client";
import { createSandboxExperiment, listSandboxExperiments } from "@/lib/api/sandbox-rag";
import { ApiError, isApiError, toApiError } from "@/lib/api/errors";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

describe("api client", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    delete process.env.NEXT_PUBLIC_API_URL;
  });

  it("defaults to localhost:8000 and strips trailing slashes", () => {
    process.env.NEXT_PUBLIC_API_URL = "http://example.test/";
    expect(getApiBaseUrl()).toBe("http://example.test");
  });

  it("sends the dev identity header and returns parsed JSON", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ ok: true }));
    vi.stubGlobal("fetch", fetchMock);

    const result = await apiRequest<{ ok: boolean }>("/api/v1/health", {
      userId: "local-admin",
    });

    expect(result).toEqual({ ok: true });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("http://localhost:8000/api/v1/health");
    const headers = init.headers as Headers;
    expect(headers.get("X-User-ID")).toBe("local-admin");
    expect(init.method).toBe("GET");
  });

  it("serializes JSON request bodies", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ id: "exp-1" }, 201));
    vi.stubGlobal("fetch", fetchMock);

    await apiRequest("/api/v1/sandbox/rag/experiments", {
      method: "POST",
      body: { name: "Baseline" },
      userId: "local-admin",
    });

    const [, init] = fetchMock.mock.calls[0];
    const headers = init.headers as Headers;
    expect(headers.get("Content-Type")).toBe("application/json");
    expect(init.body).toBe(JSON.stringify({ name: "Baseline" }));
  });

  it("returns undefined for 204 responses", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 204 })));
    await expect(apiRequest("/api/v1/x", { userId: "u" })).resolves.toBeUndefined();
  });

  it("calls sandbox experiment endpoints with the expected paths", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse([]))
      .mockResolvedValueOnce(jsonResponse({ id: "exp-1" }, 201));
    vi.stubGlobal("fetch", fetchMock);

    await listSandboxExperiments("local-admin");
    await createSandboxExperiment({ name: "Baseline" }, "local-admin");

    expect(fetchMock.mock.calls[0][0]).toBe(
      "http://localhost:8000/api/v1/sandbox/rag/experiments",
    );
    expect((fetchMock.mock.calls[0][1] as RequestInit).method).toBe("GET");
    expect(fetchMock.mock.calls[1][0]).toBe(
      "http://localhost:8000/api/v1/sandbox/rag/experiments",
    );
    expect((fetchMock.mock.calls[1][1] as RequestInit).method).toBe("POST");
  });

  it("throws a normalized ApiError from the backend error envelope", async () => {
    const errorBody = {
      error: {
        code: "not_found",
        message: "Sandbox experiment not found",
        details: { experiment_id: "missing" },
        request_id: "req-42",
      },
    };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse(errorBody, 404)));

    try {
      await apiRequest("/api/v1/sandbox/rag/experiments/missing", { userId: "u" });
      throw new Error("expected apiRequest to reject");
    } catch (error) {
      expect(isApiError(error)).toBe(true);
      const apiError = error as ApiError;
      expect(apiError.status).toBe(404);
      expect(apiError.code).toBe("not_found");
      expect(apiError.message).toBe("Sandbox experiment not found");
      expect(apiError.requestId).toBe("req-42");
      expect(apiError.details).toEqual({ experiment_id: "missing" });
    }
  });
});

describe("error normalization", () => {
  it("falls back to status-based codes when the envelope is absent", async () => {
    const response = new Response("gateway down", { status: 503 });
    const error = await toApiError(response);
    expect(error.status).toBe(503);
    expect(error.code).toBe("service_unavailable");
    expect(error.message).toBe("gateway down");
  });

  it("uses a generic message when the fallback body is empty", async () => {
    const error = await toApiError(new Response(null, { status: 503 }));
    expect(error.code).toBe("service_unavailable");
    expect(error.message).toContain("temporarily unavailable");
  });

  it("handles empty error bodies", async () => {
    const error = await toApiError(new Response(null, { status: 409 }));
    expect(error.code).toBe("conflict");
    expect(error.message.length).toBeGreaterThan(0);
  });
});
