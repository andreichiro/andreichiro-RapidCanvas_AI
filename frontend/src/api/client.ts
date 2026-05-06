export type Bullet = {
  text: string;
  source_ids: string[];
};

export type Source = {
  id: string;
  title: string;
  url: string;
  type: "thread" | "bluesky" | "web" | "image";
  snippet: string;
  quality_score?: number | null;
  quality_reasons?: string[];
  citation_eligible?: boolean | null;
};

export type Trace = {
  request_id?: string | null;
  provider?: string | null;
  vector_store_backend?: string | null;
  category: string;
  queries: string[];
  warnings: string[];
  latency_ms: number;
  trust_score: number;
  fallback_mode: "none" | "partial" | "abstain" | "safe_summary";
  guardrail_flags: string[];
  adapter_mode: "none" | "deterministic_fallback";
  adapter_notes: string[];
  source_quality?: Array<Record<string, unknown>>;
  image_status?: Array<Record<string, unknown>>;
  live_quality_notes?: string[];
};

export type ExplainResponse = {
  post: {
    url: string;
    author: string;
    text: string;
    created_at: string;
  };
  bullets: Bullet[];
  sources: Source[];
  trace: Trace;
};

export type ProviderInfo = {
  name: string;
  configured: boolean;
  skipped_reason: string | null;
  runnable: boolean;
  default_model: string | null;
  comparison_status: "ran" | "skipped" | "configured_not_run" | null;
};

export type ExplainRequest = {
  post_url: string;
  provider: string;
  include_trace: boolean;
  api_key?: string;
};

type ApiErrorPayload = {
  detail?: string | { message?: string } | Array<{ msg?: string; message?: string }>;
};

class ApiHttpError extends Error {}

const LOCAL_BACKEND_BASE_URL = "http://127.0.0.1:8000";

function configuredApiBaseUrl(): string | null {
  const env = import.meta.env as { VITE_API_BASE_URL?: string };
  const configured = env.VITE_API_BASE_URL?.trim();
  return configured ? configured.replace(/\/+$/, "") : null;
}

function localApiBases(): string[] {
  const configured = configuredApiBaseUrl();
  if (configured) {
    return [configured];
  }

  if (typeof window === "undefined") {
    return [""];
  }

  const bases = [""];
  const isBackendOrigin =
    ["localhost", "127.0.0.1"].includes(window.location.hostname) && window.location.port === "8000";
  if (!isBackendOrigin) {
    bases.push(LOCAL_BACKEND_BASE_URL);
  }
  return bases;
}

function apiUrl(baseUrl: string, path: string): string {
  return baseUrl ? `${baseUrl}${path}` : path;
}

function isJsonResponse(response: Response): boolean {
  return (response.headers.get("Content-Type") ?? "").toLowerCase().includes("application/json");
}

async function readError(response: Response): Promise<string> {
  const fallback = response.statusText || `Request failed with status ${response.status}.`;

  try {
    const payload = (await response.json()) as ApiErrorPayload;
    if (typeof payload.detail === "string") {
      return payload.detail;
    }
    if (Array.isArray(payload.detail)) {
      return payload.detail.map((item) => item.message ?? item.msg).filter(Boolean).join("; ") || fallback;
    }
    return payload.detail?.message ?? fallback;
  } catch {
    return fallback;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const bases = localApiBases();
  let lastError: Error | null = null;

  for (const [index, baseUrl] of bases.entries()) {
    const isLast = index === bases.length - 1;
    try {
      if (init?.signal?.aborted) {
        throw new DOMException("The operation was aborted.", "AbortError");
      }
      const response = await fetch(apiUrl(baseUrl, path), init);
      if (!response.ok) {
        const error = new ApiHttpError(await readError(response));
        if (!isLast && response.status === 404) {
          lastError = error;
          continue;
        }
        throw error;
      }
      if (!isJsonResponse(response)) {
        const error = new Error("The API server did not return JSON.");
        if (!isLast) {
          lastError = error;
          continue;
        }
        throw error;
      }
      return (await response.json()) as T;
    } catch (caught) {
      if (caught instanceof ApiHttpError) {
        throw caught;
      }
      const error = caught instanceof Error ? caught : new Error("Unable to reach the API server.");
      if (init?.signal?.aborted) {
        throw error;
      }
      if (!isLast) {
        lastError = error;
        continue;
      }
      throw new Error(
        `${error.message} Confirm FastAPI is running at ${LOCAL_BACKEND_BASE_URL} or set VITE_API_BASE_URL.`
      );
    }
  }

  throw lastError ?? new Error(`Unable to reach the API server at ${LOCAL_BACKEND_BASE_URL}.`);
}

export async function fetchProviders(): Promise<ProviderInfo[]> {
  const payload = await requestJson<{ providers: ProviderInfo[] }>("/api/providers");
  return payload.providers;
}

export async function explainPost(request: ExplainRequest, signal?: AbortSignal): Promise<ExplainResponse> {
  const payload = await requestJson<unknown>("/api/explain", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify(request),
  });
  return parseExplainResponse(payload);
}

function parseExplainResponse(payload: unknown): ExplainResponse {
  if (!isExplainResponse(payload)) {
    throw new Error("API response did not match the explanation contract.");
  }
  return payload;
}

function isExplainResponse(payload: unknown): payload is ExplainResponse {
  if (!isRecord(payload)) {
    return false;
  }
  return (
    isPost(payload.post) &&
    isArrayOf(payload.bullets, isBullet) &&
    payload.bullets.length >= 3 &&
    payload.bullets.length <= 5 &&
    isArrayOf(payload.sources, isSource) &&
    payload.sources.length >= 1 &&
    isTrace(payload.trace)
  );
}

function isPost(value: unknown): value is ExplainResponse["post"] {
  return (
    isRecord(value) &&
    isString(value.url) &&
    isString(value.author) &&
    isString(value.text) &&
    isString(value.created_at)
  );
}

function isBullet(value: unknown): value is Bullet {
  return isRecord(value) && isString(value.text) && isArrayOf(value.source_ids, isString);
}

function isSource(value: unknown): value is Source {
  return (
    isRecord(value) &&
    isString(value.id) &&
    isString(value.title) &&
    isString(value.url) &&
    isSourceType(value.type) &&
    isString(value.snippet)
  );
}

function isTrace(value: unknown): value is Trace {
  return (
    isRecord(value) &&
    isString(value.category) &&
    isArrayOf(value.queries, isString) &&
    isArrayOf(value.warnings, isString) &&
    isNumber(value.latency_ms) &&
    isNumber(value.trust_score) &&
    isFallbackMode(value.fallback_mode) &&
    isArrayOf(value.guardrail_flags, isString) &&
    isAdapterMode(value.adapter_mode) &&
    isArrayOf(value.adapter_notes, isString)
  );
}

function isSourceType(value: unknown): value is Source["type"] {
  return value === "thread" || value === "bluesky" || value === "web" || value === "image";
}

function isFallbackMode(value: unknown): value is Trace["fallback_mode"] {
  return value === "none" || value === "partial" || value === "abstain" || value === "safe_summary";
}

function isAdapterMode(value: unknown): value is Trace["adapter_mode"] {
  return value === "none" || value === "deterministic_fallback";
}

function isArrayOf<T>(value: unknown, guard: (item: unknown) => item is T): value is T[] {
  return Array.isArray(value) && value.every(guard);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isString(value: unknown): value is string {
  return typeof value === "string";
}

function isNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}
