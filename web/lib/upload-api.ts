export const JOBS_API_PATH = "/api/jobs";

const API_BASE_URL = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "").replace(
  /\/+$/,
  "",
);

export type UploadJobStatus =
  | "queued"
  | "validating"
  | "rectifying"
  | "segmenting"
  | "vectorizing"
  | "rendering"
  | "finalizing"
  | "ocr"
  | "packaging"
  | "succeeded"
  | "failed"
  | "cancelled";

export interface UploadBounds {
  west: number;
  south: number;
  east: number;
  north: number;
}

export interface UploadJobLayer {
  id: string;
  label: string;
  url: string;
  description?: string;
}

export interface UploadJobSummary {
  polygon_count?: number;
  feature_count?: number;
  class_count?: number;
  coverage?: number;
  ocr_candidates?: number;
  elapsed_seconds?: number;
  georeferencing_status?: string;
  coordinate_system?: string;
  coordinate_space?: string;
  georeferencing?:
    | string
    | boolean
    | {
        status?: string;
        crs?: string | null;
        accuracy_measured?: boolean;
        [key: string]: unknown;
      };
  bbox_wgs84?: [number, number, number, number] | null;
  [key: string]: unknown;
}

export type UploadJobArtifacts = Record<string, string | null | undefined>;

export interface UploadJobResult {
  source_image_url: string;
  layers: UploadJobLayer[];
  summary: UploadJobSummary;
  artifacts: UploadJobArtifacts;
}

export interface UploadJobProgress {
  stage?: string;
  percent?: number;
  message?: string;
}

export interface UploadJobErrorPayload {
  code?: string;
  message: string;
  retryable?: boolean;
}

export interface UploadJob {
  id: string;
  status: UploadJobStatus;
  created_at?: string;
  expires_at?: string;
  progress?: UploadJobProgress;
  result?: UploadJobResult;
  error?: UploadJobErrorPayload;
}

interface RawUploadJob {
  id?: string;
  job_id?: string;
  status?: string;
  stage?: string;
  message?: string;
  created_at?: string;
  expires_at?: string;
  progress?: UploadJobProgress | number;
  progress_percent?: number;
  result?: unknown;
  error?: UploadJobErrorPayload | string;
  source_image_url?: string;
  layers?: unknown;
  summary?: unknown;
  artifacts?: unknown;
  detail?: unknown;
}

export class UploadApiError extends Error {
  code: string;
  retryable: boolean;
  status: number;

  constructor(
    message: string,
    options: { code?: string; retryable?: boolean; status?: number } = {},
  ) {
    super(message);
    this.name = "UploadApiError";
    this.code = options.code ?? "request_failed";
    this.retryable = options.retryable ?? false;
    this.status = options.status ?? 0;
  }
}

function apiUrl(path: string): string {
  return `${API_BASE_URL}${path}`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function normalizeStatus(status: string | undefined): UploadJobStatus {
  switch (status?.toLowerCase()) {
    case "pending":
      return "queued";
    case "running":
    case "processing":
      return "vectorizing";
    case "complete":
    case "completed":
    case "success":
      return "succeeded";
    case "error":
      return "failed";
    case "canceled":
      return "cancelled";
    case "validating":
    case "rectifying":
    case "segmenting":
    case "vectorizing":
    case "rendering":
    case "finalizing":
    case "ocr":
    case "packaging":
    case "succeeded":
    case "failed":
    case "cancelled":
    case "queued":
      return status.toLowerCase() as UploadJobStatus;
    default:
      return "queued";
  }
}

function normalizeProgress(payload: RawUploadJob): UploadJobProgress | undefined {
  if (typeof payload.progress === "number") {
    return {
      percent: payload.progress,
      stage: payload.stage,
      message: payload.message,
    };
  }
  if (payload.progress) {
    return {
      ...payload.progress,
      stage: payload.progress.stage ?? payload.stage,
      message: payload.progress.message ?? payload.message,
    };
  }
  if (typeof payload.progress_percent === "number") {
    return {
      percent: payload.progress_percent,
      stage: payload.stage,
      message: payload.message,
    };
  }
  if (payload.stage || payload.message) {
    return { stage: payload.stage, message: payload.message };
  }
  return undefined;
}

function normalizeError(value: unknown): UploadJobErrorPayload | undefined {
  if (typeof value === "string") {
    return { message: value };
  }
  if (!isRecord(value)) return undefined;
  const message = value.message ?? value.detail;
  if (typeof message !== "string") return undefined;
  return {
    code: typeof value.code === "string" ? value.code : undefined,
    message,
    retryable:
      typeof value.retryable === "boolean" ? value.retryable : undefined,
  };
}

function normalizeResult(value: unknown): UploadJobResult | undefined {
  if (!isRecord(value) || typeof value.source_image_url !== "string") {
    return undefined;
  }

  const rawLayers = Array.isArray(value.layers) ? value.layers : [];
  const layers = rawLayers.flatMap((item, index): UploadJobLayer[] => {
    if (!isRecord(item)) return [];
    const url = item.url ?? item.src ?? item.href;
    if (typeof url !== "string" || !url) return [];
    const idCandidate = item.id ?? item.name ?? item.kind;
    const labelCandidate = item.label ?? item.title ?? item.name;
    return [
      {
        id:
          typeof idCandidate === "string" && idCandidate
            ? idCandidate
            : `layer-${index + 1}`,
        label:
          typeof labelCandidate === "string" && labelCandidate
            ? labelCandidate
            : `Слой ${index + 1}`,
        url,
        description:
          typeof item.description === "string" ? item.description : undefined,
      },
    ];
  });

  const artifacts: UploadJobArtifacts = {};
  if (isRecord(value.artifacts)) {
    for (const [key, url] of Object.entries(value.artifacts)) {
      if (typeof url === "string") artifacts[key] = url;
    }
  } else if (Array.isArray(value.artifacts)) {
    value.artifacts.forEach((item, index) => {
      if (!isRecord(item)) return;
      const url = item.url ?? item.href;
      if (typeof url !== "string") return;
      const key = item.id ?? item.name ?? item.kind;
      artifacts[typeof key === "string" ? key : `artifact_${index + 1}`] = url;
    });
  }

  return {
    source_image_url: value.source_image_url,
    layers,
    summary: isRecord(value.summary)
      ? (value.summary as UploadJobSummary)
      : {},
    artifacts,
  };
}

function normalizeJob(payload: RawUploadJob): UploadJob {
  const id = payload.id ?? payload.job_id;
  if (!id) {
    throw new UploadApiError("Сервер не вернул идентификатор задачи.", {
      code: "invalid_response",
    });
  }

  const inlineResult = normalizeResult(payload);

  return {
    id,
    status: normalizeStatus(payload.status),
    created_at: payload.created_at,
    expires_at: payload.expires_at,
    progress: normalizeProgress(payload),
    result: normalizeResult(payload.result) ?? inlineResult,
    error: normalizeError(payload.error) ?? normalizeError(payload.detail),
  };
}

async function readPayload(response: Response): Promise<unknown> {
  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) {
    return response.json();
  }
  const text = await response.text();
  return text || null;
}

function errorFromResponse(payload: unknown, status: number): UploadApiError {
  const record = isRecord(payload) ? payload : undefined;
  const detail = record?.detail;
  const nestedDetail = isRecord(detail) ? detail : undefined;
  const messageCandidate =
    record?.message ?? nestedDetail?.message ?? detail ?? payload;
  const message =
    typeof messageCandidate === "string"
      ? messageCandidate
      : "Сервер не смог обработать запрос.";
  const codeCandidate = record?.code ?? nestedDetail?.code;
  const retryableCandidate = record?.retryable ?? nestedDetail?.retryable;
  const statusCode =
    status === 404
      ? "job_expired"
      : status === 413
        ? "file_too_large"
        : status === 415
          ? "unsupported_type"
          : status === 429
            ? "rate_limited"
            : "request_failed";

  return new UploadApiError(message, {
    code: typeof codeCandidate === "string" ? codeCandidate : statusCode,
    retryable:
      typeof retryableCandidate === "boolean"
        ? retryableCandidate
        : status >= 500 || status === 429,
    status,
  });
}

async function requestJob(
  path: string,
  init?: RequestInit,
  emptyResponse?: UploadJob,
): Promise<UploadJob> {
  let response: Response;
  try {
    response = await fetch(apiUrl(path), {
      cache: "no-store",
      ...init,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw error;
    }
    throw new UploadApiError(
      "Сервис обработки недоступен. Проверьте, что backend запущен, и повторите попытку.",
      { code: "service_unavailable", retryable: true },
    );
  }

  if (response.status === 204 && emptyResponse) return emptyResponse;
  const payload = await readPayload(response);
  if (!response.ok) {
    throw errorFromResponse(payload, response.status);
  }
  if (!isRecord(payload)) {
    throw new UploadApiError("Сервер вернул ответ неизвестного формата.", {
      code: "invalid_response",
    });
  }
  return normalizeJob(payload as RawUploadJob);
}

export async function createUploadJob(
  file: File,
  bounds?: UploadBounds,
  signal?: AbortSignal,
): Promise<UploadJob> {
  const body = new FormData();
  body.append("file", file, file.name);
  if (bounds) {
    body.append(
      "bbox",
      [bounds.west, bounds.south, bounds.east, bounds.north].join(","),
    );
  }
  return requestJob(JOBS_API_PATH, { body, method: "POST", signal });
}

export function getUploadJob(
  jobId: string,
  signal?: AbortSignal,
): Promise<UploadJob> {
  return requestJob(`${JOBS_API_PATH}/${encodeURIComponent(jobId)}`, {
    signal,
  });
}

export function cancelUploadJob(
  jobId: string,
  signal?: AbortSignal,
): Promise<UploadJob> {
  return requestJob(
    `${JOBS_API_PATH}/${encodeURIComponent(jobId)}`,
    { method: "DELETE", signal },
    { id: jobId, status: "cancelled" },
  );
}

export function resolveUploadAssetUrl(url: string): string {
  if (/^(?:https?:|blob:|data:)/i.test(url)) return url;
  if (!API_BASE_URL) return url;

  try {
    const base = new URL(
      API_BASE_URL,
      typeof window === "undefined" ? "http://localhost" : window.location.origin,
    );
    return new URL(url, `${base.origin}/`).toString();
  } catch {
    return `${API_BASE_URL}/${url.replace(/^\//, "")}`;
  }
}

export function resolveUploadDownloadUrl(url: string): string {
  const resolved = resolveUploadAssetUrl(url);
  return `${resolved}${resolved.includes("?") ? "&" : "?"}download=1`;
}

export function isTerminalJobStatus(status: UploadJobStatus): boolean {
  return ["succeeded", "failed", "cancelled"].includes(status);
}
