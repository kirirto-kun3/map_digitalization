"use client";

import {
  Check,
  CheckCircle2,
  CircleAlert,
  Clock3,
  Download,
  ExternalLink,
  FileImage,
  Gauge,
  LoaderCircle,
  MapPinned,
  Play,
  RotateCcw,
  Shapes,
  Trash2,
  UploadCloud,
  X,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  cancelUploadJob,
  createUploadJob,
  getUploadJob,
  isTerminalJobStatus,
  resolveUploadAssetUrl,
  resolveUploadDownloadUrl,
  UploadApiError,
  type UploadBounds,
  type UploadJob,
  type UploadJobErrorPayload,
  type UploadJobStatus,
} from "@/lib/upload-api";
import {
  ComparisonViewer,
  type ComparisonFact,
  type ComparisonLayer,
} from "@/components/ComparisonViewer";

const configuredMaxFileMb = Number(
  process.env.NEXT_PUBLIC_MAX_UPLOAD_MB ?? "50",
);
const MAX_FILE_MB =
  Number.isFinite(configuredMaxFileMb) && configuredMaxFileMb > 0
    ? configuredMaxFileMb
    : 50;
const MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024;
const ACCEPTED_TYPES = new Set(["image/jpeg", "image/png"]);

const STAGES: Array<{
  id: UploadJobStatus;
  label: string;
  fallbackPercent: number;
}> = [
  { id: "queued", label: "В очереди", fallbackPercent: 4 },
  { id: "validating", label: "Проверка", fallbackPercent: 10 },
  { id: "segmenting", label: "Сегментация", fallbackPercent: 28 },
  { id: "vectorizing", label: "Векторизация", fallbackPercent: 62 },
  { id: "rendering", label: "Визуализация", fallbackPercent: 82 },
  { id: "finalizing", label: "Упаковка", fallbackPercent: 95 },
];

const ERROR_MESSAGES: Record<string, string> = {
  unsupported_type: "Поддерживаются только изображения JPG и PNG.",
  unsupported_media_type: "Поддерживаются только изображения JPG и PNG.",
  file_too_large: `Файл превышает допустимый размер ${MAX_FILE_MB} МБ.`,
  too_many_pixels:
    "Разрешение изображения слишком большое. Уменьшите его до 50 мегапикселей.",
  image_too_large:
    "Разрешение изображения слишком большое. Уменьшите его до 50 мегапикселей.",
  invalid_image_dimensions:
    "Слишком вытянутое изображение. Соотношение сторон должно быть не больше 10:1.",
  invalid_bbox: "Проверьте порядок и диапазон координат рамки листа.",
  image_decode_failed:
    "Не удалось прочитать изображение. Попробуйте пересохранить его в JPG или PNG.",
  image_too_small: "Изображение слишком маленькое для уверенной обработки.",
  frame_not_found:
    "Не удалось найти рамку листа. Загрузите более ровный скан без обрезанных краёв.",
  processing_failed:
    "Обработка остановилась на сервере. Файл сохранён в форме — можно повторить запуск.",
  processing_timeout:
    "Карта обрабатывалась слишком долго. Уменьшите изображение или повторите позже.",
  processing_unavailable:
    "Обработчик временно недоступен. Повторите запуск через несколько минут.",
  invalid_processing_output:
    "Обработка завершилась неполным результатом. Повторите запуск.",
  job_expired: "Результат этой задачи уже удалён. Запустите обработку заново.",
  rate_limited:
    "Сейчас выполняется другая тяжёлая задача. Подождите немного и повторите запуск.",
  queue_full:
    "Очередь обработки заполнена. Подождите немного и повторите запуск.",
  job_not_found: "Задача не найдена или срок хранения результата закончился.",
  service_unavailable:
    "Сервис обработки недоступен. Проверьте, что backend запущен, и повторите попытку.",
};

const ARTIFACT_LABELS: Record<string, string> = {
  package_zip: "Скачать ZIP-пакет (рекомендуется)",
  zip: "Скачать ZIP-пакет (рекомендуется)",
  vectors_geojson: "Скачать GeoJSON для QGIS",
  geojson: "Скачать GeoJSON для QGIS",
  vectors_json: "Технический JSON — не для QGIS",
  metrics_json: "Метрики JSON",
  metrics: "Метрики JSON",
  preview: "Предпросмотр JPG",
  clusters: "Цветовые кластеры PNG",
  overlay: "Наложение JPG",
  vectors_svg: "Векторы SVG",
};

const PRIMARY_ARTIFACT_KEYS = new Set([
  "vectors_geojson",
  "geojson",
  "package_zip",
  "zip",
  "vectors_svg",
]);

const ARTIFACT_PRIORITY: Record<string, number> = {
  vectors_geojson: 0,
  geojson: 0,
  package_zip: 1,
  zip: 1,
  vectors_svg: 2,
  vectors_json: 10,
  metrics_json: 11,
  metrics: 11,
  preview: 12,
  clusters: 13,
  overlay: 14,
};

interface BoundsFields {
  west: string;
  south: string;
  east: string;
  north: string;
}

const EMPTY_BOUNDS: BoundsFields = {
  west: "",
  south: "",
  east: "",
  north: "",
};

function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} КБ`;
  return `${(bytes / (1024 * 1024)).toLocaleString("ru-RU", {
    maximumFractionDigits: 1,
  })} МБ`;
}

function formatCount(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toLocaleString("ru-RU")
    : "—";
}

function formatCoverage(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  const percent = Math.abs(value) <= 1 ? value * 100 : value;
  return `${percent.toLocaleString("ru-RU", { maximumFractionDigits: 1 })}%`;
}

function formatDuration(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  if (value < 60) return `${Math.round(value)} сек`;
  return `${Math.floor(value / 60)} мин ${Math.round(value % 60)} сек`;
}

function friendlyError(error: UploadJobErrorPayload | UploadApiError): string {
  const code = error.code ?? "request_failed";
  return ERROR_MESSAGES[code] ?? error.message;
}

function parseCoordinate(value: string): number {
  return Number(value.trim().replace(",", "."));
}

function parseBounds(fields: BoundsFields): {
  bounds?: UploadBounds;
  error?: string;
} {
  const values = Object.values(fields).map((value) => value.trim());
  if (values.every((value) => value === "")) return {};
  if (values.some((value) => value === "")) {
    return { error: "Заполните все четыре границы или оставьте все поля пустыми." };
  }

  const west = parseCoordinate(fields.west);
  const south = parseCoordinate(fields.south);
  const east = parseCoordinate(fields.east);
  const north = parseCoordinate(fields.north);
  if (![west, south, east, north].every(Number.isFinite)) {
    return { error: "Координаты должны быть числами." };
  }
  if (west < -180 || east > 180 || south < -90 || north > 90) {
    return { error: "Долгота должна быть от −180 до 180°, широта — от −90 до 90°." };
  }
  if (west >= east || south >= north) {
    return { error: "Запад должен быть левее востока, а юг — ниже севера." };
  }
  return { bounds: { west, south, east, north } };
}

function validateFile(file: File): string | null {
  const extensionIsSupported = /\.(?:jpe?g|png)$/i.test(file.name);
  if (!ACCEPTED_TYPES.has(file.type) && !(file.type === "" && extensionIsSupported)) {
    return ERROR_MESSAGES.unsupported_type;
  }
  if (file.size > MAX_FILE_BYTES) return ERROR_MESSAGES.file_too_large;
  if (file.size === 0) return "Файл пуст. Выберите другое изображение.";
  return null;
}

function statusLabel(job: UploadJob): string {
  const stage = job.progress?.stage?.toLowerCase() ?? job.status;
  const match = STAGES.find((item) => item.id === stage);
  return match?.label ?? "Обработка";
}

function progressValue(job: UploadJob): number {
  if (job.status === "succeeded") return 100;
  const reported = job.progress?.percent;
  if (typeof reported === "number" && Number.isFinite(reported)) {
    const normalized = reported > 0 && reported <= 1 ? reported * 100 : reported;
    return Math.min(99, Math.max(0, Math.round(normalized)));
  }
  const stage = job.progress?.stage?.toLowerCase() ?? job.status;
  return STAGES.find((item) => item.id === stage)?.fallbackPercent ?? 4;
}

function stageIndex(job: UploadJob): number {
  const stage = job.progress?.stage?.toLowerCase() ?? job.status;
  const index = STAGES.findIndex((item) => item.id === stage);
  return index < 0 ? 0 : index;
}

function setJobQuery(jobId?: string): void {
  const url = new URL(window.location.href);
  if (jobId) url.searchParams.set("job", jobId);
  else url.searchParams.delete("job");
  window.history.replaceState({}, "", url);
}

function comparisonDescription(layerId: string): string {
  const normalized = layerId.toLowerCase();
  if (normalized.includes("cluster")) {
    return "Автоматическая цветовая сегментация загруженного листа";
  }
  if (normalized.includes("line")) {
    return "Кандидаты линейных объектов; они требуют проверки специалистом";
  }
  if (normalized.includes("vector") || normalized.includes("polygon")) {
    return "Автоматически найденные векторные границы поверх исходного скана";
  }
  return "Промежуточный результат автоматической обработки";
}

export function UploadWorkflow() {
  const inputRef = useRef<HTMLInputElement>(null);
  const statusHeadingRef = useRef<HTMLHeadingElement>(null);
  const errorRef = useRef<HTMLDivElement>(null);
  const submitControllerRef = useRef<AbortController | null>(null);
  const restoreControllerRef = useRef<AbortController | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [boundsFields, setBoundsFields] = useState<BoundsFields>(EMPTY_BOUNDS);
  const [boundsError, setBoundsError] = useState<string | null>(null);
  const [job, setJob] = useState<UploadJob | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [localError, setLocalError] = useState<UploadJobErrorPayload | null>(null);
  const [pollNotice, setPollNotice] = useState<string | null>(null);

  const terminal = job ? isTerminalJobStatus(job.status) : false;
  const activeJobId = job && !terminal ? job.id : null;

  useEffect(() => {
    const jobId = new URLSearchParams(window.location.search).get("job");
    if (!jobId) return;
    const controller = new AbortController();
    restoreControllerRef.current = controller;
    void getUploadJob(jobId, controller.signal)
      .then((restoredJob) => {
        if (!controller.signal.aborted) setJob(restoredJob);
      })
      .catch((error) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        const apiError =
          error instanceof UploadApiError
            ? error
            : new UploadApiError("Не удалось восстановить состояние задачи.", {
                code: "service_unavailable",
                retryable: true,
              });
        setLocalError({
          code: apiError.status === 404 ? "job_expired" : apiError.code,
          message: friendlyError(apiError),
          retryable: apiError.retryable,
        });
      })
      .finally(() => {
        if (restoreControllerRef.current === controller) {
          restoreControllerRef.current = null;
        }
      });
    return () => {
      controller.abort();
      if (restoreControllerRef.current === controller) {
        restoreControllerRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    if (!activeJobId) return;
    const jobId = activeJobId;
    let disposed = false;
    let timer: number | undefined;
    let requestController: AbortController | undefined;
    let consecutiveFailures = 0;

    async function poll() {
      requestController = new AbortController();
      try {
        const nextJob = await getUploadJob(jobId, requestController.signal);
        if (disposed) return;
        consecutiveFailures = 0;
        setPollNotice(null);
        setJob(nextJob);
        if (!isTerminalJobStatus(nextJob.status)) {
          timer = window.setTimeout(poll, 1500);
        }
      } catch (error) {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) {
          return;
        }
        consecutiveFailures += 1;
        const apiError =
          error instanceof UploadApiError
            ? error
            : new UploadApiError("Не удалось обновить состояние задачи.", {
                code: "service_unavailable",
                retryable: true,
              });
        if (apiError.status === 404 || apiError.code === "job_expired") {
          setJob((current) =>
            current
              ? {
                  ...current,
                  status: "failed",
                  error: { code: "job_expired", message: apiError.message },
                }
              : current,
          );
          return;
        }
        setPollNotice(
          consecutiveFailures >= 2
            ? "Связь с сервисом прервалась — пробуем подключиться снова…"
            : null,
        );
        timer = window.setTimeout(poll, Math.min(5000, 1200 * consecutiveFailures));
      }
    }

    timer = window.setTimeout(poll, 450);
    return () => {
      disposed = true;
      if (timer) window.clearTimeout(timer);
      requestController?.abort();
    };
  }, [activeJobId]);

  useEffect(() => {
    if (job && isTerminalJobStatus(job.status)) {
      window.requestAnimationFrame(() => statusHeadingRef.current?.focus());
    }
  }, [job]);

  const chooseFile = useCallback((nextFile: File) => {
    restoreControllerRef.current?.abort();
    restoreControllerRef.current = null;
    const validationError = validateFile(nextFile);
    if (validationError) {
      setFile(null);
      setPreviewUrl(null);
      setJob(null);
      setJobQuery();
      setPollNotice(null);
      if (inputRef.current) inputRef.current.value = "";
      setLocalError({ code: "invalid_file", message: validationError });
      return;
    }
    const objectUrl = URL.createObjectURL(nextFile);
    setFile(nextFile);
    setPreviewUrl(objectUrl);
    setJob(null);
    setJobQuery();
    setLocalError(null);
    setPollNotice(null);
  }, []);

  const removeFile = useCallback(() => {
    setFile(null);
    setPreviewUrl(null);
    setLocalError(null);
    setBoundsError(null);
    if (inputRef.current) inputRef.current.value = "";
  }, []);

  const resetWorkflow = useCallback(() => {
    submitControllerRef.current?.abort();
    setJob(null);
    setJobQuery();
    setSubmitting(false);
    setCancelling(false);
    setPollNotice(null);
    setLocalError(null);
    setBoundsError(null);
    setBoundsFields(EMPTY_BOUNDS);
    removeFile();
  }, [removeFile]);

  async function startJob() {
    if (!file || submitting) return;
    const parsed = parseBounds(boundsFields);
    if (parsed.error) {
      setBoundsError(parsed.error);
      return;
    }

    setBoundsError(null);
    setLocalError(null);
    setSubmitting(true);
    const controller = new AbortController();
    submitControllerRef.current = controller;
    try {
      const createdJob = await createUploadJob(file, parsed.bounds, controller.signal);
      setJob(createdJob);
      setJobQuery(createdJob.id);
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        const apiError =
          error instanceof UploadApiError
            ? error
            : new UploadApiError("Не удалось отправить файл.", {
                code: "service_unavailable",
                retryable: true,
              });
        setLocalError({
          code: apiError.code,
          message: friendlyError(apiError),
          retryable: apiError.retryable,
        });
      }
    } finally {
      submitControllerRef.current = null;
      setSubmitting(false);
    }
  }

  async function cancelJob() {
    if (!job || cancelling) return;
    setCancelling(true);
    try {
      const cancelledJob = await cancelUploadJob(job.id);
      setJob(cancelledJob);
      setPollNotice(null);
    } catch (error) {
      const apiError =
        error instanceof UploadApiError
          ? error
          : new UploadApiError("Не удалось отменить задачу.", {
              code: "service_unavailable",
              retryable: true,
            });
      setLocalError({
        code: apiError.code,
        message: friendlyError(apiError),
        retryable: true,
      });
    } finally {
      setCancelling(false);
    }
  }

  const resultLayers = useMemo<ComparisonLayer[]>(() => {
    return (job?.result?.layers ?? []).map((layer, index) => ({
      id: layer.id || `layer-${index + 1}`,
      label: layer.label || `Слой ${index + 1}`,
      src: resolveUploadAssetUrl(layer.url),
      description: layer.description || comparisonDescription(layer.id),
    }));
  }, [job?.result?.layers]);

  const resultFacts = useMemo<ComparisonFact[]>(() => {
    const summary = job?.result?.summary;
    if (!summary) return [];
    let coordinateSystem = "Координаты изображения";
    if (typeof summary.coordinate_system === "string") {
      coordinateSystem = summary.coordinate_system;
    } else if (typeof summary.coordinate_space === "string") {
      coordinateSystem = summary.coordinate_space;
    } else if (
      typeof summary.georeferencing === "object" &&
      typeof summary.georeferencing.crs === "string"
    ) {
      coordinateSystem = summary.georeferencing.crs;
    } else if (typeof summary.georeferencing_status === "string") {
      coordinateSystem = summary.georeferencing_status;
    }
    const featureCount = summary.polygon_count ?? summary.feature_count;
    return [
      { label: "Базовый слой", value: "Загруженный скан" },
      { label: "Система координат", value: coordinateSystem },
      {
        label: "Объекты",
        value: `${formatCount(featureCount)} Polygon/MultiPolygon`,
      },
    ];
  }, [job?.result?.summary]);

  const defaultResultLayerId =
    resultLayers.find((layer) =>
      /(?:overlay|vector|polygon)/i.test(layer.id),
    )?.id ?? resultLayers[0]?.id;

  const artifacts = useMemo(() => {
    return Object.entries(job?.result?.artifacts ?? {})
      .filter((entry): entry is [string, string] => typeof entry[1] === "string")
      .map(([key, url]) => {
        const resolvedUrl = resolveUploadAssetUrl(url);
        return {
          key,
          label: ARTIFACT_LABELS[key] ?? key.replaceAll("_", " "),
          downloadUrl: resolveUploadDownloadUrl(url),
          openUrl: key.toLowerCase().includes("geojson")
            ? `${resolvedUrl}${resolvedUrl.includes("?") ? "&" : "?"}view=1`
            : resolvedUrl,
        };
      })
      .sort(
        (left, right) =>
          (ARTIFACT_PRIORITY[left.key] ?? 99) -
          (ARTIFACT_PRIORITY[right.key] ?? 99),
      );
  }, [job?.result?.artifacts]);

  const hasGeoJson = artifacts.some(
    (artifact) =>
      artifact.key.toLowerCase().includes("geojson") ||
      artifact.downloadUrl.toLowerCase().includes(".geojson"),
  );

  const jobError = job?.status === "failed" ? job.error : undefined;
  const displayedError = localError ?? jobError;

  useEffect(() => {
    if (displayedError) {
      window.requestAnimationFrame(() => errorRef.current?.focus());
    }
  }, [displayedError]);

  if (job?.status === "succeeded" && job.result) {
    const summary = job.result.summary;
    const featureCount = summary.polygon_count ?? summary.feature_count;
    const georeferenced =
      summary.bbox_wgs84 != null ||
      summary.georeferencing === true ||
      (typeof summary.georeferencing === "object" &&
        !["none", "image", "image_coordinates", "not_georeferenced"].includes(
          summary.georeferencing.status?.toLowerCase() ?? "none",
        )) ||
      (typeof summary.georeferencing === "string" &&
        !["none", "false", "image", "image_coordinates", "not_georeferenced"].includes(
          summary.georeferencing.toLowerCase(),
        )) ||
      (typeof summary.georeferencing_status === "string" &&
        !["none", "image", "image_coordinates", "not_georeferenced"].includes(
          summary.georeferencing_status.toLowerCase(),
        ));
    const primaryArtifacts = artifacts.filter((artifact) =>
      PRIMARY_ARTIFACT_KEYS.has(artifact.key),
    );
    const technicalArtifacts = artifacts.filter(
      (artifact) => !PRIMARY_ARTIFACT_KEYS.has(artifact.key),
    );

    const artifactLinks = (items: typeof artifacts) =>
      items.map((artifact) => (
        <div className="upload-artifact-actions" key={artifact.key}>
          {artifact.key.toLowerCase().includes("geojson") ? (
            <a
              className="upload-open-artifact"
              href={artifact.openUrl}
              rel="noreferrer"
              target="_blank"
            >
              <ExternalLink aria-hidden="true" size={16} />
              Проверить GeoJSON
            </a>
          ) : null}
          <a download href={artifact.downloadUrl}>
            <Download aria-hidden="true" size={16} />
            {artifact.label}
          </a>
        </div>
      ));

    return (
      <div className="upload-workflow result-ready">
        <div className="upload-result-head">
          <div>
            <span className="upload-success-chip">
              <CheckCircle2 aria-hidden="true" size={16} />
              Обработка завершена
            </span>
            <h3 ref={statusHeadingRef} tabIndex={-1}>
              Автоматический векторный черновик готов
            </h3>
            <p>
              Сравните слои со сканом и скачайте данные для ручной проверки.
            </p>
          </div>
          <button className="upload-secondary-button" onClick={resetWorkflow} type="button">
            <RotateCcw aria-hidden="true" size={16} />
            Обработать другую карту
          </button>
        </div>

        <div className="upload-result-metrics" aria-label="Метрики этого запуска">
          <div>
            <Shapes aria-hidden="true" size={18} />
            <strong>{formatCount(featureCount)}</strong>
            <span>полигонов</span>
          </div>
          <div>
            <Gauge aria-hidden="true" size={18} />
            <strong>{formatCoverage(summary.coverage)}</strong>
            <span>покрытие</span>
          </div>
          <div>
            <Clock3 aria-hidden="true" size={18} />
            <strong>{formatDuration(summary.elapsed_seconds)}</strong>
            <span>время обработки</span>
          </div>
        </div>

        <ComparisonViewer
          badge="Результат запуска"
          facts={resultFacts}
          initialLayerId={defaultResultLayerId}
          layers={resultLayers}
          sourceAlt="Загруженная пользователем карта и автоматические результаты обработки"
          sourceLabel="Ваш скан"
          sourceSrc={resolveUploadAssetUrl(job.result.source_image_url)}
          warning={
            georeferenced
              ? "Координаты добавлены по указанной рамке листа. Перед использованием проверьте привязку по независимым контрольным точкам."
              : "Результат находится в координатах изображения. Это редактируемый черновик без подтверждённой географической привязки."
          }
        />

        <div className="upload-result-actions">
          <div>
            <strong>Файлы результата</strong>
            <span>
              {hasGeoJson
                ? georeferenced
                  ? "GeoJSON готов для QGIS: координаты добавлены по указанному bbox."
                  : "GeoJSON откроется в QGIS в локальных пиксельных координатах; географической привязки в нём пока нет."
                : "Сервер не вернул GeoJSON; скачайте ZIP-пакет или повторите обработку."}
            </span>
          </div>
          <div className="upload-downloads">
            {primaryArtifacts.length ? (
              artifactLinks(primaryArtifacts)
            ) : (
              <span>Сервер не вернул файлов для скачивания.</span>
            )}
          </div>
          {technicalArtifacts.length ? (
            <details className="upload-technical-files">
              <summary>Технические и диагностические файлы</summary>
              <div className="upload-downloads">
                {artifactLinks(technicalArtifacts)}
              </div>
            </details>
          ) : null}
        </div>
      </div>
    );
  }

  if (job && !terminal) {
    const currentIndex = stageIndex(job);
    const percent = progressValue(job);
    const message =
      pollNotice ?? job.progress?.message ?? `${statusLabel(job)} карты…`;

    return (
      <div className="upload-workflow upload-processing">
        <div className="upload-processing-head">
          <span className="upload-loader" aria-hidden="true">
            <LoaderCircle size={26} />
          </span>
          <div>
            <span className="upload-kicker">Задача {job.id.slice(0, 8)}</span>
            <h3 ref={statusHeadingRef} tabIndex={-1}>
              Создаём векторный черновик
            </h3>
            <p aria-live="polite" role="status">
              {message}
            </p>
          </div>
          <strong aria-hidden="true">{percent}%</strong>
        </div>

        <progress aria-label="Общий прогресс обработки" max="100" value={percent}>
          {percent}%
        </progress>

        <ol className="upload-stages" aria-label="Этапы обработки">
          {STAGES.map((stage, index) => {
            const complete = index < currentIndex;
            const current = index === currentIndex;
            return (
              <li
                aria-current={current ? "step" : undefined}
                className={complete ? "is-complete" : current ? "is-current" : ""}
                key={stage.id}
              >
                <span>{complete ? <Check aria-hidden="true" size={13} /> : index + 1}</span>
                {stage.label}
              </li>
            );
          })}
        </ol>

        {localError ? (
          <div
            className="upload-error upload-processing-error"
            ref={errorRef}
            role="alert"
            tabIndex={-1}
          >
            <CircleAlert aria-hidden="true" size={18} />
            <div>
              <strong>Не удалось выполнить действие</strong>
              <p>{friendlyError(localError)}</p>
            </div>
          </div>
        ) : null}

        <div className="upload-processing-note">
          <p>
            Страницу можно обновить: состояние задачи восстановится по её
            идентификатору.
          </p>
          <button disabled={cancelling} onClick={cancelJob} type="button">
            <X aria-hidden="true" size={16} />
            {cancelling ? "Отменяем…" : "Отменить обработку"}
          </button>
        </div>
      </div>
    );
  }

  if (job?.status === "cancelled") {
    return (
      <div className="upload-workflow upload-terminal-card">
        <span className="upload-terminal-icon neutral">
          <X aria-hidden="true" size={24} />
        </span>
        <h3 ref={statusHeadingRef} tabIndex={-1}>
          Обработка отменена
        </h3>
        <p>Можно выбрать эту же карту или загрузить другой скан.</p>
        <button className="upload-primary-button" onClick={resetWorkflow} type="button">
          <RotateCcw aria-hidden="true" size={16} />
          Начать заново
        </button>
      </div>
    );
  }

  if (job?.status === "succeeded" && !job.result) {
    return (
      <div className="upload-workflow upload-terminal-card" role="alert">
        <span className="upload-terminal-icon">
          <CircleAlert aria-hidden="true" size={24} />
        </span>
        <h3 ref={statusHeadingRef} tabIndex={-1}>
          Результат имеет неизвестный формат
        </h3>
        <p>Сервер завершил задачу, но не вернул manifest файлов.</p>
        <button className="upload-primary-button" onClick={resetWorkflow} type="button">
          Загрузить другую карту
        </button>
      </div>
    );
  }

  return (
    <div className="upload-workflow">
      <div className="upload-grid">
        <div
          className={`upload-dropzone${dragActive ? " is-dragging" : ""}${file ? " has-file" : ""}`}
          onDragEnter={(event) => {
            event.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={(event) => {
            event.preventDefault();
            const nextTarget = event.relatedTarget;
            if (!(nextTarget instanceof Node) || !event.currentTarget.contains(nextTarget)) {
              setDragActive(false);
            }
          }}
          onDragOver={(event) => event.preventDefault()}
          onDrop={(event) => {
            event.preventDefault();
            setDragActive(false);
            const droppedFile = event.dataTransfer.files[0];
            if (droppedFile) chooseFile(droppedFile);
          }}
        >
          <input
            accept="image/jpeg,image/png,.jpg,.jpeg,.png"
            aria-describedby="upload-requirements"
            aria-label="Файл карты в формате JPG или PNG"
            className="sr-only"
            id="map-upload-input"
            onChange={(event) => {
              const selectedFile = event.target.files?.[0];
              if (selectedFile) chooseFile(selectedFile);
            }}
            ref={inputRef}
            tabIndex={-1}
            type="file"
          />
          <span className="sr-only" id="upload-requirements">
            Поддерживаются JPG и PNG размером до {MAX_FILE_MB} мегабайт.
          </span>

          {file && previewUrl ? (
            <div className="upload-file-preview">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img alt={`Предпросмотр файла ${file.name}`} src={previewUrl} />
              <div className="upload-file-overlay">
                <FileImage aria-hidden="true" size={18} />
                <span title={file.name}>{file.name}</span>
                <small>{formatBytes(file.size)}</small>
              </div>
              <div className="upload-preview-actions">
                <button
                  aria-label="Заменить выбранный файл"
                  onClick={() => inputRef.current?.click()}
                  type="button"
                >
                  <UploadCloud aria-hidden="true" size={17} />
                </button>
                <button
                  aria-label="Удалить выбранный файл"
                  onClick={removeFile}
                  type="button"
                >
                  <Trash2 aria-hidden="true" size={17} />
                </button>
              </div>
            </div>
          ) : (
            <div className="upload-empty-state">
              <span className="upload-cloud">
                <UploadCloud aria-hidden="true" size={30} />
              </span>
              <h3>Перетащите сюда скан карты</h3>
              <p>или выберите изображение на устройстве</p>
              <button onClick={() => inputRef.current?.click()} type="button">
                Выбрать JPG или PNG
              </button>
              <small>
                До {MAX_FILE_MB} МБ · лучше полный лист с видимой рамкой
              </small>
            </div>
          )}
        </div>

        <aside className="upload-settings">
          <span className="upload-kicker">Новый запуск</span>
          <h3>Получить редактируемый векторный черновик</h3>
          <p>
            Сервис найдёт цветовые области и границы. Результат нужно проверить
            специалисту — это не готовая экспертная карта.
          </p>

          <div className="upload-mode-note">
            <Shapes aria-hidden="true" size={18} />
            <span>
              <b>Универсальный baseline</b>
              Геометрия в координатах изображения · без OCR и классификации
            </span>
          </div>

          <details className="upload-bounds">
            <summary>
              <MapPinned aria-hidden="true" size={17} />
              Известны границы листа
            </summary>
            <p id="bounds-help">
              Необязательно. Укажите WGS84 bbox только при уверенности в
              координатах рамки.
            </p>
            <div className="upload-bounds-grid">
              {(Object.keys(EMPTY_BOUNDS) as Array<keyof BoundsFields>).map(
                (key) => {
                  const labels: Record<keyof BoundsFields, string> = {
                    west: "Запад",
                    south: "Юг",
                    east: "Восток",
                    north: "Север",
                  };
                  return (
                    <label key={key}>
                      <span>{labels[key]}, °</span>
                      <input
                        aria-describedby="bounds-help"
                        aria-invalid={Boolean(boundsError)}
                        inputMode="decimal"
                        onChange={(event) => {
                          setBoundsFields((current) => ({
                            ...current,
                            [key]: event.target.value,
                          }));
                          setBoundsError(null);
                        }}
                        placeholder={
                          key === "west"
                            ? "66.0"
                            : key === "south"
                              ? "44.0"
                              : key === "east"
                                ? "72.0"
                                : "48.0"
                        }
                        type="text"
                        value={boundsFields[key]}
                      />
                    </label>
                  );
                },
              )}
            </div>
            {boundsError ? (
              <p className="upload-field-error" role="alert">
                {boundsError}
              </p>
            ) : null}
          </details>

          {displayedError ? (
            <div
              className="upload-error"
              ref={errorRef}
              role="alert"
              tabIndex={-1}
            >
              <CircleAlert aria-hidden="true" size={18} />
              <div>
                <strong>Не удалось запустить обработку</strong>
                <p>{friendlyError(displayedError)}</p>
              </div>
            </div>
          ) : null}

          <div className="upload-submit-actions">
            <button
              className={`upload-primary-button${submitting ? " is-submitting" : ""}`}
              disabled={!file || submitting}
              onClick={startJob}
              type="button"
            >
              {submitting ? (
                <LoaderCircle aria-hidden="true" className="is-spinning" size={18} />
              ) : (
                <Play aria-hidden="true" size={18} />
              )}
              {submitting ? "Отправляем карту…" : "Запустить оцифровку"}
            </button>
            {submitting ? (
              <button
                className="upload-cancel-button"
                onClick={() => submitControllerRef.current?.abort()}
                type="button"
              >
                Отменить отправку
              </button>
            ) : null}
          </div>
          <small className="upload-retention-note">
            Исходный файл и результаты хранятся на сервере временно.
          </small>
        </aside>
      </div>
    </div>
  );
}
