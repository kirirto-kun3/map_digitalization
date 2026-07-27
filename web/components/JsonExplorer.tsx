"use client";

import { Check, Copy, Download, FileJson2, Search } from "lucide-react";
import { useMemo, useState } from "react";
import { featureCode } from "@/lib/format";
import type {
  MetricsPayload,
  OcrPayload,
  PolygonCollection,
  PolygonFeature,
} from "@/lib/types";

type JsonSource = "feature" | "metrics" | "ocr";

interface JsonExplorerProps {
  polygons: PolygonCollection;
  selected: PolygonFeature | null;
  onSelect: (feature: PolygonFeature) => void;
  metrics: MetricsPayload;
  ocr: OcrPayload;
}

const SOURCE_LABELS: Record<JsonSource, string> = {
  feature: "Выбранный полигон",
  metrics: "metrics.json",
  ocr: "ocr.json",
};

export function JsonExplorer({
  polygons,
  selected,
  onSelect,
  metrics,
  ocr,
}: JsonExplorerProps) {
  const [source, setSource] = useState<JsonSource>("feature");
  const [query, setQuery] = useState("");
  const [copied, setCopied] = useState(false);

  const value = source === "metrics" ? metrics : source === "ocr" ? ocr : selected;
  const formatted = useMemo(
    () =>
      value
        ? JSON.stringify(value, null, 2)
        : '{\n  "message": "Выберите полигон в списке"\n}',
    [value],
  );

  const visibleJson = useMemo(() => {
    const normalized = query.trim().toLowerCase();
    if (!normalized) return formatted;
    const lines = formatted.split("\n");
    const matches = lines.filter((line) =>
      line.toLowerCase().includes(normalized),
    );
    return matches.length
      ? matches.join("\n")
      : `// Совпадений по запросу «${query}» нет`;
  }, [formatted, query]);

  async function copyJson() {
    await navigator.clipboard.writeText(formatted);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1600);
  }

  const downloadHref =
    source === "metrics"
      ? "/data/l42/metrics.json"
      : source === "ocr"
        ? "/data/l42/ocr.json"
        : "/data/l42/polygons.geojson";

  return (
    <div className="json-explorer">
      <div className="json-sidebar">
        <div className="json-title">
          <FileJson2 aria-hidden="true" size={20} />
          <div>
            <strong>JSON-проводник</strong>
            <span>Данные без скрытой магии</span>
          </div>
        </div>
        <label className="json-feature-select">
          <span>Полигон для просмотра</span>
          <select
            onChange={(event) => {
              const id = Number(event.target.value);
              const feature = polygons.features.find(
                (candidate) => candidate.properties.id === id,
              );
              if (feature) {
                onSelect(feature);
                setSource("feature");
              }
            }}
            value={selected ? String(selected.properties.id) : ""}
          >
            <option value="">Выберите объект</option>
            {polygons.features.map((feature) => (
              <option
                key={feature.properties.id}
                value={feature.properties.id}
              >
                #{feature.properties.id} · {featureCode(feature)}
              </option>
            ))}
          </select>
        </label>
        <div className="json-source-list" role="tablist">
          {(Object.keys(SOURCE_LABELS) as JsonSource[]).map((item) => (
            <button
              aria-selected={source === item}
              className={source === item ? "is-active" : ""}
              key={item}
              onClick={() => setSource(item)}
              role="tab"
              type="button"
            >
              {SOURCE_LABELS[item]}
            </button>
          ))}
        </div>
        <p className="json-explanation">
          Ручные метки, OCR, предложения модели и конфликты хранятся отдельно —
          автоматический код не выдаётся за подтверждённый.
        </p>
        <a className="json-download" download href={downloadHref}>
          <Download aria-hidden="true" size={16} />
          Скачать источник
        </a>
      </div>

      <div className="json-code">
        <div className="json-toolbar">
          <label>
            <Search aria-hidden="true" size={15} />
            <span className="sr-only">Поиск в JSON</span>
            <input
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Найти поле или значение"
              type="search"
              value={query}
            />
          </label>
          <button onClick={copyJson} type="button">
            {copied ? (
              <Check aria-hidden="true" size={15} />
            ) : (
              <Copy aria-hidden="true" size={15} />
            )}
            {copied ? "Скопировано" : "Копировать"}
          </button>
        </div>
        <pre>
          <code>{visibleJson}</code>
        </pre>
      </div>
    </div>
  );
}
