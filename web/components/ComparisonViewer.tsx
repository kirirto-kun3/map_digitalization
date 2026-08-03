"use client";

import {
  Eye,
  EyeOff,
  Info,
  Layers3,
  ScanLine,
  SlidersHorizontal,
} from "lucide-react";
import { useMemo, useState } from "react";

export interface ComparisonLayer {
  id: string;
  label: string;
  src: string;
  description: string;
}

export interface ComparisonFact {
  label: string;
  value: string;
}

interface ComparisonViewerProps {
  sourceSrc?: string;
  sourceAlt?: string;
  sourceLabel?: string;
  layers?: readonly ComparisonLayer[];
  facts?: readonly ComparisonFact[];
  badge?: string;
  warning?: string;
  initialLayerId?: string;
}

const DEMO_LAYERS: readonly ComparisonLayer[] = [
  {
    id: "polygon-candidates",
    label: "Векторные границы",
    src: "/data/l42/overlays/polygon-candidates.jpg",
    description: "Автоматические Polygon/MultiPolygon поверх исходного листа",
  },
  {
    id: "colour-clusters",
    label: "Цветовая сегментация",
    src: "/data/l42/overlays/colour-clusters.png",
    description: "30 CIELAB-кластеров после фильтрации печатного шума",
  },
  {
    id: "line-candidates",
    label: "Линейные кандидаты",
    src: "/data/l42/overlays/line-candidates.jpg",
    description: "Диагностические линии — не подтверждённые разломы",
  },
  {
    id: "manual-anchors",
    label: "Ручные якоря",
    src: "/data/l42/overlays/manual-anchors.jpg",
    description: "Полигоны с локально подтверждёнными печатными кодами",
  },
  {
    id: "manual-ocr-candidates",
    label: "Ручные + OCR",
    src: "/data/l42/overlays/manual-ocr-candidates.jpg",
    description: "Ручные якоря и дополнительные strict-whitelist OCR-кандидаты",
  },
];

const DEMO_FACTS: readonly ComparisonFact[] = [
  { label: "Базовый слой", value: "01_rectified.jpg" },
  { label: "Система просмотра", value: "Координаты изображения" },
  { label: "Объекты", value: "627 Polygon/MultiPolygon" },
];

export function ComparisonViewer({
  sourceSrc = "/data/l42/raster.jpg",
  sourceAlt = "Выпрямленный исходный скан геологической карты L-42",
  sourceLabel = "Исходный растр",
  layers = DEMO_LAYERS,
  facts = DEMO_FACTS,
  badge = "Live comparison",
  warning =
    "Здесь оценивается совмещение результата со сканом. Приблизительная географическая привязка намеренно не накладывается на современную подложку.",
  initialLayerId,
}: ComparisonViewerProps) {
  const fallbackLayerId = initialLayerId ?? layers[0]?.id ?? "";
  const [layerId, setLayerId] = useState(fallbackLayerId);
  const [opacity, setOpacity] = useState(64);
  const [visible, setVisible] = useState(true);

  const current = useMemo(
    () =>
      layers.find((item) => item.id === layerId) ??
      layers.find((item) => item.id === initialLayerId) ??
      layers[0],
    [initialLayerId, layerId, layers],
  );

  const accessibleLabel = current
    ? visible
      ? `${sourceAlt}. Поверх показан слой «${current.label}» с прозрачностью ${opacity} процентов.`
      : `${sourceAlt}. Слой «${current.label}» скрыт.`
    : sourceAlt;

  return (
    <div className="comparison-viewer">
      {current ? (
        <div className="comparison-toolbar">
          <label className="viewer-layer-select">
            <Layers3 aria-hidden="true" size={17} />
            <span>Результат</span>
            <select
              onChange={(event) => setLayerId(event.target.value)}
              value={current.id}
            >
              {layers.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.label}
                </option>
              ))}
            </select>
          </label>

          <label className="viewer-opacity">
            <SlidersHorizontal aria-hidden="true" size={17} />
            <span>Прозрачность</span>
            <input
              aria-label="Прозрачность слоя результата"
              max="100"
              min="0"
              onChange={(event) => setOpacity(Number(event.target.value))}
              type="range"
              value={opacity}
            />
            <output>{opacity}%</output>
          </label>

          <button
            aria-label="Показывать слой результата"
            aria-pressed={visible}
            onClick={() => setVisible((value) => !value)}
            type="button"
          >
            {visible ? (
              <EyeOff aria-hidden="true" size={17} />
            ) : (
              <Eye aria-hidden="true" size={17} />
            )}
            {visible ? "Скрыть результат" : "Показать результат"}
          </button>
        </div>
      ) : null}

      <div className="comparison-layout">
        <div
          aria-label={accessibleLabel}
          className="comparison-canvas"
          role="img"
        >
          {/* Runtime job assets can be served by a separate processing host. */}
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img alt="" aria-hidden="true" src={sourceSrc} />
          {current ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              alt=""
              aria-hidden="true"
              className="comparison-result"
              key={current.src}
              src={current.src}
              style={{ opacity: visible ? opacity / 100 : 0 }}
            />
          ) : null}
          <div className="comparison-corner source">
            <ScanLine aria-hidden="true" size={14} />
            {sourceLabel}
          </div>
          {current ? (
            <div className="comparison-corner result">
              <span />
              {current.label}
            </div>
          ) : null}
        </div>

        <aside className="comparison-info">
          <span className="evidence-chip model">{badge}</span>
          <h3>{current?.label ?? "Исходный скан"}</h3>
          <p>
            {current?.description ??
              "Сервис завершил обработку, но не вернул визуальный слой для наложения."}
          </p>

          {facts.length ? (
            <dl>
              {facts.map((fact) => (
                <div key={fact.label}>
                  <dt>{fact.label}</dt>
                  <dd>{fact.value}</dd>
                </div>
              ))}
            </dl>
          ) : null}

          <div className="comparison-warning">
            <Info aria-hidden="true" size={17} />
            <p>{warning}</p>
          </div>
        </aside>
      </div>
    </div>
  );
}
