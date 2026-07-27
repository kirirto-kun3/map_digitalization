"use client";

import {
  Eye,
  EyeOff,
  Info,
  Layers3,
  ScanLine,
  SlidersHorizontal,
} from "lucide-react";
import Image from "next/image";
import { useMemo, useState } from "react";

const OVERLAYS = [
  {
    value: "polygon-candidates",
    label: "Векторные границы",
    src: "/data/l42/overlays/polygon-candidates.jpg",
    description: "Автоматические Polygon/MultiPolygon поверх исходного листа",
  },
  {
    value: "colour-clusters",
    label: "Цветовая сегментация",
    src: "/data/l42/overlays/colour-clusters.png",
    description: "30 CIELAB-кластеров после фильтрации печатного шума",
  },
  {
    value: "line-candidates",
    label: "Линейные кандидаты",
    src: "/data/l42/overlays/line-candidates.jpg",
    description: "Диагностические линии — не подтверждённые разломы",
  },
  {
    value: "manual-anchors",
    label: "Ручные якоря",
    src: "/data/l42/overlays/manual-anchors.jpg",
    description: "Полигоны с локально подтверждёнными печатными кодами",
  },
  {
    value: "manual-ocr-candidates",
    label: "Ручные + OCR",
    src: "/data/l42/overlays/manual-ocr-candidates.jpg",
    description: "Ручные якоря и дополнительные strict-whitelist OCR-кандидаты",
  },
] as const;

export function ComparisonViewer() {
  const [layer, setLayer] =
    useState<(typeof OVERLAYS)[number]["value"]>("polygon-candidates");
  const [opacity, setOpacity] = useState(64);
  const [visible, setVisible] = useState(true);

  const current = useMemo(
    () => OVERLAYS.find((item) => item.value === layer) ?? OVERLAYS[0],
    [layer],
  );

  return (
    <div className="comparison-viewer">
      <div className="comparison-toolbar">
        <label className="viewer-layer-select">
          <Layers3 aria-hidden="true" size={17} />
          <span>Результат</span>
          <select
            onChange={(event) =>
              setLayer(
                event.target.value as (typeof OVERLAYS)[number]["value"],
              )
            }
            value={layer}
          >
            {OVERLAYS.map((item) => (
              <option key={item.value} value={item.value}>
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
          aria-pressed={!visible}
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

      <div className="comparison-layout">
        <div
          aria-label="Сравнение исходного скана с результатом оцифровки"
          className="comparison-canvas"
          role="img"
        >
          <Image
            alt="Выпрямленный исходный скан геологической карты L-42"
            fill
            sizes="(max-width: 900px) 100vw, 75vw"
            src="/data/l42/raster.jpg"
            unoptimized
          />
          <Image
            alt={current.label}
            className="comparison-result"
            fill
            key={current.src}
            sizes="(max-width: 900px) 100vw, 75vw"
            src={current.src}
            style={{
              opacity: visible ? opacity / 100 : 0,
            }}
            unoptimized
          />
          <div className="comparison-corner source">
            <ScanLine aria-hidden="true" size={14} />
            Исходный растр
          </div>
          <div className="comparison-corner result">
            <span />
            {current.label}
          </div>
        </div>

        <aside className="comparison-info">
          <span className="evidence-chip model">Live comparison</span>
          <h3>{current.label}</h3>
          <p>{current.description}</p>

          <dl>
            <div>
              <dt>Базовый слой</dt>
              <dd>01_rectified.jpg</dd>
            </div>
            <div>
              <dt>Система просмотра</dt>
              <dd>Координаты изображения</dd>
            </div>
            <div>
              <dt>Объекты</dt>
              <dd>627 Polygon/MultiPolygon</dd>
            </div>
          </dl>

          <div className="comparison-warning">
            <Info aria-hidden="true" size={17} />
            <p>
              Здесь оценивается совмещение результата со сканом. Приблизительная
              географическая привязка намеренно не накладывается на современную
              подложку.
            </p>
          </div>
        </aside>
      </div>
    </div>
  );
}
