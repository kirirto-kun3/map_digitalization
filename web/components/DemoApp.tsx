"use client";

import {
  ArrowDown,
  ArrowRight,
  BadgeCheck,
  BrainCircuit,
  Braces,
  ChevronRight,
  CircleAlert,
  ExternalLink,
  FileJson2,
  GitCompareArrows,
  Layers3,
  Map,
  MapPinned,
  ScanLine,
  ScanText,
  Shapes,
  ShieldCheck,
  Sparkles,
  Waypoints,
} from "lucide-react";
import Image from "next/image";
import { useCallback, useEffect, useMemo, useState } from "react";
import { ComparisonViewer } from "@/components/ComparisonViewer";
import { JsonExplorer } from "@/components/JsonExplorer";
import { UploadWorkflow } from "@/components/UploadWorkflow";
import { evidenceKind, number, percent } from "@/lib/format";
import type {
  MetricsPayload,
  OcrPayload,
  PolygonCollection,
  PolygonFeature,
} from "@/lib/types";

interface DemoData {
  polygons: PolygonCollection;
  metrics: MetricsPayload;
  ocr: OcrPayload;
}

const PIPELINE_STEPS = [
  {
    icon: ScanLine,
    number: "01",
    title: "Выравнивание",
    text: "Находим рамку листа, выпрямляем скан и задаём приблизительные координаты.",
  },
  {
    icon: GitCompareArrows,
    number: "02",
    title: "Цветовая сегментация",
    text: "CIELAB и локальная фильтрация отделяют геологические заливки от шума печати.",
  },
  {
    icon: Waypoints,
    number: "03",
    title: "Границы",
    text: "Marker-controlled watershed восстанавливает контуры и сохраняет мелкие тела.",
  },
  {
    icon: Shapes,
    number: "04",
    title: "Векторизация",
    text: "Контуры становятся Polygon/MultiPolygon, затем исправляется топология.",
  },
  {
    icon: ScanText,
    number: "05",
    title: "OCR обозначений",
    text: "RapidOCR читает индексы в нескольких масштабах и сверяет их с легендой.",
  },
  {
    icon: BrainCircuit,
    number: "06",
    title: "Семантика",
    text: "ExtraTrees + RBF-SVM предлагают top‑3 класса, сохраняя источник решения.",
  },
  {
    icon: FileJson2,
    number: "07",
    title: "GIS-экспорт",
    text: "GeoJSON открывается в QGIS и остаётся редактируемым для экспертной проверки.",
  },
];

const STACK = [
  {
    label: "Геометрия",
    title: "OpenCV + CIELAB",
    text: "Кластеризация цвета, local mode filter и component-preserving watershed.",
    accent: "ochre",
  },
  {
    label: "Текст",
    title: "RapidOCR · ONNX",
    text: "Три многомасштабных прохода, whitelist из 37 кодов и отказ при конфликтах.",
    accent: "rose",
  },
  {
    label: "Классы",
    title: "ExtraTrees + RBF-SVM",
    text: "Ансамбль по 45 локальным якорям выдаёт review-only top‑3 предложения.",
    accent: "sage",
  },
  {
    label: "Вектор",
    title: "Shapely + GeoJSON",
    text: "Ремонт геометрий, устранение перекрытий и перенос provenance в свойства.",
    accent: "blue",
  },
];

const NEXT_STEPS = [
  {
    title: "Подготовить пары данных",
    text: "Точно совместить сканы и экспертный GIS, добавить маски границ, заливок и линий.",
  },
  {
    title: "Разделить по листам",
    text: "Train, validation и blind test должны содержать разные карты, а не случайные тайлы одного листа.",
  },
  {
    title: "Обучить сегментацию",
    text: "Сравнить U‑Net и SegFormer с текущим baseline на одинаковом sheet-level test.",
  },
  {
    title: "Усилить геопривязку",
    text: "Распознавать координатную сетку, добавлять независимые GCP и считать RMSE/CE90.",
  },
  {
    title: "Проверить 10+ листов",
    text: "Измерить polygon IoU, boundary F1, OCR precision/recall и перенос между сериями карт.",
  },
  {
    title: "Измерить экономию",
    text: "Сравнить полную ручную оцифровку с проверкой черновика. Цель — минимум −50% времени.",
  },
];

export function DemoApp() {
  const [data, setData] = useState<DemoData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<PolygonFeature | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function loadData() {
      try {
        const [polygons, metrics, ocr] = await Promise.all([
          fetch("/data/l42/polygons.geojson").then((response) => response.json()),
          fetch("/data/l42/metrics.json").then((response) => response.json()),
          fetch("/data/l42/ocr.json").then((response) => response.json()),
        ]);
        if (cancelled) return;
        const loadedData = {
          polygons,
          metrics,
          ocr,
        } as DemoData;
        setData(loadedData);
        const firstAnchored =
          loadedData.polygons.features.find(
            (feature) => evidenceKind(feature) === "manual",
          ) ?? loadedData.polygons.features[0];
        setSelected(firstAnchored ?? null);
      } catch {
        if (!cancelled) {
          setError(
            "Не удалось загрузить демо-данные. Проверьте содержимое public/data/l42.",
          );
        }
      }
    }

    void loadData();
    return () => {
      cancelled = true;
    };
  }, []);

  const handleSelect = useCallback((feature: PolygonFeature) => {
    setSelected(feature);
  }, []);

  const headlineMetrics = useMemo(() => {
    if (!data) {
      return [
        { value: "627", label: "валидных полигонов" },
        { value: "97,31%", label: "coverage поля карты" },
        { value: "64", label: "OCR-кандидата" },
        { value: "85 / 95%", label: "hybrid top‑1 / top‑3" },
      ];
    }
    return [
      {
        value: number(data.metrics.qa.polygon_count),
        label: "валидных полигонов",
      },
      {
        value: percent(
          data.metrics.qa.final_geojson_union_valid_data_coverage,
          2,
        ),
        label: "coverage поля карты",
      },
      {
        value: number(data.ocr.statistics.legend_code_candidates),
        label: "OCR-кандидата",
      },
      {
        value: `${percent(
          data.metrics.hybrid_semantic_holdout.top1_accuracy,
          0,
        )} / ${percent(
          data.metrics.hybrid_semantic_holdout.top3_accuracy,
          0,
        )}`,
        label: "hybrid top‑1 / top‑3",
      },
    ];
  }, [data]);

  return (
    <>
      <a className="skip-link" href="#content">
        Перейти к содержанию
      </a>

      <header className="site-header">
        <a className="brand" href="#top" aria-label="Map Digitization — наверх">
          <span className="brand-mark">
            <Layers3 aria-hidden="true" size={19} />
          </span>
          <span>
            <b>Map Digitization</b>
            <small>accuracy‑v4</small>
          </span>
        </a>
        <nav aria-label="Основная навигация">
          <a href="#upload">Загрузить карту</a>
          <a href="#map">Пример</a>
          <a href="#method">Метод</a>
          <a href="#data">JSON</a>
        </nav>
        <a className="header-action" href="#upload">
          Оцифровать карту
          <ArrowRight aria-hidden="true" size={15} />
        </a>
      </header>

      <main id="content">
        <section className="hero section-shell" id="top">
          <div className="hero-grid">
            <div className="hero-copy">
              <div className="eyebrow">
                <span />
                Proof of concept · L‑42 · 1949
              </div>
              <h1>
                Бумажная карта
                <br />
                становится <em>GIS‑данными</em>
              </h1>
              <p className="hero-lead">
                На листе L‑42 проверен полный PoC: полигоны, OCR индексов и
                provenance. Загрузка ниже запускает универсальный геометрический
                baseline — без OCR и семантической классификации.
              </p>
              <div className="hero-actions">
                <a className="button primary" href="#upload">
                  Загрузить свою карту
                  <ArrowDown aria-hidden="true" size={17} />
                </a>
                <a className="button ghost" href="#map">
                  Посмотреть пример
                </a>
              </div>
              <div className="hero-status">
                <ShieldCheck aria-hidden="true" size={18} />
                <span>
                  <b>Human-in-the-loop</b>
                  GIS-черновик, а не готовая экспертная карта
                </span>
              </div>
            </div>

            <div className="hero-visual">
              <div className="visual-meta">
                <span>Лист L‑42 · Карсакпай</span>
                <span>1:1 000 000</span>
              </div>
              <Image
                alt="Исходный скан, автоматическая цветовая сегментация и векторные границы"
                height="707"
                priority
                src="/data/l42/comparison.jpg"
                unoptimized
                width="2048"
              />
              <div className="visual-caption">
                <div>
                  <span className="pulse-dot" />
                  Verified run
                </div>
                <b>Scan → Segmentation → GeoJSON</b>
              </div>
              <span className="coordinate top-left">48°N / 66°E</span>
              <span className="coordinate bottom-right">44°N / 72°E</span>
            </div>
          </div>

          <div className="hero-metrics" aria-label="Главные метрики">
            {headlineMetrics.map((metric) => (
              <div key={metric.label}>
                <strong>{metric.value}</strong>
                <span>{metric.label}</span>
              </div>
            ))}
            <p>
              <CircleAlert aria-hidden="true" size={16} />
              Метрики относятся к одному листу. Coverage — не экспертная
              accuracy.
            </p>
          </div>
        </section>

        <section className="upload-section section-shell" id="upload">
          <div className="section-heading split-heading upload-heading">
            <div>
              <span className="section-index">01 · Попробовать</span>
              <h2>Загрузите карту — получите векторный черновик</h2>
            </div>
            <p>
              JPG или PNG обрабатывается на сервере: цветовые области становятся
              полигонами. Результат можно сравнить со сканом и скачать как
              SVG/GeoJSON. Без bbox слой использует локальные пиксельные
              координаты, с bbox — приблизительные WGS84. OCR и определение
              геологических классов для произвольных загрузок пока не запускаются.
            </p>
          </div>
          <UploadWorkflow />
        </section>

        <section className="proof-section section-shell" id="result">
          <div className="section-heading split-heading">
            <div>
              <span className="section-index">02 · Проверенный результат</span>
              <h2>Что действительно доказано</h2>
            </div>
            <p>
              Геометрия уже пригодна как редактируемая основа. Семантика
              намеренно остаётся кандидатом до проверки специалистом.
            </p>
          </div>

          <div className="proof-grid">
            <article className="proof-card major">
              <div className="proof-icon">
                <MapPinned aria-hidden="true" size={22} />
              </div>
              <span>Геометрия</span>
              <strong>627 / 627</strong>
              <h3>валидных объектов</h3>
              <p>
                Polygon и MultiPolygon без измеримых взаимных перекрытий после
                детерминированного topology repair.
              </p>
              <div className="mini-meter">
                <i style={{ width: "97.3146%" }} />
              </div>
              <small>97,3146% непрерывного покрытия valid interior</small>
            </article>

            <article className="proof-card">
              <div className="proof-icon">
                <ScanText aria-hidden="true" size={22} />
              </div>
              <span>OCR</span>
              <strong>38 / 38</strong>
              <h3>matched-кандидатов верны</h3>
              <p>
                Условная точность только среди сопоставленных точек. Recall по
                всем 65 контролям — 58,46%.
              </p>
              <small>26 кандидатов остаются без ручной проверки</small>
            </article>

            <article className="proof-card dark">
              <div className="proof-icon">
                <BrainCircuit aria-hidden="true" size={22} />
              </div>
              <span>Hybrid</span>
              <strong>85 / 95%</strong>
              <h3>top‑1 / top‑3</h3>
              <p>
                OCR-first, затем style-model. Результат на 20 повторно
                используемых точках того же листа — не blind test.
              </p>
              <small>17/20 top‑1 · 19/20 top‑3</small>
            </article>

            <article className="proof-card note-card">
              <CircleAlert aria-hidden="true" size={22} />
              <div>
                <h3>Честная граница результата</h3>
                <p>
                  Нет полного polygon ground truth, внешнего sheet-test,
                  независимых GCP и измеренного времени коррекции оператором.
                </p>
              </div>
            </article>
          </div>
        </section>

        <section className="map-section" id="map">
          <div className="section-shell">
            <div className="section-heading map-heading">
              <div>
                <span className="section-index">03 · Интерактивное демо</span>
                <h2>Исходный скан и результат — слой к слою</h2>
              </div>
              <div className="map-heading-note">
                <Map aria-hidden="true" size={18} />
                <p>
                  Сравнение работает в координатах изображения. Географическая
                  привязка здесь не оценивается и не накладывается на OSM.
                </p>
              </div>
            </div>

            <ComparisonViewer />
          </div>
        </section>

        <section className="method-section section-shell" id="method">
          <div className="section-heading split-heading">
            <div>
              <span className="section-index">04 · Pipeline L‑42</span>
              <h2>Полная цепочка проверенного листа</h2>
            </div>
            <p>
              На L‑42 каждый этап решает отдельную задачу и сохраняет provenance.
              Универсальная загрузка сейчас использует сегментацию, границы и
              векторизацию; OCR и семантика остаются следующим этапом.
            </p>
          </div>

          <div className="pipeline">
            {PIPELINE_STEPS.map((step) => {
              const Icon = step.icon;
              return (
                <article key={step.number}>
                  <span className="pipeline-number">{step.number}</span>
                  <div className="pipeline-icon">
                    <Icon aria-hidden="true" size={20} />
                  </div>
                  <h3>{step.title}</h3>
                  <p>{step.text}</p>
                  <ChevronRight
                    aria-hidden="true"
                    className="pipeline-arrow"
                    size={17}
                  />
                </article>
              );
            })}
          </div>
        </section>

        <section className="stack-section">
          <div className="section-shell">
            <div className="section-heading split-heading light-heading">
              <div>
                <span className="section-index">05 · Технологии L‑42</span>
                <h2>Что проверено на эталонном листе</h2>
              </div>
              <p>
                Готовая SoDUCo mini‑U‑Net тестировалась, но не вошла в финальную
                схему из‑за domain shift между историческими городскими и
                геологическими картами.
              </p>
            </div>
            <div className="stack-grid">
              {STACK.map((item) => (
                <article className={item.accent} key={item.title}>
                  <span>{item.label}</span>
                  <h3>{item.title}</h3>
                  <p>{item.text}</p>
                </article>
              ))}
            </div>
            <div className="stack-links">
              <a
                href="https://github.com/soduco/Benchmark_historical_map_vectorization"
                rel="noreferrer"
                target="_blank"
              >
                SoDUCo benchmark
                <ExternalLink aria-hidden="true" size={14} />
              </a>
              <a
                href="https://www.sciencedirect.com/science/article/pii/S1569843224001912"
                rel="noreferrer"
                target="_blank"
              >
                Xia et al.
                <ExternalLink aria-hidden="true" size={14} />
              </a>
            </div>
          </div>
        </section>

        <section className="data-section section-shell" id="data">
          <div className="section-heading split-heading">
            <div>
              <span className="section-index">06 · Данные</span>
              <h2>Посмотрите, что лежит в JSON</h2>
            </div>
            <p>
              Выберите полигон в списке, затем изучите его свойства, машинные
              метрики или все 64 OCR-кандидата.
            </p>
          </div>
          {error ? (
            <div className="data-error">{error}</div>
          ) : data ? (
            <JsonExplorer
              metrics={data.metrics}
              onSelect={handleSelect}
              ocr={data.ocr}
              polygons={data.polygons}
              selected={selected}
            />
          ) : (
            <div className="json-placeholder">
              <Braces aria-hidden="true" size={22} />
              JSON появится после загрузки данных.
            </div>
          )}
        </section>

        <section className="next-section" id="next">
          <div className="section-shell">
            <div className="next-intro">
              <span className="section-index">07 · Следующий этап</span>
              <h2>
                Как перейти от одного PoC
                <br />к production-системе
              </h2>
              <p>
                Главный следующий эксперимент — обучить сегментацию на
                совмещённых парах «скан + экспертный GIS» и проверить её на
                целиком невиданных листах.
              </p>
            </div>

            <div className="next-grid">
              {NEXT_STEPS.map((step, index) => (
                <article key={step.title}>
                  <span>{String(index + 1).padStart(2, "0")}</span>
                  <div>
                    <h3>{step.title}</h3>
                    <p>{step.text}</p>
                  </div>
                </article>
              ))}
            </div>

            <div className="decision-bar">
              <div>
                <Sparkles aria-hidden="true" size={20} />
                <span>
                  <b>Критерий успеха пилота</b>
                  Эксперт проверяет черновик минимум в 2 раза быстрее, чем
                  оцифровывает лист с нуля.
                </span>
              </div>
              <a href="/downloads/l42-gis-package.zip" download>
                Скачать GIS-пакет
                <ArrowRight aria-hidden="true" size={16} />
              </a>
            </div>

          </div>
        </section>
      </main>

      <footer>
        <div className="section-shell">
          <div className="footer-brand">
            <span className="brand-mark">
              <Layers3 aria-hidden="true" size={18} />
            </span>
            <div>
              <b>Map Digitization</b>
              <span>Советские карты → проверяемый GIS-черновик</span>
            </div>
          </div>
          <div className="footer-status">
            <BadgeCheck aria-hidden="true" size={17} />
            accuracy‑v4 · 55 automated tests
          </div>
          <a href="#top">
            Наверх
            <ArrowDown
              aria-hidden="true"
              size={15}
              style={{ transform: "rotate(180deg)" }}
            />
          </a>
        </div>
      </footer>
    </>
  );
}
