import type { PolygonFeature } from "@/lib/types";

export function percent(value: number, digits = 1): string {
  return new Intl.NumberFormat("ru-RU", {
    style: "percent",
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  }).format(value);
}

export function number(value: number, digits = 0): string {
  return new Intl.NumberFormat("ru-RU", {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  }).format(value);
}

export function featureCode(feature: PolygonFeature): string {
  const properties = feature.properties;
  return (
    properties.legend_code_manual_anchor ||
    properties.legend_code_ocr_candidate ||
    properties.style_model_top3_candidates?.[0] ||
    properties.nearest_legend_code_candidate ||
    "Без кода"
  );
}

export function evidenceKind(
  feature: PolygonFeature,
): "manual" | "ocr" | "conflict" | "model" {
  const properties = feature.properties;
  if (properties.classification_status.includes("conflict")) return "conflict";
  if (properties.legend_code_manual_anchor) return "manual";
  if (properties.legend_code_ocr_candidate) return "ocr";
  return "model";
}

export function evidenceLabel(feature: PolygonFeature): string {
  const kind = evidenceKind(feature);
  if (kind === "manual") return "Ручной якорь";
  if (kind === "ocr") return "OCR-кандидат";
  if (kind === "conflict") return "Конфликт";
  return "Модель · требует проверки";
}

export function statusDescription(status: string): string {
  if (status.includes("conflicting")) {
    return "Внутри полигона обнаружены разные подписи. Нужна экспертная проверка.";
  }
  if (status.includes("manual")) {
    return "Код подтверждён локальной ручной контрольной точкой.";
  }
  if (status.includes("ocr")) {
    return "Код предложен OCR и пока не считается подтверждённым.";
  }
  return "Автоматическое предложение по цвету и стилю. Требует проверки.";
}
