import type {
  Feature,
  FeatureCollection,
  MultiPolygon,
  Polygon,
} from "geojson";

export interface PolygonProperties {
  id: number;
  class_id: number;
  class_hex: string;
  area_px_equivalent: number;
  area_km2_approx: number;
  classification_status: string;
  geometry_repaired: boolean;
  topology_overlap_clipped?: boolean;
  legend_code_manual_anchor?: string | null;
  legend_code_ocr_candidate?: string | null;
  nearest_legend_code_candidate?: string | null;
  nearest_legend_description_ru?: string | null;
  runner_up_legend_code_candidate?: string | null;
  legend_colour_confidence_heuristic?: number;
  style_model_top3_candidates?: string[];
  style_model_rank_scores?: number[];
  style_model_status?: string;
  style_model_provenance?: string;
  semantic_provenance?: string;
  ocr_semantic_status?: string;
  ocr_semantic_provenance?: string;
  ocr_score_mean?: number;
  printed_label_code_votes?: Record<string, number>;
  ocr_label_code_votes?: Record<string, number>;
  [key: string]: unknown;
}

export type PolygonFeature = Feature<
  Polygon | MultiPolygon,
  PolygonProperties
>;
export type PolygonCollection = FeatureCollection<
  Polygon | MultiPolygon,
  PolygonProperties
>;

export interface OcrPoint {
  x: number;
  y: number;
  code: string;
  ocr_text: string;
  ocr_score: number;
  match_method: string;
  edit_distance: number;
  ocr_pass: string;
  ocr_resolution: number;
  single_character: boolean;
  ensemble_support: number;
  raw_ensemble_support: number;
  [key: string]: unknown;
}

export interface OcrPayload {
  pipeline_version: string;
  map_id: string;
  coordinate_size: number;
  points: OcrPoint[];
  statistics: {
    legend_code_candidates: number;
    exact_matches: number;
    fuzzy_matches: number;
    single_n_candidates: number;
    validation_warning: string;
    [key: string]: unknown;
  };
  [key: string]: unknown;
}

export interface MetricsPayload {
  pipeline_version: string;
  elapsed_seconds: number;
  qa: {
    polygon_count: number;
    final_geojson_union_valid_data_coverage: number;
    rasterized_vector_agreement_on_covered: number;
    final_geojson_overlap_sheet_share: number;
    [key: string]: unknown;
  };
  boundary_support: {
    metric_kind: string;
    edge_supported_boundary_share: number;
    shifted_control_share: number;
    interpretation_warning: string;
    [key: string]: unknown;
  };
  ocr_validation: {
    ocr_candidates: number;
    matched_manual_controls: number;
    correct_matched_controls: number;
    manual_control_recall: number;
    warning: string;
    [key: string]: unknown;
  };
  semantic_style_holdout: {
    top1_accuracy: number;
    top3_accuracy: number;
    test_points: number;
    warning: string;
    [key: string]: unknown;
  };
  hybrid_semantic_holdout: {
    test_points: number;
    correct_predictions: number;
    top1_accuracy: number;
    top3_correct_predictions: number;
    top3_accuracy: number;
    warning: string;
    [key: string]: unknown;
  };
  georeferencing_validation: {
    method: string;
    gcp_count: number;
    independent_checkpoint_count: number;
    rmse_m: number | null;
    status: string;
  };
  limitations: string[];
  [key: string]: unknown;
}
