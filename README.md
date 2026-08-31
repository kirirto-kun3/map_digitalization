# Soviet map digitization — accuracy-v4 proof of concept

## Interactive web demo

A Russian-language report and interactive scan/result viewer is available in [`web/`](web/README.md). It includes the full proof-of-concept narrative, switchable visual overlays, polygon provenance, JSON inspection, verified metrics, limitations and the production roadmap.

The repository also includes a Dockerized upload service. A user can submit a JPEG or PNG map, follow an asynchronous job, compare the generated layers, and download SVG/JSON results. Every run exports a GIS-readable GeoJSON: when an explicit WGS84 bounding box is supplied it contains approximate bbox-based coordinates; otherwise it stays in a clearly marked, ungeoreferenced bottom-left pixel space and never invents a geographic CRS.

## Upload service

Run the complete frontend, API, durable SQLite queue and vectorization worker:

```powershell
docker compose up --build
```

Open <http://localhost:8080>. Uploaded files and results are stored in the `map_data` Docker volume and expire after the configured TTL. See [`docs/UPLOAD_SERVICE_RU.md`](docs/UPLOAD_SERVICE_RU.md) for the API contract, limits, coordinate model and server deployment checklist.

The generic upload pipeline has two profiles. `balanced` keeps output lighter; `detail` retains smaller regions and more vertices. The measured improvement is fidelity to the pipeline's own segmentation raster, not expert geological accuracy.

This repository turns a scanned Soviet geological map into editable, approximately georeferenced GIS vectors. The verified CPU pipeline combines colour segmentation, component-preserving marker-controlled watershed, strict multi-resolution OCR, and a sparse-anchor semantic style model. Every automatic semantic field keeps review-required provenance.

The proof was run on [L-42 (Karsakpay), Geological map of the USSR, 1949, 1:1,000,000](https://www.geokniga.org/maps/632). Obtain the scan only with appropriate authorization and save it as `data/raw/geokniga/L-42_Karsakpay_1949_1M.jpg` before running the pipeline.

![Accuracy-v4 comparison](artifacts/l42_karsakpay_1949/00_comparison.jpg)

## Verified result

- 627 valid, editable Polygon/MultiPolygon features;
- 97.3146% continuous GeoJSON coverage of the valid map interior;
- 99.4556% raster agreement on pixels covered by the repaired/exported geometry;
- zero measurable polygon overlap after deterministic topology repair;
- same-scan boundary self-consistency: 87.31% of automatic boundaries lie within 2 px of a scan edge, versus 44.4783% for a displaced control; this is not expert boundary accuracy;
- 64 strict OCR legend-code candidates: 38/38 spatially matched controls correct, 58.4615% recall over all 65 controls;
- fixed reused 20-point OCR regression result: 12/12 matched correct, 60% recall;
- sparse style model trained on 45 development anchors using the lossless rectified raster: 45% top-1 and 85% top-3 on the fixed 20 regression points;
- OCR-first/style-model-fallback hybrid: 85% top-1 and 95% top-3 on those 20 points;
- nominal 95% Wilson interval for hybrid top-1: 63.96–94.76%; spatial dependence and reuse make it descriptive only, not cross-map accuracy;
- 40.4185% of sheet area associated with a local manual or OCR anchor; this is workflow coverage, not semantic ground truth;
- 55 automated tests pass.

The result demonstrates a strong GIS draft, not fully automatic expert geology. There is no polygon-complete ground truth, external-sheet blind test, surveyed georeferencing, or measured operator correction time. Twenty point labels from one sheet cannot validate all polygon boundaries or generalization.

## Provenance policy

- `legend_code_manual_anchor` records a locally transcribed human label; the polygon boundary remains automatic.
- `legend_code_ocr_candidate` is an automatic whitelist OCR proposal and requires review.
- `style_model_top3_candidates` contains ranked review proposals from the 45-anchor within-sheet model.
- `nearest_legend_code_candidate` is the weaker colour-only heuristic.
- No style-model or colour-only prediction is written as a confirmed class.
- Manual, OCR, model and conflict states remain separate.

## Open the local result

The links below point to generated, Git-ignored local artifacts; they are not repository-hosted files.

- [Comparison viewer](artifacts/l42_karsakpay_1949/viewer.html)
- [Candidate vector polygons](artifacts/l42_karsakpay_1949/geological_unit_candidates.geojson)
- [Manual semantic-anchor overlay](artifacts/l42_karsakpay_1949/05_confirmed_semantic_overlay.jpg)
- [Manual plus OCR candidate overlay](artifacts/l42_karsakpay_1949/06_ocr_semantic_candidates_overlay.jpg)
- [Accuracy OCR candidates and model provenance](artifacts/l42_karsakpay_1949/ocr_unit_code_candidates.json)
- [Machine-readable QA metrics](artifacts/l42_karsakpay_1949/metrics.json)
- [Current accuracy-v4 report in Russian](docs/ACCURACY_V4_RU.md)
- [Full technology and project analysis in Russian](docs/FULL_ANALYSIS_RU.md)
- [Historical v3 accuracy report](docs/ACCURACY_IMPROVEMENTS_RU.md)

The polygon, red-line and map-boundary GeoJSON files open directly in QGIS. Load `01_rectified.jpg` as a raster; its `.jgw` and `.prj` sidecars provide the same approximate placement. `01_rectified_semantic.png` is the lossless, hashed style-model input.

## Reproduce

For the complete headline result, run the Accuracy OCR step first and then the core step. `run_poc.ps1` deliberately produces a geometry-only result when its Git-ignored OCR JSON is absent.

### Core vectorization and semantic ranking

```powershell
python -m pip install -r requirements-lock.txt
powershell -ExecutionPolicy Bypass -File .\run_poc.ps1
```

Equivalent direct command after the OCR JSON exists:

```powershell
python src/vectorize_geological_map.py `
  --input data/raw/geokniga/L-42_Karsakpay_1949_1M.jpg `
  --config configs/l42_karsakpay_1949.json `
  --control-points data/validation/l42_printed_label_points.json `
  --ocr-points artifacts/l42_karsakpay_1949/ocr_unit_code_candidates.json `
  --output artifacts/l42_karsakpay_1949 `
  --work-size 3072 `
  --clusters 30 `
  --majority-kernel 7 `
  --watershed-radius 6 `
  --watershed-preserve-min-area 1000 `
  --frame-margin 24 `
  --min-area 168 `
  --simplify 1.2
```

### Accuracy OCR

OCR is isolated because its current Windows wheels target Python 3.12:

```powershell
py -3.12 -m venv .venv-ocr
.\.venv-ocr\Scripts\python.exe -m pip install -r requirements-ocr.txt
powershell -ExecutionPolicy Bypass -File .\run_ocr.ps1 -Profile Accuracy
powershell -ExecutionPolicy Bypass -File .\run_poc.ps1
```

The OCR-v4 single-thread run took an observed 443.6 seconds. It produced 58 exact-match and 6 fuzzy-match representatives. A same-sheet manual QA gate retains only single-`N` detections with score at least 0.70; this is not external validation. The JSON records Python/RapidOCR/ONNX Runtime/OpenCV/NumPy versions, deterministic settings, and SHA256 hashes for the three ONNX models. A second OCR-v4 full run has not yet established byte-identical OCR reproducibility.

Run all checks with:

```powershell
python -m pytest -q
```

## Method

```mermaid
flowchart LR
  A["Scanned Soviet map"] --> B["Frame rectification at 3072 px"]
  B --> C["CIELAB colour proposals"]
  C --> D["7 px local mode cleanup"]
  D --> E["Component-preserving edge watershed"]
  E --> F["Contours and topology repair"]
  F --> G["Reviewable WGS84 GeoJSON"]
  A --> H["2800/3500 multi-resolution OCR"]
  I["37-code legend whitelist"] --> H
  H --> G
  J["45 development anchors"] --> K["ExtraTrees + RBF-SVM top-3"]
  K --> G
  L["Manual point anchors"] --> G
```

Important v4 changes:

1. The watershed uncertainty radius is 6 px, with one seed restored for every pre-watershed component of at least 1000 px that would otherwise lose all markers.
2. Relative to v3, this setting improves valid coverage and boundary support. Relative to the same 7 px / radius-6 run without component restoration, it retains 41 more polygons at small costs of 0.0581 and 0.0550 percentage points in coverage and support respectively.
3. Accuracy OCR combines a strict 2800 pass with development-selected recall passes at 2800 and 3500, then applies short-code gates and local conflict abstention.
4. The semantic style ensemble is fitted only on the 45-point development split; the reused 20-point same-map regression set is excluded from fitting and is not a blind test.
5. The style model supplies top-3 review candidates only. Its development-selected abstention failed on test and is therefore not used.
6. QA rasterizes actual exported coordinates after repair and verifies geometry validity, ring orientation, overlap, coverage, boundary support and semantic split metrics.

## Benchmark decision

The [SoDUCo historical map vectorization benchmark](https://github.com/soduco/Benchmark_historical_map_vectorization), its [PLOS ONE paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0298217), and the [official pretrained weights](https://github.com/soduco/Benchmark_historical_map_vectorization/releases/tag/pretrain) were reviewed, as was the separate [Xia et al. transformer/contour paper](https://www.sciencedirect.com/science/article/pii/S1569843224001912) supplied with the task. The SoDUCo mini-U-Net responded to useful geological edges but also to grid lines, frames and text; local fusion improved same-scan support by only about 0.2 percentage points at 1536 px. It was not included because the domain mismatch and dependency cost were not justified for this sheet.

For a large paired `scan + GIS` dataset, the next controlled experiment should still compare this classical baseline against U-Net and SegFormer on the same whole-sheet blind split.

## Rights and remaining gates

GeoKniga states that materials are supplied for familiarization and rights remain with authors or rightsholders. The scan and derived artifacts are ignored by Git and should remain internal until rights are cleared.

The L-42 placement comes from sheet nomenclature and four frame corners. Production requires grid-intersection GCPs, the correct historical projection, independent checkpoints and RMSE/CE90. The 450 red-line candidates remain diagnostic rather than a validated fault layer. The decisive business test is whether expert review of the draft is at least 50% faster than digitizing the same sheets from scratch.
