param(
    [string]$InputMap = "data/raw/geokniga/L-42_Karsakpay_1949_1M.jpg",
    [string]$OutputDir = "artifacts/l42_karsakpay_1949",
    [string]$OcrPoints = "artifacts/l42_karsakpay_1949/ocr_unit_code_candidates.json"
)

$ErrorActionPreference = "Stop"
$Arguments = @(
    "src/vectorize_geological_map.py",
    "--input", $InputMap,
    "--config", "configs/l42_karsakpay_1949.json",
    "--control-points", "data/validation/l42_printed_label_points.json",
    "--output", $OutputDir,
    "--work-size", "3072",
    "--clusters", "30",
    "--majority-kernel", "7",
    "--watershed-radius", "6",
    "--watershed-preserve-min-area", "1000",
    "--frame-margin", "24",
    "--min-area", "168",
    "--simplify", "1.2"
)
if (Test-Path -LiteralPath $OcrPoints) {
    $Arguments += @("--ocr-points", $OcrPoints)
}
python @Arguments
