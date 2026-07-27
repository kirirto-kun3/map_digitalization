param(
    [string]$InputMap = "data/raw/geokniga/L-42_Karsakpay_1949_1M.jpg",
    [string]$OutputFile = "artifacts/l42_karsakpay_1949/ocr_unit_code_candidates.json",
    [string]$Python = ".venv-ocr/Scripts/python.exe",
    [ValidateSet("Accuracy", "Legacy")]
    [string]$Profile = "Accuracy"
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path -LiteralPath $Python)) {
    throw "OCR environment not found at $Python. Create it with: py -3.12 -m venv .venv-ocr"
}
$Arguments = @(
    "src/extract_printed_unit_codes.py",
    "--input", $InputMap,
    "--config", "configs/l42_karsakpay_1949.json",
    "--output", $OutputFile
)
if ($Profile -eq "Accuracy") {
    $Arguments += "--accuracy-mode"
}
else {
    # Exact backwards-compatible v2 pass for fast diagnostics.
    $Arguments += @(
        "--rectified-size", "2800",
        "--min-ocr-score", "0.45",
        "--tile-sizes", "700", "900", "1100",
        "--tile-overlap", "140"
    )
}
& $Python @Arguments
