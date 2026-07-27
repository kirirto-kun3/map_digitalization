import { access, readFile, stat } from "node:fs/promises";
import path from "node:path";
import process from "node:process";

const root = process.cwd();
const dataDirectory = path.join(root, "public", "data", "l42");
const downloadPath = path.join(
  root,
  "public",
  "downloads",
  "l42-gis-package.zip",
);

async function readJson(name) {
  return JSON.parse(
    await readFile(path.join(dataDirectory, name), { encoding: "utf8" }),
  );
}

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

const [polygons, metrics, ocr] = await Promise.all([
  readJson("polygons.geojson"),
  readJson("metrics.json"),
  readJson("ocr.json"),
]);

assert(polygons.type === "FeatureCollection", "GeoJSON must be a FeatureCollection");
assert(polygons.features.length === 627, "Expected exactly 627 polygon features");
assert(
  polygons.features.every((feature) =>
    ["Polygon", "MultiPolygon"].includes(feature.geometry?.type),
  ),
  "Every exported feature must be Polygon or MultiPolygon",
);
assert(
  polygons.features.every((feature) =>
    /^#[0-9a-f]{6}$/i.test(feature.properties?.class_hex ?? ""),
  ),
  "Every polygon must contain a valid class_hex",
);
assert(
  metrics.qa.polygon_count === polygons.features.length,
  "metrics.json polygon_count must match GeoJSON",
);
assert(
  metrics.qa.final_geojson_union_valid_data_coverage === 0.973146,
  "Unexpected final coverage value",
);
assert(
  ocr.points.length === 64 &&
    ocr.statistics.exact_matches + ocr.statistics.fuzzy_matches === 64,
  "OCR JSON must contain the verified 64 candidates",
);

await Promise.all([
  access(path.join(dataDirectory, "raster.jpg")),
  access(path.join(dataDirectory, "comparison.jpg")),
  access(path.join(dataDirectory, "boundary.geojson")),
  access(path.join(dataDirectory, "lines.geojson")),
  access(path.join(dataDirectory, "overlays", "colour-clusters.png")),
  access(path.join(dataDirectory, "overlays", "polygon-candidates.jpg")),
  access(path.join(dataDirectory, "overlays", "line-candidates.jpg")),
  access(path.join(dataDirectory, "overlays", "manual-anchors.jpg")),
  access(path.join(dataDirectory, "overlays", "manual-ocr-candidates.jpg")),
  access(downloadPath),
]);

const archive = await stat(downloadPath);
assert(archive.size > 1_000_000, "GIS download archive looks incomplete");

console.log(
  `Demo data OK: ${polygons.features.length} polygons, ${ocr.points.length} OCR candidates, ${(archive.size / 1_000_000).toFixed(1)} MB GIS package.`,
);
