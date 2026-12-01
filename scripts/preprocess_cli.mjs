// Runs space/preprocess.js (the browser demo's preprocessing) on a JSON request read from
// stdin and prints JSON. Used by tests/test_space.py (comparison with the Python pipeline) and
// by the deployment smoke test (scripts/deploy_space.py), so both exercise the shipped code.
import { readFileSync } from "node:fs";

import {
  camHeatmap,
  fromMatlab,
  jet,
  preprocessImage,
  rgbaToGray,
} from "../space/preprocess.js";

const req = JSON.parse(readFileSync(0, "utf8"));
const out = {};
if (req.matlab) {
  const img = fromMatlab(req.matlab.values, req.matlab.shape);
  out.matlab = { data: Array.from(img.data), height: img.height, width: img.width };
}
if (req.image) {
  const img = { data: Float64Array.from(req.image.data), height: req.image.height, width: req.image.width };
  out.preprocessed = Array.from(preprocessImage(img, req.size, req.clip).data);
}
if (req.cam) out.heatmap = Array.from(camHeatmap(req.cam.data, req.cam.h, req.cam.w, req.size));
if (req.jet) out.jet = req.jet.map(jet);
if (req.rgba) out.gray = Array.from(rgbaToGray(req.rgba.data, req.rgba.height, req.rgba.width).data);
process.stdout.write(JSON.stringify(out));
