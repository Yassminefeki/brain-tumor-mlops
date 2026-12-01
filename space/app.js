// In-browser demo: reads a slice (.mat / .png / .jpg), preprocesses it like the Python
// pipeline (preprocess.js), runs the ONNX model with ONNX Runtime Web and draws Grad-CAM.
// The model comes from the Hugging Face Hub repository named in config.json.
import {
  camHeatmap,
  fromMatlab,
  overlay,
  preprocessImage,
  rgbaToGray,
} from "./preprocess.js";

const ORT_VERSION = "1.31.1";
const H5WASM_URL = "https://cdn.jsdelivr.net/npm/h5wasm@0.10.3/dist/esm/hdf5_hl.js";

const $ = (id) => document.getElementById(id);
let session = null;
let meta = null;
let h5wasm = null;

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

function setBusy(busy) {
  document.querySelectorAll("button, input").forEach((el) => {
    el.disabled = busy;
  });
}

async function loadModel() {
  const config = await (await fetch("config.json", { cache: "no-store" })).json();
  const base =
    config.model_base_url ||
    `https://huggingface.co/${config.model_repo_id}/resolve/${config.model_revision || "main"}/`;
  const metaResponse = await fetch(`${base}model.json`);
  if (!metaResponse.ok) throw new Error(`model.json not found (${metaResponse.status})`);
  meta = await metaResponse.json();
  ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  session = await ort.InferenceSession.create(`${base}${meta.file}`, {
    executionProviders: ["wasm"],
  });
  const where = config.model_repo_id
    ? `${config.model_repo_id}@${config.model_revision || "main"}`
    : base;
  $("model-info").textContent = `Model: ${meta.model_name}${
    meta.run_name ? ` (run ${meta.run_name})` : ""
  } from ${where}.`;
}

async function readMat(bytes, name) {
  // MATLAB v7.3 .mat files are HDF5: read with h5wasm (loaded on first use).
  if (!h5wasm) {
    const module = await import(H5WASM_URL);
    const { FS } = await module.default.ready; // the virtual file system comes from ready
    h5wasm = { File: module.default.File, FS };
  }
  const path = `/upload-${Date.now()}-${name.replace(/[^\w.-]/g, "_")}`;
  h5wasm.FS.writeFile(path, bytes);
  const file = new h5wasm.File(path, "r");
  try {
    const dataset = file.get("cjdata/image");
    if (!dataset) throw new Error("not a Figshare brain-tumour .mat file (no cjdata/image)");
    return fromMatlab(dataset.value, dataset.shape);
  } finally {
    file.close();
    h5wasm.FS.unlink(path);
  }
}

async function readPicture(blob) {
  const bitmap = await createImageBitmap(blob, {
    colorSpaceConversion: "none",
    premultiplyAlpha: "none",
  });
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bitmap, 0, 0);
  const { data } = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
  return rgbaToGray(data, bitmap.height, bitmap.width);
}

function draw(canvasId, rgba, size) {
  const ctx = $(canvasId).getContext("2d");
  ctx.putImageData(new ImageData(rgba, size, size), 0, 0);
}

function showResult(probs, pre, cam, camDims) {
  const names = meta.class_names;
  const order = [...probs.keys()].sort((a, b) => probs[b] - probs[a]);
  const best = order[0];
  $("label").textContent = names[best];
  $("confidence").textContent = `${(probs[best] * 100).toFixed(1)} %`;
  $("bars").replaceChildren(
    ...order.map((i) => {
      const li = document.createElement("li");
      li.innerHTML = `<span>${names[i]}</span><div class="bar"><div style="width:${(
        probs[i] * 100
      ).toFixed(1)}%"></div></div><span class="value">${(probs[i] * 100).toFixed(1)} %</span>`;
      return li;
    }),
  );

  const size = meta.image_size;
  const gray = new Uint8ClampedArray(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    gray.fill(Math.round(pre.data[i] * 255), i * 4, i * 4 + 3);
    gray[i * 4 + 3] = 255;
  }
  draw("input-canvas", gray, size);
  const [h, w] = camDims;
  const heat = camHeatmap(cam.subarray(best * h * w, (best + 1) * h * w), h, w, size);
  draw("cam-canvas", overlay(pre.data, heat), size);
  $("result").hidden = false;
}

async function analyse(bytes, name) {
  if (!session) return;
  setBusy(true);
  setStatus(`Analysing ${name}…`);
  try {
    const image = name.toLowerCase().endsWith(".mat")
      ? await readMat(bytes, name)
      : await readPicture(new Blob([bytes]));
    const size = meta.image_size;
    const pre = preprocessImage(image, size, meta.clip_percentiles);
    const input = new ort.Tensor("float32", pre.data, [1, 1, size, size]);
    const out = await session.run({ image: input });
    showResult(Array.from(out.probs.data), pre, out.cam.data, out.cam.dims.slice(2));
    setStatus(`${name}: ${image.height} × ${image.width} pixels.`);
  } catch (err) {
    console.error(err);
    setStatus(`Could not read ${name}: ${err.message}`, true);
  } finally {
    setBusy(false);
  }
}

function wireInputs() {
  $("file").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (file) await analyse(new Uint8Array(await file.arrayBuffer()), file.name);
    e.target.value = "";
  });
  const drop = $("drop");
  drop.addEventListener("dragover", (e) => {
    e.preventDefault();
    drop.classList.add("over");
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", async (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    const file = e.dataTransfer.files[0];
    if (file) await analyse(new Uint8Array(await file.arrayBuffer()), file.name);
  });
  document.querySelectorAll("[data-example]").forEach((button) => {
    button.addEventListener("click", async () => {
      const name = `${button.dataset.example}.mat`;
      const response = await fetch(`examples/${name}`);
      await analyse(new Uint8Array(await response.arrayBuffer()), name);
    });
  });
}

wireInputs();
setBusy(true);
loadModel()
  .then(() => {
    setBusy(false);
    setStatus("Ready: choose a file or an example.");
  })
  .catch((err) => {
    console.error(err);
    setStatus(`The model could not be loaded: ${err.message}`, true);
  });
