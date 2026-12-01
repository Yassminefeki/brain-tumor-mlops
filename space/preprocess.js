// Image processing for the in-browser demo: a JavaScript copy of the Python steps, so the
// ONNX model receives exactly what it saw in training. Pure functions, no dependencies;
// tests/test_space.py checks them against the Python implementation (with Node.js).
//
// Images are {data: Float64Array (row-major), height, width}.

/** np.percentile(values, q) with the default "linear" method. */
export function percentile(sorted, q) {
  const pos = ((sorted.length - 1) * q) / 100;
  const lo = Math.floor(pos);
  const hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/** preprocess.normalize_intensity: percentile clipping, then min-max scaling to [0, 1]. */
export function normalizeIntensity(img, clip = [0.5, 99.5]) {
  const sorted = Float64Array.from(img.data).sort();
  const lo = percentile(sorted, clip[0]);
  const hi = percentile(sorted, clip[1]);
  const out = new Float64Array(img.data.length);
  if (hi > lo) {
    for (let i = 0; i < out.length; i++) {
      const v = Math.min(Math.max(img.data[i], lo), hi);
      out[i] = (v - lo) / (hi - lo);
    }
  }
  return { data: out, height: img.height, width: img.width };
}

// One axis of cv2.INTER_AREA (downscaling): each output cell averages the input pixels it
// covers, weighted by the covered fraction.
function areaWeights(inSize, outSize) {
  const scale = 1 / (outSize / inSize); // like OpenCV, so floor() rounds the same way
  const taps = [];
  for (let o = 0; o < outSize; o++) {
    const start = o * scale;
    const end = Math.min((o + 1) * scale, inSize);
    const row = [];
    for (let i = Math.floor(start); i < Math.ceil(end); i++) {
      const w = Math.min(end, i + 1) - Math.max(start, i);
      if (w > 1e-12) row.push([i, w / (end - start)]);
    }
    taps.push(row);
  }
  return taps;
}

// One axis of cv2.INTER_LINEAR (half-pixel centres, clamped at the borders).
function linearWeights(inSize, outSize) {
  const scale = 1 / (outSize / inSize); // like OpenCV, so floor() rounds the same way
  const taps = [];
  for (let o = 0; o < outSize; o++) {
    let f = (o + 0.5) * scale - 0.5;
    let i = Math.floor(f);
    f -= i;
    if (i < 0) {
      i = 0;
      f = 0;
    }
    if (i >= inSize - 1) {
      i = inSize - 1;
      f = 0;
    }
    taps.push(f > 0 ? [[i, 1 - f], [i + 1, f]] : [[i, 1]]);
  }
  return taps;
}

function separable(img, outH, outW, rowsTaps, colsTaps) {
  const tmp = new Float64Array(img.height * outW); // resize the columns of every row
  for (let y = 0; y < img.height; y++) {
    for (let x = 0; x < outW; x++) {
      let s = 0;
      for (const [i, w] of colsTaps[x]) s += img.data[y * img.width + i] * w;
      tmp[y * outW + x] = s;
    }
  }
  const out = new Float64Array(outH * outW); // then the rows
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      let s = 0;
      for (const [i, w] of rowsTaps[y]) s += tmp[i * outW + x] * w;
      out[y * outW + x] = s;
    }
  }
  return { data: out, height: outH, width: outW };
}

// One axis of OpenCV's INTER_AREA when the image is enlarged on some axis: a bilinear
// variant whose fraction is computed from cell edges (cv::resize generic path, area_mode).
function areaLinearWeights(inSize, outSize) {
  const inv = outSize / inSize;
  const scale = 1 / inv; // computed like OpenCV (not inSize / outSize): same rounding
  const taps = [];
  for (let o = 0; o < outSize; o++) {
    let i = Math.floor(o * scale);
    let f = o + 1 - (i + 1) * inv;
    f = f <= 0 ? 0 : f - Math.floor(f);
    if (i < 0) {
      i = 0;
      f = 0;
    }
    if (i >= inSize - 1) {
      i = inSize - 1;
      f = 0;
    }
    taps.push(f > 0 ? [[i, 1 - f], [i + 1, f]] : [[i, 1]]);
  }
  return taps;
}

/** preprocess.resize for images: cv2 INTER_AREA when the height shrinks, else INTER_LINEAR. */
export function resize(img, size) {
  if (img.height === size && img.width === size) return img;
  let taps = linearWeights;
  if (img.height > size) {
    // OpenCV's true area averaging needs both axes shrunk (or kept); otherwise it falls
    // back to its area-flavoured bilinear on both axes.
    taps = img.width >= size ? areaWeights : areaLinearWeights;
  }
  return separable(img, size, size, taps(img.height, size), taps(img.width, size));
}

/** preprocess.preprocess_image: the tensor the model expects, (size × size) in [0, 1]. */
export function preprocessImage(img, size = 224, clip = [0.5, 99.5]) {
  const out = resize(normalizeIntensity(img, clip), size);
  const data = new Float32Array(out.data.length);
  for (let i = 0; i < data.length; i++) data[i] = Math.min(Math.max(out.data[i], 0), 1);
  return { data, height: size, width: size };
}

/** Grad-CAM map of one class (h × w, before ReLU) -> heat map (size × size) in [0, 1].
 *  ReLU, bilinear upsampling like torch interpolate(align_corners=False), min-max. */
export function camHeatmap(cam, h, w, size) {
  const relu = Float64Array.from(cam, (v) => Math.max(v, 0));
  const axis = (inSize) => {
    const scale = inSize / size;
    return Array.from({ length: size }, (_, o) => {
      const src = Math.max((o + 0.5) * scale - 0.5, 0);
      const i0 = Math.floor(src);
      const i1 = Math.min(i0 + 1, inSize - 1);
      return [i0, i1, src - i0];
    });
  };
  const ys = axis(h);
  const xs = axis(w);
  const out = new Float64Array(size * size);
  let min = Infinity;
  let max = -Infinity;
  for (let y = 0; y < size; y++) {
    const [y0, y1, ly] = ys[y];
    for (let x = 0; x < size; x++) {
      const [x0, x1, lx] = xs[x];
      const top = relu[y0 * w + x0] * (1 - lx) + relu[y0 * w + x1] * lx;
      const bottom = relu[y1 * w + x0] * (1 - lx) + relu[y1 * w + x1] * lx;
      const v = top * (1 - ly) + bottom * ly;
      out[y * size + x] = v;
      min = Math.min(min, v);
      max = Math.max(max, v);
    }
  }
  for (let i = 0; i < out.length; i++) {
    out[i] = max - min > 0 ? (out[i] - min) / (max - min) : out[i] - min;
  }
  return out;
}

// matplotlib "jet" colour map (segment data).
const JET = {
  r: [[0, 0], [0.35, 0], [0.66, 1], [0.89, 1], [1, 0.5]],
  g: [[0, 0], [0.125, 0], [0.375, 1], [0.64, 1], [0.91, 0], [1, 0]],
  b: [[0, 0.5], [0.11, 1], [0.34, 1], [0.65, 0], [1, 0]],
};

function segment(points, x) {
  for (let i = 1; i < points.length; i++) {
    const [x1, y1] = points[i];
    if (x <= x1) {
      const [x0, y0] = points[i - 1];
      return y0 + ((y1 - y0) * (x - x0)) / (x1 - x0);
    }
  }
  return points[points.length - 1][1];
}

/** matplotlib get_cmap("jet") with its 256 levels: value in [0, 1] -> [r, g, b] in [0, 1]. */
export function jet(value) {
  const x = Math.min(Math.floor(Math.min(Math.max(value, 0), 1) * 256), 255) / 255;
  return [segment(JET.r, x), segment(JET.g, x), segment(JET.b, x)];
}

/** gradcam.overlay: grayscale image blended with the jet heat map -> RGBA bytes. */
export function overlay(gray, heat, alpha = 0.45) {
  const rgba = new Uint8ClampedArray(gray.length * 4);
  for (let i = 0; i < gray.length; i++) {
    const c = jet(heat[i]);
    for (let k = 0; k < 3; k++) {
      rgba[i * 4 + k] = Math.round(((1 - alpha) * gray[i] + alpha * c[k]) * 255);
    }
    rgba[i * 4 + 3] = 255;
  }
  return rgba;
}

/** PIL Image.convert("L") on RGBA bytes: ITU-R 601-2 luma, PIL's integer rounding. */
export function rgbaToGray(rgba, height, width) {
  const data = new Float64Array(height * width);
  for (let i = 0; i < data.length; i++) {
    const [r, g, b] = [rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]];
    data[i] = (r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16;
  }
  return { data, height, width };
}

/** MATLAB stores arrays column-major: an HDF5 dataset of shape [a, b] is the image
 *  transposed (mat_io.read_mat applies .T). */
export function fromMatlab(values, shape) {
  const [rows, cols] = shape; // stored shape
  const data = new Float64Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) data[c * rows + r] = values[r * cols + c];
  }
  return { data, height: cols, width: rows };
}
