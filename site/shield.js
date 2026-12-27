// Worker: the paper's SHIELD network. It takes a while, so it runs beside the monitor and never delays it.
import {ort, session, normalise, clamp, R_EYE, L_EYE} from './common.js';
const SIZE = 224, net = session('shield_final.onnx');

// Weights of cv2.resize(INTER_AREA) along one axis: for each output pixel a list of [source index, weight]
function areaWeights(n, m, shrink) {
  const s = n / m, out = [];
  for (let i = 0; i < m; i++) {
    const w = [];
    if (shrink) { const a = i * s, b = Math.min(n, a + s); for (let j = Math.floor(a); j < b - 1e-9; j++) w.push([j, (Math.min(b, j + 1) - Math.max(a, j)) / (b - a)]); }
    else { const j = Math.floor(i * s); let f = i + 1 - (j + 1) / s; f = f <= 0 ? 0 : f - Math.floor(f); w.push([j, 1 - f]); if (f && j + 1 < n) w.push([j + 1, f]); }
    out.push(w);
  }
  return out;
}
function resizeCrop(img, x0, y0, x1, y1) {
  x0 = Math.max(0, Math.trunc(x0)); y0 = Math.max(0, Math.trunc(y0)); x1 = Math.min(img.width, Math.trunc(x1)); y1 = Math.min(img.height, Math.trunc(y1));
  const w = x1 - x0, h = y1 - y0; if (w < 8 || h < 8) return null;
  const shrink = w >= SIZE && h >= SIZE, wx = areaWeights(w, SIZE, shrink), wy = areaWeights(h, SIZE, shrink);
  const mid = new Float32Array(h * SIZE * 3), out = new Uint8Array(SIZE * SIZE * 3);
  for (let y = 0; y < h; y++) for (let x = 0; x < SIZE; x++) for (const [j, k] of wx[x]) for (let c = 0; c < 3; c++)
    mid[(y * SIZE + x) * 3 + c] += k * img.data[((y0 + y) * img.width + x0 + j) * 4 + c];
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE * 3; x++) { let v = 0; for (const [j, k] of wy[y]) v += k * mid[j * SIZE * 3 + x]; out[y * SIZE * 3 + x] = clamp(Math.round(v), 0, 255); }
  return out;
}

// Contrast step from the paper: CLAHE (clip 2.0, 8x8 tiles) on the lightness channel of a 224x224 image
const LIN = Float64Array.from({length: 256}, (_, i) => { const v = i / 255; return v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4; });
const fwd = v => v > .008856 ? Math.cbrt(v) : 7.787 * v + 16 / 116, inv = v => v > .206893 ? v ** 3 : (v - 16 / 116) / 7.787;
const gam = v => clamp(Math.round(255 * (v <= .0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - .055)), 0, 255);
function clahe(rgb) {
  const N = SIZE * SIZE, T = 8, S = SIZE / T, area = S * S, light = new Uint8Array(N), A = new Float64Array(N), B = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const r = LIN[rgb[i * 3]], g = LIN[rgb[i * 3 + 1]], b = LIN[rgb[i * 3 + 2]];
    const X = fwd((.412453 * r + .35758 * g + .180423 * b) / .950456), Y = .212671 * r + .71516 * g + .072169 * b, Z = fwd((.019334 * r + .119193 * g + .950227 * b) / 1.088754), fy = fwd(Y);
    light[i] = Math.round((Y > .008856 ? 116 * fy - 16 : 903.3 * Y) * 2.55); A[i] = Math.round(500 * (X - fy)); B[i] = Math.round(200 * (fy - Z));
  }
  const lut = [], limit = Math.max(1, Math.floor(2 * area / 256));
  for (let ty = 0; ty < T; ty++) for (let tx = 0; tx < T; tx++) {
    const h = new Int32Array(256); let extra = 0;
    for (let y = ty * S; y < ty * S + S; y++) for (let x = tx * S; x < tx * S + S; x++) h[light[y * SIZE + x]]++;
    for (let i = 0; i < 256; i++) if (h[i] > limit) { extra += h[i] - limit; h[i] = limit; }
    const add = Math.floor(extra / 256); let rest = extra - add * 256; for (let i = 0; i < 256; i++) h[i] += add;
    if (rest) for (let i = 0, step = Math.max(1, Math.floor(256 / rest)); i < 256 && rest > 0; i += step, rest--) h[i]++;
    const m = new Uint8Array(256); let sum = 0; for (let i = 0; i < 256; i++) { sum += h[i]; m[i] = Math.min(255, Math.round(sum * 255 / area)); } lut.push(m);
  }
  const out = new Uint8Array(N * 3);
  for (let y = 0; y < SIZE; y++) {
    const fy = y / S - .5, y1 = Math.floor(fy), v = fy - y1, r1 = Math.max(0, y1) * T, r2 = Math.min(T - 1, y1 + 1) * T;
    for (let x = 0; x < SIZE; x++) {
      const fx = x / S - .5, x1 = Math.floor(fx), u = fx - x1, c1 = Math.max(0, x1), c2 = Math.min(T - 1, x1 + 1), i = y * SIZE + x, l = light[i];
      const nl = Math.round((lut[r1 + c1][l] * (1 - u) + lut[r1 + c2][l] * u) * (1 - v) + (lut[r2 + c1][l] * (1 - u) + lut[r2 + c2][l] * u) * v) / 2.55;
      const Y = nl > 7.9996 ? ((nl + 16) / 116) ** 3 : nl / 903.3, q = fwd(Y), X = .950456 * inv(q + A[i] / 500), Z = 1.088754 * inv(q - B[i] / 200);
      out[i * 3] = gam(3.240479 * X - 1.53715 * Y - .498535 * Z); out[i * 3 + 1] = gam(-.969256 * X + 1.875991 * Y + .041556 * Z); out[i * 3 + 2] = gam(.055648 * X - .204043 * Y + 1.057311 * Z);
    }
  }
  return out;
}

async function score(net, img, pts) {
  let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
  for (const p of pts) { x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y); }
  const w = x1 - x0, h = y1 - y0, cy = [...R_EYE, ...L_EYE].reduce((s, i) => s + pts[i].y, 0) / 12;
  const face = resizeCrop(img, x0 - .1 * w, y0 - .1 * h, x1 + .1 * w, y1 + .1 * h), eyes = resizeCrop(img, x0, cy - .16 * h, x1, cy + .16 * h);
  if (!face || !eyes) return null;
  const feed = {};
  for (const [k, im] of [['face', face], ['eyes', eyes]]) { const x = new Float32Array(3 * SIZE * SIZE); normalise(clahe(im), SIZE * SIZE, x, 0); feed[k] = new ort.Tensor('float32', x, [1, 3, SIZE, SIZE]); }
  const z = Object.values(await net.run(feed))[0].data;
  return 1 / (1 + Math.exp(z[0] - z[1]));
}

onmessage = async ({data: {id, img, pts}}) => {
  try { postMessage({id, score: await score(await net, img, pts)}); } catch (e) { postMessage({id, error: String(e)}); }
};
