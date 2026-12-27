// Shared by the page and the SHIELD worker.
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.numThreads = 1;
export {ort};
const MEAN = [.485, .456, .406], STD = [.229, .224, .225];
export const R_EYE = [33, 160, 158, 133, 153, 144], L_EYE = [362, 385, 387, 263, 373, 380];
export const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
export const session = async name => ort.InferenceSession.create(await bytes(name), {executionProviders: ['wasm']});
export async function bytes(url) { const r = await fetch(new URL(url, import.meta.url)); if (!r.ok) throw new Error(`${url}: ${r.status}`); return new Uint8Array(await r.arrayBuffer()); }

// rgb: Uint8 HxWx3 -> writes one normalised CHW image into out at the given offset
export function normalise(rgb, n, out, at) {
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[at + c * n + i] = (rgb[i * 3 + c] / 255 - MEAN[c]) / STD[c];
}
