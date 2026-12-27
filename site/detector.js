// Port of src/pipeline.py: camera frame -> face landmarks -> EyeNet (+ SHIELD) -> engine. Everything runs in this browser.
import {FaceLandmarker, FilesetResolver} from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs';
import {ort, session, bytes, normalise, clamp} from './common.js';
import {DrowsinessEngine} from './engine.js';
const EYE = 96, sigmoid = x => 1 / (1 + Math.exp(-x)), DEG = 180 / Math.PI;

// Upright square crop, 1.9 eye-widths wide (cv2.warpAffine, bilinear, edge pixels repeated)
function eyeCrop(img, a, b, flip) {
  const cx = (a.x + b.x) / 2, cy = (a.y + b.y) / 2, dx = b.x - a.x, dy = b.y - a.y, len = Math.hypot(dx, dy);
  const k = (1.9 * len + 1e-6) / EYE, ux = dx / len * k, uy = dy / len * k, {width: w, height: h, data: d} = img;
  const out = new Uint8Array(EYE * EYE * 3);
  for (let y = 0; y < EYE; y++) for (let x = 0; x < EYE; x++) {
    const X = x - EYE / 2, Y = y - EYE / 2, sx = cx + X * ux - Y * uy, sy = cy + X * uy + Y * ux;
    const x0 = Math.floor(sx), y0 = Math.floor(sy), fx = sx - x0, fy = sy - y0;
    const xa = clamp(x0, 0, w - 1), xb = clamp(x0 + 1, 0, w - 1), ya = clamp(y0, 0, h - 1) * w, yb = clamp(y0 + 1, 0, h - 1) * w;
    const o = (y * EYE + (flip ? EYE - 1 - x : x)) * 3;
    for (let c = 0; c < 3; c++) out[o + c] = Math.round((d[(ya + xa) * 4 + c] * (1 - fx) + d[(ya + xb) * 4 + c] * fx) * (1 - fy) + (d[(yb + xa) * 4 + c] * (1 - fx) + d[(yb + xb) * 4 + c] * fx) * fy);
  }
  return out;
}

export const MESH = FaceLandmarker.FACE_LANDMARKS_TESSELATION, LINES = {
  eyes: [...FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, ...FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE], lips: FaceLandmarker.FACE_LANDMARKS_LIPS, oval: FaceLandmarker.FACE_LANDMARKS_FACE_OVAL};

export class Detector {
  async load() {
    const files = FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm');
    const [vision, face, eye] = await Promise.all([files, bytes('face_landmarker.task'), session('eyenet.onnx')]);
    this.lm = await FaceLandmarker.createFromOptions(vision, {baseOptions: {modelAssetBuffer: face, delegate: 'CPU'}, runningMode: 'VIDEO', numFaces: 1,
      outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true});
    this.eye = eye;
    this.ts = -1; this.reset(); return this;
  }
  // The paper's network is for information only: it starts after the monitor is usable and runs in its own thread.
  loadShield() {
    if (this.worker) return;
    this.worker = new Worker(new URL('./shield.js', import.meta.url), {type: 'module'}); this.waiting = new Map(); this.id = 0;
    this.worker.onmessage = ({data}) => { if (data.error) console.error(data.error); this.waiting.get(data.id)(data.score ?? null); this.waiting.delete(data.id); };
    this.worker.onerror = e => console.error('SHIELD worker', e.message);
  }
  shieldScore(img, pts) { return new Promise(done => { this.waiting.set(++this.id, done); this.worker.postMessage({id: this.id, img, pts}); }); }
  reset() { this.engine = new DrowsinessEngine(); this.shield = null; this.shieldT = -9; }

  async features(img, t) {
    this.ts = Math.max(this.ts + 1, Math.trunc(t * 1000));
    const res = this.lm.detectForVideo(img, this.ts);
    if (!res.faceLandmarks.length) return null;
    const pts = res.faceLandmarks[0].map(p => ({x: p.x * img.width, y: p.y * img.height}));
    const bs = Object.fromEntries(res.faceBlendshapes[0].categories.map(c => [c.categoryName, c.score]));
    const m = res.facialTransformationMatrixes[0].data, n = c => Math.hypot(m[c * 4], m[c * 4 + 1], m[c * 4 + 2]);     // column-major
    const x = new Float32Array(2 * 3 * EYE * EYE);
    normalise(eyeCrop(img, pts[33], pts[133], false), EYE * EYE, x, 0); normalise(eyeCrop(img, pts[362], pts[263], true), EYE * EYE, x, 3 * EYE * EYE);
    const o = Object.values(await this.eye.run({eyes: new ort.Tensor('float32', x, [2, 3, EYE, EYE])}))[0].data;
    const gap = (a, b) => Math.hypot(pts[a].x - pts[b].x, pts[a].y - pts[b].y);
    // Head turned away: trust the eye nearer the camera, i.e. the wider one.
    const w = (a, b) => (pts[a].x - pts[b].x) ** 2 + (pts[a].y - pts[b].y) ** 2, wr = w(33, 133), wl = w(362, 263);
    return {pts, blink: (bs.eyeBlinkLeft + bs.eyeBlinkRight) / 2, jaw: bs.jawOpen, mar: gap(13, 14) / (gap(78, 308) + 1e-6), pitch: Math.atan2(m[6] / n(1), m[10] / n(2)) * DEG,
      eye_closed: (sigmoid(o[0]) * wr + sigmoid(o[1]) * wl) / (wr + wl)};
  }
  async step(img, t) {
    const engine = this.engine, f = await this.features(img, t);
    if (f && this.worker && !this.waiting.size && t - this.shieldT >= 1) {
      this.shieldT = t;
      this.shieldScore(img, f.pts).then(s => { if (s !== null && engine === this.engine) this.shield = this.shield === null ? s : .8 * this.shield + .2 * s; });
    }
    return {...engine.update(t, f), shield: this.shield, pts: f && f.pts.map(p => ({x: p.x / img.width, y: p.y / img.height}))};
  }
}
