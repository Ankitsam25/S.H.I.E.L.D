// Port of src/engine.py. Keep the two files in step: same limits, same rules.
export const L = {CALIBRATION_S: 8, CLOSED_SCORE: .74, LONG_CLOSURE_S: 1, SLOW_CLOSURE_S: .3, WINDOW_S: 60, PERCLOS_WARN: .08, PERCLOS_ALARM: .15,
  MOUTH_OPEN: .45, JAW_OPEN: .5, MOUTH_GAP_S: .3, YAWN_S: 1.2, YAWN_WINDOW_S: 300, YAWNS_WARN: 3, HEAD_DROP_DEG: 20, HEAD_DROP_S: 2, NO_FACE_S: 3, RECOVER_S: 1};
const clip = (x, a, b) => Math.min(b, Math.max(a, x)), mod = (a, n) => ((a % n) + n) % n;
const median = a => { a = [...a].sort((x, y) => x - y); const m = a.length >> 1; return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2; };

export class DrowsinessEngine {
  constructor() {
    this.t0 = this.base = this.closedSince = this.openSince = this.yawnSince = this.mouthT = this.dropSince = this.missingSince = null;
    this.cal = []; this.slow = []; this.yawns = []; this.yawnCounted = false; this.alarm = false;
  }
  // t: seconds. f: {mar, blink, jaw, pitch, eye_closed}, or null when there is no face.
  update(t, f) {
    this.t0 ??= t;
    if (!f) return this.noFace(t);
    this.missingSince = null;
    // EyeNet alone calls half-open eyes closed, so the landmark lid score must agree with it.
    const b0 = this.base ? this.base.blink : .2;
    const score = (f.eye_closed + clip((f.blink - b0) / (.7 - b0), 0, 1)) / 2, closed = score > L.CLOSED_SCORE;
    if (!this.base) {
      if (!closed) this.cal.push([f.blink, f.pitch]);
      if (t - this.t0 >= L.CALIBRATION_S && this.cal.length >= 20)
        this.base = {blink: clip(median(this.cal.map(c => c[0])), .2, .4), pitch: median(this.cal.map(c => c[1]))};
    }
    if (closed) { this.openSince = null; this.closedSince ??= t; }
    else {
      this.openSince ??= t;
      if (this.closedSince !== null) {
        if (t - this.closedSince >= L.SLOW_CLOSURE_S) this.slow.push([this.closedSince, t]);
        this.closedSince = null;
      }
    }
    const shutFor = closed ? t - this.closedSince : 0, from = t - L.WINDOW_S;
    while (this.slow.length && this.slow[0][1] < from) this.slow.shift();
    const shut = this.slow.reduce((s, [a, b]) => s + b - Math.max(a, from), 0) + (shutFor >= L.SLOW_CLOSURE_S ? shutFor : 0);
    const perclos = Math.min(1, shut / L.WINDOW_S);

    if (f.jaw > L.JAW_OPEN || f.mar > L.MOUTH_OPEN) {
      this.mouthT = t;
      if (this.yawnSince === null) { this.yawnSince = t; this.yawnCounted = false; }
      if (!this.yawnCounted && t - this.yawnSince >= L.YAWN_S) { this.yawns.push(t); this.yawnCounted = true; }
    } else if (this.mouthT === null || t - this.mouthT > L.MOUTH_GAP_S) this.yawnSince = null;      // ignore one flickering frame
    const yawning = this.yawnSince !== null && this.yawnCounted;
    while (this.yawns.length && this.yawns[0] < t - L.YAWN_WINDOW_S) this.yawns.shift();

    const drop = this.base ? Math.abs(mod(f.pitch - this.base.pitch + 180, 360) - 180) : 0;
    if (drop > L.HEAD_DROP_DEG) this.dropSince ??= t; else this.dropSince = null;
    const headFor = this.dropSince !== null ? t - this.dropSince : 0;

    let reasons = [], level = 0;
    const flag = (lv, text) => { level = Math.max(level, lv); reasons.push(text); }, pct = `Eyes often closed (${Math.round(perclos * 100)}%)`;
    if (shutFor >= L.LONG_CLOSURE_S) flag(2, `Eyes closed ${shutFor.toFixed(1)}s`);
    if (perclos >= L.PERCLOS_ALARM) flag(shutFor >= L.SLOW_CLOSURE_S ? 2 : 1, pct);
    else if (perclos >= L.PERCLOS_WARN) flag(1, pct);
    if (headFor >= L.HEAD_DROP_S) flag(closed ? 2 : 1, 'Head down / not facing road');
    if (this.yawns.length >= L.YAWNS_WARN) flag(1, `${this.yawns.length} yawns in 5 min`);

    const recovered = this.openSince !== null && t - this.openSince >= L.RECOVER_S;
    if (shutFor >= L.LONG_CLOSURE_S || (level === 2 && !recovered)) this.alarm = true;
    else if (recovered) this.alarm = false;
    if (this.alarm) { level = 2; if (!reasons.length) reasons = ['Waking up']; }
    else if (level === 2) level = 1;
    const state = !this.base && level === 0 ? 'CALIBRATING' : ['ALERT', 'WARNING', 'DROWSY'][level];
    return {state, alarm: this.alarm, reasons, perclos, shut_for: shutFor, eye_score: score, closed, yawns: this.yawns.length, yawning, head: drop, progress: this.progress(t)};
  }
  progress(t) { return Math.min(1, (t - this.t0) / L.CALIBRATION_S); }
  noFace(t) {
    this.missingSince ??= t;
    const gone = t - this.missingSince;
    // Losing the face while the eyes were shut may be a head falling forward: keep the alarm on.
    if (gone > .5 && this.closedSince !== null && !this.alarm && this.missingSince - this.closedSince >= .5) this.alarm = true;
    if (gone > 10) { this.alarm = false; this.closedSince = null; }
    return {state: this.alarm ? 'DROWSY' : gone >= L.NO_FACE_S ? 'NO FACE' : 'SEARCHING', alarm: this.alarm, reasons: ['Face not visible'],
      perclos: 0, shut_for: 0, eye_score: 0, closed: false, yawns: this.yawns.length, yawning: false, head: 0, progress: this.progress(t)};
  }
}
