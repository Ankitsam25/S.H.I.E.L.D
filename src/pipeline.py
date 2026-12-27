"""One frame in, one status out: landmarks -> EyeNet (+ SHIELD) -> DrowsinessEngine."""
import ctypes, sys
import numpy as np, onnxruntime as ort
from vision import ROOT, make_landmarker, detect, crops, clahe
from engine import DrowsinessEngine
import eyenet

def load(name):
    o = ort.SessionOptions(); o.intra_op_num_threads = 1     # these networks are small: more threads is slower
    return ort.InferenceSession((ROOT / "models" / name).read_bytes(), o, providers=["CPUExecutionProvider"])

def full_speed():
    """Ask Windows not to put this process (only this one) in its slow power-saving mode."""
    if sys.platform != "win32": return
    class State(ctypes.Structure): _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetProcessInformation(ctypes.c_void_p(k.GetCurrentProcess()), 4, ctypes.byref(State(1, 1, 0)), 12)

class Detector:
    def __init__(self, shield=True):
        full_speed()
        self.lm = make_landmarker(video=True)
        self.eye = load("eyenet.onnx")
        self.net = load("shield_final.onnx") if shield else None
        self.ts, self.shield_t, self.shield = -1, -9.0, None
        self.engine = DrowsinessEngine()

    def reset(self):
        self.engine = DrowsinessEngine(); self.shield = None

    def step(self, rgb, t):
        self.ts = max(self.ts + 1, int(t * 1000))        # MediaPipe needs strictly increasing times
        d = detect(self.lm, rgb, self.ts)
        if d is None: return self.engine.update(t, None) | dict(pts=None, shield=self.shield)
        pts, f = d
        p = 1 / (1 + np.exp(-self.eye.run(None, {"eyes": eyenet.to_tensor(eyenet.eye_crops(rgb, pts)).numpy()})[0][:, 0]))
        # Head turned away: trust the eye nearer the camera, i.e. the wider one.
        w = np.array([np.linalg.norm(pts[33] - pts[133]), np.linalg.norm(pts[362] - pts[263])]) ** 2
        f["eye_closed"] = float((p * w).sum() / w.sum())
        if self.net is not None and t - self.shield_t >= 1.0:
            c = crops(rgb, pts)
            if c:
                z = self.net.run(None, {k: eyenet.to_tensor([clahe(i)]).numpy() for k, i in zip(("face", "eyes"), c)})[0][0]
                s = float(1 / (1 + np.exp(z[0] - z[1])))
                self.shield = s if self.shield is None else .8 * self.shield + .2 * s
                self.shield_t = t
        return self.engine.update(t, f) | dict(pts=pts, shield=self.shield)
