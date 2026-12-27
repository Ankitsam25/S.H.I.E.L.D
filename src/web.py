"""SHIELD in the browser. Runs only on this computer: http://127.0.0.1:8000"""
import argparse, json, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2, numpy as np
from vision import ROOT, R_EYE, L_EYE
from pipeline import Detector

ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8000); ap.add_argument("--no-browser", action="store_true")
a = ap.parse_args(); LOCK = threading.Lock()
HOSTS = {f"localhost:{a.port}", f"127.0.0.1:{a.port}"}

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *_): pass
    def reply(self, body, kind="application/json", code=200):
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
    def allowed(self):                      # other websites must not be able to use this server
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in HOSTS and (not origin or origin.split("//")[-1] in HOSTS)
    def do_GET(self):
        if self.allowed() and self.path.split("?")[0] == "/": self.reply((ROOT / "web/index.html").read_bytes(), "text/html; charset=utf-8")
        else: self.reply(b"{}", code=404)
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not self.allowed() or n > 5_000_000: self.close_connection = True; return self.reply(b"{}", code=403)
        body = self.rfile.read(n)
        if self.path == "/reset":
            with LOCK: DET.reset()
            return self.reply(b"{}")
        img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) if self.path == "/frame" and n else None
        if img is None: return self.reply(b'{"error":"bad image"}', code=400)
        h, w = img.shape[:2]
        with LOCK: s = DET.step(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), time.perf_counter() - T0)
        pts = s.pop("pts")
        s["eyes"] = [] if pts is None else [[[float(x / w), float(y / h)] for x, y in pts[e]] for e in (R_EYE, L_EYE)]
        self.reply(json.dumps(s, default=float).encode())

if __name__ == "__main__":
    print("Loading models..."); DET = Detector(); T0 = time.perf_counter()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler); url = f"http://127.0.0.1:{a.port}"
    print(f"SHIELD is ready: {url}   (close this window to stop)", flush=True)
    if not a.no_browser: webbrowser.open(url)
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
