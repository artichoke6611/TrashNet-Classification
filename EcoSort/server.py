"""Local EcoSort demo. Run from any directory with the project's Python environment."""
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "03_代码"))
from predict_deep_plus import DeepCNNPlus, torch, CLASSES, Image, ImageOps

torch.set_num_threads(4)
model = DeepCNNPlus()
lock = threading.Lock()
# Hand-picked test examples for the gallery. Predictions always come from /predict.
sample_files = {
    "cardboard": "cardboard116.jpg",
    "glass": "glass249.jpg",
    "metal": "metal19.jpg",
    "paper": "paper362.jpg",
    "plastic": "plastic174.jpg",
    "trash": "trash130.jpg",
}
samples = {
    "/sample/" + name: ROOT / "02_数据/dataset-resized" / name / filename
    for name, filename in sample_files.items()
}

assets = {"/" + p.name: p for p in (HERE / "static").glob("*") if p.is_file()}
assets["/"] = assets["/index.html"]
assets.update(samples)


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = assets.get(self.path.split("?")[0])
        if not path or not path.is_file():
            return self.send_error(404)
        mime = {".html": "text/html", ".js": "text/javascript", ".css": "text/css",
                ".jpg": "image/jpeg"}.get(path.suffix, "text/plain")
        self.reply(200, path.read_bytes(), mime)

    def do_POST(self):
        if self.path != "/predict" or self.headers.get("Content-Type") != "application/octet-stream":
            return self.send_error(400)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 10485760:
                return self.send_error(413)
            with Image.open(io.BytesIO(self.rfile.read(size)), formats=["JPEG", "WEBP", "PNG"]) as im:
                if im.width * im.height > 25000000:
                    return self.send_error(413)
                image = ImageOps.exif_transpose(im).convert("RGB")
        except (ValueError, OSError, Image.DecompressionBombError):
            return self.send_error(400)
        with lock, torch.inference_mode():
            probs = model([image]).softmax(1)[0].tolist()
        self.reply(200, json.dumps(dict(zip(CLASSES, probs))).encode())


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("EcoSort  http://127.0.0.1:8765", flush=True)
    if "--open" in sys.argv:
        import webbrowser
        webbrowser.open("http://127.0.0.1:8765")
    server.serve_forever()
