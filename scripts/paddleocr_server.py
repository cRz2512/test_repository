#!/usr/bin/env python3
import io
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image


HOST = "127.0.0.1"
PORT = 8868

ocr = None
ocr_lock = threading.Lock()


def get_ocr():
    global ocr
    if ocr is not None:
        return ocr
    with ocr_lock:
        if ocr is None:
            print("Initializing PaddleOCR...", flush=True)
            from paddleocr import PaddleOCR
            try:
                ocr = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
            except ValueError:
                ocr = PaddleOCR(use_angle_cls=False, lang="en")
            print("PaddleOCR ready", flush=True)
    return ocr


def normalize_plate(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", text).upper()


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/health", "/"):
            self.send_json(200, {"ok": True, "ocr_loaded": ocr is not None})
            return
        self.send_json(405, {"error": "Use POST /ocr with image/jpeg body"})

    def do_POST(self):
        if self.path != "/ocr":
            self.send_error(404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)

        try:
            image = Image.open(io.BytesIO(body)).convert("RGB")
            frame = np.array(image)
            result = get_ocr().ocr(frame, cls=False)
            best_text = ""
            best_score = 0.0

            for page in result or []:
                for item in page or []:
                    if len(item) < 2:
                        continue
                    text, score = item[1]
                    plate = normalize_plate(text)
                    if plate and float(score) > best_score:
                        best_text = plate
                        best_score = float(score)

            payload = {"text": best_text, "confidence": best_score}
            self.send_json(200, payload)
        except Exception as exc:
            self.send_json(500, {"text": "", "confidence": 0, "error": str(exc)})

    def log_message(self, fmt, *args):
        return


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"PaddleOCR HTTP server listening on http://{HOST}:{PORT}/ocr", flush=True)
    server.serve_forever()

