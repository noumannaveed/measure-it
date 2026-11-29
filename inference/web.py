"""Local web page: choose a photo, see the overlay and the measured width and height.

Usage: python -m inference.web          (opens Chrome at http://127.0.0.1:8765)
Runs the same undistort, measure and decide steps as inference.measure, with the model loaded once.
"""
import argparse
import base64
import json
import os
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np

from calibration.undistort import load_params, undistort
from inference.geometry import load_reference_mm
from inference.pipeline import Thresholds, decide, draw_overlay, measure
from models.build import load_config, load_trained

PAGE = Path(__file__).with_name("web_page.html")
PREVIEW_WIDTH = 1600
CHROME_PATHS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
]


def encode(picture):
    _, jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(jpeg.tobytes()).decode()


def make_handler(model, config, camera, reference):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body, content_type):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")

        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                return self.reply_json({"status": "error", "reason": "That file is not an image. Choose a JPG or PNG photo."})
            start = time.perf_counter()
            try:
                image = undistort(image, camera)
            except ValueError as error:
                return self.reply_json({"status": "error", "reason": f"{error}. Use a photo from the calibrated camera at its calibrated resolution."})
            limits = Thresholds(min_confidence=float(self.headers.get("X-Min-Confidence", Thresholds.min_confidence)))
            result = decide(measure(model, image, reference, config), limits)
            overlay = draw_overlay(image, result)
            shrink = min(1.0, PREVIEW_WIDTH / image.shape[1])
            small = lambda picture: cv2.resize(picture, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
            box = lambda rect: None if rect is None else (rect.box * shrink).round(1).tolist()
            found = result.status in ("ok", "untrusted")
            self.reply_json({
                "status": result.status, "reason": result.reason,
                "width_mm": result.width_mm, "height_mm": result.height_mm,
                "confidence": result.confidence, "seconds": round(time.perf_counter() - start, 2),
                "image": encode(small(image)), "overlay": encode(small(overlay)),
                "image_size": [round(image.shape[1] * shrink), round(image.shape[0] * shrink)],
                "object_box": box(result.object_rect), "reference_box": box(result.reference_rect),
                "reference_mm": list(reference),
                "checks": {
                    "confidence": {"value": result.confidence, "limit": limits.min_confidence},
                    "scale_disagreement": {"value": result.scale_disagreement, "limit": limits.max_scale_disagreement},
                    "mask_fill": {"value": result.min_fill, "limit": limits.min_fill},
                } if found else None,
            })

        def reply_json(self, payload):
            self.reply(200, json.dumps(payload).encode(), "application/json")

        def log_message(self, *args):
            pass

    return Handler


def open_in_chrome(url):
    for path in CHROME_PATHS:
        if os.path.exists(path):
            webbrowser.register("chrome", None, webbrowser.BackgroundBrowser(path))
            return webbrowser.get("chrome").open(url)
    webbrowser.open(url)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    config = load_config()
    handler = make_handler(load_trained(config), config, load_params(), load_reference_mm())
    url = f"http://127.0.0.1:{args.port}"
    print(f"Measure It is running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        open_in_chrome(url)
    HTTPServer(("127.0.0.1", args.port), handler).serve_forever()


if __name__ == "__main__":
    main()
