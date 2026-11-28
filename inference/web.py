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
CHROME_PATHS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
]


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
                return self.reply_json({"status": "error", "reason": "not an image file"})
            start = time.perf_counter()
            try:
                image = undistort(image, camera)
            except ValueError as error:
                return self.reply_json({"status": "error", "reason": str(error)})
            result = decide(measure(model, image, reference, config), Thresholds())
            _, jpeg = cv2.imencode(".jpg", draw_overlay(image, result))
            self.reply_json({
                "status": result.status, "reason": result.reason,
                "width_mm": round(result.width_mm, 2), "height_mm": round(result.height_mm, 2),
                "confidence": round(result.confidence, 3), "seconds": round(time.perf_counter() - start, 2),
                "overlay": base64.b64encode(jpeg.tobytes()).decode(),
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
