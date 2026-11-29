"""Review tool for the object and reference outlines.

Usage: python -m dataset.label            (opens http://127.0.0.1:8770 in your browser)

Each photo starts with a proposed outline for the matchbox and the card, found by edge detection.
You drag the corners until the outline sits on the real edges, then press Enter. Nothing counts
until you have reviewed it. "Export" writes dataset/annotations.json (COCO polygons) once all
100 photos are reviewed. Outlines are stored in dataset/annotation_work.json as you go.
"""
import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
IMAGES = ROOT / "images"
WORK = ROOT / "annotation_work.json"
OUT = ROOT / "annotations.json"
PAGE = ROOT / "label_page.html"
SHOW_WIDTH = 900
CARD_ASPECT = (1.35, 1.9)


def find_quads(image):
    """Return (matchbox_quad, card_quad) as 4x2 lists in full-size pixels, None where not found."""
    h, w = image.shape[:2]
    scale = 640 / w
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB)
    edges = np.zeros(small.shape[:2], np.uint8)
    for channel in range(3):
        edges |= cv2.Canny(lab[:, :, channel], 20, 60)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    area_all = small.shape[0] * small.shape[1]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]
    found = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 0.004 * area_all < area < 0.15 * area_all:
            continue
        rect = cv2.minAreaRect(contour)
        rect_area = rect[1][0] * rect[1][1]
        if rect_area <= 0 or area / rect_area < 0.8:
            continue
        aspect = max(rect[1]) / min(rect[1])
        if aspect > 2.0:
            continue
        box = cv2.boxPoints(rect)
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillPoly(mask, [box.astype(np.int32)], 1)
        found.append({"box": box, "aspect": aspect, "area": area, "centre": np.array(rect[0]),
                      "gray": float(gray[mask > 0].mean()), "sat": float(saturation[mask > 0].mean())})
    cards = [f for f in found if CARD_ASPECT[0] <= f["aspect"] <= CARD_ASPECT[1]]
    card = min(cards, key=lambda f: f["gray"]) if cards else None
    others = [f for f in found if f is not card and (card is None or np.linalg.norm(f["centre"] - card["centre"]) > 30)]
    box = max(others, key=lambda f: f["sat"]) if others else None
    to_full = lambda f: None if f is None else (f["box"] / scale).round(1).tolist()
    return to_full(box), to_full(card)


def build_work():
    work = json.loads(WORK.read_text()) if WORK.exists() else {}
    for path in sorted(IMAGES.glob("img_*.jpg")):
        if path.stem in work:
            continue
        box, card = find_quads(cv2.imread(str(path)))
        work[path.stem] = {"object": box, "reference": card, "proposed": [box is not None, card is not None], "reviewed": False}
        print(f"proposed {path.stem}: object={'yes' if box else 'no'} card={'yes' if card else 'no'}", flush=True)
    WORK.write_text(json.dumps(work))
    return work


def export(work):
    images, annotations = [], []
    for index, stem in enumerate(sorted(work), 1):
        entry = work[stem]
        height, width = cv2.imread(str(IMAGES / f"{stem}.jpg")).shape[:2]
        images.append({"id": index, "file_name": f"{stem}.jpg", "width": width, "height": height})
        for category, key in ((1, "object"), (2, "reference")):
            quad = np.array(entry[key], np.float32)
            x, y, bw, bh = cv2.boundingRect(quad.astype(np.int32))
            annotations.append({"id": len(annotations) + 1, "image_id": index, "category_id": category,
                                "segmentation": [quad.round(1).ravel().tolist()], "area": float(cv2.contourArea(quad)),
                                "bbox": [x, y, bw, bh], "iscrowd": 0})
    categories = [{"id": 1, "name": "object"}, {"id": 2, "name": "reference"}]
    OUT.write_text(json.dumps({"images": images, "annotations": annotations, "categories": categories}))
    return len(images)


def make_handler(work):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/state":
                self.reply(200, work)
            elif self.path.startswith("/image/"):
                image = cv2.imread(str(IMAGES / (Path(self.path[7:]).stem + ".jpg")))
                scale = SHOW_WIDTH / image.shape[1]
                small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                self.reply(200, cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes(), "image/jpeg")
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            with lock:
                if self.path == "/save":
                    work[body["stem"]].update(object=body["object"], reference=body["reference"], reviewed=body["reviewed"])
                    WORK.write_text(json.dumps(work))
                    self.reply(200, {"ok": True})
                elif self.path == "/export":
                    todo = [s for s, e in work.items() if not e["reviewed"]]
                    if todo:
                        self.reply(400, {"error": f"{len(todo)} photos not reviewed yet"})
                    else:
                        self.reply(200, {"written": export(work), "file": str(OUT)})
                else:
                    self.reply(404, {"error": "not found"})

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    work = build_work()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(work))
    print(f"Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    webbrowser.open(f"http://127.0.0.1:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
