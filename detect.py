"""Stage 1: detect people and the ball on every frame.
Output: detections.json -> list per frame of [x1,y1,x2,y2,conf,cls]  (cls 0=person, 32=ball)

Default backend is RF-DETR (Apache 2.0, free for commercial use). Use the Nano/Small/Medium/Large sizes only:
Roboflow's XL/2XL/Atto/Femto/Pico sizes are under its paid PML license.
`--backend yolo` keeps the old Ultralytics detector for comparison. Ultralytics is AGPL-3.0, so don't ship it
in a closed product without an Enterprise license. It's an optional extra and isn't in requirements.txt.
"""
import argparse, json, time
import cv2

PERSON, BALL = 0, 32          # class ids written to detections.json (kept from the COCO-80 numbering)


class RFDETRDetector:
    # RF-DETR returns COCO category ids (1-based, with gaps): person=1, sports ball=37
    MAP = {1: PERSON, 37: BALL}

    def __init__(self, size="medium", resolution=None):
        import rfdetr
        cls = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall,
               "medium": rfdetr.RFDETRMedium, "large": rfdetr.RFDETRLarge}[size]
        self.model = cls(resolution=resolution) if resolution else cls()
        try:
            self.model.optimize_for_inference()
        except Exception:
            pass

    def __call__(self, frame_bgr, conf):
        d = self.model.predict(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), threshold=conf)
        return [(*xyxy, c, self.MAP[k]) for xyxy, c, k in zip(d.xyxy.tolist(), d.confidence.tolist(),
                                                              d.class_id.tolist()) if k in self.MAP]


class YOLODetector:
    def __init__(self, weights="yolo11m.pt", imgsz=1280):
        from ultralytics import YOLO
        self.model, self.imgsz = YOLO(weights), imgsz

    def __call__(self, frame_bgr, conf):
        b = self.model.predict(frame_bgr, imgsz=self.imgsz, classes=[PERSON, BALL], conf=conf, verbose=False)[0].boxes
        return [(*xyxy, c, int(k)) for xyxy, c, k in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--out", default="detections.json")
    ap.add_argument("--backend", choices=["rfdetr", "yolo"], default="rfdetr")
    ap.add_argument("--size", choices=["nano", "small", "medium", "large"], default="medium", help="RF-DETR size")
    ap.add_argument("--resolution", type=int, default=None, help="RF-DETR input size (multiple of 32)")
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()

    det = RFDETRDetector(a.size, a.resolution) if a.backend == "rfdetr" else YOLODetector()
    cap = cv2.VideoCapture(a.video)
    out, i, t0 = [], 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok or (a.max_frames and i >= a.max_frames): break
        out.append([[round(float(v), 1) for v in r[:4]] + [round(float(r[4]), 3), int(r[5])] for r in det(frame, a.conf)])
        i += 1
        if i % 25 == 0:
            print(f"{i} frames, {(time.time() - t0) / i:.2f}s/frame", flush=True)
            json.dump(out, open(a.out, "w"))
    json.dump(out, open(a.out, "w"))
    print("done", i)


if __name__ == "__main__":
    main()
