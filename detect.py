"""Stage 1: run a COCO-pretrained YOLO detector on every frame; keep persons + sports ball.
Output: detections.json  -> list per frame of [x1,y1,x2,y2,conf,cls]  (cls 0=person, 32=ball)
"""
import argparse, json, time, cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("--out", default="detections.json")
ap.add_argument("--model", default="yolo11m.pt"); ap.add_argument("--imgsz", type=int, default=1280)
ap.add_argument("--max-frames", type=int, default=0)
a = ap.parse_args()

model = YOLO(a.model)
cap = cv2.VideoCapture(a.video)
out, i, t0 = [], 0, time.time()
while True:
    ok, frame = cap.read()
    if not ok or (a.max_frames and i >= a.max_frames): break
    r = model.predict(frame, imgsz=a.imgsz, classes=[0, 32], conf=0.1, verbose=False)[0]
    b = r.boxes
    out.append([[*map(lambda v: round(float(v), 1), xyxy), round(float(c), 3), int(k)]
                for xyxy, c, k in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist())])
    i += 1
    if i % 25 == 0:
        print(f"{i} frames, {(time.time()-t0)/i:.2f}s/frame", flush=True)
        json.dump(out, open(a.out, "w"))
json.dump(out, open(a.out, "w"))
print("done", i)
