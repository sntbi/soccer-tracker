"""Stage 0: one-off calibration of the first frame. You click/type 4+ pitch landmarks once per clip
(e.g. halfway line ends, centre spot, penalty-box corners) and optionally a rough centre-circle ellipse.
  python calibrate.py video.mp4 landmarks.json --out calib.json
landmarks.json: {"image": [[x,y],...], "pitch": [[X,Y],...], "circle": [[cx,cy],[ax1,ax2],angle] (optional)}
Pitch coords in metres: X along the length 0..105 (left->right as seen by camera), Y 0 (far touchline)..68 (near).
Writes calib.json and calib_check.jpg (pitch lines drawn over frame 0 - check they line up)."""
import argparse, json, cv2, numpy as np
from pitch import calibrate, draw_pitch_overlay
ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("landmarks"); ap.add_argument("--out", default="calib.json")
a = ap.parse_args()
lm = json.load(open(a.landmarks))
ok, frame = cv2.VideoCapture(a.video).read()
circ = None
if "circle" in lm:
    (cx, cy), (w, h), ang = lm["circle"]
    circ = cv2.ellipse2Poly((int(cx), int(cy)), (int(h / 2), int(w / 2)), int(ang - 90), 0, 360, 10).astype(float)
H = calibrate(lm["image"], lm["pitch"], circ)
json.dump({"frame": 0, "H": H.tolist(), **lm}, open(a.out, "w"))
cv2.imwrite("calib_check.jpg", draw_pitch_overlay(frame.copy(), H))
