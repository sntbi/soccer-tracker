"""Stage 2: camera-motion compensation. Broadcast/side cameras pan and zoom from a fixed spot,
so consecutive frames are related by a homography. We estimate it from background feature tracks
(players, ball and on-screen overlays masked out) and chain it back to the calibrated frame."""
import numpy as np, cv2

def static_mask(shape, boxes, overlay_boxes=()):
    m = np.full(shape[:2], 255, np.uint8)
    for x1, y1, x2, y2, *_ in boxes:
        cv2.rectangle(m, (int(x1)-10, int(y1)-10), (int(x2)+10, int(y2)+10), 0, -1)
    for x1, y1, x2, y2 in overlay_boxes:   # score bug, watermark etc. move with the screen, not the scene
        cv2.rectangle(m, (x1, y1), (x2, y2), 0, -1)
    return m

def frame_to_ref_homographies(video, detections, overlay_boxes=(), scale=0.5, rescan_every=10):
    """Returns list M[t] mapping pixels of frame t -> pixels of frame 0 (full resolution)."""
    cap = cv2.VideoCapture(video)
    S = np.diag([scale, scale, 1.0]); Si = np.linalg.inv(S)
    M = [np.eye(3)]
    ok, f = cap.read(); prev = cv2.cvtColor(cv2.resize(f, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
    def feats(gray, t):
        m = static_mask(f.shape, detections[t], overlay_boxes)
        m = cv2.resize(m, gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
        return cv2.goodFeaturesToTrack(gray, 600, 0.01, 8, mask=m)
    p0 = feats(prev, 0); t = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        t += 1
        cur = cv2.cvtColor(cv2.resize(f, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(21, 21), maxLevel=3)
        good0, good1 = p0[st == 1], p1[st == 1]
        G = None
        if len(good0) >= 8:
            G, inl = cv2.findHomography(good1, good0, cv2.RANSAC, 1.5)  # cur -> prev
        if G is None: G = np.eye(3)
        G = Si @ G @ S                                                # back to full-res pixels
        M.append(M[-1] @ G)
        prev = cur
        p0 = feats(cur, t) if t % rescan_every == 0 or len(good1) < 200 else good1.reshape(-1, 1, 2)
    return M
