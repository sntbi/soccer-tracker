"""Pitch model (metres, origin = far-left corner as seen by camera, x along length, y toward camera)
and helpers to calibrate an image->pitch homography from a few landmarks + the centre-circle ellipse."""
import numpy as np, cv2
from scipy.optimize import least_squares

L, W = 105.0, 68.0   # GUESS: standard pitch size; amateur pitches vary (set per venue)

def pitch_lines(step=0.5):
    """Polylines (in metres) of the main pitch markings, for drawing/validation."""
    segs = [[(0,0),(L,0)],[(L,0),(L,W)],[(L,W),(0,W)],[(0,W),(0,0)],[(L/2,0),(L/2,W)]]
    for x0, s in ((0,1),(L,-1)):
        a, b = 34-20.16, 34+20.16
        segs += [[(x0,a),(x0+s*16.5,a),(x0+s*16.5,b),(x0,b)]]
        a, b = 34-9.16, 34+9.16
        segs += [[(x0,a),(x0+s*5.5,a),(x0+s*5.5,b),(x0,b)]]
    t = np.linspace(0, 2*np.pi, 120)
    segs.append(list(zip(L/2+9.15*np.cos(t), 34+9.15*np.sin(t))))
    return [np.array(s, float) for s in segs]

def apply_h(H, pts):
    pts = np.asarray(pts, float).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)

def calibrate(img_pts, pitch_pts, circle_img_pts=None):
    """Returns H mapping image px -> pitch metres. Refines with points on the centre circle
    (each must map to distance 9.15 m from the centre spot)."""
    img_pts, pitch_pts = np.float64(img_pts), np.float64(pitch_pts)
    H0, _ = cv2.findHomography(img_pts, pitch_pts)
    H0 /= H0[2, 2]
    def res(h):
        H = np.append(h, 1).reshape(3, 3)
        r = [(apply_h(H, img_pts) - pitch_pts).ravel()]
        if circle_img_pts is not None:
            c = apply_h(H, circle_img_pts)
            r.append(0.5 * (np.hypot(c[:, 0]-L/2, c[:, 1]-34) - 9.15))
        return np.concatenate(r)
    sol = least_squares(res, H0.ravel()[:8])
    H = np.append(sol.x, 1).reshape(3, 3)
    print(f"calibration RMS error: {np.sqrt(np.mean(sol.fun**2)):.2f} m")
    return H

def draw_pitch_overlay(frame, H_img2pitch, color=(0, 0, 255)):
    Hinv = np.linalg.inv(H_img2pitch)
    for s in pitch_lines():
        p = apply_h(Hinv, s).astype(np.int32)
        cv2.polylines(frame, [p], False, color, 2)
    return frame

def line_mask(frame):
    """White pitch-marking pixels: bright, unsaturated, thin (top-hat), on grass."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (30, 40, 40), (90, 255, 255))
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8))
    m = ((th > 40) & (hsv[..., 1] < 90) & (grass > 0)).astype(np.uint8) * 255
    return m

def refine_with_lines(frame, H_img2pitch, ignore_mask=None, max_dist=25.0):
    """Nudge a predicted homography so projected pitch markings sit on visible white lines.
    Cancels drift from chaining frame-to-frame camera motion."""
    m = line_mask(frame)
    if ignore_mask is not None: m[ignore_mask == 0] = 0
    if m.sum() < 255 * 2000: return H_img2pitch, None
    dt = cv2.distanceTransform(255 - m, cv2.DIST_L2, 3).astype(np.float32)
    h, w = m.shape
    model = np.concatenate(_dense_lines())
    P0 = np.linalg.inv(H_img2pitch); P0 /= P0[2, 2]
    def proj(p):
        P = np.append(p, 1).reshape(3, 3)
        return apply_h(P, model)
    q0 = proj(P0.ravel()[:8])
    keep = (q0[:, 0] > 5) & (q0[:, 0] < w-6) & (q0[:, 1] > 5) & (q0[:, 1] < h-6)
    if ignore_mask is not None:
        keep[keep] &= ignore_mask[q0[keep, 1].astype(int), q0[keep, 0].astype(int)] > 0
    # only use model points that are already near a detected line (others are occluded / off-pitch)
    keep[keep] &= dt[q0[keep, 1].astype(int), q0[keep, 0].astype(int)] < max_dist
    if keep.sum() < 150: return H_img2pitch, None
    model = model[keep]
    def res(p):
        q = proj(p)
        q[:, 0] = np.clip(q[:, 0], 0, w-1.001); q[:, 1] = np.clip(q[:, 1], 0, h-1.001)
        return cv2.remap(dt, q[:, 0:1].astype(np.float32), q[:, 1:2].astype(np.float32),
                         cv2.INTER_LINEAR).ravel()
    sol = least_squares(res, P0.ravel()[:8], loss="soft_l1", f_scale=3.0, x_scale="jac")
    P = np.append(sol.x, 1).reshape(3, 3)
    return np.linalg.inv(P), float(np.median(np.abs(sol.fun)))

def _dense_lines():
    out = []
    for s in pitch_lines():
        for a, b in zip(s[:-1], s[1:]):
            n = max(2, int(np.hypot(*(b - a)) / 0.5))
            out.append(np.linspace(a, b, n))
    return out
