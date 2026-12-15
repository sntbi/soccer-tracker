"""Stage 3: tracking, camera compensation, pitch mapping, team split and per-player stats.

Inputs : the video, detections.json (from detect.py), calib.json (frame-0 landmarks -> H)
Outputs: out/tracks.csv, out/player_stats.csv, out/heatmaps/*.png, out/annotated.mp4
"""
import argparse, json, os
import numpy as np, pandas as pd, cv2
import supervision as sv
from trackers import ByteTrackTracker
from sklearn.cluster import KMeans
from scipy.signal import savgol_filter

from pitch import L, W, apply_h, refine_with_lines, draw_pitch_overlay, pitch_lines
from camera import static_mask

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("detections"); ap.add_argument("calib")
ap.add_argument("--out", default="out")
ap.add_argument("--overlay", default="1190,60,1860,160;1340,950,1860,1050",
                help="screen-fixed overlays to ignore (score bug, watermark): x1,y1,x2,y2;...")
ap.add_argument("--refine-every", type=int, default=5)
ap.add_argument("--min-track-sec", type=float, default=2.0)
a = ap.parse_args()
os.makedirs(f"{a.out}/heatmaps", exist_ok=True)

OVERLAYS = [tuple(map(int, s.split(","))) for s in a.overlay.split(";") if s]
dets = json.load(open(a.detections))
H0 = np.array(json.load(open(a.calib))["H"])
cap = cv2.VideoCapture(a.video)
FPS = cap.get(cv2.CAP_PROP_FPS) or 25
N = len(dets)

# ---------------------------------------------------------------- pass 1: track + camera + colors
tracker = ByteTrackTracker(lost_track_buffer=int(FPS * 2), frame_rate=FPS,
                           track_activation_threshold=0.4, high_conf_det_threshold=0.4)
rows, ball_rows, colors, Hs = [], [], {}, []
ign = None
prev_gray, H, prev_pts = None, H0.copy(), None
for t in range(N):
    ok, frame = cap.read()
    if not ok: break
    if t == 0:
        ign = np.full(frame.shape[:2], 255, np.uint8)
        for x1, y1, x2, y2 in OVERLAYS: ign[y1:y2, x1:x2] = 0
    d = np.array(dets[t]).reshape(-1, 6)
    per, ball = d[d[:, 5] == 0], d[d[:, 5] == 32]

    # camera motion: previous frame -> this frame, from background features at half resolution
    gray = cv2.cvtColor(cv2.resize(frame, None, fx=.5, fy=.5), cv2.COLOR_BGR2GRAY)
    if prev_gray is not None and prev_pts is not None and len(prev_pts) >= 8:
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None, winSize=(21, 21), maxLevel=3)
        g0, g1 = prev_pts[st == 1], p1[st == 1]
        G, _ = cv2.findHomography(g1 * 2, g0 * 2, cv2.RANSAC, 3.0) if len(g0) >= 8 else (None, None)
        if G is not None: H = H @ G          # img_t -> img_{t-1} -> pitch
    if t % a.refine_every == 0:
        mask = static_mask(frame.shape, per.tolist()) & ign
        H, _ = refine_with_lines(frame, H, mask)
    Hs.append(H.copy())
    m = cv2.resize(static_mask(frame.shape, per.tolist()) & ign, gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
    prev_pts = cv2.goodFeaturesToTrack(gray, 600, 0.01, 8, mask=m); prev_gray = gray

    # people tracking
    sd = sv.Detections(xyxy=per[:, :4].astype(np.float32), confidence=per[:, 4].astype(np.float32),
                       class_id=np.zeros(len(per), int))
    tr = tracker.update(sd)
    if len(tr):
        feet = np.column_stack([(tr.xyxy[:, 0] + tr.xyxy[:, 2]) / 2, tr.xyxy[:, 3]])
        pp = apply_h(H, feet)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        if t % 25 == 0:   # grass colour model, re-estimated each second (lighting / shadows change)
            gp = hsv[frame.shape[0] // 3:][::7, ::7].reshape(-1, 3)
            gp = gp[(gp[:, 0] > 25) & (gp[:, 0] < 95) & (gp[:, 1] > 40)]
            gh, gv = np.median(gp[:, 0]), np.percentile(gp[:, 2], 95) + 15
        for (x1, y1, x2, y2), tid, (px, py) in zip(tr.xyxy, tr.tracker_id, pp):
            if tid is None or tid < 0: continue
            rows.append((t, int(tid), px, py, x1, y1, x2, y2))
            if t % 3 == 0:   # shirt colour: torso pixels that are not grass
                h_, w_ = y2 - y1, x2 - x1
                crop = hsv[int(y1 + .15 * h_):int(y1 + .5 * h_), int(x1 + .2 * w_):int(x2 - .2 * w_)].reshape(-1, 3)
                isgrass = (np.abs(crop[:, 0].astype(int) - gh) < 8) & (crop[:, 2] < gv) & (crop[:, 1] > 40)
                px_ = crop[~isgrass]
                if len(px_) > 15:
                    bgr = cv2.cvtColor(np.uint8(px_)[None], cv2.COLOR_HSV2BGR)
                    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0].astype(float)
                    colors.setdefault(int(tid), []).append(np.median(lab, 0))
    # ball: most confident detection
    if len(ball):
        b = ball[ball[:, 4].argmax()]
        if b[4] > 0.25:
            c = apply_h(H, [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)])[0]   # GUESS: ball assumed on ground
            ball_rows.append((t, c[0], c[1], (b[0] + b[2]) / 2, (b[1] + b[3]) / 2))

df = pd.DataFrame(rows, columns="frame track_id x y bx1 by1 bx2 by2".split())
df["t"] = df.frame / FPS
# keep only people standing on the pitch (drops coaches, ball boys, crowd)
on = df.groupby("track_id").apply(lambda g: ((g.x > -2) & (g.x < L + 2) & (g.y > -1.5) & (g.y < W + 2)).mean(),
                                  include_groups=False)
dur = df.groupby("track_id").frame.count() / FPS
keep = on[(on > 0.8) & (dur >= a.min_track_sec)].index
df = df[df.track_id.isin(keep)].copy()

# ---------------------------------------------------------------- team split by shirt colour
tids = [k for k in keep if k in colors and len(colors[k]) >= 3]
feat = np.array([np.median(colors[k], 0) for k in tids])
km = KMeans(3, n_init=10, random_state=0).fit(feat * [0.5, 1, 1])   # Lab, lightness down-weighted
labels = km.labels_
sizes = np.bincount(labels, minlength=3)
order = np.argsort(-sizes)                    # two biggest clusters = the two teams, rest = refs/GKs
name = {order[0]: "Team A", order[1]: "Team B", order[2]: "Other (ref/GK?)"}
team = {k: name[l] for k, l in zip(tids, labels)}
df["team"] = df.track_id.map(team).fillna("Unknown")

# ---------------------------------------------------------------- smoothing + stats
def smooth(g):
    g = g.sort_values("frame").copy()
    w = min(len(g) // 2 * 2 - 1, int(FPS) // 2 * 2 + 1)
    if w >= 5:
        g["sx"] = savgol_filter(g.x, w, 2); g["sy"] = savgol_filter(g.y, w, 2)
    else:
        g["sx"], g["sy"] = g.x, g.y
    dt = g.frame.diff() / FPS
    step = np.hypot(g.sx.diff(), g.sy.diff())
    g["speed"] = (step / dt).where(dt > 0)
    g.loc[g.speed > 11, "speed"] = np.nan        # >11 m/s = tracking glitch, not a sprint
    g["step"] = step.where(g.speed.notna(), 0)
    return g
df = pd.concat([smooth(g) for _, g in df.groupby("track_id")])

stats = df.groupby("track_id").agg(team=("team", "first"), seconds_tracked=("t", lambda s: s.max() - s.min()),
                                   distance_m=("step", "sum"),
                                   top_speed_kmh=("speed", lambda s: s.rolling(int(FPS // 2), min_periods=3).mean().max() * 3.6),
                                   avg_x=("sx", "mean"), avg_y=("sy", "mean")).reset_index()
stats["distance_per_min_m"] = stats.distance_m / stats.seconds_tracked * 60
stats = stats.sort_values(["team", "distance_m"], ascending=[True, False]).round(2)
df.round(3).drop(columns=["step"]).to_csv(f"{a.out}/tracks.csv", index=False)
stats.to_csv(f"{a.out}/player_stats.csv", index=False)
pd.DataFrame(ball_rows, columns="frame x y px py".split()).round(3).to_csv(f"{a.out}/ball.csv", index=False)
np.save(f"{a.out}/homographies.npy", np.array(Hs))
print(stats.to_string())

# ---------------------------------------------------------------- heatmaps
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
def pitch_ax(ax):
    ax.add_patch(plt.Rectangle((-3, -3), L + 6, W + 6, color="#3a7d44", zorder=0))
    for s in pitch_lines(): ax.plot(s[:, 0], s[:, 1], color="white", lw=1, zorder=3)
def heat(ax, g, title):
    pitch_ax(ax)
    hgt, _, _ = np.histogram2d(g.sx, g.sy, bins=[42, 27], range=[[0, L], [0, W]])
    hgt = cv2.GaussianBlur(hgt.astype(np.float32), (0, 0), 1.5)
    ax.imshow(np.ma.masked_less(hgt.T, hgt.max() * 0.05), extent=[0, L, W, 0], cmap="hot", alpha=0.75,
              interpolation="bilinear", zorder=2)
    for _, tg in g.groupby("track_id"):           # path, broken where the tracker jumped
        x, y = tg.sx.to_numpy().copy(), tg.sy.to_numpy().copy()
        jump = tg.speed.isna().to_numpy(); x[jump] = np.nan; y[jump] = np.nan
        ax.plot(x, y, color="cyan", lw=0.6, alpha=0.7, zorder=4)
    ax.set_xlim(-3, L + 3); ax.set_ylim(W + 3, -3); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=9)
for tid, g in df.groupby("track_id"):
    s = stats[stats.track_id == tid].iloc[0]
    fig, ax = plt.subplots(figsize=(6, 4))
    heat(ax, g, f"#{tid} {s.team}  {s.distance_m:.0f} m in {s.seconds_tracked:.0f}s, top {s.top_speed_kmh:.1f} km/h")
    fig.savefig(f"{a.out}/heatmaps/player_{tid}.png", dpi=110, bbox_inches="tight"); plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, tm in zip(axs, ["Team A", "Team B"]):
    heat(ax, df[df.team == tm], f"{tm} – all players")
fig.savefig(f"{a.out}/heatmaps/teams.png", dpi=110, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- annotated video with minimap
TEAMC = {"Team A": (255, 255, 255), "Team B": (60, 255, 120), "Other (ref/GK?)": (0, 165, 255), "Unknown": (128, 128, 128)}
cap = cv2.VideoCapture(a.video)
mm_w, mm_h, sc = 420, 272, 4.0
mm_base = np.full((mm_h, mm_w, 3), (68, 125, 58), np.uint8)
for s in pitch_lines(): cv2.polylines(mm_base, [(s * sc + 0).astype(np.int32)], False, (255, 255, 255), 1)
VW, VH = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
vw = cv2.VideoWriter(f"{a.out}/annotated_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (VW, VH))
byf = {f: g for f, g in df.groupby("frame")}; ballf = {r[0]: r for r in ball_rows}
for t in range(N):
    ok, frame = cap.read()
    if not ok: break
    draw_pitch_overlay(frame, Hs[t], (0, 0, 255))
    mm = mm_base.copy()
    for r in byf.get(t, pd.DataFrame()).itertuples():
        c = TEAMC[r.team]
        cv2.ellipse(frame, (int((r.bx1 + r.bx2) / 2), int(r.by2)), (int((r.bx2 - r.bx1) * .6), 8), 0, -45, 225, c, 2)
        cv2.putText(frame, str(r.track_id), (int(r.bx1), int(r.by1) - 4), 0, .6, c, 2)
        cv2.circle(mm, (int(r.sx * sc), int(r.sy * sc)), 5, c, -1)
    if t in ballf:
        _, bx, by, px, py = ballf[t]
        cv2.circle(frame, (int(px), int(py)), 14, (0, 255, 255), 2)
        cv2.circle(mm, (int(bx * sc), int(by * sc)), 3, (0, 255, 255), -1)
    if VH >= mm_h + 20 and VW >= mm_w + 20:
        frame[VH - mm_h - 20:VH - 20, 20:20 + mm_w] = mm
    vw.write(frame)
vw.release()
os.system(f"ffmpeg -v error -y -i {a.out}/annotated_raw.mp4 -c:v libx264 -crf 26 -preset veryfast -pix_fmt yuv420p "
          f"{a.out}/annotated.mp4 && rm {a.out}/annotated_raw.mp4")
print("done")
