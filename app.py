"""Browser app: upload a clip -> click pitch points -> run -> report.
    streamlit run app.py
"""
import fcntl, json, os, shutil, subprocess, sys, time, uuid
from pathlib import Path

import cv2, numpy as np, pandas as pd, streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from pitch import L, W, calibrate, draw_pitch_overlay, pitch_lines, refine_with_lines

HERE = Path(__file__).parent
SHOW_W = 960  # width the frame is shown at; clicks are scaled back to full resolution

# Public demo mode (set DEMO_MODE=1 in the host's env vars or Streamlit secrets): short clips only,
# one analysis at a time, uploads deleted after a while.
DEMO = os.environ.get("DEMO_MODE", "") == "1"
MAX_SECS = int(os.environ.get("DEMO_MAX_SECONDS", 10)) if DEMO else None
JOB_TTL_H = float(os.environ.get("DEMO_JOB_TTL_HOURS", 2))
JOBS = Path(os.environ.get("SOCCER_JOBS_DIR", "/tmp/soccer-jobs" if DEMO else HERE / "jobs"))
DETECTOR_SIZE = os.environ.get("DETECTOR_SIZE", "medium")   # RF-DETR nano/small/medium/large
JOBS.mkdir(parents=True, exist_ok=True)

LANDMARKS = {
    "Centre spot": (L / 2, 34),
    "Halfway line meets FAR touchline": (L / 2, 0),
    "Halfway line meets NEAR touchline": (L / 2, W),
    "Centre circle meets halfway line (far side)": (L / 2, 34 - 9.15),
    "Centre circle meets halfway line (near side)": (L / 2, 34 + 9.15),
    "LEFT penalty box: far corner on the box line": (16.5, 34 - 20.16),
    "LEFT penalty box: near corner on the box line": (16.5, 34 + 20.16),
    "LEFT penalty box: far corner on the goal line": (0, 34 - 20.16),
    "LEFT penalty box: near corner on the goal line": (0, 34 + 20.16),
    "LEFT penalty spot": (11, 34),
    "LEFT penalty arc meets box line (far side)": (16.5, 34 - 7.31),
    "LEFT penalty arc meets box line (near side)": (16.5, 34 + 7.31),
    "RIGHT penalty box: far corner on the box line": (L - 16.5, 34 - 20.16),
    "RIGHT penalty box: near corner on the box line": (L - 16.5, 34 + 20.16),
    "RIGHT penalty box: far corner on the goal line": (L, 34 - 20.16),
    "RIGHT penalty box: near corner on the goal line": (L, 34 + 20.16),
    "RIGHT penalty spot": (L - 11, 34),
    "RIGHT penalty arc meets box line (far side)": (L - 16.5, 34 - 7.31),
    "RIGHT penalty arc meets box line (near side)": (L - 16.5, 34 + 7.31),
    "Corner flag: far left": (0, 0),
    "Corner flag: far right": (L, 0),
    "Corner flag: near left": (0, W),
    "Corner flag: near right": (L, W),
}

st.set_page_config(page_title="Match Tracker", layout="wide")
st.title("⚽ Match Tracker")
st.caption("Upload a match clip, mark a few pitch points, and get per-player distance, speed and heatmaps.")

if DEMO:
    st.info(f"**Public demo.** Clips are cut to the first {MAX_SECS} seconds and run on a small shared CPU, "
            "so one analysis takes a few minutes and only one runs at a time. Uploaded videos and results are "
            f"deleted after about {JOB_TTL_H:g} hours. Only upload footage you have the right to share.")

ss = st.session_state
ss.setdefault("job", None); ss.setdefault("points", []); ss.setdefault("last_click", None)


def cleanup_old_jobs():
    cutoff = time.time() - JOB_TTL_H * 3600
    for d in JOBS.iterdir():
        if d.is_dir() and d.stat().st_mtime < cutoff:
            shutil.rmtree(d, ignore_errors=True)


def normalise_video(src, dst):
    """Re-encode the upload to H.264 MP4 (phones often send HEVC .mov that OpenCV can't read),
    at most 1920 px wide, no audio, and in demo mode only the first MAX_SECS seconds."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src)]
    if MAX_SECS: cmd += ["-t", str(MAX_SECS)]
    cmd += ["-vf", "scale='min(1920,iw)':-2", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", str(dst)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600).returncode == 0


@st.cache_data
def pitch_guide():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.add_patch(plt.Rectangle((-3, -3), L + 6, W + 6, color="#3a7d44"))
    for s in pitch_lines(): ax.plot(s[:, 0], s[:, 1], color="white", lw=1)
    for i, (name, (x, y)) in enumerate(LANDMARKS.items(), 1):
        ax.plot(x, y, "o", color="yellow", ms=5); ax.annotate(str(i), (x, y), (4, 4), textcoords="offset points",
                                                              color="yellow", fontsize=8, weight="bold")
    ax.text(L / 2, -1.2, "FAR side (away from camera)", color="white", ha="center", fontsize=8)
    ax.text(L / 2, W + 2.2, "NEAR side (camera side)", color="white", ha="center", fontsize=8)
    ax.set_xlim(-3, L + 3); ax.set_ylim(W + 3, -3); ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(); fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3]


# ------------------------------------------------------------------ 1. upload
st.header("1. Upload a clip")
hint = (f"Match video (mp4/mov) from a wide view. Only the first {MAX_SECS} seconds are used." if DEMO else
        "Match video (mp4/mov). Start with 30–60 seconds from a wide view.")
up = st.file_uploader(hint, type=["mp4", "mov", "avi", "mkv", "m4v"])
if up is not None and (ss.job is None or ss.job["name"] != up.name):
    if DEMO: cleanup_old_jobs()
    jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    d = JOBS / jid; d.mkdir(parents=True, exist_ok=True)
    raw = d / ("upload" + Path(up.name).suffix.lower())
    raw.write_bytes(up.getbuffer())
    vp = d / "input.mp4"
    with st.spinner("Preparing video…"):
        ok = normalise_video(raw, vp)
    raw.unlink(missing_ok=True)
    if not ok:
        st.error("Couldn't read that video. Try exporting it as a standard MP4 (H.264)."); st.stop()
    cap = cv2.VideoCapture(str(vp)); ok, f0 = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS) or 25; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not ok:
        st.error("Couldn't read that video. Try exporting it as a standard MP4 (H.264)."); st.stop()
    cv2.imwrite(str(d / "frame0.jpg"), f0)
    ss.job = {"id": jid, "dir": str(d), "video": str(vp), "name": up.name, "fps": fps, "frames": n,
              "size": f0.shape[:2]}
    ss.points = []

if ss.job is None:
    st.info("Waiting for a video."); st.stop()
job = ss.job; jd = Path(job["dir"])
st.write(f"**{job['name']}**: {job['frames'] / job['fps']:.0f} s, {job['size'][1]}×{job['size'][0]}")

# ------------------------------------------------------------------ 2. calibrate
st.header("2. Mark pitch points")
st.write("Pick a landmark from the list, then click exactly where it is in the frame. "
         "Mark **at least 4**, spread out (not all on one line). Two on the halfway line and two penalty-box "
         "corners work well.")
c1, c2 = st.columns([3, 2])
with c2:
    st.image(pitch_guide(), caption="Landmark numbers")
    names = list(LANDMARKS)
    used = {p["name"] for p in ss.points}
    choice = st.selectbox("Landmark to place next", [f"{i}. {n}" for i, n in enumerate(names, 1) if n not in used])
    for i, p in enumerate(ss.points):
        cc = st.columns([5, 1])
        cc[0].write(f"✅ {p['name']}  →  ({p['img'][0]:.0f}, {p['img'][1]:.0f}) px")
        if cc[1].button("✕", key=f"del{i}"):
            ss.points.pop(i); st.rerun()
with c1:
    img = Image.open(jd / "frame0.jpg").convert("RGB")
    scale = img.width / SHOW_W
    show = np.array(img.resize((SHOW_W, int(img.height / scale))))
    for p in ss.points:
        x, y = int(p["img"][0] / scale), int(p["img"][1] / scale)
        cv2.circle(show, (x, y), 6, (255, 255, 0), 2)
        cv2.putText(show, str(names.index(p["name"]) + 1), (x + 8, y - 8), 0, .6, (255, 255, 0), 2)
    click = streamlit_image_coordinates(show, key="frame")
    if click and click != ss.last_click and choice:
        ss.last_click = click
        name = choice.split(". ", 1)[1]
        ss.points.append({"name": name, "img": [click["x"] * scale, click["y"] * scale],
                          "pitch": list(LANDMARKS[name])})
        st.rerun()

def max_on_one_line(pts):
    """Largest number of the marked pitch points that lie on a single straight line."""
    pts = np.array(pts, float); best = 2
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = pts[j] - pts[i]
            cross = np.abs(d[0] * (pts[:, 1] - pts[i, 1]) - d[1] * (pts[:, 0] - pts[i, 0])) / np.hypot(*d)
            best = max(best, int((cross < 0.5).sum()))
    return best


calib_ok = False
if len(ss.points) >= 4 and max_on_one_line([p["pitch"] for p in ss.points]) > len(ss.points) - 2:
    st.warning("Too many of your points sit on the same pitch line (for example, all on the halfway line). "
               "Add points on a different line, such as two penalty-box corners.")
elif len(ss.points) >= 4:
    try:
        H = calibrate([p["img"] for p in ss.points], [p["pitch"] for p in ss.points])
        f0 = cv2.imread(str(jd / "frame0.jpg"))
        for _ in range(2):   # snap the clicked guess onto the visible white lines
            H2, err = refine_with_lines(f0, H)
            if err is not None and err < 3: H = H2
        json.dump({"frame": 0, "H": H.tolist(), "points": ss.points}, open(jd / "calib.json", "w"))
        chk = draw_pitch_overlay(cv2.imread(str(jd / "frame0.jpg")), H)
        st.image(cv2.cvtColor(chk, cv2.COLOR_BGR2RGB), width=SHOW_W,
                 caption="Check: the red lines should sit on the real pitch lines. If not, remove a point and re-click.")
        calib_ok = True
    except Exception as e:
        st.warning(f"Those points don't define the pitch yet ({e}). Add a point off the line of the others.")
else:
    st.info(f"{len(ss.points)}/4 points marked.")

# ------------------------------------------------------------------ 3. run
st.header("3. Analyse")
with st.expander("Options"):
    clip_s = int(max(5, job["frames"] / job["fps"]))
    secs = st.slider("Seconds to analyse (from the start)", 5, clip_s, min(MAX_SECS or 30, clip_s))
    overlay = st.text_input("Screen overlays to ignore (score bug / logo), as x1,y1,x2,y2;… in pixels", "")
    st.caption("On a normal CPU, expect ~8 s of processing per second of video. A GPU server is ~20× faster.")


def run_step(cmd, label, total=None, log=None):
    bar = st.progress(0.0, text=label)
    p = subprocess.Popen(cmd, cwd=HERE, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    try:
        while p.poll() is None:
            time.sleep(2)
            if total:
                lines = [l for l in open(log).read().splitlines() if l.split(" ")[0].isdigit()]
                done = int(lines[-1].split()[0]) if lines else 0
                bar.progress(min(done / total, 1.0), text=f"{label}: {done}/{total} frames")
    except BaseException:          # page closed or rerun: don't leave the job running
        p.kill(); raise
    bar.progress(1.0, text=f"{label}: done")
    if p.returncode != 0:
        st.error(f"{label} failed. Last lines of the log:"); st.code(open(log).read()[-2000:]); st.stop()


if st.button("▶ Run analysis", type="primary", disabled=not calib_ok):
    nf = int(secs * job["fps"])
    lock = open(JOBS / ".run.lock", "w")
    try:   # one analysis at a time, so parallel visitors don't starve each other of CPU and memory
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        st.warning("Someone else's clip is being analysed right now. Please try again in a few minutes.")
        st.stop()
    try:
        run_step([sys.executable, "detect.py", job["video"], "--out", str(jd / "detections.json"),
                  "--size", DETECTOR_SIZE, "--max-frames", str(nf)], "Detecting players and ball", nf,
                 jd / "detect.log")
        run_step([sys.executable, "analyze.py", job["video"], str(jd / "detections.json"), str(jd / "calib.json"),
                  "--out", str(jd / "out"), "--overlay", overlay], "Tracking, mapping and stats", None,
                 jd / "analyze.log")
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN); lock.close()
    st.rerun()

# ------------------------------------------------------------------ 4. report
out = jd / "out"
if (out / "player_stats.csv").exists():
    st.header("4. Report")
    stats = pd.read_csv(out / "player_stats.csv")
    stats = stats.rename(columns={"track_id": "Player ID", "team": "Team", "seconds_tracked": "Seconds seen",
                                  "distance_m": "Distance (m)", "top_speed_kmh": "Top speed (km/h)",
                                  "distance_per_min_m": "m per minute", "avg_x": "Avg X (m)", "avg_y": "Avg Y (m)"})
    st.video(str(out / "annotated.mp4"))
    st.image(str(out / "heatmaps" / "teams.png"), caption="Where each team spent its time")
    t1, t2 = st.columns([3, 2])
    with t1:
        st.subheader("Players")
        st.dataframe(stats, hide_index=True, use_container_width=True)
        st.caption("A player can appear under 2–3 IDs if the tracker lost them (crossing players, leaving the frame).")
    with t2:
        st.subheader("Player heatmap")
        pid = st.selectbox("Player ID", stats["Player ID"].tolist())
        st.image(str(out / "heatmaps" / f"player_{pid}.png"))
    d1, d2, d3 = st.columns(3)
    d1.download_button("Player stats (CSV)", open(out / "player_stats.csv", "rb"), "player_stats.csv")
    d2.download_button("All positions (CSV)", open(out / "tracks.csv", "rb"), "tracks.csv")
    d3.download_button("Annotated video", open(out / "annotated.mp4", "rb"), "annotated.mp4")
