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
import base64, io
import scout, viz

GLOSSARY = {
    "Possession": "A team has the ball from its first touch until the other team touches it. Time when the ball "
                  "is out of view for more than 3 s is left out.",
    "Touch": "A spell where the ball is at the player's feet (or in a goalkeeper's hands).",
    "Time on ball": "Total seconds the player had the ball under control.",
    "Pass": "The ball goes from one player to another. Completed if a teammate receives it, lost if an opponent does.",
    "Progressive pass / carry": "Moves the ball at least 10 m toward the opponent's goal.",
    "Carry": "The player moves at least 3 m with the ball at his feet.",
    "Dribble": "While carrying the ball, an opponent gets within 2 m. Won if the player keeps the ball.",
    "Ball won": "Tackle / duel won (took the ball from a nearby opponent) or interception (cut out a pass).",
    "Ball lost": "Lost the ball in a duel, or a pass reached an opponent.",
    "Pressure": "Closed down the opposing ball carrier to within 3 m.",
    "High-speed running": "Metres covered above 19.8 km/h.",
    "Sprint": "A run above 25 km/h lasting at least 1 second.",
    "Pass in the air": "A lofted ball. Seen as the ball drifting off the straight line toward the far touchline "
                       "(a high ball is projected further away on the pitch), or a 30 m+ ball that the camera loses.",
    "Long ball": "A pass of 30 m or more.",
    "Cross": "A pass from a wide area of the final third into the penalty box.",
    "Switch of play": "A pass that moves the ball 25 m or more across the pitch.",
    "Shot": "Kicked within 35 m of goal with the ball heading for the goal fast, and no teammate receives it. "
            "Outcome: saved / claimed by the keeper, blocked, on target (check the video: goals aren't confirmed) "
            "or off target.",
    "xG (expected goals)": "Chance quality from 0 to 1, from the shot's distance and angle only (a penalty-spot "
                           "shot is about 0.3). Rough: it doesn't know about headers or defenders.",
    "Key pass": "The pass right before a teammate's shot.",
    "Counter-attack": "Won the ball in its own half and reached the final third (70 m from its own goal) within 12 s.",
    "Possession sequence": "An unbroken run of touches by one team.",
    "Defensive line": "Average distance from its own goal of the team's 4 deepest outfield players when the other "
                      "team has the ball. Needs most players in view, so it's most reliable from a wide camera.",
}
STYLE_HELP = {
    "Possession": "Share of the ball", "Patience": "Passes per possession", "Directness": "Long balls and how fast "
    "the ball goes forward", "Pressing": "Pressures per minute without the ball", "Width": "How wide the team "
    "spreads with the ball", "Counter threat": "Counter-attacks per possession", "Long-range shooting":
    "Share of shots from outside the box", "Defensive line": "How high the back line defends"}
NICE_COLS = {"player": "Player", "team": "Team", "role": "Role", "ids": "Tracker IDs",
             "seconds_seen": "Seconds seen", "distance_m": "Distance (m)", "m_per_min": "m / min",
             "top_speed_kmh": "Top speed (km/h)", "high_speed_m": "High-speed (m)", "sprints": "Sprints",
             "touches": "Touches", "possession_s": "Time on ball (s)", "passes": "Passes",
             "passes_completed": "Passes completed", "pass_accuracy_pct": "Pass %",
             "progressive_passes": "Progressive passes", "avg_pass_m": "Avg pass (m)", "carries": "Carries",
             "carry_m": "Carried (m)", "progressive_carries": "Progressive carries", "dribbles": "Dribbles",
             "dribbles_won": "Dribbles won", "ball_wins": "Balls won", "interceptions": "Interceptions",
             "tackles_won": "Tackles won", "ball_losses": "Balls lost", "pressures": "Pressures",
             "shots": "Shots", "shots_outside_box": "Shots outside box", "xg": "xG", "key_passes": "Key passes",
             "aerial_passes": "Passes in air", "long_balls": "Long balls", "crosses": "Crosses", "saves": "Saves",
             "blocks": "Blocks",
             "avg_x": "Avg X (m)", "avg_y": "Avg Y (m)"}
EVENT_ICONS = {"Touch": "⚪", "Pass": "➡️", "Carry": "🏃", "Dribble": "🌀", "Tackle / duel won": "🛡️",
               "Interception": "✂️", "Lost the ball": "❌", "Pressure": "🔥", "Shot": "🥅", "Save": "🧤",
               "Block": "🧱"}


def fig_png(fig):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
    import matplotlib.pyplot as plt; plt.close(fig)
    return buf.getvalue()


def crop_url(out, tid):
    p = out / "crops" / f"{tid}.jpg"
    if not p.exists(): return None
    im = cv2.imread(str(p)); h = 90
    im = cv2.resize(im, (max(1, int(im.shape[1] * h / im.shape[0])), h))
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im)[1]).decode()


@st.cache_data(show_spinner="Crunching possession and player stats…")
def analyse(out_dir, fps, roster_json, attack_json, names_json):
    tracks = pd.read_csv(Path(out_dir) / "tracks.csv")
    ball = pd.read_csv(Path(out_dir) / "ball.csv")
    roster = pd.read_json(io.StringIO(roster_json)) if roster_json else None
    return scout.compute(tracks, ball, fps, roster, json.loads(attack_json) or None, json.loads(names_json) or None)


def possession_bar(teams, names):
    a, b = teams.iloc[0], teams.iloc[1]
    ca, cb = viz.TEAM_COLORS["Team A"], viz.TEAM_COLORS["Team B"]
    pa = int(a.possession_pct); pb = 100 - pa
    st.markdown(f"""
<div style="display:flex;justify-content:space-between;font-weight:700;font-size:1.1rem;margin-bottom:4px">
  <span style="color:{ca}">{names['Team A']} {pa}%</span><span>Possession</span>
  <span style="color:{cb}">{pb}% {names['Team B']}</span></div>
<div style="display:flex;height:22px;border-radius:11px;overflow:hidden;margin-bottom:10px">
  <div style="width:{pa}%;background:{ca}"></div><div style="width:{pb}%;background:{cb}"></div></div>""",
                unsafe_allow_html=True)


def report(out):
    fps = job["fps"]
    tracks0 = pd.read_csv(out / "tracks.csv")
    settings_p = out / "settings.json"
    settings = json.load(open(settings_p)) if settings_p.exists() else {}
    names = {"Team A": "Team A", "Team B": "Team B", **settings.get("team_names", {})}
    roster_p = out / "roster_user.csv"
    roster = pd.read_csv(roster_p) if roster_p.exists() else scout.default_roster(tracks0)
    roster["name"] = roster["name"].fillna("").astype(str)
    auto_att = scout.attack_directions(tracks0)
    attack = settings.get("attack") or auto_att

    # ---------------- who is who
    with st.expander("✏️ **Who is who?** Name players, merge duplicates, fix teams", expanded=False):
        st.write("The tracker gives everyone a number. Type real names or shirt numbers here. "
                 "**Give two IDs the same name to merge them into one player** (the tracker sometimes loses a "
                 "player and gives them a new ID). Set a goalkeeper's team, and mark referees or anyone else "
                 "you want left out.")
        with st.form("roster"):
            c1, c2, c3 = st.columns(3)
            na = c1.text_input("Name for Team A (blue in the charts)", names["Team A"])
            nb = c2.text_input("Name for Team B (orange in the charts)", names["Team B"])
            ra = c3.radio(f"Team A attacks toward…", ["→ right", "← left"],
                          index=0 if attack.get("Team A", 1) > 0 else 1, horizontal=True,
                          help="Seen from the camera. Guessed from where each team stands; fix it if it's wrong.")
            ed = roster.copy()
            ed.insert(0, "photo", [crop_url(out, t) for t in ed.track_id])
            ed["team"] = ed.team.map({"Team A": "Team A", "Team B": "Team B"}).fillna(ed.team)
            ed = st.data_editor(
                ed, hide_index=True, use_container_width=True, disabled=["photo", "track_id", "seconds"],
                column_order=["photo", "track_id", "name", "team", "role", "seconds"],
                column_config={
                    "photo": st.column_config.ImageColumn("Photo", width="small"),
                    "track_id": st.column_config.NumberColumn("ID", width="small"),
                    "name": st.column_config.TextColumn("Name / shirt number", help="Same name = same player"),
                    "team": st.column_config.SelectboxColumn("Team", options=scout.ROSTER_TEAMS, required=True,
                                                             help="Team A / Team B are renamed above"),
                    "role": st.column_config.SelectboxColumn("Role", options=["Player", "Goalkeeper", "Official"],
                                                             required=True),
                    "seconds": st.column_config.NumberColumn("Seconds seen", format="%.0f s")})
            b1, b2 = st.columns([1, 4])
            save = b1.form_submit_button("Apply changes", type="primary")
            reset = b2.form_submit_button("Reset to automatic")
        if save:
            ed.drop(columns=["photo"]).to_csv(roster_p, index=False)
            a_ = 1 if ra.startswith("→") else -1
            json.dump({"team_names": {"Team A": na.strip() or "Team A", "Team B": nb.strip() or "Team B"},
                       "attack": {"Team A": a_, "Team B": -a_}}, open(settings_p, "w"))
            st.rerun()
        if reset:
            roster_p.unlink(missing_ok=True); settings_p.unlink(missing_ok=True); st.rerun()

    tn = {k: v for k, v in names.items() if v != k}
    R = analyse(str(out), fps, roster.to_json(), json.dumps(attack), json.dumps(tn))
    P, E, T, TR = R["players"], R["events"], R["teams"], R["tracks"]
    A = R["attack"]
    disp = {"Team A": names["Team A"], "Team B": names["Team B"]}
    teams_shown = [disp["Team A"], disp["Team B"]]
    possession_bar(T, disp)

    tab_match, tab_scout, tab_players, tab_events, tab_video = st.tabs(
        ["📊 Match", "🔎 Scout a player", "📋 All players", "⏱️ Events", "🎬 Video & downloads"])

    # ---------------- match
    with tab_match:
        cmp = T.set_index("team").T
        cmp = cmp.rename(index={"possession_pct": "Possession %", "passes": "Passes", "passes_completed":
                                "Passes completed", "pass_accuracy_pct": "Pass accuracy %", "progressive_passes":
                                "Progressive passes", "carries": "Carries", "dribbles": "Dribbles",
                                "dribbles_won": "Dribbles won", "ball_wins": "Balls won", "ball_losses":
                                "Balls lost", "pressures": "Pressures", "distance_m": "Distance (m)",
                                "sprints": "Sprints", "players_seen": "Players seen", "aerial_passes":
                                "Passes in the air", "long_balls": "Long balls", "crosses": "Crosses",
                                "shots": "Shots", "shots_outside_box": "Shots from outside box", "xg": "xG"})
        c1, c2 = st.columns([2, 3])
        with c1:
            st.subheader("Team comparison")
            fmt = lambda v: "–" if v != v else (f"{v:g}" if isinstance(v, (int, float)) else str(v))
            st.dataframe(cmp.map(fmt), use_container_width=True, height=700)
        with c2:
            st.subheader("Possession over time")
            st.image(fig_png(viz.possession_timeline(R["possession"], fps, tn)))
            top = P[P.team.isin(teams_shown)]
            if len(top):
                st.subheader("Standouts")
                s1, s2, s3, s4 = st.columns(4)
                for col, c, lab, unit in [(s1, "distance_m", "Most distance", " m"),
                                          (s2, "top_speed_kmh", "Fastest", " km/h"),
                                          (s3, "touches", "Most touches", ""),
                                          (s4, "ball_wins", "Most balls won", "")]:
                    r = top.loc[top[c].idxmax()]
                    col.metric(lab, f"{r[c]:g}{unit}"); col.caption(f"**{r.player}** · {r.team}")
        import matplotlib.pyplot as plt
        st.subheader("🧭 How each team plays")
        S = R["style"]
        conf = S[teams_shown[0]]["confidence"]
        st.caption(f"A scout's summary from this clip. Confidence: **{conf}** "
                   + ("(a few seconds of football only hint at a style: analyse a full half for a real profile)."
                      if conf == "low" else "(more minutes make it more reliable)."))
        cols = st.columns(2)
        for col, tm in zip(cols, teams_shown):
            stl = S[tm]; mm = stl["metrics"]; c_ = viz.team_color(tm, tn)
            with col:
                st.markdown(f"<h4 style='color:{c_};margin-bottom:0'>{tm}</h4>", unsafe_allow_html=True)
                if stl["tags"]:
                    st.markdown(" ".join(
                        f"<span style='background:{c_};color:white;border-radius:12px;padding:3px 10px;"
                        f"margin:2px;display:inline-block;font-size:.9rem'>{n}</span>" for n, _ in stl["tags"]),
                        unsafe_allow_html=True)
                    st.markdown("\n".join(f"- **{n}**: {w}" for n, w in stl["tags"]))
                else:
                    st.write("No clear style shows in this clip yet.")
                fig = plt.figure(figsize=(4.6, 4.2))
                viz.style_radar(fig.add_subplot(polar=True), stl["axes"], c_)
                st.image(fig_png(fig), width=420)
                with st.expander("Numbers behind it"):
                    nice = {"possession_pct": "Possession %", "passes_per_sequence": "Passes per possession",
                            "longest_sequence_passes": "Longest passing move", "avg_sequence_s":
                            "Avg possession length (s)", "forward_speed_mps": "Speed toward goal (m/s)",
                            "long_ball_pct": "Long balls %", "aerial_pass_pct": "Passes in the air %",
                            "crosses": "Crosses", "switches": "Switches of play", "counter_attacks":
                            "Counter-attacks", "shots": "Shots", "shots_outside_box": "Shots from outside box",
                            "xg": "xG", "pressures_per_min": "Pressures / min without ball", "ball_wins_opp_half":
                            "Balls won in opponent half", "def_line_m": "Defensive line (m from own goal)",
                            "width_m": "Width with the ball (m)", "attacks_left_pct": "Attacks down the left %",
                            "attacks_centre_pct": "Attacks through the centre %", "attacks_right_pct":
                            "Attacks down the right %"}
                    st.dataframe(pd.DataFrame({"": [nice[k] for k in nice], "Value": [
                        "–" if mm[k] != mm[k] else str(mm[k]) for k in nice]}), hide_index=True,
                        use_container_width=True)
                    st.caption(" · ".join(f"**{k}**: {v}" for k, v in STYLE_HELP.items()))
        st.subheader("🥅 Shots and crosses")
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        for i, tm in enumerate(teams_shown):
            viz.shot_map(axs[i], E, tm, viz.team_color(tm, tn), A.get(tm))
        st.image(fig_png(fig))
        st.caption("Circle size = xG. Colour: 🟢 on target · 🔵 saved/claimed · 🟠 blocked · 🔴 off target. "
                   "Yellow dashed arrows = crosses.")
        if len(R["sequences"]):
            with st.expander("Possession sequences"):
                sq = R["sequences"].rename(columns={"team": "Team", "start_s": "Start (s)", "end_s": "End (s)",
                                                    "seconds": "Seconds", "passes": "Passes", "start_x":
                                                    "Started (m from own goal)", "max_x": "Furthest (m)",
                                                    "progress_m": "Gained (m)", "speed_mps": "m/s forward",
                                                    "started_by": "How it started", "shot": "Ended in shot",
                                                    "counter": "Counter-attack"})
                st.dataframe(sq, hide_index=True, use_container_width=True)
        st.subheader("Where each team played and how it passed")
        fig, axs = plt.subplots(2, 2, figsize=(12, 8))
        for i, tm in enumerate(teams_shown):
            viz.heatmap(axs[0, i], TR[TR.team == tm], f"{tm}: heatmap")
            viz.pass_network(axs[1, i], TR, E, tm, viz.team_color(tm, tn), A.get(tm))
        st.image(fig_png(fig))
        st.caption("Pass network: dots are each player's average position (bigger = more touches); "
                   "lines join players who passed to each other (thicker = more passes).")

    # ---------------- scout a player
    with tab_scout:
        opts = P[P.team.isin(teams_shown)].player.tolist() + P[~P.team.isin(teams_shown)].player.tolist()
        lab = {p: f"{p}  ({P.set_index('player').team[p]})" for p in opts}
        p = st.selectbox("Player", opts, format_func=lab.get, key="scout_player")
        me = P[P.player == p].iloc[0]
        ids = [int(i) for i in str(me.ids).split(", ")]
        photo_p = next((out / "crops" / f"{i}.jpg" for i in ids if (out / "crops" / f"{i}.jpg").exists()), None)
        c0, c1 = st.columns([1, 5])
        with c0:
            if photo_p: st.image(str(photo_p), use_container_width=True)
        with c1:
            st.markdown(f"### {p}")
            st.caption(f"{me.team} · {me.role} · seen for {me.seconds_seen:.0f} s · tracker IDs {me.ids}")
            pc = scout.percentiles(P, p) if me.team in teams_shown else {}
            def m(col, key, label, fmt="{:g}"):
                v = me[key]
                help_ = f"Better than {pc[key]}% of players in this clip" if key in pc else None
                col.metric(label, "–" if v != v else fmt.format(v), help=help_)
            st.markdown("**🏃 Physical**")
            k = st.columns(5)
            m(k[0], "distance_m", "Distance (m)"); m(k[1], "m_per_min", "Metres / min")
            m(k[2], "top_speed_kmh", "Top speed (km/h)"); m(k[3], "high_speed_m", "High-speed run (m)")
            m(k[4], "sprints", "Sprints")
        st.markdown("**⚽ On the ball**")
        k = st.columns(5)
        m(k[0], "touches", "Touches"); m(k[1], "possession_s", "Time on ball (s)")
        m(k[2], "carries", "Carries"); m(k[3], "carry_m", "Carried (m)")
        k[4].metric("Dribbles won", f"{me.dribbles_won} / {me.dribbles}")
        st.markdown("**🎯 Passing**")
        k = st.columns(5)
        k[0].metric("Passes completed", f"{me.passes_completed} / {me.passes}")
        m(k[1], "pass_accuracy_pct", "Pass accuracy", "{:.0f}%"); m(k[2], "progressive_passes", "Progressive passes")
        m(k[3], "aerial_passes", "Passes in the air"); m(k[4], "long_balls", "Long balls (30 m+)")
        st.markdown("**🥅 Attacking**")
        k = st.columns(5)
        m(k[0], "shots", "Shots"); m(k[1], "shots_outside_box", "Shots outside box"); m(k[2], "xg", "xG")
        m(k[3], "key_passes", "Key passes"); m(k[4], "crosses", "Crosses")
        st.markdown("**🛡️ Defending**")
        k = st.columns(5)
        m(k[0], "ball_wins", "Balls won"); m(k[1], "tackles_won", "Tackles / duels won")
        m(k[2], "interceptions", "Interceptions"); m(k[3], "pressures", "Pressures"); m(k[4], "ball_losses", "Balls lost")
        if me.role == "Goalkeeper":
            k = st.columns(5); m(k[0], "saves", "Saves / claims"); m(k[1], "blocks", "Blocks")

        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        viz.heatmap(axs[0], TR[TR.player == p], "Heatmap (cyan = running path)")
        viz.action_map(axs[1], E[E.player == p], "Actions", A.get(me.team))
        st.image(fig_png(fig))
        st.caption(viz.ACTION_LEGEND)

        st.markdown("**📝 Scout notes**")
        notes = scout.scouting_notes(P, p) if me.team in teams_shown else ["Not a team player."]
        st.markdown("\n".join(f"- {n}" for n in notes))
        photo = cv2.cvtColor(cv2.imread(str(photo_p)), cv2.COLOR_BGR2RGB) if photo_p else None
        card = fig_png(viz.scout_card(P, p, TR, E, A, notes, photo, tn))
        st.download_button("⬇️ Download scout card (PNG)", card, f"scout_card_{p.replace(' ', '_')}.png",
                           "image/png", type="primary")
        with st.expander("Preview scout card"):
            st.image(card)

        others = st.multiselect("Compare with…", [o for o in opts if o != p], max_selections=3)
        if others:
            keys = ["distance_m", "top_speed_kmh", "sprints", "touches", "possession_s", "passes_completed",
                    "pass_accuracy_pct", "progressive_passes", "aerial_passes", "carry_m", "dribbles_won", "shots",
                    "xg", "key_passes", "crosses", "ball_wins",
                    "pressures", "ball_losses"]
            cmpp = P.set_index("player").loc[[p, *others], keys].T.rename(index=NICE_COLS)
            st.dataframe(cmpp, use_container_width=True)

    # ---------------- all players
    with tab_players:
        team_f = st.radio("Show", ["Everyone", *teams_shown], horizontal=True)
        show = P if team_f == "Everyone" else P[P.team == team_f]
        st.dataframe(show.rename(columns=NICE_COLS), hide_index=True, use_container_width=True, height=520,
                     column_config={
                         "Distance (m)": st.column_config.ProgressColumn("Distance (m)", format="%.0f",
                                                                         max_value=float(P.distance_m.max() or 1)),
                         "Touches": st.column_config.ProgressColumn("Touches", format="%d",
                                                                    max_value=int(P.touches.max() or 1)),
                         "Pass %": st.column_config.NumberColumn("Pass %", format="%.0f%%")})
        st.caption("Click a column header to sort. Merge duplicate IDs in **Who is who?** above.")
        with st.expander("📖 What does each stat mean?"):
            for k_, v_ in GLOSSARY.items(): st.markdown(f"**{k_}**: {v_}")

    # ---------------- events
    with tab_events:
        st.write("Every touch, pass, shot, dribble and ball win the system found. **Click a row to watch it.**")
        f1, f2, f3 = st.columns(3)
        kinds = [k_ for k_ in EVENT_ICONS if k_ in set(E.event)]
        ev_f = f1.multiselect("Event", kinds, [k_ for k_ in kinds if k_ not in ("Touch", "Pressure")])
        tm_f = f2.multiselect("Team", teams_shown, teams_shown)
        pl_f = f3.multiselect("Player", opts)
        ee = E[E.event.isin(ev_f) & E.team.isin(tm_f)]
        if pl_f: ee = ee[ee.player.isin(pl_f) | ee.other.isin(pl_f)]
        view = pd.DataFrame({
            "Time": ee.time_s.map(lambda s: f"{int(s // 60)}:{s % 60:04.1f}"),
            "Event": ee.event.map(lambda e: f"{EVENT_ICONS.get(e, '')} {e}"), "Team": ee.team,
            "Player": ee.player, "With / against": ee.other.fillna(""),
            "Result": ee.success.map({True: "✅", False: "❌"}).fillna(""),
            "Type / outcome": ee.pass_type.fillna(ee.outcome).fillna(""),
            "Length (m)": ee.length_m, "Forward (m)": ee.forward_m, "xG": ee.xg})
        sel = st.dataframe(view, hide_index=True, use_container_width=True, on_select="rerun",
                           selection_mode="single-row", height=300, key="ev_table")
        start = 0
        if sel and sel.selection.rows:
            start = max(0, int(ee.iloc[sel.selection.rows[0]].time_s) - 2)
        st.video(str(out / "annotated.mp4"), start_time=start)
        st.caption("Playback starts 2 s before the selected event. The yellow triangle marks the ball carrier.")

    # ---------------- video & downloads
    with tab_video:
        st.video(str(out / "annotated.mp4"))
        st.caption("Coloured rings = team, yellow triangle = player on the ball, live possession bar top-left, "
                   "minimap bottom-left.")
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button("Player stats (CSV)", P.to_csv(index=False), "player_stats.csv")
        d2.download_button("Events (CSV)", E.to_csv(index=False), "events.csv")
        d3.download_button("All positions (CSV)", open(out / "tracks.csv", "rb"), "tracks.csv")
        d4.download_button("Annotated video", open(out / "annotated.mp4", "rb"), "annotated.mp4")

    st.caption("ℹ️ How reliable is this? Possession and events come from where the ball is seen next to a player's "
               "feet. A ball in the air or hidden behind players is missed, so short clips can undercount passes. "
               "Treat it as a first cut for scouting, and check key moments in the Events tab.")


out = jd / "out"
if (out / "tracks.csv").exists() and (out / "ball.csv").exists():
    st.header("4. Report")
    report(out)
