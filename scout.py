"""Stage 3: ball possession, on-the-ball events and scouting stats, from tracks.csv + ball.csv.

Everything here is cheap (no video, no model), so the app re-runs it instantly whenever the user renames
players, merges duplicate IDs or fixes a team.

    import scout
    roster = scout.default_roster(tracks)              # who is who; the user can edit it
    r = scout.compute(tracks, ball, fps, roster)        # -> possession, spells, events, player + team stats

How possession is decided (all thresholds are GUESSes, tuned on one broadcast clip, marked below):
- The ball's image position is interpolated over short gaps (the detector misses it in ~30% of frames).
- A player controls the ball when it is near their feet in the image, measured in body heights so it works at any
  distance from the camera. Goalkeepers also control it when it is inside their box (in their hands).
- A team keeps possession from its first touch until the other team touches the ball. Long stretches with no
  ball in view count as "no possession" and are left out of the percentages.
- Passes, carries, dribbles, ball wins and losses come from the order of the possession spells.
"""
import numpy as np, pandas as pd

from pitch import L, W

TEAMS = ("Team A", "Team B")
OFFICIAL, IGNORE = "Referee / official", "Ignore"
ROSTER_TEAMS = [*TEAMS, OFFICIAL, IGNORE]

CTRL_DIST = 0.75        # GUESS: ball within 0.75 body-heights of the feet (image space) = under control
BALL_GAP_FILL = 10      # frames: interpolate the ball over gaps up to 0.4 s at 25 fps
SPELL_BRIDGE = 6        # frames without a controller inside one player's spell (the ball pops off the foot)
MIN_SPELL = 2           # frames
NO_BALL_RESET = 3.0     # s without seeing the ball -> possession unknown (out of play, off camera)
MAX_PASS_GAP = 3.0      # s between two spells for it to count as a pass
DUEL_GAP, DUEL_DIST = 0.6, 3.0      # s, m: quick change of control between nearby players = a duel, not a pass
CARRY_MIN = 3.0         # m moved with the ball
PROGRESSIVE = 10.0      # m toward the opponent goal (passes and carries)
DRIBBLE_DIST = 2.0      # m: an opponent this close while you carry the ball = you take him on
PRESS_DIST = 3.0        # m from the opposing ball carrier = pressure
SPRINT_KMH, SPRINT_MIN_S, HSR_KMH = 25.0, 1.0, 19.8
MAX_AIR_GAP = 6.0       # s: a ball that is mostly out of sight (high in the air) can take longer to arrive
AIR_DEV = 4.0           # GUESS m: a ball in the air projects off the straight kicker->receiver line on the pitch
AIR_UNSEEN = 0.6        # GUESS: ball invisible for >60% of a 30 m+ pass = in the air (the detector loses high balls)
LONG_BALL = 30.0        # m
SWITCH_DY = 25.0        # m across the pitch = switch of play
SHOT_RANGE = 35.0       # m from goal: further than this it's a clearance or a long ball, not a shot
SHOT_SPEED = 10.0       # GUESS m/s toward goal right after the kick
SHOT_WIDTH = 12.0       # GUESS m either side of the goal centre that the ball's line must cross (goal is 7.32 m)
BOX_X, BOX_HALF = 16.5, 20.16
GOAL_HALF = 3.66
COUNTER_SECS, COUNTER_X = 12.0, 70.0   # won in own half and in the final third (70 m from own goal) within 12 s


# ------------------------------------------------------------------------------------------- roster
def default_roster(tracks):
    """One row per track ID: team, role and display name. Tracks the colour split called 'Other' are goalkeepers
    if they stay near a goal (they get the team that defends it), otherwise referees/linesmen."""
    g = tracks.groupby("track_id").agg(team=("team", "first"), avg_x=("sx", "mean"), avg_y=("sy", "mean"),
                                       first=("t", "min"), last=("t", "max")).reset_index()
    attack = attack_directions(tracks)
    rows = []
    for r in g.itertuples():
        team, role = r.team, "Player"
        if team not in TEAMS:
            near_left, near_right = r.avg_x < 22, r.avg_x > L - 22          # GUESS: keepers stay near their goal
            if (near_left or near_right) and 10 < r.avg_y < W - 10:
                side = -1 if near_left else 1                                  # goal at x=0 or x=L
                team = next((t for t in TEAMS if attack.get(t) == -side), OFFICIAL)
                role = "Goalkeeper" if team != OFFICIAL else "Official"
            else:
                team, role = OFFICIAL, "Official"
        rows.append({"track_id": int(r.track_id), "team": team, "role": role,
                     "name": f"GK #{r.track_id}" if role == "Goalkeeper" else f"#{r.track_id}",
                     "seconds": round(r.last - r.first, 1)})
    return pd.DataFrame(rows)


def attack_directions(tracks, override=None):
    """+1 = the team attacks toward x=L (right of the minimap), -1 = toward x=0. Guessed from where each team's
    players stand on average (a team's own half is behind it). The user can override it in the app."""
    if override: return dict(override)
    m = tracks[tracks.team.isin(TEAMS)].groupby("team").sx.mean()
    if len(m) < 2: return {TEAMS[0]: 1, TEAMS[1]: -1}
    a = 1 if m[TEAMS[0]] < m[TEAMS[1]] else -1
    return {TEAMS[0]: a, TEAMS[1]: -a}


def apply_roster(tracks, roster):
    r = roster.set_index("track_id")
    t = tracks.copy()
    t["team"] = t.track_id.map(r.team).fillna(IGNORE)
    t["role"] = t.track_id.map(r.role).fillna("Player")
    nm = t.track_id.map(r.name).fillna("").astype(str).str.strip()
    t["player"] = np.where(nm != "", nm, "#" + t.track_id.astype(str))
    return t[t.team != IGNORE]


# ------------------------------------------------------------------------------------------- ball + control
def ball_track(ball, n_frames):
    """Ball per frame with short gaps linearly interpolated. Columns: frame, px, py (image), x, y (pitch), seen."""
    ball = ball[ball.x.between(-10, L + 10) & ball.y.between(-12, W + 10)]   # drop detections in the crowd / ads
    b = ball.drop_duplicates("frame").set_index("frame").reindex(range(n_frames))
    b["seen"] = b.px.notna()
    gap = b.px.isna().astype(int).groupby(b.px.notna().cumsum()).transform("sum")
    fill = b[["px", "py", "x", "y"]].interpolate(limit_area="inside")
    ok = b.seen | (gap <= BALL_GAP_FILL)
    b[["px", "py", "x", "y"]] = fill.where(ok)
    return b.reset_index()


def controller_per_frame(t, b, fps):
    """Who has the ball in each frame (player label, or None), with a 5-frame majority vote against flicker."""
    on = t[t.team.isin(TEAMS)]
    m = on.merge(b[["frame", "px", "py"]].dropna(), on="frame")
    h = (m.by2 - m.by1).clip(lower=10)
    d = np.hypot(m.px - (m.bx1 + m.bx2) / 2, m.py - m.by2) / h
    inside = (m.px > m.bx1) & (m.px < m.bx2) & (m.py > m.by1) & (m.py < m.by2)
    d = np.where((m.role == "Goalkeeper") & inside, 0.0, d)        # keeper holding the ball
    m = m.assign(d=d)
    best = m.loc[m.groupby("frame").d.idxmin()]
    best = best[best.d < CTRL_DIST].set_index("frame").player
    raw = pd.Series(best).reindex(range(int(b.frame.max()) + 1))
    # majority vote over a centred 5-frame window
    codes, uniq = pd.factorize(raw)                 # -1 = nobody
    out = codes.copy()
    for i in range(len(codes)):
        w = codes[max(0, i - 2):i + 3]
        vals, cnt = np.unique(w, return_counts=True)
        out[i] = vals[cnt.argmax()] if cnt.max() >= 3 else codes[i]
    return pd.Series([uniq[c] if c >= 0 else None for c in out], index=raw.index)


def build_spells(ctrl, fps):
    """Runs of control by one player. Short gaps with nobody on the ball stay inside the spell."""
    spells, cur = [], None
    for f, p in ctrl.items():
        if p is None:
            continue
        if cur and cur["player"] == p and f - cur["end"] <= SPELL_BRIDGE + 1:
            cur["end"] = f
        else:
            if cur: spells.append(cur)
            cur = {"player": p, "start": f, "end": f}
    if cur: spells.append(cur)
    s = pd.DataFrame(spells, columns=["player", "start", "end"])
    s = s[s.end - s.start + 1 >= MIN_SPELL].reset_index(drop=True)
    # two spells by the same player back to back (another player flickered in between) -> one spell
    keep = []
    for r in s.to_dict("records"):
        if keep and keep[-1]["player"] == r["player"] and r["start"] - keep[-1]["end"] <= fps:
            keep[-1]["end"] = r["end"]
        else:
            keep.append(r)
    return pd.DataFrame(keep, columns=["player", "start", "end"])


# ------------------------------------------------------------------------------------------- main
def compute(tracks, ball, fps, roster=None, attack=None, team_names=None):
    roster = default_roster(tracks) if roster is None else roster
    t = apply_roster(tracks, roster)
    t = t.sort_values(["track_id", "frame"])
    # per-row step length (tracks.csv stores speed; glitch frames have no speed and count 0 m)
    st = np.hypot(t.groupby("track_id").sx.diff(), t.groupby("track_id").sy.diff())
    t["step"] = st.where(t.speed.notna(), 0).fillna(0)
    n = int(max(tracks.frame.max(), ball.frame.max() if len(ball) else 0)) + 1
    att = attack_directions(tracks, attack)
    b = ball_track(ball, n)
    ctrl = controller_per_frame(t, b, fps)
    spells = build_spells(ctrl, fps)
    team_of = t.drop_duplicates("player").set_index("player").team
    spells["team"] = spells.player.map(team_of)

    # position of each player by frame (merged IDs: average if two IDs of one player overlap)
    pos = t.groupby(["player", "frame"])[["sx", "sy"]].mean()

    def where(p, f):
        try: return tuple(pos.loc[(p, f)])
        except KeyError:
            g = pos.loc[p]; i = g.index.get_indexer([f], method="nearest")[0]
            return tuple(g.iloc[i])

    # ---------------------------------------------------------------- possession timeline
    poss = pd.Series([None] * n, dtype=object)
    for s in spells.itertuples(): poss[s.start:s.end + 1] = s.team
    seen = b.seen.to_numpy(); last, unseen = None, 0
    for f in range(n):
        unseen = 0 if seen[f] else unseen + 1
        if poss[f] is not None: last = poss[f]
        elif unseen > NO_BALL_RESET * fps: last = None
        else: poss[f] = last
    possession = pd.DataFrame({"frame": range(n), "t": np.arange(n) / fps, "team": poss,
                               "player": ctrl.reindex(range(n)).values, "ball_seen": seen})

    # ---------------------------------------------------------------- per-frame proximity (dribbles, pressure)
    carrier = possession.dropna(subset=["player"])[["frame", "player"]].rename(columns={"player": "carrier"})
    cpos = carrier.merge(t[["frame", "player", "team", "sx", "sy"]].rename(
        columns={"player": "carrier", "team": "cteam", "sx": "cx", "sy": "cy"}), on=["frame", "carrier"])
    cpos = cpos.groupby(["frame", "carrier", "cteam"], as_index=False)[["cx", "cy"]].mean()
    near = cpos.merge(t[t.team.isin(TEAMS)][["frame", "player", "team", "sx", "sy"]], on="frame")
    near = near[near.team != near.cteam]
    near["d"] = np.hypot(near.sx - near.cx, near.sy - near.cy)
    near = near.groupby(["frame", "carrier", "player"], as_index=False).d.min()

    # ---------------------------------------------------------------- ball flight between two touches
    seen_b = b[b.seen].set_index("frame")[["x", "y"]]

    def flight(f0, f1):
        """Ball between frame f0 (kick) and f1 (next touch): share of frames it was invisible, the seen points,
        and how far it strayed from the straight line on the pitch (a lofted ball projects off that line)."""
        pts = seen_b.loc[f0 + 1:f1 - 1]
        n = max(f1 - f0 - 1, 1)
        return {"pts": pts, "unseen": 1 - len(pts) / n, "dev": 0.0, "f0": f0, "f1": f1}

    def deviation(fl, x1, y1, x2, y2):
        """How far the seen ball points sit off the straight kicker->receiver line, on the side away from the
        camera. A ball in the air is projected along the camera ray onto the grass, which pushes it toward the
        far touchline (smaller y) by metres; a ground pass stays on the line. Returns the typical push in m.
        (Passes straight toward/away from the camera can't be judged this way: their push lies along the line.)"""
        p = fl["pts"]
        if len(p) < 3: return 0.0
        d = np.array([x2 - x1, y2 - y1]); nrm = float(np.hypot(*d))
        if nrm < 1: return 0.0
        n = np.array([-d[1], d[0]]) / nrm
        if n[1] > 0: n = -n                      # normal pointing toward the far side
        u = ((p.x - x1) * d[0] + (p.y - y1) * d[1]) / nrm ** 2
        push = ((p.x - x1) * n[0] + (p.y - y1) * n[1])[(u > .1) & (u < .9)]
        return float(np.percentile(push, 70)) if len(push) >= 3 else 0.0

    def shot_check(s, x1, y1, o, fl, nxt, gap):
        """A shot: kicked within SHOT_RANGE of the goal, the ball heads for the goal fast, and no teammate
        receives it. Outcome from who touches it next or where the ball was last seen."""
        gx = L if o > 0 else 0.0
        dist = float(np.hypot(gx - x1, 34 - y1))
        if dist > SHOT_RANGE or (x1 - gx) * o > 0: return None
        if nxt is not None and nxt.team == s.team and gap <= MAX_PASS_GAP: return None
        p = fl["pts"].loc[:fl["f0"] + int(1.2 * fps)]
        heading = False; ex, ey = gx, 34.0
        if len(p) >= 2:
            dt = (p.index[-1] - fl["f0"]) / fps
            vx, vy = (p.x.iloc[-1] - x1) / dt, (p.y.iloc[-1] - y1) / dt
            if vx * o >= SHOT_SPEED * 0.7 and np.hypot(vx, vy) >= SHOT_SPEED:
                ey = y1 + vy * (gx - x1) / vx
                heading = abs(ey - 34) <= SHOT_WIDTH
        gk_next = (nxt is not None and nxt.team != s.team and gap <= MAX_PASS_GAP
                   and role_of.get(nxt.player) == "Goalkeeper")
        wide = abs(y1 - 34) > BOX_HALF
        if not heading and not (gk_next and not wide and dist <= 25):
            return None
        allp = fl["pts"]
        past = allp[(allp.x - gx) * o > 0]
        if gk_next: outcome = "Saved / claimed"
        elif nxt is not None and nxt.team != s.team and gap <= 1.0: outcome = "Blocked"
        elif len(past) and (np.abs(past.y - 34) <= GOAL_HALF + .5).any(): outcome = "On target (check video)"
        elif len(past): outcome = "Off target"
        elif heading and abs(ey - 34) <= GOAL_HALF: outcome = "On target (check video)"
        else: outcome = "Off target / unclear"
        if gk_next:
            ex, ey = where(nxt.player, nxt.start)
        return {"dist": round(dist, 1), "outcome": outcome, "xg": xg(x1, y1, o), "end_x": ex, "end_y": ey,
                "outside_box": bool(abs(gx - x1) > BOX_X or abs(y1 - 34) > BOX_HALF)}

    # ---------------------------------------------------------------- events
    role_of = t.drop_duplicates("player").set_index("player").role.to_dict()
    ev = []
    def add(f, kind, s, **kw):
        ev.append({"frame": int(f), "time_s": round(f / fps, 2), "team": s.team, "player": s.player,
                   "event": kind, **kw})
    sp = list(spells.itertuples())
    for i, s in enumerate(sp):
        x0, y0 = where(s.player, s.start); x1, y1 = where(s.player, s.end)
        add(s.start, "Touch", s, x=x0, y=y0, end_x=x1, end_y=y1, seconds=(s.end - s.start + 1) / fps)
        g = t[(t.player == s.player) & t.frame.between(s.start, s.end)].groupby("frame")[["sx", "sy"]].mean()
        dist = float(np.hypot(g.sx.diff(), g.sy.diff()).sum()) if len(g) > 1 else 0.0
        fwd = (x1 - x0) * att.get(s.team, 1)
        nxt = sp[i + 1] if i + 1 < len(sp) else None
        lost_quickly = nxt is not None and nxt.team != s.team and (nxt.start - s.end) / fps <= 1.0
        if dist >= CARRY_MIN:
            add(s.start, "Carry", s, x=x0, y=y0, end_x=x1, end_y=y1, length_m=dist, forward_m=fwd,
                progressive=fwd >= PROGRESSIVE)
        opp = near[(near.carrier == s.player) & near.frame.between(s.start, s.end)]
        if dist >= CARRY_MIN - 1 and len(opp) and opp.d.min() < DRIBBLE_DIST:
            o = opp.loc[opp.d.idxmin()]
            add(o.frame, "Dribble", s, x=x0, y=y0, end_x=x1, end_y=y1, other=o.player, success=not lost_quickly)
        o = att.get(s.team, 1)
        gap = (nxt.start - s.end) / fps if nxt is not None else None
        fl = flight(s.end, nxt.start if nxt is not None else s.end + int(2.5 * fps))
        shot = shot_check(s, x1, y1, o, fl, nxt, gap)
        if shot:
            add(s.end, "Shot", s, x=x1, y=y1, end_x=shot["end_x"], end_y=shot["end_y"], length_m=shot["dist"],
                outcome=shot["outcome"], xg=shot["xg"], outside_box=shot["outside_box"],
                success=shot["outcome"].startswith("On target"))
            if nxt is not None and nxt.team != s.team and shot["outcome"] in ("Saved / claimed", "Blocked"):
                nx, ny = where(nxt.player, nxt.start)
                add(nxt.start, "Save" if shot["outcome"] == "Saved / claimed" else "Block", nxt, x=nx, y=ny,
                    other=s.player)
            continue
        if nxt is None:
            continue
        nx, ny = where(nxt.player, nxt.start)
        length = float(np.hypot(nx - x1, ny - y1)); pfwd = (nx - x1) * o
        fl["dev"] = deviation(fl, x1, y1, nx, ny)
        aerial = bool(length >= 15 and (fl["dev"] > AIR_DEV or (fl["unseen"] > AIR_UNSEEN and length >= LONG_BALL)))
        max_gap = MAX_AIR_GAP if fl["unseen"] > AIR_UNSEEN else MAX_PASS_GAP
        kind = dict(aerial=aerial, long_ball=length >= LONG_BALL, switch=abs(ny - y1) >= SWITCH_DY,
                    cross=is_cross(x1, y1, nx, ny, o), pass_type=pass_type(aerial, length, x1, y1, nx, ny, o))
        if nxt.team == s.team and nxt.player != s.player and gap <= max_gap:
            add(s.end, "Pass", s, x=x1, y=y1, end_x=nx, end_y=ny, other=nxt.player, success=True,
                length_m=length, forward_m=pfwd, progressive=pfwd >= PROGRESSIVE, **kind)
        elif nxt.team != s.team and gap <= max_gap:
            duel = gap <= DUEL_GAP and length <= DUEL_DIST
            if duel:
                add(s.end, "Lost the ball", s, x=x1, y=y1, other=nxt.player)
                add(nxt.start, "Tackle / duel won", nxt, x=nx, y=ny, other=s.player)
            else:
                add(s.end, "Pass", s, x=x1, y=y1, end_x=nx, end_y=ny, other=nxt.player, success=False,
                    length_m=length, forward_m=pfwd, progressive=False, **kind)
                add(nxt.start, "Interception", nxt, x=nx, y=ny, other=s.player)

    # pressures: an opponent within PRESS_DIST of the ball carrier for at least 3 frames in a row
    pr = near[near.d < PRESS_DIST].sort_values(["player", "frame"])
    pr["run"] = (pr.groupby("player").frame.diff() != 1).cumsum()
    runs = pr.groupby(["player", "run"]).agg(frame=("frame", "min"), n=("frame", "count"),
                                             carrier=("carrier", "first")).reset_index()
    for r in runs[runs.n >= 3].itertuples():
        x, y = where(r.player, r.frame)
        ev.append({"frame": int(r.frame), "time_s": round(r.frame / fps, 2), "team": team_of[r.player],
                   "player": r.player, "event": "Pressure", "x": x, "y": y, "other": r.carrier})

    cols = ["frame", "time_s", "team", "player", "event", "other", "success", "pass_type", "outcome", "length_m",
            "forward_m", "progressive", "aerial", "long_ball", "cross", "switch", "key_pass", "xg", "outside_box",
            "seconds", "x", "y", "end_x", "end_y"]
    # key pass = the last completed pass to the shooter before the shot
    for i, e in enumerate(ev):
        if e["event"] != "Shot": continue
        prev = [p for p in ev if p["event"] == "Pass" and p.get("success") and p.get("other") == e["player"]
                and 0 <= e["frame"] - p["frame"] <= 10 * fps]
        if prev: max(prev, key=lambda p: p["frame"])["key_pass"] = True
    events = pd.DataFrame(ev).reindex(columns=cols).sort_values(["frame", "event"]).reset_index(drop=True)
    for c in ["length_m", "forward_m", "seconds", "x", "y", "end_x", "end_y", "xg"]:
        events[c] = events[c].astype(float).round(2)
    for c in ["aerial", "long_ball", "cross", "switch", "key_pass", "outside_box"]:
        events[c] = events[c].fillna(False).astype(bool)

    seqs = sequences(spells, events, possession, t, att, fps)

    players = player_stats(t, events, fps)
    teams = team_stats(players, possession, events)
    style = playstyle(t, possession, events, seqs, teams, att, fps)
    if team_names:
        rn = lambda s: s.replace(team_names) if hasattr(s, "replace") else s
        for df in (t, events, players, possession, spells, seqs): df["team"] = rn(df["team"])
        teams["team"] = rn(teams["team"])
        style = {team_names.get(k, k): v for k, v in style.items()}
        att = {team_names.get(k, k): v for k, v in att.items()}
    return {"tracks": t, "ball": b, "possession": possession, "spells": spells, "events": events,
            "players": players, "teams": teams, "attack": att, "sequences": seqs, "style": style}


# ------------------------------------------------------------------------------------------- pass / shot helpers
def oriented(x, o):
    """Metres from the team's own goal line (attacking direction o)."""
    return x if o > 0 else L - x


def in_box(x, y, o):
    return oriented(x, o) >= L - BOX_X and abs(y - 34) <= BOX_HALF


def is_cross(x1, y1, x2, y2, o):
    """From a wide area in the final third into the penalty box."""
    return bool(oriented(x1, o) >= L - 35 and abs(y1 - 34) > BOX_HALF - 4 and in_box(x2, y2, o))


def pass_type(aerial, length, x1, y1, x2, y2, o):
    parts = ["Aerial" if aerial else "Ground"]
    if length >= LONG_BALL: parts.append("long ball")
    if abs(y2 - y1) >= SWITCH_DY: parts.append("switch")
    if is_cross(x1, y1, x2, y2, o): parts.append("cross")
    return ", ".join(parts)


def xg(x, y, o):
    """Rough expected-goals from distance and the angle the goal mouth makes. GUESS: a 3-point logistic fit to
    typical public values (penalty spot open play ~0.30, 25 m central ~0.04, 5 m central ~0.6). No headers,
    body part, defenders or keeper position, so use it to compare chances, not as a precise number."""
    gx = L if o > 0 else 0.0
    dx, dy = abs(gx - x), y - 34
    dist = float(np.hypot(dx, dy))
    ang = abs(np.arctan2(GOAL_HALF * 2 * dx, dx ** 2 + dy ** 2 - GOAL_HALF ** 2))
    return round(float(1 / (1 + np.exp(-(0.51 + 0.52 * ang - 0.154 * dist)))), 2)


# ------------------------------------------------------------------------------------------- sequences + style
def sequences(spells, events, possession, t, att, fps):
    """Possession sequences: unbroken runs of touches by one team. How each started, how far and fast it went."""
    if not len(spells):
        return pd.DataFrame(columns=["team", "start_s", "end_s", "seconds", "passes", "start_x", "max_x",
                                     "progress_m", "speed_mps", "started_by", "shot", "counter"])
    pos = t.groupby(["player", "frame"])[["sx", "sy"]].mean()
    def x_at(p, f):
        g = pos.loc[p]; return float(g.sx.iloc[g.index.get_indexer([f], method="nearest")[0]])
    rows, cur = [], None
    seen = possession.ball_seen.to_numpy()
    for s in spells.itertuples():
        gap_break = cur is not None and (~seen[cur["end"]:s.start]).sum() > NO_BALL_RESET * fps
        if cur is None or gap_break or cur["team"] != s.team:
            won = cur is not None and cur["team"] != s.team and not gap_break
            if cur: rows.append(cur)
            cur = {"team": s.team, "start": s.start, "end": s.end, "xs": [], "times": [],
                   "started_by": "Won the ball" if won else "Restart / unclear"}
        cur["end"] = s.end
        o = att.get(s.team, 1)
        cur["xs"] += [oriented(x_at(s.player, s.start), o), oriented(x_at(s.player, s.end), o)]
        cur["times"].append(s.end)
    if cur: rows.append(cur)
    out = []
    for r in rows:
        e = events[(events.team == r["team"]) & events.frame.between(r["start"], r["end"] + int(2.5 * fps))]
        xs = r["xs"]; secs = (r["end"] - r["start"]) / fps
        reach = next((tt for x_, tt in zip(xs[1::2], r["times"]) if x_ >= COUNTER_X), None)
        counter = (r["started_by"] == "Won the ball" and xs[0] < L / 2 and reach is not None
                   and (reach - r["start"]) / fps <= COUNTER_SECS)
        out.append({"team": r["team"], "start_s": round(r["start"] / fps, 1), "end_s": round(r["end"] / fps, 1),
                    "seconds": round(secs, 1),
                    "passes": int(((e.event == "Pass") & (e.success == True)).sum()),
                    "start_x": round(xs[0], 1), "max_x": round(max(xs), 1), "progress_m": round(max(xs) - xs[0], 1),
                    "speed_mps": round((max(xs) - xs[0]) / secs, 2) if secs > 0.5 else np.nan,
                    "started_by": r["started_by"], "shot": bool((e.event == "Shot").any()), "counter": bool(counter)})
    return pd.DataFrame(out)


STYLE_AXES = ["Possession", "Patience", "Directness", "Pressing", "Width", "Counter threat",
              "Long-range shooting", "Defensive line"]


def _scale(v, lo, hi):
    return float(np.clip((v - lo) / (hi - lo) * 100, 0, 100)) if v == v else 0.0


def playstyle(t, possession, events, seqs, teams, att, fps):
    """A scout's summary of how each team plays: numbers, 0-100 style axes and plain-language tags.
    Thresholds are GUESSes for amateur/semi-pro football; a short clip only gives a hint."""
    out = {}
    other = dict(zip(TEAMS, TEAMS[::-1]))
    poss_t = possession.team.to_numpy()
    for tm in TEAMS:
        o = att.get(tm, 1)
        e = events[events.team == tm]; sq = seqs[seqs.team == tm] if len(seqs) else seqs
        passes = e[e.event == "Pass"]; shots = e[e.event == "Shot"]
        touches = e[(e.event == "Touch")]
        tt = t[(t.team == tm) & (t.role == "Player")]
        out_frames = set(np.where(poss_t == other[tm])[0]); in_frames = set(np.where(poss_t == tm)[0])
        # defensive line: mean of the 4 deepest visible outfield players when the opponent has the ball
        d = tt[tt.frame.isin(out_frames)].assign(ox=lambda g: oriented(g.sx, o))
        line = d.groupby("frame").ox.apply(lambda s: s.nsmallest(4).mean() if len(s) >= 4 else np.nan).mean()
        w = tt[tt.frame.isin(in_frames)].groupby("frame").sy.apply(
            lambda s: s.quantile(.9) - s.quantile(.1) if len(s) >= 5 else np.nan).mean()
        # where the attacks go: touches in the attacking two-thirds, by channel from the team's own viewpoint
        att_t = touches[oriented(touches.x, o) >= L / 3]
        left = (att_t.y < W / 3) if o > 0 else (att_t.y > 2 * W / 3)
        right = (att_t.y > 2 * W / 3) if o > 0 else (att_t.y < W / 3)
        n_att = max(len(att_t), 1)
        mins_out = len(out_frames) / fps / 60
        wins = e[e.event.isin(["Tackle / duel won", "Interception"])]
        m = {
            "possession_pct": float(teams.set_index("team").possession_pct.get(tm, np.nan)),
            "sequences": len(sq),
            "passes_per_sequence": round(float(sq.passes.mean()), 1) if len(sq) else np.nan,
            "longest_sequence_passes": int(sq.passes.max()) if len(sq) else 0,
            "avg_sequence_s": round(float(sq.seconds.mean()), 1) if len(sq) else np.nan,
            "forward_speed_mps": round(float(sq.speed_mps.mean()), 2) if len(sq) and sq.speed_mps.notna().any() else np.nan,
            "long_ball_pct": round(100 * passes.long_ball.mean()) if len(passes) else np.nan,
            "aerial_pass_pct": round(100 * passes.aerial.mean()) if len(passes) else np.nan,
            "crosses": int(passes.cross.sum()), "switches": int(passes.switch.sum()),
            "counter_attacks": int(sq.counter.sum()) if len(sq) else 0,
            "shots": len(shots), "shots_outside_box": int(shots.outside_box.sum()),
            "xg": round(float(shots.xg.sum()), 2),
            "pressures_per_min": round(int((e.event == "Pressure").sum()) / mins_out, 1) if mins_out > 0.05 else np.nan,
            "ball_wins_opp_half": int((oriented(wins.x, o) > L / 2).sum()),
            "def_line_m": round(float(line), 1) if line == line else np.nan,
            "width_m": round(float(w), 1) if w == w else np.nan,
            "attacks_left_pct": round(100 * left.sum() / n_att), "attacks_right_pct": round(100 * right.sum() / n_att),
            "attacks_centre_pct": round(100 * (n_att - left.sum() - right.sum()) / n_att) if len(att_t) else 0,
            "seconds_of_data": round(len(possession) / fps),
        }
        outside_share = m["shots_outside_box"] / m["shots"] if m["shots"] else np.nan
        axes = {"Possession": _scale(m["possession_pct"], 30, 70),
                "Patience": _scale(m["passes_per_sequence"], 0, 6),
                "Directness": (_scale(m["long_ball_pct"], 0, 40) + _scale(m["forward_speed_mps"], 0, 4)) / 2,
                "Pressing": _scale(m["pressures_per_min"], 0, 15),
                "Width": _scale(m["width_m"], 25, 50),
                "Counter threat": _scale(m["counter_attacks"] / max(len(sq), 1), 0, 0.3),
                "Long-range shooting": _scale(outside_share, 0, 1),
                "Defensive line": _scale(m["def_line_m"], 20, 45)}
        tags = []
        def tag(cond, name, why):
            if cond: tags.append((name, why))
        tag(m["possession_pct"] >= 55 and (m["passes_per_sequence"] or 0) >= 3, "Patient possession",
            f"{m['possession_pct']:.0f}% of the ball, {m['passes_per_sequence']} passes per move")
        tag((m["long_ball_pct"] or 0) >= 30 or (m["forward_speed_mps"] or 0) >= 3, "Direct play",
            f"{m['long_ball_pct']}% of passes are long balls; possessions move toward goal at "
            f"{m['forward_speed_mps']} m/s")
        tag(m["counter_attacks"] >= 1, "Counter-attacking",
            f"{m['counter_attacks']} time(s) won the ball in its own half and reached the final third within "
            f"{COUNTER_SECS:.0f} s")
        tag(m["shots"] >= 2 and outside_share >= 0.5, "Shoots from distance",
            f"{m['shots_outside_box']} of {m['shots']} shots from outside the box")
        tag(m["shots"] >= 2 and outside_share < 0.5, "Works the ball into the box",
            f"{m['shots'] - m['shots_outside_box']} of {m['shots']} shots from inside the box")
        tag(m["crosses"] >= 2 or (m["attacks_left_pct"] + m["attacks_right_pct"] >= 60 and len(att_t) >= 6),
            "Wing play", (f"{m['crosses']} crosses; " if m["crosses"] else "")
            + f"{m['attacks_left_pct'] + m['attacks_right_pct']}% of attacking touches on the flanks")
        tag(m["attacks_centre_pct"] >= 55 and len(att_t) >= 6, "Plays through the middle",
            f"{m['attacks_centre_pct']}% of attacking touches in the central channel")
        tag((m["aerial_pass_pct"] or 0) >= 35, "Plays in the air", f"{m['aerial_pass_pct']}% of passes in the air")
        tag((m["pressures_per_min"] or 0) >= 10 or m["ball_wins_opp_half"] >= 2, "High press",
            f"{m['pressures_per_min']} pressures per minute without the ball, {m['ball_wins_opp_half']} balls won "
            "in the opponent's half")
        tag((m["def_line_m"] or 99) < 25 and m["possession_pct"] < 50, "Low block",
            f"back line on average {m['def_line_m']} m from its own goal when defending")
        tag((m["def_line_m"] or 0) >= 40, "High defensive line",
            f"back line on average {m['def_line_m']} m from its own goal when defending")
        side = max([("left", m["attacks_left_pct"]), ("right", m["attacks_right_pct"])], key=lambda z: z[1])
        tag(side[1] >= 45 and len(att_t) >= 6, f"Favours the {side[0]} side",
            f"{side[1]}% of attacking touches down the {side[0]}")
        conf = "low" if m["seconds_of_data"] < 300 else "medium" if m["seconds_of_data"] < 1800 else "good"
        out[tm] = {"metrics": m, "axes": axes, "tags": tags, "confidence": conf}
    return out


# ------------------------------------------------------------------------------------------- stats
def _sprints(g, fps):
    """Count runs above SPRINT_KMH lasting at least SPRINT_MIN_S, per track (merged players: summed)."""
    n = 0
    for _, tg in g.groupby("track_id"):
        fast = (tg.speed * 3.6 >= SPRINT_KMH).to_numpy()
        run = 0
        for f in np.append(fast, False):
            if f: run += 1
            else:
                if run >= SPRINT_MIN_S * fps: n += 1
                run = 0
    return n


def player_stats(t, events, fps):
    rows = []
    E = events.groupby("player")
    for p, g in t.groupby("player"):
        e = E.get_group(p) if p in E.groups else events.iloc[:0]
        frames = g.frame.nunique()
        secs = frames / fps
        dist = g.step.sum()
        sp = g.groupby("track_id").speed.apply(lambda s: s.rolling(int(fps // 2), min_periods=3).mean().max())
        passes = e[e.event == "Pass"]; ok = passes[passes.success == True]
        drib = e[e.event == "Dribble"]; carries = e[e.event == "Carry"]
        touch = e[e.event == "Touch"]
        rows.append({
            "player": p, "team": g.team.iloc[0], "role": g.role.iloc[0],
            "ids": ", ".join(str(i) for i in sorted(g.track_id.unique())),
            "seconds_seen": round(secs, 1),
            "distance_m": round(dist, 1), "m_per_min": round(dist / secs * 60, 1) if secs else 0,
            "top_speed_kmh": round(float(sp.max() * 3.6), 1) if sp.notna().any() else 0,
            "high_speed_m": round(float(g.step[g.speed * 3.6 >= HSR_KMH].sum()), 1),
            "sprints": _sprints(g, fps),
            "touches": len(touch), "possession_s": round(float(touch.seconds.sum()), 1),
            "passes": len(passes), "passes_completed": len(ok),
            "pass_accuracy_pct": round(100 * len(ok) / len(passes)) if len(passes) else np.nan,
            "progressive_passes": int(ok.progressive.fillna(False).astype(bool).sum()),
            "avg_pass_m": round(float(passes.length_m.mean()), 1) if len(passes) else np.nan,
            "carries": len(carries), "carry_m": round(float(carries.length_m.sum()), 1),
            "progressive_carries": int(carries.progressive.fillna(False).astype(bool).sum()),
            "dribbles": len(drib), "dribbles_won": int((drib.success == True).sum()),
            "ball_wins": int(e.event.isin(["Tackle / duel won", "Interception"]).sum()),
            "interceptions": int((e.event == "Interception").sum()),
            "tackles_won": int((e.event == "Tackle / duel won").sum()),
            "shots": len(e[e.event == "Shot"]), "shots_outside_box": int(e[e.event == "Shot"].outside_box.sum()),
            "xg": round(float(e[e.event == "Shot"].xg.sum()), 2),
            "key_passes": int(passes.key_pass.sum()), "aerial_passes": int(passes.aerial.sum()),
            "long_balls": int(passes.long_ball.sum()), "crosses": int(passes.cross.sum()),
            "saves": int((e.event == "Save").sum()), "blocks": int((e.event == "Block").sum()),
            "ball_losses": int(((e.event == "Lost the ball") | ((e.event == "Pass") & (e.success == False))).sum()),
            "pressures": int((e.event == "Pressure").sum()),
            "avg_x": round(g.sx.mean(), 1), "avg_y": round(g.sy.mean(), 1),
        })
    df = pd.DataFrame(rows)
    order = {k: i for i, k in enumerate(ROSTER_TEAMS)}
    return df.sort_values(["team", "touches", "distance_m"], key=lambda s: s.map(order) if s.name == "team" else s,
                          ascending=[True, False, False]).reset_index(drop=True)


def team_stats(players, possession, events):
    known = possession.team.isin(TEAMS)
    rows = []
    for tm in TEAMS:
        p = players[players.team == tm]; e = events[events.team == tm]
        passes = e[e.event == "Pass"]
        rows.append({"team": tm,
                     "possession_pct": round(100 * (possession.team == tm).sum() / max(known.sum(), 1)),
                     "passes": len(passes), "passes_completed": int((passes.success == True).sum()),
                     "pass_accuracy_pct": round(100 * (passes.success == True).mean()) if len(passes) else np.nan,
                     "progressive_passes": int(p.progressive_passes.sum()),
                     "aerial_passes": int(p.aerial_passes.sum()), "long_balls": int(p.long_balls.sum()),
                     "crosses": int(p.crosses.sum()), "shots": int(p.shots.sum()),
                     "shots_outside_box": int(p.shots_outside_box.sum()), "xg": round(float(p.xg.sum()), 2),
                     "carries": int(p.carries.sum()), "dribbles": int(p.dribbles.sum()),
                     "dribbles_won": int(p.dribbles_won.sum()),
                     "ball_wins": int(p.ball_wins.sum()), "ball_losses": int(p.ball_losses.sum()),
                     "pressures": int(p.pressures.sum()),
                     "distance_m": round(float(p.distance_m.sum())), "sprints": int(p.sprints.sum()),
                     "players_seen": len(p)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- scouting notes
NICE = {"distance_m": "distance covered", "top_speed_kmh": "top speed", "sprints": "sprints",
        "touches": "touches", "possession_s": "time on the ball", "passes_completed": "completed passes",
        "progressive_passes": "progressive passes", "carry_m": "metres carried with the ball",
        "dribbles_won": "successful dribbles", "ball_wins": "balls won", "pressures": "pressures on the ball",
        "high_speed_m": "high-speed running", "shots": "shots", "xg": "expected goals (xG)",
        "key_passes": "key passes", "crosses": "crosses"}


def percentiles(players, p, cols=NICE):
    """Percentile of player p among outfield players + keepers in the clip, for each stat (0-100)."""
    pool = players[~players.team.isin([OFFICIAL, IGNORE])]
    me = players[players.player == p].iloc[0]
    return {c: round(100 * (pool[c] < me[c]).mean() + 50 * (pool[c] == me[c]).mean() - 50 / len(pool))
            for c in cols if c in pool}


def scouting_notes(players, p):
    """Short, plain-language notes a scout would jot down, from where the player ranks in this clip."""
    me = players[players.player == p].iloc[0]
    pool = players[~players.team.isin([OFFICIAL, IGNORE])]
    pc = percentiles(players, p)
    notes = []
    team_pool = pool[pool.team == me.team]
    leads = []
    for c, label in NICE.items():
        top2 = team_pool[c].nlargest(2).tolist()
        if c in pc and me[c] > 0 and len(team_pool) > 3 and me[c] == top2[0] and (len(top2) < 2 or top2[1] < me[c]):
            leads.append(label)
    if leads:
        more = f" (and {len(leads) - 3} more)" if len(leads) > 3 else ""
        notes.append(f"Leads {me.team} in {', '.join(leads[:3])}{more}.")
    if me.touches >= 3 and me.pass_accuracy_pct == me.pass_accuracy_pct:
        notes.append(f"Completed {me.passes_completed} of {me.passes} passes ({me.pass_accuracy_pct:.0f}%), "
                     f"{me.progressive_passes} of them progressive.")
    if me.shots:
        notes.append(f"{me.shots} shot(s) worth {me.xg:.2f} xG, {me.shots_outside_box} from outside the box.")
    if me.key_passes:
        notes.append(f"Set up {me.key_passes} shot(s) with a key pass.")
    if me.aerial_passes or me.long_balls:
        notes.append(f"{me.aerial_passes} pass(es) in the air, {me.long_balls} long ball(s) (30 m+).")
    if me.dribbles:
        notes.append(f"Took on an opponent {me.dribbles} time(s), kept the ball {me.dribbles_won}.")
    if me.ball_wins:
        notes.append(f"Won the ball back {me.ball_wins} time(s).")
    if me.pressures >= 2:
        notes.append(f"Pressed the ball carrier {me.pressures} times: works without the ball.")
    if me.top_speed_kmh >= 28:
        notes.append(f"Real pace: reached {me.top_speed_kmh:.1f} km/h.")
    side = "the far side" if me.avg_y < W / 3 else "the near side" if me.avg_y > 2 * W / 3 else "the middle"
    notes.append(f"Mostly played down {side} of the pitch (as seen from the camera).")
    if me.seconds_seen < 10:
        notes.append(f"Only seen for {me.seconds_seen:.0f} s, so treat these numbers with care.")
    return notes
