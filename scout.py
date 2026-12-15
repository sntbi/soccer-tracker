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

    # ---------------------------------------------------------------- events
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
        if nxt is None:
            continue
        gap = (nxt.start - s.end) / fps
        nx, ny = where(nxt.player, nxt.start)
        length = float(np.hypot(nx - x1, ny - y1)); pfwd = (nx - x1) * att.get(s.team, 1)
        if nxt.team == s.team and nxt.player != s.player and gap <= MAX_PASS_GAP:
            add(s.end, "Pass", s, x=x1, y=y1, end_x=nx, end_y=ny, other=nxt.player, success=True,
                length_m=length, forward_m=pfwd, progressive=pfwd >= PROGRESSIVE)
        elif nxt.team != s.team and gap <= MAX_PASS_GAP:
            duel = gap <= DUEL_GAP and length <= DUEL_DIST
            if duel:
                add(s.end, "Lost the ball", s, x=x1, y=y1, other=nxt.player)
                add(nxt.start, "Tackle / duel won", nxt, x=nx, y=ny, other=s.player)
            else:
                add(s.end, "Pass", s, x=x1, y=y1, end_x=nx, end_y=ny, other=nxt.player, success=False,
                    length_m=length, forward_m=pfwd, progressive=False)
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

    cols = ["frame", "time_s", "team", "player", "event", "other", "success", "length_m", "forward_m",
            "progressive", "seconds", "x", "y", "end_x", "end_y"]
    events = pd.DataFrame(ev).reindex(columns=cols).sort_values(["frame", "event"]).reset_index(drop=True)
    for c in ["length_m", "forward_m", "seconds", "x", "y", "end_x", "end_y"]:
        events[c] = events[c].astype(float).round(2)

    players = player_stats(t, events, fps)
    teams = team_stats(players, possession, events)
    if team_names:
        rn = lambda s: s.replace(team_names) if hasattr(s, "replace") else s
        for df in (t, events, players, possession, spells): df["team"] = rn(df["team"])
        teams["team"] = rn(teams["team"])
        att = {team_names.get(k, k): v for k, v in att.items()}
    return {"tracks": t, "ball": b, "possession": possession, "spells": spells, "events": events,
            "players": players, "teams": teams, "attack": att}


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
        "high_speed_m": "high-speed running"}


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
    for c, label in NICE.items():
        top2 = team_pool[c].nlargest(2).tolist()
        if c in pc and me[c] > 0 and len(team_pool) > 3 and me[c] == top2[0] and (len(top2) < 2 or top2[1] < me[c]):
            notes.append(f"Most {label} in {me.team}.")
    if me.touches >= 3 and me.pass_accuracy_pct == me.pass_accuracy_pct:
        notes.append(f"Completed {me.passes_completed} of {me.passes} passes ({me.pass_accuracy_pct:.0f}%), "
                     f"{me.progressive_passes} of them progressive.")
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
