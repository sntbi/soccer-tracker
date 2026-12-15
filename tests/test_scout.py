"""Synthetic attack to check the event logic end to end (no video needed):
Team A wins the ball in its own half, carries, passes wide, crosses, shoots, and Team B's keeper saves.

    python -m pytest tests/ -q
"""
import sys
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scout  # noqa: E402

FPS = 25.0
PX = 15.0          # fake camera: 15 px per metre, player boxes 60 px tall


def lerp(a, b, n):
    return [tuple(np.array(a) + (np.array(b) - np.array(a)) * i / max(n - 1, 1)) for i in range(n)]


def build():
    N = 201
    path = {k: [None] * N for k in ["A1", "A2", "A3", "A4", "B1", "B2", "B3", "GK"]}
    ball = [None] * N
    def fill(k, f0, pts):
        for i, p in enumerate(pts): path[k][f0 + i] = p
    # Team B's B1 has the ball at x=40 (Team A's half); A1 steps in and takes it
    fill("B1", 0, [(40, 30)] * N)
    fill("A1", 0, lerp((44, 30), (38.5, 30), 41))
    for f in range(0, 41): ball[f] = (40, 30.3)
    # A1 carries 38 -> 60, passes wide to A2, A2 carries down the wing, crosses to A1 in the box, A1 shoots
    fill("A1", 41, lerp((38.5, 30), (60, 30), 60))           # 41..100
    for f in range(41, 101): ball[f] = (path["A1"][f][0], 30.3)
    fill("A1", 101, lerp((60, 30), (95, 34), 60))            # 101..160 runs into the box
    fill("A1", 161, [(95, 34)] * 40)
    fill("A2", 0, lerp((70, 8), (75, 8), 116))
    fill("A2", 116, lerp((75, 8), (85, 8), 25))              # 116..140
    fill("A2", 141, [(85, 8)] * 60)
    for i, p in enumerate(lerp((60, 30.3), (75, 8.3), 15)): ball[101 + i] = p          # ground pass
    for f in range(116, 141): ball[f] = (path["A2"][f][0], 8.3)
    for i, p in enumerate(lerp((85, 8.3), (95, 34.3), 20)): ball[141 + i] = p          # cross
    for f in range(161, 166): ball[f] = (95, 34.3)
    for i, p in enumerate(lerp((95.6, 34.3), (103, 34.6), 10)): ball[166 + i] = p      # shot, ~19 m/s
    fill("GK", 0, [(103, 34)] * N)
    for f in range(176, N): ball[f] = (103, 34.3)                                      # keeper holds it
    for k, p in {"A3": (20, 20), "A4": (20, 50), "B2": (90, 45), "B3": (85, 55)}.items(): fill(k, 0, [p] * N)

    team = {"A1": "Team A", "A2": "Team A", "A3": "Team A", "A4": "Team A",
            "B1": "Team B", "B2": "Team B", "B3": "Team B", "GK": "Other (ref/GK?)"}
    rows = []
    for tid, k in enumerate(path):
        prev = None
        for f, p in enumerate(path[k]):
            x, y = p
            spd = np.nan if prev is None else np.hypot(x - prev[0], y - prev[1]) * FPS
            prev = p
            rows.append((f, tid, x, y, x * PX - 12, y * PX - 60, x * PX + 12, y * PX, f / FPS, team[k], x, y, spd))
    tracks = pd.DataFrame(rows, columns="frame track_id x y bx1 by1 bx2 by2 t team sx sy speed".split())
    b = pd.DataFrame([(f, x, y, x * PX, y * PX) for f, (x, y) in enumerate(ball)], columns="frame x y px py".split())
    names = {i: k for i, k in enumerate(path)}
    return tracks, b, names


def run():
    tracks, ball, names = build()
    roster = scout.default_roster(tracks)
    roster["name"] = roster.track_id.map(names)
    return scout.compute(tracks, ball, FPS, roster)


def test_attack_directions_and_keeper():
    r = run()
    assert r["attack"] == {"Team A": 1, "Team B": -1}
    roles = r["players"].set_index("player").role
    assert roles["GK"] == "Goalkeeper" and r["players"].set_index("player").team["GK"] == "Team B"


def test_events_of_the_attack():
    r = run(); e = r["events"]
    won = e[e.event == "Tackle / duel won"]
    assert list(won.player) == ["A1"]
    passes = e[e.event == "Pass"].set_index("player")
    assert passes.loc["A2", "cross"] and passes.loc["A2", "key_pass"] and passes.loc["A2", "success"]
    assert passes.loc["A1", "pass_type"].startswith("Ground")
    shot = e[e.event == "Shot"].iloc[0]
    assert shot.player == "A1" and shot.outcome == "Saved / claimed" and not shot.outside_box
    assert 0.2 < shot.xg < 0.7
    assert (e.event == "Save").sum() == 1 and e[e.event == "Save"].player.iloc[0] == "GK"
    carry = e[(e.event == "Carry") & (e.player == "A1")].iloc[0]
    assert carry.progressive


def test_sequence_is_a_counter_attack():
    r = run(); s = r["sequences"]
    a = s[s.team == "Team A"].iloc[0]
    assert a.started_by == "Won the ball" and a.counter and a.shot and a.passes == 2


def test_playstyle_and_player_stats():
    r = run()
    st = r["style"]["Team A"]
    assert st["metrics"]["counter_attacks"] == 1 and st["metrics"]["shots"] == 1 and st["metrics"]["crosses"] == 1
    assert any(name == "Counter-attacking" for name, _ in st["tags"])
    p = r["players"].set_index("player")
    assert p.loc["A1", "shots"] == 1 and p.loc["A2", "key_passes"] == 1 and p.loc["GK", "saves"] == 1


def test_lofted_pass_is_aerial():
    """A ball in the air shows up on the pitch map pushed toward the far touchline (it is projected along the
    camera ray), so the same pass with that bulge counts as aerial."""
    tracks, ball, names = build()
    mid = ball.frame.between(102, 114)
    u = (ball.loc[mid, "frame"] - 101) / 14
    ball.loc[mid, "y"] -= 40 * u * (1 - u)          # up to 10 m bulge away from the camera
    roster = scout.default_roster(tracks).assign(name=lambda d: d.track_id.map(names))
    r = scout.compute(tracks, ball, FPS, roster)
    p = r["events"][(r["events"].event == "Pass") & (r["events"].player == "A1")].iloc[0]
    assert p.aerial and p.pass_type.startswith("Aerial")
