"""Charts for the report: heatmaps, action maps, possession timeline, pass networks and the shareable scout card."""
import numpy as np, pandas as pd, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from pitch import L, W, pitch_lines

TEAM_COLORS = {"Team A": "#3b82f6", "Team B": "#f97316"}          # blue / orange, also used in the video
OTHER_COLOR = "#a3a3a3"
GRASS = "#2f6b3a"


def team_color(team, team_names=None):
    rev = {v: k for k, v in (team_names or {}).items()}
    return TEAM_COLORS.get(rev.get(team, team), OTHER_COLOR)


def pitch_ax(ax, title=None):
    ax.add_patch(plt.Rectangle((-3, -3), L + 6, W + 6, color=GRASS, zorder=0))
    for s in pitch_lines(): ax.plot(s[:, 0], s[:, 1], color="white", lw=1, alpha=.9, zorder=1)
    ax.set_xlim(-3, L + 3); ax.set_ylim(W + 3, -3); ax.set_aspect("equal"); ax.axis("off")
    if title: ax.set_title(title, fontsize=10)


def attack_arrow(ax, direction, color="white", label="Attacking"):
    x0, x1 = (L / 2 - 12, L / 2 + 12) if direction > 0 else (L / 2 + 12, L / 2 - 12)
    ax.annotate("", (x1, W + 1.8), (x0, W + 1.8), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5))
    ax.text(L / 2, W + 1.4, label, color=color, ha="center", va="bottom", fontsize=7)


def heatmap(ax, g, title=None):
    """g: track rows with sx, sy (and optionally track_id + speed to draw the run path)."""
    pitch_ax(ax, title)
    if not len(g): return
    hgt, _, _ = np.histogram2d(g.sx, g.sy, bins=[42, 27], range=[[0, L], [0, W]])
    hgt = cv2.GaussianBlur(hgt.astype(np.float32), (0, 0), 1.5)
    ax.imshow(np.ma.masked_less(hgt.T, hgt.max() * 0.05), extent=[0, L, W, 0], cmap="hot", alpha=0.75,
              interpolation="bilinear", zorder=2)
    if "track_id" in g:
        for _, tg in g.groupby("track_id"):           # path, broken where the tracker jumped
            x, y = tg.sx.to_numpy().copy(), tg.sy.to_numpy().copy()
            if "speed" in tg:
                jump = tg.speed.isna().to_numpy(); x[jump] = np.nan; y[jump] = np.nan
            ax.plot(x, y, color="cyan", lw=0.6, alpha=0.6, zorder=4)


def action_map(ax, ev, title=None, direction=None):
    """What a player did with and without the ball: passes, carries, dribbles, ball wins, pressures."""
    pitch_ax(ax, title)
    if direction: attack_arrow(ax, direction)
    def arrow(r, color, ls="-"):
        ax.add_patch(FancyArrowPatch((r.x, r.y), (r.end_x, r.end_y), arrowstyle="-|>", mutation_scale=9,
                                     color=color, lw=1.4, ls=ls, zorder=5))
    for r in ev[ev.event == "Pass"].itertuples():
        arrow(r, "#22c55e" if r.success == True else "#ef4444", ":" if getattr(r, "aerial", False) == True else "-")
    for r in ev[ev.event == "Carry"].itertuples():
        arrow(r, "#facc15", "--")
    t = ev[ev.event == "Touch"]
    ax.scatter(t.x, t.y, s=22, c="white", edgecolors="black", lw=.5, zorder=6)
    d = ev[ev.event == "Dribble"]
    ax.scatter(d.x, d.y, s=90, marker="*", c=np.where(d.success == True, "#a855f7", "#6b7280"), edgecolors="white",
               lw=.5, zorder=7)
    w = ev[ev.event.isin(["Tackle / duel won", "Interception"])]
    ax.scatter(w.x, w.y, s=55, marker="^", c="#06b6d4", edgecolors="white", lw=.5, zorder=7)
    p = ev[ev.event == "Pressure"]
    ax.scatter(p.x, p.y, s=30, marker="x", c="#f472b6", lw=1.5, zorder=6)
    sh = ev[ev.event == "Shot"]
    for r in sh.itertuples():
        ax.plot([r.x, r.end_x], [r.y, r.end_y], color="white", lw=1, ls=":", zorder=6)
    ax.scatter(sh.x, sh.y, s=80 + 900 * sh.xg.fillna(0) if "xg" in sh else 80, c="#f8fafc", marker="o",
               edgecolors="#ef4444", lw=2, zorder=8)
    lo = ev[ev.event == "Lost the ball"]
    ax.scatter(lo.x, lo.y, s=40, marker="X", c="#ef4444", edgecolors="white", lw=.5, zorder=7)


ACTION_LEGEND = ("⚪ touch · 🟢 pass completed · 🔴 pass lost (dotted = in the air) · 🟡 carry (dashed) · "
                 "🟣★ dribble · 🔷▲ ball won · ✖ pink: pressure · ✖ red: lost the ball · ⭕ red ring: shot (size = xG)")


def possession_timeline(possession, fps, team_names=None):
    """Strip showing which team had the ball second by second, plus the running possession %."""
    p = possession.copy(); p["sec"] = (p.frame // fps).astype(int)
    names = [t for t in p.team.dropna().unique()]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 2.6), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    for r in p.itertuples():
        if r.team is not None and r.team == r.team:
            a1.axvspan(r.t, r.t + 1 / fps, color=team_color(r.team, team_names), lw=0)
    a1.set_yticks([]); a1.set_title("Who had the ball (grey = ball not in play / not seen)", fontsize=9, loc="left")
    a1.set_facecolor("#e5e5e5")
    known = p.team.notna().cumsum().replace(0, np.nan)
    for tm in sorted(names):
        share = 100 * (p.team == tm).cumsum() / known
        a2.plot(p.t, share, color=team_color(tm, team_names), lw=2, label=tm)
    a2.set_ylim(0, 100); a2.axhline(50, color="#999", lw=.6, ls=":"); a2.set_ylabel("Possession %")
    a2.set_xlabel("Seconds into the clip"); a2.legend(loc="upper right", fontsize=8, frameon=False)
    for a in (a1, a2):
        for s in ("top", "right"): a.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def pass_network(ax, tracks, events, team, color, direction=None):
    """Average position of each player (size = touches) and lines between players who passed to each other."""
    pitch_ax(ax, f"{team}: pass network")
    if direction: attack_arrow(ax, direction)
    tt = tracks[(tracks.team == team)]
    pos = tt.groupby("player")[["sx", "sy"]].mean()
    touches = events[(events.event == "Touch") & (events.team == team)].player.value_counts()
    passes = events[(events.event == "Pass") & (events.team == team) & (events.success == True)]
    pairs = passes.apply(lambda r: tuple(sorted([r.player, r.other])), axis=1).value_counts() if len(passes) else []
    for (a, b), n in (pairs.items() if len(passes) else []):
        if a in pos.index and b in pos.index:
            ax.plot(*zip(pos.loc[a], pos.loc[b]), color="white", lw=1 + 1.5 * n, alpha=.8, zorder=3)
    for p, (x, y) in pos.iterrows():
        ax.scatter(x, y, s=60 + 60 * touches.get(p, 0), color=color, edgecolors="white", lw=1, zorder=4)
        ax.annotate(p, (x, y), (0, 7), textcoords="offset points", ha="center", color="white", fontsize=7,
                    zorder=5)


CARD_STATS = [("Physical", [("distance_m", "Distance (m)"), ("m_per_min", "Metres / min"),
                            ("top_speed_kmh", "Top speed (km/h)"), ("high_speed_m", "High-speed run (m)"),
                            ("sprints", "Sprints")]),
              ("On the ball", [("touches", "Touches"), ("possession_s", "Time on ball (s)"),
                               ("carry_m", "Carried (m)"), ("dribbles_won", "Dribbles won")]),
              ("Passing", [("passes_completed", "Passes completed"), ("pass_accuracy_pct", "Pass accuracy %"),
                           ("progressive_passes", "Progressive passes"), ("aerial_passes", "Passes in the air")]),
              ("Attacking", [("shots", "Shots"), ("xg", "xG"), ("key_passes", "Key passes"), ("crosses", "Crosses")]),
              ("Defending", [("ball_wins", "Balls won"), ("pressures", "Pressures"),
                             ("ball_losses", "Balls lost")])]


def scout_card(players, p, tracks, events, attack, notes, photo=None, team_names=None):
    """One shareable image per player: photo, key numbers with percentile bars, heatmap and action map."""
    me = players[players.player == p].iloc[0]
    pool = players[~players.team.isin(["Referee / official", "Ignore"])]
    col = team_color(me.team, team_names)
    fig = plt.figure(figsize=(12, 7.2), facecolor="#0f172a")
    gs = fig.add_gridspec(3, 3, width_ratios=[1.05, 1.5, 1.5], height_ratios=[0.5, 1.6, 1.0], hspace=.35, wspace=.12)
    # header
    hx = fig.add_subplot(gs[0, :]); hx.axis("off")
    hx.text(0, .75, p, color="white", fontsize=22, weight="bold", transform=hx.transAxes)
    hx.text(0, .2, f"{me.team}  ·  {me.role}  ·  seen for {me.seconds_seen:.0f} s  ·  tracker IDs {me.ids}",
            color=col, fontsize=11, transform=hx.transAxes)
    hx.text(1, .75, "SCOUT CARD", color="#64748b", fontsize=12, ha="right", weight="bold", transform=hx.transAxes)
    # photo
    px = fig.add_subplot(gs[1, 0]); px.axis("off")
    if photo is not None:
        px.imshow(photo); px.set_title("From the video", color="#94a3b8", fontsize=8)
    # stats with percentile bars
    sx = fig.add_subplot(gs[1:, 0]) if photo is None else fig.add_subplot(gs[2, 0])
    sx.axis("off"); sx.set_xlim(0, 1); rows = []
    for grp, items in CARD_STATS:
        rows.append((grp, None, None))
        rows += [(lab, me[c], c) for c, lab in items]
    if photo is not None:      # short version under the photo
        keep = {"distance_m", "top_speed_kmh", "touches", "passes_completed", "dribbles_won", "shots", "xg",
                "ball_wins"}
        rows = [r for r in rows if r[2] in keep]
    sx.set_ylim(len(rows), 0)
    for i, (lab, val, c) in enumerate(rows):
        if c is None:
            sx.text(0, i + .7, lab.upper(), color="#94a3b8", fontsize=8, weight="bold"); continue
        v = "–" if val != val else (f"{val:.0f}" if float(val).is_integer() or abs(val) >= 100 else f"{val:.1f}")
        sx.text(0, i + .7, lab, color="white", fontsize=9)
        sx.text(.62, i + .7, v, color="white", fontsize=9, ha="right", weight="bold")
        if val == val and c in pool and len(pool) > 1:
            pct = (pool[c] < val).mean() + .5 * (pool[c] == val).mean()
            if c == "ball_losses": pct = 1 - pct
            sx.add_patch(plt.Rectangle((.66, i + .25), .32, .5, color="#334155"))
            sx.add_patch(plt.Rectangle((.66, i + .25), .32 * pct, .5,
                                       color="#22c55e" if pct >= .66 else "#facc15" if pct >= .33 else "#ef4444"))
    # maps
    a1 = fig.add_subplot(gs[1, 1]); a2 = fig.add_subplot(gs[1, 2])
    heatmap(a1, tracks[tracks.player == p]); a1.set_title("Heatmap", color="white", fontsize=10)
    action_map(a2, events[events.player == p], direction=attack.get(me.team))
    a2.set_title("Actions", color="white", fontsize=10)
    # notes
    nx = fig.add_subplot(gs[2, 1:]); nx.axis("off")
    nx.text(0, 1, "SCOUT NOTES", color="#94a3b8", fontsize=8, weight="bold", va="top", transform=nx.transAxes)
    nx.text(0, .85, "\n".join("• " + n for n in notes[:7]), color="white", fontsize=9.5, va="top",
            transform=nx.transAxes, linespacing=1.6)
    nx.text(1, 0, "Bars: rank among all players in this clip (green = top third)", color="#64748b", fontsize=7,
            ha="right", transform=nx.transAxes)
    return fig


def style_radar(ax, axes, color, title=None):
    """Team playstyle on 0-100 axes (see scout.STYLE_AXES)."""
    names = list(axes); vals = [axes[k] for k in names]
    ang = np.linspace(0, 2 * np.pi, len(names), endpoint=False).tolist()
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    ax.plot(ang + ang[:1], vals + vals[:1], color=color, lw=2)
    ax.fill(ang + ang[:1], vals + vals[:1], color=color, alpha=.25)
    ax.set_xticks(ang); ax.set_xticklabels(names, fontsize=8)
    ax.set_yticks([25, 50, 75]); ax.set_yticklabels([]); ax.set_ylim(0, 100)
    if title: ax.set_title(title, fontsize=10, pad=14)


SHOT_COLORS = {"On target (check video)": "#22c55e", "Saved / claimed": "#3b82f6", "Blocked": "#f59e0b",
               "Off target": "#ef4444", "Off target / unclear": "#ef4444"}


def shot_map(ax, events, team, color, direction):
    """Shots (circle size = xG, colour = outcome) and crosses (arrows) for one team."""
    pitch_ax(ax, f"{team}: shots and crosses")
    if direction: attack_arrow(ax, direction)
    e = events[events.team == team]
    for r in e[(e.event == "Pass") & (e.cross == True)].itertuples():
        ax.add_patch(FancyArrowPatch((r.x, r.y), (r.end_x, r.end_y), arrowstyle="-|>", mutation_scale=9,
                                     color="#facc15" if r.success else "#9ca3af", lw=1.3, ls="--", zorder=4))
    s = e[e.event == "Shot"]
    for r in s.itertuples():
        ax.plot([r.x, r.end_x], [r.y, r.end_y], color="white", lw=.8, alpha=.6, zorder=4)
    ax.scatter(s.x, s.y, s=80 + 900 * s.xg.fillna(0), c=[SHOT_COLORS.get(o, "#9ca3af") for o in s.outcome],
               edgecolors="white", lw=1, zorder=5)
    if not len(s) and not e.cross.fillna(False).any():
        ax.text(L / 2, W / 2, "No shots or crosses detected", color="white", ha="center", fontsize=9, zorder=6)
