#!/usr/bin/env python3
"""Regenerate docs/assets/{results,architecture}.svg from a real demo run.

Stdlib only, like the package itself. Regret curves, the learned policy
grid and training returns are read from the seeded demo experiment
(``bandit_experiment()`` + ``train_gridworld()``, seed 42 — the
``atillai-rl demo`` defaults) at generation time. Run from the repo root:

    python scripts/make_figures.py
"""

from __future__ import annotations

import html
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reinforcement_learning_fa.gridworld import ACTION_ARROWS  # noqa: E402
from reinforcement_learning_fa.report import (  # noqa: E402
    DEFAULT_PROBS, bandit_experiment, train_gridworld)

# Graph-paper palette: pale blue grid, navy ink, one colour per agent.
BG, INK, MUTED, GRID = "#EEF3F8", "#16324F", "#5E7387", "#C9D8E6"
AGENT_COLOURS = {"random": "#8A97A5", "epsilon-greedy": "#E4572E",
                 "ucb1": "#2E7FC2", "thompson": "#1B9E6B"}
AGENT_LABELS = {"random": "random (baseline)",
                "epsilon-greedy": "epsilon-greedy ε=0.1",
                "ucb1": "UCB1", "thompson": "Thompson (Beta)"}
SANS = "Helvetica, Arial, sans-serif"
MONO = "'DejaVu Sans Mono', Consolas, monospace"
W, H = 1240, 800


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def text(x, y, s, size=15, fill=INK, font=SANS, weight=400, anchor="start",
         spacing=None):
    ls = f' letter-spacing="{spacing}"' if spacing else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" '
            f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}"{ls}>{esc(s)}</text>')


def polyline(points, colour, width=2.5, dash=None):
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in points)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<polyline points="{pts}" fill="none" stroke="{colour}" '
            f'stroke-width="{width}" stroke-linejoin="round"{d}/>')


def results_svg() -> str:
    summaries = bandit_experiment()          # 20 runs × 1000 steps, seed 42
    agent, training = train_gridworld()      # 800 episodes, seed 42
    world = agent.world
    path = agent.greedy_rollout()
    shortest = world.shortest_path_length()
    by_name = {s.agent_name: s for s in summaries}

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" role="img">',
           "<title>Bandit regret curves and learned Q-learning policy, "
           "seeded demo run</title>",
           f'<rect width="{W}" height="{H}" fill="{BG}"/>']
    for gx in range(0, W + 1, 40):
        out.append(f'<line x1="{gx}" y1="0" x2="{gx}" y2="{H}" '
                   f'stroke="{GRID}" stroke-width="0.6"/>')
    for gy in range(0, H + 1, 40):
        out.append(f'<line x1="0" y1="{gy}" x2="{W}" y2="{gy}" '
                   f'stroke="{GRID}" stroke-width="0.6"/>')
    out.append(text(64, 66, "REINFORCEMENT-LEARNING-FA · REAL DEMO OUTPUT",
                    14, AGENT_COLOURS["ucb1"], SANS, 700, spacing=2.5))
    out.append(text(64, 118, "Regret is the receipt.", 46, INK, SANS, 700))
    out.append(text(64, 150,
                    f"Bernoulli bandit, arm means {list(DEFAULT_PROBS)} · "
                    f"20 seeded runs × 1000 steps · expected (pseudo) regret.",
                    15.5, MUTED))
    thompson = by_name["thompson"]
    out.append(text(W - 64, 108, f"{thompson.mean_final_regret:.2f}", 52,
                    AGENT_COLOURS["thompson"], SANS, 700, anchor="end"))
    out.append(text(W - 64, 136, "THOMPSON MEAN REGRET @1000", 12.5, MUTED,
                    SANS, 700, anchor="end", spacing=1.5))
    out.append(text(W - 64, 162,
                    f"vs random {by_name['random'].mean_final_regret:.1f} · "
                    f"best arm pulled "
                    f"{100*thompson.mean_best_arm_fraction:.1f}%",
                    14.5, INK, MONO, anchor="end"))

    # ---- Left: cumulative regret curves (log-scaled regret axis) ---------
    x0, y0, pw, ph = 108, 216, 612, 380
    out.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" '
               f'fill="#FFFFFF" fill-opacity="0.72" stroke="{GRID}"/>')
    out.append(text(x0, y0 - 14, "MEAN CUMULATIVE REGRET (LOG SCALE)", 14,
                    INK, SANS, 700, spacing=1.2))
    lo, hi = math.log10(0.8), math.log10(460)

    def px(step):
        return x0 + step / 1000 * pw

    def py(regret):
        return y0 + ph - (math.log10(max(regret, 0.8)) - lo) / (hi - lo) * ph

    for gv in (1, 3, 10, 30, 100, 300):
        out.append(f'<line x1="{x0}" y1="{py(gv):.1f}" x2="{x0+pw}" '
                   f'y2="{py(gv):.1f}" stroke="{GRID}"/>')
        out.append(text(x0 - 10, py(gv) + 4, str(gv), 12.5, MUTED, MONO,
                        anchor="end"))
    for step in (0, 250, 500, 750, 1000):
        out.append(text(px(step), y0 + ph + 24, str(step), 12.5, MUTED,
                        MONO, anchor="middle"))
    out.append(text(x0 + pw / 2, y0 + ph + 50, "pulls per run", 13.5, MUTED,
                    anchor="middle"))
    for s in summaries:
        colour = AGENT_COLOURS[s.agent_name]
        curve = [(px(t + 1), py(v)) for t, v in
                 enumerate(s.mean_regret_curve) if t % 5 == 0 or t == 999]
        out.append(polyline(curve, colour, 3))
        dy = {"epsilon-greedy": 24, "ucb1": -14}.get(s.agent_name, -10)
        out.append(text(px(1000) - 8, py(s.mean_final_regret) + dy,
                        f"{AGENT_LABELS[s.agent_name]}  "
                        f"{s.mean_final_regret:.1f}",
                        14, colour, SANS, 700, anchor="end"))
    # Legend of final mean reward.
    ly = y0 + ph + 78
    for s in summaries:
        colour = AGENT_COLOURS[s.agent_name]
        out.append(f'<rect x="{x0}" y="{ly-11}" width="16" height="5" '
                   f'fill="{colour}"/>')
        out.append(text(x0 + 24, ly,
                        f"{AGENT_LABELS[s.agent_name]}: mean reward "
                        f"{s.mean_reward:.3f}, best-arm "
                        f"{100*s.mean_best_arm_fraction:.1f}%",
                        13.5, INK, MONO))
        ly += 22

    # ---- Right: learned policy grid + training return --------------------
    gx, gy, cell = 800, 216, 62
    out.append(text(gx, gy - 14, "LEARNED GREEDY POLICY · 6×6 GRIDWORLD", 14,
                    INK, SANS, 700, spacing=1.2))
    on_path = set(path)
    for r in range(world.rows):
        for c in range(world.cols):
            cell_xy = (r, c)
            cx, cy = gx + c * cell, gy + r * cell
            if cell_xy in world.obstacles:
                fill = INK
            elif cell_xy == world.goal:
                fill = AGENT_COLOURS["thompson"]
            elif cell_xy == world.start:
                fill = "#FFB84D"
            elif cell_xy in on_path:
                fill = "#FFE3C2"
            else:
                fill = "#FFFFFF"
            out.append(f'<rect x="{cx}" y="{cy}" width="{cell}" '
                       f'height="{cell}" fill="{fill}" fill-opacity="0.92" '
                       f'stroke="{GRID}" stroke-width="1.5"/>')
            if cell_xy in world.obstacles:
                glyph, gcol = "✕", "#FFFFFF"
            elif cell_xy == world.goal:
                glyph, gcol = "G", "#FFFFFF"
            elif cell_xy == world.start:
                glyph, gcol = "S", INK
            else:
                glyph = ACTION_ARROWS[agent.greedy_action(cell_xy)]
                gcol = AGENT_COLOURS["epsilon-greedy"] \
                    if cell_xy in on_path else MUTED
            out.append(text(cx + cell / 2, cy + cell / 2 + 9, glyph, 26,
                            gcol, SANS, 700, anchor="middle"))
    # Rollout path polyline through cell centres.
    centres = [(gx + c * cell + cell / 2, gy + r * cell + cell / 2)
               for r, c in path]
    out.append(polyline(centres, AGENT_COLOURS["epsilon-greedy"], 3.5))
    for cx, cy in centres[1:-1]:
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" '
                   f'fill="{AGENT_COLOURS["epsilon-greedy"]}"/>')
    for (r, c), glyph, gcol in ((world.start, "S", INK),
                                (world.goal, "G", "#FFFFFF")):
        out.append(text(gx + c * cell + cell / 2,
                        gy + r * cell + cell / 2 + 9, glyph, 26, gcol,
                        SANS, 700, anchor="middle"))
    out.append(text(gx, gy + 6 * cell + 30,
                    f"Greedy rollout: {len(path)-1} moves = BFS shortest "
                    f"({shortest})", 14.5, INK, SANS, 600))
    out.append(text(gx, gy + 6 * cell + 52,
                    f"goal reached in {training.successes}/"
                    f"{training.episodes} training episodes "
                    f"({100*training.success_rate:.1f}%)",
                    14.5, INK, SANS, 600))
    # Rolling-mean episode return (window 50), computed from the run.
    returns = training.episode_returns
    window = 50
    rolling = [sum(returns[max(0, i - window + 1):i + 1]) /
               len(returns[max(0, i - window + 1):i + 1])
               for i in range(len(returns))]
    rx, ry, rw, rh = gx, gy + 6 * cell + 66, 6 * cell, 62
    rlo, rhi = min(rolling) - 0.05, max(rolling) + 0.05
    out.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" '
               f'fill="#FFFFFF" fill-opacity="0.72" stroke="{GRID}"/>')
    pts = [(rx + i / (len(rolling) - 1) * rw,
            ry + rh - (v - rlo) / (rhi - rlo) * rh)
           for i, v in enumerate(rolling) if i % 4 == 0]
    out.append(polyline(pts, AGENT_COLOURS["ucb1"], 2.5))
    out.append(text(rx + 10, ry + 20,
                    f"episode return, {window}-episode rolling mean "
                    f"(α=0.1, γ=0.95, ε 1.0→{training.final_epsilon:.2f})",
                    12.5, MUTED))
    out.append(text(rx + rw - 10, ry + rh - 10,
                    f"last-100 mean {training.mean_return(last=100):.3f}",
                    13, AGENT_COLOURS["ucb1"], MONO, 700, anchor="end"))

    out.append(text(64, H - 36,
                    "Source: bandit_experiment() + train_gridworld() (seed 42) "
                    "via scripts/make_figures.py · educational tabular "
                    "implementations; production RL at atillai.ir.",
                    13.5, MUTED))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def architecture_svg() -> str:
    h = 640
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" '
           f'viewBox="0 0 {W} {h}" role="img">',
           "<title>Architecture: agent-environment loop, bandits and "
           "tabular Q-learning</title>",
           f'<rect width="{W}" height="{h}" fill="{BG}"/>']
    for gx in range(0, W + 1, 40):
        out.append(f'<line x1="{gx}" y1="0" x2="{gx}" y2="{h}" '
                   f'stroke="{GRID}" stroke-width="0.6"/>')
    for gy in range(0, h + 1, 40):
        out.append(f'<line x1="0" y1="{gy}" x2="{W}" y2="{gy}" '
                   f'stroke="{GRID}" stroke-width="0.6"/>')
    out.append(text(64, 66, "REINFORCEMENT-LEARNING-FA · ARCHITECTURE", 14,
                    AGENT_COLOURS["ucb1"], SANS, 700, spacing=2.5))
    out.append(text(64, 118, "One loop, two classrooms.", 44, INK, SANS, 700))
    out.append(text(64, 150,
                    "Everything from scratch and seeded: the same flags "
                    "always print the same numbers.", 16, MUTED))

    # Agent <-> environment loop (left).
    def loop_box(x, y, w, bh, title, lines, accent):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{bh}" rx="12" '
                   f'fill="#FFFFFF" stroke="{INK}" stroke-width="1.5"/>')
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="8" rx="4" '
                   f'fill="{accent}"/>')
        out.append(text(x + w / 2, y + 44, title, 19, INK, SANS, 700,
                        anchor="middle"))
        for j, line in enumerate(lines):
            out.append(text(x + w / 2, y + 72 + 21 * j, line, 13.5, MUTED,
                            anchor="middle"))

    loop_box(196, 196, 280, 118, "AGENT",
             ["selects an action", "updates from reward"],
             AGENT_COLOURS["epsilon-greedy"])
    loop_box(196, 404, 280, 118, "ENVIRONMENT",
             ["bandit arms / gridworld", "returns reward + next state"],
             AGENT_COLOURS["ucb1"])
    # Action arrow down (right side), reward arrow up (left side).
    out.append(f'<path d="M 508 255 L 508 455" fill="none" stroke="{INK}" '
               f'stroke-width="2"/>')
    out.append(f'<path d="M 508 463 l -6 -12 l 12 0 z" fill="{INK}"/>')
    out.append(text(524, 364, "action a(t)", 15, INK, MONO, 700))
    out.append(f'<path d="M 164 463 L 164 263" fill="none" stroke="{INK}" '
               f'stroke-width="2"/>')
    out.append(f'<path d="M 164 255 l -6 12 l 12 0 z" fill="{INK}"/>')
    out.append(text(148, 354, "reward r(t)", 15, INK, MONO, 700,
                    anchor="end"))
    out.append(text(148, 378, "state s(t+1)", 15, INK, MONO, 700,
                    anchor="end"))

    # Two tracks (right).
    def track(y, title, module, lines, accent):
        out.append(f'<rect x="640" y="{y}" width="536" height="152" rx="12" '
                   f'fill="#FFFFFF" fill-opacity="0.85" stroke="{GRID}" '
                   f'stroke-width="1.5"/>')
        out.append(f'<rect x="640" y="{y}" width="8" height="152" '
                   f'fill="{accent}"/>')
        out.append(text(672, y + 40, title, 19, INK, SANS, 700))
        out.append(text(1148, y + 40, module, 13, MUTED, MONO, anchor="end"))
        for j, line in enumerate(lines):
            out.append(text(672, y + 72 + 23 * j, line, 14.5, MUTED))

    track(196, "Track 1 · Multi-armed bandits", "bandits.py",
          ["Random baseline · epsilon-greedy (ε=0.1) · UCB1",
           "mean + √(2 ln t / n) · Thompson sampling, Beta(1,1) prior",
           "→ Beta(1+s, 1+f) posterior. Scored by expected regret",
           "over 20 seeded runs with common random numbers."],
          AGENT_COLOURS["thompson"])
    track(370, "Track 2 · Tabular Q-learning", "gridworld.py",
          ["6×6 grid, 4 obstacles, step −0.04, goal +1.",
           "Q(s,a) += α [ r + γ max Q(s′,·) − Q(s,a) ], α=0.1, γ=0.95,",
           "ε decaying 1.0 → 0.05 over 800 episodes. Learned policy",
           "checked against the BFS shortest path."],
          AGENT_COLOURS["epsilon-greedy"])
    out.append(text(64, h - 40,
                    "Zero dependencies · Python 3.10+ · CLI: atillai-rl "
                    "bandits|gridworld|demo|serve · Persian RTL web UI "
                    "(report.py · web.py)", 14, MUTED, MONO))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> int:
    assets = ROOT / "docs" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "results.svg").write_text(results_svg(), encoding="utf-8")
    (assets / "architecture.svg").write_text(architecture_svg(),
                                            encoding="utf-8")
    for s in bandit_experiment():
        print(f"{s.agent_name}: regret={s.mean_final_regret:.2f} "
              f"reward={s.mean_reward:.3f} best-arm="
              f"{100*s.mean_best_arm_fraction:.1f}%")
    agent, training = train_gridworld()
    print(f"gridworld: successes={training.successes}/{training.episodes} "
          f"rollout={len(agent.greedy_rollout())-1} moves "
          f"shortest={agent.world.shortest_path_length()}")
    print(f"wrote {assets}/results.svg and architecture.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
