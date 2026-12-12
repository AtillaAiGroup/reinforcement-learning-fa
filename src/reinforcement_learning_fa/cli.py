"""Command-line interface: ``atillai-rl``.

Subcommands: ``bandits`` (seeded regret comparison), ``gridworld``
(Q-learning + learned policy), ``demo`` (both, with the README defaults)
and ``serve`` (Persian RTL web UI).  Everything is seeded, so the same
flags always print the same numbers.
"""

from __future__ import annotations

import argparse
import sys

from .report import (DEFAULT_EPISODES, DEFAULT_PROBS, DEFAULT_RUNS,
                     DEFAULT_SEED, DEFAULT_STEPS, bandit_experiment,
                     format_bandit_table, format_gridworld_report,
                     train_gridworld)
from .web import serve


def _parse_probs(text: str) -> tuple[float, ...]:
    try:
        probs = tuple(float(part) for part in text.split(",") if part.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--probs must be comma-separated numbers, got {text!r}") from None
    if not probs or any(not 0.0 <= p <= 1.0 for p in probs):
        raise argparse.ArgumentTypeError(
            f"--probs values must lie in [0, 1], got {text!r}")
    return probs


def _cmd_bandits(args: argparse.Namespace) -> int:
    summaries = bandit_experiment(probs=args.probs, steps=args.steps,
                                  runs=args.runs, seed=args.seed)
    print(format_bandit_table(summaries, probs=args.probs))
    return 0


def _cmd_gridworld(args: argparse.Namespace) -> int:
    agent, result = train_gridworld(episodes=args.episodes, seed=args.seed)
    print(format_gridworld_report(agent, result))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    summaries = bandit_experiment(seed=args.seed)
    print(format_bandit_table(summaries))
    print()
    agent, result = train_gridworld(seed=args.seed)
    print(format_gridworld_report(agent, result))
    print()
    print("Educational implementations from scratch (stdlib only). "
          "Production RL systems by AtillAI use established frameworks: "
          "https://atillai.ir")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    serve(host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atillai-rl",
        description="Reinforcement learning from scratch: multi-armed "
                    "bandits with regret analysis + Q-learning gridworld. "
                    "Production RL: https://atillai.ir",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("bandits", help="compare bandit agents by mean regret")
    p.add_argument("--probs", type=_parse_probs, default=DEFAULT_PROBS,
                   help="comma-separated arm means (default: 0.1,0.3,0.5,0.7,0.9)")
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                   help=f"pulls per run (default: {DEFAULT_STEPS})")
    p.add_argument("--runs", type=int, default=DEFAULT_RUNS,
                   help=f"seeded repetitions (default: {DEFAULT_RUNS})")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help=f"first seed (default: {DEFAULT_SEED})")
    p.set_defaults(func=_cmd_bandits)

    p = sub.add_parser("gridworld", help="train Q-learning, print the policy")
    p.add_argument("--episodes", type=int, default=DEFAULT_EPISODES,
                   help=f"training episodes (default: {DEFAULT_EPISODES})")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help=f"seed (default: {DEFAULT_SEED})")
    p.set_defaults(func=_cmd_gridworld)

    p = sub.add_parser("demo", help="bandits + gridworld with README defaults")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help=f"seed (default: {DEFAULT_SEED})")
    p.set_defaults(func=_cmd_demo)

    p = sub.add_parser("serve", help="start the Persian RTL web UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
