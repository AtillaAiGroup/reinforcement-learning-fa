"""Shared demo configuration and plain-text reporting.

The CLI, the web UI and the README example all run exactly these seeded
defaults, so every number shown anywhere is the real output of the same
reproducible experiment — nothing is hand-written.
"""

from __future__ import annotations

from .bandits import ExperimentSummary, run_experiment
from .gridworld import GridWorld, QLearningAgent, TrainingResult

DEFAULT_PROBS: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9)
DEFAULT_STEPS = 1000
DEFAULT_RUNS = 20
DEFAULT_EPISODES = 800
DEFAULT_SEED = 42

AGENT_LABELS_FA = {
    "random": "تصادفی (خط مبنا)",
    "epsilon-greedy": "اپسیلون-حریصانه (ε=0.1)",
    "ucb1": "UCB1",
    "thompson": "تامپسون (Beta)",
}


def bandit_experiment(probs: tuple[float, ...] = DEFAULT_PROBS,
                      steps: int = DEFAULT_STEPS, runs: int = DEFAULT_RUNS,
                      seed: int = DEFAULT_SEED) -> list[ExperimentSummary]:
    """Seeded bandit comparison: seeds are ``seed .. seed + runs - 1``."""
    return run_experiment(probs, steps=steps,
                          seeds=list(range(seed, seed + runs)))


def train_gridworld(episodes: int = DEFAULT_EPISODES,
                    seed: int = DEFAULT_SEED) -> tuple[QLearningAgent, TrainingResult]:
    """Train Q-learning on the default 6x6 gridworld (seeded)."""
    agent = QLearningAgent(GridWorld(), alpha=0.1, gamma=0.95, seed=seed)
    result = agent.train(episodes=episodes)
    return agent, result


def format_bandit_table(summaries: list[ExperimentSummary],
                        probs: tuple[float, ...] = DEFAULT_PROBS) -> str:
    """Fixed-width table: mean final regret, mean reward, best-arm share."""
    best = max(range(len(probs)), key=lambda i: probs[i])
    header = (f"Bernoulli bandit, arm means {list(probs)} "
              f"(best arm #{best}, mean {probs[best]:.2f})")
    lines = [
        header,
        f"{summaries[0].runs} seeded runs x {summaries[0].steps} steps each; "
        "regret = expected (pseudo) regret",
        "",
        f"{'agent':<16} {'mean regret':>12} {'mean reward':>12} "
        f"{'best-arm %':>11}",
        "-" * 54,
    ]
    for s in summaries:
        lines.append(
            f"{s.agent_name:<16} {s.mean_final_regret:>12.2f} "
            f"{s.mean_reward:>12.3f} {100 * s.mean_best_arm_fraction:>10.1f}%"
        )
    checkpoints = [t for t in (100, 250, 500, 1000) if t <= summaries[0].steps]
    if checkpoints:
        lines += ["", "Mean cumulative regret at step t:"]
        lines.append(f"{'agent':<16}" + "".join(f"{('t=' + str(t)):>10}"
                                                 for t in checkpoints))
        for s in summaries:
            lines.append(
                f"{s.agent_name:<16}"
                + "".join(f"{s.mean_regret_curve[t - 1]:>10.2f}"
                          for t in checkpoints)
            )
    return "\n".join(lines)


def format_gridworld_report(agent: QLearningAgent,
                            result: TrainingResult) -> str:
    """Training summary plus the learned policy as a text grid."""
    world = agent.world
    path = agent.greedy_rollout()
    reached = path[-1] == world.goal
    shortest = world.shortest_path_length()
    lines = [
        f"Gridworld {world.rows}x{world.cols}, obstacles "
        f"{sorted(world.obstacles)}, start {world.start}, goal {world.goal}",
        f"Q-learning: {result.episodes} episodes, alpha={agent.alpha}, "
        f"gamma={agent.gamma}, epsilon 1.0 -> {result.final_epsilon:.3f}",
        f"Reached goal in {result.successes}/{result.episodes} training "
        f"episodes ({100 * result.success_rate:.1f}%)",
        f"Mean episode return: {result.mean_return():.3f} overall, "
        f"{result.mean_return(last=100):.3f} over the last 100 episodes",
        "",
        "Learned greedy policy (S=start, G=goal, #=obstacle):",
        agent.render_policy_text(),
        "",
    ]
    if reached:
        lines.append(
            f"Greedy rollout reaches the goal in {len(path) - 1} moves "
            f"(shortest possible: {shortest}). Path: {path}"
        )
    else:
        lines.append(
            f"Greedy rollout does NOT reach the goal within the step cap "
            f"(shortest possible: {shortest}). Path: {path}"
        )
    return "\n".join(lines)
