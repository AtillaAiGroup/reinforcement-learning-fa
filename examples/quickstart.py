"""Library quickstart: bandit regret comparison + Q-learning policy.

Run from the repository root (no install needed):

    PYTHONPATH=src python examples/quickstart.py
"""

from reinforcement_learning_fa import GridWorld, QLearningAgent, run_experiment

# 1) Which bandit algorithm wastes the least reward?  (seeded, reproducible)
for summary in run_experiment((0.1, 0.3, 0.5, 0.7, 0.9),
                              steps=1000, seeds=range(42, 62)):
    print(f"{summary.agent_name:<16} mean regret "
          f"{summary.mean_final_regret:8.2f}   "
          f"best-arm share {100 * summary.mean_best_arm_fraction:.1f}%")

# 2) Learn a policy on the obstacle gridworld and print it as arrows.
agent = QLearningAgent(GridWorld(), seed=42)
result = agent.train(episodes=800)
print(f"\nReached the goal in {result.successes}/{result.episodes} episodes")
print(agent.render_policy_text())
path = agent.greedy_rollout()
print(f"Greedy rollout: {len(path) - 1} moves "
      f"(shortest possible: {agent.world.shortest_path_length()})")
