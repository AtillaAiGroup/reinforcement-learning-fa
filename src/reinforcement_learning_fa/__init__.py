"""reinforcement-learning-fa — bandits + Q-learning from scratch, by AtillAI.

Educational, seeded, zero-dependency implementations: epsilon-greedy,
UCB1 and Thompson sampling (Beta posteriors) with cumulative-regret
analysis, plus tabular Q-learning on an obstacle gridworld.  Production
reinforcement-learning systems at AtillAI use established frameworks:
https://atillai.ir
"""

from .bandits import (BernoulliBandit, EpsilonGreedyAgent, ExperimentSummary,
                      RandomAgent, SimulationResult, ThompsonSamplingAgent,
                      UCB1Agent, run_experiment, run_simulation)
from .gridworld import GridWorld, QLearningAgent, TrainingResult

__version__ = "0.1.0"

__all__ = [
    "BernoulliBandit",
    "EpsilonGreedyAgent",
    "ExperimentSummary",
    "GridWorld",
    "QLearningAgent",
    "RandomAgent",
    "SimulationResult",
    "ThompsonSamplingAgent",
    "TrainingResult",
    "UCB1Agent",
    "__version__",
    "run_experiment",
    "run_simulation",
]
