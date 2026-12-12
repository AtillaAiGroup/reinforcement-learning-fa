"""Multi-armed bandits from scratch: epsilon-greedy, UCB1, Thompson sampling.

The environment is a Bernoulli bandit: arm ``i`` pays reward 1 with
probability ``probs[i]`` and 0 otherwise.  Every agent is seeded, so a run
is fully reproducible.  Regret is *pseudo-regret* (expected regret): at
each step the agent is charged ``max(probs) - probs[chosen]``, which is
the standard, low-variance way to compare bandit algorithms — it does not
depend on the luck of the realised Bernoulli draws.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


class BernoulliBandit:
    """A K-armed Bernoulli bandit with fixed, known-to-the-simulator means."""

    def __init__(self, probs: list[float] | tuple[float, ...]) -> None:
        if not probs:
            raise ValueError("at least one arm is required")
        if any(not 0.0 <= p <= 1.0 for p in probs):
            raise ValueError(f"arm probabilities must lie in [0, 1], got {probs!r}")
        self.probs: tuple[float, ...] = tuple(float(p) for p in probs)

    @property
    def n_arms(self) -> int:
        return len(self.probs)

    @property
    def best_arm(self) -> int:
        return max(range(self.n_arms), key=lambda i: self.probs[i])

    @property
    def best_mean(self) -> float:
        return max(self.probs)

    def pull(self, arm: int, rng: random.Random) -> int:
        """Draw a 0/1 reward for ``arm`` using the caller's seeded RNG."""
        if not 0 <= arm < self.n_arms:
            raise IndexError(f"arm {arm} out of range for {self.n_arms} arms")
        return 1 if rng.random() < self.probs[arm] else 0

    def regret_of(self, arm: int) -> float:
        """Expected (pseudo) regret of pulling ``arm`` once."""
        return self.best_mean - self.probs[arm]


class BanditAgent:
    """Common bookkeeping: pull counts and empirical mean rewards."""

    name = "agent"

    def __init__(self, n_arms: int, seed: int = 0) -> None:
        if n_arms < 1:
            raise ValueError("n_arms must be >= 1")
        self.n_arms = n_arms
        self.rng = random.Random(seed)
        self.counts: list[int] = [0] * n_arms
        self.means: list[float] = [0.0] * n_arms
        self.total_pulls = 0

    def select_arm(self) -> int:  # pragma: no cover - overridden
        raise NotImplementedError

    def update(self, arm: int, reward: float) -> None:
        """Incremental-mean update of the empirical reward estimate."""
        self.counts[arm] += 1
        self.total_pulls += 1
        n = self.counts[arm]
        self.means[arm] += (reward - self.means[arm]) / n

    def _untried_arm(self) -> int | None:
        for arm, count in enumerate(self.counts):
            if count == 0:
                return arm
        return None

    def _greedy_arm(self) -> int:
        """Argmax of empirical means; ties broken uniformly at random."""
        best = max(self.means)
        candidates = [i for i, m in enumerate(self.means) if m == best]
        return self.rng.choice(candidates)


class RandomAgent(BanditAgent):
    """Uniform-random baseline: the regret yardstick every method must beat."""

    name = "random"

    def select_arm(self) -> int:
        return self.rng.randrange(self.n_arms)


class EpsilonGreedyAgent(BanditAgent):
    """With probability ``epsilon`` explore uniformly, else exploit."""

    name = "epsilon-greedy"

    def __init__(self, n_arms: int, epsilon: float = 0.1, seed: int = 0) -> None:
        super().__init__(n_arms, seed=seed)
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"epsilon must lie in [0, 1], got {epsilon}")
        self.epsilon = epsilon

    def select_arm(self) -> int:
        untried = self._untried_arm()
        if untried is not None:
            return untried
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n_arms)
        return self._greedy_arm()


class UCB1Agent(BanditAgent):
    """UCB1 (Auer et al., 2002): mean + sqrt(2 ln t / n_arm) optimism bonus."""

    name = "ucb1"

    def __init__(self, n_arms: int, exploration: float = math.sqrt(2.0),
                 seed: int = 0) -> None:
        super().__init__(n_arms, seed=seed)
        if exploration <= 0:
            raise ValueError("exploration constant must be positive")
        self.exploration = exploration

    def ucb_scores(self) -> list[float]:
        """UCB score per arm; untried arms score ``+inf`` (tried first)."""
        scores: list[float] = []
        for arm in range(self.n_arms):
            if self.counts[arm] == 0:
                scores.append(math.inf)
            else:
                bonus = self.exploration * math.sqrt(
                    math.log(self.total_pulls) / self.counts[arm]
                )
                scores.append(self.means[arm] + bonus)
        return scores

    def select_arm(self) -> int:
        scores = self.ucb_scores()
        best = max(scores)
        candidates = [i for i, s in enumerate(scores) if s == best]
        return self.rng.choice(candidates)


class ThompsonSamplingAgent(BanditAgent):
    """Thompson sampling with independent Beta(1, 1) priors per arm.

    After ``s`` successes and ``f`` failures on an arm its posterior is
    Beta(1 + s, 1 + f); each step samples one value per arm from its
    posterior and pulls the argmax.  The Beta prior is conjugate to the
    Bernoulli likelihood, so the update is exact, not an approximation.
    """

    name = "thompson"

    def __init__(self, n_arms: int, seed: int = 0) -> None:
        super().__init__(n_arms, seed=seed)
        self.alpha: list[float] = [1.0] * n_arms  # 1 + successes
        self.beta: list[float] = [1.0] * n_arms   # 1 + failures

    def posterior_means(self) -> list[float]:
        return [a / (a + b) for a, b in zip(self.alpha, self.beta)]

    def select_arm(self) -> int:
        samples = [self.rng.betavariate(a, b)
                   for a, b in zip(self.alpha, self.beta)]
        return max(range(self.n_arms), key=lambda i: samples[i])

    def update(self, arm: int, reward: float) -> None:
        super().update(arm, reward)
        if reward > 0:
            self.alpha[arm] += 1.0
        else:
            self.beta[arm] += 1.0


AGENT_FACTORIES = {
    "random": lambda n, seed: RandomAgent(n, seed=seed),
    "epsilon-greedy": lambda n, seed: EpsilonGreedyAgent(n, epsilon=0.1, seed=seed),
    "ucb1": lambda n, seed: UCB1Agent(n, seed=seed),
    "thompson": lambda n, seed: ThompsonSamplingAgent(n, seed=seed),
}
"""Default agents compared by the demo/CLI, in display order."""


@dataclass
class SimulationResult:
    """One seeded run of one agent against one bandit."""

    agent_name: str
    steps: int
    total_reward: int
    cumulative_regret: list[float] = field(default_factory=list)
    pulls: list[int] = field(default_factory=list)

    @property
    def final_regret(self) -> float:
        return self.cumulative_regret[-1] if self.cumulative_regret else 0.0

    @property
    def mean_reward(self) -> float:
        return self.total_reward / self.steps if self.steps else 0.0

    def best_arm_fraction(self, best_arm: int) -> float:
        return self.pulls[best_arm] / self.steps if self.steps else 0.0

    def regret_at(self, step: int) -> float:
        """Cumulative regret after ``step`` pulls (1-based, clamped)."""
        if not self.cumulative_regret:
            return 0.0
        return self.cumulative_regret[min(step, self.steps) - 1]


def run_simulation(bandit: BernoulliBandit, agent: BanditAgent,
                   steps: int, seed: int = 0) -> SimulationResult:
    """Run ``agent`` for ``steps`` pulls; rewards drawn from ``Random(seed)``.

    The environment RNG is separate from the agent's own RNG, so agents
    compared with the same ``seed`` face the same stream of uniforms
    (common random numbers) while keeping independent internal randomness.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    env_rng = random.Random(seed)
    result = SimulationResult(agent_name=agent.name, steps=steps, total_reward=0,
                              pulls=[0] * bandit.n_arms)
    regret = 0.0
    for _ in range(steps):
        arm = agent.select_arm()
        reward = bandit.pull(arm, env_rng)
        agent.update(arm, reward)
        result.total_reward += reward
        result.pulls[arm] += 1
        regret += bandit.regret_of(arm)
        result.cumulative_regret.append(regret)
    return result


@dataclass
class ExperimentSummary:
    """Averages of one agent over several seeded runs."""

    agent_name: str
    runs: int
    steps: int
    mean_final_regret: float
    mean_reward: float
    mean_best_arm_fraction: float
    mean_regret_curve: list[float]  # mean cumulative regret per step


def run_experiment(probs: list[float] | tuple[float, ...], steps: int = 1000,
                   seeds: range | list[int] = range(20),
                   agent_names: list[str] | None = None) -> list[ExperimentSummary]:
    """Compare agents over seeded repetitions; fully reproducible.

    For seed ``s`` every agent gets agent-RNG seed ``s`` and environment
    seed ``10_000 + s`` (common random numbers across agents).
    """
    bandit = BernoulliBandit(probs)
    names = agent_names or list(AGENT_FACTORIES)
    summaries: list[ExperimentSummary] = []
    seed_list = list(seeds)
    if not seed_list:
        raise ValueError("at least one seed is required")
    for name in names:
        factory = AGENT_FACTORIES[name]
        results = [
            run_simulation(bandit, factory(bandit.n_arms, seed),
                           steps=steps, seed=10_000 + seed)
            for seed in seed_list
        ]
        curve = [
            sum(r.cumulative_regret[t] for r in results) / len(results)
            for t in range(steps)
        ]
        summaries.append(ExperimentSummary(
            agent_name=name,
            runs=len(results),
            steps=steps,
            mean_final_regret=sum(r.final_regret for r in results) / len(results),
            mean_reward=sum(r.mean_reward for r in results) / len(results),
            mean_best_arm_fraction=(
                sum(r.best_arm_fraction(bandit.best_arm) for r in results)
                / len(results)
            ),
            mean_regret_curve=curve,
        ))
    return summaries
