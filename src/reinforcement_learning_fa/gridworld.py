"""Tabular Q-learning on a small gridworld with obstacles.

The agent starts at ``start``, must reach ``goal``, pays a small step cost
every move, and bumps into walls/obstacles by staying in place (still
paying the step cost).  Training is epsilon-greedy with exponential
epsilon decay and is fully seeded.  The learned greedy policy can be
rendered as a text grid of arrows or as an HTML table for the web UI.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

# Action indices and their (d_row, d_col) moves.  Row 0 is the top row.
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
ACTIONS: tuple[tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))
ACTION_ARROWS: tuple[str, ...] = ("↑", "→", "↓", "←")
ACTION_NAMES: tuple[str, ...] = ("up", "right", "down", "left")

State = tuple[int, int]


@dataclass(frozen=True)
class GridWorld:
    """A rectangular grid with obstacle cells, one start and one goal."""

    rows: int = 6
    cols: int = 6
    obstacles: frozenset[State] = frozenset({(1, 2), (2, 2), (3, 4), (4, 1)})
    start: State = (5, 0)
    goal: State = (0, 5)
    step_reward: float = -0.04
    goal_reward: float = 1.0

    def __post_init__(self) -> None:
        if self.rows < 2 or self.cols < 2:
            raise ValueError("grid must be at least 2x2")
        for label, cell in (("start", self.start), ("goal", self.goal)):
            if not self._inside(cell):
                raise ValueError(f"{label} {cell} is outside the grid")
            if cell in self.obstacles:
                raise ValueError(f"{label} {cell} is inside an obstacle")
        if self.start == self.goal:
            raise ValueError("start and goal must differ")
        for cell in self.obstacles:
            if not self._inside(cell):
                raise ValueError(f"obstacle {cell} is outside the grid")

    def _inside(self, cell: State) -> bool:
        return 0 <= cell[0] < self.rows and 0 <= cell[1] < self.cols

    def step(self, state: State, action: int) -> tuple[State, float, bool]:
        """Apply ``action``; returns (next_state, reward, done).

        Moving into a wall or an obstacle leaves the agent in place.
        Reaching the goal pays ``goal_reward`` and ends the episode.
        """
        if action not in (UP, RIGHT, DOWN, LEFT):
            raise ValueError(f"unknown action {action}")
        dr, dc = ACTIONS[action]
        nxt = (state[0] + dr, state[1] + dc)
        if not self._inside(nxt) or nxt in self.obstacles:
            nxt = state
        if nxt == self.goal:
            return nxt, self.goal_reward, True
        return nxt, self.step_reward, False

    def shortest_path_length(self) -> int | None:
        """BFS shortest path start→goal in moves (None if unreachable)."""
        from collections import deque

        seen = {self.start}
        queue: deque[tuple[State, int]] = deque([(self.start, 0)])
        while queue:
            cell, dist = queue.popleft()
            if cell == self.goal:
                return dist
            for dr, dc in ACTIONS:
                nxt = (cell[0] + dr, cell[1] + dc)
                if (self._inside(nxt) and nxt not in self.obstacles
                        and nxt not in seen):
                    seen.add(nxt)
                    queue.append((nxt, dist + 1))
        return None


@dataclass
class TrainingResult:
    """Outcome of Q-learning training plus the learned greedy behaviour."""

    episodes: int
    episode_returns: list[float] = field(default_factory=list)
    episode_lengths: list[int] = field(default_factory=list)
    successes: int = 0
    final_epsilon: float = 0.0

    @property
    def success_rate(self) -> float:
        return self.successes / self.episodes if self.episodes else 0.0

    def mean_return(self, last: int | None = None) -> float:
        values = self.episode_returns[-last:] if last else self.episode_returns
        return sum(values) / len(values) if values else 0.0


class QLearningAgent:
    """Tabular Q-learning: Q(s,a) += alpha * (r + gamma*max Q(s',.) - Q(s,a))."""

    def __init__(self, world: GridWorld, alpha: float = 0.1,
                 gamma: float = 0.95, seed: int = 0) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must lie in (0, 1], got {alpha}")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"gamma must lie in [0, 1], got {gamma}")
        self.world = world
        self.alpha = alpha
        self.gamma = gamma
        self.rng = random.Random(seed)
        self.q: dict[State, list[float]] = {
            (r, c): [0.0] * 4
            for r in range(world.rows) for c in range(world.cols)
            if (r, c) not in world.obstacles
        }

    def greedy_action(self, state: State) -> int:
        """Argmax action; ties broken by lowest action index (deterministic)."""
        values = self.q[state]
        return max(range(4), key=lambda a: values[a])

    def best_value(self, state: State) -> float:
        return max(self.q[state])

    def train(self, episodes: int = 800, epsilon_start: float = 1.0,
              epsilon_end: float = 0.05, epsilon_decay: float = 0.995,
              max_steps: int = 200) -> TrainingResult:
        """Train for ``episodes`` episodes with exponential epsilon decay.

        ``epsilon`` is multiplied by ``epsilon_decay`` after each episode
        and floored at ``epsilon_end``.  An episode also stops (as a
        failure) after ``max_steps`` moves so training always terminates.
        """
        if episodes < 1:
            raise ValueError("episodes must be >= 1")
        if not 0.0 <= epsilon_end <= epsilon_start <= 1.0:
            raise ValueError("need 0 <= epsilon_end <= epsilon_start <= 1")
        if not 0.0 < epsilon_decay <= 1.0:
            raise ValueError("epsilon_decay must lie in (0, 1]")
        result = TrainingResult(episodes=episodes)
        epsilon = epsilon_start
        for _ in range(episodes):
            state = self.world.start
            total = 0.0
            for step in range(1, max_steps + 1):
                if self.rng.random() < epsilon:
                    action = self.rng.randrange(4)
                else:
                    action = self.greedy_action(state)
                nxt, reward, done = self.world.step(state, action)
                target = reward if done else reward + self.gamma * self.best_value(nxt)
                self.q[state][action] += self.alpha * (target - self.q[state][action])
                total += reward
                state = nxt
                if done:
                    result.successes += 1
                    break
            else:
                step = max_steps
            result.episode_returns.append(total)
            result.episode_lengths.append(step)
            epsilon = max(epsilon_end, epsilon * epsilon_decay)
        result.final_epsilon = epsilon
        return result

    def greedy_rollout(self, max_steps: int = 100) -> list[State]:
        """Follow the greedy policy from start; returns the visited states.

        The last state is the goal iff the policy reaches it within
        ``max_steps`` moves (a looping policy returns a longer path whose
        last state is not the goal — callers can check exactly that).
        """
        state = self.world.start
        path = [state]
        for _ in range(max_steps):
            if state == self.world.goal:
                break
            state, _reward, done = self.world.step(state, self.greedy_action(state))
            path.append(state)
            if done:
                break
        return path

    def policy_grid(self) -> list[list[str]]:
        """Greedy policy as a grid of symbols: arrows, ``#``, ``S``, ``G``."""
        grid: list[list[str]] = []
        for r in range(self.world.rows):
            row: list[str] = []
            for c in range(self.world.cols):
                cell = (r, c)
                if cell in self.world.obstacles:
                    row.append("#")
                elif cell == self.world.goal:
                    row.append("G")
                elif cell == self.world.start:
                    row.append("S" + ACTION_ARROWS[self.greedy_action(cell)])
                else:
                    row.append(ACTION_ARROWS[self.greedy_action(cell)])
            grid.append(row)
        return grid

    def render_policy_text(self) -> str:
        """Policy grid as aligned text (S = start, G = goal, # = obstacle)."""
        lines = []
        for row in self.policy_grid():
            lines.append(" ".join(f"{cell:>2}" for cell in row))
        return "\n".join(lines)
