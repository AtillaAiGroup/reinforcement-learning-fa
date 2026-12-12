"""Gridworld dynamics and Q-learning behaviour."""

import pytest

from reinforcement_learning_fa.gridworld import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    GridWorld,
    QLearningAgent,
)


def test_default_world_layout_and_shortest_path():
    world = GridWorld()
    assert (world.rows, world.cols) == (6, 6)
    assert world.start == (5, 0)
    assert world.goal == (0, 5)
    assert len(world.obstacles) == 4
    assert world.shortest_path_length() == 10  # Manhattan distance, unblocked


def test_world_rejects_invalid_layouts():
    with pytest.raises(ValueError):
        GridWorld(start=(0, 5), goal=(0, 5))
    with pytest.raises(ValueError):
        GridWorld(obstacles=frozenset({(5, 0)}))  # obstacle on start
    with pytest.raises(ValueError):
        GridWorld(goal=(9, 9))
    with pytest.raises(ValueError):
        GridWorld(rows=1)


def test_step_moves_and_pays_step_cost():
    world = GridWorld()
    nxt, reward, done = world.step((5, 0), UP)
    assert nxt == (4, 0)
    assert reward == pytest.approx(world.step_reward)
    assert done is False


def test_step_into_wall_or_obstacle_stays_in_place():
    world = GridWorld()
    assert world.step((5, 0), DOWN)[0] == (5, 0)   # bottom wall
    assert world.step((5, 0), LEFT)[0] == (5, 0)   # left wall
    assert world.step((5, 1), UP)[0] == (5, 1)     # obstacle at (4, 1)
    assert world.step((1, 1), RIGHT)[0] == (1, 1)  # obstacle at (1, 2)


def test_step_into_goal_pays_goal_reward_and_ends():
    world = GridWorld()
    nxt, reward, done = world.step((0, 4), RIGHT)
    assert nxt == world.goal
    assert reward == pytest.approx(world.goal_reward)
    assert done is True
    with pytest.raises(ValueError):
        world.step((0, 4), 7)


def test_unreachable_goal_has_no_shortest_path():
    world = GridWorld(rows=3, cols=3,
                      obstacles=frozenset({(0, 1), (1, 2)}),
                      start=(2, 0), goal=(0, 2))
    assert world.shortest_path_length() is None


def test_qlearning_validates_hyperparameters():
    world = GridWorld()
    with pytest.raises(ValueError):
        QLearningAgent(world, alpha=0.0)
    with pytest.raises(ValueError):
        QLearningAgent(world, gamma=1.5)
    agent = QLearningAgent(world, seed=0)
    with pytest.raises(ValueError):
        agent.train(episodes=0)
    with pytest.raises(ValueError):
        agent.train(epsilon_start=0.1, epsilon_end=0.5)


def test_epsilon_decays_to_floor():
    agent = QLearningAgent(GridWorld(), seed=0)
    result = agent.train(episodes=800)
    assert result.final_epsilon == pytest.approx(0.05)
    assert len(result.episode_returns) == 800
    assert len(result.episode_lengths) == 800


def test_training_is_reproducible_under_same_seed():
    results = []
    for _ in range(2):
        agent = QLearningAgent(GridWorld(), seed=42)
        results.append(agent.train(episodes=300))
    assert results[0].episode_returns == results[1].episode_returns
    assert results[0].successes == results[1].successes


def test_qlearning_reaches_goal_and_policy_is_optimal():
    agent = QLearningAgent(GridWorld(), seed=42)
    result = agent.train(episodes=800)
    assert result.success_rate > 0.9
    path = agent.greedy_rollout()
    assert path[0] == agent.world.start
    assert path[-1] == agent.world.goal
    # Learned policy matches the BFS-optimal length on the default world.
    assert len(path) - 1 == agent.world.shortest_path_length()


def test_policy_improves_with_training():
    untrained = QLearningAgent(GridWorld(), seed=42)
    untrained_path = untrained.greedy_rollout()
    trained = QLearningAgent(GridWorld(), seed=42)
    result = trained.train(episodes=800)
    trained_path = trained.greedy_rollout()
    # Before training the all-zero Q table loops (never reaches the goal);
    # after training it reaches it, and late returns beat early returns.
    assert untrained_path[-1] != untrained.world.goal
    assert trained_path[-1] == trained.world.goal
    assert result.mean_return(last=100) > sum(
        result.episode_returns[:100]) / 100


def test_greedy_rollout_never_enters_obstacles():
    agent = QLearningAgent(GridWorld(), seed=42)
    agent.train(episodes=800)
    for cell in agent.greedy_rollout():
        assert cell not in agent.world.obstacles


def test_policy_grid_symbols_and_text_rendering():
    agent = QLearningAgent(GridWorld(), seed=42)
    agent.train(episodes=800)
    grid = agent.policy_grid()
    assert len(grid) == 6 and all(len(row) == 6 for row in grid)
    assert grid[0][5] == "G"
    assert grid[5][0].startswith("S")
    assert grid[1][2] == "#" and grid[4][1] == "#"
    arrows = {"↑", "→", "↓", "←"}
    assert all(cell in arrows or cell in ("#", "G") or cell.startswith("S")
               for row in grid for cell in row)
    text = agent.render_policy_text()
    assert len(text.splitlines()) == 6
    assert "G" in text and "#" in text


def test_q_values_propagate_from_goal():
    agent = QLearningAgent(GridWorld(), seed=42)
    agent.train(episodes=800)
    # States next to the goal are worth more than the distant start.
    assert agent.best_value((0, 4)) > agent.best_value(agent.world.start)
    assert agent.best_value((0, 4)) > 0.5
