"""Bandit agents, regret accounting, seeded reproducibility."""

import math
import random

import pytest

from reinforcement_learning_fa.bandits import (
    BernoulliBandit,
    EpsilonGreedyAgent,
    RandomAgent,
    ThompsonSamplingAgent,
    UCB1Agent,
    run_experiment,
    run_simulation,
)

PROBS = (0.1, 0.3, 0.5, 0.7, 0.9)


def test_bandit_rejects_invalid_probs():
    with pytest.raises(ValueError):
        BernoulliBandit([])
    with pytest.raises(ValueError):
        BernoulliBandit([0.5, 1.5])
    with pytest.raises(ValueError):
        BernoulliBandit([-0.1])


def test_bandit_best_arm_and_regret():
    bandit = BernoulliBandit(PROBS)
    assert bandit.best_arm == 4
    assert bandit.best_mean == pytest.approx(0.9)
    assert bandit.regret_of(4) == pytest.approx(0.0)
    assert bandit.regret_of(0) == pytest.approx(0.8)


def test_bandit_pull_is_bernoulli_and_seeded():
    bandit = BernoulliBandit([1.0, 0.0])
    rng = random.Random(0)
    assert [bandit.pull(0, rng) for _ in range(5)] == [1] * 5
    assert [bandit.pull(1, rng) for _ in range(5)] == [0] * 5
    with pytest.raises(IndexError):
        bandit.pull(2, rng)


def test_incremental_mean_update():
    agent = RandomAgent(2, seed=0)
    for reward in (1, 0, 1, 1):
        agent.update(0, reward)
    assert agent.counts == [4, 0]
    assert agent.means[0] == pytest.approx(0.75)
    assert agent.total_pulls == 4


def test_epsilon_greedy_tries_each_arm_first():
    agent = EpsilonGreedyAgent(4, epsilon=0.0, seed=0)
    seen = []
    for _ in range(4):
        arm = agent.select_arm()
        seen.append(arm)
        agent.update(arm, 0)
    assert sorted(seen) == [0, 1, 2, 3]


def test_epsilon_zero_exploits_best_empirical_arm():
    agent = EpsilonGreedyAgent(3, epsilon=0.0, seed=0)
    for arm, reward in ((0, 0), (1, 1), (2, 0)):
        agent.update(arm, reward)
    assert agent.select_arm() == 1


def test_epsilon_one_explores_uniformly():
    agent = EpsilonGreedyAgent(3, epsilon=1.0, seed=1)
    for arm in range(3):
        agent.update(arm, 1)
    picks = {agent.select_arm() for _ in range(60)}
    assert picks == {0, 1, 2}
    with pytest.raises(ValueError):
        EpsilonGreedyAgent(3, epsilon=1.5)


def test_ucb_untried_arms_score_infinity_and_go_first():
    agent = UCB1Agent(3, seed=0)
    assert agent.ucb_scores() == [math.inf] * 3
    agent.update(0, 1)
    scores = agent.ucb_scores()
    assert math.isfinite(scores[0])
    assert scores[1] == scores[2] == math.inf
    assert agent.select_arm() in (1, 2)


def test_ucb_bonus_shrinks_with_pulls_and_grows_with_time():
    agent = UCB1Agent(2, seed=0)
    for _ in range(10):
        agent.update(0, 1)  # mean 1.0, pulled often
    agent.update(1, 1)      # mean 1.0, pulled once -> larger bonus
    scores = agent.ucb_scores()
    assert scores[1] > scores[0] > 1.0
    # Exact UCB1 formula with the default sqrt(2) constant.
    expected = 1.0 + math.sqrt(2.0) * math.sqrt(math.log(11) / 1)
    assert scores[1] == pytest.approx(expected)
    assert agent.select_arm() == 1


def test_ucb_prefers_higher_mean_when_counts_equal():
    agent = UCB1Agent(2, seed=0)
    for _ in range(5):
        agent.update(0, 0)
        agent.update(1, 1)
    assert agent.select_arm() == 1
    with pytest.raises(ValueError):
        UCB1Agent(2, exploration=0.0)


def test_thompson_posterior_update_is_exact_beta():
    agent = ThompsonSamplingAgent(2, seed=0)
    assert agent.alpha == [1.0, 1.0]
    assert agent.beta == [1.0, 1.0]
    for reward in (1, 1, 0, 1):
        agent.update(0, reward)
    agent.update(1, 0)
    assert agent.alpha == [4.0, 1.0]   # 1 + successes
    assert agent.beta == [2.0, 2.0]    # 1 + failures
    assert agent.posterior_means()[0] == pytest.approx(4 / 6)
    assert agent.posterior_means()[1] == pytest.approx(1 / 3)


def test_thompson_concentrates_on_clearly_best_arm():
    agent = ThompsonSamplingAgent(2, seed=3)
    for _ in range(50):
        agent.update(0, 0)
        agent.update(1, 1)
    picks = [agent.select_arm() for _ in range(100)]
    assert picks.count(1) >= 99


def test_simulation_regret_accounting():
    bandit = BernoulliBandit([0.0, 1.0])
    agent = EpsilonGreedyAgent(2, epsilon=0.0, seed=0)
    result = run_simulation(bandit, agent, steps=10, seed=0)
    # Arm 0 tried once (regret 1.0), arm 1 thereafter (regret 0).
    assert result.pulls == [1, 9]
    assert result.final_regret == pytest.approx(1.0)
    assert result.cumulative_regret == sorted(result.cumulative_regret)
    assert result.regret_at(1) == pytest.approx(1.0)
    assert result.best_arm_fraction(1) == pytest.approx(0.9)
    with pytest.raises(ValueError):
        run_simulation(bandit, agent, steps=0)


def test_simulation_is_reproducible_under_same_seed():
    bandit = BernoulliBandit(PROBS)
    first = run_simulation(bandit, ThompsonSamplingAgent(5, seed=7),
                           steps=300, seed=99)
    second = run_simulation(bandit, ThompsonSamplingAgent(5, seed=7),
                            steps=300, seed=99)
    assert first.cumulative_regret == second.cumulative_regret
    assert first.pulls == second.pulls
    assert first.total_reward == second.total_reward


def test_experiment_is_reproducible_and_ordered():
    summaries_a = run_experiment(PROBS, steps=200, seeds=range(5))
    summaries_b = run_experiment(PROBS, steps=200, seeds=range(5))
    assert [s.agent_name for s in summaries_a] == [
        "random", "epsilon-greedy", "ucb1", "thompson"]
    for a, b in zip(summaries_a, summaries_b):
        assert a.mean_final_regret == b.mean_final_regret
        assert a.mean_regret_curve == b.mean_regret_curve
        assert len(a.mean_regret_curve) == 200


def test_smart_agents_beat_random_baseline_on_regret():
    summaries = {s.agent_name: s
                 for s in run_experiment(PROBS, steps=1000, seeds=range(20))}
    random_regret = summaries["random"].mean_final_regret
    for name in ("epsilon-greedy", "ucb1", "thompson"):
        assert summaries[name].mean_final_regret < random_regret / 4
        assert summaries[name].mean_best_arm_fraction > 0.7
    # Thompson sampling is the strongest of the three on this instance.
    assert (summaries["thompson"].mean_final_regret
            < summaries["ucb1"].mean_final_regret)
    assert summaries["random"].mean_best_arm_fraction == pytest.approx(
        0.2, abs=0.05)


def test_regret_curve_is_monotone_and_matches_final():
    (summary,) = run_experiment(PROBS, steps=300, seeds=range(3),
                                agent_names=["ucb1"])
    curve = summary.mean_regret_curve
    assert curve == sorted(curve)
    assert curve[-1] == pytest.approx(summary.mean_final_regret)
