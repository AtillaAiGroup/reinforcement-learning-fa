"""CLI subcommands and the Persian RTL web UI."""

import json
import threading
import urllib.request

import pytest

from reinforcement_learning_fa.cli import main
from reinforcement_learning_fa.web import demo_payload, make_server, render_page


def test_cli_bandits(capsys):
    assert main(["bandits", "--steps", "200", "--runs", "3"]) == 0
    out = capsys.readouterr().out
    assert "mean regret" in out
    for name in ("random", "epsilon-greedy", "ucb1", "thompson"):
        assert name in out


def test_cli_bandits_custom_probs(capsys):
    assert main(["bandits", "--probs", "0.2,0.8", "--steps", "100",
                 "--runs", "2"]) == 0
    assert "best arm #1" in capsys.readouterr().out


def test_cli_bandits_rejects_bad_probs():
    with pytest.raises(SystemExit):
        main(["bandits", "--probs", "0.2,1.8"])
    with pytest.raises(SystemExit):
        main(["bandits", "--probs", "abc"])


def test_cli_gridworld(capsys):
    assert main(["gridworld", "--episodes", "800"]) == 0
    out = capsys.readouterr().out
    assert "Learned greedy policy" in out
    assert "reaches the goal in 10 moves" in out
    assert "G" in out and "#" in out


def test_cli_demo_is_deterministic(capsys):
    assert main(["demo"]) == 0
    first = capsys.readouterr().out
    assert main(["demo"]) == 0
    second = capsys.readouterr().out
    assert first == second
    assert "thompson" in first
    assert "atillai.ir" in first


def test_demo_payload_structure_and_numbers():
    payload = demo_payload()
    agents = {a["name"]: a for a in payload["bandit"]["agents"]}
    assert agents["thompson"]["mean_final_regret"] < \
        agents["random"]["mean_final_regret"]
    gw = payload["gridworld"]
    assert gw["greedy_reaches_goal"] is True
    assert gw["greedy_moves"] == gw["shortest_path"] == 10
    assert gw["success_rate"] > 0.9
    json.dumps(payload)  # JSON-serialisable


def test_render_page_is_persian_rtl_with_results():
    page = render_page()
    assert 'lang="fa"' in page and 'dir="rtl"' in page
    assert "یادگیری تقویتی" in page
    assert "تامپسون" in page
    assert 'class="grid"' in page
    assert "atillai.ir" in page
    # Real demo numbers are on the page (Thompson mean regret, 2 dp).
    payload = demo_payload()
    thompson = next(a for a in payload["bandit"]["agents"]
                    if a["name"] == "thompson")
    assert f"{thompson['mean_final_regret']:.2f}" in page


@pytest.fixture()
def server():
    srv = make_server(port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_web_endpoints(server):
    with urllib.request.urlopen(server + "/health", timeout=10) as resp:
        assert json.loads(resp.read()) == {"status": "ok"}
    with urllib.request.urlopen(server + "/", timeout=30) as resp:
        assert resp.status == 200
        assert "یادگیری تقویتی" in resp.read().decode("utf-8")
    with urllib.request.urlopen(
            server + "/api/demo?seed=42&steps=200&episodes=200",
            timeout=30) as resp:
        payload = json.loads(resp.read())
    assert payload["seed"] == 42
    assert payload["bandit"]["steps"] == 200
    assert payload["gridworld"]["episodes"] == 200


def test_web_clamps_out_of_range_parameters(server):
    with urllib.request.urlopen(
            server + "/api/demo?steps=999999&episodes=-5", timeout=60) as resp:
        payload = json.loads(resp.read())
    assert payload["bandit"]["steps"] == 2000
    assert payload["gridworld"]["episodes"] == 50
