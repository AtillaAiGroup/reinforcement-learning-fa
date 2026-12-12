"""Tiny Persian RTL web UI on the standard-library ``http.server``.

White/orange, right-to-left, no JavaScript and no dependencies: a small
form (seed / steps / episodes), the seeded bandit comparison table with
mean cumulative regret, and the learned Q-learning policy as an HTML
grid.  ``/api/demo`` returns the same numbers as JSON.
"""

from __future__ import annotations

import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .report import (AGENT_LABELS_FA, DEFAULT_EPISODES, DEFAULT_PROBS,
                     DEFAULT_RUNS, DEFAULT_SEED, DEFAULT_STEPS,
                     bandit_experiment, train_gridworld)

_CSS = """
*{box-sizing:border-box}
body{margin:0;font-family:Tahoma,'Segoe UI',sans-serif;background:#fff7ed;color:#1f2937}
header{background:#fff;border-bottom:3px solid #f97316;padding:20px 16px;text-align:center}
header h1{margin:0;color:#ea580c;font-size:24px}
header p{margin:6px 0 0;color:#6b7280;font-size:14px;line-height:1.9}
main{max-width:820px;margin:24px auto;padding:0 16px 40px}
form{display:flex;gap:8px;flex-wrap:wrap;align-items:end}
label{font-size:13px;color:#9a3412;display:flex;flex-direction:column;gap:4px}
input[type=number]{width:120px;padding:10px;border:2px solid #fed7aa;border-radius:10px;
  font:inherit;background:#fff;direction:ltr;text-align:center}
input[type=number]:focus{outline:none;border-color:#f97316}
button{padding:11px 22px;border:0;border-radius:10px;background:#f97316;color:#fff;
  font:inherit;cursor:pointer}
button:hover{background:#ea580c}
.card{background:#fff;border:1px solid #ffedd5;border-radius:12px;padding:16px 18px;
  margin-top:18px;box-shadow:0 1px 4px rgba(249,115,22,.12);overflow-x:auto}
.card h2{margin:0 0 8px;font-size:16px;color:#ea580c}
.card p{line-height:2;margin:6px 0}
table{border-collapse:collapse;width:100%;direction:rtl}
th,td{border:1px solid #ffedd5;padding:8px 10px;text-align:center;font-size:14px}
th{background:#fff7ed;color:#9a3412}
td.num{direction:ltr;font-variant-numeric:tabular-nums}
.grid{border-collapse:separate;border-spacing:4px;width:auto;margin:8px auto;direction:ltr}
.grid td{width:52px;height:52px;border-radius:10px;font-size:20px;background:#fff7ed;
  border:1px solid #fed7aa}
.grid td.obstacle{background:#374151;color:#fff}
.grid td.goal{background:#f97316;color:#fff;font-weight:bold}
.grid td.start{background:#ffedd5;color:#9a3412;font-weight:bold}
.grid td.path{background:#fed7aa}
footer{text-align:center;color:#9ca3af;font-size:13px;padding:0 16px 28px;line-height:1.9}
footer a{color:#ea580c}
"""


def _clamp_int(raw: str | None, default: int, low: int, high: int) -> int:
    try:
        value = int(raw) if raw is not None else default
    except ValueError:
        return default
    return max(low, min(high, value))


def demo_payload(seed: int = DEFAULT_SEED, steps: int = DEFAULT_STEPS,
                 episodes: int = DEFAULT_EPISODES) -> dict:
    """Run the seeded demo once and return everything as plain data."""
    summaries = bandit_experiment(steps=steps, seed=seed)
    agent, result = train_gridworld(episodes=episodes, seed=seed)
    path = agent.greedy_rollout()
    return {
        "seed": seed,
        "bandit": {
            "probs": list(DEFAULT_PROBS),
            "steps": steps,
            "runs": DEFAULT_RUNS,
            "agents": [
                {
                    "name": s.agent_name,
                    "mean_final_regret": round(s.mean_final_regret, 4),
                    "mean_reward": round(s.mean_reward, 4),
                    "mean_best_arm_fraction": round(s.mean_best_arm_fraction, 4),
                }
                for s in summaries
            ],
        },
        "gridworld": {
            "episodes": episodes,
            "successes": result.successes,
            "success_rate": round(result.success_rate, 4),
            "mean_return_last_100": round(result.mean_return(last=100), 4),
            "final_epsilon": round(result.final_epsilon, 4),
            "policy": agent.policy_grid(),
            "greedy_path": [list(cell) for cell in path],
            "greedy_reaches_goal": path[-1] == agent.world.goal,
            "greedy_moves": len(path) - 1,
            "shortest_path": agent.world.shortest_path_length(),
        },
    }


def render_page(seed: int = DEFAULT_SEED, steps: int = DEFAULT_STEPS,
                episodes: int = DEFAULT_EPISODES) -> str:
    """Render the demo page for the given (already clamped) parameters."""
    payload = demo_payload(seed=seed, steps=steps, episodes=episodes)
    rows = "".join(
        "<tr>"
        f"<td>{html.escape(AGENT_LABELS_FA.get(a['name'], a['name']))}</td>"
        f"<td class=\"num\">{a['mean_final_regret']:.2f}</td>"
        f"<td class=\"num\">{a['mean_reward']:.3f}</td>"
        f"<td class=\"num\">{100 * a['mean_best_arm_fraction']:.1f}%</td>"
        "</tr>"
        for a in payload["bandit"]["agents"]
    )
    gw = payload["gridworld"]
    path_cells = {tuple(cell) for cell in gw["greedy_path"]}
    grid_rows = []
    for r, row in enumerate(gw["policy"]):
        cells = []
        for c, symbol in enumerate(row):
            if symbol == "#":
                cls = "obstacle"
            elif symbol == "G":
                cls = "goal"
            elif symbol.startswith("S"):
                cls = "start"
            elif (r, c) in path_cells:
                cls = "path"
            else:
                cls = ""
            cells.append(f'<td class="{cls}">{html.escape(symbol)}</td>')
        grid_rows.append("<tr>" + "".join(cells) + "</tr>")
    grid_html = '<table class="grid">' + "".join(grid_rows) + "</table>"
    reached = (
        f"سیاست حریصانه در {gw['greedy_moves']} حرکت به هدف می‌رسد "
        f"(کوتاه‌ترین مسیر ممکن: {gw['shortest_path']} حرکت)."
        if gw["greedy_reaches_goal"]
        else "سیاست حریصانه در سقف گام‌ها به هدف نمی‌رسد؛ قسمت‌های بیشتری لازم است."
    )
    probs = "، ".join(str(p) for p in DEFAULT_PROBS)
    return f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>یادگیری تقویتی | AtillAI</title><style>{_CSS}</style></head>
<body>
<header><h1>یادگیری تقویتی از صفر</h1>
<p>راهزن چنددسته (اپسیلون-حریصانه، UCB1، نمونه‌برداری تامپسون) و یادگیری Q
روی شبکهٔ مانع‌دار — همه با بذر ثابت و قابل بازتولید، بدون هیچ وابستگی.</p></header>
<main>
<form method="get" action="/">
<label>بذر (seed)<input type="number" name="seed" value="{seed}"></label>
<label>گام‌های راهزن<input type="number" name="steps" value="{steps}" min="50" max="2000"></label>
<label>قسمت‌های آموزش Q<input type="number" name="episodes" value="{episodes}" min="50" max="3000"></label>
<button type="submit">اجرا کن</button>
</form>
<section class="card"><h2>راهزن چنددسته و پشیمانی تجمعی</h2>
<p>میانگین واقعی پنج دسته: {probs} (بهترین دسته آخرین است).
{DEFAULT_RUNS} اجرای بذردار × {steps} گام؛ «پشیمانی» یعنی پشیمانی موردانتظار
(اختلاف میانگین بهترین دسته با دستهٔ انتخاب‌شده)، میانگین‌گرفته روی اجراها.</p>
<table><tr><th>عامل</th><th>میانگین پشیمانی نهایی</th><th>میانگین پاداش</th>
<th>سهم بهترین دسته</th></tr>{rows}</table></section>
<section class="card"><h2>یادگیری Q روی شبکهٔ ۶×۶</h2>
<p>در {gw['successes']} قسمت از {episodes} قسمت آموزشی به هدف رسید
({100 * gw['success_rate']:.1f}٪)؛ میانگین بازگشت ۱۰۰ قسمت آخر:
<span dir="ltr">{gw['mean_return_last_100']:.3f}</span>. {reached}
خانه‌های تیره مانع‌اند، نارنجی هدف (G) و خانهٔ شروع با S مشخص است؛
مسیر حریصانه پررنگ‌تر دیده می‌شود.</p>
{grid_html}</section>
</main>
<footer>این یک دموی آموزشی با پیاده‌سازی‌های کلاسیک و شفاف است؛ سامانه‌های
تولیدی یادگیری تقویتی آتیلا با چارچوب‌های تثبیت‌شده ساخته می‌شوند.<br>
نسخهٔ تولیدی: <a href="https://atillai.ir">atillai.ir</a></footer>
</body></html>"""


def make_handler() -> type[BaseHTTPRequestHandler]:
    """Build a request-handler class (stateless: parameters come from URL)."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            seed = _clamp_int(query.get("seed", [None])[0], DEFAULT_SEED,
                              -1_000_000, 1_000_000)
            steps = _clamp_int(query.get("steps", [None])[0], DEFAULT_STEPS,
                               50, 2000)
            episodes = _clamp_int(query.get("episodes", [None])[0],
                                  DEFAULT_EPISODES, 50, 3000)
            if parsed.path == "/":
                body = render_page(seed, steps, episodes).encode("utf-8")
                self._send(body, "text/html; charset=utf-8")
            elif parsed.path == "/api/demo":
                payload = demo_payload(seed, steps, episodes)
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send(body, "application/json; charset=utf-8")
            elif parsed.path == "/health":
                self._send(b'{"status": "ok"}', "application/json")
            else:
                self.send_error(404)

        def _send(self, body: bytes, content_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:  # keep the console clean
            pass

    return Handler


def make_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler())


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Serve the web UI until interrupted (Ctrl+C)."""
    server = make_server(host, port)
    print(f"Serving on http://{host}:{server.server_address[1]}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
