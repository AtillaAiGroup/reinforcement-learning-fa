# Reinforcement Learning FA — یادگیری تقویتی از صفر

![Seeded demo output: bandit cumulative-regret curves and learned Q-learning policy](docs/assets/results.svg)

![Architecture: agent-environment loop, bandits and tabular Q-learning](docs/assets/architecture.svg)

**راهزن چنددسته (اپسیلون-حریصانه، UCB1، نمونه‌برداری تامپسون با پسین
Beta) همراه با تحلیل پشیمانی تجمعی، و یادگیری Q جدولی روی شبکهٔ
مانع‌دار — همه از صفر، با بذر ثابت و قابل بازتولید، بدون هیچ وابستگی.**

*Multi-armed bandits (epsilon-greedy, UCB1, Thompson sampling with Beta
posteriors) with cumulative-regret analysis, plus tabular Q-learning on
an obstacle gridworld — from scratch, seeded and reproducible, zero
dependencies.*

[![CI](https://github.com/AtillaAiGroup/reinforcement-learning-fa/actions/workflows/ci.yml/badge.svg)](https://github.com/AtillaAiGroup/reinforcement-learning-fa/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![AtillAI](https://img.shields.io/badge/by-AtillAI-orange)](https://atillai.ir)

---

## فارسی

### دامنهٔ صادقانهٔ این دمو

این مخزن یک **پیاده‌سازی آموزشی** است، نه سامانهٔ تولیدی:

- الگوریتم‌ها کلاسیک و جدولی‌اند: راهزن برنولی و یادگیری Q روی شبکهٔ
  ۶×۶. شبکهٔ عصبی، تقریب تابع و محیط‌های واقعی در این دمو نیست.
- همهٔ عددهای این README **خروجی واقعی** اجرای بذردار همین کدند
  (`atillai-rl demo` با بذر ۴۲) و با همان دستور دقیقاً بازتولید می‌شوند؛
  هیچ عددی دستی نوشته نشده است.
- «پشیمانی» یعنی **پشیمانی موردانتظار** (pseudo-regret): در هر گام
  اختلاف میانگین واقعی بهترین دسته با دستهٔ انتخاب‌شده شمرده می‌شود،
  نه شانس قرعهٔ برنولی همان گام. این سنجهٔ استاندارد و کم‌نوسانِ مقایسهٔ
  الگوریتم‌های راهزن است.
- سامانه‌های تولیدی یادگیری تقویتی آتیلا با چارچوب‌های تثبیت‌شده ساخته
  می‌شوند: **[atillai.ir](https://atillai.ir)**

### چطور کار می‌کند؟

1. **محیط راهزن** (`bandits.py`): هر دسته با احتمال ثابت خود پاداش ۱
   می‌دهد وگرنه ۰. چهار عامل با هم مقایسه می‌شوند: تصادفی (خط مبنا)،
   اپسیلون-حریصانه با ε=0.1، ‏UCB1 با امتیاز
   `mean + sqrt(2 ln t / n)` (دستهٔ امتحان‌نشده امتیاز بی‌نهایت می‌گیرد
   و اول امتحان می‌شود) و نمونه‌برداری تامپسون با پیشین Beta(1,1) برای
   هر دسته — پس از s موفقیت و f شکست، پسین دقیقاً Beta(1+s, 1+f) است،
   چون پیشین Beta با درست‌نمایی برنولی مزدوج است.
2. **تحلیل پشیمانی**: هر عامل در ۲۰ اجرای بذردار × ۱۰۰۰ گام سنجیده
   می‌شود؛ همهٔ عامل‌ها با بذر یکسان با جریان یکسانی از اعداد تصادفی
   محیط روبه‌رو می‌شوند (اعداد تصادفی مشترک) تا مقایسه منصفانه باشد.
3. **یادگیری Q** (`gridworld.py`): شبکهٔ ۶×۶ با ۴ مانع، شروع از پایینِ
   چپ و هدف در بالای راست؛ هر حرکت ‎−0.04‎ و رسیدن به هدف ‎+1‎ می‌دهد و
   برخورد با دیوار/مانع یعنی ماندن در همان خانه. آموزش اپسیلون-حریصانه
   با α=0.1 و γ=0.95 و کاهش نمایی اپسیلون از ۱٫۰ تا ۰٫۰۵ در ۸۰۰ قسمت؛
   سیاست حریصانهٔ آموخته‌شده به‌صورت شبکهٔ پیکان‌ها چاپ می‌شود و طول
   مسیرش با کوتاه‌ترین مسیر ممکن (جست‌وجوی اول‌سطح، BFS) مقایسه
   می‌شود.

### نصب و اجرا

پایتون ۳٫۱۰+ و **بدون هیچ وابستگی اجرایی**:

```bash
git clone https://github.com/AtillaAiGroup/reinforcement-learning-fa.git
cd reinforcement-learning-fa
pip install -e .          # دستور atillai-rl را نصب می‌کند
# یا بدون نصب:
PYTHONPATH=src python -m reinforcement_learning_fa demo
```

### مثال (خروجی واقعی `atillai-rl demo`، بذر ۴۲)

```text
Bernoulli bandit, arm means [0.1, 0.3, 0.5, 0.7, 0.9] (best arm #4, mean 0.90)
20 seeded runs x 1000 steps each; regret = expected (pseudo) regret

agent             mean regret  mean reward  best-arm %
------------------------------------------------------
random                 399.95        0.502       20.1%
epsilon-greedy          59.67        0.836       82.9%
ucb1                    71.55        0.828       78.8%
thompson                13.05        0.885       96.5%
```

نکتهٔ صادقانه: در این نمونهٔ خاص اپسیلون-حریصانه از UCB1 بهتر شده، چون
ثابت اکتشاف UCB1 ‏(√2) محافظه‌کارانه است و دیرتر از اکتشاف دست می‌کشد؛
تامپسون با پشیمانی ۱۳٫۰۵ در برابر ۳۹۹٫۹۵ خط مبنای تصادفی، با فاصله
بهترین است و ۹۶٫۵٪ گام‌ها را روی بهترین دسته می‌گذراند.

```text
Gridworld 6x6, obstacles [(1, 2), (2, 2), (3, 4), (4, 1)], start (5, 0), goal (0, 5)
Q-learning: 800 episodes, alpha=0.1, gamma=0.95, epsilon 1.0 -> 0.050
Reached goal in 795/800 training episodes (99.4%)
Mean episode return: 0.285 overall, 0.614 over the last 100 episodes

Learned greedy policy (S=start, G=goal, #=obstacle):
 →  →  →  →  →  G
 →  ↑  #  ↑  ↑  ↑
 →  ↑  #  ↑  ↑  ↑
 ↑  →  →  ↑  #  ↑
 ↑  #  ↑  ↑  →  ↑
S↑  →  ↑  ↑  ↑  ↑

Greedy rollout reaches the goal in 10 moves (shortest possible: 10).
```

یعنی سیاست آموخته‌شده **بهینه** است: مسیر حریصانه دقیقاً هم‌طول
کوتاه‌ترین مسیر ممکن (BFS) است.

### دستورها

| دستور | کار |
|---|---|
| `atillai-rl demo` | هر دو آزمایش با پیش‌فرض‌های README (`--seed`) |
| `atillai-rl bandits` | مقایسهٔ عامل‌ها (`--probs 0.2,0.8 --steps --runs --seed`) |
| `atillai-rl gridworld` | آموزش یادگیری Q و چاپ سیاست (`--episodes --seed`) |
| `atillai-rl serve` | رابط وب فارسی راست‌چین روی `http://127.0.0.1:8000` |

رابط وب فقط با `http.server` کتابخانهٔ استاندارد ساخته شده (سفید/نارنجی،
راست‌چین، بدون جاوااسکریپت): جدول پشیمانی و شبکهٔ سیاست را با بذر/گام/
قسمتِ قابل تنظیم نشان می‌دهد و `/api/demo` همان عددها را JSON
برمی‌گرداند.

### استفاده به‌عنوان کتابخانه

```python
from reinforcement_learning_fa import GridWorld, QLearningAgent, run_experiment

for s in run_experiment((0.1, 0.3, 0.5, 0.7, 0.9), steps=1000,
                        seeds=range(42, 62)):
    print(s.agent_name, round(s.mean_final_regret, 2))
# random 399.95 / epsilon-greedy 59.67 / ucb1 71.55 / thompson 13.05

agent = QLearningAgent(GridWorld(), seed=42)
agent.train(episodes=800)
print(agent.render_policy_text())
print(len(agent.greedy_rollout()) - 1)   # 10 = BFS-optimal
```

نمونهٔ آماده: `examples/quickstart.py`.

### آزمون‌ها

```bash
pip install -e ".[dev]"
python -m pytest -q
```

۴۰ آزمون: منطق انتخاب UCB (امتیاز بی‌نهایت دستهٔ امتحان‌نشده، فرمول دقیق
پاداش اکتشاف)، به‌روزرسانی دقیق پسین Beta در تامپسون، کمتر بودن پشیمانی
هر سه عامل هوشمند از یک‌چهارم خط مبنای تصادفی در شبیه‌سازی بذردار،
رسیدن یادگیری Q به هدف با مسیر بهینه، بهبود سیاست با آموزش،
بازتولیدپذیری کامل با بذر یکسان، CLI و رابط وب.

### نسخهٔ تولیدی

این دمو اسکلت شفافِ ایده‌هاست. سامانه‌های تولیدی آتیلا — عامل‌های
یادگیری تقویتی و تصمیم‌گیری ترتیبی برای مسئله‌های واقعی سازمانی، با
چارچوب‌های تثبیت‌شده و ارزیابی میدانی — در
**[atillai.ir](https://atillai.ir)** ارائه می‌شوند.

---

## English

### Honest scope

This repository is an **educational implementation**, not a production
system:

- The algorithms are classic and tabular: a Bernoulli bandit and
  Q-learning on a 6×6 grid. No neural networks, function approximation
  or real-world environments.
- Every number in this README is the **real output** of the seeded code
  (`atillai-rl demo`, seed 42) and reproduces exactly with that command;
  nothing is hand-written.
- "Regret" is **expected (pseudo) regret**: each step charges
  `best mean − chosen arm's mean`, not the luck of that step's Bernoulli
  draw — the standard low-variance yardstick for bandit algorithms.
- AtillAI's production reinforcement-learning systems are built with
  established frameworks: **[atillai.ir](https://atillai.ir)**

### How it works

1. **Bandit environment** (`bandits.py`): each arm pays 1 with its fixed
   probability, else 0. Four agents are compared: uniform random (the
   baseline), epsilon-greedy (ε=0.1), UCB1 with score
   `mean + sqrt(2 ln t / n)` (untried arms score +∞ and go first), and
   Thompson sampling with a Beta(1, 1) prior per arm — after s successes
   and f failures the posterior is exactly Beta(1+s, 1+f), since the
   Beta prior is conjugate to the Bernoulli likelihood.
2. **Regret analysis**: each agent is measured over 20 seeded runs ×
   1,000 steps; with the same seed every agent faces the same stream of
   environment uniforms (common random numbers), so the comparison is
   fair.
3. **Q-learning** (`gridworld.py`): a 6×6 grid with 4 obstacles, start
   bottom-left, goal top-right; each move costs −0.04, reaching the goal
   pays +1, and bumping a wall/obstacle means staying in place.
   Epsilon-greedy training with α=0.1, γ=0.95 and exponential epsilon
   decay 1.0 → 0.05 over 800 episodes; the learned greedy policy is
   printed as an arrow grid and its path length is checked against the
   BFS-shortest possible path.

### Install and usage

Python 3.10+, **zero runtime dependencies**:

```bash
git clone https://github.com/AtillaAiGroup/reinforcement-learning-fa.git
cd reinforcement-learning-fa
pip install -e .          # installs the atillai-rl command
atillai-rl demo           # bandits + gridworld, seed 42
atillai-rl bandits --probs 0.2,0.8 --steps 500 --runs 10
atillai-rl gridworld --episodes 800
atillai-rl serve          # RTL web UI on http://127.0.0.1:8000
```

Demo result (seed 42): mean final regret over 20 runs × 1,000 steps is
**399.95** for random, **59.67** for epsilon-greedy, **71.55** for UCB1
and **13.05** for Thompson sampling (96.5% of pulls on the best arm).
Honestly noted: epsilon-greedy beats UCB1 on this instance because
UCB1's √2 exploration constant is conservative and keeps exploring
longer. Q-learning reaches the goal in 795/800 training episodes and
the learned greedy policy is **optimal** — 10 moves, exactly the
BFS-shortest path.

The web UI is stdlib `http.server` only (white/orange, RTL, no
JavaScript): it shows the regret table and the policy grid with
adjustable seed/steps/episodes, and `/api/demo` returns the same
numbers as JSON.

### Tests

```bash
pip install -e ".[dev]"
python -m pytest -q
```

40 tests covering UCB selection logic (infinite score for untried arms,
the exact exploration-bonus formula), Thompson's exact Beta posterior
update, all three smart agents beating a quarter of the random
baseline's regret on seeded simulations, Q-learning reaching the goal
with an optimal path, policy improvement with training, full
reproducibility under a fixed seed, the CLI and the web UI.

### Production

This demo is the transparent skeleton of the ideas. AtillAI's production
systems — reinforcement-learning agents and sequential decision-making
for real organisational problems, built on established frameworks with
field evaluation — are at **[atillai.ir](https://atillai.ir)**.

## شکل‌ها | Figures

شکل‌های بالای این صفحه خروجی واقعی اجرای بذردار دمو (بذر ۴۲) هستند و با `python scripts/make_figures.py` (فقط کتابخانهٔ استاندارد) دقیقاً بازتولید می‌شوند.

The figures at the top are the real seeded demo output (seed 42), reproduced exactly by `python scripts/make_figures.py` (stdlib only).

## License

[MIT](LICENSE) © AtillAI (atillai.ir)
