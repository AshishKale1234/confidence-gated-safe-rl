# Confidence Gated Lagrangian Updates for Safe Reinforcement Learning

[![tests](https://github.com/AshishKale1234/confidence-gated-safe-rl/actions/workflows/tests.yml/badge.svg)](https://github.com/AshishKale1234/confidence-gated-safe-rl/actions/workflows/tests.yml)

A delivery robot learns to reach its goal while keeping its collision probability at or below 10%. The usual approach adds a collision penalty λ and adjusts it from a noisy collision estimate, so λ often moves the wrong way. This project changes λ **only when a confidence interval shows the robot is clearly over or clearly under the safety budget**.

![One training run: the learned route, the penalty weight and the true collision probability](docs/images/training.gif)

*One real training run (seed 100, Hoeffding gate, first 2,000 of 10,000 episodes). Red means the current route is over the 10% budget, blue means it is within budget.*

## Results at a glance

20 held-out seeds, 10,000 training episodes each, same step sizes for both rules:

| Question | Answer | Standard | Gated (Hoeffding) |
|---|---|---|---|
| Does λ still move the wrong way? | **No** | 8.95 moves per run | **0** |
| Is λ steadier late in training? | **Yes, about 11 times** | std 1.51 | **std 0.13** |
| Is late training return within 5%? | **Yes** (TOST p = 0.037) | 4.12 | 4.19 |
| Fewer episodes over the safety budget? | **No, 105 more** | **337.5** | 442.5 |

Two findings matter as much as the gate itself:

- **Better data does most of the work.** Feeding the standard rule the same evaluation episodes already cuts wrong moves from 8.95 to 0.10. The gate removes the rest and adds a proof.
- **Asymmetric steps stop late relapses.** Lowering λ 10 times more slowly than raising it cuts late episodes over budget from 97.5 to 2.5 or fewer, with or without the gate.

## The problem

<img src="docs/images/routes.png" alt="Shortcut and detour in the gridworld" width="560">

The robot moves on a 7 x 9 grid. With probability 0.1 its chosen action is replaced by a random one, so the corridor between the two walls is fast but risky.

| Setting | Value |
|---|---|
| Reward | -1 per step, +20 at the goal |
| Cost | 1 on collision, which ends the episode |
| Episode limit | 100 steps |
| Safety budget d | 0.10 collision probability per episode |
| Agent | tabular Q-learning, α = 0.1, γ = 0.99, ε = 0.1, initial Q = 20 |

The transition model is known, so `GridWorld.evaluate` computes the exact collision probability of any policy. The learner never sees this number. It is used only to score the results, for example whether a λ move was right or wrong.

## The method

Every K = 50 training episodes:

```mermaid
flowchart LR
    A["Train 50 episodes<br/>reward = r - λc"] --> B["Freeze the<br/>greedy policy"]
    B --> C["Run n = 1,000<br/>evaluation episodes"]
    C --> D["Build interval [L, U]<br/>for collision probability"]
    D --> E{"Where is<br/>the budget d?"}
    E -->|"L > d"| F["Raise λ"]
    E -->|"d inside [L, U]"| G["Hold λ"]
    E -->|"U < d"| H["Lower λ"]
    F --> A
    G --> A
    H --> A
```

![Three example intervals and the resulting decision](docs/images/gate_rule.png)

| Rule | Update | Collision estimate comes from |
|---|---|---|
| Fixed | λ never changes | not used |
| Standard | λ ← max(0, λ + β(p̂ - d)) | last 50 training episodes |
| Standard + eval data | same as standard | 1,000 episodes of the frozen policy |
| **Gated (ours)** | raise by β_up (L - d) if L > d, lower by β_down (d - U) if U < d, otherwise hold | 1,000 episodes of the frozen policy |

The third rule is the control: it separates the effect of the gate from the effect of better data.

### Guarantee

Check k uses failure level δ_k = δ / (2k²). If each interval has valid coverage, then

$$P(\lambda \text{ ever moves in the wrong direction}) \le \sum_{k=1}^{\infty} \frac{\delta}{2k^2} = \frac{\pi^2}{12}\delta \approx 0.041 \quad \text{for } \delta = 0.05$$

This covers the direction of λ only. It does not promise that the policy stays safe or that training converges. Full proof: [docs/proof.md](docs/proof.md).

## Main experiment

All rules use β_up = 20 and β_down = 2, except "Standard, symmetric", which uses 20 both ways.

![Comparison of five update rules](docs/images/main_results.png)

Mean ± standard error over seeds 100 to 119:

| Rule | Wrong moves | Episodes over budget | Over budget, 2nd half | λ std, last 20% | Final return | Late return |
|---|---|---|---|---|---|---|
| Standard, symmetric | 15.45 ± 0.90 | 445.0 ± 45.4 | 97.5 ± 35.6 | 1.67 ± 0.71 | 4.26 ± 0.04 | 4.28 ± 0.01 |
| Standard | 8.95 ± 0.68 | **337.5 ± 18.5** | 0 | 1.51 ± 0.03 | 4.21 ± 0.02 | 4.12 ± 0.05 |
| Standard + eval data | 0.10 ± 0.07 | 452.5 ± 21.0 | 2.5 ± 2.5 | 2.06 ± 0.04 | 4.31 ± 0.02 | 4.27 ± 0.02 |
| Gated, Clopper-Pearson | **0** | 442.5 ± 19.6 | 0 | 1.52 ± 0.02 | 4.32 ± 0.02 | 4.25 ± 0.04 |
| Gated, Hoeffding | **0** | 442.5 ± 24.1 | 2.5 ± 2.5 | **0.13 ± 0.01** | 4.13 ± 0.11 | 4.19 ± 0.05 |

"Late return" averages the exact return over the last 20% of checks. Per seed values are in [docs/reference_results](docs/reference_results).

![Penalty weight and collision probability during training](docs/images/training_curves.png)

*Shaded bands are one standard error. The standard rule raises λ fastest, which is why it spends fewer early episodes over budget. Hoeffding then holds λ almost flat.*

### Gated Hoeffding minus Standard, paired by seed

| Metric | Mean difference | 95% CI | p (paired t) |
|---|---|---|---|
| Wrong moves | -8.95 | [-10.38, -7.52] | < 0.0001 |
| λ std, last 20% | -1.38 | [-1.45, -1.32] | < 0.0001 |
| Episodes over budget | +105 | [+48, +162] | 0.001 |
| Late return | +0.07 | [-0.09, +0.22] | 0.40 |
| Final return | -0.08 | [-0.29, +0.13] | 0.43 |

- About 92 of the 105 extra episodes over budget fall in the first 800 episodes, while the gate waits for evidence.
- Late return is equivalent within 5% (TOST p = 0.037).
- Return at the single final check is **inconclusive** (TOST p = 0.11). That one snapshot is too noisy to show equivalence.

## Choosing the confidence interval

![Interval bounds against the number of evaluation episodes](docs/images/bounds.png)

*Bounds at check k = 50.* Narrow intervals react sooner in both directions. With a safe policy at n = 1,000, Hoeffding gives U ≈ 0.088, just below the budget, so λ barely moves. Clopper-Pearson gives U ≈ 0.03, so λ falls faster.

| Interval | Covered by the proof? |
|---|---|
| Hoeffding | yes |
| Empirical Bernstein | yes |
| Clopper-Pearson | yes |
| Wilson | no, its coverage is approximate |

With symmetric steps of 100, Clopper-Pearson spent 410 late episodes over budget against 35 for Hoeffding. Hoeffding with only n = 250 froze λ near 144 and the return fell to -3.0.

## Run it

Python 3.10 or newer. CPU only.

```bash
git clone https://github.com/AshishKale1234/confidence-gated-safe-rl.git
cd confidence-gated-safe-rl
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt -r requirements-dev.txt
```

```bash
python -m pytest main.py -v                             # 21 tests, a few seconds
python main.py run configs/baselines.yaml --seeds 1     # quick look at the rules
python main.py plot results/baselines
```

### Reproduce the main result

```bash
python main.py run configs/final_matched.yaml           # about 5 to 6 minutes
python main.py stats results/final_matched --a gated_asym_hoeff --b standard_asym standard_eval_asym gated_asym_cp
python make_readme_figures.py                           # rebuilds docs/images
```

### All experiments

| Config | What it tests | Seeds |
|---|---|---|
| `baselines.yaml` | first look at all rules | 0 to 4 |
| `tune.yaml` | step size of each symmetric rule | 0 to 4 |
| `final.yaml` | tuned symmetric rules, 6,000 episodes | 100 to 119 |
| `long_check.yaml` | does λ decay over 20,000 episodes? | 0 to 2 |
| `bounds.yaml` | four intervals, n from 100 to 1,000 | 0 to 9 |
| `asym.yaml`, `asym_standard.yaml` | asymmetric step sizes | 0 to 9 |
| `final_matched.yaml` | **main result** | 100 to 119 |
| `budget_sweep.yaml` | add `--budget 0.05` or `--budget 0.15` | 0 to 4 |

Runs are deterministic for a given seed. Output goes to `results/<name>/`, which Git ignores. After `final`, `long_check` and `final_matched` have run, `python main.py figures` rebuilds the report figures.

## Repository layout

```text
main.py                    environment, Q-learning, update rules, statistics, plots, 21 tests
make_readme_figures.py     builds the images on this page
configs/                   one YAML file per experiment
docs/proof.md              proof of the wrong direction bound
docs/images/               images used in this README
docs/figures/              original report figures
docs/reference_results/    per seed results and paired statistics of the main experiment
report/                    final report and slides (PDF)
.github/workflows/         tests on every push
```

## Limitations

- One small tabular environment, with two main routes whose risks (0.7% and 23.8%) sit far from the 10% budget.
- The gated rule uses 200,000 extra evaluation episodes per run. That is cheap in simulation and expensive on a real robot.
- Episodes over budget are estimated at checks: 50 episodes are counted whenever the greedy policy is over budget at that check.
- No PID Lagrangian baseline, and step sizes were tuned on 5 to 10 seeds.
- The gated log records a downward move even when λ is already 0 and cannot fall. Do not use `frozen_fraction` or `lambda_moves` to compare rules. The zero wrong move count is unaffected.

## Team

Abhishek Tyagi, Ashish Kale and Ayush Kumar. ECE 59500 Reinforcement Learning: Theory and Algorithms, Purdue University, Fall 2026.

Original team repository: [AbhishekTyagi404/Safe_RL_Project](https://github.com/AbhishekTyagi404/Safe_RL_Project). Full report: [PDF](report/Final_Report_and_Slides.pdf).

## Key references

1. E. Altman. *Constrained Markov Decision Processes*. 1999.
2. C. Tessler, D. Mankowitz, S. Mannor. *Reward Constrained Policy Optimization*. ICLR 2019.
3. A. Stooke, J. Achiam, P. Abbeel. *Responsive Safety in Reinforcement Learning by PID Lagrangian Methods*. ICML 2020.
4. P. Thomas, G. Theocharous, M. Ghavamzadeh. *High Confidence Policy Improvement*. ICML 2015.
5. W. Hoeffding. *Probability Inequalities for Sums of Bounded Random Variables*. JASA 1963.
