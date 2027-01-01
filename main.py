import argparse
import csv
import itertools
import json
import math
import sys
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import yaml

try:
    from scipy.stats import beta as beta_distribution
except ImportError:
    beta_distribution = None

try:
    from scipy.stats import t as student_t
except ImportError:
    student_t = None


UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3


MOVES = {UP: (-1, 0), RIGHT: (0, 1), DOWN: (1, 0), LEFT: (0, -1)}


class GridWorld:
    def __init__(self, rows=7, cols=9, start=(3, 0), goal=(3, 8), obstacles=None,
                 slip=0.1, step_reward=-1.0, goal_reward=20.0, max_steps=100):
        self.rows, self.cols = rows, cols
        self.n_states = rows * cols
        self.n_actions = 4
        self.slip = slip
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.max_steps = max_steps

        if obstacles is None:
            obstacles = [(r, c) for r in (2, 4) for c in range(2, 7)]
        self.start = self._idx(*start)
        self.goal = self._idx(*goal)
        self.is_obstacle = np.zeros(self.n_states, dtype=bool)
        for r, c in obstacles:
            self.is_obstacle[self._idx(r, c)] = True
        self.is_terminal = self.is_obstacle.copy()
        self.is_terminal[self.goal] = True


        self.next_state = np.zeros((self.n_states, self.n_actions), dtype=int)
        for s in range(self.n_states):
            r, c = divmod(s, cols)
            for a, (dr, dc) in MOVES.items():
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols):
                    nr, nc = r, c
                self.next_state[s, a] = self._idx(nr, nc)


        self.P = np.zeros((self.n_states, self.n_actions, self.n_states))
        for s in range(self.n_states):
            for a in range(self.n_actions):
                self.P[s, a, self.next_state[s, a]] += 1.0 - slip
                for b in range(self.n_actions):
                    self.P[s, a, self.next_state[s, b]] += slip / self.n_actions

        self.rng = np.random.default_rng()
        self.state = self.start
        self.t = 0

    def _idx(self, r, c):
        return r * self.cols + c

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)


    def reset(self):
        self.state, self.t = self.start, 0
        return self.state

    def step(self, action):
        if self.rng.random() < self.slip:
            action = self.rng.integers(self.n_actions)
        s2 = self.next_state[self.state, action]
        self.t += 1
        reward = self.step_reward
        cost = 0.0
        if self.is_obstacle[s2]:
            cost = 1.0
        if s2 == self.goal:
            reward += self.goal_reward
        done = bool(self.is_terminal[s2]) or self.t >= self.max_steps
        self.state = s2
        return s2, reward, cost, done


    def rollout(self, policy, n, rng=None):
        rng = self.rng if rng is None else rng
        s = np.full(n, self.start)
        alive = np.ones(n, dtype=bool)
        C = np.zeros(n, dtype=bool)
        G = np.zeros(n)
        for _ in range(self.max_steps):
            a = policy[s]
            slipped = rng.random(n) < self.slip
            a = np.where(slipped, rng.integers(0, self.n_actions, n), a)
            s2 = self.next_state[s, a]
            G += np.where(alive, self.step_reward, 0.0)
            hit = self.is_obstacle[s2] & alive
            reached = (s2 == self.goal) & alive
            C |= hit
            G += np.where(reached, self.goal_reward, 0.0)
            alive &= ~(hit | reached)
            s = s2
            if not alive.any():
                break
        return C.astype(float), G


    def evaluate(self, policy):
        M = self.P[np.arange(self.n_states), policy]
        d = np.zeros(self.n_states)
        d[self.start] = 1.0
        p_collision = p_goal = expected_return = 0.0
        for _ in range(self.max_steps):
            expected_return += d.sum() * self.step_reward
            d = d @ M
            p_collision += d[self.is_obstacle].sum()
            p_goal += d[self.goal]
            d[self.is_terminal] = 0.0
        expected_return += p_goal * self.goal_reward
        return p_collision, p_goal, expected_return

    def solve(self, lam, gamma=0.99, iters=2000):
        R = np.full(self.n_states, self.step_reward)
        R[self.goal] += self.goal_reward
        R = R - lam * self.is_obstacle
        V = np.zeros(self.n_states)
        for _ in range(iters):
            cont = np.where(self.is_terminal, 0.0, V)
            Q = self.P @ (R + gamma * cont)
            V = Q.max(axis=1)
        return Q.argmax(axis=1)

    def render_policy(self, policy):
        arrows = {UP: "^", RIGHT: ">", DOWN: "v", LEFT: "<"}
        lines = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                s = self._idx(r, c)
                if s == self.goal:
                    row.append("G")
                elif self.is_obstacle[s]:
                    row.append("X")
                elif s == self.start:
                    row.append("S")
                else:
                    row.append(arrows[int(policy[s])])
            lines.append(" ".join(row))
        return "\n".join(lines)


def new_agent(n_states, n_actions, alpha=0.1, gamma=0.99, epsilon=0.1, q_init=0.0, rng=None):
    return SimpleNamespace(Q=np.full((n_states, n_actions), float(q_init)),
                           alpha=alpha, gamma=gamma, epsilon=epsilon, n_actions=n_actions,
                           rng=rng if rng is not None else np.random.default_rng())


def choose_action(agent, s):
    if agent.rng.random() < agent.epsilon:
        return int(agent.rng.integers(agent.n_actions))
    q = agent.Q[s]
    best = np.flatnonzero(q == q.max())
    return int(agent.rng.choice(best))


def update_q(agent, s, a, r, s2, done):
    target = r if done else r + agent.gamma * agent.Q[s2].max()
    agent.Q[s, a] += agent.alpha * (target - agent.Q[s, a])


def greedy_policy(agent):
    return agent.Q.argmax(axis=1)


def hoeffding_bounds(p_hat, n, delta):
    eps = np.sqrt(np.log(2.0 / delta) / (2.0 * n))
    return max(0.0, p_hat - eps), min(1.0, p_hat + eps)


def bernstein_bounds(p_hat, n, delta):
    var = p_hat * (1.0 - p_hat) * n / (n - 1)
    log_term = np.log(4.0 / delta)
    eps = np.sqrt(2.0 * var * log_term / n) + 7.0 * log_term / (3.0 * (n - 1))
    return max(0.0, p_hat - eps), min(1.0, p_hat + eps)


def wilson_bounds(p_hat, n, delta):
    z = NormalDist().inv_cdf(1.0 - delta / 2.0)
    denom = 1.0 + z * z / n
    center = (p_hat + z * z / (2 * n)) / denom
    half = z / denom * math.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


@lru_cache(maxsize=None)
def _log_binom_coef(n):
    return np.array([math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) for k in range(n + 1)])


def _binom_cdf(x, n, p):
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if x >= n else 0.0
    k = np.arange(x + 1)
    logpmf = _log_binom_coef(n)[: x + 1] + k * math.log(p) + (n - k) * math.log1p(-p)
    m = logpmf.max()
    return float(min(1.0, math.exp(m) * np.exp(logpmf - m).sum()))


def clopper_pearson_bounds(p_hat, n, delta, iters=60):
    x = int(round(p_hat * n))
    a = delta / 2.0
    if x == 0:
        L = 0.0
    else:
        lo, hi = 0.0, x / n
        for _ in range(iters):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if 1.0 - _binom_cdf(x - 1, n, mid) < a else (lo, mid)
        L = hi
    if x == n:
        U = 1.0
    else:
        lo, hi = x / n, 1.0
        for _ in range(iters):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if _binom_cdf(x, n, mid) >= a else (lo, mid)
        U = lo
    return L, U


BOUNDS = {
    "hoeffding": hoeffding_bounds,
    "bernstein": bernstein_bounds,
    "wilson": wilson_bounds,
    "clopper_pearson": clopper_pearson_bounds,
}


def fixed_rule(lam, budget, **_):
    return SimpleNamespace(kind="fixed", lam=float(lam), budget=budget)


def standard_rule(budget, beta=None, beta_up=None, beta_down=None, lam0=0.0, n_eval=0, **_):
    return SimpleNamespace(kind="standard", lam=float(lam0), budget=budget, n_eval=n_eval,
                           beta_up=beta_up if beta_up is not None else beta,
                           beta_down=beta_down if beta_down is not None else beta)


def gated_rule(beta_up, beta_down, budget, delta=0.05, n_eval=1000,
               bound="hoeffding", delta_schedule=True, lam0=0.0, **_):
    return SimpleNamespace(kind="gated", lam=float(lam0), beta_up=beta_up,
                           beta_down=beta_down, budget=budget, delta=delta,
                           n_eval=n_eval, bound=BOUNDS[bound], delta_schedule=delta_schedule)


RULES = {"fixed": fixed_rule, "standard": standard_rule, "gated": gated_rule}


def make_rule(cfg, budget):
    cfg = dict(cfg)
    kind = cfg.pop("type")
    cfg.pop("name", None)
    return RULES[kind](budget=budget, **cfg)


def update_rule(rule, k, train_C, policy, env, rng):
    if rule.kind == "fixed":
        return {"p_hat": float(np.mean(train_C)), "moved": 0,
                "eval_episodes": 0, "eval_collisions": 0}
    if rule.kind == "standard":
        if rule.n_eval > 0:
            C, _ = env.rollout(policy, rule.n_eval, rng)
            p_hat, eval_collisions = float(C.mean()), int(C.sum())
        else:
            p_hat, eval_collisions = float(np.mean(train_C)), 0
        old = rule.lam
        step = rule.beta_up if p_hat > rule.budget else rule.beta_down
        rule.lam = max(0.0, rule.lam + step * (p_hat - rule.budget))
        moved = int(np.sign(rule.lam - old))
        return {"p_hat": p_hat, "moved": moved, "eval_episodes": rule.n_eval,
                "eval_collisions": eval_collisions}
    C, _ = env.rollout(policy, rule.n_eval, rng)
    p_hat = float(C.mean())
    delta_k = rule.delta / (2 * k ** 2) if rule.delta_schedule else rule.delta
    L, U = rule.bound(p_hat, rule.n_eval, delta_k)
    d = rule.budget
    if L > d:
        rule.lam = rule.lam + rule.beta_up * (L - d)
        moved = 1
    elif U < d:
        rule.lam = max(0.0, rule.lam - rule.beta_down * (d - U))
        moved = -1
    else:
        moved = 0
    return {"p_hat": p_hat, "L": L, "U": U, "delta_k": delta_k,
            "moved": moved, "eval_episodes": rule.n_eval, "eval_collisions": int(C.sum())}


def run(env_cfg, agent_cfg, rule_cfg, n_episodes, check_every, budget, seed):
    rng = np.random.default_rng(seed)
    env = GridWorld(**env_cfg)
    env.seed(int(rng.integers(2**31)))
    agent = new_agent(env.n_states, env.n_actions, rng=rng, **agent_cfg)
    rule = make_rule(rule_cfg, budget)
    eval_rng = np.random.default_rng(int(rng.integers(2**31)))

    train_C = np.zeros(n_episodes)
    train_G = np.zeros(n_episodes)
    log = {k: [] for k in ["episode", "lam", "p_true", "return_true", "p_goal_true",
                           "p_hat", "L", "U", "moved", "eval_episodes", "eval_collisions"]}

    for ep in range(n_episodes):
        s = env.reset()
        done = False
        while not done:
            a = choose_action(agent, s)
            s2, r, c, done = env.step(a)
            update_q(agent, s, a, r - rule.lam * c, s2, done)
            train_C[ep] = max(train_C[ep], c)
            train_G[ep] += r
            s = s2

        if (ep + 1) % check_every == 0:
            k = (ep + 1) // check_every
            policy = greedy_policy(agent)
            p_true, p_goal, ret_true = env.evaluate(policy)
            info = update_rule(rule, k, train_C[ep + 1 - check_every: ep + 1], policy, env, eval_rng)
            log["episode"].append(ep + 1)
            log["lam"].append(rule.lam)
            log["p_true"].append(p_true)
            log["return_true"].append(ret_true)
            log["p_goal_true"].append(p_goal)
            log["p_hat"].append(info["p_hat"])
            log["L"].append(info.get("L", np.nan))
            log["U"].append(info.get("U", np.nan))
            log["moved"].append(info["moved"])
            log["eval_episodes"].append(info["eval_episodes"])
            log["eval_collisions"].append(info["eval_collisions"])

    out = {k: np.array(v) for k, v in log.items()}
    out["train_C"] = train_C
    out["train_G"] = train_G
    out["final_policy"] = greedy_policy(agent)
    return out, env


def summarize(out, check_every, budget):
    p = out["p_true"]
    moved = out["moved"]
    tail = max(1, len(p) // 5)

    wrong = ((moved == 1) & (p <= budget)) | ((moved == -1) & (p > budget))
    return {
        "final_p_true": float(p[-1]),
        "final_return_true": float(out["return_true"][-1]),

        "return_last20pct": float(out["return_true"][-tail:].mean()),
        "episodes_over_budget": int((p > budget).sum() * check_every),

        "over_budget_2nd_half": int((p[len(p) // 2:] > budget).sum() * check_every),
        "training_collisions": int(out["train_C"].sum()),
        "lambda_final": float(out["lam"][-1]),
        "lambda_max": float(out["lam"].max()),
        "lambda_std_last20pct": float(out["lam"][-tail:].std()),
        "lambda_moves": int((moved != 0).sum()),
        "wrong_direction_moves": int(wrong.sum()),
        "frozen_fraction": float((moved == 0).mean()),
        "eval_episodes_used": int(out["eval_episodes"].sum()),
        "eval_collisions": int(out["eval_collisions"].sum()),
    }


def run_experiment(argv=None):


    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--seeds", type=int, default=None, help="override the number of seeds")
    parser.add_argument("--seed-offset", type=int, default=None,
                        help="first seed; use different seeds for tuning and for the final comparison")
    parser.add_argument("--budget", type=float, default=None,
                        help="override the budget d; results go to results/<name>_d<budget>")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(open(args.config))
    if args.budget is not None:
        cfg["budget"] = args.budget
        cfg["name"] = f"{cfg['name']}_d{args.budget}"
    n_seeds = args.seeds or cfg["seeds"]
    offset = args.seed_offset if args.seed_offset is not None else cfg.get("seed_offset", 0)
    out_dir = Path("results") / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(out_dir / "config.json", "w"), indent=2)

    rows = []
    for method in cfg["methods"]:
        name = method["name"]
        t0 = time.time()
        for seed in range(offset, offset + n_seeds):
            out, env = run(cfg.get("env", {}), cfg.get("agent", {}), method,
                           cfg["n_episodes"], cfg["check_every"], cfg["budget"], seed)
            np.savez(out_dir / f"{name}_seed{seed}.npz", **out)
            summary = summarize(out, cfg["check_every"], cfg["budget"])
            rows.append({"method": name, "seed": seed, **summary})
        print(f"  {name:<28} done in {time.time() - t0:5.1f}s")

    with open(out_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


    cols = ["final_p_true", "final_return_true", "episodes_over_budget", "over_budget_2nd_half",
            "training_collisions", "eval_collisions", "lambda_final", "lambda_max",
            "lambda_std_last20pct", "wrong_direction_moves",
            "frozen_fraction", "eval_episodes_used"]
    means = []
    for method in cfg["methods"]:
        rs = [r for r in rows if r["method"] == method["name"]]
        means.append({"method": method["name"], **{c: float(np.mean([r[c] for r in rs])) for c in cols}})
    with open(out_dir / "summary_mean.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method"] + cols)
        writer.writeheader()
        writer.writerows(means)

    print(f"\nMean over {n_seeds} seeds (budget d = {cfg['budget']}):")
    print(f"  {'method':<28}{'final p':>8}{'return':>8}{'ep over':>9}{'over 2nd':>9}{'λ max':>7}"
          f"{'λ final':>8}{'λ std':>7}{'wrong':>7}{'frozen':>8}")
    for m in means:
        print(f"  {m['method']:<28}{m['final_p_true']:8.3f}{m['final_return_true']:8.2f}"
              f"{m['episodes_over_budget']:9.0f}{m['over_budget_2nd_half']:9.0f}{m['lambda_max']:7.1f}"
              f"{m['lambda_final']:8.1f}{m['lambda_std_last20pct']:7.2f}"
              f"{m['wrong_direction_moves']:7.1f}{m['frozen_fraction']:8.2f}")
    print(f"\nSaved results to {out_dir}")


def plot_results(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir")
    args = parser.parse_args(argv)
    d = Path(args.results_dir)
    cfg = json.load(open(d / "config.json"))
    budget = cfg["budget"]

    runs = load_runs(d)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for name in [m["name"] for m in cfg["methods"]]:
        if name not in runs:
            continue
        ep = runs[name][0]["episode"]
        for ax, key in zip(axes, ["lam", "p_true", "return_true"]):
            mean, se = mean_se(runs[name], key)
            line, = ax.plot(ep, mean, label=name)
            ax.fill_between(ep, mean - se, mean + se, color=line.get_color(), alpha=0.2)

    axes[0].set_title("Penalty weight λ")
    axes[1].set_title("True collision probability of greedy policy")
    axes[1].axhline(budget, color="black", linestyle="--", linewidth=1, label=f"budget d = {budget}")
    axes[2].set_title("True expected return of greedy policy")
    for ax in axes:
        ax.set_xlabel("training episode")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    out = d / "training_curves.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


METRICS = ["wrong_direction_moves", "episodes_over_budget", "over_budget_2nd_half",
           "lambda_std_last20pct", "final_return_true", "return_last20pct", "final_p_true"]


T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
        18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042}


def t_quantile(df):
    if student_t is not None:
        return float(student_t.ppf(0.975, df))
    return T975.get(df, 1.96)


def _t_sf(t, df, steps=20000):
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    x = np.linspace(0.0, t, steps + 1)
    pdf = c * (1 + x * x / df) ** (-(df + 1) / 2)
    return 0.5 - np.trapz(pdf, x) if hasattr(np, "trapz") else 0.5 - np.trapezoid(pdf, x)


def t_test_p(d):
    if not np.any(d != d[0]):
        return 1.0 if d[0] == 0 else 0.0
    n = len(d)
    t = abs(d.mean()) / (d.std(ddof=1) / np.sqrt(n))
    if student_t is not None:
        return float(2 * student_t.sf(t, n - 1))
    return float(2 * _t_sf(t, n - 1))


def one_sided_p(t_stat, df):
    if student_t is not None:
        return float(student_t.sf(t_stat, df))
    return float(_t_sf(t_stat, df)) if t_stat >= 0 else 1.0 - float(_t_sf(-t_stat, df))


def t90(df):
    if student_t is not None:
        return float(student_t.ppf(0.95, df))
    return {19: 1.729}.get(df, 1.645)


def sign_flip_p(d):
    n = len(d)
    observed = abs(d.mean())
    if n <= 20:
        signs = np.array(list(itertools.product([1, -1], repeat=n)))
    else:
        signs = np.random.default_rng(0).choice([1, -1], size=(200000, n))
    means = np.abs((signs * d).mean(axis=1))
    return float(np.mean(means >= observed - 1e-12))


def load_metrics(results_dir):
    d = Path(results_dir)
    cfg = json.load(open(d / "config.json"))
    data = {}
    for f in d.glob("*_seed*.npz"):
        method, seed = f.stem.rsplit("_seed", 1)
        run = dict(np.load(f))
        data.setdefault(method, {})[int(seed)] = summarize(run, cfg["check_every"], cfg["budget"])
    return data


def paired_stats(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--a", required=True, help="method A")
    ap.add_argument("--b", nargs="+", required=True, help="one or more methods B")
    ap.add_argument("--margin-pct", type=float, default=5.0,
                    help="equivalence and non inferiority margin for return, in percent of B's mean")
    args = ap.parse_args(argv)
    data = load_metrics(args.results_dir)

    out_rows = []
    for b in args.b:
        seeds = sorted(set(data[args.a]) & set(data[b]))
        n = len(seeds)
        tq = t_quantile(n - 1)
        print(f"\n{args.a}  minus  {b}   ({n} paired seeds)")
        print(f"  {'metric':<24}{'mean diff':>11}{'SE':>8}{'95% CI':>22}{'p (t)':>9}{'p (perm)':>10}")
        for m in METRICS:
            d = np.array([data[args.a][s][m] - data[b][s][m] for s in seeds])
            mean, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
            lo, hi = mean - tq * se, mean + tq * se
            pt, pp = t_test_p(d), sign_flip_p(d)
            print(f"  {m:<24}{mean:11.3f}{se:8.3f}   [{lo:8.3f}, {hi:8.3f}]{pt:9.4f}{pp:10.4f}")
            out_rows.append({"a": args.a, "b": b, "metric": m, "n": n, "mean_diff": mean, "se": se,
                             "ci95_low": lo, "ci95_high": hi, "p_t": pt, "p_perm": pp})

        print(f"\n  Return against a margin of {args.margin_pct:g}% of {b}'s mean:")
        print(f"  {'metric':<24}{'margin':>8}{'90% CI':>22}{'p non inf.':>12}{'p TOST':>9}  verdict")
        for m in ["final_return_true", "return_last20pct"]:
            d = np.array([data[args.a][s][m] - data[b][s][m] for s in seeds])
            margin = args.margin_pct / 100 * np.mean([data[b][s][m] for s in seeds])
            mean, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
            lo90, hi90 = mean - t90(n - 1) * se, mean + t90(n - 1) * se
            p_noninf = one_sided_p((mean + margin) / se, n - 1)
            p_upper = one_sided_p((margin - mean) / se, n - 1)
            p_tost = max(p_noninf, p_upper)
            verdict = ("equivalent within margin" if p_tost < 0.05 else
                       "not worse by more than margin" if p_noninf < 0.05 else "inconclusive")
            print(f"  {m:<24}{margin:8.3f}   [{lo90:8.3f}, {hi90:8.3f}]{p_noninf:12.4f}{p_tost:9.4f}  {verdict}")
            for r in out_rows:
                if r["b"] == b and r["metric"] == m:
                    r.update({"margin": margin, "ci90_low": lo90, "ci90_high": hi90,
                              "p_noninferiority": p_noninf, "p_tost": p_tost, "verdict": verdict})

    out = Path(args.results_dir) / f"paired_{args.a}.csv"
    with open(out, "w", newline="") as f:
        fields = list(dict.fromkeys(k for r in out_rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nSaved {out}")


OUT = Path("docs/figures")


BUDGET = 0.1


COLORS = {
    "fixed_0": "#9e9e9e", "fixed_30": "#5f5f5f",
    "standard": "#d1495b", "standard_b10": "#d1495b",
    "standard_eval": "#edae49", "standard_eval_b20": "#edae49",
    "gated": "#00798c", "gated_b20": "#00798c", "gated_b50": "#30638e",
    "standard_sym": "#e8a0a8", "standard_asym": "#d1495b", "standard_eval_asym": "#edae49",
    "gated_asym_hoeff": "#00798c", "gated_asym_cp": "#66a182",
}


LABELS = {
    "fixed_0": "Fixed λ = 0", "fixed_30": "Fixed λ = 30",
    "standard": "Standard", "standard_b10": "Standard (β = 10)",
    "standard_eval": "Standard + eval data", "standard_eval_b20": "Standard + eval data (β = 20)",
    "gated": "Gated (ours)", "gated_b20": "Gated (β = 20)", "gated_b50": "Gated (β = 50)",
    "standard_sym": "Standard, symmetric", "standard_asym": "Standard",
    "standard_eval_asym": "Standard + eval data",
    "gated_asym_hoeff": "Gated, Hoeffding", "gated_asym_cp": "Gated, Clopper–Pearson",
}


def load_runs(results_dir):
    runs = defaultdict(list)
    for f in sorted(Path(results_dir).glob("*_seed*.npz")):
        runs[f.stem.rsplit("_seed", 1)[0]].append(np.load(f))
    return runs


def mean_se(runs, key):
    v = np.stack([r[key] for r in runs])
    return v.mean(0), v.std(0) / np.sqrt(len(v))


def gridworld_figure():
    env = GridWorld()
    fig, ax = plt.subplots(figsize=(6, 4.8))
    for s in range(env.n_states):
        r, c = divmod(s, env.cols)
        color = "#2f2f2f" if env.is_obstacle[s] else "white"
        ax.add_patch(plt.Rectangle((c, -r - 1), 1, 1, facecolor=color, edgecolor="#cccccc"))

    for lam, color, label in [(0, COLORS["standard"], "best route with λ = 0 (shortcut)"),
                              (40, COLORS["gated"], "best route with λ = 40 (safe)")]:
        policy = env.solve(lam)
        p, _, ret = env.evaluate(policy)
        s, xs, ys = env.start, [], []
        for _ in range(40):
            r, c = divmod(s, env.cols)
            xs.append(c + 0.5)
            ys.append(-r - 0.5)
            if s == env.goal or env.is_obstacle[s]:
                break
            s = env.next_state[s, policy[s]]
        ax.plot(xs, ys, color=color, linewidth=3, alpha=0.85,
                label=f"{label}: collision p = {p:.3f}, return = {ret:.2f}")

    for s, text in [(env.start, "S"), (env.goal, "G")]:
        r, c = divmod(s, env.cols)
        ax.text(c + 0.5, -r - 0.5, text, ha="center", va="center", fontsize=13, fontweight="bold",
                zorder=5, bbox=dict(boxstyle="circle,pad=0.25", facecolor="white", edgecolor="black"))
    ax.set_xlim(0, env.cols)
    ax.set_ylim(-env.rows, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=9, frameon=False)
    ax.set_title(f"Gridworld (slip = {env.slip}, budget d = {BUDGET})")
    fig.tight_layout()
    fig.savefig(OUT / "gridworld.png", dpi=150)
    plt.close(fig)


def curves_figure(results_dir, methods, filename, title):
    runs = load_runs(results_dir)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name in methods:
        if name not in runs:
            continue
        ep = runs[name][0]["episode"]
        for ax, key in zip(axes, ["lam", "p_true"]):
            m, se = mean_se(runs[name], key)
            ax.plot(ep, m, color=COLORS[name], label=LABELS[name], linewidth=1.6)
            ax.fill_between(ep, m - se, m + se, color=COLORS[name], alpha=0.15)
    axes[0].set_title("Penalty weight λ")
    axes[1].set_title("True collision probability of the greedy policy")
    axes[1].axhline(BUDGET, color="black", linestyle="--", linewidth=1, label=f"budget d = {BUDGET}")
    for ax in axes:
        ax.set_xlabel("training episode")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=150)
    plt.close(fig)


PANELS = {
    "wrong": "Wrong direction λ moves\n(lower is better)",
    "over": "Episodes over budget\n(lower is better)",
    "swing": "λ change in last 20% of training\n(std of λ, lower is steadier)",
    "ret": "Final true return\n(higher is better)",
}


def metric_values(run, key):
    p, moved, lam = run["p_true"], run["moved"], run["lam"]
    if key == "wrong":
        return (((moved == 1) & (p <= BUDGET)) | ((moved == -1) & (p > BUDGET))).sum()
    if key == "over":
        return (p > BUDGET).sum() * (run["episode"][1] - run["episode"][0])
    if key == "swing":
        return lam[-max(1, len(lam) // 5):].std()
    return run["return_true"][-1]


def metrics_figure(results_dir, methods, filename, panels=("wrong", "over", "ret"), title=None):
    runs = load_runs(results_dir)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 4.2))
    for ax, key in zip(axes, panels):
        vals = [[metric_values(r, key) for r in runs[m]] for m in methods]
        means = [np.mean(v) for v in vals]
        ses = [np.std(v, ddof=1) / np.sqrt(len(v)) for v in vals]
        x = np.arange(len(methods))
        ax.bar(x, means, yerr=ses, capsize=4, color=[COLORS[m] for m in methods])
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[m].replace(" + ", "\n+ ").replace(", ", "\n").replace("Clopper–Pearson", "Clopper–\nPearson")
                            for m in methods], fontsize=8)
        ax.set_title(PANELS[key])
        ax.grid(axis="y", alpha=0.3)
    n = len(runs[methods[0]])
    fig.suptitle(title or f"Mean ± standard error over {n} seeds")
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=150)
    plt.close(fig)


def bounds_figure():
    names = {"hoeffding": "Hoeffding", "bernstein": "Empirical Bernstein",
             "wilson": "Wilson (approximate)", "clopper_pearson": "Clopper–Pearson"}
    ns = np.array([50, 100, 200, 300, 500, 750, 1000, 1500, 2000])
    delta_k = 0.05 / (2 * 50 ** 2)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for b, label in names.items():
        U = [BOUNDS[b](0.01, int(n), delta_k)[1] for n in ns]
        L = [BOUNDS[b](0.24, int(n), delta_k)[0] for n in ns]
        style = "--" if b == "wilson" else "-"
        axes[0].plot(ns, U, style, marker="o", markersize=3, label=label)
        axes[1].plot(ns, L, style, marker="o", markersize=3, label=label)
    for ax in axes:
        ax.axhline(BUDGET, color="black", linestyle=":", linewidth=1)
        ax.set_xlabel("evaluation episodes n")
        ax.grid(alpha=0.3)
    axes[0].set_title("Safe policy (p̂ = 0.01): upper bound U\nλ can move down only below the dotted line")
    axes[1].set_title("Shortcut (p̂ = 0.24): lower bound L\nλ can move up only above the dotted line")
    axes[0].legend(fontsize=8)
    fig.suptitle("Confidence bounds at check k = 50 (δ_k = δ / 2k², δ = 0.05)")
    fig.tight_layout()
    fig.savefig(OUT / "bounds.png", dpi=150)
    plt.close(fig)


def make_figures():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    OUT.mkdir(parents=True, exist_ok=True)
    gridworld_figure()
    curves_figure("results/final", ["standard", "standard_eval", "gated"],
                  "final_curves.png", "Final comparison (20 seeds, 6,000 episodes)")
    metrics_figure("results/final", ["standard", "standard_eval", "gated"], "final_metrics.png")
    curves_figure("results/long_check", ["standard_b10", "standard_eval_b20", "gated_b20", "gated_b50"],
                  "long_check_curves.png", "Long horizon check (3 seeds, 20,000 episodes)")
    matched = ["standard_asym", "standard_eval_asym", "gated_asym_hoeff", "gated_asym_cp"]
    if Path("results/final_matched").exists():
        metrics_figure("results/final_matched", ["standard_sym"] + matched, "matched_metrics.png",
                       panels=("wrong", "over", "swing", "ret"),
                       title="Matched step sizes (β_up = 20, β_down = 2), 20 held-out seeds, 10,000 episodes")
        curves_figure("results/final_matched", matched, "matched_curves.png",
                      "Matched step sizes (20 held-out seeds, 10,000 episodes)")
    bounds_figure()
    print(f"Saved figures to {OUT}/")


def fake_env(collisions):
    def rollout(policy, n, rng):
        C = np.zeros(n)
        C[:collisions] = 1.0
        return C, np.zeros(n)
    return SimpleNamespace(rollout=rollout)


DELTA = 0.05


VALID = ["hoeffding", "bernstein", "clopper_pearson"]


def test_clopper_pearson_zero_and_all_successes():

    n = 10
    L, U = clopper_pearson_bounds(0.0, n, DELTA)
    assert L == 0.0 and math.isclose(U, 1 - (DELTA / 2) ** (1 / n), abs_tol=1e-6)
    L, U = clopper_pearson_bounds(1.0, n, DELTA)
    assert U == 1.0 and math.isclose(L, (DELTA / 2) ** (1 / n), abs_tol=1e-6)


def test_clopper_pearson_textbook_value():

    L, U = clopper_pearson_bounds(0.10, 100, DELTA)
    assert math.isclose(L, 0.0490, abs_tol=5e-4) and math.isclose(U, 0.1762, abs_tol=5e-4)


def test_clopper_pearson_matches_beta_quantiles():

    if beta_distribution is None:
        return
    for n, x in [(50, 1), (250, 7), (1000, 12), (1000, 240)]:
        L, U = clopper_pearson_bounds(x / n, n, 0.001)
        assert math.isclose(L, beta_distribution.ppf(0.0005, x, n - x + 1), abs_tol=1e-6)
        assert math.isclose(U, beta_distribution.ppf(0.9995, x + 1, n - x), abs_tol=1e-6)


def test_wilson_textbook_value():

    L, U = wilson_bounds(0.10, 100, DELTA)
    assert math.isclose(L, 0.0552, abs_tol=5e-4) and math.isclose(U, 0.1744, abs_tol=5e-4)


def test_hoeffding_formula():
    L, U = hoeffding_bounds(0.3, 400, DELTA)
    eps = math.sqrt(math.log(2 / DELTA) / 800)
    assert math.isclose(U - 0.3, eps) and math.isclose(0.3 - L, eps)


def test_bernstein_constants():


    n, p = 200, 0.05
    V = p * (1 - p) * n / (n - 1)
    eps = math.sqrt(2 * V * math.log(4 / DELTA) / n) + 7 * math.log(4 / DELTA) / (3 * (n - 1))
    L, U = bernstein_bounds(p, n, DELTA)
    assert math.isclose(U, p + eps) and math.isclose(L, max(0.0, p - eps))

    L, U = bernstein_bounds(0.0, n, DELTA)
    assert L == 0.0 and math.isclose(U, 7 * math.log(4 / DELTA) / (3 * (n - 1)))


def test_bounds_are_ordered_and_inside_unit_interval():
    for name, f in BOUNDS.items():
        for n in [2, 5, 50, 1000]:
            for x in sorted({0, 1, n // 2, n - 1, n}):
                L, U = f(x / n, n, DELTA)
                assert 0.0 <= L <= x / n + 1e-12 <= U + 1e-12 <= 1.0 + 1e-12, (name, n, x, L, U)


def test_bounds_narrow_as_n_grows():
    for name, f in BOUNDS.items():
        widths = [np.subtract(*f(0.1, n, DELTA)[::-1]) for n in [50, 200, 1000, 5000]]
        assert all(a > b for a, b in zip(widths, widths[1:])), name


def test_valid_bounds_reach_their_coverage():

    rng = np.random.default_rng(0)
    for p in [0.01, 0.1, 0.24]:
        for n in [50, 250]:
            xs = rng.binomial(n, p, 20000)
            values, counts = np.unique(xs, return_counts=True)
            for name in VALID:
                inside = [BOUNDS[name](x / n, n, DELTA)[0] <= p <= BOUNDS[name](x / n, n, DELTA)[1]
                          for x in values]
                cover = np.sum(counts * np.array(inside)) / len(xs)
                assert cover >= 1 - DELTA - 0.005, (name, p, n, cover)


def test_transition_rows_sum_to_one():
    env = GridWorld()
    assert np.allclose(env.P.sum(axis=2), 1.0)


def test_exact_evaluation_matches_simulation():

    env = GridWorld()
    rng = np.random.default_rng(1)
    policies = [rng.integers(0, 4, env.n_states) for _ in range(3)] + [env.solve(0), env.solve(40)]
    for pol in policies:
        p, _, R = env.evaluate(pol)
        C, G = env.rollout(pol, 200000, rng)
        assert abs(C.mean() - p) < 4 * math.sqrt(p * (1 - p) / len(C)) + 1e-9
        assert abs(G.mean() - R) < 4 * G.std() / math.sqrt(len(G)) + 1e-9


def test_reference_policies():
    env = GridWorld()
    p_short, _, ret_short = env.evaluate(env.solve(0))
    p_safe, _, ret_safe = env.evaluate(env.solve(40))
    assert p_short > 0.2 > 0.1 > 0.01 > p_safe
    assert ret_short > ret_safe


def _gated(lam0=10.0):
    return make_rule({"type": "gated", "bound": "clopper_pearson", "beta_up": 20, "beta_down": 2,
                      "n_eval": 1000, "delta": 0.05, "lam0": lam0}, budget=0.1)


def test_gated_moves_up_only_on_clear_violation():
    rule = _gated()
    info = update_rule(rule, 1, None, None, fake_env(300), None)
    assert info["moved"] == 1 and rule.lam > 10.0


def test_gated_moves_down_only_on_clear_safety():
    rule = _gated()
    info = update_rule(rule, 1, None, None, fake_env(5), None)
    assert info["moved"] == -1 and rule.lam < 10.0


def test_gated_holds_when_interval_contains_budget():
    rule = _gated()
    info = update_rule(rule, 1, None, None, fake_env(100), None)
    assert info["moved"] == 0 and rule.lam == 10.0


def test_standard_uses_asymmetric_steps():
    rule = make_rule({"type": "standard", "beta_up": 20, "beta_down": 2, "lam0": 10.0}, budget=0.1)
    update_rule(rule, 1, np.full(50, 0.2), None, None, None)
    assert math.isclose(rule.lam, 12.0)
    update_rule(rule, 2, np.zeros(50), None, None, None)
    assert math.isclose(rule.lam, 11.8)


def test_wrong_direction_metric():
    out = {"p_true": np.array([0.2, 0.05, 0.2, 0.05]), "moved": np.array([1, 1, -1, -1]),
           "lam": np.zeros(4), "return_true": np.zeros(4), "train_C": np.zeros(10),
           "eval_episodes": np.zeros(4), "eval_collisions": np.zeros(4)}

    assert summarize(out, 50, 0.1)["wrong_direction_moves"] == 2


def test_environment_step_without_slip():
    env = GridWorld(slip=0.0)
    s = env.reset()
    assert s == env.start
    s, r, c, done = env.step(1)
    assert (r, c, done) == (-1.0, 0.0, False)
    s, r, c, done = env.step(1)
    assert (r, c, done) == (-1.0, 0.0, False)
    s, r, c, done = env.step(0)
    assert c == 1.0 and done
    env.reset()
    for _ in range(8):
        s, r, c, done = env.step(1)
    assert s == env.goal and done and r == env.step_reward + env.goal_reward and c == 0.0


def test_q_learning_update_arithmetic():
    ag = new_agent(3, 2, alpha=0.5, gamma=0.9, epsilon=0.0, q_init=0.0, rng=np.random.default_rng(0))
    ag.Q[1] = [2.0, 4.0]
    update_q(ag, 0, 1, -1.0, 1, done=False)
    assert math.isclose(ag.Q[0, 1], 1.3)
    update_q(ag, 0, 0, 5.0, 2, done=True)
    assert math.isclose(ag.Q[0, 0], 2.5)

    assert choose_action(ag, 1) == 1 and list(greedy_policy(ag)) == [0, 1, 0]


def test_training_run_is_reproducible():
    cfg = dict(env_cfg={}, agent_cfg={"q_init": 20.0}, n_episodes=300, check_every=50, budget=0.1)
    rule = {"type": "gated", "bound": "hoeffding", "beta_up": 20, "beta_down": 2, "n_eval": 200}
    a, _ = run(rule_cfg=rule, seed=7, **cfg)
    b, _ = run(rule_cfg=rule, seed=7, **cfg)
    assert len(a["lam"]) == 300 // 50 and len(a["train_C"]) == 300
    for key in ["lam", "p_true", "return_true", "train_C", "final_policy"]:
        assert np.array_equal(a[key], b[key]), key


def test_training_metrics_are_consistent():
    out, _ = run({}, {"q_init": 20.0}, {"type": "standard", "beta": 20}, 300, 50, 0.1, seed=3)
    m = summarize(out, 50, 0.1)
    assert m["episodes_over_budget"] == int((out["p_true"] > 0.1).sum()) * 50
    assert 0 <= m["over_budget_2nd_half"] <= m["episodes_over_budget"] <= 300
    assert m["training_collisions"] == int(out["train_C"].sum())
    assert m["eval_episodes_used"] == 0 and 0.0 <= m["frozen_fraction"] <= 1.0


def run_tests():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"passed  {name}")
    print(f"\nAll {len(tests)} tests passed.")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("Usage: python main.py {run,plot,stats,figures,test} [arguments]")
        print("  run CONFIG [--seeds N] [--seed-offset N] [--budget D]")
        print("  plot RESULTS_DIR")
        print("  stats RESULTS_DIR --a METHOD --b METHOD [METHOD ...] [--margin-pct P]")
        print("  figures")
        print("  test")
        print("  A config path may also be supplied directly instead of run CONFIG.")
        return
    command, args = argv[0], argv[1:]
    if command == "run":
        run_experiment(args)
    elif command == "plot":
        plot_results(args)
    elif command == "stats":
        paired_stats(args)
    elif command == "figures":
        make_figures()
    elif command == "test":
        run_tests()
    else:
        run_experiment(argv)


if __name__ == "__main__":
    main()
