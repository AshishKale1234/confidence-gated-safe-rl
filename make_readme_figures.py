"""Build the images used in README.md (written to docs/images/).

Needs the saved runs of one experiment:
    python main.py run configs/final_matched.yaml
Then:
    python make_readme_figures.py

Everything is computed from main.py and results/final_matched, nothing is typed in by hand.
The animation also needs Pillow, which is installed together with matplotlib.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

import main as m

OUT = Path("docs/images")
RESULTS = Path("results/final_matched")
CONFIG = Path("configs/final_matched.yaml")
D = 0.1

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# name: (label, color), in plotting order
METHODS = {
    "standard_sym": ("Standard, symmetric", "#f2a600"),
    "standard_asym": ("Standard", "#ec4647"),
    "standard_eval_asym": ("Standard + eval data", "#6a4ce2"),
    "gated_asym_cp": ("Gated, Clopper-Pearson", "#00b894"),
    "gated_asym_hoeff": ("Gated, Hoeffding", "#257de0"),
}
RISKY, SAFE = METHODS["standard_asym"][1], METHODS["gated_asym_hoeff"][1]

plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#bdbdbd",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("saved", OUT / name)


def draw_grid(ax, env):
    for s in range(env.n_states):
        r, c = divmod(s, env.cols)
        ax.add_patch(Rectangle((c, r), 1, 1, facecolor="#3a3a3a" if env.is_obstacle[s] else "white",
                               edgecolor="#d5d5d5", linewidth=0.8))
    for s, text in [(env.start, "S"), (env.goal, "G")]:
        r, c = divmod(s, env.cols)
        ax.text(c + 0.5, r + 0.5, text, ha="center", va="center", fontweight="bold", fontsize=12, zorder=6,
                bbox=dict(boxstyle="circle,pad=0.28", facecolor="white", edgecolor=INK))
    ax.set_xlim(-0.05, env.cols + 0.05)
    ax.set_ylim(env.rows + 0.05, -0.05)
    ax.set_aspect("equal")
    ax.axis("off")


def no_slip_path(env, policy):
    """Cells visited when the robot never slips. Stops at a terminal cell or when it starts to loop."""
    s, seen, xs, ys = env.start, set(), [], []
    while s not in seen:
        seen.add(s)
        r, c = divmod(s, env.cols)
        xs.append(c + 0.5)
        ys.append(r + 0.5)
        if env.is_terminal[s]:
            break
        s = env.next_state[s, policy[s]]
    return xs, ys, s == env.goal


def routes_figure():
    env = m.GridWorld()
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    draw_grid(ax, env)
    for lam, color, name in [(0, RISKY, "Shortcut"), (40, SAFE, "Detour")]:
        policy = env.solve(lam)
        p, _, ret = env.evaluate(policy)
        xs, ys, _ = no_slip_path(env, policy)
        ax.plot(xs, ys, color=color, linewidth=4, solid_capstyle="round", zorder=4,
                label=f"{name}: best route at λ = {lam}.  Collision {p:.1%}, return {ret:.2f}")
    ax.set_title("The fast route breaks the 10% collision budget, the detour does not", pad=10)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.0), frameon=False)
    save(fig, "routes.png")


def gate_figure():
    n, k, up, down = 1000, 10, 20, 2
    delta_k = 0.05 / (2 * k ** 2)
    fig, ax = plt.subplots(figsize=(9.4, 3.9))
    for y, p_hat in enumerate([0.24, 0.10, 0.01]):
        L, U = m.hoeffding_bounds(p_hat, n, delta_k)
        if L > D:
            color, verdict, step = RISKY, "Clearly over budget: raise λ", up * (L - D)
        elif U < D:
            color, verdict, step = SAFE, "Clearly under budget: lower λ", -down * (D - U)
        else:
            color, verdict, step = "#8a8a8a", "Not clear yet: hold λ", 0.0
        ax.plot([L, U], [y, y], color=color, linewidth=5, solid_capstyle="round")
        ax.plot(p_hat, y, "o", color=color, markersize=12, markeredgecolor="white", markeredgewidth=2)
        ax.text(0.345, y, verdict, va="center", fontweight="bold")
        ax.text(0.345, y + 0.3, f"[L, U] = [{L:.3f}, {U:.3f}],  λ change {step:+.2f}" if step else
                f"[L, U] = [{L:.3f}, {U:.3f}],  no change", va="center", color=MUTED, fontsize=9.5)
    ax.axvline(D, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.5, zorder=0)
    ax.text(D, -0.62, "budget d = 0.10", ha="center", color=MUTED)
    ax.set_xlim(-0.005, 0.335)
    ax.set_ylim(2.6, -0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(f"collision probability (Hoeffding interval, n = {n:,} evaluation episodes, check k = {k})")
    ax.set_title("λ moves only when the whole interval is on one side of the budget", pad=28)
    save(fig, "gate_rule.png")


def metrics_figure(runs):
    panels = [("wrong", "Wrong direction λ moves", "per run, lower is better", "{:.2f}"),
              ("over", "Episodes over budget", "whole run, lower is better", "{:.1f}"),
              ("late", "Episodes over budget, 2nd half", "late relapses, lower is better", "{:.1f}"),
              ("swing", "λ variability, last 20%", "std of λ, lower is steadier", "{:.2f}")]
    cfg = yaml.safe_load(CONFIG.read_text())
    key = {"wrong": "wrong_direction_moves", "over": "episodes_over_budget",
           "late": "over_budget_2nd_half", "swing": "lambda_std_last20pct"}
    stats = {name: [m.summarize(r, cfg["check_every"], cfg["budget"]) for r in runs[name]] for name in METHODS}
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6))
    for i, (ax, (p, title, sub, fmt)) in enumerate(zip(axes.flat, panels)):
        for y, (name, (_, color)) in enumerate(METHODS.items()):
            v = np.array([s[key[p]] for s in stats[name]], float)
            se = v.std(ddof=1) / np.sqrt(len(v))
            ax.barh(y, v.mean(), height=0.56, color=color)
            if se > 0:
                ax.errorbar(v.mean(), y, xerr=se, color=INK, capsize=3, linewidth=1.2)
            ax.annotate("0" if v.mean() == 0 else fmt.format(v.mean()), (v.mean() + se, y), xytext=(7, 0),
                        textcoords="offset points", va="center", fontsize=10.5)
        ax.set_yticks(range(len(METHODS)), [lab for lab, _ in METHODS.values()] if i % 2 == 0 else [])
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.invert_yaxis()
        ax.margins(x=0.14)
        ax.set_xlim(left=0)
        ax.grid(axis="x")
        ax.set_title(title, pad=22)
        ax.text(0, 1.03, sub, transform=ax.transAxes, color=MUTED, fontsize=10)
    fig.suptitle("20 held-out seeds, 10,000 episodes per run. Bars are means, whiskers are one standard error.",
                 x=0.01, ha="left", color=MUTED, fontsize=11)
    fig.tight_layout(h_pad=2, w_pad=2)
    save(fig, "main_results.png")


def curves_figure(runs):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    for name, (label, color) in list(METHODS.items())[1:]:
        ep = runs[name][0]["episode"]
        for ax, k in zip(axes, ["lam", "p_true"]):
            v = np.stack([r[k] for r in runs[name]])
            mean, se = v.mean(0), v.std(0, ddof=1) / np.sqrt(len(v))
            ax.plot(ep, mean, color=color, linewidth=2, label=label)
            ax.fill_between(ep, mean - se, mean + se, color=color, alpha=0.13, linewidth=0)
    axes[0].set_title("Penalty weight λ over training")
    axes[1].set_title("True collision probability, first 2,000 episodes")
    axes[1].axhline(D, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.5)
    axes[1].text(1980, D + 0.008, "budget d = 0.10", ha="right", color=MUTED, fontsize=10)
    axes[1].set_xlim(0, 2000)
    axes[0].set_xlim(0, 10000)
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.set_xlabel("training episode")
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
        ax.grid(axis="y")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    save(fig, "training_curves.png")


def bounds_figure():
    styles = [("hoeffding", "Hoeffding", SAFE, "-"), ("bernstein", "Empirical Bernstein", "#f2a600", "-"),
              ("clopper_pearson", "Clopper-Pearson", "#00b894", "-"),
              ("wilson", "Wilson (approximate)", RISKY, (0, (3, 2)))]
    ns = np.unique(np.linspace(50, 2000, 60).astype(int))
    delta_k = 0.05 / (2 * 50 ** 2)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    for b, label, color, ls in styles:
        axes[0].plot(ns, [m.BOUNDS[b](0.01, int(n), delta_k)[1] for n in ns], color=color, ls=ls, lw=2, label=label)
        axes[1].plot(ns, [m.BOUNDS[b](0.24, int(n), delta_k)[0] for n in ns], color=color, ls=ls, lw=2)
    axes[0].set_title("Safe policy (estimate 0.01): upper bound U")
    axes[1].set_title("Shortcut policy (estimate 0.24): lower bound L")
    for ax, y, text in [(axes[0], 0.035, "below the budget line: λ may go down"),
                        (axes[1], 0.215, "above the budget line: λ may go up")]:
        ax.axhline(D, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.5)
        ax.text(1990, D + 0.006 * ax.get_ylim()[1] / 0.25, "budget d = 0.10", ha="right", va="bottom",
                color=MUTED, fontsize=10)
        ax.set_xlim(0, 2000)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("evaluation episodes n per check\n" + text)
        ax.grid(axis="y")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    save(fig, "bounds.png")


def run_with_policies(cfg, method, seed):
    """Same loop as main.run, but it also keeps the greedy policy of every check."""
    rng = np.random.default_rng(seed)
    env = m.GridWorld(**cfg["env"])
    env.seed(int(rng.integers(2**31)))
    agent = m.new_agent(env.n_states, env.n_actions, rng=rng, **cfg["agent"])
    rule = m.make_rule(method, cfg["budget"])
    eval_rng = np.random.default_rng(int(rng.integers(2**31)))
    K, hist, costs = cfg["check_every"], [], []
    for ep in range(1, cfg["n_episodes"] + 1):
        s, done, hit = env.reset(), False, 0.0
        while not done:
            a = m.choose_action(agent, s)
            s2, r, c, done = env.step(a)
            m.update_q(agent, s, a, r - rule.lam * c, s2, done)
            hit, s = max(hit, c), s2
        costs.append(hit)
        if ep % K == 0:
            policy = m.greedy_policy(agent)
            p = env.evaluate(policy)[0]
            info = m.update_rule(rule, ep // K, costs[-K:], policy, env, eval_rng)
            hist.append({"ep": ep, "policy": policy, "p": p, "lam": rule.lam, "moved": info["moved"]})
    return env, hist


def training_gif(runs, seed=100, name="gated_asym_hoeff", last_episode=2000):
    cfg = yaml.safe_load(CONFIG.read_text())
    method = next(x for x in cfg["methods"] if x["name"] == name)
    env, hist = run_with_policies(cfg, method, seed)
    saved = np.load(RESULTS / f"{name}_seed{seed}.npz")
    assert np.array_equal([h["lam"] for h in hist], saved["lam"]), "replay differs from the saved run"
    hist = [h for h in hist if h["ep"] <= last_episode]
    ep = [h["ep"] for h in hist]

    fig = plt.figure(figsize=(10.4, 4.7), dpi=90)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.55, wspace=0.16,
                          left=0.02, right=0.975, top=0.87, bottom=0.12)
    grid, top, bot = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    arrows = {m.UP: (0, -0.22), m.RIGHT: (0.22, 0), m.DOWN: (0, 0.22), m.LEFT: (-0.22, 0)}

    def frame(i):
        h = hist[min(i, len(hist) - 1)]
        j = min(i, len(hist) - 1) + 1
        grid.clear(), top.clear(), bot.clear()
        draw_grid(grid, env)
        for s in range(env.n_states):
            if not env.is_terminal[s] and s != env.start:
                r, c = divmod(s, env.cols)
                dx, dy = arrows[int(h["policy"][s])]
                grid.annotate("", (c + 0.5 + dx, r + 0.5 + dy), (c + 0.5 - dx, r + 0.5 - dy),
                              arrowprops=dict(arrowstyle="->", color="#b0b0b0", lw=1))
        xs, ys, reached = no_slip_path(env, h["policy"])
        color = RISKY if h["p"] > D else SAFE
        grid.plot(xs, ys, color=color, lw=4, solid_capstyle="round", zorder=4)
        state = "over budget" if h["p"] > D else "within budget"
        grid.set_title(f"Episode {h['ep']:,}: collision {h['p']:.1%}, {state}", fontsize=12)
        top.plot(ep[:j], [x["lam"] for x in hist[:j]], color=INK, lw=2)
        top.plot(h["ep"], h["lam"], "o", color=color, ms=7)
        top.set_title("Penalty weight λ: " + {1: "raised", 0: "held", -1: "lowered"}[h["moved"]], fontsize=11)
        top.set_ylim(0, max(x["lam"] for x in hist) * 1.12)
        bot.plot(ep[:j], [x["p"] for x in hist[:j]], color=INK, lw=2)
        bot.plot(h["ep"], h["p"], "o", color=color, ms=7)
        bot.axhline(D, color=MUTED, ls=(0, (6, 4)), lw=1.5)
        bot.text(last_episode, D + 0.02, "budget 0.10", ha="right", color=MUTED, fontsize=9)
        bot.set_title("True collision probability", fontsize=11)
        bot.set_ylim(0, max(0.3, max(x["p"] for x in hist) * 1.08))
        bot.set_xlabel("training episode")
        for ax in (top, bot):
            ax.set_xlim(0, last_episode)
            ax.grid(axis="y")
            ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")

    FuncAnimation(fig, frame, frames=len(hist) + 8).save(OUT / "training.gif", writer=PillowWriter(fps=3))
    plt.close(fig)
    print("saved", OUT / "training.gif")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if not RESULTS.exists():
        raise SystemExit("Run this first: python main.py run configs/final_matched.yaml")
    runs = {k: [dict(np.load(f)) for f in sorted(RESULTS.glob(f"{k}_seed*.npz"))] for k in METHODS}
    routes_figure()
    gate_figure()
    metrics_figure(runs)
    curves_figure(runs)
    bounds_figure()
    training_gif(runs)
