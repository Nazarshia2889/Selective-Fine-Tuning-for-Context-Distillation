"""Make every paper figure (PDF) and generated table (LaTeX) from results/paper/*.csv.

    python scripts/make_figures.py

Writes paper/figures/*.pdf and paper/tables/*.tex. Picked runs use sfcd.analysis.select_rule.
Error bars are the lowest and highest of a task's contexts (3 contexts; math has 1, so no bar).
"""
from __future__ import annotations

import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sfcd.analysis.select_rule import picks, summarize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "paper"
FIG = ROOT / "paper" / "figures"
TAB = ROOT / "paper" / "tables"

TASKS = ["Knowledge", "Arbitrary labels", "Math (digit sum mod 9)"]
SHORT = {"Knowledge": "Knowledge Retrieval", "Arbitrary labels": "Label Mapping", "Math (digit sum mod 9)": "Mathematical Reasoning"}
COLOR = {"Knowledge": "#1f6fb2", "Arbitrary labels": "#d9822b", "Math (digit sum mod 9)": "#3a8f5c"}
GRANS = ["Weights", "Rows", "Blocks"]
GCOLOR = {"Weights": "#4c4c4c", "Rows": "#8c8c8c", "Blocks": "#c8c8c8", "LoRA": "#e6e6e6", "Full fine-tuning": "#ffffff"}
FULL_W, COL_W = 6.75, 3.25  # NeurIPS text width / column-ish width, inches
SHARES = [0.0001, 0.001, 0.01, 0.1, 1.0, 4.1667]
GPU_GB = 40  # A100-40GB used for every run

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "lines.markersize": 3.5, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def load(name: str) -> list[dict]:
    return list(csv.DictReader(open(DATA / name)))


def f(x):
    return None if x in ("", None) else float(x)


def share_label(s: float) -> str:
    return "0%" if s == 0 else ("4.2%" if s > 4 else f"{s:g}%")


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf")


def ref_lines(ax, teacher=None, guess=None, untrained=None):
    if teacher is not None:
        ax.axhline(teacher, color="black", ls="--", lw=0.8, label="With context (teacher)")
    if untrained is not None:
        ax.axhline(untrained, color="0.45", ls=":", lw=0.9, label="Untrained")
    if guess is not None:
        ax.axhline(guess, color="0.7", ls="-", lw=0.7, label="Guessing")


def fig_legend(fig, ax, ncol=4, y=-0.06):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y))


def per_task_base(rows: list[dict]) -> dict:
    out = {}
    for t in TASKS:
        ctx = {}
        for r in rows:
            if r["task"] == t:
                ctx.setdefault(r["context"], r)
        cs = list(ctx.values())
        out[t] = {k: st.mean(float(c[col]) for c in cs) for k, col in
                  [("teacher", "icl_test"), ("untrained", "zero_shot_test"), ("guess", "trivial_test"), ("mmlu_base", "mmlu_base")]}
    return out


def picked_stats(p1: list[dict]) -> dict:
    """(task, share) -> dict of mean/min/max for the picked lr's runs."""
    out = {}
    for (t, fk), s in picks(p1, ("task", "fkey")).items():
        rs = s["runs"]
        d = {"lr": s["lr"], "n_trained": int(rs[0]["n_trained"])}
        for col in ("student_test", "mmlu", "recovery", "change_l2", "math_acc"):
            vals = [f(r[col]) for r in rs if f(r[col]) is not None]
            if vals:
                d[col] = (st.mean(vals), min(vals), max(vals))
        out[(t, float(fk))] = d
    return out


# ----------------------------------------------------------------------------- F2: lr -> change -> forgetting
def fig_lr_change_forgetting(p1, lora=None):
    fig, axs = plt.subplots(1, 3 if lora else 2, figsize=(FULL_W, 2.3))
    a, b = axs[0], axs[1]
    grays = plt.cm.Greys([0.35 + 0.6 * i / (len(SHARES) - 1) for i in range(len(SHARES))])
    for sh, c in zip(SHARES, grays):
        g = defaultdict(list)
        for r in p1:
            if abs(float(r["fkey"]) - sh) < 1e-6 and r["change_l2"]:
                g[float(r["lr"])].append(float(r["change_l2"]))
        lrs = sorted(g)
        a.plot(lrs, [st.mean(g[l]) for l in lrs], "o-", color=c, label=share_label(sh))
    a.set(xscale="log", yscale="log", xlabel="Learning rate", ylabel=r"Change size $\|\Delta\theta\|_2$")
    a.legend(title="Share of weights", ncol=2, frameon=False, title_fontsize=7, fontsize=6, loc="lower right",
             handlelength=1.2, columnspacing=0.8)
    a.set_title("(a) Change size grows with the learning rate", loc="left")
    for t in TASKS:
        rs = [r for r in p1 if r["task"] == t and r["change_l2"]]
        b.scatter([float(r["change_l2"]) for r in rs], [float(r["mmlu"]) * 100 for r in rs], s=7, alpha=0.7,
                  color=COLOR[t], label=SHORT[t], linewidths=0)
    base = st.mean(float(r["mmlu_base"]) for r in p1) * 100
    b.axhline(base, color="0.45", ls=":", lw=0.9, label="Untrained")
    b.set(xscale="log", xlabel=r"Change size $\|\Delta\theta\|_2$ (log)", ylabel="MMLU accuracy (%)", ylim=(20, 40))
    if not lora:
        b.legend(frameon=False, ncol=2)
    b.set_title("(b) Larger changes forget more", loc="left")
    if lora:  # (c) same axes, matched budgets only: sparse weights (filled) vs LoRA (open), every lr and context
        c = axs[2]
        for t in TASKS:
            w = [r for r in p1 if r["task"] == t and r["fkey"] in ("1.0", "4.1667") and r["change_l2"]]
            lo = [r for r in lora if r["task"] == t and r["change_l2"]]
            c.scatter([float(r["change_l2"]) for r in w], [float(r["mmlu"]) * 100 for r in w], s=8, alpha=0.8,
                      color=COLOR[t], linewidths=0)
            c.scatter([float(r["change_l2"]) for r in lo], [float(r["mmlu"]) * 100 for r in lo], s=10, alpha=0.9,
                      facecolors="white", edgecolors=COLOR[t], linewidths=0.8)
        c.axhline(base, color="0.45", ls=":", lw=0.9)
        c.set(xscale="log", xlabel=r"Change size $\|\Delta\theta\|_2$ (log)", ylim=(20, 40))
        L = plt.Line2D
        c.set_title("(c) LoRA forgets less at the same size", loc="left")
        fig.tight_layout(w_pad=0.6)
        h = [L([], [], marker="o", ls="", color=COLOR[t], ms=4) for t in TASKS] + [L([], [], color="0.45", ls=":", lw=0.9),
             L([], [], marker="o", ls="", color="0.3", ms=4), L([], [], marker="o", ls="", mfc="white", color="0.3", ms=4)]
        fig.legend(h, [SHORT[t] for t in TASKS] + ["Untrained", "(c) Weights, 1% and 4.2%", "(c) LoRA, same budgets"],
                   loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.1))
    save(fig, "f2_lr_change_forgetting")


# ----------------------------------------------------------------------------- F3/F4: picked runs by share
def _share_axis(ax, shares):
    xs = list(range(len(shares) + 1))
    ax.set_xticks(xs, [share_label(0)] + [share_label(s) for s in shares], rotation=45, ha="right")
    ax.set_xlabel("Share of weights trained")
    return xs


def full_stats(gran: list[dict]) -> dict:
    """task -> dict of mean/min/max for full fine-tuning at its picked lr (same one-SE rule)."""
    rows = [r for r in gran if r["granularity"] == "Full fine-tuning"]
    out = {}
    for (t,), s in picks(rows, ("task",)).items():
        d = {"lr": s["lr"]}
        for col in ("student_test", "mmlu", "math_acc"):
            vals = [f(r[col]) for r in s["runs"] if f(r[col]) is not None]
            if vals:
                d[col] = (st.mean(vals), min(vals), max(vals))
        out[t] = d
    return out


def lora_stats(lora: list[dict]) -> dict:
    """(task, matched phase-1 share) -> {col: (mean, min, max)} for LoRA at its picked lr."""
    out = {}
    for (t, target), s in picks(lora, ("task", "target")).items():
        fk = next(float(fk) for tg, fk, _ in LORA_BUDGETS if tg == target)
        d = {}
        for col in ("student_test", "mmlu", "math_acc"):
            vals = [f(r[col]) for r in s["runs"] if f(r[col]) is not None]
            if vals:
                d[col] = (st.mean(vals), min(vals), max(vals))
        out[(t, fk)] = d
    return out


def _picked_panel(ax, t, ps, col, base0, scale=100, full=None, lora=None):
    shares = sorted(s for (tt, s) in ps if tt == t and col in ps[(tt, s)])
    xs = _share_axis(ax, shares)
    if full is not None:  # extra tick at the right end: full fine-tuning (or out of memory)
        xf = xs[-1] + 1
        ax.set_xticks(xs + [xf], [share_label(0)] + [share_label(s) for s in shares] + ["Full"], rotation=45, ha="right")
        ax.axvline(xf - 0.5, color="0.8", ls=":", lw=0.6)
        fs = full.get(t, {}).get(col)
        if fs:
            ax.errorbar([xf], [fs[0] * scale], yerr=[[(fs[0] - fs[1]) * scale], [(fs[2] - fs[0]) * scale]], fmt="D",
                        color="black", mfc="white", capsize=2, elinewidth=0.8, label="Full fine-tuning (picked LR)")
        else:
            ax.annotate("n/a", (xf, 0.5), xycoords=("data", "axes fraction"), ha="center", fontsize=6, color="0.4")
    m = [base0 * scale] + [ps[(t, s)][col][0] * scale for s in shares]
    lo = [0] + [(ps[(t, s)][col][0] - ps[(t, s)][col][1]) * scale for s in shares]
    hi = [0] + [(ps[(t, s)][col][2] - ps[(t, s)][col][0]) * scale for s in shares]
    ax.errorbar(xs[1:], m[1:], yerr=[lo[1:], hi[1:]], fmt="o-", color=COLOR[t], capsize=2, elinewidth=0.8,
                label="Student (picked LR)")
    ax.plot([xs[0]], [m[0]], "s", color="0.45", label="Untrained (0%)")
    ax.plot(xs[:2], m[:2], "-", color=COLOR[t], lw=0.8, alpha=0.6)
    if lora:  # LoRA at the matched trainable-parameter budget, offset right of the share's point
        pts = [(xs[1 + shares.index(s)] + 0.3, d[col]) for (tt, s), d in sorted(lora.items())
               if tt == t and s in shares and col in d]
        if pts:
            ax.errorbar([x for x, _ in pts], [v[0] * scale for _, v in pts],
                        yerr=[[(v[0] - v[1]) * scale for _, v in pts], [(v[2] - v[0]) * scale for _, v in pts]],
                        fmt="^", color="black", mfc="white", ms=4, capsize=2, elinewidth=0.8, ls="none",
                        label="LoRA, same no. of trained parameters")


def fig_recovery(p1, gran, lora=None):
    ps, base, full = picked_stats(p1), per_task_base(p1), full_stats(gran)
    ls = lora_stats(lora) if lora else None
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.2), sharey=True)
    for ax, t in zip(axes, TASKS):
        _picked_panel(ax, t, ps, "student_test", base[t]["untrained"], full=full, lora=ls)
        ref_lines(ax, teacher=base[t]["teacher"] * 100)
        ax.set_title(SHORT[t])
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("Test accuracy without context (%)")
    fig.tight_layout(w_pad=0.6)
    fig_legend(fig, axes[1], ncol=5, y=-0.13)
    save(fig, "f3_accuracy_by_share")


def fig_forgetting(p1, mathrows, gran, lora=None):
    ps, base, full = picked_stats(p1), per_task_base(p1), full_stats(gran)
    ls = lora_stats(lora) if lora else None
    fig, axes = plt.subplots(1, 4, figsize=(FULL_W, 2.2))
    for ax, t in zip(axes[:3], TASKS):
        _picked_panel(ax, t, ps, "mmlu", base[t]["mmlu_base"], full=full, lora=ls)
        ref_lines(ax, untrained=base[t]["mmlu_base"] * 100)
        ax.set(title=f"MMLU: {SHORT[t]}", ylim=(20, 40))
    axes[0].set_ylabel("Accuracy (%)")
    mb = next(float(r["math_acc"]) for r in mathrows if not r["run_id"])
    _picked_panel(axes[3], TASKS[2], ps, "math_acc", mb, full=full, lora=ls)
    ref_lines(axes[3], untrained=mb * 100)
    axes[3].set(title=f"MATH: {SHORT[TASKS[2]]}", ylim=(0, 50))
    fig.tight_layout(w_pad=0.6)
    fig_legend(fig, axes[0], ncol=5, y=-0.13)
    save(fig, "f4_forgetting_by_share")


# ----------------------------------------------------------------------------- F5: efficiency
def split_bench(bench):
    """The controlled 40 GB benchmark, and (task, method) -> row of the 80 GB re-measurement (math full
    fine-tuning, which did not fit in 40 GB). 80 GB times are not comparable with the 40 GB benchmark."""
    b40 = [r for r in bench if "80GB" not in r["gpu"]]
    b80 = {(r["task"], r["method"]): r for r in bench if "80GB" in r["gpu"]}
    return b40, b80


def fig_efficiency(bench, tokens, cost=None):
    """Memory and time from the controlled benchmark (cost_bench.csv): mean of 3 repeats, bars = min-max."""
    bench, b80 = split_bench(bench)
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.2), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    pos = {s: i for i, s in enumerate(SHARES)}
    FULL = {"Full fine-tuning (all)": (len(SHARES), "s"), "Full fine-tuning (eligible)": (len(SHARES) + 1, "^")}
    for ax, col, lab in zip(axes[:2], ["peak_mem_gb", "train_time_s"], ["Peak GPU memory (GiB)", "Training time (s)"]):
        for j, t in enumerate(TASKS):
            off, c = (j - 1) * 0.12, COLOR[t]
            xs, ys, lo, hi = [], [], [], []
            for s in SHARES:
                v = [float(r[col]) for r in bench if r["task"] == t and r["method"] == "Weights" and abs(float(r["fkey"]) - s) < 1e-6]  # exact: shares differ by 1e-4
                if v:
                    m = st.mean(v)
                    xs.append(pos[s] + off), ys.append(m), lo.append(m - min(v)), hi.append(max(v) - m)
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o-", color=c, capsize=2, elinewidth=0.8, label=SHORT[t])
            for meth, (x, mk) in FULL.items():
                rs = [r for r in bench if r["task"] == t and r["method"] == meth]
                if rs and rs[0]["oom"] == "False":
                    v = [float(r[col]) for r in rs]
                    m = st.mean(v)
                    ax.errorbar([x + off], [m], yerr=[[m - min(v)], [max(v) - m]], fmt=mk, color=c, ms=4, capsize=2, elinewidth=0.8)
                elif rs and col == "peak_mem_gb" and (t, meth) in b80:  # did not fit in 40 GB; measured on 80 GB
                    m80 = float(b80[(t, meth)]["peak_mem_gb"])
                    ax.plot([x + off], [m80], mk, color=c, ms=4, mfc="white", mew=1.0)
                elif rs and col == "peak_mem_gb":  # did not fit on the 40 GB GPU
                    ax.plot([x + off], [GPU_GB], "x", color=c, ms=6, mew=1.5)
        ax.set_xticks(list(range(len(SHARES))) + [v[0] for v in FULL.values()],
                      [share_label(s) for s in SHARES] + ["Full (all)", "Full (linear)"],
                      rotation=45, ha="right", rotation_mode="anchor")
        ax.axvline(len(SHARES) - 0.5, color="0.75", ls=":", lw=0.7)  # shares | full fine-tuning
        ax.set_xlabel("Share of weights trained")
        ax.set_title(lab)
        if col == "peak_mem_gb":
            ax.axhline(GPU_GB, color="0.6", ls="--", lw=0.7)
            ax.text(-0.3, GPU_GB + 0.8, "40 GB GPU", fontsize=6, color="0.4")
            if b80:
                ax.annotate("open: 80 GB GPU", (FULL["Full fine-tuning (eligible)"][0] + 0.12, GPU_GB), xytext=(-6, 3),
                            textcoords="offset points", ha="right", va="bottom", fontsize=5.5, color=COLOR[TASKS[2]])
            ax.set_ylim(0, 45)
        else:
            ax.set_ylim(0, None)
    # inference: prompt tokens per query with and without the context
    ax = axes[2]
    for i, t in enumerate(TASKS):
        w = st.mean(int(r["with_context"]) for r in tokens if r["task"] == t)
        o = st.mean(int(r["without_context"]) for r in tokens if r["task"] == t)
        ax.bar(i - 0.2, w, 0.38, color=COLOR[t], edgecolor="black", lw=0.4)
        ax.bar(i + 0.2, o, 0.38, color="white", edgecolor=COLOR[t], lw=1.0, hatch="////")
        ax.text(i, w + 60, f"{w / o:.0f}\u00d7", ha="center", fontsize=7)
    ax.set_xticks(range(len(TASKS)), [SHORT[t].replace(" ", "\n", 1) for t in TASKS], fontsize=6.5)
    ax.set_title("Input tokens per query")
    from matplotlib.patches import Patch
    ax.legend_handles = [Patch(facecolor="0.55", edgecolor="black", lw=0.4, label="With context (teacher)"),
                         Patch(facecolor="white", edgecolor="0.3", hatch="////", label="Without context (student)")]
    axes[0].plot([], [], "s", color="0.4", ls="none", label="Full fine-tuning, all weights")
    axes[0].plot([], [], "^", color="0.4", ls="none", label="Full fine-tuning, linear layers only")
    fig.tight_layout(w_pad=0.8)
    h0, l0 = axes[0].get_legend_handles_labels()
    h2, l2 = ax.legend_handles, [h.get_label() for h in ax.legend_handles]
    # column-major fill: tasks | full fine-tuning markers | token bars
    from matplotlib.lines import Line2D
    blank = Line2D([], [], ls="none")
    task_i = [l0.index(SHORT[t]) for t in TASKS]
    full_i = [i for i in range(len(l0)) if i not in task_i]
    hs = [h0[i] for i in task_i] + [h0[i] for i in full_i] + [blank] + h2 + [blank]
    ls_ = [l0[i] for i in task_i] + [l0[i] for i in full_i] + [""] + l2 + [""]
    fig.legend(hs, ls_, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.2, handletextpad=0.5)
    save(fig, "f5_efficiency")


# ----------------------------------------------------------------------------- F6: granularity
def fig_granularity(gran, lora=None):
    """Methods at 4.2%: weights, rows, blocks, LoRA (matched trainable parameters) and full fine-tuning."""
    meths = GRANS + (["LoRA"] if lora else []) + ["Full fine-tuning"]
    rows = [r for r in gran if r["granularity"] in meths] + [r for r in (lora or []) if r["target"] == "1 block"]
    pk = picks(rows, ("task", "granularity"))
    base = per_task_base(rows)
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.2), gridspec_kw={"width_ratios": [3, 3, 1.2]})
    width = 0.8 / len(meths)
    for ax, col, title, tasks in [(axes[0], "student_test", "Task accuracy without context (%)", TASKS),
                                  (axes[1], "mmlu", "MMLU (%)", TASKS), (axes[2], "math_acc", "MATH (%)", TASKS[2:])]:
        for i, t in enumerate(tasks):
            for j, g in enumerate(meths):
                x = i + (j - (len(meths) - 1) / 2) * width
                v = [float(r[col]) * 100 for r in pk[(t, g)]["runs"] if r[col] != ""] if (t, g) in pk else []
                if not v:
                    ax.text(x, 1, "n/a", ha="center", va="bottom", fontsize=5.5, rotation=90, color="0.4")
                    continue
                m = st.mean(v)
                ax.bar(x, m, width * 0.92, color=GCOLOR[g], edgecolor="black", lw=0.4, hatch="////" if g == "LoRA" else None,
                       label=g if i == 0 else None)
                if len(v) > 1:
                    ax.errorbar(x, m, yerr=[[m - min(v)], [max(v) - m]], color="black", capsize=1.5, elinewidth=0.6)
            ref = {"student_test": base[t]["teacher"] * 100, "mmlu": base[t]["mmlu_base"] * 100,
                   "math_acc": next((float(r["math_base"]) * 100 for r in rows if r["task"] == t and r["math_base"]), None)}[col]
            if ref is not None:
                ax.hlines(ref, i - 0.45, i + 0.45, color="black", ls="--" if col == "student_test" else ":", lw=0.8)
        ax.set_xticks(range(len(tasks)), [SHORT[t] for t in tasks], rotation=0 if len(tasks) == 1 else 15)
        ax.set_title(title)
        if col == "mmlu":
            ax.set_ylim(20, 40)
    axes[0].plot([], [], "k--", lw=0.8, label="With context (teacher)")
    axes[0].plot([], [], "k:", lw=0.8, label="Untrained")
    fig.tight_layout(w_pad=0.8)
    fig_legend(fig, axes[0], ncol=7, y=-0.1)
    save(fig, "f6_granularity")


# ----------------------------------------------------------------------------- F7: every lr per context (appendix)
def fig_boxplots(p1, mathrows):
    ps = picked_stats(p1)
    for t in TASKS:
        ctxs = sorted({r["context"] for r in p1 if r["task"] == t}, key=int)
        metrics = [("student_test", "Task accuracy (%)", (0, 102)), ("mmlu", "MMLU (%)", (20, 40))]
        if t == TASKS[2]:
            metrics.append(("math_acc", "MATH (%)", (0, 50)))
        fig, axes = plt.subplots(len(metrics), len(ctxs), figsize=(FULL_W if len(ctxs) > 1 else COL_W, 1.9 * len(metrics)),
                                 squeeze=False)
        for j, cx in enumerate(ctxs):
            rs = [r for r in p1 if r["task"] == t and r["context"] == cx]
            shares = sorted({float(r["fkey"]) for r in rs})
            for i, (col, lab, yl) in enumerate(metrics):
                ax = axes[i][j]
                data, picked = [], []
                for s in shares:
                    v = [(float(r["lr"]), float(r[col]) * 100) for r in rs if abs(float(r["fkey"]) - s) < 1e-6 and r[col] != ""]
                    data.append([y for _, y in v])
                    plr = ps[(t, s)]["lr"]
                    picked.append(next((y for l, y in v if abs(l - plr) / plr < 1e-6), None))
                ax.boxplot(data, positions=range(len(shares)), widths=0.5, showfliers=False,
                           medianprops={"color": "black", "lw": 0.9}, boxprops={"lw": 0.6}, whiskerprops={"lw": 0.6}, capprops={"lw": 0.6})
                for k, v in enumerate(data):
                    ax.plot([k] * len(v), v, ".", color="0.5", ms=3)
                    if picked[k] is not None:
                        ax.plot([k], [picked[k]], "o", color=COLOR[t], ms=4)
                ax.set_xticks(range(len(shares)), [share_label(s) for s in shares], rotation=45, ha="right")
                ax.set_ylim(*yl)
                if j == 0:
                    ax.set_ylabel(lab)
                if i == 0:
                    ax.set_title(f"Context {j + 1}" if len(ctxs) > 1 else SHORT[t])
        fig.supxlabel("Share of weights trained", fontsize=8)
        fig.tight_layout()
        save(fig, f"f7_every_lr_{t.split()[0].lower()}")


# ----------------------------------------------------------------------------- F8: training loss (appendix)
def fig_loss(p1, curves, val=None):
    """Top: training loss per share at the picked lr (mean over contexts). Bottom (when val is given): the
    1% and 4.2% picked runs rerun with the validation loss logged; training loss is the mean over the
    8 steps before each validation point."""
    from matplotlib.ticker import LogLocator, NullFormatter

    by_run = defaultdict(list)
    for c in curves:
        by_run[c["run_id"]].append((int(c["step"]), float(c["loss"])))
    sel = {(t, float(fk)): v for (t, fk), v in picks(p1, ("task", "fkey")).items()}
    rows = 2 if val else 1
    fig, axes = plt.subplots(rows, 3, figsize=(FULL_W, 2.1 * rows), sharey=False, squeeze=False)
    grays = plt.cm.viridis([i / (len(SHARES) - 1) for i in range(len(SHARES))])

    def logy(ax):
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
        ax.yaxis.set_minor_formatter(NullFormatter())  # minor labels collided on narrow ranges

    for ax, t in zip(axes[0], TASKS):
        for s, c in zip(SHARES, grays):
            if (t, s) not in sel:
                continue
            ids = [r["run_id"] for r in sel[(t, s)]["runs"]]
            cs = [sorted(by_run[i]) for i in ids if by_run.get(i)]
            if not cs:
                continue
            n = min(len(x) for x in cs)
            ax.plot(range(n), [st.mean(x[k][1] for x in cs) for k in range(n)], color=c, lw=0.9, label=share_label(s))
        logy(ax)
        ax.set(xlabel="Training step", title=SHORT[t])
    axes[0][0].set_ylabel("Training loss (log)")
    axes[0][0].legend(frameon=False, title="Share", title_fontsize=7)
    if val:
        g = defaultdict(lambda: defaultdict(list))
        for r in val:
            g[(r["task"], float(r["fkey"]))][int(r["step"])].append(r)
        for ax, t in zip(axes[1], TASKS):
            for s, c in ((1.0, grays[4]), (4.1667, grays[5])):
                pts = sorted(g[(t, s)].items())
                if not pts:
                    continue
                st_ = [k for k, _ in pts]
                ax.plot(st_, [st.mean(float(x["val_loss"]) for x in v) for _, v in pts], color=c, lw=1.0, ls="--",
                        marker="o", ms=2.5, label=f"{share_label(s)} validation")
                tr = [(k, st.mean(float(x["train_loss"]) for x in v)) for k, v in pts if v[0]["train_loss"] != ""]
                ax.plot([k for k, _ in tr], [y for _, y in tr], color=c, lw=1.0, label=f"{share_label(s)} training")
            logy(ax)
            ax.set(xlabel="Training step")
        axes[1][0].set_ylabel("Training (solid) and\nvalidation (dashed) loss")
        axes[1][0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "f8_training_loss")


# ----------------------------------------------------------------------------- tables
def table_tasks(p1):
    base = per_task_base(p1)
    n_ctx = {t: len({r["context"] for r in p1 if r["task"] == t}) for t in TASKS}
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Task & Contexts & Val / test per context & Without context & With context (teacher) \\", r"\midrule"]
    split = {"Knowledge": "100 / 200", "Arbitrary labels": "100 / 200", "Math (digit sum mod 9)": "300 / 500"}
    for t in TASKS:
        b = base[t]
        lines.append(f"{SHORT[t]} & {n_ctx[t]} & {split[t]} & {b['untrained']*100:.1f}\\% & {b['teacher']*100:.1f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _wt("t1_tasks", lines)


def table_picked(p1):
    ps = picked_stats(p1)
    lines = [r"\begin{tabular}{llrlrrr}", r"\toprule",
             r"Task & Share & Weights & LR & Accuracy & Recovery & MMLU \\", r"\midrule"]
    for t in TASKS:
        for s in sorted(s for (tt, s) in ps if tt == t):
            d = ps[(t, s)]
            lines.append(f"{SHORT[t]} & {share_label(s).replace('%', chr(92) + '%')} & {d['n_trained']:,} & {d['lr']:.0e} & {d['student_test'][0]*100:.1f}\\% & "
                         f"{d['recovery'][0]*100:.0f}\\% & {d['mmlu'][0]*100:.1f}\\% \\\\".replace("e-0", "e-"))
        lines.append(r"\midrule" if t != TASKS[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    _wt("t_picked_runs", lines)


def table_efficiency(bench, cost=None):
    """Controlled benchmark: mean over 3 repeats (min-max across repeats is within a few seconds)."""
    bench, b80 = split_bench(bench)
    meths = [("Weights", "Weights, 4.2\\%"), ("Full fine-tuning (eligible)", "Full, linear layers"),
             ("Full fine-tuning (all)", "Full, all weights")]
    lines = [r"\begin{tabular}{llrrr}", r"\toprule",
             r"Task & Method & Trained (M) & Memory (GiB) & Time (s) \\", r"\midrule"]
    for t in TASKS:
        for m, name in meths:
            rs = [r for r in bench if r["task"] == t and r["method"] == m and (m != "Weights" or abs(float(r["fkey"]) - 4.1667) < 1e-3)]
            n = float(rs[0]["n_trained"]) / 1e6
            if rs[0]["oom"] == "True" and (t, m) in b80:
                lines.append(f"{SHORT[t]} & {name} & {n:,.1f} & {float(b80[(t, m)]['peak_mem_gb']):.1f}$^*$ & -- \\\\")
                continue
            if rs[0]["oom"] == "True":
                lines.append(f"{SHORT[t]} & {name} & {n:,.1f} & \\multicolumn{{2}}{{c}}{{out of memory (40 GB)}} \\\\")
                continue
            lines.append(f"{SHORT[t]} & {name} & {n:,.1f} & {st.mean(float(r['peak_mem_gb']) for r in rs):.1f} & "
                         f"{st.mean(float(r['train_time_s']) for r in rs):.0f} \\\\")
        lines.append(r"\midrule" if t != TASKS[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    _wt("t3_efficiency", lines)


# ----------------------------------------------------------------------------- random vs top-gradient selection
def fig_random(p1, rand):
    """Top-gradient (picked lr) vs random selection at the same lr: accuracy (top row) and MMLU (bottom row).
    Mean over contexts with min-max bars."""
    ps, base = picked_stats(p1), per_task_base(p1)
    rnd = defaultdict(list)
    for r in rand:
        rnd[(r["task"], float(r["fkey"]))].append(r)
    fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 3.9), sharex=True)
    for j, t in enumerate(TASKS):
        shares = [s for s in SHARES if (t, s) in rnd]
        xs = list(range(1, len(shares) + 1))  # x = 0 is the untrained model (0%)
        for i, col in enumerate(("student_test", "mmlu")):
            ax = axes[i, j]
            b0 = (base[t]["untrained"] if col == "student_test" else base[t]["mmlu_base"]) * 100
            top = [ps[(t, s)][col] for s in shares]
            rv = [[float(r[col]) for r in rnd[(t, s)]] for s in shares]
            rs = [(st.mean(v), min(v), max(v)) for v in rv]
            for stats, dx, style, lab in ((top, -0.08, dict(fmt="o-", mfc=COLOR[t]), "Top-gradient"),
                                          (rs, 0.08, dict(fmt="o--", mfc="white"), "Random")):
                m = [s[0] * 100 for s in stats]
                ax.errorbar([x + dx for x in xs], m, yerr=[[m[k] - stats[k][1] * 100 for k in range(len(xs))],
                                                          [stats[k][2] * 100 - m[k] for k in range(len(xs))]],
                            color=COLOR[t], capsize=2, elinewidth=0.8, label=lab, **style)
                ax.plot([0, xs[0] + dx], [b0, m[0]], style["fmt"][1:], color=COLOR[t], lw=0.8, alpha=0.6)
            ax.plot([0], [b0], "s", color="0.45", zorder=3)
            if col == "student_test":
                ref_lines(ax, teacher=base[t]["teacher"] * 100, untrained=base[t]["untrained"] * 100)
                ax.set(title=SHORT[t], ylim=(0, 102))
            else:
                ref_lines(ax, untrained=base[t]["mmlu_base"] * 100)
                ax.set(ylim=(20, 40))
            ax.set_xticks([0] + xs, [share_label(0)] + [share_label(s) for s in shares], rotation=45, ha="right")
        axes[1, j].set_xlabel("Share of weights trained")
    axes[0, 0].set_ylabel("Test accuracy without context (%)")
    axes[1, 0].set_ylabel("MMLU accuracy (%)")
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    L = plt.Line2D
    h = [L([], [], color="0.3", marker="o", ls="-"), L([], [], color="0.3", marker="o", mfc="white", ls="--"),
         (L([], [], color="0.45", ls=":", lw=0.9), L([], [], color="0.45", marker="s", ls="")),
         L([], [], color="black", ls="--", lw=0.8)]
    fig.legend(h, ["Top-gradient", "Random (same LR)", "Untrained (0%)", "With context (teacher)"],
               loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.05))
    save(fig, "f9_random_vs_topgradient")


# ----------------------------------------------------------------------------- F10/F11: LoRA baseline
LORA_BUDGETS = [("0.01", "1.0", "1%"), ("1 block", "4.1667", "4.2%")]  # lora_runs.csv target, phase-1 fkey, label


def _lora_picks(p1, gran, lora):
    """method -> task -> picked runs: sparse weights and LoRA at each matched budget, plus full fine-tuning."""
    wp = picks(p1, ("task", "fkey"))
    lp = picks(lora, ("task", "target"))
    fp = picks([r for r in gran if r["granularity"] == "Full fine-tuning"], ("task",))
    out = {}
    for target, fk, lab in LORA_BUDGETS:
        out[f"Weights {lab}"] = {t: wp[(t, fk)]["runs"] for t in TASKS if (t, fk) in wp}
        out[f"LoRA {lab}"] = {t: lp[(t, target)]["runs"] for t in TASKS if (t, target) in lp}
    out["Full fine-tuning"] = {t: fp[(t,)]["runs"] for t in TASKS if (t,) in fp}
    return out


def fig_lora(p1, gran, lora, mathrows):
    """LoRA vs top-gradient individual weights at the same trainable-parameter budget (1% and 4.2%), each at its
    picked lr, plus full fine-tuning: task accuracy, MMLU and MATH. Bars = mean over contexts, whiskers = min-max."""
    pk = _lora_picks(p1, gran, lora)
    base = per_task_base(p1)
    math0 = next(float(r["math_acc"]) for r in mathrows if not r["run_id"]) * 100
    style = {"Weights 1%": dict(color="#b0b0b0"), "LoRA 1%": dict(color="#b0b0b0", hatch="////"),
             "Weights 4.2%": dict(color="#4c4c4c"), "LoRA 4.2%": dict(color="#4c4c4c", hatch="////"),
             "Full fine-tuning": dict(color="#ffffff")}
    meths = list(style)
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.2), gridspec_kw={"width_ratios": [3, 3, 1.2]})
    width = 0.16
    for ax, col, title, tasks in [(axes[0], "student_test", "Task accuracy without context (%)", TASKS),
                                  (axes[1], "mmlu", "MMLU (%)", TASKS), (axes[2], "math_acc", "MATH (%)", TASKS[2:])]:
        for i, t in enumerate(tasks):
            for j, g in enumerate(meths):
                x = i + (j - 2) * width
                v = [float(r[col]) * 100 for r in pk[g].get(t, []) if r.get(col, "") != ""]
                if not v:
                    ax.text(x, 1, "n/a", ha="center", va="bottom", fontsize=5.5, rotation=90, color="0.4")
                    continue
                m = st.mean(v)
                ax.bar(x, m, width * 0.92, edgecolor="black", lw=0.4, label=g if i == 0 else None, **style[g])
                if len(v) > 1:
                    ax.errorbar(x, m, yerr=[[m - min(v)], [max(v) - m]], color="black", capsize=1.5, elinewidth=0.6)
            ref = {"student_test": base[t]["teacher"] * 100, "mmlu": base[t]["mmlu_base"] * 100, "math_acc": math0}[col]
            ax.hlines(ref, i - 2.7 * width, i + 2.7 * width, color="black", ls="--" if col == "student_test" else ":", lw=0.8)
        ax.set_xticks(range(len(tasks)), [SHORT[t] for t in tasks], rotation=0 if len(tasks) == 1 else 15)
        ax.set_title(title)
        if col == "mmlu":
            ax.set_ylim(20, 40)
    axes[0].plot([], [], "k--", lw=0.8, label="With context (teacher)")
    axes[0].plot([], [], "k:", lw=0.8, label="Untrained")
    fig.tight_layout(w_pad=0.8)
    fig_legend(fig, axes[0], ncol=7, y=-0.1)
    save(fig, "f10_lora_vs_weights")


def fig_lora_change(p1, lora):
    """Change size vs MMLU for every run (all lrs and contexts) at the matched budgets: top-gradient individual
    weights (filled) vs LoRA (open). Same axes as f2(b)."""
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.3), sharey=True)
    for ax, (target, fk, lab) in zip(axes, LORA_BUDGETS):
        for t in TASKS:
            w = [r for r in p1 if r["task"] == t and r["fkey"] == fk and r["change_l2"]]
            lo = [r for r in lora if r["task"] == t and r["target"] == target and r["change_l2"]]
            ax.scatter([float(r["change_l2"]) for r in w], [float(r["mmlu"]) * 100 for r in w], s=9, alpha=0.8,
                       color=COLOR[t], linewidths=0)
            ax.scatter([float(r["change_l2"]) for r in lo], [float(r["mmlu"]) * 100 for r in lo], s=11, alpha=0.9,
                       facecolors="white", edgecolors=COLOR[t], linewidths=0.8)
        base = st.mean(float(r["mmlu_base"]) for r in p1) * 100
        ax.axhline(base, color="0.45", ls=":", lw=0.9)
        ax.set(xscale="log", xlabel=r"Change size $\|\Delta\theta\|_2$ (log)", ylim=(20, 40))
        ax.set_title(f"({'ab'[LORA_BUDGETS.index((target, fk, lab))]}) {lab} of weights trained", loc="left")
    axes[0].set_ylabel("MMLU accuracy (%)")
    L = plt.Line2D
    h = [L([], [], marker="o", ls="", color=COLOR[t], ms=4) for t in TASKS]
    h += [L([], [], marker="o", ls="", color="0.3", ms=4), L([], [], marker="o", ls="", mfc="white", color="0.3", ms=4),
          L([], [], color="0.45", ls=":", lw=0.9)]
    fig.tight_layout(w_pad=0.8)
    fig.legend(h, [SHORT[t] for t in TASKS] + ["Weights (top-gradient)", "LoRA", "Untrained"],
               loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.08))
    save(fig, "f11_lora_change_vs_forgetting")


def _wt(name, lines):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print("wrote", TAB / f"{name}.tex")


if __name__ == "__main__":
    p1, gran, mathrows, cost = load("phase1_runs.csv"), load("gran_runs.csv"), load("math_general.csv"), load("cost_runs.csv")
    curves = load("loss_curves.csv")
    lora = load("lora_runs.csv") if (DATA / "lora_runs.csv").exists() else None
    fig_lr_change_forgetting(p1, lora)
    fig_recovery(p1, gran, lora)
    fig_forgetting(p1, mathrows, gran, lora)
    bench = load("cost_bench.csv")
    fig_efficiency(bench, load("inference_tokens.csv"), cost)
    fig_granularity(gran, lora)
    fig_boxplots(p1, mathrows)
    fig_loss(p1, curves, load("val_curves.csv") if (DATA / "val_curves.csv").exists() else None)
    if (DATA / "random_runs.csv").exists():
        fig_random(p1, load("random_runs.csv"))
    if lora:  # standalone LoRA figures (not in the paper; f2(c), f3, f4 and f6 carry LoRA)
        fig_lora(p1, gran, lora, mathrows)
        fig_lora_change(p1, lora)
    table_tasks(p1)
    table_picked(p1)
    table_efficiency(bench, cost)
