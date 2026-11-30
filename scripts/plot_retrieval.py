"""Draws images/2_retrieval_results.png from a fresh retrieval evaluation on both question sets."""
import contextlib
import io
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from scripts.eval_retrieval import evaluate

KS = (1, 3, 5)
COLORS = {1: "#84b9f3", 3: "#257de0", 5: "#0f4a96"}       # one hue, light -> dark = small k -> large k
INK, MUTED, GRID = "#1f2933", "#616e7c", "#e4e7eb"

sets = [("Development set", "eval_questions.csv"), ("Held-out set", "holdout_questions.csv")]
results = {}
for title, path in sets:
    with contextlib.redirect_stdout(io.StringIO()):
        results[title] = evaluate(path, KS)

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150, sharey=True)
w = 0.24
for ax, (title, _) in zip(axes, sets):
    res = results[title]
    groups = res.groupby("category")
    cats = list(groups.groups) + ["ALL"]
    for j, k in enumerate(KS):
        vals = [groups[f"hit@{k}"].mean()[c] * 100 for c in cats[:-1]] + [res[f"hit@{k}"].mean() * 100]
        for i, v in enumerate(vals):
            x = i + (j - 1) * (w + 0.03)
            h = max(v, 0.8)                                   # a sliver so 0% is visible
            ax.add_patch(FancyBboxPatch((x - w / 2, 0), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                        mutation_aspect=40, fc=COLORS[k], ec="white", lw=1))
            if k == 5 or v == 0:                              # label only the Hit@5 bars (and zeros)
                ax.text(x, h + 2, f"{v:.0f}%", ha="center", fontsize=8, color=INK)
    n = groups.size()
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([f"{c}\n(n={n[c]})" for c in cats[:-1]] + [f"ALL\n(n={len(res)})"], fontsize=8.5)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(-0.6, len(cats) - 0.4)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels([f"{t}%" for t in (0, 25, 50, 75, 100)])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(title, loc="left", fontsize=11, weight="bold", color=INK)
axes[0].set_ylabel("expected answer in top-k chunks")
handles = [plt.Rectangle((0, 0), 1, 1, fc=COLORS[k]) for k in KS]
fig.legend(handles, [f"Hit@{k}" for k in KS], loc="upper right", ncol=3, frameon=False, fontsize=9)
fig.suptitle("Retrieval: is the evidence in the top-k chunks?", x=0.01, ha="left", fontsize=13,
             weight="bold", color=INK)
fig.text(0.01, 0.905, "Hybrid search (dense + BM25, RRF) with course filter and per-course split. "
         "Answerable questions only. Embedder: TF-IDF + SVD fallback.", fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.9))
Path("images").mkdir(exist_ok=True)
fig.savefig("images/2_retrieval_results.png", facecolor="white")
print("saved images/2_retrieval_results.png")
