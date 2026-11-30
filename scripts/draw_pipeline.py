"""Draws images/1_pipeline.png (the architecture diagram used in the README)."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED, LINE = "#1f2933", "#52606d", "#9aa5b1"
BLUE, GREEN, ORANGE, GREY = "#dbeafe", "#dcfce7", "#ffedd5", "#f1f5f9"

fig, ax = plt.subplots(figsize=(13, 6.2), dpi=150)
ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")


def box(x, y, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=color, ec=LINE, lw=1))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=10.5, weight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=8.2, color=MUTED)


def arrow(x1, y1, x2, y2, text="", style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                                 color=MUTED, lw=1.1, linestyle=ls))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, ha="center", fontsize=7.8, color=MUTED)


# ---- ingestion row
ax.text(0.2, 5.85, "INGESTION (offline)", fontsize=9, weight="bold", color=MUTED)
ing = [("Documents", "PDF, DOCX, CSV, TXT"), ("Extract", "page / heading / row"),
       ("Clean", "headers, line breaks"), ("Chunk", "~120 words, overlap"),
       ("Embed", "bge-small-en-v1.5"), ("Store", "ChromaDB + BM25")]
for i, (t, s) in enumerate(ing):
    box(0.2 + i * 2.13, 4.75, 1.8, 0.9, t, s, GREY)
    if i:
        arrow(0.2 + i * 2.13 - 0.33, 5.2, 0.2 + i * 2.13, 5.2)

# ---- agent row
ax.text(0.2, 3.95, "AGENT LOOP (per question)", fontsize=9, weight="bold", color=MUTED)
box(0.2, 2.55, 1.8, 1.1, "Question", "+ chat history", GREY)
box(2.4, 2.55, 2.0, 1.1, "1. Analyze + plan", "intent, sub-questions,\ntool steps (JSON)", BLUE)
box(4.8, 2.55, 2.0, 1.1, "2. Run tools", "max 6 calls", BLUE)
box(7.2, 2.55, 2.0, 1.1, "3. Check evidence", "enough? else rewrite\nqueries, retrieve again", ORANGE)
box(9.6, 2.55, 1.6, 1.1, "4. Generate", "evidence only,\n[source] citations", GREEN)
box(11.4, 2.55, 1.4, 1.1, "5. Evaluate", "faithful?\ncomplete?", GREEN)
for x1, x2 in [(2.0, 2.4), (4.4, 4.8), (6.8, 7.2), (9.2, 9.6), (11.2, 11.4)]:
    arrow(x1, 3.1, x2, 3.1)
# loop-back arrows drawn as arcs above the boxes
for (x1, x2, label) in [(8.2, 5.8, "not enough evidence: rewrite queries"), (12.1, 10.4, "fails: refine once")]:
    ax.add_patch(FancyArrowPatch((x1, 3.65), (x2, 3.65), arrowstyle="-|>", mutation_scale=12, color=MUTED,
                                 lw=1.1, linestyle="--", connectionstyle="arc3,rad=0.45"))
    ax.text((x1 + x2) / 2, 4.28, label, ha="center", fontsize=7.8, color=MUTED)

# tools: one bus line from "Run tools" down to the four tool boxes
tools = [("search_documents", "hybrid dense + BM25 (RRF),\nsplits multi-course questions"),
         ("summarize_document", "LLM summary of one file"),
         ("analyze_data", "one pandas expression\non a schedule table"),
         ("calculator", "safe arithmetic\n(grade weights, %)")]
xs = [0.2 + i * 2.65 for i in range(4)]
ax.plot([5.8, 5.8], [2.55, 1.85], color=MUTED, lw=1.1)
ax.plot([xs[0] + 1.15, xs[-1] + 1.15], [1.85, 1.85], color=MUTED, lw=1.1)
for x, (t, sub) in zip(xs, tools):
    arrow(x + 1.15, 1.85, x + 1.15, 1.35)
    box(x, 0.3, 2.3, 1.05, t, sub, "#ffffff")
ax.text(0.2, 2.0, "TOOLS", fontsize=9, weight="bold", color=MUTED)
box(11.0, 0.3, 1.8, 1.05, "Answer", "+ sources + trace", GREEN)
arrow(12.1, 2.55, 12.1, 1.35)

Path("images").mkdir(exist_ok=True)
fig.savefig("images/1_pipeline.png", bbox_inches="tight", facecolor="white")
print("saved images/1_pipeline.png")
