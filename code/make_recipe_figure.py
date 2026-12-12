"""
Draws figures/two_stage_recipe.png for Section 4 of the README:
the UltraLong training pipeline (continued pretraining, then instruction tuning).

Run:  python code/make_recipe_figure.py
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

MODEL = "#eef2f7"
STAGE1 = "#ffe4b8"
STAGE2 = "#d7ecdc"
EDGE = "#4a5568"

fig, ax = plt.subplots(figsize=(12, 3.4))
ax.set_xlim(0, 12)
ax.set_ylim(0, 3.4)
ax.axis("off")


def box(x, w, title, body, color, h=2.3, y=0.55):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.15",
                                fc=color, ec=EDGE, lw=1.3))
    ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center",
            fontsize=10.5, weight="bold")
    ax.text(x + w / 2, y + (h - 0.5) / 2, body, ha="center", va="center", fontsize=9.3,
            linespacing=1.45)
    return x, x + w


def arrow(x1, x2, y=1.7):
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.5))


a = box(0.1, 1.7, "Start", "Llama-3.1-8B\nInstruct\n\n128K context", MODEL)
b = box(2.3, 3.3, "Stage 1: continued pretraining",
        "1B tokens of long documents\njoined into 1M / 2M / 4M sequences\n"
        "with a separator token\n\nYaRN RoPE scaling (s = 128 / 256 / 512)",
        STAGE1)
c = box(6.1, 3.3, "Stage 2: instruction tuning",
        "~100K short examples (< 8K tokens)\ngeneral chat, math, code\n\n"
        "answers polished with GPT-4o;\nabout 30 minutes of training",
        STAGE2)
d = box(9.9, 2.0, "Result", "UltraLong-8B\nInstruct\n\n1M / 2M / 4M\ncontext", MODEL)

arrow(a[1], b[0])
arrow(b[1], c[0])
arrow(c[1], d[0])

ax.text(4.0, 3.15, "teaches long-range attention", ha="center", fontsize=9.5,
        style="italic", color="#a86b00")
ax.text(7.75, 3.15, "teaches it to follow instructions again", ha="center", fontsize=9.5,
        style="italic", color="#2f7a46")

fig.tight_layout()
fig.savefig("figures/two_stage_recipe.png", dpi=160, bbox_inches="tight")
print("saved figures/two_stage_recipe.png")
