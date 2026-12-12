"""
Draws figures/rope_unseen_angles.png for Section 2 of the README.

Why a model breaks past its training length, using the clock-hand picture
from Section 1:
  - A FAST pair has already gone around its circle many times during
    training, so a longer input produces no angle it hasn't seen.
  - A SLOW pair only swept a small arc during training (up to 128K tokens).
    A 1M-token input pushes it ~8x further, into angles the model never saw.

The angles are illustrative (exaggerated so they're easy to see), but the
8x ratio matches going from 128K to 1M tokens.

Run:  python code/make_unseen_angles_figure.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge

SEEN = "#5fb87a"    # angles seen during training
UNSEEN = "#e0645c"  # angles only reached by longer inputs
HAND = "#2d3748"

fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))


def ring(ax, start_deg, end_deg, color):
    """Coloured arc of the clock face (angles measured counter-clockwise from 3 o'clock)."""
    ax.add_patch(Wedge((0, 0), 1.0, start_deg, end_deg, width=0.16, color=color))


def hand(ax, deg, label, color=HAND, r_label=1.28):
    a = np.deg2rad(deg)
    ax.annotate("", xy=(0.82 * np.cos(a), 0.82 * np.sin(a)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2))
    ax.text(r_label * np.cos(a), r_label * np.sin(a), label, ha="center",
            va="center", fontsize=10, color=color)


# Left: fast pair. Training already covered the full circle.
ax = axes[0]
ring(ax, 0, 360, SEEN)
hand(ax, 0, "position 0")
ax.set_title("Fast pair\nturned many full circles during training", fontsize=11)
ax.text(0, -1.55, "Any input length lands on\nan angle the model has seen.",
        ha="center", fontsize=10)

# Right: slow pair. Training covered only a small arc.
SEEN_DEG = 40           # where the slow hand is at 128K tokens
UNSEEN_DEG = 8 * SEEN_DEG  # 8x further at 1M tokens
ax = axes[1]
ring(ax, 0, SEEN_DEG, SEEN)
ring(ax, SEEN_DEG, UNSEEN_DEG, UNSEEN)
hand(ax, 0, "position 0")
hand(ax, SEEN_DEG, "128K\n(training limit)", r_label=1.38)
hand(ax, UNSEEN_DEG, "1M", color=UNSEEN)
ax.set_title("Slow pair\nonly swept a small arc during training", fontsize=11)
ax.text(0, -1.55, "A 1M-token input reaches angles\nthe model has never seen.",
        ha="center", fontsize=10)

for ax in axes:
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.85, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")

# shared legend
axes[1].scatter([], [], color=SEEN, marker="s", s=80, label="seen during training")
axes[1].scatter([], [], color=UNSEEN, marker="s", s=80, label="never seen")
fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=10,
           bbox_to_anchor=(0.5, -0.04))

fig.tight_layout()
fig.savefig("figures/rope_unseen_angles.png", dpi=160, bbox_inches="tight")
print("saved figures/rope_unseen_angles.png")
