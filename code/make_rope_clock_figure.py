"""
Draws figures/rope_clocks.png for Section 1 of the README.

Idea: RoPE splits each query/key vector into pairs of numbers and treats each
pair as a 2D arrow. At position m, the arrow for pair i is rotated by the
angle m * theta_i. Different pairs use different speeds (theta_i), like clock
hands turning at different rates.

This script draws three such "clock hands" (fast, medium, slow) at token
positions 0 through 7 so you can see how far each one turns.

Run:  python code/make_rope_clock_figure.py
"""
import numpy as np
import matplotlib.pyplot as plt

POSITIONS = np.arange(8)  # token positions 0..7
PAIRS = [
    ("Fast pair", 1.0),     # turns 1 radian per token
    ("Medium pair", 0.25),  # turns 0.25 radian per token
    ("Slow pair", 0.02),    # turns 0.02 radian per token
]

fig, axes = plt.subplots(1, 3, figsize=(11, 4))
colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(POSITIONS)))

for ax, (name, theta) in zip(axes, PAIRS):
    # unit circle for reference
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color="lightgray", lw=1)

    for m, c in zip(POSITIONS, colors):
        angle = m * theta  # the RoPE rule: rotate by position x speed
        ax.annotate("", xy=(np.cos(angle), np.sin(angle)), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=2))
        # label every arrow, except in the slow panel where they overlap:
        # there, label only the first and last position
        if theta >= 0.1 or m in (POSITIONS[0], POSITIONS[-1]):
            nudge = 0.12 * (m == POSITIONS[-1]) if theta < 0.1 else 0
            ax.text(1.18 * np.cos(angle), 1.18 * np.sin(angle) + nudge, str(m),
                    ha="center", va="center", fontsize=9, color=c)

    ax.set_title(f"{name}\nθ = {theta} rad per token", fontsize=11)
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.4, 1.4)
    ax.set_aspect("equal")
    ax.axis("off")

fig.suptitle("RoPE as clock hands: the same token positions (0–7), three rotation speeds",
             fontsize=12, y=1.04)
fig.tight_layout()
fig.savefig("figures/rope_clocks.png", dpi=160, bbox_inches="tight")
print("saved figures/rope_clocks.png")
