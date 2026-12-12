"""
Draws figures/rope_in_attention.png for Section 1 of the README.

Shows where RoPE sits inside one attention head: the query and key are
rotated by the token's position before their dot product is taken, while
the value is left unchanged.

Run:  python code/make_rope_attention_figure.py
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PLAIN = "#eef2f7"   # ordinary transformer steps
ROPE = "#ffd98a"    # the RoPE step (the part this paper changes)
EDGE = "#4a5568"

fig, ax = plt.subplots(figsize=(11, 4.2))
ax.set_xlim(0, 11)
ax.set_ylim(0, 4.2)
ax.axis("off")


def box(x, y, text, color=PLAIN, w=1.45, h=0.62):
    """Draw a rounded box centred at (x, y); return its centre and half-width."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=color, ec=EDGE, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=10)
    return (x, y, w / 2)


def arrow(a, b, label=None, dx=0.0):
    """Arrow from the right edge of box a to the left edge of box b."""
    (x1, y1, hw1), (x2, y2, hw2) = a, b
    ax.annotate("", xy=(x2 - hw2, y2), xytext=(x1 + hw1, y1),
                arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.3))
    if label:
        ax.text((x1 + hw1 + x2 - hw2) / 2 + dx, (y1 + y2) / 2 + 0.18, label,
                ha="center", fontsize=9, style="italic", color=EDGE)


ROW_Q, ROW_K, ROW_V = 3.4, 2.2, 0.8

emb = box(0.9, ROW_K, "token embedding\nat position m", w=1.6, h=0.9)

wq = box(2.8, ROW_Q, "$W_Q$", w=0.9)
wk = box(2.8, ROW_K, "$W_K$", w=0.9)
wv = box(2.8, ROW_V, "$W_V$", w=0.9)

q = box(4.3, ROW_Q, "query  q", w=1.2)
k = box(4.3, ROW_K, "key  k", w=1.2)
v = box(4.3, ROW_V, "value  v", w=1.2)

rq = box(6.0, ROW_Q, "rotate by\nposition m", ROPE, h=0.8)
rk = box(6.0, ROW_K, "rotate by\nposition m", ROPE, h=0.8)

score = box(8.0, (ROW_Q + ROW_K) / 2, "attention score\nq · k", w=1.6, h=0.8)
out = box(10.0, 1.5, "weighted sum\nof values", w=1.5, h=0.8)

for a, b in [(emb, wq), (emb, wk), (emb, wv),
             (wq, q), (wk, k), (wv, v),
             (q, rq), (k, rk), (rq, score), (rk, score)]:
    arrow(a, b)
arrow(score, out, "softmax", dx=0.45)
arrow(v, out, "not rotated")

ax.text(6.0, 4.05, "RoPE", ha="center", fontsize=11, weight="bold", color="#a86b00")

fig.tight_layout()
fig.savefig("figures/rope_in_attention.png", dpi=160, bbox_inches="tight")
print("saved figures/rope_in_attention.png")
