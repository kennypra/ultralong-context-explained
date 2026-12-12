"""
Draws figures/rope_scaling_comparison.png for Section 4 of the README.

For each of Llama-3.1-8B's 64 RoPE pairs, plots how much that pair is
slowed down by three context-extension methods, all with scale factor s = 128
(the paper's 1M-token setting):

  - Position Interpolation: every pair slowed by s.
  - NTK-aware scaling: base raised, so slowdown grows smoothly with pair index.
  - YaRN: fast pairs untouched, slow pairs slowed by s, a short blend between.

Run:  python code/make_scaling_comparison_figure.py
"""
import numpy as np
import matplotlib.pyplot as plt

D = 128          # head dimension -> 64 pairs
BASE = 500_000   # Llama-3.1 RoPE base
L = 8192         # original pretraining length used to measure "turns"
S = 128          # scale factor for the 1M-token model
ALPHA, BETA = 1, 4

i = np.arange(D // 2)
theta = BASE ** (-2 * i / D)

# Position Interpolation: theta / s for every pair
pi_slow = np.full_like(theta, S)

# NTK-aware: new base b' = b * s^(d/(d-2)); slowdown = theta / theta'
ntk_base = BASE * S ** (D / (D - 2))
ntk_slow = theta / (ntk_base ** (-2 * i / D))

# YaRN: ramp on r = number of full turns a pair makes in L tokens
r = L * theta / (2 * np.pi)
gamma = np.clip((r - ALPHA) / (BETA - ALPHA), 0, 1)    # 1 = keep, 0 = scale
theta_yarn = (1 - gamma) * theta / S + gamma * theta
yarn_slow = theta / theta_yarn

fig, ax = plt.subplots(figsize=(9, 4.3))
ax.plot(i, pi_slow, lw=2.2, color="#9aa5b1", label="Position Interpolation")
ax.plot(i, ntk_slow, lw=2.2, color="#4c78a8", label="NTK-aware scaling")
ax.plot(i, yarn_slow, lw=3, color="#e8890c", label="YaRN (used by this paper)")

# shade YaRN's three zones
keep_end = i[gamma == 1].max()
scale_start = i[gamma == 0].min()
ax.axvspan(-0.5, keep_end + 0.5, color="#e8f4ea", zorder=0)
ax.axvspan(keep_end + 0.5, scale_start - 0.5, color="#fff4e0", zorder=0)
ax.axvspan(scale_start - 0.5, i.max() + 0.5, color="#fdeceb", zorder=0)
ax.text(keep_end / 2, 180, "fast pairs:\nleft alone", ha="center", fontsize=9.5)
ax.text((keep_end + scale_start) / 2, 180, "blend", ha="center", fontsize=9.5)
ax.text((scale_start + i.max()) / 2, 180, "slow pairs:\nslowed by s", ha="center", fontsize=9.5)

ax.set_yscale("log")
ax.set_ylim(0.8, 400)
ax.set_xlim(-0.5, i.max() + 0.5)
ax.set_xlabel("RoPE pair index  (0 = fastest  →  63 = slowest)")
ax.set_ylabel("how much the pair is slowed down\n(1 = unchanged, log scale)")
ax.set_title("Three ways to stretch RoPE, scale factor s = 128 (the 1M-token setting)", fontsize=11)
ax.legend(loc="lower right", fontsize=9.5, framealpha=0.95)
fig.tight_layout()
fig.savefig("figures/rope_scaling_comparison.png", dpi=160, bbox_inches="tight")
print("saved figures/rope_scaling_comparison.png")
