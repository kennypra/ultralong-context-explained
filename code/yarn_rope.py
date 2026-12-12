"""
yarn_rope.py: YaRN-scaled RoPE attention, as used to train UltraLong-8B.

This file is the runnable version of the pseudocode in README Section 4.3.
Comments like "# [line 3]" point to the matching pseudocode line.

Only NumPy is needed. Run it to see three quick checks:

    python code/yarn_rope.py

Paper's settings for Llama-3.1-8B (the defaults below):
    d = 128 (head dimension), base b = 500,000, original length L = 8192,
    alpha = 1, beta = 4, and s = 128 / 256 / 512 for the 1M / 2M / 4M models.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Part 1: compute the rotation speeds   (pseudocode lines 1-6)
# ---------------------------------------------------------------------------
def yarn_frequencies(d=128, base=500_000, L=8192, s=128, alpha=1.0, beta=4.0):
    """Return (theta_new, gamma, t).

    theta_new : array of d/2 rotation speeds after YaRN scaling (radians per token)
    gamma     : array of d/2 blend weights (1 = pair left alone, 0 = fully slowed by s)
    t         : attention temperature, multiplies every attention score
    """
    i = np.arange(d // 2)                         # [line 1] one speed per pair
    theta = base ** (-2 * i / d)                  # [line 2] original RoPE speed
    turns = L * theta / (2 * np.pi)               # [line 3] full turns in L tokens
    gamma = np.clip((turns - alpha) / (beta - alpha), 0, 1)   # [line 4]
    theta_new = gamma * theta + (1 - gamma) * theta / s       # [line 5]
    t = (0.1 * np.log(s) + 1) ** 2                # [line 6] temperature
    return theta_new, gamma, t


# ---------------------------------------------------------------------------
# Part 2: apply the rotation   (the Rotate() helper in the pseudocode)
# ---------------------------------------------------------------------------
def rotate(x, positions, theta):
    """Rotate each pair of numbers in x by angle (position * theta_i).

    x         : array of shape (seq_len, d), queries or keys
    positions : array of shape (seq_len,), each token's position in the sequence
    theta     : array of shape (d/2,), one rotation speed per pair

    Pairs are (x[:, 0], x[:, 1]), (x[:, 2], x[:, 3]), ... as in Section 1.
    """
    angles = positions[:, None] * theta[None, :]  # (seq_len, d/2)
    cos, sin = np.cos(angles), np.sin(angles)
    x1, x2 = x[:, 0::2], x[:, 1::2]               # first and second number of each pair
    out = np.empty_like(x)
    out[:, 0::2] = x1 * cos - x2 * sin            # standard 2D rotation
    out[:, 1::2] = x1 * sin + x2 * cos
    return out


# ---------------------------------------------------------------------------
# Part 3: one attention head with YaRN RoPE   (pseudocode lines 7-9)
# ---------------------------------------------------------------------------
def yarn_attention(q, k, v, positions, theta, t):
    """Causal single-head attention with rotated queries/keys and temperature t.

    q, k, v   : arrays of shape (seq_len, d)
    positions : array of shape (seq_len,)
    """
    d = q.shape[1]
    q_rot = rotate(q, positions, theta)           # [line 7] rotate queries
    k_rot = rotate(k, positions, theta)           #          and keys (never values)
    scores = t * (q_rot @ k_rot.T) / np.sqrt(d)   # [line 8] temperature x scaled dot product
    # [line 9] everything below is standard attention from class
    causal = np.tril(np.ones_like(scores, dtype=bool))
    scores = np.where(causal, scores, -np.inf)    # a token can't look ahead
    scores -= scores.max(axis=1, keepdims=True)   # numerically stable softmax
    weights = np.exp(scores)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ v


# ---------------------------------------------------------------------------
# Quick checks (run this file to see them)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    d = 128

    # Check 1: how YaRN splits Llama's 64 pairs (matches the table in Section 4.1)
    theta_new, gamma, t = yarn_frequencies(s=128)
    print("Check 1: YaRN's split of the 64 pairs (s = 128)")
    print(f"  left alone (gamma = 1): {(gamma == 1).sum()}")
    print(f"  blended    (0 < gamma < 1): {((gamma > 0) & (gamma < 1)).sum()}")
    print(f"  slowed by s (gamma = 0): {(gamma == 0).sum()}")
    print(f"  attention temperature t = {t:.2f}\n")

    # Check 2: the slowest pair stays inside familiar angles (Section 2's problem, fixed)
    theta_plain, _, _ = yarn_frequencies(s=1)     # s = 1 means plain RoPE
    slowest = -1
    print("Check 2: angle reached by the slowest pair (radians)")
    print(f"  plain RoPE at 8K tokens (pretraining):  {8192 * theta_plain[slowest]:.4f}")
    print(f"  plain RoPE at 1M tokens:                {1_048_576 * theta_plain[slowest]:.4f}  <- 128x further, unseen")
    print(f"  YaRN (s=128) at 1M tokens:              {1_048_576 * theta_new[slowest]:.4f}  <- back to familiar\n")

    # Check 3: attention depends on distance, not absolute position.
    # Shift every position by 500,000: the output should not change.
    seq_len = 6
    q, k, v = (rng.standard_normal((seq_len, d)) for _ in range(3))
    positions = np.array([0, 10, 1_000, 50_000, 400_000, 1_000_000], dtype=float)
    out_a = yarn_attention(q, k, v, positions, theta_new, t)
    out_b = yarn_attention(q, k, v, positions + 500_000, theta_new, t)
    print("Check 3: shifting all positions by 500,000 leaves attention unchanged")
    print(f"  max difference in output: {np.abs(out_a - out_b).max():.2e}  (tiny = only rounding error)")
