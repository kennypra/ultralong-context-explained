"""
Draws the three results charts for README Section 6, using numbers copied
from the paper's Tables 1-4 (Xu et al., ACL Findings 2026).

  figures/results_ruler_by_length.png   (Table 1)
  figures/results_general_skills.png    (Table 2)
  figures/results_ablations.png         (Tables 3 and 4)

Run:  python code/make_results_figures.py
"""
import matplotlib.pyplot as plt

GRAY, BLUE, PURPLE = "#9aa5b1", "#4c78a8", "#8e6cbf"
ORANGES = ["#e8890c", "#f2a93b", "#f7c873"]   # UltraLong 1M / 2M / 4M

# ---------- Figure 1: RULER score vs input length (Table 1) ----------
lengths = ["up to 128K", "up to 512K", "up to 1M"]
ruler = {
    "Llama-3.1-8B-Instruct (base, 128K)": ([88.3, 68.2, 61.3], GRAY, "-"),
    "Gradient-1048K": ([82.4, 79.8, 77.8], BLUE, "--"),
    "ProLong-512K": ([88.9, 79.6, 71.2], PURPLE, "--"),
    "UltraLong-8B-1M": ([86.6, 81.6, 79.1], ORANGES[0], "-"),
    "UltraLong-8B-2M": ([85.0, 80.2, 78.2], ORANGES[1], "-"),
    "UltraLong-8B-4M": ([84.2, 80.0, 78.0], ORANGES[2], "-"),
}
fig, ax = plt.subplots(figsize=(8.5, 4.4))
for name, (vals, color, ls) in ruler.items():
    lw = 3 if "UltraLong" in name else 2
    ax.plot(lengths, vals, ls, marker="o", color=color, lw=lw, label=name)
ax.set_ylabel("RULER average score")
ax.set_ylim(55, 92)
ax.set_title("Long-context accuracy as inputs get longer (RULER, Table 1)", fontsize=11)
ax.grid(axis="y", color="#e6e9ee")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8.5, loc="lower left", frameon=False)
fig.tight_layout()
fig.savefig("figures/results_ruler_by_length.png", dpi=160, bbox_inches="tight")

# ---------- Figure 2: general-skill average (Table 2) ----------
models = ["ProLong-512K", "Gradient-1048K", "UltraLong-8B-4M", "UltraLong-8B-2M",
          "UltraLong-8B-1M", "Llama-3.1-8B-Instruct (base)"]
avg = [40.81, 37.36, 60.95, 61.06, 62.47, 61.45]
colors = [PURPLE, BLUE, ORANGES[2], ORANGES[1], ORANGES[0], GRAY]
fig, ax = plt.subplots(figsize=(8.5, 3.6))
bars = ax.barh(models, avg, color=colors)
ax.axvline(61.45, color="#4a5568", ls=":", lw=1.5)
ax.text(61.9, 5.45, "base model", fontsize=8.5, color="#4a5568")
for b, v in zip(bars, avg):
    ax.text(v + 0.6, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=9)
ax.set_xlim(0, 72)
ax.set_xlabel("average of MMLU, MMLU-Pro, MATH, GSM-8K, HumanEval")
ax.set_title("Everyday skills after context extension (Table 2)", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/results_general_skills.png", dpi=160, bbox_inches="tight")

# ---------- Figure 3: ablations (Tables 3 and 4), RULER up to 1M ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [3, 4]})

names = ["full recipe", "no separator", "NTK-aware\ninstead of YaRN"]
vals = [80.17, 79.15, 76.62]
b = a1.bar(names, vals, color=[ORANGES[0], GRAY, BLUE], width=0.6)
a1.set_title("Design choices (1M model, Table 3)", fontsize=10.5)

groups = ["1M model", "2M model"]
one_step, two_step = [80.17, 80.8], [77.52, 78.18]
x = range(len(groups))
w = 0.36
b1 = a2.bar([i - w / 2 for i in x], one_step, w, color=ORANGES[0], label="one step (straight to target)")
b2 = a2.bar([i + w / 2 for i in x], two_step, w, color=GRAY, label="two steps (half the length first)")
a2.set_xticks(list(x))
a2.set_xticklabels(groups)
a2.legend(fontsize=8.5, frameon=False, loc="upper center", ncol=1)
a2.set_title("One step vs. two steps, same 1B tokens (Table 4)", fontsize=10.5)

for ax, bars_list in [(a1, [b]), (a2, [b1, b2])]:
    ax.set_ylim(74, 84)
    ax.set_ylabel("RULER, inputs up to 1M")
    ax.grid(axis="y", color="#e6e9ee")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for bars in bars_list:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                    f"{bar.get_height():.1f}", ha="center", fontsize=9)
fig.text(0.5, -0.02, "Note: y-axis starts at 74 to make the differences visible.",
         ha="center", fontsize=8.5, color="#5f6b7a")
fig.tight_layout()
fig.savefig("figures/results_ablations.png", dpi=160, bbox_inches="tight")
print("saved 3 results figures")
