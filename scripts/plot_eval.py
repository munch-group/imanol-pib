import json
import math
import pandas as pd
import matplotlib.pyplot as plt

# --- CONFIGURE THIS PATH ---
STATE_PATH = "/faststorage/project/imanol-pib/people/imanolhpc/gpn/outputs/gpn_human_sm_4gpu/checkpoint-110000/trainer_state.json"
OUT_PREFIX = "gpn_convergence_human_sm"
# ---------------------------

with open(STATE_PATH, "r") as f:
    state = json.load(f)

df = pd.DataFrame(state["log_history"])

# Separate training steps and evaluation steps, dropping any NaN values
train_df = df[df["loss"].notna()][["step", "epoch", "loss", "learning_rate"]].copy()
eval_df = df[df["eval_loss"].notna() & df["eval_loss"].apply(lambda x: not math.isnan(float(x)))][
    ["step", "epoch", "eval_loss"]
].copy()

print(f"Loaded {len(train_df)} train log points and {len(eval_df)} valid eval log points.")
print("\nLast 5 evaluation checkpoints:")
print(eval_df.tail(5).to_string(index=False))

# Create a 2-panel thesis-ready figure: Loss Curves (top) + Learning Rate (bottom)
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(9, 6.5), dpi=300, sharex=True, gridspec_kw={"height_ratios": [3, 1]}
)

# Panel 1: Training vs Validation Loss
ax1.plot(
    train_df["step"],
    train_df["loss"],
    label="Training Loss (Autosomes chr1–20)",
    color="#1f77b4",
    alpha=0.65,
    linewidth=1.5,
)
ax1.plot(
    eval_df["step"],
    eval_df["eval_loss"],
    label="Validation Loss (Held-out chr21–22)",
    color="#d62728",
    marker="o",
    markersize=4,
    linewidth=2.0,
)

# Annotate the final validation loss
last_step = eval_df["step"].iloc[-1]
last_val = eval_df["eval_loss"].iloc[-1]
ax1.annotate(
    f"Final eval_loss: {last_val:.4f}\n(PPL: {math.exp(last_val):.2f})",
    xy=(last_step, last_val),
    xytext=(-130, 22),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
    fontsize=9.5,
    fontweight="bold",
    color="#d62728",
)

ax1.set_ylabel("Cross-Entropy Loss", fontsize=11)
ax1.set_title("Human GPN Pre-training Convergence (100,000 Steps)", fontsize=13, pad=10)
ax1.grid(True, linestyle="--", alpha=0.4)
ax1.legend(loc="upper right", frameon=True, fontsize=10)

# Panel 2: Learning Rate Schedule
ax2.plot(train_df["step"], train_df["learning_rate"], color="#2ca02c", linewidth=1.8)
ax2.set_ylabel("Learning Rate", fontsize=11)
ax2.set_xlabel("Training Step", fontsize=11)
ax2.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(f"{OUT_PREFIX}.png", dpi=300)
plt.savefig(f"{OUT_PREFIX}.pdf")
print(f"\nSaved {OUT_PREFIX}.png and {OUT_PREFIX}.pdf")
