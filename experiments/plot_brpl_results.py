from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


RESULT_DIR = Path("results/brpl")
FIG_DIR = RESULT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

csv_path = RESULT_DIR / "brpl_interference_results.csv"
df = pd.read_csv(csv_path)

df["abs_forgetting_standard"] = df["forgetting_standard"].abs()
df["abs_forgetting_brpl"] = df["forgetting_brpl"].abs()

# Figure 1: interference score vs standard forgetting
plt.figure(figsize=(6, 4))
plt.scatter(df["interference_score"], df["forgetting_standard"], alpha=0.75)
plt.axhline(0, linewidth=1)
plt.xlabel("Response-aware interference score")
plt.ylabel("Standard forgetting")
plt.title("Interference predicts forgetting")
plt.tight_layout()
plt.savefig(FIG_DIR / "interference_vs_standard_forgetting.png", dpi=300)
plt.close()

# Figure 2: interference score vs absolute forgetting
plt.figure(figsize=(6, 4))
plt.scatter(df["interference_score"], df["abs_forgetting_standard"], alpha=0.75)
plt.xlabel("Response-aware interference score")
plt.ylabel("Absolute standard forgetting")
plt.title("Interference predicts magnitude of task drift")
plt.tight_layout()
plt.savefig(FIG_DIR / "interference_vs_abs_forgetting.png", dpi=300)
plt.close()

# Figure 3: standard vs BRPL absolute forgetting
plt.figure(figsize=(6, 4))
plt.scatter(df["abs_forgetting_standard"], df["abs_forgetting_brpl"], alpha=0.75)
max_val = max(df["abs_forgetting_standard"].max(), df["abs_forgetting_brpl"].max())
plt.plot([0, max_val], [0, max_val], linewidth=1)
plt.xlabel("Absolute forgetting: standard")
plt.ylabel("Absolute forgetting: BRPL")
plt.title("BRPL reduces old-task drift")
plt.tight_layout()
plt.savefig(FIG_DIR / "standard_vs_brpl_abs_forgetting.png", dpi=300)
plt.close()

# Figure 4: stability-plasticity trade-off
plt.figure(figsize=(6, 4))
plt.scatter(df["loss_j_standard"], df["loss_j_brpl"], alpha=0.75)
max_val = max(df["loss_j_standard"].max(), df["loss_j_brpl"].max())
plt.plot([0, max_val], [0, max_val], linewidth=1)
plt.xlabel("New-task loss: standard")
plt.ylabel("New-task loss: BRPL")
plt.title("Stability-plasticity trade-off")
plt.tight_layout()
plt.savefig(FIG_DIR / "standard_vs_brpl_new_task_loss.png", dpi=300)
plt.close()

print(f"Saved figures to {FIG_DIR}")