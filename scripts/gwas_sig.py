from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import fisher_exact, chi2
from scipy.optimize import minimize

GWAS_DIR = Path("/faststorage/project/imanol-pib/people/imanolhpc/data/gwas")
df = pd.read_parquet(GWAS_DIR / "chr22_gwas_stratified_ld_results.parquet")

df["pos_ld"] = -df["neg_ld_score"]
df["pos_gpn_ld"] = -df["gpn_ld"]
df["pos_abs_phylop_ld"] = -df["abs_phylop_ld"]

sub = df[df["is_nonrepeat"]].copy()
y = sub["is_gwas_hit"].to_numpy(dtype=np.float64)
s_base = sub["pos_ld"].to_numpy()
s_gpn = sub["pos_gpn_ld"].to_numpy()

# 1. Paired Bootstrap test for Delta AUROC (1,000 resamples)
rng = np.random.default_rng(42)
n = len(y)
deltas = np.empty(1000)
for b in range(1000):
    idx = rng.integers(0, n, size=n)
    deltas[b] = roc_auc_score(y[idx], s_gpn[idx]) - roc_auc_score(y[idx], s_base[idx])

p_boot = np.mean(deltas <= 0)
ci_low, ci_high = np.quantile(deltas, [0.025, 0.975])
print(f"Delta AUROC (GPNxLD - Baseline LD): {deltas.mean():+.4f} | 95% CI: [{ci_low:+.4f}, {ci_high:+.4f}] | Paired p = {p_boot:.4f}")

# 2. Pure NumPy + SciPy Logistic Regression & Nested Likelihood Ratio Test (no statsmodels needed)
def fit_logit_llf(X_raw, y_vec):
    X_std = (X_raw - X_raw.mean(axis=0)) / (X_raw.std(axis=0) + 1e-12)
    X = np.column_stack([np.ones(len(y_vec)), X_std])

    def neg_log_lik(beta):
        z = X @ beta
        # Numerically stable logistic negative log-likelihood
        return np.sum(np.logaddexp(0.0, z) - y_vec * z)

    res = minimize(neg_log_lik, np.zeros(X.shape[1]), method="BFGS")
    return -res.fun, res.x

ll_null, _ = fit_logit_llf(sub[["pos_ld", "maf"]].to_numpy(), y)
ll_full, beta_full = fit_logit_llf(sub[["pos_ld", "maf", "pos_gpn_ld"]].to_numpy(), y)
lrt_stat = 2.0 * (ll_full - ll_null)
lrt_pval = chi2.sf(lrt_stat, df=1)
print(f"Nested LRT (adding GPNxLD to LD + MAF): chi2 = {lrt_stat:.2f}, p = {lrt_pval:.2e} | GPNxLD std log-odds = {beta_full[-1]:+.4f}")

# 3. Tail enrichment after excluding extreme 22q11 segmental-duplication mega-LD outliers (pos_ld <= 150)
clean = sub[sub["pos_ld"] <= 150].copy()
yc = clean["is_gwas_hit"].to_numpy()
print(f"\n=== Tail Odds Ratios (Excluding 22q11 Mega-LD Block, N={len(clean):,}) ===")
for q_label, q in [("Top 10%", 0.90), ("Top 5%", 0.95), ("Top 2%", 0.98), ("Top 1%", 0.99)]:
    row_str = f"{q_label:8s} | "
    for name, col in [("Baseline LD", "pos_ld"), ("abs(phyloP)xLD", "pos_abs_phylop_ld"), ("GPNxLD", "pos_gpn_ld")]:
        vals = clean[col].to_numpy()
        top = vals >= np.quantile(vals, q)
        or_v, p_v = fisher_exact(
            [[int((top & (yc == 1)).sum()), int((top & (yc == 0)).sum())],
             [int((~top & (yc == 1)).sum()), int((~top & (yc == 0)).sum())]],
            alternative="greater",
        )
        row_str += f"{name}: {or_v:.2f}x (p={p_v:.1e}) | "
    print(row_str)
