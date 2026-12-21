from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import fisher_exact
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler

GWAS_DIR = Path("/faststorage/project/imanol-pib/people/imanolhpc/data/gwas")
df = pd.read_parquet(GWAS_DIR / "chr22_gwas_stratified_ld_results.parquet")

# Recover positive LD sums (higher = larger LD / stronger functional burden)
df["pos_ld"] = -df["neg_ld_score"]
df["pos_gpn_ld"] = -df["gpn_ld"]
df["pos_phylop_ld"] = -df["phylop_ld"]
df["pos_abs_phylop_ld"] = -df["abs_phylop_ld"]

# LD-weighted average functional score per tagged SNP (removes raw LD block-size confounding)
df["gpn_ld_density"] = df["pos_gpn_ld"] / df["pos_ld"]
df["abs_phylop_ld_density"] = df["pos_abs_phylop_ld"] / df["pos_ld"]
df["direct_abs_gpn"] = np.abs(df["gpn_score"])
df["direct_abs_phylop"] = np.abs(df["phylop"])

sub = df[df["is_nonrepeat"]].copy()
y = sub["is_gwas_hit"].to_numpy()

print(f"=== 1. Non-Repetitive chr22 SNPs (N={len(sub):,}, GWAS Hits={y.sum():,}, Base Rate={y.mean():.4f}) ===")
for label, col in [
    ("Direct |GPN| (no LD)", "direct_abs_gpn"),
    ("Direct |phyloP| (no LD)", "direct_abs_phylop"),
    ("Baseline LD Score (sum r^2)", "pos_ld"),
    ("phyloP x LD", "pos_phylop_ld"),
    ("abs(phyloP) x LD", "pos_abs_phylop_ld"),
    ("GPN x LD (sum r^2 |GPN|)", "pos_gpn_ld"),
    ("GPN LD Density (GPN_LD / LD)", "gpn_ld_density"),
    ("|phyloP| LD Density", "abs_phylop_ld_density"),
]:
    s = sub[col].to_numpy()
    auroc = roc_auc_score(y, s)
    auprc = average_precision_score(y, s)
    # Top 10% (90th percentile) odds ratio — robust to single mega-LD blocks
    in_top10 = s >= np.quantile(s, 0.90)
    or10, p10 = fisher_exact(
        [
            [int((in_top10 & (y == 1)).sum()), int((in_top10 & (y == 0)).sum())],
            [int((~in_top10 & (y == 1)).sum()), int((~in_top10 & (y == 0)).sum())],
        ],
        alternative="greater",
    )
    print(f"{label:30s} | AUROC = {auroc:.3f} | AUPRC = {auprc:.4f} | Top-10% OR = {or10:.2f}x (p = {p10:.2e})")

print("\n=== 2. Joint Logistic Regression (Controlling for Baseline LD Score & MAF) ===")
features = ["pos_ld", "maf", "pos_abs_phylop_ld", "pos_gpn_ld"]
X = pd.DataFrame(StandardScaler().fit_transform(sub[features]), columns=features, index=sub.index)
X = sm.add_constant(X)
logit_res = sm.Logit(y, X).fit(disp=False)
for feat in features:
    coef = logit_res.params[feat]
    pval = logit_res.pvalues[feat]
    print(f"{feat:22s} | Standardized Log-Odds = {coef:+.4f} | OR per SD = {np.exp(coef):.3f} | p = {pval:.2e}")
