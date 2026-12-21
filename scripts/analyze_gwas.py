from pathlib import Path
import numpy as np
import pandas as pd
import pyfaidx
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import fisher_exact

BASE = Path("/faststorage/project/imanol-pib/people/imanolhpc/data")
GWAS_DIR = BASE / "gwas"

df = pd.read_parquet(GWAS_DIR / "chr22_gwas_snps.parquet")
vep = pd.read_parquet(GWAS_DIR / "chr22_gwas_vep_scores.parquet")
G = np.load(GWAS_DIR / "chr22_dosage_matrix.npy").astype(np.float32)

df["gpn_score"] = vep["score"].to_numpy()

# Keep variants with valid phyloP so all methods evaluate identical SNPs
valid_mask = df["phylop"].notna().to_numpy()
df = df[valid_mask].reset_index(drop=True)
G = G[valid_mask]

# Flag non-repetitive bases using the soft-masked GRCh38 FASTA
sm_fasta = pyfaidx.Fasta(str(BASE / "human_ref/Homo_sapiens.GRCh38.dna_sm.primary_assembly.fa"))
seq_22 = str(sm_fasta["22"])
df["is_nonrepeat"] = [seq_22[p - 1].isupper() for p in df["pos"]]

# Standardize genotypes row-wise so dot product = Pearson correlation r_ij
G_centered = G - G.mean(axis=1, keepdims=True)
G_norm = G_centered / (np.linalg.norm(G_centered, axis=1, keepdims=True) + 1e-8)

# Variant-level vectors matching Benegas et al. (PNAS 2023)
s_abs_gpn = -np.abs(df["gpn_score"].to_numpy())
phylop_raw = df["phylop"].to_numpy()
s_phylop_shifted = phylop_raw - np.max(phylop_raw)
s_abs_phylop = -np.abs(phylop_raw)

positions = df["pos"].to_numpy()
N = len(df)
RADIUS = 100_000

ld_score = np.zeros(N, dtype=np.float64)
gpn_ld = np.zeros(N, dtype=np.float64)
phylop_ld = np.zeros(N, dtype=np.float64)
abs_phylop_ld = np.zeros(N, dtype=np.float64)

for i in range(N):
    left = np.searchsorted(positions, positions[i] - RADIUS, side="left")
    right = np.searchsorted(positions, positions[i] + RADIUS, side="right")
    r2 = (G_norm[left:right] @ G_norm[i]) ** 2

    ld_score[i] = np.sum(r2)
    gpn_ld[i] = np.dot(r2, s_abs_gpn[left:right])
    phylop_ld[i] = np.dot(r2, s_phylop_shifted[left:right])
    abs_phylop_ld[i] = np.dot(r2, s_abs_phylop[left:right])

df["neg_ld_score"] = -ld_score
df["gpn_ld"] = gpn_ld
df["phylop_ld"] = phylop_ld
df["abs_phylop_ld"] = abs_phylop_ld
df.to_parquet(GWAS_DIR / "chr22_gwas_stratified_ld_results.parquet", index=False)

methods = [
    ("Baseline LD Score (-sum r^2)", "neg_ld_score"),
    ("phyloP x LD (shifted)", "phylop_ld"),
    ("abs(phyloP) x LD", "abs_phylop_ld"),
    ("GPN x LD (-sum r^2 |GPN|)", "gpn_ld"),
]

for subset_name, sub in [("ALL chr22 SNPs", df), ("NON-REPETITIVE chr22 SNPs", df[df["is_nonrepeat"]])]:
    y = sub["is_gwas_hit"].to_numpy()
    print(f"\n=== {subset_name} (N={len(sub):,}, GWAS Hits={y.sum():,}) ===")
    for label, col in methods:
        scores = -sub[col].to_numpy()
        auroc = roc_auc_score(y, scores)
        auprc = average_precision_score(y, scores)
        thresh = np.quantile(scores, 0.99)
        in_top = scores >= thresh
        or_val, p_val = fisher_exact(
            [
                [int((in_top & (y == 1)).sum()), int((in_top & (y == 0)).sum())],
                [int((~in_top & (y == 1)).sum()), int((~in_top & (y == 0)).sum())],
            ],
            alternative="greater",
        )
        print(f"{label:30s} | AUROC = {auroc:.3f} | AUPRC = {auprc:.4f} | Top-1% OR = {or_val:.2f}x (p = {p_val:.2e})")
