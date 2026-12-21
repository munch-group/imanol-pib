import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

# --- 1. PATHS & SAMPLE METADATA ---
BASE_DIR = Path("/faststorage/project/imanol-pib/people/imanolhpc")
RESULTS_DIR = BASE_DIR / "gpn/results/vep_chr22"
OUT_DIR = RESULTS_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Harmonized HGDP + 1000G SHAPEIT5 phased BCF (contains all 7 individuals + joint cohort AC/AN)
HGDP_1KGP_BCF = BASE_DIR / "data/HGDP_chr22/hgdp1kgp_chr22.filtered.SNV_INDEL.phased.shapeit5.bcf"

SAMPLES = {
    "NA19238": ("YRI", "AFR"),
    "HG03491": ("MSL", "AFR"),
    "NA12878": ("CEU", "EUR"),
    "HG00512": ("CHS", "EAS"),
    "HG00731": ("PUR", "AMR"),
    "HGDP01029": ("SAN", "AFR-HGDP"),
    "HGDP01081": ("MBU", "AFR-HGDP"),
}

AF_BINS = [0.0, 0.001, 0.01, 0.05, 0.50, 1.000001]
AF_LABELS = [
    "Ultra-rare\n(<0.1%)",
    "Rare\n(0.1–1%)",
    "Low-freq\n(1–5%)",
    "Common\n(5–50%)",
    "Major/Ref-minor\n(≥50%)",
]


def load_joint_allele_frequencies(bcf_path: Path, target_positions: set[int]) -> pd.DataFrame:
    """
    Stream the HGDP+1KG SHAPEIT5 BCF via bcftools query to extract joint cohort AC, AN, and AF
    for all target positions across all 7 individuals (including San & Mbuti).
    """
    if not bcf_path.exists():
        raise FileNotFoundError(f"Could not find harmonized BCF: {bcf_path}")

    print(f"Streaming joint HGDP+1000G allele frequencies from: {bcf_path.name}")
    cmd = [
        "bcftools",
        "query",
        "-f",
        "%CHROM\t%POS\t%REF\t%ALT\t%INFO/AC\t%INFO/AN\n",
        str(bcf_path),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1024 * 1024)

    rows = []
    assert proc.stdout is not None
    for line in proc.stdout:
        parts = line.rstrip("\n").split("\t")
        pos = int(parts[1])
        if pos not in target_positions:
            continue

        chrom = parts[0].replace("chr", "")
        ref = parts[2]
        alts = parts[3].split(",")
        acs = parts[4].split(",")
        an = float(parts[5]) if parts[5] not in (".", "") else np.nan

        for alt_idx, alt in enumerate(alts):
            raw_ac = acs[alt_idx] if alt_idx < len(acs) else acs[0]
            ac = float(raw_ac) if raw_ac not in (".", "") else np.nan
            af = (ac / an) if (an and an > 0 and not np.isnan(ac)) else np.nan
            rows.append({
                "chrom": chrom,
                "pos": pos,
                "ref": ref,
                "alt": alt,
                "AC": ac,
                "AN": an,
                "AF": af,
            })

    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"bcftools query failed with exit code {proc.returncode}")

    if not rows:
        raise RuntimeError(
            f"0 positions matched between Parquet files and {bcf_path}. "
            f"Sample target positions: {sorted(target_positions)[:5]}"
        )

    af_df = pd.DataFrame(rows).drop_duplicates(subset=["chrom", "pos", "ref", "alt"], keep="first")
    print(f"Loaded joint HGDP+1KG AF annotations for {len(af_df):,} unique chr22 variants")
    return af_df


def analyze_af_vs_llr() -> None:
    """Evaluate concordance between personalized carried LLR scores and joint HGDP+1KG AF."""
    raw_dfs = {}
    all_positions: set[int] = set()
    for sample in SAMPLES:
        pq_path = RESULTS_DIR / f"{sample}_chr22_vep_haplotypes.parquet"
        if not pq_path.exists():
            raise FileNotFoundError(f"Missing VEP output for {sample}: {pq_path}")
        df = pd.read_parquet(pq_path)
        df["chrom"] = df["chrom"].astype(str).str.replace("chr", "", regex=False)
        raw_dfs[sample] = df
        all_positions.update(df["pos"].tolist())

    af_df = load_joint_allele_frequencies(HGDP_1KGP_BCF, all_positions)

    summary_records = []
    all_carried_list = []

    for sample, (pop, superpop) in SAMPLES.items():
        df = raw_dfs[sample].merge(af_df, on=["chrom", "pos", "ref", "alt"], how="inner")

        # Extract physically carried alleles (H1 where hap1==1, H2 where hap2==1)
        h1 = df[df["hap1"] == 1].copy()
        h1["llr_carried"] = h1["llr_H1"]
        h1["haplotype"] = "H1"

        h2 = df[df["hap2"] == 1].copy()
        h2["llr_carried"] = h2["llr_H2"]
        h2["haplotype"] = "H2"

        carried = pd.concat([h1, h2], ignore_index=True)
        carried["sample"] = sample
        carried["population"] = pop
        carried["superpopulation"] = superpop
        carried["af_bin"] = pd.cut(carried["AF"], bins=AF_BINS, labels=AF_LABELS, right=False)

        all_carried_list.append(carried)

        # Correlation between AF / log10(AF) and carried LLR
        valid = carried[carried["AF"] > 0]
        spearman_r, _ = stats.spearmanr(valid["AF"], valid["llr_carried"])
        pearson_log_r, _ = stats.pearsonr(np.log10(valid["AF"]), valid["llr_carried"])

        # Compare Ultra-rare (<0.1%) vs Common (5-50%) deleterious enrichment (LLR < -2.0)
        ultra = carried[carried["AF"] < 0.001]
        common = carried[(carried["AF"] >= 0.05) & (carried["AF"] < 0.50)]
        major = carried[carried["AF"] >= 0.50]

        pct_del_ultra = 100.0 * (ultra["llr_carried"] < -2.0).mean() if len(ultra) else np.nan
        pct_del_common = 100.0 * (common["llr_carried"] < -2.0).mean() if len(common) else np.nan
        enrichment_ratio = pct_del_ultra / pct_del_common if pct_del_common > 0 else np.nan

        summary_records.append({
            "sample": sample,
            "population": pop,
            "superpopulation": superpop,
            "n_carried_with_af": len(carried),
            "spearman_r_af_vs_llr": float(spearman_r),
            "pearson_r_log10af_vs_llr": float(pearson_log_r),
            "mean_llr_ultrarare_lt_0_1pct": float(ultra["llr_carried"].mean()) if len(ultra) else np.nan,
            "mean_llr_common_5_50pct": float(common["llr_carried"].mean()) if len(common) else np.nan,
            "mean_llr_major_ge_50pct": float(major["llr_carried"].mean()) if len(major) else np.nan,
            "pct_llr_lt_neg2_ultrarare": float(pct_del_ultra),
            "pct_llr_lt_neg2_common": float(pct_del_common),
            "ultrarare_vs_common_del_enrichment": float(enrichment_ratio),
        })

    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(OUT_DIR / "06_af_vs_llr_summary_with_hgdp.csv", index=False)

    print("\n=== Joint HGDP+1000G Allele Frequency vs. Personalized Carried LLR Summary (chr22) ===")
    print(summary_df.to_string(index=False))

    cohort_carried = pd.concat(all_carried_list, ignore_index=True)

    # --- VISUALIZATION ---
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), dpi=300)
    palette = [
        "#d97706",  # NA19238 (YRI)
        "#b45309",  # HG03491 (MSL)
        "#2563eb",  # NA12878 (CEU)
        "#059669",  # HG00512 (CHS)
        "#7c3aed",  # HG00731 (PUR)
        "#dc2626",  # HGDP01029 (SAN)
        "#db2777",  # HGDP01081 (MBU)
    ]

    # Panel A: Mean Carried LLR across AF bins per individual
    ax0 = axes[0]
    x_bins = np.arange(len(AF_LABELS))
    for (sample, (pop, superpop)), color in zip(SAMPLES.items(), palette):
        sub = cohort_carried[cohort_carried["sample"] == sample]
        means = sub.groupby("af_bin", observed=False)["llr_carried"].mean()
        is_hgdp = "HGDP" in superpop
        ax0.plot(
            x_bins,
            means.values,
            marker="D" if is_hgdp else "o",
            linestyle="--" if is_hgdp else "-",
            linewidth=2.2 if is_hgdp else 1.8,
            markersize=5.5,
            label=f"{sample} ({pop})",
            color=color,
        )

    ax0.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
    ax0.set_xticks(x_bins)
    ax0.set_xticklabels(AF_LABELS, fontsize=8)
    ax0.set_ylabel("Mean Carried Haplotype LLR")
    ax0.set_title("A. Carried LLR Increases Monotonically with AF")
    ax0.legend(frameon=True, fontsize=7.5, loc="upper left")
    ax0.grid(True, linestyle=":", alpha=0.5)

    # Panel B: Fraction of Strongly Deleterious Calls (LLR < -2.0) by AF bin
    ax1 = axes[1]
    n_samples = len(SAMPLES)
    bar_w = 0.80 / n_samples
    for idx, ((sample, (pop, _)), color) in enumerate(zip(SAMPLES.items(), palette)):
        sub = cohort_carried[cohort_carried["sample"] == sample].copy()
        sub["is_del"] = (sub["llr_carried"] < -2.0).astype(float) * 100.0
        pcts = sub.groupby("af_bin", observed=False)["is_del"].mean()
        offset = (idx - (n_samples - 1) / 2.0) * bar_w
        ax1.bar(x_bins + offset, pcts.values, width=bar_w, label=f"{sample} ({pop})", color=color)

    ax1.set_xticks(x_bins)
    ax1.set_xticklabels(AF_LABELS, fontsize=8)
    ax1.set_ylabel("Carried Alleles with LLR < -2.0 (%)")
    ax1.set_title("B. Purifying Selection Purge Across AF Spectrum")
    ax1.legend(frameon=True, fontsize=7.5, loc="upper right")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel C: Cohort Boxplot of Carried LLR across AF bins
    ax2 = axes[2]
    box_data = [
        cohort_carried.loc[cohort_carried["af_bin"] == lbl, "llr_carried"].dropna().to_numpy()
        for lbl in AF_LABELS
    ]
    bp = ax2.boxplot(box_data, tick_labels=AF_LABELS, patch_artist=True, showfliers=False, widths=0.5)
    box_colors = ["#be123c", "#f97316", "#eab308", "#0284c7", "#0d9488"]
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.8)
    ax2.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
    ax2.axhline(-2.0, color="#be123c", linestyle=":", linewidth=1, alpha=0.8, label="LLR = -2.0 threshold")
    ax2.tick_params(axis="x", labelsize=8)
    ax2.set_ylabel("Carried Haplotype LLR")
    ax2.set_title("C. Cohort LLR Distribution by Allele Frequency")
    ax2.legend(frameon=True, fontsize=8, loc="upper left")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig_path = OUT_DIR / "06_af_vs_llr_validation_panels_with_hgdp.png"
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"\nSaved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    analyze_af_vs_llr()
