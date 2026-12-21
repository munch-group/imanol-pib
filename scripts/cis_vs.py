from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

# --- 1. PATHS & SAMPLE METADATA ---
RESULTS_DIR = Path("/faststorage/project/imanol-pib/people/imanolhpc/gpn/results/vep_chr22")
OUT_DIR = RESULTS_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES = {
    "NA19238": ("YRI", "AFR"),
    "HG03491": ("MSL", "AFR"),
    "NA12878": ("CEU", "EUR"),
    "HG00512": ("CHS", "EAS"),
    "HG00731": ("PUR", "AMR"),
}

STRONG_SHIFT_THRESHOLD = 0.25  # Minimum |Delta LLR_cis| to classify as strong buffering/aggravation


def analyze_cis_epistasis() -> None:
    """
    Compare carried vs. unpaired haplotype LLR for heterozygous variants (1|0 and 0|1)
    to test for cis-compensatory (buffering) vs. cis-aggravating interactions.
    """
    summary_records = []
    het_dfs = []

    for sample, (pop, superpop) in SAMPLES.items():
        pq_path = RESULTS_DIR / f"{sample}_chr22_vep_haplotypes.parquet"
        if not pq_path.exists():
            print(f"Skipping {sample}: {pq_path.name} not found.")
            continue

        df = pd.read_parquet(pq_path)

        # Restrict to heterozygous variants (1|0 or 0|1)
        het = df[df["hap1"] != df["hap2"]].copy()
        het["sample"] = sample
        het["population"] = pop
        het["superpopulation"] = superpop

        # Assign carried vs. unpaired haplotype LLR
        het["llr_carried"] = np.where(het["hap1"] == 1, het["llr_H1"], het["llr_H2"])
        het["llr_unpaired"] = np.where(het["hap1"] == 1, het["llr_H2"], het["llr_H1"])
        het["delta_cis"] = het["llr_carried"] - het["llr_unpaired"]
        het["abs_delta_cis"] = het["delta_cis"].abs()

        # Focus on sites where flanking context actually differs between H1 and H2
        modulated = het[het["delta_cis"] != 0].copy()
        n_mod = len(modulated)

        n_comp_any = int((modulated["delta_cis"] > 0).sum())
        n_aggr_any = int((modulated["delta_cis"] < 0).sum())

        n_comp_strong = int((modulated["delta_cis"] > STRONG_SHIFT_THRESHOLD).sum())
        n_aggr_strong = int((modulated["delta_cis"] < -STRONG_SHIFT_THRESHOLD).sum())

        # Binomial test for asymmetry between compensatory vs aggravating shifts
        binom_all = stats.binomtest(n_comp_any, n_comp_any + n_aggr_any, p=0.5)
        binom_strong = stats.binomtest(n_comp_strong, n_comp_strong + n_aggr_strong, p=0.5)

        # Subset specifically to variants that are deleterious on the unpaired background (llr_unpaired < -1.5)
        del_bg = modulated[modulated["llr_unpaired"] < -1.5]
        mean_rescue_on_del = float(del_bg["delta_cis"].mean()) if len(del_bg) else np.nan
        pct_rescued_del = 100.0 * (del_bg["delta_cis"] > 0).mean() if len(del_bg) else np.nan

        het_dfs.append(modulated)

        summary_records.append({
            "sample": sample,
            "population": pop,
            "superpopulation": superpop,
            "total_het_snps": len(het),
            "context_modulated_het": n_mod,
            "pct_compensatory_any": 100.0 * n_comp_any / n_mod,
            "pct_aggravating_any": 100.0 * n_aggr_any / n_mod,
            "binom_p_any": float(binom_all.pvalue),
            "n_strong_compensatory": n_comp_strong,
            "n_strong_aggravating": n_aggr_strong,
            "strong_comp_to_aggr_ratio": float(n_comp_strong / max(n_aggr_strong, 1)),
            "binom_p_strong": float(binom_strong.pvalue),
            "mean_delta_cis_all": float(modulated["delta_cis"].mean()),
            "pct_buffered_when_unpaired_lt_neg1_5": pct_rescued_del,
            "mean_delta_when_unpaired_lt_neg1_5": mean_rescue_on_del,
        })

    summary_df = pd.DataFrame(summary_records)
    summary_csv = OUT_DIR / "04_cis_compensatory_vs_aggravating_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("=== Cis-Compensatory vs. Cis-Aggravating Summary (chr22 Het SNPs) ===")
    print(summary_df.to_string(index=False))

    cohort_mod = pd.concat(het_dfs, ignore_index=True)

    # Export top 50 strongest cis-buffered and top 50 strongest cis-aggravated variants
    cols = ["sample", "population", "chrom", "pos", "ref", "alt", "hap1", "hap2", "llr_carried", "llr_unpaired", "delta_cis"]
    cohort_mod.sort_values("delta_cis", ascending=False).head(50)[cols].to_csv(
        OUT_DIR / "04_top50_cis_compensated_variants.csv", index=False
    )
    cohort_mod.sort_values("delta_cis", ascending=True).head(50)[cols].to_csv(
        OUT_DIR / "04_top50_cis_aggravated_variants.csv", index=False
    )

    # --- VISUALIZATION ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    labels = [f"{r['sample']}\n({r['population']})" for _, r in summary_df.iterrows()]
    x = np.arange(len(labels))
    w = 0.36

    # Panel A: Strong cis-compensatory vs cis-aggravating counts (|Delta LLR_cis| > 0.25)
    ax0 = axes[0]
    ax0.bar(x - w / 2, summary_df["n_strong_compensatory"], width=w, label="Cis-Compensatory (ΔLLR_cis > +0.25)", color="#0d9488")
    ax0.bar(x + w / 2, summary_df["n_strong_aggravating"], width=w, label="Cis-Aggravating (ΔLLR_cis < -0.25)", color="#e11d48")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels)
    ax0.set_ylabel("Heterozygous Variants (chr22)")
    ax0.set_title("A. Strong Cis-Buffering vs. Cis-Aggravation")
    ax0.legend(frameon=True, fontsize=8)
    ax0.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: Buffering rate specifically on deleterious-background variants (llr_unpaired < -1.5)
    ax1 = axes[1]
    bars = ax1.bar(x, summary_df["pct_buffered_when_unpaired_lt_neg1_5"], width=0.55, color="#3b82f6", edgecolor="black", linewidth=0.6)
    ax1.axhline(50.0, color="black", linestyle="--", linewidth=1, alpha=0.75, label="50% Null Expectation")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Variants Buffered on Carried Haplotype (%)")
    ax1.set_title("B. Cis-Buffering Among Constrained Sites (LLR_unpaired < -1.5)")
    ax1.legend(frameon=True, fontsize=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    for bar, val in zip(bars, summary_df["pct_buffered_when_unpaired_lt_neg1_5"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)

    # Panel C: Unpaired LLR vs Carried LLR scatter for strong shifts (|Delta LLR_cis| > 0.25)
    ax2 = axes[2]
    strong_cohort = cohort_mod[cohort_mod["abs_delta_cis"] > STRONG_SHIFT_THRESHOLD]
    comp_pts = strong_cohort[strong_cohort["delta_cis"] > 0]
    aggr_pts = strong_cohort[strong_cohort["delta_cis"] < 0]

    ax2.scatter(comp_pts["llr_unpaired"], comp_pts["llr_carried"], s=10, alpha=0.6, color="#0d9488", label=f"Cis-Compensatory (n={len(comp_pts):,})", rasterized=True)
    ax2.scatter(aggr_pts["llr_unpaired"], aggr_pts["llr_carried"], s=10, alpha=0.6, color="#e11d48", label=f"Cis-Aggravating (n={len(aggr_pts):,})", rasterized=True)
    lims = [
        min(strong_cohort["llr_unpaired"].min(), strong_cohort["llr_carried"].min()) - 0.3,
        max(strong_cohort["llr_unpaired"].max(), strong_cohort["llr_carried"].max()) + 0.3,
    ]
    ax2.plot(lims, lims, "--", color="black", linewidth=1, alpha=0.7)
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel("Unpaired Haplotype LLR (Without Cis-Neighbors)")
    ax2.set_ylabel("Carried Haplotype LLR (With True Cis-Neighbors)")
    ax2.set_title("C. Carried vs. Unpaired LLR (|ΔLLR_cis| > 0.25)")
    ax2.legend(frameon=True, fontsize=8, loc="upper left")
    ax2.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig_path = OUT_DIR / "04_cis_compensatory_vs_aggravating_panels.png"
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"\nSaved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    analyze_cis_epistasis()
