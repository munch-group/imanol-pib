from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- 1. PATHS & SAMPLE METADATA ---
RESULTS_DIR = Path("/faststorage/project/imanol-pib/people/imanolhpc/gpn/results/vep_chr22")
OUT_DIR = RESULTS_DIR / "plots/analysis_01_context_sensitivity"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES = {
    "NA19238": ("YRI", "AFR"),
    "HG03491": ("MSL", "AFR"),
    "NA12878": ("CEU", "EUR"),
    "HG00512": ("CHS", "EAS"),
    "HG00731": ("PUR", "AMR"),
}


def analyze_context_sensitivity() -> None:
    """Quantify haplotype context sensitivity (Delta LLR = llr_H1 - llr_H2) across the cohort."""
    summary_records = []
    shifted_dfs = []

    for sample, (pop, superpop) in SAMPLES.items():
        pq_path = RESULTS_DIR / f"{sample}_chr22_vep_haplotypes.parquet"
        if not pq_path.exists():
            print(f"Skipping {sample}: {pq_path.name} not found.")
            continue

        df = pd.read_parquet(pq_path)
        df["sample"] = sample
        df["population"] = pop
        df["superpopulation"] = superpop
        df["delta_llr"] = df["llr_H1"] - df["llr_H2"]
        df["abs_delta_llr"] = df["delta_llr"].abs()

        is_shifted = df["abs_delta_llr"] > 0
        shifted = df[is_shifted].copy()
        shifted_dfs.append(shifted)

        summary_records.append({
            "sample": sample,
            "population": pop,
            "superpopulation": superpop,
            "total_snps": len(df),
            "het_snps": int((df["hap1"] != df["hap2"]).sum()),
            "n_shifted_any": int(is_shifted.sum()),
            "pct_shifted_any": 100.0 * is_shifted.mean(),
            "n_abs_delta_gt_0_10": int((df["abs_delta_llr"] > 0.10).sum()),
            "n_abs_delta_gt_0_25": int((df["abs_delta_llr"] > 0.25).sum()),
            "n_abs_delta_gt_0_50": int((df["abs_delta_llr"] > 0.50).sum()),
            "n_abs_delta_gt_1_00": int((df["abs_delta_llr"] > 1.00).sum()),
            "median_abs_delta_shifted": float(shifted["abs_delta_llr"].median()) if len(shifted) else 0.0,
            "p95_abs_delta_shifted": float(np.percentile(shifted["abs_delta_llr"], 95)) if len(shifted) else 0.0,
            "max_abs_delta": float(df["abs_delta_llr"].max()),
        })

    summary_df = pd.DataFrame(summary_records)
    summary_csv = OUT_DIR / "01_context_sensitivity_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("=== Context-Sensitivity Summary (chr22) ===")
    print(summary_df.to_string(index=False))

    all_shifted = pd.concat(shifted_dfs, ignore_index=True)

    # Export top 100 largest context shifts across the cohort
    top_shifts = (
        all_shifted.sort_values("abs_delta_llr", ascending=False)
        .head(100)[["sample", "population", "superpopulation", "chrom", "pos", "ref", "alt", "hap1", "hap2", "llr_H1", "llr_H2", "delta_llr", "abs_delta_llr"]]
    )
    top_shifts.to_csv(OUT_DIR / "01_top100_context_shifted_variants.csv", index=False)

    # --- VISUALIZATION ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=300)

    label = [f"{r['sample']}\n({r['population']})" for _, r in summary_df.iterrows()]
    colors = ["#d97706" if r["superpopulation"] == "AFR" else "#2563eb" for _, r in summary_df.iterrows()]
    x = np.arange(len(label))

    # Panel A: Percentage of variants with non-zero Delta LLR
    ax0 = axes[0]
    bars = ax0.bar(x, summary_df["pct_shifted_any"], color=colors, width=0.58, edgecolor="black", linewidth=0.6)
    ax0.set_xticks(x)
    ax0.set_xticklabels(label)
    ax0.set_ylabel("Variants with llr_H1 ≠ llr_H2 (%)")
    ax0.set_title("A. Context-Modulated Fraction (chr22)")
    ax0.grid(axis="y", linestyle=":", alpha=0.5)
    for bar, val in zip(bars, summary_df["pct_shifted_any"]):
        ax0.text(bar.get_x() + bar.get_width() / 2, val + 0.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)

    # Panel B: Counts exceeding effect-shift thresholds
    ax1 = axes[1]
    w = 0.25
    ax1.bar(x - w, summary_df["n_abs_delta_gt_0_10"], width=w, label="|ΔLLR| > 0.10", color="#93c5fd")
    ax1.bar(x, summary_df["n_abs_delta_gt_0_25"], width=w, label="|ΔLLR| > 0.25", color="#3b82f6")
    ax1.bar(x + w, summary_df["n_abs_delta_gt_0_50"], width=w, label="|ΔLLR| > 0.50", color="#1e3a8a")
    ax1.set_xticks(x)
    ax1.set_xticklabels(label)
    ax1.set_ylabel("Number of Variants")
    ax1.set_title("B. Variants Exceeding |ΔLLR| Thresholds")
    ax1.legend(frameon=True, fontsize=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel C: Boxplot of |Delta LLR| (log scale) among context-shifted variants
    ax2 = axes[2]
    box_data = [
        all_shifted.loc[all_shifted["sample"] == s, "abs_delta_llr"].to_numpy()
        for s in summary_df["sample"]
    ]
    bp = ax2.boxplot(box_data, label=label, patch_artist=True, showfliers=False, widths=0.5)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax2.set_yscale("log")
    ax2.set_ylabel("|llr_H1 - llr_H2| (log scale)")
    ax2.set_title("C. Shift Magnitude Distribution (ΔLLR ≠ 0)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig_path = OUT_DIR / "01_context_sensitivity_panels.png"
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"\nSaved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    analyze_context_sensitivity()
