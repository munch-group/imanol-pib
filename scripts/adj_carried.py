from pathlib import Path
import numpy as np
import pandas as pd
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
    "HGDP01029": ("SAN", "AFR-HGDP"),
    "HGDP01081": ("MBU", "AFR-HGDP"),
}

STRONG_SHIFT_THRESHOLD = 0.25


def analyze_controlled_cis_epistasis() -> None:
    """Compare uncontrolled vs. MNP-filtered (>3 bp) and deleterious-regime cis-epistasis."""
    all_het_dfs = []

    for sample, (pop, superpop) in SAMPLES.items():
        pq_path = RESULTS_DIR / f"{sample}_chr22_vep_haplotypes.parquet"
        if not pq_path.exists():
            print(f"Skipping {sample}: {pq_path.name} not found.")
            continue

        df = pd.read_parquet(pq_path).sort_values("pos").reset_index(drop=True)
        pos = df["pos"].to_numpy()
        dist_prev = np.r_[np.inf, np.diff(pos)]
        dist_next = np.r_[np.diff(pos), np.inf]
        df["min_dist_any"] = np.minimum(dist_prev, dist_next)

        het = df[df["hap1"] != df["hap2"]].copy()
        het["sample"] = sample
        het["population"] = pop
        het["superpopulation"] = superpop
        het["llr_carried"] = np.where(het["hap1"] == 1, het["llr_H1"], het["llr_H2"])
        het["llr_unpaired"] = np.where(het["hap1"] == 1, het["llr_H2"], het["llr_H1"])
        het["delta_cis"] = het["llr_carried"] - het["llr_unpaired"]
        het["abs_delta_cis"] = het["delta_cis"].abs()
        all_het_dfs.append(het)

    cohort_het = pd.concat(all_het_dfs, ignore_index=True)

    # Define the 3 progressive control tiers
    tiers = [
        ("0. Uncontrolled\n(All Het SNPs)", cohort_het),
        ("1. No MNPs\n(Spacing > 3 bp)", cohort_het[cohort_het["min_dist_any"] > 3]),
        (
            "2. No MNPs + Del. Regime\n(> 3 bp & Both LLRs ≤ 0)",
            cohort_het[
                (cohort_het["min_dist_any"] > 3)
                & (cohort_het["llr_carried"] <= 0)
                & (cohort_het["llr_unpaired"] <= 0)
            ],
        ),
    ]

    summary_rows = []
    for tier_label, sub_all in tiers:
        tier_clean = tier_label.replace("\n", " ")
        for sample, (pop, superpop) in SAMPLES.items():
            sub = sub_all[sub_all["sample"] == sample]
            n_comp = int((sub["delta_cis"] > STRONG_SHIFT_THRESHOLD).sum())
            n_aggr = int((sub["delta_cis"] < -STRONG_SHIFT_THRESHOLD).sum())

            # Constrained site buffering (llr_unpaired < -1.5 and delta_cis != 0)
            del_bg = sub[(sub["llr_unpaired"] < -1.5) & (sub["delta_cis"] != 0)]
            pct_buf = 100.0 * (del_bg["delta_cis"] > 0).mean() if len(del_bg) > 0 else np.nan

            summary_rows.append({
                "tier": tier_clean,
                "sample": sample,
                "population": pop,
                "superpopulation": superpop,
                "n_strong_compensatory": n_comp,
                "n_strong_aggravating": n_aggr,
                "comp_to_aggr_ratio": float(n_comp / max(n_aggr, 1)),
                "pct_buffered_lt_neg1_5": float(pct_buf),
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "04b_cis_controlled_summary_with_hgdp.csv", index=False)

    print("=== Controlled vs. Uncontrolled Cis-Epistasis Summary (chr22) ===")
    print(summary_df.to_string(index=False))

    # --- VISUALIZATION ---
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.5), dpi=300)

    # Panel A: Cohort-wide strong compensatory vs aggravating counts across the 3 tiers
    ax0 = axes[0]
    tier_names = [t[0] for t in tiers]
    comp_totals = [int((t[1]["delta_cis"] > STRONG_SHIFT_THRESHOLD).sum()) for t in tiers]
    aggr_totals = [int((t[1]["delta_cis"] < -STRONG_SHIFT_THRESHOLD).sum()) for t in tiers]
    x_t = np.arange(len(tiers))
    w = 0.35

    b1 = ax0.bar(x_t - w / 2, comp_totals, width=w, label="Cis-Compensatory (ΔLLR_cis > +0.25)", color="#0d9488")
    b2 = ax0.bar(x_t + w / 2, aggr_totals, width=w, label="Cis-Aggravating (ΔLLR_cis < -0.25)", color="#e11d48")
    ax0.set_xticks(x_t)
    ax0.set_xticklabels(tier_names, fontsize=8.5)
    ax0.set_ylabel("Total Strong Variants Across Cohort (chr22)")
    ax0.set_title("A. Strong Shifts Before vs. After Controls")
    ax0.legend(frameon=True, fontsize=8)
    ax0.grid(axis="y", linestyle=":", alpha=0.5)

    for bar in b1:
        h = bar.get_height()
        ax0.text(bar.get_x() + bar.get_width() / 2, h + 20, f"{h:,}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0f766e")
    for bar in b2:
        h = bar.get_height()
        ax0.text(bar.get_x() + bar.get_width() / 2, h + 20, f"{h:,}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#be123c")

    # Annotate Comp/Aggr ratios above each pair
    for i, (c_val, a_val) in enumerate(zip(comp_totals, aggr_totals)):
        top_y = max(c_val, a_val) + 120
        ax0.text(i, top_y, f"Ratio: {c_val / a_val:.2f}x", ha="center", va="bottom", fontsize=8.5,
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#f1f5f9", edgecolor="#94a3b8", lw=0.8))
    ax0.set_ylim(0, max(comp_totals) * 1.18)

    # Panel B: Per-individual Comp/Aggr ratio across the 3 tiers
    ax1 = axes[1]
    sample_labels = [f"{s}\n({SAMPLES[s][0]})" for s in SAMPLES]
    x_s = np.arange(len(sample_labels))
    bar_w = 0.25
    tier_colors = ["#64748b", "#2563eb", "#7c3aed"]

    for idx, (t_clean, color) in enumerate(zip(summary_df["tier"].unique(), tier_colors)):
        sub = summary_df[summary_df["tier"] == t_clean]
        # Preserve sample order
        ratios = [float(sub.loc[sub["sample"] == s, "comp_to_aggr_ratio"].iloc[0]) for s in SAMPLES]
        ax1.bar(x_s + (idx - 1) * bar_w, ratios, width=bar_w, label=tier_names[idx].replace("\n", " "), color=color)

    ax1.axhline(1.0, color="black", linestyle="--", linewidth=1, alpha=0.75, label="1.0x Balanced Ratio")
    ax1.set_xticks(x_s)
    ax1.set_xticklabels(sample_labels, fontsize=7.5)
    ax1.set_ylabel("Compensatory / Aggravating Ratio (|ΔLLR| > 0.25)")
    ax1.set_title("B. Asymmetry Ratio by Individual & Control Tier")
    ax1.legend(frameon=True, fontsize=7.5, loc="upper right")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel C: Scattered Carried vs Unpaired LLR specifically for MNP-filtered (> 3 bp) strong shifts
    ax2 = axes[2]
    no_mnp_strong = tiers[1][1][tiers[1][1]["abs_delta_cis"] > STRONG_SHIFT_THRESHOLD]
    comp_pts = no_mnp_strong[no_mnp_strong["delta_cis"] > 0]
    aggr_pts = no_mnp_strong[no_mnp_strong["delta_cis"] < 0]

    ax2.scatter(comp_pts["llr_unpaired"], comp_pts["llr_carried"], s=14, alpha=0.65, color="#0d9488",
                label=f"Cis-Compensatory > 3 bp (n={len(comp_pts):,})", rasterized=True)
    ax2.scatter(aggr_pts["llr_unpaired"], aggr_pts["llr_carried"], s=14, alpha=0.65, color="#e11d48",
                label=f"Cis-Aggravating > 3 bp (n={len(aggr_pts):,})", rasterized=True)
    lims = [
        min(no_mnp_strong["llr_unpaired"].min(), no_mnp_strong["llr_carried"].min()) - 0.3,
        max(no_mnp_strong["llr_unpaired"].max(), no_mnp_strong["llr_carried"].max()) + 0.3,
    ]
    ax2.plot(lims, lims, "--", color="black", linewidth=1, alpha=0.7)
    ax2.axvline(0, color="gray", linestyle=":", linewidth=0.8)
    ax2.axhline(0, color="gray", linestyle=":", linewidth=0.8)
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel("Unpaired Haplotype LLR (Without Cis-Neighbors)")
    ax2.set_ylabel("Carried Haplotype LLR (With True Cis-Neighbors)")
    ax2.set_title("C. Carried vs. Unpaired LLR (Spacing > 3 bp)")
    ax2.legend(frameon=True, fontsize=8, loc="upper left")
    ax2.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig_path = OUT_DIR / "04b_cis_controlled_comparison_panels_with_hgdp.png"
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"\nSaved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    analyze_controlled_cis_epistasis()
