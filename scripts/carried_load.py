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


def analyze_carried_mutational_load() -> None:
    """Evaluate allele-specific carried mutational load on H1 vs H2 and homozygous vs heterozygous sites."""
    summary_records = []
    carried_records = []

    for sample, (pop, superpop) in SAMPLES.items():
        pq_path = RESULTS_DIR / f"{sample}_chr22_vep_haplotypes.parquet"
        if not pq_path.exists():
            print(f"Skipping {sample}: {pq_path.name} not found.")
            continue

        df = pd.read_parquet(pq_path)

        # Subset to alleles physically carried on H1 (hap1 == 1) and H2 (hap2 == 1)
        h1_carried = df[df["hap1"] == 1].copy()
        h2_carried = df[df["hap2"] == 1].copy()

        # Zygosity classification for carried alleles
        h1_hom = h1_carried[h1_carried["hap2"] == 1]["llr_H1"]
        h1_het = h1_carried[h1_carried["hap2"] == 0]["llr_H1"]
        h2_hom = h2_carried[h2_carried["hap1"] == 1]["llr_H2"]
        h2_het = h2_carried[h2_carried["hap1"] == 0]["llr_H2"]

        # Store tidy long-format records for plotting
        for llr_val, zyg in zip(h1_carried["llr_H1"], np.where(h1_carried["hap2"] == 1, "Homozygous (1|1)", "Heterozygous (1|0)")):
            carried_records.append({
                "sample": sample,
                "population": pop,
                "superpopulation": superpop,
                "haplotype": "H1",
                "zygosity": zyg,
                "carried_llr": float(llr_val),
            })
        for llr_val, zyg in zip(h2_carried["llr_H2"], np.where(h2_carried["hap1"] == 1, "Homozygous (1|1)", "Heterozygous (0|1)")):
            carried_records.append({
                "sample": sample,
                "population": pop,
                "superpopulation": superpop,
                "haplotype": "H2",
                "zygosity": zyg,
                "carried_llr": float(llr_val),
            })

        all_het_carried = pd.concat([h1_het, h2_het], ignore_index=True)
        all_hom_carried = pd.concat([h1_hom, h2_hom], ignore_index=True)

        summary_records.append({
            "sample": sample,
            "population": pop,
            "superpopulation": superpop,
            "n_carried_H1": len(h1_carried),
            "n_carried_H2": len(h2_carried),
            "mean_llr_H1": float(h1_carried["llr_H1"].mean()),
            "mean_llr_H2": float(h2_carried["llr_H2"].mean()),
            "sum_neg_llr_H1": float(h1_carried.loc[h1_carried["llr_H1"] < 0, "llr_H1"].sum()),
            "sum_neg_llr_H2": float(h2_carried.loc[h2_carried["llr_H2"] < 0, "llr_H2"].sum()),
            "n_del_H1_lt_neg2": int((h1_carried["llr_H1"] < -2.0).sum()),
            "n_del_H2_lt_neg2": int((h2_carried["llr_H2"] < -2.0).sum()),
            "n_del_H1_lt_neg3": int((h1_carried["llr_H1"] < -3.0).sum()),
            "n_del_H2_lt_neg3": int((h2_carried["llr_H2"] < -3.0).sum()),
            "mean_llr_het_carried": float(all_het_carried.mean()),
            "mean_llr_hom_carried": float(all_hom_carried.mean()),
            "pct_het_lt_neg2": 100.0 * (all_het_carried < -2.0).mean(),
            "pct_hom_lt_neg2": 100.0 * (all_hom_carried < -2.0).mean(),
        })

    summary_df = pd.DataFrame(summary_records)
    summary_csv = OUT_DIR / "02_carried_mutational_load_summary_with_hgdp.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("=== Carried Haplotype Mutational Load Summary (chr22) ===")
    print(summary_df.to_string(index=False))

    carried_df = pd.DataFrame(carried_records)
    carried_df["is_hom"] = carried_df["zygosity"].str.startswith("Homozygous")

    # --- VISUALIZATION ---
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.5), dpi=300)

    labels = [f"{r['sample']}\n({r['population']})" for _, r in summary_df.iterrows()]
    x = np.arange(len(labels))
    w = 0.36

    # Panel A: Carried deleterious variants (LLR < -2.0 and LLR < -3.0) per haplotype
    ax0 = axes[0]
    ax0.bar(x - w / 2, summary_df["n_del_H1_lt_neg2"], width=w, label="H1 (LLR < -2.0)", color="#10b981", alpha=0.85)
    ax0.bar(x + w / 2, summary_df["n_del_H2_lt_neg2"], width=w, label="H2 (LLR < -2.0)", color="#f59e0b", alpha=0.85)
    ax0.bar(x - w / 2, summary_df["n_del_H1_lt_neg3"], width=w, label="H1 (LLR < -3.0)", color="#065f46")
    ax0.bar(x + w / 2, summary_df["n_del_H2_lt_neg3"], width=w, label="H2 (LLR < -3.0)", color="#92400e")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=7.5)
    ax0.set_ylabel("Number of Carried SNPs")
    ax0.set_title("A. Constrained Carried SNPs on H1 vs. H2")
    ax0.legend(frameon=True, fontsize=7.5)
    ax0.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: Heterozygous vs Homozygous carried alleles (fraction with LLR < -2.0)
    ax1 = axes[1]
    ax1.bar(x - w / 2, summary_df["pct_het_lt_neg2"], width=w, label="Heterozygous carried (1|0 or 0|1)", color="#6366f1")
    ax1.bar(x + w / 2, summary_df["pct_hom_lt_neg2"], width=w, label="Homozygous carried (1|1)", color="#ec4899")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylabel("Carried Alleles with LLR < -2.0 (%)")
    ax1.set_title("B. Purifying Selection: Het vs. Hom Carried Alleles")
    ax1.legend(frameon=True, fontsize=7.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel C: Empirical Cumulative Distribution (ECDF) of deleterious tail (LLR < -1.0) across individuals
    ax2 = axes[2]
    palette = [
        "#d97706",  # NA19238 (YRI)
        "#b45309",  # HG03491 (MSL)
        "#2563eb",  # NA12878 (CEU)
        "#059669",  # HG00512 (CHS)
        "#7c3aed",  # HG00731 (PUR)
        "#dc2626",  # HGDP01029 (SAN)
        "#db2777",  # HGDP01081 (MBU)
    ]
    for (sample, (pop, superpop)), color in zip(SAMPLES.items(), palette):
        sub_scores = np.sort(carried_df.loc[carried_df["sample"] == sample, "carried_llr"].to_numpy())
        ecdf_y = np.arange(1, len(sub_scores) + 1) / len(sub_scores)
        tail_mask = sub_scores <= -1.0
        is_hgdp = "HGDP" in superpop
        ax2.plot(
            sub_scores[tail_mask],
            ecdf_y[tail_mask],
            linestyle="--" if is_hgdp else "-",
            linewidth=2.1 if is_hgdp else 1.7,
            label=f"{sample} ({pop})",
            color=color,
        )

    ax2.axvline(-2.0, color="black", linestyle="--", linewidth=0.9, alpha=0.7, label="LLR = -2.0 threshold")
    ax2.set_xlabel("Carried Allele LLR  [log P(ALT | H_i) - log P(REF | H_i)]")
    ax2.set_ylabel("Cumulative Fraction of Carried Alleles")
    ax2.set_title("C. Deleterious Tail ECDF Across Cohort (LLR ≤ -1.0)")
    ax2.legend(frameon=True, fontsize=7.5, loc="upper left")
    ax2.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig_path = OUT_DIR / "02_carried_mutational_load_panels_with_hgdp.png"
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"\nSaved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    analyze_carried_mutational_load()
