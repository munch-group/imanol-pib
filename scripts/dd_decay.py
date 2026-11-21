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

HALF_WINDOW = 255  # 512 bp window: 255 bp upstream + center + 256 bp downstream
CI_Z = 1.96        # 95% confidence interval multiplier (mean +/- 1.96 * SEM)


def compute_het_window_features(df: pd.DataFrame, half_window: int = HALF_WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """
    For every variant position, compute:
    1. Distance (bp) to the nearest *other* heterozygous variant.
    2. Count of *other* heterozygous variants within +/- half_window bp.
    """
    pos = df["pos"].to_numpy()
    is_het = (df["hap1"] != df["hap2"]).to_numpy()
    het_pos = pos[is_het]

    n = len(pos)
    if len(het_pos) == 0:
        return np.full(n, np.nan), np.zeros(n, dtype=int)

    # 1. Nearest heterozygous neighbor (excluding self if pos itself is het)
    idx_right = np.searchsorted(het_pos, pos, side="left")
    is_self = (idx_right < len(het_pos)) & (het_pos[np.minimum(idx_right, len(het_pos) - 1)] == pos)
    idx_strict_right = np.where(is_self, idx_right + 1, idx_right)

    right_dist = np.where(
        idx_strict_right < len(het_pos),
        np.abs(het_pos[np.minimum(idx_strict_right, len(het_pos) - 1)] - pos),
        np.inf,
    )
    left_dist = np.where(
        idx_right > 0,
        np.abs(pos - het_pos[np.maximum(idx_right - 1, 0)]),
        np.inf,
    )
    nearest_dist = np.minimum(left_dist, right_dist)

    # 2. Number of other heterozygous variants within [pos - half_window, pos + half_window]
    left_bound = np.searchsorted(het_pos, pos - half_window, side="left")
    right_bound = np.searchsorted(het_pos, pos + half_window, side="right")
    het_count = (right_bound - left_bound) - is_het.astype(int)

    return nearest_dist, het_count


def mean_and_ci95(series: pd.Series) -> tuple[float, float]:
    """Return (mean, 1.96 * SEM) ignoring NaNs."""
    clean = series.dropna()
    if len(clean) == 0:
        return np.nan, np.nan
    mean_val = float(clean.mean())
    ci_val = float(CI_Z * clean.sem()) if len(clean) > 1 else 0.0
    return mean_val, ci_val


def analyze_window_density_and_decay() -> None:
    """Analyze spatial distance decay and local heterozygous clustering vs |Delta LLR|."""
    all_dfs = []
    summary_records = []

    for sample, (pop, superpop) in SAMPLES.items():
        pq_path = RESULTS_DIR / f"{sample}_chr22_vep_haplotypes.parquet"
        if not pq_path.exists():
            print(f"Skipping {sample}: {pq_path.name} not found.")
            continue

        df = pd.read_parquet(pq_path)
        df["sample"] = sample
        df["population"] = pop
        df["superpopulation"] = superpop
        df["abs_delta_llr"] = (df["llr_H1"] - df["llr_H2"]).abs()

        nearest_dist, het_count = compute_het_window_features(df, HALF_WINDOW)
        df["nearest_het_bp"] = nearest_dist
        df["het_neighbors_in_window"] = het_count

        all_dfs.append(df)

        in_win = df[df["het_neighbors_in_window"] > 0]
        proximal = df[df["nearest_het_bp"] <= 10]
        distal = df[(df["nearest_het_bp"] > 100) & (df["nearest_het_bp"] <= HALF_WINDOW)]

        m_1, ci_1 = mean_and_ci95(df.loc[df["het_neighbors_in_window"] == 1, "abs_delta_llr"])
        m_2, ci_2 = mean_and_ci95(df.loc[df["het_neighbors_in_window"] == 2, "abs_delta_llr"])
        m_3p, ci_3p = mean_and_ci95(df.loc[df["het_neighbors_in_window"] >= 3, "abs_delta_llr"])
        m_prox, ci_prox = mean_and_ci95(proximal["abs_delta_llr"])
        m_dist, ci_dist = mean_and_ci95(distal["abs_delta_llr"])

        summary_records.append({
            "sample": sample,
            "population": pop,
            "superpopulation": superpop,
            "n_with_het_neighbor": len(in_win),
            "mean_het_neighbors_when_present": float(in_win["het_neighbors_in_window"].mean()),
            "max_het_neighbors_in_window": int(df["het_neighbors_in_window"].max()),
            "mean_abs_delta_1_neighbor": m_1,
            "ci95_abs_delta_1_neighbor": ci_1,
            "mean_abs_delta_2_neighbors": m_2,
            "ci95_abs_delta_2_neighbors": ci_2,
            "mean_abs_delta_3plus_neighbors": m_3p,
            "ci95_abs_delta_3plus_neighbors": ci_3p,
            "mean_abs_delta_proximal_le_10bp": m_prox,
            "ci95_abs_delta_proximal_le_10bp": ci_prox,
            "mean_abs_delta_distal_100_255bp": m_dist,
            "ci95_abs_delta_distal_100_255bp": ci_dist,
            "proximal_to_distal_ratio": float(m_prox / m_dist) if m_dist > 0 else np.nan,
        })

    summary_df = pd.DataFrame(summary_records)
    summary_csv = OUT_DIR / "03_window_density_distance_decay_summary_with_hgdp.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("=== Window Density & Distance Decay Summary (chr22) ===")
    print(summary_df.to_string(index=False))

    cohort_df = pd.concat(all_dfs, ignore_index=True)

    # --- VISUALIZATION ---
    fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.6), dpi=300)
    palette = [
        "#d97706",  # NA19238 (YRI)
        "#b45309",  # HG03491 (MSL)
        "#2563eb",  # NA12878 (CEU)
        "#059669",  # HG00512 (CHS)
        "#7c3aed",  # HG00731 (PUR)
        "#dc2626",  # HGDP01029 (SAN)
        "#db2777",  # HGDP01081 (MBU)
    ]

    # Panel A: Spatial distance decay curve (1 bp to 255 bp) with 95% CI error bars
    ax0 = axes[0]
    within_win = cohort_df[cohort_df["nearest_het_bp"] <= HALF_WINDOW].copy()
    bins = np.array([0, 5, 15, 30, 50, 75, 100, 140, 180, 220, 256])
    within_win["dist_bin"] = pd.cut(within_win["nearest_het_bp"], bins=bins)

    for idx, ((sample, (pop, superpop)), color) in enumerate(zip(SAMPLES.items(), palette)):
        sub = within_win[within_win["sample"] == sample]
        grouped = sub.groupby("dist_bin", observed=False)["abs_delta_llr"]
        means = grouped.mean()
        ci95 = CI_Z * grouped.sem()
        # Slight horizontal jitter (+/- 1.5 bp) so overlapping error bars stay visually distinct
        x_jitter = (idx - (len(SAMPLES) - 1) / 2.0) * 0.55
        centers = np.array([iv.mid for iv in means.index]) + x_jitter
        is_hgdp = "HGDP" in superpop

        ax0.errorbar(
            centers,
            means.values,
            yerr=ci95.values,
            marker="D" if is_hgdp else "o",
            linestyle="--" if is_hgdp else "-",
            markersize=4.2,
            linewidth=1.9 if is_hgdp else 1.5,
            elinewidth=1.0,
            capsize=2.0,
            alpha=0.88,
            label=f"{sample} ({pop})",
            color=color,
        )

    ax0.set_xlabel("Distance to Nearest Heterozygous Neighbor (bp)")
    ax0.set_ylabel("Mean |llr_H1 - llr_H2| (±95% CI)")
    ax0.set_title("A. Spatial Decay Across 512 bp Window")
    ax0.legend(frameon=True, fontsize=7.5)
    ax0.grid(True, linestyle=":", alpha=0.5)

    # Panel B: Effect of local heterozygous neighbor count (0, 1, 2, 3, 4+) with 95% CI error bars
    ax1 = axes[1]
    cohort_df["neighbor_bucket"] = np.where(
        cohort_df["het_neighbors_in_window"] >= 4,
        "4+",
        cohort_df["het_neighbors_in_window"].astype(str),
    )
    bucket_order = ["0", "1", "2", "3", "4+"]
    x_pos = np.arange(len(bucket_order))
    n_samples = len(SAMPLES)
    bar_w = 0.80 / n_samples

    for idx, ((sample, (pop, _)), color) in enumerate(zip(SAMPLES.items(), palette)):
        sub = cohort_df[cohort_df["sample"] == sample]
        means = []
        errs = []
        for b in bucket_order:
            m_val, ci_val = mean_and_ci95(sub.loc[sub["neighbor_bucket"] == b, "abs_delta_llr"])
            means.append(m_val)
            errs.append(ci_val)
        offset = (idx - (n_samples - 1) / 2.0) * bar_w
        ax1.bar(
            x_pos + offset,
            means,
            yerr=errs,
            width=bar_w,
            label=f"{sample} ({pop})",
            color=color,
            error_kw={"elinewidth": 0.9, "capsize": 1.8, "ecolor": "#1f2937"},
        )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(bucket_order)
    ax1.set_xlabel("Heterozygous Neighbors Within ±255 bp")
    ax1.set_ylabel("Mean |llr_H1 - llr_H2| (±95% CI)")
    ax1.set_title("B. Shift Magnitude vs. Local Variant Density")
    ax1.legend(frameon=True, fontsize=7.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel C: Boxplot of |Delta LLR| by neighbor count across cohort (log scale)
    ax2 = axes[2]
    active_buckets = ["1", "2", "3", "4+"]
    box_data = [
        cohort_df.loc[
            (cohort_df["neighbor_bucket"] == b) & (cohort_df["abs_delta_llr"] > 0),
            "abs_delta_llr",
        ].to_numpy()
        for b in active_buckets
    ]
    bp = ax2.boxplot(box_data, tick_labels=active_buckets, patch_artist=True, showfliers=False, widths=0.5)
    box_colors = ["#93c5fd", "#60a5fa", "#2563eb", "#1e3a8a"]
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.8)
    ax2.set_yscale("log")
    ax2.set_xlabel("Heterozygous Neighbors Within ±255 bp")
    ax2.set_ylabel("|llr_H1 - llr_H2| (log scale)")
    ax2.set_title("C. Shift Distribution by Neighbor Count (Cohort)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig_path = OUT_DIR / "03_window_density_distance_decay_panels_with_hgdp.png"
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"\nSaved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    analyze_window_density_and_decay()
