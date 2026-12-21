from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

# --- 1. PATHS & CONFIGURATION ---
RESULTS_DIR = Path("/faststorage/project/imanol-pib/people/imanolhpc/gpn/results/vep_chr22")
OUT_DIR = RESULTS_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_CSV = OUT_DIR / "04b_cis_controlled_summary_with_hgdp.csv"

POP_ORDER = ["SAN", "MBU", "YRI", "MSL", "PUR", "CEU", "CHS"]
POP_COLORS = {
    "SAN": "#dc2626",
    "MBU": "#db2777",
    "YRI": "#d97706",
    "MSL": "#b45309",
    "PUR": "#7c3aed",
    "CEU": "#2563eb",
    "CHS": "#059669",
}


def benjamini_hochberg(p_values: list[float]) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked_p = p[order]
    adj = ranked_p * n / (np.arange(1, n + 1))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty_like(adj)
    out[order] = adj
    return out


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (low, high) for proportion k / n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)
    return max(0.0, center - half), min(1.0, center + half)


def run_cis_asymmetry_statistics() -> None:
    """Reproduce omnibus, binomial, and pairwise Fisher exact tests across control tiers."""
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Missing input summary CSV: {INPUT_CSV}\n"
            "Run adj_carried.py first to generate 04b_cis_controlled_summary_with_hgdp.csv."
        )

    df = pd.read_csv(INPUT_CSV)

    omnibus_rows = []
    binomial_rows = []
    pairwise_rows = []

    for tier_name, sub in df.groupby("tier", sort=False):
        # Preserve evolutionary/cohort ordering
        sub = sub.set_index("population").reindex(POP_ORDER).reset_index()

        # 1. Omnibus 7x2 Chi-square contingency test
        table = sub[["n_strong_compensatory", "n_strong_aggravating"]].to_numpy(dtype=int)
        chi2, p_chi2, dof, _ = stats.chi2_contingency(table)
        tot_comp = int(table[:, 0].sum())
        tot_aggr = int(table[:, 1].sum())

        omnibus_rows.append({
            "tier": tier_name,
            "total_compensatory": tot_comp,
            "total_aggravating": tot_aggr,
            "cohort_comp_to_aggr_ratio": float(tot_comp / max(tot_aggr, 1)),
            "cohort_pct_compensatory": float(100.0 * tot_comp / max(tot_comp + tot_aggr, 1)),
            "chi2_stat": float(chi2),
            "dof": int(dof),
            "omnibus_p_value": float(p_chi2),
        })

        # 2. Per-individual exact binomial test vs 1:1 balance (p = 0.5)
        tier_binom_p = []
        for _, r in sub.iterrows():
            c = int(r["n_strong_compensatory"])
            a = int(r["n_strong_aggravating"])
            n_tot = c + a
            pct_comp = 100.0 * c / n_tot if n_tot > 0 else np.nan
            ci_low, ci_high = wilson_ci(c, n_tot)
            p_bin = float(stats.binomtest(c, n=n_tot, p=0.5).pvalue) if n_tot > 0 else np.nan
            tier_binom_p.append(p_bin)

            binomial_rows.append({
                "tier": tier_name,
                "sample": r["sample"],
                "population": r["population"],
                "superpopulation": r["superpopulation"],
                "n_compensatory": c,
                "n_aggravating": a,
                "n_total_strong": n_tot,
                "comp_to_aggr_ratio": float(c / max(a, 1)),
                "pct_compensatory": float(pct_comp),
                "ci95_low_pct": float(100.0 * ci_low),
                "ci95_high_pct": float(100.0 * ci_high),
                "binom_p_vs_1to1": p_bin,
            })

        # Apply BH-FDR across the 7 individuals within each tier
        adj_bin = benjamini_hochberg(tier_binom_p)
        for i in range(len(sub)):
            binomial_rows[-len(sub) + i]["binom_fdr_bh"] = float(adj_bin[i])

        # 3. All 21 pairwise Fisher's exact tests between populations within each tier
        tier_pair_p = []
        records = sub.to_dict("records")
        for r1, r2 in itertools.combinations(records, 2):
            c1, a1 = int(r1["n_strong_compensatory"]), int(r1["n_strong_aggravating"])
            c2, a2 = int(r2["n_strong_compensatory"]), int(r2["n_strong_aggravating"])
            odds_ratio, p_fish = stats.fisher_exact([[c1, a1], [c2, a2]])
            tier_pair_p.append(float(p_fish))

            pairwise_rows.append({
                "tier": tier_name,
                "pop_1": r1["population"],
                "sample_1": r1["sample"],
                "ratio_1": float(c1 / max(a1, 1)),
                "pop_2": r2["population"],
                "sample_2": r2["sample"],
                "ratio_2": float(c2 / max(a2, 1)),
                "odds_ratio": float(odds_ratio),
                "fisher_p_value": float(p_fish),
            })

        adj_pair = benjamini_hochberg(tier_pair_p)
        n_pairs = len(tier_pair_p)
        for i in range(n_pairs):
            pairwise_rows[-n_pairs + i]["fisher_fdr_bh"] = float(adj_pair[i])

    omnibus_df = pd.DataFrame(omnibus_rows)
    binomial_df = pd.DataFrame(binomial_rows)
    pairwise_df = pd.DataFrame(pairwise_rows)

    # Save structured tables
    omnibus_csv = OUT_DIR / "04c_cis_omnibus_chi2_with_hgdp.csv"
    binomial_csv = OUT_DIR / "04c_cis_individual_binomial_with_hgdp.csv"
    pairwise_csv = OUT_DIR / "04c_cis_pairwise_fisher_with_hgdp.csv"

    omnibus_df.to_csv(omnibus_csv, index=False)
    binomial_df.to_csv(binomial_csv, index=False)
    pairwise_df.to_csv(pairwise_csv, index=False)

    print("=== 1. Omnibus 7x2 Chi-Square Summary ===")
    print(omnibus_df.to_string(index=False))

    print("\n=== 2. Per-Individual Binomial Tests vs. 1:1 Balance ===")
    print(binomial_df.to_string(index=False))

    print("\n=== 3. Significant Pairwise Fisher Exact Contrasts (unadjusted p < 0.05) ===")
    sig_pairs = pairwise_df[pairwise_df["fisher_p_value"] < 0.05].sort_values(["tier", "fisher_p_value"])
    print(sig_pairs.to_string(index=False))

    # --- VISUALIZATION ---
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=300)
    tiers_list = list(omnibus_df["tier"])

    # Panel A: Compensatory share (%) with 95% Wilson CI across individuals & tiers
    ax0 = axes[0]
    x_pop = np.arange(len(POP_ORDER))
    offsets = [-0.24, 0.0, 0.24]
    tier_markers = ["o", "s", "^"]
    tier_styles = [
        ("0. Uncontrolled (All Het)", "#64748b"),
        ("1. No MNPs (> 3 bp)", "#2563eb"),
        ("2. No MNPs + Del. Regime", "#7c3aed"),
    ]

    for t_idx, (tier_full, (short_lbl, t_color)) in enumerate(zip(tiers_list, tier_styles)):
        sub_b = binomial_df[binomial_df["tier"] == tier_full].set_index("population").reindex(POP_ORDER)
        y_vals = sub_b["pct_compensatory"].to_numpy()
        y_err_low = y_vals - sub_b["ci95_low_pct"].to_numpy()
        y_err_high = sub_b["ci95_high_pct"].to_numpy() - y_vals

        ax0.errorbar(
            x_pop + offsets[t_idx],
            y_vals,
            yerr=[y_err_low, y_err_high],
            fmt=tier_markers[t_idx],
            color=t_color,
            ecolor=t_color,
            elinewidth=1.3,
            capsize=3.0,
            markersize=6.0,
            label=short_lbl,
        )

        # Mark binomial p < 0.05 points with a star
        for p_i, (_, row) in enumerate(sub_b.iterrows()):
            if row["binom_p_vs_1to1"] < 0.05:
                ax0.text(
                    p_i + offsets[t_idx],
                    row["ci95_high_pct"] + 1.3,
                    "*",
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    fontweight="bold",
                    color=t_color,
                )

    ax0.axhline(50.0, color="black", linestyle="--", linewidth=1.1, alpha=0.75, label="50% (1:1 Balanced Ratio)")
    ax0.set_xticks(x_pop)
    ax0.set_xticklabels(POP_ORDER, fontweight="bold")
    ax0.set_ylim(15, 85)
    ax0.set_ylabel("Compensatory Share of Strong Shifts (%) [±95% Wilson CI]")
    ax0.set_title("A. Population Divergence Behind the Cohort Average (* p < 0.05 vs 1:1)")
    ax0.legend(frameon=True, fontsize=8, loc="upper left")
    ax0.grid(True, linestyle=":", alpha=0.5)

    # Panel B: Pairwise -log10(Fisher p-value) heatmap for Tier 1 (Spacing > 3 bp)
    ax1 = axes[1]
    tier1_name = tiers_list[1]
    sub_p = pairwise_df[pairwise_df["tier"] == tier1_name]
    n_p = len(POP_ORDER)
    mat_logp = np.zeros((n_p, n_p))
    mat_pval = np.ones((n_p, n_p))

    pop_to_idx = {p: i for i, p in enumerate(POP_ORDER)}
    for _, r in sub_p.iterrows():
        i, j = pop_to_idx[r["pop_1"]], pop_to_idx[r["pop_2"]]
        pv = r["fisher_p_value"]
        mat_pval[i, j] = mat_pval[j, i] = pv
        mat_logp[i, j] = mat_logp[j, i] = -np.log10(max(pv, 1e-12))

    im = ax1.imshow(mat_logp, cmap="YlOrRd", vmin=0.0, vmax=max(3.0, mat_logp.max()))
    ax1.set_xticks(np.arange(n_p))
    ax1.set_yticks(np.arange(n_p))
    ax1.set_xticklabels(POP_ORDER, fontweight="bold")
    ax1.set_yticklabels(POP_ORDER, fontweight="bold")
    ax1.set_title("B. Tier 1 (> 3 bp) Pairwise Fisher's Exact p-values")

    for i in range(n_p):
        for j in range(n_p):
            if i == j:
                txt = "—"
                col = "#475569"
            else:
                pv = mat_pval[i, j]
                txt = f"{pv:.3f}" if pv >= 0.001 else f"{pv:.1e}"
                col = "white" if mat_logp[i, j] > 1.8 else "black"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=8, color=col,
                     fontweight="bold" if (i != j and mat_pval[i, j] < 0.05) else "normal")

    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("-log10(Fisher exact p-value)", fontsize=8.5)

    plt.tight_layout()
    fig_path = OUT_DIR / "04c_cis_asymmetry_stats_panels_with_hgdp.png"
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"\nSaved statistical tables and figure to: {OUT_DIR}")


if __name__ == "__main__":
    run_cis_asymmetry_statistics()
