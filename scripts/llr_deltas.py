from pathlib import Path
from itertools import combinations
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

VEP_DIR = Path("/faststorage/project/imanol-pib/people/imanolhpc/gpn/results/vep_chr22")
OUT_DIR = VEP_DIR / "plots" / "individual_delta_llr"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_LABELS = {
    "HG00512":   "HG00512 (Han Chinese, EAS)",
    "HG00731":   "HG00731 (Puerto Rican, AMR)",
    "HG03491":   "HG03491 (Punjabi, SAS)",
    "HGDP01029": "HGDP01029 (San, AFR)",
    "HGDP01081": "HGDP01081 (Mbuti, AFR)",
    "NA12878":   "NA12878 (European CEU, EUR)",
    "NA19238":   "NA19238 (Yoruba YRI, AFR)",
}
SAMPLES = list(SAMPLE_LABELS.keys())
JOIN_KEYS = ["chrom", "pos", "ref", "alt"]

# 1. Load each individual's phased VEP haplotype table
indiv_dfs = {}
print("=== 1. Individual Summary & Within-Person Haplotype Divergence (|llr_H1 - llr_H2|) ===")
for s in SAMPLES:
    df = pd.read_parquet(VEP_DIR / f"{s}_chr22_vep_haplotypes.parquet")
    df = df.drop_duplicates(subset=JOIN_KEYS).copy()
    df[s] = 0.5 * (df["llr_H1"].astype(np.float64) + df["llr_H2"].astype(np.float64))
    hap_diff = np.abs(df["llr_H1"].astype(np.float64) - df["llr_H2"].astype(np.float64))
    print(
        f"{SAMPLE_LABELS[s]:29s} | Variants={len(df):6,} | Mean |H1-H2|={hap_diff.mean():.5f} "
        f"| Max |H1-H2|={hap_diff.max():.4f} | |H1-H2|>0.01: {(hap_diff > 0.01).mean()*100:5.2f}%"
    )
    indiv_dfs[s] = df[JOIN_KEYS + [s]]

# 2. Inner-join across all 7 individuals (core variants shared by all 7)
merged = indiv_dfs[SAMPLES[0]]
for s in SAMPLES[1:]:
    merged = merged.merge(indiv_dfs[s], on=JOIN_KEYS, how="inner")

merged = merged.sort_values("pos").reset_index(drop=True)
print(f"\nCore variants shared across ALL 7 individuals: {len(merged):,}")

mat = merged[SAMPLES].to_numpy(dtype=np.float64)
merged["llr_mean"] = mat.mean(axis=1)
merged["llr_std"] = mat.std(axis=1)
merged["llr_range"] = mat.max(axis=1) - mat.min(axis=1)

# 3. Pairwise Delta LLR across all 21 pairs (evaluated on ALL variants shared by each pair)
n_s = len(SAMPLES)
mean_abs_delta = np.zeros((n_s, n_s))
pair_records = []

for i, j in combinations(range(n_s), 2):
    a, b = SAMPLES[i], SAMPLES[j]
    p_df = indiv_dfs[a].merge(indiv_dfs[b], on=JOIN_KEYS, how="inner")
    delta = p_df[a].to_numpy() - p_df[b].to_numpy()
    abs_d = np.abs(delta)
    mad = float(abs_d.mean())
    max_d = float(abs_d.max())
    f01 = float((abs_d > 0.01).mean() * 100)
    f10 = float((abs_d > 0.10).mean() * 100)
    mean_abs_delta[i, j] = mean_abs_delta[j, i] = mad
    pair_records.append((SAMPLE_LABELS[a], SAMPLE_LABELS[b], a, b, len(p_df), mad, max_d, f01, f10))

summary_df = pd.DataFrame(
    pair_records,
    columns=["Indiv_A_Label", "Indiv_B_Label", "Indiv_A", "Indiv_B", "Shared_Variants", "Mean_Abs_Delta_LLR", "Max_Abs_Delta_LLR", "Pct_gt_0.01", "Pct_gt_0.10"],
).sort_values("Mean_Abs_Delta_LLR", ascending=False)

print("\n=== 2. Pairwise ΔLLR Summary Across All 21 Pairs ===")
print(summary_df[["Indiv_A_Label", "Indiv_B_Label", "Shared_Variants", "Mean_Abs_Delta_LLR", "Max_Abs_Delta_LLR", "Pct_gt_0.01", "Pct_gt_0.10"]].to_string(index=False))
summary_df.to_csv(OUT_DIR / "pairwise_delta_llr_summary.csv", index=False)

# Save top 100 most context-divergent variants across the 7 individuals with readable column names
top_hotspots = merged.sort_values("llr_std", ascending=False).head(100).rename(columns=SAMPLE_LABELS)
top_hotspots.to_csv(OUT_DIR / "top100_context_divergent_variants.csv", index=False)

# 4. Multi-panel static figure (Matplotlib)
focal_a, focal_b = summary_df.iloc[0]["Indiv_A"], summary_df.iloc[0]["Indiv_B"]
label_a, label_b = SAMPLE_LABELS[focal_a], SAMPLE_LABELS[focal_b]

focal_pair = indiv_dfs[focal_a].merge(indiv_dfs[focal_b], on=JOIN_KEYS, how="inner").sort_values("pos").reset_index(drop=True)
focal_pair["delta"] = focal_pair[focal_a] - focal_pair[focal_b]
focal_pair["abs_delta"] = np.abs(focal_pair["delta"])
focal_pair["win_mb"] = (focal_pair["pos"] // 250_000) * 0.25

win = focal_pair.groupby("win_mb").agg(
    mean_abs_delta=("abs_delta", "mean"),
    max_abs_delta=("abs_delta", "max"),
    n_vars=("pos", "count"),
).reset_index()

fig, axes = plt.subplots(2, 2, figsize=(17, 11), dpi=200)

# Panel A: Sliding 250 kb window across chr22
ax = axes[0, 0]
ax.plot(win["win_mb"], win["mean_abs_delta"], color="#1f77b4", lw=1.4, label=f"Mean |ΔLLR| ({label_a} − {label_b})")
ax.set_title(f"A. Mean Context Divergence Across chr22 (250 kb Windows, N={len(focal_pair):,} Shared)")
ax.set_xlabel("Chromosome 22 Position (Mb)")
ax.set_ylabel("Mean |ΔLLR| (nats)")
ax.legend(frameon=False)

# Panel B: Signed Delta LLR Manhattan track across chr22
ax = axes[0, 1]
ax.scatter(focal_pair["pos"] / 1e6, focal_pair["delta"], s=3, alpha=0.45, color="#2ca02c", rasterized=True)
ax.axhline(0, color="black", lw=0.8, ls="--")
ax.set_title(f"B. Signed ΔLLR ({label_a} − {label_b}) Along chr22")
ax.set_xlabel("Chromosome 22 Position (Mb)")
ax.set_ylabel("ΔLLR = LLR_A − LLR_B (nats)")

# Panel C: 7x7 Pairwise Mean |Delta LLR| Heatmap
ax = axes[1, 0]
tick_labels = [SAMPLE_LABELS[s] for s in SAMPLES]
im = ax.imshow(mean_abs_delta, cmap="magma_r")
ax.set_xticks(range(n_s))
ax.set_yticks(range(n_s))
ax.set_xticklabels(tick_labels, rotation=35, ha="right", fontsize=8.5)
ax.set_yticklabels(tick_labels, fontsize=8.5)
thresh = mean_abs_delta.max() * 0.55
for i in range(n_s):
    for j in range(n_s):
        ax.text(
            j, i, f"{mean_abs_delta[i, j]:.4f}",
            ha="center", va="center", fontsize=8,
            color="white" if mean_abs_delta[i, j] > thresh else "black",
        )
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Mean |ΔLLR| (nats)")
ax.set_title("C. Pairwise Mean |ΔLLR| Across the 7 Individuals")

# Panel D: Log-scale distribution of Delta LLR
ax = axes[1, 1]
ax.hist(focal_pair["delta"], bins=150, log=True, color="#6a3d9a", alpha=0.85)
ax.set_title(f"D. Distribution of ΔLLR ({label_a} − {label_b}, Log Scale)")
ax.set_xlabel("ΔLLR (nats)")
ax.set_ylabel("Shared Variant Count (log scale)")

plt.tight_layout()
fig_path = OUT_DIR / "chr22_7indiv_delta_llr_summary.png"
plt.savefig(fig_path)
print(f"\nSaved static figure: {fig_path}")

# 5. Export IGV / UCSC bedGraph track for the focal pair
bedgraph = pd.DataFrame({
    "chrom": "chr22",
    "start": focal_pair["pos"] - 1,
    "end": focal_pair["pos"],
    "delta": focal_pair["delta"],
})
bg_path = OUT_DIR / f"chr22_{focal_a}_minus_{focal_b}_delta_llr.bedGraph"
with open(bg_path, "w") as f:
    f.write(f'track type=bedGraph name="DeltaLLR_{focal_a}_vs_{focal_b}" description="GPN Delta LLR ({label_a} - {label_b})"\n')
    bedgraph.to_csv(f, sep="\t", header=False, index=False)
print(f"Saved IGV bedGraph track: {bg_path}")

# 6. Pure-Python Interactive HTML (uses Plotly.js CDN in your laptop's browser — zero cluster install!)
pair_payload = {}
for a, b in combinations(SAMPLES, 2):
    la, lb = SAMPLE_LABELS[a], SAMPLE_LABELS[b]
    d_ab = (merged[a] - merged[b]).to_numpy()
    mask = np.abs(d_ab) > 0.005
    sub_m = merged[mask]
    pair_key = f"{la}  −  {lb}"
    pair_payload[pair_key] = {
        "x": np.round(sub_m["pos"].to_numpy() / 1e6, 6).tolist(),
        "y": np.round(d_ab[mask], 5).tolist(),
        "text": [
            f"chr22:{p:,} {r}>{al}<br>{la} = {va:+.4f}<br>{lb} = {vb:+.4f}<br>ΔLLR = {va - vb:+.4f}"
            for p, r, al, va, vb in zip(sub_m["pos"], sub_m["ref"], sub_m["alt"], sub_m[a], sub_m[b])
        ],
    }

html_path = OUT_DIR / "chr22_7indiv_delta_llr_interactive.html"
html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>chr22 Interactive ΔLLR Browser (7 Individuals)</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 20px; background: #fafafa; }}
    .toolbar {{ display: flex; align-items: center; gap: 12px; margin-bottom: 12px; }}
    select {{ font-size: 14px; padding: 6px 10px; border-radius: 6px; border: 1px solid #ccc; }}
    #plot {{ width: 100%; height: 78vh; background: white; border: 1px solid #e0e0e0; border-radius: 8px; }}
  </style>
</head>
<body>
  <div class="toolbar">
    <label for="pairSelect"><strong>Compare Individuals (|ΔLLR| &gt; 0.005 nats):</strong></label>
    <select id="pairSelect"></select>
  </div>
  <div id="plot"></div>
  <script>
    const DATA = {json.dumps(pair_payload)};
    const keys = Object.keys(DATA);
    const sel = document.getElementById("pairSelect");
    keys.forEach((k, idx) => {{
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = k;
      sel.appendChild(opt);
    }});

    function renderPair(key) {{
      const d = DATA[key];
      const trace = {{
        x: d.x,
        y: d.y,
        text: d.text,
        hoverinfo: "text",
        mode: "markers",
        type: "scattergl",
        marker: {{
          size: 5,
          opacity: 0.7,
          color: d.y.map(v => Math.abs(v)),
          colorscale: "Turbo",
          colorbar: {{ title: "|ΔLLR| (nats)" }}
        }}
      }};
      const layout = {{
        title: "Chromosome 22 Context Divergence: " + key,
        xaxis: {{ title: "Chromosome 22 Position (Mb)" }},
        yaxis: {{ title: "ΔLLR = LLR_A − LLR_B (nats)", zeroline: true }},
        template: "plotly_white",
        margin: {{ t: 55, r: 30, b: 55, l: 65 }}
      }};
      Plotly.newPlot("plot", [trace], layout, {{ responsive: true }});
    }}

    sel.addEventListener("change", e => renderPair(e.target.value));
    renderPair(keys[0]);
  </script>
</body>
</html>
"""
html_path.write_text(html_template, encoding="utf-8")
print(f"Saved standalone interactive browser plot: {html_path}")
