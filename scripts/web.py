import json
import numpy as np
import pandas as pd

VEP_DIR = Path("/faststorage/project/imanol-pib/people/imanolhpc/gpn/results/vep_chr22")
OUT_DIR = VEP_DIR / "plots" / "individual_delta_llr"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_LABELS = {
    "HG00512":   "HG00512 (Han Chinese, EAS)",
    "HGDP01081": "HGDP01081 (Mbuti, AFR)",
}
SAMPLES = ["HG00512", "HGDP01081"]
JOIN_KEYS = ["chrom", "pos", "ref", "alt"]

# 1. Load only Han (HG00512) and Mbuti (HGDP01081)
indiv_dfs = {}
for s in SAMPLES:
    df = pd.read_parquet(VEP_DIR / f"{s}_chr22_vep_haplotypes.parquet")
    df = df.drop_duplicates(subset=JOIN_KEYS).copy()
    df[s] = 0.5 * (df["llr_H1"].astype(np.float64) + df["llr_H2"].astype(np.float64))
    indiv_dfs[s] = df[JOIN_KEYS + [s]]

# 2. Inner-join the two individuals (all shared variants between Han and Mbuti)
merged = indiv_dfs["HG00512"].merge(indiv_dfs["HGDP01081"], on=JOIN_KEYS, how="inner")
merged = merged.sort_values("pos").reset_index(drop=True)
print(f"Shared variants between Han and Mbuti: {len(merged):,}")

# 3. Pure-Python Interactive HTML (uses Plotly.js CDN in your browser)
a, b = "HG00512", "HGDP01081"
la, lb = SAMPLE_LABELS[a], SAMPLE_LABELS[b]
d_ab = (merged[a] - merged[b]).to_numpy()
mask = np.abs(d_ab) > 0.005
sub_m = merged[mask]
pair_key = f"{la}  −  {lb}"

pair_payload = {
    pair_key: {
        "x": np.round(sub_m["pos"].to_numpy() / 1e6, 6).tolist(),
        "y": np.round(d_ab[mask], 5).tolist(),
        "text": [
            f"chr22:{p:,} {r}>{al}<br>{la} = {va:+.4f}<br>{lb} = {vb:+.4f}<br>ΔLLR = {va - vb:+.4f}"
            for p, r, al, va, vb in zip(sub_m["pos"], sub_m["ref"], sub_m["alt"], sub_m[a], sub_m[b])
        ],
    }
}

html_path = OUT_DIR / "chr22_HG00512_vs_HGDP01081_delta_llr_interactive.html"
html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>chr22 Interactive ΔLLR Browser (Han vs Mbuti)</title>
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
