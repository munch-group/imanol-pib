from pathlib import Path
import subprocess
import numpy as np
import pandas as pd

BASE = Path("/faststorage/project/imanol-pib/people/imanolhpc/data")
GWAS_DIR = BASE / "gwas"
VCF_PATH = BASE / "1000G/human_chr/VCF/CCDG_14151_B01_GRM_WGS_2020-08-05_chr22.filtered.shapeit2-duohmm-phased.vcf.gz"
CATALOG_PATH = GWAS_DIR / "gwas-catalog-download-associations-alt-full.tsv"
PHYLOP_NPY = BASE / "conservation/chr22_phyloP100way.npy"

print("1/3 Loading GWAS hits...", flush=True)
cat = pd.read_csv(CATALOG_PATH, sep="\t", usecols=["CHR_ID", "CHR_POS", "P-VALUE", "DISEASE/TRAIT"], low_memory=False)
cat = cat[cat["CHR_ID"].astype(str).isin(["22", "chr22"])].copy()
cat["pos"] = pd.to_numeric(cat["CHR_POS"], errors="coerce")
cat["pval"] = pd.to_numeric(cat["P-VALUE"], errors="coerce")
gwas_hits = cat[(cat["pval"] < 5e-8) & cat["pos"].notna()].copy()

hit_summary = (
    gwas_hits.groupby(gwas_hits["pos"].astype(int))
    .agg(min_pval=("pval", "min"), traits=("DISEASE/TRAIT", lambda s: "; ".join(sorted(set(s.dropna()))[:3])))
    .reset_index()
)
hit_positions = set(hit_summary["pos"])
print(f"    {len(hit_positions):,} GWAS hit positions on chr22", flush=True)

print("2/3 Extracting common SNPs via bcftools query...", flush=True)
samples = subprocess.check_output(["bcftools", "query", "-l", str(VCF_PATH)], text=True).splitlines()
sub_samples = ",".join(samples[:500])

cmd = [
    "bcftools", "query",
    "-s", sub_samples,
    "-i", 'TYPE="snp" && N_ALT=1 && INFO/AF>=0.05 && INFO/AF<=0.95',
    "-f", "%POS\t%REF\t%ALT\t%INFO/AF[\t%GT]\n",
    str(VCF_PATH),
]

proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=8 * 1024 * 1024)

rows = []
gt_matrix = []
for raw_line in proc.stdout:
    pos_b, ref_b, alt_b, af_b, gt_block = raw_line.rstrip(b"\n").split(b"\t", 4)
    ref = ref_b.decode("ascii")
    alt = alt_b.decode("ascii")
    if ref not in "ACGT" or alt not in "ACGT":
        continue
    pos = int(pos_b)
    af = float(af_b)
    buf = np.frombuffer(gt_block + b"\t", dtype=np.uint8).reshape(-1, 4)
    dosage = (buf[:, 0] - 48) + (buf[:, 2] - 48)
    rows.append(("22", pos, ref, alt, min(af, 1.0 - af), int(pos in hit_positions)))
    gt_matrix.append(dosage)

proc.wait()

df = pd.DataFrame(rows, columns=["chrom", "pos", "ref", "alt", "maf", "is_gwas_hit"])
df = df.merge(hit_summary, on="pos", how="left")
G = np.vstack(gt_matrix)

print("3/3 Attaching phyloP...", flush=True)
phylop_arr = np.load(PHYLOP_NPY)
pos_idx = df["pos"].to_numpy() - 1
valid_idx = (pos_idx >= 0) & (pos_idx < len(phylop_arr))
phylop_vals = np.full(len(df), np.nan, dtype=np.float32)
phylop_vals[valid_idx] = phylop_arr[pos_idx[valid_idx]]
df["phylop"] = phylop_vals

df.to_parquet(GWAS_DIR / "chr22_gwas_snps.parquet", index=False)
np.save(GWAS_DIR / "chr22_dosage_matrix.npy", G)
print(f"Done! {len(df):,} SNPs ({df['is_gwas_hit'].sum():,} GWAS hits) | Genotypes: {G.shape}", flush=True)
