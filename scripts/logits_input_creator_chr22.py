import gzip
from collections import defaultdict
from pathlib import Path
import pandas as pd
from Bio import SeqIO

# --- CONFIGURE PATHS ---
HG38_FASTA = "/faststorage/project/imanol-pib/people/imanolhpc/data/human_ref/Homo_sapiens.GRCh38.dna_sm.primary_assembly.fa"
GTF_PATH = "/faststorage/project/imanol-pib/people/imanolhpc/data/chr22_embeddings/gencode.v50.annotation.gtf.gz"
OUT_DIR = Path("/faststorage/project/imanol-pib/people/imanolhpc/data/chr22_logits")
OUT_DIR.mkdir(parents=True, exist_ok=True)
# -----------------------

RC_TABLE = str.maketrans("ACGTacgt", "TGCAtgca")
def revcomp(s: str) -> str:
    return s.translate(RC_TABLE)[::-1]

# 1. Load chr22 from hg38 FASTA
open_fn = gzip.open if HG38_FASTA.endswith(".gz") else open
chr22_seq, chrom_id = None, None
with open_fn(HG38_FASTA, "rt") as handle:
    for rec in SeqIO.parse(handle, "fasta"):
        if rec.id in ("chr22", "22"):
            chr22_seq = str(rec.seq)
            chrom_id = rec.id
            break
assert chr22_seq is not None, "chr22 not found in hg38 FASTA!"
seq_len = len(chr22_seq)
print(f"Loaded {chrom_id} ({seq_len:,} bp)")

# 2. Group exons & start codons by canonical protein-coding transcript
transcripts = defaultdict(lambda: {"strand": None, "gene": None, "exons": [], "start_codons": []})

with gzip.open(GTF_PATH, "rt") as f:
    for line in f:
        if line.startswith("#"):
            continue
        parts = line.rstrip("\n").split("\t")
        if parts[0] not in ("chr22", "22"):
            continue
        feat, start0, end0, strand, attrs = parts[2], int(parts[3]) - 1, int(parts[4]), parts[6], parts[8]
        if 'gene_type "protein_coding"' not in attrs or "Ensembl_canonical" not in attrs:
            continue

        tx_id, gene_name = None, "unknown"
        for field in attrs.split(";"):
            field = field.strip()
            if field.startswith("transcript_id "):
                tx_id = field.split('"')[1]
            elif field.startswith("gene_name "):
                gene_name = field.split('"')[1]
        if tx_id is None:
            continue

        transcripts[tx_id]["strand"] = strand
        transcripts[tx_id]["gene"] = gene_name
        if feat == "exon":
            transcripts[tx_id]["exons"].append((start0, end0))
        elif feat == "start_codon":
            transcripts[tx_id]["start_codons"].append((start0, end0))

# 3. Extract verified 5'->3' landmarks
start_sites, donor_sites, acceptor_sites = [], [], []

for tx_id, info in transcripts.items():
    strand, gene = info["strand"], info["gene"]

    # A. Verified ATG start codons (0 = 'A' of ATG)
    if info["start_codons"]:
        if strand == "+":
            a_pos = min(s for s, _ in info["start_codons"])
            codon = chr22_seq[a_pos : a_pos + 3].upper()
        else:
            a_pos = max(e for _, e in info["start_codons"]) - 1
            codon = revcomp(chr22_seq[a_pos - 2 : a_pos + 1]).upper()
        if codon == "ATG":
            start_sites.append((a_pos, strand, gene))

    # B. Internal exon junctions sorted 5' -> 3'
    if strand == "+":
        exons = sorted(info["exons"], key=lambda x: x[0])
        for s0, e0 in exons[:-1]:  # 5' splice donor at intron start (e0)
            if chr22_seq[e0 : e0 + 2].upper() == "GT":
                donor_sites.append((e0, strand, gene))
        for s0, e0 in exons[1:]:   # 3' splice acceptor: intron ends at s0-1, exon starts at s0
            if chr22_seq[s0 - 2 : s0].upper() == "AG":
                acceptor_sites.append((s0, strand, gene))
    else:
        exons = sorted(info["exons"], key=lambda x: x[1], reverse=True)
        for s0, e0 in exons[:-1]:  # 5' splice donor at intron start (s0 - 1)
            if revcomp(chr22_seq[s0 - 2 : s0]).upper() == "GT":
                donor_sites.append((s0 - 1, strand, gene))
        for s0, e0 in exons[1:]:   # 3' splice acceptor: exon starts at e0 - 1
            if revcomp(chr22_seq[e0 : e0 + 2]).upper() == "AG":
                acceptor_sites.append((e0 - 1, strand, gene))

# 4. Build unmasked 0-based position table
rows, seen = [], set()

def add_window(sites, region_label, upstream, downstream):
    for center, strand, gene in sites:
        for rel in range(-upstream, downstream + 1):
            pos = center + rel if strand == "+" else center - rel
            if pos < 512 or pos >= seq_len - 512:
                continue
            base = chr22_seq[pos]
            if base.upper() not in ("A", "C", "G", "T") or base.islower():
                continue
            key = (region_label, pos)
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "chrom": chrom_id,
                "pos": pos,
                "region": region_label,
                "rel_pos": rel,
                "strand": strand,
                "gene_name": gene,
                "ref_base": base.upper() if strand == "+" else revcomp(base.upper()),
            })

add_window(start_sites, "Start Codon (ATG)", upstream=10, downstream=12)
add_window(donor_sites, "Splice Donor (GT)", upstream=6, downstream=8)
add_window(acceptor_sites, "Splice Acceptor (AG)", upstream=12, downstream=6)

df = pd.DataFrame(rows)
print("\nVerified chr22 positions by functional landmark:")
print(df["region"].value_counts())
print(f"Total positions to score: {len(df):,}")

df.to_parquet(OUT_DIR / "chr22_functional_positions_meta.parquet", index=False)
df[["chrom", "pos"]].to_parquet(OUT_DIR / "chr22_functional_positions.parquet", index=False)
