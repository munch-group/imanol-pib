import gzip
from pathlib import Path
import allel
import numpy as np
import pandas as pd

# --- 1. PATHS & COHORT CONFIGURATION ---
VCF_DIR = Path("/faststorage/project/imanol-pib/people/imanolhpc/data/1000G/human_chr/VCF")
OUT_DIR = Path("/faststorage/project/imanol-pib/people/imanolhpc/data/1000G/human_chr/vep_inputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

vcf_path = VCF_DIR / "CCDG_14151_B01_GRM_WGS_2020-08-05_chr22.filtered.shapeit2-duohmm-phased.vcf.gz"
mask_path = VCF_DIR / "20160622.chr22.mask.fasta.gz"

# Representative 1000 Genomes samples across continental superpopulations
TARGET_SAMPLES = [
    "NA19238",  # AFR (YRI - Yoruba in Ibadan, Nigeria)
    "NA12878",  # EUR (CEU - Utah Residents with Northern/Western European Ancestry)
    "HG00512",  # EAS (CHS - Southern Han Chinese)
    "HG00731",  # AMR (PUR - Puerto Ricans from Puerto Rico)
    "HG03491",  # AFR/SAS (MSL - Mende in Sierra Leone; replace with BEB/GIH if needed)
]

CHROM_VCF = "chr22"
CHROM_ENSEMBL = "22"  # Strip 'chr' prefix to match Ensembl GRCh38.dna_sm assembly


def load_strict_mask(fasta_gz_path: Path) -> np.ndarray:
    """Load the 1000 Genomes strict accessibility mask into a 0-based byte array."""
    with gzip.open(fasta_gz_path, "rt") as f:
        _ = f.readline()  # Skip FASTA header (>chr22)
        seq = "".join(line.strip() for line in f)
    return np.frombuffer(seq.encode("ascii"), dtype="S1")


def extract_cohort_variants() -> None:
    """Extract biallelic, high-accessibility SNPs per sample for downstream GPN VEP."""
    print(f"Loading strict accessibility mask from {mask_path.name}...")
    mask_arr = load_strict_mask(mask_path)

    # Validate requested sample IDs against VCF header
    available_samples = set(allel.read_vcf_headers(str(vcf_path)).samples)
    valid_samples = [s for s in TARGET_SAMPLES if s in available_samples]
    missing = set(TARGET_SAMPLES) - set(valid_samples)
    if missing:
        print(f"WARNING: Samples not found in VCF header: {sorted(missing)}")

    print(f"Reading {CHROM_VCF} genotypes for {len(valid_samples)} samples via scikit-allel...")
    callset = allel.read_vcf(
        str(vcf_path),
        region=CHROM_VCF,
        samples=valid_samples,
        fields=[
            "variants/POS",
            "variants/REF",
            "variants/ALT",
            "variants/is_snp",
            "variants/numalt",
            "calldata/GT",
        ],
    )

    pos = callset["variants/POS"]
    ref = callset["variants/REF"]
    alt = callset["variants/ALT"][:, 0]  # Primary ALT allele
    is_snp = callset["variants/is_snp"]
    numalt = callset["variants/numalt"]
    gt = allel.GenotypeArray(callset["calldata/GT"])  # Shape: (n_variants, n_samples, 2)

    # Exclude split multiallelic records sharing the exact same genomic position
    _, idx_unique, counts = np.unique(pos, return_index=True, return_counts=True)
    is_unique_pos = np.zeros(len(pos), dtype=bool)
    is_unique_pos[idx_unique[counts == 1]] = True

    # Global filter: biallelic SNP + 'P' status in 1000G strict mask (1-based POS -> 0-based index)
    is_pass_mask = mask_arr[pos - 1] == b"P"
    global_filter = is_snp & (numalt == 1) & is_pass_mask

    print(f"Total variant records in {CHROM_VCF}: {len(pos):,}")
    print(f"Biallelic SNPs passing strict mask ('P'): {np.sum(global_filter):,}")

    # Export per-sample variant tables synchronized with phased haplotypes
    for idx, sample in enumerate(valid_samples):
        hap1 = gt[:, idx, 0]
        hap2 = gt[:, idx, 1]

        # Retain sites carrying at least one ALT allele (0|1, 1|0, or 1|1)
        carries_alt = (hap1 > 0) | (hap2 > 0)
        sample_mask = global_filter & carries_alt

        df_sample = pd.DataFrame({
            "chrom": CHROM_ENSEMBL,
            "pos": pos[sample_mask],
            "ref": ref[sample_mask],
            "alt": alt[sample_mask],
            "hap1": hap1[sample_mask],
            "hap2": hap2[sample_mask],
        })

        out_file = OUT_DIR / f"{sample}_{CHROM_ENSEMBL}_variants.parquet"
        df_sample.to_parquet(out_file, index=False)
        print(f" -> {sample}: saved {len(df_sample):,} SNPs to {out_file.name}")


if __name__ == "__main__":
    extract_cohort_variants()
