import gzip
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import pyfaidx

# --- 1. PATHS & CONFIGURATION ---
BASE_DIR = Path("/faststorage/project/imanol-pib/people/imanolhpc")
REF_FASTA = BASE_DIR / "data/human_ref/Homo_sapiens.GRCh38.dna_sm.primary_assembly.fa"
VEP_INPUT_DIR = BASE_DIR / "data/1000G/human_chr/vep_inputs"
WORK_FASTA_DIR = BASE_DIR / "data/1000G/human_chr/individual_fastas"
RESULTS_DIR = BASE_DIR / "gpn/results/vep_chr22"

MODEL_PATH = BASE_DIR / "gpn/outputs/gpn_human_sm_4gpu/checkpoint-95000"
TOKENIZER_PATH = BASE_DIR / "data/tokenizer-gpn-brassicales"

WORK_FASTA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SAMPLES = ["HGDP01029", "HGDP01081"]
CHROM = "22"
WINDOW_SIZE = 512
BATCH_SIZE = 512


def load_reference_chrom(fasta_path: Path, chrom_name: str) -> np.ndarray:
    """Load a single chromosome from a .fa or .fa.gz file into a 0-based byte array preserving case."""
    if not fasta_path.exists():
        raise FileNotFoundError(f"Reference FASTA not found: {fasta_path}")

    open_fn = gzip.open if fasta_path.suffix == ".gz" else open
    seq_chunks = []
    in_target = False

    with open_fn(fasta_path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                header_id = line[1:].split()[0]
                if header_id == chrom_name:
                    in_target = True
                    continue
                elif in_target:
                    break
            elif in_target:
                seq_chunks.append(line.strip())

    full_seq = "".join(seq_chunks)
    if not full_seq:
        raise ValueError(
            f"Chromosome '{chrom_name}' not found in {fasta_path}. "
            "Check whether FASTA headers use '22' or 'chr22'."
        )
    return np.frombuffer(full_seq.encode("ascii"), dtype="S1")


def build_haplotype_fasta(
    ref_seq_arr: np.ndarray,
    df_variants: pd.DataFrame,
    hap_col: str,
    chrom_name: str,
    out_fasta: Path,
) -> None:
    """Apply phased SNPs for one haplotype onto GRCh38 while preserving soft-masking case."""
    hap_seq = ref_seq_arr.copy()
    carrier_df = df_variants[df_variants[hap_col] == 1]

    # 1-based VCF POS -> 0-based NumPy index
    idx = carrier_df["pos"].to_numpy() - 1
    alt_upper = np.frombuffer("".join(carrier_df["alt"]).upper().encode("ascii"), dtype="S1")
    alt_lower = np.frombuffer("".join(carrier_df["alt"]).lower().encode("ascii"), dtype="S1")

    # Preserve lowercase soft-masking where the reference base is lowercase (ASCII >= 97)
    ref_bases = hap_seq[idx]
    is_soft_masked = ref_bases.view(np.uint8) >= 97
    hap_seq[idx] = np.where(is_soft_masked, alt_lower, alt_upper)

    # Write uncompressed FASTA (required by pyfaidx / gpn ss vep) and index it
    seq_str = hap_seq.tobytes().decode("ascii")
    with open(out_fasta, "w") as out_f:
        out_f.write(f">{chrom_name}\n")
        for start in range(0, len(seq_str), 80):
            out_f.write(seq_str[start : start + 80] + "\n")

    # Build .fai index immediately
    pyfaidx.Faidx(str(out_fasta))


def prepare_haplotype_variants(df_vars: pd.DataFrame, hap_col: str, out_path: Path) -> pd.Series:
    """
    Align the 'ref' column with the base actually present in the haplotype FASTA
    so GPN's require_reference_matches() check passes.
    Returns a boolean Series marking rows where ref/alt were swapped (requiring LLR sign-flip).
    """
    df_hap = df_vars[["chrom", "pos", "ref", "alt"]].copy()
    is_carrier = df_vars[hap_col] == 1

    orig_ref = df_hap.loc[is_carrier, "ref"].copy()
    df_hap.loc[is_carrier, "ref"] = df_hap.loc[is_carrier, "alt"]
    df_hap.loc[is_carrier, "alt"] = orig_ref

    df_hap.to_parquet(out_path, index=False)
    return is_carrier


def run_gpn_vep(variants_parquet: Path, fasta_path: Path, out_parquet: Path) -> pd.DataFrame:
    """Execute gpn.cli ss vep on GPU and return predictions DataFrame."""
    cmd = [
        "python", "-m", "gpn.cli", "ss", "vep",
        "--input-path", str(variants_parquet),
        "--genome-path", str(fasta_path),
        "--window-size", str(WINDOW_SIZE),
        "--model-path", str(MODEL_PATH),
        "--output-path", str(out_parquet),
        "--tokenizer-path", str(TOKENIZER_PATH),
        "--per-device-eval-batch-size", str(BATCH_SIZE),
        "--dataloader-num-workers", "4",
        "--bf16",
    ]
    subprocess.run(cmd, check=True)
    return pd.read_parquet(out_parquet)


def main() -> None:
    print(f"Loading GRCh38 soft-masked chromosome {CHROM} from {REF_FASTA.name}...")
    ref_arr = load_reference_chrom(REF_FASTA, CHROM)
    print(f"Loaded chromosome '{CHROM}': {len(ref_arr):,} bp")

    for sample in TARGET_SAMPLES:
        var_file = VEP_INPUT_DIR / f"{sample}_{CHROM}_variants.parquet"
        if not var_file.exists():
            print(f"Skipping {sample}: {var_file.name} not found.")
            continue

        print(f"\n=== Processing individual: {sample} ===")
        df_vars = pd.read_parquet(var_file)
        df_vars = df_vars.drop_duplicates(subset=["pos"], keep=False).reset_index(drop=True)

        # 1. Build personalized H1 and H2 FASTAs
        h1_fasta = WORK_FASTA_DIR / f"{sample}_chr{CHROM}_H1.fa"
        h2_fasta = WORK_FASTA_DIR / f"{sample}_chr{CHROM}_H2.fa"
        build_haplotype_fasta(ref_arr, df_vars, "hap1", CHROM, h1_fasta)
        build_haplotype_fasta(ref_arr, df_vars, "hap2", CHROM, h2_fasta)

        # 2. Align variant inputs so 'ref' matches the base in each haplotype FASTA
        h1_vars_file = WORK_FASTA_DIR / f"{sample}_chr{CHROM}_H1_inputs.parquet"
        h2_vars_file = WORK_FASTA_DIR / f"{sample}_chr{CHROM}_H2_inputs.parquet"
        swapped_h1 = prepare_haplotype_variants(df_vars, "hap1", h1_vars_file)
        swapped_h2 = prepare_haplotype_variants(df_vars, "hap2", h2_vars_file)

        # 3. Run VEP on H1 and H2
        vep_h1_file = RESULTS_DIR / f"{sample}_vep_H1.parquet"
        vep_h2_file = RESULTS_DIR / f"{sample}_vep_H2.parquet"

        df_h1 = run_gpn_vep(h1_vars_file, h1_fasta, vep_h1_file)
        df_h2 = run_gpn_vep(h2_vars_file, h2_fasta, vep_h2_file)

        # 4. Restore standard orientation: log P(ALT | H_i) - log P(REF | H_i)
        df_out = df_vars.copy()
        df_out["llr_H1"] = np.where(swapped_h1, -df_h1["score"], df_h1["score"])
        df_out["llr_H2"] = np.where(swapped_h2, -df_h2["score"], df_h2["score"])

        summary_file = RESULTS_DIR / f"{sample}_chr{CHROM}_vep_haplotypes.parquet"
        df_out.to_parquet(summary_file, index=False)
        print(f"Saved haplotype LLR scores for {sample} -> {summary_file.name}")


if __name__ == "__main__":
    main()
