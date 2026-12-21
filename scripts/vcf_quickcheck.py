import gzip
import allel
import numpy as np

vcf_path = "/faststorage/project/imanol-pib/people/imanolhpc/data/1000G/human_chr/VCF/CCDG_14151_B01_GRM_WGS_2020-08-05_chr22.filtered.shapeit2-duohmm-phased.vcf.gz"
mask_path = "/faststorage/project/imanol-pib/people/imanolhpc/data/1000G/human_chr/VCF/20160622.chr22.mask.fasta.gz"

# 1. Read VCF Heading
headers = allel.read_vcf_headers(vcf_path)
print("Total de muestras en el VCF:", len(headers.samples))
print("Primeras 10 muestras:", headers.samples[:10])
print("Contigs en cabecera:", [line for line in headers.headers if line.startswith("##contig")])

# 2. Read Mask
with gzip.open(mask_path, "rt") as f:
    header_line = f.readline().strip()
    mask_seq = "".join(line.strip() for line in f)

mask_arr = np.frombuffer(mask_seq.encode("ascii"), dtype="S1")
print(f"Cabecera máscara: {header_line} | Longitud: {len(mask_arr):,} bp")
print(f"Bases 'P' (accesibles): {np.sum(mask_arr == b'P'):,} ({np.mean(mask_arr == b'P'):.1%})")
