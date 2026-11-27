# T1D cross-trait priors GWAS

Analysis code for *Priors learned from other autoimmune diseases uncover new type 1 diabetes loci*.

PleioBoostGWAS learns from 15 other autoimmune GWAS which variants are likely to be associated, without using any type 1
diabetes (T1D) data, adds functional evidence (FINDOR-style S-LDSC prior and AlphaGenome), and combines the prior with
T1D association statistics through a stabilized flexible conditional false discovery rate (cFDR). New loci are then
checked for independence and type 2 diabetes (T2D) misclassification and tested in independent cohorts after correcting
EHR-defined T1D for T2D contamination.

This repository contains the analysis code only. Data preparation (downloading and harmonizing summary statistics,
munging for LDSC) and figure and table generation are not included.

## Layout

| Path | Content |
|---|---|
| `run_pipeline.sh` | Full analysis in the order used for the manuscript |
| `scripts/00_config.R` | Shared R configuration (paths, cohort table, QC thresholds) |
| `scripts/ldsc/` | Genetic correlation and cross-trait intercepts (GenomicSEM LDSC) |
| `scripts/alphagenome/` | AlphaGenome pilot and genome-wide variant scoring |
| `scripts/model/01–03, 08, 13, 18, 19, 30` | Features and priors: PleioBoostGWAS (XGBoost), DeepGWAS- and InsightGWAS-style comparators, PleioMambaGWAS (Mamba-2), FINDOR, MTAG, negative controls |
| `scripts/model/09, 11, 14, 16, 17, 25` | Stabilized cFDR, full-variant interpolation, clumping and locus definition |
| `scripts/model/20–23, 26, run_downstream.sh` | New-locus annotation, conditional analysis, T2D contamination and correction, multi-ancestry replication, prospective test |
| `scripts/model/29` | Joint analysis and evidence-graded locus catalogue |
| `scripts/model/05, 06` | Trait-group ablations |

All paths are relative to the repository root. Run every script from the root.

## Expected inputs (not included)

- `work/std/*.tsv.gz`: harmonized summary statistics (GRCh38) for the discovery GWAS (`EUR_GWAS`) and independent
  cohorts (`EUR_MVP`, `AFR_MVP`, `HIS_MVP`, `AFR_T1DGC`, `HIS_T1DGC`, `ASN_BBJ`).
- `work/ldsc/`: munged auxiliary GWAS (`<TRAIT>.sumstats.gz`), per-trait inputs and the HapMap3 hg19-hg38 map.
- `results/compare/EUR_GWAS.lead_loci.tsv` and `work/model/gwascat_T1D_associations.tsv`: discovery leads and GWAS Catalog
  T1D associations used to define known loci.
- `resources/`: PLINK 1.9 (`resources/plink/plink`), 1000 Genomes European reference panels
  (`resources/1000G_hg38/`, `resources/1kg.v3/`), LD scores and baselineLD v2.3 (`resources/1000G_ldscore/`),
  NCBI build 37 gene locations (`resources/NCBI37.3.gene.loc`), the UCSC hg19-to-hg38 chain file and T2DGGI European
  summary statistics (`resources/T2DGGI_EUR/`).

Data sources and accession numbers are listed in the manuscript's Data availability section.

## Software

Python 3.13 (XGBoost 3.4.1, PyTorch 2.14.1, scikit-learn 1.7.1, pandas 2.3.1, NumPy 2.3.2, SciPy 1.16.1,
alphagenome 2.0.0), R 4.4.2 (fcfdr 1.0.0, GenomicSEM 0.0.5, data.table 1.18.4), PLINK 1.90b7.

AlphaGenome scoring reads the API key from the environment variable `ALPHAGENOME_API_KEY`; no key is stored in this
repository. Random seeds are fixed at 2026.
