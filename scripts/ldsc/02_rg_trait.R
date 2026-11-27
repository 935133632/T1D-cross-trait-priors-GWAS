## Generic: LDSC rg between T1D (already munged) and one auxiliary trait
## Usage: Rscript 02_rg_trait.R <TRAIT> <prepared_file: SNP A1 A2 BETA SE P N> <population_prev>
## Requires work/ldsc/T1D.sumstats.gz and w_hm3_noMHC.snplist from the data-preparation step
args <- commandArgs(TRUE); source("scripts/00_config.R")
suppressMessages(library(GenomicSEM))
tr <- args[1]; f <- args[2]; prev <- as.numeric(args[3])
LDD <- "resources/1000G_ldscore/eur_w_ld_chr/"
OUT <- file.path(RES, "ldsc"); W <- file.path(ROOT, "work/ldsc"); setwd(W)
if (!file.exists(paste0(tr, ".sumstats.gz")))
  munge(files = f, hm3 = file.path(W, "w_hm3_noMHC.snplist"), trait.names = tr, info.filter = 0.9, maf.filter = 0.01)
res <- ldsc(traits = c("T1D.sumstats.gz", paste0(tr, ".sumstats.gz")), sample.prev = c(0.5, if (is.na(prev)) NA else 0.5),
            population.prev = c(0.004, prev), ld = LDD, wld = LDD, trait.names = c("T1D", tr),
            ldsc.log = file.path(OUT, paste0("T1D_", tr)), stand = TRUE)
saveRDS(res, file.path(OUT, paste0("T1D_", tr, "_ldsc.rds")))
vse <- function(V) { M <- matrix(0, 2, 2); M[lower.tri(M, diag = TRUE)] <- sqrt(diag(V)); M[upper.tri(M)] <- t(M)[upper.tri(M)]; M }
se <- vse(res$V); se_s <- vse(res$V_Stand); rg <- res$S_Stand[1, 2]; rg_se <- se_s[1, 2]
out <- data.table(trait1 = "T1D", trait2 = tr, rg = rg, rg_se = rg_se, P = 2*pnorm(-abs(rg/rg_se)),
                  h2_T1D = res$S[1,1], h2_T1D_se = se[1,1], h2_trait = res$S[2,2], h2_trait_se = se[2,2],
                  int_T1D = res$I[1,1], int_trait = res$I[2,2], cross_int = res$I[1,2])
print(out); fwrite(out, file.path(OUT, paste0("rg_T1D_", tr, ".tsv")), sep = "\t")
