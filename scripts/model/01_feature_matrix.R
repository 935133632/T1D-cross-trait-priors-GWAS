## Per-SNP feature matrix (HapMap3, MHC excluded)
## Features: auxiliary-trait Z aligned to the T1D A1 allele, max |Z| within +-250 kb, MAF, LD score
## Labels/tests: McGrail T1D Z and P; validation: MVP EUR Z and P (never used as features)
## Not used as features: HYPO (includes MVP), RA_Ha2020 (subset of Ishigaki), T1D_Chiou (overlaps McGrail)
source("scripts/00_config.R")
OUT <- file.path(ROOT, "work/model"); dir.create(OUT, showWarnings = FALSE)
L <- file.path(ROOT, "work/ldsc")

h  <- fread(file.path(L, "hm3_hg19_hg38.tsv"))
ld <- rbindlist(lapply(1:22, function(c)
  fread(sprintf("resources/1000G_ldscore/eur_w_ld_chr/%d.l2.ldscore.gz", c), select = c("SNP","L2"))))
t1 <- fread(file.path(L, "T1D_McGrail.txt"))
d <- merge(h[, .(SNP, CHR, BP, POS38)], t1[, .(SNP, A1, A2, T1D_Z = BETA/SE, T1D_P = P, MAF)], by = "SNP")
d <- merge(d, ld, by = "SNP", all.x = TRUE)
d <- d[!(CHR == 6 & BP > 25e6 & BP < 34e6)]
setkey(d, SNP)

aux <- c(HT_2026 = "HT_2026.txt", HT_Sakaue = "HT_Sakaue2021.txt", RA = "RA_Ishigaki_EUR.txt",
         SLE = "SLE_Bentham2015.txt", CEL = "CEL_Dubois2010.txt", VIT = "VIT_Jin2016.txt",
         IBD = "IBD_deLange.txt", PSO = "PSO_Dand2025.txt", MS = "MS_IMSGC.txt", ACNE = "ACNE_2023.txt",
         PSC = "PSC_Ji2016.txt", SSC = "SSC_LopezIsac2019.txt", PBC = "PBC_Cordell2021.txt",
         JIA = "JIA_LopezIsac2021.txt", GRAVES = "GRAVES_FG13.txt",
         LYMPH = "LYMPH_Chen2020.txt", NEUT = "NEUT_Chen2020.txt", EOS = "EOS_Chen2020.txt",
         BASO = "BASO_Chen2020.txt", MONO = "MONO_Chen2020.txt", WBC = "WBC_Chen2020.txt")
for (tr in names(aux)) {
  x <- fread(file.path(L, aux[[tr]]), select = c("SNP","A1","A2","BETA","SE"))[!duplicated(SNP)]
  x <- merge(d[, .(SNP, TA1 = A1, TA2 = A2)], x, by = "SNP")
  x[, s := fifelse(toupper(A1) == TA1 & toupper(A2) == TA2, 1, fifelse(toupper(A1) == TA2 & toupper(A2) == TA1, -1, NA_real_))]
  x <- x[!is.na(s) & SE > 0]
  d[x, (paste0("Z_", tr)) := i.s * i.BETA / i.SE]
  cat(tr, "matched:", nrow(x), "\n")
}

## Window features: max |Z| in 100 kb bins, then the maximum over +-2 bins (about +-250 kb)
d[, bin := BP %/% 1e5]
for (tr in names(aux)) {
  z <- paste0("Z_", tr); w <- paste0("W_", tr)
  b <- d[, .(m = suppressWarnings(max(abs(get(z)), na.rm = TRUE))), by = .(CHR, bin)]
  b[!is.finite(m), m := NA]
  bb <- rbindlist(lapply(-2:2, function(k) b[, .(CHR, bin = bin + k, m)]))[, .(m = suppressWarnings(max(m, na.rm = TRUE))), by = .(CHR, bin)]
  bb[!is.finite(m), m := NA]
  d[bb, (w) := i.m, on = .(CHR, bin)]
}

## MVP EUR (validation only), matched on hg38 position + alleles
m <- fread(file.path(STD, "EUR_MVP.tsv.gz"), select = c("CHR","POS","A1","A2","BETA","SE","P"), tmpdir = TMP)
m <- m[CHR %in% 1:22]; m[, CHR := as.integer(CHR)]
m <- merge(d[, .(SNP, CHR, POS = POS38, TA1 = A1, TA2 = A2)], m, by = c("CHR","POS"))
m[, s := fifelse(A1 == TA1 & A2 == TA2, 1, fifelse(A1 == TA2 & A2 == TA1, -1, NA_real_))]
m <- m[!is.na(s) & SE > 0][!duplicated(SNP)]
d[m, `:=`(MVP_Z = i.s * i.BETA / i.SE, MVP_P = i.P), on = "SNP"]
cat("MVP matched:", sum(!is.na(d$MVP_Z)), "\n")

d[, bin := NULL]
fwrite(d, file.path(OUT, "features_hm3.tsv.gz"), sep = "\t")
cat("SNPs:", nrow(d), "| cols:", ncol(d), "\n")
print(round(colMeans(!is.na(d[, .SD, .SDcols = patterns("^Z_|MVP_Z")])), 3))
