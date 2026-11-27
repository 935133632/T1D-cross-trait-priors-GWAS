## AlphaGenome pilot: McGrail EUR lead SNPs (MHC excluded) vs null SNPs matched on MAF + LD score (3 per lead)
source("scripts/00_config.R")
set.seed(2026)
OUT <- file.path(ROOT, "work/alphagenome"); dir.create(OUT, showWarnings = FALSE)

lead <- fread(file.path(RES, "compare/EUR_GWAS.lead_loci.tsv"))[MHC == FALSE]
lead[, MAF := pmin(EAF, 1 - EAF)]

ld <- rbindlist(lapply(1:22, function(c)
  fread(sprintf("resources/1000G_ldscore/eur_w_ld_chr/%d.l2.ldscore.gz", c), select = c("SNP","L2"))))
h  <- fread(file.path(ROOT, "work/ldsc/hm3_hg19_hg38.tsv"))
t1 <- fread(file.path(ROOT, "work/ldsc/T1D_McGrail.txt"), select = c("SNP","P","MAF"))
hm <- merge(merge(h, ld, by = "SNP"), t1, by = "SNP")
hm <- hm[!is.na(POS38) & !(CHR == 6 & BP > 25e6 & BP < 34e6)]

## L2 for lead SNPs: nearest HM3 SNP within 50 kb on hg38
lead[, L2 := sapply(seq_len(.N), function(i) {
  x <- hm[CHR == lead$CHR[i] & abs(POS38 - lead$POS[i]) < 5e4]
  if (nrow(x)) x$L2[which.min(abs(x$POS38 - lead$POS[i]))] else NA_real_ })]
lead <- lead[!is.na(L2)]

## Null candidates: T1D P > 0.5 and > 1 Mb from any lead
far <- hm[P > 0.5]
for (i in seq_len(nrow(lead))) far <- far[!(CHR == lead$CHR[i] & abs(POS38 - lead$POS[i]) < 1e6)]
brk_l2 <- quantile(hm$L2, seq(0, 1, 0.1)); brk_l2[c(1, 11)] <- c(-Inf, Inf)
bin <- function(maf, l2) paste(findInterval(maf, seq(0, 0.5, 0.05)), findInterval(l2, brk_l2))
far[, b := bin(MAF, L2)]; lead[, b := bin(MAF, L2)]

nul <- rbindlist(lapply(seq_len(nrow(lead)), function(i) {
  pool <- far[b == lead$b[i]]; if (nrow(pool) < 3) return(NULL)
  s <- pool[sample(.N, 3)]; far <<- far[!SNP %in% s$SNP]
  s[, .(CHR, POS = POS38, A1, A2, MAF, L2, group = "null", locus = lead$NEAREST_GENE[i])] }))
v <- rbind(lead[, .(CHR, POS, A1, A2, MAF, L2, group = "lead", locus = NEAREST_GENE)], nul)
fwrite(v, file.path(OUT, "pilot_variants.tsv"), sep = "\t")
cat("leads:", sum(v$group == "lead"), "| nulls:", sum(v$group == "null"), "\n")
print(v[, .(MAF = median(MAF), L2 = median(L2)), by = group])
