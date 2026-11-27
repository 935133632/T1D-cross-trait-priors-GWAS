## Common evaluation: any prior -> stabilized flexible cFDR -> new loci -> MVP EUR check
## Usage: Rscript 09_cfdr_eval.R <label>=<out-of-fold file in work/model>:<column> [...]
##   e.g. XGB_ST=xgb_multitask_oof_final_st.tsv.gz:w_ST  MLP=nn_oof_mlp.tsv.gz:w_mlp
## Output: results/model/cfdr_eval_summary.tsv (one row per label, replaced on rerun) and a new-locus table per label
args <- commandArgs(TRUE); source("scripts/00_config.R")
suppressMessages(library(fcfdr)); set.seed(2026)
M <- file.path(ROOT, "work/model"); O <- file.path(RES, "model")
d <- fread(file.path(M, "xgb_multitask_oof_final.tsv.gz"), select = c("SNP","CHR","BP","POS38","T1D_Z","T1D_P","MVP_Z","MVP_P"))
d <- d[is.finite(T1D_P) & T1D_P > 0][order(CHR, BP)]
d[, P := pmax(T1D_P, 1e-20)]
d[, blk := paste(CHR, BP %/% 2e5)]
indep <- d[, .I[sample(.N, 1)], by = blk]$V1          # fixed seed and order -> the same quasi-independent set for every prior
lead <- fread(file.path(RES, "compare/EUR_GWAS.lead_loci.tsv"))
d[, known := T1D_P < 5e-8]
for (i in seq_len(nrow(lead))) d[CHR == lead$CHR[i] & abs(POS38 - lead$POS[i]) < 1e6, known := TRUE]
d[, BH_p := p.adjust(P, "BH")]

clump <- function(x, col, win = 1e6) {
  x <- x[order(get(col))]; keep <- logical(nrow(x)); kc <- integer(0); kb <- numeric(0)
  for (i in seq_len(nrow(x))) if (!any(kc == x$CHR[i] & abs(kb - x$BP[i]) < win)) {
    keep[i] <- TRUE; kc <- c(kc, x$CHR[i]); kb <- c(kb, x$BP[i]) }
  x[keep]
}
rep_mvp <- function(x) {
  x <- x[!is.na(MVP_Z)]; if (!nrow(x)) return(data.table(MVP_n = 0))
  s <- sign(x$MVP_Z) == sign(x$T1D_Z); r <- s & x$MVP_P < 0.05
  data.table(MVP_n = nrow(x), MVP_sign = round(mean(s), 3), MVP_p_sign = binom.test(sum(s), nrow(x), 0.5)$p.value,
             MVP_rep05 = round(mean(r), 3), MVP_p_rep = binom.test(sum(r), nrow(x), 0.025)$p.value)
}
rn <- function(w) -qnorm((rank(w, ties.method = "average", na.last = "keep") - 0.5) / sum(!is.na(w)))
base_snps <- clump(d[BH_p < 0.05], "P")$SNP

QCLIP <- as.numeric(Sys.getenv("CFDR_QCLIP", "2.576")); MONO <- Sys.getenv("CFDR_MONO", "1") == "1"
VOUT <- Sys.getenv("CFDR_VOUT", "cfdr_v_baselines.tsv.gz")
out <- list()
for (a in args) {
  lab <- sub("=.*", "", a); f <- sub(":.*", "", sub("^[^=]*=", "", a)); col <- sub(".*:", "", a)
  w <- fread(file.path(M, f), select = c("SNP", col)); setnames(w, col, "w")
  x <- merge(d, w, by = "SNP", all.x = TRUE, sort = FALSE)[order(CHR, BP)]
  cat(lab, "| SNPs without a prior (filled with the median = neutral):", x[is.na(w), .N], "\n")
  x[is.na(w), w := median(x$w, na.rm = TRUE)]
  stopifnot(nrow(x) == nrow(d))
  ## Stabilization 1: rank-normal q clipped at +-QCLIP (default 2.576, i.e. 0.5% in each tail) so too few extreme-tail SNPs do not break the KDE extrapolation
  q <- pmin(pmax(rn(x$w), -QCLIP), QCLIP); ok <- is.finite(q)
  res <- flexible_cfdr(p = x$P[ok], q = q[ok], indep_index = which(which(ok) %in% indep), plot = FALSE)
  x[, v := NA_real_]; x[which(ok), v := res[[1]]$v]
  x[, v_raw := v]
  ## Stabilization 2: monotonicity; within each q bin (100 quantile bins), v must not decrease as p increases (cumulative maximum in ascending p)
  if (MONO) { x[, qbin := cut(rank(q, ties.method = "first"), 100, labels = FALSE)]
              setorder(x, qbin, P); x[, v := cummax(v), by = qbin]; setorder(x, CHR, BP); x[, qbin := NULL] }
  n_art <- x[v_raw < 5e-8 & T1D_P > 1e-4, .N]; n_art2 <- x[v < 5e-8 & T1D_P > 1e-4, .N]
  cat(lab, "| artefacts (v<5e-8 and p>1e-4): before", n_art, "after", n_art2, "\n")
  x[, BH_v := p.adjust(v, "BH")]
  d[x, on = "SNP", (paste0("v_", lab)) := i.v]            # keep per-SNP v for locus calling
  gws <- clump(x[v < 5e-8], "v"); fdr <- clump(x[BH_v < 0.05], "v")
  new_fdr <- fdr[known == FALSE & BH_p >= 0.05]
  fwrite(new_fdr, file.path(O, paste0("cfdr_new_loci_FDR05_", lab, ".tsv")), sep = "\t")
  out[[lab]] <- cbind(data.table(prior = lab, GWS_loci = nrow(gws), GWS_new = sum(gws$known == FALSE),
                                 FDR_loci = nrow(fdr), FDR_new_vs_p = nrow(new_fdr),
                                 lost_vs_p = sum(!base_snps %in% x[BH_v < 0.05]$SNP)), rep_mvp(new_fdr))
  cat(lab, "done\n"); print(out[[lab]])
}
sf <- file.path(O, "cfdr_eval_summary.tsv")
s <- rbindlist(out, fill = TRUE)
if (file.exists(sf)) { old <- fread(sf); s <- rbind(old[!prior %in% s$prior], s, fill = TRUE) }
fwrite(s, sf, sep = "\t"); print(s)
vcols <- grep("^v_", names(d), value = TRUE)
fwrite(d[, c("SNP","CHR","BP","POS38","T1D_Z","T1D_P","MVP_Z","MVP_P", vcols), with = FALSE],
       file.path(M, VOUT), sep = "\t")
