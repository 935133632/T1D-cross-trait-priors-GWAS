## ===== Global configuration =====
suppressMessages({library(data.table)})
ROOT   <- "."
STD    <- file.path(ROOT, "work/std")
TMP    <- file.path(ROOT, "work/tmp")
RES    <- file.path(ROOT, "results")
CHAIN  <- "resources/hg19ToHg38.over.chain"
setDTthreads(8)

## Cohort table (case and control counts from the cohort spreadsheet)
cohorts <- data.table(
  id       = c("EUR_GWAS","EUR_MVP","AFR_MVP","AFR_T1DGC","HIS_MVP","HIS_T1DGC","ASN_BBJ"),
  ancestry = c("EUR","EUR","AFR","AFR","HIS","HIS","ASN"),
  format   = c("gwascat_beta","mvp","mvp","gwascat_beta","mvp","gwascat_beta","saige"),
  build    = c("hg38","hg38","hg38","hg38","hg38","hg38","hg19"),
  ncase    = c(20355,16971,6451,409,2295,153,1219),
  nctrl    = c(797363,418767,109410,482,55134,155,132032),
  file     = c("EUR/GWAS/GCST90824163.tsv.gz","EUR/MVP/GCST90475661.tsv.gz",
               "AFR/MVP/GCST90475660.tsv.gz","AFR/T1DGC/GCST90432064.tsv.gz",
               "HIS/MVP/GCST90475659.tsv.gz","HIS/T1DGC/GCST90432065.tsv.gz",
               "ASN/BBJ/hum0197.v3.BBJ.T1D.v1/GWASsummary_T1D_Japanese_SakaueKanai2020.auto.txt.gz"))
cohorts[, neff := 4/(1/ncase + 1/nctrl)]

## QC thresholds
MAF_MIN  <- 0.01
INFO_MIN <- 0.3
MAC_MIN  <- 20      # 2*N*MAF; mainly constrains the small T1DGC cohorts

## ---------- IVW fixed effects + DerSimonian-Laird random effects (vectorized, wide table) ----------
## dl: list of data.tables, each with ID CHR POS A1 A2 BETA SE EAF NEFF N
ivw_meta <- function(dl, labels) {
  k <- length(dl)
  for (i in seq_len(k)) {
    d <- dl[[i]][, .(ID, CHR, POS, A1, A2, RSID, BETA, SE, EAF, NEFF, N)]
    setnames(d, c("BETA","SE","EAF","NEFF","N","RSID"), paste0(c("BETA","SE","EAF","NEFF","N","RSID"), "_", labels[i]))
    m <- if (i == 1) d else merge(m, d, by = c("ID","CHR","POS","A1","A2"), all = TRUE)
  }
  B <- as.matrix(m[, paste0("BETA_", labels), with = FALSE])
  S <- as.matrix(m[, paste0("SE_",   labels), with = FALSE])
  E <- as.matrix(m[, paste0("EAF_",  labels), with = FALSE])
  NE<- as.matrix(m[, paste0("NEFF_", labels), with = FALSE])
  NN<- as.matrix(m[, paste0("N_",    labels), with = FALSE])
  R <- as.matrix(m[, paste0("RSID_", labels), with = FALSE])
  W <- 1/S^2; W[is.na(W)] <- 0; Bz <- B; Bz[is.na(Bz)] <- 0
  sw  <- rowSums(W); beta <- rowSums(W*Bz)/sw; se <- sqrt(1/sw)
  z   <- beta/se
  nk  <- rowSums(W > 0)
  Q   <- rowSums(W * (Bz - beta)^2); df <- nk - 1
  Qp  <- ifelse(df > 0, pchisq(Q, df, lower.tail = FALSE), NA_real_)
  I2  <- ifelse(df > 0 & Q > 0, pmax(0, (Q - df)/Q), NA_real_)
  ## DL random effects
  sw2 <- rowSums(W^2)
  tau2 <- ifelse(df > 0, pmax(0, (Q - df)/(sw - sw2/sw)), 0)
  Wr <- 1/(S^2 + tau2); Wr[is.na(Wr)] <- 0
  beta_r <- rowSums(Wr*Bz)/rowSums(Wr); se_r <- sqrt(1/rowSums(Wr))
  NEz <- NE; NEz[is.na(NEz)] <- 0; Ez <- E; Ez[is.na(Ez)] <- 0
  NNz <- NN; NNz[is.na(NNz)] <- 0
  dir <- apply(ifelse(is.na(B), "?", ifelse(B > 0, "+", ifelse(B < 0, "-", "0"))), 1, paste, collapse = "")
  rsid <- R[,1]; for (j in seq_len(k)[-1]) rsid <- fifelse(is.na(rsid), R[,j], rsid)
  out <- data.table(m[, .(ID, CHR, POS, A1, A2)], RSID = rsid,
    EAF = rowSums(NEz*Ez)/rowSums(NEz*(!is.na(E))),
    BETA = beta, SE = se, Z = z,
    P = 2*pnorm(-abs(z)), LOG10P = -(pnorm(-abs(z), log.p = TRUE) + log(2))/log(10),
    BETA_RE = beta_r, SE_RE = se_r, P_RE = 2*pnorm(-abs(beta_r/se_r)),
    Q = Q, Q_P = Qp, I2 = I2, TAU2 = tau2,
    N_STUDY = nk, NEFF = rowSums(NEz), N = rowSums(NNz), DIRECTION = dir)
  out[, OR := exp(BETA)]
  list(meta = out[order(CHR, POS)], wide = m)
}

lambda_gc <- function(p) { p <- p[!is.na(p) & p > 0]; median(qchisq(p, 1, lower.tail = FALSE))/qchisq(0.5, 1) }
