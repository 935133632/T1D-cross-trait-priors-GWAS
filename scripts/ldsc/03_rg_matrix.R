## T1D + 10 个辅助性状的联合 LDSC：rg 矩阵与跨性状截距矩阵（多任务模型的性状编码 / 样本重叠校正）
source("scripts/00_config.R")
suppressMessages(library(GenomicSEM))
LDD <- "resources/1000G_ldscore/eur_w_ld_chr/"
W <- file.path(ROOT, "work/ldsc"); setwd(W)
tr   <- c("T1D","HT_2026","HT_Sakaue","RA","SLE","CEL","VIT","IBD","PSO","MS","ACNE","PSC","SSC","PBC","JIA","GRAVES","LYMPH","NEUT","EOS","BASO","MONO","WBC")
fil  <- c("T1D","HT","HT_Sakaue","RA","SLE","CEL","VIT","IBD","PSO","MS","ACNE","PSC","SSC","PBC","JIA","GRAVES","LYMPH","NEUT","EOS","BASO","MONO","WBC")
prev <- c(0.004,0.01,0.01,0.005,0.001,0.01,0.005,0.005,0.02,0.0012,0.09,0.0001,0.0002,0.0004,0.001,0.005,rep(NA,6))
res <- ldsc(traits = paste0(fil, ".sumstats.gz"), sample.prev = ifelse(is.na(prev), NA, 0.5), population.prev = prev,
            ld = LDD, wld = LDD, trait.names = tr, ldsc.log = file.path(RES, "ldsc/rg_matrix"), stand = TRUE)
saveRDS(res, file.path(RES, "ldsc/rg_matrix.rds"))
rg <- res$S_Stand; I <- res$I; dimnames(rg) <- dimnames(I) <- list(tr, tr)
fwrite(data.table(trait = tr, rg), file.path(RES, "ldsc/rg_matrix.tsv"), sep = "\t")
fwrite(data.table(trait = tr, I),  file.path(RES, "ldsc/intercept_matrix.tsv"), sep = "\t")
print(round(rg, 2)); print(round(I, 3))
