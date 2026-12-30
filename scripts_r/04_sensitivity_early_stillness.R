## 04_sensitivity_early_stillness.R
## Additional check: repeats the timing, Bland-Altman and mixed-model analyses after excluding
## 6MWT/VELO instances whose detected stillness falls within 60 s of the start of the test
## (n = 6; likely misdetections). Run from the repo root after 03_statistical_analysis.R.

suppressPackageStartupMessages({library(readr);library(dplyr);library(stringr);library(tidyr);library(lme4);library(lmerTest)})
root <- "data_derived/"
h <- read_csv(paste0(root,"hrr_features_all.csv"), col_types=cols(patient_id="c",.default=col_guess())) |>
  mutate(patient_id=str_pad(patient_id,3,pad="0"), test_type=factor(test_type,levels=c("TUG","STAIR","6MWT","VELO")), lag=t_still_sec-onset_sec)
s <- readRDS(paste0(root,"subject_info_clean.rds")) |> mutate(patient_id=str_pad(patient_id,3,pad="0"))
bad <- with(h, test_type %in% c("6MWT","VELO") & !is.na(lag) & lag < 60)
cat("stillness within 60 s of start, 6MWT/VELO:", paste(h$patient_id[bad],h$test_type[bad],round(h$lag[bad],1)), sep="\n  "); cat("\n")
run <- function(d,name){
  cat("\n=====",name,"=====\n")
  t <- d |> filter(!is.na(discrepancy_sec)); w <- wilcox.test(t$discrepancy_sec,conf.int=TRUE)
  cat(sprintf("timing n=%d median %.1f pseudomedian %.1f (%.1f to %.1f)\n",nrow(t),median(t$discrepancy_sec),w$estimate,w$conf.int[1],w$conf.int[2]))
  p <- d |> filter(!is.na(delta_hr60_naive),!is.na(delta_hr60_confirmed)); x <- p$delta_hr60_naive-p$delta_hr60_confirmed
  cat(sprintf("bias n=%d %.2f (%.2f to %.2f)\n",length(x),mean(x),mean(x)-1.96*sd(x),mean(x)+1.96*sd(x)))
  m <- d |> filter(!is.na(delta_hr60_confirmed)) |> inner_join(s,by="patient_id") |>
    mutate(dur=lag, nyha=if_else(nyha_class %in% c("I","II"),"a","b"), af=factor(if_else(af_status=="none","none","any"),levels=c("none","any"))) |>
    filter(!is.na(nyha_class)) |> drop_na(dur,efs_score,af,beta_blockers,age_years,days_after_surgery,surgery_type,copd,calcium_channel_blockers)
  a <- lmer(delta_hr60_confirmed~test_type+dur+(1|patient_id),m,REML=FALSE)
  b <- lmer(delta_hr60_confirmed~test_type+dur+efs_score+(1|patient_id),m,REML=FALSE)
  c <- lmer(delta_hr60_confirmed~test_type+dur+efs_score+nyha+af+age_years+days_after_surgery+(1|patient_id),m,REML=FALSE)
  cat("model n",nrow(m),"patients",n_distinct(m$patient_id),"| EFS LRT p",signif(anova(a,b)$`Pr(>Chisq)`[2],3),"\n")
  print(round(coef(summary(b))[,c(1,2,5)],4)); print(round(coef(summary(c))["afany",c(1,2,5)],4))
}
run(h,"as published"); run(h[!bad,],"excluding stillness at test start")
