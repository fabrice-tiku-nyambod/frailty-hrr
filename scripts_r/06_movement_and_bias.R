## 06_movement_and_bias.R
## Additional check: is the timing bias explained by elapsed time alone? Relates bias to movement in the
## first minute after conventional onset at a given delay, and compares heart rate slopes 30 s before
## and after confirmed stillness. Run from the repo root after scripts_python/12_export_beats_and_movement.py.
suppressPackageStartupMessages({library(readr);library(dplyr);library(stringr);library(lmerTest)})
h <- read_csv("data_derived/hrr_features_all.csv",col_types=cols(patient_id="c",.default=col_guess())) |>
  mutate(patient_id=str_pad(patient_id,3,pad="0"),k=paste(patient_id,as.integer(session),test_type,sep="_"))
b <- read_csv("data_derived/paired_beats.csv",show_col_types=FALSE) |> filter(good==1); B <- split(b,b$k)
m <- read_csv("data_derived/paired_movement.csv",show_col_types=FALSE); M <- split(m,m$k)
slope <- function(k,a,z){x<-B[[k]];x<-x[x$t>=a&x$t<z,];if(nrow(x)<15) NA else unname(coef(lm(hr~t,x))[2])*10}
moving <- function(k,a){x<-M[[k]];mean(x$me[x$t>=a&x$t<a+60]>1)}
p <- h |> filter(!is.na(delta_hr60_naive),!is.na(delta_hr60_confirmed)) |> rowwise() |>
  mutate(bias=delta_hr60_naive-delta_hr60_confirmed,frac=moving(k,naive_end_sec),
         slope_diff=slope(k,t_still_sec,t_still_sec+30)-slope(k,t_still_sec-30,t_still_sec)) |> ungroup()
show <- function(f,v,n){q<-coef(summary(f))[v,];cat(sprintf("%s: n=%d, %.2f (95%% CI %.2f to %.2f), p=%.3f\n",n,nobs(f),q[1],q[1]-1.96*q[2],q[1]+1.96*q[2],q[5]))}
e <- filter(p,discrepancy_sec>=60)
show(lmer(bias~discrepancy_sec+frac+test_type+(1|patient_id),e),"frac","Bias, moving throughout vs not at all, delay >= 60 s")
print(e |> group_by(moving_half=frac>=.5) |> summarise(n=n(),mean_bias=mean(bias),median_delay=median(discrepancy_sec)))
show(lmer(slope_diff~1+(1|patient_id),filter(p,discrepancy_sec>=30,!is.na(slope_diff))),"(Intercept)","Slope after minus before stillness, bpm per 10 s, delay >= 30 s")
