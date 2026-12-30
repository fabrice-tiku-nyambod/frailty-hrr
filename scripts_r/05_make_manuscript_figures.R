## 05_make_manuscript_figures.R
## Manuscript Figures 1-4. Run scripts_python/09_export_example_traces.py first, then, from the repo root:
##   Rscript scripts_r/05_make_manuscript_figures.R data_derived data_derived figures_manuscript
suppressPackageStartupMessages({library(readr); library(dplyr); library(stringr); library(tidyr)
  library(ggplot2); library(lme4); library(patchwork)})
a <- commandArgs(TRUE); dd <- a[1]; tr <- a[2]; out <- a[3]
dir.create(out, showWarnings = FALSE)
cols <- c(TUG = "#0072B2", STAIR = "#CC79A7", `6MWT` = "#009E73", VELO = "#D55E00")
th <- theme_classic(base_size = 9, base_family = "serif") +
  theme(axis.text = element_text(color = "black"), legend.key.size = unit(10, "pt"),
        plot.tag = element_text(face = "bold", size = 10))
tags <- plot_annotation(tag_levels = "a", tag_prefix = "(", tag_suffix = ")")
dHR <- "\u0394HR60"

h <- read_csv(file.path(dd, "hrr_features_all.csv"), col_types = cols(patient_id = "c", .default = col_guess())) |>
  mutate(patient_id = str_pad(patient_id, 3, pad = "0"), test_type = factor(test_type, levels = names(cols)))

# Fig. 1: Bland-Altman
b <- h |> filter(!is.na(delta_hr60_naive), !is.na(delta_hr60_confirmed)) |>
  mutate(m = (delta_hr60_naive + delta_hr60_confirmed) / 2, d = delta_hr60_naive - delta_hr60_confirmed)
bias <- mean(b$d); loa <- bias + c(-1.96, 1.96) * sd(b$d)
f1 <- ggplot(b, aes(m, d, color = test_type)) +
  geom_hline(yintercept = bias) + geom_hline(yintercept = loa, linetype = "dashed", color = "gray35") +
  geom_point(alpha = .75, size = 1.6) + scale_color_manual(values = cols, name = "Test type") +
  annotate("text", x = 54, y = c(bias, loa) + 1.1, hjust = 1, family = "serif", size = 2.8,
           label = sprintf(c("Mean bias %.2f", "Lower limit %.2f", "Upper limit %.2f"), c(bias, loa)) |> str_replace("-", "\u2212")) +
  scale_x_continuous(limits = c(-4, 54)) +
  labs(x = paste0("Mean of conventional and confirmed ", dHR, " (bpm)"),
       y = paste0("Conventional \u2212 confirmed ", dHR, " (bpm)")) + th

# Fig. 2: discrepancy distribution and movement at the conventional onset
d <- h |> filter(!is.na(discrepancy_sec))
v <- read_csv(file.path(dd, "discrepancy_motion_verification.csv"), show_col_types = FALSE) |>
  mutate(test_type = factor(test_type, levels = names(cols)))
lab <- count(d, test_type) |> mutate(l = paste0(test_type, " (n = ", n, ")"))
p2a <- ggplot(d, aes(discrepancy_sec, fill = test_type)) +
  geom_histogram(binwidth = 20, boundary = 0, color = "white", linewidth = .2) +
  geom_vline(xintercept = 0, linetype = "dashed", linewidth = .4) +
  scale_fill_manual(values = cols, labels = setNames(lab$l, lab$test_type), name = NULL) +
  scale_x_continuous(breaks = seq(-300, 300, 150)) + scale_y_continuous(expand = expansion(c(0, .05))) +
  labs(x = "Confirmed minus conventional rest onset (s)", y = "Number of test instances") + th +
  theme(legend.position = "inside", legend.position.inside = c(.2, .85))
s <- v |> group_by(test_type) |> summarise(n = n(), p = 100 * mean(naive_end_above_threshold))
ov <- 100 * mean(v$naive_end_above_threshold)
p2b <- ggplot(s, aes(test_type, p, fill = test_type)) + geom_col(width = .7, show.legend = FALSE) +
  geom_hline(yintercept = ov, linetype = "dashed", linewidth = .4) +
  geom_text(aes(y = 4, label = paste0("n = ", n)), color = "white", family = "serif", size = 2.9, fontface = "bold") +
  annotate("text", x = 3.45, y = ov + 3.5, hjust = 1, family = "serif", size = 2.8, label = sprintf("Overall %.1f%%", ov)) +
  scale_fill_manual(values = cols) + scale_y_continuous(limits = c(0, 105), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "Test type", y = "Moving at conventional onset (%)") + th
f2 <- p2a + p2b + plot_layout(widths = c(1.5, 1)) + tags

# Fig. 3: example signal traces
me <- read_csv(file.path(tr, "f3_me.csv"), show_col_types = FALSE)
hr <- read_csv(file.path(tr, "f3_hr.csv"), show_col_types = FALSE)
r <- read_csv(file.path(tr, "f3_ref.csv"), show_col_types = FALSE)
lv <- c("Test onset", "Conventional rest onset", "Confirmed rest onset")
rf <- tibble(x = c(0, r$conv, r$conf), k = factor(lv, levels = lv))
vl <- function(leg) geom_vline(data = rf, aes(xintercept = x, linetype = k, color = k), linewidth = .6, show.legend = leg)
sc <- list(scale_color_manual(values = setNames(c("gray40", "#D55E00", "#0072B2"), lv), name = NULL),
           scale_linetype_manual(values = setNames(c("dotted", "dashed", "longdash"), lv), name = NULL))
p3a <- ggplot(me, aes(t, me)) + geom_line(linewidth = .3) +
  geom_hline(yintercept = r$thr, linetype = "dotted", color = "gray40") + vl(TRUE) + sc +
  annotate("text", x = 415, y = r$thr + 5, hjust = 1, label = "Quiet threshold", family = "serif", size = 2.8) +
  labs(x = NULL, y = "Movement energy (mg)") + th + theme(legend.position = "top")
p3b <- ggplot(hr, aes(t, hr)) + geom_line(aes(alpha = "All detected beats"), color = "gray60", linewidth = .8) +
  geom_line(data = filter(hr, good == 1), aes(alpha = "Good-quality beats"), color = "black", linewidth = .3) + vl(FALSE) + sc +
  scale_alpha_manual(values = c(`All detected beats` = 1, `Good-quality beats` = 1), name = NULL,
    guide = guide_legend(override.aes = list(color = c("gray60", "black"), linewidth = c(.8, .3)))) +
  labs(x = "Time from start of veloergometry (s)", y = "Heart rate (bpm)") + th +
  theme(legend.position = "inside", legend.position.inside = c(.88, .92))
f3 <- p3a / p3b + plot_layout(heights = c(1, 1.1)) + tags

# Fig. 4: outcome by test type, and adjusted outcome against EFS
su <- readRDS(file.path(dd, "subject_info_clean.rds")) |> mutate(patient_id = str_pad(patient_id, 3, pad = "0"))
m <- h |> filter(!is.na(delta_hr60_confirmed)) |> inner_join(su, by = "patient_id") |>
  mutate(dur = t_still_sec - onset_sec) |>
  drop_na(dur, efs_score, nyha_class, af_status, beta_blockers, age_years, days_after_surgery, surgery_type, copd, calcium_channel_blockers)
ma <- lmer(delta_hr60_confirmed ~ test_type + dur + (1 | patient_id), m, REML = FALSE)
m$adj <- m$delta_hr60_confirmed - predict(ma, re.form = NA)
set.seed(1)
p4a <- ggplot(m, aes(test_type, delta_hr60_confirmed)) + geom_boxplot(outlier.shape = NA, width = .65, linewidth = .4) +
  geom_jitter(width = .15, height = 0, alpha = .4, size = 1) +
  labs(x = "Test type", y = paste0(dHR, "-confirmed (bpm)")) + th
p4b <- ggplot(m, aes(efs_score, adj)) + geom_hline(yintercept = 0, linetype = "dashed", color = "gray50") +
  geom_point(alpha = .4, size = 1) +
  geom_smooth(method = "lm", formula = y ~ x, color = "#0072B2", fill = "#0072B2", alpha = .18, linewidth = .7) +
  labs(x = "Edmonton Frail Scale score", y = paste0("Adjusted ", dHR, "-confirmed (bpm)")) + th
f4 <- p4a + p4b + tags

cat("Fig1 n", nrow(b), "bias", bias, "LoA", loa, "\nFig2 n", nrow(d), "binned",
    sum(ggplot_build(p2a)$data[[1]]$count), "verified", nrow(v), ov, "\nFig4 n", nrow(m), "\n")
hts <- c(5, 1044 / 2400 * 7, 1886 / 2400 * 7, 950 / 2400 * 7)
for (i in 1:4) { f <- list(f1, f2, f3, f4)[[i]]
  p <- function(e) file.path(out, paste0("Fig", i, ".", e))
  ggsave(p("tiff"), f, width = 7, height = hts[i], dpi = 1200, device = ragg::agg_tiff, compression = "lzw", bg = "white")
  ggsave(p("png"), f, width = 7, height = hts[i], dpi = 2400 / 7, device = ragg::agg_png, bg = "white")
  ggsave(p("pdf"), f, width = 7, height = hts[i], device = cairo_pdf) }
