# Export rotavirus-positive diarrhea stools with Vesikari-type severity score (fulltest, EUPATH_0011539) from RotaDat.RData.
# Severe = Diarrhea severity score >= 11 (AK). One row per rota-positive diarrheal stool; prior_pos_samples = earlier rota-positive
# samples of the same child (SAMPLE-based, not episode-deduplicated -- a prolonged shedding episode inflates it).
RDATA_PATH <- "/Users/aliciakraay/Library/CloudStorage/OneDrive-Bill&MelindaGatesFoundation/MAL-ED/RotaDat.RData"
e <- new.env(); load(RDATA_PATH, envir = e); ft <- e$fulltest
ft$rota_diarrhea <- as.integer(ft[["Stool type [EUPATH_0010869]"]] == "Diarrhea" & ft$rota_bin == 1)   # same definition as Rota_IR.R line 270-273 (rota_diarrhea is not stored in the RData)
need <- c("rota_bin","rota_diarrhea","Age_months","Age_days_recalc","Participant_ID")
cat("present:", need %in% colnames(ft), "\n")
sev <- "Diarrhea severity score [EUPATH_0011539]"; ctry <- "Country [ENVO_00000009]"
pos <- ft[which(ft$rota_bin == 1), ]; pos <- pos[order(pos$Participant_ID, pos$Age_days_recalc), ]
pos$prior_pos_samples <- ave(pos$rota_bin, pos$Participant_ID, FUN = function(x) cumsum(x) - 1)
d <- pos[which(pos$rota_diarrhea == 1), ]
out <- data.frame(country = d[[ctry]], participant = d$Participant_ID, age_days = d$Age_days_recalc, age_months = d$Age_months,
                  severity_score = suppressWarnings(as.numeric(as.character(d[[sev]]))), prior_pos_samples = d$prior_pos_samples)
out$severe <- as.integer(out$severity_score >= 11)
write.csv(out, "severe_rota_diarrhea_all_sites.csv", row.names = FALSE)
cat("rows", nrow(out), " missing score", sum(is.na(out$severity_score)), "\n")
print(table(out$country, is.na(out$severity_score)))
print(aggregate(severe ~ country, out, function(x) c(n = length(x), sev = sum(x), frac = round(mean(x), 3))))
