# Model inputs

data/sample_metadata.csv has one row per sample_id, a unique pair_id and assessment_date combination. DI is the measured disease index on the inoculated plot. The 604 observations cover 151 pairs and 146 anonymous genotype groups. group_id links all pairs of a genotype.

The three files in data/UAV-MS contain five features each. Their counterparts in data/WheatCruiser contain 609 each. VNIR uses 260 of those columns in memory. All files are keyed by sample_id. S-only.csv contains inoculated plot features. NPSD.csv contains normalized paired differences. PreCorr.csv contains baseline-corrected log ratios. Join each by sample_id. Only feature1 through feature614 enter the regressions. Identifiers are shared across transformations and have no physical order. configs/feature_sets.json lists the two disjoint sensor sets and one nested subset.

data/cv_outer_folds.csv assigns each pair to one outer_fold per cv and repeat. data/cv_inner_folds.csv assigns only outer training pairs to inner_fold within that split. Dates from one pair stay together. Genotype-blocked splits also keep each group together.

In oof.csv parameter is the Ridge penalty or PLSR component count. count is the number of input features. Predictions are unconstrained. R2 uses the observed mean as the reference. RMSE and MAE are in DI units.
