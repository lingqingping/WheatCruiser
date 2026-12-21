# Disease index estimation

Start from the three precomputed model inputs. Use Python 3.13.9 in a fresh environment. From this directory run

```sh
python -m pip install -r requirements.txt
python -B -m tests.checks
python -B run_modeling.py --workers 8
```

Use a new output directory for each run, for example `--out run2`. Reduce workers on smaller machines. Keep Python assertions enabled.

- tests/checks.py verifies the manifest and tests keyed alignment, fold isolation, rejected inputs, unbounded predictions, path calculations, metrics and repeated sampling weights.
- run_modeling.py reads the supplied splits and fits all models from scratch. It calls src/feature_selection/ for feature selection and src/metrics.py for metrics. No saved fits are loaded.
- src/feature_selection/ is an imported library. Ridge uses training means and population standard deviations and 30 log-spaced penalties from 0.0001 to 10000. mRMR uses three-state mutual information and candidate sizes 5, 10, 20 and 30. CARS samples 80% of training pairs rounded down across 50 iterations, uses centered PLS coefficients and adaptive weighted resampling, and requires 5 to 30 features in every inner fit and the outer refit.
- src/metrics.py can also be run as `python -B -m src.metrics results` to recompute metrics from a completed run.

Genotype-blocked CV covers three complete feature sets for each input, four NPSD selection models and full NPSD PLSR. Plot-pair CV covers the seven NPSD Ridge configurations. Each scheme uses five repeats of ten outer folds with five grouped inner folds. Mean validation RMSE determines the hyperparameters. PLSR tests 1, 2, 3, 5, 8, 12, 16, 20 and 30 components in ascending order and takes the first minimum.

Results include oof.csv with raw held-out predictions, repeats.csv with pooled scores, summary.csv with means and sample standard deviations, and bootstrap.csv with percentile intervals. The latter uses 10000 matched resamples of groups or pairs from full-set genotype-blocked Ridge predictions, including the paired NPSD minus S-only difference. Each draw averages metrics across repeats.

Anonymous ordering changes tie resolution, random sampling and finite bootstrap draws. Repeated selection can yield different subsets and predictions from historical analyses. This package reproduces the modeling procedure from final matrices. Upstream acquisition and preprocessing are excluded. Pseudonymization cannot prevent linkage through shared observations.

The entry point uses src/data_io.py for keyed inputs and configs, src/cross_validation.py for nested splits and tuning, and src/models/ridge.py and src/models/plsr.py for regression. Run all commands from the extracted project root. The saved folds define the experimental design. Keep configs/modeling.json unchanged for reproduction.

## Feature selection and evaluation

The loader joins the two sensor tables by sample ID. It uses configs/feature_sets.json to extract VNIR from the full WheatCruiser matrix in the specified order. Only sensor membership is predefined.

src/feature_selection/mrmr.py ranks features and src/feature_selection/cars.py generates candidate paths separately within each inner training partition. Validation errors determine tuning choices. Both selectors run again on the outer training partition before testing. The chosen CARS step must satisfy the size constraint in the inner fits and outer refit. No selected matrices or historical rankings are loaded. src/bootstrap.py computes matched intervals from the resulting predictions through src/metrics.py.
