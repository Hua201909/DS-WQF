# Reviewer-response program revision

## Main experiment orchestration

- Unified the main run protocol for LSTM, BiLSTM, CNN, TimeMixer, and iTransformer.
- Each backbone is trained as a clean baseline and as `dual_space_clean_joint` with the same ten seeds and all five configured stations.
- Added configuration- and input-workbook-fingerprinted resume support. A run is reused only when its checkpoint, metrics, predictions, training history, cost record, and matching signature are all present.

## Final ablation protocol

- Retained exactly three ablation objectives: `fgsm`, `parameter_only`, and `fgsm_guided_parameter_only`.
- Reused the clean baseline and full DS-WQF runs from the main comparison instead of retraining them.
- For every station and metric, compare each of the three ablation objectives against Full DS-WQF using matched seed-level results.
- Apply Holm correction to the three paired t-test p-values and, separately, the three Wilcoxon p-values in each station/metric family. The clean baseline remains in descriptive tables but is excluded from this Holm family.

## Robustness experiments

- Added deterministic, matched corruption seeds for Gaussian noise and missing-input masks across baseline/DS-WQF pairs.
- Added checkpoint and input-data fingerprints plus a robustness-protocol signature to make robustness resumption safe.
- Added degradation percentages relative to each model's clean result and incremental result saving.
- Retained white-box, model-adaptive FGSM and PGD attacks, plus parameter injection.

## Statistics and validation

- Added paired-difference 95% confidence intervals to paired-seed tests.
- Retained paired t-tests, Wilcoxon tests, and Holm correction for the three specified ablation comparisons.
- Added strict completeness checking for all expected station/model/seed artifacts and robustness scenarios.
- Cost aggregation reports the clean baseline, all three ablation objectives, and full DS-WQF.

## Entry point

Run the complete pipeline after supplying the active train/test workbooks:

```bash
bash run_all_models_allstations.sh
```

Use `--no-resume` to force a full rerun. The Windows equivalent is `run_all_models_allstations.bat`.

## Validation performed in the current source revision

The source archive contains the experiment code and configuration files. A unit-test run and synthetic smoke tests validate code execution only; they are not substitutes for the actual Lijiang River monitoring data or the completed ten-seed paper experiments.

## Data and preprocessing limitation

The active station workbooks are not included in the GitHub-ready source package. `src/dswqf/data.py` currently drops rows with missing configured numeric values; it does not itself perform the manuscript's Z-score outlier detection and linear interpolation. If those preprocessing operations are performed offline, archive the preprocessing script and provide the resulting train/test workbooks. Otherwise, update and verify the preprocessing pipeline before claiming that it is implemented in this repository.
