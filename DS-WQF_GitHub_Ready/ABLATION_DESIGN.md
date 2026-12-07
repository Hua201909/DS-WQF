# DS-WQF Ablation Design

The ablation stage is run for each of the five backbone architectures (LSTM,
BiLSTM, CNN, TimeMixer, and iTransformer), at each configured monitoring
station, using the same ten matched random seeds as the main comparison.
The clean baseline and full DS-WQF checkpoints are produced by the main stage
and reused in the combined analysis. The ablation stage trains exactly three
additional objectives.

| Method ID | Objective | What it tests |
|---|---|---|
| `fgsm` | `L_clean + lambda_f * L_adv` | Input-space FGSM adversarial training |
| `parameter_only` | `L_clean + lambda_s * L(f_{theta+eta_clean}(x), y)` | Parameter perturbation guided by the clean-loss gradient |
| `fgsm_guided_parameter_only` | `L_clean + lambda_s * L(f_{theta+eta_adv}(x), y)` | Parameter perturbation guided by the FGSM adversarial-loss gradient, evaluated on clean input |

The full DS-WQF objective is:

```text
L_DS-WQF = L_clean + lambda_s * L(f_{theta+eta_adv}(x_adv), y)
```

The FGSM adversarial loss supplies the gradient direction used to construct
the global-L2-normalized parameter perturbation; it is not added as a separate
loss term in full DS-WQF. The `fgsm_guided_parameter_only` ablation uses the
same gradient-guided parameter perturbation but evaluates the perturbed model
on clean input, isolating the contribution of the jointly perturbed input.

## Statistical comparison

For each station and each of RMSE, MAE, and SMAPE, perform paired tests across
the ten matched random seeds for exactly three comparisons against Full
DS-WQF: FGSM vs Full DS-WQF, Parameter-only vs Full DS-WQF, and
FGSM-guided parameter-only vs Full DS-WQF. Apply Holm correction separately
to the three paired t-test p-values and the three Wilcoxon p-values in each
station/metric family. The clean baseline is retained in descriptive result
tables but is excluded from this three-comparison Holm family. Time points
are not treated as independent statistical replicates.

## Outputs

Each seed-level run stores `best_model.pt`, `metrics.json`, `cost.json`,
`predictions.csv`, `training_history.csv`, and `run_config.json`. The combined
result stage reports mean/sample-standard-deviation summaries, paired
seed-level tests, 95% confidence intervals, and Holm-adjusted p-values.
