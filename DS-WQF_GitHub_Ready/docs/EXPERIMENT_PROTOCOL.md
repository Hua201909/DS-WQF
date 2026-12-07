# DS-WQF Experiment Protocol

## Data and prediction task

- Monitoring stations: GuanYan, HuangShaWan, BaiShaZhou, DaRongJiang, and FuXing.
- Task: one-step dissolved-oxygen regression forecasting.
- Input features: water temperature, pH, historical dissolved oxygen, conductivity, and turbidity.
- Target: next-step dissolved oxygen.
- Input window: 64 preceding observations.
- Development period: January 2021--May 2022.
- Independent test period: June--December 2022.
- Development split: chronological 80% training and 20% validation.
- The first 64 observations of the test period are retained as historical input context and are not scored as prediction targets.
- Scaling: fit feature and target statistics on the training partition only.

## Backbones and training

The five backbones are LSTM, BiLSTM, CNN, TimeMixer, and iTransformer. Their architecture-specific parameters and learning rates are specified in `configs/experiment*.yaml`. All use MSE training loss, AdamW, weight decay `1e-5`, batch size 128, at most 100 epochs, early-stopping patience 20, and global gradient clipping at 1.0. The same ten seeds are used for matched comparisons: `1234, 42, 2024, 3407, 2025, 7, 21, 100, 2023, 2026`.

## Full two-branch DS-WQF

`L_DS-WQF = L_clean + lambda_s * L_guided_joint`

The guided joint branch uses an FGSM input and a temporarily perturbed parameter vector. The parameter perturbation direction is generated from the gradient of the FGSM adversarial loss and normalized globally in L2. The adversarial loss is a gradient source; it is not added as a separate term in the full DS-WQF objective.

## Ablation methods

| Method | Training objective | Mechanism isolated |
|---|---|---|
| Baseline | `L_clean` | Clean-data model |
| FGSM | `L_clean + lambda_f * L_adv` | Direct input-space adversarial training |
| Parameter-only | `L_clean + lambda_s * L(f_{theta+eta_clean}(x), y)` | Parameter perturbation guided by clean-loss parameter gradient |
| FGSM-guided parameter-only | `L_clean + lambda_s * L(f_{theta+eta_adv}(x), y)` | FGSM-loss gradient guides perturbation; guided loss uses clean input |
| Full DS-WQF | `L_clean + lambda_s * L(f_{theta+eta_adv}(x_adv), y)` | Joint input and FGSM-guided parameter perturbations |

## Reporting

Report RMSE, MAE, and SMAPE across ten matched seeds as mean +/- sample standard deviation. For each station/metric family, compare the three retained ablation objectives (FGSM, Parameter-only, and FGSM-guided parameter-only) against Full DS-WQF using paired seed-level t-tests and Wilcoxon tests. Apply Holm correction across these three comparisons separately for each test; retain the clean baseline in descriptive summaries but exclude it from this Holm family. Export 95% confidence intervals for paired differences. Time points are not treated as independent statistical replicates. Also retain seed-level predictions, actual values, training histories, training/inference time, throughput, and peak GPU memory. The independent test set is used only for final evaluation.
