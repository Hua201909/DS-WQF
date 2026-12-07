# Original Program Mapping

- `DS-LSTM.py` maps to `lstm`: clean supervised LSTM forecasting.
- `DS-LSTM-FGSM(1).py` maps to `fgsm`: clean loss plus a weighted direct FGSM adversarial loss; used as an input-space ablation.
- `DS-LSTM-FGAMSAM.py` is a legacy source filename for `dual_space_clean_joint`: clean loss plus a guided joint loss. The FGSM adversarial-loss gradient generates the parameter perturbation, but the adversarial loss is not a direct term in the final objective.
- `parameter_only` is an added control: a clean-loss parameter gradient generates the L2 perturbation, which is evaluated on clean inputs.
- `fgsm_guided_parameter_only` is an added ablation: the FGSM adversarial-loss gradient generates the L2 perturbation, which is evaluated on clean inputs.
- The former `dual_space_three_term` objective is not part of the revised method and is no longer an accepted model ID.

The full revised DS-WQF objective is `L_clean + lambda_s * L_guided_joint`.
