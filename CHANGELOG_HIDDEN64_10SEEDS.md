# Release changes: hidden size 64 and ten seeds

- Changed the shared one-layer unidirectional LSTM hidden size from 128 to 64.
- Updated the model constructor and engine fallback defaults to 64 so configuration and implementation agree.
- Replaced the single seed 3 with ten matched seeds: 1234, 42, 2024, 3407, 2025, 7, 21, 100, 2023, 2026.
- Applied the same seed list to main comparison, ablation, and optional validation tuning configuration.
- Moved current outputs to `outputs_10seeds/` to avoid mixing them with historical seed-3 results.
- Added `run_all_10seeds.sh` and `run_all_10seeds.bat` for the complete workflow.
- Added `combine_10seed_results.py` to merge seed-level metrics, mean/sample-SD summaries, predictions, runtime data, and training histories.
- Preserved historical outputs separately under `previous_results_pre_revision/`; they are not results from this release.
