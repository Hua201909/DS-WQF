# Release changes: BiLSTM hidden size 64 and ten matched seeds

- Replaced the previous one-layer unidirectional LSTM with a one-layer bidirectional LSTM.
- Kept `hidden_size=64` per direction; the forward and backward final hidden states are concatenated to a 128-dimensional representation before the existing dropout and regression head.
- Applied the same BiLSTM backbone to the clean baseline, full two-branch DS-WQF, and all three retained ablation objectives.
- Kept GuanYan as the only active station, five input features, sequence length 64, one-step dissolved-oxygen prediction, 80/20 chronological train/validation split, and the independent test workbook.
- Kept all ten matched random seeds: 1234, 42, 2024, 3407, 2025, 7, 21, 100, 2023, 2026.
- Kept the optimizer, learning rate, batch size, maximum epochs, early-stopping patience, gradient clipping, dropout, loss, and DS-WQF hyperparameters unchanged from the selected LSTM release.
- Changed the clean baseline model ID from `lstm` to `bilstm` so output files clearly identify the bidirectional architecture.
- Routed new outputs to `outputs_bilstm_10seeds/` to prevent mixing with historical unidirectional-LSTM results.
