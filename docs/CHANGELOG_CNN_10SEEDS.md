# Release changes: replace LSTM baseline with 1D-CNN

- Replaced the shared LSTM backbone with a one-dimensional CNN sequence-to-one regressor.
- The shared CNN contains two Conv1d layers (64 channels, kernel size 3, stride 1, padding 1), ReLU activations, adaptive average pooling to 16 ordered temporal bins, Dropout(0.2), and a linear output layer.
- Replaced the baseline model ID `lstm` with `cnn` in the configuration, model registry, training objectives, main runner, ablation runner, and tests.
- Kept the two-branch DS-WQF method, FGSM construction, global-L2 parameter perturbation, optimizer, learning rate, batch size, early stopping, feature columns, target, sequence length, station, and fixed method parameters unchanged from the supplied project configuration.
- Aligned the training seed list with the previously specified ten-seed protocol: 1234, 42, 2024, 3407, 2025, 7, 21, 100, 2023, 2026. The uploaded YAML had only two training seeds despite its README specifying ten.
- Routed new experiment outputs to `outputs_cnn_10seeds/` so that prior LSTM results are not overwritten or accidentally combined with CNN results.
- Excluded old LSTM result files from the new CNN output package to prevent accidental pooling with CNN results.
