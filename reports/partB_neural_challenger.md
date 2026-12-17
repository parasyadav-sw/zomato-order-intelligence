# Part B Stage 3 — Neural-Network Challenger (`CancelMLP`)

## 1. Architecture and Parameter Count Verification

- **Architecture**: Input (`36` preprocessed Stage 2 features) -> `Linear(36, 64)` -> `BatchNorm1d(64)` -> `ReLU` -> `Linear(64, 32)` -> `BatchNorm1d(32)` -> `ReLU` -> `Linear(32, 1)` (raw logit output; no BatchNorm or ReLU after output layer).
- **Initialisation**: All `nn.Linear` weights use He (`kaiming_normal_`, `nonlinearity="relu"`) with zero biases.
- **Parameter count verification**:
  - Formula: $(36 \times 64 + 64) + (2 \times 64) + (64 \times 32 + 32) + (2 \times 32) + (32 \times 1 + 1) = 4673$
  - `sum(p.numel() for p in model.parameters())` = **4673** (asserted equal).

## 2. Training Loop, Scheduler, and Early Stopping

- **Validation split**: Stratified 80/20 split of `data/train.csv` (seed 42; `7654` train, `1914` validation).
- **Loss & optimiser**: `BCEWithLogitsLoss(pos_weight=14.28)` with `Adam(lr=1e-3)` and mini-batch `DataLoader(batch_size=256, shuffle=True)`.
- **Scheduler & stopping**: `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` on validation PR-AUC; early stopping with `patience=8` and `max_epochs=60`.
- **Best checkpoint**: Epoch **7** (validation PR-AUC = `0.2648`), stopped after epoch **15**, saved to `models/cancel_mlp.pt`.
- **Checkpoint reload verification**: Reloaded `state_dict` into a fresh `CancelMLP(36)`; maximum absolute validation logit difference = `0.000e+00` (asserted `< 1e-6`).

### Per-Epoch Training Log

| Epoch | Train Loss | Val PR-AUC | Learning Rate |
| --- | --- | --- | --- |
| 1 | 1.2886 | 0.1715 | 0.001 |
| 2 | 1.1492 | 0.2052 | 0.001 |
| 3 | 1.0921 | 0.2266 | 0.001 |
| 4 | 1.0573 | 0.2403 | 0.001 |
| 5 | 1.0278 | 0.2474 | 0.001 |
| 6 | 1.0061 | 0.2591 | 0.001 |
| 7 | 0.9861 | 0.2648 | 0.001 |
| 8 | 0.9693 | 0.2605 | 0.001 |
| 9 | 0.9504 | 0.2590 | 0.001 |
| 10 | 0.9373 | 0.2612 | 0.001 |
| 11 | 0.9307 | 0.2607 | 0.001 |
| 12 | 0.9103 | 0.2542 | 0.0005 |
| 13 | 0.8975 | 0.2587 | 0.0005 |
| 14 | 0.8925 | 0.2573 | 0.0005 |
| 15 | 0.8886 | 0.2627 | 0.0005 |

## 3. Held-Out Test Comparison and Serving Recommendation

Using the same Stage 2 cost-minimisation rule (thresholds `0.05..0.95` evaluated on validation predictions, INR 120 FN / INR 15 FP), the MLP threshold is `0.54` (validation cost INR 5329.15/1,000) compared against Stage 2's OOF threshold `0.12`.

| Model | Test PR-AUC | Recall | Precision | Cost (INR / 1,000) |
| --- | --- | --- | --- | --- |
| Stage 2 Best ((a) LogisticRegression (default), thr=0.12) | 0.3420 | 0.5669 | 0.2507 | 5079.4314 |
| Stage 3 PyTorch MLP (thr=0.54) | 0.3167 | 0.6561 | 0.1734 | 5788.0435 |

### Recommendation

Deploy the **Stage 2 (a) LogisticRegression (default)** rather than the PyTorch MLP. On the identical held-out test set, the Stage 2 model delivers higher Precision-Recall AUC (0.3420 vs 0.3167) and lower expected business cost (INR 5079.43 vs INR 5788.04 per 1,000 orders) at comparable recall (0.5669 vs 0.6561). Beyond accuracy and operating cost, the tree/linear pipeline handles missing inputs natively inside scikit-learn, provides exact per-order SHAP or coefficient attributions for operations managers, and incurs lower CPU serving overhead without a PyTorch runtime dependency in the cancellation endpoint.
