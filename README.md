![Graphical Abstract](./images/graphical_abstract.jpeg)

## Hybrid Quantum Neural Networks with Feature Attribution for Explainable Probability Estimation of Chronic Kidney Disease

| Research project by:    |                                         |
| ----------------------- | --------------------------------------- |
| Emmanuel Ismaila Watila | University of Maiduguri, Borno, Nigeria |
| Peter Yusuf Dibal       | University of Maiduguri, Borno, Nigeria |
| Stephen Joseph Bassi    | University of Maiduguri, Borno, Nigeria |

### Abstract

Chronic kidney disease (CKD) is a progressive loss of kidney function that in some settings often goes unnoticed until its later stages, so early and interpretable screening tools are valuable. We study a hybrid quantum-classical neural network for CKD prediction, asking both how well it performs and which clinical features it relies on. Using the UCI Chronic Kidney Disease dataset (13 features after imputation, feature selection and normalization, all fitted on the training split only), we compare three architectures that share the same classical front end (`13 → 6 → 3`): a **hybrid model** whose `3 → 1` stage is a 3-qubit variational circuit simulated under a `FakeManilaV2` noise model; a **matched classical model** that replaces the circuit with a `tanh` network of the same shape; and an **ablation model** with no `3 → 1` stage (`13 → 6 → 3 → 2`). Across 10 independently seeded runs, all three reached comparable performance near ceiling accuracy (`~99.0%`), so the quantum layer did not improve predictive accuracy. However, Integrated Gradients attribution on the held-out test set showed that the models nonetheless used the features differently: the classical and ablation models rely mostly on hypertension and diabetes, while the hybrid model redistributes importance across kidney-function and hematological markers.

**Keywords:** Quantum machine learning, quantum neural networks, chronic kidney disease, disease prediction, model interpretability, feature attribution

### Training & Preprocessing Setup

All three models were trained from scratch using identical optimization hyperparameters, leak-free preprocessing (MICE `ExtraTreesRegressor` imputation, Bergsma bias-corrected Cramér's V & Pearson correlation feature selection, and `MinMaxScaler [0, 1]` fit strictly on the training split), and random seeds (`42 + i`, for `i = 0–9`). Each seed's trained model is saved separately and evaluated from disk.

| Parameter          | Value                              |
| ------------------ | ---------------------------------- |
| Loss function      | `nn.CrossEntropyLoss`              |
| Optimizer          | `optim.Adam`                       |
| Learning rate      | `0.03`                             |
| Batch size         | `16`                               |
| Epochs             | `20`                               |
| Train / test split | `70% / 30%` (280 train / 120 test) |
| Random seeds       | `42` to `51` (10 runs)             |

## Results

All models share the same classical front end (`13 → 6 → 3`) and output unnormalized raw logits (`Linear → 2`), from which `P(CKD)` and `P(NOTCKD)` are obtained via Softmax.

| Model                     | Architecture / Quantum Stage                                                                                                                               |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `HybridQuantumClassifier` | `13 → 6 → 3` classical front-end + 3-qubit PQC (`ParametricGHZCircuit` + `ZZFeatureMap` + `RealAmplitudes`, 9 trainable params) under `FakeManilaV2` noise |
| `CKDClassifier`           | Matched classical stand-in: `13 → 6 → 3` + `Linear(3 → 1)` with `tanh` activation (4 trainable params)                                                     |
| `BypassClassifier`        | Ablation baseline: direct `13 → 6 → 3 → 2` MLP bypassing the `3 → 1` stage                                                                                 |

### Predictive Performance & Probability Calibration

Mean ± standard deviation over 10 independently seeded runs on the held-out test split (120 test patients: 75 `ckd`, 45 `notckd`).

| Metric        | HybridQuantum (`HybridQuantumClassifier`) | Matched Classical (`CKDClassifier`) | Ablation (`BypassClassifier`) |
| ------------- | ----------------------------------------- | ----------------------------------- | ----------------------------- |
| Accuracy (%)  | 99.00 ± 0.53                              | 98.83 ± 0.43                        | 99.17 ± 0.00                  |
| F1-Score (%)  | 99.19 ± 0.43                              | 99.06 ± 0.35                        | 99.33 ± 0.00                  |
| Precision (%) | 100.00 ± 0.00                             | 99.73 ± 0.56                        | 100.00 ± 0.00                 |
| Recall (%)    | 98.40 ± 0.84                              | 98.40 ± 0.56                        | 98.67 ± 0.00                  |
| ROC-AUC (%)   | 99.68 ± 0.56                              | 99.84 ± 0.03                        | 99.85 ± 0.00                  |
| Brier Score   | 0.0102 ± 0.0055                           | 0.0106 ± 0.0025                     | 0.0087 ± 0.0009               |
| ECE           | 0.0083 ± 0.0054                           | 0.0117 ± 0.0064                     | 0.0075 ± 0.0066               |

- **Comparable near-ceiling accuracy:** All three architectures achieve ~99% accuracy with well-calibrated probabilities (`ECE < 0.012`), confirming that replacing the classical `3 → 1` stage with a noisy 3-qubit circuit does not improve predictive accuracy on this small cross-sectional cohort.
- **Quantum circuit expressivity:** Under noiseless simulation, the 3-qubit circuit closely matches Haar-random expressibility ($D_{\text{KL}} = 0.014 \pm 0.002$ vs. Haar baseline $0.012 \pm 0.002$). Under `FakeManilaV2` noise, $D_{\text{KL}}$ increases to $0.711 \pm 0.004$, yet retains sufficient representational capacity to match classical classification accuracy.
- **Run-to-run stability:** `BypassClassifier` converges to the exact same discrete decision boundary across all 10 seeds (`±0.00` classification std), while exhibiting minor probability-level variation (`Brier ±0.0009`, `ECE ±0.0066`).

### Global Feature Attribution

Method: Integrated Gradients (`Captum`, `n_steps = 20`) computed against unnormalized raw logits for all 120 test patients using a feature-wise training-set mean baseline, targeting each patient's predicted class. **Global importance** is the mean absolute attribution per biomarker normalized to 100% across the 10 seeded checkpoints.

| Feature                       | HybridQuantum (%) | Matched Classical (%) | Ablation (%) | Shift vs. Classical (pp) | Shift vs. Ablation (pp) |
| ----------------------------- | ----------------- | --------------------- | ------------ | ------------------------ | ----------------------- |
| Red blood cells (`rbc`)       | 12.47 ± 1.34      | 15.06 ± 0.69          | 14.07 ± 0.55 | -2.59                    | -1.60                   |
| Specific gravity (`sg`)       | 11.55 ± 1.73      | 7.00 ± 0.95           | 8.74 ± 0.65  | +4.55                    | +2.81                   |
| Diabetes mellitus (`dm`)      | 11.51 ± 1.95      | 15.35 ± 1.01          | 14.58 ± 0.64 | -3.84                    | -3.07                   |
| Albumin (`al`)                | 11.43 ± 1.94      | 7.94 ± 1.76           | 8.65 ± 0.94  | +3.49                    | +2.78                   |
| Pedal edema (`pe`)            | 9.20 ± 0.87       | 8.24 ± 0.46           | 8.20 ± 0.33  | +0.96                    | +1.00                   |
| Hemoglobin (`hemo`)           | 7.73 ± 1.23       | 5.47 ± 0.49           | 5.97 ± 0.39  | +2.26                    | +1.76                   |
| Pus cell (`pc`)               | 7.50 ± 1.44       | 9.53 ± 0.42           | 9.01 ± 0.32  | -2.03                    | -1.51                   |
| Blood glucose random (`bgr`)  | 7.35 ± 0.95       | 4.82 ± 0.53           | 6.24 ± 0.32  | +2.53                    | +1.11                   |
| Hypertension (`htn`)          | 7.15 ± 3.17       | 16.22 ± 1.15          | 14.27 ± 0.68 | -9.07                    | -7.12                   |
| Packed cell volume (`pcv`)    | 7.07 ± 1.23       | 5.12 ± 0.53           | 5.36 ± 0.30  | +1.95                    | +1.71                   |
| Serum creatinine (`sc`)       | 6.05 ± 1.05       | 3.85 ± 0.35           | 3.98 ± 0.20  | +2.20                    | +2.07                   |
| Red blood cell count (`rbcc`) | 0.55 ± 0.32       | 0.80 ± 0.30           | 0.41 ± 0.23  | -0.25                    | +0.14                   |
| Blood urea (`bu`)             | 0.44 ± 0.33       | 0.61 ± 0.24           | 0.54 ± 0.21  | -0.17                    | -0.10                   |

- **Systematic attribution redistribution:** Compared to both classical baselines, `HybridQuantumClassifier` reduces reliance on broad comorbidity flags (`htn` by `-9.07` and `-7.12` pp; `dm` by `-3.84` and `-3.07` pp) and redistributes attribution mass toward renal and hematological markers (`sg`, `al`, `bgr`, `hemo`, `sc`, `pcv`), producing a Total Variation Distance ($\text{TVD} = \frac{1}{2}\sum_i |\Delta_i|$) shift of **`17.95%`** against `CKDClassifier` ($\sum_i |\Delta_i| = 35.89\%$) and **`13.39%`** against `BypassClassifier` ($\sum_i |\Delta_i| = 26.78\%$).
