## Hybrid Quantum Neural Networks with Feature Attribution for Explainable Risk Estimation of Chronic Kidney Disease

---

| Research project by:         |                                         |
| ---------------------------- | --------------------------------------- |
| Emmanuel Watila (B.Eng)      | University of Maiduguri, Borno, Nigeria |
| Peter Yusuf Dibal (Ph.D.)    | University of Maiduguri, Borno, Nigeria |
| Stephen Joseph Bassi (Ph.D.) | University of Maiduguri, Borno, Nigeria |

---

### Abstract

Chronic kidney disease (CKD) is a progressive loss of kidney function that often goes unnoticed until its later stages, so early and interpretable screening tools are valuable. We study a hybrid quantum-classical neural network for CKD prediction, asking both how well it performs and which clinical features it relies on. Using the UCI Chronic Kidney Disease dataset (13 features after imputation, feature selection and normalization, all fitted on the training split only), we compare three architectures that share the same classical front end (13 → 6 → 3): a **hybrid model** whose 3 → 1 stage is a 3-qubit variational circuit simulated under a FakeManilaV2 noise model; a **matched classical model** that replaces the circuit with a tanh network of the same shape; and an **ablated model** with no 3 → 1 stage. Across 10 independently seeded runs, all three reached comparable performance (≈99% accuracy, ≈98.5% CKD sensitivity), so the quantum layer did not improve predictive accuracy. Integrated Gradients, computed on all 120 test patients for every seed, showed that the models nonetheless use the features differently: the classical and ablated models rely most on hypertension, diabetes and red blood cells, while the hybrid model spreads importance more evenly and places more weight on kidney-function markers (specific gravity, albumin, serum creatinine) than on hypertension.

**Keywords:** Quantum neural networks, chronic kidney disease, disease prediction, model interpretability, feature attribution

---

### Training setup

All three models were trained from scratch using the same optimization hyperparameters, data partitioning, and random seeds (`42 + i`, for `i = 0–9`), with nothing shared between models. Each seed's trained model is saved separately and evaluated from disk.

| Parameter          | Value                              |
| ------------------ | ---------------------------------- |
| Loss function      | `nn.CrossEntropyLoss`              |
| Optimizer          | `optim.Adam`                       |
| Learning rate      | `0.03`                             |
| Batch size         | `16`                               |
| Epochs             | `20`                               |
| Train / test split | `80% / 20%` (280 train / 120 test) |
| Random seeds       | `42` to `51` (10 runs)             |

---

## Results

All models share the same classical front end (`13 → 6 → 3`, sigmoid) and a `Linear → 2` output head. They differ only in the stage between the two.

| Model                   | 3 → 1 stage                                                           |
| ----------------------- | --------------------------------------------------------------------- |
| HybridQuantumClassifier | 3-qubit circuit (ZZ feature map + RealAmplitudes), FakeManilaV2 noise |
| CKDClassifier           | Matched classical stand-in: tanh network `3 → 2 → 1`                  |
| BypassClassifier        | None (ablation): the 3 front-end outputs go straight to the head      |

### Predictive performance

Mean ± standard deviation over 10 seeds on the same train/test split (120 test patients: 75 CKD, 45 not CKD). CKD is the positive class.

| Metric        | Hybrid (quantum) | Classical (matched) | Bypass (ablation) |
| ------------- | ---------------- | ------------------- | ----------------- |
| Accuracy (%)  | 99.00 ± 0.53     | 98.83 ± 0.43        | 99.17 ± 0.00      |
| F1 score (%)  | 99.19 ± 0.43     | 99.06 ± 0.35        | 99.33 ± 0.00      |
| Precision (%) | 100.00 ± 0.00    | 99.73 ± 0.56        | 100.00 ± 0.00     |
| Recall (%)    | 98.40 ± 0.84     | 98.40 ± 0.56        | 98.67 ± 0.00      |
| ROC AUC (%)   | 99.68 ± 0.56     | 99.84 ± 0.03        | 99.85 ± 0.00      |
| Brier score   | 0.0102 ± 0.0055  | 0.0106 ± 0.0025     | 0.0087 ± 0.0009   |

- All three architectures perform comparably. The differences amount to 0–2 patients per run, so replacing the classical 3 → 1 stage with a quantum circuit, or removing that stage, does not change predictive performance.
- Almost all errors are missed CKD cases (false negatives). The classical model also produced one false positive in two of its ten runs.
- The hybrid model matches the ablated model (99.17% accuracy, 1 missed CKD patient) on 9 of 10 seeds. Its lower mean and higher variance come from a single seed (seed 42), which missed 3 CKD patients.
- The ablated model reaches the same decision boundary on every seed, so its classification metrics have zero variance. Its Brier score still varies.

### Feature attribution

Method: Integrated Gradients (Captum) on all 120 test patients, with a training-set mean baseline and 20 steps. Each patient is explained with respect to their predicted class. **Global importance** is the mean absolute attribution per feature, normalised to 100%. Values are mean ± standard deviation over the 10 seeds.

| Feature                     | Hybrid (%)   | Classical (%) | Bypass (%)   |
| --------------------------- | ------------ | ------------- | ------------ |
| Hypertension (htn)          | 7.15 ± 3.17  | 16.22 ± 1.15  | 14.27 ± 0.68 |
| Diabetes mellitus (dm)      | 11.51 ± 1.95 | 15.35 ± 1.01  | 14.58 ± 0.64 |
| Red blood cells (rbc)       | 12.47 ± 1.34 | 15.06 ± 0.69  | 14.07 ± 0.55 |
| Pus cell (pc)               | 7.50 ± 1.44  | 9.54 ± 0.42   | 9.01 ± 0.32  |
| Pedal edema (pe)            | 9.20 ± 0.86  | 8.24 ± 0.46   | 8.20 ± 0.33  |
| Albumin (al)                | 11.43 ± 1.94 | 7.94 ± 1.76   | 8.65 ± 0.94  |
| Specific gravity (sg)       | 11.55 ± 1.73 | 6.99 ± 0.95   | 8.73 ± 0.65  |
| Hemoglobin (hemo)           | 7.73 ± 1.23  | 5.47 ± 0.49   | 5.97 ± 0.39  |
| Packed cell volume (pcv)    | 7.07 ± 1.23  | 5.11 ± 0.54   | 5.36 ± 0.30  |
| Blood glucose random (bgr)  | 7.35 ± 0.95  | 4.82 ± 0.53   | 6.23 ± 0.32  |
| Serum creatinine (sc)       | 6.05 ± 1.05  | 3.85 ± 0.35   | 3.98 ± 0.20  |
| Red blood cell count (rbcc) | 0.55 ± 0.32  | 0.80 ± 0.30   | 0.41 ± 0.23  |
| Blood urea (bu)             | 0.44 ± 0.33  | 0.60 ± 0.24   | 0.54 ± 0.21  |

- **The hybrid model redistributes importance from comorbidity flags to renal and hematological markers.** Compared to the matched classical and ablated models, `HybridQuantumClassifier` lowers reliance on hypertension (`-9.07` and `-7.12` pp) and diabetes (`-3.84` and `-3.07` pp), reallocating attribution mass toward specific gravity (`+4.56` and `+2.82` pp), albumin (`+3.49` and `+2.78` pp), blood glucose (`+2.53` and `+1.12` pp), hemoglobin (`+2.26` and `+1.76` pp), and serum creatinine (`+2.20` and `+2.07` pp)—yielding a total absolute attribution shift of `35.91%` against the matched classical model and `26.80%` against the ablated model.
- **The classical and ablated models agree closely.** Both rank hypertension, diabetes and red blood cells highest (together about 43–47% of total importance), so adding a classical 3 → 1 bottleneck barely changes feature reliance.
- **The ablated model is more stable across seeds.** Its standard deviations are about half those of the classical model for most features.
- **Some patterns hold across all three models.** Red blood cell count and blood urea contribute least (under 1%) in every architecture.
- **Feature effects point the same way across patients.** Signed and absolute mean attributions differ by less than 0.5 percentage points for every feature.
