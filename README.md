## Hybrid Quantum Neural Networks with Feature Attribution for Explainable Risk Estimation of Chronic Kidney Disease

---

| Research project by:         |                                         |
| ---------------------------- | --------------------------------------- |
| Emmanuel Watila (B.Eng)      | University of Maiduguri, Borno, Nigeria |
| Peter Yusuf Dibal (Ph.D.)    | University of Maiduguri, Borno, Nigeria |
| Stephen Joseph Bassi (Ph.D.) | University of Maiduguri, Borno, Nigeria |

---

### Abstract

Chronic kidney disease (CKD) is a progressive loss of kidney function that often goes unnoticed until its later stages, so early and interpretable screening tools are valuable. We study a hybrid quantum-classical neural network for CKD prediction, asking both how well it performs and which clinical features it relies on. Using the UCI Chronic Kidney Disease dataset (13 features after imputation, feature selection and normalization), we compare three architectures that share the same classical front end (13 → 6 → 3): a **hybrid model** whose 3 → 1 stage is a 3-qubit variational circuit simulated under a FakeManilaV2 noise model; a **matched classical model** that replaces the circuit with a tanh network of the same shape; and an **ablated model** with no 3 → 1 stage. Across 10 independently seeded runs, all three reached comparable performance (98.8–99.2% accuracy, 98.4–98.7% CKD sensitivity, 99.7–100% precision), so the quantum layer did not improve predictive accuracy. Integrated Gradients on all 120 test patients showed that the models nonetheless use the features differently: the classical and ablated models rely most on hypertension and diabetes, while the hybrid model spreads importance more evenly and places more weight on kidney-function markers (albumin, specific gravity, serum creatinine) than on hypertension.

**Keywords:** Quantum neural networks, chronic kidney disease, disease prediction, model interpretability, feature attribution

---

## Results

All models share the same classical front end (`13 → 6 → 3`, sigmoid) and a `Linear → 2` output head. They differ only in the stage between the two.

| Model                   | 3 → 1 stage                                                           |
| ----------------------- | --------------------------------------------------------------------- |
| HybridQuantumClassifier | 3-qubit circuit (ZZ feature map + RealAmplitudes), FakeManilaV2 noise |
| CKDClassifier           | Matched classical stand-in: tanh network `3 → 2 → 1`                  |
| BypassClassifier        | None (ablation): the 3 front-end outputs go straight to the head      |

Each model was trained from scratch, with nothing shared between models.

### Predictive performance

Mean ± standard deviation over 10 independently seeded runs on the same train/test split (120 test patients). CKD is the positive class.

| Metric        | Hybrid (quantum) | Classical (matched) | Bypass (ablation) |
| ------------- | ---------------- | ------------------- | ----------------- |
| Accuracy (%)  | 99.00 ± 0.53     | 98.83 ± 0.43        | 99.17 ± 0.00      |
| F1 score (%)  | 99.19 ± 0.43     | 99.06 ± 0.35        | 99.33 ± 0.00      |
| Precision (%) | 100.00 ± 0.00    | 99.73 ± 0.56        | 100.00 ± 0.00     |
| Recall (%)    | 98.40 ± 0.84     | 98.40 ± 0.56        | 98.67 ± 0.00      |
| ROC AUC (%)   | 99.68 ± 0.50     | 99.84 ± 0.03        | 99.85 ± 0.00      |
| Brier score   | 0.0098 ± 0.0043  | 0.0106 ± 0.0025     | 0.0087 ± 0.0009   |

- The three architectures perform comparably. The differences amount to 0–2 patients per run.
- Almost all errors are missed CKD cases (false negatives). The classical model also produced one false positive in two of its ten runs.
- Replacing the classical 3 → 1 stage with a quantum circuit, or removing the stage entirely, does not change predictive performance.

### Feature attribution

Method: Integrated Gradients (Captum) on all 120 test patients, with a training-set mean baseline and 20 steps. Each patient is explained with respect to their predicted class. **Global importance** is the mean absolute attribution per feature, normalised to 100%. All three models are from the same run (run 10), a typical run for each architecture (99.17% accuracy).

| Feature                     | Hybrid (%) | Classical (%) | Bypass (%) |
| --------------------------- | ---------- | ------------- | ---------- |
| Diabetes mellitus (dm)      | 13.35      | 15.49         | 14.45      |
| Specific gravity (sg)       | 11.63      | 8.40          | 9.08       |
| Albumin (al)                | 10.89      | 6.03          | 9.95       |
| Red blood cells (rbc)       | 10.26      | 11.80         | 10.66      |
| Pus cell (pc)               | 9.34       | 10.54         | 9.72       |
| Pedal edema (pe)            | 8.91       | 7.75          | 7.58       |
| Packed cell volume (pcv)    | 7.47       | 5.97          | 5.58       |
| Hypertension (htn)          | 7.36       | 17.67         | 16.13      |
| Hemoglobin (hemo)           | 7.26       | 6.68          | 6.14       |
| Serum creatinine (sc)       | 7.06       | 4.24          | 4.77       |
| Blood glucose random (bgr)  | 5.74       | 3.64          | 4.53       |
| Red blood cell count (rbcc) | 0.61       | 1.35          | 0.82       |
| Blood urea (bu)             | 0.14       | 0.44          | 0.58       |

- **The classical and ablated models agree closely.** Both rank hypertension and diabetes highest, so adding a classical 3 → 1 bottleneck barely changes feature reliance.
- **The hybrid model relies on features differently.** Hypertension falls from about 16–18% to 7.4%, and albumin, specific gravity and serum creatinine gain weight. Importance is also spread more evenly: the top four features account for about 46% in the hybrid model, compared with 55% (classical) and 51% (bypass).
- **Some patterns hold in every model.** Red blood cell count and blood urea contribute least, and red blood cells, pus cell and pedal edema have similar importance across all three.
- **Feature effects point the same way across patients.** Signed and absolute mean attributions differ by at most 0.15 percentage points for the classical model and 0.4 for the hybrid model.
