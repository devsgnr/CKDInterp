from dataclasses import dataclass, field

import json
import os
import numpy as np

from utilities.calibration import plot

@dataclass
class AnalysisPipeline:
    model_name: str = field(default_factory=str, compare=False, repr=False)

    # Default Path
    path = os.path.join("..", "..", "data", "result")
    image_path = os.path.join("..", "..", "..", "images")

    # Information Variable
    metrics: list[dict] = field(init=False, default_factory=list[dict], compare=False, repr=False)
    reports: list[dict] = field(init=False, default_factory=list[dict], compare=False, repr=False)
    attributions: list[dict] = field(init=False, default_factory=list[dict], compare=False, repr=False)
    global_importance: list[dict] = field(init=False, default_factory=list[dict], compare=False, repr=False)
    probabilities: list[dict] = field(init=False, default_factory=list[dict], compare=False, repr=False)

    metrics_summary: dict[str, dict] = field(init=False, default_factory=dict[str,dict], compare=False, repr=False)
    reports_summary: dict[str, dict] = field(init=False, default_factory=dict[str,dict], compare=False, repr=False)
    attr_summary: dict[str, dict] = field(init=False, default_factory=dict[str,dict], compare=False, repr=False)
    global_imp_summary: dict[str, dict] = field(init=False, default_factory=dict[str,dict], compare=False, repr=False)
    prob_summary: dict[str, dict] = field(init=False, default_factory=dict[str,dict], compare=False, repr=False)

    prob_runs: list = field(init=False, default_factory=list, compare=False, repr=False)

    def _open(self):
        """
        ### Open Method `_open`
        
        Opens the JSON dump for the specified model's metrics, and move
        """
        self.metrics = json.load(open(os.path.join(self.path, self.model_name, "metrics.json")))
        self.reports = json.load(open(os.path.join(self.path, self.model_name, "classification_reports.json")))
        self.attributions = json.load(open(os.path.join(self.path, self.model_name, "attribution.json")))
        self.global_importance = json.load(open(os.path.join(self.path, self.model_name, "global_importance.json")))
        self.probabilities = json.load(open(os.path.join(self.path, self.model_name, "probabilities.json")))

    def _mean_metrics(self):
        """
        ### Mean of Metrics `_mean_metrics`
        
        Calculate the means of the metrics for the specified model and standard deviation for
        each metric in the dictionary
        """
        for key in self.metrics[0]:
            # Skip id and model_name
            if key == "id" or key == "model_name": continue
            # Collect values and run mean and std calculations
            values = [run[key] for run in self.metrics]

            # Exception for Brier Score
            dp = 4 if key == "brier" else 2

            self.metrics_summary[key] = {
                "model_name": self.model_name,
                "mean": float(np.round(np.mean(values), dp)),
                "std": float(np.round(np.std(values, ddof=1), dp)),
            }

    def _mean_attribution(self):
        """
        ### Mean Attribution Method `_mean_attribution`

        Calculates the means of the attributions and global importance of the specified model
        attribution and global importance
        """
        for key in self.attributions[0]:
            if key == "model_id" or key == "model_name": continue

            values = [run[key] for run in self.attributions]

            self.attr_summary[key] = {
                "model_name": self.model_name,
                "mean": float(np.round(np.mean(values), 2)),
                "std": float(np.round(np.std(values, ddof=1), 2))
            }

        for key in self.global_importance[0]:
            if key == "model_id" or key == "model_name": continue
        
            values = [run[key] for run in self.global_importance]
        
            self.global_imp_summary[key] = {
                "model_name": self.model_name,
                "mean": float(np.round(np.mean(values), 2)),
                "std": float(np.round(np.std(values, ddof=1), 2))
            }
    
    def _mean_reports(self):
        """
        ### Mean of Classification Reports `_mean_reports`
        
        Calculate the means of the reports for the specified model and standard deviation for
        each report in the dictionary
        """
        for key in self.reports[0]:
            # Skip id and model_name
            if key == "id" or key == "model_name": continue

            # Scalar entries (e.g. accuracy)
            if not isinstance(self.reports[0][key], dict):
                values = [run[key] * 100 for run in self.reports]
                self.reports_summary[key] = {
                    "model_name": self.model_name,
                    "mean": float(np.round(np.mean(values), 2)),
                    "std": float(np.round(np.std(values, ddof=1), 4)),
                }
                continue

            # Nested entries (classes "0", "1", "macro avg", "weighted avg")
            self.reports_summary[key] = {"model_name": self.model_name}
            for metric in self.reports[0][key]:
                values = [run[key][metric] for run in self.reports]

                # Support is a fixed count, not a score, so keep it as-is
                if metric == "support":
                    self.reports_summary[key][metric] = int(values[0])
                    continue

                self.reports_summary[key][metric] = {
                    "mean": float(np.round(np.mean(values) * 100, 2)),
                    "std": float(np.round(np.std(values, ddof=1), 4)),
                }

    def _calibration_check(self):
        """
        ### Calibration Check `_calibration_check`
        
        Performs a calibration check for the three CKD models.
        Reads probabilities.json (written by TrainingPipeline.evaluate) and reports:
          - ECE (expected calibration error) per run, as mean +/- SD over runs
          - Brier score recomputed from the same file (should match metrics.json)
          - a pooled reliability diagram (calibration.pdf)
        """
        PROB_BINS = 5
        PROB_EDGES = np.linspace(0, 1, PROB_BINS + 1)

        for r in self.probabilities:
            p = np.asarray(r["p_ckd"], dtype=float).ravel()
            y = (np.asarray(r["y_true"]) == 0).astype(int)  # CKD is class 0
            self.prob_runs.append((p, y))

        summary = plot(self.model_name, self.prob_runs, PROB_EDGES, PROB_BINS, self.image_path)
        self.prob_summary = summary
        

    def _save_summary(self):
        """
        ### Save Metrics Summary `_save_metrics_summary`
        
        Save the summary as a JSON file in the same result folder for each model
        """
        with open(os.path.join(self.path, self.model_name, "metrics_summary.json"), "w") as f:
            json.dump(self.metrics_summary, f, indent=4)
        with open(os.path.join(self.path, self.model_name, "reports_summary.json"), "w") as f:
            json.dump(self.reports_summary, f, indent=4)
        with open(os.path.join(self.path, self.model_name, "attr_summary.json"), "w") as f:
            json.dump(self.attr_summary, f, indent=4)
        with open(os.path.join(self.path, self.model_name, "global_imp_summary.json"), "w") as f:
            json.dump(self.global_imp_summary, f, indent=4)
        with open(os.path.join(self.path, self.model_name, "prob_summary.json"), "w") as f:
            json.dump(self.prob_summary, f, indent=4)

    def run(self):
        """
        ### Run Method `run`
        
        Runs the entire pipeline
        """
        self._open()
        self._mean_metrics()
        self._mean_reports()
        self._mean_attribution()
        self._calibration_check()
        self._save_summary()