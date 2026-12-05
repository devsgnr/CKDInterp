from dataclasses import dataclass, field
from typing import cast, Callable
from torch import Tensor, tensor, float32, long, nn, optim, manual_seed
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, roc_auc_score, brier_score_loss

from custom_bundlers.hybrid_bundler import HybridBundler

import os
import pandas as pd
import json

@dataclass
class TrainingPipeline:
    net_factory: Callable[[], nn.Module] = field(compare=False, repr=False)
    batch_size: int = field(compare=False, repr=False)
    verbose: bool = field(default=False, compare=False, repr=False)

    model: HybridBundler = field(init=False, compare=False, repr=False)

    # Train & Test Data
    x_train: Tensor = field(init=False, default_factory=Tensor, compare=False, repr=False)
    x_test: Tensor = field(init=False, default_factory=Tensor, compare=False, repr=False)
    y_train: Tensor = field(init=False, default_factory=Tensor, compare=False, repr=False)
    y_test: Tensor = field(init=False, default_factory=Tensor, compare=False, repr=False)

    # Non-Init
    metrics: list[dict] = field(init=False, default_factory=list[dict], compare=False, repr=False)
    classification_reports: list[dict] = field(init=False, default_factory=list[dict], compare=False, repr=False)
    probabilities: list[dict] = field(init=False, default_factory=list, compare=False, repr=False)


    def _model_factory(self, seed: int):
        """
        ### Model Factory `_model_factory`

        Create a new nth model used for training (fitting) with a difference at each `i`
        """
        manual_seed(seed)
        net = self.net_factory()
        self.model = HybridBundler(
            net,
            loss_fn=nn.CrossEntropyLoss,
            optim=optim.Adam,
            batch_size=self.batch_size,
            epochs=20,
            lr=0.03,
            seed=seed,
            verbose=self.verbose
        )

    def _open(self):
        """
        ### Open Method `_open`
        
        Open the train and test dataset and prepare them for fitting the model, and then for 
        running prediction on test set.
        """
        # We read in the already imputed and encoded dataset
        data_path = os.path.join("..", "..", "data", "processed")

        train_set_path = os.path.join(data_path, "train_data.csv")
        test_set_path = os.path.join(data_path, "test_data.csv")

        train_df = pd.read_csv(train_set_path, index_col=False)
        test_df = pd.read_csv(test_set_path, index_col=False)

        # Split train data into X(features) and y(label)
        x_train, y_train = train_df.drop(columns=['class']), train_df.iloc[:, -1]
        x_test, y_test = test_df.drop(columns=['class']), test_df.iloc[:, -1]

        # Next, we convert each of the splits in Tensors
        self.x_train = tensor(x_train.values, dtype=float32)
        self.y_train = tensor(y_train.values, dtype=long)

        self.x_test = tensor(x_test.values, dtype=float32)
        self.y_test = tensor(y_test.values, dtype=long)

    
    def _fit(self, i_th: int):
        """
        ### Fit Method `_fit`
        
        Fit the nth model on the x_train and y_train data
        """
        self.model.fit(self.x_train, self.y_train, i_th=i_th)

    
    def _generate_metric(self, i_th: int):
        """
        ### Generate Metric Method `_generate_metric`
        
        Generate evaluation metric and classification reports for analysis on model performance
        later on using the AnalysisPipeline
        """
        # Seperate Predictions & Ground Truths
        predictions = self.model.predict(self.x_test, i_th=i_th)
        ground_truth = self.y_test

        # Convert to Numpy Arrays
        predictions = predictions.cpu().numpy()
        ground_truth = ground_truth.cpu().numpy()

        # Probabilities & is_ckd for measure AUC & Brier
        p_ckd = self.model.probabilities
        is_ckd = (ground_truth == 0).astype(int)
        

        # Compute Metrics & Append
        metric = {
            "id": i_th,
            "model_name": self.model.model._get_name(),
            "accuracy": accuracy_score(ground_truth, predictions) * 100,
            "f1_score": f1_score(ground_truth, predictions, pos_label=0) * 100,
            "precision": precision_score(ground_truth, predictions, pos_label=0) * 100,
            "recall": recall_score(ground_truth, predictions, pos_label=0) * 100,
            "auc": roc_auc_score(is_ckd, p_ckd) * 100,
            "brier": brier_score_loss(is_ckd, p_ckd),
        }

        report = classification_report(
            ground_truth, 
            predictions, 
            zero_division=0, 
            digits=3, 
            output_dict=True
        )

        self.metrics.append(metric)
        self.classification_reports.append({"id": i_th, "model_name": self.model.model._get_name()} | cast(dict, report))
        self.probabilities.append({"id": i_th, "p_ckd": p_ckd, "y_true": ground_truth.tolist()})


    def _save(self):
        """
        # Save Method `_save`

        Used to dump the processed metrics and classification reports in a JSON file with proper
        identation. A summary (or mean) of all nth runs.
        """
        base_path = os.path.join("..", "..", "data", "result", self.model.model._get_name())

        os.makedirs(os.path.join(base_path), exist_ok=True)

        with open(os.path.join(base_path, "metrics.json"), "w") as f:
            json.dump(self.metrics, f, indent=4)
        with open(os.path.join(base_path, "classification_reports.json"), "w") as f:
            json.dump(self.classification_reports, f, indent=4)
        with open(os.path.join(base_path, "probabilities.json"), "w") as f:
            json.dump(self.probabilities, f, indent=4)


    def run(self, num_of_runs: int):
        """
        ### Run Method `run`
        
        Run the entire training pipeline, fitting nth models and saving them for evaluation
        """
        # Open Dataset
        self._open()
        # Run Training
        for i in range(num_of_runs):
            self._model_factory(seed=42 + i)
            self._fit(i_th=i)
       

    def evaluate(self, num_of_runs: int):
        """
        ### Evaluate Method `evaluate`
    
        Run the evaluation only on the already trained models, this was added to just run evaluation
        after a mistake was discovered in a method's implementation that didn't require retraining
        """
        # Clear entries to prevent duplicates.
        self.metrics, self.classification_reports, self.probabilities = [], [], []
        self._open()
        for i in range(num_of_runs):
            self._model_factory(seed=42 + i)
            self._generate_metric(i_th=i)
        # Save the Metric & Report as JSON
        self._save()