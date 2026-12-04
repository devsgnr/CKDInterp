from dataclasses import dataclass, field
from typing import Callable
from custom_bundlers.hybrid_bundler import HybridBundler
from torch import optim, manual_seed, load, tensor, Tensor, no_grad, float32, long
from torch.utils.data import TensorDataset, DataLoader
from captum.attr import IntegratedGradients

import numpy as np
import torch.nn as nn
import pandas as pd

import os
import json

@dataclass
class InterpretabilityPipeline:
    net_factory: Callable[[], nn.Module] = field(compare=False, repr=False)
    batch_size: int = field(default_factory=int, compare=False, repr=False)

    # Model & Other Variables
    model: HybridBundler = field(init=False, compare=False, repr=False)
    ig: IntegratedGradients = field(init=False, compare=False, repr=False)

    model_dir_path: str = field(init=False, compare=False, repr=False)
    model_path: str = field(init=False, compare=False, repr=False)

    dataset_dir_path: str = field(init=False, compare=False, repr=False)
    test_set_path: str = field(init=False, compare=False, repr=False)
    test_set_colums: list[str] = field(init=False, compare=False, repr=False)

    train_set_path: str = field(init=False, compare=False, repr=False)

    test_set: Tensor = field(init=False, compare=False, repr=False)
    x_tensors: DataLoader = field(init=False, compare=False, repr=False)
    predictions: list[int] = field(init=False, default_factory=list, compare=False, repr=False)

    feature_attribution: list[dict] = field(init=False, default_factory=list[dict], compare=False, repr=False)
    global_importance: list[dict] = field(init=False, default_factory=list[dict], compare=False, repr=False)
    

    def _model_factory(self, seed: int):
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
            verbose=False
        )

    def _ig_factory(self):
        self.ig = IntegratedGradients(self.model.model)

    def _load_model(self, i_th: int):
        self.model_dir_path = os.path.join("..", "model", self.model.model._get_name())
        self.model_path = os.path.join(self.model_dir_path, f"trained_model_{i_th}.pt")
        self.model.model.load_state_dict(load(self.model_path, weights_only=True))
        self.model.model.eval()

    def _open(self):
        self.dataset_dir_path = os.path.join("..", "..", "data", "processed")
        self.test_set_path = os.path.join(self.dataset_dir_path, "test_data.csv")

        test_set = pd.read_csv(self.test_set_path).drop(columns=['class'])

        self.test_set_colums = test_set.columns.to_list()
        self.test_set = tensor(np.array(test_set), dtype=float32, requires_grad=True)
        self.x_tensors = DataLoader(TensorDataset(self.test_set))

    def _get_predictions(self):
        self.predictions = []

        with no_grad():
            for _, (data,) in enumerate(self.x_tensors):
                output = self.model.model(data).to(float32)
                pred = output.argmax(dim=1, keepdim=True)
                self.predictions.extend(pred.cpu().numpy().flatten())

    def _run_feature_attr(self, i_th: int):
        self.train_set_path = os.path.join(self.dataset_dir_path, "train_data.csv")
        _train = pd.read_csv(self.test_set_path).drop(columns=['class'])
        _train_mean = tensor(_train.to_numpy(), dtype=float32).mean(dim=0, keepdim=True)
        _baseline = _train_mean.expand_as(self.test_set)

        _attr = self.ig.attribute(
            inputs=self.test_set,
            baselines=_baseline,
            n_steps=20,
            target=tensor(self.predictions, dtype=long)
        ).detach()

        model_info = {
            "model_name": self.model.model._get_name(), 
            "model_id": f"trained_model_{i_th}.pt"
        }

        def _to_pct_dict(values):
            pct = values.abs() / values.abs().sum() * 100
            return model_info | {
                col: np.round(float(v), 2) for col, v in zip(self.test_set_colums, pct)
            }

        # signed mean: does the feature support the predictions on average?
        self.feature_attribution.append(_to_pct_dict(_attr.mean(dim=0)))

        # global importance: how much does the model use the feature?
        self.global_importance.append(_to_pct_dict(_attr.abs().mean(dim=0)))
        

    def _save(self):
        base_path = os.path.join("..", "..", "data", "result", self.model.model._get_name())
        
        os.makedirs(os.path.join(base_path), exist_ok=True)
        
        with open(os.path.join(base_path, "attribution.json"), "w") as f:
            json.dump(self.feature_attribution, f, indent=4)
        with open(os.path.join(base_path, "global_importance.json"), "w") as f:
            json.dump(self.global_importance, f, indent=4)

    def run(self, num_of_runs: int):
        self._open()
        for i in range(num_of_runs):
            self._model_factory(42)
            self._load_model(i_th=i)
            self._ig_factory()
            self._get_predictions()
            self._run_feature_attr(i_th=i)
        self._save()
