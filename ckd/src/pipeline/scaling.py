from dataclasses import dataclass, field
from pandas import DataFrame, Series
from sklearn.preprocessing import MinMaxScaler

import os
import joblib

@dataclass
class ScalingPipeline:
    x_train: DataFrame = field(default_factory=DataFrame, compare=False)
    x_test: DataFrame = field(default_factory=DataFrame, compare=False)
    y_train: Series = field(default_factory=Series, compare=False)
    y_test: Series = field(default_factory=Series, compare=False)

    # Combined
    x: DataFrame = field(init=False, default_factory=DataFrame, compare=False)
    y: DataFrame = field(init=False, default_factory=DataFrame, compare=False)

    def _scaler(self) -> MinMaxScaler:
        """
        ### Scaler Method `_scaler`
        
        This method initializes and returns a MinMaxScaler object with a feature range of (0, 1). The MinMaxScaler 
        scales each feature to a given range, which is useful for algorithms that are sensitive to the scale of input data. 
        """
        scaler = MinMaxScaler(feature_range=(0, 1));
        scaler.set_output(transform="pandas")
        return scaler

    def _scale(self):
        """
        ### Scale Method `_scale`
        
        This method applies the MinMaxScaler to the input features and returns the
        scaled features along with the target variable.
        """
        # Initialize the scaler & fit it to the features
        scaler = self._scaler()

        self.x_train = DataFrame(
            scaler.fit_transform(self.x_train),
            columns=self.x_train.columns,
            index=self.x_train.index,
        )

        self.x_test = DataFrame(
            scaler.transform(self.x_test),
            columns=self.x_test.columns,
            index=self.x_test.index,
        )

        # Save the fitted scaler to a pickle file for future use
        os.makedirs(os.path.join("..", "model"), exist_ok=True)
        scaler_path = os.path.join("..", "model", "scaler.pkl")
        joblib.dump(scaler, scaler_path)

    def _save_split(self):
        """
        ### Save Split Method `_save_split`
        
        This method saves the training and testing splits to CSV files.
        """
        os.makedirs(os.path.join("..", "..", "data", "processed"), exist_ok=True)
        base_path = os.path.join("..", "..", "data", "processed")

        train_split = self.x_train.join(self.y_train)
        test_split = self.x_test.join(self.y_test)

        train_split.to_csv(os.path.join(base_path, "train_data.csv"), index=False)
        test_split.to_csv(os.path.join(base_path, "test_data.csv"), index=False)

    def transform(self):
        """
        ### Transform Method `transform`
        
        This method applies scaling, splits the data, and saves the results.
        """
        self._scale()
        self._save_split()
        return self.x_train, self.x_test, self.y_train, self.y_test