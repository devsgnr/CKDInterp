from dataclasses import dataclass, field
from pandas import DataFrame, Series, read_csv, concat
from category_encoders import OrdinalEncoder
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import IterativeImputer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split

import numpy as np

@dataclass
class ImputationPipeline:
    path: str

    # Local Variables (not part of the constructor)
    df: DataFrame = field(init=False, default_factory=DataFrame, compare=False)
    x: DataFrame = field(init=False, default_factory=DataFrame, compare=False)
    y: DataFrame = field(init=False, default_factory=DataFrame, compare=False)

    # Split Variables
    x_train: DataFrame = field(init=False, default_factory=DataFrame, compare=False)
    x_test: DataFrame = field(init=False, default_factory=DataFrame, compare=False)
    y_train: Series = field(init=False, default_factory=Series, compare=False)
    y_test: Series = field(init=False, default_factory=Series, compare=False)

    # Information Variables
    numerical_columns: list[str] = field(init=False, default_factory=list, compare=False)
    nominal_columns: list[str] = field(init=False, default_factory=list, compare=False)
    target_column: str = field(init=False, default='class', compare=False)
    missing: DataFrame = field(init=False, default_factory=DataFrame, compare=False)

    # Encoder Config
    encoder_config: list[dict] = field(
        init=False, 
        default_factory= lambda: [
            {"col": "htn", "mapping": {"no": 0, "yes": 1}},
            {"col": "dm", "mapping": {"no": 0, "yes": 1}},
            {"col": "cad", "mapping": {"no": 0, "yes": 1}},
            {"col": "pe", "mapping": {"no": 0, "yes": 1}},
            {"col": "ane", "mapping": {"no": 0, "yes": 1}},
            {"col": "appet", "mapping": {"poor": 0, "good": 1}},
            {"col": "pc", "mapping": {"normal": 0, "abnormal": 1}},
            {"col": "pcc", "mapping": {"present":  1, "notpresent": 0}},
            {"col": "ba", "mapping": {"present":  1, "notpresent": 0}},
            {"col": "rbc", "mapping": {"normal": 0, "abnormal": 1}},
        ], 
        compare=False
    )

    # Imputer Method
    def _imputer(self) -> IterativeImputer:
        return IterativeImputer(
            estimator=ExtraTreesRegressor(
                n_estimators=100,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1,
            ),
            max_iter=6,
            min_value=0,
            random_state=42, 
            verbose=0,
        )

    def _open(self):
        """
        ### Open Method `_open`
        
        This method reads the dataset from the provided path and separates it into features (x) 
        and target variable (y). It also calculates the count and percentage of missing values 
        for each feature and stores this information in a DataFrame called `self.missing`. Raises 
        a ValueError if the path is not provided.
        """
        if not self.path:
            raise ValueError("Path to the dataset is not provided.")
        
        self.df = read_csv(self.path)
        self.x = self.df.drop(columns=['id', self.target_column])
        self.y = self.df[[self.target_column]]

        missing_count = self.x.isnull().sum()
        total_rows = len(self.x)
        missing_percentage = (missing_count / total_rows) * 100
        total_missing_cells = self.x.isnull().sum().sum()

        self.missing = DataFrame(
            {
                "Missing Count": missing_count,
                "Percentage (%)": missing_percentage.round(2),
                "Missingness (%)": (self.x.isnull().sum() / total_missing_cells) * 100
            }
        )

    
    @property
    def missing_info(self):
        """
        ### Property Method `missing_info`
        
        This property method provides access to the missing information of the dataset. It returns a DataFrame 
        containing the count and percentage of missing values for each feature. If the missing information is 
        not available, it raises a ValueError that the missing information is not available run the 'transform' 
        method first.
        """
        if self.missing.empty:
            raise ValueError("Missing information is not available. Please run the 'transform' method first.")
        return self.missing

    
    def _encoding(self):
        """
        ### Encoding Method `_encoding`
        
        This method encodes the nominal features in the dataset using the `OrdinalEncoder` from the `category_encoders` library. 
        It handles unknown categories by returning NaN values. The method also encodes the target variable using `LabelEncoder` 
        from `sklearn.preprocessing`. After encoding, it concatenates the numeric and encoded nominal features into a single 
        DataFrame for further processing.
        """
        numeric_columns_df = self.x.select_dtypes(include=['number'])
        nominal_columns_df = self.x.select_dtypes(exclude=['number'])
        target = self.y

        self.numerical_columns = numeric_columns_df.columns.tolist()
        self.nominal_columns = nominal_columns_df.columns.tolist()

        ordinal_encoders = OrdinalEncoder(
            cols=self.nominal_columns, 
            handle_unknown='return_nan', 
            mapping=self.encoder_config
        )

        # Replace with encoded values
        encoded_nominal = ordinal_encoders.fit_transform(nominal_columns_df)
        encoded_nominal_df = DataFrame(
            encoded_nominal,
            columns=self.nominal_columns
        ).replace(-1, np.nan)

        # Concatenate numeric and encoded nominal columns
        self.x = concat([numeric_columns_df, encoded_nominal_df], axis=1)

        # Replace target values with encoded values
        label_encoder = LabelEncoder()
        
        encoded_y = np.asarray(label_encoder.fit_transform(target.values.ravel()))
        self.y = DataFrame(encoded_y, columns=[self.target_column])

    def _imputation(self):
        """
        ### Imputation Method `_imputation`
        
        This method performs imputation on the dataset using the `IterativeImputer` from `sklearn.impute`. 
        It fits the imputer to the feature set and transforms it, filling in missing values based on the 
        iterative imputation strategy. The imputed feature set is then stored back in the `self.x` attribute 
        as a DataFrame with the original column names.
        """
        imputer = self._imputer()
        imputer.fit(self.x_train)

        self.x_train = DataFrame(
            imputer.transform(self.x_train),
            columns=self.x_train.columns,
            index=self.x_train.index,
        )

        self.x_test = DataFrame(
            imputer.transform(self.x_test),
            columns=self.x_test.columns,
            index=self.x_test.index,
        )

        self.x_train[self.nominal_columns] = self.x_train[self.nominal_columns].round()
        self.x_test[self.nominal_columns] = self.x_test[self.nominal_columns].round()

    
    def _split(self):
        """
        ### Split Method `_split`
        
        This method splits the dataset into training and testing sets using the `train_test_split` 
        function from `sklearn.model_selection`. It uses 70% of the data for training and 30% for 
        testing, with a fixed random state for reproducibility. The resulting training and testing 
        sets are stored in the respective attributes: `self.x_train`, `self.x_test`, `self.y_train`, 
        and `self.y_test`.
        """
        # Split the data into training and testing sets
        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(
            self.x, self.y, train_size=0.7, random_state=42, stratify=self.y
        )

        self.y_train = self.y_train[self.target_column]
        self.y_test = self.y_test[self.target_column]

    def transform(self):
        """
        ### Transform Method `transform`
        
        This method orchestrates the entire imputation pipeline. It sequentially calls the `_open`, 
        `_encoding`, `_imputation`, and `_split` methods to process the dataset. After completing 
        these steps, it returns the training and testing sets for both features and target variables: 
        `x_train`, `x_test`, `y_train`, and `y_test`, along with the lists of numerical, nominal & 
        target columns.
        """
        self._open()
        self._encoding()
        self._split()
        self._imputation()

        return self.x_train, self.x_test, self.y_train, self.y_test, self.nominal_columns, self.numerical_columns, self.target_column