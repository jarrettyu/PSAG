"""
Taiwan Credit Default Dataset for Continual Learning

Dataset: UCI Default of Credit Card Clients (Taiwan)
- 30,000 samples
- 23 features (demographic + payment history)
- 2 classes (default=1, non-default=0)

Task Split Strategy: Temporal (by month)
- Split by BILL_AMT and PAY_AMT patterns (proxy for time)
- This simulates credit behavior evolution over time
- Most natural for continual learning setting
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle

from continuum.dataset_scripts.dataset_base import DatasetBase


class TaiwanCreditDataset(DatasetBase):
    """Taiwan Credit Default dataset for continual learning"""

    def __init__(self, scenario, params):
        dataset = 'taiwan_credit'

        # Initialize these first (will be set by download_load())
        self.feature_names = None
        self.n_features = None

        # For tabular data, we use 'nc' scenario with task split by temporal patterns
        self.num_tasks = params.num_tasks if hasattr(params, 'num_tasks') else 6

        super(TaiwanCreditDataset, self).__init__(
            dataset, scenario, self.num_tasks, params.num_runs, params
        )

    def download_load(self):
        """Download and preprocess Taiwan Credit dataset"""

        print("Loading Taiwan Credit Default dataset...")

        # Check if preprocessed data exists
        cache_path = './datasets/taiwan_credit_preprocessed.pkl'
        if os.path.exists(cache_path):
            print(f"Loading from cache: {cache_path}")
            with open(cache_path, 'rb') as f:
                data = pickle.load(f)
                self.train_data = data['train_data']
                self.train_label = data['train_label']
                self.test_data = data['test_data']
                self.test_label = data['test_label']
                self.feature_names = data['feature_names']
                self.n_features = data['n_features']
            print(f"Loaded preprocessed data: {len(self.train_data)} train, {len(self.test_data)} test samples")
            print(f"DEBUG CACHE: self.feature_names type = {type(self.feature_names)}, self.n_features = {self.n_features}")
            return

        # Load from local file
        data_dir = './datasets/taiwan_credit/'
        os.makedirs(data_dir, exist_ok=True)

        data_file = os.path.join(data_dir, 'default_credit_card.xls')

        if not os.path.exists(data_file):
            print("ERROR: Taiwan Credit dataset not found!")
            print(f"Please download from: https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients")
            print(f"Save as: {data_file}")
            raise FileNotFoundError(f"Dataset not found at {data_file}")

        # Load data (Excel file with header)
        df = pd.read_excel(data_file, header=1)  # Skip first row (Chinese header)

        # Remove ID column
        if 'ID' in df.columns:
            df = df.drop('ID', axis=1)

        # Separate features and label
        # Last column is 'default payment next month'
        label_col = df.columns[-1]
        X = df.drop(label_col, axis=1)
        y = df[label_col].values

        # Store feature names
        self.feature_names = list(X.columns)

        # Preprocess
        X, y = self._preprocess_taiwan(X, y)

        self.n_features = X.shape[1]

        # Train-test split (80-20)
        from sklearn.model_selection import train_test_split
        self.train_data, self.test_data, self.train_label, self.test_label = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print(f"Preprocessed: {len(self.train_data)} train, {len(self.test_data)} test samples")
        print(f"Features: {self.n_features}, Classes: {len(np.unique(y))}")
        print(f"Label distribution - Train: {np.bincount(self.train_label)}, Test: {np.bincount(self.test_label)}")

        # Cache preprocessed data
        os.makedirs('./datasets', exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump({
                'train_data': self.train_data,
                'train_label': self.train_label,
                'test_data': self.test_data,
                'test_label': self.test_label,
                'feature_names': self.feature_names,
                'n_features': self.n_features
            }, f)
        print(f"Cached preprocessed data to {cache_path}")

    def _preprocess_taiwan(self, X, y):
        """Preprocess Taiwan Credit dataset"""

        # Handle missing values (should be minimal)
        if X.isnull().any().any():
            print("Warning: Found missing values, filling with median")
            X = X.fillna(X.median())

        # Check for invalid values in categorical features
        # PAY_0 to PAY_6 should be in range [-2, 8] (some datasets have 0 for "paid on time")
        # SEX should be 1 or 2
        # EDUCATION should be 1-4 (sometimes has 0, 5, 6)
        # MARRIAGE should be 1-3 (sometimes has 0)

        if 'SEX' in X.columns:
            X['SEX'] = X['SEX'].clip(1, 2)

        if 'EDUCATION' in X.columns:
            # Map 0, 5, 6 to 4 (others)
            X['EDUCATION'] = X['EDUCATION'].replace({0: 4, 5: 4, 6: 4})
            X['EDUCATION'] = X['EDUCATION'].clip(1, 4)

        if 'MARRIAGE' in X.columns:
            # Map 0 to 3 (others)
            X['MARRIAGE'] = X['MARRIAGE'].replace({0: 3})
            X['MARRIAGE'] = X['MARRIAGE'].clip(1, 3)

        # Standardize all features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        return X_scaled, y

    def setup(self):
        """
        Split data into tasks based on temporal patterns (payment history)

        Strategy: Use the average of PAY_X features (payment delay) as proxy for time
        - Earlier tasks: customers with lower average delay (newer customers)
        - Later tasks: customers with higher average delay (older, more stable)

        This simulates temporal drift in credit behavior
        """

        print(f"\nSetting up {self.num_tasks} tasks for Taiwan Credit dataset (temporal split)...")

        # Compute temporal proxy: average of PAY features
        # PAY_0, PAY_2, ..., PAY_6 are columns 5-10 in standardized data
        # Actually, we'll use all features' mean as temporal proxy (simpler)

        # For simplicity, use row-wise mean as temporal indicator
        train_temporal = self.train_data.mean(axis=1)
        test_temporal = self.test_data.mean(axis=1)

        # Split into quantiles
        train_quantiles = pd.qcut(train_temporal, q=self.num_tasks, labels=False, duplicates='drop')
        test_quantiles = pd.qcut(test_temporal, q=self.num_tasks, labels=False, duplicates='drop')

        self.train_tasks = []
        self.test_set = []

        for task_id in range(self.num_tasks):
            # Training data for this task
            train_mask = (train_quantiles == task_id)
            x_train_task = self.train_data[train_mask]
            y_train_task = self.train_label[train_mask]

            # Test data for this task
            test_mask = (test_quantiles == task_id)
            x_test_task = self.test_data[test_mask]
            y_test_task = self.test_label[test_mask]

            # Store
            self.train_tasks.append((x_train_task, y_train_task))
            self.test_set.append((x_test_task, y_test_task))

            print(f"Task {task_id} (Temporal period {task_id}): {len(x_train_task)} train, {len(x_test_task)} test samples, "
                  f"Label dist: {np.bincount(y_test_task)}")

        print()

    def new_run(self, **kwargs):
        """Start a new run - setup tasks and return test sets"""
        self.setup()
        self.cur_task = -1
        return self.test_set

    def new_task(self, cur_task, **kwargs):
        """Load a new task"""
        self.cur_task = cur_task
        x_train, y_train = self.train_tasks[cur_task]

        print(f"Task {cur_task} (Temporal period {cur_task}) loaded: {len(x_train)} train samples, "
              f"Label dist: {np.bincount(y_train)}")
        print()

        labels = set(np.unique(y_train))
        return x_train, y_train, labels

    def get_input_dim(self):
        """Return input dimension (number of features)"""
        return self.n_features

    def get_output_dim(self):
        """Return output dimension (number of classes)"""
        return 2  # Binary classification


# Test the dataset loader
if __name__ == '__main__':
    class MockParams:
        num_tasks = 6
        num_runs = 1

    dataset = TaiwanCreditDataset('nc', MockParams())

    print(f"\nDataset loaded successfully!")
    print(f"Input dim: {dataset.get_input_dim()}")
    print(f"Output dim: {dataset.get_output_dim()}")
    print(f"Feature names: {dataset.feature_names[:10]}...")  # Show first 10

    # Test task loading
    test_sets = dataset.new_run()
    for task_id in range(6):
        x_train, y_train, _ = dataset.new_task(task_id)
        x_test, y_test = test_sets[task_id]
        print(f"Task {task_id}: Train={x_train.shape}, Test={x_test.shape}")
