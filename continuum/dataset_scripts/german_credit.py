"""
German Credit Dataset for Continual Learning

Dataset: UCI German Credit (Statlog)
- 1000 samples
- 20 features (7 numerical, 13 categorical)
- 2 classes (good credit=1, bad credit=0)

Task Split Strategy: Feature-based clustering
- Use k-means on feature space to split into tasks
- This simulates different customer segments
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
import pickle

from continuum.dataset_scripts.dataset_base import DatasetBase


class GermanCreditDataset(DatasetBase):
    """German Credit dataset for continual learning"""

    def __init__(self, scenario, params):
        dataset = 'german_credit'

        # Initialize these first (will be set by download_load())
        self.feature_names = None
        self.n_features = None

        # For tabular data, we use 'nc' scenario with task split by clustering
        self.num_tasks = params.num_tasks if hasattr(params, 'num_tasks') else 5

        super(GermanCreditDataset, self).__init__(
            dataset, scenario, self.num_tasks, params.num_runs, params
        )

    def download_load(self):
        """Download and preprocess German Credit dataset"""

        print("Loading German Credit dataset...")

        # Check if preprocessed data exists
        cache_path = './datasets/german_credit_preprocessed.pkl'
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

        # Download from UCI repository or load from local file
        data_dir = './datasets/german_credit/'
        os.makedirs(data_dir, exist_ok=True)

        data_file = os.path.join(data_dir, 'german.data')

        if not os.path.exists(data_file):
            print("Downloading German Credit dataset from UCI repository...")
            import urllib.request
            url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data'
            urllib.request.urlretrieve(url, data_file)
            print(f"Downloaded to {data_file}")

        # Load data
        # German credit has 20 features + 1 label (last column)
        # No header in the file
        column_names = [
            'Status', 'Duration', 'Credit_history', 'Purpose', 'Credit_amount',
            'Savings', 'Employment', 'Installment_rate', 'Personal_status', 'Debtors',
            'Residence', 'Property', 'Age', 'Other_plans', 'Housing',
            'Num_credits', 'Job', 'Num_dependents', 'Telephone', 'Foreign_worker',
            'Class'
        ]

        df = pd.read_csv(data_file, sep=' ', names=column_names, header=None)

        # Separate features and labels
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1].values

        # Convert labels: 1 (good) -> 1, 2 (bad) -> 0
        y = (y == 1).astype(int)

        # Store feature names before preprocessing
        self.feature_names = list(X.columns)

        # Preprocess
        X, y = self._preprocess_german(X, y)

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

    def _preprocess_german(self, X, y):
        """Preprocess German Credit dataset"""

        # Identify categorical and numerical columns
        # Categorical columns are those with string values (A11, A12, etc.)
        categorical_cols = []
        numerical_cols = []

        for col in X.columns:
            if X[col].dtype == 'object' or X[col].astype(str).str.contains('^A').any():
                categorical_cols.append(col)
            else:
                numerical_cols.append(col)

        print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")
        print(f"Numerical columns ({len(numerical_cols)}): {numerical_cols}")

        # Convert categorical columns to numeric codes
        le = LabelEncoder()
        for col in categorical_cols:
            X[col] = le.fit_transform(X[col].astype(str))

        # Convert all to numeric
        X = X.apply(pd.to_numeric, errors='coerce')

        # Handle missing values (should be none, but just in case)
        if X.isnull().any().any():
            print("Warning: Found missing values, filling with median/mode")
            for col in X.columns:
                if X[col].isnull().any():
                    X[col] = X[col].fillna(X[col].median())

        # Standardize all features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        return X_scaled, y

    def setup(self):
        """
        Split data into tasks using k-means clustering
        This simulates different customer segments
        """

        print(f"\nSetting up {self.num_tasks} tasks for German Credit dataset (clustering-based split)...")

        # Use k-means to cluster training data into tasks
        kmeans = KMeans(n_clusters=self.num_tasks, random_state=42, n_init=10)
        train_clusters = kmeans.fit_predict(self.train_data)
        test_clusters = kmeans.predict(self.test_data)

        self.train_tasks = []
        self.test_set = []

        for task_id in range(self.num_tasks):
            # Training data for this task
            train_mask = (train_clusters == task_id)
            x_train_task = self.train_data[train_mask]
            y_train_task = self.train_label[train_mask]

            # Test data for this task
            test_mask = (test_clusters == task_id)
            x_test_task = self.test_data[test_mask]
            y_test_task = self.test_label[test_mask]

            # Store
            self.train_tasks.append((x_train_task, y_train_task))
            self.test_set.append((x_test_task, y_test_task))

            print(f"Task {task_id} (Cluster {task_id}): {len(x_train_task)} train, {len(x_test_task)} test samples, "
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

        print(f"Task {cur_task} (Cluster {cur_task}) loaded: {len(x_train)} train samples, "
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
        num_tasks = 5
        num_runs = 1

    dataset = GermanCreditDataset('nc', MockParams())

    print(f"\nDataset loaded successfully!")
    print(f"Input dim: {dataset.get_input_dim()}")
    print(f"Output dim: {dataset.get_output_dim()}")
    print(f"Feature names: {dataset.feature_names}")

    # Test task loading
    test_sets = dataset.new_run()
    for task_id in range(5):
        x_train, y_train, _ = dataset.new_task(task_id)
        x_test, y_test = test_sets[task_id]
        print(f"Task {task_id}: Train={x_train.shape}, Test={x_test.shape}")
