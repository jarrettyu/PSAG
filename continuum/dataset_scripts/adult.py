"""
Adult Census Income Dataset for Continual Learning

Dataset Info:
- Samples: 48,842
- Features: 14 (mix of categorical and numerical)
- Task: Binary classification (income >50K or <=50K)
- Source: sklearn.datasets.fetch_openml

Task Split Strategy:
- By age groups (natural continual learning scenario)
- Task 0: Age 17-25 (young adults)
- Task 1: Age 26-35 (early career)
- Task 2: Age 36-45 (mid career)
- Task 3: Age 46-55 (late career)
- Task 4: Age 56-90 (pre-retirement & retirement)
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from continuum.data_utils import load_task_with_labels
from continuum.dataset_scripts.dataset_base import DatasetBase
import os
import pickle


class AdultDataset(DatasetBase):
    def __init__(self, scenario, params):
        """
        Initialize Adult dataset

        Args:
            scenario: 'nc' (new class) - not really applicable for tabular, but kept for API consistency
            params: Parameters object containing num_tasks, num_runs, etc.
        """
        dataset = 'adult'
        # Initialize these first (will be set by download_load())
        self.feature_names = None
        self.n_features = None
        # For tabular data, we always use 'nc' scenario with task split by features
        self.num_tasks = params.num_tasks if hasattr(params, 'num_tasks') else 5
        super(AdultDataset, self).__init__(dataset, scenario, self.num_tasks, params.num_runs, params)

    def download_load(self):
        """Download and preprocess Adult dataset"""
        print(f"Loading Adult Census Income dataset...")

        # Check if preprocessed data exists
        cache_path = os.path.join(self.root, 'adult_preprocessed.pkl')

        if os.path.exists(cache_path):
            print(f"Loading from cache: {cache_path}")
            with open(cache_path, 'rb') as f:
                cached_data = pickle.load(f)
                self.train_data = cached_data['train_data']
                self.train_label = cached_data['train_label']
                self.test_data = cached_data['test_data']
                self.test_label = cached_data['test_label']
                self.feature_names = cached_data['feature_names']
                self.n_features = cached_data['n_features']
                self.n_classes = cached_data.get('n_classes', 2)  # Default to 2 for backward compatibility
                self.age_train = cached_data['age_train']
                self.age_test = cached_data['age_test']
            print(f"Loaded preprocessed data: {self.train_data.shape[0]} train, {self.test_data.shape[0]} test samples")
            print(f"DEBUG CACHE: self.feature_names type = {type(self.feature_names)}, self.n_features = {self.n_features}")
            return

        # Download from OpenML
        try:
            adult = fetch_openml('adult', version=2, as_frame=True, parser='auto')
            X = adult.data
            y = adult.target
        except Exception as e:
            print(f"Error fetching from OpenML: {e}")
            print("Trying alternative method...")
            adult = fetch_openml('adult', version=2, as_frame=True)
            X = adult.data
            y = adult.target

        print(f"Original data shape: {X.shape}")
        print(f"Features: {list(X.columns)}")

        # Preprocess
        X_processed, y_processed, feature_names = self._preprocess_adult(X, y)

        # Save age for task splitting
        age_col = X['age'].values

        # Train-test split (stratified by label)
        X_train, X_test, y_train, y_test, age_train, age_test = train_test_split(
            X_processed, y_processed, age_col,
            test_size=0.2, random_state=42, stratify=y_processed
        )

        self.train_data = X_train.astype(np.float32)
        self.train_label = y_train.astype(np.int64)
        self.test_data = X_test.astype(np.float32)
        self.test_label = y_test.astype(np.int64)
        self.feature_names = feature_names
        self.n_features = X_train.shape[1]
        self.n_classes = 2  # Binary classification: income >50K or <=50K
        self.age_train = age_train
        self.age_test = age_test

        print(f"Preprocessed shape: Train {self.train_data.shape}, Test {self.test_data.shape}")
        print(f"Number of features after encoding: {self.n_features}")
        print(f"Label distribution - Train: {np.bincount(self.train_label)}, Test: {np.bincount(self.test_label)}")
        print(f"DEBUG: self.feature_names type = {type(self.feature_names)}, self.n_features = {self.n_features}")

        # Cache preprocessed data
        os.makedirs(self.root, exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump({
                'train_data': self.train_data,
                'train_label': self.train_label,
                'test_data': self.test_data,
                'test_label': self.test_label,
                'feature_names': self.feature_names,
                'n_features': self.n_features,
                'n_classes': self.n_classes,
                'age_train': self.age_train,
                'age_test': self.age_test
            }, f)
        print(f"Cached preprocessed data to: {cache_path}")

    def _preprocess_adult(self, X, y):
        """
        Preprocess Adult dataset:
        1. Handle missing values
        2. Encode categorical features
        3. Standardize numerical features

        Returns:
            X_processed: numpy array [N, F]
            y_processed: numpy array [N]
            feature_names: list of feature names
        """
        X = X.copy()

        # Handle missing values (marked as '?' in Adult dataset)
        # Replace '?' with mode for categorical, median for numerical
        for col in X.columns:
            if X[col].dtype == 'object' or str(X[col].dtype) == 'category':
                # Replace '?' or missing with mode
                mode_val = X[col].mode()[0]
                X[col] = X[col].replace('?', mode_val)
                X[col] = X[col].fillna(mode_val)
            else:
                # Replace with median for numerical
                median_val = X[col].median()
                X[col] = X[col].fillna(median_val)

        # Separate numerical and categorical columns
        numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

        print(f"Numerical features ({len(numerical_cols)}): {numerical_cols}")
        print(f"Categorical features ({len(categorical_cols)}): {categorical_cols}")

        # Encode categorical features
        X_encoded = X.copy()
        label_encoders = {}

        for col in categorical_cols:
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le

        # Convert to numpy
        X_numpy = X_encoded.values.astype(np.float32)

        # Standardize all features (both numerical and encoded categorical)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_numpy)

        # Process labels (">50K" -> 1, "<=50K" -> 0)
        le_y = LabelEncoder()
        y_encoded = le_y.fit_transform(y)

        feature_names = list(X.columns)

        return X_scaled, y_encoded, feature_names

    def setup(self):
        """
        Setup task split

        For Adult dataset, we split by age groups:
        - Task 0: Age 17-25 (young adults)
        - Task 1: Age 26-35 (early career)
        - Task 2: Age 36-45 (mid career)
        - Task 3: Age 46-55 (late career)
        - Task 4: Age 56-90 (pre-retirement & retirement)
        """
        print(f"\nSetting up {self.num_tasks} tasks for Adult dataset (split by age groups)...")

        # Define age bins for task split
        if self.num_tasks == 5:
            age_bins = [(17, 25), (26, 35), (36, 45), (46, 55), (56, 90)]
        elif self.num_tasks == 4:
            age_bins = [(17, 30), (31, 40), (41, 50), (51, 90)]
        elif self.num_tasks == 3:
            age_bins = [(17, 30), (31, 50), (51, 90)]
        else:
            # Default: equal age splits
            age_range = np.linspace(17, 90, self.num_tasks + 1)
            age_bins = [(int(age_range[i]), int(age_range[i+1])) for i in range(self.num_tasks)]

        self.age_bins = age_bins
        self.test_set = []

        # Create test set for each task
        for task_id, (age_min, age_max) in enumerate(age_bins):
            # Get indices for this age group in test set
            age_mask = (self.age_test >= age_min) & (self.age_test <= age_max)
            x_test_task = self.test_data[age_mask]
            y_test_task = self.test_label[age_mask]

            self.test_set.append((x_test_task, y_test_task))

            label_dist = np.bincount(y_test_task)
            print(f"Task {task_id} (Age {age_min}-{age_max}): "
                  f"{len(x_test_task)} test samples, "
                  f"Label dist: {label_dist}")

    def new_task(self, cur_task, **kwargs):
        """
        Get training data for current task

        Args:
            cur_task: Current task ID (0 to num_tasks-1)

        Returns:
            x_train: Training data [N, F]
            y_train: Training labels [N]
            labels: Set of unique labels (for compatibility, always {0, 1})
        """
        age_min, age_max = self.age_bins[cur_task]

        # Get indices for this age group in train set
        age_mask = (self.age_train >= age_min) & (self.age_train <= age_max)
        x_train = self.train_data[age_mask]
        y_train = self.train_label[age_mask]

        labels = set(np.unique(y_train))

        label_dist = np.bincount(y_train)
        print(f"\nTask {cur_task} (Age {age_min}-{age_max}) loaded: "
              f"{len(x_train)} train samples, "
              f"Label dist: {label_dist}")

        return x_train, y_train, labels

    def new_run(self, **kwargs):
        """Start a new run - setup tasks and return test set"""
        self.setup()
        return self.test_set

    def get_feature_names(self):
        """Get feature names for interpretation"""
        return self.feature_names

    def get_input_dim(self):
        """Get input dimension (number of features)"""
        return self.n_features
