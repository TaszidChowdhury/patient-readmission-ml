"""Data loading and preprocessing utilities."""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import yaml


class PatientDataLoader:
    """Data loader for patient readmission prediction."""
    
    def __init__(self, data_path="data/patient_data.csv"):
        """Initialize the data loader.
        
        Args:
            data_path: Path to the patient data CSV file
        """
        self.data_path = Path(data_path)
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        
    def load_data(self):
        """Load the patient data from CSV.
        
        Returns:
            DataFrame with patient data
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
        
        data = pd.read_csv(self.data_path)
        print(f"Loaded {len(data)} patient records with {len(data.columns)} features")
        return data
    
    def preprocess_data(self, data, test_size=0.2, val_size=0.2, random_state=42):
        """Preprocess the data and split into train/validation/test sets.
        
        Args:
            data: Raw patient data DataFrame
            test_size: Proportion of data for test set
            val_size: Proportion of remaining data for validation set
            random_state: Random seed for reproducibility
            
        Returns:
            Dictionary containing train, validation, and test sets
        """
        # Remove patient ID (not useful for prediction)
        data = data.drop('patient_id', axis=1)
        
        # Separate features and target
        target_col = 'readmitted_30d'
        X = data.drop(target_col, axis=1)
        y = data[target_col]
        
        # Encode categorical variables
        categorical_cols = ['gender', 'primary_dx', 'secondary_dx', 'discharge_disposition', 'payer_type']
        for col in categorical_cols:
            if col in X.columns:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col])
                self.label_encoders[col] = le
        
        # Split into train and test first
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Split train into train and validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size, random_state=random_state, stratify=y_train
        )
        
        # Scale numerical features
        numerical_cols = X.select_dtypes(include=[np.number]).columns
        X_train_scaled = X_train.copy()
        X_val_scaled = X_val.copy()
        X_test_scaled = X_test.copy()
        
        X_train_scaled[numerical_cols] = self.scaler.fit_transform(X_train[numerical_cols])
        X_val_scaled[numerical_cols] = self.scaler.transform(X_val[numerical_cols])
        X_test_scaled[numerical_cols] = self.scaler.transform(X_test[numerical_cols])
        
        # Store feature names for later use
        self.feature_names = list(X.columns)
        
        return {
            'X_train': X_train_scaled,
            'X_val': X_val_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test,
            'feature_names': self.feature_names
        }
    
    def get_feature_info(self):
        """Get information about the features.
        
        Returns:
            Dictionary with feature information
        """
        if self.data_path.exists():
            data = pd.read_csv(self.data_path)
            return {
                'total_features': len(data.columns) - 1,  # Exclude target
                'numerical_features': len(data.select_dtypes(include=[np.number]).columns) - 1,
                'categorical_features': len(data.select_dtypes(include=['object']).columns),
                'binary_features': len([col for col in data.select_dtypes(include=[np.number]).columns if col != 'patient_id' and data[col].isin([0, 1]).all()]),
                'target_distribution': data['readmitted_30d'].value_counts().to_dict()
            }
        return None
    
    def save_preprocessed_data(self, data_dict, output_dir="data"):
        """Save preprocessed data splits.
        
        Args:
            data_dict: Dictionary containing data splits
            output_dir: Directory to save preprocessed data
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save each split
        for split_name, data in data_dict.items():
            if isinstance(data, pd.DataFrame):
                data.to_csv(output_path / f"{split_name}.csv", index=False)
            elif isinstance(data, pd.Series):
                data.to_csv(output_path / f"{split_name}.csv", index=False)
        
        # Save feature names
        if 'feature_names' in data_dict:
            feature_df = pd.DataFrame({'feature_name': data_dict['feature_names']})
            feature_df.to_csv(output_path / "feature_names.csv", index=False)
        
        print(f"Preprocessed data saved to {output_path}")


def load_and_preprocess(data_path="data/patient_data.csv", **kwargs):
    """Convenience function to load and preprocess data.
    
    Args:
        data_path: Path to the patient data CSV file
        **kwargs: Additional arguments for preprocess_data
        
    Returns:
        Dictionary containing preprocessed data splits
    """
    loader = PatientDataLoader(data_path)
    data = loader.load_data()
    return loader.preprocess_data(data, **kwargs)
