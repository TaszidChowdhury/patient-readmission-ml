"""Unit tests for data module."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil

from src.data.generate_data import generate_synthetic_data, save_data
from src.data.loader import PatientDataLoader, load_and_preprocess


class TestDataGeneration:
    """Test data generation functionality."""
    
    def test_generate_synthetic_data(self):
        """Test synthetic data generation."""
        # Test with default parameters
        data = generate_synthetic_data(n_samples=100, random_state=42)
        
        assert isinstance(data, pd.DataFrame)
        assert len(data) == 100
        assert len(data.columns) == 14  # 13 features + 1 target (updated schema)
        
        # Check required columns
        required_cols = [
            'patient_id', 'age', 'gender', 'num_prior_admissions',
            'avg_length_of_stay', 'num_comorbidities', 'primary_dx',
            'secondary_dx', 'discharge_disposition', 'payer_type',
            'med_count', 'lab_abnormal_flag', 'has_primary_care_followup',
            'readmitted_30d'
        ]
        for col in required_cols:
            assert col in data.columns
        
        # Check data types
        assert data['patient_id'].dtype == 'int64'
        assert data['age'].dtype == 'float64'
        assert data['gender'].dtype == 'object'
        assert data['num_prior_admissions'].dtype == 'int64'
        assert data['avg_length_of_stay'].dtype == 'float64'
        assert data['num_comorbidities'].dtype == 'int64'
        assert data['primary_dx'].dtype == 'object'
        assert data['secondary_dx'].dtype == 'object'
        assert data['discharge_disposition'].dtype == 'object'
        assert data['payer_type'].dtype == 'object'
        assert data['med_count'].dtype == 'int64'
        assert data['lab_abnormal_flag'].dtype == 'int64'
        assert data['has_primary_care_followup'].dtype == 'int64'
        assert data['readmitted_30d'].dtype == 'int64'
        
        # Check value ranges
        assert data['age'].min() >= 18
        assert data['age'].max() <= 95
        assert data['num_prior_admissions'].min() >= 0
        assert data['avg_length_of_stay'].min() >= 1
        assert data['num_comorbidities'].min() >= 0
        assert data['med_count'].min() >= 0
        assert data['lab_abnormal_flag'].isin([0, 1]).all()
        assert data['has_primary_care_followup'].isin([0, 1]).all()
        assert data['readmitted_30d'].isin([0, 1]).all()
    
    def test_generate_synthetic_data_reproducibility(self):
        """Test that data generation is reproducible with same seed."""
        data1 = generate_synthetic_data(n_samples=50, random_state=42)
        data2 = generate_synthetic_data(n_samples=50, random_state=42)
        
        pd.testing.assert_frame_equal(data1, data2)
    
    def test_save_data(self):
        """Test data saving functionality."""
        data = generate_synthetic_data(n_samples=50, random_state=42)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            save_data(data, temp_dir)
            
            # Check files were created
            assert (Path(temp_dir) / "patient_data.csv").exists()
            assert (Path(temp_dir) / "patient_data_sample.csv").exists()
            assert (Path(temp_dir) / "data_info.yaml").exists()
            
            # Check sample data
            sample_data = pd.read_csv(Path(temp_dir) / "patient_data_sample.csv")
            assert len(sample_data) == 50  # Should match input size for small datasets


class TestDataLoader:
    """Test data loading functionality."""
    
    def test_loader_initialization(self):
        """Test data loader initialization."""
        loader = PatientDataLoader()
        assert loader.data_path == Path("data/patient_data.csv")
        assert loader.scaler is not None
        assert loader.label_encoders == {}
        assert loader.feature_names is None
    
    def test_load_nonexistent_data(self):
        """Test loading non-existent data file."""
        loader = PatientDataLoader("nonexistent_file.csv")
        
        with pytest.raises(FileNotFoundError):
            loader.load_data()
    
    def test_preprocess_data(self):
        """Test data preprocessing."""
        # Create test data with updated schema (more samples for stratified split)
        test_data = pd.DataFrame({
            'patient_id': [1, 2, 3, 4, 5, 6],
            'age': [65, 70, 75, 60, 80, 55],
            'gender': ['Male', 'Female', 'Male', 'Female', 'Male', 'Female'],
            'num_prior_admissions': [1, 2, 3, 1, 2, 1],
            'avg_length_of_stay': [5, 7, 10, 6, 8, 4],
            'num_comorbidities': [2, 3, 4, 2, 3, 1],
            'primary_dx': ['Heart Failure', 'Pneumonia', 'COPD Exacerbation', 'Heart Failure', 'Pneumonia', 'Diabetes Complications'],
            'secondary_dx': ['Hypertension', 'Diabetes', 'Chronic Kidney Disease', 'Hypertension', 'Diabetes', 'Hypertension'],
            'discharge_disposition': ['Home', 'Skilled Nursing Facility', 'Home', 'Home', 'Rehabilitation', 'Home'],
            'payer_type': ['Private Insurance', 'Medicare', 'Medicaid', 'Private Insurance', 'Medicare', 'Private Insurance'],
            'med_count': [3, 5, 7, 4, 6, 2],
            'lab_abnormal_flag': [1, 0, 1, 0, 1, 0],
            'has_primary_care_followup': [1, 0, 1, 1, 0, 1],
            'readmitted_30d': [0, 1, 1, 0, 1, 0]
        })
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Save test data
            test_file = Path(temp_dir) / "test_data.csv"
            test_data.to_csv(test_file, index=False)
            
            # Test preprocessing
            loader = PatientDataLoader(test_file)
            data_dict = loader.preprocess_data(test_data, test_size=0.33, val_size=0.5)
            
            # Check data splits
            assert 'X_train' in data_dict
            assert 'X_val' in data_dict
            assert 'X_test' in data_dict
            assert 'y_train' in data_dict
            assert 'y_val' in data_dict
            assert 'y_test' in data_dict
            assert 'feature_names' in data_dict
            
            # Check shapes
            assert len(data_dict['X_train']) + len(data_dict['X_val']) + len(data_dict['X_test']) == len(test_data)
            
            # Check that patient_id was removed
            assert 'patient_id' not in data_dict['X_train'].columns
            
            # Check that target was separated
            assert 'readmission_30_days' not in data_dict['X_train'].columns
            assert len(data_dict['y_train']) == len(data_dict['X_train'])
    
    def test_feature_info(self):
        """Test feature information retrieval."""
        # Create test data with updated schema
        test_data = pd.DataFrame({
            'patient_id': [1, 2],
            'age': [65, 70],
            'gender': ['Male', 'Female'],
            'num_prior_admissions': [1, 2],
            'avg_length_of_stay': [5, 7],
            'num_comorbidities': [2, 3],
            'primary_dx': ['Heart Failure', 'Pneumonia'],
            'secondary_dx': ['Hypertension', 'Diabetes'],
            'discharge_disposition': ['Home', 'Skilled Nursing Facility'],
            'payer_type': ['Private Insurance', 'Medicare'],
            'med_count': [3, 5],
            'lab_abnormal_flag': [1, 0],
            'has_primary_care_followup': [1, 0],
            'readmitted_30d': [0, 1]
        })
        
        with tempfile.TemporaryDirectory() as temp_dir:
            test_file = Path(temp_dir) / "test_data.csv"
            test_data.to_csv(test_file, index=False)
            
            loader = PatientDataLoader(test_file)
            feature_info = loader.get_feature_info()
            
            assert feature_info is not None
            assert feature_info['total_features'] == 13  # Updated schema has 13 features
            assert feature_info['numerical_features'] == 8  # age, num_prior_admissions, avg_length_of_stay, num_comorbidities, med_count, lab_abnormal_flag, has_primary_care_followup, readmitted_30d
            assert feature_info['categorical_features'] == 5  # gender, primary_dx, secondary_dx, discharge_disposition, payer_type
            assert feature_info['binary_features'] == 3  # lab_abnormal_flag, has_primary_care_followup, readmitted_30d
            assert feature_info['target_distribution'] == {0: 1, 1: 1}


class TestDataIntegration:
    """Test data integration functionality."""
    
    def test_load_and_preprocess_integration(self):
        """Test the integrated load and preprocess function."""
        # This test requires actual data file, so we'll test the function exists
        assert callable(load_and_preprocess)
        
        # Test with custom parameters
        assert load_and_preprocess.__defaults__ is not None


if __name__ == '__main__':
    pytest.main([__file__])
