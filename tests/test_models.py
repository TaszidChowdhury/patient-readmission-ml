"""Unit tests for models module."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil
import joblib

from src.models.trainer import ModelTrainer


class TestModelTrainer:
    """Test model trainer functionality."""
    
    def setup_method(self):
        """Set up test data for each test method."""
        # Create synthetic test data
        np.random.seed(42)
        n_samples = 100
        
        # Features
        self.X_train = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, n_samples),
            'feature_2': np.random.normal(0, 1, n_samples),
            'feature_3': np.random.normal(0, 1, n_samples),
            'feature_4': np.random.normal(0, 1, n_samples),
            'feature_5': np.random.normal(0, 1, n_samples)
        })
        
        # Target (create some correlation with features)
        self.y_train = (
            (self.X_train['feature_1'] > 0.5).astype(int) |
            (self.X_train['feature_2'] < -0.5).astype(int) |
            np.random.binomial(1, 0.1, n_samples)
        )
        
        # Validation set
        self.X_val = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, 50),
            'feature_2': np.random.normal(0, 1, 50),
            'feature_3': np.random.normal(0, 1, 50),
            'feature_4': np.random.normal(0, 1, 50),
            'feature_5': np.random.normal(0, 1, 50)
        })
        
        self.y_val = (
            (self.X_val['feature_1'] > 0.5).astype(int) |
            (self.X_val['feature_2'] < -0.5).astype(int) |
            np.random.binomial(1, 0.1, 50)
        )
        
        # Test set
        self.X_test = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, 30),
            'feature_2': np.random.normal(0, 1, 30),
            'feature_3': np.random.normal(0, 1, 30),
            'feature_4': np.random.normal(0, 1, 30),
            'feature_5': np.random.normal(0, 1, 30)
        })
        
        self.y_test = (
            (self.X_test['feature_1'] > 0.5).astype(int) |
            (self.X_test['feature_2'] < -0.5).astype(int) |
            np.random.binomial(1, 0.1, 30)
        )
    
    def test_trainer_initialization(self):
        """Test model trainer initialization."""
        trainer = ModelTrainer(random_state=42)
        
        assert trainer.random_state == 42
        assert trainer.models == {}
        assert trainer.best_models == {}
        assert trainer.feature_importance == {}
        assert trainer.shap_values == {}
    
    def test_get_models(self):
        """Test model retrieval."""
        trainer = ModelTrainer()
        models = trainer.get_models()
        
        assert 'logreg' in models
        assert 'rf' in models
        assert isinstance(models['logreg'], type(trainer.get_models()['logreg']))
        assert isinstance(models['rf'], type(trainer.get_models()['rf']))
    
    def test_get_hyperparameters(self):
        """Test hyperparameter grid retrieval."""
        trainer = ModelTrainer()
        hyperparams = trainer.get_hyperparameters()
        
        assert 'logreg' in hyperparams
        assert 'rf' in hyperparams
        assert 'C' in hyperparams['logreg']
        assert 'n_estimators' in hyperparams['rf']
    
    def test_train_model_logreg(self):
        """Test logistic regression training."""
        trainer = ModelTrainer(random_state=42)
        
        model, metrics = trainer.train_model(
            'logreg', self.X_train, self.y_train, 
            self.X_val, self.y_val, use_grid_search=False
        )
        
        # Check model was trained
        assert model is not None
        assert 'logreg' in trainer.best_models
        
        # Check metrics
        assert 'accuracy' in metrics
        assert 'f1' in metrics
        assert 'roc_auc' in metrics
        assert 'cv_f1_mean' in metrics
        assert 'cv_f1_std' in metrics
        
        # Check feature importance
        assert 'logreg' in trainer.feature_importance
        
        # Check metrics are reasonable
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['f1'] <= 1
        assert 0 <= metrics['roc_auc'] <= 1
    
    def test_train_model_rf(self):
        """Test random forest training."""
        trainer = ModelTrainer(random_state=42)
        
        model, metrics = trainer.train_model(
            'rf', self.X_train, self.y_train, 
            self.X_val, self.y_val, use_grid_search=False
        )
        
        # Check model was trained
        assert model is not None
        assert 'rf' in trainer.best_models
        
        # Check metrics
        assert 'accuracy' in metrics
        assert 'f1' in metrics
        assert 'roc_auc' in metrics
        
        # Check feature importance
        assert 'rf' in trainer.feature_importance
        
        # Check metrics are reasonable
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['f1'] <= 1
        assert 0 <= metrics['roc_auc'] <= 1
    
    def test_train_model_with_grid_search(self):
        """Test model training with hyperparameter tuning."""
        trainer = ModelTrainer(random_state=42)
        
        model, metrics = trainer.train_model(
            'logreg', self.X_train, self.y_train, 
            self.X_val, self.y_val, use_grid_search=True, cv_folds=3
        )
        
        # Check model was trained
        assert model is not None
        assert 'logreg' in trainer.best_models
        
        # Check metrics
        assert 'accuracy' in metrics
        assert 'f1' in metrics
        assert 'roc_auc' in metrics
    
    def test_train_invalid_model(self):
        """Test training with invalid model name."""
        trainer = ModelTrainer()
        
        with pytest.raises(ValueError, match="Unknown model"):
            trainer.train_model(
                'invalid_model', self.X_train, self.y_train, 
                self.X_val, self.y_val
            )
    
    def test_train_all_models(self):
        """Test training all available models."""
        trainer = ModelTrainer(random_state=42)
        
        all_metrics = trainer.train_all_models(
            self.X_train, self.y_train, self.X_val, self.y_val
        )
        
        # Check all models were trained
        assert 'logreg' in all_metrics
        assert 'rf' in all_metrics
        
        # Check metrics for each model
        for model_name, metrics in all_metrics.items():
            if 'error' not in metrics:
                assert 'accuracy' in metrics
                assert 'f1' in metrics
                assert 'roc_auc' in metrics
    
    def test_evaluate_on_test(self):
        """Test model evaluation on test set."""
        trainer = ModelTrainer(random_state=42)
        
        # Train a model first
        trainer.train_model(
            'logreg', self.X_train, self.y_train, 
            self.X_val, self.y_val, use_grid_search=False
        )
        
        # Evaluate on test set
        test_metrics = trainer.evaluate_on_test(self.X_test, self.y_test)
        
        assert 'logreg' in test_metrics
        assert 'accuracy' in test_metrics['logreg']
        assert 'f1' in test_metrics['logreg']
        assert 'roc_auc' in test_metrics['logreg']
    
    def test_save_models(self):
        """Test model saving functionality."""
        trainer = ModelTrainer(random_state=42)
        
        # Train a model first
        trainer.train_model(
            'logreg', self.X_train, self.y_train, 
            self.X_val, self.y_val, use_grid_search=False
        )
        
        with tempfile.TemporaryDirectory() as temp_dir:
            trainer.save_models(output_dir=temp_dir)
            
            # Check model file was created
            model_file = Path(temp_dir) / "logreg_model.joblib"
            assert model_file.exists()
            
            # Check model can be loaded
            loaded_model = joblib.load(model_file)
            assert loaded_model is not None
    
    def test_save_results(self):
        """Test results saving functionality."""
        trainer = ModelTrainer(random_state=42)
        
        # Train a model first
        trainer.train_model(
            'logreg', self.X_train, self.y_train, 
            self.X_val, self.y_val, use_grid_search=False
        )
        
        # Create test metrics
        test_metrics = {'logreg': {'accuracy': 0.8, 'f1': 0.75}}
        
        with tempfile.TemporaryDirectory() as temp_dir:
            trainer.save_results(test_metrics, output_dir=temp_dir)
            
            # Check files were created
            assert (Path(temp_dir) / "metrics.json").exists()
            assert (Path(temp_dir) / "feature_importance.csv").exists()
    
    def test_get_best_model(self):
        """Test getting best model by metric."""
        trainer = ModelTrainer(random_state=42)
        
        # Train models first
        trainer.train_model(
            'logreg', self.X_train, self.y_train, 
            self.X_val, self.y_val, use_grid_search=False
        )
        
        trainer.train_model(
            'rf', self.X_train, self.y_train, 
            self.X_val, self.y_val, use_grid_search=False
        )
        
        # Store metrics manually for testing
        trainer.models = {
            'logreg': {'f1': 0.7},
            'rf': {'f1': 0.8}
        }
        
        # Get best model by F1 score
        best_name, best_model = trainer.get_best_model('f1')
        
        assert best_name == 'rf'  # Should be RF with higher F1
        assert best_model is not None
    
    def test_get_best_model_no_models(self):
        """Test getting best model when no models are trained."""
        trainer = ModelTrainer()
        
        with pytest.raises(ValueError, match="No models have been trained yet"):
            trainer.get_best_model('f1')
    
    def test_get_best_model_invalid_metric(self):
        """Test getting best model with invalid metric."""
        trainer = ModelTrainer(random_state=42)
        
        # Train a model first
        trainer.train_model(
            'logreg', self.X_train, self.y_train, 
            self.X_val, self.y_val, use_grid_search=False
        )
        
        # Store metrics manually for testing
        trainer.models = {'logreg': {'f1': 0.7}}
        
        with pytest.raises(ValueError, match="Metric invalid_metric not found"):
            trainer.get_best_model('invalid_metric')


if __name__ == '__main__':
    pytest.main([__file__])
