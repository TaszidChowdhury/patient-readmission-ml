"""Model training and evaluation utilities."""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.model_selection import cross_val_score, GridSearchCV
import shap


class ModelTrainer:
    """Trainer class for patient readmission prediction models."""
    
    def __init__(self, random_state=42):
        """Initialize the model trainer.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.best_models = {}
        self.feature_importance = {}
        self.shap_values = {}
        
    def get_models(self):
        """Get dictionary of available models.
        
        Returns:
            Dictionary mapping model names to model instances
        """
        return {
            'logreg': LogisticRegression(random_state=self.random_state, max_iter=1000),
            'rf': RandomForestClassifier(random_state=self.random_state, n_estimators=100),
        }
    
    def get_hyperparameters(self):
        """Get hyperparameter grids for each model.
        
        Returns:
            Dictionary mapping model names to hyperparameter grids
        """
        return {
            'logreg': {
                'C': [0.1, 1.0, 10.0],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear']
            },
            'rf': {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        }
    
    def train_model(self, model_name, X_train, y_train, X_val, y_val, 
                   use_grid_search=True, cv_folds=5):
        """Train a specific model with optional hyperparameter tuning.
        
        Args:
            model_name: Name of the model to train
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            use_grid_search: Whether to use GridSearchCV
            cv_folds: Number of cross-validation folds
            
        Returns:
            Trained model and performance metrics
        """
        models = self.get_models()
        if model_name not in models:
            raise ValueError(f"Unknown model: {model_name}")
        
        model = models[model_name]
        
        if use_grid_search:
            # Hyperparameter tuning with cross-validation
            param_grid = self.get_hyperparameters()[model_name]
            grid_search = GridSearchCV(
                model, param_grid, cv=cv_folds, scoring='f1', 
                n_jobs=-1
            )
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            print(f"Best parameters for {model_name}: {grid_search.best_params_}")
        else:
            # Train with default parameters
            best_model = model.fit(X_train, y_train)
        
        # Store the best model
        self.best_models[model_name] = best_model
        
        # Evaluate on validation set
        y_pred = best_model.predict(X_val)
        y_pred_proba = best_model.predict_proba(X_val)[:, 1]
        
        metrics = self._calculate_metrics(y_val, y_pred, y_pred_proba)
        
        # Cross-validation scores
        cv_scores = cross_val_score(best_model, X_train, y_train, cv=cv_folds, scoring='f1')
        metrics['cv_f1_mean'] = cv_scores.mean()
        metrics['cv_f1_std'] = cv_scores.std()
        
        # Feature importance
        if hasattr(best_model, 'feature_importances_'):
            self.feature_importance[model_name] = best_model.feature_importances_
        elif hasattr(best_model, 'coef_'):
            self.feature_importance[model_name] = np.abs(best_model.coef_[0])
        
        # SHAP values for model interpretability
        try:
            explainer = shap.TreeExplainer(best_model) if hasattr(best_model, 'tree_') else shap.LinearExplainer(best_model, X_train)
            self.shap_values[model_name] = explainer.shap_values(X_val)
        except Exception as e:
            print(f"Warning: Could not compute SHAP values for {model_name}: {e}")
        
        return best_model, metrics
    
    def train_all_models(self, X_train, y_train, X_val, y_val, **kwargs):
        """Train all available models.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            **kwargs: Additional arguments for train_model
            
        Returns:
            Dictionary mapping model names to performance metrics
        """
        all_metrics = {}
        
        for model_name in self.get_models().keys():
            print(f"\nTraining {model_name}...")
            try:
                model, metrics = self.train_model(
                    model_name, X_train, y_train, X_val, y_val, **kwargs
                )
                all_metrics[model_name] = metrics
                print(f"{model_name} training completed successfully")
            except Exception as e:
                print(f"Error training {model_name}: {e}")
                all_metrics[model_name] = {'error': str(e)}
        
        return all_metrics
    
    def evaluate_on_test(self, X_test, y_test):
        """Evaluate all trained models on test set.
        
        Args:
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dictionary mapping model names to test performance metrics
        """
        test_metrics = {}
        
        for model_name, model in self.best_models.items():
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
            test_metrics[model_name] = metrics
        
        return test_metrics
    
    def _calculate_metrics(self, y_true, y_pred, y_pred_proba):
        """Calculate performance metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            
        Returns:
            Dictionary of performance metrics
        """
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
        }
    
    def save_models(self, output_dir="models"):
        """Save trained models to disk.
        
        Args:
            output_dir: Directory to save models
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        for model_name, model in self.best_models.items():
            model_path = output_path / f"{model_name}_model.joblib"
            joblib.dump(model, model_path)
            print(f"Saved {model_name} to {model_path}")
    
    def save_results(self, metrics, output_dir="reports"):
        """Save training results and metrics.
        
        Args:
            metrics: Dictionary of model metrics
            output_dir: Directory to save results
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save metrics as JSON
        metrics_path = output_path / "metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)
        
        # Save feature importance
        if self.feature_importance:
            importance_data = []
            for model_name, importance in self.feature_importance.items():
                for i, imp in enumerate(importance):
                    importance_data.append({
                        'model': model_name,
                        'feature_index': i,
                        'importance': float(imp)
                    })
            
            importance_df = pd.DataFrame(importance_data)
            importance_path = output_path / "feature_importance.csv"
            importance_df.to_csv(importance_path, index=False)
        
        print(f"Results saved to {output_path}")
    
    def get_best_model(self, metric='f1'):
        """Get the best performing model based on a metric.
        
        Args:
            metric: Metric to use for comparison
            
        Returns:
            Tuple of (best_model_name, best_model_instance)
        """
        if not self.best_models:
            raise ValueError("No models have been trained yet")
        
        best_score = -1
        best_model_name = None
        
        for model_name, metrics in self.models.items():
            if metric in metrics and metrics[metric] > best_score:
                best_score = metrics[metric]
                best_model_name = model_name
        
        if best_model_name is None:
            raise ValueError(f"Metric {metric} not found in any model results")
        
        return best_model_name, self.best_models[best_model_name]
