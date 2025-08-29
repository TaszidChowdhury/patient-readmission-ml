"""Comprehensive metrics and evaluation utilities for patient readmission prediction."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve, average_precision_score
)
from sklearn.inspection import permutation_importance
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """Comprehensive model evaluation class."""
    
    def __init__(self, random_state=42):
        """Initialize the model evaluator.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.results = {}
        
    def calculate_all_metrics(self, y_true, y_pred, y_pred_proba, model_name="model"):
        """Calculate all evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            model_name: Name of the model for results storage
            
        Returns:
            Dictionary containing all metrics
        """
        metrics = {}
        
        # Basic classification metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)
        
        # ROC and PR metrics
        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        metrics['average_precision'] = average_precision_score(y_true, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        metrics['tn'], metrics['fp'], metrics['fn'], metrics['tp'] = cm.ravel()
        
        # Derived metrics
        metrics['specificity'] = metrics['tn'] / (metrics['tn'] + metrics['fp']) if (metrics['tn'] + metrics['fp']) > 0 else 0
        metrics['sensitivity'] = metrics['recall']  # Same as recall
        metrics['balanced_accuracy'] = (metrics['sensitivity'] + metrics['specificity']) / 2
        
        # Store results
        self.results[model_name] = metrics
        
        return metrics
    
    def calculate_permutation_importance(self, model, X, y, n_repeats=10, random_state=42):
        """Calculate permutation importance for feature ranking.
        
        Args:
            model: Trained model with predict method
            X: Feature matrix
            y: Target variable
            n_repeats: Number of times to permute each feature
            random_state: Random seed for reproducibility
            
        Returns:
            DataFrame with feature importance scores
        """
        # Calculate permutation importance
        perm_importance = permutation_importance(
            model, X, y, 
            n_repeats=n_repeats, 
            random_state=random_state,
            scoring='f1'
        )
        
        # Create importance DataFrame
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance_mean': perm_importance.importances_mean,
            'importance_std': perm_importance.importances_std
        })
        
        # Sort by importance
        importance_df = importance_df.sort_values('importance_mean', ascending=False)
        
        return importance_df
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name="Model", save_path=None):
        """Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model for the plot title
            save_path: Path to save the plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['No Readmission', 'Readmission'],
                    yticklabels=['No Readmission', 'Readmission'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curve(self, y_true, y_pred_proba, model_name="Model", save_path=None):
        """Plot ROC curve.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            model_name: Name of the model for the plot title
            save_path: Path to save the plot
        """
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_precision_recall_curve(self, y_true, y_pred_proba, model_name="Model", save_path=None):
        """Plot precision-recall curve.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            model_name: Name of the model for the plot title
            save_path: Path to save the plot
        """
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        avg_precision = average_precision_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='darkgreen', lw=2,
                label=f'PR curve (AP = {avg_precision:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {model_name}')
        plt.legend(loc="lower left")
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(self, importance_df, top_n=20, model_name="Model", save_path=None):
        """Plot feature importance.
        
        Args:
            importance_df: DataFrame with feature importance scores
            top_n: Number of top features to display
            model_name: Name of the model for the plot title
            save_path: Path to save the plot
        """
        top_features = importance_df.head(top_n)
        
        plt.figure(figsize=(12, 8))
        bars = plt.barh(range(len(top_features)), top_features['importance_mean'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Permutation Importance')
        plt.title(f'Top {top_n} Feature Importance - {model_name}')
        plt.gca().invert_yaxis()
        
        # Add value labels
        for i, (bar, importance) in enumerate(zip(bars, top_features['importance_mean'])):
            plt.text(importance + 0.001, i, f'{importance:.3f}', 
                     va='center', ha='left')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_comprehensive_report(self, y_true, y_pred, y_pred_proba, model_name="Model"):
        """Create comprehensive evaluation report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            model_name: Name of the model
            
        Returns:
            Dictionary with comprehensive report
        """
        # Calculate all metrics
        metrics = self.calculate_all_metrics(y_true, y_pred, y_pred_proba, model_name)
        
        # Create classification report
        class_report = classification_report(y_true, y_pred, 
                                           target_names=['No Readmission', 'Readmission'],
                                           output_dict=True)
        
        # Create comprehensive report
        report = {
            'model_name': model_name,
            'metrics': metrics,
            'classification_report': class_report,
            'summary': {
                'overall_performance': {
                    'accuracy': f"{metrics['accuracy']:.3f}",
                    'f1_score': f"{metrics['f1']:.3f}",
                    'roc_auc': f"{metrics['roc_auc']:.3f}",
                    'balanced_accuracy': f"{metrics['balanced_accuracy']:.3f}"
                },
                'readmission_detection': {
                    'precision': f"{metrics['precision']:.3f}",
                    'recall': f"{metrics['recall']:.3f}",
                    'specificity': f"{metrics['specificity']:.3f}"
                },
                'confusion_matrix_summary': {
                    'true_negatives': metrics['tn'],
                    'false_positives': metrics['fp'],
                    'false_negatives': metrics['fn'],
                    'true_positives': metrics['tp']
                }
            }
        }
        
        return report
    
    def compare_models(self, model_results, save_path=None):
        """Compare multiple models side by side.
        
        Args:
            model_results: Dictionary with model names as keys and metrics as values
            save_path: Path to save the comparison plot
        """
        # Extract key metrics for comparison
        comparison_data = []
        for model_name, metrics in model_results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'F1-Score': metrics['f1'],
                'ROC-AUC': metrics['roc_auc'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Create comparison plot
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        metrics_to_plot = ['Accuracy', 'F1-Score', 'ROC-AUC', 'Precision', 'Recall']
        
        for i, metric in enumerate(metrics_to_plot):
            bars = axes[i].bar(comparison_df['Model'], comparison_df[metric])
            axes[i].set_title(f'{metric} Comparison')
            axes[i].set_ylabel(metric)
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels
            for bar, value in zip(bars, comparison_df[metric]):
                axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                            f'{value:.3f}', ha='center', va='bottom')
        
        # Remove extra subplot
        axes[-1].remove()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return comparison_df
    
    def export_results(self, output_dir="reports"):
        """Export evaluation results to files.
        
        Args:
            output_dir: Directory to save results
        """
        import json
        from pathlib import Path
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save metrics as JSON
        metrics_path = output_path / "evaluation_metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        # Create summary DataFrame
        summary_data = []
        for model_name, metrics in self.results.items():
            summary_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'F1-Score': metrics['f1'],
                'ROC-AUC': metrics['roc_auc'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'Specificity': metrics['specificity'],
                'Balanced_Accuracy': metrics['balanced_accuracy']
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_path = output_path / "model_comparison_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        
        print(f"Results exported to {output_path}")
        print(f"Metrics: {metrics_path}")
        print(f"Summary: {summary_path}")
        
        return summary_df


def evaluate_model(y_true, y_pred, y_pred_proba, model_name="Model"):
    """Convenience function for model evaluation.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities
        model_name: Name of the model
        
    Returns:
        Dictionary with evaluation results
    """
    evaluator = ModelEvaluator()
    return evaluator.create_comprehensive_report(y_true, y_pred, y_pred_proba, model_name)


def calculate_permutation_importance_simple(model, X, y, n_repeats=10):
    """Simple function to calculate permutation importance.
    
    Args:
        model: Trained model
        X: Feature matrix
        y: Target variable
        n_repeats: Number of permutation repeats
        
    Returns:
        DataFrame with feature importance
    """
    evaluator = ModelEvaluator()
    return evaluator.calculate_permutation_importance(model, X, y, n_repeats)
