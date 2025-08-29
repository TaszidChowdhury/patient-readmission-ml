"""Command-line interface for patient readmission prediction."""

import click
import pandas as pd
from pathlib import Path
from src.data.loader import load_and_preprocess
from src.models.trainer import ModelTrainer


@click.group()
def cli():
    """Patient Readmission ML CLI."""
    pass


@cli.command()
@click.option('--model', type=click.Choice(['logreg', 'rf']), default='rf',
              help='Model to train')
@click.option('--seed', type=int, default=42, help='Random seed')
@click.option('--data-path', default='data/patient_data.csv', 
              help='Path to data file')
@click.option('--output-dir', default='reports', help='Output directory for results')
def train(model, seed, data_path, output_dir):
    """Train a machine learning model for patient readmission prediction."""
    click.echo(f"Training {model} model with seed {seed}")
    
    try:
        # Load and preprocess data
        click.echo("Loading and preprocessing data...")
        data_dict = load_and_preprocess(data_path, random_state=seed)
        
        # Initialize trainer
        trainer = ModelTrainer(random_state=seed)
        
        # Train the specified model
        click.echo(f"Training {model} model...")
        trained_model, metrics = trainer.train_model(
            model, 
            data_dict['X_train'], 
            data_dict['y_train'],
            data_dict['X_val'], 
            data_dict['y_val']
        )
        
        # Evaluate on test set
        click.echo("Evaluating on test set...")
        test_metrics = trainer.evaluate_on_test(
            data_dict['X_test'], 
            data_dict['y_test']
        )
        
        # Save results
        click.echo("Saving results...")
        trainer.save_models()
        trainer.save_results({model: test_metrics[model]}, output_dir)
        
        # Display results
        click.echo(f"\n{model.upper()} Model Results:")
        click.echo(f"Test Accuracy: {test_metrics[model]['accuracy']:.3f}")
        click.echo(f"Test F1-Score: {test_metrics[model]['f1']:.3f}")
        click.echo(f"Test ROC-AUC: {test_metrics[model]['roc_auc']:.3f}")
        
        click.echo(f"\nResults saved to {output_dir}/")
        
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.option('--seed', type=int, default=42, help='Random seed')
@click.option('--data-path', default='data/patient_data.csv', 
              help='Path to data file')
@click.option('--output-dir', default='reports', help='Output directory for results')
def train_all(seed, data_path, output_dir):
    """Train all available models and compare performance."""
    click.echo(f"Training all models with seed {seed}")
    
    try:
        # Load and preprocess data
        click.echo("Loading and preprocessing data...")
        data_dict = load_and_preprocess(data_path, random_state=seed)
        
        # Initialize trainer
        trainer = ModelTrainer(random_state=seed)
        
        # Train all models
        click.echo("Training all models...")
        all_metrics = trainer.train_all_models(
            data_dict['X_train'], 
            data_dict['y_train'],
            data_dict['X_val'], 
            data_dict['y_val']
        )
        
        # Evaluate on test set
        click.echo("Evaluating on test set...")
        test_metrics = trainer.evaluate_on_test(
            data_dict['X_test'], 
            data_dict['y_test']
        )
        
        # Save results
        click.echo("Saving results...")
        trainer.save_models()
        trainer.save_results(test_metrics, output_dir)
        
        # Display comparison
        click.echo("\nModel Comparison (Test Set):")
        click.echo("-" * 50)
        for model_name, metrics in test_metrics.items():
            click.echo(f"{model_name.upper()}:")
            click.echo(f"  Accuracy: {metrics['accuracy']:.3f}")
            click.echo(f"  F1-Score: {metrics['f1']:.3f}")
            click.echo(f"  ROC-AUC: {metrics['roc_auc']:.3f}")
            click.echo()
        
        click.echo(f"Results saved to {output_dir}/")
        
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.option('--port', type=int, default=8050, help='Port to serve dashboard')
def serve_dashboard(port):
    """Serve the interactive dashboard."""
    try:
        from src.dashboard import app
        click.echo(f"Starting dashboard on port {port}...")
        app.run_server(debug=True, port=port)
    except ImportError:
        click.echo("Dashboard module not available. Install with: pip install dash")
        raise click.Abort()
    except Exception as e:
        click.echo(f"Error starting dashboard: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.option('--data-path', default='data/patient_data.csv', 
              help='Path to data file')
@click.option('--output-dir', default='data', help='Output directory')
def export_for_bi(data_path, output_dir):
    """Export data in a format suitable for Power BI/Tableau."""
    try:
        click.echo("Loading data...")
        data = pd.read_csv(data_path)
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Export clean data for BI tools
        bi_data = data.copy()
        
        # Add some derived features that might be useful for visualization
        bi_data['age_group'] = pd.cut(bi_data['age'], 
                                     bins=[0, 50, 65, 80, 100], 
                                     labels=['18-50', '51-65', '66-80', '80+'])
        
        bi_data['length_of_stay_group'] = pd.cut(bi_data['avg_length_of_stay'],
                                                bins=[0, 3, 7, 14, 30],
                                                labels=['1-3 days', '4-7 days', '8-14 days', '15+ days'])
        
        bi_data['risk_score'] = (
            (bi_data['age'] > 75) * 0.4 +
            (bi_data['num_prior_admissions'] > 2) * 0.5 +
            (bi_data['avg_length_of_stay'] > 7) * 0.3 +
            (bi_data['num_comorbidities'] > 3) * 0.4 +
            (bi_data['primary_dx'].isin(['Heart Failure', 'Sepsis', 'Stroke'])) * 0.6 +
            (bi_data['secondary_dx'].isin(['Diabetes', 'Chronic Kidney Disease'])) * 0.3 +
            (bi_data['discharge_disposition'].isin(['Skilled Nursing Facility', 'Rehabilitation'])) * 0.2 +
            (bi_data['payer_type'] == 'Medicare') * 0.1 +
            (bi_data['med_count'] > 8) * 0.2 +
            (bi_data['lab_abnormal_flag'] == 1) * 0.2 +
            (bi_data['has_primary_care_followup'] == 0) * 0.3
        )
        
        # Save BI-ready data
        bi_output_path = output_path / "patient_data_bi.csv"
        bi_data.to_csv(bi_output_path, index=False)
        
        # Create metadata file
        metadata = {
            'description': 'Patient readmission data optimized for BI tools',
            'total_records': len(bi_data),
            'features': list(bi_data.columns),
            'suggested_visualizations': [
                'Readmission rate by age group (bar chart)',
                'Readmission rate by length of stay (bar chart)',
                'Risk score distribution (histogram)',
                'Readmission rate by insurance type (pie chart)',
                'Correlation heatmap of numerical features',
                'Readmission rate by discharge disposition (bar chart)',
                'Risk score vs actual readmission (scatter plot)',
                'Monthly readmission trends (line chart)'
            ],
            'key_metrics': [
                'Overall readmission rate',
                'Readmission rate by demographic groups',
                'Average length of stay',
                'Risk score distribution',
                'Feature importance ranking'
            ]
        }
        
        import yaml
        metadata_path = output_path / "bi_metadata.yaml"
        with open(metadata_path, 'w') as f:
            yaml.dump(metadata, f, default_flow_style=False)
        
        click.echo(f"BI-ready data exported to {bi_output_path}")
        click.echo(f"Metadata saved to {metadata_path}")
        
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


if __name__ == '__main__':
    cli()
