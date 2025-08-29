"""Generate synthetic patient readmission data for demonstration purposes."""

import pandas as pd
import numpy as np
from pathlib import Path
import yaml


def generate_synthetic_data(n_samples=10000, random_state=42):
    """Generate synthetic patient readmission data.
    
    Args:
        n_samples: Number of patient records to generate
        random_state: Random seed for reproducibility
        
    Returns:
        DataFrame with synthetic patient data
    """
    np.random.seed(random_state)
    
    # Patient demographics
    ages = np.random.normal(65, 15, n_samples)
    ages = np.clip(ages, 18, 95)
    
    genders = np.random.choice(['Male', 'Female'], n_samples, p=[0.48, 0.52])
    
    # Prior admissions and length of stay
    num_prior_admissions = np.random.poisson(1.5, n_samples)
    num_prior_admissions = np.clip(num_prior_admissions, 0, 10)
    
    avg_length_of_stay = np.random.exponential(5, n_samples)
    avg_length_of_stay = np.clip(avg_length_of_stay, 1, 30)
    
    # Comorbidities
    num_comorbidities = np.random.poisson(2, n_samples)
    num_comorbidities = np.clip(num_comorbidities, 0, 8)
    
    # Primary and secondary diagnoses
    primary_diagnoses = [
        'Heart Failure', 'Pneumonia', 'COPD Exacerbation', 'Diabetes Complications',
        'Kidney Disease', 'Stroke', 'Sepsis', 'Gastrointestinal Bleeding',
        'Fracture', 'Cardiac Arrhythmia'
    ]
    # Define probabilities that sum to exactly 1.0
    primary_probs = [0.15, 0.12, 0.11, 0.10, 0.09, 0.08, 0.08, 0.07, 0.06, 0.14]
    primary_dx = np.random.choice(primary_diagnoses, n_samples, p=primary_probs)
    
    secondary_diagnoses = [
        'Hypertension', 'Diabetes', 'Chronic Kidney Disease', 'Coronary Artery Disease',
        'Atrial Fibrillation', 'Anemia', 'Depression', 'Osteoarthritis',
        'Asthma', 'None'
    ]
    secondary_dx = np.random.choice(secondary_diagnoses, n_samples, p=[0.20, 0.18, 0.12, 0.10, 0.08, 0.08, 0.06, 0.05, 0.04, 0.09])
    
    # Discharge disposition
    discharge_dispositions = [
        'Home', 'Skilled Nursing Facility', 'Rehabilitation', 'Hospice',
        'Long-term Care', 'Transfer to Another Hospital'
    ]
    discharge_disposition = np.random.choice(discharge_dispositions, n_samples, p=[0.65, 0.15, 0.10, 0.03, 0.05, 0.02])
    
    # Payer type
    payer_types = ['Private Insurance', 'Medicare', 'Medicaid', 'Self-pay', 'Other']
    payer_type = np.random.choice(payer_types, n_samples, p=[0.35, 0.40, 0.20, 0.03, 0.02])
    
    # Medication count
    med_count = np.random.poisson(6, n_samples)
    med_count = np.clip(med_count, 0, 20)
    
    # Lab abnormal flag
    lab_abnormal_flag = np.random.choice([0, 1], n_samples, p=[0.3, 0.7])
    
    # Primary care follow-up
    has_primary_care_followup = np.random.choice([0, 1], n_samples, p=[0.4, 0.6])
    
    # Generate target variable (readmission within 30 days)
    # Create risk factors based on medical conditions and demographics
    risk_score = (
        (ages > 75) * 0.4 +
        (num_prior_admissions > 2) * 0.5 +
        (avg_length_of_stay > 7) * 0.3 +
        (num_comorbidities > 3) * 0.4 +
        (np.isin(primary_dx, ['Heart Failure', 'Sepsis', 'Stroke'])) * 0.6 +
        (np.isin(secondary_dx, ['Diabetes', 'Chronic Kidney Disease'])) * 0.3 +
        (np.isin(discharge_disposition, ['Skilled Nursing Facility', 'Rehabilitation'])) * 0.2 +
        (payer_type == 'Medicare') * 0.1 +
        (med_count > 8) * 0.2 +
        (lab_abnormal_flag == 1) * 0.2 +
        (has_primary_care_followup == 0) * 0.3
    )
    
    # Add some randomness
    risk_score += np.random.normal(0, 0.3, n_samples)
    
    # Convert to probability and then to binary
    readmission_prob = 1 / (1 + np.exp(-risk_score))
    readmitted_30d = np.random.binomial(1, readmission_prob, n_samples)
    
    # Create DataFrame
    data = pd.DataFrame({
        'patient_id': range(1, n_samples + 1),
        'age': ages,
        'gender': genders,
        'num_prior_admissions': num_prior_admissions,
        'avg_length_of_stay': avg_length_of_stay,
        'num_comorbidities': num_comorbidities,
        'primary_dx': primary_dx,
        'secondary_dx': secondary_dx,
        'discharge_disposition': discharge_disposition,
        'payer_type': payer_type,
        'med_count': med_count,
        'lab_abnormal_flag': lab_abnormal_flag,
        'has_primary_care_followup': has_primary_care_followup,
        'readmitted_30d': readmitted_30d
    })
    
    return data


def save_data(data, output_dir="data"):
    """Save generated data to CSV files.
    
    Args:
        data: DataFrame to save
        output_dir: Directory to save data files
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Save full dataset
    data.to_csv(output_path / "patient_data.csv", index=False)
    
    # Save sample for quick testing (limit to available data)
    sample_size = min(1000, len(data))
    sample_data = data.sample(n=sample_size, random_state=42)
    sample_data.to_csv(output_path / "patient_data_sample.csv", index=False)
    
    # Create data info file
    data_info = {
        'total_records': len(data),
        'features': list(data.columns),
        'target_variable': 'readmitted_30d',
        'categorical_features': ['gender', 'primary_dx', 'secondary_dx', 'discharge_disposition', 'payer_type'],
        'numerical_features': [col for col in data.columns if col not in 
                             ['patient_id', 'gender', 'primary_dx', 'secondary_dx', 'discharge_disposition', 'payer_type', 'readmitted_30d']],
        'binary_features': ['lab_abnormal_flag', 'has_primary_care_followup', 'readmitted_30d'],
        'readmission_rate': data['readmitted_30d'].mean()
    }
    
    with open(output_path / "data_info.yaml", 'w') as f:
        yaml.dump(data_info, f, default_flow_style=False)
    
    print(f"Data saved to {output_path}")
    print(f"Total records: {len(data)}")
    print(f"Readmission rate: {data['readmitted_30d'].mean():.2%}")


if __name__ == "__main__":
    # Generate and save data
    data = generate_synthetic_data(n_samples=10000, random_state=42)
    save_data(data)
