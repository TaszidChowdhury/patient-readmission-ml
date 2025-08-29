"""Feature engineering utilities for patient readmission prediction."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """Feature engineering class for patient readmission prediction."""
    
    def __init__(self, random_state=42):
        """Initialize the feature engineer.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.selected_features = None
        
    def create_age_bands(self, data, age_col='age'):
        """Create age bands for analysis.
        
        Args:
            data: DataFrame with age column
            age_col: Name of age column
            
        Returns:
            DataFrame with age_band column
        """
        data = data.copy()
        data['age_band'] = pd.cut(
            data[age_col], 
            bins=[0, 50, 65, 75, 85, 100], 
            labels=['18-50', '51-65', '66-75', '76-85', '85+']
        )
        return data
    
    def create_length_of_stay_bands(self, data, los_col='avg_length_of_stay'):
        """Create length of stay bands.
        
        Args:
            data: DataFrame with length of stay column
            los_col: Name of length of stay column
            
        Returns:
            DataFrame with los_band column
        """
        data = data.copy()
        data['los_band'] = pd.cut(
            data[los_col],
            bins=[0, 3, 7, 14, 30],
            labels=['1-3 days', '4-7 days', '8-14 days', '15+ days']
        )
        return data
    
    def create_comorbidity_levels(self, data, comorbidity_col='num_comorbidities'):
        """Create comorbidity level categories.
        
        Args:
            data: DataFrame with comorbidity count column
            comorbidity_col: Name of comorbidity count column
            
        Returns:
            DataFrame with comorbidity_level column
        """
        data = data.copy()
        data['comorbidity_level'] = pd.cut(
            data[comorbidity_col],
            bins=[-1, 0, 2, 4, 8],
            labels=['None', 'Low (1-2)', 'Medium (3-4)', 'High (5+)']
        )
        return data
    
    def create_medication_levels(self, data, med_col='med_count'):
        """Create medication count levels.
        
        Args:
            data: DataFrame with medication count column
            med_col: Name of medication count column
            
        Returns:
            DataFrame with medication_level column
        """
        data = data.copy()
        data['medication_level'] = pd.cut(
            data[med_col],
            bins=[-1, 0, 3, 6, 10, 20],
            labels=['None', 'Low (1-3)', 'Medium (4-6)', 'High (7-10)', 'Very High (11+)']
        )
        return data
    
    def create_prior_admission_levels(self, data, prior_col='num_prior_admissions'):
        """Create prior admission levels.
        
        Args:
            data: DataFrame with prior admission count column
            prior_col: Name of prior admission count column
            
        Returns:
            DataFrame with prior_admission_level column
        """
        data = data.copy()
        data['prior_admission_level'] = pd.cut(
            data[prior_col],
            bins=[-1, 0, 1, 3, 10],
            labels=['None', '1', '2-3', '4+']
        )
        return data
    
    def create_diagnosis_severity(self, data):
        """Create diagnosis severity based on primary and secondary diagnoses.
        
        Args:
            data: DataFrame with diagnosis columns
            
        Returns:
            DataFrame with diagnosis_severity column
        """
        data = data.copy()
        
        # Define high-severity diagnoses
        high_severity_primary = ['Heart Failure', 'Sepsis', 'Stroke', 'Gastrointestinal Bleeding']
        high_severity_secondary = ['Chronic Kidney Disease', 'Coronary Artery Disease']
        
        # Calculate severity score
        severity_score = (
            data['primary_dx'].isin(high_severity_primary).astype(int) * 2 +
            data['secondary_dx'].isin(high_severity_secondary).astype(int) * 1
        )
        
        data['diagnosis_severity'] = pd.cut(
            severity_score,
            bins=[-1, 0, 1, 2, 3],
            labels=['Low', 'Medium', 'High', 'Critical']
        )
        
        return data
    
    def create_interaction_features(self, data):
        """Create interaction features between important variables.
        
        Args:
            data: DataFrame with base features
            
        Returns:
            DataFrame with interaction features
        """
        data = data.copy()
        
        # Age × Comorbidity interaction
        data['age_comorbidity_interaction'] = data['age'] * data['num_comorbidities']
        
        # Length of stay × Prior admissions interaction
        data['los_prior_interaction'] = data['avg_length_of_stay'] * data['num_prior_admissions']
        
        # Medication × Comorbidity interaction
        data['med_comorbidity_interaction'] = data['med_count'] * data['num_comorbidities']
        
        # Age × Length of stay interaction
        data['age_los_interaction'] = data['age'] * data['avg_length_of_stay']
        
        # Lab abnormal × Comorbidity interaction
        data['lab_comorbidity_interaction'] = data['lab_abnormal_flag'] * data['num_comorbidities']
        
        return data
    
    def create_risk_score(self, data):
        """Create a composite risk score.
        
        Args:
            data: DataFrame with base features
            
        Returns:
            DataFrame with risk_score column
        """
        data = data.copy()
        
        # Calculate risk score based on multiple factors
        risk_score = (
            (data['age'] > 75) * 0.4 +
            (data['num_prior_admissions'] > 2) * 0.5 +
            (data['avg_length_of_stay'] > 7) * 0.3 +
            (data['num_comorbidities'] > 3) * 0.4 +
            (data['primary_dx'].isin(['Heart Failure', 'Sepsis', 'Stroke'])) * 0.6 +
            (data['secondary_dx'].isin(['Diabetes', 'Chronic Kidney Disease'])) * 0.3 +
            (data['discharge_disposition'].isin(['Skilled Nursing Facility', 'Rehabilitation'])) * 0.2 +
            (data['payer_type'] == 'Medicare') * 0.1 +
            (data['med_count'] > 8) * 0.2 +
            (data['lab_abnormal_flag'] == 1) * 0.2 +
            (data['has_primary_care_followup'] == 0) * 0.3
        )
        
        data['risk_score'] = risk_score
        
        # Create risk categories
        data['risk_category'] = pd.cut(
            risk_score,
            bins=[0, 1, 2, 3, 10],
            labels=['Low Risk', 'Medium Risk', 'High Risk', 'Very High Risk']
        )
        
        return data
    
    def encode_categorical_features(self, data, categorical_cols=None):
        """Encode categorical features using label encoding.
        
        Args:
            data: DataFrame with categorical columns
            categorical_cols: List of categorical column names
            
        Returns:
            DataFrame with encoded categorical features
        """
        data = data.copy()
        
        if categorical_cols is None:
            categorical_cols = [
                'gender', 'primary_dx', 'secondary_dx', 
                'discharge_disposition', 'payer_type'
            ]
        
        for col in categorical_cols:
            if col in data.columns:
                le = LabelEncoder()
                data[col + '_encoded'] = le.fit_transform(data[col].astype(str))
                self.label_encoders[col] = le
        
        return data
    
    def create_one_hot_features(self, data, categorical_cols=None):
        """Create one-hot encoded features.
        
        Args:
            data: DataFrame with categorical columns
            categorical_cols: List of categorical column names
            
        Returns:
            DataFrame with one-hot encoded features
        """
        data = data.copy()
        
        if categorical_cols is None:
            categorical_cols = [
                'gender', 'primary_dx', 'secondary_dx', 
                'discharge_disposition', 'payer_type'
            ]
        
        # Create one-hot encoded columns
        for col in categorical_cols:
            if col in data.columns:
                dummies = pd.get_dummies(data[col], prefix=col, drop_first=True)
                data = pd.concat([data, dummies], axis=1)
        
        return data
    
    def engineer_all_features(self, data):
        """Apply all feature engineering steps.
        
        Args:
            data: DataFrame with raw features
            
        Returns:
            DataFrame with engineered features
        """
        print("Starting feature engineering...")
        
        # Apply all feature engineering steps
        data = self.create_age_bands(data)
        data = self.create_length_of_stay_bands(data)
        data = self.create_comorbidity_levels(data)
        data = self.create_medication_levels(data)
        data = self.create_prior_admission_levels(data)
        data = self.create_diagnosis_severity(data)
        data = self.create_interaction_features(data)
        data = self.create_risk_score(data)
        
        print(f"Feature engineering completed. Shape: {data.shape}")
        return data
    
    def select_features(self, data, target_col='readmitted_30d', k=50):
        """Select top k features using statistical tests.
        
        Args:
            data: DataFrame with features
            target_col: Name of target column
            k: Number of top features to select
            
        Returns:
            DataFrame with selected features
        """
        # Separate features and target
        feature_cols = [col for col in data.columns if col not in ['patient_id', target_col]]
        X = data[feature_cols].select_dtypes(include=[np.number])
        y = data[target_col]
        
        # Handle missing values
        X = X.fillna(X.median())
        
        # Feature selection
        selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
        X_selected = selector.fit_transform(X, y)
        
        # Get selected feature names
        selected_features = X.columns[selector.get_support()].tolist()
        self.selected_features = selected_features
        
        print(f"Selected {len(selected_features)} features out of {len(feature_cols)}")
        
        # Return data with selected features
        selected_cols = ['patient_id'] + selected_features + [target_col]
        return data[selected_cols]
    
    def scale_numerical_features(self, data, exclude_cols=None):
        """Scale numerical features using StandardScaler.
        
        Args:
            data: DataFrame with numerical features
            exclude_cols: Columns to exclude from scaling
            
        Returns:
            DataFrame with scaled features
        """
        data = data.copy()
        
        if exclude_cols is None:
            exclude_cols = ['patient_id', 'readmitted_30d']
        
        # Identify numerical columns
        numerical_cols = data.select_dtypes(include=[np.number]).columns
        numerical_cols = [col for col in numerical_cols if col not in exclude_cols]
        
        # Scale numerical features
        data[numerical_cols] = self.scaler.fit_transform(data[numerical_cols])
        
        print(f"Scaled {len(numerical_cols)} numerical features")
        return data
    
    def get_feature_summary(self, data):
        """Get summary of engineered features.
        
        Args:
            data: DataFrame with engineered features
            
        Returns:
            Dictionary with feature summary
        """
        feature_summary = {
            'total_features': len(data.columns),
            'numerical_features': len(data.select_dtypes(include=[np.number]).columns),
            'categorical_features': len(data.select_dtypes(include=['object', 'category']).columns),
            'binary_features': len(data.select_dtypes(include=[np.number]).columns),
            'feature_categories': {
                'demographics': ['age', 'age_band', 'gender'],
                'medical_history': ['num_prior_admissions', 'prior_admission_level'],
                'current_stay': ['avg_length_of_stay', 'los_band'],
                'comorbidities': ['num_comorbidities', 'comorbidity_level'],
                'diagnoses': ['primary_dx', 'secondary_dx', 'diagnosis_severity'],
                'discharge': ['discharge_disposition', 'payer_type'],
                'medications': ['med_count', 'medication_level'],
                'labs': ['lab_abnormal_flag'],
                'followup': ['has_primary_care_followup'],
                'interactions': [col for col in data.columns if 'interaction' in col],
                'risk': ['risk_score', 'risk_category']
            }
        }
        
        return feature_summary


def engineer_features(data, target_col='readmitted_30d'):
    """Convenience function to engineer all features.
    
    Args:
        data: DataFrame with raw features
        target_col: Name of target column
        
    Returns:
        DataFrame with engineered features
    """
    engineer = FeatureEngineer()
    data_engineered = engineer.engineer_all_features(data)
    
    # Get feature summary
    summary = engineer.get_feature_summary(data_engineered)
    print("Feature Engineering Summary:")
    for category, features in summary['feature_categories'].items():
        print(f"  {category}: {len(features)} features")
    
    return data_engineered
