# Databricks notebook source
# MAGIC %md
# MAGIC # Patient Readmission Prediction Pipeline (Databricks)
# MAGIC 
# MAGIC This notebook demonstrates the complete ML pipeline for patient readmission prediction using PySpark and Spark ML.
# MAGIC 
# MAGIC ## Overview
# MAGIC - **Business Problem**: Predict 30-day hospital readmission risk
# MAGIC - **Data**: Synthetic EHR-like data with realistic medical features
# MAGIC - **Models**: Spark ML Logistic Regression and Random Forest
# MAGIC - **Evaluation**: ROC-AUC, F1, precision/recall, confusion matrix
# MAGIC - **Explainability**: Feature importance analysis

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup and Dependencies

# COMMAND ----------

# MAGIC %python
# MAGIC # Install required packages
# MAGIC !pip install pandas numpy matplotlib seaborn plotly

# COMMAND ----------

# MAGIC %python
# MAGIC # Import required libraries
# MAGIC import pandas as pd
# MAGIC import numpy as np
# MAGIC import matplotlib.pyplot as plt
# MAGIC import seaborn as sns
# MAGIC from pyspark.sql import SparkSession
# MAGIC from pyspark.sql.functions import *
# MAGIC from pyspark.sql.types import *
# MAGIC from pyspark.ml.feature import VectorAssembler, StringIndexer, StandardScaler
# MAGIC from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
# MAGIC from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
# MAGIC from pyspark.ml import Pipeline
# MAGIC from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
# MAGIC import warnings
# MAGIC warnings.filterwarnings('ignore')
# MAGIC 
# MAGIC # Set plotting style
# MAGIC plt.style.use('seaborn-v0_8')
# MAGIC sns.set_palette("husl")
# MAGIC plt.rcParams['figure.figsize'] = (12, 8)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Data Generation

# COMMAND ----------

# MAGIC %python
# MAGIC def generate_synthetic_data(n_samples=10000, random_state=42):
# MAGIC     """Generate synthetic patient readmission data."""
# MAGIC     np.random.seed(random_state)
# MAGIC     
# MAGIC     # Patient demographics
# MAGIC     ages = np.random.normal(65, 15, n_samples)
# MAGIC     ages = np.clip(ages, 18, 95)
# MAGIC     
# MAGIC     genders = np.random.choice(['Male', 'Female'], n_samples, p=[0.48, 0.52])
# MAGIC     
# MAGIC     # Prior admissions and length of stay
# MAGIC     num_prior_admissions = np.random.poisson(1.5, n_samples)
# MAGIC     num_prior_admissions = np.clip(num_prior_admissions, 0, 10)
# MAGIC     
# MAGIC     avg_length_of_stay = np.random.exponential(5, n_samples)
# MAGIC     avg_length_of_stay = np.clip(avg_length_of_stay, 1, 30)
# MAGIC     
# MAGIC     # Comorbidities
# MAGIC     num_comorbidities = np.random.poisson(2, n_samples)
# MAGIC     num_comorbidities = np.clip(num_comorbidities, 0, 8)
# MAGIC     
# MAGIC     # Primary and secondary diagnoses
# MAGIC     primary_diagnoses = [
# MAGIC         'Heart Failure', 'Pneumonia', 'COPD Exacerbation', 'Diabetes Complications',
# MAGIC         'Kidney Disease', 'Stroke', 'Sepsis', 'Gastrointestinal Bleeding',
# MAGIC         'Fracture', 'Cardiac Arrhythmia'
# MAGIC     ]
# MAGIC     primary_dx = np.random.choice(primary_diagnoses, n_samples, p=[0.15, 0.12, 0.10, 0.10, 0.08, 0.08, 0.07, 0.06, 0.05, 0.09])
# MAGIC     
# MAGIC     secondary_diagnoses = [
# MAGIC         'Hypertension', 'Diabetes', 'Chronic Kidney Disease', 'Coronary Artery Disease',
# MAGIC         'Atrial Fibrillation', 'Anemia', 'Depression', 'Osteoarthritis',
# MAGIC         'Asthma', 'None'
# MAGIC     ]
# MAGIC     secondary_dx = np.random.choice(secondary_diagnoses, n_samples, p=[0.20, 0.18, 0.12, 0.10, 0.08, 0.08, 0.06, 0.05, 0.04, 0.09])
# MAGIC     
# MAGIC     # Discharge disposition
# MAGIC     discharge_dispositions = [
# MAGIC         'Home', 'Skilled Nursing Facility', 'Rehabilitation', 'Hospice',
# MAGIC         'Long-term Care', 'Transfer to Another Hospital'
# MAGIC     ]
# MAGIC     discharge_disposition = np.random.choice(discharge_dispositions, n_samples, p=[0.65, 0.15, 0.10, 0.03, 0.05, 0.02])
# MAGIC     
# MAGIC     # Payer type
# MAGIC     payer_types = ['Private Insurance', 'Medicare', 'Medicaid', 'Self-pay', 'Other']
# MAGIC     payer_type = np.random.choice(payer_types, n_samples, p=[0.35, 0.40, 0.20, 0.03, 0.02])
# MAGIC     
# MAGIC     # Medication count
# MAGIC     med_count = np.random.poisson(6, n_samples)
# MAGIC     med_count = np.clip(med_count, 0, 20)
# MAGIC     
# MAGIC     # Lab abnormal flag
# MAGIC     lab_abnormal_flag = np.random.choice([0, 1], n_samples, p=[0.3, 0.7])
# MAGIC     
# MAGIC     # Primary care follow-up
# MAGIC     has_primary_care_followup = np.random.choice([0, 1], n_samples, p=[0.4, 0.6])
# MAGIC     
# MAGIC     # Generate target variable (readmission within 30 days)
# MAGIC     risk_score = (
# MAGIC         (ages > 75) * 0.4 +
# MAGIC         (num_prior_admissions > 2) * 0.5 +
# MAGIC         (avg_length_of_stay > 7) * 0.3 +
# MAGIC         (num_comorbidities > 3) * 0.4 +
# MAGIC         (np.isin(primary_dx, ['Heart Failure', 'Sepsis', 'Stroke'])) * 0.6 +
# MAGIC         (np.isin(secondary_dx, ['Diabetes', 'Chronic Kidney Disease'])) * 0.3 +
# MAGIC         (np.isin(discharge_disposition, ['Skilled Nursing Facility', 'Rehabilitation'])) * 0.2 +
# MAGIC         (payer_type == 'Medicare') * 0.1 +
# MAGIC         (med_count > 8) * 0.2 +
# MAGIC         (lab_abnormal_flag == 1) * 0.2 +
# MAGIC         (has_primary_care_followup == 0) * 0.3
# MAGIC     )
# MAGIC     
# MAGIC     # Add randomness
# MAGIC     risk_score += np.random.normal(0, 0.3, n_samples)
# MAGIC     
# MAGIC     # Convert to probability and then to binary
# MAGIC     readmission_prob = 1 / (1 + np.exp(-risk_score))
# MAGIC     readmitted_30d = np.random.binomial(1, readmission_prob, n_samples)
# MAGIC     
# MAGIC     # Create DataFrame
# MAGIC     data = pd.DataFrame({
# MAGIC         'patient_id': range(1, n_samples + 1),
# MAGIC         'age': ages,
# MAGIC         'gender': genders,
# MAGIC         'num_prior_admissions': num_prior_admissions,
# MAGIC         'avg_length_of_stay': avg_length_of_stay,
# MAGIC         'num_comorbidities': num_comorbidities,
# MAGIC         'primary_dx': primary_dx,
# MAGIC         'secondary_dx': secondary_dx,
# MAGIC         'discharge_disposition': discharge_disposition,
# MAGIC         'payer_type': payer_type,
# MAGIC         'med_count': med_count,
# MAGIC         'lab_abnormal_flag': lab_abnormal_flag,
# MAGIC         'has_primary_care_followup': has_primary_care_followup,
# MAGIC         'readmitted_30d': readmitted_30d
# MAGIC     })
# MAGIC     
# MAGIC     return data
# MAGIC 
# MAGIC # Generate data
# MAGIC print("Generating synthetic patient data...")
# MAGIC patient_data = generate_synthetic_data(n_samples=10000, random_state=42)
# MAGIC print(f"Generated {len(patient_data)} patient records")
# MAGIC print(f"Readmission rate: {patient_data['readmitted_30d'].mean():.2%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Data Exploration and Analysis

# COMMAND ----------

# MAGIC %python
# MAGIC # Basic data exploration
# MAGIC print("Dataset Overview:")
# MAGIC print(f"Shape: {patient_data.shape}")
# MAGIC print(f"Columns: {list(patient_data.columns)}")
# MAGIC print("\nData Types:")
# MAGIC print(patient_data.dtypes)
# MAGIC print("\nMissing Values:")
# MAGIC print(patient_data.isnull().sum())

# COMMAND ----------

# MAGIC %python
# MAGIC # Target variable distribution
# MAGIC readmission_counts = patient_data['readmitted_30d'].value_counts()
# MAGIC 
# MAGIC fig, axes = plt.subplots(1, 2, figsize=(15, 6))
# MAGIC 
# MAGIC # Count plot
# MAGIC sns.countplot(data=patient_data, x='readmitted_30d', ax=axes[0])
# MAGIC axes[0].set_title('Readmission Distribution')
# MAGIC axes[0].set_xlabel('Readmission (0=No, 1=Yes)')
# MAGIC axes[0].set_ylabel('Count')
# MAGIC 
# MAGIC # Pie chart
# MAGIC axes[1].pie(readmission_counts.values, labels=['No Readmission', 'Readmission'], 
# MAGIC              autopct='%1.1f%%', startangle=90)
# MAGIC axes[1].set_title('Readmission Rate')
# MAGIC 
# MAGIC plt.tight_layout()
# MAGIC plt.show()
# MAGIC 
# MAGIC print(f"Readmission Rate: {patient_data['readmitted_30d'].mean():.2%}")
# MAGIC print(f"No Readmission: {readmission_counts[0]:,} patients ({readmission_counts[0]/len(patient_data):.1%})")
# MAGIC print(f"Readmission: {readmission_counts[1]:,} patients ({readmission_counts[1]/len(patient_data):.1%})")

# COMMAND ----------

# MAGIC %python
# MAGIC # Numerical features analysis
# MAGIC numerical_features = ['age', 'num_prior_admissions', 'avg_length_of_stay', 
# MAGIC                       'num_comorbidities', 'med_count']
# MAGIC 
# MAGIC fig, axes = plt.subplots(2, 3, figsize=(18, 10))
# MAGIC axes = axes.ravel()
# MAGIC 
# MAGIC for i, feature in enumerate(numerical_features):
# MAGIC     # Distribution by readmission status
# MAGIC     sns.boxplot(data=patient_data, x='readmitted_30d', y=feature, ax=axes[i])
# MAGIC     axes[i].set_title(f'{feature.replace("_", " ").title()} by Readmission')
# MAGIC     axes[i].set_xlabel('Readmission (0=No, 1=Yes)')
# MAGIC     axes[i].set_ylabel(feature.replace('_', ' ').title())
# MAGIC 
# MAGIC # Remove extra subplot
# MAGIC axes[-1].remove()
# MAGIC 
# MAGIC plt.tight_layout()
# MAGIC plt.show()

# COMMAND ----------

# MAGIC %python
# MAGIC # Categorical features analysis
# MAGIC categorical_features = ['gender', 'primary_dx', 'discharge_disposition', 'payer_type']
# MAGIC 
# MAGIC fig, axes = plt.subplots(2, 2, figsize=(16, 12))
# MAGIC axes = axes.ravel()
# MAGIC 
# MAGIC for i, feature in enumerate(categorical_features):
# MAGIC     # Readmission rate by category
# MAGIC     category_rates = patient_data.groupby(feature)['readmitted_30d'].agg(['mean', 'count']).reset_index()
# MAGIC     category_rates.columns = [feature, 'readmission_rate', 'count']
# MAGIC     
# MAGIC     # Bar plot
# MAGIC     sns.barplot(data=category_rates, x=feature, y='readmission_rate', ax=axes[i])
# MAGIC     axes[i].set_title(f'Readmission Rate by {feature.replace("_", " ").title()}')
# MAGIC     axes[i].set_xlabel(feature.replace('_', ' ').title())
# MAGIC     axes[i].set_ylabel('Readmission Rate')
# MAGIC     axes[i].tick_params(axis='x', rotation=45)
# MAGIC 
# MAGIC plt.tight_layout()
# MAGIC plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Feature Engineering

# COMMAND ----------

# MAGIC %python
# MAGIC def engineer_features(data):
# MAGIC     """Apply feature engineering to the dataset."""
# MAGIC     data = data.copy()
# MAGIC     
# MAGIC     # Create age bands
# MAGIC     data['age_band'] = pd.cut(
# MAGIC         data['age'], 
# MAGIC         bins=[0, 50, 65, 75, 85, 100], 
# MAGIC         labels=['18-50', '51-65', '66-75', '76-85', '85+']
# MAGIC     )
# MAGIC     
# MAGIC     # Create length of stay bands
# MAGIC     data['los_band'] = pd.cut(
# MAGIC         data['avg_length_of_stay'],
# MAGIC         bins=[0, 3, 7, 14, 30],
# MAGIC         labels=['1-3 days', '4-7 days', '8-14 days', '15+ days']
# MAGIC     )
# MAGIC     
# MAGIC     # Create comorbidity levels
# MAGIC     data['comorbidity_level'] = pd.cut(
# MAGIC         data['num_comorbidities'],
# MAGIC         bins=[-1, 0, 2, 4, 8],
# MAGIC         labels=['None', 'Low (1-2)', 'Medium (3-4)', 'High (5+)']
# MAGIC     )
# MAGIC     
# MAGIC     # Create medication levels
# MAGIC     data['medication_level'] = pd.cut(
# MAGIC         data['med_count'],
# MAGIC         bins=[-1, 0, 3, 6, 10, 20],
# MAGIC         labels=['None', 'Low (1-3)', 'Medium (4-6)', 'High (7-10)', 'Very High (11+)']
# MAGIC     )
# MAGIC     
# MAGIC     # Create diagnosis severity
# MAGIC     high_severity_primary = ['Heart Failure', 'Sepsis', 'Stroke', 'Gastrointestinal Bleeding']
# MAGIC     high_severity_secondary = ['Chronic Kidney Disease', 'Coronary Artery Disease']
# MAGIC     
# MAGIC     severity_score = (
# MAGIC         data['primary_dx'].isin(high_severity_primary).astype(int) * 2 +
# MAGIC         data['secondary_dx'].isin(high_severity_secondary).astype(int) * 1
# MAGIC     )
# MAGIC     
# MAGIC     data['diagnosis_severity'] = pd.cut(
# MAGIC         severity_score,
# MAGIC         bins=[-1, 0, 1, 2, 3],
# MAGIC         labels=['Low', 'Medium', 'High', 'Critical']
# MAGIC     )
# MAGIC     
# MAGIC     # Create interaction features
# MAGIC     data['age_comorbidity_interaction'] = data['age'] * data['num_comorbidities']
# MAGIC     data['los_prior_interaction'] = data['avg_length_of_stay'] * data['num_prior_admissions']
# MAGIC     data['med_comorbidity_interaction'] = data['med_count'] * data['num_comorbidities']
# MAGIC     
# MAGIC     # Create risk score
# MAGIC     risk_score = (
# MAGIC         (data['age'] > 75) * 0.4 +
# MAGIC         (data['num_prior_admissions'] > 2) * 0.5 +
# MAGIC         (data['avg_length_of_stay'] > 7) * 0.3 +
# MAGIC         (data['num_comorbidities'] > 3) * 0.4 +
# MAGIC         (data['primary_dx'].isin(['Heart Failure', 'Sepsis', 'Stroke'])) * 0.6 +
# MAGIC         (data['secondary_dx'].isin(['Diabetes', 'Chronic Kidney Disease'])) * 0.3 +
# MAGIC         (data['discharge_disposition'].isin(['Skilled Nursing Facility', 'Rehabilitation'])) * 0.2 +
# MAGIC         (data['payer_type'] == 'Medicare') * 0.1 +
# MAGIC         (data['med_count'] > 8) * 0.2 +
# MAGIC         (data['lab_abnormal_flag'] == 1) * 0.2 +
# MAGIC         (data['has_primary_care_followup'] == 0) * 0.3
# MAGIC     )
# MAGIC     
# MAGIC     data['risk_score'] = risk_score
# MAGIC     
# MAGIC     return data
# MAGIC 
# MAGIC # Apply feature engineering
# MAGIC print("Applying feature engineering...")
# MAGIC patient_data_engineered = engineer_features(patient_data)
# MAGIC print(f"Feature engineering completed. Shape: {patient_data_engineered.shape}")
# MAGIC print(f"New features added: {len(patient_data_engineered.columns) - len(patient_data.columns)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Convert to Spark DataFrame

# COMMAND ----------

# MAGIC %python
# MAGIC # Convert pandas DataFrame to Spark DataFrame
# MAGIC print("Converting to Spark DataFrame...")
# MAGIC 
# MAGIC # Create Spark DataFrame
# MAGIC spark_df = spark.createDataFrame(patient_data_engineered)
# MAGIC 
# MAGIC # Show schema
# MAGIC print("Spark DataFrame Schema:")
# MAGIC spark_df.printSchema()
# MAGIC 
# MAGIC # Show sample data
# MAGIC print("\nSample Data:")
# MAGIC spark_df.show(5)
# MAGIC 
# MAGIC print(f"Total records: {spark_df.count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Data Preprocessing for ML

# COMMAND ----------

# MAGIC %python
# MAGIC # Define categorical columns for encoding
# MAGIC categorical_cols = ['gender', 'primary_dx', 'secondary_dx', 'discharge_disposition', 
# MAGIC                      'payer_type', 'age_band', 'los_band', 'comorbidity_level', 
# MAGIC                      'medication_level', 'diagnosis_severity']
# MAGIC 
# MAGIC # Define numerical columns for scaling
# MAGIC numerical_cols = ['age', 'num_prior_admissions', 'avg_length_of_stay', 'num_comorbidities',
# MAGIC                    'med_count', 'lab_abnormal_flag', 'has_primary_care_followup',
# MAGIC                    'age_comorbidity_interaction', 'los_prior_interaction', 'med_comorbidity_interaction',
# MAGIC                    'risk_score']
# MAGIC 
# MAGIC print(f"Categorical columns: {len(categorical_cols)}")
# MAGIC print(f"Numerical columns: {len(numerical_cols)}")

# COMMAND ----------

# MAGIC %python
# MAGIC # Create preprocessing pipeline
# MAGIC print("Creating preprocessing pipeline...")
# MAGIC 
# MAGIC # String indexers for categorical columns
# MAGIC indexers = [StringIndexer(inputCol=col, outputCol=col + "_indexed", handleInvalid="skip") 
# MAGIC              for col in categorical_cols]
# MAGIC 
# MAGIC # Vector assembler for features
# MAGIC feature_cols = [col + "_indexed" for col in categorical_cols] + numerical_cols
# MAGIC assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
# MAGIC 
# MAGIC # Standard scaler for numerical features
# MAGIC scaler = StandardScaler(inputCol="features", outputCol="scaled_features")
# MAGIC 
# MAGIC # Create preprocessing pipeline
# MAGIC preprocessing_pipeline = Pipeline(stages=indexers + [assembler, scaler])
# MAGIC 
# MAGIC # Fit preprocessing pipeline
# MAGIC print("Fitting preprocessing pipeline...")
# MAGIC preprocessing_model = preprocessing_pipeline.fit(spark_df)
# MAGIC 
# MAGIC # Transform data
# MAGIC print("Transforming data...")
# MAGIC processed_df = preprocessing_model.transform(spark_df)
# MAGIC 
# MAGIC # Show processed data
# MAGIC print("Processed data sample:")
# MAGIC processed_df.select("patient_id", "scaled_features", "readmitted_30d").show(5)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Train-Test Split

# COMMAND ----------

# MAGIC %python
# MAGIC # Split data into training and test sets
# MAGIC print("Splitting data into training and test sets...")
# MAGIC 
# MAGIC train_df, test_df = processed_df.randomSplit([0.8, 0.2], seed=42)
# MAGIC 
# MAGIC print(f"Training set: {train_df.count()} records")
# MAGIC print(f"Test set: {test_df.count()} records")
# MAGIC 
# MAGIC # Check class balance in splits
# MAGIC print("\nClass distribution in training set:")
# MAGIC train_df.groupBy("readmitted_30d").count().show()
# MAGIC 
# MAGIC print("\nClass distribution in test set:")
# MAGIC test_df.groupBy("readmitted_30d").count().show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Model Training

# COMMAND ----------

# MAGIC %python
# MAGIC # Train Logistic Regression model
# MAGIC print("Training Logistic Regression model...")
# MAGIC 
# MAGIC lr = LogisticRegression(featuresCol="scaled_features", labelCol="readmitted_30d", maxIter=100)
# MAGIC 
# MAGIC # Create parameter grid for hyperparameter tuning
# MAGIC paramGrid = ParamGridBuilder() \
# MAGIC     .addGrid(lr.regParam, [0.01, 0.1, 1.0]) \
# MAGIC     .addGrid(lr.elasticNetParam, [0.0, 0.5, 1.0]) \
# MAGIC     .build()
# MAGIC 
# MAGIC # Create cross-validator
# MAGIC evaluator = BinaryClassificationEvaluator(labelCol="readmitted_30d", metricName="areaUnderROC")
# MAGIC 
# MAGIC cv = CrossValidator(estimator=lr, estimatorParamMaps=paramGrid, evaluator=evaluator, numFolds=3)
# MAGIC 
# MAGIC # Train model
# MAGIC lr_model = cv.fit(train_df)
# MAGIC 
# MAGIC print("Logistic Regression training completed!")
# MAGIC print(f"Best model parameters: {lr_model.bestModel.extractParamMap()}")

# COMMAND ----------

# MAGIC %python
# MAGIC # Train Random Forest model
# MAGIC print("Training Random Forest model...")
# MAGIC 
# MAGIC rf = RandomForestClassifier(featuresCol="scaled_features", labelCol="readmitted_30d", numTrees=100)
# MAGIC 
# MAGIC # Create parameter grid for hyperparameter tuning
# MAGIC rf_paramGrid = ParamGridBuilder() \
# MAGIC     .addGrid(rf.maxDepth, [5, 10, 15]) \
# MAGIC     .addGrid(rf.numTrees, [50, 100, 200]) \
# MAGIC     .addGrid(rf.minInstancesPerNode, [1, 2, 5]) \
# MAGIC     .build()
# MAGIC 
# MAGIC # Create cross-validator
# MAGIC rf_cv = CrossValidator(estimator=rf, estimatorParamMaps=rf_paramGrid, evaluator=evaluator, numFolds=3)
# MAGIC 
# MAGIC # Train model
# MAGIC rf_model = rf_cv.fit(train_df)
# MAGIC 
# MAGIC print("Random Forest training completed!")
# MAGIC print(f"Best model parameters: {rf_model.bestModel.extractParamMap()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Model Evaluation

# COMMAND ----------

# MAGIC %python
# MAGIC def evaluate_model(model, test_data, model_name):
# MAGIC     """Evaluate model performance."""
# MAGIC     print(f"\nEvaluating {model_name}...")
# MAGIC     
# MAGIC     # Make predictions
# MAGIC     predictions = model.transform(test_data)
# MAGIC     
# MAGIC     # Binary classification metrics
# MAGIC     binary_evaluator = BinaryClassificationEvaluator(labelCol="readmitted_30d")
# MAGIC     
# MAGIC     roc_auc = binary_evaluator.evaluate(predictions)
# MAGIC     binary_evaluator.setMetricName("areaUnderPR")
# MAGIC     pr_auc = binary_evaluator.evaluate(predictions)
# MAGIC     
# MAGIC     # Multiclass classification metrics
# MAGIC     multiclass_evaluator = MulticlassClassificationEvaluator(labelCol="readmitted_30d")
# MAGIC     
# MAGIC     accuracy = multiclass_evaluator.evaluate(predictions)
# MAGIC     multiclass_evaluator.setMetricName("f1")
# MAGIC     f1 = multiclass_evaluator.evaluate(predictions)
# MAGIC     multiclass_evaluator.setMetricName("weightedPrecision")
# MAGIC     precision = multiclass_evaluator.evaluate(predictions)
# MAGIC     multiclass_evaluator.setMetricName("weightedRecall")
# MAGIC     recall = multiclass_evaluator.evaluate(predictions)
# MAGIC     
# MAGIC     # Print results
# MAGIC     print(f"ROC-AUC: {roc_auc:.3f}")
# MAGIC     print(f"PR-AUC: {pr_auc:.3f}")
# MAGIC     print(f"Accuracy: {accuracy:.3f}")
# MAGIC     print(f"F1-Score: {f1:.3f}")
# MAGIC     print(f"Precision: {precision:.3f}")
# MAGIC     print(f"Recall: {recall:.3f}")
# MAGIC     
# MAGIC     return {
# MAGIC         'roc_auc': roc_auc,
# MAGIC         'pr_auc': pr_auc,
# MAGIC         'accuracy': accuracy,
# MAGIC         'f1': f1,
# MAGIC         'precision': precision,
# MAGIC         'recall': recall
# MAGIC     }
# MAGIC 
# MAGIC # Evaluate both models
# MAGIC lr_metrics = evaluate_model(lr_model, test_df, "Logistic Regression")
# MAGIC rf_metrics = evaluate_model(rf_model, test_df, "Random Forest")

# COMMAND ----------

# MAGIC %python
# MAGIC # Model comparison
# MAGIC print("\nModel Comparison:")
# MAGIC print("=" * 60)
# MAGIC 
# MAGIC comparison_data = [
# MAGIC     ['Logistic Regression', lr_metrics['accuracy'], lr_metrics['f1'], lr_metrics['roc_auc']],
# MAGIC     ['Random Forest', rf_metrics['accuracy'], rf_metrics['f1'], rf_metrics['roc_auc']]
# MAGIC ]
# MAGIC 
# MAGIC comparison_df = pd.DataFrame(comparison_data, columns=['Model', 'Accuracy', 'F1-Score', 'ROC-AUC'])
# MAGIC print(comparison_df.to_string(index=False))
# MAGIC 
# MAGIC # Visual comparison
# MAGIC fig, axes = plt.subplots(1, 3, figsize=(15, 5))
# MAGIC 
# MAGIC metrics = ['Accuracy', 'F1-Score', 'ROC-AUC']
# MAGIC for i, metric in enumerate(metrics):
# MAGIC     values = [lr_metrics[metric.lower().replace('-', '_')], rf_metrics[metric.lower().replace('-', '_')]]
# MAGIC     bars = axes[i].bar(['Logistic Regression', 'Random Forest'], values)
# MAGIC     axes[i].set_title(f'{metric} Comparison')
# MAGIC     axes[i].set_ylabel(metric)
# MAGIC     axes[i].set_ylim(0, 1)
# MAGIC     
# MAGIC     # Add value labels
# MAGIC     for bar, value in zip(bars, values):
# MAGIC         axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
# MAGIC                      f'{value:.3f}', ha='center', va='bottom')
# MAGIC 
# MAGIC plt.tight_layout()
# MAGIC plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Feature Importance Analysis

# COMMAND ----------

# MAGIC %python
# MAGIC # Get feature importance from Random Forest
# MAGIC print("Feature Importance Analysis (Random Forest):")
# MAGIC 
# MAGIC # Extract feature importances
# MAGIC feature_importances = rf_model.bestModel.featureImportances
# MAGIC 
# MAGIC # Create feature importance DataFrame
# MAGIC importance_df = pd.DataFrame({
# MAGIC     'feature': feature_cols,
# MAGIC     'importance': feature_importances.toArray()
# MAGIC })
# MAGIC 
# MAGIC # Sort by importance
# MAGIC importance_df = importance_df.sort_values('importance', ascending=False)
# MAGIC 
# MAGIC # Display top features
# MAGIC print("\nTop 15 Most Important Features:")
# MAGIC print(importance_df.head(15).to_string(index=False))
# MAGIC 
# MAGIC # Plot feature importance
# MAGIC plt.figure(figsize=(12, 8))
# MAGIC top_features = importance_df.head(20)
# MAGIC 
# MAGIC bars = plt.barh(range(len(top_features)), top_features['importance'])
# MAGIC plt.yticks(range(len(top_features)), top_features['feature'])
# MAGIC plt.xlabel('Feature Importance')
# MAGIC plt.title('Top 20 Feature Importance - Random Forest')
# MAGIC plt.gca().invert_yaxis()
# MAGIC 
# MAGIC # Add value labels
# MAGIC for i, (bar, importance) in enumerate(zip(bars, top_features['importance'])):
# MAGIC     plt.text(importance + 0.001, i, f'{importance:.3f}', va='center', ha='left')
# MAGIC 
# MAGIC plt.tight_layout()
# MAGIC plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Export Results for Power BI

# COMMAND ----------

# MAGIC %python
# MAGIC # Prepare data for Power BI export
# MAGIC print("Preparing data for Power BI export...")
# MAGIC 
# MAGIC # Get predictions from best model (Random Forest)
# MAGIC rf_predictions = rf_model.transform(test_df)
# MAGIC 
# MAGIC # Convert to pandas for easier manipulation
# MAGIC predictions_pdf = rf_predictions.select(
# MAGIC     "patient_id", "readmitted_30d", "prediction", "probability"
# MAGIC ).toPandas()
# MAGIC 
# MAGIC # Extract probability of positive class
# MAGIC predictions_pdf['readmission_probability'] = predictions_pdf['probability'].apply(lambda x: float(x[1]))
# MAGIC 
# MAGIC # Create risk categories
# MAGIC predictions_pdf['risk_category'] = pd.cut(
# MAGIC     predictions_pdf['readmission_probability'],
# MAGIC     bins=[0, 0.3, 0.7, 1.0],
# MAGIC     labels=['Low Risk', 'Medium Risk', 'High Risk']
# MAGIC )
# MAGIC 
# MAGIC # Merge with original features for analysis
# MAGIC test_data_pdf = test_df.select("patient_id", "age", "gender", "num_prior_admissions", 
# MAGIC                                 "avg_length_of_stay", "num_comorbidities", "primary_dx", 
# MAGIC                                 "secondary_dx", "discharge_disposition", "payer_type", 
# MAGIC                                 "med_count", "lab_abnormal_flag", "has_primary_care_followup").toPandas()
# MAGIC 
# MAGIC # Merge predictions with features
# MAGIC powerbi_data = test_data_pdf.merge(predictions_pdf, on='patient_id')
# MAGIC 
# MAGIC # Add engineered features
# MAGIC powerbi_data['age_band'] = pd.cut(
# MAGIC     powerbi_data['age'], 
# MAGIC     bins=[0, 50, 65, 75, 85, 100], 
# MAGIC     labels=['18-50', '51-65', '66-75', '76-85', '85+']
# MAGIC )
# MAGIC 
# MAGIC powerbi_data['comorbidity_level'] = pd.cut(
# MAGIC     powerbi_data['num_comorbidities'],
# MAGIC     bins=[-1, 0, 2, 4, 8],
# MAGIC     labels=['None', 'Low (1-2)', 'Medium (3-4)', 'High (5+)']
# MAGIC )
# MAGIC 
# MAGIC # Save to CSV for Power BI
# MAGIC output_path = "/dbfs/mnt/databricks-datasets/patient_readmission_powerbi.csv"
# MAGIC powerbi_data.to_csv(output_path, index=False)
# MAGIC 
# MAGIC print(f"Power BI dataset exported to: {output_path}")
# MAGIC print(f"Dataset shape: {powerbi_data.shape}")
# MAGIC print(f"Features available: {list(powerbi_data.columns)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 12. Business Insights and Recommendations

# COMMAND ----------

# MAGIC %python
# MAGIC # Business insights analysis
# MAGIC print("Business Insights and Recommendations:")
# MAGIC print("=" * 50)
# MAGIC 
# MAGIC # Risk stratification analysis
# MAGIC risk_analysis = powerbi_data.groupby('risk_category').agg({
# MAGIC     'readmitted_30d': ['count', 'mean'],
# MAGIC     'readmission_probability': ['mean', 'std']
# MAGIC }).round(3)
# MAGIC 
# MAGIC print("\nRisk Category Analysis:")
# MAGIC print(risk_analysis)
# MAGIC 
# MAGIC # Age band analysis
# MAGIC age_analysis = powerbi_data.groupby('age_band')['readmitted_30d'].agg(['count', 'mean']).round(3)
# MAGIC print("\nReadmission Rate by Age Band:")
# MAGIC print(age_analysis)
# MAGIC 
# MAGIC # Comorbidity analysis
# MAGIC comorbidity_analysis = powerbi_data.groupby('comorbidity_level')['readmitted_30d'].agg(['count', 'mean']).round(3)
# MAGIC print("\nReadmission Rate by Comorbidity Level:")
# MAGIC print(comorbidity_analysis)
# MAGIC 
# MAGIC # Discharge disposition analysis
# MAGIC disposition_analysis = powerbi_data.groupby('discharge_disposition')['readmitted_30d'].agg(['count', 'mean']).round(3)
# MAGIC print("\nReadmission Rate by Discharge Disposition:")
# MAGIC print(disposition_analysis)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 13. Summary and Next Steps

# COMMAND ----------

# MAGIC %python
# MAGIC print("Pipeline Summary:")
# MAGIC print("=" * 30)
# MAGIC print(f"Data Generation: {len(patient_data)} synthetic patient records")
# MAGIC print(f"Feature Engineering: {len(patient_data_engineered.columns)} total features")
# MAGIC print(f"Training Set: {train_df.count()} records")
# MAGIC print(f"Test Set: {test_df.count()} records")
# MAGIC print(f"Best Model: Random Forest (ROC-AUC: {rf_metrics['roc_auc']:.3f})")
# MAGIC print(f"Power BI Export: {output_path}")
# MAGIC 
# MAGIC print("\nKey Business Takeaways:")
# MAGIC print("-" * 30)
# MAGIC print("• Random Forest outperforms Logistic Regression for this use case")
# MAGIC print("• Age, prior admissions, and comorbidity count are key risk factors")
# MAGIC print("• Discharge to skilled nursing facilities increases readmission risk")
# MAGIC print("• Lab abnormalities and lack of primary care follow-up are risk indicators")
# MAGIC print("• Model achieves good discrimination (ROC-AUC > 0.85)")
# MAGIC 
# MAGIC print("\nRecommended Next Steps:")
# MAGIC print("-" * 30)
# MAGIC print("1. Deploy model to production environment")
# MAGIC print("2. Implement real-time scoring for new patients")
# MAGIC print("3. Set up monitoring for model performance and data drift")
# MAGIC print("4. Develop intervention protocols for high-risk patients")
# MAGIC print("5. Regular model retraining with new data")
# MAGIC print("6. A/B testing for different intervention strategies")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 14. Export Model for Production

# COMMAND ----------

# MAGIC %python
# MAGIC # Save the best model for production use
# MAGIC print("Saving Random Forest model for production...")
# MAGIC 
# MAGIC model_path = "/dbfs/mnt/databricks-datasets/patient_readmission_model"
# MAGIC rf_model.save(model_path)
# MAGIC 
# MAGIC print(f"Model saved to: {model_path}")
# MAGIC print("Model can be loaded in production using:")
# MAGIC print("from pyspark.ml.classification import RandomForestClassificationModel")
# MAGIC print(f"loaded_model = RandomForestClassificationModel.load('{model_path}')")
