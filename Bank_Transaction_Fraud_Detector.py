import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")

"""
Project Title: Bank Transaction Fraud Detector

Project Description:
This project aims to detect fraudulent banking transactions using a combination of anomaly detection and machine learning (ML) models. It includes data generation, cleaning, exploratory data analysis, model building, and comprehensive evaluation.
"""

def generate_synthetic_data(data_size=100000, fraud_size=500):
    """
    Generates a synthetic dataset for bank transactions with a small number of fraudulent cases.
    
    Args:
        data_size (int): The total number of legitimate transactions.
        fraud_size (int): The total number of fraudulent transactions.
        
    Returns:
        pd.DataFrame: A DataFrame containing the synthetic transaction data.
    """
    print("Generating synthetic dataset for demonstration...")
    np.random.seed(42)
    legit_transactions = pd.DataFrame({
        'Time': np.arange(data_size),
        'V1': np.random.randn(data_size) * 2,
        'V2': np.random.randn(data_size) * 1.5,
        'V3': np.random.randn(data_size) * 1.8,
        'Amount': np.random.rand(data_size) * 1000 + 50,
        'Class': 0
    })
    
    fraud_transactions = pd.DataFrame({
        'Time': np.random.randint(0, data_size, fraud_size),
        'V1': np.random.randn(fraud_size) * 5 - 10,
        'V2': np.random.randn(fraud_size) * 5 + 10,
        'V3': np.random.randn(fraud_size) * 5 - 10,
        'Amount': np.random.rand(fraud_size) * 2000 + 500,
        'Class': 1
    })
    
    df = pd.concat([legit_transactions, fraud_transactions], axis=0).sort_values(by='Time').reset_index(drop=True)
    return df

def prepare_data(df):
    """
    Performs data cleaning and scaling on the input DataFrame.
    
    Args:
        df (pd.DataFrame): The raw transaction data.
        
    Returns:
        pd.DataFrame: The cleaned and scaled DataFrame.
    """
    print("--- Data Cleaning and Preparation ---")
    print("Checking for missing values:")
    print(df.isnull().sum())
    
    print("\nScaling 'Time' and 'Amount' features...")
    scaler = StandardScaler()
    df['Amount'] = scaler.fit_transform(df[['Amount']])
    df['Time'] = scaler.fit_transform(df[['Time']])
    
    print("Data cleaning complete.")
    return df

def perform_eda(df):
    """
    Generates and saves exploratory data analysis charts.
    
    Args:
        df (pd.DataFrame): The cleaned DataFrame.
    """
    print("\n--- Exploratory Data Analysis and Visualization ---")
    
    # Distribution of transaction classes
    plt.figure(figsize=(8, 6))
    sns.countplot(x='Class', data=df)
    plt.title('Distribution of Transaction Classes', fontsize=16)
    plt.xlabel('Class (0: Legitimate, 1: Fraud)', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.xticks(ticks=[0, 1], labels=['Legitimate', 'Fraud'])
    plt.savefig('class_distribution.png')
    print("Generated 'class_distribution.png'")

    # Correlation Heatmap
    plt.figure(figsize=(10, 8))
    corr_matrix = df.corr()
    sns.heatmap(corr_matrix, cmap='coolwarm', annot=True, fmt=".2f")
    plt.title('Correlation Heatmap of Features', fontsize=16)
    plt.savefig('correlation_heatmap.png')
    print("Generated 'correlation_heatmap.png'")

    # Distribution of 'Amount' for each class
    plt.figure(figsize=(12, 6))
    sns.kdeplot(df[df['Class'] == 0]['Amount'], label='Legitimate', fill=True, alpha=0.5)
    sns.kdeplot(df[df['Class'] == 1]['Amount'], label='Fraudulent', fill=True, alpha=0.5)
    plt.title('Amount Distribution by Class', fontsize=16)
    plt.xlabel('Scaled Amount', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.legend()
    plt.savefig('amount_distribution.png')
    print("Generated 'amount_distribution.png'")

def train_models(X_train, y_train, contamination_rate):
    """
    Trains an Isolation Forest and a Random Forest classifier.
    
    Args:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training labels.
        contamination_rate (float): The proportion of outliers in the data for Isolation Forest.
        
    Returns:
        tuple: A tuple containing the trained Isolation Forest model and the Random Forest model.
    """
    print("\n--- Model Building ---")
    
    # Handle Imbalanced Data using SMOTE
    print("Balancing training data using SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    print(f"Original training data shape: {X_train.shape}")
    print(f"Resampled training data shape: {X_train_res.shape}")
    
    # Anomaly Detection with Isolation Forest
    print("\nBuilding Anomaly Detection Model (Isolation Forest)...")
    iso_forest = IsolationForest(contamination=contamination_rate, random_state=42)
    iso_forest.fit(X_train)
    
    # Supervised Classification with Random Forest
    print("Building Supervised Classification Model (Random Forest)...")
    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_classifier.fit(X_train_res, y_train_res)
    
    return iso_forest, rf_classifier

def evaluate_models(iso_forest, rf_classifier, X_test, y_test):
    """
    Evaluates the trained models and prints performance metrics and charts.
    
    Args:
        iso_forest: The trained Isolation Forest model.
        rf_classifier: The trained Random Forest classifier.
        X_test (pd.DataFrame): Testing features.
        y_test (pd.Series): Testing labels.
    """
    print("\n--- Model Evaluation ---")
    
    # Evaluate Isolation Forest
    iso_preds = iso_forest.predict(X_test)
    iso_preds[iso_preds == 1] = 0
    iso_preds[iso_preds == -1] = 1

    print("\nPerformance of Isolation Forest:")
    print(classification_report(y_test, iso_preds))
    print("Confusion Matrix:\n", confusion_matrix(y_test, iso_preds))
    
    # Evaluate Random Forest Classifier
    rf_preds = rf_classifier.predict(X_test)
    rf_probs = rf_classifier.predict_proba(X_test)[:, 1]

    print("\nPerformance of Random Forest Classifier:")
    print(classification_report(y_test, rf_preds))
    print("Confusion Matrix:\n", confusion_matrix(y_test, rf_preds))

    # Calculate ROC-AUC score for Random Forest
    roc_auc = roc_auc_score(y_test, rf_probs)
    print(f"\nROC-AUC Score for Random Forest: {roc_auc:.4f}")
    
    # Plot ROC curve
    fpr, tpr, thresholds = roc_curve(y_test, rf_probs)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.savefig('roc_curve.png')
    print("Generated 'roc_curve.png'")
    
    return roc_auc

def main():
    """
    Main function to run the entire fraud detection process.
    """
    # Define problem
    print("--- Bank Transaction Fraud Detection ---")
    print("Objective: Identify fraudulent transactions in a highly imbalanced dataset.")
    
    # Data Collection & Cleaning
    df = generate_synthetic_data()
    df = prepare_data(df)
    
    # Data Analysis & Charts
    perform_eda(df)
    
    # Split data
    X = df.drop('Class', axis=1)
    y = df['Class']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Model Building
    contamination_rate = df[df['Class'] == 1].shape[0] / df.shape[0]
    iso_forest, rf_classifier = train_models(X_train, y_train, contamination_rate)
    
    # Model Checking
    roc_auc = evaluate_models(iso_forest, rf_classifier, X_test, y_test)
    
    # Results & Insights
    print("\n--- Results and Key Insights ---")
    feature_importances = pd.Series(rf_classifier.feature_importances_, index=X.columns)
    sorted_importances = feature_importances.sort_values(ascending=False)
    print("\nKey Feature Importances from Random Forest:")
    print(sorted_importances)
    
    print("\nGeneral Insights:")
    print(f"The dataset is highly imbalanced, which is a common challenge in fraud detection.")
    print(f"The Random Forest model, with SMOTE for data balancing, shows strong performance with a high ROC-AUC score of {roc_auc:.4f}.")
    print(f"The most important features for fraud detection are 'V1', 'V2', and 'V3', indicating their strong predictive power.")

if __name__ == "__main__":
    main()
