"""
Inner Age Prediction Model Training Script
This script generates synthetic dataset and trains a Random Forest model to predict inner age.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import random
import os

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)

def generate_synthetic_data(n_samples=500):
    """
    Generate synthetic dataset for inner age prediction
    
    Args:
        n_samples (int): Number of samples to generate
    
    Returns:
        pd.DataFrame: Generated dataset with features and target
    """
    print(f"Generating {n_samples} synthetic data samples...")
    
    data = []
    
    for i in range(n_samples):
        # Generate actual age (20-80 years)
        actual_age = np.random.randint(20, 81)
        
        # Generate features with some correlation to age and lifestyle
        sleep_hours = np.random.normal(7.5, 1.5)  # 7.5 ± 1.5 hours
        sleep_hours = max(4, min(12, sleep_hours))  # Clamp between 4-12
        
        exercise_frequency = np.random.choice(['daily', 'weekly', 'rarely'], 
                                            p=[0.3, 0.5, 0.2])
        
        diet_quality = np.random.randint(1, 6)  # 1-5 scale
        
        smoking = np.random.choice(['yes', 'no'], p=[0.2, 0.8])
        
        alcohol = np.random.choice(['never', 'occasionally', 'regularly'], 
                                 p=[0.3, 0.5, 0.2])
        
        stress_level = np.random.randint(1, 6)  # 1-5 scale
        
        existing_diseases = np.random.choice(['yes', 'no'], p=[0.25, 0.75])
        
        # BMI calculation (18-35 range)
        bmi = np.random.normal(25, 4)
        bmi = max(18, min(35, bmi))
        
        screen_time = np.random.normal(6, 2.5)  # hours per day
        screen_time = max(1, min(16, screen_time))
        
        water_intake = np.random.normal(2.5, 0.8)  # liters per day
        water_intake = max(1, min(5, water_intake))
        
        mental_health = np.random.randint(1, 6)  # 1-5 scale
        
        # Calculate inner age based on lifestyle factors
        inner_age = actual_age
        
        # Adjust based on lifestyle factors (positive = aging, negative = anti-aging)
        
        # Sleep impact
        if sleep_hours < 6:
            inner_age += np.random.uniform(3, 8)
        elif sleep_hours > 8:
            inner_age -= np.random.uniform(1, 4)
        
        # Exercise impact
        if exercise_frequency == 'daily':
            inner_age -= np.random.uniform(2, 6)
        elif exercise_frequency == 'rarely':
            inner_age += np.random.uniform(2, 7)
        
        # Diet impact
        if diet_quality >= 4:
            inner_age -= np.random.uniform(1, 4)
        elif diet_quality <= 2:
            inner_age += np.random.uniform(2, 5)
        
        # Smoking impact
        if smoking == 'yes':
            inner_age += np.random.uniform(5, 12)
        
        # Alcohol impact
        if alcohol == 'regularly':
            inner_age += np.random.uniform(2, 6)
        elif alcohol == 'never':
            inner_age -= np.random.uniform(1, 3)
        
        # Stress impact
        if stress_level >= 4:
            inner_age += np.random.uniform(2, 6)
        elif stress_level <= 2:
            inner_age -= np.random.uniform(1, 3)
        
        # Diseases impact
        if existing_diseases == 'yes':
            inner_age += np.random.uniform(3, 8)
        
        # BMI impact
        if bmi > 30:  # Obese
            inner_age += np.random.uniform(3, 7)
        elif bmi < 18.5:  # Underweight
            inner_age += np.random.uniform(1, 4)
        elif 18.5 <= bmi <= 25:  # Normal weight
            inner_age -= np.random.uniform(1, 3)
        
        # Screen time impact
        if screen_time > 10:
            inner_age += np.random.uniform(1, 4)
        elif screen_time < 3:
            inner_age -= np.random.uniform(0.5, 2)
        
        # Water intake impact
        if water_intake >= 3:
            inner_age -= np.random.uniform(0.5, 2)
        elif water_intake < 1.5:
            inner_age += np.random.uniform(1, 3)
        
        # Mental health impact
        if mental_health >= 4:
            inner_age -= np.random.uniform(1, 4)
        elif mental_health <= 2:
            inner_age += np.random.uniform(2, 6)
        
        # Add some randomness to make it more realistic
        inner_age += np.random.normal(0, 2)
        
        # Ensure inner_age is reasonable (minimum 15, maximum 100)
        inner_age = max(15, min(100, inner_age))
        
        # Round to 1 decimal place
        inner_age = round(inner_age, 1)
        
        data.append({
            'actual_age': actual_age,
            'sleep_hours': round(sleep_hours, 1),
            'exercise_frequency': exercise_frequency,
            'diet_quality': diet_quality,
            'smoking': smoking,
            'alcohol': alcohol,
            'stress_level': stress_level,
            'existing_diseases': existing_diseases,
            'bmi': round(bmi, 1),
            'screen_time': round(screen_time, 1),
            'water_intake': round(water_intake, 1),
            'mental_health': mental_health,
            'inner_age': inner_age
        })
    
    df = pd.DataFrame(data)
    print(f"Dataset generated with shape: {df.shape}")
    return df

def preprocess_data(df):
    """
    Preprocess the dataset by encoding categorical variables
    
    Args:
        df (pd.DataFrame): Raw dataset
    
    Returns:
        tuple: Processed features (X) and target (y), along with encoders
    """
    print("Preprocessing data...")
    
    # Separate features and target
    X = df.drop('inner_age', axis=1)
    y = df['inner_age']
    
    # Initialize encoders
    encoders = {}
    
    # Encode categorical variables
    categorical_columns = ['exercise_frequency', 'smoking', 'alcohol', 'existing_diseases']
    
    for column in categorical_columns:
        le = LabelEncoder()
        X[column] = le.fit_transform(X[column])
        encoders[column] = le
        print(f"Encoded {column}: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    print(f"Final feature set shape: {X.shape}")
    print(f"Features: {list(X.columns)}")
    
    return X, y, encoders

def train_model(X, y):
    """
    Train Random Forest Regressor model
    
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target variable
    
    Returns:
        tuple: Trained model and test metrics
    """
    print("Training Random Forest model...")
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")
    
    # Initialize and train Random Forest model
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    print(f"\nModel Performance:")
    print(f"R² Score: {r2:.4f}")
    print(f"Mean Absolute Error: {mae:.4f} years")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\nTop 5 Most Important Features:")
    for idx, row in feature_importance.head().iterrows():
        print(f"{row['feature']}: {row['importance']:.4f}")
    
    return model, {'r2_score': r2, 'mae': mae}

def save_model_and_encoders(model, encoders):
    """
    Save the trained model and encoders
    
    Args:
        model: Trained Random Forest model
        encoders (dict): Dictionary of label encoders
    """
    print("Saving model and encoders...")
    
    # Save model
    model_path = 'inner_age_model.pkl'
    joblib.dump(model, model_path)
    print(f"Model saved to: {model_path}")
    
    # Save encoders
    encoders_path = 'encoders.pkl'
    joblib.dump(encoders, encoders_path)
    print(f"Encoders saved to: {encoders_path}")

def main():
    """
    Main function to run the entire training pipeline
    """
    print("=== Inner Age Prediction Model Training ===")
    print("Starting model training pipeline...\n")
    
    # Generate synthetic dataset
    df = generate_synthetic_data(n_samples=500)
    
    # Display basic statistics
    print(f"\nDataset Statistics:")
    print(f"Inner age range: {df['inner_age'].min():.1f} - {df['inner_age'].max():.1f} years")
    print(f"Mean inner age: {df['inner_age'].mean():.1f} years")
    print(f"Actual age range: {df['actual_age'].min()} - {df['actual_age'].max()} years")
    print(f"Mean actual age: {df['actual_age'].mean():.1f} years")
    
    # Preprocess data
    X, y, encoders = preprocess_data(df)
    
    # Train model
    model, metrics = train_model(X, y)
    
    # Save model and encoders
    save_model_and_encoders(model, encoders)
    
    print(f"\n=== Training Complete ===")
    print(f"Model trained successfully with R² = {metrics['r2_score']:.4f}")
    print(f"Ready for deployment!")

if __name__ == "__main__":
    main()