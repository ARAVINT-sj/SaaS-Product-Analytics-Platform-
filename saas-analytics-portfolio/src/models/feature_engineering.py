import pandas as pd
import numpy as np
import sqlite3
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib
import os

class FeatureEngineer:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = None
        
    def load_data_from_db(self):
        """Load data from SQLite database"""
        print("📂 Loading data from database...")
        
        # Connect to database
        conn = sqlite3.connect('data/processed/saas_analytics.db')
        
        # Query the view
        query = """
        SELECT * FROM v_churn_features
        """
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        print(f"   Loaded {len(df)} records")
        return df
    
    def engineer_features(self, df):
        """Create additional features"""
        print("🔧 Engineering new features...")
        df = df.copy()
        
        # Handle potential NaN or infinite values
        df['avg_logins'] = df['avg_logins'].fillna(0)
        df['avg_features_used'] = df['avg_features_used'].fillna(0)
        df['avg_support_tickets'] = df['avg_support_tickets'].fillna(0)
        df['avg_mrr'] = df['avg_mrr'].fillna(0)
        df['total_revenue'] = df['total_revenue'].fillna(0)
        df['months_active'] = df['months_active'].fillna(1)
        
        # Create new features
        df['logins_per_month'] = df['avg_logins'] / df['months_active'].clip(lower=1)
        df['features_per_month'] = df['avg_features_used'] / df['months_active'].clip(lower=1)
        df['support_per_month'] = df['avg_support_tickets'] / df['months_active'].clip(lower=1)
        df['revenue_per_month'] = df['total_revenue'] / df['months_active'].clip(lower=1)
        
        # Tenure categories
        df['tenure_category'] = pd.cut(df['tenure_days'], 
                                       bins=[0, 30, 90, 180, 365, 730],
                                       labels=['<1mo', '1-3mo', '3-6mo', '6-12mo', '>1yr'])
        
        # Is early stage (first 3 months)
        df['is_early_stage'] = (df['tenure_days'] < 90).astype(int)
        
        # Feature usage ratio (relative to plan)
        df['feature_usage_ratio'] = df['avg_features_used'] / 4  # Assuming 4 features max
        
        # Revenue per day
        df['revenue_per_day'] = df['total_revenue'] / df['tenure_days'].clip(lower=1)
        
        print(f"   Created {len(df.columns)} features")
        return df
    
    def prepare_data(self, df, target_col='churned'):
        """Prepare data for modeling"""
        print("🔄 Preparing data for modeling...")
        df = self.engineer_features(df)
        
        # Define numerical features
        numerical_features = [
            'tenure_days', 'avg_mrr', 'total_revenue', 'avg_logins', 
            'avg_features_used', 'avg_support_tickets', 
            'logins_per_month', 'features_per_month', 
            'support_per_month', 'revenue_per_month',
            'feature_usage_ratio', 'is_early_stage', 'revenue_per_day'
        ]
        
        # Define categorical features
        categorical_features = ['plan', 'industry', 'country', 'company_size']
        
        # Handle missing values in numerical features
        for col in numerical_features:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].median())
        
        # Encode categorical variables
        for col in categorical_features:
            le = LabelEncoder()
            df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
        
        # Combine all features
        encoded_columns = [col + '_encoded' for col in categorical_features]
        feature_cols = numerical_features + encoded_columns
        
        # Prepare X and y
        X = df[feature_cols]
        y = df[target_col]
        
        self.feature_columns = feature_cols
        
        # Scale numerical features
        X[numerical_features] = self.scaler.fit_transform(X[numerical_features])
        
        print(f"   Features: {len(feature_cols)}")
        print(f"   Target: churned (churn rate: {y.mean():.2%})")
        
        return X, y, df
    
    def handle_imbalance(self, X, y):
        """Apply SMOTE to handle class imbalance"""
        print("⚖️ Handling class imbalance with SMOTE...")
        smote = SMOTE(random_state=42, sampling_strategy=0.3)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        print(f"   Original shape: {X.shape}")
        print(f"   Resampled shape: {X_resampled.shape}")
        print(f"   New churn rate: {y_resampled.mean():.2%}")
        return X_resampled, y_resampled

if __name__ == "__main__":
    engineer = FeatureEngineer()
    df = engineer.load_data_from_db()
    X, y, df_processed = engineer.prepare_data(df)
    X_resampled, y_resampled = engineer.handle_imbalance(X, y)