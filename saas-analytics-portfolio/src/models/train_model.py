import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import os
from feature_engineering import FeatureEngineer

class ChurnModelTrainer:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_importance = None
        self.X_test = None
        self.y_test = None
        
    def train_models(self, X, y):
        """Train multiple models and compare"""
        print("\n" + "="*50)
        print("Training Machine Learning Models")
        print("="*50)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        self.X_test = X_test
        self.y_test = y_test
        
        # Define models
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'XGBoost': XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42, use_label_encoder=False, eval_metric='logloss')
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\n🔄 Training {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            
            # Evaluate
            accuracy = accuracy_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_prob)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'roc_auc': roc_auc,
                'classification_report': classification_report(y_test, y_pred, output_dict=True)
            }
            
            print(f"   ✅ Accuracy: {accuracy:.4f}")
            print(f"   ✅ ROC-AUC: {roc_auc:.4f}")
        
        # Find best model
        best_name = max(results, key=lambda x: results[x]['roc_auc'])
        self.best_model = results[best_name]['model']
        self.best_model_name = best_name
        self.results = results
        
        # Store feature importance if available
        if hasattr(self.best_model, 'feature_importances_'):
            self.feature_importance = pd.DataFrame({
                'feature': X.columns,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=False)
        
        print("\n" + "="*50)
        print(f"🏆 Best model: {best_name}")
        print(f"   ROC-AUC: {results[best_name]['roc_auc']:.4f}")
        print(f"   Accuracy: {results[best_name]['accuracy']:.4f}")
        print("="*50)
        
        return results
    
    def hyperparameter_tuning(self, X_train, y_train):
        """Fine-tune the best model"""
        print("\n" + "="*50)
        print("Hyperparameter Tuning")
        print("="*50)
        
        if self.best_model_name == 'XGBoost':
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.3],
                'subsample': [0.8, 1.0]
            }
        elif self.best_model_name == 'Random Forest':
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [5, 10, None],
                'min_samples_split': [2, 5, 10]
            }
        else:
            param_grid = {
                'C': [0.1, 1.0, 10.0],
                'penalty': ['l1', 'l2']
            }
        
        print(f"🔍 Searching best parameters for {self.best_model_name}...")
        grid_search = GridSearchCV(self.best_model, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        self.best_model = grid_search.best_estimator_
        print(f"✅ Best parameters: {grid_search.best_params_}")
        print(f"✅ Best cross-validation score: {grid_search.best_score_:.4f}")
        
        return grid_search
    
    def plot_results(self):
        """Visualize model results"""
        print("\n📊 Generating visualizations...")
        
        if self.best_model is None:
            print("No model trained yet")
            return
        
        # Create reports folder if it doesn't exist
        os.makedirs('reports/figures', exist_ok=True)
        
        # Predictions
        y_pred = self.best_model.predict(self.X_test)
        y_prob = self.best_model.predict_proba(self.X_test)[:, 1]
        
        # Figure 1: Confusion Matrix
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        cm = confusion_matrix(self.y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title(f'Confusion Matrix - {self.best_model_name}')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # Figure 2: ROC Curve
        fpr, tpr, _ = roc_curve(self.y_test, y_prob)
        axes[1].plot(fpr, tpr, label=f'ROC-AUC: {roc_auc_score(self.y_test, y_prob):.4f}')
        axes[1].plot([0, 1], [0, 1], 'k--')
        axes[1].set_xlabel('False Positive Rate')
        axes[1].set_ylabel('True Positive Rate')
        axes[1].set_title('ROC Curve')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Figure 3: Feature Importance
        if self.feature_importance is not None:
            top_features = self.feature_importance.head(10)
            sns.barplot(data=top_features, x='importance', y='feature', ax=axes[2], palette='viridis')
            axes[2].set_title(f'Top 10 Feature Importances - {self.best_model_name}')
            axes[2].set_xlabel('Importance')
            axes[2].set_ylabel('Feature')
        
        plt.tight_layout()
        plt.savefig('reports/figures/model_results.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: reports/figures/model_results.png")
        plt.show()
        
        # Print classification report
        print("\n📋 Classification Report:")
        print(classification_report(self.y_test, y_pred))
    
    def save_model(self):
        """Save the trained model and artifacts"""
        print("\n💾 Saving model...")
        
        # Create models folder if it doesn't exist
        os.makedirs('models', exist_ok=True)
        
        # Save model
        joblib.dump(self.best_model, 'models/churn_model.pkl')
        
        # Save feature columns
        with open('models/feature_columns.json', 'w') as f:
            json.dump(list(self.X_test.columns), f)
        
        # Save model metadata
        metadata = {
            'model_name': self.best_model_name,
            'accuracy': self.results[self.best_model_name]['accuracy'],
            'roc_auc': self.results[self.best_model_name]['roc_auc'],
            'features': list(self.X_test.columns),
            'feature_count': len(self.X_test.columns)
        }
        with open('models/model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print("   ✅ Saved: models/churn_model.pkl")
        print("   ✅ Saved: models/feature_columns.json")
        print("   ✅ Saved: models/model_metadata.json")
        print("\n✅ Model saved successfully!")

if __name__ == "__main__":
    # Load and prepare data
    engineer = FeatureEngineer()
    df = engineer.load_data_from_db()
    X, y, df_processed = engineer.prepare_data(df)
    X_resampled, y_resampled = engineer.handle_imbalance(X, y)
    
    # Train models
    trainer = ChurnModelTrainer()
    results = trainer.train_models(X_resampled, y_resampled)
    
    # Hyperparameter tuning
    X_train, X_test, y_train, y_test = train_test_split(
        X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
    )
    trainer.hyperparameter_tuning(X_train, y_train)
    
    # Visualize and save
    trainer.plot_results()
    trainer.save_model()
    
    print("\n" + "="*50)
    print("🎉 Phase 3 Complete!")
    print("="*50)