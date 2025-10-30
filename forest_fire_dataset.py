import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import logging
from pathlib import Path
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

# Load dataset FIRST
df = pd.read_csv('forest_fire_dataset.csv')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'logs/training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ForestFireModelTrainer:
    """
    Production-grade ML pipeline for forest fire prediction.
    Follows MLOps best practices including versioning, validation, and reproducibility.
    """
    
    def __init__(self, dataframe, config_path='config/model_config.json'):
        """Initialize trainer with configuration and dataframe."""
        self.df = dataframe
        self.config = self._load_config(config_path)
        self.model = None
        self.pipeline = None
        self.feature_names = None
        self.metrics = {}
        
        # Create necessary directories
        for dir_path in ['model', 'logs', 'reports', 'config']:
            Path(dir_path).mkdir(exist_ok=True)
    
    def _load_config(self, config_path):
        """Load configuration or use defaults."""
        default_config = {
            'test_size': 0.2,
            'val_size': 0.1,
            'random_state': 42,
            'cv_folds': 5,
            'model_params': {
                'n_estimators': 200,
                'max_depth': 10,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'class_weight': 'balanced'
            },
            'hyperparam_tuning': False
        }
        
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
                logger.info(f"Configuration loaded from {config_path}")
                return {**default_config, **config}
        except FileNotFoundError:
            logger.warning(f"Config file not found. Using default configuration.")
            return default_config
    
    def validate_data(self):
        """Validate data with comprehensive checks."""
        logger.info(f"Validating data. Shape: {self.df.shape}")
        
        # Data validation
        logger.info("Performing data validation...")
        
        # Check for required columns
        if 'fire' not in self.df.columns:
            raise ValueError("Target column 'fire' not found in dataset")
        
        # Log basic statistics
        logger.info(f"Target distribution:\n{self.df['fire'].value_counts(normalize=True)}")
        logger.info(f"Missing values:\n{self.df.isnull().sum()[self.df.isnull().sum() > 0]}")
        logger.info(f"Data types:\n{self.df.dtypes.value_counts()}")
        
        # Check class imbalance
        class_ratio = self.df['fire'].value_counts(normalize=True)
        if class_ratio.min() < 0.1:
            logger.warning(f"Severe class imbalance detected: {class_ratio.to_dict()}")
        
        return self.df
    
    def preprocess_data(self):
        """Feature engineering and preprocessing with proper separation."""
        logger.info("Starting data preprocessing...")
        
        # Drop non-feature columns
        columns_to_drop = ['fire', 'date'] if 'date' in self.df.columns else ['fire']
        X = self.df.drop(columns=columns_to_drop)
        y = self.df['fire']
        
        # Store feature names for later use
        self.feature_names = X.columns.tolist()
        logger.info(f"Features: {self.feature_names}")
        
        # Handle missing values
        if X.isnull().any().any():
            logger.warning("Missing values detected. Applying imputation...")
            X = X.fillna(X.median())
        
        # Detect outliers (for logging purposes)
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            q1, q3 = X[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            outliers = ((X[col] < q1 - 3*iqr) | (X[col] > q3 + 3*iqr)).sum()
            if outliers > 0:
                logger.info(f"Column '{col}': {outliers} potential outliers detected")
        
        return X, y
    
    def split_data(self, X, y):
        """Create train/validation/test splits."""
        logger.info("Splitting data into train/val/test sets...")
        
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, 
            test_size=self.config['test_size'],
            random_state=self.config['random_state'],
            stratify=y
        )
        
        # Second split: separate validation set from training
        val_ratio = self.config['val_size'] / (1 - self.config['test_size'])
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_ratio,
            random_state=self.config['random_state'],
            stratify=y_temp
        )
        
        logger.info(f"Train set: {X_train.shape}, Val set: {X_val.shape}, Test set: {X_test.shape}")
        logger.info(f"Train target dist: {y_train.value_counts(normalize=True).to_dict()}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def build_pipeline(self):
        """Create ML pipeline with preprocessing and model."""
        logger.info("Building ML pipeline...")
        
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', RandomForestClassifier(
                **self.config['model_params'],
                random_state=self.config['random_state'],
                n_jobs=-1
            ))
        ])
        
        return pipeline
    
    def hyperparameter_tuning(self, X_train, y_train):
        """Perform hyperparameter optimization."""
        logger.info("Starting hyperparameter tuning...")
        
        param_grid = {
            'classifier__n_estimators': [100, 200, 300],
            'classifier__max_depth': [8, 10, 12, None],
            'classifier__min_samples_split': [2, 5, 10],
            'classifier__min_samples_leaf': [1, 2, 4]
        }
        
        grid_search = GridSearchCV(
            self.pipeline,
            param_grid,
            cv=self.config['cv_folds'],
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def train_model(self, X_train, y_train):
        """Train the model with cross-validation."""
        logger.info("Training model...")
        
        self.pipeline = self.build_pipeline()
        
        # Perform hyperparameter tuning if enabled
        if self.config.get('hyperparam_tuning', False):
            self.pipeline = self.hyperparameter_tuning(X_train, y_train)
        else:
            # Cross-validation for model assessment
            cv_scores = cross_val_score(
                self.pipeline, X_train, y_train,
                cv=self.config['cv_folds'],
                scoring='f1',
                n_jobs=-1
            )
            logger.info(f"Cross-validation F1 scores: {cv_scores}")
            logger.info(f"Mean CV F1: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            
            # Train on full training set
            self.pipeline.fit(X_train, y_train)
        
        # Extract trained model
        self.model = self.pipeline.named_steps['classifier']
        
        # Log feature importances
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        logger.info(f"\nTop 10 Feature Importances:\n{feature_importance.head(10).to_string()}")
        
        return self.pipeline
    
    def evaluate_model(self, X_val, y_val, X_test, y_test):
        """Comprehensive model evaluation on validation and test sets."""
        logger.info("Evaluating model performance...")
        
        results = {}
        
        for split_name, X_split, y_split in [('Validation', X_val, y_val), ('Test', X_test, y_test)]:
            logger.info(f"\n{'='*50}")
            logger.info(f"{split_name} Set Evaluation")
            logger.info(f"{'='*50}")
            
            # Predictions
            y_pred = self.pipeline.predict(X_split)
            y_pred_proba = self.pipeline.predict_proba(X_split)[:, 1]
            
            # Calculate metrics
            report = classification_report(y_split, y_pred, output_dict=True)
            cm = confusion_matrix(y_split, y_pred)
            roc_auc = roc_auc_score(y_split, y_pred_proba)
            f1 = f1_score(y_split, y_pred)
            
            # Log results
            logger.info(f"\nClassification Report:\n{classification_report(y_split, y_pred)}")
            logger.info(f"Confusion Matrix:\n{cm}")
            logger.info(f"ROC-AUC Score: {roc_auc:.4f}")
            logger.info(f"F1 Score: {f1:.4f}")
            
            # Store metrics
            results[split_name.lower()] = {
                'classification_report': report,
                'confusion_matrix': cm.tolist(),
                'roc_auc': float(roc_auc),
                'f1_score': float(f1)
            }
        
        self.metrics = results
        return results
    
    def save_artifacts(self):
        """Save model, metadata, and evaluation results."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save model
        model_path = f'model/forest_fire_model_{timestamp}.joblib'
        joblib.dump(self.pipeline, model_path)
        logger.info(f"✅ Model saved to '{model_path}'")
        
        # Save latest model (for easy access)
        latest_path = 'model/forest_fire_model_latest.joblib'
        joblib.dump(self.pipeline, latest_path)
        logger.info(f"✅ Latest model saved to '{latest_path}'")
        
        # Save metadata
        metadata = {
            'timestamp': timestamp,
            'model_type': 'RandomForestClassifier',
            'features': self.feature_names,
            'config': self.config,
            'metrics': self.metrics,
            'feature_importances': dict(zip(
                self.feature_names,
                self.model.feature_importances_.tolist()
            ))
        }
        
        metadata_path = f'model/model_metadata_{timestamp}.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        logger.info(f"✅ Metadata saved to '{metadata_path}'")
        
        # Save evaluation report
        report_path = f'reports/evaluation_report_{timestamp}.json'
        with open(report_path, 'w') as f:
            json.dump(self.metrics, f, indent=4)
        logger.info(f"✅ Evaluation report saved to '{report_path}'")
    
    def run_pipeline(self):
        """Execute the complete ML pipeline."""
        try:
            logger.info("="*80)
            logger.info("Starting Forest Fire Model Training Pipeline")
            logger.info("="*80)
            
            # Validate data
            self.validate_data()
            
            # Preprocess
            X, y = self.preprocess_data()
            
            # Split data
            X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(X, y)
            
            # Train model
            self.train_model(X_train, y_train)
            
            # Evaluate
            self.evaluate_model(X_val, y_val, X_test, y_test)
            
            # Save artifacts
            self.save_artifacts()
            
            logger.info("="*80)
            logger.info("✅ Pipeline completed successfully!")
            logger.info("="*80)
            
            return self.pipeline, self.metrics
            
        except Exception as e:
            logger.error(f"❌ Pipeline failed: {str(e)}", exc_info=True)
            raise


def main():
    """Main execution function."""
    # Initialize trainer with pre-loaded dataframe
    trainer = ForestFireModelTrainer(df)
    
    # Run complete pipeline
    pipeline, metrics = trainer.run_pipeline()
    
    # Display final summary
    print("\n" + "="*80)
    print("TRAINING SUMMARY")
    print("="*80)
    print(f"Test F1 Score: {metrics['test']['f1_score']:.4f}")
    print(f"Test ROC-AUC: {metrics['test']['roc_auc']:.4f}")
    print("="*80)


if __name__ == "__main__":
    main()