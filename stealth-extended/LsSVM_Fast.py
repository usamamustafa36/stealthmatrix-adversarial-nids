# Fast LS-SVM implementation with aggressive optimizations
import numpy as np
import pandas as pd
import os
import requests
import random
import logging
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import sklearn
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, matthews_corrcoef
from sklearn.model_selection import GridSearchCV, train_test_split
import traceback

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s:%(message)s')

def set_seeds(seed=42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass

# Auto-download NSL-KDD
def download_if_not_exists(url, filename):
    if not os.path.exists(filename):
        try:
            logging.info(f"Downloading {filename}...")
            r = requests.get(url)
            r.raise_for_status()
            with open(filename, 'wb') as f:
                f.write(r.content)
            logging.info(f"Saved {filename}.")
        except Exception as e:
            logging.error(f"Failed to download {filename}: {e}")
            raise
    else:
        logging.info(f"{filename} already exists.")

# Download files
download_if_not_exists("https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.csv", "KDDTrain+.csv")
download_if_not_exists("https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.csv", "KDDTest+.csv")

# Define columns
KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate"
]

# Load and preprocess NSL-KDD
def load_data(file_path, encoders=None, scaler=None, fit=True):
    try:
        df = pd.read_csv(file_path, header=None)
    except Exception as e:
        logging.error(f"Failed to load {file_path}: {e}")
        raise
    if df.shape[1] == 43:
        df.columns = KDD_COLUMNS + ['label'] + ['difficulty']
        df.drop('difficulty', axis=1, inplace=True)
    else:
        df.columns = KDD_COLUMNS + ['label']
    df['label'] = df['label'].apply(lambda x: 'normal' if x == 'normal' else 'attack')
    y = (df['label'] == 'attack').astype(int)
    df.drop('label', axis=1, inplace=True)

    cat_cols = ['protocol_type', 'service', 'flag']
    if fit:
        encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            encoders[col] = le
        scaler = MinMaxScaler()
        X = scaler.fit_transform(df)
    else:
        for col in cat_cols:
            le = encoders[col]
            df[col] = le.transform(df[col])
        X = scaler.transform(df)
    return pd.DataFrame(X, columns=KDD_COLUMNS), y, encoders, scaler

# Fast Feature Selection with aggressive optimizations
def select_best_features_fast(X, y, X_val, y_val):
    scores = mutual_info_classif(X, y)
    ranked = np.argsort(scores)[::-1]
    best_score = 0
    best_features = []
    best_n = 0
    
    # AGGRESSIVE OPTIMIZATION: Test only top 5 feature sets instead of 20
    for n in [5, 10, 15, 20]:  # Only test 4 specific feature counts
        selected_features = ranked[:n]
        X_selected = X.iloc[:, selected_features]
        X_val_selected = X_val.iloc[:, selected_features]
        
        # MINIMAL PARAMETER GRID: Only test 2 combinations
        param_grid = {
            'C': [1],           # Only 1 value
            'gamma': ['scale'],  # Only 1 value
            'kernel': ['rbf']    # Only 1 kernel
        }
        
        try:
            # Use all CPU cores for maximum speed
            svm = SVC(probability=True, random_state=42)
            grid_search = GridSearchCV(svm, param_grid, cv=2, scoring='f1', n_jobs=-1, verbose=0)  # Reduced CV folds
            grid_search.fit(X_selected, y)
            
            # Evaluate on validation set
            y_pred = grid_search.predict(X_val_selected)
            f1 = f1_score(y_val, y_pred, zero_division=0)
            
            if f1 > best_score:
                best_score = f1
                best_features = selected_features
                best_n = n
                best_model = grid_search.best_estimator_
                
            logging.info(f"Feature set {n}: F1={f1:.4f}, Best so far: {best_score:.4f}")
                
        except Exception as e:
            logging.warning(f"Feature selection failed for n={n}: {e}")
            continue
    
    logging.info(f"Best feature selection: {best_n} features, F1={best_score:.4f}")
    return best_features, best_model

def save_plots(metrics, save_dir):
    """Save performance visualization plots."""
    try:
        os.makedirs(save_dir, exist_ok=True)
        
        # 1. Confusion Matrix
        plt.figure(figsize=(8, 6))
        cm = metrics['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Normal', 'Attack'], 
                   yticklabels=['Normal', 'Attack'])
        plt.title('LS-SVM (Fast) Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), bbox_inches='tight')
        plt.close()
        
        # 2. Metrics Bar Plot
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1', 'MCC']
        values = [metrics[m] for m in metrics_to_plot]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(metrics_to_plot, values, color=['skyblue', 'lightgreen', 'orange', 'red', 'purple'])
        plt.ylim(0, 1)
        plt.title('LS-SVM (Fast) Performance Metrics')
        plt.ylabel('Score')
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.savefig(os.path.join(save_dir, 'performance_metrics.png'), bbox_inches='tight')
        plt.close()
        
        # 3. FPR/FNR Comparison
        plt.figure(figsize=(8, 6))
        error_rates = ['FPR', 'FNR']
        error_values = [metrics['FPR'], metrics['FNR']]
        
        bars = plt.bar(error_rates, error_values, color=['red', 'orange'])
        plt.ylim(0, 1)
        plt.title('LS-SVM (Fast) Error Rates')
        plt.ylabel('Rate')
        
        for bar, value in zip(bars, error_values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.savefig(os.path.join(save_dir, 'error_rates.png'), bbox_inches='tight')
        plt.close()
        
        logging.info(f"Saved visualization plots to {save_dir}")
        
    except Exception as e:
        logging.error(f"Failed to save plots: {e}")

def main():
    try:
        # Create output directory
        out_dir = "lssvm_fast_results"
        os.makedirs(out_dir, exist_ok=True)
        
        # Load and preprocess data
        logging.info("Loading and preprocessing NSL-KDD data...")
        X_train, y_train, encoders, scaler = load_data("KDDTrain+.csv", fit=True)
        X_test, y_test, _, _ = load_data("KDDTest+.csv", encoders=encoders, scaler=scaler, fit=False)
        
        # OPTIMIZATION: Use smaller dataset for faster training
        logging.info("Using 50% of training data for faster execution...")
        sample_size = len(X_train) // 2
        indices = np.random.choice(len(X_train), sample_size, replace=False)
        X_train_small = X_train.iloc[indices]
        y_train_small = y_train.iloc[indices]
        
        # Split training data for feature selection
        X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
            X_train_small, y_train_small, test_size=0.2, random_state=42, stratify=y_train_small
        )
        
        # Fast feature selection
        logging.info("Performing fast feature selection...")
        best_features, best_model = select_best_features_fast(X_train_split, y_train_split, X_val_split, y_val_split)
        
        if best_features is None or len(best_features) == 0:
            logging.error("Feature selection failed. Using all features.")
            best_features = list(range(X_train.shape[1]))
            best_model = SVC(probability=True, random_state=42)
            best_model.fit(X_train_small, y_train_small)
        
        # Train final model on full training set
        logging.info("Training final fast LS-SVM model...")
        X_train_selected = X_train.iloc[:, best_features]
        X_test_selected = X_test.iloc[:, best_features]
        
        best_model.fit(X_train_selected, y_train)
        
        # Save model and features
        model_path = os.path.join(out_dir, 'ls_svm_fast_model.pkl')
        features_path = os.path.join(out_dir, 'ls_svm_fast_features.pkl')
        
        try:
            import joblib
            joblib.dump(best_model, model_path)
            joblib.dump(best_features, features_path)
            logging.info(f"Saved fast LS-SVM model to {model_path}")
            logging.info(f"Saved selected features to {features_path}")
        except Exception as e:
            logging.error(f"Failed to save model: {e}")
            return
        
        # Evaluation
        logging.info("Evaluating fast LS-SVM model...")
        y_pred = best_model.predict(X_test_selected)
        
        # Calculate metrics
        conf = confusion_matrix(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        mcc = matthews_corrcoef(y_test, y_pred)
        
        # Calculate FPR and FNR
        if conf.shape != (2,2):
            logging.warning(f"Confusion matrix shape is {conf.shape}, expected (2,2). Setting FPR/FNR to 0.")
            fpr = 0.0
            fnr = 0.0
        else:
            fpr = conf[0][1] / (conf[0][1] + conf[0][0]) if (conf[0][1] + conf[0][0]) > 0 else 0.0
            fnr = conf[1][0] / (conf[1][0] + conf[1][1]) if (conf[1][0] + conf[1][1]) > 0 else 0.0
        
        metrics = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1': f1,
            'FPR': fpr,
            'FNR': fnr,
            'MCC': mcc,
            'confusion_matrix': conf
        }
        
        logging.info(f"Fast LS-SVM Metrics: {metrics}")
        
        # Save metrics to CSV
        metrics_df = pd.DataFrame([metrics])
        metrics_csv = os.path.join(out_dir, 'lssvm_fast_metrics.csv')
        metrics_df.to_csv(metrics_csv, index=False)
        logging.info(f"Saved metrics to {metrics_csv}")
        
        # Save visualizations
        plots_dir = os.path.join(out_dir, 'plots')
        save_plots(metrics, plots_dir)
        
        logging.info(f"✅ Fast LS-SVM training and evaluation completed. Results saved to {out_dir}")
        
    except Exception as e:
        logging.error(f"Fast LS-SVM pipeline failed: {e}")
        logging.error(traceback.format_exc())
        return

if __name__ == '__main__':
    main() 