# DLNID implementation based on Fu et al., 2022
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, matthews_corrcoef
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import os
import requests
import random
import logging
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid Qt issues
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
import traceback
from matplotlib.patches import Wedge, Circle

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s:%(message)s')

# Set random seeds for reproducibility
def set_seeds(seed=42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

# Auto-download NSL-KDD files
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

# Download if missing
download_if_not_exists("https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.csv", "KDDTrain+.csv")
download_if_not_exists("https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.csv", "KDDTest+.csv")

# NSL-KDD columns (excluding label)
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
def load_nsl_kdd(file_path):
    """Load and preprocess NSL-KDD data from a CSV file."""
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
    X = df.drop('label', axis=1)
    return X, y

# One-hot encode categoricals and scale
def preprocess(X_train, X_test):
    """One-hot encode categoricals and scale numerics."""
    cat_cols = ['protocol_type', 'service', 'flag']
    num_cols = [col for col in X_train.columns if col not in cat_cols]

    enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    enc.fit(X_train[cat_cols])
    scaler = MinMaxScaler()
    scaler.fit(X_train[num_cols])

    def transform(X):
        X_cat = enc.transform(X[cat_cols])
        X_num = scaler.transform(X[num_cols])
        return np.hstack([X_num, X_cat])

    return transform(X_train), transform(X_test), enc, scaler

# Autoencoder for compression
def build_autoencoder(input_dim):
    """Builds an autoencoder for feature compression."""
    input_layer = layers.Input(shape=(input_dim,))
    encoded = layers.Dense(input_dim // 2, activation='relu')(input_layer)
    encoded = layers.Dense(input_dim // 4, activation='relu')(encoded)
    decoded = layers.Dense(input_dim // 2, activation='relu')(encoded)
    decoded = layers.Dense(input_dim, activation='sigmoid')(decoded)
    
    autoencoder = models.Model(input_layer, decoded)
    encoder = models.Model(input_layer, encoded)
    
    autoencoder.compile(optimizer='adam', loss='mse')
    return autoencoder, encoder

# CBAM (Convolutional Block Attention Module)
def cbam_block(input_tensor):
    """Implements CBAM attention mechanism."""
    # Channel attention
    avg_pool = layers.GlobalAveragePooling1D()(input_tensor)
    max_pool = layers.GlobalMaxPooling1D()(input_tensor)
    concat = layers.Concatenate()([avg_pool, max_pool])
    dense = layers.Dense(input_tensor.shape[-1], activation='sigmoid')(concat)
    scale = layers.Reshape((1, input_tensor.shape[-1]))(dense)
    channel_attended = layers.Multiply()([input_tensor, scale])
    return channel_attended

def build_dlnid(input_shape):
    """Builds the DLNID model with CNN + LSTM + Attention."""
    inp = layers.Input(shape=(input_shape, 1))
    
    # CNN layers
    conv1 = layers.Conv1D(64, 3, activation='relu', padding='same')(inp)
    conv1 = layers.BatchNormalization()(conv1)
    conv1 = cbam_block(conv1)
    conv1 = layers.MaxPooling1D(2)(conv1)
    
    conv2 = layers.Conv1D(128, 3, activation='relu', padding='same')(conv1)
    conv2 = layers.BatchNormalization()(conv2)
    conv2 = cbam_block(conv2)
    conv2 = layers.MaxPooling1D(2)(conv2)
    
    # LSTM layers
    lstm1 = layers.LSTM(128, return_sequences=True)(conv2)
    lstm2 = layers.LSTM(64, return_sequences=False)(lstm1)
    
    # Dense layers
    dense1 = layers.Dense(128, activation='relu')(lstm2)
    dense1 = layers.Dropout(0.5)(dense1)
    dense2 = layers.Dense(64, activation='relu')(dense1)
    dense2 = layers.Dropout(0.3)(dense2)
    output = layers.Dense(1, activation='sigmoid')(dense2)
    
    model = models.Model(inp, output)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def save_metrics_csv(metrics_dict, out_csv):
    """Save metrics to CSV file."""
    pd.DataFrame([metrics_dict]).to_csv(out_csv, index=False)
    logging.info(f"Saved metrics to {out_csv}")

def save_comparison_plot(dlnid_metrics, lssvm_metrics, out_path):
    """Save comparison plot between DLNID and LS-SVM."""
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'MCC']
    dlnid_values = [dlnid_metrics[m] for m in metrics]
    lssvm_values = [lssvm_metrics[m] for m in metrics]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    plt.figure(figsize=(10, 6))
    plt.bar(x - width/2, dlnid_values, width, label='DLNID', color='skyblue')
    plt.bar(x + width/2, lssvm_values, width, label='LS-SVM', color='lightgreen')
    
    plt.xlabel('Metrics')
    plt.ylabel('Score')
    plt.title('DLNID vs LS-SVM Performance Comparison')
    plt.xticks(x, metrics)
    plt.legend()
    plt.ylim(0, 1)
    
    # Add value labels on bars
    for i, (d_val, l_val) in enumerate(zip(dlnid_values, lssvm_values)):
        plt.text(i - width/2, d_val + 0.01, f'{d_val:.3f}', ha='center', va='bottom')
        plt.text(i + width/2, l_val + 0.01, f'{l_val:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    logging.info(f"Saved comparison plot to {out_path}")

def main():
    try:
        set_seeds(42)
        
        # Create output directory with timestamp
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        out_dir = f"dlnid_results_{timestamp}"
        os.makedirs(out_dir, exist_ok=True)
        
        # Load data
        logging.info("Loading NSL-KDD data...")
        X_train, y_train = load_nsl_kdd("KDDTrain+.csv")
        X_test, y_test = load_nsl_kdd("KDDTest+.csv")
        
        # Preprocess
        logging.info("Preprocessing data...")
        X_train_proc, X_test_proc, onehot_encoder, scaler = preprocess(X_train, X_test)
        
        # Autoencoder compression
        logging.info("Training autoencoder for feature compression...")
        autoencoder, encoder = build_autoencoder(X_train_proc.shape[1])
        autoencoder.fit(X_train_proc, X_train_proc, epochs=10, batch_size=64, verbose=0)
        
        # Encode features
        X_train_encoded = encoder.predict(X_train_proc)
        X_test_encoded = encoder.predict(X_test_proc)
        
        # Reshape for Conv1D input
        X_train_reshaped = np.expand_dims(X_train_encoded, axis=-1)
        X_test_reshaped = np.expand_dims(X_test_encoded, axis=-1)
        
        # Build and train DLNID
        logging.info("Training DLNID model...")
        dlnid_model = build_dlnid(X_train_reshaped.shape[1])
        dlnid_model.fit(X_train_reshaped, y_train, epochs=30, batch_size=64, validation_split=0.2,
                        callbacks=[callbacks.EarlyStopping(patience=3)], verbose=1)
        
        # Save model
        model_path = os.path.join(out_dir, 'dlnid_model.h5')
        try:
            dlnid_model.save(model_path)
            logging.info(f"Saved DLNID model to {model_path}")
        except Exception as e:
            logging.exception(f"Failed to save DLNID model to {model_path}")
            return
        
        # Save encoders for evaluator compatibility
        encoders_dict = {
            'onehot': onehot_encoder,
            'scaler': scaler,
            'columns': KDD_COLUMNS
        }
        encoders_path = os.path.join(out_dir, 'encoders.pkl')
        try:
            import joblib
            joblib.dump(encoders_dict, encoders_path)
            logging.info(f"Saved encoders to {encoders_path}")
        except Exception as e:
            logging.exception(f"Failed to save encoders to {encoders_path}")
        
        # Evaluation
        logging.info("Evaluating DLNID model...")
        y_pred = (dlnid_model.predict(X_test_reshaped) > 0.5).astype(int).flatten()
        cm = confusion_matrix(y_test, y_pred)
        
        if cm.shape != (2,2):
            logging.warning(f"Confusion matrix shape is {cm.shape}, expected (2,2). Setting FPR/FNR to 0.")
            fpr = 0.0
            fnr = 0.0
        else:
            fpr = cm[0][1] / (cm[0][1] + cm[0][0]) if (cm[0][1] + cm[0][0]) > 0 else 0.0
            fnr = cm[1][0] / (cm[1][0] + cm[1][1]) if (cm[1][0] + cm[1][1]) > 0 else 0.0
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        mcc = matthews_corrcoef(y_test, y_pred)
        
        metrics_dict = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1': f1,
            'FPR': fpr,
            'FNR': fnr,
            'MCC': mcc
        }
        
        logging.info(f"DLNID Metrics: {metrics_dict}")
        
        # Save metrics CSV
        metrics_csv = os.path.join(out_dir, 'dlnid_metrics.csv')
        try:
            save_metrics_csv(metrics_dict, metrics_csv)
        except Exception as e:
            logging.exception(f"Failed to save metrics CSV to {metrics_csv}")
            return
        
        # Save visualizations
        save_dir = os.path.join(out_dir, 'performance_metrics')
        try:
            os.makedirs(save_dir, exist_ok=True)
        except Exception as e:
            logging.exception(f"Failed to create metrics output directory {save_dir}")
            return
        
        try:
            # 1. Accuracy: Gauge chart
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.set_xlim(-1, 1)
            ax.set_ylim(-0.1, 1.1)
            ax.axis('off')
            theta = acc * 180
            ax.annotate(f"Accuracy\n{acc:.2%}", xy=(0, 0.7), fontsize=14, ha='center')
            ax.add_patch(Circle((0, 0), 0.7, color='lightgray', fill=False, lw=10))
            ax.add_patch(Wedge((0, 0), 0.7, 0, theta, color='green', lw=0))
            ax.plot([0, 0.7 * np.cos(np.deg2rad(theta))], [0, 0.7 * np.sin(np.deg2rad(theta))], color='red', lw=3)
            plt.title('Accuracy Gauge')
            plt.savefig(os.path.join(save_dir, 'accuracy_gauge.png'), bbox_inches='tight')
            plt.close()
            
            # 2. Precision: Horizontal bar
            plt.figure(figsize=(4, 2))
            plt.barh(['Precision'], [prec], color='skyblue')
            plt.xlim(0, 1)
            plt.title('Precision')
            plt.xlabel('Score')
            plt.savefig(os.path.join(save_dir, 'precision_barh.png'), bbox_inches='tight')
            plt.close()
            
            # 3. Recall: Vertical bar
            plt.figure(figsize=(2, 4))
            plt.bar(['Recall'], [rec], color='orange')
            plt.ylim(0, 1)
            plt.title('Recall')
            plt.ylabel('Score')
            plt.savefig(os.path.join(save_dir, 'recall_bar.png'), bbox_inches='tight')
            plt.close()
            
            # 4. F1 Score: Pie chart
            plt.figure(figsize=(3, 3))
            plt.pie([f1, 1-f1], labels=[f'F1: {f1:.2f}', ''], colors=['purple', 'lightgray'], startangle=90, autopct='%1.1f%%')
            plt.title('F1 Score')
            plt.savefig(os.path.join(save_dir, 'f1_pie.png'), bbox_inches='tight')
            plt.close()
            
            # 5. FPR: Donut chart
            plt.figure(figsize=(3, 3))
            plt.pie([fpr, 1-fpr], labels=[f'FPR: {fpr:.2f}', ''], colors=['red', 'lightgray'], startangle=90, wedgeprops=dict(width=0.4))
            plt.title('False Positive Rate (FPR)')
            plt.savefig(os.path.join(save_dir, 'fpr_donut.png'), bbox_inches='tight')
            plt.close()
            
            # 6. FNR: Lollipop plot
            plt.figure(figsize=(4, 2))
            plt.stem([0], [fnr], basefmt=" ")
            plt.xticks([0], ['FNR'])
            plt.ylim(0, 1)
            plt.title('False Negative Rate (FNR)')
            plt.ylabel('Score')
            plt.savefig(os.path.join(save_dir, 'fnr_lollipop.png'), bbox_inches='tight')
            plt.close()
            
            # 7. MCC: Scatter plot
            plt.figure(figsize=(3, 3))
            plt.scatter([0], [mcc], color='teal', s=200)
            plt.xlim(-1, 1)
            plt.ylim(-1, 1)
            plt.axhline(0, color='gray', linestyle='--')
            plt.axvline(0, color='gray', linestyle='--')
            plt.title('Matthews Corr. Coef. (MCC)')
            plt.annotate(f"{mcc:.2f}", (0, mcc), textcoords="offset points", xytext=(0,10), ha='center', fontsize=12)
            plt.xlabel('MCC')
            plt.ylabel('Value')
            plt.savefig(os.path.join(save_dir, 'mcc_scatter.png'), bbox_inches='tight')
            plt.close()
            
            # 8. Confusion Matrix: Heatmap
            plt.figure(figsize=(4, 3))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
            plt.title('Confusion Matrix')
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            plt.savefig(os.path.join(save_dir, 'confusion_matrix_heatmap.png'), bbox_inches='tight')
            plt.close()
            
            logging.info(f"Saved all performance visualizations to {save_dir}")
            
        except Exception as e:
            logging.exception(f"Failed to save one or more visualization plots: {e}")
        
        logging.info(f"✅ DLNID training and evaluation completed. Results saved to {out_dir}")
        
    except Exception as e:
        logging.error(f"DLNID pipeline failed: {e}")
        logging.error(traceback.format_exc())
        return

if __name__ == '__main__':
    main()
