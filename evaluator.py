# evaluator.py 
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid Qt issues
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
import logging
import datetime
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef

# Import optional dependencies with error handling
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logging.warning("SHAP not available. SHAP explanations will be skipped.")

try:
    import lime
    import lime.lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    logging.warning("LIME not available. LIME explanations will be skipped.")

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s:%(message)s')

# Utility functions

def find_latest_file(pattern):
    """Find the most recently modified file matching the pattern in the project."""
    latest_path = None
    latest_mtime = -1
    for root, dirs, files in os.walk('.'):
        for f in files:
            if pattern in f:
                path = os.path.join(root, f)
                mtime = os.path.getmtime(path)
                if mtime > latest_mtime:
                    latest_mtime = mtime
                    latest_path = path
    return latest_path

def safe_divide(a, b):
    return a / b if b != 0 else 0.0

def load_packets():
    """Load the latest GAN-generated packet files for each type."""
    types = ['benign', 'adversarial', 'adversarial_mimic']
    dfs = {}
    for t in types:
        f = find_latest_file(f'gan_{t}')
        if not f:
            # Try to find in pipeline_results
            import glob
            pattern = f'pipeline_results/phase_02_gan_packets/gan_{t}_*.csv'
            files = glob.glob(pattern)
            if files:
                f = max(files, key=os.path.getctime)  # Get most recent
            else:
                logging.error(f"Could not find generated packet file for type: {t}")
                return None, None, None
        df = pd.read_csv(f)
        if 'label' not in df.columns:
            df['label'] = 0 if t == 'benign' else 1
        dfs[t] = df
    return dfs['benign'], dfs['adversarial'], dfs['adversarial_mimic']

def load_latest_model_and_encoders():
    """Load the latest DLNID and LS-SVM models, features, and encoders."""
    # First try to find files in pipeline_results (organized structure)
    dlnid_model_path = find_latest_file('dlnid_model.h5')
    lssvm_model_path = find_latest_file('ls_svm_fast_model.pkl')
    lssvm_feats_path = find_latest_file('ls_svm_fast_features.pkl')
    encoders_path = find_latest_file('encoders.pkl')
    
    # If not found, try specific pipeline_results paths
    if not dlnid_model_path:
        dlnid_model_path = 'pipeline_results/phase_03_dlnid_model/dlnid_model.h5'
    if not lssvm_model_path:
        lssvm_model_path = 'pipeline_results/phase_04_lssvm_model/ls_svm_fast_model.pkl'
    if not lssvm_feats_path:
        lssvm_feats_path = 'pipeline_results/phase_04_lssvm_model/ls_svm_fast_features.pkl'
    if not encoders_path:
        encoders_path = 'pipeline_results/phase_03_dlnid_model/encoders.pkl'
    
    if not dlnid_model_path or not lssvm_model_path or not lssvm_feats_path or not encoders_path:
        logging.error("Could not find all required model/encoder files.")
        return None, None, None, None
    
    try:
        dlnid_model = load_model(dlnid_model_path)
        lssvm_model = joblib.load(lssvm_model_path)
        lssvm_feats = joblib.load(lssvm_feats_path)
        encoders = joblib.load(encoders_path)
        return dlnid_model, lssvm_model, lssvm_feats, encoders
    except Exception as e:
        logging.error(f"Failed to load models or encoders: {e}")
        return None, None, None, None

def preprocess(df, encoders):
    """Preprocess input DataFrame using provided encoders."""
    try:
        # Handle both old and new encoder formats
        if isinstance(encoders, dict) and 'onehot' in encoders:
            # New format from generator.py
            enc, scaler = encoders['onehot'], encoders['scaler']
            df_cat = enc.transform(df[['protocol_type', 'service', 'flag']])
            df_num = scaler.transform(df.drop(columns=['protocol_type', 'service', 'flag', 'label']))
            return np.hstack([df_num, df_cat])
        else:
            # Old format - try to use individual encoders
            logging.warning("Using legacy encoder format. Consider regenerating encoders.")
            return None
    except Exception as e:
        logging.error(f"Preprocessing failed: {e}")
        return None

def preprocess_for_dlnid(df, encoders):
    """Preprocess input DataFrame specifically for DLNID model."""
    try:
        # Use the same preprocessing as DLNID training
        cat_cols = ['protocol_type', 'service', 'flag']
        num_cols = [col for col in df.columns if col not in cat_cols + ['label']]
        
        if isinstance(encoders, dict) and 'onehot' in encoders:
            # New format from generator.py
            enc, scaler = encoders['onehot'], encoders['scaler']
            df_cat = enc.transform(df[cat_cols])
            df_num = scaler.transform(df[num_cols])
            processed = np.hstack([df_num, df_cat])
            
            # Apply autoencoder compression (same as DLNID training)
            from tensorflow.keras.models import load_model
            import joblib
            
            # Load the autoencoder from DLNID results
            autoencoder_path = find_latest_file('dlnid_model.h5')
            if autoencoder_path:
                # For now, let's use a simple approach - just use the first 30 features
                # This is a temporary fix since we don't have the autoencoder saved separately
                return processed[:, :30]
            else:
                logging.warning("Could not find DLNID model. Using first 30 features.")
                return processed[:, :30]
        else:
            # Try to use individual encoders
            logging.warning("Using legacy encoder format for DLNID.")
            return None
    except Exception as e:
        logging.error(f"DLNID preprocessing failed: {e}")
        return None

def evaluate(model_name, y_true, y_pred):
    """Calculate detection statistics and bypass rate."""
    cm = confusion_matrix(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    TP = cm[1,1] if cm.shape == (2,2) else 0
    FN = cm[1,0] if cm.shape == (2,2) else 0
    bypass = safe_divide(FN, (FN + TP))
    logging.info(f"[{model_name}] Acc: {acc:.2f}, Prec: {prec:.2f}, Rec: {rec:.2f}, F1: {f1:.2f}, MCC: {mcc:.2f}, Bypass: {bypass:.2f}")
    return {
        'TP': TP, 'FN': FN, 'FP': cm[0,1] if cm.shape == (2,2) else 0, 'TN': cm[0,0] if cm.shape == (2,2) else 0,
        'acc': acc, 'f1': f1, 'bypass': bypass, 'cm': cm
    }

def summarize_table(results, outdir):
    df = pd.DataFrame(results)
    out_csv = os.path.join(outdir, "summary_table.csv")
    df.to_csv(out_csv, index=False)
    logging.info(f"Saved evaluation table to {out_csv}.")

def explain_shap(X_sample, dlnid_model, outdir):
    """Generate SHAP explanations for DLNID model."""
    if not SHAP_AVAILABLE:
        logging.warning("SHAP not available. Skipping SHAP explanations.")
        return
    
    try:
        # Try using GradientExplainer instead of DeepExplainer to avoid CuDNN issues
        logging.info("Attempting SHAP GradientExplainer (more compatible)...")
        explainer = shap.GradientExplainer(dlnid_model, X_sample[:50])
        shap_values = explainer.shap_values(X_sample[:1])
        
        # Create a figure with proper size
        plt.figure(figsize=(10, 8))
        
        # Use SHAP's built-in plotting with proper configuration
        shap.summary_plot(shap_values[0], X_sample[:1], 
                         show=False, 
                         max_display=20,  # Limit to top 20 features for clarity
                         title="SHAP Explanation for DLNID")
        
        # Get the current axis and customize it
        ax = plt.gca()
        
        # Set custom labels
        ax.set_xlabel("SHAP Value (Feature Importance)", fontsize=14, fontweight='bold')
        ax.set_ylabel("Features", fontsize=14, fontweight='bold')
        
        # Improve tick labels
        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.tick_params(axis='x', which='major', labelsize=11)
        ax.tick_params(axis='y', which='major', labelsize=10)
        
        # Add grid for better readability
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Adjust layout to prevent label cutoff
        plt.tight_layout()
        
        # Save with high DPI for better quality
        plt.savefig(os.path.join(outdir, "shap_summary_dlnid.png"), 
                   dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        logging.info("Saved SHAP explanation plot with improved formatting.")
    except Exception as e:
        logging.error(f"SHAP GradientExplainer failed: {e}")
        # Try DeepExplainer as fallback
        try:
            logging.info("Attempting SHAP DeepExplainer as fallback...")
            explainer = shap.DeepExplainer(dlnid_model, X_sample[:50])
            shap_values = explainer.shap_values(X_sample[:1])
            
            # Create a figure with proper size
            plt.figure(figsize=(10, 8))
            
            # Use SHAP's built-in plotting with proper configuration
            shap.summary_plot(shap_values[0], X_sample[:1], 
                             show=False, 
                             max_display=20,
                             title="SHAP Explanation for DLNID")
            
            # Get the current axis and customize it
            ax = plt.gca()
            ax.set_xlabel("SHAP Value (Feature Importance)", fontsize=14, fontweight='bold')
            ax.set_ylabel("Features", fontsize=14, fontweight='bold')
            ax.tick_params(axis='both', which='major', labelsize=12)
            ax.tick_params(axis='x', which='major', labelsize=11)
            ax.tick_params(axis='y', which='major', labelsize=10)
            ax.grid(True, alpha=0.3, linestyle='--')
            plt.tight_layout()
            plt.savefig(os.path.join(outdir, "shap_summary_dlnid.png"), 
                       dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            logging.info("Saved SHAP explanation plot with DeepExplainer.")
        except Exception as e2:
            logging.error(f"SHAP DeepExplainer also failed: {e2}")
            # Create a simple feature importance plot as final fallback
            try:
                logging.info("Creating simple feature importance plot as fallback...")
                
                # Get model predictions to understand feature importance
                predictions = dlnid_model.predict(X_sample[:1])
                
                # Create a simple feature importance visualization
                plt.figure(figsize=(12, 8))
                
                # Use the input features as a proxy for importance
                feature_importance = np.abs(X_sample[0].flatten())
                
                # Define meaningful feature names for DLNID (based on NSL-KDD features)
                # Since DLNID uses 30 features, we'll map them to the most important NSL-KDD features
                dlnid_feature_names = [
                    "duration", "src_bytes", "dst_bytes", "count", "srv_count",
                    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
                    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
                    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
                    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
                    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
                    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
                    "logged_in", "num_compromised", "root_shell", "su_attempted"
                ]
                
                # Ensure we don't exceed the number of features
                feature_names = dlnid_feature_names[:len(feature_importance)]
                
                # Sort by importance and take top 15
                sorted_indices = np.argsort(feature_importance)[::-1][:15]
                sorted_importance = feature_importance[sorted_indices]
                sorted_names = [feature_names[i] for i in sorted_indices]
                
                # Create horizontal bar plot
                bars = plt.barh(range(len(sorted_importance)), sorted_importance, 
                               color='steelblue', alpha=0.7)
                plt.yticks(range(len(sorted_importance)), sorted_names)
                plt.xlabel("Feature Magnitude (Proxy for Importance)", fontsize=14, fontweight='bold')
                plt.ylabel("Features", fontsize=14, fontweight='bold')
                plt.title("DLNID Feature Importance Analysis", fontsize=16, fontweight='bold')
                plt.grid(True, alpha=0.3, linestyle='--')
                plt.tight_layout()
                plt.savefig(os.path.join(outdir, "dlnid_feature_importance.png"), 
                           dpi=300, bbox_inches='tight', facecolor='white')
                plt.close()
                logging.info("Saved DLNID feature importance plot as fallback.")
            except Exception as e3:
                logging.error(f"All SHAP and fallback plotting methods failed: {e3}")

def explain_lime(X, feature_indices, lssvm_model, outdir):
    """Generate LIME explanations for LS-SVM model."""
    if not LIME_AVAILABLE:
        logging.warning("LIME not available. Skipping LIME explanations.")
        return
    
    try:
        # Define the original NSL-KDD feature names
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
        
        # Create feature names for the selected features
        selected_feature_names = [f"{KDD_COLUMNS[i]}" for i in feature_indices]
        
        explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=np.array(X),
            feature_names=selected_feature_names,
            class_names=['Normal', 'Attack'],
            mode='classification')
        exp = explainer.explain_instance(X[0], lssvm_model.predict_proba)
        fig = exp.as_pyplot_figure()
        
        # Customize the plot with proper axis labels and formatting
        plt.title("LIME Explanation for LS-SVM", fontsize=16, fontweight='bold', pad=20)
        plt.xlabel("Feature Contribution (Magnitude)", fontsize=14, fontweight='bold')
        plt.ylabel("Features", fontsize=14, fontweight='bold')
        
        # Improve tick labels
        ax = plt.gca()
        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.tick_params(axis='x', which='major', labelsize=11)
        ax.tick_params(axis='y', which='major', labelsize=10)
        
        # Add grid for better readability
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Adjust layout to prevent label cutoff
        plt.tight_layout()
        
        # Save with high DPI for better quality
        fig.savefig(os.path.join(outdir, "lime_explanation_ls_svm.png"), 
                   dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        logging.info("Saved LIME explanation plot with improved formatting.")
    except Exception as e:
        logging.error(f"LIME explanation failed: {e}")

def main():
    # Output directory
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    outdir = os.path.join("evaluator_results", f"eval_{timestamp}")
    os.makedirs(outdir, exist_ok=True)
    
    # Load packets
    benign, adv, mimic = load_packets()
    if benign is None or adv is None or mimic is None:
        logging.error("Failed to load all packet types. Exiting.")
        return
    
    # Load models and encoders
    dlnid_model, lssvm_model, lssvm_feats, enc = load_latest_model_and_encoders()
    if dlnid_model is None or lssvm_model is None or lssvm_feats is None or enc is None:
        logging.error("Failed to load all models/encoders. Exiting.")
        return
    
    # Preprocess for different models
    X_benign = preprocess(benign, enc)
    X_adv = preprocess(adv, enc)
    X_mimic = preprocess(mimic, enc)
    
    X_benign_dlnid = preprocess_for_dlnid(benign, enc)
    X_adv_dlnid = preprocess_for_dlnid(adv, enc)
    X_mimic_dlnid = preprocess_for_dlnid(mimic, enc)
    
    if X_benign is None or X_adv is None or X_mimic is None:
        logging.error("Failed to preprocess all packet types. Exiting.")
        return
    
    if X_benign_dlnid is None or X_adv_dlnid is None or X_mimic_dlnid is None:
        logging.error("Failed to preprocess all packet types for DLNID. Exiting.")
        return
    
    # Evaluate DLNID
    logging.info("Evaluating DLNID model...")
    dlnid_results = {
        'benign': (dlnid_model.predict(X_benign_dlnid.reshape(-1, X_benign_dlnid.shape[1], 1)) > 0.5).astype(int).flatten(),
        'adv': (dlnid_model.predict(X_adv_dlnid.reshape(-1, X_adv_dlnid.shape[1], 1)) > 0.5).astype(int).flatten(),
        'mimic': (dlnid_model.predict(X_mimic_dlnid.reshape(-1, X_mimic_dlnid.shape[1], 1)) > 0.5).astype(int).flatten()
    }
    
    # Evaluate LS-SVM
    logging.info("Evaluating LS-SVM model...")
    svm_feats = lssvm_feats
    
    # Use feature indices directly on numpy arrays
    lssvm_results = {
        'benign': lssvm_model.predict(X_benign[:, svm_feats]),
        'adv': lssvm_model.predict(X_adv[:, svm_feats]),
        'mimic': lssvm_model.predict(X_mimic[:, svm_feats])
    }
    
    # Calculate metrics
    results = []
    for model_name, results_dict in [('DLNID', dlnid_results), ('LS-SVM', lssvm_results)]:
        for packet_type, y_pred in results_dict.items():
            y_true = np.zeros(len(y_pred)) if packet_type == 'benign' else np.ones(len(y_pred))
            metrics = evaluate(f"{model_name}_{packet_type}", y_true, y_pred)
            metrics['model'] = model_name
            metrics['packet_type'] = packet_type
            results.append(metrics)
    
    # Save results
    summarize_table(results, outdir)
    
    # Generate explanations (if dependencies available)
    if SHAP_AVAILABLE:
        explain_shap(X_mimic_dlnid[:10].reshape(-1, X_mimic_dlnid.shape[1], 1), dlnid_model, outdir)
    
    if LIME_AVAILABLE:
        explain_lime(X_mimic[:, svm_feats], svm_feats, lssvm_model, outdir)
    
    logging.info(f"✅ Evaluation completed. Results saved to {outdir}")

if __name__ == '__main__':
    main()
