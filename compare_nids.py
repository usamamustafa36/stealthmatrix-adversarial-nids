import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s:%(message)s')

METRIC_KEYS = ['Accuracy', 'Precision', 'Recall', 'F1', 'FPR', 'FNR', 'MCC']

def find_latest_csv(filename):
    """Find the most recently modified file with the given filename in the project."""
    latest_path = None
    latest_mtime = -1
    for root, dirs, files in os.walk('.'):
        for f in files:
            if f == filename:
                path = os.path.join(root, f)
                mtime = os.path.getmtime(path)
                if mtime > latest_mtime:
                    latest_mtime = mtime
                    latest_path = path
    return latest_path

def load_metrics(csv_path, model_name):
    """Load metrics from a CSV file, normalize keys, and fill missing metrics."""
    if not os.path.exists(csv_path):
        logging.error(f"Metrics file not found: {csv_path}")
        return None
    df = pd.read_csv(csv_path)
    if df.empty:
        logging.error(f"Metrics file is empty: {csv_path}")
        return None
    metrics = df.iloc[0].to_dict()
    # Normalize keys (capitalize first letter, upper for FPR/FNR/MCC)
    norm_metrics = {}
    for k, v in metrics.items():
        k_norm = k.strip().upper() if k.upper() in ['FPR', 'FNR', 'MCC'] else k.strip().capitalize()
        norm_metrics[k_norm] = v
    # Ensure all required metrics are present
    for key in METRIC_KEYS:
        if key not in norm_metrics:
            logging.warning(f"Metric '{key}' missing in {model_name} metrics. Filling with np.nan.")
            norm_metrics[key] = np.nan
    norm_metrics['Model'] = model_name
    return norm_metrics

def save_comparison_table(metrics_list, out_csv):
    """Save a comparison table of metrics to CSV."""
    df = pd.DataFrame(metrics_list)
    df.to_csv(out_csv, index=False)
    logging.info(f"Saved comparison table to {out_csv}")
    return df

def plot_comparison_bar(df, out_path):
    """Plot a grouped bar chart for all metrics."""
    metrics = METRIC_KEYS
    plt.figure(figsize=(10, 5))
    x = np.arange(len(metrics))
    width = 0.35
    for i, row in df.iterrows():
        plt.bar(x + i*width - width/2, [row[m] for m in metrics], width, label=row['Model'])
    plt.xticks(x, metrics)
    plt.ylabel('Score')
    plt.title('NIDS Metrics Comparison')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    logging.info(f"Saved bar comparison plot to {out_path}")

def plot_comparison_radar(df, out_path):
    """Plot a radar chart for all metrics."""
    metrics = METRIC_KEYS
    labels = np.array(metrics)
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]
    plt.figure(figsize=(6, 6))
    for i, row in df.iterrows():
        values = [row[m] for m in metrics]
        values += values[:1]
        plt.polar(angles, values, label=row['Model'], marker='o')
    plt.xticks(angles[:-1], labels)
    plt.title('NIDS Metrics Radar Comparison')
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    logging.info(f"Saved radar comparison plot to {out_path}")

def main():
    # Find most recent metrics CSVs
    dlnid_csv = find_latest_csv('dlnid_metrics.csv')
    lssvm_csv = find_latest_csv('lssvm_fast_metrics.csv')  # Updated to look for fast version
    if not dlnid_csv or not lssvm_csv:
        logging.error("Could not find both dlnid_metrics.csv and lssvm_fast_metrics.csv in the project.")
        return
    dlnid_metrics = load_metrics(dlnid_csv, 'DLNID')
    lssvm_metrics = load_metrics(lssvm_csv, 'LS-SVM')
    if not dlnid_metrics or not lssvm_metrics:
        logging.error("Failed to load metrics for both models.")
        return
    # Output directory
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join('comparison_results', f'comparison_{timestamp}')
    os.makedirs(out_dir, exist_ok=True)
    # Save comparison table
    df = save_comparison_table([dlnid_metrics, lssvm_metrics], os.path.join(out_dir, 'nids_comparison_table.csv'))
    # Bar plot
    plot_comparison_bar(df, os.path.join(out_dir, 'nids_comparison_bar.png'))
    # Radar plot
    plot_comparison_radar(df, os.path.join(out_dir, 'nids_comparison_radar.png'))
    logging.info(f"All comparison results saved in {out_dir}")

if __name__ == '__main__':
    main() 