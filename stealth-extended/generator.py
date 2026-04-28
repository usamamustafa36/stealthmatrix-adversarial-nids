import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import tensorflow as tf
from tensorflow.keras import layers
import os
import random
import logging
import joblib
import argparse
import datetime
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid Qt issues
import matplotlib.pyplot as plt

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s:%(message)s')

def set_seeds(seed=42):
    """Set random seeds for reproducibility."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

LATENT_DIM = 100
KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label"
]

def build_generator(latent_dim, output_dim):
    """Builds the GAN generator model."""
    model = tf.keras.Sequential([
        layers.Dense(128, activation='relu', input_dim=latent_dim),
        layers.Dense(256, activation='relu'),
        layers.Dense(output_dim, activation='tanh')
    ])
    return model

def build_discriminator(input_dim):
    """Builds the GAN discriminator model."""
    model = tf.keras.Sequential([
        layers.Dense(256, activation='relu', input_dim=input_dim),
        layers.Dense(128, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    return model

def train_gan(generator, discriminator, gan, X, epochs=1000, batch_size=64, loss_plot_path=None):
    """Trains the GAN and optionally saves a loss plot."""
    half_batch = batch_size // 2
    d_losses, g_losses = [], []
    for epoch in range(epochs):
        idx = np.random.randint(0, X.shape[0], half_batch)
        real_samples = X[idx]
        noise = np.random.normal(0, 1, (half_batch, LATENT_DIM))
        gen_samples = generator.predict(noise, verbose=0)
        X_combined = np.vstack((real_samples, gen_samples))
        y_combined = np.hstack((np.ones(half_batch), np.zeros(half_batch)))
        d_loss, _ = discriminator.train_on_batch(X_combined, y_combined)

        noise = np.random.normal(0, 1, (batch_size, LATENT_DIM))
        y_gen = np.ones(batch_size)
        g_loss = gan.train_on_batch(noise, y_gen)

        d_losses.append(d_loss)
        g_losses.append(g_loss)

        if (epoch + 1) % 100 == 0 or epoch == 0:
            logging.info(f"GAN training epoch {epoch+1}/{epochs} | D loss: {d_loss:.4f} | G loss: {g_loss:.4f}")
    if loss_plot_path:
        plt.figure()
        plt.plot(d_losses, label='Discriminator Loss')
        plt.plot(g_losses, label='Generator Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.title('GAN Training Loss')
        plt.savefig(loss_plot_path)
        plt.close()

def generate_packets(generator, scaler, le_protocol, le_service, le_flag, n, packet_type='benign', label_value=None):
    """Generates synthetic packets using the trained generator."""
    noise = np.random.normal(0, 1, (n, LATENT_DIM))
    generated = generator.predict(noise, verbose=0)
    packets = scaler.inverse_transform(generated)
    
    # Safely handle categorical columns with proper bounds checking
    protocol_idx = KDD_COLUMNS.index('protocol_type')
    service_idx = KDD_COLUMNS.index('service')
    flag_idx = KDD_COLUMNS.index('flag')
    
    # Ensure values are within valid ranges for label encoders
    max_protocol = len(le_protocol.classes_) - 1
    max_service = len(le_service.classes_) - 1
    max_flag = len(le_flag.classes_) - 1
    
    packets[:, protocol_idx] = np.clip(np.round(packets[:, protocol_idx]), 0, max_protocol)
    packets[:, service_idx] = np.clip(np.round(packets[:, service_idx]), 0, max_service)
    packets[:, flag_idx] = np.clip(np.round(packets[:, flag_idx]), 0, max_flag)

    if packet_type == 'adversarial':
        packets[:, KDD_COLUMNS.index('src_bytes')] = np.random.uniform(8000, 12000, n)
        packets[:, KDD_COLUMNS.index('count')] = np.random.uniform(40, 60, n)
    elif packet_type == 'adversarial_mimic':
        packets[:, KDD_COLUMNS.index('src_bytes')] += np.random.uniform(500, 1000, n)
        packets[:, KDD_COLUMNS.index('count')] += np.random.uniform(5, 10, n)

    df_packets = pd.DataFrame(packets, columns=KDD_COLUMNS[:-1])
    
    # Safely transform categorical columns back to original values
    try:
        df_packets['protocol_type'] = le_protocol.inverse_transform(df_packets['protocol_type'].astype(int))
        df_packets['service'] = le_service.inverse_transform(df_packets['service'].astype(int))
        df_packets['flag'] = le_flag.inverse_transform(df_packets['flag'].astype(int))
    except Exception as e:
        logging.error(f"Error transforming categorical columns: {e}")
        # Fallback: use original encoded values
        pass
    
    if label_value is not None:
        df_packets['label'] = label_value
    else:
        df_packets['label'] = packet_type
    
    # Output validation
    for col in df_packets.columns:
        if df_packets[col].isnull().any():
            logging.warning(f"Null values found in column {col} of generated packets.")
        if (df_packets[col].dtype != object) and ((df_packets[col] < 0).any()):
            logging.warning(f"Negative values found in column {col} of generated packets.")
    
    return df_packets

def inspect_samples(df, outdir, name, n=5):
    """Prints and saves a few generated samples for inspection."""
    logging.info(f"Sample {name} packets:\n{df.head(n)}")
    df.head(n).to_csv(os.path.join(outdir, f"sample_{name}.csv"), index=False)

def main():
    parser = argparse.ArgumentParser(description="GAN-based NSL-KDD Packet Generator")
    parser.add_argument('--epochs', type=int, default=1000, help='GAN training epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='GAN batch size')
    parser.add_argument('--n', type=int, default=100, help='Number of packets per type to generate')
    parser.add_argument('--output_dir', type=str, default='generated_packets', help='Output directory')
    parser.add_argument('--force_retrain', action='store_true', help='Force retrain GAN even if model exists')
    parser.add_argument('--types', nargs='+', default=['benign', 'adversarial', 'adversarial_mimic'], choices=['benign', 'adversarial', 'adversarial_mimic'], help='Packet types to generate')
    parser.add_argument('--version_tag', type=str, default=None, help='Optional version tag for model/outputs')
    args = parser.parse_args()

    set_seeds(42)
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    tag = args.version_tag or timestamp
    
    # Paths
    enc_prefix = os.path.join(args.output_dir, f'encoders_{tag}')
    gen_path = os.path.join(args.output_dir, f'generator_model_{tag}.h5')
    loss_plot_path = os.path.join(args.output_dir, f'gan_loss_{tag}.png')

    # Try to load encoders and scaler if they exist
    try:
        le_protocol = joblib.load(f'{enc_prefix}_le_protocol.pkl')
        le_service = joblib.load(f'{enc_prefix}_le_service.pkl')
        le_flag = joblib.load(f'{enc_prefix}_le_flag.pkl')
        scaler = joblib.load(f'{enc_prefix}_scaler.pkl')
        logging.info("Loaded encoders and scaler from disk.")
    except Exception:
        # Load dataset and fit encoders/scaler
        train_file = "KDDTrain+.csv"
        try:
            df = pd.read_csv(train_file, header=None)
            if df.shape[1] == 43:
                df.columns = KDD_COLUMNS + ['difficulty']
                df.drop('difficulty', axis=1, inplace=True)
            else:
                df.columns = KDD_COLUMNS
            df['label'] = df['label'].apply(lambda x: 'normal' if x == 'normal' else 'attack')
            y = (df['label'] == 'attack').astype(int)
            df.drop('label', axis=1, inplace=True)
            
            # Fit label encoders
            le_protocol = LabelEncoder().fit(df['protocol_type'])
            le_service = LabelEncoder().fit(df['service'])
            le_flag = LabelEncoder().fit(df['flag'])
            
            # Transform categorical columns
            df['protocol_type'] = le_protocol.transform(df['protocol_type'])
            df['service'] = le_service.transform(df['service'])
            df['flag'] = le_flag.transform(df['flag'])
            
            # Fit scaler
            scaler = StandardScaler()
            X = scaler.fit_transform(df)
            
            # Create OneHotEncoder for evaluator compatibility
            cat_cols = ['protocol_type', 'service', 'flag']
            onehot_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            onehot_encoder.fit(df[cat_cols])
            
            # Save individual encoders (for backward compatibility)
            joblib.dump(le_protocol, f'{enc_prefix}_le_protocol.pkl')
            joblib.dump(le_service, f'{enc_prefix}_le_service.pkl')
            joblib.dump(le_flag, f'{enc_prefix}_le_flag.pkl')
            joblib.dump(scaler, f'{enc_prefix}_scaler.pkl')
            
            # Save combined encoders dict (for evaluator compatibility)
            encoders_dict = {
                'onehot': onehot_encoder,
                'scaler': scaler,
                'columns': KDD_COLUMNS[:-1],
                'le_protocol': le_protocol,
                'le_service': le_service,
                'le_flag': le_flag
            }
            joblib.dump(encoders_dict, f'{enc_prefix}_encoders.pkl')
            
            logging.info("Fitted and saved encoders and scaler.")
        except Exception as e:
            logging.error(f"Failed to load and preprocess data: {e}")
            return
    
    # Try to load generator model
    if os.path.exists(gen_path) and not args.force_retrain:
        try:
            generator = tf.keras.models.load_model(gen_path)
            logging.info("Loaded generator model from disk.")
        except Exception as e:
            logging.error(f"Failed to load generator model: {e}")
            return
    else:
        # Load data for GAN training
        try:
            df = pd.read_csv("KDDTrain+.csv", header=None)
            if df.shape[1] == 43:
                df.columns = KDD_COLUMNS + ['difficulty']
                df.drop('difficulty', axis=1, inplace=True)
            else:
                df.columns = KDD_COLUMNS
            df['label'] = df['label'].apply(lambda x: 'normal' if x == 'normal' else 'attack')
            y = (df['label'] == 'attack').astype(int)
            df.drop('label', axis=1, inplace=True)
            df['protocol_type'] = le_protocol.transform(df['protocol_type'])
            df['service'] = le_service.transform(df['service'])
            df['flag'] = le_flag.transform(df['flag'])
            X = scaler.transform(df)
        except Exception as e:
            logging.error(f"Failed to load and preprocess data for GAN training: {e}")
            return
        
        generator = build_generator(LATENT_DIM, X.shape[1])
        discriminator = build_discriminator(X.shape[1])
        discriminator.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        z = layers.Input(shape=(LATENT_DIM,))
        gen_out = generator(z)
        discriminator.trainable = False
        gan_out = discriminator(gen_out)
        gan = tf.keras.Model(z, gan_out)
        gan.compile(optimizer='adam', loss='binary_crossentropy')
        try:
            train_gan(generator, discriminator, gan, X, epochs=args.epochs, batch_size=args.batch_size, loss_plot_path=loss_plot_path)
            generator.save(gen_path)
            logging.info("Trained and saved generator model.")
        except Exception as e:
            logging.error(f"GAN training failed: {e}")
            return
    
    # Generate and save packets
    for ptype in args.types:
        label_val = 'normal' if ptype == 'benign' else 'attack'
        try:
            df_packets = generate_packets(generator, scaler, le_protocol, le_service, le_flag, args.n, ptype, label_value=label_val)
            out_csv = os.path.join(args.output_dir, f'gan_{ptype}_{tag}.csv')
            df_packets.to_csv(out_csv, index=False)
            logging.info(f"Saved {ptype} packets to {out_csv}")
            inspect_samples(df_packets, args.output_dir, ptype)
        except Exception as e:
            logging.error(f"Failed to generate or save {ptype} packets: {e}")
    
    logging.info(f"✅ All requested GAN packets generated and saved in '{args.output_dir}' folder.")

if __name__ == '__main__':
    main()
