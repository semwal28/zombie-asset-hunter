import torch
import numpy as np
import pandas as pd
from src.model import ZombieAutoencoder
from src.data_loader import ZombieDataLoader
from sklearn.metrics import precision_score, recall_score

# --- STEP 1: SETUP & LOAD DATA ---
WINDOW_SIZE = 30
FILE_PATH = 'C:\\Users\\semwa\\zombie-asset-hunter\\data\\cloud_dataset.csv'

# Use our specialized loader to clean and sequence the data
loader = ZombieDataLoader(FILE_PATH, window_size=WINDOW_SIZE)
df_scaled = loader.clean_and_scale()
X = loader.create_sequences(df_scaled)
X_tensor = torch.tensor(X, dtype=torch.float32)

# --- STEP 2: LOAD THE TRAINED BRAIN ---
model = ZombieAutoencoder(seq_len=WINDOW_SIZE, num_features=4)
model.load_state_dict(torch.load('C:\\Users\\semwa\\zombie-asset-hunter\\models\\zombie_autoencoder.pth'))
model.eval() # Set to evaluation mode

# --- STEP 3: THE HUNT (INFERENCE) ---
print(f"Scanning {len(X_tensor)} telemetry sequences for waste...")

with torch.no_grad():
    predictions = model(X_tensor)
    # Calculate Reconstruction Error (MSE)
    # This is the 'Suspicion Score'
    mse = torch.mean((predictions - X_tensor)**2, dim=(1, 2)).numpy()

# --- STEP 4: THRESHOLDING ---
# We flag the top 5% of sequences with the highest error
threshold = np.percentile(mse, 95)
zombie_indices = np.where(mse > threshold)[0]

# --- STEP 5: VERIFICATION & CONCLUSION ---
# Shift the original labels by WINDOW_SIZE to align with our sequences
actual_labels = df_scaled['Anomaly_Label'].values[WINDOW_SIZE:]

# Create our prediction list (0 for healthy, 1 for zombie)
predicted_labels = np.zeros(len(mse))
predicted_labels[zombie_indices] = 1

# FIXED: Ensure both lists are the exact same length to avoid ValueError
min_len = min(len(actual_labels), len(predicted_labels))
actual_labels = actual_labels[:min_len]
predicted_labels = predicted_labels[:min_len]

# Calculate Performance Metrics
precision = precision_score(actual_labels, predicted_labels)
recall = recall_score(actual_labels, predicted_labels)

print("-" * 40)
print(f"ZOMBIE HUNT SUMMARY")
print("-" * 40)
print(f"Total Assets Scanned: {len(X_tensor)}")
print(f"Suspicious Assets Identified: {len(zombie_indices)}")
print(f"Detection Precision: {precision:.2%}")
print(f"Detection Recall: {recall:.2%}")
print("-" * 40)

# Save the findings for the Dashboard
report = pd.DataFrame({
    'Sequence_ID': zombie_indices, 
    'Waste_Score': mse[zombie_indices]
})
report.to_csv('data/zombie_report.csv', index=False)
print("Success: Zombie report saved to data/zombie_report.csv")