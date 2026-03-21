import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from src.data_loader import ZombieDataLoader

# --- 1. DEFINE THE PREDICTOR (Must match train.py) ---
class ZombiePredictor(nn.Module):
    def __init__(self, num_features):
        super(ZombiePredictor, self).__init__()
        self.lstm = nn.LSTM(num_features, 64, batch_first=True, num_layers=2)
        self.linear = nn.Linear(64, num_features)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.linear(out[:, -1, :])

# --- 2. SETUP & LOAD DATA ---
WINDOW_SIZE = 30
FILE_PATH = 'C:\\Users\\semwa\\OneDrive\\Desktop\\zombie-asset-hunter\\data\\cloud_dataset.csv'

loader = ZombieDataLoader(FILE_PATH, window_size=WINDOW_SIZE)
df_scaled = loader.clean_and_scale()
X = loader.create_sequences(df_scaled)

# Forecasting format: Input is 29 mins, Target is the 30th min
X_input = torch.tensor(X[:, :-1, :], dtype=torch.float32)
y_actual = torch.tensor(X[:, -1, :], dtype=torch.float32)

# --- 3. LOAD THE TRAINED BRAIN ---
model = ZombiePredictor(num_features=4)
model.load_state_dict(torch.load('models/zombie_hunter_v1.pth'))
model.eval()

# --- 4. THE HUNT (INFERENCE) ---
print(f"Scanning {len(X_input)} production sequences for Zombies...")

with torch.no_grad():
    preds = model(X_input)
    
    # Calculation 1: Prediction Error (MSE)
    mse = torch.mean((preds - y_actual)**2, dim=1).numpy()
    
    # Calculation 2: Temporal Variance (Is there a pulse?)
    # We measure how much the 4 metrics move during the 29-minute window
    variance = torch.var(X_input, dim=1).mean(dim=1).numpy()
    
    # THE MAGIC FORMULA: Sensitivity Score
    # High Error + Low Variance = Absolute Zombie
    zombie_score = mse / (variance + 1e-4)

# --- 5. STATISTICAL FILTERING (Z-SCORE) ---
# We calculate how 'weird' each score is compared to the average
mean_score = np.mean(zombie_score)
std_score = np.std(zombie_score)
z_scores = (zombie_score - mean_score) / (std_score + 1e-6)

# Threshold: We flag sequences that are 2+ standard deviations away from normal
zombie_indices = np.where(z_scores > 2.0)[0]

# --- 6. RESULTS & REPORTING ---
print("-" * 40)
print(f"HUNT COMPLETE")
print("-" * 40)
print(f"Total Assets Scanned: {len(X_input)}")
print(f"Zombies Identified:   {len(zombie_indices)}")
print(f"Highest Anomaly Magnitude: {np.max(z_scores):.2f}x")
print("-" * 40)

# Save the final list for the IT Audit
report = pd.DataFrame({
    'Sequence_ID': zombie_indices,
    'Anomaly_Magnitude': z_scores[zombie_indices],
    'Confidence_Level': np.clip(z_scores[zombie_indices] / 5.0, 0, 1) # 0 to 100%
})

# Add raw usage data for the final report
report['Avg_CPU'] = [df_scaled.iloc[idx:idx+30]['CPU_Usage'].mean() for idx in zombie_indices]

report.to_csv('C:\\Users\\semwa\\OneDrive\\Desktop\\zombie-asset-hunter\\data\\zombie_report.csv', index=False)
print("Success: Final audit saved to C:\\Users\\semwa\\OneDrive\\Desktop\\zombie-asset-hunter\\data\\zombie_report.csv")