import pandas as pd
import numpy as np
import torch
import torch.nn as nn

# --- 1. MODEL RE-DEFINITION (For Loading) ---
class ZombiePredictor(nn.Module):
    def __init__(self, num_features):
        super(ZombiePredictor, self).__init__()
        self.lstm = nn.LSTM(num_features, 64, batch_first=True, num_layers=2)
        self.linear = nn.Linear(64, num_features)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.linear(out[:, -1, :])

# --- 2. LOAD DATA ---
FILE_NAME = r'C:\Users\semwa\OneDrive\Desktop\zombie-asset-hunter\data\extreme_zombie_test.csv' # Switch to cloud_dataset.csv for full scan
df = pd.read_csv(FILE_NAME)
features = ['CPU_Usage', 'RAM_Usage', 'Disk_IO', 'Network_Traffic']
data = df[features].values

# Normalize and Sequence
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
scaled = scaler.fit_transform(data)

X = []
for i in range(len(scaled) - 30):
    X.append(scaled[i:i+30])
X = np.array(X)
X_test = torch.tensor(X[:, :-1, :], dtype=torch.float32)
y_test = torch.tensor(X[:, -1, :], dtype=torch.float32)

# --- 3. RUN DETECTION ---
model = ZombiePredictor(num_features=4)
model.load_state_dict(torch.load(r'C:\Users\semwa\OneDrive\Desktop\zombie-asset-hunter\models\zombie_hunter_v1.pth'))
model.eval()

with torch.no_grad():
    preds = model(X_test)
    mse = torch.mean((preds - y_test)**2, dim=1).numpy()
    variance = torch.var(X_test, dim=1).mean(dim=1).numpy()
    z_score_raw = mse / (variance + 1e-6)

# Standardize
h_mean = np.mean(z_score_raw[:100])
h_std = np.std(z_score_raw[:100])
anomaly_magnitude = (z_score_raw - h_mean) / (h_std + 1e-6)

# --- 4. IDENTIFY ZOMBIES ---
THRESHOLD = 3.0 # Standard 3-sigma rule for anomalies
zombie_indices = np.where(anomaly_magnitude > THRESHOLD)[0]

# Create the Final Audit DataFrame
zombie_report = pd.DataFrame({
    'Sequence_ID': zombie_indices,
    'Timestamp_Index': zombie_indices + 30, # Mapping back to CSV row
    'Anomaly_Magnitude': anomaly_magnitude[zombie_indices],
    'Status': 'ZOMBIE (TERMINATE)'
})

# Save to file
zombie_report.to_csv('final_zombie_audit.csv', index=False)

print("-" * 30)
print(f"AUDIT COMPLETE: {len(zombie_indices)} Zombies Found.")
print("-" * 30)
print(zombie_report.head(10)) # Showing first 10 identified zombies
print("-" * 30)
print("✅ Results saved to final_zombie_audit.csv")