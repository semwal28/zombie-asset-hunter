import torch
import numpy as np
from src.data_loader import ZombieDataLoader

# Setup Data (using the same windowing)
loader = ZombieDataLoader('C:\\Users\\semwa\\OneDrive\\Desktop\\zombie-asset-hunter\\data\\zombie_test_data.csv', window_size=30)
df_scaled = loader.clean_and_scale()
X = loader.create_sequences(df_scaled)
X_input = torch.tensor(X[:, :-1, :], dtype=torch.float32)
y_actual = torch.tensor(X[:, -1, :], dtype=torch.float32)

# Load the Predictor
from src.train import ZombiePredictor # Import the new class
model = ZombiePredictor(num_features=4)
model.load_state_dict(torch.load('C:\\Users\\semwa\\OneDrive\\Desktop\\zombie-asset-hunter\\models\\zombie_hunter_v1.pth'))
model.eval()

with torch.no_grad():
    preds = model(X_input)
    # Calculate error for the single predicted step
    errors = torch.mean((preds - y_actual)**2, dim=1).numpy()

# Calculate Z-Scores (Statistical Deviation)
h_mean = np.mean(errors[:20])
h_std = np.std(errors[:20])
z_scores = (errors - h_mean) / (h_std + 1e-6)

print(f"Healthy Error: {h_mean:.6f}")
print(f"Zombie Statistical Deviation: {np.mean(z_scores[-20:]):.2f}x")

if np.mean(z_scores[-20:]) > 1.0:
    print("\n✅ SUCCESS: The Forecasting approach caught the Zombie!")