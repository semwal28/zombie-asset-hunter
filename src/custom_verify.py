import torch
import matplotlib.pyplot as plt
from src.model import ZombieAutoencoder
from src.data_loader import ZombieDataLoader

# 1. Load Data & Model
loader = ZombieDataLoader('C:\\Users\\semwa\\zombie-asset-hunter\\data\\zombie_test_data.csv', window_size=30)
df_scaled = loader.clean_and_scale()
X = loader.create_sequences(df_scaled)
X_tensor = torch.tensor(X, dtype=torch.float32)

model = ZombieAutoencoder(seq_len=30, num_features=4)
model.load_state_dict(torch.load('C:\\Users\\semwa\\zombie-asset-hunter\\models\\zombie_autoencoder.pth'))
model.eval()

# 2. Inference
with torch.no_grad():
    predictions = model(X_tensor)
    mse = torch.mean((predictions - X_tensor)**2, dim=(1, 2)).numpy()

# 3. Plotting the 'Confusion'
plt.figure(figsize=(10, 5))
plt.plot(mse, label='AI Confusion Score', color='red')
plt.axvline(x=len(mse)//2, color='black', linestyle='--', label='Start of Zombie Data')
plt.title("Zombie Detection: The 'Spike' means the AI is confused by Idleness")
plt.ylabel("Error (Waste Score)")
plt.legend()
plt.savefig('detection_chart.png')

print(f"Healthy Avg Error: {mse[:20].mean():.6f}")
print(f"Zombie Avg Error:  {mse[-20:].mean():.6f}")