import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from src.data_loader import ZombieDataLoader
from src.model import ZombieAutoencoder
import os

# 1. Setup Data
loader = ZombieDataLoader('C:\\Users\\semwa\\OneDrive\\Desktop\\zombie-asset-hunter\\data\\cloud_dataset.csv', window_size=30)
df_scaled = loader.clean_and_scale()
X = loader.create_sequences(df_scaled)

# Split X into Input (first 29 mins) and Target (the 30th min)
X_input = torch.tensor(X[:, :-1, :], dtype=torch.float32)
y_target = torch.tensor(X[:, -1, :], dtype=torch.float32)

train_loader = DataLoader(TensorDataset(X_input, y_target), batch_size=64, shuffle=True)

# 2. Update Model for Prediction
# We add a small noise layer to prevent the model from getting 'lazy'
class ZombiePredictor(nn.Module):
    def __init__(self, num_features):
        super(ZombiePredictor, self).__init__()
        self.lstm = nn.LSTM(num_features, 64, batch_first=True, num_layers=2)
        self.linear = nn.Linear(64, num_features)
        
    def forward(self, x):
        # x shape: [Batch, 29, 4]
        out, _ = self.lstm(x)
        # Take the last time step's output
        return self.linear(out[:, -1, :])

model = ZombiePredictor(num_features=4)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

# 3. Train
print("Starting Forecasting Training (Breaking the Simplicity Bias)...")
for epoch in range(100):
    model.train()
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        # Add 1% 'Life' noise
        batch_x = batch_x + torch.randn_like(batch_x) * 0.01
        pred = model(batch_x)
        loss = criterion(pred, batch_y)
        loss.backward()
        optimizer.step()
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1} Complete")

torch.save(model.state_dict(), 'C:\\Users\\semwa\\OneDrive\\Desktop\\zombie-asset-hunter\\models\\zombie_hunter_v1.pth')