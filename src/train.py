import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from src.data_loader import ZombieDataLoader
import os

# --- 1. DATA PREPARATION ---
loader = ZombieDataLoader('C:\\Users\\semwa\\OneDrive\\Desktop\\zombie-asset-hunter\\data\\cloud_dataset.csv', window_size=30)
df_scaled = loader.clean_and_scale()
X = loader.create_sequences(df_scaled)

# Convert to Tensors
# Input: First 29 minutes [Samples, 29, 4]
# Target: The 30th minute [Samples, 4]
X_train = torch.tensor(X[:, :-1, :], dtype=torch.float32)
y_train = torch.tensor(X[:, -1, :], dtype=torch.float32)

dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(dataset, batch_size=64, shuffle=True)

# --- 2. THE PREDICTOR MODEL ---
class ZombiePredictor(nn.Module):
    def __init__(self, num_features):
        super(ZombiePredictor, self).__init__()
        self.lstm = nn.LSTM(num_features, 64, batch_first=True, num_layers=2)
        self.linear = nn.Linear(64, num_features)
        
    def forward(self, x):
        # Add Jitter during training to make flatlines look 'noisy'
        if self.training:
            x = x + torch.randn_like(x) * 0.005
        out, _ = self.lstm(x)
        # Predict based on the very last hidden state
        return self.linear(out[:, -1, :])

model = ZombiePredictor(num_features=4)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# --- 3. CUSTOM LOSS (MSE + VARIANCE PENALTY) ---
def predictor_loss(output, target):
    mse = nn.MSELoss()(output, target)
    # Penalty: If the prediction has 0 variance (flat), loss goes up
    # This prevents the model from 'cheating' with flatlines
    var_penalty = 0.01 / (torch.var(output) + 1e-4)
    return mse + var_penalty

# --- 4. TRAINING LOOP ---
epochs = 100
print(f"Training Predictor on {X_train.shape[0]} sequences...")

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        
        # Output is [64, 4], batch_y is [64, 4]
        output = model(batch_x)
        loss = predictor_loss(output, batch_y)
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1} | Avg Loss: {total_loss/len(train_loader):.6f}")

os.makedirs('C:\\Users\\semwa\\OneDrive\\Desktop\\zombie-asset-hunter\\models', exist_ok=True)
torch.save(model.state_dict(), 'C:\\Users\\semwa\\OneDrive\\Desktop\\zombie-asset-hunter\\models\\zombie_hunter_v1.pth')
print("Model Saved.")