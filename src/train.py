import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from src.data_loader import ZombieDataLoader
from src.model import ZombieAutoencoder
import os

# --- 1. DATA PREPARATION ---
loader = ZombieDataLoader('C:\\Users\\semwa\\zombie-asset-hunter\\data\\cloud_dataset.csv', window_size=30)
df_scaled = loader.clean_and_scale()
X = loader.create_sequences(df_scaled)

# Convert to Tensor
X_tensor = torch.tensor(X, dtype=torch.float32)

# NEW: Create a DataLoader to 'Shuffle' the data
# This prevents the model from just memorizing the order of users
dataset = TensorDataset(X_tensor, X_tensor) # Input is the same as Target for Autoencoder
train_loader = DataLoader(dataset, batch_size=64, shuffle=True)

# --- 2. INITIALIZE MODEL ---
# Using num_features=4 (CPU, RAM, Disk, Network)
model = ZombieAutoencoder(seq_len=30, num_features=4)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# NEW: Learning Rate Scheduler
# This makes the 'Teacher' more precise as the training goes on
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

# --- 3. TRAINING LOOP ---
epochs = 100 # Increased from 20 to 100 for better 'memory'
print(f"Starting Deep Training on {len(X_tensor)} sequences...")

for epoch in range(epochs):
    model.train()
    total_loss = 0
    
    for batch_x, _ in train_loader:
        optimizer.zero_grad()
        output = model(batch_x)
        # Penalize errors more heavily when the real value is low (Zombie-like)
        weight = 1.0 / (batch_x + 0.1) # Higher weight for values near 0
        loss = torch.mean(weight * (output - batch_x)**2)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    scheduler.step() # Update the learning rate
    
    if (epoch + 1) % 10 == 0:
        avg_loss = total_loss / len(train_loader)
        current_lr = optimizer.param_groups[0]['lr']
        print(f'Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.6f} | LR: {current_lr}')

# --- 4. SAVE THE BRAIN ---
if not os.path.exists('models'):
    os.makedirs('models')
    
torch.save(model.state_dict(), 'C:\\Users\\semwa\\zombie-asset-hunter\\models\\zombie_autoencoder.pth')
print("\nDeep Training Complete! Model saved to models/zombie_autoencoder.pth")