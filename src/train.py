import torch
import torch.nn as nn
from src.data_loader import ZombieDataLoader
from src.model import ZombieAutoencoder

# 1. Load Data
loader = ZombieDataLoader('C:\\Users\\semwa\\zombie-asset-hunter\\data\\cloud_dataset.csv')
df_scaled = loader.clean_and_scale()
X = loader.create_sequences(df_scaled)
X_tensor = torch.tensor(X, dtype=torch.float32)

# 2. Initialize Model, Loss, and Optimizer
model = ZombieAutoencoder(seq_len=30, num_features=4)
criterion = nn.MSELoss() # Mean Squared Error
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 3. Training Loop (Simple Version)
epochs = 20
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    
    # We want the output to match the input (Autoencoder)
    output = model(X_tensor)
    
    # Note: If using MaxPool, you'd adjust dimensions here
    loss = criterion(output, X_tensor[:, :output.shape[1], :]) 
    
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 5 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

# 4. Save the "Brain"
torch.save(model.state_dict(), 'C:\\Users\\semwa\\zombie-asset-hunter\\models\\zombie_autoencoder.pth')