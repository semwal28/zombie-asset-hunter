import torch
import torch.nn as nn

class ZombieAutoencoder(nn.Module):
    def __init__(self, seq_len, num_features):
        super(ZombieAutoencoder, self).__init__()
        
        # 1. ENCODER (Compressing data)
        self.encoder = nn.Sequential(
            nn.Conv1d(num_features, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 8, kernel_size=3, padding=1), # Narrower bottleneck
            nn.ReLU()
        )
        
        # 2. LSTM (Learning rhythms)
        self.lstm = nn.LSTM(8, 32, batch_first=True)
        
        # 3. DECODER (Reconstructing)
        self.map_features = nn.Linear(32, num_features)
        self.upsample = nn.Upsample(size=seq_len, mode='linear', align_corners=False)
        
    def forward(self, x):
        # [Batch, 30, 4] -> [Batch, 4, 30]
        x = x.permute(0, 2, 1)
        x = self.encoder(x)
        
        # [Batch, 8, 15] -> [Batch, 15, 8]
        x = x.permute(0, 2, 1)
        x, _ = self.lstm(x)
        
        x = self.map_features(x)
        
        # Stretch back to 30
        x = x.permute(0, 2, 1)
        x = self.upsample(x)
        x = x.permute(0, 2, 1)
        
        return x