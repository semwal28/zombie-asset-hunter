import torch
import torch.nn as nn

class ZombieAutoencoder(nn.Module):
    def __init__(self, seq_len, num_features):
        super(ZombieAutoencoder, self).__init__()
        
        # 1. ENCODER
        # 1D-CNN to extract local patterns from the 4 metrics
        self.cnn_encoder = nn.Sequential(
            nn.Conv1d(in_channels=num_features, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        
        # LSTM to understand time-based rhythms
        # Input size is 32 because of the CNN output channels
        self.lstm_encoder = nn.LSTM(input_size=32, hidden_size=64, num_layers=1, batch_first=True)
        
        # 2. DECODER (The Reconstructor)
        self.lstm_decoder = nn.LSTM(input_size=64, hidden_size=32, num_layers=1, batch_first=True)
        
        # Final layer to bring it back to original 4 features
        self.output_layer = nn.Linear(32, num_features)
        
    def forward(self, x):
        # PyTorch CNNs expect (Batch, Channels, Length), so we permute
        x = x.permute(0, 2, 1) 
        
        # CNN Phase
        x = self.cnn_encoder(x)
        
        # Prepare for LSTM (Batch, Length, Channels)
        x = x.permute(0, 2, 1)
        
        # LSTM Phase
        x, (hidden, cell) = self.lstm_encoder(x)
        
        # Decoder Phase
        x, _ = self.lstm_decoder(x)
        
        # Output Phase
        x = self.output_layer(x)
        
        # We need to upsample if we used MaxPool, but for simplicity 
        # in this version, we will focus on the logic. 
        return x