import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

class ZombieDataLoader:
    def __init__(self, file_path, window_size=30):
        self.df = pd.read_csv(file_path)
        self.window_size = window_size
        self.scaler = MinMaxScaler()
        self.features = ['CPU_Usage', 'Memory_Usage', 'Disk_IO', 'Network_IO']

    def clean_and_scale(self):
        # Convert timestamp to datetime
        self.df['Timestamp'] = pd.to_datetime(self.df['Timestamp'])
        
        # Sort by User and Time to ensure sequences are chronological
        self.df = self.df.sort_values(['User_ID', 'Timestamp'])
        
        # Scale only the numerical metrics to range [0, 1]
        self.df[self.features] = self.scaler.fit_transform(self.df[self.features])
        return self.df

    def create_sequences(self, dataframe):
        """
        Groups data by User_ID and creates sliding windows of 30 minutes.
        This prevents data from 'User A' leaking into 'User B'.
        """
        X = []
        for user_id, group in dataframe.groupby('User_ID'):
            data = group[self.features].values
            if len(data) > self.window_size:
                for i in range(len(data) - self.window_size):
                    X.append(data[i : i + self.window_size])
        
        return np.array(X)

# Example Usage:
# loader = ZombieDataLoader('cloud_dataset.csv')
# df_scaled = loader.clean_and_scale()
# X_train = loader.create_sequences(df_scaled)
# print(f"Shape of sequences: {X_train.shape}") 
# Result will be (Samples, 30, 4)