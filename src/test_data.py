import pandas as pd
import numpy as np

# 1. Generate Healthy Data (Active rhythms)
healthy_rows = 500
healthy_data = {
    'CPU_Usage': np.random.uniform(20, 60, healthy_rows),
    'RAM_Usage': np.random.uniform(30, 70, healthy_rows),
    'Disk_IO': np.random.uniform(10, 40, healthy_rows),
    'Network_Traffic': np.random.uniform(5, 25, healthy_rows)
}

# 2. Generate Zombie Data (Pure Flatline)
zombie_rows = 500
zombie_data = {
    'CPU_Usage': np.full(zombie_rows, 0.05), # Near zero
    'RAM_Usage': np.full(zombie_rows, 0.10), 
    'Disk_IO': np.full(zombie_rows, 0.00),
    'Network_Traffic': np.full(zombie_rows, 0.00)
}

# Combine and Save
df = pd.concat([pd.DataFrame(healthy_data), pd.DataFrame(zombie_data)])
df.to_csv('C:\\Users\\semwa\\OneDrive\\Desktop\\zombie-asset-hunter\\data\\extreme_zombie_test.csv', index=False)
print("Saved extreme_zombie_test.csv with a clear 50/50 split!")