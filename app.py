import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import os

# --- 1. MODEL ARCHITECTURE (Must match your trained v1.pth) ---
class ZombiePredictor(nn.Module):
    def __init__(self, num_features=4):
        super(ZombiePredictor, self).__init__()
        self.lstm = nn.LSTM(num_features, 64, batch_first=True, num_layers=2)
        self.linear = nn.Linear(64, num_features)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.linear(out[:, -1, :])

# --- 2. CONFIGURATION ---
st.set_page_config(page_title="Zombie Asset Hunter", page_icon="🧟", layout="wide")
st.title("🛡️ AI Zombie Asset Hunter")
st.markdown("Identify and terminate abandoned cloud instances using Predictive Variance Analysis.")

# --- 3. SIDEBAR: DATA UPLOAD ---
st.sidebar.header("Data Source")
uploaded_file = st.sidebar.file_uploader("Upload Cloud Metrics (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("### Raw Data Preview", df.head())

    # --- 4. DETECTION LOGIC ---
    if st.sidebar.button("🔍 Run Heartbeat Audit"):
        with st.spinner("Analyzing temporal variance and prediction error..."):
            
            # Preprocessing
            features = ['CPU_Usage', 'Memory_Usage', 'Disk_IO', 'Network_IO']
            scaler = MinMaxScaler()
            scaled_data = scaler.fit_transform(df[features])
            
            # Sequence Creation
            window = 30
            X = [scaled_data[i:i+window] for i in range(len(scaled_data) - window)]
            X = np.array(X)
            X_input = torch.tensor(X[:, :-1, :], dtype=torch.float32)
            y_actual = torch.tensor(X[:, -1, :], dtype=torch.float32)

            # Load Model
            model = ZombiePredictor()
            if os.path.exists(r'C:\Users\semwa\OneDrive\Desktop\zombie-asset-hunter\models\zombie_hunter_v1.pth'):
                model.load_state_dict(torch.load(r'C:\Users\semwa\OneDrive\Desktop\zombie-asset-hunter\models\zombie_hunter_v1.pth'))
                model.eval()

                # Inference
                with torch.no_grad():
                    preds = model(X_input)
                    mse = torch.mean((preds - y_actual)**2, dim=1).numpy()
                    variance = torch.var(X_input, dim=1).mean(dim=1).numpy()
                    
                    # THE MAGIC FORMULA
                    zombie_score = mse / (variance + 1e-6)
                    
                    # Normalize (Z-Score)
                    h_mean, h_std = np.mean(zombie_score[:50]), np.std(zombie_score[:50])
                    z_final = (zombie_score - h_mean) / (h_std + 1e-6)

                # --- 5. DASHBOARD VISUALS ---
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.subheader("Anomaly Intensity Timeline")
                    st.line_chart(z_final)

                # Identify Zombies (Threshold > 3.0)
                zombie_indices = np.where(z_final > 3.0)[0]
                
                with col2:
                    st.subheader("Audit Summary")
                    st.metric("Total Sequences", len(z_final))
                    st.metric("Zombies Found", len(zombie_indices), delta_color="inverse")
                    
                # --- 6. TERMINATION SECTION ---
                st.divider()
                st.subheader("🚀 Action Center")
                
                if len(zombie_indices) > 0:
                    st.warning(f"Warning: {len(zombie_indices)} abandoned assets detected.")
                    
                    # Create a "Select All" termination list
                    audit_list = pd.DataFrame({
                        'Sequence_ID': zombie_indices,
                        'Anomaly_Score': z_final[zombie_indices],
                        'Status': 'IDLE / ABANDONED'
                    })
                    st.table(audit_list.head(10))

                    if st.button("🔥 TERMINATE ALL ZOMBIE ASSETS"):
                        st.balloons()
                        st.success(f"Successfully decommissioned {len(zombie_indices)} assets. Est. Monthly Savings: ${len(zombie_indices)*45:.2f}")
                else:
                    st.success("Fleet is healthy. No zombies detected.")

else:
    st.info("Please upload a CSV file to begin the audit.")