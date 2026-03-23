# 🧟 Zombie Asset Hunter: AI-Driven Cloud Cost Optimization

**Zombie Asset Hunter** is a deep-learning-based anomaly detection system designed to identify "Zombie" cloud instances—servers that are technically "running" but are functionally abandoned.

### 🚀 The Problem: The "Simplicity Bias"
Standard Autoencoders fail at detecting idle servers because a **flatline (0% usage)** is mathematically simpler to reconstruct than complex, healthy traffic. This project solves this by implementing a **Variance-Weighted Anomaly Score**.

## 🛠️ Technical Innovation
This project uses an **LSTM-based Forecasting** approach combined with a custom heuristic:

$$Score = \frac{MSE}{\sigma^2 + \epsilon}$$

By dividing Prediction Error (MSE) by Temporal Variance ($\sigma^2$), we force the anomaly score to **spike** when a server loses its "pulse," even if the AI's raw prediction error is low.

## 📦 Project Structure
* **`src/data_loader.py`**: Robust CSV parsing with dynamic column detection.
* **`src/train.py`**: LSTM Predictor training with **Jitter Injection**.
* **`app.py`**: Interactive **Streamlit Dashboard** for real-time auditing.

## 📊 Performance
* **10x Separation:** Clearer distinction between idle and active states.
* **3-Sigma Detection:** All zombies flagged with a **Z-Score > 3.0**.

## 💻 Quick Start
1. **Install:** `pip install streamlit pandas torch scikit-learn matplotlib`
2. **Train:** `python -m src.train`
3. **Audit:** `streamlit run app.py`

## Tech Stack & Tools

**Category**         **Technology**          **Implementation**

**DeepLearning**      PyTorch       (LSTM)Multi-layer Recurrent Neural Network for temporal sequence forecasting          **Data Engineering**  Pandas & NumPy   High-performance sliding window creation and vectorized variance analysis.**Preprocessing**     Scikit           LearnMinMaxScaler for feature normalization across heterogeneous cloud metrics.**Dashboard**         Streamlit        Interactive UI for CSV uploads, real-time auditing, and asset termination.**Visualization**     Matplotlib       Anomaly intensity plotting and statistical Z-Score distribution mapping.**Environment**       Python 3.10+     Virtual environment management and dependency tracking via pip.~

---
**Developed by Dhruv Semwal** | *Computer Science Student specializing in AI-driven Cloud Efficiency*