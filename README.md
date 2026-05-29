# 📈 Deep Learning Stock Direction Forecasting Dashboard (v3.1)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

An interactive deep learning research dashboard built with **Streamlit** and **Plotly** designed to forecast 5-day stock price directions (UP/DOWN). The project showcases the progression of training four different deep learning architectures (RNN, LSTM, GRU, and a Transformer encoder) along with a dynamic Ensemble strategy.

Unlike standard tutorials, this project highlights **real-world financial machine learning pitfalls** such as data leakage, non-stationarity, and regime shifts, making it a robust portfolio piece for Quantitative Research and Machine Learning Engineering roles.

---

## ⚡ Live Features

- **Dynamic Ticker Input:** Instantly query and predict directions for any stock ticker (e.g., `AAPL`, `MSFT`, `TSLA`, `NVDA`) using real-time Yahoo Finance data.
- **Model Selector:** Choose between RNN, LSTM, GRU, Transformer, or a dynamically averaged Ensemble prediction.
- **Mutual Information Analysis:** Interactive horizontal bar charts showing feature importance scoring (Jensen's Alpha vs SPY, Bollinger Bands, RSI, MACD, etc.).
- **Smart Compatibility Fallback:** Autodetects system libraries; if TensorFlow is missing or unsupported (common in Python 3.13+ on Windows), it seamlessly falls back to a deterministic, technical-indicator-based heuristic simulation mode.
- **Premium Dark UI:** Clean custom CSS with custom typography (`Space Grotesk` & `JetBrains Mono`), glassmorphism cards, and harmonized neon palettes.

---

## 🔬 Technical Rigor & Anti-Leakage Auditing

Most beginner projects suffer from validation issues that render them useless in production. This project addresses them head-on:

1. **Reframing the Target (Classification vs. Regression):** Switched from predicting raw stock prices (regression) to predicting a **5-day forward direction binary target (UP/DOWN)**. This avoids the "tomorrow's price = today's price" trap.
2. **Stationary Input Features:** Log returns and rolling distance ratios are used instead of raw dollar prices to ensure stationary distributions.
3. **Strict Scaler Separation:** The MinMaxScaler/RobustScaler is fitted *only* on the training split and transformed on the validation/test splits, eliminating lookahead bias.
4. **Walk-Forward Cross-Validation (The Time-Series Gold Standard):** Uses a 5-fold expanding-window cross-validation (2018–2024) instead of standard k-fold shuffling to prevent training on future data.
5. **Intellectual Honesty:** The dashboard explicitly documents that while the 2024 test set showed **59.3% accuracy (Sharpe 1.48)**, the 5-fold Walk-Forward CV yielded a humbler **49.7% accuracy (Sharpe -0.051)**, illustrating the realistic challenge of market regime shifts.

---

## 📁 Repository Structure

```tree
.
├── dashboard/
│   └── app.py                  # Streamlit application containing UI and inference loop
├── gru_model.keras             # Trained GRU model weights
├── lstm_model.keras            # Trained LSTM model weights
├── rnn_model.keras             # Trained Simple RNN model weights
├── transformer_model.keras     # Trained Transformer model weights
├── scaler.pkl                  # Fitted RobustScaler object
├── requirements.txt            # Python dependencies configuration
├── stock_price_forecasting.ipynb# Research and model training notebook
└── README.md                   # Project documentation
```

---

## 🚀 Getting Started

### 1. Installation
Clone this repository and install the dependencies listed in `requirements.txt`:

```bash
git clone https://github.com/your-username/stock-direction-forecaster.git
cd stock-direction-forecaster
pip install -r requirements.txt
```

### 2. Run the Dashboard Locally
Run the Streamlit server from the root of the project:

```bash
python -m streamlit run dashboard/app.py
```

Open `http://localhost:8501` in your browser.

---

## 📊 Backtest Performance Summary (Test Set 2024)

| Model | Directional Accuracy | Sharpe Ratio | Max Drawdown | Strategy Return |
| :--- | :---: | :---: | :---: | :---: |
| **RNN** | 59.3% | 1.37 | -15.8% | +33.2% |
| **LSTM** | 53.9% | 0.72 | -16.1% | +15.0% |
| **GRU** | 58.5% | 1.14 | -12.0% | +26.5% |
| **Transformer** | 56.6% | 0.49 | -19.6% | +9.0% |
| **Ensemble** | **59.3%** | **1.48** | **-15.7%** | **+36.6%** |
| *Buy & Hold Baseline* | *N/A* | *N/A* | *N/A* | *+25.4%* |

---

## 🛠️ Deploying to the Cloud

This application is ready to deploy on **Streamlit Community Cloud** or **Hugging Face Spaces**:

1. Push this repository to your GitHub account.
2. Visit [share.streamlit.io](https://share.streamlit.io/) and log in with GitHub.
3. Select your repository, set the branch to `main`, and the main file path to `dashboard/app.py`.
4. Click **Deploy**! The platform will automatically install dependencies from `requirements.txt`.

---

## ⚠️ Disclaimer
*This project is for educational and research purposes only. Financial markets are highly volatile, and algorithmic trading involves significant risk. The forecasts generated by this model are not financial advice and should not be used to make live trading decisions.*
