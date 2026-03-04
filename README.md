# LSTM Autoencoder for Anomaly Detection (TEP Dataset)

A deep LSTM Autoencoder that learns normal multivariate time-series behavior from refinery process sensors. During inference, large reconstruction errors signal anomalies — mirroring HPCL's PADS approach.

---

## Dataset

**Tennessee Eastman Process (TEP)** — a standard benchmark for process monitoring and fault detection.
- 52 measured variables (XMEAS(1)–XMEAS(41), XMV(1)–XMV(11))
- 21 fault types simulated over continuous runs
- Source: [anasouzac/new_tep_datasets](https://github.com/anasouzac/new_tep_datasets)

The dataset (~164 MB) is downloaded automatically on first run and placed in `data/`.

---

## Project Structure

```
Anomaly_Detection/
├── run.py               ← Entry point (run from project root)
├── requirements.txt
├── src/
│   ├── main.py          ← Pipeline orchestrator
│   ├── data_loader.py   ← Download, preprocess, window
│   ├── model.py         ← LSTM Autoencoder (PyTorch)
│   ├── train.py         ← Training loop + early stopping
│   ├── evaluate.py      ← Threshold, metrics, detection delay
│   └── visualize.py     ← EDA + post-evaluation plots
├── data/                ← Auto-created, holds downloaded CSV
└── plots/               ← Auto-created, holds output charts
```

---

## Setup & Run

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the pipeline
python run.py
```

---

## Pipeline

1. **Preprocessing** — downloads TEP CSV, applies `StandardScaler` per variable
2. **EDA Visualizations** — autocorrelation plots (justify LSTM), raw vs scaled data
3. **Sequence Windowing** — 50-time-step sliding windows, stride = 1
4. **Model** — stacked LSTM Encoder → latent vector → LSTM Decoder
5. **Training** — MSE loss on normal-only windows, early stopping on validation
6. **Threshold** — `mean + 3σ` of reconstruction error on validation normal data
7. **Evaluation** — Precision, Recall, F1, ROC-AUC, Detection Delay (time steps)
8. **Post-Evaluation Visualizations** — error distributions, anomaly scores over time, ROC curve

---

## Outputs (`plots/`)

| File | Description |
|---|---|
| `temporal_dependencies_autocorr.png` | Autocorrelation plots justifying LSTM selection |
| `preprocessing_effects.png` | Raw vs. scaled variable comparison |
| `training_loss.png` | Train & validation MSE loss curves |
| `reconstruction_error_dist.png` | Error histogram: Normal vs. Anomaly |
| `anomaly_scores_time.png` | Score over time with threshold & true labels |
| `roc_curve.png` | ROC-AUC curve |
