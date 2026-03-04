"""
Entry point for the LSTM Autoencoder Anomaly Detection pipeline.
Run from the project root:  python run.py
"""
import sys
import os

# Add src/ to path so its modules are importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from main import main  # noqa: E402

if __name__ == "__main__":
    main()
