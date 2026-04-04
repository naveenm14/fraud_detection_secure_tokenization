# scripts/train_pipeline.py
"""
End-to-end training pipeline.

Usage:
    python -m scripts.train_pipeline --data path/to/PS_20174392719_1491204439457_log.csv
"""
import argparse
import logging
import pandas as pd

from config.settings import get_settings
from security.key_manager import KeyManager
from tokenization.tokenizer import HMACTokenizer
from vault.token_vault import TokenVault
from data.feature_engineering import PaySimPipeline
from model.trainer import FraudTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main(data_path: str):
    settings  = get_settings()
    km        = KeyManager(settings.master_key_bytes)
    tokenizer = HMACTokenizer(settings.hmac_secret_bytes)
    vault     = TokenVault(km, tokenizer, settings.db_url)
    pipeline  = PaySimPipeline(vault, scaler_path=settings.SCALER_PATH)
    trainer   = FraudTrainer(model_path=settings.MODEL_PATH, epochs=30)

    logger.info("Loading dataset from %s …", data_path)
    df = pd.read_csv(data_path)
    logger.info("Dataset shape: %s | Fraud rate: %.4f%%",
                df.shape, df["isFraud"].mean() * 100)

    # Only TRANSFER and CASH_OUT contain fraud in PaySim
    df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].reset_index(drop=True)
    logger.info("Filtered to TRANSFER/CASH_OUT: %s rows", len(df))

    X, y = pipeline.fit_transform(df)
    logger.info("Features shape: %s", X.shape)

    trainer.train(X, y)
    logger.info("Training complete. Model saved to %s", settings.MODEL_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to PaySim CSV")
    args = parser.parse_args()
    main(args.data)