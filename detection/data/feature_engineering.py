# data/feature_engineering.py
"""
PaySim dataset feature engineering pipeline.

PaySim columns:
    step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
    nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud

Engineering steps:
    1. Tokenise nameOrig / nameDest via vault.
    2. One-hot encode transaction type.
    3. Derive balance-error features (key fraud signal).
    4. Log-transform skewed monetary columns.
    5. Drop identifiers and leakage columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import logging

from vault.token_vault import TokenVault

logger = logging.getLogger(__name__)


TRANSACTION_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


class PaySimPipeline:
    def __init__(self, vault: TokenVault, scaler_path: str = "artifacts/scaler.pkl"):
        self._vault       = vault
        self._scaler_path = scaler_path
        self._scaler: StandardScaler | None = None

    # ── Public ────────────────────────────────────────────────

    def fit_transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Full pipeline for training. Fits the scaler."""
        df = self._tokenise(df)
        df = self._engineer(df)
        X, y = self._split_features(df)
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)
        joblib.dump(self._scaler, self._scaler_path)
        logger.info("Scaler fitted and saved to %s", self._scaler_path)
        return X_scaled, y.values

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Inference-time transform. Scaler must already be fitted/loaded."""
        if self._scaler is None:
            self._scaler = joblib.load(self._scaler_path)
        df = self._tokenise(df)
        df = self._engineer(df)
        X, _ = self._split_features(df, inference=True)
        return self._scaler.transform(X)

    def load_scaler(self):
        self._scaler = joblib.load(self._scaler_path)

    # ── Private ───────────────────────────────────────────────

    def _tokenise(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replace raw identifiers with vault tokens (in-place copy)."""
        df = df.copy()
        all_ids = pd.concat([df["nameOrig"], df["nameDest"]]).unique().tolist()
        logger.info("Tokenising %d unique identifiers…", len(all_ids))
        self._vault.store_batch(all_ids)

        tokenizer = self._vault._tokenizer          # reuse same HMAC instance
        df["tokenOrig"] = df["nameOrig"].map(tokenizer.tokenize)
        df["tokenDest"] = df["nameDest"].map(tokenizer.tokenize)
        df.drop(columns=["nameOrig", "nameDest"], inplace=True)
        return df

    def _engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        """Derive informative features; drop columns irrelevant or leaking."""
        df = df.copy()

        # ── Balance error features ─────────────────────────────
        # Fraudsters often drain accounts: newBalance = 0, oldBalance > 0
        # These two features are among the strongest fraud signals in PaySim.
        df["errorOrig"] = (
            df["newbalanceOrig"] - df["oldbalanceOrg"] + df["amount"]
        )
        df["errorDest"] = (
            df["oldbalanceDest"] - df["newbalanceDest"] + df["amount"]
        )

        # ── Log transforms for heavy-tailed monetary columns ──
        for col in ["amount", "oldbalanceOrg", "newbalanceOrig",
                    "oldbalanceDest", "newbalanceDest"]:
            df[f"log_{col}"] = np.log1p(df[col])

        # ── One-hot encode transaction type ───────────────────
        for t in TRANSACTION_TYPES:
            df[f"type_{t}"] = (df["type"] == t).astype(int)

        # ── Drop raw / leakage / identifier columns ───────────
        drop_cols = [
            "type", "step",
            "tokenOrig", "tokenDest",      # opaque strings, not useful raw
            "isFlaggedFraud",              # rule-based flag → data leakage
            "amount", "oldbalanceOrg", "newbalanceOrig",
            "oldbalanceDest", "newbalanceDest",
        ]
        df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)
        return df

    def _split_features(
        self, df: pd.DataFrame, inference: bool = False
    ) -> tuple[pd.DataFrame, pd.Series | None]:
        target = "isFraud"
        feature_cols = [c for c in df.columns if c != target]
        X = df[feature_cols]
        y = df[target] if target in df.columns else None
        return X, y


def feature_names() -> list[str]:
    """Return ordered feature list (matches training order)."""
    base = ["errorOrig", "errorDest"]
    log_cols = [
        f"log_{c}" for c in [
            "amount", "oldbalanceOrg", "newbalanceOrig",
            "oldbalanceDest", "newbalanceDest",
        ]
    ]
    type_cols = [f"type_{t}" for t in TRANSACTION_TYPES]
    return base + log_cols + type_cols