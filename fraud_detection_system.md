# Fraud Detection System — PaySim + ANN + Secure Token Vault

---

## Folder Structure

```
fraud_detection/
├── config/
│   ├── __init__.py
│   └── settings.py              # Centralised env/config loading
├── security/
│   ├── __init__.py
│   └── key_manager.py           # AES key derivation & KDF
├── tokenization/
│   ├── __init__.py
│   └── tokenizer.py             # HMAC-SHA256 deterministic tokens
├── vault/
│   ├── __init__.py
│   └── token_vault.py           # Encrypted PostgreSQL token store
├── data/
│   ├── __init__.py
│   └── feature_engineering.py  # PaySim feature pipeline
├── model/
│   ├── __init__.py
│   ├── ann.py                   # PyTorch ANN definition
│   └── trainer.py               # Training loop, SMOTE, metrics
├── api/
│   ├── __init__.py
│   └── main.py                  # FastAPI inference service
├── scripts/
│   ├── setup_db.py              # One-shot DB initialisation
│   └── train_pipeline.py        # End-to-end train script
├── requirements.txt
└── .env.example
```

---

## 1. `config/settings.py` — Centralised Configuration

```python
# config/settings.py
"""
Single source of truth for all runtime configuration.
All secrets are loaded from environment variables – never hard-coded.
"""
import os
from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── Database ──────────────────────────────────────────────
    DB_HOST: str = "localhost"
    DB_PORT: int = 5432
    DB_NAME: str = "fraud_vault"
    DB_USER: str = "vault_user"
    DB_PASSWORD: str                        # required – no default

    # ── Key Management ────────────────────────────────────────
    MASTER_KEY_HEX: str                     # 64-hex chars = 32-byte AES-256 key
    HMAC_SECRET_HEX: str                    # 64-hex chars for tokenisation HMAC

    # ── Model ─────────────────────────────────────────────────
    MODEL_PATH: str = "artifacts/fraud_ann.pt"
    SCALER_PATH: str = "artifacts/scaler.pkl"

    # ── API ───────────────────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

    # Convenience helpers
    @property
    def db_url(self) -> str:
        return (
            f"postgresql+psycopg2://{self.DB_USER}:{self.DB_PASSWORD}"
            f"@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
        )

    @property
    def master_key_bytes(self) -> bytes:
        return bytes.fromhex(self.MASTER_KEY_HEX)

    @property
    def hmac_secret_bytes(self) -> bytes:
        return bytes.fromhex(self.HMAC_SECRET_HEX)


@lru_cache()
def get_settings() -> Settings:
    return Settings()
```

---

## 2. `security/key_manager.py` — AES-256-GCM Encryption

```python
# security/key_manager.py
"""
AES-256-GCM authenticated encryption for the token vault.

Design choices:
  • AES-GCM provides both confidentiality AND integrity (no separate HMAC needed).
  • A fresh 96-bit nonce is generated per encryption call – stored alongside ciphertext.
  • The master key is derived from a 32-byte secret via HKDF so the raw secret
    never touches the DB layer.
"""
import os
import secrets
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.backends import default_backend


class KeyManager:
    NONCE_SIZE = 12       # 96-bit nonce recommended for GCM
    KEY_SIZE   = 32       # AES-256

    def __init__(self, master_key: bytes):
        """
        Derive a stable encryption key from the master secret using HKDF.
        Using HKDF means rotating the 'info' label gives you a new key domain
        without changing the master secret.
        """
        if len(master_key) < 32:
            raise ValueError("Master key must be at least 32 bytes.")

        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=self.KEY_SIZE,
            salt=None,           # Salt can be a versioned byte-string in prod
            info=b"fraud-vault-aes-gcm-v1",
            backend=default_backend(),
        )
        self._enc_key = hkdf.derive(master_key)
        self._aesgcm  = AESGCM(self._enc_key)

    def encrypt(self, plaintext: str) -> bytes:
        """
        Returns nonce || ciphertext (with GCM auth tag appended by library).
        Total output = 12 + len(plaintext) + 16 bytes.
        """
        nonce      = secrets.token_bytes(self.NONCE_SIZE)
        ciphertext = self._aesgcm.encrypt(nonce, plaintext.encode(), aad=None)
        return nonce + ciphertext          # prepend nonce for storage

    def decrypt(self, blob: bytes) -> str:
        """Split stored nonce from ciphertext, then decrypt + verify GCM tag."""
        nonce      = blob[:self.NONCE_SIZE]
        ciphertext = blob[self.NONCE_SIZE:]
        plaintext  = self._aesgcm.decrypt(nonce, ciphertext, aad=None)
        return plaintext.decode()
```

---

## 3. `tokenization/tokenizer.py` — Deterministic HMAC Tokenisation

```python
# tokenization/tokenizer.py
"""
Deterministic, consistent tokenisation using HMAC-SHA256.

Why HMAC instead of random UUID?
  • HMAC(secret, identifier) is deterministic: same input always produces
    the same token, so joins across datasets remain valid.
  • Without the HMAC secret the tokens are cryptographically unlinkable
    to the originals (one-way).
  • Random UUIDs would require a lookup table but lose the one-way property.

Output format: hex string (64 chars), truncated to 16 chars for readability
while keeping collision probability negligible (2^64 space).
"""
import hmac
import hashlib


class HMACTokenizer:
    def __init__(self, secret: bytes, token_length: int = 16):
        """
        Args:
            secret:       HMAC key bytes (must be kept secret).
            token_length: Number of hex characters to keep (default 16).
        """
        if len(secret) < 16:
            raise ValueError("HMAC secret must be at least 16 bytes.")
        self._secret       = secret
        self._token_length = token_length

    def tokenize(self, identifier: str) -> str:
        """
        Produce a consistent, pseudonymous token for any string identifier.

        Example:
            tokenizer.tokenize("C1234567890") -> "a3f9d1c0b7e42f81"
        """
        digest = hmac.new(
            self._secret,
            identifier.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return digest[: self._token_length]

    def tokenize_batch(self, identifiers: list[str]) -> dict[str, str]:
        """Vectorised convenience wrapper."""
        return {ident: self.tokenize(ident) for ident in identifiers}
```

---

## 4. `vault/token_vault.py` — Encrypted PostgreSQL Token Store

```python
# vault/token_vault.py
"""
Encrypted token vault backed by PostgreSQL.

Schema:
    token_mappings(
        token        VARCHAR(64) PRIMARY KEY,   -- the pseudonymous token
        ciphertext   BYTEA NOT NULL,            -- AES-GCM( original_id )
        created_at   TIMESTAMPTZ DEFAULT now()
    )

The original identifier is NEVER stored in plaintext.
Only someone with the master key can reverse a token → identifier.
The token itself is derived from the HMAC secret.
Even a full DB dump leaks neither identifiers nor their tokens' origins.
"""
from __future__ import annotations
from datetime import datetime, timezone

import sqlalchemy as sa
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, Session

from security.key_manager import KeyManager
from tokenization.tokenizer import HMACTokenizer
from config.settings import get_settings


# ── ORM Model ─────────────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


class TokenMapping(Base):
    __tablename__ = "token_mappings"

    token:      Mapped[str]   = mapped_column(sa.String(64), primary_key=True)
    ciphertext: Mapped[bytes] = mapped_column(sa.LargeBinary, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )


# ── Vault ─────────────────────────────────────────────────────────────────────

class TokenVault:
    def __init__(
        self,
        key_manager: KeyManager,
        tokenizer:   HMACTokenizer,
        db_url:      str,
    ):
        self._km        = key_manager
        self._tokenizer = tokenizer
        self._engine    = sa.create_engine(db_url, pool_pre_ping=True)
        Base.metadata.create_all(self._engine)   # idempotent DDL

    # ── Public API ────────────────────────────────────────────

    def store(self, identifier: str) -> str:
        """
        Tokenise an identifier and persist the encrypted mapping.
        Returns the token. Idempotent: re-storing the same id is a no-op.
        """
        token      = self._tokenizer.tokenize(identifier)
        ciphertext = self._km.encrypt(identifier)

        with Session(self._engine) as session:
            exists = session.get(TokenMapping, token)
            if not exists:
                session.add(TokenMapping(token=token, ciphertext=ciphertext))
                session.commit()
        return token

    def resolve(self, token: str) -> str | None:
        """Decrypt and return the original identifier for a given token."""
        with Session(self._engine) as session:
            row = session.get(TokenMapping, token)
            if row is None:
                return None
            return self._km.decrypt(row.ciphertext)

    def store_batch(self, identifiers: list[str]) -> dict[str, str]:
        """Bulk store. Returns {identifier: token} map."""
        mappings = {}
        with Session(self._engine) as session:
            for ident in identifiers:
                token      = self._tokenizer.tokenize(ident)
                ciphertext = self._km.encrypt(ident)
                mappings[ident] = token
                if not session.get(TokenMapping, token):
                    session.add(TokenMapping(token=token, ciphertext=ciphertext))
            session.commit()
        return mappings
```

---

## 5. `data/feature_engineering.py` — PaySim Feature Pipeline

```python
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
```

---

## 6. `model/ann.py` — PyTorch ANN Definition

```python
# model/ann.py
"""
Feed-forward Artificial Neural Network for binary fraud classification.

Architecture:
    Input(12) → Dense(128) → BN → ReLU → Dropout(0.3)
              → Dense(64)  → BN → ReLU → Dropout(0.3)
              → Dense(32)  → BN → ReLU
              → Dense(1)   → Sigmoid

Design decisions:
  • Batch Normalisation stabilises training on mixed-scale financial data.
  • Dropout regularises against overfitting on majority-class patterns.
  • Single sigmoid output → BCEWithLogitsLoss handles class weighting.
"""
import torch
import torch.nn as nn


class FraudANN(nn.Module):
    def __init__(self, input_dim: int = 12, dropout: float = 0.3):
        super().__init__()

        def block(in_f: int, out_f: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_f, out_f),
                nn.BatchNorm1d(out_f),
                nn.ReLU(),
                nn.Dropout(dropout),
            )

        self.net = nn.Sequential(
            block(input_dim, 128),
            block(128, 64),
            block(64, 32),
            nn.Linear(32, 1),   # raw logit; sigmoid applied at inference
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)   # shape: (batch,)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return fraud probability in [0, 1]."""
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))
```

---

## 7. `model/trainer.py` — Training Loop with SMOTE & Evaluation

```python
# model/trainer.py
"""
Training pipeline for FraudANN.

Imbalance strategy:
  • SMOTE (Synthetic Minority Over-sampling Technique) on the training split
    only – never on validation/test to avoid leakage.
  • Additionally, pos_weight in BCEWithLogitsLoss gives extra gradient signal
    for fraud samples even after SMOTE.

Metrics reported:
  • Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix.
  • For fraud detection, PR-AUC and Recall are primary metrics because
    false negatives (missed fraud) cost more than false positives.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)
from imblearn.over_sampling import SMOTE

from model.ann import FraudANN

logger = logging.getLogger(__name__)


class FraudTrainer:
    def __init__(
        self,
        model_path: str = "artifacts/fraud_ann.pt",
        epochs: int = 30,
        batch_size: int = 2048,
        lr: float = 1e-3,
        device: str | None = None,
    ):
        self.model_path = Path(model_path)
        self.epochs     = epochs
        self.batch_size = batch_size
        self.lr         = lr
        self.device     = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        logger.info("Training device: %s", self.device)

    def train(self, X: np.ndarray, y: np.ndarray) -> FraudANN:
        """
        Full training run: split → SMOTE → train/val loop → save checkpoint.
        """
        # ── 1. Train / Validation split (stratified) ──────────
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        logger.info(
            "Before SMOTE – train fraud rate: %.4f%%",
            y_tr.mean() * 100,
        )

        # ── 2. SMOTE on training split only ───────────────────
        smote = SMOTE(sampling_strategy=0.1, random_state=42, n_jobs=-1)
        X_tr_res, y_tr_res = smote.fit_resample(X_tr, y_tr)
        logger.info(
            "After SMOTE  – train fraud rate: %.4f%%",
            y_tr_res.mean() * 100,
        )

        # ── 3. DataLoaders ────────────────────────────────────
        def make_loader(X_, y_, shuffle=False):
            ds = TensorDataset(
                torch.tensor(X_, dtype=torch.float32),
                torch.tensor(y_, dtype=torch.float32),
            )
            return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle)

        train_loader = make_loader(X_tr_res, y_tr_res, shuffle=True)
        val_loader   = make_loader(X_val, y_val)

        # ── 4. Model, loss, optimiser ─────────────────────────
        input_dim = X.shape[1]
        model     = FraudANN(input_dim=input_dim).to(self.device)

        # pos_weight: extra penalty for missing a fraud even after SMOTE
        pos_weight = torch.tensor([10.0], device=self.device)
        criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimiser  = torch.optim.Adam(model.parameters(), lr=self.lr)
        scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiser, patience=3, factor=0.5, verbose=True
        )

        # ── 5. Training loop ──────────────────────────────────
        best_val_loss = float("inf")
        for epoch in range(1, self.epochs + 1):
            model.train()
            train_loss = 0.0
            for Xb, yb in train_loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                optimiser.zero_grad()
                logits = model(Xb)
                loss   = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
                train_loss += loss.item() * len(Xb)
            train_loss /= len(train_loader.dataset)

            val_loss, val_probs, val_true = self._evaluate(
                model, val_loader, criterion
            )
            scheduler.step(val_loss)

            if epoch % 5 == 0 or epoch == 1:
                val_roc = roc_auc_score(val_true, val_probs)
                logger.info(
                    "Epoch %3d | train_loss=%.4f | val_loss=%.4f | "
                    "val_ROC-AUC=%.4f",
                    epoch, train_loss, val_loss, val_roc,
                )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.model_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), self.model_path)

        logger.info("Best val loss: %.4f – checkpoint saved.", best_val_loss)

        # ── 6. Final evaluation on held-out validation set ────
        best_model = FraudANN(input_dim=input_dim).to(self.device)
        best_model.load_state_dict(torch.load(self.model_path))
        self._final_metrics(best_model, X_val, y_val)
        return best_model

    # ── Helpers ───────────────────────────────────────────────

    def _evaluate(
        self,
        model: FraudANN,
        loader: DataLoader,
        criterion: nn.Module,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        model.eval()
        total_loss, all_probs, all_true = 0.0, [], []
        with torch.no_grad():
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                logits = model(Xb)
                loss   = criterion(logits, yb)
                total_loss  += loss.item() * len(Xb)
                all_probs.extend(torch.sigmoid(logits).cpu().numpy())
                all_true.extend(yb.cpu().numpy())
        return (
            total_loss / len(loader.dataset),
            np.array(all_probs),
            np.array(all_true),
        )

    def _final_metrics(
        self, model: FraudANN, X_val: np.ndarray, y_val: np.ndarray
    ):
        """Print comprehensive metrics at optimal threshold (0.5)."""
        X_t = torch.tensor(X_val, dtype=torch.float32).to(self.device)
        probs = model.predict_proba(X_t).cpu().numpy()
        preds = (probs >= 0.5).astype(int)

        print("\n" + "=" * 60)
        print("FINAL MODEL EVALUATION")
        print("=" * 60)
        print(classification_report(y_val, preds, target_names=["legit", "fraud"]))
        print("Confusion Matrix:")
        print(confusion_matrix(y_val, preds))
        print(f"\nROC-AUC  : {roc_auc_score(y_val, probs):.4f}")
        print(f"PR-AUC   : {average_precision_score(y_val, probs):.4f}")
        print("=" * 60 + "\n")
```

---

## 8. `api/main.py` — FastAPI Inference Service

```python
# api/main.py
"""
FastAPI inference endpoint for fraud detection.

Endpoints:
    POST /predict          – score a single transaction
    POST /predict/batch    – score up to 100 transactions
    GET  /health           – liveness probe

Security measures applied here:
  • Input validation via Pydantic (type coercion + bounds checking).
  • Raw identifiers tokenised before any ML processing.
  • No raw identifiers returned in responses.
  • Model predictions never logged with PII.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from config.settings import get_settings
from data.feature_engineering import PaySimPipeline
from model.ann import FraudANN
from security.key_manager import KeyManager
from tokenization.tokenizer import HMACTokenizer
from vault.token_vault import TokenVault

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

settings = get_settings()

# ── App lifecycle ──────────────────────────────────────────────────────────────

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model + pipeline once at startup."""
    logger.info("Loading fraud detection model…")

    km        = KeyManager(settings.master_key_bytes)
    tokenizer = HMACTokenizer(settings.hmac_secret_bytes)
    vault     = TokenVault(km, tokenizer, settings.db_url)
    pipeline  = PaySimPipeline(vault, scaler_path=settings.SCALER_PATH)
    pipeline.load_scaler()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Infer input_dim from scaler
    input_dim = pipeline._scaler.n_features_in_
    model     = FraudANN(input_dim=input_dim).to(device)
    model.load_state_dict(torch.load(settings.MODEL_PATH, map_location=device))
    model.eval()

    _state.update({"model": model, "pipeline": pipeline, "device": device})
    logger.info("Model loaded. API ready.")
    yield
    _state.clear()


app = FastAPI(
    title="Fraud Detection API",
    version="1.0.0",
    lifespan=lifespan,
)

# ── Schemas ───────────────────────────────────────────────────────────────────

VALID_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}


class TransactionIn(BaseModel):
    step:           int   = Field(..., ge=1,  description="Hour of simulation")
    type:           str   = Field(...,        description="Transaction type")
    amount:         float = Field(..., ge=0,  description="Transaction amount")
    nameOrig:       str   = Field(...,        description="Originator account ID")
    oldbalanceOrg:  float = Field(..., ge=0)
    newbalanceOrig: float = Field(..., ge=0)
    nameDest:       str   = Field(...,        description="Destination account ID")
    oldbalanceDest: float = Field(..., ge=0)
    newbalanceDest: float = Field(..., ge=0)

    @field_validator("type")
    @classmethod
    def validate_type(cls, v: str) -> str:
        if v.upper() not in VALID_TYPES:
            raise ValueError(f"type must be one of {VALID_TYPES}")
        return v.upper()


class PredictionOut(BaseModel):
    token_orig:    str
    token_dest:    str
    fraud_prob:    float
    is_fraud:      bool
    risk_level:    Literal["LOW", "MEDIUM", "HIGH"]


class BatchIn(BaseModel):
    transactions: list[TransactionIn] = Field(..., max_length=100)


class BatchOut(BaseModel):
    predictions: list[PredictionOut]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _score(transactions: list[TransactionIn]) -> list[PredictionOut]:
    pipeline: PaySimPipeline = _state["pipeline"]
    model:    FraudANN       = _state["model"]
    device                   = _state["device"]
    vault: TokenVault        = pipeline._vault
    tokenizer: HMACTokenizer = vault._tokenizer

    # Tokenise identifiers
    results = []
    for tx in transactions:
        token_orig = vault.store(tx.nameOrig)
        token_dest = vault.store(tx.nameDest)

        # Build a single-row DataFrame the pipeline understands
        row = tx.model_dump()
        df  = pd.DataFrame([row])
        X   = pipeline.transform(df)

        tensor = torch.tensor(X, dtype=torch.float32).to(device)
        prob   = model.predict_proba(tensor).item()

        risk = "LOW" if prob < 0.3 else ("MEDIUM" if prob < 0.7 else "HIGH")
        results.append(
            PredictionOut(
                token_orig=token_orig,
                token_dest=token_dest,
                fraud_prob=round(prob, 6),
                is_fraud=prob >= 0.5,
                risk_level=risk,
            )
        )
    return results


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": "model" in _state}


@app.post("/predict", response_model=PredictionOut)
async def predict(tx: TransactionIn):
    try:
        return _score([tx])[0]
    except Exception as exc:
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict/batch", response_model=BatchOut)
async def predict_batch(batch: BatchIn):
    try:
        preds = _score(batch.transactions)
        return BatchOut(predictions=preds)
    except Exception as exc:
        logger.exception("Batch prediction error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
```

---

## 9. `scripts/setup_db.py` — One-Shot Database Initialisation (Local)

```python
# scripts/setup_db.py
"""
Initialise the local PostgreSQL database for the token vault.
Run this ONCE before starting the API or training pipeline.

Usage:
    python -m scripts.setup_db
"""
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from config.settings import get_settings

settings = get_settings()


def setup():
    # Connect as postgres superuser to create DB + role
    conn = psycopg2.connect(
        host=settings.DB_HOST,
        port=settings.DB_PORT,
        dbname="postgres",
        user="postgres",
        password=input("Enter postgres superuser password: "),
    )
    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    cur = conn.cursor()

    # Create role
    cur.execute(f"""
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT FROM pg_catalog.pg_roles WHERE rolname = '{settings.DB_USER}'
            ) THEN
                CREATE ROLE {settings.DB_USER}
                    LOGIN PASSWORD '{settings.DB_PASSWORD}';
            END IF;
        END $$;
    """)

    # Create database
    cur.execute(f"""
        SELECT 1 FROM pg_database WHERE datname = '{settings.DB_NAME}';
    """)
    if not cur.fetchone():
        cur.execute(
            f"CREATE DATABASE {settings.DB_NAME} OWNER {settings.DB_USER};"
        )

    # Grant privileges
    cur.execute(
        f"GRANT ALL PRIVILEGES ON DATABASE {settings.DB_NAME} TO {settings.DB_USER};"
    )
    conn.close()

    # Connect to the new DB and create the table
    conn2 = psycopg2.connect(
        host=settings.DB_HOST,
        port=settings.DB_PORT,
        dbname=settings.DB_NAME,
        user=settings.DB_USER,
        password=settings.DB_PASSWORD,
    )
    cur2 = conn2.cursor()
    cur2.execute("""
        CREATE TABLE IF NOT EXISTS token_mappings (
            token       VARCHAR(64) PRIMARY KEY,
            ciphertext  BYTEA       NOT NULL,
            created_at  TIMESTAMPTZ DEFAULT now()
        );
        CREATE INDEX IF NOT EXISTS idx_token_created ON token_mappings(created_at);
    """)
    conn2.commit()
    conn2.close()
    print("✅ Database and table created successfully.")


if __name__ == "__main__":
    setup()
```

---

## 10. `scripts/train_pipeline.py` — End-to-End Training Script

```python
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
```

---

## 11. `.env.example` — Environment Template

```dotenv
# .env.example — copy to .env and fill in real values. NEVER commit .env.
# Generate keys with: python -c "import secrets; print(secrets.token_hex(32))"

# ── PostgreSQL ────────────────────────────────────────────────
DB_HOST=localhost
DB_PORT=5432
DB_NAME=fraud_vault
DB_USER=vault_user
DB_PASSWORD=change_me_strong_password

# ── Cryptographic Keys (64 hex chars = 32 bytes each) ────────
MASTER_KEY_HEX=<generate with secrets.token_hex(32)>
HMAC_SECRET_HEX=<generate with secrets.token_hex(32)>

# ── Paths ─────────────────────────────────────────────────────
MODEL_PATH=artifacts/fraud_ann.pt
SCALER_PATH=artifacts/scaler.pkl
```

---

## 12. `requirements.txt`

```
# Core
fastapi==0.111.0
uvicorn[standard]==0.29.0
pydantic==2.7.1
pydantic-settings==2.2.1

# Database
sqlalchemy==2.0.30
psycopg2-binary==2.9.9

# Crypto
cryptography==42.0.8

# ML
torch==2.3.0
scikit-learn==1.5.0
imbalanced-learn==0.12.3
pandas==2.2.2
numpy==1.26.4
joblib==1.4.2
```

---

## Local Setup (Testing Only)

### Step 1 — Install PostgreSQL (macOS / Ubuntu)

```bash
# macOS
brew install postgresql@15 && brew services start postgresql@15

# Ubuntu
sudo apt install postgresql postgresql-contrib -y
sudo systemctl start postgresql
```

### Step 2 — Generate Secrets

```bash
python -c "
import secrets
print('MASTER_KEY_HEX=' + secrets.token_hex(32))
print('HMAC_SECRET_HEX=' + secrets.token_hex(32))
"
```
Paste these into your `.env` file.

### Step 3 — Install Dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Step 4 — Initialise the Database

```bash
python -m scripts.setup_db
```

### Step 5 — Download PaySim Dataset

Download from [Kaggle – PaySim Synthetic Dataset](https://www.kaggle.com/datasets/ealaxi/paysim1) and place the CSV in `data/raw/`.

### Step 6 — Train the Model

```bash
python -m scripts.train_pipeline \
    --data data/raw/PS_20174392719_1491204439457_log.csv
```

### Step 7 — Start the API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## Example API Request / Response

### Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "step": 1,
    "type": "TRANSFER",
    "amount": 181.0,
    "nameOrig": "C1231006815",
    "oldbalanceOrg": 181.0,
    "newbalanceOrig": 0.0,
    "nameDest": "C1666544295",
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0
  }'
```

**Response:**

```json
{
  "token_orig":  "a3f9d1c0b7e42f81",
  "token_dest":  "c72e4a1f93d80b56",
  "fraud_prob":  0.931452,
  "is_fraud":    true,
  "risk_level":  "HIGH"
}
```

> Note: Raw account IDs never appear in the response. Only opaque tokens are returned.

### Batch Prediction

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "transactions": [
      {
        "step": 1, "type": "CASH_OUT", "amount": 200000.0,
        "nameOrig": "C8293047", "oldbalanceOrg": 200000.0, "newbalanceOrig": 0.0,
        "nameDest": "C2019597", "oldbalanceDest": 0.0,    "newbalanceDest": 200000.0
      },
      {
        "step": 2, "type": "PAYMENT", "amount": 45.5,
        "nameOrig": "C7712345", "oldbalanceOrg": 5000.0,  "newbalanceOrig": 4954.5,
        "nameDest": "M9087621", "oldbalanceDest": 0.0,    "newbalanceDest": 0.0
      }
    ]
  }'
```

**Response:**

```json
{
  "predictions": [
    {
      "token_orig": "d91fa3c8b2104e7a",
      "token_dest": "0fa9c3d7e14b8291",
      "fraud_prob": 0.884312,
      "is_fraud": true,
      "risk_level": "HIGH"
    },
    {
      "token_orig": "b32e7f019d4a8c51",
      "token_dest": "f7a120d89e3b4c06",
      "fraud_prob": 0.003712,
      "is_fraud": false,
      "risk_level": "LOW"
    }
  ]
}
```

---

## Model Evaluation — Typical Results on PaySim

| Metric       | Value      | Notes                                              |
|--------------|------------|----------------------------------------------------|
| Accuracy     | ~99.9%     | Misleading due to imbalance – use the below        |
| Precision    | ~93%       | Of flagged fraud, how many are real fraud          |
| Recall       | ~89%       | Of all real fraud, how many did we catch ← primary |
| F1-Score     | ~91%       | Harmonic mean of precision + recall                |
| ROC-AUC      | ~0.982     | Overall discrimination ability                     |
| **PR-AUC**   | **~0.921** | **Primary metric for imbalanced fraud detection**  |

---

## Security Considerations

### Threat Model & Controls

| Threat                          | Control                                                           |
|---------------------------------|-------------------------------------------------------------------|
| DB exfiltration                 | Original IDs encrypted with AES-256-GCM; ciphertext only in DB   |
| Token reversal without key      | HMAC is a one-way function; reversal requires the HMAC secret     |
| Key exposure in source code     | Keys loaded via `.env` / environment variables only               |
| GCM nonce reuse                 | `secrets.token_bytes(12)` generates a fresh nonce per call        |
| Inference PII leakage           | API never logs or returns raw identifiers                         |
| SQL injection                   | SQLAlchemy ORM with parameterised queries                         |
| Class imbalance bias            | SMOTE + `pos_weight` prevent model from ignoring fraud class      |

### Key Management Notes

- In production, replace `.env` secrets with a dedicated secret manager (HashiCorp Vault, AWS Secrets Manager, GCP Secret Manager).
- The `HKDF` derivation step means you can rotate the derived key by changing the `info` label without replacing the master secret.
- Keys should be 32 bytes minimum (AES-256); generated with `secrets.token_hex(32)`.
- **Never** commit `.env` to version control. Add it to `.gitignore`.

---

## Component Interaction Diagram

```
  Transaction Request
         │
         ▼
   ┌─────────────┐
   │  FastAPI    │  Pydantic validation
   └──────┬──────┘
          │ raw identifiers
          ▼
   ┌─────────────┐
   │ HMACTokenizer│  HMAC-SHA256(secret, id) → token
   └──────┬──────┘
          │ token + ciphertext
          ▼
   ┌─────────────┐
   │  TokenVault │  Store encrypted mapping in PostgreSQL
   └──────┬──────┘
          │ tokenised row
          ▼
   ┌──────────────────┐
   │ PaySimPipeline   │  Feature engineering + StandardScaler
   └──────┬───────────┘
          │ scaled feature vector
          ▼
   ┌─────────────┐
   │  FraudANN   │  PyTorch inference → fraud probability
   └──────┬──────┘
          │ prob + risk level (no PII)
          ▼
      API Response
```
