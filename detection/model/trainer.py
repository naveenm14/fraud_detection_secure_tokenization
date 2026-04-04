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
            "Before SMOTE  train fraud rate: %.4f%%",
            y_tr.mean() * 100,
        )

        # ── 2. SMOTE on training split only ───────────────────
        smote = SMOTE(sampling_strategy='auto', random_state=42, n_jobs=-1)
        X_tr_res, y_tr_res = smote.fit_resample(X_tr, y_tr)
        logger.info(
            "After SMOTE   train fraud rate: %.4f%%",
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