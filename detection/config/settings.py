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
    DB_USER: str = "postgres"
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
            f"postgresql+psycopg2://{self.DB_USER}:{self.DB_PASSWORD}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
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