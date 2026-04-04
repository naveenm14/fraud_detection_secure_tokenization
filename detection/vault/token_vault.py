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