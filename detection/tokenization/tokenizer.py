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