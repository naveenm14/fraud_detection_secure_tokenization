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
        ciphertext = self._aesgcm.encrypt(nonce, plaintext.encode(),associated_data=None)
        return nonce + ciphertext          # prepend nonce for storage

    def decrypt(self, blob: bytes) -> str:
        """Split stored nonce from ciphertext, then decrypt + verify GCM tag."""
        nonce      = blob[:self.NONCE_SIZE]
        ciphertext = blob[self.NONCE_SIZE:]
        plaintext  = self._aesgcm.decrypt(nonce, ciphertext, associated_data=None)
        return plaintext.decode()