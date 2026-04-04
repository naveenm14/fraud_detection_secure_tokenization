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
        password="chikky153"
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
    print(" Database and table created successfully.")


if __name__ == "__main__":
    setup()