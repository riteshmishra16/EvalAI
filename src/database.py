"""
EvalAI - Database Connection & Session Management
Supports:
  - MySQL via PyMySQL (set MYSQL_URL or DATABASE_URL in environment)
  - SQLite local fallback (dataset/evalai.db) for instant local execution
"""

import os
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 1. Configurable Database URL
# Example MySQL format: mysql+pymysql://username:password@localhost:3306/evalai_db
DEFAULT_SQLITE_PATH = PROJECT_ROOT / "dataset" / "evalai.db"
DEFAULT_SQLITE_URL = f"sqlite:///{DEFAULT_SQLITE_PATH}"

DATABASE_URL = os.environ.get("MYSQL_URL") or os.environ.get("DATABASE_URL") or DEFAULT_SQLITE_URL

# 2. Engine Creation
if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
else:
    # MySQL / PostgreSQL connection pool
    engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_recycle=3600)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """FastAPI dependency for yielding database sessions."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Initializes tables on startup."""
    from src import models_db  # Ensure models are loaded
    Base.metadata.create_all(bind=engine)
    db_type = "MySQL" if "mysql" in DATABASE_URL.lower() else "SQLite (Local Parity)"
    print(f"Database initialized successfully using [{db_type}]: {DATABASE_URL.split('@')[-1]}")
