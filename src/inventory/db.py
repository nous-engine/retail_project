"""Dual-dialect SQLAlchemy 2.0 engine setup (SQLite WAL + PostgreSQL ready)."""

from __future__ import annotations

from typing import Any

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from src.inventory.models import Base

VW_SKU_INVENTORY_HEALTH_SELECT = """
SELECT
    p.id AS product_id,
    p.sku_code,
    p.name AS product_name,
    p.category,
    s.id AS shelf_id,
    s.shelf_code,
    sl.target_qty,
    sl.shelf_qty,
    sl.backroom_qty,
    (sl.shelf_qty + sl.backroom_qty) AS total_ledger_qty,
    (sl.target_qty - sl.shelf_qty) AS ledger_gap_to_target,
    sl.updated_at AS stock_updated_at
FROM stock_levels sl
JOIN products p ON p.id = sl.product_id
JOIN shelves s ON s.id = sl.shelf_id
"""


def build_engine(database_url: str, *, echo: bool = False) -> Engine:
    """Create a SQLAlchemy engine with SQLite WAL/FK pragmas when applicable."""
    engine = create_engine(database_url, echo=echo, future=True)

    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def build_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a configured SQLAlchemy 2.0 sessionmaker."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create all M1 tables and the read-only vw_sku_inventory_health view."""
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        if engine.dialect.name == "sqlite":
            conn.execute(text("DROP VIEW IF EXISTS vw_sku_inventory_health"))
            conn.execute(
                text(f"CREATE VIEW vw_sku_inventory_health AS {VW_SKU_INVENTORY_HEALTH_SELECT}")
            )
        else:
            conn.execute(
                text(
                    "CREATE OR REPLACE VIEW vw_sku_inventory_health AS "
                    f"{VW_SKU_INVENTORY_HEALTH_SELECT}"
                )
            )
