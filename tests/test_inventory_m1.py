"""M1 schema, SQLite WAL/FK pragmas, and deterministic ledger replay tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session
from src.inventory.db import build_engine, build_session_factory, init_db
from src.inventory.models import (
    InventoryLedger,
    Product,
    ReplenishmentTask,
    Shelf,
    StockLevel,
)
from src.inventory.reconciliation import (
    DetectedSkuInput,
    InventoryInvariantError,
    SaleLineInput,
    compute_transfer_quantity,
    execute_approved_transfer,
    ingest_observation,
    reconcile_observation_for_sku,
    record_confirmed_sale,
)


def _seed_store(session: Session) -> tuple[Product, Shelf, StockLevel]:
    product = Product(
        sku_code="IN-PARLE-G-80G",
        name="Parle-G Gold Biscuits 80g",
        brand="Parle",
        category="Biscuits",
        unit_price=10.0,
    )
    shelf = Shelf(shelf_code="AISLE-02-BAY-A", aisle="Aisle 2")
    session.add_all([product, shelf])
    session.flush()

    stock = StockLevel(
        product_id=product.id,
        shelf_id=shelf.id,
        target_qty=8,
        shelf_qty=10,
        backroom_qty=12,
    )
    session.add(stock)
    session.commit()
    return product, shelf, stock


def test_sqlite_wal_pragmas_and_inventory_health_view(tmp_path: Path) -> None:
    db_file = tmp_path / "m1_test.db"
    engine = build_engine(f"sqlite:///{db_file}")
    init_db(engine)

    with engine.connect() as conn:
        journal_mode = conn.execute(text("PRAGMA journal_mode")).scalar_one()
        foreign_keys = conn.execute(text("PRAGMA foreign_keys")).scalar_one()
        assert str(journal_mode).lower() == "wal"
        assert foreign_keys == 1

    SessionLocal = build_session_factory(engine)
    with SessionLocal() as session:
        _seed_store(session)
        row = session.execute(
            text(
                "SELECT sku_code, target_qty, shelf_qty, backroom_qty, "
                "total_ledger_qty FROM vw_sku_inventory_health"
            )
        ).one()
        assert row == ("IN-PARLE-G-80G", 8, 10, 12, 22)


def test_transfer_formula_bounds() -> None:
    # Target 8, visible 3, backroom 12 -> move 5
    assert compute_transfer_quantity(8, 3, 12) == 5
    # Backroom capped at 2 -> move 2
    assert compute_transfer_quantity(8, 3, 2) == 2
    # Zero backroom -> move 0
    assert compute_transfer_quantity(8, 3, 0) == 0
    # Shelf already full -> move 0
    assert compute_transfer_quantity(8, 9, 12) == 0


def test_unapproved_and_expired_transfers_blocked(tmp_path: Path) -> None:
    engine = build_engine(f"sqlite:///{tmp_path / 'auth.db'}")
    init_db(engine)
    SessionLocal = build_session_factory(engine)

    with SessionLocal() as session:
        product, shelf, _ = _seed_store(session)

        unapproved = ReplenishmentTask(
            idempotency_key="task-unapproved-1",
            product_id=product.id,
            shelf_id=shelf.id,
            proposed_qty=5,
            status="pending_approval",
        )
        expired = ReplenishmentTask(
            idempotency_key="task-expired-1",
            product_id=product.id,
            shelf_id=shelf.id,
            proposed_qty=5,
            status="approved",
            approved_by="mgr_ananya",
            expires_at=datetime.now(UTC) - timedelta(minutes=5),
        )
        session.add_all([unapproved, expired])
        session.commit()

        with pytest.raises(InventoryInvariantError, match="manager approval"):
            execute_approved_transfer(session, task_id=unapproved.id, actor="agent_b")

        with pytest.raises(InventoryInvariantError, match="expired"):
            execute_approved_transfer(session, task_id=expired.id, actor="agent_b")


def test_deterministic_ledger_fixture_replay(tmp_path: Path) -> None:
    """Replay fresh/stale scans, sales, duplicates, transfers, and shortage rollback."""
    engine = build_engine(f"sqlite:///{tmp_path / 'replay.db'}")
    init_db(engine)
    SessionLocal = build_session_factory(engine)
    t0 = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)

    with SessionLocal() as session:
        product, shelf, stock = _seed_store(session)

        # 1. Fresh scan (V=3 vs T=8, B=12): recommends 5, ZERO ledger writes
        obs_fresh, created = ingest_observation(
            session,
            idempotency_key="obs-fresh-001",
            shelf_id=shelf.id,
            camera_id="cam-aisle-2",
            frame_id="frame-001",
            model_release_version="yolo11n-cp1-subset",
            catalog_version="rpc-v0+store-v0",
            items=[DetectedSkuInput(product_id=product.id, visible_count=3, confidence=0.92)],
            observed_at=t0,
        )
        assert created is True
        # Duplicate scan replay must be idempotent
        obs_dup, created_dup = ingest_observation(
            session,
            idempotency_key="obs-fresh-001",
            shelf_id=shelf.id,
            camera_id="cam-aisle-2",
            frame_id="frame-001",
            model_release_version="yolo11n-cp1-subset",
            catalog_version="rpc-v0+store-v0",
            items=[],
            observed_at=t0,
        )
        assert created_dup is False
        assert obs_dup.id == obs_fresh.id

        rec_fresh = reconcile_observation_for_sku(
            session,
            observation_id=obs_fresh.id,
            product_id=product.id,
            now=t0 + timedelta(minutes=2),
        )
        assert rec_fresh.disposition == "propose_transfer"
        assert rec_fresh.recommended_transfer_qty == 5
        ledger_rows = session.scalar(select(func.count(InventoryLedger.id)))
        assert ledger_rows == 0

        # 2. Stale scan (>30 min old): requests recount, ZERO ledger writes
        obs_stale, _ = ingest_observation(
            session,
            idempotency_key="obs-stale-002",
            shelf_id=shelf.id,
            camera_id="cam-aisle-2",
            frame_id="frame-002",
            model_release_version="yolo11n-cp1-subset",
            catalog_version="rpc-v0+store-v0",
            items=[DetectedSkuInput(product_id=product.id, visible_count=1, confidence=0.95)],
            observed_at=t0 - timedelta(hours=2),
        )
        rec_stale = reconcile_observation_for_sku(
            session,
            observation_id=obs_stale.id,
            product_id=product.id,
            now=t0,
        )
        assert rec_stale.disposition == "recount_requested"
        assert rec_stale.recommended_transfer_qty == 0

        # 3. Confirmed checkout sale of 4 units: shelf 10 -> 6, backroom stays 12
        _, sale_created = record_confirmed_sale(
            session,
            idempotency_key="bill-2026-1001",
            lines=[
                SaleLineInput(
                    product_id=product.id,
                    shelf_id=shelf.id,
                    quantity=4,
                    unit_price=10.0,
                )
            ],
            confirmed_by="cashier_ravi",
        )
        assert sale_created is True

        # 4. Duplicate bill replay: must NOT deduct again
        _, sale_replay = record_confirmed_sale(
            session,
            idempotency_key="bill-2026-1001",
            lines=[
                SaleLineInput(
                    product_id=product.id,
                    shelf_id=shelf.id,
                    quantity=4,
                    unit_price=10.0,
                )
            ],
            confirmed_by="cashier_ravi",
        )
        assert sale_replay is False

        # 5. Approved replenishment transfer of 5 units: backroom 12 -> 7, shelf 6 -> 11
        task = ReplenishmentTask(
            idempotency_key="transfer-2026-001",
            alert_id=rec_fresh.alert.id if rec_fresh.alert else None,
            product_id=product.id,
            shelf_id=shelf.id,
            proposed_qty=5,
            status="approved",
            approved_by="mgr_ananya",
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
        session.add(task)
        session.commit()

        _, executed = execute_approved_transfer(session, task_id=task.id, actor="staff_kiran")
        assert executed is True

        # 6. Concurrent / duplicate retry of same transfer: safe no-op
        _, executed_retry = execute_approved_transfer(session, task_id=task.id, actor="staff_kiran")
        assert executed_retry is False

        # 7. Over-allocation transfer (requests 10 when backroom=7): fails & rolls back
        oversized = ReplenishmentTask(
            idempotency_key="transfer-2026-002",
            product_id=product.id,
            shelf_id=shelf.id,
            proposed_qty=10,
            status="approved",
            approved_by="mgr_ananya",
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
        session.add(oversized)
        session.commit()

        with pytest.raises(InventoryInvariantError, match="Insufficient backroom"):
            execute_approved_transfer(session, task_id=oversized.id, actor="staff_kiran")

        # Final hand-calculated balance assertions: shelf=11, backroom=7
        session.refresh(stock)
        assert stock.shelf_qty == 11
        assert stock.backroom_qty == 7

        # Exactly 3 ledger rows: 1 sale (-4) + 1 transfer_out (-5) + 1 transfer_in (+5)
        ledger_entries = session.scalars(select(InventoryLedger).order_by(InventoryLedger.id)).all()
        assert [(e.event_type, e.location, e.delta_qty) for e in ledger_entries] == [
            ("confirmed_sale", "shelf", -4),
            ("transfer_out", "backroom", -5),
            ("transfer_in", "shelf", 5),
        ]
