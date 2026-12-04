"""Deterministic inventory reconciliation and atomic ledger operations (M1)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.inventory.models import (
    Alert,
    AuditEvent,
    DetectedItem,
    InventoryLedger,
    Observation,
    ReplenishmentTask,
    StockLevel,
    Transaction,
    TransactionItem,
    utc_now,
)


class InventoryInvariantError(ValueError):
    """Raised when an operation violates a stock or approval invariant."""


@dataclass(frozen=True)
class DetectedSkuInput:
    """Input record for one detected product group in a shelf observation."""

    product_id: int | None
    visible_count: int
    confidence: float
    is_unknown: bool = False


@dataclass(frozen=True)
class SaleLineInput:
    """Input line item for a confirmed POS or staff-confirmed checkout bill."""

    product_id: int
    shelf_id: int
    quantity: int
    unit_price: float


@dataclass(frozen=True)
class ReconciliationResult:
    """Deterministic outcome of comparing an observation against stock_levels."""

    disposition: str
    recommended_transfer_qty: int
    alert: Alert | None


def _ensure_utc(ts: datetime) -> datetime:
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)


def compute_transfer_quantity(target_qty: int, visible_qty: int, backroom_qty: int) -> int:
    """Compute Q_transfer = min(max(0, T - V), max(0, B))."""
    shortfall = max(0, target_qty - visible_qty)
    available = max(0, backroom_qty)
    return min(shortfall, available)


def ingest_observation(
    session: Session,
    *,
    idempotency_key: str,
    shelf_id: int,
    camera_id: str,
    frame_id: str,
    model_release_version: str,
    catalog_version: str,
    items: list[DetectedSkuInput],
    observed_at: datetime | None = None,
) -> tuple[Observation, bool]:
    """Persist an append-only observation without touching inventory_ledger.

    Returns (observation, created). Replaying idempotency_key is a safe no-op.
    """
    existing = session.scalar(
        select(Observation).where(Observation.idempotency_key == idempotency_key)
    )
    if existing is not None:
        return existing, False

    unknown_count = sum(i.visible_count for i in items if i.is_unknown)
    mean_conf = sum(i.confidence for i in items) / len(items) if items else 1.0

    obs = Observation(
        idempotency_key=idempotency_key,
        shelf_id=shelf_id,
        camera_id=camera_id,
        frame_id=frame_id,
        model_release_version=model_release_version,
        catalog_version=catalog_version,
        observed_at=_ensure_utc(observed_at) if observed_at else utc_now(),
        unknown_count=unknown_count,
        mean_confidence=mean_conf,
    )
    session.add(obs)
    session.flush()

    for item in items:
        session.add(
            DetectedItem(
                observation_id=obs.id,
                product_id=item.product_id,
                visible_count=item.visible_count,
                confidence=item.confidence,
                is_unknown=item.is_unknown,
            )
        )

    session.commit()
    return obs, True


def reconcile_observation_for_sku(
    session: Session,
    *,
    observation_id: int,
    product_id: int,
    now: datetime | None = None,
    max_age_minutes: int = 30,
    min_confidence: float = 0.65,
) -> ReconciliationResult:
    """Compare one observation against target/backroom stock without writing ledger."""
    obs = session.get(Observation, observation_id)
    if obs is None:
        msg = f"Observation {observation_id} not found."
        raise InventoryInvariantError(msg)

    stock = session.scalar(
        select(StockLevel).where(
            StockLevel.product_id == product_id,
            StockLevel.shelf_id == obs.shelf_id,
        )
    )
    if stock is None:
        msg = f"StockLevel not configured for product={product_id}, shelf={obs.shelf_id}."
        raise InventoryInvariantError(msg)

    ref_now = _ensure_utc(now) if now else utc_now()
    obs_ts = _ensure_utc(obs.observed_at)
    if ref_now - obs_ts > timedelta(minutes=max_age_minutes):
        alert = Alert(
            product_id=product_id,
            shelf_id=obs.shelf_id,
            observation_id=obs.id,
            alert_type="recount_requested",
            severity="low",
            message=(
                f"Stale observation ({obs_ts.isoformat()}); "
                "fresh shelf scan required before replenishment."
            ),
        )
        session.add(alert)
        session.commit()
        return ReconciliationResult("recount_requested", 0, alert)

    detected = session.scalar(
        select(DetectedItem).where(
            DetectedItem.observation_id == obs.id,
            DetectedItem.product_id == product_id,
            DetectedItem.is_unknown.is_(False),
        )
    )
    visible_qty = detected.visible_count if detected is not None else 0
    item_conf = detected.confidence if detected is not None else obs.mean_confidence

    if item_conf < min_confidence or obs.unknown_count > 0:
        alert = Alert(
            product_id=product_id,
            shelf_id=obs.shelf_id,
            observation_id=obs.id,
            alert_type="recount_requested",
            severity="medium",
            message=(
                f"Visual uncertainty high (confidence={item_conf:.2f}, "
                f"unknowns={obs.unknown_count}); recount requested."
            ),
        )
        session.add(alert)
        session.commit()
        return ReconciliationResult("recount_requested", 0, alert)

    if visible_qty >= stock.target_qty:
        return ReconciliationResult("healthy", 0, None)

    q_transfer = compute_transfer_quantity(stock.target_qty, visible_qty, stock.backroom_qty)
    if q_transfer == 0:
        alert = Alert(
            product_id=product_id,
            shelf_id=obs.shelf_id,
            observation_id=obs.id,
            alert_type="purchase_review_needed",
            severity="high",
            message=(
                f"Visible={visible_qty} below target={stock.target_qty}, and backroom stock is 0."
            ),
        )
        session.add(alert)
        session.commit()
        return ReconciliationResult("purchase_review_needed", 0, alert)

    alert = Alert(
        product_id=product_id,
        shelf_id=obs.shelf_id,
        observation_id=obs.id,
        alert_type="low_shelf_stock",
        severity="high",
        message=(
            f"Visible={visible_qty} vs target={stock.target_qty} "
            f"(backroom={stock.backroom_qty}); recommend transfer of {q_transfer}."
        ),
    )
    session.add(alert)
    session.commit()
    return ReconciliationResult("propose_transfer", q_transfer, alert)


def record_confirmed_sale(
    session: Session,
    *,
    idempotency_key: str,
    lines: list[SaleLineInput],
    confirmed_by: str,
    source: str = "pos_confirmed",
) -> tuple[Transaction, bool]:
    """Post a confirmed checkout bill and deduct shelf stock atomically."""
    existing = session.scalar(
        select(Transaction).where(Transaction.idempotency_key == idempotency_key)
    )
    if existing is not None:
        return existing, False

    if not lines:
        msg = "Confirmed sale must contain at least one line item."
        raise InventoryInvariantError(msg)

    total = sum(line.quantity * line.unit_price for line in lines)
    tx = Transaction(
        idempotency_key=idempotency_key,
        status="confirmed",
        source=source,
        total_amount=total,
        confirmed_by=confirmed_by,
    )
    try:
        session.add(tx)
        session.flush()

        for idx, line in enumerate(lines):
            if line.quantity <= 0:
                msg = f"Sale quantity must be positive, got {line.quantity}."
                raise InventoryInvariantError(msg)

            stock = session.scalar(
                select(StockLevel).where(
                    StockLevel.product_id == line.product_id,
                    StockLevel.shelf_id == line.shelf_id,
                )
            )
            if stock is None or stock.shelf_qty < line.quantity:
                msg = (
                    f"Insufficient shelf stock for product={line.product_id} "
                    f"on shelf={line.shelf_id}."
                )
                raise InventoryInvariantError(msg)

            session.add(
                TransactionItem(
                    transaction_id=tx.id,
                    product_id=line.product_id,
                    shelf_id=line.shelf_id,
                    quantity=line.quantity,
                    unit_price=line.unit_price,
                )
            )
            stock.shelf_qty -= line.quantity
            stock.updated_at = utc_now()
            session.add(
                InventoryLedger(
                    idempotency_key=f"sale:{idempotency_key}:{idx}",
                    product_id=line.product_id,
                    shelf_id=line.shelf_id,
                    location="shelf",
                    event_type="confirmed_sale",
                    delta_qty=-line.quantity,
                    reference_id=f"transaction:{tx.id}",
                )
            )

        session.add(
            AuditEvent(
                actor=confirmed_by,
                action="confirmed_sale_posted",
                entity_type="transaction",
                entity_id=str(tx.id),
                payload_json={"idempotency_key": idempotency_key, "total": total},
            )
        )
        session.commit()
    except Exception:
        session.rollback()
        raise

    return tx, True


def execute_approved_transfer(
    session: Session,
    *,
    task_id: int,
    actor: str,
) -> tuple[ReplenishmentTask, bool]:
    """Execute an approved transfer as an atomic paired backroom-debit + shelf-credit."""
    task = session.get(ReplenishmentTask, task_id)
    if task is None:
        msg = f"ReplenishmentTask {task_id} not found."
        raise InventoryInvariantError(msg)

    if task.status == "executed":
        return task, False

    if task.status != "approved" or not task.approved_by:
        msg = f"Task {task_id} requires server-side manager approval before execution."
        raise InventoryInvariantError(msg)

    if task.expires_at is not None and utc_now() > _ensure_utc(task.expires_at):
        msg = f"Task {task_id} approval has expired."
        raise InventoryInvariantError(msg)

    if task.proposed_qty <= 0:
        msg = f"Task {task_id} proposed_qty must be positive."
        raise InventoryInvariantError(msg)

    try:
        stock = session.scalar(
            select(StockLevel).where(
                StockLevel.product_id == task.product_id,
                StockLevel.shelf_id == task.shelf_id,
            )
        )
        if stock is None or stock.backroom_qty < task.proposed_qty:
            avail = stock.backroom_qty if stock is not None else 0
            msg = (
                f"Insufficient backroom stock for task {task_id}: "
                f"requested={task.proposed_qty}, available={avail}."
            )
            raise InventoryInvariantError(msg)

        # Atomic paired backroom-debit + shelf-credit
        stock.backroom_qty -= task.proposed_qty
        stock.shelf_qty += task.proposed_qty
        stock.updated_at = utc_now()

        session.add(
            InventoryLedger(
                idempotency_key=f"transfer:{task.idempotency_key}:debit",
                product_id=task.product_id,
                shelf_id=task.shelf_id,
                location="backroom",
                event_type="transfer_out",
                delta_qty=-task.proposed_qty,
                reference_id=f"replenishment_task:{task.id}",
            )
        )
        session.add(
            InventoryLedger(
                idempotency_key=f"transfer:{task.idempotency_key}:credit",
                product_id=task.product_id,
                shelf_id=task.shelf_id,
                location="shelf",
                event_type="transfer_in",
                delta_qty=task.proposed_qty,
                reference_id=f"replenishment_task:{task.id}",
            )
        )

        task.status = "executed"
        task.executed_at = utc_now()

        session.add(
            AuditEvent(
                actor=actor,
                action="replenishment_transfer_executed",
                entity_type="replenishment_task",
                entity_id=str(task.id),
                payload_json={
                    "qty": task.proposed_qty,
                    "approved_by": task.approved_by,
                },
            )
        )
        session.commit()
    except Exception:
        session.rollback()
        raise

    return task, True
