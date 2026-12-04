"""SQLAlchemy 2.0 ORM models for observation telemetry and inventory ledger."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Shared declarative base for all dual-dialect inventory tables."""


class Product(Base):
    """Canonical catalog SKU metadata."""

    __tablename__ = "products"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sku_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    brand: Mapped[str | None] = mapped_column(String(120), nullable=True)
    category: Mapped[str] = mapped_column(String(120), nullable=False)
    unit_price: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    catalog_source: Mapped[str] = mapped_column(String(32), nullable=False, default="store_custom")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )


class Shelf(Base):
    """Physical store shelf / bay metadata."""

    __tablename__ = "shelves"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    shelf_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    aisle: Mapped[str] = mapped_column(String(64), nullable=False)
    description: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )


class Observation(Base):
    """Append-only camera shelf scan telemetry (never mutates inventory_ledger)."""

    __tablename__ = "observations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    shelf_id: Mapped[int] = mapped_column(
        ForeignKey("shelves.id", ondelete="RESTRICT"), nullable=False
    )
    camera_id: Mapped[str] = mapped_column(String(64), nullable=False)
    frame_id: Mapped[str] = mapped_column(String(128), nullable=False)
    model_release_version: Mapped[str] = mapped_column(String(64), nullable=False)
    catalog_version: Mapped[str] = mapped_column(String(64), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    unknown_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    mean_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class DetectedItem(Base):
    """Per-SKU visible facing counts linked to an immutable Observation."""

    __tablename__ = "detected_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    observation_id: Mapped[int] = mapped_column(
        ForeignKey("observations.id", ondelete="CASCADE"), nullable=False
    )
    product_id: Mapped[int | None] = mapped_column(
        ForeignKey("products.id", ondelete="RESTRICT"), nullable=True
    )
    visible_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    is_unknown: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    bbox_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)


class StockLevel(Base):
    """Authoritative per-product/shelf accounting balances and shelf targets."""

    __tablename__ = "stock_levels"
    __table_args__ = (
        UniqueConstraint("product_id", "shelf_id", name="uq_stock_product_shelf"),
        CheckConstraint("shelf_qty >= 0", name="ck_stock_shelf_nonneg"),
        CheckConstraint("backroom_qty >= 0", name="ck_stock_backroom_nonneg"),
        CheckConstraint("target_qty >= 0", name="ck_stock_target_nonneg"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.id", ondelete="RESTRICT"), nullable=False
    )
    shelf_id: Mapped[int] = mapped_column(
        ForeignKey("shelves.id", ondelete="RESTRICT"), nullable=False
    )
    target_qty: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    shelf_qty: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    backroom_qty: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )


class InventoryLedger(Base):
    """Immutable accounting journal for verified sales, receipts, and transfers."""

    __tablename__ = "inventory_ledger"
    __table_args__ = (
        CheckConstraint("location IN ('shelf', 'backroom')", name="ck_ledger_location"),
        CheckConstraint(
            "event_type IN ("
            "'initial_seed', 'confirmed_sale', 'receipt', "
            "'transfer_out', 'transfer_in', 'manual_adjustment'"
            ")",
            name="ck_ledger_event_type",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.id", ondelete="RESTRICT"), nullable=False
    )
    shelf_id: Mapped[int] = mapped_column(
        ForeignKey("shelves.id", ondelete="RESTRICT"), nullable=False
    )
    location: Mapped[str] = mapped_column(String(16), nullable=False)
    event_type: Mapped[str] = mapped_column(String(32), nullable=False)
    delta_qty: Mapped[int] = mapped_column(Integer, nullable=False)
    reference_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )


class Transaction(Base):
    """Confirmed POS or staff-confirmed checkout bill header."""

    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="confirmed")
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="pos_confirmed")
    total_amount: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    confirmed_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )


class TransactionItem(Base):
    """Line items for a confirmed checkout Transaction."""

    __tablename__ = "transaction_items"
    __table_args__ = (CheckConstraint("quantity > 0", name="ck_tx_item_qty_pos"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[int] = mapped_column(
        ForeignKey("transactions.id", ondelete="CASCADE"), nullable=False
    )
    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.id", ondelete="RESTRICT"), nullable=False
    )
    shelf_id: Mapped[int] = mapped_column(
        ForeignKey("shelves.id", ondelete="RESTRICT"), nullable=False
    )
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_price: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)


class Alert(Base):
    """Reconciliation alerts (low shelf, recount requested, zero backroom)."""

    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.id", ondelete="RESTRICT"), nullable=False
    )
    shelf_id: Mapped[int] = mapped_column(
        ForeignKey("shelves.id", ondelete="RESTRICT"), nullable=False
    )
    observation_id: Mapped[int | None] = mapped_column(
        ForeignKey("observations.id", ondelete="SET NULL"), nullable=True
    )
    alert_type: Mapped[str] = mapped_column(String(48), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, default="medium")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="open")
    message: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )


class ReplenishmentTask(Base):
    """Approval-gated backroom-to-shelf replenishment proposal and task record."""

    __tablename__ = "replenishment_tasks"
    __table_args__ = (CheckConstraint("proposed_qty >= 0", name="ck_task_qty_nonneg"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    alert_id: Mapped[int | None] = mapped_column(
        ForeignKey("alerts.id", ondelete="SET NULL"), nullable=True
    )
    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.id", ondelete="RESTRICT"), nullable=False
    )
    shelf_id: Mapped[int] = mapped_column(
        ForeignKey("shelves.id", ondelete="RESTRICT"), nullable=False
    )
    proposed_qty: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending_approval")
    approved_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    executed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )


class PendingSkuApproval(Base):
    """HITL review queue for unseen SKUs drafted by local Ollama VLM."""

    __tablename__ = "pending_sku_approvals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    observation_id: Mapped[int | None] = mapped_column(
        ForeignKey("observations.id", ondelete="SET NULL"), nullable=True
    )
    crop_path: Mapped[str] = mapped_column(String(512), nullable=False)
    proposed_brand: Mapped[str | None] = mapped_column(String(120), nullable=True)
    proposed_category: Mapped[str | None] = mapped_column(String(120), nullable=True)
    extracted_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")
    reviewed_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )


class AuditEvent(Base):
    """Immutable audit trail for approvals, transfers, and security events."""

    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    actor: Mapped[str] = mapped_column(String(64), nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(64), nullable=False)
    entity_id: Mapped[str] = mapped_column(String(64), nullable=False)
    payload_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )


class LlmUsageLedger(Base):
    """Token, latency, and provider circuit-breaker usage log."""

    __tablename__ = "llm_usage_ledger"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    stage: Mapped[str] = mapped_column(String(32), nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    finish_reason: Mapped[str] = mapped_column(String(32), nullable=False, default="stop")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
