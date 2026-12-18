from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional
from pydantic import BaseModel, Field


class SweepMeta(BaseModel):
    id: str
    captured_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    device: str = "mobile_browser"
    duration_s: float = 0.0
    country: str = "IN"
    currency: str = "INR"


class RoomMeasurement(BaseModel):
    length_m: float = 0.0
    width_m: float = 0.0
    height_m: float = 0.0
    floor_area_m2: float = 0.0
    wall_area_m2: float = 0.0
    shelved_wall_area_m2: float = 0.0
    # Extra fields allowed by contract (sq ft + shape notes)
    floor_area_ft2: float = 0.0
    wall_area_ft2: float = 0.0
    shelved_wall_area_ft2: float = 0.0
    shape_notes: str = "rectangular_assumption"
    scale_method: str = ""
    confidence: float = 0.0


class BookReplacementCost(BaseModel):
    amount: Optional[float] = None
    source: str = ""
    url: str = ""
    retrieved_at: str = ""
    converted: bool = False


class BookUsedValue(BaseModel):
    amount: Optional[float] = None
    source: str = ""
    url: str = ""
    retrieved_at: str = ""
    condition_assumed: str = "Good"


class BookRecord(BaseModel):
    id: str
    shelf: str = ""
    position: int = 0
    frame_ref: str = ""
    status: Literal["identified", "unidentified", "needs_appraisal"] = "unidentified"
    title: str = ""
    author: str = ""
    edition: str = ""
    isbn: str = ""
    spine_height_cm: float = 0.0
    spine_thickness_cm: float = 0.0
    id_confidence: float = 0.0
    replacement_cost: BookReplacementCost = Field(default_factory=BookReplacementCost)
    used_value: BookUsedValue = Field(default_factory=BookUsedValue)
    notes: str = ""


class DimensionsCm(BaseModel):
    w: float = 0.0
    h: float = 0.0
    d: float = 0.0


class ItemReplacementCost(BaseModel):
    low: Optional[float] = None
    high: Optional[float] = None
    source: str = ""
    url: str = ""
    retrieved_at: str = ""


class NonBookItem(BaseModel):
    id: str
    category: str
    description: str = ""
    brand_model: str = ""
    material: str = ""
    frame_ref: str = ""
    dimensions_cm: DimensionsCm = Field(default_factory=DimensionsCm)
    status: Literal["priced", "range", "needs_appraisal"] = "needs_appraisal"
    replacement_cost: ItemReplacementCost = Field(default_factory=ItemReplacementCost)
    confidence: float = 0.0


class ClaimTotals(BaseModel):
    book_count: int = 0
    books_identified: int = 0
    books_unidentified: int = 0
    shelf_run_m: float = 0.0
    books_replacement_cost: float = 0.0
    books_used_value: float = 0.0
    items_replacement_cost_low: float = 0.0
    items_replacement_cost_high: float = 0.0
    excluded_from_totals: int = 0


class ReviewItem(BaseModel):
    ref_id: str
    reason: str


class ClaimPacket(BaseModel):
    sweep: SweepMeta
    room: RoomMeasurement = Field(default_factory=RoomMeasurement)
    books: list[BookRecord] = Field(default_factory=list)
    items: list[NonBookItem] = Field(default_factory=list)
    totals: ClaimTotals = Field(default_factory=ClaimTotals)
    review_queue: list[ReviewItem] = Field(default_factory=list)