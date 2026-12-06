"""Foundational domain schemas, provenance tags, and validation contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ProvenanceTag(str, Enum):
    """Explicit epistemic source label for every claim, metric, and plot."""

    EXPERIMENTAL_DATA = "Experimental Data"
    PUBLISHED_RESEARCH = "Published Research"
    ML_PREDICTION = "ML Prediction"
    AI_INTERPRETATION = "AI Interpretation"


class VerificationStatus(str, Enum):
    """Verification state of an experimental dataset."""

    VERIFIED = "verified"
    PARTIALLY_VERIFIED = "partially_verified"
    UNVERIFIED = "unverified"


@dataclass(frozen=True)
class DatasetMetadata:
    """Metadata governing dataset compatibility, verification, and ML eligibility."""

    dataset_id: str
    name: str
    process_family: str
    target_column: str
    target_unit: str
    source_reference: str
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    ml_ready: bool = False
    unresolved_limitations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ValidationAudit:
    """Audit outcome produced before any statistical analysis or ML training."""

    dataset_id: str
    row_count: int
    column_count: int
    valid_target_count: int
    missing_target_count: int
    missing_counts_by_column: dict[str, int]
    is_compatible: bool
    compatibility_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class MLSuitabilityReport:
    """Multi-criteria gate determining whether an ML model may be trained/used."""

    is_suitable: bool
    sample_size: int
    feature_count: int
    samples_per_feature: float
    target_std: float
    max_feature_missing_fraction: float
    cv_feasible: bool
    cv_folds: int
    cv_r2: float | None
    cv_rmse: float | None
    baseline_rmse: float | None
    rejection_reasons: list[str] = field(default_factory=list)
