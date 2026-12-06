"""Synthetic unit tests for waste_val.data_validator."""

from __future__ import annotations

import hashlib
from pathlib import Path

import openpyxl
import pandas as pd

from waste_val.data_validator import (
    DatasetValidationReport,
    check_dataset_compatibility,
    validate_csv_file,
    validate_excel_file,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_csv_missing_values_not_zero_and_duplicates(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "Feedstock,Yield_pct,Constant_col,Empty_col,Yield_pct\n"
        "Rice husk,42.5,HTL,,42.5\n"
        "Rice husk,,HTL,,\n"
        "Rice husk,42.5,HTL,,42.5\n",
        encoding="utf-8",
    )
    before_hash = _sha256(csv_path)

    report = validate_csv_file(csv_path, base_dir=tmp_path)

    assert report.row_count == 3
    assert report.column_count == 5
    assert report.exact_duplicate_row_count == 1
    assert report.duplicate_column_names == ["Yield_pct"]
    assert "Constant_col" in report.constant_columns
    assert "Empty_col" in report.empty_columns

    yield_col = next(c for c in report.column_reports if c.column_name == "Yield_pct")
    assert yield_col.missing_count == 1
    assert yield_col.missing_pct == 33.33
    assert yield_col.non_null_count == 2
    assert yield_col.suspicious_numeric_values == []
    # File must remain completely untouched
    assert _sha256(csv_path) == before_hash


def test_csv_whitespace_mixed_types_and_inconsistent_labels(tmp_path: Path) -> None:
    csv_path = tmp_path / "anomalies.csv"
    csv_path.write_text(
        "Feedstock type,Yield_h,Biooil_wt_pct,Mass_loss_g\n"
        "Food waste ,45.2,115.4,10.0\n"
        "Food waste,  ,22.1,-12.5\n"
        "food waste,38.0,n.d.,5.0\n"
        "Wood,41.0,19.8,7.2\n",
        encoding="utf-8",
    )
    before_hash = _sha256(csv_path)

    report = validate_csv_file(csv_path, base_dir=tmp_path)

    assert report.whitespace_only_cell_count == 1
    assert "Biooil_wt_pct" in report.mixed_type_columns
    assert any("Biooil_wt_pct" in flag and "> 100" in flag for flag in report.suspicious_numeric_flags)
    assert any("Mass_loss_g" in flag and "negative" in flag for flag in report.suspicious_numeric_flags)
    assert any("Feedstock type" in flag for flag in report.inconsistent_text_flags)

    yield_col = next(c for c in report.column_reports if c.column_name == "Yield_h")
    assert yield_col.whitespace_only_count == 1

    # Original whitespace and negative values must NOT be altered on disk
    assert _sha256(csv_path) == before_hash
    raw_df = pd.read_csv(csv_path)
    assert raw_df.loc[1, "Yield_h"] == "  "
    assert raw_df.loc[1, "Mass_loss_g"] == -12.5


def test_excel_multisheet_validation_preserves_original(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "multisheet.xlsx"
    wb = openpyxl.Workbook()

    ws1 = wb.active
    ws1.title = "Experiments"
    ws1.append(["Notes: Experimental HTC run log"])
    ws1.append(["Sample ID", "Yield_wt_pct", "Char_mass_g", "Empty_note", "Yield_wt_pct"])
    ws1.append(["S1", 52.3, 4.1, None, 52.3])
    ws1.append(["S2", "  ", -3.4, None, None])
    ws1.append(["S3", "-", 2.8, None, 48.0])

    ws2 = wb.create_sheet("EmptySheet")
    assert ws2.title == "EmptySheet"
    wb.save(xlsx_path)
    wb.close()

    before_hash = _sha256(xlsx_path)
    reports = validate_excel_file(xlsx_path, base_dir=tmp_path)

    assert len(reports) == 2
    exp_rep, empty_rep = reports

    assert exp_rep.sheet_name == "Experiments"
    assert exp_rep.header_row_index == 1
    assert exp_rep.row_count == 3
    assert exp_rep.duplicate_column_names == ["Yield_wt_pct"]
    assert exp_rep.whitespace_only_cell_count >= 1
    assert "Empty_note" in exp_rep.empty_columns
    assert "Yield_wt_pct" in exp_rep.mixed_type_columns
    assert any("Char_mass_g" in f and "negative" in f for f in exp_rep.suspicious_numeric_flags)

    assert empty_rep.sheet_name == "EmptySheet"
    assert empty_rep.row_count == 0
    assert _sha256(xlsx_path) == before_hash


def test_incompatible_datasets_rejected() -> None:
    rep_a = DatasetValidationReport(
        dataset_id="ds_a",
        dataset_name="HTL",
        source_repository_url="https://example.org/a",
        license="CC-BY-4.0",
        verification_status="verified",
        ml_ready=False,
        ml_readiness_reasons=[],
        checksum_summary={},
        manifest_file_count=1,
        discovered_tabular_files=[],
        non_tabular_files=[],
        process_types=["Hydrothermal"],
        yield_bases_observed=["wt% of dry feedstock"],
        provenance_summary="test",
        dataset_specific_flags=[],
        unresolved_limitations=[],
    )
    rep_b = DatasetValidationReport(
        dataset_id="ds_b",
        dataset_name="Gasification",
        source_repository_url="https://example.org/b",
        license="CC BY NC 3.0",
        verification_status="verified",
        ml_ready=False,
        ml_readiness_reasons=[],
        checksum_summary={},
        manifest_file_count=1,
        discovered_tabular_files=[],
        non_tabular_files=[],
        process_types=["Steam Gasification"],
        yield_bases_observed=["m3/kg biomass"],
        provenance_summary="test",
        dataset_specific_flags=[],
        unresolved_limitations=[],
    )

    compatible, reasons = check_dataset_compatibility(rep_a, rep_b)
    assert compatible is False
    assert len(reasons) == 2
