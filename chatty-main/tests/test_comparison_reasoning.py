"""Unit tests for multi-document field extraction and comparison."""
from app.reasoning.comparison import (
    extract_field_observations,
    compare_fields,
    extract_observations_from_sources,
    comparison_instructions,
)


def test_comparison_instructions_backward_compatibility():
    instructions = comparison_instructions()
    assert "Compare requested items" in instructions
    assert "Cite evidence" in instructions


def test_extract_field_observations_numeric_and_currency():
    text = (
        "In FY2023, the Total Revenue was $5.2M.\n"
        "Net Profit is $850,000.\n"
        "Operating Margin was 18.5%.\n"
    )
    obs = extract_field_observations(text, document_id="doc1", document_name="Report_2023.pdf", source_location="Page 1")

    assert len(obs) >= 3
    fields = {o["field_name"]: o for o in obs}
    
    assert "total revenue" in fields
    assert fields["total revenue"]["numeric_value"] == 5_200_000.0
    assert fields["total revenue"]["currency"] == "$"
    assert fields["total revenue"]["period"] == "FY2023"
    assert fields["total revenue"]["source_location"] == "Page 1"

    assert "net profit" in fields
    assert fields["net profit"]["numeric_value"] == 850_000.0
    assert fields["net profit"]["currency"] == "$"

    assert "operating margin" in fields
    assert fields["operating margin"]["numeric_value"] == 18.5
    assert fields["operating margin"]["unit"] == "%"


def test_compare_fields_across_periods_increase_and_decrease():
    obs = [
        {
            "observation_id": "1",
            "field_name": "revenue",
            "numeric_value": 100.0,
            "currency": "$",
            "unit": None,
            "period": "FY2022",
            "document_id": "doc1",
            "document_name": "DocA.pdf",
            "source_location": "Page 1",
        },
        {
            "observation_id": "2",
            "field_name": "revenue",
            "numeric_value": 150.0,
            "currency": "$",
            "unit": None,
            "period": "FY2023",
            "document_id": "doc1",
            "document_name": "DocA.pdf",
            "source_location": "Page 2",
        },
    ]
    comps = compare_fields(obs)
    assert len(comps) == 1
    c = comps[0]
    assert c["field"] == "revenue"
    assert c["comparable"] is True
    assert c["delta"] == 50.0
    assert c["pct_change"] == 50.0
    assert c["trend"] == "increase"
    assert c["conflict"] is False


def test_compare_fields_rejects_currency_and_unit_mismatch():
    obs = [
        {
            "observation_id": "1",
            "field_name": "revenue",
            "numeric_value": 100.0,
            "currency": "$",
            "unit": None,
            "period": "2023",
            "document_id": "doc1",
            "document_name": "US_Filing.pdf",
        },
        {
            "observation_id": "2",
            "field_name": "revenue",
            "numeric_value": 90.0,
            "currency": "EUR",
            "unit": None,
            "period": "2023",
            "document_id": "doc2",
            "document_name": "EU_Filing.pdf",
        },
    ]
    comps = compare_fields(obs)
    assert len(comps) == 1
    assert comps[0]["comparable"] is False
    assert comps[0]["incomparability_reason"] == "currency_mismatch"
    assert comps[0]["delta"] is None


def test_compare_fields_detects_conflict_same_doc_and_period():
    obs = [
        {
            "observation_id": "1",
            "field_name": "cash balance",
            "numeric_value": 5000.0,
            "currency": "$",
            "unit": None,
            "period": "2023",
            "document_id": "doc1",
            "document_name": "Audit.pdf",
            "source_location": "Page 3",
        },
        {
            "observation_id": "2",
            "field_name": "cash balance",
            "numeric_value": 7500.0,
            "currency": "$",
            "unit": None,
            "period": "2023",
            "document_id": "doc1",
            "document_name": "Audit.pdf",
            "source_location": "Page 15",
        },
    ]
    comps = compare_fields(obs)
    assert len(comps) == 1
    assert comps[0]["conflict"] is True


def test_extract_observations_from_sources():
    sources = [
        {
            "document_id": "d1",
            "filename": "Q1_report.pdf",
            "source_location": "Page 4",
            "supporting_text": "In Q1 2024, headcount was 120 employees.",
        },
        {
            "document_id": "d2",
            "filename": "Q2_report.pdf",
            "source_location": "Page 2",
            "supporting_text": "In Q2 2024, headcount was 135 employees.",
        },
    ]
    obs, comps = extract_observations_from_sources(sources)
    assert len(obs) >= 2
    assert len(comps) >= 1
    assert comps[0]["field"] == "headcount"
    assert comps[0]["trend"] == "increase"
    assert comps[0]["delta"] == 15.0
