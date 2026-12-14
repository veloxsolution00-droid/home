"""Centralized financial number, currency, scale, unit, and period normalization."""
from __future__ import annotations

import re
from typing import Any

CURRENCY_ALIASES: dict[str, str] = {
    "$": "USD",
    "usd": "USD",
    "us$": "USD",
    "u.s.$": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "€": "EUR",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "₹": "INR",
    "inr": "INR",
    "rs": "INR",
    "rs.": "INR",
    "Rs": "INR",
    "rupee": "INR",
    "rupees": "INR",
    "£": "GBP",
    "gbp": "GBP",
    "pound": "GBP",
    "pounds": "GBP",
    "¥": "JPY",
    "jpy": "JPY",
    "yen": "JPY",
}

SCALE_MULTIPLIERS: dict[str, float] = {
    "k": 1_000.0,
    "thousand": 1_000.0,
    "thousands": 1_000.0,
    "m": 1_000_000.0,
    "mn": 1_000_000.0,
    "million": 1_000_000.0,
    "millions": 1_000_000.0,
    "b": 1_000_000_000.0,
    "bn": 1_000_000_000.0,
    "billion": 1_000_000_000.0,
    "billions": 1_000_000_000.0,
    "t": 1_000_000_000_000.0,
    "tn": 1_000_000_000_000.0,
    "trillion": 1_000_000_000_000.0,
    "trillions": 1_000_000_000_000.0,
}

_UNIT_ALIASES: dict[str, str] = {
    "%": "%",
    "pct": "%",
    "percent": "%",
    "percentage": "%",
    "bps": "bps",
    "bp": "bps",
    "basis point": "bps",
    "basis points": "bps",
    "per share": "per_share",
    "per-share": "per_share",
    "/share": "per_share",
    "per diluted share": "per_share",
    "per basic share": "per_share",
    "employees": "employees",
    "employee": "employees",
    "headcount": "employees",
    "shares": "shares",
    "share": "shares",
    "units": "units",
    "unit": "units",
    "days": "days",
    "day": "days",
    "months": "months",
    "month": "months",
    "years": "years",
    "year": "years",
    "mg": "mg",
    "milligram": "mg",
    "milligrams": "mg",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "kg": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "tonne": "t",
    "tonnes": "t",
    "mm": "mm",
    "millimeter": "mm",
    "millimeters": "mm",
    "cm": "cm",
    "centimeter": "cm",
    "centimeters": "cm",
    "km": "km",
    "kilometer": "km",
    "kilometers": "km",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "ms": "ms",
    "millisecond": "ms",
    "milliseconds": "ms",
    "sec": "s",
    "second": "s",
    "seconds": "s",
    "min": "min",
    "minute": "min",
    "minutes": "min",
    "hr": "h",
    "hrs": "h",
    "hour": "h",
    "hours": "h",
    "byte": "b",
    "bytes": "b",
    "kb": "kb",
    "mb": "mb",
    "gb": "gb",
    "tb": "tb",
    "hz": "hz",
    "khz": "khz",
    "mhz": "mhz",
    "ghz": "ghz",
    "watt": "w",
    "watts": "w",
    "w": "w",
    "kw": "kw",
    "mw": "mw",
    "gw": "gw",
    "ml": "ml",
    "liter": "l",
    "liters": "l",
    "litre": "l",
    "litres": "l",
    "l": "l",
}

# Physical/computing/time unit conversion to a canonical family base unit: (family, base_unit, multiplier)
_MEASUREMENT_UNITS: dict[str, tuple[str, str, float]] = {
    "mg": ("mass", "g", 0.001),
    "g": ("mass", "g", 1.0),
    "kg": ("mass", "g", 1_000.0),
    "t": ("mass", "g", 1_000_000.0),
    "mm": ("length", "m", 0.001),
    "cm": ("length", "m", 0.01),
    "m": ("length", "m", 1.0),
    "km": ("length", "m", 1_000.0),
    "ms": ("time", "s", 0.001),
    "s": ("time", "s", 1.0),
    "min": ("time", "s", 60.0),
    "h": ("time", "s", 3_600.0),
    "days": ("time", "s", 86_400.0),
    "b": ("data", "bytes", 1.0),
    "kb": ("data", "bytes", 1_024.0),
    "mb": ("data", "bytes", 1_048_576.0),
    "gb": ("data", "bytes", 1_073_741_824.0),
    "tb": ("data", "bytes", 1_099_511_627_776.0),
    "hz": ("frequency", "hz", 1.0),
    "khz": ("frequency", "hz", 1_000.0),
    "mhz": ("frequency", "hz", 1_000_000.0),
    "ghz": ("frequency", "hz", 1_000_000_000.0),
    "w": ("power", "w", 1.0),
    "kw": ("power", "w", 1_000.0),
    "mw": ("power", "w", 1_000_000.0),
    "gw": ("power", "w", 1_000_000_000.0),
    "ml": ("volume", "l", 0.001),
    "l": ("volume", "l", 1.0),
}

PERIOD_PATTERN = re.compile(
    r"\b(?:FY\s*(?:19|20)\d{2}(?:[-/]\d{2,4})?|Q[1-4]\s*(?:FY\s*)?(?:19|20)\d{2}|(?:19|20)\d{2})\b",
    re.IGNORECASE,
)

HEADER_SCALE_PATTERN = re.compile(
    r"\(?\s*(?:(?P<curr>[$€£¥₹]|USD|EUR|GBP|INR|US\$|Rs\.?)\s*)?"
    r"(?:amounts?\s+)?in\s+(?P<scale>thousands?|millions?|billions?|trillions?)"
    r"(?P<except>[^)\n]{0,60})\)?",
    re.IGNORECASE,
)

_PARENS_NEG_RE = re.compile(r"^\(\s*(.+?)\s*\)$")
_PER_SHARE_CUE_RE = re.compile(r"\b(?:eps|earnings\s+per\s+share|per\s+share|per[-\s]+(?:basic|diluted)\s+share|/share)\b", re.I)
_PCT_CUE_RE = re.compile(r"(?:%|\bpercent(?:age)?\b|\bmargin\b|\bgrowth\b|\brate\b|\bbps\b|\bbasis\s+points?\b)", re.I)


def normalize_currency(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = str(raw).strip().lower().rstrip(".")
    if cleaned in CURRENCY_ALIASES:
        return CURRENCY_ALIASES[cleaned]
    raw_l = str(raw).strip().lower()
    if raw_l in CURRENCY_ALIASES:
        return CURRENCY_ALIASES[raw_l]
    up = str(raw).strip().upper()
    return up if up in {"USD", "EUR", "INR", "GBP", "JPY"} else up


def normalize_unit(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = re.sub(r"\s+", " ", str(raw).strip().lower())
    if cleaned in CURRENCY_ALIASES:
        # 'dollars' / 'rupees' is a currency, not a separate non-currency unit
        return None
    if cleaned in SCALE_MULTIPLIERS:
        return None
    return _UNIT_ALIASES.get(cleaned, cleaned)


def normalize_period(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = re.sub(r"\s+", "", str(raw).strip().upper())
    return cleaned or None


def period_year(period: str | None) -> int | None:
    if not period:
        return None
    m = re.search(r"(20\d{2})", str(period))
    return int(m.group(1)) if m else None


def extract_header_unit_context(text: str) -> dict[str, Any]:
    """Extract table/section-level currency, scale, and exceptions from heading lines."""
    ctx: dict[str, Any] = {
        "currency": None,
        "scale_name": None,
        "scale_multiplier": None,
        "except_per_share": False,
        "scale_note": None,
    }
    if not text:
        return ctx
    m = HEADER_SCALE_PATTERN.search(text)
    if m:
        curr = normalize_currency(m.group("curr")) if m.group("curr") else None
        scale_raw = (m.group("scale") or "").lower()
        mult = SCALE_MULTIPLIERS.get(scale_raw)
        exc = (m.group("except") or "").lower()
        ctx["currency"] = curr
        ctx["scale_name"] = scale_raw.rstrip("s") if scale_raw.endswith("s") else scale_raw
        ctx["scale_multiplier"] = mult
        ctx["except_per_share"] = "per share" in exc or "per-share" in exc or "eps" in exc
        ctx["scale_note"] = re.sub(r"\s+", " ", m.group(0)).strip()
    if ctx["currency"] is None:
        m_curr = re.search(r"\b(?:in|currency[:\s]+)\s*(USD|EUR|GBP|INR|dollars?|euros?|rupees?)\b", text, re.I)
        if m_curr:
            ctx["currency"] = normalize_currency(m_curr.group(1))
    return ctx


def parse_numeric_value(
    raw_token: str,
    *,
    field_name: str = "",
    context_text: str = "",
    header_context: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Parse formatted financial values (currencies, scales, parentheses negatives, percentages, per-share)."""
    raw_display = str(raw_token or "").strip()
    if not raw_display:
        return None

    working = raw_display
    is_negative = False
    pm = _PARENS_NEG_RE.match(working)
    if pm:
        is_negative = True
        working = pm.group(1).strip()

    # Check currency prefix (e.g. "$3.7M", "US$ 400", "INR 1,200")
    curr: str | None = None
    m_prefix = re.match(
        r"^(?P<sign>[-+])?\s*(?P<curr>US\$|U\.S\.\$|Rs\.?|[$€£¥₹]|USD|EUR|GBP|INR|JPY)?\s*(?P<sign2>[-+])?\s*(?P<body>.+)$",
        working,
        re.IGNORECASE,
    )
    if m_prefix:
        if m_prefix.group("sign") == "-" or m_prefix.group("sign2") == "-":
            is_negative = True
        if m_prefix.group("curr"):
            curr = normalize_currency(m_prefix.group("curr"))
        working = m_prefix.group("body").strip()

    m_num = re.match(
        r"^(?P<num>\d[\d,]*(?:\.\d+)?)\s*"
        r"(?P<mult>(?:trillions?|billions?|millions?|thousands?|[kmbt]n?)(?=$|[\s)/]|USD|EUR|GBP|INR|JPY|dollars?|euros?|rupees?))?\s*"
        r"(?P<tail>.*)$",
        working,
        re.IGNORECASE,
    )
    if not m_num:
        return None

    try:
        base_val = float(m_num.group("num").replace(",", ""))
    except ValueError:
        return None
    if is_negative:
        base_val = -abs(base_val)

    mult_raw = (m_num.group("mult") or "").strip().lower()
    tail_raw = (m_num.group("tail") or "").strip()
    # Treat standalone lowercase 'm' without currency as meters when no financial scale context applies
    if (
        m_num.group("mult") == "m"
        and not curr
        and not (header_context or {}).get("currency")
        and not (header_context or {}).get("scale_multiplier")
        and not tail_raw
        and not re.search(r"\b(?:revenue|income|sales|profit|cash|debt|cost|expense|budget|asset|usd|eur|inr|gbp)\b", context_text or "", re.I)
    ):
        mult_raw = ""
        tail_raw = "m"

    # Trailing currency words like "3.7 million dollars" or "400 USD"
    tail_low = tail_raw.lower()
    for word, code in CURRENCY_ALIASES.items():
        if len(word) >= 2 and re.search(rf"(?:^|\s){re.escape(word)}(?:$|\s)", tail_low):
            curr = curr or code
            tail_low = re.sub(rf"(?:^|\s){re.escape(word)}(?:$|\s)", " ", tail_low).strip()

    explicit_mult = SCALE_MULTIPLIERS.get(mult_raw)
    unit = "m" if tail_low == "m" else (normalize_unit(tail_low) if tail_low else None)

    if unit is None and (_PER_SHARE_CUE_RE.search(field_name) or _PER_SHARE_CUE_RE.search(tail_raw)):
        unit = "per_share"

    # Inherit scale & currency from table header unless excluded (%, per-share, bps, count unit, physical unit, or calendar year)
    hdr = header_context or {}
    if curr is None and unit not in {"%", "bps"} and unit not in _MEASUREMENT_UNITS and hdr.get("currency"):
        curr = hdr["currency"]

    applied_mult = explicit_mult or 1.0
    scale_source = "explicit" if explicit_mult else "none"
    is_year_like = (not explicit_mult and "." not in m_num.group("num") and "," not in m_num.group("num") and 1900 <= abs(base_val) <= 2100)
    non_scalable_unit = (unit in {"%", "bps", "per_share", "employees", "shares", "days", "months", "years", "units"}) or (unit in _MEASUREMENT_UNITS)
    if not explicit_mult and not non_scalable_unit and not is_year_like and hdr.get("scale_multiplier"):
        if not (hdr.get("except_per_share") and unit == "per_share"):
            applied_mult = float(hdr["scale_multiplier"])
            scale_source = "table_header"

    normalized_val = round(base_val * applied_mult, 4)

    # Canonical physical/computing/time unit conversion when applicable
    unit_family: str | None = None
    canonical_unit: str | None = unit
    canonical_value: float = normalized_val
    if unit in _MEASUREMENT_UNITS:
        unit_family, canonical_unit, meas_factor = _MEASUREMENT_UNITS[unit]
        canonical_value = round(base_val * meas_factor, 6)

    # Check if field/context clearly implies percentage even if % wasn't repeated
    if unit is None and "%" in raw_display:
        unit = "%"
        canonical_unit = "%"

    unit_source = (
        "explicit"
        if (unit is not None or curr is not None or explicit_mult is not None)
        else ("table_header" if scale_source == "table_header" else "unknown")
    )

    return {
        "display_value": raw_display,
        "raw_numeric": base_val,
        "normalized_value": normalized_val,
        "currency": curr,
        "scale_multiplier": applied_mult,
        "scale_source": scale_source,
        "unit": unit,
        "unit_family": unit_family,
        "canonical_unit": canonical_unit,
        "canonical_value": canonical_value,
        "unit_source": unit_source,
    }


def classify_financial_metric(field_name: str, context: str = "") -> dict[str, Any]:
    """Identify accounting basis (GAAP vs Non-GAAP) and canonical metric family."""
    combined = f"{field_name or ''} {context or ''}".lower()
    basis: str | None = None
    if re.search(r"\bnon[-\s]?gaap\b", combined):
        basis = "non_gaap"
    elif re.search(r"\bgaap\b", combined):
        basis = "gaap"

    f_low = (field_name or "").lower()
    family: str | None = None
    if "diluted" in f_low and ("eps" in f_low or "earnings per share" in f_low):
        family = "diluted_eps"
    elif "basic" in f_low and ("eps" in f_low or "earnings per share" in f_low):
        family = "basic_eps"
    elif "eps" in f_low or "earnings per share" in f_low:
        family = "eps"
    elif "revenue" in f_low and any(w in f_low for w in ("adjustment", "deferred", "rebate", "discount", "allowance")):
        family = "revenue_adjustment"
    elif "revenue" in f_low and any(w in f_low for w in ("growth", "increase", "change", "yoy")):
        family = "revenue_growth"
    elif any(w in f_low for w in ("profit", "net income", "earnings")) and any(w in f_low for w in ("growth", "increase", "change", "margin", "profitability")):
        family = "profitability"
    elif "operating income" in f_low or "operating profit" in f_low or "ebit" in f_low:
        family = "operating_income"
    elif "net income" in f_low or "net profit" in f_low:
        family = "net_income"
    elif "gross margin" in f_low:
        family = "gross_margin"
    elif "operating margin" in f_low:
        family = "operating_margin"
    elif "revenue" in f_low or "sales" in f_low:
        family = "revenue"

    return {"accounting_basis": basis, "metric_family": family}


def extract_report_publication_year(document_name: str = "", text: str = "") -> int | None:
    """Infer primary annual-report publication year from filename or title/cover header."""
    for src in (document_name or "", (text or "")[:600]):
        m = re.search(r"\b(?:annual\s*report|10-k|fy|form\s*10-k)[^0-9]{0,12}(20\d{2})\b", src, re.I)
        if m:
            return int(m.group(1))
        m2 = re.search(r"\b(20\d{2})\s*(?:annual\s*report|10-k)\b", src, re.I)
        if m2:
            return int(m2.group(1))
    m_fn = re.search(r"(20\d{2})", document_name or "")
    return int(m_fn.group(1)) if m_fn else None


def check_comparability(obs_a: dict[str, Any], obs_b: dict[str, Any]) -> dict[str, Any]:
    """Compare currencies, units, scale origins, accounting basis, and metric semantics."""
    curr_a = normalize_currency(obs_a.get("currency"))
    curr_b = normalize_currency(obs_b.get("currency"))
    unit_a = obs_a.get("unit") if obs_a.get("unit_family") else normalize_unit(obs_a.get("unit"))
    unit_b = obs_b.get("unit") if obs_b.get("unit_family") else normalize_unit(obs_b.get("unit"))

    # 1. Currency checks
    if curr_a is not None and curr_b is not None and curr_a != curr_b:
        return {"comparable": False, "status": "currency_mismatch", "reason": "currency_mismatch"}

    # 2. Metric family & GAAP vs Non-GAAP checks (FIX 4)
    basis_a = obs_a.get("accounting_basis")
    basis_b = obs_b.get("accounting_basis")
    if basis_a and basis_b and basis_a != basis_b:
        return {"comparable": False, "status": "incomparable", "reason": "gaap_vs_non_gaap_mismatch"}

    fam_a = obs_a.get("metric_family")
    fam_b = obs_b.get("metric_family")
    if fam_a and fam_b and fam_a != fam_b:
        return {"comparable": False, "status": "incomparable", "reason": f"metric_mismatch:{fam_a}_vs_{fam_b}"}

    # 3. Unit vs currency & unit vs unit checks (never conflate missing unit with unit_mismatch)
    # A currency-denominated monetary figure vs a percentage/per-share/count/physical metric is unit_mismatch
    fam_unit_a = obs_a.get("unit_family") or (_MEASUREMENT_UNITS[unit_a][0] if unit_a in _MEASUREMENT_UNITS else None)
    fam_unit_b = obs_b.get("unit_family") or (_MEASUREMENT_UNITS[unit_b][0] if unit_b in _MEASUREMENT_UNITS else None)
    if (curr_a is not None and (unit_b in {"%", "bps", "employees", "shares", "days", "months", "years"} or fam_unit_b is not None)) or (
        curr_b is not None and (unit_a in {"%", "bps", "employees", "shares", "days", "months", "years"} or fam_unit_a is not None)
    ):
        return {"comparable": False, "status": "unit_mismatch", "reason": "unit_mismatch"}

    if unit_a is not None and unit_b is not None:
        if fam_unit_a is not None and fam_unit_b is not None and fam_unit_a == fam_unit_b:
            return {"comparable": True, "status": "comparable", "reason": None, "unit_family": fam_unit_a}
        if unit_a != unit_b:
            return {"comparable": False, "status": "unit_mismatch", "reason": "unit_mismatch"}
    elif unit_a is not None or unit_b is not None:
        # One side has a unit and the other side is missing unit metadata -> unknown_unit (NOT unit_mismatch)
        return {"comparable": False, "status": "unknown_unit", "reason": "unknown_unit"}

    if (curr_a is not None) != (curr_b is not None):
        # One side has explicit currency while the other side has neither currency nor unit -> unknown_unit
        return {"comparable": False, "status": "unknown_unit", "reason": "unknown_unit"}

    return {"comparable": True, "status": "comparable", "reason": None}


__all__ = [
    "CURRENCY_ALIASES",
    "SCALE_MULTIPLIERS",
    "PERIOD_PATTERN",
    "HEADER_SCALE_PATTERN",
    "normalize_currency",
    "normalize_unit",
    "normalize_period",
    "period_year",
    "extract_header_unit_context",
    "parse_numeric_value",
    "classify_financial_metric",
    "extract_report_publication_year",
    "check_comparability",
]
