from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


class DataError(ValueError):
    pass


@dataclass
class PropertyData:
    frame: pd.DataFrame
    is_demo: bool


ALIASES = {
    "title": ("title", "listing_title"),
    "property_type": ("property_type", "type"),
    "locality": ("locality", "location", "neighborhood", "neighbourhood"),
    "area_sqft": ("area_sqft", "area", "total_sqft", "total_area", "carpet_area", "built_up_area", "size_sqft", "square_feet", "sqft"),
    "bhk": ("bhk", "bedrooms", "bedroom", "number_of_bedrooms", "num_bedrooms", "beds"),
    "bathrooms": ("bathrooms", "bathroom", "num_bathrooms", "bath"),
    "price": ("price", "price_inr", "price_rupees", "sale_price", "target"),
    "year_built": ("year_built", "yearbuilt", "construction_year"),
    "garage": ("garage", "garage_available", "garage_availability", "parking", "car_parking"),
    "transaction": ("transaction", "transaction_type"),
    "furnishing": ("furnishing", "furnished"),
    "status": ("status", "construction_status"),
}
REQUIRED = ("locality", "area_sqft", "bhk", "bathrooms", "price")


def _garage_available(value):
    if pd.isna(value):
        return 0
    text = str(value).strip().casefold()
    if text in {"1", "1.0", "yes", "true", "available", "y", "on"}:
        return 1
    if re.search(r"\b(?:no|without|none|unavailable|false|absent)\b|\bnot\s+(?:available|provided|included)\b", text):
        return 0
    matches = list(re.finditer(r"\b(?:covered|open)\b", text))
    return int(any(not re.search(r"\bnot\s*$", text[max(0, match.start() - 8):match.start()]) for match in matches))


def _number(value, field):
    if pd.isna(value):
        return float("nan")
    text = str(value).strip().replace(",", "")
    match = re.fullmatch(r"₹?\s*(-?\d+(?:\.\d+)?)\s*(cr(?:ore)?s?|lac(?:s|kh)?s?|sq\.?\s*ft|sqft|square\s*feet)?", text, re.I)
    if not match:
        return float("nan")
    number = float(match.group(1))
    unit = (match.group(2) or "").lower().replace(" ", "")
    if unit.startswith(("cr", "crore")) and field == "price":
        number *= 10_000_000
    elif unit.startswith(("lac", "lakh")) and field == "price":
        number *= 100_000
    elif unit and field != "area_sqft":
        return float("nan")
    elif unit.startswith(("cr", "crore", "lac", "lakh")):
        return float("nan")
    return number


def _listing_fields(frame):
    if "title" not in frame.columns:
        return frame
    title = frame["title"].fillna("").astype(str)
    if "bhk" not in frame.columns:
        frame["bhk"] = pd.to_numeric(title.str.extract(r"(\d+)\s*BHK", flags=re.I)[0], errors="coerce")
    if "locality" not in frame.columns:
        # Most scraped titles follow "... in <society>, <locality>, Pune".
        extracted = title.str.extract(r"\bin\s+(.+?),\s*([^,]+?)(?:,\s*Pune)?\s*$", flags=re.I)
        frame["locality"] = extracted[1]
        if "property_type" not in frame.columns:
            frame["property_type"] = title.str.extract(r"\b(Flat|Apartment|House|Villa|Penthouse|Plot)\b", flags=re.I)[0].str.title()
    return frame


def load_properties(path: str | Path) -> PropertyData:
    path = Path(path)
    if not path.exists():
        raise DataError(f"Property dataset not found: {path}. Set PROPERTY_DATA_PATH to a CSV file.")
    try:
        raw = pd.read_csv(path)
    except Exception as exc:
        raise DataError(f"Could not read property dataset: {exc}") from exc
    raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
    rename = {}
    for target, aliases in ALIASES.items():
        for alias in aliases:
            if alias in raw.columns:
                rename[alias] = target
                break
    frame = _listing_fields(raw.rename(columns=rename).copy())
    missing = [name for name in REQUIRED if name not in frame.columns]
    if missing:
        raise DataError("Dataset is missing required columns: " + ", ".join(missing))
    for col in ("area_sqft", "bhk", "bathrooms", "price"):
        frame[col] = frame[col].map(lambda value, column=col: _number(value, column))
    frame["locality"] = frame["locality"].fillna("").astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    frame["locality"] = frame["locality"].str.replace(r"\s+Pune$", "", regex=True, case=False).str.strip(" ,")
    if "year_built" not in frame:
        frame["year_built"] = 2015
    frame["year_built"] = pd.to_numeric(frame["year_built"], errors="coerce").fillna(2015)
    if "garage" not in frame:
        frame["garage"] = 0
    frame["garage"] = frame["garage"].map(_garage_available).astype(int)
    for column in ("transaction", "furnishing", "status", "property_type"):
        if column not in frame:
            frame[column] = "Unknown"
        frame[column] = frame[column].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    frame = frame.dropna(subset=list(REQUIRED))
    frame = frame[(frame.area_sqft > 150) & frame.bhk.between(1, 10) & frame.bathrooms.between(1, 12) & (frame.price > 0) & frame.locality.ne("")]
    # No IQR pruning: Pune submarkets and property types have legitimately wide price/size distributions.
    frame = frame.drop_duplicates().reset_index(drop=True)
    if len(frame) < 12:
        raise DataError("At least 12 valid property records are needed. Check the CSV fields and values.")
    return PropertyData(frame=frame, is_demo=path.name == "properties_demo.csv")
