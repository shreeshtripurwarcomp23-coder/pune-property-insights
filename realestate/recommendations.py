from __future__ import annotations

import math


def _value(row, field, fallback=""):
    value = getattr(row, field, fallback)
    if value is None:
        return fallback
    try:
        if math.isnan(float(value)):
            return fallback
    except (TypeError, ValueError):
        pass
    return value


def recommend(data, budget_inr: float, locality: str | None = None, bhk: int | None = None,
              min_area_sqft: float | None = None, property_type: str | None = None, limit: int = 24):
    """Return only records from the configured property dataset matching the search filters."""
    frame = data.frame
    candidates = frame[frame.price <= budget_inr]
    if locality:
        candidates = candidates[candidates.locality.str.casefold() == locality.casefold()]
    if bhk:
        candidates = candidates[candidates.bhk == bhk]
    if min_area_sqft:
        candidates = candidates[candidates.area_sqft >= min_area_sqft]
    if property_type:
        candidates = candidates[candidates.property_type.str.casefold() == property_type.casefold()]

    # For a maximum-budget search, show the closest affordable options first.
    candidates = candidates.sort_values("price", ascending=False)
    total_matches = len(candidates)
    candidates = candidates.head(limit)
    listings = []
    for row in candidates.itertuples(index=False):
        title = str(_value(row, "title", "")).strip()
        if not title:
            title = f"{int(row.bhk)} BHK {row.property_type} in {row.locality}"
        listings.append({
            "title": title,
            "locality": str(row.locality),
            "property_type": str(_value(row, "property_type", "Property")),
            "area_sqft": int(row.area_sqft),
            "bhk": int(row.bhk),
            "bathrooms": int(row.bathrooms),
            "price_inr": round(row.price),
            "price_lakh": round(row.price / 100_000, 2),
            "status": str(_value(row, "status", "")),
            "transaction": str(_value(row, "transaction", "")),
            "furnishing": str(_value(row, "furnishing", "")),
            "floor": str(_value(row, "floor", "")),
            "society": str(_value(row, "society", "")),
            "facing": str(_value(row, "facing", "")),
            "balcony": _value(row, "balcony", None),
        })

    return {
        "listings": listings,
        "count": len(listings),
        "total_matches": total_matches,
        "dataset_label": "Illustrative demo records" if data.is_demo else "Pune property listings",
        "budget_lakh": round(budget_inr / 100_000, 2),
        "filters": {"locality": locality, "bhk": bhk, "min_area_sqft": min_area_sqft, "property_type": property_type},
    }
