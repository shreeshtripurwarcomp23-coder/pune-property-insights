"""AI-powered real estate intelligence prototype for Pune and PCMC."""
from __future__ import annotations

import os
import math
import re
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from dotenv import load_dotenv

from realestate.classifier import PriceBandService
from realestate.data import DataError, load_properties
from realestate.model import ModelService
from realestate.news import NewsService
from realestate.recommendations import recommend

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
DATA_PATH = Path(os.getenv("PROPERTY_DATA_PATH", str(ROOT / "data" / "properties_scraped.csv")))
if not DATA_PATH.is_absolute():
    DATA_PATH = ROOT / DATA_PATH
model_service = ModelService(DATA_PATH)
band_service = PriceBandService(DATA_PATH)
news_service = NewsService()
_news_hits = defaultdict(deque)
_news_hits_lock = threading.Lock()


@app.after_request
def security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
    return response


@app.errorhandler(413)
def request_too_large(_error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Request body is too large."}), 413
    return "Request body is too large.", 413


def _payload():
    if request.is_json:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValueError("Send a JSON object.")
        return payload
    return request.form


def _finite_number(value, label, minimum, maximum):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number.") from None
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise ValueError(f"{label} must be between {minimum:g} and {maximum:g}.")
    return number


def _integer_number(value, label, minimum, maximum):
    number = _finite_number(value, label, minimum, maximum)
    if not number.is_integer():
        raise ValueError(f"{label} must be a whole number.")
    return int(number)


def _canonical_locality(value, properties):
    locality = str(value or "").strip()
    if not locality or len(locality) > 80 or not re.fullmatch(r"[\w\s.,'’()-]+", locality, flags=re.UNICODE):
        raise ValueError("Choose a valid locality.")
    choices = {name.casefold(): name for name in properties.frame.locality.unique()}
    if locality.casefold() in choices:
        return choices[locality.casefold()]
    aliases = {"pune": "Pune", "pcmc": "Pimpri Chinchwad", "pimpri-chinchwad": "Pimpri Chinchwad"}
    if locality.casefold() in aliases and (locality.casefold() == "pune" or "pimpri chinchwad" in choices):
        return aliases[locality.casefold()]
    raise ValueError("Choose a locality present in the configured Pune dataset.")


def _canonical_property_type(value, properties):
    property_type = str(value or "").strip()
    if not property_type:
        return None
    if len(property_type) > 60:
        raise ValueError("Choose a valid property type.")
    choices = {name.casefold(): name for name in properties.frame.property_type.dropna().unique()}
    if property_type.casefold() not in choices:
        raise ValueError("Choose a property type present in the configured Pune dataset.")
    return choices[property_type.casefold()]


def _allow_news_search():
    now = time.monotonic()
    key = request.remote_addr or "unknown"
    with _news_hits_lock:
        if key not in _news_hits and len(_news_hits) >= 1000:
            key = "overflow"
        hits = _news_hits[key]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= 6:
            return False
        hits.append(now)
        if len(_news_hits) > 1000:
            for stale in list(_news_hits)[:250]:
                if stale != key and (not _news_hits[stale] or now - _news_hits[stale][-1] > 60):
                    _news_hits.pop(stale, None)
        return True


@app.get("/")
def index():
    return render_template("index.html")


def _price_band_metrics():
    """Classifier benchmark for /api/overview; the price estimator must keep working if it is unavailable."""
    try:
        return band_service.metrics()
    except Exception as exc:
        app.logger.warning("Price-band classifier unavailable (%s)", type(exc).__name__)
        return None


@app.get("/api/overview")
def overview():
    try:
        properties = load_properties(DATA_PATH)
        metrics = model_service.metrics()
        return jsonify({
            "status": "ok",
            "dataset_label": "Illustrative demo data" if properties.is_demo else "Pune property listings · asking prices",
            "record_count": len(properties.frame),
            "localities": sorted(properties.frame["locality"].dropna().unique().tolist()),
            "property_types": sorted(properties.frame["property_type"].dropna().unique().tolist()),
            "default_property_type": str(properties.frame["property_type"].mode().iloc[0]),
            "bedroom_counts": sorted({int(value) for value in properties.frame["bhk"].dropna().unique() if float(value).is_integer()}),
            "model": metrics,
            "price_band_model": _price_band_metrics(),
            "price_range": [float(properties.frame.price.min()), float(properties.frame.price.max())],
        })
    except (DataError, RuntimeError) as exc:
        app.logger.warning("Overview unavailable (%s)", type(exc).__name__)
        return jsonify({"status": "error", "message": "Property data or model is unavailable. Check the configured CSV and server logs."}), 422


def _property_record(payload, properties):
    bhk = _integer_number(payload.get("bhk"), "Bedrooms", 1, 10)
    supported_bedrooms = {int(value) for value in properties.frame["bhk"].dropna().unique() if float(value).is_integer()}
    if bhk not in supported_bedrooms:
        raise ValueError("Choose a bedroom count represented in the configured property dataset.")
    garage_value = payload.get("garage")
    if isinstance(garage_value, bool):
        garage = int(garage_value)
    elif garage_value in (0, 1):
        garage = int(garage_value)
    elif isinstance(garage_value, str) and garage_value.strip().casefold() in {"true", "yes", "on", "1"}:
        garage = 1
    elif isinstance(garage_value, str) and garage_value.strip().casefold() in {"false", "no", "off", "0"}:
        garage = 0
    else:
        raise ValueError("Choose whether parking is available.")
    return {
        "locality": _canonical_locality(payload.get("locality"), properties),
        "area_sqft": _finite_number(payload.get("area_sqft"), "Area", 200, 20000),
        "bhk": bhk,
        "bathrooms": _integer_number(payload.get("bathrooms"), "Bathrooms", 1, 12),
        "year_built": _integer_number(payload.get("year_built") or 2015, "Year built", 1800, 2100),
        "garage": garage,
        "property_type": _canonical_property_type(payload.get("property_type"), properties) or str(properties.frame["property_type"].mode().iloc[0]),
        "transaction": str(payload.get("transaction", "Unknown"))[:60],
        "furnishing": str(payload.get("furnishing", "Unknown"))[:60],
        "status": str(payload.get("status", "Unknown"))[:60],
    }


@app.post("/api/predict")
def predict():
    try:
        payload = _payload()
        properties = load_properties(DATA_PATH)
        record = _property_record(payload, properties)
        result = model_service.predict(record, str(payload.get("model") or "") or None)
        return jsonify(result)
    except (ValueError, DataError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/classify")
def classify():
    """Classify a property into the Budget, Mid or Premium asking-price band."""
    try:
        payload = _payload()
        properties = load_properties(DATA_PATH)
        record = _property_record(payload, properties)
        result = band_service.classify(record, str(payload.get("classifier") or "") or None)
        return jsonify(result)
    except (ValueError, DataError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/recommendations")
def recommendations():
    try:
        payload = _payload()
        properties = load_properties(DATA_PATH)
        budget_lakh = _finite_number(payload.get("budget_lakh"), "Budget (lakh)", 1, 100000)
        bhk = _integer_number(payload["bhk"], "Bedrooms", 1, 10) if payload.get("bhk") else None
        locality = _canonical_locality(payload["locality"], properties) if payload.get("locality") else None
        min_area_sqft = _finite_number(payload["min_area_sqft"], "Minimum area", 200, 20000) if payload.get("min_area_sqft") else None
        property_type = _canonical_property_type(payload.get("property_type"), properties)
        result = recommend(properties, budget_lakh * 100_000, locality, bhk, min_area_sqft, property_type)
        return jsonify(result)
    except (ValueError, DataError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/news")
def news():
    if not _allow_news_search():
        return jsonify({"status": "rate_limited", "message": "Please wait before searching again.", "articles": []}), 429
    try:
        properties = load_properties(DATA_PATH)
        locality = _canonical_locality(request.args.get("locality", "Pune"), properties)
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc), "articles": []}), 400
    except DataError as exc:
        app.logger.warning("News context unavailable (%s)", type(exc).__name__)
        return jsonify({"status": "unavailable", "message": "Property locality data is unavailable.", "articles": []}), 422
    try:
        return jsonify(news_service.search(locality))
    except Exception as exc:  # External services must not take down the property tools.
        app.logger.warning("News request failed (%s)", type(exc).__name__)
        return jsonify({"status": "unavailable", "message": "Web search is temporarily unavailable. Property tools are still ready.", "articles": []})


@app.errorhandler(Exception)
def unexpected_error(error):
    if isinstance(error, HTTPException):
        if request.path.startswith("/api/"):
            return jsonify({"error": "The requested resource or method is unavailable."}), error.code
        return error
    app.logger.error("Unhandled request error (%s)", type(error).__name__)
    if request.path.startswith("/api/"):
        return jsonify({"error": "The request could not be completed."}), 500
    return "The request could not be completed.", 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=os.getenv("FLASK_DEBUG") == "1")
