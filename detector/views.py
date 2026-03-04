"""
detector/views.py
─────────────────
Core view for the Social Media Addiction Detection System.

Flow:
  1. GET  → render empty prediction form
  2. POST → validate inputs → scale → predict → render result
"""

import os
import pickle
import numpy as np
from django.shortcuts import render
from django.views.decorators.http import require_http_methods

# ─────────────────────────────────────────────────────────────
# LOAD MODEL & SCALER AT MODULE LEVEL
# Loading once at startup is far more efficient than per-request loading.
# BASE_DIR points to: <project_root>/model/
# ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH  = os.path.join(BASE_DIR, "model", "addiction_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "model", "scaler.pkl")

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    MODEL_LOADED = True
except FileNotFoundError:
    model        = None
    scaler       = None
    MODEL_LOADED = False


# ─────────────────────────────────────────────────────────────
# HELPER — Safe numeric conversion
# ─────────────────────────────────────────────────────────────
def _to_float(value, field_name, min_val=None, max_val=None):
    """
    Convert a string value to float with optional range validation.
    Raises ValueError with a user-friendly message on failure.
    """
    try:
        num = float(value)
    except (ValueError, TypeError):
        raise ValueError(f"'{field_name}' must be a valid number.")

    if min_val is not None and num < min_val:
        raise ValueError(f"'{field_name}' must be ≥ {min_val}.")
    if max_val is not None and num > max_val:
        raise ValueError(f"'{field_name}' must be ≤ {max_val}.")

    return num


# ─────────────────────────────────────────────────────────────
# MAIN VIEW
# ─────────────────────────────────────────────────────────────
@require_http_methods(["GET", "POST"])
def predict_view(request):
    """
    GET  – Render the empty prediction form.
    POST – Parse inputs, scale, predict, return result.
    """
    context = {
        "model_loaded": MODEL_LOADED,
        "result": None,
        "error":  None,
        "form_data": {},   # repopulate form on error / after submit
    }

    # ── Model not found warning ───────────────────────────────
    if not MODEL_LOADED:
        context["error"] = (
            "Model files not found. "
            "Please run 'python train_model.py' first."
        )
        return render(request, "detector/index.html", context)

    # ── Handle POST ───────────────────────────────────────────
    if request.method == "POST":
        form_data = {
            "age":                  request.POST.get("age", "").strip(),
            "daily_screen_time":    request.POST.get("daily_screen_time", "").strip(),
            "night_usage":          request.POST.get("night_usage", "0").strip(),
            "notifications_checked":request.POST.get("notifications_checked", "").strip(),
            "posts_per_day":        request.POST.get("posts_per_day", "").strip(),
            "mood_swings":          request.POST.get("mood_swings", "0").strip(),
            "productivity_loss":    request.POST.get("productivity_loss", "0").strip(),
        }
        context["form_data"] = form_data   # restore values in template

        try:
            # ── Input validation & conversion ─────────────────
            age                   = _to_float(form_data["age"],                  "Age",                    min_val=1,  max_val=120)
            daily_screen_time     = _to_float(form_data["daily_screen_time"],    "Daily Screen Time",      min_val=0,  max_val=24)
            night_usage           = _to_float(form_data["night_usage"],          "Night Usage",            min_val=0,  max_val=1)
            notifications_checked = _to_float(form_data["notifications_checked"],"Notifications Checked",  min_val=0)
            posts_per_day         = _to_float(form_data["posts_per_day"],        "Posts Per Day",          min_val=0)
            mood_swings           = _to_float(form_data["mood_swings"],          "Mood Swings",            min_val=0,  max_val=1)
            productivity_loss     = _to_float(form_data["productivity_loss"],    "Productivity Loss",      min_val=0,  max_val=1)

            # ── Build feature array (order must match training) ──
            features = np.array([[
                age,
                daily_screen_time,
                night_usage,
                notifications_checked,
                posts_per_day,
                mood_swings,
                productivity_loss,
            ]])

            # ── Scale features ─────────────────────────────────
            features_scaled = scaler.transform(features)

            # ── Predict ────────────────────────────────────────
            prediction    = int(model.predict(features_scaled)[0])
            probabilities = model.predict_proba(features_scaled)[0]   # [P(0), P(1)]
            prob_addicted = round(float(probabilities[1]) * 100, 2)   # % chance Addicted

            # ── Build result dict ──────────────────────────────
            context["result"] = {
                "prediction":    prediction,        # 0 or 1
                "label":         "Addicted" if prediction == 1 else "Not Addicted",
                "prob_addicted": prob_addicted,
                "prob_safe":     round(100 - prob_addicted, 2),
                "high_risk":     prediction == 1,
            }

        except ValueError as ve:
            context["error"] = str(ve)

        except Exception as ex:
            context["error"] = f"Prediction error: {ex}"

    return render(request, "detector/index.html", context)
