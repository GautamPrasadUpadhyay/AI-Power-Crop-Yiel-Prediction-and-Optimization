"""
Single-file Streamlit app (frontend/app.py)

Hackathon-ready UI for "AI-Powered Crop Yield Prediction and Optimization".
Assumes a local FastAPI backend at http://127.0.0.1:8000 with POST /predict
but will gracefully fall back to a local mock when the backend isn't reachable.

Run:
    streamlit run frontend/app.py
"""

# from __future__ import annotations  # Already imported at top; avoid duplicate __future__ import

import os
import json
import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go


# ------------------------------------
# Config
# ------------------------------------
API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")
PREDICT_ENDPOINT = f"{API_BASE_URL}/predict"


# ------------------------------------
# Translations (English, Odia)
# ------------------------------------
translations: Dict[str, Dict[str, str]] = {
    "en": {
        "title": "AI-Powered Crop Yield Prediction",
        "subtitle": "Get accurate yield predictions and actionable optimization recommendations",
        "language": "Language",
        "left_panel": "Farm Inputs",
        "district": "District",
        "crop": "Crop",
        "season": "Season",
        "soil_type": "Soil Type",
        "irrigation": "Irrigation",
        "seed_variety": "Seed Variety",
        "area": "Area (ha)",
        "fertilizer": "Fertilizer (kg)",
        "pesticide": "Pesticide (kg)",
        "year": "Year",
        "use_weather": "Use local weather (from API)",
        "predict": "Predict",
        "reset": "Reset",
        "examples": "Example scenarios",
        "coastal": "Coastal irrigated farm",
        "plateau": "Plateau irrigated wheat",
        "rainfed": "Rainfed pulses",
        "what_if": "What-If Analysis",
        "fert_adj": "Fertilizer adjustment (%)",
        "sim_irrig": "Simulate irrigation change",
        "sim_crop": "Simulate crop change",
        "simulate": "Simulate",
        "prediction": "Prediction",
        "yield_tha": "Yield (t/ha)",
        "confidence": "Confidence",
        "production_t": "Production (t)",
        "recs": "Optimization Recommendations",
        "apply_in_sim": "Apply in simulation",
        "viz": "Scenario Comparison",
        "baseline": "Baseline",
        "current": "Current Scenario",
        "prod_change": "Production Change",
        "alt_crops": "Alternative Crops for Better Productivity",
        "diag": "Explainability & Diagnostics",
        "show_shap": "Show SHAP summary (if available)",
        "download": "Download CSV Summary",
        "copy_rec": "Copy recommendation",
        "error": "Error contacting backend, using mock results.",
        "ok": "Success",
    },
    "or": {
        "title": "AI ଆଧାରିତ ଫସଲ ଉତ୍ପାଦନ ଭବିଷ୍ୟତବାଣୀ",
        "subtitle": "ସଠିକ୍ ଭବିଷ୍ୟତବାଣୀ ଏବଂ ଉପଯୋଗୀ ସୁପାରିଶ",
        "language": "ଭାଷା",
        "left_panel": "ଖେତି ତଥ୍ୟ",
        "district": "ଜିଲ୍ଲା",
        "crop": "ଫସଲ",
        "season": "ଋତୁ",
        "soil_type": "ମାଟି ପ୍ରକାର",
        "irrigation": "ସିଚାଇ",
        "seed_variety": "ବିଆ ଜାତ",
        "area": "କ୍ଷେତ୍ରଫଳ (ହେ)",
        "fertilizer": "ସାର (କି.ଗ୍ରା)",
        "pesticide": "କୀଟନାଶକ (କି.ଗ୍ରା)",
        "year": "ବର୍ଷ",
        "use_weather": "ସ୍ଥାନୀୟ ଆବହାଓା ବ୍ୟବହାର",
        "predict": "ପୂର୍ବାନୁମାନ",
        "reset": "ରିସେଟ୍",
        "examples": "ଉଦାହରଣ ସିନାରିଓ",
        "coastal": "ସମୁଦ୍ରତଟ ଜଳସେଚିତ ଖେତ",
        "plateau": "ପ୍ଲାଟିଉ ଗହମ ଜଳସେଚନ",
        "rainfed": "ବର୍ଷା ନିର୍ଭର ପଲ୍ସେସ୍",
        "what_if": "ଯଦି/What-If ବିଶ୍ଳେଷଣ",
        "fert_adj": "ସାର ପରିବର୍ତ୍ତନ (%)",
        "sim_irrig": "ସିଚାଇ ପରିବର୍ତ୍ତନ ଟେଷ୍ଟ",
        "sim_crop": "ବିକଳ୍ପ ଫସଲ ଟେଷ୍ଟ",
        "simulate": "ସିମ୍ୟୁଲେଟ୍",
        "prediction": "ଫଳାଫଳ",
        "yield_tha": "ଉତ୍ପାଦନ (ଟନ୍/ହେ)",
        "confidence": "ଆତ୍ମବିଶ୍ୱାସ",
        "production_t": "ମୋଟ ଉତ୍ପାଦନ (ଟନ୍)",
        "recs": "ଅପ୍ଟିମାଇଜେସନ୍ ସୁପାରିଶ",
        "apply_in_sim": "ସିମ୍ୟୁଲେସନ୍ ରେ ବ୍ୟବହାର",
        "viz": "ତୁଳନା",
        "baseline": "ମୂଳ ଅବସ୍ଥା",
        "current": "ବର୍ତ୍ତମାନ ସିନାରିଓ",
        "prod_change": "ଉତ୍ପାଦନ ପରିବର୍ତ୍ତନ",
        "alt_crops": "ଉତ୍ପାଦନ ବୃଦ୍ଧି ପାଇଁ ବିକଳ୍ପ ଫସଲ",
        "diag": "ବ୍ୟାଖ୍ୟା/ଡାଇଆଗ୍ନୋଷ୍ଟିକ୍ସ",
        "show_shap": "SHAP ଛବି ଦେଖାନ୍ତୁ",
        "download": "CSV ଡାଉନଲୋଡ୍",
        "copy_rec": "ସୁପାରିଶ କପି",
        "error": "ବ୍ୟାକେଣ୍ଡ ସଂଯୋଗ ନାହିଁ, ମକ୍ ତଥ୍ୟ ବ୍ୟବହାର ହେଉଛି।",
        "ok": "ସଫଳ",
    },
}


def t(key: str, lang: str) -> str:
    return translations.get(lang, translations["en"]).get(key, key)


# ------------------------------------
# Aesthetics
# ------------------------------------
CUSTOM_CSS = """
<style>
:root { --bg:#0f1116; --panel:#171923; --muted:#9aa4b2; --accent:#4ade80; }
html, body, [data-testid="stAppViewContainer"] { background: var(--bg); }
.stButton>button.k_primary { background: linear-gradient(90deg,#22c55e,#16a34a); color:#fff; border:0; }
.card { background: var(--panel); border-radius: 14px; padding: 18px 18px; border:1px solid #232839; }
.big-number { font-size: 34px; font-weight: 700; }
.sub-number { color: var(--muted); margin-top: 4px; }
.pill { display:inline-block; background:#1f2937; border:1px solid #273244; padding:4px 10px; border-radius:999px; margin-right:6px; color:#cbd5e1 }
.metric-compact div[data-testid="stMetricValue"] { font-size: 22px; }
.rec-card { background:#121420; border:1px solid #22283b; border-radius:12px; padding:14px; margin-bottom:10px; }
.footer { text-align:center; color:#9aa4b2; margin-top:18px; }
</style>
"""


# ------------------------------------
# Mock prediction (fallback)
# ------------------------------------
def mock_predict(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Generate plausible mock results with simple heuristics.

    - Base yield by crop (t/ha)
    - Fertilizer intensity and irrigation method nudge
    - Small noise for variety
    """
    rng = np.random.default_rng(abs(hash(json.dumps(payload, sort_keys=True))) % (2**32))

    crop_base = {
        "Rice": 3.5,
        "Wheat": 3.0,
        "Maize": 3.2,
        "Pulses": 1.6,
        "Oilseeds": 1.9,
        "Sugarcane": 6.5,
    }
    irrigation_bonus = {"Flood": 0.0, "Sprinkler": 0.18, "Drip": 0.32}

    crop = payload.get("crop", "Rice")
    area = float(payload.get("area", 2.0))
    fert = float(payload.get("fertilizer", 150.0))
    irr = payload.get("irrigation", "Flood")

    base = crop_base.get(crop, 2.6)
    fert_factor = np.clip((fert / 150.0) - 1.0, -0.35, 0.45)  # -35% to +45%
    irr_factor = irrigation_bonus.get(irr, 0.0)
    noise = rng.normal(0, 0.08)
    y = max(0.6, base * (1 + fert_factor + irr_factor + noise))

    spread = max(0.25, y * 0.16)
    conf_low = max(0.2, y - spread)
    conf_high = y + spread
    production_t = y * area

    rec_pool = [
        {
            "text": "Increase fertilizer by 10%",
            "expected_pct_gain": 6.5,
            "expected_abs_gain_t_ha": round(y * 0.065, 2),
            "cost_estimate_rs": 1200,
            "effort": "Low",
            "confidence": "Medium",
            "rationale": "Typically improves nutrient availability without exceeding safe limits.",
        },
        {
            "text": "Switch to drip irrigation",
            "expected_pct_gain": 9.0,
            "expected_abs_gain_t_ha": round(y * 0.09, 2),
            "cost_estimate_rs": 15000,
            "effort": "High",
            "confidence": "Medium",
            "rationale": "Better water-use efficiency and reduced losses.",
        },
        {
            "text": "Adopt HYV seeds",
            "expected_pct_gain": 4.2,
            "expected_abs_gain_t_ha": round(y * 0.042, 2),
            "cost_estimate_rs": 800,
            "effort": "Low",
            "confidence": "High",
            "rationale": "HYV seeds are optimized for local conditions.",
        },
        {
            "text": "Balanced NPK application",
            "expected_pct_gain": 5.0,
            "expected_abs_gain_t_ha": round(y * 0.05, 2),
            "cost_estimate_rs": 1400,
            "effort": "Medium",
            "confidence": "Medium",
            "rationale": "Corrects nutrient imbalance improving plant vigor.",
        },
    ]
    rng.shuffle(rec_pool)
    recommendations = rec_pool[:3]

    return {
        "predicted_yield": float(round(y, 3)),
        "confidence": [float(round(conf_low, 3)), float(round(conf_high, 3))],
        "predicted_production_tonnes": float(round(production_t, 3)),
        "recommendations": recommendations,
    }


# ------------------------------------
# Backend call with graceful fallback
# ------------------------------------
def toast_ok(text: str):
    st.toast(text, icon="✅")


def toast_error(text: str):
    st.toast(text, icon="⚠️")


def call_api_or_mock(payload: Dict[str, Any], lang: str) -> Dict[str, Any]:
    try:
        with st.spinner("Contacting API..."):
            resp = requests.post(PREDICT_ENDPOINT, json=payload, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        # Normalize schema if backend returns low/high separately
        if "confidence" not in data:
            low = data.get("confidence_low")
            high = data.get("confidence_high")
            if low is not None and high is not None:
                data["confidence"] = [low, high]
        if "predicted_production_tonnes" not in data:
            data["predicted_production_tonnes"] = float(data.get("predicted_yield", 0)) * float(payload.get("area", 1.0))
        return data
    except Exception:
        toast_error(t("error", lang))
        return mock_predict(payload)


# ------------------------------------
# UI helpers
# ------------------------------------
DISTRICTS = ["Cuttack", "Puri", "Bhubaneswar", "Sambalpur", "Balasore"]
CROPS = ["Rice", "Wheat", "Maize", "Pulses", "Oilseeds", "Sugarcane"]
SEASONS = ["Kharif", "Rabi", "Annual"]
SOIL_TYPES = ["Clay", "Loam", "Sandy"]
IRRIGATION_METHODS = ["Flood", "Sprinkler", "Drip"]
SEED_VARIETIES = ["HYV", "Traditional"]


def header(lang: str):
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    c1, c2 = st.columns([0.75, 0.25])
    with c1:
        st.markdown(f"### 🌾 {t('title', lang)}")
        st.caption(t("subtitle", lang))
    with c2:
        lang_sel = st.selectbox(t("language", lang), ["en", "or"], index=0 if lang == "en" else 1, key="lang_sel")
        if lang_sel != lang:
            st.session_state.language = lang_sel
            st.rerun()


def input_form(lang: str) -> Dict[str, Any]:
    st.subheader(t("left_panel", lang))
    with st.form("inputs"):
        c1, c2 = st.columns(2)
        with c1:
            district = st.selectbox(t("district", lang), DISTRICTS, index=0)
            crop = st.selectbox(t("crop", lang), CROPS, index=0)
            season = st.selectbox(t("season", lang), SEASONS, index=0)
            soil_type = st.selectbox(t("soil_type", lang), SOIL_TYPES, index=0)
            irrigation = st.selectbox(t("irrigation", lang), IRRIGATION_METHODS, index=0)
        with c2:
            seed_variety = st.selectbox(t("seed_variety", lang), SEED_VARIETIES, index=0)
            area = st.number_input(t("area", lang), min_value=0.1, max_value=500.0, value=2.0, step=0.1)
            fertilizer = st.number_input(t("fertilizer", lang), min_value=0.0, max_value=2000.0, value=150.0, step=5.0)
            pesticide = st.number_input(t("pesticide", lang), min_value=0.0, max_value=200.0, value=25.0, step=1.0)
            year = st.number_input(t("year", lang), min_value=2015, max_value=2035, value=2023, step=1)

        use_weather = st.toggle(t("use_weather", lang), value=True)

        ex = st.selectbox(t("examples", lang), ["-", t("coastal", lang), t("plateau", lang), t("rainfed", lang)])
        if ex != "-":
            if ex == t("coastal", lang):
                district, crop, season, soil_type, irrigation, seed_variety, area, fertilizer, pesticide, year = (
                    "Puri", "Rice", "Kharif", "Loam", "Flood", "HYV", 3.0, 160.0, 20.0, 2023
                )
            elif ex == t("plateau", lang):
                district, crop, season, soil_type, irrigation, seed_variety, area, fertilizer, pesticide, year = (
                    "Sambalpur", "Wheat", "Rabi", "Clay", "Sprinkler", "HYV", 2.5, 140.0, 18.0, 2023
                )
            else:
                district, crop, season, soil_type, irrigation, seed_variety, area, fertilizer, pesticide, year = (
                    "Balasore", "Pulses", "Kharif", "Sandy", "Flood", "Traditional", 2.0, 110.0, 10.0, 2023
                )

        submitted = st.form_submit_button(t("predict", lang), type="primary")
        reset = st.form_submit_button(t("reset", lang))

    if reset:
        for k in ["baseline", "scenario", "payload", "simulation_note"]:
            st.session_state.pop(k, None)
        st.rerun()

    payload = {
        "district": district,
        "crop": crop,
        "season": season,
        "soil_type": soil_type,
        "irrigation": irrigation,
        "seed_variety": seed_variety,
        "area": float(area),
        "fertilizer": float(fertilizer),
        "pesticide": float(pesticide),
        "year": int(year),
    }
    if submitted:
        st.session_state.use_weather = use_weather
        st.session_state.payload = payload
    return payload


def render_results(res: Dict[str, Any], payload: Dict[str, Any], lang: str, label: str):
    conf_low, conf_high = res.get("confidence", [None, None])
    pred_y = float(res.get("predicted_yield", 0))
    prod_t = float(res.get("predicted_production_tonnes", pred_y * float(payload.get("area", 1.0))))

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([0.38, 0.32, 0.30])
    with c1:
        st.markdown(f"<div class='big-number'>{pred_y:.2f} t/ha</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='sub-number'>{t('prediction', lang)} — {label}</div>", unsafe_allow_html=True)
    with c2:
        st.metric(t("confidence", lang), f"{conf_low:.2f} – {conf_high:.2f} t/ha" if conf_low is not None else "–")
    with c3:
        st.metric(t("production_t", lang), f"{prod_t:.2f} t")
    st.markdown("</div>", unsafe_allow_html=True)

    # Recommendations
    st.subheader(t("recs", lang))
    recs = (res.get("recommendations") or [])[:3]
    if not recs:
        st.info("No recommendations available for this configuration.")
    else:
        for i, rec in enumerate(recs, 1):
            with st.container():
                st.markdown("<div class='rec-card'>", unsafe_allow_html=True)
                st.markdown(f"**{i}. {rec.get('text','')}**")
                cc1, cc2, cc3, cc4 = st.columns(4)
                with cc1:
                    st.metric("Gain %", f"{rec.get('expected_pct_gain',0):.1f}%")
                with cc2:
                    st.metric("Abs gain (t/ha)", f"{rec.get('expected_abs_gain_t_ha',0):.2f}")
                with cc3:
                    st.metric("Cost (₹)", f"{rec.get('cost_estimate_rs',0):,.0f}")
                with cc4:
                    st.metric("Effort/Conf", f"{rec.get('effort','-')}/{rec.get('confidence','-')}")
                st.caption(rec.get("rationale", ""))
                if st.button(f"{t('apply_in_sim', lang)} #{i}"):
                    st.session_state.simulation_note = rec.get("text", "Applied")
                st.markdown("</div>", unsafe_allow_html=True)


def plot_comparison(baseline: Dict[str, Any], scenario: Dict[str, Any], lang: str):
    by = float(baseline.get("predicted_yield", 0))
    sy = float(scenario.get("predicted_yield", 0))
    fig = go.Figure()
    fig.add_bar(name=t("baseline", lang), x=[t("yield_tha", lang)], y=[by])
    fig.add_bar(name=t("current", lang), x=[t("yield_tha", lang)], y=[sy])
    fig.update_layout(barmode="group", height=300, margin=dict(l=10, r=10, t=30, b=20))
    st.plotly_chart(fig, use_container_width=True)

    # Production summary table
    df = pd.DataFrame({
        "": [t("baseline", lang), t("current", lang), t("prod_change", lang)],
        "Yield (t/ha)": [by, sy, sy - by],
    })
    st.dataframe(df, hide_index=True, use_container_width=True)


def alternative_crops_section(payload: Dict[str, Any], baseline: Dict[str, Any], lang: str):
    by = float(baseline.get("predicted_yield", 0))
    if by >= 2.0:
        return
    st.markdown(f"#### {t('alt_crops', lang)}")
    candidates = [c for c in ["Maize", "Pulses", "Oilseeds"] if c != payload.get("crop")]

    rows = []
    for c in candidates:
        test_payload = dict(payload)
        test_payload["crop"] = c
        res = call_api_or_mock(test_payload, lang)
        y = float(res.get("predicted_yield", 0))
        imp = ((y - by) / by * 100.0) if by > 0 else 0
        rationale = {
            "Maize": "Maize performs better under low rainfall in this soil.",
            "Pulses": "Pulses are resilient under rainfed conditions.",
            "Oilseeds": "Oilseeds adapt well to sandy/loam soils with moderate inputs.",
        }.get(c, "")
        rows.append({"Crop": c, "Predicted Yield (t/ha)": round(y, 2), "% Improvement": round(imp, 1), "Why": rationale})

    if rows:
        rows = sorted(rows, key=lambda r: r["Predicted Yield (t/ha)"], reverse=True)
        with st.expander(t("alt_crops", lang), expanded=True):
            st.table(pd.DataFrame(rows))


def diagnostics_section(lang: str):
    with st.expander(t("diag", lang)):
        st.write("Model metrics (placeholder):")
        metrics = pd.DataFrame({"Metric": ["MAE", "RMSE", "R²"], "Value": [0.28, 0.45, 0.81]})
        st.table(metrics)
        shap_path = os.path.join("outputs", "shap_summary.png")
        if os.path.exists(shap_path):
            if st.button(t("show_shap", lang)):
                st.image(shap_path, caption="SHAP Summary")
        else:
            st.caption("SHAP summary image not found.")


def download_section(baseline_payload: Dict[str, Any], baseline: Dict[str, Any], scenario: Dict[str, Any] | None, lang: str):
    base_row = {f"input_{k}": v for k, v in baseline_payload.items()}
    base_row.update({
        "baseline_yield_t_ha": baseline.get("predicted_yield", ""),
        "baseline_conf_low": (baseline.get("confidence", [None, None])[0]),
        "baseline_conf_high": (baseline.get("confidence", [None, None])[1]),
        "baseline_production_t": baseline.get("predicted_production_tonnes", ""),
    })
    if scenario:
        base_row.update({
            "scenario_yield_t_ha": scenario.get("predicted_yield", ""),
            "scenario_production_t": scenario.get("predicted_production_tonnes", ""),
        })
    df = pd.DataFrame([base_row])
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(t("download", lang), data=csv_bytes, file_name="yield_prediction_summary.csv", mime="text/csv")


def copy_to_clipboard(text: str):
    import streamlit.components.v1 as components
    components.html(
        f"""
        <script>
          const el = document.createElement('textarea');
          el.value = `{text.replace('`','\\`')}`;
          document.body.appendChild(el);
          el.select();
          document.execCommand('copy');
          document.body.removeChild(el);
        </script>
        <div>Copied</div>
        """,
        height=0,
    )


# ------------------------------------
# Main
# ------------------------------------
def main():
    st.set_page_config(page_title="Crop Yield Prediction", page_icon="🌾", layout="wide")
    if "language" not in st.session_state:
        st.session_state.language = "en"
    lang = st.session_state.language

    header(lang)

    left, right = st.columns([0.46, 0.54])
    with left:
        payload = input_form(lang)

    # After Predict
    if st.session_state.get("payload"):
        payload = st.session_state.payload
        baseline = call_api_or_mock(payload, lang)
        st.session_state.baseline = baseline
        render_results(baseline, payload, lang, t("baseline", lang))

        # What-if panel
        with st.expander(t("what_if", lang), expanded=True):
            c1, c2, c3 = st.columns([0.4, 0.3, 0.3])
            with c1:
                fert_pct = st.slider(t("fert_adj", lang), -20, 20, 0, 5)
                adj_payload = dict(payload)
                adj_payload["fertilizer"] = max(0.0, payload["fertilizer"] * (1 + fert_pct / 100.0))
                scenario = call_api_or_mock(adj_payload, lang) if fert_pct != 0 else baseline
                st.session_state.scenario = scenario if fert_pct != 0 else baseline
            with c2:
                alt_irr = st.selectbox(t("sim_irrig", lang), IRRIGATION_METHODS, index=IRRIGATION_METHODS.index(payload["irrigation"]))
                if st.button(t("simulate", lang) + " (Irrigation)"):
                    irr_payload = dict(payload)
                    irr_payload["irrigation"] = alt_irr
                    st.session_state.scenario = call_api_or_mock(irr_payload, lang)
            with c3:
                crop_opts = [c for c in CROPS if c != payload["crop"]][:2]
                alt_crop = st.selectbox(t("sim_crop", lang), crop_opts)
                if st.button(t("simulate", lang) + " (Crop)"):
                    crop_payload = dict(payload)
                    crop_payload["crop"] = alt_crop
                    st.session_state.scenario = call_api_or_mock(crop_payload, lang)

        # Scenario comparison
        with right:
            scenario = st.session_state.get("scenario", baseline)
            plot_comparison(baseline, scenario, lang)

        # Alternative crops if baseline is low
        alternative_crops_section(payload, baseline, lang)

        # Diagnostics & downloads
        diagnostics_section(lang)
        download_section(payload, baseline, st.session_state.get("scenario"), lang)

        # Copy recommendation buttons
        recs = (baseline or {}).get("recommendations", [])
        if recs:
            col = st.columns(min(3, len(recs)))
            for i, rec in enumerate(recs[:3]):
                with col[i]:
                    if st.button(t("copy_rec", lang) + f" #{i+1}"):
                        copy_to_clipboard(rec.get("text", ""))

    st.markdown("<div class='footer'>Built with Streamlit • API: /predict • Demo-ready</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()

"""
Streamlit frontend (single-file) for AI-Powered Crop Yield Prediction and Optimization

Hackathon-ready UI that talks to a local FastAPI backend at http://127.0.0.1:8000/predict
and gracefully falls back to a local mock when the backend is unavailable.

Run:
    streamlit run frontend/app.py
"""

# from __future__ import annotations  # Duplicate; keep only the one at file top

import os
import time
import json
import math
from typing import Any, Dict, List, Tuple

import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ------------------------------
# Configuration
# ------------------------------
API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")
PREDICT_ENDPOINT = f"{API_BASE_URL}/predict"


# ------------------------------
# Translations (English, Odia)
# ------------------------------
translations: Dict[str, Dict[str, str]] = {
    "en": {
        "title": "AI-Powered Crop Yield Prediction",
        "subtitle": "Get accurate yield predictions and actionable optimization recommendations",
        "language": "Language",
        "left_panel": "Farm Inputs",
        "district": "District",
        "crop": "Crop",
        "season": "Season",
        "soil_type": "Soil Type",
        "irrigation": "Irrigation",
        "seed_variety": "Seed Variety",
        "area": "Area (ha)",
        "fertilizer": "Fertilizer (kg)",
        "pesticide": "Pesticide (kg)",
        "year": "Year",
        "use_weather": "Use local weather (from API)",
        "predict": "Predict",
        "reset": "Reset",
        "examples": "Example scenarios",
        "coastal": "Coastal irrigated farm",
        "plateau": "Plateau irrigated wheat",
        "rainfed": "Rainfed pulses",
        "what_if": "What-If Analysis",
        "fert_adj": "Fertilizer adjustment (%)",
        "sim_irrig": "Simulate irrigation change",
        "sim_crop": "Simulate crop change",
        "simulate": "Simulate",
        "prediction": "Prediction",
        "yield_tha": "Yield (t/ha)",
        "confidence": "Confidence",
        "production_t": "Production (t)",
        "recs": "Optimization Recommendations",
        "apply_in_sim": "Apply in simulation",
        "viz": "Scenario Comparison",
        "baseline": "Baseline",
        "current": "Current Scenario",
        "prod_change": "Production Change",
        "alt_crops": "Alternative Crops for Better Productivity",
        "diag": "Explainability & Diagnostics",
        "show_shap": "Show SHAP summary (if available)",
        "download": "Download CSV Summary",
        "copy_rec": "Copy recommendation",
        "error": "Error contacting backend, using mock results.",
        "ok": "Success",
    },
    "or": {
        "title": "AI ଆଧାରିତ ଫସଲ ଉତ୍ପାଦନ ଭବିଷ୍ୟତବାଣୀ",
        "subtitle": "ସଠିକ୍ ଭବିଷ୍ୟତବାଣୀ ଏବଂ ଉନ୍ନତି ପାଇଁ ସୁପାରିଶ",
        "language": "ଭାଷା",
        "left_panel": "କୃଷି ତଥ୍ୟ",
        "district": "ଜିଲ୍ଲା",
        "crop": "ଫସଲ",
        "season": "ଋତୁ",
        "soil_type": "ମାଟି ପ୍ରକାର",
        "irrigation": "ଜଳସେଚନ",
        "seed_variety": "ବୀଜ ପ୍ରଜାତି",
        "area": "କ୍ଷେତ୍ରଫଳ (ହେକ୍ଟର)",
        "fertilizer": "ସାର (କି.ଗ୍ରାମ)",
        "pesticide": "କୀଟନାଶକ (କି.ଗ୍ରାମ)",
        "year": "ବର୍ଷ",
        "use_weather": "ସ୍ଥାନୀୟ ଆବହାବାନି (API)",
        "predict": "ଭବିଷ୍ୟତବାଣୀ",
        "reset": "ରିସେଟ୍",
        "examples": "ଉଦାହରଣ ପରିସ୍ଥିତି",
        "coastal": "ସମୁଦ୍ରତଟ ସିಂಚିତ ଖେତ୍ର",
        "plateau": "ପ୍ଲାଟିଉ ଗହମ୍ ସିಂಚିତ",
        "rainfed": "ବର୍ଷାପୋଷିତ ପଲ୍ସେସ୍",
        "what_if": "ଯଦି-ତେବେ ବିଶ୍ଳେଷଣ",
        "fert_adj": "ସାର ପରିବର୍ତ୍ତନ (%)",
        "sim_irrig": "ସିಂಚାଇ ପରିବର୍ତ୍ତନ ସିମ୍ୟୁଲେସନ୍",
        "sim_crop": "ବିକଳ୍ପ ଫସଲ ସିମ୍ୟୁଲେସନ୍",
        "simulate": "ସିମ୍ୟୁଲେଟ୍",
        "prediction": "ପରିଣାମ",
        "yield_tha": "ଉତ୍ପାଦନ (ଟନ୍/ହେକ୍ଟର)",
        "confidence": "ଆତ୍ମବିଶ୍ୱାସ",
        "production_t": "ମୋଟ ଉତ୍ପାଦନ (ଟନ୍)",
        "recs": "ଉନ୍ନତି ସୁପାରିଶ",
        "apply_in_sim": "ସିମ୍ୟୁଲେସନ୍ ରେ ଲାଗୁ",
        "viz": "ପରିସ୍ଥିତି ତୁଳନା",
        "baseline": "ମୂଳ",
        "current": "ବର୍ତ୍ତମାନ",
        "prod_change": "ଉତ୍ପାଦନ ପରିବର୍ତ୍ତନ",
        "alt_crops": "ଉଚ୍ଚ ଉତ୍ପାଦନ ପାଇଁ ବିକଳ୍ପ ଫସଲ",
        "diag": "ବ୍ୟାଖ୍ୟା ଓ ଡାଏଗ୍ନୋଷ୍ଟିକ୍ସ",
        "show_shap": "SHAP ସମାରୋହ ଦେଖାନ୍ତୁ",
        "download": "CSV ଡାଉନଲୋଡ୍",
        "copy_rec": "ସୁପାରିଶ କପି",
        "error": "ବ୍ୟାକେଣ୍ଡ ଉପଲବ୍ଧ ନୁହେଁ, ମକ୍ ପରିଣାମ ଦେଖାଯାଉଛି।",
        "ok": "ସଫଳ",
    },
}


# ------------------------------
# Styling
# ------------------------------
CUSTOM_CSS = """
<style>
.main > div { padding-top: 0rem; }
.big-number { font-size: 44px; font-weight: 800; margin-bottom: 0; }
.sub-number { color: #94a3b8; margin-top: -8px; }
.card { background: #0f172a; padding: 18px 18px 14px 18px; border-radius: 12px; border: 1px solid #1e293b; }
.rec-card { background: #0b1220; padding: 14px; border-radius: 10px; border: 1px solid #1e293b; }
.muted { color: #94a3b8; }
div.block-container { padding-top: 1.2rem; }
button[data-baseweb="button"] { border-radius: 8px; }
</style>
"""


# ------------------------------
# Helpers: i18n and UX
# ------------------------------
def t(key: str, lang: str) -> str:
    return translations.get(lang, translations["en"]).get(key, key)


def toast_success(msg: str):
    st.toast(msg, icon="✅")


def toast_error(msg: str):
    st.toast(msg, icon="❌")


# ------------------------------
# Mock prediction (fallback)
# ------------------------------
def mock_predict(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Generate plausible mock results when backend isn't reachable.

    Yield baseline by crop; modify with fertilizer intensity and irrigation.
    """
    rng = np.random.default_rng(abs(hash(json.dumps(payload, sort_keys=True))) % (2**32))

    crop_base = {
        "Rice": 3.5,
        "Wheat": 3.0,
        "Maize": 3.2,
        "Pulses": 1.5,
        "Oilseeds": 1.8,
        "Sugarcane": 6.0,
    }
    irrigation_bonus = {"Flood": 0.0, "Sprinkler": 0.2, "Drip": 0.35}

    crop = payload.get("crop", "Rice")
    area = float(payload.get("area", 2.0))
    fert = float(payload.get("fertilizer", 150.0))
    irr = payload.get("irrigation", "Flood")

    base = crop_base.get(crop, 2.5)
    fert_factor = np.clip((fert / 150.0) - 1.0, -0.3, 0.4)  # -30% to +40%
    irr_factor = irrigation_bonus.get(irr, 0.0)
    noise = rng.normal(0, 0.08)
    pred_yield = max(0.6, base * (1 + fert_factor + irr_factor + noise))

    # Confidence
    spread = max(0.2, pred_yield * 0.15)
    conf_low = max(0.2, pred_yield - spread)
    conf_high = pred_yield + spread

    pred_prod_t = pred_yield * area

    rec_pool = [
        {
            "text": "Increase fertilizer by 10%",
            "expected_pct_gain": 6.5,
            "expected_abs_gain_t_ha": round(pred_yield * 0.065, 2),
            "cost_estimate_rs": 1200,
            "effort": "Low",
            "confidence": "Medium",
            "rationale": "Typically improves nutrient availability without exceeding safe limits.",
        },
        {
            "text": "Switch to drip irrigation",
            "expected_pct_gain": 9.0,
            "expected_abs_gain_t_ha": round(pred_yield * 0.09, 2),
            "cost_estimate_rs": 15000,
            "effort": "High",
            "confidence": "Medium",
            "rationale": "Better water-use efficiency and reduced losses.",
        },
        {
            "text": "Adopt HYV seeds",
            "expected_pct_gain": 4.2,
            "expected_abs_gain_t_ha": round(pred_yield * 0.042, 2),
            "cost_estimate_rs": 800,
            "effort": "Low",
            "confidence": "High",
            "rationale": "HYV seeds are optimized for local conditions.",
        },
        {
            "text": "Balanced NPK application",
            "expected_pct_gain": 5.0,
            "expected_abs_gain_t_ha": round(pred_yield * 0.05, 2),
            "cost_estimate_rs": 1400,
            "effort": "Medium",
            "confidence": "Medium",
            "rationale": "Corrects nutrient imbalance improving plant vigor.",
        },
    ]
    rng.shuffle(rec_pool)
    recommendations = rec_pool[:3]

    return {
        "predicted_yield": float(round(pred_yield, 3)),
        "confidence": [float(round(conf_low, 3)), float(round(conf_high, 3))],
        "predicted_production_tonnes": float(round(pred_prod_t, 3)),
        "recommendations": recommendations,
    }


def call_api_or_mock(payload: Dict[str, Any], lang: str) -> Dict[str, Any]:
    """Call backend /predict; on failure adapt to mock output.

    Also handles minor response-schema differences.
    """
    try:
        with st.spinner("Contacting API..."):
            resp = requests.post(PREDICT_ENDPOINT, json=payload, timeout=20)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        toast_error(t("error", lang))
        data = mock_predict(payload)

    # Normalize format
    if "confidence" not in data:
        low = data.get("confidence_low")
        high = data.get("confidence_high")
        if low is not None and high is not None:
            data["confidence"] = [low, high]
        else:
            y = float(data.get("predicted_yield", 2.5))
            data["confidence"] = [max(0.2, y - 0.3), y + 0.3]

    if "predicted_production_tonnes" not in data:
        area = float(payload.get("area", 1.0))
        y = float(data.get("predicted_yield", 0))
        data["predicted_production_tonnes"] = y * area

    # Adapt recommendations if using alt schema
    recs = data.get("recommendations", []) or []
    norm_recs: List[Dict[str, Any]] = []
    for r in recs:
        norm_recs.append({
            "text": r.get("text", r.get("type", "Recommendation")),
            "expected_pct_gain": r.get("expected_pct_gain", r.get("gain", 5.0)),
            "expected_abs_gain_t_ha": r.get("expected_abs_gain_t_ha", 0.1),
            "cost_estimate_rs": r.get("cost_estimate_rs", 1000.0),
            "effort": r.get("effort", "Medium"),
            "confidence": r.get("confidence", "Medium"),
            "rationale": r.get("rationale", ""),
        })
    data["recommendations"] = norm_recs[:3]
    return data


# ------------------------------
# UI Utilities
# ------------------------------
DISTRICTS = ["Cuttack", "Puri", "Bhubaneswar", "Sambalpur", "Balasore"]
CROPS = ["Rice", "Wheat", "Maize", "Pulses", "Oilseeds", "Sugarcane"]
SEASONS = ["Kharif", "Rabi", "Annual"]
SOIL_TYPES = ["Clay", "Loam", "Sandy"]
IRRIGATION_METHODS = ["Flood", "Sprinkler", "Drip"]
SEED_VARIETIES = ["HYV", "Traditional"]


def header(lang: str):
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    c1, c2 = st.columns([0.75, 0.25])
    with c1:
        st.markdown(f"### 🌾 {t('title', lang)}")
        st.caption(t("subtitle", lang))
    with c2:
        lang_sel = st.selectbox(t("language", lang), ["en", "or"], index=0 if lang == "en" else 1, key="lang_sel")
        if lang_sel != lang:
            st.session_state.language = lang_sel
            st.rerun()


def input_form(lang: str) -> Dict[str, Any]:
    st.subheader(t("left_panel", lang))
    with st.form("inputs"):
        c1, c2 = st.columns(2)
        with c1:
            district = st.selectbox(t("district", lang), DISTRICTS, index=0)
            crop = st.selectbox(t("crop", lang), CROPS, index=0)
            season = st.selectbox(t("season", lang), SEASONS, index=0)
            soil_type = st.selectbox(t("soil_type", lang), SOIL_TYPES, index=0)
            irrigation = st.selectbox(t("irrigation", lang), IRRIGATION_METHODS, index=0)
        with c2:
            seed_variety = st.selectbox(t("seed_variety", lang), SEED_VARIETIES, index=0)
            area = st.number_input(t("area", lang), min_value=0.1, max_value=500.0, value=2.0, step=0.1)
            fertilizer = st.number_input(t("fertilizer", lang), min_value=0.0, max_value=2000.0, value=150.0, step=5.0)
            pesticide = st.number_input(t("pesticide", lang), min_value=0.0, max_value=200.0, value=25.0, step=1.0)
            year = st.number_input(t("year", lang), min_value=2015, max_value=2035, value=2023, step=1)

        use_weather = st.toggle(t("use_weather", lang), value=True)

        ex = st.selectbox(t("examples", lang), ["-", t("coastal", lang), t("plateau", lang), t("rainfed", lang)])
        if ex != "-":
            if ex == t("coastal", lang):
                district, crop, season, soil_type, irrigation, seed_variety, area, fertilizer, pesticide, year = (
                    "Puri", "Rice", "Kharif", "Loam", "Flood", "HYV", 3.0, 160.0, 20.0, 2023
                )
            elif ex == t("plateau", lang):
                district, crop, season, soil_type, irrigation, seed_variety, area, fertilizer, pesticide, year = (
                    "Sambalpur", "Wheat", "Rabi", "Clay", "Sprinkler", "HYV", 2.5, 140.0, 18.0, 2023
                )
            else:
                district, crop, season, soil_type, irrigation, seed_variety, area, fertilizer, pesticide, year = (
                    "Balasore", "Pulses", "Kharif", "Sandy", "Flood", "Traditional", 2.0, 110.0, 10.0, 2023
                )

        submitted = st.form_submit_button(t("predict", lang), type="primary")
        reset = st.form_submit_button(t("reset", lang))

    if reset:
        st.session_state.pop("baseline", None)
        st.session_state.pop("scenario", None)
        st.session_state.pop("alt_crops", None)
        st.rerun()

    payload = {
        "district": district,
        "crop": crop,
        "season": season,
        "soil_type": soil_type,
        "irrigation": irrigation,
        "seed_variety": seed_variety,
        "area": float(area),
        "fertilizer": float(fertilizer),
        "pesticide": float(pesticide),
        "year": int(year),
    }
    if submitted:
        st.session_state.use_weather = use_weather
        st.session_state.payload = payload
    return payload


def simulate_and_render(payload: Dict[str, Any], lang: str, label: str) -> Dict[str, Any]:
    res = call_api_or_mock(payload, lang)
    render_results(res, payload, lang, label)
    return res


def render_results(res: Dict[str, Any], payload: Dict[str, Any], lang: str, label: str):
    conf_low, conf_high = res.get("confidence", [None, None])
    pred_y = float(res.get("predicted_yield", 0))
    prod_t = float(res.get("predicted_production_tonnes", pred_y * float(payload.get("area", 1.0))))

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([0.38, 0.32, 0.30])
    with c1:
        st.markdown(f"<div class='big-number'>{pred_y:.2f} t/ha</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='sub-number'>{t('prediction', lang)} — {label}</div>", unsafe_allow_html=True)
    with c2:
        st.metric(t("confidence", lang), f"{conf_low:.2f} – {conf_high:.2f} t/ha" if conf_low is not None else "–")
    with c3:
        st.metric(t("production_t", lang), f"{prod_t:.2f} t")
    st.markdown("</div>", unsafe_allow_html=True)

    # Recommendations
    st.subheader(t("recs", lang))
    recs = res.get("recommendations", [])[:3]
    if not recs:
        st.info("No recommendations available for this configuration.")
    else:
        for i, rec in enumerate(recs, 1):
            with st.container(border=True):
                st.markdown(f"**{i}. {rec.get('text','')}**")
                cc1, cc2, cc3, cc4 = st.columns(4)
                with cc1:
                    st.metric("Gain %", f"{rec.get('expected_pct_gain',0):.1f}%")
                with cc2:
                    st.metric("Abs gain (t/ha)", f"{rec.get('expected_abs_gain_t_ha',0):.2f}")
                with cc3:
                    st.metric("Cost (₹)", f"{rec.get('cost_estimate_rs',0):,.0f}")
                with cc4:
                    st.metric("Effort/Conf", f"{rec.get('effort','-')}/{rec.get('confidence','-')}")
                st.caption(rec.get("rationale", ""))
                if st.button(f"{t('apply_in_sim', lang)} #{i}", key=f"apply_{label}_{i}"):
                    st.session_state.simulation_note = rec.get("text", "Applied")


def plot_comparison(baseline: Dict[str, Any], scenario: Dict[str, Any], lang: str):
    by = baseline.get("predicted_yield", 0)
    sy = scenario.get("predicted_yield", 0)
    fig = go.Figure()
    fig.add_bar(name=t("baseline", lang), x=[t("yield_tha", lang)], y=[by])
    fig.add_bar(name=t("current", lang), x=[t("yield_tha", lang)], y=[sy])
    fig.update_layout(barmode="group", height=300, margin=dict(l=10, r=10, t=30, b=20))
    st.plotly_chart(fig, use_container_width=True)

    # Production summary table
    df = pd.DataFrame(
        {
            "": [t("baseline", lang), t("current", lang), t("prod_change", lang)],
            "Yield (t/ha)": [by, sy, sy - by],
        }
    )
    st.dataframe(df, hide_index=True, use_container_width=True)


def alternative_crops_suggestion(payload: Dict[str, Any], baseline: Dict[str, Any], lang: str):
    by = float(baseline.get("predicted_yield", 0))
    if by >= 2.0:
        return
    st.markdown(f"#### {t('alt_crops', lang)}")
    candidates = [c for c in ["Maize", "Pulses", "Oilseeds"] if c != payload.get("crop")]

    rows = []
    for c in candidates:
        test_payload = dict(payload)
        test_payload["crop"] = c
        res = call_api_or_mock(test_payload, lang)
        y = float(res.get("predicted_yield", 0))
        imp = ((y - by) / by * 100.0) if by > 0 else 0
        rationale = {
            "Maize": "Maize performs better under low rainfall in this soil.",
            "Pulses": "Pulses are resilient under rainfed conditions.",
            "Oilseeds": "Oilseeds adapt well to sandy/loam soils with moderate inputs.",
        }.get(c, "")
        rows.append({"Crop": c, "Predicted Yield (t/ha)": round(y, 2), "% Improvement": round(imp, 1), "Why": rationale})

    if rows:
        rows = sorted(rows, key=lambda r: r["Predicted Yield (t/ha)"], reverse=True)
        with st.expander(t("alt_crops", lang), expanded=True):
            st.table(pd.DataFrame(rows))


def diagnostics_section(lang: str):
    with st.expander(t("diag", lang)):
        st.write("Model metrics (placeholder):")
        metrics = pd.DataFrame(
            {
                "Metric": ["MAE", "RMSE", "R²"],
                "Value": [0.28, 0.45, 0.81],
            }
        )
        st.table(metrics)
        shap_path = os.path.join("outputs", "shap_summary.png")
        if os.path.exists(shap_path):
            if st.button(t("show_shap", lang)):
                st.image(shap_path, caption="SHAP Summary")
        else:
            st.caption("SHAP summary image not found.")


def download_section(baseline_payload: Dict[str, Any], baseline: Dict[str, Any], scenario: Dict[str, Any] | None, lang: str):
    # Build CSV summary
    base_row = {f"input_{k}": v for k, v in baseline_payload.items()}
    base_row.update({
        "baseline_yield_t_ha": baseline.get("predicted_yield", ""),
        "baseline_conf_low": baseline.get("confidence", [None, None])[0],
        "baseline_conf_high": baseline.get("confidence", [None, None])[1],
        "baseline_production_t": baseline.get("predicted_production_tonnes", ""),
    })
    if scenario:
        base_row.update({
            "scenario_yield_t_ha": scenario.get("predicted_yield", ""),
            "scenario_production_t": scenario.get("predicted_production_tonnes", ""),
        })
    df = pd.DataFrame([base_row])
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(t("download", lang), data=csv_bytes, file_name="yield_prediction_summary.csv", mime="text/csv")


def copy_to_clipboard(text: str):
    import streamlit.components.v1 as components
    # Small JS to copy to clipboard
    components.html(
        f"""
        <script>
        const el = document.createElement('textarea');
        el.value = `{text.replace('`', '\\`')}`;
        document.body.appendChild(el);
        el.select();
        document.execCommand('copy');
        document.body.removeChild(el);
        </script>
        <div>Copied</div>
        """,
        height=0,
    )


def main():
    st.set_page_config(page_title="Crop Yield Prediction", page_icon="🌾", layout="wide")
    if "language" not in st.session_state:
        st.session_state.language = "en"
    lang = st.session_state.language

    header(lang)

    left, right = st.columns([0.46, 0.54])
    with left:
        payload = input_form(lang)

    # Actions after Predict submitted
    if st.session_state.get("payload"):
        payload = st.session_state.payload
        # Baseline call
        baseline = simulate_and_render(payload, lang, t("baseline", lang))
        st.session_state.baseline = baseline

        # What-if controls
        with st.expander(t("what_if", lang), expanded=True):
            c1, c2, c3 = st.columns([0.4, 0.3, 0.3])
            with c1:
                fert_pct = st.slider(t("fert_adj", lang), -20, 20, 0, 5)
                adj_payload = dict(payload)
                adj_payload["fertilizer"] = max(0.0, payload["fertilizer"] * (1 + fert_pct / 100.0))
                scenario = simulate_and_render(adj_payload, lang, t("current", lang)) if fert_pct != 0 else baseline
                st.session_state.scenario = scenario if fert_pct != 0 else baseline
            with c2:
                alt_irr = st.selectbox(t("sim_irrig", lang), IRRIGATION_METHODS, index=IRRIGATION_METHODS.index(payload["irrigation"]))
                if st.button(t("simulate", lang) + " (Irrigation)"):
                    irr_payload = dict(payload)
                    irr_payload["irrigation"] = alt_irr
                    scenario = simulate_and_render(irr_payload, lang, t("current", lang))
                    st.session_state.scenario = scenario
            with c3:
                crop_opts = [c for c in CROPS if c != payload["crop"]][:2]
                alt_crop = st.selectbox(t("sim_crop", lang), crop_opts)
                if st.button(t("simulate", lang) + " (Crop)"):
                    crop_payload = dict(payload)
                    crop_payload["crop"] = alt_crop
                    scenario = simulate_and_render(crop_payload, lang, t("current", lang))
                    st.session_state.scenario = scenario

        # Scenario comparison
        with right:
            if "scenario" in st.session_state and st.session_state.scenario:
                plot_comparison(st.session_state.baseline, st.session_state.scenario, lang)

        # Alternative crop suggestions if low baseline
        alternative_crops_suggestion(payload, baseline, lang)

        # Diagnostics & downloads
        diagnostics_section(lang)
        download_section(payload, baseline, st.session_state.get("scenario"), lang)

        # Copy recommendation buttons
        recs = (st.session_state.baseline or {}).get("recommendations", [])
        if recs:
            col = st.columns(len(recs))
            for i, rec in enumerate(recs[:3]):
                with col[i]:
                    if st.button(t("copy_rec", lang) + f" #{i+1}"):
                        copy_to_clipboard(rec.get("text", ""))


if __name__ == "__main__":
    main()

"""
Streamlit frontend for AI-Powered Crop Yield Prediction.

This module provides a user-friendly interface for farmers to input their
farm data and get yield predictions with optimization recommendations.
Supports both English and Odia languages.
"""

import streamlit as st
import os
import requests
import json
import pandas as pd
from typing import Dict, Any, List
import plotly.express as px
import plotly.graph_objects as go


# Language translations
TRANSLATIONS = {
    'en': {
        'title': 'AI-Powered Crop Yield Prediction',
        'subtitle': 'Get accurate yield predictions and optimization recommendations for your farm',
        'language': 'Language',
        'district': 'District',
        'crop': 'Crop',
        'season': 'Season',
        'area': 'Area (hectares)',
        'irrigation': 'Irrigation Method',
        'fertilizer': 'Fertilizer (kg)',
        'pesticide': 'Pesticide (kg)',
        'year': 'Year',
        'predict': 'Predict Yield',
        'predicted_yield': 'Predicted Yield',
        'confidence': 'Confidence Range',
        'recommendations': 'Optimization Recommendations',
        'what_if': 'What-If Analysis',
        'fertilizer_adjustment': 'Fertilizer Adjustment (%)',
        'update_prediction': 'Update Prediction',
        'yield_unit': 't/ha',
        'loading': 'Loading...',
        'error': 'Error',
        'success': 'Success',
        'no_recommendations': 'No specific recommendations available for this configuration.',
        'recommendation_text': 'Recommendation',
        'expected_gain': 'Expected Gain',
        'rationale': 'Rationale'
    },
    'odia': {
        'title': 'କୃଷି ଫସଲ ଉତ୍ପାଦନ ଭବିଷ୍ୟତବାଣୀ (AI ଚାଳିତ)',
        'subtitle': 'ଆପଣଙ୍କ କ୍ଷେତ୍ର ପାଇଁ ସଠିକ୍ ଫସଲ ଉତ୍ପାଦନ ଭବିଷ୍ୟତବାଣୀ ଏବଂ ଅପ୍ଟିମାଇଜେସନ୍ ସୁପାରିଶ ପାଆନ୍ତୁ',
        'language': 'ଭାଷା',
        'district': 'ଜିଲ୍ଲା',
        'crop': 'ଫସଲ',
        'season': 'ଋତୁ',
        'area': 'କ୍ଷେତ୍ର (ହେକ୍ଟର)',
        'irrigation': 'ଜଳସେଚନ ପଦ୍ଧତି',
        'fertilizer': 'ସାର (କିଲୋଗ୍ରାମ)',
        'pesticide': 'କୀଟନାଶକ (କିଲୋଗ୍ରାମ)',
        'year': 'ବର୍ଷ',
        'predict': 'ଫସଲ ଉତ୍ପାଦନ ଭବିଷ୍ୟତବାଣୀ',
        'predicted_yield': 'ଭବିଷ୍ୟତ ଫସଲ ଉତ୍ପାଦନ',
        'confidence': 'ଆତ୍ମବିଶ୍ୱାସ ପରିସର',
        'recommendations': 'ଅପ୍ଟିମାଇଜେସନ୍ ସୁପାରିଶ',
        'what_if': 'କଣ ହେବ ଯଦି ବିଶ୍ଳେଷଣ',
        'fertilizer_adjustment': 'ସାର ପରିବର୍ତ୍ତନ (%)',
        'update_prediction': 'ଭବିଷ୍ୟତବାଣୀ ଅପଡେଟ୍ କରନ୍ତୁ',
        'yield_unit': 'ଟନ୍/ହେକ୍ଟର',
        'loading': 'ଲୋଡ୍ ହେଉଛି...',
        'error': 'ତ୍ରୁଟି',
        'success': 'ସଫଳତା',
        'no_recommendations': 'ଏହି ବିନ୍ୟାସ ପାଇଁ କୌଣସି ନିର୍ଦ୍ଦିଷ୍ଟ ସୁପାରିଶ ଉପଲବ୍ଧ ନାହିଁ।',
        'recommendation_text': 'ସୁପାରିଶ',
        'expected_gain': 'ଆଶାକରାଯାଉଥିବା ଲାଭ',
        'rationale': 'ଯୁକ୍ତି'
    }
}

# Available options
DISTRICTS = ['Cuttack', 'Puri', 'Bhubaneswar']
CROPS = ['Rice', 'Wheat', 'Corn', 'Cotton', 'Sugarcane', 'Pulses', 'Oilseeds']
SEASONS = ['Kharif', 'Rabi', 'Annual']
IRRIGATION_METHODS = ['Flood', 'Sprinkler', 'Drip']
SOIL_TYPES = ['Clay', 'Sandy', 'Loam']
SEED_VARIETIES = ['HYV', 'Traditional']

# API configuration
# Allow override via environment variable; default to 127.0.0.1:8001 to avoid conflicts
API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8001")


def get_translation(key: str, language: str = 'en') -> str:
    """Get translation for a key in the specified language."""
    return TRANSLATIONS.get(language, TRANSLATIONS['en']).get(key, key)


def call_prediction_api(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Call the prediction API with input data."""
    try:
        response = requests.post(f"{API_BASE_URL}/predict", json=input_data, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        return None


def create_yield_chart(prediction_data: Dict[str, Any], language: str = 'en') -> go.Figure:
    """Create a yield prediction chart."""
    predicted_yield = prediction_data['predicted_yield']
    confidence_low = prediction_data['confidence_low']
    confidence_high = prediction_data['confidence_high']
    
    fig = go.Figure()
    
    # Add confidence interval
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[confidence_low, confidence_low],
        fill=None,
        mode='lines',
        line_color='rgba(0,100,80,0.2)',
        showlegend=False,
        hoverinfo='skip'
    ))
    
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[confidence_high, confidence_high],
        fill='tonexty',
        mode='lines',
        line_color='rgba(0,100,80,0.2)',
        name=get_translation('confidence', language),
        hoverinfo='skip'
    ))
    
    # Add predicted yield line
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[predicted_yield, predicted_yield],
        mode='lines',
        line=dict(color='red', width=3),
        name=f"{get_translation('predicted_yield', language)}: {predicted_yield:.2f} {get_translation('yield_unit', language)}"
    ))
    
    fig.update_layout(
        title=f"{get_translation('predicted_yield', language)} ({get_translation('yield_unit', language)})",
        xaxis=dict(showgrid=False, showticklabels=False),
        yaxis=dict(title=get_translation('yield_unit', language)),
        height=300,
        showlegend=True
    )
    
    return fig


def display_recommendations(recommendations: List[Dict[str, Any]], language: str = 'en'):
    """Display optimization recommendations."""
    if not recommendations:
        st.info(get_translation('no_recommendations', language))
        return
    
    st.subheader(get_translation('recommendations', language))
    
    for i, rec in enumerate(recommendations, 1):
        with st.expander(f"#{i} {rec.get('text', '')}"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric(
                    get_translation('expected_gain', language),
                    f"+{rec.get('expected_pct_gain', 0):.1f}%"
                )
            
            with col2:
                st.write(f"**{get_translation('rationale', language)}:**")
                st.write(rec.get('rationale', ''))


def main():
    """Main Streamlit application."""
    # Page configuration
    st.set_page_config(
        page_title="AI-Powered Crop Yield Prediction",
        page_icon="🌾",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize session state
    if 'language' not in st.session_state:
        st.session_state.language = 'en'
    if 'prediction_result' not in st.session_state:
        st.session_state.prediction_result = None
    
    # Sidebar for language selection
    with st.sidebar:
        st.title("🌾 " + get_translation('title', st.session_state.language))
        
        # Language selector
        language = st.selectbox(
            get_translation('language', st.session_state.language),
            ['en', 'odia'],
            index=0 if st.session_state.language == 'en' else 1,
            format_func=lambda x: 'English' if x == 'en' else 'ଓଡ଼ିଆ'
        )
        
        if language != st.session_state.language:
            st.session_state.language = language
            st.rerun()
        
        st.markdown("---")
        st.markdown(get_translation('subtitle', language))
    
    # Main content
    st.title("🌾 " + get_translation('title', language))
    st.markdown(get_translation('subtitle', language))
    
    # Create two columns for input form and results
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📝 " + get_translation('predict', language))
        
        # Input form
        with st.form("prediction_form"):
            district = st.selectbox(
                get_translation('district', language),
                DISTRICTS
            )
            
            crop = st.selectbox(
                get_translation('crop', language),
                CROPS
            )
            
            season = st.selectbox(
                get_translation('season', language),
                SEASONS
            )
            
            area = st.number_input(
                get_translation('area', language),
                min_value=0.1,
                max_value=100.0,
                value=2.0,
                step=0.1
            )
            
            irrigation = st.selectbox(
                get_translation('irrigation', language),
                IRRIGATION_METHODS
            )
            
            fertilizer = st.number_input(
                get_translation('fertilizer', language),
                min_value=0.0,
                max_value=1000.0,
                value=150.0,
                step=10.0
            )
            
            pesticide = st.number_input(
                get_translation('pesticide', language),
                min_value=0.0,
                max_value=100.0,
                value=25.0,
                step=5.0
            )
            
            year = st.number_input(
                get_translation('year', language),
                min_value=2020,
                max_value=2030,
                value=2023,
                step=1
            )
            
            submitted = st.form_submit_button(get_translation('predict', language))
            
            if submitted:
                # Prepare input data
                input_data = {
                    'district': district,
                    'crop': crop,
                    'season': season,
                    'area': area,
                    'irrigation': irrigation,
                    'fertilizer': fertilizer,
                    'pesticide': pesticide,
                    'year': year
                }
                
                # Show loading spinner
                with st.spinner(get_translation('loading', language)):
                    prediction_result = call_prediction_api(input_data)
                
                if prediction_result:
                    st.session_state.prediction_result = prediction_result
                    st.session_state.input_data = input_data
                    st.success(get_translation('success', language))
                else:
                    st.error(get_translation('error', language))
    
    with col2:
        if st.session_state.prediction_result:
            st.header("📊 " + get_translation('predicted_yield', language))
            
            # Display prediction results
            prediction_data = st.session_state.prediction_result
            
            # Create yield chart
            yield_chart = create_yield_chart(prediction_data, language)
            st.plotly_chart(yield_chart, use_container_width=True)
            
            # Display metrics
            col_metric1, col_metric2, col_metric3 = st.columns(3)
            
            with col_metric1:
                st.metric(
                    get_translation('predicted_yield', language),
                    f"{prediction_data['predicted_yield']:.2f} {get_translation('yield_unit', language)}"
                )
            
            with col_metric2:
                st.metric(
                    "Confidence Low",
                    f"{prediction_data['confidence_low']:.2f} {get_translation('yield_unit', language)}"
                )
            
            with col_metric3:
                st.metric(
                    "Confidence High",
                    f"{prediction_data['confidence_high']:.2f} {get_translation('yield_unit', language)}"
                )
            
            # Display weather data
            weather_data = prediction_data.get('weather_data', {})
            if weather_data:
                st.subheader("🌤️ Weather Data")
                col_w1, col_w2 = st.columns(2)
                
                with col_w1:
                    st.metric("Temperature", f"{weather_data.get('temperature', 0):.1f}°C")
                
                with col_w2:
                    st.metric("Rainfall", f"{weather_data.get('rainfall', 0):.0f} mm")
    
    # Recommendations section
    if st.session_state.prediction_result:
        st.markdown("---")
        recommendations = st.session_state.prediction_result.get('recommendations', [])
        display_recommendations(recommendations, language)
    
    # What-if analysis section
    if st.session_state.prediction_result:
        st.markdown("---")
        st.header("🔬 " + get_translation('what_if', language))
        
        col_whatif1, col_whatif2 = st.columns([1, 1])
        
        with col_whatif1:
            fertilizer_adjustment = st.slider(
                get_translation('fertilizer_adjustment', language),
                min_value=-20,
                max_value=20,
                value=0,
                step=5
            )
            
            if st.button(get_translation('update_prediction', language)):
                if st.session_state.input_data:
                    # Create modified input data
                    modified_input = st.session_state.input_data.copy()
                    modified_input['fertilizer'] = modified_input['fertilizer'] * (1 + fertilizer_adjustment / 100)
                    
                    # Get new prediction
                    with st.spinner(get_translation('loading', language)):
                        new_prediction = call_prediction_api(modified_input)
                    
                    if new_prediction:
                        st.session_state.whatif_result = new_prediction
        
        with col_whatif2:
            if 'whatif_result' in st.session_state:
                whatif_data = st.session_state.whatif_result
                
                st.subheader("Updated Prediction")
                
                # Calculate change
                original_yield = st.session_state.prediction_result['predicted_yield']
                new_yield = whatif_data['predicted_yield']
                change = new_yield - original_yield
                change_pct = (change / original_yield) * 100
                
                col_change1, col_change2 = st.columns(2)
                
                with col_change1:
                    st.metric(
                        "New Yield",
                        f"{new_yield:.2f} {get_translation('yield_unit', language)}"
                    )
                
                with col_change2:
                    st.metric(
                        "Change",
                        f"{change:+.2f} {get_translation('yield_unit', language)}",
                        f"{change_pct:+.1f}%"
                    )
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: gray;'>
            AI-Powered Crop Yield Prediction System | Built with Streamlit & FastAPI
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()


