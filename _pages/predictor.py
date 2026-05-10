"""_pages/predictor.py — Live Prediction with user-friendly inputs + Anomaly Detection"""
import streamlit as st
import pandas as pd
import numpy as np
from components.data_loader import (load_catboost, load_lightgbm,
                                     load_label_encoders, load_feature_cols,
                                     load_forecast_data)

SURFACE="#131929"; SURFACE2="#1a2236"; BORDER="#243047"
ACCENT="#00d4aa"; RED="#ff6b6b"; YELLOW="#ffd166"
BLUE="#74b9ff"; PURPLE="#a29bfe"; TEXT="#e2e8f0"; MUTED="#64748b"

# ── User-friendly label maps ──────────────────────────────────────────────────
# These are shown to the user. Internally we encode using label_encoders.
WEATHER_LABELS = {
    "☀️ Sunny":      "Sunny",
    "🌧️ Rainy":      "Rainy",
    "⛅ Cloudy":     "Cloudy",
    "❄️ Snowy":      "Snowy",
    "🌩️ Stormy":     "Stormy",
    "🌬️ Windy":      "Windy",
}
SEASON_LABELS = {
    "🌸 Spring": "Spring",
    "☀️ Summer": "Summer",
    "🍂 Autumn": "Autumn",
    "❄️ Winter": "Winter",
}
PROMOTION_LABELS = {
    "✅ Yes — Promotion Active": 1,
    "❌ No Promotion":           0,
}
EPIDEMIC_LABELS = {
    "🦠 Yes — Epidemic Period":  1,
    "✅ No Epidemic":            0,
}
WEEKEND_LABELS = {
    "📅 Weekday (Sat–Thu)": 0,
    "🏖️ Weekend / Friday":  1,
}
HOLIDAY_LABELS = {
    "✅ Normal Day":     0,
    "🎉 Public Holiday": 1,
}


def _card(label, value, color=ACCENT, sub=None):
    sub_html = f"<div style='font-size:0.72rem;color:{MUTED};margin-top:4px;'>{sub}</div>" if sub else ""
    return f"""
    <div style='background:{SURFACE2};border:1px solid {BORDER};border-radius:14px;
                padding:1.3rem 1.5rem;border-top:3px solid {color};text-align:center;'>
        <div style='font-size:0.68rem;color:{MUTED};font-family:Space Mono,monospace;
                    letter-spacing:1px;text-transform:uppercase;margin-bottom:8px;'>{label}</div>
        <div style='font-size:2.1rem;font-weight:700;color:{color};
                    font-family:Space Mono,monospace;line-height:1;'>{value}</div>
        {sub_html}
    </div>"""


def _anomaly_banner(is_anomaly, z_score, residual):
    if is_anomaly:
        return f"""
        <div style='background:rgba(255,107,107,0.12);border:1.5px solid {RED};
                    border-radius:14px;padding:1.2rem 1.5rem;margin-top:1.2rem;'>
            <div style='font-size:1rem;font-weight:700;color:{RED};
                        font-family:Space Mono,monospace;'>
                🚨 ANOMALY DETECTED
            </div>
            <div style='font-size:0.85rem;color:{TEXT};margin-top:6px;'>
                This prediction looks unusual compared to historical patterns.<br>
                <b>Z-Score:</b> {z_score:.2f} &nbsp;|&nbsp; <b>Residual vs History:</b> {residual:+.1f}
            </div>
        </div>"""
    else:
        return f"""
        <div style='background:rgba(0,212,170,0.08);border:1.5px solid {ACCENT};
                    border-radius:14px;padding:1.2rem 1.5rem;margin-top:1.2rem;'>
            <div style='font-size:1rem;font-weight:700;color:{ACCENT};
                        font-family:Space Mono,monospace;'>
                ✅ PREDICTION NORMAL
            </div>
            <div style='font-size:0.85rem;color:{TEXT};margin-top:6px;'>
                Demand looks within expected range for this store/product/date.
            </div>
        </div>"""


def _encode_cat(val, col, encoders):
    """Encode a string category value using saved label encoder."""
    if col not in encoders:
        return 0
    le = encoders[col]
    try:
        return int(le.transform([str(val)])[0])
    except ValueError:
        # Unknown label — use closest or 0
        classes = list(le.classes_)
        return 0


def show():
    st.markdown(f"""
    <h1 style='font-family:Space Mono,monospace;font-size:1.8rem;
               color:{TEXT};letter-spacing:-1px;'>🔮 Live Predictor</h1>
    <p style='color:{MUTED};font-size:0.9rem;margin-top:4px;'>
        Fill in real conditions — get instant demand forecast + anomaly check.
    </p><br>
    """, unsafe_allow_html=True)

    cat_model    = load_catboost()
    lgb_model    = load_lightgbm()
    encoders     = load_label_encoders()
    feature_cols = load_feature_cols()
    df_ref       = load_forecast_data()

    if cat_model is None and lgb_model is None:
        st.error("❌ Model files not found in `models/` folder.")
        st.info("Place `catboost_model.pkl` and `lightgbm_model.pkl` in the `models/` directory.")
        return
    if not feature_cols:
        st.error("❌ `feature_cols.pkl` not found. Cannot run prediction.")
        return

    # ── Get unique stores, products from data ─────────────────────────────────
    stores   = sorted(df_ref["store_id"].unique().tolist())
    products = sorted(df_ref["product_id"].unique().tolist())

    # If encoded as ints, try to get original labels from encoder
    def _decode_list(col, vals):
        if col in encoders:
            try:
                return sorted(encoders[col].inverse_transform(vals).tolist())
            except Exception:
                pass
        return [str(v) for v in vals]

    store_labels   = _decode_list("store_id",   df_ref["store_id"].unique())
    product_labels = _decode_list("product_id", df_ref["product_id"].unique())

    # ── Build category options from encoder or data ────────────────────────────
    def _get_options(col):
        if col in encoders:
            return list(encoders[col].classes_)
        if col in df_ref.columns:
            return sorted(df_ref[col].unique().astype(str).tolist())
        return []

    category_opts = _get_options("category") or ["Bakery","Beverages","Dairy",
                                                   "Frozen","Meat","Produce","Snacks"]
    region_opts   = _get_options("region")   or ["North","South","East","West","Central"]
    weather_opts_raw = _get_options("weather_condition")
    season_opts_raw  = _get_options("seasonality")

    # Use emoji weather labels if they match known values, else use raw
    weather_display = {}
    for display, raw in WEATHER_LABELS.items():
        if raw in weather_opts_raw:
            weather_display[display] = raw
    if not weather_display:
        weather_display = {v: v for v in weather_opts_raw} if weather_opts_raw else \
                          {v: v for v in WEATHER_LABELS.values()}

    season_display = {}
    for display, raw in SEASON_LABELS.items():
        if raw in season_opts_raw:
            season_display[display] = raw
    if not season_display:
        season_display = {v: v for v in season_opts_raw} if season_opts_raw else \
                         {v: v for v in SEASON_LABELS.values()}

    # ── FORM ──────────────────────────────────────────────────────────────────
    with st.form("live_predict"):

        # Section 1: Store & Product
        st.markdown(f"<div style='font-family:Space Mono,monospace;font-size:0.8rem;"
                    f"color:{ACCENT};letter-spacing:2px;margin-bottom:12px;'>"
                    f"01 — STORE & PRODUCT</div>", unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            sel_store = st.selectbox("🏪 Store", store_labels)
        with c2:
            sel_product = st.selectbox("🛍️ Product", product_labels)
        with c3:
            sel_category = st.selectbox("📦 Category", category_opts)
        with c4:
            sel_region = st.selectbox("📍 Region", region_opts)

        st.markdown("<br>", unsafe_allow_html=True)

        # Section 2: Date
        st.markdown(f"<div style='font-family:Space Mono,monospace;font-size:0.8rem;"
                    f"color:{ACCENT};letter-spacing:2px;margin-bottom:12px;'>"
                    f"02 — DATE & TIME CONTEXT</div>", unsafe_allow_html=True)
        import datetime
        d1, d2, d3 = st.columns(3)
        with d1:
            sel_date = st.date_input("📅 Forecast Date", datetime.date.today())
        with d2:
            sel_weekend = st.selectbox("📆 Day Type",   list(WEEKEND_LABELS.keys()))
        with d3:
            sel_holiday = st.selectbox("🎉 Holiday",    list(HOLIDAY_LABELS.keys()))

        st.markdown("<br>", unsafe_allow_html=True)

        # Section 3: Pricing
        st.markdown(f"<div style='font-family:Space Mono,monospace;font-size:0.8rem;"
                    f"color:{ACCENT};letter-spacing:2px;margin-bottom:12px;'>"
                    f"03 — PRICING & PROMOTIONS</div>", unsafe_allow_html=True)
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            price              = st.number_input("💲 Price (BDT)", 0.0, 100000.0, 150.0, step=5.0)
        with p2:
            discount           = st.number_input("🏷️ Discount (%)", 0.0, 100.0, 0.0, step=1.0)
        with p3:
            competitor_pricing = st.number_input("🏪 Competitor Price", 0.0, 100000.0, 145.0, step=5.0)
        with p4:
            sel_promotion      = st.selectbox("📢 Promotion", list(PROMOTION_LABELS.keys()))

        st.markdown("<br>", unsafe_allow_html=True)

        # Section 4: Conditions
        st.markdown(f"<div style='font-family:Space Mono,monospace;font-size:0.8rem;"
                    f"color:{ACCENT};letter-spacing:2px;margin-bottom:12px;'>"
                    f"04 — EXTERNAL CONDITIONS</div>", unsafe_allow_html=True)
        e1, e2, e3 = st.columns(3)
        with e1:
            sel_weather  = st.selectbox("🌤️ Weather",    list(weather_display.keys()))
        with e2:
            sel_season   = st.selectbox("🍂 Seasonality", list(season_display.keys()))
        with e3:
            sel_epidemic = st.selectbox("🦠 Epidemic",   list(EPIDEMIC_LABELS.keys()))

        st.markdown("<br>", unsafe_allow_html=True)

        # Section 5: Inventory
        st.markdown(f"<div style='font-family:Space Mono,monospace;font-size:0.8rem;"
                    f"color:{ACCENT};letter-spacing:2px;margin-bottom:12px;'>"
                    f"05 — INVENTORY</div>", unsafe_allow_html=True)
        inv1, inv2 = st.columns(2)
        with inv1:
            inventory_level = st.number_input("📦 Current Inventory Level", 0, 100000, 500, step=10)
        with inv2:
            recent_units_sold = st.number_input("📊 Recent Units Sold (yesterday approx)", 0, 10000, 100, step=5)

        st.markdown("<br>", unsafe_allow_html=True)

        # Section 6: Historical Demand (optional)
        st.markdown(f"<div style='font-family:Space Mono,monospace;font-size:0.8rem;"
                    f"color:{ACCENT};letter-spacing:2px;margin-bottom:4px;'>"
                    f"06 — HISTORICAL DEMAND  "
                    f"<span style='color:{MUTED};font-size:0.7rem;'>"
                    f"(leave 0 = auto-fill from data)</span></div>",
                    unsafe_allow_html=True)
        h1, h2, h3, h4, h5 = st.columns(5)
        with h1: lag_1  = st.number_input("1 day ago",  0.0, 999999.0, 0.0, step=1.0)
        with h2: lag_2  = st.number_input("2 days ago", 0.0, 999999.0, 0.0, step=1.0)
        with h3: lag_7  = st.number_input("7 days ago", 0.0, 999999.0, 0.0, step=1.0)
        with h4: lag_14 = st.number_input("14 days ago",0.0, 999999.0, 0.0, step=1.0)
        with h5: lag_30 = st.number_input("30 days ago",0.0, 999999.0, 0.0, step=1.0)

        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("🔮  Run Prediction", use_container_width=True)

    if not submitted:
        # Show helper info when form not submitted
        st.markdown(f"""
        <div style='background:{SURFACE2};border:1px solid {BORDER};border-radius:12px;
                    padding:1.3rem 1.5rem;margin-top:1rem;'>
            <div style='font-family:Space Mono,monospace;font-size:0.78rem;color:{ACCENT};
                        margin-bottom:10px;'>ℹ️ HOW IT WORKS</div>
            <div style='font-size:0.88rem;color:{TEXT};line-height:2;'>
                1️⃣ Fill in the conditions above — store, product, date, pricing, weather<br>
                2️⃣ Historical lag values auto-fill from your data if left at 0<br>
                3️⃣ Models predict demand using CatBoost + LightGBM ensemble<br>
                4️⃣ Anomaly detection runs automatically on the prediction<br>
                5️⃣ You get a forecast value + confidence band + anomaly alert
            </div>
        </div>
        """, unsafe_allow_html=True)
        return

    # ── Post-submit: build feature row ───────────────────────────────────────
    dt = pd.Timestamp(sel_date)

    # Resolve encoded store/product IDs
    store_enc   = _encode_cat(sel_store,   "store_id",   encoders)
    product_enc = _encode_cat(sel_product, "product_id", encoders)
    cat_enc     = _encode_cat(sel_category,"category",   encoders)
    region_enc  = _encode_cat(sel_region,  "region",     encoders)

    weather_raw = weather_display[sel_weather]
    season_raw  = season_display[sel_season]
    weather_enc = _encode_cat(weather_raw, "weather_condition", encoders)
    season_enc  = _encode_cat(season_raw,  "seasonality",       encoders)

    promotion_val = PROMOTION_LABELS[sel_promotion]
    epidemic_val  = EPIDEMIC_LABELS[sel_epidemic]
    is_weekend    = WEEKEND_LABELS[sel_weekend]
    is_holiday    = HOLIDAY_LABELS[sel_holiday]

    # day_name encode
    day_name_str = dt.day_name()
    day_name_enc = _encode_cat(day_name_str, "day_name", encoders)

    # Auto-fill lags from historical data
    hist = df_ref[
        (df_ref["store_id"] == store_enc) &
        (df_ref["product_id"] == product_enc)
    ]["demand"]

    def _auto(user_val, hist_series, n):
        if user_val > 0:
            return float(user_val)
        tail = hist_series.tail(n)
        return float(tail.mean()) if len(tail) > 0 else float(hist_series.mean() if len(hist_series) > 0 else 100)

    l1  = _auto(lag_1,  hist, 1)
    l2  = _auto(lag_2,  hist, 2)
    l7  = _auto(lag_7,  hist, 7)
    l14 = _auto(lag_14, hist, 14)
    l30 = _auto(lag_30, hist, 30)

    rm7  = float(hist.tail(7).mean())  if len(hist) >= 7  else l1
    rm14 = float(hist.tail(14).mean()) if len(hist) >= 14 else l1
    rm30 = float(hist.tail(30).mean()) if len(hist) >= 30 else l1
    rs7  = float(hist.tail(7).std())   if len(hist) >= 7  else 1.0
    rs30 = float(hist.tail(30).std())  if len(hist) >= 30 else 1.0
    exp_mean = float(hist.mean())      if len(hist) > 0   else l1

    row = {
        "store_id":            store_enc,
        "product_id":          product_enc,
        "category":            cat_enc,
        "region":              region_enc,
        "year":                dt.year,
        "month":               dt.month,
        "day":                 dt.day,
        "day_of_week":         dt.dayofweek,
        "week_of_year":        int(dt.isocalendar().week),
        "quarter":             dt.quarter,
        "is_weekend":          is_weekend,
        "is_holiday":          is_holiday,
        "day_name":            day_name_enc,
        "month_sin":           np.sin(2*np.pi*dt.month/12),
        "month_cos":           np.cos(2*np.pi*dt.month/12),
        "dow_sin":             np.sin(2*np.pi*dt.dayofweek/7),
        "dow_cos":             np.cos(2*np.pi*dt.dayofweek/7),
        "price":               price,
        "discount":            discount,
        "competitor_pricing":  competitor_pricing,
        "promotion":           promotion_val,
        "weather_condition":   weather_enc,
        "seasonality":         season_enc,
        "epidemic":            epidemic_val,
        "inventory_level":     inventory_level,
        "demand_lag_1":        l1,
        "demand_lag_2":        l2,
        "demand_lag_7":        l7,
        "demand_lag_14":       l14,
        "demand_lag_30":       l30,
        "demand_change_1":     l1 - l2,
        "demand_change_7":     l7 - l14,
        "rolling_mean_7":      rm7,
        "rolling_mean_14":     rm14,
        "rolling_mean_30":     rm30,
        "rolling_std_7":       rs7,
        "rolling_std_30":      rs30,
        "expanding_mean":      exp_mean,
        "inventory_sales_ratio": inventory_level / (recent_units_sold + 1),
        "price_diff":          price - competitor_pricing,
        "discounted_price":    price * (1 - discount / 100),
    }

    # Align to feature_cols
    input_df = pd.DataFrame([row])
    for fc in feature_cols:
        if fc not in input_df.columns:
            input_df[fc] = 0
    input_df = input_df[feature_cols]

    # ── Run Models ────────────────────────────────────────────────────────────
    with st.spinner("Running prediction..."):
        cat_pred = float(cat_model.predict(input_df)[0]) if cat_model else None
        lgb_pred = float(lgb_model.predict(input_df)[0]) if lgb_model else None

        if cat_pred is not None and lgb_pred is not None:
            ens_pred = (cat_pred + lgb_pred) / 2
        else:
            ens_pred = cat_pred or lgb_pred

        # ── Anomaly Detection on this prediction ──────────────────────────────
        # Compare to historical demand distribution for same store+product
        hist_mean = float(hist.mean()) if len(hist) > 0 else ens_pred
        hist_std  = float(hist.std())  if len(hist) > 1 else 1.0

        residual = ens_pred - hist_mean
        z_score  = abs(residual / hist_std) if hist_std > 0 else 0.0

        # LOF-style: check if prediction is outside IQR * 1.5
        q1 = float(hist.quantile(0.25)) if len(hist) > 4 else hist_mean - hist_std
        q3 = float(hist.quantile(0.75)) if len(hist) > 4 else hist_mean + hist_std
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        is_iqr_outlier = (ens_pred < lower_fence or ens_pred > upper_fence)

        # Final anomaly: z-score > 3 OR IQR outlier
        is_anomaly = (z_score > 3.0) or is_iqr_outlier

    # ── Results ───────────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""<div style='font-family:Space Mono,monospace;font-size:0.85rem;
                    color:{MUTED};letter-spacing:2px;margin-bottom:16px;'>
                    PREDICTION RESULTS</div>""", unsafe_allow_html=True)

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        v = f"{cat_pred:.1f}" if cat_pred is not None else "N/A"
        st.markdown(_card("CatBoost", v, ACCENT, "units"), unsafe_allow_html=True)
    with rc2:
        v = f"{lgb_pred:.1f}" if lgb_pred is not None else "N/A"
        st.markdown(_card("LightGBM", v, BLUE, "units"), unsafe_allow_html=True)
    with rc3:
        st.markdown(_card("🎯 Ensemble", f"{ens_pred:.1f}", YELLOW, "final forecast"), unsafe_allow_html=True)

    # ── Confidence Band ───────────────────────────────────────────────────────
    if cat_pred and lgb_pred:
        diff  = abs(cat_pred - lgb_pred)
        low   = ens_pred - hist_std
        high  = ens_pred + hist_std
        agree = "✅ High" if diff < ens_pred*0.1 else ("⚠️ Medium" if diff < ens_pred*0.25 else "❌ Low")

        st.markdown(f"""
        <div style='background:{SURFACE2};border:1px solid {BORDER};border-radius:14px;
                    padding:1.2rem 1.5rem;margin-top:1rem;'>
            <div style='font-family:Space Mono,monospace;font-size:0.72rem;color:{MUTED};
                        letter-spacing:1px;margin-bottom:10px;'>CONFIDENCE BAND</div>
            <div style='display:flex;flex-wrap:wrap;gap:2rem;font-size:0.9rem;color:{TEXT};'>
                <span>📉 <b>Lower</b>: {low:.1f}</span>
                <span>📈 <b>Upper</b>: {high:.1f}</span>
                <span>🤝 <b>Model Agreement</b>: {agree}</span>
                <span>📏 <b>Spread</b>: ±{diff/2:.1f}</span>
                <span>📊 <b>Hist. Avg</b>: {hist_mean:.1f}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Anomaly Banner ────────────────────────────────────────────────────────
    st.markdown(_anomaly_banner(is_anomaly, z_score, residual), unsafe_allow_html=True)

    # ── Anomaly Detail ────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-family:Space Mono,monospace;font-size:0.8rem;"
                f"color:{MUTED};letter-spacing:2px;margin-bottom:12px;'>"
                f"ANOMALY ANALYSIS</div>", unsafe_allow_html=True)

    aa1, aa2, aa3, aa4 = st.columns(4)
    anom_color = RED if is_anomaly else ACCENT
    for col, lbl, val in [
        (aa1, "Z-Score",        f"{z_score:.2f}"),
        (aa2, "Residual",       f"{residual:+.1f}"),
        (aa3, "Hist. Std Dev",  f"{hist_std:.1f}"),
        (aa4, "IQR Outlier",    "YES 🔴" if is_iqr_outlier else "NO ✅"),
    ]:
        with col:
            color = RED if ("YES" in val or (lbl=="Z-Score" and z_score>3)) else MUTED
            st.markdown(f"""
            <div style='background:{SURFACE2};border:1px solid {BORDER};border-radius:10px;
                        padding:0.9rem 1rem;text-align:center;'>
                <div style='font-size:0.65rem;color:{MUTED};font-family:Space Mono,monospace;
                            letter-spacing:1px;text-transform:uppercase;'>{lbl}</div>
                <div style='font-size:1.3rem;font-weight:700;color:{color};
                            font-family:Space Mono,monospace;margin-top:4px;'>{val}</div>
            </div>""", unsafe_allow_html=True)

    # ── Historical Distribution Chart ─────────────────────────────────────────
    if len(hist) > 10:
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=hist, nbinsx=40,
            name="Historical Demand",
            marker_color="rgba(0,212,170,0.4)",
            marker_line_color=BORDER, marker_line_width=0.5))
        fig.add_vline(x=ens_pred, line_dash="dash", line_color=YELLOW, line_width=2,
                      annotation_text=f"Prediction: {ens_pred:.1f}",
                      annotation_font_color=YELLOW)
        fig.add_vline(x=hist_mean, line_dash="dot", line_color=ACCENT, line_width=1.5,
                      annotation_text=f"Hist. Mean: {hist_mean:.1f}",
                      annotation_font_color=ACCENT)
        if is_anomaly:
            fig.add_vline(x=upper_fence, line_dash="dash", line_color=RED,
                          line_width=1, opacity=0.6,
                          annotation_text="Upper Fence", annotation_font_color=RED)
            fig.add_vline(x=lower_fence, line_dash="dash", line_color=RED,
                          line_width=1, opacity=0.6)
        fig.update_layout(
            title=f"Historical Demand Distribution — {sel_store} · {sel_product}",
            paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
            font=dict(color=TEXT), height=300,
            margin=dict(l=16,r=16,t=44,b=16),
            xaxis=dict(gridcolor=BORDER, title="Demand"),
            yaxis=dict(gridcolor=BORDER, title="Frequency"),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Input Summary ─────────────────────────────────────────────────────────
    with st.expander("🔍 Input Summary (what was sent to model)"):
        summary = {
            "Store": sel_store, "Product": sel_product,
            "Category": sel_category, "Region": sel_region,
            "Date": str(sel_date), "Day Type": sel_weekend, "Holiday": sel_holiday,
            "Price": price, "Discount": f"{discount}%",
            "Competitor Price": competitor_pricing, "Promotion": sel_promotion,
            "Weather": sel_weather, "Season": sel_season, "Epidemic": sel_epidemic,
            "Inventory": inventory_level,
            "Lag 1": f"{l1:.1f}", "Lag 7": f"{l7:.1f}", "Lag 30": f"{l30:.1f}",
            "Rolling Mean 7d": f"{rm7:.1f}",
        }
        st.table(pd.DataFrame(list(summary.items()), columns=["Field", "Value"]))
