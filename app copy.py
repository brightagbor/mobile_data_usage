import streamlit as st
import numpy as np
import pandas as pd
import joblib
from pyswarm import pso

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataPulse · Mobile Usage Optimizer",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=Share+Tech+Mono&family=Barlow:wght@300;400;500&display=swap');

:root {
    --bg:       #0b0c10;
    --surface:  #13151c;
    --surface2: #1a1d28;
    --border:   #252836;
    --violet:   #7c5cfc;
    --violet2:  #a78bfa;
    --cyan:     #22d3ee;
    --green:    #34d399;
    --red:      #f87171;
    --text:     #e2e4f0;
    --muted:    #5a5e7a;
    --dim:      #2e3148;
}

*, *::before, *::after { box-sizing: border-box; }

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stApp"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Barlow', sans-serif !important;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse 60% 40% at 15% 10%, rgba(124,92,252,0.07) 0%, transparent 55%),
        radial-gradient(ellipse 40% 30% at 85% 90%, rgba(34,211,238,0.05) 0%, transparent 55%),
        var(--bg) !important;
}

[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stStatusWidget"],
footer { display: none !important; }

[data-testid="block-container"] {
    padding: 2rem 2.5rem 4rem !important;
    max-width: 1600px !important;
}

/* ── Header ── */
.app-header {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    padding-bottom: 1.25rem;
    margin-bottom: 2rem;
    border-bottom: 1px solid var(--border);
}
.header-tag {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.2em;
    color: var(--violet);
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.header-title {
    font-family: 'Rajdhani', sans-serif;
    font-size: clamp(2rem, 3.5vw, 3rem);
    font-weight: 700;
    line-height: 1;
    color: var(--text);
    letter-spacing: 0.04em;
}
.header-title span { color: var(--violet); }
.header-sub {
    font-size: 0.78rem;
    color: var(--muted);
    margin-top: 0.4rem;
    font-family: 'Share Tech Mono', monospace;
}
.header-badge {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.1em;
    color: var(--muted);
    text-align: right;
    line-height: 2;
}
.header-badge span {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border: 1px solid var(--dim);
    border-radius: 3px;
    margin-left: 0.4rem;
    color: var(--violet2);
}

/* ── Column labels ── */
.col-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--violet);
    margin-bottom: 1.25rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--dim);
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.col-label::before {
    content: '';
    width: 3px;
    height: 12px;
    background: var(--violet);
    border-radius: 2px;
    flex-shrink: 0;
}

/* ── Input panels ── */
.input-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}
.input-panel-title {
    font-family: 'Rajdhani', sans-serif;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.9rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
}

/* ── Widget labels ── */
[data-testid="stSelectbox"] label,
[data-testid="stSlider"] label {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.62rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
}
[data-testid="stSelectbox"] > div > div {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    color: var(--text) !important;
    font-family: 'Barlow', sans-serif !important;
    font-size: 0.88rem !important;
}
[data-testid="stSelectbox"] > div > div:focus-within {
    border-color: var(--violet) !important;
    box-shadow: 0 0 0 2px rgba(124,92,252,0.15) !important;
}
[data-testid="stSlider"] [role="slider"] {
    background: var(--violet) !important;
    border: 2px solid var(--bg) !important;
}
[data-testid="stSlider"] [data-testid="stThumbValue"] {
    background: var(--violet) !important;
    color: white !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.6rem !important;
}
[data-testid="stSlider"] > div > div > div {
    background: var(--dim) !important;
}

/* ── Bounds panel ── */
.bounds-panel {
    background: rgba(124,92,252,0.04);
    border: 1px solid rgba(124,92,252,0.18);
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}

/* ── Button ── */
.stButton > button {
    width: 100% !important;
    padding: 0.9rem 1.5rem !important;
    background: linear-gradient(135deg, #7c5cfc, #5b21b6) !important;
    border: none !important;
    border-radius: 8px !important;
    color: white !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    cursor: pointer !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 0 24px rgba(124,92,252,0.3), 0 4px 12px rgba(0,0,0,0.4) !important;
    margin-top: 0.75rem !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 0 40px rgba(124,92,252,0.5), 0 6px 18px rgba(0,0,0,0.5) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ── Stat cards ── */
.stat-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; margin-bottom: 1.5rem; }
.stat-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.25rem;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.stat-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
}
.stat-card.pred::before { background: linear-gradient(to right, var(--cyan), transparent); }
.stat-card.opt::before  { background: linear-gradient(to right, var(--violet), transparent); }
.stat-card-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.55rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.45rem;
}
.stat-card-value {
    font-family: 'Rajdhani', sans-serif;
    font-size: 2.6rem;
    font-weight: 700;
    line-height: 1;
}
.stat-card-value.cyan   { color: var(--cyan); }
.stat-card-value.violet { color: var(--violet2); }
.stat-card-unit {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    color: var(--muted);
    margin-top: 0.25rem;
}
.improvement-badge {
    display: inline-block;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    padding: 0.18rem 0.6rem;
    border-radius: 3px;
    margin-top: 0.5rem;
    letter-spacing: 0.05em;
}
.improvement-badge.pos { background: rgba(52,211,153,0.15); color: var(--green); border: 1px solid rgba(52,211,153,0.25); }
.improvement-badge.neg { background: rgba(248,113,113,0.12); color: var(--red);   border: 1px solid rgba(248,113,113,0.22); }

/* ── Comparison table ── */
.cmp-table { width: 100%; border-collapse: collapse; font-size: 0.75rem; }
.cmp-table thead tr { border-bottom: 1px solid var(--border); }
.cmp-table th {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.55rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--muted);
    padding: 0.4rem 0.5rem 0.6rem;
    text-align: left;
}
.cmp-table td {
    padding: 0.5rem 0.5rem;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    color: var(--text);
    vertical-align: middle;
}
.cmp-table tbody tr:hover td { background: rgba(124,92,252,0.05); }
.cmp-table tr:last-child td  { border-bottom: none; }
.feat-name { color: var(--muted); font-size: 0.7rem; }
.bar-track { background: var(--dim); border-radius: 2px; height: 3px; margin-top: 4px; width: 100%; }
.bar-curr  { height: 3px; border-radius: 2px; background: var(--cyan); opacity: 0.5; }
.bar-opt   { height: 3px; border-radius: 2px; background: var(--violet); }
.chg-up    { color: var(--red);   font-family: 'Share Tech Mono', monospace; font-size: 0.65rem; }
.chg-dn    { color: var(--green); font-family: 'Share Tech Mono', monospace; font-size: 0.65rem; }
.chg-same  { color: var(--muted); font-family: 'Share Tech Mono', monospace; font-size: 0.65rem; }

/* ── Progress ── */
.stProgress > div > div > div > div {
    background: linear-gradient(to right, var(--violet), var(--cyan)) !important;
    border-radius: 2px !important;
}

/* ── Empty state ── */
.empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-height: 380px;
    gap: 0.75rem;
}
.empty-icon  { font-size: 2.5rem; opacity: 0.2; }
.empty-text  {
    font-family: 'Rajdhani', sans-serif;
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted);
    opacity: 0.5;
    text-align: center;
    line-height: 1.6;
}

.h-rule { border: none; border-top: 1px solid var(--border); margin: 1.25rem 0; }

.app-footer {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.55rem;
    letter-spacing: 0.1em;
    color: var(--muted);
    opacity: 0.5;
    text-align: center;
    margin-top: 2.5rem;
    padding-top: 1rem;
    border-top: 1px solid var(--border);
}
</style>
""", unsafe_allow_html=True)

# ── Load Artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    m  = joblib.load("results/adaboost_best_model.pkl")
    sc = joblib.load("results/scaler.pkl")
    le = joblib.load("results/label_encoders.pkl")
    return m, sc, le

try:
    model, scaler, le = load_artifacts()
    artifacts_ok = True
except Exception as e:
    artifacts_ok = False
    load_err = str(e)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <div>
    <div class="header-tag">PSO · AdaBoost · Predictive Analytics</div>
    <div class="header-title">Department of Computer Engineering<span></span></div>
    <div class="header-title">Federal Polytechnic Nekede<span></span></div>
    <div class="header-sub">Mobile Data Usage Predictor & Consumption Optimizer</div>
  </div>
  <div class="header-badge">
    Algorithm <span>Particle Swarm</span><br>
    Model <span>AdaBoost</span><br>
    Dataset <span>Mobile Devices</span>
  </div>
</div>
""", unsafe_allow_html=True)

if not artifacts_ok:
    st.error(f"Could not load model artifacts: `{load_err}`")
    st.stop()

# ── Two-column layout ──────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

# ═══════════════════════════════════════════════════════════════════
# LEFT COLUMN — Inputs
# ═══════════════════════════════════════════════════════════════════
with col_left:
    st.markdown('<div class="col-label">Device Configuration</div>', unsafe_allow_html=True)

    # Profile inputs
    st.markdown('<div class="input-panel"><div class="input-panel-title">User Profile</div>', unsafe_allow_html=True)
    ia1, ia2 = st.columns(2)
    with ia1:
        device_model   = st.selectbox("Device Model",      le["device_model"].classes_)
        gender         = st.selectbox("Gender",            le["gender"].classes_)
    with ia2:
        os             = st.selectbox("Operating System",  le["os"].classes_)
        user_behaviour = st.selectbox("User Behaviour",    le["user_behaviour"].classes_)
    st.markdown('</div>', unsafe_allow_html=True)

    # Usage metrics
    st.markdown('<div class="input-panel"><div class="input-panel-title">Usage Metrics</div>', unsafe_allow_html=True)
    app_usage_time = st.slider("App Usage Time (min/day)", 0,   600,  200)
    screen_time    = st.slider("Screen Time (hrs/day)",    0.0, 15.0, 5.0,  step=0.5)
    battery_drain  = st.slider("Battery Drain (mAh/day)",  100, 4000, 1200)
    ib1, ib2 = st.columns(2)
    with ib1:
        num_apps = st.slider("Apps Installed", 1, 200, 50)
    with ib2:
        age      = st.slider("Age",           10,  80, 30)
    st.markdown('</div>', unsafe_allow_html=True)

    # PSO bounds
    st.markdown('<div class="col-label" style="margin-top:1.25rem">PSO Search Bounds</div>', unsafe_allow_html=True)
    st.markdown('<div class="bounds-panel">', unsafe_allow_html=True)
    bc1, bc2 = st.columns(2)
    with bc1:
        app_r     = st.slider("App Usage Range",     0,   600,  (0, 600))
        scr_r     = st.slider("Screen Time Range",   0.0, 15.0, (0.0, 15.0), step=0.5)
        bat_r     = st.slider("Battery Drain Range", 100, 4000, (100, 4000))
    with bc2:
        apps_r    = st.slider("Apps Installed Range", 1,  200, (1,  200))
        age_r     = st.slider("Age Range",           10,   80, (10,  80))
    st.markdown('</div>', unsafe_allow_html=True)

    # Single action button
    go = st.button("📱  Predict & Optimize Data Usage", use_container_width=True)

# ═══════════════════════════════════════════════════════════════════
# LOGIC — runs on button press (inside right column context)
# ═══════════════════════════════════════════════════════════════════
if go:
    # Encode
    dev_enc = int(le["device_model"].transform([device_model])[0])
    os_enc  = int(le["os"].transform([os])[0])
    gen_enc = int(le["gender"].transform([gender])[0])
    beh_enc = int(le["user_behaviour"].transform([user_behaviour])[0])

    raw = np.array([[dev_enc, os_enc,
                     float(app_usage_time), float(screen_time), float(battery_drain),
                     float(num_apps), float(age),
                     gen_enc, beh_enc]], dtype=float)

    scaled    = scaler.transform(raw)
    pred_val  = float(model.predict(scaled)[0])

    # PSO bounds (in scaled space)
    n_dev = len(le["device_model"].classes_)
    n_os  = len(le["os"].classes_)
    n_gen = len(le["gender"].classes_)
    n_beh = len(le["user_behaviour"].classes_)

    lb_raw = np.array([[0, 0,
                         float(app_r[0]),  float(scr_r[0]),  float(bat_r[0]),
                         float(apps_r[0]), float(age_r[0]),
                         0, 0]])
    ub_raw = np.array([[n_dev-1, n_os-1,
                         float(app_r[1]),  float(scr_r[1]),  float(bat_r[1]),
                         float(apps_r[1]), float(age_r[1]),
                         n_gen-1, n_beh-1]])

    lb = scaler.transform(lb_raw)[0]
    ub = scaler.transform(ub_raw)[0]

    # Guard collapsed bounds
    for i in range(len(lb)):
        if lb[i] >= ub[i]:
            ub[i] = lb[i] + 1e-6

    def pso_objective(x):
        return float(model.predict(np.array(x).reshape(1, -1))[0])

    with col_right:
        pbar = st.progress(0, text="Initialising swarm — 30 particles · 50 iterations…")

    best_x_sc, best_y_raw = pso(pso_objective, lb, ub, swarmsize=30, maxiter=50, debug=False)

    # Inverse transform
    best_x_raw = scaler.inverse_transform(best_x_sc.reshape(1, -1))[0]

    # Clamp & round categoricals
    best_x_raw[0] = int(np.clip(round(best_x_raw[0]), 0, n_dev-1))
    best_x_raw[1] = int(np.clip(round(best_x_raw[1]), 0, n_os-1))
    best_x_raw[7] = int(np.clip(round(best_x_raw[7]), 0, n_gen-1))
    best_x_raw[8] = int(np.clip(round(best_x_raw[8]), 0, n_beh-1))

    # Re-predict with rounded values
    best_rescaled = scaler.transform(best_x_raw.reshape(1, -1))
    best_y        = float(model.predict(best_rescaled)[0])

    with col_right:
        pbar.progress(1.0, text="Optimisation complete ✓")

    st.session_state.update({
        "pred_val":  pred_val,
        "best_y":    best_y,
        "best_x":    best_x_raw,
        "input_raw": raw[0],
        "bounds":    (app_r, scr_r, bat_r, apps_r, age_r),
    })

# ═══════════════════════════════════════════════════════════════════
# RIGHT COLUMN — Results
# ═══════════════════════════════════════════════════════════════════
with col_right:
    st.markdown('<div class="col-label">Analysis Results</div>', unsafe_allow_html=True)

    if "pred_val" not in st.session_state:
        st.markdown("""
        <div class="empty-state">
          <div class="empty-icon">📡</div>
          <div class="empty-text">Configure your device profile<br>and press the button to analyse</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        pred_val  = st.session_state["pred_val"]
        best_y    = st.session_state["best_y"]
        best_x    = st.session_state["best_x"]
        input_raw = st.session_state["input_raw"]
        app_r, scr_r, bat_r, apps_r, age_r = st.session_state["bounds"]

        reduction = pred_val - best_y
        pct       = (reduction / pred_val * 100) if pred_val else 0
        b_cls     = "pos" if reduction >= 0 else "neg"
        b_txt     = (f"▼ {reduction:.1f} MB saved  ({pct:.1f}% less)" if reduction >= 0
                     else f"▲ +{abs(reduction):.1f} MB  ({abs(pct):.1f}% more)")

        # Stat cards
        st.markdown(f"""
        <div class="stat-grid">
          <div class="stat-card pred">
            <div class="stat-card-label">Predicted Usage</div>
            <div class="stat-card-value cyan">{pred_val:.1f}</div>
            <div class="stat-card-unit">MB / day</div>
          </div>
          <div class="stat-card opt">
            <div class="stat-card-label">Optimal Usage</div>
            <div class="stat-card-value violet">{best_y:.1f}</div>
            <div class="stat-card-unit">MB / day</div>
            <span class="improvement-badge {b_cls}">{b_txt}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Decode helper
        def decode(idx, encoder):
            return encoder.classes_[int(np.clip(round(float(idx)), 0, len(encoder.classes_)-1))]

        feat_rows = [
            ("Device Model",   decode(input_raw[0], le["device_model"]),
                               decode(best_x[0],    le["device_model"]),
                               None, None, input_raw[0], best_x[0]),
            ("OS",             decode(input_raw[1], le["os"]),
                               decode(best_x[1],    le["os"]),
                               None, None, input_raw[1], best_x[1]),
            ("App Usage",      f"{input_raw[2]:.0f} min",
                               f"{best_x[2]:.0f} min",
                               app_r[0],  app_r[1],  input_raw[2], best_x[2]),
            ("Screen Time",    f"{input_raw[3]:.1f} hrs",
                               f"{best_x[3]:.1f} hrs",
                               scr_r[0],  scr_r[1],  input_raw[3], best_x[3]),
            ("Battery Drain",  f"{input_raw[4]:.0f} mAh",
                               f"{best_x[4]:.0f} mAh",
                               bat_r[0],  bat_r[1],  input_raw[4], best_x[4]),
            ("Apps Installed", f"{input_raw[5]:.0f}",
                               f"{best_x[5]:.0f}",
                               apps_r[0], apps_r[1], input_raw[5], best_x[5]),
            ("Age",            f"{input_raw[6]:.0f}",
                               f"{best_x[6]:.0f}",
                               age_r[0],  age_r[1],  input_raw[6], best_x[6]),
            ("Gender",         decode(input_raw[7], le["gender"]),
                               decode(best_x[7],    le["gender"]),
                               None, None, input_raw[7], best_x[7]),
            ("User Behaviour", decode(input_raw[8], le["user_behaviour"]),
                               decode(best_x[8],    le["user_behaviour"]),
                               None, None, input_raw[8], best_x[8]),
        ]

        rows_html = ""
        for name, your_str, opt_str, lo, hi, your_raw, opt_raw in feat_rows:
            if lo is not None and hi is not None:
                rng = max(float(hi) - float(lo), 1e-9)
                w_y = max(0, min(100, int((float(your_raw) - float(lo)) / rng * 100)))
                w_o = max(0, min(100, int((float(opt_raw)  - float(lo)) / rng * 100)))
                bars_y = f'<div class="bar-track"><div class="bar-curr" style="width:{w_y}%"></div></div>'
                bars_o = f'<div class="bar-track"><div class="bar-opt"  style="width:{w_o}%"></div></div>'
            else:
                bars_y = bars_o = ""

            delta = float(opt_raw) - float(your_raw)
            if abs(delta) < 0.5 or lo is None:
                chg = '<span class="chg-same">—</span>'
            elif delta > 0:
                chg = f'<span class="chg-up">▲ +{delta:.1f}</span>'
            else:
                chg = f'<span class="chg-dn">▼ {delta:.1f}</span>'

            rows_html += f"""
            <tr>
              <td class="feat-name">{name}</td>
              <td>{your_str}{bars_y}</td>
              <td>{opt_str}{bars_o}</td>
              <td>{chg}</td>
            </tr>"""

        st.markdown(f"""
        <hr class="h-rule">
        <table class="cmp-table">
          <thead>
            <tr>
              <th>Feature</th>
              <th style="color:var(--cyan)">Your Config</th>
              <th style="color:var(--violet2)">Optimal</th>
              <th>Change</th>
            </tr>
          </thead>
          <tbody>{rows_html}</tbody>
        </table>
        """, unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-footer">
    Model: AdaBoost Regressor &nbsp;·&nbsp;
    Optimiser: Particle Swarm Optimisation (30 particles · 50 iterations) &nbsp;·&nbsp;
    Dataset: Mobile Device Usage
</div>
""", unsafe_allow_html=True)
