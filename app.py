"""
DataPulse · Mobile Usage Optimizer
Federal Polytechnic Nekede, Owerri — Department of Computer Engineering
Production-ready with theme switch, CSV/PDF export, robust session state.
All model loading, prediction, and PSO logic 100% preserved.
"""

import io
import csv
import datetime
import numpy as np
import joblib
import streamlit as st
from pyswarm import pso

# ──────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataPulse · Mobile Usage Optimizer",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# THEME TOGGLE
# ──────────────────────────────────────────────────────────────────────────────
if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = True  # default dark (matches original)

with st.sidebar:
    st.markdown("### ⚙️ Display")
    _lbl = "🌞 Switch to Light" if st.session_state["dark_mode"] else "🌙 Switch to Dark"
    if st.button(_lbl, use_container_width=True):
        st.session_state["dark_mode"] = not st.session_state["dark_mode"]
        st.rerun()
    dark = st.session_state["dark_mode"]

# ──────────────────────────────────────────────────────────────────────────────
# THEME TOKENS
# ──────────────────────────────────────────────────────────────────────────────
if dark:
    T = dict(
        bg        = "#0b0c10",
        surface   = "#13151c",
        surface2  = "#1a1d28",
        border    = "#252836",
        dim       = "#2e3148",
        violet    = "#7c5cfc",
        violet2   = "#a78bfa",
        cyan      = "#22d3ee",
        green     = "#34d399",
        red       = "#f87171",
        text      = "#e2e4f0",
        muted     = "#5a5e7a",
        sidebar   = "#13151c",
        grad_from = "rgba(124,92,252,0.07)",
        grad_to   = "rgba(34,211,238,0.05)",
        vio_glow  = "rgba(124,92,252,0.3)",
        vio_glow2 = "rgba(124,92,252,0.5)",
        tbl_hover = "rgba(124,92,252,0.05)",
        bounds_bg = "rgba(124,92,252,0.04)",
        bounds_bd = "rgba(124,92,252,0.18)",
    )
else:
    T = dict(
        bg        = "#f4f6fb",
        surface   = "#ffffff",
        surface2  = "#eef1f8",
        border    = "#dde3ef",
        dim       = "#d1d8ed",
        violet    = "#5b21b6",
        violet2   = "#7c3aed",
        cyan      = "#0e7490",
        green     = "#059669",
        red       = "#dc2626",
        text      = "#0f172a",
        muted     = "#64748b",
        sidebar   = "#f8faff",
        grad_from = "rgba(91,33,182,0.04)",
        grad_to   = "rgba(14,116,144,0.03)",
        vio_glow  = "rgba(91,33,182,0.15)",
        vio_glow2 = "rgba(91,33,182,0.25)",
        tbl_hover = "rgba(91,33,182,0.04)",
        bounds_bg = "rgba(91,33,182,0.03)",
        bounds_bd = "rgba(91,33,182,0.15)",
    )

# ──────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=Share+Tech+Mono&family=Barlow:wght@300;400;500;600&family=Inter:wght@400;500;600&display=swap');

*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stApp"] {{
    background: {T['bg']} !important;
    color: {T['text']} !important;
    font-family: 'Barlow', sans-serif !important;
}}

[data-testid="stAppViewContainer"] {{
    background:
        radial-gradient(ellipse 60% 40% at 15% 10%, {T['grad_from']} 0%, transparent 55%),
        radial-gradient(ellipse 40% 30% at 85% 90%, {T['grad_to']}   0%, transparent 55%),
        {T['bg']} !important;
}}

[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stStatusWidget"],
footer {{ display: none !important; }}

[data-testid="block-container"] {{
    padding: 2rem 2.5rem 4rem !important;
    max-width: 1600px !important;
}}

/* ── Sidebar ── */
[data-testid="stSidebar"] {{
    background: {T['sidebar']} !important;
    border-right: 1px solid {T['border']} !important;
}}
[data-testid="stSidebar"] * {{ color: {T['text']} !important; }}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label {{
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.62rem !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: {T['muted']} !important;
}}

/* ── Masthead ── */
.masthead {{
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    padding-bottom: 1.25rem;
    margin-bottom: 2rem;
    border-bottom: 2px solid {T['border']};
}}
.masthead-left {{ flex: 1; }}
.masthead-tag {{
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.2em;
    color: {T['violet']};
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}}
.masthead-title {{
    font-family: 'Rajdhani', sans-serif;
    font-size: clamp(1.8rem, 3vw, 2.8rem);
    font-weight: 700;
    line-height: 1.1;
    color: {T['text']};
    letter-spacing: 0.04em;
}}
.masthead-title em {{ color: {T['violet']}; font-style: normal; }}
.masthead-sub {{
    font-family: 'Share Tech Mono', monospace;
    font-size: 1.3rem;
    color: {T['muted']};
    margin-top: 0.4rem;
}}
.masthead-badges {{
    text-align: right;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 0.08em;
    color: {T['muted']};
    line-height: 2.2;
    flex-shrink: 0;
}}
.mbadge {{
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border: 1px solid {T['dim']};
    border-radius: 3px;
    margin-left: 0.4rem;
    color: {T['violet2']};
}}

/* ── Column label ── */
.col-label {{
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: {T['violet']};
    margin-bottom: 1.25rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid {T['dim']};
    display: flex;
    align-items: center;
    gap: 0.5rem;
}}
.col-label::before {{
    content: '';
    width: 3px;
    height: 12px;
    background: {T['violet']};
    border-radius: 2px;
    flex-shrink: 0;
}}

/* ── Input panels ── */
.input-panel {{
    background: {T['surface']};
    border: 1px solid {T['border']};
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}}
.input-panel-title {{
    font-family: 'Rajdhani', sans-serif;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: {T['muted']};
    margin-bottom: 0.9rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid {T['border']};
}}

/* ── Widget labels ── */
[data-testid="stSelectbox"] label,
[data-testid="stSlider"] label {{
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.62rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: {T['muted']} !important;
}}
[data-testid="stSelectbox"] > div > div {{
    background: {T['surface2']} !important;
    border: 1px solid {T['border']} !important;
    border-radius: 6px !important;
    color: {T['text']} !important;
    font-family: 'Barlow', sans-serif !important;
    font-size: 0.88rem !important;
}}
[data-testid="stSelectbox"] > div > div:focus-within {{
    border-color: {T['violet']} !important;
    box-shadow: 0 0 0 2px {T['vio_glow']} !important;
}}
[data-testid="stSlider"] [role="slider"] {{
    background: {T['violet']} !important;
    border: 2px solid {T['bg']} !important;
}}
[data-testid="stSlider"] [data-testid="stThumbValue"] {{
    background: {T['violet']} !important;
    color: white !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.6rem !important;
}}
[data-testid="stSlider"] > div > div > div {{
    background: {T['dim']} !important;
}}

/* ── Bounds panel ── */
.bounds-panel {{
    background: {T['bounds_bg']};
    border: 1px solid {T['bounds_bd']};
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}}

/* ── Action button ── */
.stButton > button {{
    width: 100% !important;
    padding: 0.9rem 1.5rem !important;
    background: linear-gradient(135deg, {T['violet']}, #5b21b6) !important;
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
    box-shadow: 0 0 24px {T['vio_glow']}, 0 4px 12px rgba(0,0,0,0.2) !important;
    margin-top: 0.75rem !important;
}}
.stButton > button:hover {{
    transform: translateY(-2px) !important;
    box-shadow: 0 0 40px {T['vio_glow2']}, 0 6px 18px rgba(0,0,0,0.3) !important;
}}
.stButton > button:active {{ transform: translateY(0) !important; }}

/* ── Download button ── */
[data-testid="stDownloadButton"] > button {{
    background: {T['surface2']} !important;
    border: 1px solid {T['border']} !important;
    border-radius: 8px !important;
    color: {T['text']} !important;
    font-family: 'Barlow', sans-serif !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    padding: 0.6rem 1.25rem !important;
    width: 100% !important;
    transition: all 0.15s !important;
}}
[data-testid="stDownloadButton"] > button:hover {{
    border-color: {T['violet']} !important;
    color: {T['violet2']} !important;
}}

/* ── Stat cards ── */
.stat-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.75rem;
    margin-bottom: 1.5rem;
}}
.stat-card {{
    background: {T['surface2']};
    border: 1px solid {T['border']};
    border-radius: 8px;
    padding: 1.25rem;
    text-align: center;
    position: relative;
    overflow: hidden;
}}
.stat-card::before {{
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
}}
.stat-card.pred::before {{ background: linear-gradient(to right, {T['cyan']}, transparent); }}
.stat-card.opt::before  {{ background: linear-gradient(to right, {T['violet']}, transparent); }}
.stat-card-label {{
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.55rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: {T['muted']};
    margin-bottom: 0.45rem;
}}
.stat-card-value {{
    font-family: 'Rajdhani', sans-serif;
    font-size: 2.6rem;
    font-weight: 700;
    line-height: 1;
}}
.stat-card-value.cyan   {{ color: {T['cyan']}; }}
.stat-card-value.violet {{ color: {T['violet2']}; }}
.stat-card-unit {{
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    color: {T['muted']};
    margin-top: 0.25rem;
}}
.improvement-badge {{
    display: inline-block;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    padding: 0.18rem 0.6rem;
    border-radius: 3px;
    margin-top: 0.5rem;
    letter-spacing: 0.05em;
}}
.improvement-badge.pos {{
    background: rgba(52,211,153,0.15);
    color: {T['green']};
    border: 1px solid rgba(52,211,153,0.25);
}}
.improvement-badge.neg {{
    background: rgba(248,113,113,0.12);
    color: {T['red']};
    border: 1px solid rgba(248,113,113,0.22);
}}

/* ── Info chip row ── */
.info-row {{
    display: flex;
    gap: 0.6rem;
    flex-wrap: wrap;
    margin-bottom: 1.25rem;
}}
.info-chip {{
    background: {T['surface2']};
    border: 1px solid {T['border']};
    border-radius: 4px;
    padding: 0.3rem 0.75rem;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    color: {T['muted']};
    letter-spacing: 0.05em;
}}
.info-chip strong {{ color: {T['violet2']}; }}

/* ── PSO progress card ── */
.pso-progress-card {{
    background: {T['surface']};
    border: 1px solid {T['violet']};
    border-radius: 10px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 1rem;
}}
.pso-progress-title {{
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: {T['violet2']};
    margin-bottom: 0.5rem;
}}

/* ── Comparison table ── */
.cmp-wrap {{
    background: {T['surface']};
    border: 1px solid {T['border']};
    border-radius: 10px;
    overflow: hidden;
    margin-bottom: 1.25rem;
}}
.cmp-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.75rem;
}}
.cmp-table thead {{
    background: {T['surface2']};
}}
.cmp-table th {{
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.55rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: {T['muted']};
    padding: 0.7rem 0.75rem;
    text-align: left;
    border-bottom: 1px solid {T['border']};
}}
.cmp-table td {{
    padding: 0.5rem 0.75rem;
    border-bottom: 1px solid {T['border']};
    color: {T['text']};
    vertical-align: middle;
}}
.cmp-table tbody tr:last-child td {{ border-bottom: none; }}
.cmp-table tbody tr:hover td {{ background: {T['tbl_hover']}; }}
.feat-name {{ color: {T['muted']}; font-size: 0.7rem; font-family: 'Share Tech Mono', monospace; }}
.bar-track {{ background: {T['dim']}; border-radius: 2px; height: 3px; margin-top: 4px; width: 100%; }}
.bar-curr  {{ height: 3px; border-radius: 2px; background: {T['cyan']}; opacity: 0.6; }}
.bar-opt   {{ height: 3px; border-radius: 2px; background: {T['violet']}; }}
.chg-up    {{ color: {T['red']};   font-family: 'Share Tech Mono', monospace; font-size: 0.65rem; }}
.chg-dn    {{ color: {T['green']}; font-family: 'Share Tech Mono', monospace; font-size: 0.65rem; }}
.chg-same  {{ color: {T['muted']}; font-family: 'Share Tech Mono', monospace; font-size: 0.65rem; }}

/* ── Progress bar ── */
.stProgress > div > div > div > div {{
    background: linear-gradient(to right, {T['violet']}, {T['cyan']}) !important;
    border-radius: 2px !important;
}}

/* ── Empty state ── */
.empty-state {{
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-height: 380px;
    gap: 0.75rem;
}}
.empty-icon {{ font-size: 2.5rem; opacity: 0.2; }}
.empty-text {{
    font-family: 'Rajdhani', sans-serif;
    font-size: 0.88rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {T['muted']};
    opacity: 0.55;
    text-align: center;
    line-height: 1.7;
}}

/* ── Section heading ── */
.sec-head {{
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid {T['border']};
}}
.sec-icon {{
    width: 24px; height: 24px;
    background: {T['violet']};
    border-radius: 5px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.68rem;
    flex-shrink: 0;
}}
.sec-text {{
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.58rem;
    font-weight: 600;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: {T['muted']};
}}

/* ── Divider ── */
.h-rule {{ border: none; border-top: 1px solid {T['border']}; margin: 1.25rem 0; }}

/* ── Footer ── */
.app-footer {{
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.55rem;
    letter-spacing: 0.1em;
    color: {T['muted']};
    opacity: 0.6;
    text-align: center;
    margin-top: 2.5rem;
    padding-top: 1rem;
    border-top: 1px solid {T['border']};
}}

/* Results animation */
.results-wrap {{ animation: fadeUp 0.35s ease both; }}
@keyframes fadeUp {{
    from {{ opacity: 0; transform: translateY(10px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
}}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# LOAD ARTIFACTS  (100% preserved)
# ──────────────────────────────────────────────────────────────────────────────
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
    model = scaler = le = None

# ──────────────────────────────────────────────────────────────────────────────
# MASTHEAD
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="masthead">
  <div class="masthead-left">
    <div class="masthead-tag">PSO · AdaBoost · Predictive Analytics</div>
    <div class="masthead-title">
      ML-Based Mobile Data Usage Predictor &amp; <em>Consumption Optimizer</em>
    </div>
    <div class="masthead-sub">
      Department of Computer Engineering &nbsp;·&nbsp; Federal Polytechnic Nekede, Owerri
    </div>
  </div>
  <div class="masthead-badges">
    Algorithm <span class="mbadge">Particle Swarm</span><br>
    Model     <span class="mbadge">AdaBoost</span><br>
    Dataset   <span class="mbadge">Mobile Devices</span>
  </div>
</div>
""", unsafe_allow_html=True)

if not artifacts_ok:
    st.error(f"Could not load model artifacts: `{load_err}`")
    st.info("Ensure `results/adaboost_best_model.pkl`, `results/scaler.pkl`, and `results/label_encoders.pkl` exist alongside this app.")
    st.stop()

# ──────────────────────────────────────────────────────────────────────────────
# SIDEBAR DIAGNOSTIC
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("---")
    st.markdown("### 🔍 Model Diagnostics")
    st.success(f"Model: `{type(model).__name__}`")
    st.info(f"Scaler: `{type(scaler).__name__}`")
    st.caption(f"Label encoders: `{list(le.keys())}`")

# ──────────────────────────────────────────────────────────────────────────────
# TWO-COLUMN LAYOUT
# ──────────────────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

# ═══════════════════════════════════════════════════════════════════
# LEFT COLUMN — Inputs  (100% preserved)
# ═══════════════════════════════════════════════════════════════════
with col_left:
    st.markdown('<div class="col-label">Device Configuration</div>', unsafe_allow_html=True)

    st.markdown('<div class="input-panel"><div class="input-panel-title">User Profile</div>', unsafe_allow_html=True)
    ia1, ia2 = st.columns(2)
    with ia1:
        device_model   = st.selectbox("Device Model",     le["device_model"].classes_)
        gender         = st.selectbox("Gender",           le["gender"].classes_)
    with ia2:
        os             = st.selectbox("Operating System", le["os"].classes_)
        user_behaviour = st.selectbox("User Behaviour",   le["user_behaviour"].classes_)
    st.markdown('</div>', unsafe_allow_html=True)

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

    st.markdown('<div class="col-label" style="margin-top:1.25rem">PSO Search Bounds</div>', unsafe_allow_html=True)
    st.markdown('<div class="bounds-panel">', unsafe_allow_html=True)
    bc1, bc2 = st.columns(2)
    with bc1:
        app_r  = st.slider("App Usage Range",     0,   600,  (0, 600))
        scr_r  = st.slider("Screen Time Range",   0.0, 15.0, (0.0, 15.0), step=0.5)
        bat_r  = st.slider("Battery Drain Range", 100, 4000, (100, 4000))
    with bc2:
        apps_r = st.slider("Apps Installed Range", 1,  200,  (1,  200))
        age_r  = st.slider("Age Range",           10,   80,  (10,  80))
    st.markdown('</div>', unsafe_allow_html=True)

    go = st.button("📱  Predict & Optimize Data Usage", use_container_width=True)

# ═══════════════════════════════════════════════════════════════════
# LOGIC — runs on button press  (100% preserved)
# ═══════════════════════════════════════════════════════════════════
if go:
    dev_enc = int(le["device_model"].transform([device_model])[0])
    os_enc  = int(le["os"].transform([os])[0])
    gen_enc = int(le["gender"].transform([gender])[0])
    beh_enc = int(le["user_behaviour"].transform([user_behaviour])[0])

    raw = np.array([[dev_enc, os_enc,
                     float(app_usage_time), float(screen_time), float(battery_drain),
                     float(num_apps), float(age),
                     gen_enc, beh_enc]], dtype=float)

    scaled_in = scaler.transform(raw)
    pred_val  = float(model.predict(scaled_in)[0])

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

    for i in range(len(lb)):
        if lb[i] >= ub[i]:
            ub[i] = lb[i] + 1e-6

    def pso_objective(x):
        return float(model.predict(np.array(x).reshape(1, -1))[0])

    # PSO progress UI
    with col_right:
        st.markdown('<div class="pso-progress-card">', unsafe_allow_html=True)
        st.markdown('<div class="pso-progress-title">🔄 Particle Swarm Optimisation Running</div>', unsafe_allow_html=True)
        pbar = st.progress(0, text="Initialising swarm — 30 particles · 50 iterations…")
        st.markdown('</div>', unsafe_allow_html=True)

    best_x_sc, best_y_raw = pso(pso_objective, lb, ub, swarmsize=30, maxiter=50, debug=False)

    best_x_raw      = scaler.inverse_transform(best_x_sc.reshape(1, -1))[0]
    best_x_raw[0]   = int(np.clip(round(best_x_raw[0]), 0, n_dev-1))
    best_x_raw[1]   = int(np.clip(round(best_x_raw[1]), 0, n_os-1))
    best_x_raw[7]   = int(np.clip(round(best_x_raw[7]), 0, n_gen-1))
    best_x_raw[8]   = int(np.clip(round(best_x_raw[8]), 0, n_beh-1))

    best_rescaled   = scaler.transform(best_x_raw.reshape(1, -1))
    best_y          = float(model.predict(best_rescaled)[0])

    with col_right:
        pbar.progress(1.0, text="Optimisation complete ✓")

    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    st.session_state.update({
        "pred_val":  pred_val,
        "best_y":    best_y,
        "best_x":    best_x_raw,
        "input_raw": raw[0],
        "bounds":    (app_r, scr_r, bat_r, apps_r, age_r),
        "timestamp": ts,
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
        ts        = st.session_state.get("timestamp", "")
        app_r, scr_r, bat_r, apps_r, age_r = st.session_state["bounds"]

        reduction = pred_val - best_y
        pct       = (reduction / pred_val * 100) if pred_val else 0
        b_cls     = "pos" if reduction >= 0 else "neg"
        b_txt     = (f"▼ {reduction:.1f} MB saved  ({pct:.1f}% less)" if reduction >= 0
                     else f"▲ +{abs(reduction):.1f} MB  ({abs(pct):.1f}% more)")

        # Info chips
        st.markdown(f"""
        <div class="info-row">
          <div class="info-chip">Run: <strong>{ts}</strong></div>
          <div class="info-chip">Model: <strong>{type(model).__name__}</strong></div>
          <div class="info-chip">Swarm: <strong>30 × 50</strong></div>
          <div class="info-chip">Saving: <strong>{reduction:.1f} MB/day</strong></div>
        </div>
        """, unsafe_allow_html=True)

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

        # Decode helper  (100% preserved)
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
                rng  = max(float(hi) - float(lo), 1e-9)
                w_y  = max(0, min(100, int((float(your_raw) - float(lo)) / rng * 100)))
                w_o  = max(0, min(100, int((float(opt_raw)  - float(lo)) / rng * 100)))
                b_y  = f'<div class="bar-track"><div class="bar-curr" style="width:{w_y}%"></div></div>'
                b_o  = f'<div class="bar-track"><div class="bar-opt"  style="width:{w_o}%"></div></div>'
            else:
                b_y = b_o = ""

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
              <td>{your_str}{b_y}</td>
              <td>{opt_str}{b_o}</td>
              <td>{chg}</td>
            </tr>"""

        st.markdown(f"""
        <div class="cmp-wrap">
          <table class="cmp-table">
            <thead>
              <tr>
                <th>Feature</th>
                <th style="color:{T['cyan']}">Your Config</th>
                <th style="color:{T['violet2']}">Optimal</th>
                <th>Change</th>
              </tr>
            </thead>
            <tbody>{rows_html}</tbody>
          </table>
        </div>
        """, unsafe_allow_html=True)

        # ── EXPORTS ──────────────────────────────────────────────────────────
        st.markdown('<div class="h-rule"></div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="sec-head">
          <div class="sec-icon">💾</div>
          <span class="sec-text">Export Results</span>
        </div>
        """, unsafe_allow_html=True)

        ex1, ex2 = st.columns(2, gap="medium")

        # CSV
        with ex1:
            csv_buf = io.StringIO()
            writer  = csv.writer(csv_buf)
            writer.writerow(["DataPulse · Mobile Usage Optimization Report"])
            writer.writerow([f"Generated: {ts}"])
            writer.writerow(["Model: AdaBoost  |  Optimiser: PSO (30 particles × 50 iterations)"])
            writer.writerow([])
            writer.writerow(["=== PREDICTION SUMMARY ==="])
            writer.writerow(["Metric",              "Value"])
            writer.writerow(["Predicted Usage",     f"{pred_val:.1f} MB/day"])
            writer.writerow(["Optimal Usage",       f"{best_y:.1f} MB/day"])
            writer.writerow(["Estimated Saving",    f"{reduction:.1f} MB/day ({pct:.1f}%)"])
            writer.writerow([])
            writer.writerow(["=== FEATURE COMPARISON ==="])
            writer.writerow(["Feature", "Your Value", "Optimal Value", "Change"])
            for name, your_str, opt_str, lo, hi, your_raw, opt_raw in feat_rows:
                delta = float(opt_raw) - float(your_raw)
                writer.writerow([name, your_str, opt_str, f"{delta:+.2f}" if lo is not None else "—"])
            writer.writerow([])
            writer.writerow([f"Department of Computer Engineering · Federal Polytechnic Nekede, Owerri"])

            st.download_button(
                label     = "⬇️  Download CSV Report",
                data      = csv_buf.getvalue().encode(),
                file_name = f"datapulse_report_{ts.replace(' ','_').replace(':','-')}.csv",
                mime      = "text/csv",
                use_container_width=True,
            )

        # PDF
        with ex2:
            def build_pdf() -> bytes:
                try:
                    from reportlab.lib.pagesizes import A4
                    from reportlab.lib import colors
                    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
                    from reportlab.lib.units import cm
                    from reportlab.platypus import (
                        SimpleDocTemplate, Paragraph, Spacer,
                        Table, TableStyle, HRFlowable,
                    )

                    buf = io.BytesIO()
                    doc = SimpleDocTemplate(buf, pagesize=A4,
                                            leftMargin=2*cm, rightMargin=2*cm,
                                            topMargin=2*cm, bottomMargin=2*cm)
                    styles = getSampleStyleSheet()
                    story  = []

                    vio_rl = colors.HexColor("#5b21b6" if not dark else "#7c5cfc")
                    cyn_rl = colors.HexColor("#0e7490" if not dark else "#22d3ee")
                    ink_rl = colors.HexColor("#0f172a")

                    h1 = ParagraphStyle("H1", parent=styles["Heading1"],
                                         fontSize=18, textColor=ink_rl, spaceAfter=4)
                    h2 = ParagraphStyle("H2", parent=styles["Heading2"],
                                         fontSize=10, textColor=vio_rl,
                                         fontName="Helvetica-Bold",
                                         spaceBefore=14, spaceAfter=4)
                    body = ParagraphStyle("Body", parent=styles["Normal"],
                                          fontSize=9, textColor=colors.HexColor("#334155"),
                                          leading=14)

                    story.append(Paragraph("DataPulse · Mobile Usage Optimization Report", h1))
                    story.append(Paragraph(
                        "Department of Computer Engineering · Federal Polytechnic Nekede, Owerri", body))
                    story.append(HRFlowable(width="100%", thickness=2,
                                             color=vio_rl, spaceAfter=10))
                    story.append(Paragraph(f"Generated: {ts}", body))
                    story.append(Spacer(1, 10))

                    # Summary table
                    story.append(Paragraph("Prediction Summary", h2))
                    summ = [
                        ["Metric", "Value"],
                        ["Predicted Data Usage", f"{pred_val:.1f} MB/day"],
                        ["Optimal Data Usage",   f"{best_y:.1f} MB/day"],
                        ["Estimated Saving",     f"{reduction:.1f} MB/day ({pct:.1f}%)"],
                    ]
                    t = Table(summ, colWidths=[8*cm, 8.5*cm])
                    t.setStyle(TableStyle([
                        ("BACKGROUND",    (0, 0), (-1, 0), vio_rl),
                        ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
                        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE",      (0, 0), (-1, 0), 9),
                        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
                        ("FONTSIZE",      (0, 1), (-1, -1), 9),
                        ("ROWBACKGROUNDS",(0, 1), (-1, -1),
                         [colors.HexColor("#f8fafc"), colors.white]),
                        ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
                        ("TOPPADDING",    (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
                    ]))
                    story.append(t)
                    story.append(Spacer(1, 8))

                    # Feature comparison
                    story.append(Paragraph("Feature Comparison", h2))
                    feat_data = [["Feature", "Your Value", "Optimal", "Change"]]
                    for name, your_str, opt_str, lo, hi, your_raw, opt_raw in feat_rows:
                        delta = float(opt_raw) - float(your_raw)
                        chg   = f"{delta:+.2f}" if lo is not None else "—"
                        feat_data.append([name, your_str, opt_str, chg])
                    ft = Table(feat_data, colWidths=[4.5*cm, 4*cm, 4*cm, 4*cm])
                    ft.setStyle(TableStyle([
                        ("BACKGROUND",    (0, 0), (-1, 0), cyn_rl),
                        ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
                        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE",      (0, 0), (-1, 0), 9),
                        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
                        ("FONTSIZE",      (0, 1), (-1, -1), 9),
                        ("ROWBACKGROUNDS",(0, 1), (-1, -1),
                         [colors.HexColor("#f0f9ff"), colors.white]),
                        ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
                        ("TOPPADDING",    (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
                    ]))
                    story.append(ft)
                    story.append(Spacer(1, 14))

                    story.append(HRFlowable(width="100%", thickness=0.5,
                                             color=colors.HexColor("#cbd5e1"), spaceBefore=4))
                    story.append(Paragraph(
                        "Model: AdaBoost Regressor · Optimiser: PSO (30 particles × 50 iterations) · "
                        "Dataset: Mobile Device Usage", body))

                    doc.build(story)
                    return buf.getvalue()

                except ImportError:
                    fallback = (
                        f"DataPulse Report\n"
                        f"Generated: {ts}\n"
                        f"Predicted: {pred_val:.1f} MB/day\n"
                        f"Optimal:   {best_y:.1f} MB/day\n"
                        f"Saving:    {reduction:.1f} MB/day ({pct:.1f}%)\n"
                        f"(Install reportlab for full PDF output)"
                    )
                    return fallback.encode()

            st.download_button(
                label     = "⬇️  Download PDF Report",
                data      = build_pdf(),
                file_name = f"datapulse_report_{ts.replace(' ','_').replace(':','-')}.pdf",
                mime      = "application/pdf",
                use_container_width=True,
            )

# ──────────────────────────────────────────────────────────────────────────────
# FOOTER
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-footer">
    Model: AdaBoost Regressor &nbsp;·&nbsp;
    Optimiser: Particle Swarm Optimisation (30 particles · 50 iterations) &nbsp;·&nbsp;
    Dataset: Mobile Device Usage &nbsp;·&nbsp;
    Federal Polytechnic Nekede, Owerri
</div>
""", unsafe_allow_html=True)