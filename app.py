import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PlacePredict — Placement Analytics",
    page_icon="▣",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

# ==========================================
# HIGH-CONTRAST DESIGN TOKENS
# ==========================================

NAVY = "#0F172A"          # Deep Navy Headings & Input Text
SLATE_800 = "#1E293B"     # Primary Body Text
SLATE_600 = "#475569"     # Secondary Descriptions
SLATE_500 = "#64748B"     # Subtle Captions
BORDER = "#CBD5E1"        # Crisp Visible Card & Input Borders
BORDER_SOFT = "#E2E8F0"   # Internal Divider Lines
BG_PAGE = "#F1F5F9"       # Cool Light Gray Page Canvas
BG_CARD = "#FFFFFF"       # Pure White Surface
BLUE_PRIMARY = "#1D4ED8"  # High-Contrast Royal Blue
BLUE_HOVER = "#1E40AF"    # Deep Hover Blue
BLUE_TINT = "#DBEAFE"     # Active Nav Fill
GREEN_DARK = "#065F46"
GREEN_BG = "#ECFDF5"
AMBER_DARK = "#92400E"
AMBER_BG = "#FFFBEB"

# ==========================================
# COMPLETE LIGHT-MODE UI OVERRIDE
# ==========================================

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

    :root {{
        color-scheme: light !important;
    }}

    html, body, .stApp {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background-color: {BG_PAGE} !important;
        color: {SLATE_800} !important;
    }}

    /* Hide default Streamlit footer & menu */
    #MainMenu, footer, [data-testid="stDecoration"] {{
        display: none !important;
    }}

    [data-testid="stHeader"] {{
        background-color: {BG_PAGE} !important;
        border-bottom: 1px solid {BORDER_SOFT} !important;
    }}

    /* Generous top padding so nothing hides behind top bar */
    .block-container {{
        max-width: 1400px !important;
        padding: 4.5rem 2.25rem 3rem 2.25rem !important;
    }}

    /* ==========================================
       SIDEBAR (HIGH CONTRAST, CLEAN TABS)
       ========================================== */
    [data-testid="stSidebar"] {{
        background-color: {BG_CARD} !important;
        border-right: 1px solid {BORDER} !important;
    }}

    [data-testid="stSidebar"] > div:first-child {{
        padding: 1.5rem 1rem !important;
    }}

    [data-testid="stSidebar"] * {{
        color: {SLATE_800} !important;
    }}

    .sb-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 4px 8px 16px 8px;
        border-bottom: 1px solid {BORDER_SOFT};
        margin-bottom: 16px;
    }}

    .sb-logo {{
        display: flex;
        align-items: center;
        gap: 10px;
    }}

    .sb-badge {{
        background-color: {BLUE_PRIMARY} !important;
        color: #FFFFFF !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-weight: 600 !important;
        font-size: 13px !important;
        padding: 4px 8px;
        border-radius: 6px;
    }}

    .sb-title {{
        font-size: 16px !important;
        font-weight: 700 !important;
        color: {NAVY} !important;
        letter-spacing: -0.02em;
    }}

    .sb-tag {{
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 11px !important;
        font-weight: 600 !important;
        background: {BG_PAGE} !important;
        border: 1px solid {BORDER} !important;
        padding: 2px 6px;
        border-radius: 4px;
        color: {SLATE_600} !important;
    }}

    .sb-section {{
        font-size: 11px !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {SLATE_500} !important;
        padding: 4px 10px 8px 10px;
    }}

    /* Remove native radio circles & style as crisp pills */
    [data-testid="stSidebar"] [role="radiogroup"] {{
        gap: 4px !important;
    }}

    [data-testid="stSidebar"] [role="radiogroup"] label {{
        background-color: transparent !important;
        padding: 10px 12px !important;
        border-radius: 8px !important;
        border: 1px solid transparent !important;
        width: 100% !important;
        margin: 0 !important;
        transition: all 0.15s ease !important;
    }}

    [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child,
    [data-testid="stSidebar"] [role="radiogroup"] input {{
        display: none !important;
    }}

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
        background-color: {BG_PAGE} !important;
    }}

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
        background-color: {BLUE_TINT} !important;
        border-color: #93C5FD !important;
    }}

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{
        color: {BLUE_PRIMARY} !important;
        font-weight: 700 !important;
    }}

    .sb-status-box {{
        background-color: {BG_PAGE} !important;
        border: 1px solid {BORDER} !important;
        border-radius: 8px;
        padding: 12px;
    }}

    .sb-status-title {{
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 12.5px !important;
        font-weight: 700 !important;
        color: {NAVY} !important;
        margin-bottom: 8px;
    }}

    .sb-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #10B981 !important;
    }}

    .sb-row {{
        display: flex;
        justify-content: space-between;
        font-size: 12px !important;
        padding: 5px 0;
        border-top: 1px solid {BORDER_SOFT};
    }}

    .sb-row span:first-child {{
        color: {SLATE_600} !important;
    }}

    .sb-row span:last-child {{
        font-family: 'JetBrains Mono', monospace !important;
        font-weight: 600 !important;
        color: {NAVY} !important;
    }}

    /* ==========================================
       PAGE HEADERS & BANNERS
       ========================================== */
    .crumb {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 600;
        color: {BLUE_PRIMARY};
        margin-bottom: 4px;
    }}

    .page-title {{
        font-size: 28px;
        font-weight: 700;
        color: {NAVY};
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.2;
    }}

    .page-sub {{
        font-size: 14.5px;
        color: {SLATE_600};
        margin: 6px 0 0 0;
    }}

    .info-banner {{
        background-color: {BG_CARD};
        border: 1px solid {BORDER};
        border-left: 4px solid {BLUE_PRIMARY};
        border-radius: 8px;
        padding: 12px 16px;
        font-size: 13px;
        color: {SLATE_800};
        margin: 16px 0 20px 0;
    }}

    /* ==========================================
       CARDS & METRICS
       ========================================== */
    [data-testid="stMetric"] {{
        background-color: {BG_CARD} !important;
        border: 1px solid {BORDER} !important;
        border-radius: 10px !important;
        padding: 18px 20px !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
    }}

    [data-testid="stMetricLabel"] {{
        font-size: 12px !important;
        font-weight: 700 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.04em !important;
        color: {SLATE_600} !important;
    }}

    [data-testid="stMetricValue"] {{
        font-size: 28px !important;
        font-weight: 700 !important;
        color: {NAVY} !important;
    }}

    [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: {BG_CARD} !important;
        border: 1px solid {BORDER} !important;
        border-radius: 10px !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
    }}

    .card-head {{
        font-size: 15px;
        font-weight: 700;
        color: {NAVY};
        margin-bottom: 2px;
    }}

    .card-sub {{
        font-size: 12.5px;
        color: {SLATE_600};
        margin-bottom: 10px;
    }}

    /* ==========================================
       FORMS, NUMBER INPUTS & SLIDERS (100% VISIBLE)
       ========================================== */
    [data-testid="stForm"] {{
        background-color: {BG_CARD} !important;
        border: 1px solid {BORDER} !important;
        border-radius: 10px !important;
        padding: 24px 28px !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
    }}

    .form-sec-title {{
        font-size: 16px;
        font-weight: 700;
        color: {NAVY};
        border-bottom: 1px solid {BORDER_SOFT};
        padding-bottom: 8px;
        margin-bottom: 14px;
    }}

    .form-sec-title span {{
        font-size: 12.5px;
        font-weight: 400;
        color: {SLATE_600};
        float: right;
    }}

    /* Labels */
    [data-testid="stNumberInput"] label p,
    [data-testid="stSlider"] label p,
    [data-testid="stSelectbox"] label p {{
        color: {NAVY} !important;
        font-size: 13.5px !important;
        font-weight: 600 !important;
    }}

    /* Force pure white input boxes with bold dark navy numbers */
    [data-testid="stNumberInput"] div[data-baseweb="input"],
    [data-testid="stNumberInput"] div[data-baseweb="base-input"] {{
        background-color: #FFFFFF !important;
        border: 1.5px solid {BORDER} !important;
        border-radius: 8px !important;
    }}

    [data-testid="stNumberInput"] input {{
        background-color: #FFFFFF !important;
        color: {NAVY} !important;
        -webkit-text-fill-color: {NAVY} !important;
        font-size: 15px !important;
        font-weight: 600 !important;
    }}

    /* Stepper +/- buttons */
    [data-testid="stNumberInput"] button {{
        background-color: {BG_PAGE} !important;
        color: {NAVY} !important;
        border-left: 1px solid {BORDER} !important;
    }}

    [data-testid="stNumberInput"] button:hover {{
        background-color: {BLUE_TINT} !important;
    }}

    [data-testid="stNumberInput"] button svg {{
        fill: {NAVY} !important;
    }}

    /* Selectbox */
    [data-baseweb="select"] > div {{
        background-color: #FFFFFF !important;
        border: 1.5px solid {BORDER} !important;
        border-radius: 8px !important;
        color: {NAVY} !important;
    }}

    [data-baseweb="select"] * {{
        color: {NAVY} !important;
    }}

    /* Blue Sliders (Override Streamlit Red completely) */
    [data-testid="stSlider"] [role="slider"] {{
        background-color: {BLUE_PRIMARY} !important;
        border: 2px solid #FFFFFF !important;
    }}

    [data-testid="stSlider"] [data-testid="stSliderThumbValue"] {{
        color: {BLUE_PRIMARY} !important;
        font-weight: 700 !important;
    }}

    [data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div:first-child {{
        background-color: {BLUE_PRIMARY} !important;
    }}

    /* Buttons */
    .stButton > button,
    .stFormSubmitButton > button {{
        background-color: {BLUE_PRIMARY} !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.65rem 1.4rem !important;
        font-size: 14px !important;
        font-weight: 600 !important;
    }}

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {{
        background-color: {BLUE_HOVER} !important;
    }}

    .stDownloadButton > button {{
        background-color: #FFFFFF !important;
        color: {NAVY} !important;
        border: 1.5px solid {BORDER} !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }}

    .stDownloadButton > button:hover {{
        border-color: {BLUE_PRIMARY} !important;
        color: {BLUE_PRIMARY} !important;
    }}

    /* Outcome & Recommendations */
    .res-pass {{
        background-color: {GREEN_BG};
        border: 1px solid #6EE7B7;
        border-left: 5px solid #059669;
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 16px;
    }}

    .res-warn {{
        background-color: {AMBER_BG};
        border: 1px solid #FCD34D;
        border-left: 5px solid #D97706;
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 16px;
    }}

    .res-title {{
        font-size: 16px;
        font-weight: 700;
        color: {NAVY};
        margin-bottom: 4px;
    }}

    .res-desc {{
        font-size: 13.5px;
        color: {SLATE_800};
    }}

    .plan-item {{
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 12px 4px;
        border-bottom: 1px solid {BORDER_SOFT};
    }}

    .plan-item:last-child {{
        border-bottom: none;
    }}

    .plan-num {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 700;
        color: {BLUE_PRIMARY};
        background-color: {BLUE_TINT};
        padding: 3px 8px;
        border-radius: 5px;
    }}

    .plan-text {{
        font-size: 14px;
        font-weight: 500;
        color: {NAVY};
    }}

    @media (max-width: 768px) {{
        .block-container {{
            padding: 3.75rem 1rem 2rem 1rem !important;
        }}
        .form-sec-title span {{
            display: none;
        }}
    }}

    /* Subtle motion, with reduced-motion accessibility support */
    @keyframes pp-enter {{
        from {{ opacity: 0; transform: translateY(7px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes pp-pulse {{
        0%, 100% {{ box-shadow: 0 0 0 0 rgba(16,185,129,0.20); }}
        50% {{ box-shadow: 0 0 0 4px rgba(16,185,129,0.08); }}
    }}
    .page-title, .page-sub, .info-banner, .res-pass, .res-warn {{
        animation: pp-enter 320ms ease-out both;
    }}
    [data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"] {{
        transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
    }}
    [data-testid="stMetric"]:hover, [data-testid="stVerticalBlockBorderWrapper"]:hover {{
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(15,23,42,0.08) !important;
    }}
    .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{
        transition: background-color 160ms ease, transform 160ms ease, box-shadow 160ms ease;
    }}
    .stButton > button:active, .stFormSubmitButton > button:active, .stDownloadButton > button:active {{
        transform: scale(0.98);
    }}
    [data-testid="stNumberInput"] div[data-baseweb="input"]:focus-within {{
        border-color: {BLUE_PRIMARY} !important;
        box-shadow: 0 0 0 3px rgba(29,78,216,0.12);
    }}
    .sb-dot {{ animation: pp-pulse 2.6s ease-in-out infinite; }}
    @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{ animation: none !important; transition: none !important; }}
    }}
    [data-testid="stIconMaterial"], .material-symbols-rounded {{
        font-family: "Material Symbols Rounded" !important;
        font-weight: normal !important;
        font-style: normal !important;
        font-size: 24px !important;
        font-feature-settings: "liga" !important;
        color: #0F172A !important;
        opacity: 1 !important;
        visibility: visible !important;
    }}
    [data-testid="stTextInput"] input {{
        background-color: #FFFFFF !important;
        color: {NAVY} !important;
        -webkit-text-fill-color: {NAVY} !important;
    }}
    [data-testid="stTextInput"] [data-baseweb="input"] {{
        background-color: #FFFFFF !important;
        border: 1.5px solid {BORDER} !important;
        border-radius: 8px !important;
    }}

    /* Student name input styling */
[data-testid="stTextInput"] label p {{
    color: #0F172A !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
}}

[data-testid="stTextInput"] div[data-baseweb="input"] {{
    background-color: #FFFFFF !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 8px !important;
}}

[data-testid="stTextInput"] input {{
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}}

[data-testid="stTextInput"] input::placeholder {{
    color: #64748B !important;
    -webkit-text-fill-color: #64748B !important;
    font-weight: 400 !important;
    opacity: 1 !important;
}}

[data-testid="stTextInput"] [data-baseweb="input"]:focus-within {{
    border-color: #1D4ED8 !important;
    box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.10) !important;
}}


</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD ARTIFACTS
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "placement_data.csv")


@st.cache_data
def load_results():
    with open(BASE_DIR / "model_results.json", encoding="utf-8") as file:
        return json.load(file)


try:
    model = load_model()
    df = load_data()
    model_info = load_results()
except FileNotFoundError:
    st.error(
        "Required model artifacts (`model.pkl`, `placement_data.csv`, `model_results.json`) "
        "are missing. Run `generate_dataset.py` and `train_model.py` first."
    )
    st.stop()

best_model = model_info["best_model"]
results = model_info["results"]

# ==========================================
# UI HELPERS
# ==========================================

def render_header(crumb: str, title: str, subtitle: str):
    st.markdown(f"""
    <div>
        <div class="crumb">PLACEPREDICT / {crumb}</div>
        <h1 class="page-title">{title}</h1>
        <p class="page-sub">{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def render_notice():
    st.markdown("""
    <div class="info-banner">
        <strong>Dataset & Model Note:</strong> Predictions and analytics are computed using an experimental ML model trained on synthetic student records and should be used for career preparation guidance rather than guaranteed hiring outcomes.
    </div>
    """, unsafe_allow_html=True)


def style_chart(fig, height=330):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_CARD,
        font=dict(family="Inter, sans-serif", size=12, color=SLATE_800),
        margin=dict(l=16, r=16, t=24, b=20),
        height=height,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.22,
            xanchor="left",
            x=0,
            font=dict(size=12, color=SLATE_800)
        ),
        hoverlabel=dict(bgcolor=NAVY, font_color="#FFFFFF", font_size=12)
    )
    fig.update_xaxes(gridcolor="#E2E8F0", linecolor=BORDER, zeroline=False, tickfont=dict(color=SLATE_600))
    fig.update_yaxes(gridcolor="#E2E8F0", linecolor=BORDER, zeroline=False, tickfont=dict(color=SLATE_600))
    return fig


def show_chart(fig):
    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None,
        config={"displayModeBar": False, "responsive": True}
    )


# ==========================================
# SIDEBAR
# ==========================================

NAV_ITEMS = {
    "Overview": "Overview Dashboard",
    "Placement Prediction": "Placement Prediction",
    "Model Performance": "Model Performance",
    "Dataset Analytics": "Dataset Analytics",
    "About Project": "About Project"
}

if "navigation" not in st.session_state:
    st.session_state.navigation = "Overview"


def switch_page(target: str):
    st.session_state.navigation = target


with st.sidebar:
    st.markdown("""
    <div class="sb-header">
        <div class="sb-logo">
            <span class="sb-badge">PP</span>
            <span class="sb-title">PlacePredict</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sb-section">Navigation</div>', unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        options=list(NAV_ITEMS.keys()),
        format_func=lambda k: NAV_ITEMS[k],
        key="navigation",
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown('<div class="sb-section">System Status</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="sb-status-box">
        <div class="sb-status-title">
            <span class="sb-dot"></span>
            Model Online
        </div>
        <div class="sb-row">
            <span>Algorithm</span>
            <span>{best_model}</span>
        </div>
        <div class="sb-row">
            <span>Accuracy</span>
            <span>{results[best_model]['accuracy'] * 100:.2f}%</span>
        </div>
        <div class="sb-row">
            <span>Dataset</span>
            <span>{len(df):,} rows</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.caption("PlacePredict AI · Student Career Analytics")


# ==========================================
# PAGE 1: OVERVIEW DASHBOARD
# ==========================================

if page == "Overview":

    col_head, col_btn = st.columns([4, 1.3], vertical_alignment="center")
    with col_head:
        render_header(
            "OVERVIEW",
            "Student Placement Dashboard",
            "Track dataset placement baselines, compare trained ML classifiers, and evaluate individual readiness."
        )
    with col_btn:
        st.button(
            "New Assessment →",
            on_click=switch_page,
            args=("Placement Prediction",),
            use_container_width=True
        )

    render_notice()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Student Records", f"{len(df):,}")
    k2.metric("Placement Rate", f"{df['placed'].mean() * 100:.1f}%")
    k3.metric("Selected Model Accuracy", f"{results[best_model]['accuracy'] * 100:.2f}%")
    k4.metric("ML Algorithms", f"{len(results)}")

    st.write("")

    c_left, c_right = st.columns(2)

    with c_left:
        with st.container(border=True):
            st.markdown('<div class="card-head">Placement Outcome Distribution</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Placed vs. Not Placed student split</div>', unsafe_allow_html=True)

            counts = (
                df["placed"]
                .value_counts()
                .rename(index={0: "Not Placed", 1: "Placed"})
                .reset_index()
            )
            counts.columns = ["Status", "Students"]

            fig_pie = px.pie(
                counts,
                names="Status",
                values="Students",
                hole=0.72,
                color="Status",
                color_discrete_map={"Placed": BLUE_PRIMARY, "Not Placed": "#94A3B8"}
            )
            fig_pie.update_traces(textinfo="percent", textposition="inside", textfont=dict(color="#FFFFFF", size=12))
            fig_pie.add_annotation(
                text=f"<b>{len(df):,}</b><br><span style='font-size:12px;color:{SLATE_600}'>Students</span>",
                x=0.5, y=0.5, showarrow=False, font=dict(size=18, color=NAVY)
            )
            show_chart(style_chart(fig_pie, 320))

    with c_right:
        with st.container(border=True):
            st.markdown('<div class="card-head">ML Algorithm Comparison</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Independent test accuracy across models</div>', unsafe_allow_html=True)

            perf_df = pd.DataFrame({
                "Model": list(results.keys()),
                "Accuracy": [r["accuracy"] * 100 for r in results.values()]
            })

            fig_bar = go.Figure(go.Bar(
                x=perf_df["Model"],
                y=perf_df["Accuracy"],
                marker_color=[BLUE_PRIMARY if m == best_model else "#93C5FD" for m in perf_df["Model"]],
                text=[f"{v:.2f}%" for v in perf_df["Accuracy"]],
                textposition="outside",
                textfont=dict(color=NAVY, size=12, weight="bold"),
                cliponaxis=False
            ))
            fig_bar.update_layout(yaxis_range=[0, 106], yaxis_title="Accuracy (%)", showlegend=False, bargap=0.45)
            show_chart(style_chart(fig_bar, 320))

    st.write("")
    st.markdown("#### Platform Modules")

    m1, m2, m3 = st.columns(3)
    with m1:
        with st.container(border=True):
            st.markdown('<div class="card-head">01. Placement Prediction</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="card-sub" style="margin-bottom:0;">Enter 10 student parameters to calculate placement probability, readiness score, and action steps.</div>',
                unsafe_allow_html=True
            )
    with m2:
        with st.container(border=True):
            st.markdown('<div class="card-head">02. Model Performance</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="card-sub" style="margin-bottom:0;">Inspect precision, recall, F1 scores, and confusion matrices for five classifiers.</div>',
                unsafe_allow_html=True
            )
    with m3:
        with st.container(border=True):
            st.markdown('<div class="card-head">03. Dataset Analytics</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="card-sub" style="margin-bottom:0;">Explore CGPA histograms, aptitude vs. technical scatter plots, correlation heatmaps, and CSV exports.</div>',
                unsafe_allow_html=True
            )


# ==========================================
# PAGE 2: PLACEMENT PREDICTION
# ==========================================

elif page == "Placement Prediction":

    render_header(
        "PREDICTION",
        "Student Placement & Readiness Assessment",
        "Fill in the student profile below to run placement inference and generate a personalized action plan."
    )

    render_notice()

    with st.form("prediction_form"):
        st.markdown(' <div class="form-sec-title">Student Information</div>', unsafe_allow_html=True)
        student_name = st.text_input("Student Name (Optional)", placeholder="Enter your full name", max_chars=100).strip()
        st.caption("Used only to personalize this assessment and report, not for ML prediction.")
        st.write("")
        st.markdown(
            '<div class="form-sec-title">1. Academic Information <span>Undergraduate & secondary school scores</span></div>',
            unsafe_allow_html=True
        )
        a1, a2, a3 = st.columns(3)
        cgpa = a1.number_input("CGPA (0.0 – 10.0)", min_value=0.0, max_value=10.0, value=8.0, step=0.1)
        ssc = a2.number_input("Class 10 Percentage (%)", min_value=0.0, max_value=100.0, value=80.0, step=0.5)
        hsc = a3.number_input("Class 12 Percentage (%)", min_value=0.0, max_value=100.0, value=80.0, step=0.5)

        st.write("")
        st.markdown(
            '<div class="form-sec-title">2. Experience & Achievements <span>Internships, projects & certifications</span></div>',
            unsafe_allow_html=True
        )
        e1, e2, e3 = st.columns(3)
        internships = e1.number_input("Internships Completed", min_value=0, max_value=10, value=1, step=1)
        projects = e2.number_input("Projects Built", min_value=0, max_value=20, value=3, step=1)
        certifications = e3.number_input("Certifications Earned", min_value=0, max_value=20, value=2, step=1)

        st.write("")
        st.markdown(
            '<div class="form-sec-title">3. Skills Assessment <span>Aptitude, technical, communication & backlogs</span></div>',
            unsafe_allow_html=True
        )
        s1, s2 = st.columns(2)
        aptitude = s1.slider("Aptitude Score (0 – 100)", min_value=0, max_value=100, value=75)
        technical = s2.slider("Technical Score (0 – 100)", min_value=0, max_value=100, value=75)

        s3, s4 = st.columns(2)
        communication = s3.slider("Communication Score (1 – 10)", min_value=1, max_value=10, value=7)
        backlogs = s4.number_input("Active Backlogs", min_value=0, max_value=10, value=0, step=1)

        st.write("")
        submitted = st.form_submit_button("Analyze Placement Readiness →", use_container_width=True)

    if submitted:
        student = pd.DataFrame([{
            "cgpa": cgpa,
            "ssc_percentage": ssc,
            "hsc_percentage": hsc,
            "internships": internships,
            "projects": projects,
            "certifications": certifications,
            "aptitude_score": aptitude,
            "communication_score": communication,
            "technical_score": technical,
            "backlogs": backlogs
        }])

        student = student[model_info["features"]]

        prediction = int(model.predict(student)[0])
        positive_index = list(model.classes_).index(1)
        probability = float(model.predict_proba(student)[0][positive_index]) * 100

        readiness = (
            cgpa * 2
            + aptitude * 0.20
            + technical * 0.25
            + communication * 1.5
            + min(internships, 3) * 3
            + min(projects, 5) * 2
            + min(certifications, 5)
            - backlogs * 4
        )
        readiness = max(0, min(100, readiness))

        recommendations = []
        if cgpa < 7.5:
            recommendations.append("Improve your academic performance and CGPA.")
        if technical < 75:
            recommendations.append("Practice DSA, programming, SQL and core technical subjects.")
        if aptitude < 75:
            recommendations.append("Practice quantitative aptitude and logical reasoning.")
        if communication < 7:
            recommendations.append("Improve communication through mock interviews and presentations.")
        if projects < 3:
            recommendations.append("Build practical projects and publish them on GitHub.")
        if internships < 1:
            recommendations.append("Apply for internships to gain practical industry experience.")
        if certifications < 2:
            recommendations.append("Complete relevant industry certifications.")
        if backlogs > 0:
            recommendations.append("Prioritize clearing active backlogs.")
        if not recommendations:
            recommendations.append("Maintain your preparation and focus on mock interviews.")

        outside_range = []
        for feature in student.columns:
            value = student.iloc[0][feature]
            if value < df[feature].min() or value > df[feature].max():
                outside_range.append(feature.replace("_", " ").title())

        st.session_state["prediction_result"] = {
            "student_name": student_name,
            "student": student.iloc[0].to_dict(),
            "prediction": prediction,
            "probability": probability,
            "readiness": readiness,
            "recommendations": recommendations,
            "outside_range": outside_range
        }

    if "prediction_result" in st.session_state:
        result = st.session_state["prediction_result"]
        student = result["student"]
        prediction = result["prediction"]
        probability = result["probability"]
        readiness = result["readiness"]
        recommendations = result["recommendations"]

        st.divider()
        st.markdown("### Assessment Results")
        if result.get("student_name"):
            st.text("Student: " + result["student_name"])

        if result["outside_range"]:
            st.warning(
                "Some inputs are outside the training dataset range: "
                + ", ".join(result["outside_range"])
                + ". Interpret results cautiously."
            )

        if prediction == 1:
            st.markdown(f"""
            <div class="res-pass">
                <div class="res-title">Model Classification: Placed ({probability:.1f}% Probability)</div>
                <div class="res-desc">Profile aligns with placed candidate benchmarks evaluated by {best_model}.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="res-warn">
                <div class="res-title">Model Classification: Not Placed (placement probability: {probability:.1f}%)</div>
                <div class="res-desc">The experimental classifier predicts the not-placed class. See action plan below.</div>
            </div>
            """, unsafe_allow_html=True)

        r1, r2, r3 = st.columns(3)
        r1.metric("Placement Probability", f"{probability:.1f}%")
        r2.metric("Readiness Score", f"{readiness:.1f} / 100")
        r3.metric("Selected Model", best_model)

        st.write("")

        g_left, g_right = st.columns(2)

        with g_left:
            with st.container(border=True):
                st.markdown('<div class="card-head">Placement Probability Gauge</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-sub">Experimental model probability output</div>', unsafe_allow_html=True)

                gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=probability,
                    number={"suffix": "%", "font": {"size": 40, "color": NAVY}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": SLATE_600},
                        "bar": {"color": BLUE_PRIMARY, "thickness": 0.30},
                        "bgcolor": BG_CARD,
                        "borderwidth": 1,
                        "bordercolor": BORDER,
                        "steps": [
                            {"range": [0, 40], "color": "#FEE2E2"},
                            {"range": [40, 70], "color": "#FEF3C7"},
                            {"range": [70, 100], "color": "#DCFCE7"}
                        ]
                    }
                ))
                show_chart(style_chart(gauge, 300))

        with g_right:
            with st.container(border=True):
                st.markdown('<div class="card-head">Student Skill Profile</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-sub">Normalized 0–100 competency radar</div>', unsafe_allow_html=True)

                categories = ["Academics", "Aptitude", "Technical", "Communication", "Projects", "Experience"]
                scores = [
                    student["cgpa"] * 10,
                    student["aptitude_score"],
                    student["technical_score"],
                    student["communication_score"] * 10,
                    min(student["projects"] / 5 * 100, 100),
                    min(student["internships"] / 3 * 100, 100)
                ]

                radar = go.Figure(go.Scatterpolar(
                    r=scores + [scores[0]],
                    theta=categories + [categories[0]],
                    fill="toself",
                    fillcolor="rgba(29, 78, 216, 0.16)",
                    line=dict(color=BLUE_PRIMARY, width=2.5),
                    marker=dict(size=6, color=BLUE_PRIMARY)
                ))
                radar.update_layout(
                    polar=dict(
                        bgcolor=BG_CARD,
                        radialaxis=dict(visible=True, range=[0, 100], gridcolor=BORDER),
                        angularaxis=dict(gridcolor=BORDER)
                    ),
                    showlegend=False
                )
                show_chart(style_chart(radar, 300))

        st.write("")
        p_head, p_dl = st.columns([3.2, 1], vertical_alignment="bottom")
        with p_head:
            st.markdown("#### Personalized Action Plan")
            st.caption("Rule-based recommendations tailored to your submitted scores.")

        with st.container(border=True):
            items_html = ""
            for idx, rec in enumerate(recommendations, start=1):
                items_html += f"""
                <div class="plan-item">
                    <span class="plan-num">{idx:02d}</span>
                    <span class="plan-text">{rec}</span>
                </div>
                """
            st.markdown(items_html, unsafe_allow_html=True)

        report = (
            "PLACEPREDICT AI\n"
            "Student Placement Readiness Report\n"
            "================================\n\n"
        )
        if result.get("student_name"):
            report += f"Student Name: {result['student_name']}\n\n"
        for key, value in student.items():
            report += f"{key.replace('_', ' ').title()}: {value}\n"

        report += (
            f"\nModel: {best_model}\n"
            f"Prediction: {'Placed' if prediction else 'Not Placed'}\n"
            f"Placement Probability: {probability:.2f}%\n"
            f"Readiness Score: {readiness:.2f}/100\n"
            "\nRECOMMENDATIONS\n"
        )
        report += "\n".join(f"- {item}" for item in recommendations)
        report += (
            "\n\nDisclaimer: Experimental model trained on synthetic data. "
            "This is not a real hiring probability."
        )
        if result["outside_range"]:
            report += "\nInputs outside training range: " + ", ".join(result["outside_range"])

        with p_dl:
            st.download_button(
                "Download Report (.txt)",
                data=report,
                file_name="PlacePredict_Report.txt",
                mime="text/plain",
                use_container_width=True
            )


# ==========================================
# PAGE 3: MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    render_header(
        "MODEL PERFORMANCE",
        "Machine Learning Evaluation & Comparison",
        "Benchmark accuracy, precision, recall, F1 score, and confusion matrices across trained classifiers."
    )

    render_notice()

    st.info(f"Selected Experimental Model: **{best_model}** (selected by training cross-validation F1; evaluated on independent test split).")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{results[best_model]['accuracy'] * 100:.2f}%")
    m2.metric("Precision", f"{results[best_model]['precision'] * 100:.2f}%")
    m3.metric("Recall", f"{results[best_model]['recall'] * 100:.2f}%")
    m4.metric("F1 Score", f"{results[best_model]['f1_score'] * 100:.2f}%")

    st.write("")

    metrics = pd.DataFrame(results).T
    display_metrics = metrics[["accuracy", "precision", "recall", "f1_score"]].astype(float) * 100
    display_metrics.columns = ["Accuracy", "Precision", "Recall", "F1 Score"]

    left_m, right_m = st.columns([1.35, 1])

    with left_m:
        with st.container(border=True):
            st.markdown('<div class="card-head">Algorithm Metric Comparison</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Five tuned classifiers</div>', unsafe_allow_html=True)

            st.dataframe(display_metrics.round(2), use_container_width=True)

            chart_data = display_metrics.reset_index().rename(columns={"index": "Model"})
            fig_m = px.bar(
                chart_data,
                x="Model",
                y=["Accuracy", "Precision", "Recall", "F1 Score"],
                barmode="group",
                color_discrete_sequence=["#1D4ED8", "#3B82F6", "#0D9488", "#64748B"]
            )
            fig_m.update_layout(yaxis_range=[0, 105], yaxis_title="Score (%)", xaxis_title=None, legend_title=None)
            show_chart(style_chart(fig_m, 340))

    with right_m:
        with st.container(border=True):
            st.markdown('<div class="card-head">Confusion Matrix</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Select an algorithm to inspect classification counts</div>', unsafe_allow_html=True)

            selected = st.selectbox(
                "Select algorithm",
                list(results.keys()),
                index=list(results.keys()).index(best_model)
            )
            matrix = results[selected]["confusion_matrix"]

            fig_cm = px.imshow(
                matrix,
                text_auto=True,
                x=["Not Placed", "Placed"],
                y=["Not Placed", "Placed"],
                labels={"x": "Predicted Label", "y": "Actual Label", "color": "Students"},
                color_continuous_scale=["#EFF6FF", "#93C5FD", "#1D4ED8"]
            )
            fig_cm.update_traces(textfont=dict(size=15, weight="bold"))
            fig_cm.update_layout(coloraxis_showscale=False)
            show_chart(style_chart(fig_cm, 370))


    if "cv_f1" in results[best_model]:
        st.markdown("### Advanced Model Evaluation")
        a, b, c = st.columns(3)
        a.metric("Cross-validation F1", f"{results[best_model]['cv_f1']:.2%}")
        b.metric("Test ROC-AUC", f"{results[best_model]['roc_auc']:.3f}")
        c.metric("Baseline Accuracy", f"{model_info['baseline_accuracy']:.2%}")
        st.caption("Model selection: stratified 5-fold training CV F1. Independent test results are descriptive, not used for selection.")
        st.dataframe(pd.DataFrame([{"Model": name, "CV F1": round(r['cv_f1'], 4), "CV SD": round(r['cv_f1_std'], 4), "Test ROC-AUC": round(r['roc_auc'], 4)} for name, r in results.items()]), hide_index=True)
        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                st.markdown("#### ROC Curves")
                fig = go.Figure()
                for name, r in results.items():
                    fig.add_scatter(x=r['roc_curve']['fpr'], y=r['roc_curve']['tpr'], mode='lines', name=f"{name} ({r['roc_auc']:.3f})")
                fig.add_scatter(x=[0,1], y=[0,1], mode='lines', name='Chance', line=dict(dash='dash',color='#94A3B8'))
                fig.update_layout(xaxis_title='False positive rate', yaxis_title='True positive rate')
                show_chart(style_chart(fig, 420))
        with right:
            with st.container(border=True):
                st.markdown("#### Permutation Feature Importance")
                imp = pd.DataFrame(model_info['feature_importance']).sort_values('mean')
                fig = px.bar(imp, x='mean', y='feature', error_x='std', orientation='h', labels={'mean':'Mean test F1 decrease','feature':'Feature'})
                show_chart(style_chart(fig, 420))
                st.caption("Descriptive test-set analysis; negative values are possible. Not causal evidence.")
        with st.expander("Selected hyperparameters"):
            st.json({name:r['best_params'] for name,r in results.items()})


# ==========================================
# PAGE 4: DATASET ANALYTICS
# ==========================================

elif page == "Dataset Analytics":

    render_header(
        "DATASET ANALYTICS",
        "Training Dataset & Feature Insights",
        "Explore student distributions, skill correlations, and filterable placement records."
    )

    render_notice()

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total Students", f"{len(df):,}")
    d2.metric("Average CGPA", f"{df['cgpa'].mean():.2f}")
    d3.metric("Average Technical Score", f"{df['technical_score'].mean():.1f}")
    d4.metric("Average Aptitude", f"{df['aptitude_score'].mean():.1f}")

    st.write("")

    analytics = df.copy()
    analytics["Status"] = analytics["placed"].map({0: "Not Placed", 1: "Placed"})
    color_map = {"Placed": BLUE_PRIMARY, "Not Placed": "#94A3B8"}

    left_d, right_d = st.columns(2)

    with left_d:
        with st.container(border=True):
            st.markdown('<div class="card-head">Academic CGPA Distribution</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Distribution segmented by placement outcome</div>', unsafe_allow_html=True)

            fig_hist = px.histogram(
                analytics,
                x="cgpa",
                color="Status",
                barmode="overlay",
                color_discrete_map=color_map,
                opacity=0.78,
                labels={"cgpa": "CGPA"}
            )
            show_chart(style_chart(fig_hist, 320))

    with right_d:
        with st.container(border=True):
            st.markdown('<div class="card-head">Aptitude vs. Technical Skills</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-sub">Bivariate relationship across candidate cohort</div>', unsafe_allow_html=True)

            fig_scat = px.scatter(
                analytics,
                x="aptitude_score",
                y="technical_score",
                color="Status",
                color_discrete_map=color_map,
                opacity=0.65,
                labels={"aptitude_score": "Aptitude Score", "technical_score": "Technical Score"}
            )
            show_chart(style_chart(fig_scat, 320))

    st.write("")
    with st.container(border=True):
        st.markdown('<div class="card-head">Feature Correlation Matrix</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-sub">Pearson correlation coefficients across numerical features</div>', unsafe_allow_html=True)

        fig_corr = px.imshow(
            df.corr(numeric_only=True),
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1
        )
        show_chart(style_chart(fig_corr, 560))

    st.write("")
    st.markdown("#### Student Records")

    f_col, dl_col = st.columns([2, 1], vertical_alignment="bottom")
    with f_col:
        filter_status = st.selectbox("Filter by placement status", ["All Students", "Placed", "Not Placed"])

    filtered = analytics.copy()
    if filter_status != "All Students":
        filtered = filtered[filtered["Status"] == filter_status]

    with dl_col:
        st.download_button(
            "Download Filtered Dataset (.csv)",
            data=filtered.to_csv(index=False),
            file_name="placement_data.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.caption(f"Showing {len(filtered):,} matching records.")
    st.dataframe(filtered, use_container_width=True, hide_index=True)


# ==========================================
# PAGE 5: ABOUT PROJECT
# ==========================================

elif page == "About Project":

    render_header(
        "ABOUT PROJECT",
        "About PlacePredict AI",
        "System architecture, machine learning pipeline, stack details, and methodological limitations."
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("#### Machine Learning Pipeline")
            st.markdown("""
            - **Algorithms Evaluated:** Random Forest, Logistic Regression, SVM, Decision Tree and Gradient Boosting.
            - **Feature Space:** 10 student features covering academics, internships, projects, certifications, aptitude, technical skills, communication, and backlogs.
            - **Evaluation:** Model comparison via Accuracy, Precision, Recall, F1 Score, and Confusion Matrices.
            - **Inference:** Real-time placement classification with probability estimation.
            """)
    with c2:
        with st.container(border=True):
            st.markdown("#### Technology Stack")
            st.markdown("""
            - **Language:** Python 3.13
            - **Web Framework:** Streamlit
            - **ML & Serialization:** Scikit-learn & Joblib
            - **Data Processing:** Pandas & NumPy
            - **Data Visualization:** Plotly
            """)

    st.write("")
    st.markdown("#### System Architecture")
    with st.container(border=True):
        a1, a2, a3, a4 = st.columns(4)
        a1.markdown("**01. Dataset**")
        a1.caption("Structured student feature records")
        a2.markdown("**02. Training**")
        a2.caption("Five classifiers with GridSearchCV")
        a3.markdown("**03. Evaluation**")
        a3.caption("Independent test metrics and ROC-AUC")
        a4.markdown("**04. Prediction**")
        a4.caption("Interactive assessment & report generation")

    st.write("")
    l_col, i_col = st.columns([2, 1])
    with l_col:
        with st.container(border=True):
            st.markdown("#### Project Limitations & Disclaimers")
            st.markdown("""
            - The training dataset contains synthetically generated student records.
            - Predicted probabilities reflect dataset feature correlations rather than actual hiring guarantees.
            - Model selection uses training-only cross-validation F1; test data is reserved for evaluation.
            - Readiness scores and recommendations are rule-based guidelines.
            """)
    with i_col:
        with st.container(border=True):
            st.markdown("#### Project Information")
            st.markdown("""
            - **Project:** PlacePredict AI
            - **Category:** Machine Learning & Analytics
            - **Year:** 2026
            """)


# ==========================================
# FOOTER
# ==========================================

st.divider()
st.caption("PlacePredict AI · Student Placement Prediction & Career Readiness System · Built with Python, Streamlit & Scikit-learn · 2026")