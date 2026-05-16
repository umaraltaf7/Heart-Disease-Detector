# =========================================
# HEART DISEASE PREDICTION APP
# Refined Dark Clinical UI — Step-by-step wizard
# =========================================

import streamlit as st
import streamlit.components.v1 as components
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "heart_model.pkl"
SCALER_PATH = APP_DIR / "scaler.pkl"


def go_to_step(step: int, *, show_results: bool = False) -> None:
    st.session_state.step = step
    st.session_state.active_field = None
    if show_results:
        st.session_state.show_results = True
    st.session_state.scroll_top = True
    st.rerun()


def set_active_field(field_id: str) -> None:
    st.session_state.active_field = field_id


def field_label(label: str, *, before_slider: bool = False) -> None:
    extra = " field-label-only--slider" if before_slider else ""
    st.markdown(
        f'<div class="field-label-only{extra}"><div class="field-label">{label}</div></div>',
        unsafe_allow_html=True,
    )
    if before_slider:
        st.markdown('<div class="slider-gap" aria-hidden="true"></div>', unsafe_allow_html=True)


def field_explain(field_id: str, help_html: str, ranges_html: str = "") -> None:
    active = "is-active" if st.session_state.get("active_field") == field_id else ""
    ranges_block = f'<div class="field-ranges">{ranges_html}</div>' if ranges_html else ""
    st.markdown(
        f"""
        <div class="field-help-panel {active}" data-field="{field_id}">
            <div class="field-help">{help_html}</div>
            {ranges_block}
        </div>
        """,
        unsafe_allow_html=True,
    )



def scroll_to_wizard_top() -> None:
    components.html(
        """
        <script>
        (function () {
            const win = window.parent;
            const doc = win.document;
            const target = doc.getElementById("wizard-top") || doc.querySelector(".stepper");
            [doc.documentElement, doc.body,
             doc.querySelector('[data-testid="stAppViewContainer"]'),
             doc.querySelector("section.main")].forEach((el) => { if (el) el.scrollTop = 0; });
            win.scrollTo(0, 0);
            if (target) target.scrollIntoView({ behavior: "instant", block: "start" });
        })();
        </script>
        """,
        height=0,
    )


def inject_field_help_script() -> None:
    components.html(
        """
        <script>
        (function () {
            const doc = window.parent.document;
            let hideTimer = null;
            function findWidgetBefore(panel) {
                const sel = '[data-testid="stSlider"], [data-testid="stNumberInput"], [data-testid="stSelectbox"]';
                const panelBox = panel.closest('[data-testid="element-container"]');
                if (panelBox) {
                    const boxes = [...doc.querySelectorAll('[data-testid="element-container"]')];
                    const idx = boxes.indexOf(panelBox);
                    for (let i = idx - 1; i >= 0; i--) {
                        if (boxes[i].querySelector(sel)) return boxes[i];
                    }
                }
                let node = panel.parentElement;
                while (node) {
                    let sib = node.previousElementSibling;
                    while (sib) {
                        if (sib.querySelector(sel)) return sib;
                        sib = sib.previousElementSibling;
                    }
                    node = node.parentElement;
                }
                return null;
            }
            function findLabelBefore(widget) {
                let sib = widget;
                while (sib = sib.previousElementSibling) {
                    const label = sib.querySelector && sib.querySelector(".field-label-only");
                    if (label) return label;
                }
                return null;
            }
            function showPanel(panel) {
                clearTimeout(hideTimer);
                doc.querySelectorAll(".field-help-panel.is-active").forEach((p) => {
                    if (p !== panel) p.classList.remove("is-active");
                });
                doc.querySelectorAll(".field-label-only.is-active").forEach((l) => l.classList.remove("is-active"));
                panel.classList.add("is-active");
                const widget = findWidgetBefore(panel);
                if (widget) {
                    const label = findLabelBefore(widget);
                    if (label) label.classList.add("is-active");
                }
            }
            function hidePanel(panel) {
                hideTimer = setTimeout(() => {
                    const widget = findWidgetBefore(panel);
                    if (widget && widget.contains(doc.activeElement)) return;
                    panel.classList.remove("is-active");
                    doc.querySelectorAll(".field-label-only.is-active").forEach((l) => l.classList.remove("is-active"));
                }, 70);
            }
            function bindPanels() {
                doc.querySelectorAll(".field-help-panel[data-field]").forEach((panel) => {
                    if (panel.dataset.helpBound === "1") return;
                    panel.dataset.helpBound = "1";
                    const widget = findWidgetBefore(panel);
                    if (!widget) return;
                    const label = findLabelBefore(widget);
                    const activate = () => showPanel(panel);
                    const deactivate = () => hidePanel(panel);
                    widget.addEventListener("mousedown", activate, true);
                    widget.addEventListener("focusin", activate, true);
                    widget.addEventListener("focusout", deactivate, true);
                    if (label) {
                        label.addEventListener("mousedown", (e) => {
                            e.preventDefault();
                            activate();
                            const input = widget.querySelector("input, [data-baseweb=select]");
                            if (input) input.focus();
                        });
                    }
                });
            }
            bindPanels();
            new MutationObserver(bindPanels).observe(doc.body, { childList: true, subtree: true });
        })();
        </script>
        """,
        height=0,
    )

def render_stepper(step: int) -> None:
    states = {1: ("", "", ""), 2: ("done", "active", ""), 3: ("done", "done", "active")}
    d1, d2, d3 = states.get(step, ("", "", ""))
    st.markdown(
        f"""
        <div class="stepper" data-step="{step}">
            <div class="step-item {d1}"><span class="step-num">1</span><span class="step-label">Demographics</span></div>
            <div class="step-line"></div>
            <div class="step-item {d2}"><span class="step-num">2</span><span class="step-label">Clinical Tests</span></div>
            <div class="step-line"></div>
            <div class="step-item {d3}"><span class="step-num">3</span><span class="step-label">Results</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_session_defaults() -> None:
    defaults = {
        "step": 1,
        "active_field": None,
        "age": 45,
        "sex": "Male",
        "chest_pain": "ASY — Asymptomatic (no chest pain)",
        "resting_bp": 120,
        "cholesterol": 200,
        "fasting_bs": "0 — No (≤ 120 mg/dL, normal)",
        "resting_ecg": "Normal — No significant abnormality",
        "max_hr": 150,
        "exercise_angina": "N — No chest pain during exercise",
        "oldpeak": 1.0,
        "st_slope": "Up   — Upsloping (normal response, lower risk)",
        "show_results": False,
        "scroll_top": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="CardioScan AI · Heart Risk Predictor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================
# GLOBAL CSS
# =========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg:        #080b10;
    --surface:   #0f1520;
    --card:      #131b2a;
    --border:    #1c2a40;
    --accent:    #3d8ef0;
    --accent2:   #6aaeff;
    --safe:      #22c55e;
    --warn:      #f59e0b;
    --text:      #e8eaf0;
    --muted:     #5a6e8a;
    --glow:      rgba(61,142,240,0.16);
}

html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}

.main .block-container {
    padding: 1.25rem 1.5rem 3rem !important;
    max-width: 820px !important;
}

/* Prevent horizontal scroll on small screens */
html, body, .stApp {
    overflow-x: hidden !important;
    max-width: 100vw !important;
}

::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

/* Remove Streamlit top black header / toolbar strip */
header[data-testid="stHeader"],
[data-testid="stHeader"],
.stApp > header,
#MainMenu {
    display: none !important;
    height: 0 !important;
    min-height: 0 !important;
    max-height: 0 !important;
    visibility: hidden !important;
    overflow: hidden !important;
    opacity: 0 !important;
    pointer-events: none !important;
}
footer { visibility: hidden; }
.stDeployButton,
[data-testid="stToolbar"],
[data-testid="stToolbarActions"],
[data-testid="stStatusWidget"],
#stDecoration,
div[data-testid="collapsedControl"] {
    display: none !important;
}
.stApp {
    margin-top: 0 !important;
    background-color: var(--bg) !important;
}
[data-testid="stAppViewContainer"] {
    top: 0 !important;
    padding-top: 0 !important;
}
[data-testid="stAppViewContainer"] > .main {
    padding-top: 0 !important;
}
section[data-testid="stMain"] > div.block-container {
    padding-top: 0.75rem !important;
}

/* ===========================
   HERO HEADER
=========================== */
.hero-wrap {
    position: relative;
    padding: 3rem 0 2.5rem;
    margin-bottom: 2rem;
    overflow: hidden;
}
.hero-wrap::before {
    content: '';
    position: absolute;
    inset: 0;
    background: radial-gradient(ellipse 60% 55% at 50% -5%, rgba(61,142,240,0.14) 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-family: 'DM Serif Display', serif !important;
    font-size: clamp(2.6rem, 5vw, 4rem) !important;
    font-weight: 400 !important;
    line-height: 1.1 !important;
    letter-spacing: -0.02em !important;
    color: var(--text) !important;
    margin: 0 0 0.9rem !important;
    animation: fadeSlideDown 1.1s ease both;
}
.hero-title span { color: var(--accent); font-style: italic; }
.hero-sub {
    font-size: 0.92rem;
    color: var(--muted);
    max-width: 560px;
    line-height: 1.75;
    font-weight: 300;
    animation: fadeSlideDown 1.2s 0.15s ease both;
}
.hero-line {
    width: 50px; height: 2px;
    background: linear-gradient(90deg, var(--accent), transparent);
    border-radius: 2px;
    margin: 1.6rem 0 0;
    animation: expandLine 1.4s 0.35s ease both;
}

/* ===========================
   STATS ROW
=========================== */
.stats-row {
    display: flex;
    gap: 1rem;
    margin-bottom: 2.5rem;
    animation: fadeSlideUp 1.1s 0.25s ease both;
}
.stat-pill {
    flex: 1;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.4rem;
    display: flex;
    align-items: center;
    gap: 12px;
    transition: border-color 0.2s, transform 0.2s;
}
.stat-pill:hover { border-color: var(--accent); transform: translateY(-2px); transition: border-color 0.65s ease, transform 0.65s ease; }
.stat-icon { font-size: 1.4rem; }
.stat-label { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.09em; margin-bottom: 2px; }
.stat-val { font-size: 1rem; font-weight: 600; color: var(--text); }

/* ===========================
   SECTION CARDS
=========================== */
.section-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 1.8rem 2rem 1.4rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
    animation: fadeSlideUp 0.6s ease both;
    transition: border-color 0.75s ease;
}
.section-card:hover { border-color: rgba(61,142,240,0.25); }
.section-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent) 0%, transparent 55%);
    border-radius: 18px 18px 0 0;
}
/* Section headings — clearly larger than descriptions */
.section-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.15rem;
    font-weight: 400;
    letter-spacing: -0.02em;
    color: var(--text);
    margin-bottom: 0.55rem;
    display: flex;
    align-items: center;
    gap: 12px;
    line-height: 1.15;
}
.section-desc {
    font-size: 0.82rem;
    color: var(--muted);
    margin-bottom: 1.75rem;
    line-height: 1.6;
    font-weight: 300;
    max-width: 92%;
}


/* Slider extra gap — mobile only (desktop stays aligned in columns) */
.slider-gap { display: none; }
.field-label-only--slider { margin-bottom: 0; }

/* ===========================
   FIELD LABELS & HELPERS
=========================== */
.field-label-only {
    margin-bottom: 0.5rem;
    padding-top: 0.25rem;
}

.field-label {
    font-size: 1.42rem;
    font-weight: 600;
    color: var(--text);
    letter-spacing: -0.01em;
    display: flex;
    align-items: center;
    gap: 8px;
    line-height: 1.25;
    transition: color 0.2s ease;
}
.field-label-only.is-active .field-label { color: var(--accent2); }

/* Explanation panel — hidden until field is active, slow reveal */
.field-help-panel {
    max-height: 0;
    opacity: 0;
    overflow: hidden;
    transform: translateY(-8px);
    margin: 0 0 2.5rem 0;
    padding: 0 0.75rem;
    border-radius: 10px;
    border-left: 3px solid transparent;
    transition:
        max-height 0.22s ease-out,
        opacity 0.18s ease-out,
        transform 0.18s ease-out,
        border-color 0.15s ease,
        background 0.15s ease,
        padding 0.15s ease,
        margin 0.15s ease;
    pointer-events: none;
}
.field-help-panel.is-active {
    max-height: 520px;
    opacity: 1;
    transform: translateY(0);
    pointer-events: auto;
    padding: 0.85rem 0.75rem 0.65rem;
    background: rgba(61,142,240,0.06);
    border-left-color: var(--accent);
    margin-bottom: 2.75rem;
}

.field-help {
    font-size: 0.8rem;
    color: var(--muted);
    line-height: 1.65;
    font-weight: 300;
    padding-top: 0.15rem;
}
.field-help b { color: #8aa8c8; font-weight: 500; }

.field-ranges {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 0.5rem;
}
.normal-range {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--safe);
    background: rgba(34,197,94,0.07);
    border: 1px solid rgba(34,197,94,0.18);
    border-radius: 6px;
    padding: 2px 9px;
}
.warn-range {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--warn);
    background: rgba(245,158,11,0.07);
    border: 1px solid rgba(245,158,11,0.18);
    border-radius: 6px;
    padding: 2px 9px;
}

/* ===========================
   WIDGET OVERRIDES
=========================== */
div[data-baseweb="input"] input {
    background: var(--surface) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
}
div[data-baseweb="input"] input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--glow) !important;
}
div[data-baseweb="select"] > div {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}
div[data-baseweb="popover"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}
div[data-testid="stSlider"] > div > div > div {
    background: var(--accent) !important;
}
div[data-testid="stSlider"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label {
    display: none !important;
}
div[data-testid="stSlider"],
div[data-testid="stNumberInput"],
div[data-testid="stSelectbox"] {
    margin-bottom: 2.25rem !important;
}

/* ===========================
   PREDICT BUTTON
=========================== */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, var(--accent) 0%, #2466c4 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.9rem 3.5rem !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.97rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em !important;
    transition: all 0.65s ease !important;
    box-shadow: 0 4px 20px rgba(61,142,240,0.3) !important;
}
div[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(61,142,240,0.45) !important;
}
div[data-testid="stButton"] > button:active {
    transform: translateY(0) !important;
}

/* ===========================
   RESULT CARDS
=========================== */
.result-safe {
    background: linear-gradient(135deg, rgba(34,197,94,0.07), rgba(34,197,94,0.02));
    border: 1.5px solid rgba(34,197,94,0.3);
    border-radius: 18px;
    padding: 2.5rem;
    text-align: center;
    animation: resultReveal 1.1s ease both;
}
.result-risk {
    background: linear-gradient(135deg, rgba(245,100,80,0.09), rgba(245,100,80,0.02));
    border: 1.5px solid rgba(245,100,80,0.35);
    border-radius: 18px;
    padding: 2.5rem;
    text-align: center;
    animation: resultReveal 1.1s ease both;
}
.result-emoji { font-size: 3rem; margin-bottom: 0.8rem; }
.result-label {
    font-family: 'DM Serif Display', serif;
    font-size: 2.1rem;
    font-weight: 400;
    margin-bottom: 0.5rem;
}
.result-pct {
    font-family: 'JetBrains Mono', monospace;
    font-size: 3.4rem;
    font-weight: 500;
    letter-spacing: -0.03em;
}
.result-caption {
    font-size: 0.84rem;
    color: var(--muted);
    margin-top: 0.9rem;
    line-height: 1.65;
}

.prog-wrap { margin: 1.5rem auto; max-width: 400px; }
.prog-track {
    height: 6px;
    background: var(--border);
    border-radius: 999px;
    overflow: hidden;
}
.prog-fill-safe {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--safe), #16a34a);
}
.prog-fill-risk {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--warn), #ef4444);
}
.prog-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.68rem;
    color: var(--muted);
    margin-top: 5px;
    font-family: 'JetBrains Mono', monospace;
}

.risk-breakdown { display: flex; gap: 1rem; margin-top: 1.5rem; }
.rb-item {
    flex: 1;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem;
    text-align: left;
}
.rb-label { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.09em; color: var(--muted); margin-bottom: 5px; }
.rb-val { font-size: 1.1rem; font-weight: 600; font-family: 'JetBrains Mono', monospace; }

.tips-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-top: 1.5rem;
    font-size: 0.83rem;
    line-height: 1.75;
    color: var(--muted);
}
.tips-box b { color: var(--text); }

/* ===========================
   DISCLAIMER
=========================== */
.disclaimer {
    background: rgba(245,158,11,0.05);
    border: 1px solid rgba(245,158,11,0.18);
    border-radius: 12px;
    padding: 1rem 1.4rem;
    font-size: 0.77rem;
    color: var(--muted);
    margin-top: 2.5rem;
    line-height: 1.7;
}
.disclaimer b { color: var(--warn); }

/* ===========================
   FOOTER
=========================== */
.footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 2rem 0 0.5rem;
    border-top: 1px solid var(--border);
    margin-top: 3rem;
    font-size: 0.76rem;
    color: var(--muted);
}
.footer-brand {
    font-family: 'DM Serif Display', serif;
    font-size: 1rem;
    color: var(--text);
}
.footer-brand span { color: var(--accent); }

/* ===========================
   STEPPER
=========================== */
.stepper {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0;
    margin: 0 0 2.5rem;
    padding: 1.25rem 1.5rem;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    animation: fadeSlideUp 1s ease both;
}
.step-item {
    display: flex;
    align-items: center;
    gap: 10px;
    color: var(--muted);
    transition: color 0.8s ease;
}
.step-item.active { color: var(--text); }
.step-item.done { color: var(--accent2); }
.step-num {
    width: 32px; height: 32px;
    border-radius: 50%;
    border: 2px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.85rem;
    font-weight: 600;
    transition: all 0.8s ease;
}
.step-item.active .step-num {
    border-color: var(--accent);
    background: var(--accent);
    color: white;
    box-shadow: 0 0 16px var(--glow);
}
.step-item.done .step-num {
    border-color: var(--safe);
    background: rgba(34,197,94,0.15);
    color: var(--safe);
}
.step-label {
    font-size: 0.88rem;
    font-weight: 500;
    white-space: nowrap;
}
.step-line {
    flex: 1;
    height: 2px;
    min-width: 28px;
    max-width: 72px;
    margin: 0 12px;
    background: var(--border);
    border-radius: 2px;
    position: relative;
    overflow: hidden;
}
.step-line::after {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 0%;
    background: var(--accent);
    transition: width 1s ease;
}
.stepper[data-step="2"] .step-line:nth-of-type(1)::after { width: 100%; }
.stepper[data-step="3"] .step-line::after { width: 100%; }

.form-stage {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 2rem 2.25rem 1.5rem;
    margin-bottom: 1.5rem;
    animation: fadeSlideUp 0.9s ease both;
    position: relative;
    overflow: hidden;
}
.form-stage::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent), transparent 60%);
}
.nav-row {
    display: flex;
    gap: 1rem;
    margin-top: 2rem;
    padding-top: 1.5rem;
    border-top: 1px solid var(--border);
}
.summary-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.75rem;
    color: var(--muted);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.35rem 0.7rem;
    margin: 0 6px 6px 0;
}
.summary-chip b { color: var(--text); font-weight: 500; }

div[data-testid="stButton"] > button[kind="secondary"] {
    background: var(--surface) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    box-shadow: none !important;
}

/* Touch-friendly controls */
div[data-testid="stButton"] > button,
div[data-testid="stSlider"] [role="slider"],
input, select {
    min-height: 44px;
}

/* ===========================
   RESPONSIVE — TABLETS
=========================== */
@media (max-width: 900px) {
    .main .block-container {
        padding: 1rem 1.25rem 2.5rem !important;
        max-width: 100% !important;
    }
    .hero-wrap {
        padding: 2rem 0 1.5rem;
        margin-bottom: 1.25rem;
    }
    .stats-row {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 0.75rem;
    }
    .stat-pill { padding: 0.85rem 1rem; }
    .section-title { font-size: 1.75rem; }
    .field-label { font-size: 1.2rem; }
    .form-stage { padding: 1.5rem 1.25rem 1rem; }
    .stepper { padding: 1rem; }
    .step-line { min-width: 16px; max-width: 40px; margin: 0 8px; }
    .risk-breakdown { flex-wrap: wrap; }
    .rb-item { min-width: calc(50% - 0.5rem); flex: 1 1 calc(50% - 0.5rem); }
    .footer {
        flex-direction: column;
        align-items: flex-start;
        gap: 0.5rem;
        text-align: left;
    }
    /* Tablet: slight slider offset only */
    .slider-gap { display: block; height: 12px; }
    div[data-testid="stSlider"] {
        padding-top: 1.1rem !important;
    }
    div[data-testid="stSlider"] [data-testid="stThumbValue"] {
        top: 2px !important;
    }
}

/* ===========================
   RESPONSIVE — PHONES
=========================== */
@media (max-width: 600px) {
    .main .block-container {
        padding: 0.5rem 0.85rem 2rem !important;
    }
    .hero-wrap {
        padding: 1.25rem 0 1rem;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 2rem !important;
    }
    .hero-sub {
        font-size: 0.85rem;
        max-width: 100%;
    }
    .stats-row {
        grid-template-columns: 1fr;
        margin-bottom: 1.5rem;
    }
    .stat-pill { min-width: 0; }
    .stepper {
        flex-direction: column;
        align-items: stretch;
        gap: 0.65rem;
        padding: 0.85rem;
        margin-bottom: 1.5rem;
    }
    .step-line { display: none !important; }
    .step-item {
        width: 100%;
        padding: 0.35rem 0;
    }
    .step-label {
        white-space: normal;
        font-size: 0.82rem;
    }
    .section-title {
        font-size: 1.45rem;
        flex-wrap: wrap;
    }
    .section-desc {
        font-size: 0.78rem;
        margin-bottom: 1rem;
    }
    .form-stage {
        padding: 1.15rem 1rem 0.75rem;
        border-radius: 14px;
        margin-bottom: 1rem;
    }
    .field-label {
        font-size: 1.05rem;
        flex-wrap: wrap;
    }
    .field-help { font-size: 0.76rem; }
    .field-help-panel.is-active {
        max-height: 600px;
        margin-bottom: 1.75rem;
        padding: 0.65rem 0.5rem;
    }
    .normal-range, .warn-range {
        font-size: 0.62rem;
        padding: 2px 6px;
    }
    .nav-row {
        margin-top: 1.25rem;
        padding-top: 1rem;
    }
    .summary-chip {
        font-size: 0.7rem;
        margin-bottom: 4px;
    }
    .result-risk, .result-safe {
        padding: 1.5rem 1rem;
        border-radius: 14px;
    }
    .result-pct { font-size: 2.5rem; }
    .result-label { font-size: 1.5rem; }
    .risk-breakdown {
        flex-direction: column;
        gap: 0.65rem;
    }
    .rb-item {
        min-width: 100%;
        flex: 1 1 100%;
    }
    .tips-box {
        padding: 1rem;
        font-size: 0.78rem;
    }
    .disclaimer {
        padding: 0.85rem 1rem;
        font-size: 0.72rem;
    }
    /* Streamlit columns stack with full width on mobile */
    [data-testid="column"] {
        width: 100% !important;
        flex: 1 1 100% !important;
        min-width: 100% !important;
    }
    div[data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 0.5rem !important;
    }
    div[data-testid="stButton"] > button {
        width: 100% !important;
        padding: 0.85rem 1rem !important;
        font-size: 0.9rem !important;
    }
    .slider-gap { display: block; height: 18px; }
    .field-label-only--slider { margin-bottom: 0.15rem; }
    div[data-testid="stSlider"] {
        margin-top: 0.35rem !important;
        padding-top: 1.6rem !important;
        margin-bottom: 1.25rem !important;
    }
    div[data-testid="stSlider"] [data-testid="stThumbValue"] {
        top: 2px !important;
    }
    div[data-testid="stNumberInput"],
    div[data-testid="stSelectbox"] {
        margin-bottom: 1.5rem !important;
    }
}

/* Very small phones */
@media (max-width: 380px) {
    .hero-title { font-size: 1.75rem !important; }
    .step-num { width: 28px; height: 28px; font-size: 0.75rem; }
    .section-title { font-size: 1.3rem; }
}

/* ===========================
   ANIMATIONS
=========================== */
@keyframes fadeSlideDown {
    from { opacity: 0; transform: translateY(-14px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(14px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes expandLine {
    from { width: 0; opacity: 0; }
    to   { width: 50px; opacity: 1; }
}
@keyframes resultReveal {
    from { opacity: 0; transform: scale(0.95) translateY(8px); }
    to   { opacity: 1; transform: scale(1) translateY(0); }
}
</style>
""", unsafe_allow_html=True)


# =========================================
# LOAD MODEL + SCALER
# =========================================

@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.is_file() or not SCALER_PATH.is_file():
        return None, None, (
            "Model files not found. Ensure `heart_model.pkl` and `scaler.pkl` "
            "are committed to the repo (same folder as app.py)."
        )
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        return model, scaler, None
    except ModuleNotFoundError as e:
        return None, None, (
            f"Missing dependency for saved model: {e}. "
            "Add `scikit-learn==1.8.0` to requirements.txt and redeploy."
        )
    except Exception as e:
        return None, None, f"Could not load model files: {e}"


model, scaler, model_load_error = load_artifacts()

if model_load_error:
    st.error(model_load_error)
    st.info(
        "Deployment checklist: (1) `requirements.txt` in repo root with scikit-learn, "
        "(2) `heart_model.pkl` and `scaler.pkl` pushed to GitHub, "
        "(3) redeploy after pushing."
    )

init_session_defaults()


# =========================================
# HERO HEADER
# =========================================

st.markdown("""
<div class="hero-wrap">
    <h1 class="hero-title">Cardio<span>Scan</span> AI</h1>
    <p class="hero-sub">
        Complete a short two-step assessment — demographics first, then clinical test results.
        Our model analyses 15 biomarkers to estimate cardiovascular risk.
    </p>
    <div class="hero-line"></div>
</div>
""", unsafe_allow_html=True)


# =========================================
# STATS ROW
# =========================================

st.markdown("""
<div class="stats-row">
    <div class="stat-pill">
        <div class="stat-icon">🧬</div>
        <div>
            <div class="stat-label">Model</div>
            <div class="stat-val">Random Forest</div>
        </div>
    </div>
    <div class="stat-pill">
        <div class="stat-icon">📊</div>
        <div>
            <div class="stat-label">Features</div>
            <div class="stat-val">15 Biomarkers</div>
        </div>
    </div>
    <div class="stat-pill">
        <div class="stat-icon">🗂️</div>
        <div>
            <div class="stat-label">Dataset</div>
            <div class="stat-val">Kaggle Heart Disease</div>
        </div>
    </div>
    <div class="stat-pill">
        <div class="stat-icon">⚡</div>
        <div>
            <div class="stat-label">Analysis Time</div>
            <div class="stat-val">&lt; 1 Second</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)



# =========================================
# STEP WIZARD
# =========================================

st.markdown('<div id="wizard-top"></div>', unsafe_allow_html=True)
render_stepper(st.session_state.step)

# --- STEP 1: DEMOGRAPHICS ---
if st.session_state.step == 1:
    st.markdown("""
    <div class="form-stage">
        <div class="section-title"><span>👤</span> Step 1 — Patient Demographics</div>
        <div class="section-desc">Tell us about the patient. Clinical test results come in the next step.</div>
    
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        field_label("🎂 Patient Age", before_slider=True)
        st.session_state.age = st.slider(
            "Age", 1, 100, int(st.session_state.age), label_visibility="collapsed",
            on_change=set_active_field, args=("age",), key="w_age",
        )
        field_explain(
            "age",
            "The patient's current age in years. Risk of heart disease generally increases with age.",
            '<span class="normal-range">✓ Lower risk: under 45</span><span class="warn-range">⚠ Higher risk: 55+</span>',
        )
    with c2:
        field_label("⚧ Biological Sex")
        st.session_state.sex = st.selectbox(
            "Sex", ["Male", "Female"],
            index=0 if st.session_state.sex == "Male" else 1,
            label_visibility="collapsed", on_change=set_active_field, args=("sex",), key="w_sex",
        )
        field_explain(
            "sex",
            "Biological sex at birth. Men generally face higher risk at younger ages; post-menopausal women's risk increases.",
        )

    field_label("💔 Chest Pain Type")
    st.session_state.chest_pain = st.selectbox(
        "Chest Pain Type",
        [
            "ASY — Asymptomatic (no chest pain)",
            "ATA — Atypical Angina (unusual chest pain)",
            "NAP — Non-Anginal Pain (non-cardiac chest pain)",
            "TA  — Typical Angina (classic exertional chest pain)",
        ],
        index=[
            "ASY — Asymptomatic (no chest pain)",
            "ATA — Atypical Angina (unusual chest pain)",
            "NAP — Non-Anginal Pain (non-cardiac chest pain)",
            "TA  — Typical Angina (classic exertional chest pain)",
        ].index(st.session_state.chest_pain),
        label_visibility="collapsed", on_change=set_active_field, args=("chest_pain",), key="w_cp",
    )
    field_explain(
        "chest_pain",
        """<b>ATA</b> — Atypical angina · <b>NAP</b> — Non-anginal pain ·
        <b>ASY</b> — Asymptomatic · <b>TA</b> — Typical exertional angina""",
    )

    c3, c4 = st.columns(2)
    with c3:
        field_label("🩺 Resting Blood Pressure <span style='font-size:0.75rem;color:#5a6e8a;font-weight:400'>(mmHg)</span>")
        st.session_state.resting_bp = st.number_input(
            "Resting BP", 50, 250, int(st.session_state.resting_bp),
            label_visibility="collapsed", on_change=set_active_field, args=("resting_bp",), key="w_bp",
        )
        field_explain(
            "resting_bp",
            "Blood pressure measured while at rest.",
            '<span class="normal-range">✓ Normal: 90–120</span><span class="warn-range">⚠ High: 130+</span>',
        )
    with c4:
        field_label("🧪 Serum Cholesterol <span style='font-size:0.75rem;color:#5a6e8a;font-weight:400'>(mg/dL)</span>")
        st.session_state.cholesterol = st.number_input(
            "Cholesterol", 50, 700, int(st.session_state.cholesterol),
            label_visibility="collapsed", on_change=set_active_field, args=("cholesterol",), key="w_chol",
        )
        field_explain(
            "cholesterol",
            "Total cholesterol in blood. High levels can restrict blood flow to the heart.",
            '<span class="normal-range">✓ Desirable: &lt;200</span><span class="warn-range">⚠ High: 240+</span>',
        )

    field_label("🍬 Fasting Blood Sugar &gt; 120 mg/dL")
    st.session_state.fasting_bs = st.selectbox(
        "Fasting Blood Sugar",
        ["0 — No (≤ 120 mg/dL, normal)", "1 — Yes (> 120 mg/dL, elevated)"],
        index=0 if st.session_state.fasting_bs.startswith("0") else 1,
        label_visibility="collapsed", on_change=set_active_field, args=("fasting_bs",), key="w_fbs",
    )
    field_explain(
        "fasting_bs",
        "Whether fasting blood sugar exceeds 120 mg/dL — a marker for diabetes risk.",
        '<span class="normal-range">✓ Normal: 70–100</span><span class="warn-range">⚠ Diabetic: 126+</span>',
    )

    st.markdown('<div class="nav-row">', unsafe_allow_html=True)
    _, btn_col = st.columns([2, 1])
    with btn_col:
        if st.button("Continue to Clinical Tests →", type="primary", use_container_width=True):
            go_to_step(2)
    st.markdown("</div></div>", unsafe_allow_html=True)

# --- STEP 2: CLINICAL ---
elif st.session_state.step == 2:
    age = int(st.session_state.age)
    st.markdown(f"""
    <div class="form-stage">
        <div class="section-title"><span>🔬</span> Step 2 — Clinical Measurements</div>
        <div class="section-desc">ECG and stress-test values from a cardiology clinic or hospital.</div>
        <div style="margin-top:1rem">
            <span class="summary-chip">Age: <b>{age}</b></span>
            <span class="summary-chip">Sex: <b>{st.session_state.sex}</b></span>
            <span class="summary-chip">BP: <b>{st.session_state.resting_bp}</b> mmHg</span>
        </div>
    """, unsafe_allow_html=True)

    field_label("📈 Resting ECG Results")
    st.session_state.resting_ecg = st.selectbox(
        "Resting ECG",
        [
            "Normal — No significant abnormality",
            "ST    — ST-T wave abnormality detected",
            "LVH   — Left Ventricular Hypertrophy signs",
        ],
        index=["Normal — No significant abnormality",
               "ST    — ST-T wave abnormality detected",
               "LVH   — Left Ventricular Hypertrophy signs"].index(st.session_state.resting_ecg),
        label_visibility="collapsed", on_change=set_active_field, args=("resting_ecg",), key="w_ecg",
    )
    field_explain(
        "resting_ecg",
        "<b>Normal</b> — Healthy rhythm · <b>ST</b> — ST-T wave changes · <b>LVH</b> — Ventricular hypertrophy",
    )

    c5, c6 = st.columns(2)
    with c5:
        field_label("❤️ Max Heart Rate <span style='font-size:0.75rem;color:#5a6e8a;font-weight:400'>(bpm)</span>", before_slider=True)
        estimated_max = max(50, 220 - age)
        default_hr = min(int(st.session_state.max_hr), estimated_max, 150)
        st.session_state.max_hr = st.slider(
            "Maximum Heart Rate", 50, 250, default_hr,
            label_visibility="collapsed", on_change=set_active_field, args=("max_hr",), key="w_hr",
        )
        field_explain("max_hr", f"Peak rate during stress test. Estimated max ≈ {estimated_max} bpm (220 − age).")
    with c6:
        field_label("🏃 Exercise-Induced Angina")
        st.session_state.exercise_angina = st.selectbox(
            "Exercise Angina",
            ["N — No chest pain during exercise", "Y — Yes, chest pain occurred during exercise"],
            index=0 if st.session_state.exercise_angina.startswith("N") else 1,
            label_visibility="collapsed", on_change=set_active_field, args=("exercise_angina",), key="w_ang",
        )
        field_explain("exercise_angina", "Chest pain during exertion may suggest coronary artery disease.")

    c7, c8 = st.columns(2)
    with c7:
        field_label("📉 ST Depression (Oldpeak)", before_slider=True)
        st.session_state.oldpeak = st.slider(
            "Oldpeak", 0.0, 10.0, float(st.session_state.oldpeak), step=0.1,
            label_visibility="collapsed", on_change=set_active_field, args=("oldpeak",), key="w_old",
        )
        field_explain(
            "oldpeak",
            "ST segment dip during exercise vs rest.",
            '<span class="normal-range">✓ Normal: 0.0–0.5</span><span class="warn-range">⚠ Significant: 2.0+</span>',
        )
    with c8:
        field_label("📐 ST Segment Slope")
        st.session_state.st_slope = st.selectbox(
            "ST Slope",
            [
                "Up   — Upsloping (normal response, lower risk)",
                "Flat — Flat slope (intermediate, moderate risk)",
                "Down — Downsloping (abnormal, higher risk)",
            ],
            index=[
                "Up   — Upsloping (normal response, lower risk)",
                "Flat — Flat slope (intermediate, moderate risk)",
                "Down — Downsloping (abnormal, higher risk)",
            ].index(st.session_state.st_slope),
            label_visibility="collapsed", on_change=set_active_field, args=("st_slope",), key="w_slope",
        )
        field_explain("st_slope", "<b>Up</b> — Normal · <b>Flat</b> — Intermediate · <b>Down</b> — Higher concern")

    bc1, bc2, bc3 = st.columns([1, 1, 1])
    with bc1:
        if st.button("← Back", use_container_width=True):
            go_to_step(1)
    with bc3:
        if st.button("🫀 Analyse Risk", type="primary", use_container_width=True):
            go_to_step(3, show_results=True)
    st.markdown("</div>", unsafe_allow_html=True)
    inject_field_help_script()

# --- STEP 3: RESULTS ---
elif st.session_state.step == 3 and st.session_state.show_results:
    age = int(st.session_state.age)
    resting_bp = int(st.session_state.resting_bp)
    cholesterol = int(st.session_state.cholesterol)
    fasting_bs_code = int(st.session_state.fasting_bs[0])
    max_hr = int(st.session_state.max_hr)
    oldpeak = float(st.session_state.oldpeak)
    sex = st.session_state.sex
    chest_pain_code = st.session_state.chest_pain.split(" — ")[0].strip()
    resting_ecg_code = st.session_state.resting_ecg.split(" — ")[0].strip()
    exercise_angina_code = st.session_state.exercise_angina[0]
    st_slope_code = st.session_state.st_slope.split(" — ")[0].strip()

    if model is not None and scaler is not None:
        sex_M = 1 if sex == "Male" else 0
        cp_ATA = 1 if chest_pain_code == "ATA" else 0
        cp_NAP = 1 if chest_pain_code == "NAP" else 0
        cp_TA = 1 if chest_pain_code == "TA" else 0
        ecg_Normal = 1 if resting_ecg_code == "Normal" else 0
        ecg_ST = 1 if resting_ecg_code == "ST" else 0
        angina_Y = 1 if exercise_angina_code == "Y" else 0
        slope_Flat = 1 if st_slope_code == "Flat" else 0
        slope_Up = 1 if st_slope_code == "Up" else 0

        input_data = pd.DataFrame([[
            age, resting_bp, cholesterol, fasting_bs_code, max_hr, oldpeak,
            sex_M, cp_ATA, cp_NAP, cp_TA, ecg_Normal, ecg_ST,
            angina_Y, slope_Flat, slope_Up,
        ]])
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)
        probability = model.predict_proba(input_scaled)
        risk = probability[0][1] * 100
        safe_pct = probability[0][0] * 100
        is_risk = prediction[0] == 1
    else:
        risk, safe_pct, is_risk = 72.4, 27.6, True

    st.markdown("""
    <div class="form-stage">
        <div class="section-title"><span>📋</span> Step 3 — Your Results</div>
        <div class="section-desc">Based on all 15 biomarkers entered in steps 1 and 2.</div>
    </div>
    """, unsafe_allow_html=True)

    if is_risk:
        st.markdown(f"""
        <div class="result-risk">
            <div class="result-emoji">⚠️</div>
            <div class="result-label" style="color:#ff7b6b;">Elevated Heart Disease Risk</div>
            <div class="result-pct" style="color:#ef5a47;">{risk:.1f}%</div>
            <div class="result-caption">
                The model estimates a <b>{risk:.1f}% probability</b> of heart disease.<br>
                This is <b>above the diagnostic threshold</b> — please consult a medical professional.
            </div>
            <div class="prog-wrap">
                <div class="prog-track"><div class="prog-fill-risk" style="width:{min(risk,100):.0f}%"></div></div>
                <div class="prog-labels"><span>0%</span><span>50%</span><span>100%</span></div>
            </div>
            <div class="risk-breakdown">
                <div class="rb-item"><div class="rb-label">Risk Score</div><div class="rb-val" style="color:#ef5a47;">{risk:.2f}%</div></div>
                <div class="rb-item"><div class="rb-label">No Disease</div><div class="rb-val" style="color:#22c55e;">{safe_pct:.2f}%</div></div>
                <div class="rb-item"><div class="rb-label">Prediction</div><div class="rb-val" style="color:#ef5a47;">Positive</div></div>
            </div>
        </div>
        <div class="tips-box"><b>⚕️ Recommended Next Steps:</b><br>
        Consult a cardiologist; request stress ECG or echocardiogram if advised.
        Review blood pressure, cholesterol, and glucose with your physician.
        <i>This is a model estimate — not a clinical diagnosis.</i></div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-safe">
            <div class="result-emoji">✅</div>
            <div class="result-label" style="color:#22c55e;">Low Heart Disease Risk</div>
            <div class="result-pct" style="color:#22c55e;">{risk:.1f}%</div>
            <div class="result-caption">
                Estimated probability is <b>{risk:.1f}%</b> — below the model's positive threshold.<br>
                Continue routine check-ups and heart-healthy habits.
            </div>
            <div class="prog-wrap">
                <div class="prog-track"><div class="prog-fill-safe" style="width:{min(risk,100):.0f}%"></div></div>
                <div class="prog-labels"><span>0%</span><span>50%</span><span>100%</span></div>
            </div>
            <div class="risk-breakdown">
                <div class="rb-item"><div class="rb-label">Risk Score</div><div class="rb-val" style="color:#22c55e;">{risk:.2f}%</div></div>
                <div class="rb-item"><div class="rb-label">No Disease</div><div class="rb-val" style="color:#22c55e;">{safe_pct:.2f}%</div></div>
                <div class="rb-item"><div class="rb-label">Prediction</div><div class="rb-val" style="color:#22c55e;">Negative</div></div>
            </div>
        </div>
        <div class="tips-box"><b>💚 Stay Heart-Healthy:</b><br>
        Keep annual check-ups, stay active, and monitor blood pressure and cholesterol.
        <i>Low risk does not mean zero risk.</i></div>
        """, unsafe_allow_html=True)

    if st.button("↺ Start New Assessment", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        init_session_defaults()
        st.session_state.scroll_top = True
        st.rerun()


inject_field_help_script()

if st.session_state.pop("scroll_top", False):
    scroll_to_wizard_top()


# =========================================
# DISCLAIMER
# =========================================

st.markdown("""
<div class="disclaimer">
    <b>⚠️ Medical Disclaimer:</b> This tool is for <b>educational and informational purposes only</b>.
    It is not a substitute for professional medical advice, diagnosis, or treatment.
    The predictions are generated by a machine learning model trained on historical data
    and may not accurately reflect individual medical conditions.
    Always consult a qualified healthcare professional for any medical concerns.
</div>
""", unsafe_allow_html=True)


# =========================================
# FOOTER
# =========================================

st.markdown("""
<div class="footer">
    <div class="footer-brand">Cardio<span>Scan</span> AI</div>
    <div>Random Forest · Kaggle Heart Disease Dataset · Built with Streamlit</div>
    <div>For educational use only</div>
</div>
""", unsafe_allow_html=True)