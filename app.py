import html

import numpy as np
import streamlit as st
from PIL import Image

from src.nlp_pipeline import NLPPipeline
from src.preprocessor import ImagePreprocessor

st.set_page_config(page_title="Legacy to Literacy", page_icon="📜", layout="wide")

DEMO_TEXT = "ಅರಸಂ ಪೊೞಲ್ ಬಂದಂ\nಮಗನ್ ಅವನ್ ಇರ್ದಂ ಪೋದಂ\nಪೆಸರ್ ಊರ್ ನಾಡ್ ನೀರ್ ಕೆಯ್"

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IM+Fell+English:ital@0;1&family=Noto+Serif+Kannada:wght@400;600;800&display=swap');

:root {
  --stone:#241B14; --stone-2:#33281F; --leaf:#DCC391; --leaf-aged:#C9AC74;
  --ink:#231A12; --gold:#C8922A; --kumkum:#8E2A1F; --bone:#EADFC4;
}
.stApp {
  background:
    radial-gradient(ellipse at 50% -10%, rgba(200,146,42,.14), transparent 55%),
    var(--stone);
  color: var(--bone);
  font-family: 'IM Fell English', 'Noto Serif Kannada', Georgia, serif;
}
.block-container {max-width: 980px; padding-top: 3.2rem;}
p, label, li, .stCaption, [data-testid="stMarkdownContainer"] {font-family: 'IM Fell English','Noto Serif Kannada',Georgia,serif;}

/* ---- hero ---- */
.hero {text-align:center; padding: .5rem 0 1.2rem;}
.hero .kn {font-family:'Noto Serif Kannada',serif; font-weight:800; font-size:clamp(2rem,6vw,3.4rem);
           color: var(--gold); line-height:1.25; letter-spacing:.01em;}
.hero .kn .arrow {color: var(--bone); opacity:.55; font-weight:400; padding:0 .4em;}
.hero .en {font-size:1.35rem; font-style:italic; color: var(--bone); margin-top:.3rem;}
.hero .sub {font-size:1.05rem; opacity:.7; margin-top:.2rem;}
.frieze {height:14px; margin:1.1rem auto 0; width:100%;
  background:
    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='28' height='14'%3E%3Cpath d='M14 1 L21 7 L14 13 L7 7 Z' fill='none' stroke='%23C8922A' stroke-width='1.2'/%3E%3C/svg%3E") repeat-x center,
    linear-gradient(var(--gold),var(--gold)) top/100% 1px no-repeat,
    linear-gradient(var(--gold),var(--gold)) bottom/100% 1px no-repeat;
  opacity:.8;}
@media (prefers-reduced-motion: no-preference) {
  .hero {animation: rise 1.1s ease-out both;}
  @keyframes rise {from {opacity:0; letter-spacing:.14em;} to {opacity:1; letter-spacing:.01em;}}
}

/* ---- headings ---- */
h2, h3 {font-family:'Noto Serif Kannada','IM Fell English',serif !important; color: var(--gold) !important;
        font-weight:600 !important; border-bottom:1px solid rgba(200,146,42,.35); padding-bottom:.3rem;}
h2 small, h3 small {font-family:'IM Fell English',serif; font-weight:400; font-style:italic; color:var(--bone); opacity:.75; font-size:.7em;}

/* ---- tabs ---- */
.stTabs [data-baseweb="tab-list"] {gap:.4rem; border-bottom:1px solid rgba(200,146,42,.35);}
.stTabs [data-baseweb="tab"] {font-size:1.05rem; color:var(--bone); border-radius:6px 6px 0 0;}
.stTabs [aria-selected="true"] {color:var(--gold) !important;}
.stTabs [data-baseweb="tab-highlight"] {background-color: var(--gold) !important;}

/* ---- buttons ---- */
.stButton > button, .stDownloadButton > button {
  font-family:'IM Fell English',serif; font-size:1.05rem; border:1px solid var(--gold);
  background: transparent; color: var(--gold); border-radius:4px;}
.stButton > button:hover, .stDownloadButton > button:hover {background:rgba(200,146,42,.15); color:#F1C566; border-color:#F1C566;}
.stButton > button[kind="primary"] {background: var(--gold); color: var(--ink); font-weight:600;}
.stButton > button[kind="primary"]:hover {background:#E0A93E; color:var(--ink);}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {outline:2px solid #F1C566; outline-offset:2px;}

/* ---- uploader ---- */
[data-testid="stFileUploaderDropzone"] {background: var(--stone-2); border:1.5px dashed var(--gold); border-radius:6px;}

/* ---- text areas = leaves ---- */
.stTextArea [data-baseweb="textarea"], .stTextArea [data-baseweb="base-input"] {
  background: var(--leaf-aged) !important; border:1px solid #8a7040 !important; border-radius:4px;}
.stTextArea textarea {
  background: var(--leaf-aged) !important; color: var(--ink) !important;
  font-family:'Noto Serif Kannada','IM Fell English',serif !important; font-size:1.2rem !important; line-height:2 !important;
  -webkit-text-fill-color: var(--ink) !important;}
.stTextArea textarea::placeholder {color:#6b5836 !important; -webkit-text-fill-color:#6b5836 !important; font-style:italic;}
.stTextArea textarea:focus-visible {outline:2px solid var(--kumkum);}

/* ---- metrics ---- */
[data-testid="stMetric"] {border-left:3px solid var(--gold); padding-left:.8rem;}
[data-testid="stMetricValue"] {font-family:'Noto Serif Kannada',serif; color:var(--gold);}

/* ---- palm-leaf output strip ---- */
.leaf {position:relative; background:
        repeating-linear-gradient(180deg, rgba(35,26,18,.05) 0 1px, transparent 1px 7px),
        linear-gradient(180deg, #E4CC9C, var(--leaf) 45%, #CDB27C);
       color: var(--ink); font-family:'Noto Serif Kannada',serif; font-size:1.45rem; line-height:2.3;
       padding:1.6rem 4.2rem; border-radius:10px / 26px;
       border:1px solid #8a7040; box-shadow: 0 6px 18px rgba(0,0,0,.45), inset 0 0 26px rgba(120,84,30,.28);}
.leaf::before, .leaf::after {content:""; position:absolute; top:50%; width:20px; height:20px; margin-top:-10px;
       border-radius:50%; background: var(--stone); box-shadow: inset 0 2px 4px rgba(0,0,0,.7), 0 0 0 3px rgba(138,112,64,.55);}
.leaf::before {left:1.4rem;} .leaf::after {right:1.4rem;}
.leaf del {color: var(--kumkum); opacity:.85; text-decoration-thickness:1.5px; font-size:.82em;}
.leaf mark {background: rgba(200,146,42,.45); color: var(--ink); padding:0 .3rem; border-radius:3px; border-bottom:2px solid var(--kumkum);}
@media (max-width: 640px) {.leaf {padding:1.2rem 3rem; font-size:1.2rem;} .leaf::before{left:.8rem;} .leaf::after{right:.8rem;}}

/* ---- sidebar ---- */
[data-testid="stSidebar"] {background: var(--stone-2); border-right:1px solid rgba(200,146,42,.35);}
hr {border-color: rgba(200,146,42,.35) !important;}
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)


def show_image(img, caption=None):
    try:
        st.image(img, caption=caption, width="stretch")
    except TypeError:  # older Streamlit
        st.image(img, caption=caption, use_container_width=True)


@st.cache_resource
def get_preprocessor():
    return ImagePreprocessor()


def get_nlp(custom_lexicon):
    return NLPPipeline(lexicon=custom_lexicon)


@st.cache_resource
def get_ocr(lang):
    from src.ocr_engine import OCREngine  # lazy: app still runs if Tesseract is missing
    return OCREngine(lang=lang)


def parse_lexicon(text):
    out = {}
    for ln in text.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            if k.strip() and v.strip():
                out[k.strip()] = v.strip()
    return out


def render_diff(pairs_by_line):
    rows = []
    for pairs in pairs_by_line:
        cells = []
        for old, new in pairs:
            if old == new:
                cells.append(html.escape(new))
            else:
                cells.append(f"<del>{html.escape(old)}</del> <mark>{html.escape(new)}</mark>")
        rows.append(" ".join(cells))
    return '<div class="leaf">' + "<br>".join(rows) + "</div>"


ss = st.session_state
ss.setdefault("raw_box", "")
ss.setdefault("ocr_error", None)

# ---------------- Header ----------------
st.markdown(
    '<div class="hero">'
    '<div class="kn">ಹಳೆಗನ್ನಡ<span class="arrow">&rarr;</span>ಹೊಸಗನ್ನಡ</div>'
    '<div class="en">Legacy to Literacy</div>'
    '<div class="sub">Reading Old Kannada manuscripts in the Kannada we speak today</div>'
    '<div class="frieze"></div></div>',
    unsafe_allow_html=True)

# ---------------- Sidebar ----------------
with st.sidebar:
    st.subheader("Settings")
    ocr_lang = st.text_input("Tesseract language", value="kan",
                             help="Use 'kan' (stock) or your custom Old-Kannada model name.")
    with st.expander("Extend the word list (Old = Modern)"):
        lex_text = st.text_area("One pair per line", placeholder="ಪೊೞಲ್=ಹೊಳಲು", height=120,
                                label_visibility="collapsed")
    st.caption("Pipeline: preprocess → Tesseract OCR → normalize → letter map → lexicon → ending rules")

custom_lex = parse_lexicon(lex_text)
nlp = get_nlp(custom_lex)

# ---------------- Input ----------------
tab_img, tab_text = st.tabs(["Scan a manuscript", "Paste text instead"])

with tab_img:
    up = st.file_uploader("Manuscript image", type=["jpg", "jpeg", "png", "tif", "tiff"])
    if up is not None:
        image = Image.open(up).convert("RGB")
        processed = get_preprocessor().preprocess(image)
        c1, c2 = st.columns(2)
        with c1:
            show_image(image, "Original")
        with c2:
            show_image(processed, "Preprocessed (denoise → flatten → deskew → binarize)")

        if st.button("Read the manuscript", type="primary"):
            ss.ocr_error = None
            try:
                with st.spinner("Running Tesseract OCR..."):
                    ss.raw_box = get_ocr(ocr_lang).extract_text(processed)
                if not ss.raw_box.strip():
                    ss.ocr_error = "OCR returned no text. Try a clearer or higher-resolution image."
            except Exception as e:
                ss.ocr_error = (f"OCR unavailable: {e}\n\nUse the 'Paste Old Kannada text' tab "
                                "to continue the demo.")
        if ss.ocr_error:
            st.warning(ss.ocr_error)
    else:
        st.info("Upload a scan to begin, or use the text tab.")

with tab_text:
    if st.button("Load sample text"):
        ss.raw_box = DEMO_TEXT
    st.caption("Paste OCR output (or type Old Kannada) here. Edits flow into the conversion below.")

# ---------------- OCR text (editable, shared by both inputs) ----------------
st.markdown("### ಹಳೆಗನ್ನಡ <small>Old Kannada text, edit any OCR mistakes</small>", unsafe_allow_html=True)
raw = st.text_area("Old Kannada text", height=150, key="raw_box",
                   label_visibility="collapsed",
                   placeholder="OCR output or pasted Old Kannada appears here. Fix OCR mistakes before converting.")

# ---------------- Conversion ----------------
st.markdown("### ಹೊಸಗನ್ನಡ <small>Modern Kannada</small>", unsafe_allow_html=True)
if raw.strip():
    pairs = nlp.process_with_diff(raw)
    if not pairs:
        st.warning("No Kannada characters found in the text.")
    else:
        total = sum(len(l) for l in pairs)
        changed = sum(1 for l in pairs for o, n in l if o != n)
        m1, m2, m3 = st.columns(3)
        m1.metric("Words", total)
        m2.metric("Converted", changed)
        m3.metric("Unchanged", total - changed)

        st.markdown(render_diff(pairs), unsafe_allow_html=True)
        st.caption("Struck-through is the original word; highlighted is its Modern Kannada form.")

        final_text = nlp.process_text(raw)
        st.text_area("Plain output (copy-ready)", value=final_text, height=130)
        st.download_button("Download as .txt", data=final_text.encode("utf-8"),
                           file_name="modern_kannada.txt", mime="text/plain; charset=utf-8")
else:
    st.info("Read a manuscript or load the sample text to see the conversion.")

st.divider()
st.caption("Baseline rule + lexicon system. Accuracy depends on OCR quality and lexicon coverage.")
