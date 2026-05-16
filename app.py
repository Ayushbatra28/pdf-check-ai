import streamlit as st
import fitz  # PyMuPDF
from groq import Groq

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="PDF Check AI",
    page_icon="📄",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

h1, h2, h3 {
    font-family: 'Syne', sans-serif !important;
}

/* Hide default Streamlit header */
#MainMenu, header, footer { visibility: hidden; }

/* Main container */
.main .block-container {
    padding-top: 2rem;
    max-width: 1100px;
}

/* Hero title */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.8rem;
    font-weight: 700;
    letter-spacing: -1px;
    color: #1a1a2e;
    line-height: 1.1;
}
.hero-sub {
    font-family: 'DM Sans', sans-serif;
    font-size: 1.05rem;
    color: #6b7280;
    margin-top: 0.3rem;
    font-weight: 300;
}

/* Mode cards */
.mode-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #7c3aed;
}

/* Result box */
.result-box {
    background: #f8f7ff;
    border-left: 4px solid #7c3aed;
    border-radius: 0 12px 12px 0;
    padding: 1.5rem 1.8rem;
    font-family: 'DM Sans', sans-serif;
    font-size: 1rem;
    line-height: 1.8;
    color: #1a1a2e;
    margin-top: 1rem;
}

/* PDF preview box */
.pdf-meta {
    background: #fff;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    font-size: 0.9rem;
    color: #374151;
}

/* Stat cards */
.stat-row {
    display: flex;
    gap: 1rem;
    margin: 1rem 0;
}
.stat-card {
    flex: 1;
    background: #fff;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 0.8rem 1rem;
    text-align: center;
}
.stat-num {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 700;
    color: #7c3aed;
}
.stat-label {
    font-size: 0.75rem;
    color: #9ca3af;
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* Spinner override */
.stSpinner > div { border-top-color: #7c3aed !important; }

/* Buttons */
.stButton > button {
    background: #7c3aed !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.5rem !important;
    transition: background 0.2s !important;
}
.stButton > button:hover {
    background: #6d28d9 !important;
}

/* Text input */
.stTextArea textarea, .stTextInput input {
    border-radius: 8px !important;
    border-color: #d1d5db !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* Selectbox */
.stSelectbox > div > div {
    border-radius: 8px !important;
}

/* Divider */
hr { border-color: #f0f0f0; }
</style>
""", unsafe_allow_html=True)


# ── Helper: extract text from PDF ────────────────────────────
def extract_pdf_text(uploaded_file) -> tuple[str, dict]:
    pdf_bytes = uploaded_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    meta = {
        "pages": doc.page_count,
        "words": len(full_text.split()),
        "chars": len(full_text),
        "title": doc.metadata.get("title", "Untitled"),
        "author": doc.metadata.get("author", "Unknown"),
    }
    doc.close()
    return full_text, meta


# ── Helper: call Groq ─────────────────────────────────────────
def ask_openai(api_key: str, system_prompt: str, user_prompt: str) -> str:
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=1500,
        stream=True,
    )
    result = ""
    placeholder = st.empty()
    for chunk in response:
        delta = chunk.choices[0].delta.content or ""
        result += delta
        placeholder.markdown(f'<div class="result-box">{result}▌</div>', unsafe_allow_html=True)
    placeholder.markdown(f'<div class="result-box">{result}</div>', unsafe_allow_html=True)
    return result


# ── Mode configs ──────────────────────────────────────────────
MODES = {
    "📋 Summarize": {
        "desc": "Get a clean, structured summary of the PDF",
        "system": "You are an expert document analyst. Summarize the provided document clearly and concisely. Use bullet points for key points. Be structured.",
        "prompt": lambda text, q: f"Summarize this document:\n\n{text[:6000]}",
    },
    "✅ Grammar & Errors": {
        "desc": "Find grammar mistakes, typos, and writing issues",
        "system": "You are a professional editor. Check the text for grammar errors, typos, awkward phrasing, and writing issues. List each issue clearly with the original text and suggestion.",
        "prompt": lambda text, q: f"Check this text for grammar and errors:\n\n{text[:6000]}",
    },
    "❓ Ask a Question": {
        "desc": "Ask anything about the PDF content",
        "system": "You are a helpful assistant. Answer the user's question strictly based on the document provided. If the answer isn't in the document, say so clearly.",
        "prompt": lambda text, q: f"Document:\n{text[:6000]}\n\nQuestion: {q}",
    },
    "📊 Key Insights": {
        "desc": "Extract key facts, numbers, and insights",
        "system": "You are a data analyst. Extract the most important facts, statistics, insights, and key takeaways from the document. Format as a numbered list.",
        "prompt": lambda text, q: f"Extract key insights from:\n\n{text[:6000]}",
    },
    "🌐 Translate": {
        "desc": "Translate the PDF content to another language",
        "system": "You are a professional translator. Translate the provided text accurately. Maintain the original structure and formatting.",
        "prompt": lambda text, q: f"Translate this to {q}:\n\n{text[:3000]}",
    },
}


# ── UI Layout ─────────────────────────────────────────────────
col_left, col_right = st.columns([1.1, 1.9], gap="large")

with col_left:
    st.markdown('<div class="hero-title">PDF<br>Check AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Upload · Analyze · Understand</div>', unsafe_allow_html=True)

    st.markdown("---")

    # API Key
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Your key is never stored"
    )

    # Upload
    uploaded_file = st.file_uploader(
        "Drop your PDF here",
        type=["pdf"],
        label_visibility="visible"
    )

    # Mode select
    st.markdown('<div class="mode-label">Analysis Mode</div>', unsafe_allow_html=True)
    mode = st.selectbox(
        "Mode",
        list(MODES.keys()),
        label_visibility="collapsed"
    )
    st.caption(MODES[mode]["desc"])

    # Extra input for certain modes
    extra_input = ""
    if mode == "❓ Ask a Question":
        extra_input = st.text_area("Your question", placeholder="What is the main conclusion?", height=80)
    elif mode == "🌐 Translate":
        extra_input = st.text_input("Target language", placeholder="Hindi / French / Spanish...")

    run_btn = st.button("⚡ Analyze PDF", use_container_width=True)

with col_right:
    if uploaded_file is None:
        # Empty state
        st.markdown("""
        <div style="height:400px; display:flex; align-items:center; justify-content:center;
                    flex-direction:column; border: 2px dashed #e5e7eb; border-radius:16px; color:#9ca3af;">
            <div style="font-size:3rem;">📄</div>
            <div style="font-family:'Syne',sans-serif; font-size:1.1rem; margin-top:0.5rem;">Upload a PDF to get started</div>
            <div style="font-size:0.85rem; margin-top:0.3rem;">Supports any text-based PDF</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Show PDF stats
        with st.spinner("Reading PDF..."):
            text, meta = extract_pdf_text(uploaded_file)

        st.markdown(f"""
        <div class="pdf-meta">
            <strong>📄 {uploaded_file.name}</strong><br>
            <span style="color:#9ca3af; font-size:0.85rem;">
                Author: {meta['author']} &nbsp;|&nbsp; Title: {meta['title']}
            </span>
        </div>
        <div class="stat-row">
            <div class="stat-card"><div class="stat-num">{meta['pages']}</div><div class="stat-label">Pages</div></div>
            <div class="stat-card"><div class="stat-num">{meta['words']:,}</div><div class="stat-label">Words</div></div>
            <div class="stat-card"><div class="stat-num">{meta['chars']:,}</div><div class="stat-label">Characters</div></div>
        </div>
        """, unsafe_allow_html=True)

        # Show raw text preview
        with st.expander("📝 Preview extracted text"):
            st.text(text[:1500] + ("..." if len(text) > 1500 else ""))

        # Run analysis
        if run_btn:
            if not api_key:
                st.error("⚠️ Please enter your Groq API key.")
            elif not text.strip():
                st.warning("⚠️ No text found in PDF. It may be scanned/image-based.")
            else:
                st.markdown(f"**{mode} Result:**")
                with st.spinner("Analyzing with AI..."):
                    cfg = MODES[mode]
                    ask_openai(
                        api_key=api_key,
                        system_prompt=cfg["system"],
                        user_prompt=cfg["prompt"](text, extra_input),
                    )

        elif not run_btn and uploaded_file:
            st.info("👆 Choose a mode on the left and click **Analyze PDF**")
