import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------
# PAGE CONFIG
# --------------------------------
st.set_page_config(
    page_title="Resep Pintar 🍳",
    page_icon="🍜",
    layout="wide"
)

# --------------------------------
# CUSTOM CSS (GEMES MODE)
# --------------------------------
st.markdown("""
<style>
/* ===== GLOBAL ===== */
body {
    background-color: #FFEFF4;
    font-family: "Segoe UI", sans-serif;
}

/* ===== HEADER ===== */
.header {
    background: linear-gradient(135deg, #F8BBD0, #FCE4EC);
    padding: 34px;
    border-radius: 26px;
    margin-top: 1.5rem;   /* ⬅️ INI KUNCINYA */
    margin-bottom: 30px;
    text-align: center;
    box-shadow: 0 12px 30px rgba(236,64,122,0.25);
}


.title {
    font-size: 22px;
    font-weight: 800;
    color: #C2185B;
    margin-bottom: 8px;
}


.header-subtitle {
    font-size: 16px;
    color: #6A1B9A;
}

/* ===== CARD UTAMA ===== */
.card {
    background: #FFF7FA;
    padding: 26px 28px;
    border-radius: 20px;
    margin-bottom: 26px;
    box-shadow: 0 10px 30px rgba(236,64,122,0.12);
    border-left: 6px solid #EC407A;
}


/* ===== JUDUL RESEP ===== */
.recipe-title {
    font-size: 22px;
    font-weight: 800;
    color: #C2185B;
    margin-bottom: 6px;
}

/* ===== BADGE ===== */
.badge {
    background: linear-gradient(135deg, #EC407A, #D81B60);
    color: white;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    display: inline-block;
    margin-bottom: 14px;
}


/* ===== ACCORDION BOX ===== */
.box {
    background: #FFF5F8;
    border: 1.5px solid #F8BBD0;
    border-radius: 14px;
    margin-top: 14px;
    overflow: hidden;
}

.box summary {
    padding: 14px 18px;
    cursor: pointer;
    font-weight: 700;
    color: #AD1457;
    list-style: none;
    display: flex;
    align-items: center;
    gap: 10px;
}

.box summary:hover {
    background: #FCE4EC;
}

.box-content {
    padding: 16px 22px;
    background: #FFF7FA;
}

/* ===== LIST ===== */
.box-content ul {
    padding-left: 20px;
}

.box-content li {
    margin-bottom: 8px;
    line-height: 1.6;
}

.box-content ol {
    padding-left: 20px;
}

            /* ===== BUTTON ===== */
.stButton > button {
    background-color: #EC407A;
    color: white;
    border-radius: 12px;
    padding: 0.6em 1.4em;
    font-weight: 700;
    border: none;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background-color: #D81B60;
    transform: translateY(-1px);
}

details {
    background: #FFEFF4;
    border-radius: 14px;
    padding: 10px 14px;
    margin-bottom: 10px;
}

details summary {
    font-weight: 700;
    color: #AD1457;
    cursor: pointer;
}

.block-container {
    padding-top: 2rem;
    padding-left: 3rem;
    padding-right: 3rem;
}
            
/* ===== INPUT & SELECT (FULL OVERRIDE) ===== */

/* wrapper luar */
.stTextInput > div,
.stSelectbox > div {
    background: transparent !important;
}

/* container tengah */
.stTextInput > div > div,
.stSelectbox > div > div {
    background-color: #FFF5F8 !important;   /* pink muda */
    border: 2px solid #F48FB1 !important;    /* border pink */
    border-radius: 14px !important;
    box-shadow: none !important;             /* HILANGKAN BAYANGAN ABU */
}

/* input aslinya */
.stTextInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: transparent !important;
    box-shadow: none !important;
    border: none !important;
    color: #4A154B;
}

/* focus state */
.stTextInput > div > div:focus-within,
.stSelectbox > div > div:focus-within {
    border-color: #EC407A !important;
    box-shadow: 0 0 0 2px rgba(236,64,122,0.25) !important;
}

.footer {
    text-align: center;
    font-size: 13px;
    color: #AD1457;
    opacity: 0.6;
    margin-bottom: 2rem;
}


</style>
""", unsafe_allow_html=True)




# --------------------------------
# LOAD MODELS & DATA
# --------------------------------
@st.cache_resource
def load_all():
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    with open("tfidf.pkl", "rb") as f:
        tfidf = pickle.load(f)

    metadata = pd.read_pickle("recipes_metadata (3).pkl")
    embeddings = np.load("recipe_embeddings.npy")

    tfidf_matrix = tfidf.transform(
        metadata["Title"] + " " +
        metadata["Ingredients"] + " " +
        metadata["Steps"]
    )

    return model, tfidf, tfidf_matrix, embeddings, metadata


model, tfidf, tfidf_matrix, embeddings, metadata = load_all()

# --------------------------------
# HYBRID SEARCH
# --------------------------------
def hybrid_search(query, top_k=5):
    # 1. Keyword filter
    q_tfidf = tfidf.transform([query])
    keyword_scores = cosine_similarity(q_tfidf, tfidf_matrix)[0]

    candidate_idx = np.argsort(keyword_scores)[-50:]

    # 2. Semantic ranking
    q_emb = model.encode([query])
    semantic_scores = cosine_similarity(
        q_emb,
        embeddings[candidate_idx]
    )[0]

    final_idx = candidate_idx[
        np.argsort(semantic_scores)[::-1][:top_k]
    ]

    return metadata.iloc[final_idx], semantic_scores[:top_k]

def to_bullet_list(text):
    if pd.isna(text):
        return ""
    items = [i.strip() for i in text.replace("--", "\n").split("\n") if i.strip()]
    li_items = "".join([f"<li>{item}</li>" for item in items])
    return f"<ul>{li_items}</ul>"


# --------------------------------
# UI HEADER
# --------------------------------
st.markdown("""
<div class="header">
    <div class="title">🍽️ Resep Pintar Indonesia</div>
    <div class="header-subtitle">
        Cari resep masakan pakai kata, bahan, atau deskripsi rasa ✨
    </div>
</div>
""", unsafe_allow_html=True)




# --------------------------------
# SEARCH BOX
# --------------------------------
col1, col2 = st.columns([4,1])

with col1:
    query = st.text_input("🔍 Mau masak apa hari ini?", placeholder="contoh: ikan udang pedas")

with col2:
    top_k = st.selectbox("Jumlah hasil", [3,5,7,10], index=1)

# --------------------------------
# SEARCH ACTION
# --------------------------------
if st.button("🍳 Cari Resep"):
    if query.strip() == "":
        st.warning("⚠️ Kata kunci belum diisi")
    else:
        with st.spinner("🔎 Sedang mencari resep terbaik..."):
            results, scores = hybrid_search(query, top_k)

        st.success(f"🎉 Ditemukan {len(results)} resep terbaik!")

        for i, row in results.iterrows():
            st.markdown(f"""
            <div class="card">
                <div class="title">🍛 {row['Title']}</div>
                <span class="badge">Skor relevansi tinggi</span>
                <br><br>
                <details>
    <summary><b>📋 Bahan-bahan</b></summary>
    {to_bullet_list(row['Ingredients'])}
</details>

<details>
    <summary><b>👨‍🍳 Langkah Memasak</b></summary>
    {to_bullet_list(row['Steps'])}
</details>

            """, unsafe_allow_html=True)

            if pd.notna(row["URL"]):
                st.markdown(f"🔗 [Sumber Resep]({row['URL']})")

            st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------
# FOOTER
# --------------------------------
st.markdown("""
<div class="footer">
© 2025 Resep Pintar Indonesia. Dibuat oleh kelompok1.
</div>
""", unsafe_allow_html=True)
