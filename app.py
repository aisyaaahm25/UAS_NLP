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
body {
    background-color: #FFF8F0;
}
.card {
    background: white;
    padding: 20px;
    border-radius: 18px;
    box-shadow: 0px 6px 18px rgba(0,0,0,0.06);
    margin-bottom: 20px;
}
.badge {
    background-color: #FFE0B2;
    color: #E65100;
    padding: 6px 12px;
    border-radius: 12px;
    font-size: 13px;
    font-weight: bold;
}
.title {
    font-size: 22px;
    font-weight: 700;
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


# --------------------------------
# UI HEADER
# --------------------------------
st.markdown("## 🍽️ Resep Pintar Indonesia")
st.markdown("✨ *Cari resep masakan pakai kata, bahan, atau deskripsi rasa*")

st.markdown("---")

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
                    <p>{row['Ingredients']}</p>
                </details>
                <details>
                    <summary><b>👨‍🍳 Langkah Memasak</b></summary>
                    <p>{row['Steps']}</p>
                </details>
            """, unsafe_allow_html=True)

            if pd.notna(row["URL"]):
                st.markdown(f"🔗 [Sumber Resep]({row['URL']})")

            st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------
# FOOTER
# --------------------------------
st.markdown("---")
st.caption("💡 Dibuat dengan Hybrid Search (TF-IDF + SentenceTransformer)")
