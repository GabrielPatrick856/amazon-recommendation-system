"""
Amazon Product Recommendation System - Demo App
Group 9 - TBS Education Barcelona
"""

import streamlit as st
import pandas as pd
import numpy as np
import requests
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

st.set_page_config(
    page_title="Amazon Recommendation System - Group 9",
    page_icon="🛒",
    layout="wide",
)

st.title("🛒 Amazon Product Recommendation System")
st.markdown("**Group 9 — TBS Education Barcelona**")
st.markdown("---")


# ─── Data Loading & Model Training (cached) ───────────────────────────────────
@st.cache_data
def load_and_prepare_data():
    df = pd.read_excel("data/Group9.xlsx")

    df = df.assign(
        Reviews=df["Reviews"].fillna(""),
        Timestamp=pd.to_datetime(
            df["Timestamp"], format="%d/%m/%Y  %H:%M:%S", errors="coerce"
        ),
    )
    df = (
        df.sort_values("Timestamp")
        .drop_duplicates(subset=["UserId", "ProductId"], keep="last")
        .reset_index(drop=True)
    )

    # Filter users/products with >= 3 reviews
    df_filtered = df.copy()
    for _ in range(5):
        user_counts = df_filtered["UserId"].value_counts()
        product_counts = df_filtered["ProductId"].value_counts()
        df_filtered = df_filtered[
            (df_filtered["UserId"].isin(user_counts[user_counts >= 3].index))
            & (
                df_filtered["ProductId"].isin(
                    product_counts[product_counts >= 3].index
                )
            )
        ]

    train_data, _ = train_test_split(df_filtered, test_size=0.2, random_state=42)

    # User-Item matrix
    user_item_matrix = train_data.pivot_table(
        index="UserId", columns="ProductId", values="Rating", fill_value=0
    )

    # Item similarity
    item_sim = cosine_similarity(user_item_matrix.T)
    item_similarity_df = pd.DataFrame(
        item_sim, index=user_item_matrix.columns, columns=user_item_matrix.columns
    )

    # User similarity
    user_sim = cosine_similarity(user_item_matrix)
    user_similarity_df = pd.DataFrame(
        user_sim, index=user_item_matrix.index, columns=user_item_matrix.index
    )

    # SVD
    user_ratings_mean = user_item_matrix.mean(axis=1)
    matrix_normalized = user_item_matrix.sub(user_ratings_mean, axis=0)
    sparse_matrix = csr_matrix(matrix_normalized.values)
    k = min(20, min(sparse_matrix.shape) - 1)
    U, sigma, Vt = svds(sparse_matrix, k=k)
    predicted_ratings = (
        np.dot(np.dot(U, np.diag(sigma)), Vt)
        + user_ratings_mean.values.reshape(-1, 1)
    )
    predicted_ratings = np.clip(predicted_ratings, 1, 5)
    svd_predictions_df = pd.DataFrame(
        predicted_ratings,
        index=user_item_matrix.index,
        columns=user_item_matrix.columns,
    )

    return (
        df,
        df_filtered,
        train_data,
        user_item_matrix,
        item_similarity_df,
        user_similarity_df,
        svd_predictions_df,
    )


@st.cache_data(ttl=3600)
def check_amazon_image(asin):
    """Check if an Amazon product image exists and is not a blank 1x1 pixel."""
    url = f"https://images-na.ssl-images-amazon.com/images/P/{asin}.01._SCLZZZZZZZ_.jpg"
    try:
        resp = requests.head(url, timeout=3)
        if resp.status_code != 200:
            return None
        content_length = int(resp.headers.get("Content-Length", 0))
        if content_length < 1000:
            return None
        return url
    except Exception:
        return None


# ─── Recommendation Functions ─────────────────────────────────────────────────
def item_based_recommend(user_id, user_item_matrix, item_similarity_df, df_ref, n=5):
    if user_id not in user_item_matrix.index:
        return pd.DataFrame()
    user_ratings = user_item_matrix.loc[user_id]
    rated_products = set(user_ratings[user_ratings > 0].index)
    liked_products = user_ratings[user_ratings >= 4].index.tolist()
    if not liked_products:
        liked_products = list(rated_products)
    scores = {}
    for product in user_item_matrix.columns:
        if product in rated_products:
            continue
        sim_sum, weighted_sum = 0, 0
        for liked in liked_products:
            sim = item_similarity_df.loc[product, liked]
            if sim > 0:
                weighted_sum += sim * user_ratings[liked]
                sim_sum += sim
        if sim_sum > 0:
            scores[product] = weighted_sum / sim_sum
    top_products = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
    results = []
    for pid, score in top_products:
        prod_rows = df_ref[df_ref["ProductId"] == pid]
        name = prod_rows["product_name"].iloc[0] if len(prod_rows) > 0 else pid
        n_reviews = len(prod_rows)
        results.append({"Product": name, "Predicted Rating": round(score, 2), "ProductId": pid, "Reviews": n_reviews})
    return pd.DataFrame(results)


def user_based_recommend(
    user_id, user_item_matrix, user_similarity_df, df_ref, n=5, k=10
):
    if user_id not in user_similarity_df.index:
        return pd.DataFrame()
    similar_users = user_similarity_df[user_id].nlargest(k + 1)[1:]
    user_ratings = user_item_matrix.loc[user_id]
    rated_products = set(user_ratings[user_ratings > 0].index)
    scores = {}
    for product in user_item_matrix.columns:
        if product in rated_products:
            continue
        weighted_sum, sim_sum = 0, 0
        for sim_user, sim_score in similar_users.items():
            rating = user_item_matrix.loc[sim_user, product]
            if rating > 0 and sim_score > 0:
                weighted_sum += sim_score * rating
                sim_sum += sim_score
        if sim_sum > 0:
            scores[product] = weighted_sum / sim_sum
    top_products = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
    results = []
    for pid, score in top_products:
        prod_rows = df_ref[df_ref["ProductId"] == pid]
        name = prod_rows["product_name"].iloc[0] if len(prod_rows) > 0 else pid
        n_reviews = len(prod_rows)
        results.append({"Product": name, "Predicted Rating": round(score, 2), "ProductId": pid, "Reviews": n_reviews})
    return pd.DataFrame(results)


def svd_recommend(user_id, svd_predictions_df, user_item_matrix, df_ref, n=5):
    if user_id not in svd_predictions_df.index:
        return pd.DataFrame()
    user_actual = user_item_matrix.loc[user_id]
    rated_products = set(user_actual[user_actual > 0].index)
    user_preds = svd_predictions_df.loc[user_id].drop(
        labels=list(rated_products), errors="ignore"
    )
    top_products = user_preds.nlargest(n)
    results = []
    for pid, score in top_products.items():
        prod_rows = df_ref[df_ref["ProductId"] == pid]
        name = prod_rows["product_name"].iloc[0] if len(prod_rows) > 0 else pid
        n_reviews = len(prod_rows)
        results.append({"Product": name, "Predicted Rating": round(score, 2), "ProductId": pid, "Reviews": n_reviews})
    return pd.DataFrame(results)


# ─── Load Everything ───────────────────────────────────────────────────────────
with st.spinner("Chargement des donnees et entrainement des modeles..."):
    (
        df,
        df_filtered,
        train_data,
        user_item_matrix,
        item_similarity_df,
        user_similarity_df,
        svd_predictions_df,
    ) = load_and_prepare_data()

all_user_ids = sorted(df_filtered["UserId"].unique().tolist())

# ─── User Input ───────────────────────────────────────────────────────────────
st.subheader("Entrez un ID client pour obtenir ses recommandations")

col_input, col_n = st.columns([3, 1])
with col_input:
    user_id = st.text_input(
        "User ID",
        placeholder="Ex: AG73BVBKUOH22USSFJA5ZWL7AKXA",
        help="Collez un UserId present dans le dataset",
    )
with col_n:
    n_recs = st.number_input("Nombre de recommandations", min_value=1, max_value=20, value=5)

# Quick picker for testing
with st.expander("Pas d'ID sous la main ? Choisissez-en un ici"):
    active_users = train_data["UserId"].value_counts().head(20)
    quick_pick = st.selectbox(
        "Utilisateurs les plus actifs",
        [""] + active_users.index.tolist(),
        format_func=lambda x: f"{x} ({active_users[x]} avis)" if x else "-- Choisir --",
    )
    if quick_pick:
        user_id = quick_pick

# ─── Results ──────────────────────────────────────────────────────────────────
if user_id:
    if user_id not in user_item_matrix.index:
        st.error(
            f"L'utilisateur **{user_id}** n'est pas dans le modele. "
            "Verifiez l'ID ou choisissez-en un dans la liste ci-dessus."
        )
    else:
        # Show user purchase history
        user_history = df_filtered[df_filtered["UserId"] == user_id][
            ["product_name", "Rating", "Timestamp"]
        ].sort_values("Timestamp", ascending=False)
        user_history = user_history.assign(
            Timestamp=user_history["Timestamp"].dt.strftime("%d/%m/%Y %H:%M")
        )
        st.markdown("---")
        st.markdown(f"### Historique du client ({len(user_history)} produits notes)")
        st.dataframe(
            user_history.rename(columns={"product_name": "Produit", "Rating": "Note", "Timestamp": "Date"}).reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
            height=200,
        )

        # Recommendations from each model
        st.markdown("---")
        st.markdown("### Recommandations")

        def render_stars(rating):
            full = int(rating)
            half = 1 if rating - full >= 0.25 else 0
            empty = 5 - full - half
            return (
                '<span style="color:#f1c40f;font-size:16px;">'
                + "&#9733;" * full
                + ("&#9734;" if half else "")
                + "</span>"
                + '<span style="color:#555;font-size:16px;">'
                + "&#9734;" * empty
                + "</span>"
            )

        def render_recs(title, icon, color, recs_df):
            st.markdown(
                f'<div style="background:{color};padding:12px 16px;border-radius:10px;margin-bottom:8px;">'
                f'<span style="font-size:20px;">{icon}</span> '
                f'<strong style="font-size:16px;">{title}</strong></div>',
                unsafe_allow_html=True,
            )
            if len(recs_df) == 0:
                st.info("Pas de recommandations disponibles.")
                return
            for i, row in recs_df.iterrows():
                stars_html = render_stars(row["Predicted Rating"])
                asin = row.get("ProductId", "")
                img_url = check_amazon_image(asin)
                if img_url:
                    img_html = (
                        f'<img src="{img_url}" alt="" style="width:60px;height:60px;object-fit:contain;'
                        f'border-radius:6px;background:#fff;padding:4px;flex-shrink:0;">'
                    )
                else:
                    img_html = (
                        '<div style="width:60px;height:60px;background:#2d2d3d;border-radius:6px;'
                        'display:flex;align-items:center;justify-content:center;font-size:28px;flex-shrink:0;">'
                        '📦</div>'
                    )
                st.markdown(
                    f'<div style="background:#1e1e2e;border:1px solid #333;border-radius:8px;'
                    f'padding:10px 14px;margin-bottom:6px;display:flex;align-items:center;gap:12px;">'
                    f'{img_html}'
                    f'<div style="flex:1;min-width:0;">'
                    f'<div style="font-size:14px;color:#e0e0e0;margin-bottom:4px;'
                    f'overflow:hidden;text-overflow:ellipsis;">'
                    f"<strong>{i + 1}.</strong> {row['Product']}</div>"
                    f'<div>{stars_html} '
                    f'<span style="color:#aaa;font-size:13px;margin-left:6px;">'
                    f'{row["Predicted Rating"]:.2f}/5</span>'
                    f'<span style="color:#888;font-size:12px;margin-left:8px;">'
                    f'({row.get("Reviews", 0)} avis)</span></div>'
                    f"</div></div>",
                    unsafe_allow_html=True,
                )

        col1, col2, col3 = st.columns(3)

        with col1:
            ib = item_based_recommend(
                user_id, user_item_matrix, item_similarity_df, df, n=n_recs
            )
            render_recs("Item-Based CF", "🔵", "#1a3a5c", ib)

        with col2:
            ub = user_based_recommend(
                user_id, user_item_matrix, user_similarity_df, df, n=n_recs
            )
            render_recs("User-Based CF", "🔴", "#5c1a1a", ub)

        with col3:
            sv = svd_recommend(
                user_id, svd_predictions_df, user_item_matrix, df, n=n_recs
            )
            render_recs("SVD", "🟢", "#1a5c2e", sv)
