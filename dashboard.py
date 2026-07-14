"""
dashboard.py — Tableau de bord décisionnel ACPE

Run with:  streamlit run dashboard.py
(run src/01 through src/05 first so data/processed and outputs/ are populated)
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
OUT = ROOT / "outputs"

st.set_page_config(page_title="ACPE — Tableau de bord d'appariement", layout="wide")


@st.cache_data
def load_all():
    candidates = pd.read_csv(DATA / "candidates_clean.csv")
    offers = pd.read_csv(DATA / "offers_clean.csv")
    recs = pd.read_csv(OUT / "recommendations_top10.csv")
    metrics = {}
    if (OUT / "evaluation_metrics.json").exists():
        metrics = json.loads((OUT / "evaluation_metrics.json").read_text())
    return candidates, offers, recs, metrics


candidates, offers, recs, metrics = load_all()

st.title("ACPE — Système Intelligent d'Appariement")
st.caption("Tableau de bord destiné aux conseillers en emploi — IndabaX Congo 2026")

# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Candidats", f"{len(candidates):,}".replace(",", " "))
c2.metric("Offres", f"{len(offers):,}".replace(",", " "))
c3.metric("Secteurs représentés (offres)", offers["sector_canonical"].nunique())
c4.metric("Compatibilité moyenne (Top-1)", f"{recs[recs['rank']==1]['score'].mean():.2f}")
if metrics:
    c5.metric("Precision@5 vs référence ACPE", f"{metrics.get('Precision@5', 0):.2f}")
else:
    c5.metric("Precision@5", "n/a — lancer 05_evaluate.py")

st.divider()

# ---------------------------------------------------------------------------
# Sector / occupation demand
# ---------------------------------------------------------------------------
col1, col2 = st.columns(2)
with col1:
    st.subheader("Secteurs les plus représentés (offres)")
    sect_counts = offers["sector_canonical"].value_counts().head(10).reset_index()
    sect_counts.columns = ["Secteur", "Nombre d'offres"]
    fig = px.bar(sect_counts, x="Nombre d'offres", y="Secteur", orientation="h")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=420)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Métiers les plus demandés (candidats)")
    occ_counts = candidates["qualification_norm"].value_counts().head(10).reset_index()
    occ_counts.columns = ["Métier", "Nombre de candidats"]
    fig = px.bar(occ_counts, x="Nombre de candidats", y="Métier", orientation="h")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=420)
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Sector supply/demand gap
# ---------------------------------------------------------------------------
st.subheader("Écart Offre / Demande par secteur")
offer_sect = offers["sector_canonical"].value_counts().rename("offres")
cand_sect = candidates["sector_canonical"].value_counts().rename("candidats")
gap = pd.concat([offer_sect, cand_sect], axis=1).fillna(0)
gap["offres"] = pd.to_numeric(gap["offres"], errors="coerce")
gap["candidats"] = pd.to_numeric(gap["candidats"], errors="coerce")
gap["candidats_par_offre"] = (gap["candidats"] / gap["offres"].replace(0, float('nan'))).round(1)
gap = gap.sort_values("candidats_par_offre", ascending=False)
st.dataframe(gap, use_container_width=True)
st.caption("Un ratio élevé indique une forte pression (beaucoup de candidats pour peu d'offres) "
           "dans ce secteur — utile pour orienter les campagnes de reconversion.")

st.divider()

# ---------------------------------------------------------------------------
# Geography
# ---------------------------------------------------------------------------
st.subheader("Répartition géographique des offres")
loc_counts = offers["location_raw"].value_counts().head(15).reset_index()
loc_counts.columns = ["Lieu", "Nombre d'offres"]
st.bar_chart(loc_counts.set_index("Lieu"))

st.divider()

# ---------------------------------------------------------------------------
# Recommendation stats + evaluation
# ---------------------------------------------------------------------------
st.subheader("Statistiques sur les recommandations générées")
r1, r2 = st.columns(2)
with r1:
    st.write("Distribution du score de compatibilité (Top-1 par candidat)")
    top1 = recs[recs["rank"] == 1]
    fig = px.histogram(top1, x="score", nbins=30)
    st.plotly_chart(fig, use_container_width=True)
with r2:
    if metrics:
        st.write("Performance vs référence ACPE (Appariement_Demandeurs_Offres)")
        met_df = pd.DataFrame({
            "Métrique": ["Precision@5", "Recall@5", "NDCG@5", "Precision@10", "Recall@10", "NDCG@10"],
            "Valeur": [metrics.get(k, None) for k in
                       ["Precision@5", "Recall@5", "NDCG@5", "Precision@10", "Recall@10", "NDCG@10"]],
        })
        st.dataframe(met_df, use_container_width=True, hide_index=True)
        st.caption("⚠️ Le fichier de référence ACPE a lui-même été généré par un processus "
                   "automatique en amont (voir README §Limites) — ces métriques mesurent "
                   "l'accord avec ce référentiel, pas un taux de placement réel vérifié.")
    else:
        st.info("Lancer `python src/05_evaluate.py` pour afficher les métriques.")

st.divider()

# ---------------------------------------------------------------------------
# Candidate lookup
# ---------------------------------------------------------------------------
st.subheader("Consulter les recommandations d'un candidat")
cand_id = st.selectbox("Candidat", candidates["candidate_id"].head(200))
cand_recs = recs[recs["candidate_id"] == cand_id].sort_values("rank")
cand_info = candidates.loc[candidates["candidate_id"] == cand_id].iloc[0]
st.write(f"**Qualification déclarée :** {cand_info['qualification_raw']} · "
         f"**Secteur :** {cand_info['sector_canonical']} · "
         f"**Objectif :** {cand_info['objectif']}")
display = cand_recs.merge(offers[["offer_id", "title_raw", "location_raw", "company_name"]],
                           left_on="job_id", right_on="offer_id")[
    ["rank", "title_raw", "company_name", "location_raw", "score"]
]
display.columns = ["Rang", "Offre", "Entreprise", "Lieu", "Score de compatibilité"]
st.dataframe(display, use_container_width=True, hide_index=True)
