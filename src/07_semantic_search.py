"""
07_semantic_search.py  (Bonus 1: Recherche intelligente)

Free-text natural-language search over offers and candidates, e.g.:
  "Je recherche un développeur Python à Brazzaville."
  "Je cherche un candidat en comptabilité avec une mobilité nationale."

Implementation note: this is TF-IDF + cosine similarity over the same
vectorizer/vocabulary used by the matching engine, not a dense semantic
embedding model. This sandbox's network egress is restricted to package
registries (pypi/npm) and cannot reach a model hub to download pretrained
sentence-embedding weights, so a true dense-embedding semantic search
(Sentence-Transformers / ChromaDB, as suggested in the guide) is listed as
a documented upgrade path in README.md rather than silently faked here.
TF-IDF still retrieves reasonably well for this corpus because job/candidate
text is short and keyword-dense (job titles, sector names, city names), and
because query terms are matched against the *combined* text/sector/location
signal, not raw keywords alone -- so it partially generalizes past exact
string matches (e.g. plural/singular, minor phrasing).
"""
import re
import unicodedata
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"


def norm(s):
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", s).strip().lower()


CITY_HINTS = ["brazzaville", "pointe-noire", "pointe noire", "dolisie", "nkayi",
              "ouesso", "owando", "impfondo", "sibiti", "madingou", "kinkala",
              "gamboma", "ewo", "loandjili"]

MOBILITY_HINTS = {"mobilite nationale": "oui", "mobile": "oui", "national": "oui"}


def extract_location_hint(query_norm: str):
    for c in CITY_HINTS:
        if norm(c) in query_norm:
            return c
    return None


def load_engine():
    vectorizer = pickle.load(open(DATA / "tfidf_vectorizer.pkl", "rb"))
    offer_matrix = sp.load_npz(DATA / "offer_tfidf.npz")
    cand_matrix = sp.load_npz(DATA / "candidate_tfidf.npz")
    offers = pd.read_csv(DATA / "offers_clean.csv")
    candidates = pd.read_csv(DATA / "candidates_clean.csv")
    return vectorizer, offer_matrix, cand_matrix, offers, candidates


def search_offers(query: str, top_k=5):
    vectorizer, offer_matrix, _, offers, _ = load_engine()
    q_norm = norm(query)
    loc_hint = extract_location_hint(q_norm)
    q_vec = vectorizer.transform([q_norm])
    q_vec = q_vec / (np.sqrt(q_vec.multiply(q_vec).sum()) or 1.0)
    sims = (offer_matrix @ q_vec.T).toarray().ravel()

    if loc_hint:
        loc_boost = offers["location_norm"].fillna("").apply(
            lambda x: 0.15 if loc_hint.replace("-", " ") in norm(x) else 0.0
        ).values
        sims = sims + loc_boost

    top = np.argsort(-sims)[:top_k]
    result = offers.iloc[top][["offer_id", "title_raw", "sector_canonical",
                                "location_raw", "company_name"]].copy()
    result["relevance_score"] = sims[top].round(4)
    return result.reset_index(drop=True)


def search_candidates(query: str, top_k=5):
    vectorizer, _, cand_matrix, _, candidates = load_engine()
    q_norm = norm(query)
    q_vec = vectorizer.transform([q_norm])
    q_vec = q_vec / (np.sqrt(q_vec.multiply(q_vec).sum()) or 1.0)
    sims = (cand_matrix @ q_vec.T).toarray().ravel()

    if "mobilite nationale" in q_norm or "mobile" in q_norm:
        mob_boost = np.where(candidates["mobility_raw"].fillna("").str.lower() == "oui", 0.15, 0.0)
        sims = sims + mob_boost

    top = np.argsort(-sims)[:top_k]
    result = candidates.iloc[top][["candidate_id", "qualification_raw",
                                    "sector_canonical", "mobility_raw"]].copy()
    result["relevance_score"] = sims[top].round(4)
    return result.reset_index(drop=True)


if __name__ == "__main__":
    for q in ["Je recherche un développeur Python à Brazzaville",
              "Je cherche un comptable"]:
        print(f"\n=== OFFERS for: '{q}' ===")
        print(search_offers(q).to_string(index=False))

    print(f"\n=== CANDIDATES for: 'Je cherche un candidat en comptabilité avec une mobilité nationale' ===")
    print(search_candidates("Je cherche un candidat en comptabilité avec une mobilité nationale").to_string(index=False))
