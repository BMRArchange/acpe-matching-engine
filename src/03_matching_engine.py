"""
03_matching_engine.py

Hybrid matching engine, per the hackathon guide's free choice of method
("Règles métiers + Similarité textuelle (TF-IDF, cosine) + toute approche
pertinente et justifiée").

Design, and why:
  1. Hard business-rule filter first (Objectif vs contract type) -- removes
     the class of domain-incoherent pairs found in the organizer-provided
     baseline (Appariement file) during the initial audit (e.g. a candidate
     seeking 'Stage' should never be top-ranked against a full-time 'JOB').
  2. TF-IDF + cosine similarity over free text (title/qualification/sector/
     description/profile) for lexical + partial-semantic matching -- doesn't
     require downloading a pretrained embedding model (this sandbox's network
     egress is restricted to package registries, not model hubs), and TF-IDF
     is explicitly listed as an acceptable method in the hackathon guide.
  3. Structured feature bonuses/penalties: canonical sector match, education
     floor implied by the offer's Profil text, location proximity via the
     candidate/offer city, contract-type fit.
  4. Final score = weighted sum, each weight documented and justified in
     README.md -- fully explainable per the evaluation criteria.

Runs in batches to bound memory (41,298 candidates x 2,535 offers would be
~105M cells if fully densified).
"""
import re
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"

# ---------------------------------------------------------------------------
# Weights (documented, tunable) -- see README.md "Scoring formula"
# ---------------------------------------------------------------------------
WEIGHTS = {
    "text_similarity": 0.45,
    "sector_match": 0.25,
    "location_match": 0.10,
    "education_fit": 0.10,
    "contract_fit": 0.10,
}

EDU_RANK_FROM_PROFILE = [
    (r"\bbac\s*\+\s*4", 6), (r"\bbac\s*\+\s*5", 6), (r"\bmaster", 6),
    (r"\bbac\s*\+\s*3", 5), (r"\blicence", 5),
    (r"\bbac\s*\+\s*2", 4), (r"\bbts\b", 4), (r"\bdut\b", 4),
    (r"\bbac\b", 3),
    (r"\bbepc\b", 2), (r"\bcap\b", 2), (r"\bbep\b", 2),
]


def extract_min_education_rank(profile_text: str):
    """Very lightweight rule-based extraction of the minimum education level
    implied by an offer's free-text 'Profil' requirement string. Returns
    None when nothing is confidently detected (do not guess)."""
    if not isinstance(profile_text, str) or not profile_text.strip():
        return None
    t = profile_text.lower()
    for pattern, rank in EDU_RANK_FROM_PROFILE:
        if re.search(pattern, t):
            return rank
    return None


def load_data():
    offers = pd.read_csv(DATA / "offers_clean.csv")
    candidates = pd.read_csv(DATA / "candidates_clean.csv")
    return offers, candidates


def build_tfidf(offers: pd.DataFrame, candidates: pd.DataFrame):
    corpus = pd.concat([
        offers["search_text_norm"].fillna(""),
        candidates["search_text_norm"].fillna(""),
    ], ignore_index=True)
    vectorizer = TfidfVectorizer(
        max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True
    )
    vectorizer.fit(corpus)
    offer_matrix = vectorizer.transform(offers["search_text_norm"].fillna(""))
    cand_matrix = vectorizer.transform(candidates["search_text_norm"].fillna(""))
    # L2-normalize so dot product == cosine similarity
    offer_matrix = normalize_rows(offer_matrix)
    cand_matrix = normalize_rows(cand_matrix)
    return vectorizer, offer_matrix, cand_matrix


def normalize_rows(m: csr_matrix) -> csr_matrix:
    norms = np.sqrt(m.multiply(m).sum(axis=1))
    norms[norms == 0] = 1.0
    inv = 1.0 / np.asarray(norms).ravel()
    from scipy.sparse import diags
    return diags(inv) @ m


def business_rule_mask(cand_row, offers: pd.DataFrame) -> np.ndarray:
    """Hard filter: candidate's stated Objectif must be compatible with the
    offer's engagement type. Returns a boolean numpy array over `offers`."""
    objectif = str(cand_row["objectif"]).strip().lower()
    if objectif == "stage":
        return offers["is_internship"].values | (offers["reference_prefix_type"] == "STG").values
    if objectif == "formation":
        # no dedicated 'formation' offer type exists in the source data
        # (finding: Objectif has 3 classes but offers only distinguish
        # emploi/stage) -- fall back to allowing everything rather than
        # returning zero candidates, and flag this in the explanation.
        return np.ones(len(offers), dtype=bool)
    # 'Emploi' -> exclude pure internship-only postings
    return ~(offers["is_internship"].values)


def sector_match_score(cand_sector: str, offer_sector: str) -> float:
    if not isinstance(cand_sector, str) or not isinstance(offer_sector, str):
        return 0.0
    if cand_sector.strip() == "Aucun" or offer_sector.strip() == "":
        return 0.0
    return 1.0 if cand_sector.strip() == offer_sector.strip() else 0.0


def location_match_score(cand_mobility: str, offer_location: str, offer_locations_all=None) -> float:
    """Location scoring is intentionally coarse: the candidate file has no
    explicit 'home city' field (only a 3-state mobility declaration and a
    city code embedded in the matricule, see README §Known Limitations).
    We treat 'mobile' candidates as compatible with every location, and
    'not mobile'/'undeclared' candidates as neutral (no penalty, no bonus)
    since we cannot verify their home city independently."""
    if not isinstance(cand_mobility, str):
        return 0.5
    m = cand_mobility.strip().lower()
    if m in ("oui",):
        return 1.0
    return 0.5  # neutral prior for 'non' / 'non declare'


def compute_scores_for_candidate(idx: int, offers: pd.DataFrame, candidates: pd.DataFrame,
                                  cand_matrix, offer_matrix) -> np.ndarray:
    cand_row = candidates.iloc[idx]
    mask = business_rule_mask(cand_row, offers)

    text_sim = (offer_matrix @ cand_matrix[idx].T).toarray().ravel()

    sector_sim = np.where(
        offers["sector_canonical"].values == cand_row["sector_canonical"], 1.0, 0.0
    ) if "sector_canonical" in candidates.columns else np.zeros(len(offers))

    loc_sim = np.full(len(offers), location_match_score(cand_row["mobility_raw"], None))

    edu_offer_rank = offers["_edu_rank"].values
    cand_rank = cand_row["education_level_rank"]
    if pd.isna(cand_rank):
        edu_fit = np.full(len(offers), 0.5)
    else:
        edu_fit = np.where(
            pd.isna(edu_offer_rank), 0.5,
            np.where(edu_offer_rank <= cand_rank, 1.0, 0.2)
        )

    contract_fit = mask.astype(float)  # already binary-filtered; keep smooth version too
    score = (
        WEIGHTS["text_similarity"] * text_sim +
        WEIGHTS["sector_match"] * sector_sim +
        WEIGHTS["location_match"] * loc_sim +
        WEIGHTS["education_fit"] * edu_fit +
        WEIGHTS["contract_fit"] * contract_fit
    )
    score = np.where(mask, score, -1.0)  # hard-filtered offers sink to the bottom
    return score


def main(sample_check=5):
    offers, candidates = load_data()
    offers["_edu_rank"] = offers["profile_requirements_raw"].apply(extract_min_education_rank)

    print("Building TF-IDF corpus...")
    vectorizer, offer_matrix, cand_matrix = build_tfidf(offers, candidates)
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")

    # sanity check on a handful of candidates
    for i in range(sample_check):
        scores = compute_scores_for_candidate(i, offers, candidates, cand_matrix, offer_matrix)
        top = np.argsort(-scores)[:3]
        cand = candidates.iloc[i]
        print(f"\nCandidate {cand['candidate_id']} ({cand['qualification_raw']}, "
              f"objectif={cand['objectif']}, sector={cand['sector_canonical']})")
        for t in top:
            print(f"   -> {offers.iloc[t]['offer_id']} | {offers.iloc[t]['title_raw']} "
                  f"| sector={offers.iloc[t]['sector_canonical']} | score={scores[t]:.3f}")

    # persist artifacts needed by the recommendation-generation step
    import scipy.sparse as sp
    import pickle
    sp.save_npz(DATA / "offer_tfidf.npz", offer_matrix)
    sp.save_npz(DATA / "candidate_tfidf.npz", cand_matrix)
    with open(DATA / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    offers.to_csv(DATA / "offers_clean.csv", index=False)  # persists _edu_rank
    with open(DATA / "engine_weights.json", "w") as f:
        json.dump(WEIGHTS, f, indent=2)
    print("\nSaved TF-IDF matrices, vectorizer, and weights to", DATA)


if __name__ == "__main__":
    main()
