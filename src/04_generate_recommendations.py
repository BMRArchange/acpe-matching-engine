"""
04_generate_recommendations.py

Produces, for every candidate, a ranked Top-K list of offers with a
compatibility score, in the exact format requested by the hackathon guide:

    candidate_id, rank, job_id, score

Runs the matching engine in row-batches so we never materialize the full
41,298 x 2,535 similarity matrix in memory at once.
"""
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path
from scipy.sparse import diags

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"
OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 500
TOP_K_MAX = 10


def location_match_vec(mobility_series: pd.Series) -> np.ndarray:
    m = mobility_series.fillna("").str.strip().str.lower()
    return np.where(m == "oui", 1.0, 0.5)


def business_rule_matrix(candidates: pd.DataFrame, offers: pd.DataFrame) -> np.ndarray:
    """Boolean (n_candidates_batch, n_offers) hard-filter matrix."""
    objectif = candidates["objectif"].fillna("").str.strip().str.lower().values
    is_intern_offer = offers["is_internship"].fillna(False).values
    stg_prefix = (offers["reference_prefix_type"] == "STG").values
    intern_ok = is_intern_offer | stg_prefix

    n_c, n_o = len(candidates), len(offers)
    mask = np.zeros((n_c, n_o), dtype=bool)
    for i, obj in enumerate(objectif):
        if obj == "stage":
            mask[i] = intern_ok
        elif obj == "formation":
            mask[i] = True
        else:  # emploi / unspecified
            mask[i] = ~is_intern_offer
    return mask


def main(top_k=10):
    offers = pd.read_csv(DATA / "offers_clean.csv")
    candidates = pd.read_csv(DATA / "candidates_clean.csv")
    offer_matrix = sp.load_npz(DATA / "offer_tfidf.npz")   # (n_offers, V), L2-normalized
    cand_matrix = sp.load_npz(DATA / "candidate_tfidf.npz")  # (n_candidates, V), L2-normalized
    with open(DATA / "engine_weights.json") as f:
        weights = json.load(f)

    n_offers = len(offers)
    offer_sector = np.asarray(offers["sector_canonical"].fillna("").astype(str), dtype=object)
    offer_edu_rank = offers["_edu_rank"].values.astype(float)  # NaN where unknown
    loc_offer_component = np.ones(n_offers)  # symmetric placeholder, real value applied per-candidate below

    all_rows = []
    n = len(candidates)
    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        batch_cand = candidates.iloc[start:end].reset_index(drop=True)
        batch_cand_matrix = cand_matrix[start:end]

        text_sim = (batch_cand_matrix @ offer_matrix.T).toarray()  # (batch, n_offers)

        cand_sector = np.asarray(batch_cand["sector_canonical"].fillna("").astype(str), dtype=object)
        sector_sim = (offer_sector[None, :] == cand_sector[:, None]).astype(float)

        loc_sim = location_match_vec(batch_cand["mobility_raw"])[:, None] * np.ones((1, n_offers))

        cand_edu_rank = batch_cand["education_level_rank"].values.astype(float)
        edu_fit = np.full((len(batch_cand), n_offers), 0.5)
        known_offer_edu = ~np.isnan(offer_edu_rank)
        for i in range(len(batch_cand)):
            if np.isnan(cand_edu_rank[i]):
                continue
            edu_fit[i, known_offer_edu] = np.where(
                offer_edu_rank[known_offer_edu] <= cand_edu_rank[i], 1.0, 0.2
            )

        mask = business_rule_matrix(batch_cand, offers)
        contract_fit = mask.astype(float)

        score = (
            weights["text_similarity"] * text_sim +
            weights["sector_match"] * sector_sim +
            weights["location_match"] * loc_sim +
            weights["education_fit"] * edu_fit +
            weights["contract_fit"] * contract_fit
        )
        score = np.where(mask, score, -1.0)

        top_idx = np.argpartition(-score, kth=min(top_k, n_offers - 1), axis=1)[:, :top_k]
        for i in range(len(batch_cand)):
            row_scores = score[i, top_idx[i]]
            order = np.argsort(-row_scores)
            ranked_idx = top_idx[i][order]
            cid = batch_cand.iloc[i]["candidate_id"]
            for rank, oidx in enumerate(ranked_idx, start=1):
                s = score[i, oidx]
                all_rows.append({
                    "candidate_id": cid,
                    "rank": rank,
                    "job_id": offers.iloc[oidx]["offer_id"],
                    "reference_offre": offers.iloc[oidx]["reference_offre"],
                    "score": round(float(max(s, 0.0)), 4),  # clip the -1 hard-filter sentinel
                })
        if start % 5000 == 0:
            print(f"{end}/{n} candidates scored...")

    result = pd.DataFrame(all_rows)
    result_top10 = result[result["rank"] <= 10]
    result_top5 = result[result["rank"] <= 5]
    result_top10.to_csv(OUT / "recommendations_top10.csv", index=False)
    result_top5.to_csv(OUT / "recommendations_top5.csv", index=False)
    print(f"\nSaved {len(result_top10)} rows -> recommendations_top10.csv "
          f"({result_top10['candidate_id'].nunique()} candidates)")
    print(f"Saved {len(result_top5)} rows -> recommendations_top5.csv")


if __name__ == "__main__":
    main()
