"""
05_evaluate.py

Evaluates the engine's Top-5 / Top-10 recommendations against the
organizer-provided reference file (Appariement_Demandeurs_Offres.xlsx,
labeled by the hackathon guide as "Ground Truth" — 3 reference offers per
candidate) using Precision@K, Recall@K and NDCG@K, exactly as specified.

IMPORTANT CAVEAT (documented in the audit, kept here for traceability):
the reference file itself was produced by an unknown upstream process, not
by verified employer/candidate outcomes (applications, interviews, hires).
Manual inspection during the initial audit found domain-incoherent
reference picks in a meaningful minority of rows (e.g. a hairdressing
candidate's #1 reference was a legal-internship posting). These metrics
therefore measure *agreement with the organizer's reference labels*, which
is exactly what the hackathon asks for and is a legitimate way to rank
competing solutions in a shared competition -- but it is not a measurement
of real-world placement quality, and should be reported to that effect.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "outputs"
DATA = Path(__file__).resolve().parent.parent / "data" / "processed"


def dcg_at_k(relevances, k):
    relevances = np.asarray(relevances)[:k]
    if relevances.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, relevances.size + 2))
    return float(np.sum(relevances / discounts))


def ndcg_at_k(recommended_ids, relevant_set, k):
    rel = [1.0 if oid in relevant_set else 0.0 for oid in recommended_ids[:k]]
    dcg = dcg_at_k(rel, k)
    ideal_rel = sorted(rel, reverse=True)
    # ideal ranking: min(k, |relevant|) relevant items placed first
    n_relevant_in_topk = min(k, len(relevant_set))
    ideal = [1.0] * n_relevant_in_topk + [0.0] * (k - n_relevant_in_topk)
    idcg = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0
    return dcg / idcg


def evaluate(recs: pd.DataFrame, ground_truth: pd.DataFrame, k: int):
    gt_by_cand = ground_truth.groupby("candidate_id")["offer_id"].apply(set).to_dict()
    recs_k = recs[recs["rank"] <= k].sort_values(["candidate_id", "rank"])

    precisions, recalls, ndcgs = [], [], []
    per_candidate_rows = []

    for cid, group in recs_k.groupby("candidate_id"):
        relevant = gt_by_cand.get(cid)
        if not relevant:
            continue  # candidate has no reference labels (e.g. dropped for matricule collision)
        recommended_ids = group.sort_values("rank")["job_id"].tolist()
        hits = sum(1 for oid in recommended_ids if oid in relevant)
        precision = hits / k
        recall = hits / len(relevant)
        ndcg = ndcg_at_k(recommended_ids, relevant, k)
        precisions.append(precision)
        recalls.append(recall)
        ndcgs.append(ndcg)
        per_candidate_rows.append({"candidate_id": cid, "hits": hits,
                                    f"precision@{k}": precision,
                                    f"recall@{k}": recall, f"ndcg@{k}": ndcg})

    metrics = {
        f"Precision@{k}": float(np.mean(precisions)),
        f"Recall@{k}": float(np.mean(recalls)),
        f"NDCG@{k}": float(np.mean(ndcgs)),
        "n_candidates_evaluated": len(precisions),
    }
    return metrics, pd.DataFrame(per_candidate_rows)


def main():
    ground_truth = pd.read_csv(DATA / "ground_truth_long.csv")
    recs10 = pd.read_csv(OUT / "recommendations_top10.csv")

    all_metrics = {}
    for k in (5, 10):
        metrics, per_cand = evaluate(recs10, ground_truth, k)
        all_metrics.update(metrics)
        per_cand.to_csv(OUT / f"eval_per_candidate_at{k}.csv", index=False)
        print(f"\n--- @{k} ---")
        for key, val in metrics.items():
            print(f"  {key}: {val:.4f}" if isinstance(val, float) else f"  {key}: {val}")

    import json
    with open(OUT / "evaluation_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    print("\nSaved -> outputs/evaluation_metrics.json")


if __name__ == "__main__":
    main()
