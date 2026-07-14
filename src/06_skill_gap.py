"""
06_skill_gap.py  (Bonus 2: Analyse des écarts de compétences)

Identifies, for a given candidate/offer pair, which requirement terms in the
offer's text are NOT present in the candidate's profile text.

Honesty note driven directly by the data audit: a native, structured
'Compétences' field exists for only 45/2,535 offers (1.8% coverage) and does
not exist at all for candidates. A real skill-taxonomy match (candidate_skills
vs job_skills, as designed in the architecture blueprint) is therefore not
buildable from this snapshot alone. This module instead does lightweight,
transparent keyword-gap extraction over free text (offer Profil/Compétences/
Description vs candidate qualification/occupation text), which is a
defensible MVP for the bonus and is clearly labeled as such in every output
so it is never confused with a validated skill ontology.
"""
import re
import unicodedata
import pandas as pd
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"
OUT = Path(__file__).resolve().parent.parent / "outputs"

STOPWORDS_FR = set("""
le la les un une des de du au aux et ou en dans pour par avec sur sous sans
est sont être avoir a ans an age minimum maximum bonne bon ans exigee exigees
requis requise experience profil poste ce cette ces son sa ses leur leurs
niveau capacite capacites aptitude aptitudes maitrise maitriser connaissance
connaissances notion notions
""".split())


def norm(s):
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9\s]", " ", s.lower())


def tokenize(text: str, min_len=3):
    tokens = norm(text).split()
    return {t for t in tokens if len(t) >= min_len and t not in STOPWORDS_FR and not t.isdigit()}


# a short, illustrative technical/tool vocabulary to prioritize in gap output
# (kept intentionally small and reviewable, not an auto-generated list)
PRIORITY_SKILLS = {
    "excel", "word", "powerpoint", "sap", "python", "sql", "power", "bi",
    "docker", "git", "java", "javascript", "react", "comptabilite", "sage",
    "anglais", "permis", "autocad", "photoshop", "wordpress", "erp"
}


def skill_gap(candidate_row: pd.Series, offer_row: pd.Series) -> dict:
    cand_tokens = tokenize(candidate_row.get("search_text", ""))
    offer_req_text = " ".join(str(offer_row.get(c, "")) for c in
                               ["profile_requirements_raw", "skills_raw", "title_raw"]
                               if isinstance(offer_row.get(c, ""), str))
    offer_tokens = tokenize(offer_req_text)

    missing = sorted(offer_tokens - cand_tokens)
    missing_priority = [t for t in missing if t in PRIORITY_SKILLS]
    coverage = 1 - (len(missing) / len(offer_tokens)) if offer_tokens else None

    return {
        "candidate_id": candidate_row["candidate_id"],
        "offer_id": offer_row["offer_id"],
        "offer_title": offer_row["title_raw"],
        "requirement_terms_found_in_offer": len(offer_tokens),
        "coverage_ratio": round(coverage, 3) if coverage is not None else None,
        "missing_terms_sample": missing[:12],
        "missing_priority_skills": missing_priority,
        "data_confidence": ("native_skills_field" if isinstance(offer_row.get("skills_raw"), str)
                             and offer_row.get("skills_raw").strip() else "nlp_inferred_from_text"),
    }


def run_for_top_recommendations(top_n_candidates=25, k=3):
    candidates = pd.read_csv(DATA / "candidates_clean.csv")
    offers = pd.read_csv(DATA / "offers_clean.csv")
    recs = pd.read_csv(OUT / "recommendations_top5.csv")

    rows = []
    sample_cids = candidates["candidate_id"].head(top_n_candidates).tolist()
    for cid in sample_cids:
        cand_row = candidates.loc[candidates["candidate_id"] == cid].iloc[0]
        cand_recs = recs[recs["candidate_id"] == cid].sort_values("rank").head(k)
        for _, r in cand_recs.iterrows():
            offer_row = offers.loc[offers["offer_id"] == r["job_id"]].iloc[0]
            rows.append(skill_gap(cand_row, offer_row))

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "skill_gap_sample.csv", index=False)
    print(f"Saved {len(result)} skill-gap rows -> outputs/skill_gap_sample.csv")
    print(result.head(5).to_string())


if __name__ == "__main__":
    run_for_top_recommendations()
