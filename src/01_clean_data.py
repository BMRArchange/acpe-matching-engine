"""
01_clean_data.py
ACPE Hackathon IndabaX Congo 2026 — Employment Matching Engine

Cleans and normalizes the four raw ACPE workbooks and writes tidy,
analysis-ready CSVs to data/processed/.

Findings driving every rule below (verified by direct inspection of the
raw files, see README.md §Data Audit for full detail):
  - Offres_ACPE_Extensions.xlsx is a 1:1 enrichment of the 143 rows in
    Offres_ACPE.xlsx that have a null 'Poste' -> we union them into one
    candidates table `offers_clean.csv`.
  - 'Date de publication ' (note trailing space) mixes datetime objects,
    ISO strings, DD/MM/YYYY strings, and bare month names ('Février').
  - Column headers and many category values carry stray leading/trailing
    whitespace (" NKAYI" vs "NKAYI", "Date de publication ").
  - 'Matricule' has 13 collisions (shared by two different people) -> we
    mint a surrogate candidate_id and keep matricule as an attribute only.
  - 'Référence offre' JOB250002109 is reused across 5 distinct postings ->
    we mint a surrogate offer_id and keep reference_offre as an attribute.
  - 'offre_pertinente' is 100% null -> dropped.
"""
import re
import unicodedata
import pandas as pd
import numpy as np
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT = Path(__file__).resolve().parent.parent / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)


def strip_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from column headers and every string cell."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].apply(lambda x: x.strip() if isinstance(x, str) else x)
    return df


def norm_text(s):
    """Lowercase, accent-strip, single-space a string for fuzzy-safe joins."""
    if not isinstance(s, str) or s == "":
        return s
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


MONTHS_FR = {"janvier", "février", "fevrier", "mars", "avril", "mai", "juin", "juillet",
             "août", "aout", "septembre", "octobre", "novembre", "décembre", "decembre"}


def parse_offer_date(val):
    """Multi-pass date parser. Returns (parsed_date or NaT, raw_str, is_valid)."""
    if pd.isna(val):
        return pd.NaT, None, False
    if isinstance(val, (pd.Timestamp,)) or hasattr(val, "year"):
        return pd.Timestamp(val), str(val), True
    s = str(val).strip()
    if norm_text(s) in MONTHS_FR:
        # bare month name, no day/year -> unparseable, quarantine
        return pd.NaT, s, False
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return pd.to_datetime(s, format=fmt), s, True
        except (ValueError, TypeError):
            continue
    # last resort: pandas' own inference
    dt = pd.to_datetime(s, errors="coerce", dayfirst=True)
    return dt, s, not pd.isna(dt)


# ---------------------------------------------------------------------------
# 1) OFFERS: union Offres_ACPE.xlsx + Offres_ACPE_Extensions.xlsx
# ---------------------------------------------------------------------------
def clean_offers():
    offres = strip_strings(pd.read_excel(RAW / "Offres_ACPE.xlsx"))
    ext = strip_strings(pd.read_excel(RAW / "Offres_ACPE_Extensions.xlsx"))

    offres = offres.rename(columns={
        "Référence offre": "reference_offre",
        "Intitule": "title_raw",
        "Poste": "headcount",
        "Secteur activité": "sector_raw",
        "Entreprise": "company_name",
        "Type d'entreprise": "company_type",
        "Lieu": "location_raw",
        "Groupe de contrat": "contract_group",
        "Type contrat": "contract_type_raw",
        "Date de publication": "date_publication_raw_col",
    })
    ext = ext.rename(columns={
        "Référence": "reference_offre",
        "Intitulé": "title_raw_ext",
        "Type Contrat": "contract_type_raw_ext",
        "Entreprise": "company_name_ext",
        "Description": "description",
        "Profil": "profile_requirements_raw",
        "Compétences": "skills_raw",
    })

    # surrogate key: one row per physical posting, keep reference as attribute
    offres = offres.reset_index(drop=True)
    offres["offer_id"] = ["OFF" + str(i).zfill(6) for i in range(len(offres))]

    # reference prefix -> its own categorical (JOB / NONREF / STG)
    offres["reference_prefix_type"] = offres["reference_offre"].str.extract(r"^([A-Z]+)")

    # location normalization: strip already applied; also collapse case
    offres["location_norm"] = offres["location_raw"].apply(norm_text)
    # fix known misspelling variants discovered in audit
    LOC_FIX = {"lkouala": "likouala"}
    offres["location_norm"] = offres["location_norm"].replace(LOC_FIX)

    # sector normalization (accent/case-fold only here; full alias crosswalk
    # to the 30-sector canonical taxonomy lives in 02_build_taxonomy.py)
    offres["sector_norm"] = offres["sector_raw"].apply(norm_text)

    # contract type normalization
    CONTRACT_FIX = {
        "stage": "stage professionnel",
        "stage professionnel": "stage professionnel",
        "stage en alternance": "stage en alternance",
    }
    offres["contract_type_norm"] = offres["contract_type_raw"].apply(norm_text)
    offres["contract_type_norm"] = offres["contract_type_norm"].replace(CONTRACT_FIX)
    offres["is_internship"] = offres["contract_type_norm"].str.contains("stage", na=False)

    # multi-pass date parsing
    parsed = offres["date_publication_raw_col"].apply(parse_offer_date)
    offres["published_at"] = parsed.apply(lambda t: t[0])
    offres["published_at_raw"] = parsed.apply(lambda t: t[1])
    offres["published_at_valid"] = parsed.apply(lambda t: t[2])

    offres["headcount"] = pd.to_numeric(offres["headcount"], errors="coerce")

    # join extension enrichment (1:1 on reference_offre for the 143 rows)
    ext_slim = ext[["reference_offre", "description", "profile_requirements_raw", "skills_raw"]]
    merged = offres.merge(ext_slim, on="reference_offre", how="left")

    # multi-posting flag (finding: JOB250002109 reused 5x)
    dup_counts = merged["reference_offre"].value_counts()
    merged["is_multi_posting"] = merged["reference_offre"].map(dup_counts) > 1

    keep = [
        "offer_id", "reference_offre", "reference_prefix_type", "is_multi_posting",
        "title_raw", "headcount", "sector_raw", "sector_norm",
        "company_name", "company_type", "location_raw", "location_norm",
        "contract_group", "contract_type_raw", "contract_type_norm", "is_internship",
        "published_at", "published_at_raw", "published_at_valid",
        "description", "profile_requirements_raw", "skills_raw",
    ]
    merged = merged[keep]

    # a text blob used everywhere downstream for TF-IDF / search
    def build_text(r):
        parts = [r["title_raw"], r["sector_raw"], r.get("description") or "",
                 r.get("profile_requirements_raw") or "", r.get("skills_raw") or ""]
        return " ".join(str(p) for p in parts if isinstance(p, str) and p.strip())

    merged["search_text"] = merged.apply(build_text, axis=1)
    merged["search_text_norm"] = merged["search_text"].apply(norm_text)

    merged.to_csv(OUT / "offers_clean.csv", index=False)
    print(f"offers_clean.csv: {merged.shape}")
    return merged


# ---------------------------------------------------------------------------
# 2) CANDIDATES: Demandeurs.xlsx
# ---------------------------------------------------------------------------
def clean_candidates():
    dem = strip_strings(pd.read_excel(RAW / "Demandeurs .xlsx"))
    dem = dem.rename(columns={
        "Matricule": "matricule",
        "Age": "age",
        "Qualification": "qualification_raw",
        "Secteur d'activité": "sector_activity_raw",
        "Objectif": "objectif",
        "Diplome": "diplome_raw",
        "Genre": "genre",
        "niveau_etude": "education_level_raw",
        "qualification_metier": "occupation_norm",
        "secteur_metier": "sector_norm",
        "Filière / Spécialité": "filiere_raw",
        "Secteur demandé": "sector_wanted_raw",
        "Métier visé / Qualification visée": "occupation_wanted_raw",
        "Mobilité géographique": "mobility_raw",
        "offre_pertinente": "_offre_pertinente_empty",
    })

    dem = dem.drop(columns=["_offre_pertinente_empty"])  # 100% null, finding #8

    dem = dem.reset_index(drop=True)
    dem["candidate_id"] = ["CAN" + str(i).zfill(6) for i in range(len(dem))]

    # matricule collision flag (finding #1)
    dup_counts = dem["matricule"].value_counts()
    dem["matricule_collision_flag"] = dem["matricule"].map(dup_counts) > 1

    # education level case fix ('Aucun' vs 'AUCUN')
    dem["education_level_norm"] = dem["education_level_raw"].apply(norm_text)

    EDU_ORDER = {
        "aucun": 0, "primaire": 1, "secondaire 1": 2, "bac": 3,
        "post-secondaire - professionnel": 4, "bac +3": 5,
        "bac +4/+5 et plus": 6, "autre": -1,
    }
    dem["education_level_rank"] = dem["education_level_norm"].map(EDU_ORDER)

    dem["sector_norm_fold"] = dem["sector_norm"].apply(norm_text)
    dem["occupation_norm_fold"] = dem["occupation_norm"].apply(norm_text)
    dem["qualification_norm"] = dem["qualification_raw"].apply(norm_text)

    dem["mobility_raw"] = dem["mobility_raw"].fillna("Non déclaré")
    dem["mobility_norm"] = dem["mobility_raw"].apply(norm_text)

    dem["sector_wanted_norm"] = dem["sector_wanted_raw"].apply(norm_text)
    dem["occupation_wanted_norm"] = dem["occupation_wanted_raw"].apply(norm_text)

    def build_text(r):
        parts = [r["qualification_raw"], r["occupation_norm"], r["sector_norm"],
                 r.get("filiere_raw") or "", r.get("occupation_wanted_raw") or ""]
        return " ".join(str(p) for p in parts if isinstance(p, str) and p.strip())

    dem["search_text"] = dem.apply(build_text, axis=1)
    dem["search_text_norm"] = dem["search_text"].apply(norm_text)

    keep = [
        "candidate_id", "matricule", "matricule_collision_flag", "age", "genre",
        "objectif", "qualification_raw", "qualification_norm",
        "occupation_norm", "occupation_norm_fold", "sector_norm", "sector_norm_fold",
        "sector_activity_raw", "diplome_raw", "education_level_raw",
        "education_level_norm", "education_level_rank", "filiere_raw",
        "sector_wanted_raw", "sector_wanted_norm",
        "occupation_wanted_raw", "occupation_wanted_norm",
        "mobility_raw", "mobility_norm", "search_text", "search_text_norm",
    ]
    dem = dem[keep]
    dem.to_csv(OUT / "candidates_clean.csv", index=False)
    print(f"candidates_clean.csv: {dem.shape}")
    return dem


# ---------------------------------------------------------------------------
# 3) BASELINE MATCHES: Appariement_Demandeurs_Offres.xlsx
#    (organizer-labeled "ground truth" for Precision@K/Recall@K/NDCG@K —
#     see README.md for the caveat about how this file was itself produced)
# ---------------------------------------------------------------------------
def clean_baseline(offers_clean: pd.DataFrame, candidates_clean: pd.DataFrame):
    app = strip_strings(pd.read_excel(RAW / "Appariement_Demandeurs_Offres.xlsx"))
    app = app.rename(columns={"id_demandeur": "matricule", "id_offre1": "offre_1",
                               "id_offre2": "offre_2", "id_offre3": "offre_3"})

    ref_to_id = dict(zip(offers_clean["reference_offre"], offers_clean["offer_id"]))
    mat_to_id = dict(zip(candidates_clean["matricule"], candidates_clean["candidate_id"]))

    # candidates with a colliding matricule map to >1 candidate_id; the
    # baseline file only carries the matricule, so those rows are ambiguous
    # and are dropped from the evaluation set (flagged, not silently merged)
    long_rows = []
    dropped_ambiguous = 0
    for _, row in app.iterrows():
        mat = row["matricule"]
        cids = candidates_clean.loc[candidates_clean["matricule"] == mat, "candidate_id"].tolist()
        if len(cids) != 1:
            dropped_ambiguous += 1
            continue
        cid = cids[0]
        for rank, col in enumerate(["offre_1", "offre_2", "offre_3"], start=1):
            ref = row[col]
            oid = ref_to_id.get(ref)
            if oid is None:
                continue
            long_rows.append({"candidate_id": cid, "offer_id": oid, "reference_offre": ref, "rank": rank})

    ground_truth = pd.DataFrame(long_rows)
    ground_truth.to_csv(OUT / "ground_truth_long.csv", index=False)
    print(f"ground_truth_long.csv: {ground_truth.shape} "
          f"(dropped {dropped_ambiguous} rows with ambiguous/colliding matricule)")
    return ground_truth


if __name__ == "__main__":
    offers = clean_offers()
    candidates = clean_candidates()
    gt = clean_baseline(offers, candidates)
    print("\nDone. Outputs in", OUT)
