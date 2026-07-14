"""
02_build_taxonomy.py

Builds a single canonical sector taxonomy (30 sectors, anchored on the
already-clean `secteur_metier` field found in Demandeurs.xlsx, with the two
near-duplicate Informatique entries merged) and a keyword-rule crosswalk
that maps every raw sector string in BOTH offers_clean.csv and
candidates_clean.csv onto it.

Why keyword rules and not fuzzy string matching: sector labels are short,
compound, multi-domain strings ("Transport terrestre - Transport - Transport
Maritime...") where edit-distance similarity is unreliable and a wrong merge
is costly (breaks sector_similarity for every downstream match). A reviewed,
explicit keyword table is slower to build once but is auditable and stable.
"""
import unicodedata
import re
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "processed"

CANONICAL_SECTORS = [
    "Agriculture & Industrie Agroalimentaire",
    "Artisanat et Métiers d'Art",
    "Assurance Qualité, Contrôle, Testing (QHSE)",
    "Aucun",
    "Aéronautique et Spatial",
    "Bâtiment, Travaux Publics & Aménagement du Territoire",
    "Commerce, Vente, Marketing & Distribution",
    "Communication, Médias & Événementiel",
    "Conseil, Stratégie & Gestion des Ressources Humaines",
    "Divers",
    "Droit et Justice",
    "Exploitation forestière & Bois",
    "Finance, Banque, Assurance, Comptabilité & Fiscalité",
    "Fonction Publique & Administration",
    "Gestion Administrative",
    "Hôtellerie-Restauration",
    "Immobilier",
    "Industrie pétrolière et gazière",
    "Industrie, Production & Maintenance",
    "Informatique, Data, Télécommunications & Digital",
    "Parcours Étudiant et Formation",
    "Santé, Pharmacie & Recherche Scientifique",
    "Services à la Personne & Social",
    "Sports, Coaching & Gestion d'Activités Sportives",
    "Sécurité, Sûreté & Défense",
    "Tourisme, Loisirs & Voyages",
    "Traduction",
    "Transport, Logistique & Supply Chain",
    "Éducation, Formation & Enseignement",
    "Énergie, Environnement & Eau",
]


def norm(s):
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", s).strip().lower()


# ordered: first matching rule wins. Keywords are checked with `in`.
RULES = [
    ("Informatique, Data, Télécommunications & Digital",
     ["informatique", "reseaux et telecom", "digital", "cybersecurit", "data",
      "developpement - systeme", "intelligence artificielle", "infographie"]),
    ("Industrie pétrolière et gazière",
     ["petrolier", "hydrocarbure", "forage", "petrole, gaz"]),
    ("Assurance Qualité, Contrôle, Testing (QHSE)",
     ["qhse", "hsse", "hygiene, sante, securite"]),
    ("Énergie, Environnement & Eau",
     ["energie", "environnement/hse", "assainissement", "gestion des dechets", "eau"]),
    ("Transport, Logistique & Supply Chain",
     ["transport", "logistique", "transit", "supply chain"]),
    ("Bâtiment, Travaux Publics & Aménagement du Territoire",
     ["btp", "batiment", "travaux publics", "construction", "architecture", "amenagement"]),
    ("Industrie, Production & Maintenance",
     ["industrie lourde", "mines", "metallurgie", "industrie/mines", "production & maintenance",
      "chimie", "parachimie", "mecanicien", "electricite", "electromecanique",
      "electrotechnique", "automobile", "machines et equipements", "industrie"]),
    ("Services à la Personne & Social", ["ong & social", "ong et social"]),
    ("Finance, Banque, Assurance, Comptabilité & Fiscalité",
     ["finance", "banque", "audit", "comptab", "fiscal", "assurance"]),
    ("Conseil, Stratégie & Gestion des Ressources Humaines",
     ["ressources humaines", "recrutement", "societe d'interim", "conseil, strategie"]),
    ("Fonction Publique & Administration",
     ["fonction publique", "autorite de regulation"]),
    ("Gestion Administrative", ["gestion administrative"]),
    ("Commerce, Vente, Marketing & Distribution",
     ["commerce", "vente", "marketing", "distribution", "negoce", "relation client"]),
    ("Communication, Médias & Événementiel",
     ["communication", "medias", "audiovisuel", "journalisme", "community manager"]),
    ("Droit et Justice", ["droit", "justice"]),
    ("Exploitation forestière & Bois", ["forestiere", "bois"]),
    ("Hôtellerie-Restauration", ["hotellerie", "restauration"]),
    ("Immobilier", ["immobilier"]),
    ("Santé, Pharmacie & Recherche Scientifique",
     ["sante", "pharmacie", "medecine", "recherche et developpement"]),
    ("Sports, Coaching & Gestion d'Activités Sportives", ["sport"]),
    ("Sécurité, Sûreté & Défense",
     ["securite", "surete", "defense", "gardiennage"]),
    ("Tourisme, Loisirs & Voyages", ["tourisme", "loisirs", "voyages"]),
    ("Éducation, Formation & Enseignement", ["education", "formation", "enseignement"]),
    ("Agriculture & Industrie Agroalimentaire",
     ["agriculture", "agroalimentaire", "brasserie", "boulangerie"]),
    ("Nettoyage & Blanchisserie".upper(), ["nettoyage", "blanchisserie"]),  # placeholder, remapped below
    ("Divers", ["divers", "autres"]),
]

# 'Nettoyage & Blanchisserie' has no direct canonical peer in the 30-sector
# list derived from candidates -> map to the closest functional bucket.
NETTOYAGE_TARGET = "Services à la Personne & Social"


def map_sector(raw_sector: str) -> str:
    n = norm(raw_sector)
    if not n:
        return "Divers"
    for canonical, keywords in RULES:
        if canonical == "NETTOYAGE & BLANCHISSERIE":
            if any(k in n for k in keywords):
                return NETTOYAGE_TARGET
            continue
        if any(k in n for k in keywords):
            return canonical
    return "Divers"  # unmapped fallback, logged below


def main():
    offers = pd.read_csv(OUT / "offers_clean.csv")
    candidates = pd.read_csv(OUT / "candidates_clean.csv")

    offer_sectors = sorted(offers["sector_raw"].dropna().unique())
    crosswalk = {s: map_sector(s) for s in offer_sectors}

    unmapped = [s for s, c in crosswalk.items() if c == "Divers" and "divers" not in norm(s) and "autre" not in norm(s)]
    if unmapped:
        print("WARNING - fell back to 'Divers' for:", unmapped)

    offers["sector_canonical"] = offers["sector_raw"].map(crosswalk).fillna("Divers")

    # candidates already carry the canonical-ish secteur_metier; just fix the
    # one internal near-duplicate found in the audit (merge the two
    # Informatique variants) and title-case 'Aucun'/'AUCUN'.
    cand_sector_col = "sector_norm"  # this is candidates_clean's *raw* secteur_metier value pre-fold
    candidates_raw = pd.read_excel(Path(__file__).resolve().parent.parent / "data/raw/Demandeurs .xlsx")
    raw_secteur_metier = candidates_raw["secteur_metier"].str.strip()
    IT_MERGE = {
        "Informatique - Cybersécurité - Infographie - Data - Intelligence Artificielle - Digitalisation":
            "Informatique, Data, Télécommunications & Digital",
    }
    candidates["sector_canonical"] = raw_secteur_metier.replace(IT_MERGE).str.strip().str.replace(
        r"^AUCUN$", "Aucun", regex=True
    )

    pd.DataFrame([{"raw_sector": k, "canonical_sector": v} for k, v in crosswalk.items()]) \
        .to_csv(OUT / "sector_crosswalk.csv", index=False)
    offers.to_csv(OUT / "offers_clean.csv", index=False)
    candidates.to_csv(OUT / "candidates_clean.csv", index=False)

    print("Canonical sectors:", len(CANONICAL_SECTORS))
    print("Offer sector_canonical distribution:\n", offers["sector_canonical"].value_counts().head(10))
    print("\nCandidate sector_canonical distribution:\n", candidates["sector_canonical"].value_counts().head(10))


if __name__ == "__main__":
    main()
