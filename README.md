# ACPE — Système Intelligent d'Appariement Demandeurs/Offres
### IndabaX Congo 2026 — Hackathon Deliverable

## 1. Structure du projet

```
acpe_engine/
├── data/
│   ├── raw/                 # 4 fichiers Excel fournis par l'organisation (non versionnés)
│   └── processed/           # sorties du pipeline de nettoyage (CSV, matrices TF-IDF)
├── src/
│   ├── 01_clean_data.py         # nettoyage + normalisation des 4 fichiers sources
│   ├── 02_build_taxonomy.py     # crosswalk vers une taxonomie sectorielle unique (30 secteurs)
│   ├── 03_matching_engine.py    # moteur hybride : règles métier + TF-IDF + features structurées
│   ├── 04_generate_recommendations.py  # Top-5 / Top-10 pour tous les candidats
│   ├── 05_evaluate.py           # Precision@K, Recall@K, NDCG@K vs référence ACPE
│   ├── 06_skill_gap.py          # Bonus 2 — écarts de compétences
│   └── 07_semantic_search.py    # Bonus 1 — recherche en langage naturel
├── outputs/                 # recommendations_top5.csv, recommendations_top10.csv,
│                             # evaluation_metrics.json, skill_gap_sample.csv
├── dashboard.py              # tableau de bord Streamlit
├── run_pipeline.sh           # exécute les 7 étapes dans l'ordre
└── requirements.txt
```

**Pour tout reproduire :**
```bash
pip install -r requirements.txt
./run_pipeline.sh
streamlit run dashboard.py ou python -m streamlit run dashboard.py --server.headless=true
```
Temps d'exécution mesuré sur cette machine : nettoyage + taxonomie ≈ 5 s, ajustement TF-IDF ≈ 3 s,
génération des recommandations pour les 41 298 candidats ≈ 113 s, évaluation ≈ 4 s.

---

## 2. Audit des données (résumé — détail complet dans les docstrings de `01_clean_data.py`)

| Fichier | Lignes | Constat clé |
|---|---|---|
| `Demandeurs .xlsx` | 41 298 | `Matricule` n'est pas une clé unique fiable : 13 valeurs partagées par deux personnes réellement différentes (âge/genre/qualification distincts) — vérifié ligne par ligne. `qualification_metier`/`secteur_metier` forment déjà une taxonomie contrôlée quasi 1-à-1 (1 011 métiers → 31 secteurs) — réutilisée comme socle de la taxonomie unifiée. `offre_pertinente` est vide à 100 % — supprimée. |
| `Offres_ACPE.xlsx` | 2 535 | `Date de publication` mélange objets datetime, chaînes ISO, chaînes `JJ/MM/AAAA` et noms de mois seuls sans jour/année ("Février") — 144 valeurs sont non interprétables et sont mises en quarantaine plutôt que devinées. `Référence offre` est réutilisée 5 fois pour `JOB250002109` (5 postes distincts, même référence) — une clé de substitution `offer_id` est générée. |
| `Offres_ACPE_Extensions.xlsx` | 143 | Correspond exactement (vérifié dans les deux sens) aux 143 lignes de `Offres_ACPE.xlsx` dont `Poste` est vide — c'est un enrichissement, pas une entité séparée. Fusionnée en une seule table `offers_clean.csv`. |
| `Appariement_Demandeurs_Offres.xlsx` | 41 298 | Qualifié de « Ground Truth » par le guide du hackathon. À noter : ce fichier est lui-même un résultat d'un processus amont non documenté (probablement une correspondance sectorielle par règles) — une vérification manuelle a trouvé des paires incohérentes (ex. candidate "coiffeur" appariée en 1ère position à un stage juridique). Utilisé ici exactement comme demandé — comme référentiel d'évaluation — mais ce n'est pas un historique de placements réels vérifiés (candidatures/entretiens/embauches), ce qui n'existe pas encore dans ces données. |

**Anomalies corrigées :** espaces parasites dans les en-têtes de colonnes et dans les valeurs
catégorielles (`"Divers"` vs `"Divers "`, `" NKAYI"` vs `"NKAYI"`), incohérences de casse
(`"Aucun"` vs `"AUCUN"`), doublon interne dans la taxonomie sectorielle (deux libellés distincts
pour le secteur Informatique — fusionnés).

**Non corrigé, documenté comme limite :** `Mobilité géographique` et `Secteur demandé` sont
« Non déclaré » dans 90,6 % des cas — signal quasiment inexploitable en l'état. Le champ
`Compétences` structuré n'existe que pour 45 des 2 535 offres (1,8 %) — l'extraction de compétences
repose donc sur du texte libre (`Profil`, `Description`, `Intitulé`), pas sur un champ dédié.

---

## 3. Moteur d'appariement — méthode retenue et justification

**Approche : hybride règles métier + TF-IDF + features structurées**, plutôt que des embeddings
sémantiques pré-entraînés. Justification pragmatique : l'environnement d'exécution utilisé pour ce
livrable a un accès réseau restreint aux registres de paquets (PyPI/npm) et ne peut pas télécharger
des poids de modèles pré-entraînés (Hugging Face Hub n'est pas accessible) — un vrai remplacement
par Sentence-Transformers est documenté comme piste d'amélioration ci-dessous et fonctionnera sans
changement d'architecture (le TF-IDF est isolé dans `03_matching_engine.py`/`build_tfidf()`).

**Étape 1 — Filtre métier strict (règles) :** élimine les paires incompatibles avant tout calcul de
score (ex. un candidat visant un `Stage` n'est jamais classé contre une offre `JOB` à temps plein).
Ce filtre corrige directement la classe d'erreurs observée dans le fichier de référence ACPE.

**Étape 2 — Similarité textuelle :** `TfidfVectorizer` (unigrammes + bigrammes, 20 000 features max)
ajusté sur le corpus combiné candidats+offres, puis similarité cosinus entre le profil candidat
(qualification + secteur + filière) et le texte de l'offre (intitulé + secteur + description/profil/
compétences quand disponibles).

**Étape 3 — Score de compatibilité (formule) :**

```
score = 0.45 × similarité_textuelle
      + 0.25 × correspondance_secteur   (1.0 si secteur canonique identique, sinon 0.0)
      + 0.10 × correspondance_localisation (1.0 si mobile "Oui", 0.5 sinon — signal neutre)
      + 0.10 × adéquation_niveau_étude   (1.0 si le niveau candidat ≥ minimum extrait de l'offre)
      + 0.10 × adéquation_type_contrat   (1.0 si compatible avec le filtre métier)
```

Les poids sont volontairement explicites et modifiables dans `WEIGHTS` (`03_matching_engine.py`) —
pas appris par un modèle boîte noire, ce qui satisfait l'exigence d'explicabilité du jury. Chaque
recommandation peut être décomposée composant par composant (voir `dashboard.py` et
`06_skill_gap.py` pour l'affichage candidat/offre détaillé).

**Pourquoi pas un modèle supervisé entraîné sur le fichier de référence :** un tel modèle
apprendrait, en partie, à reproduire le biais du processus amont ayant généré ce fichier (voir §2).
Il est utilisé ici uniquement comme jeu d'évaluation (Precision/Recall/NDCG), pas comme signal
d'entraînement — ce qui est cohérent avec l'énoncé ("entraîner/valider... selon l'approche choisie").

---

## 4. Résultats d'évaluation

Mesurés sur les 41 272 candidats pour lesquels le fichier de référence ACPE est exploitable sans
ambiguïté (26 lignes exclues car rattachées à un `Matricule` en collision, voir §2) :

| Métrique | @5 | @10 |
|---|---|---|
| Precision@K | 0.283 | 0.174 |
| Recall@K | 0.471 | 0.581 |
| NDCG@K | 0.470 | 0.520 |

**Repère de lecture :** chaque candidat n'a que 3 offres de référence au maximum, donc la Precision@5
maximale atteignable est 0.60 (3/5) et la Precision@10 maximale est 0.30 (3/10) — le moteur récupère
donc une fraction substantielle du signal disponible dans le référentiel, dans les limites de bruit
de ce référentiel décrites au §2.

---

## 5. Fonctionnalités bonus

**Bonus 1 — Recherche en langage naturel** (`src/07_semantic_search.py`) : requêtes libres du type
« Je recherche un développeur Python à Brazzaville » via similarité cosinus TF-IDF, avec un boost de
règle simple sur les indices de ville/mobilité détectés dans la requête. Limite assumée : c'est une
recherche lexicale, pas une recherche par embeddings denses (cf. §3) — deux offres "Développeur"
pertinentes apparaissent bien dans le top-5 mais pas toujours en 1ère position, contrairement à ce
qu'un modèle sémantique dense ferait.

**Bonus 2 — Analyse des écarts de compétences** (`src/06_skill_gap.py`) : extraction de termes par
tokenisation simple + liste de vocabulaire technique prioritaire (Excel, SAP, Python, permis, etc.),
comparant le texte de l'offre au texte du profil candidat. Chaque ligne de sortie porte un indicateur
`data_confidence` (`native_skills_field` vs `nlp_inferred_from_text`) pour ne jamais présenter une
compétence inférée avec la même confiance qu'une compétence déclarée nativement — seulement 1,8 % des
offres ont un champ `Compétences` structuré.

---

## 6. Limites connues et pistes d'amélioration

1. **Référentiel d'évaluation bruité** (§2, §3) — à remplacer, une fois la plateforme en production,
   par de vraies données de résultats (candidature → entretien → embauche).
2. **Signal de mobilité/localisation très pauvre** — 90,6 % de `Mobilité géographique` non déclarée ;
   aucune ville de résidence explicite pour les candidats (seul le code ville dans `Matricule` en
   donne un indice indirect, non exploité ici par prudence méthodologique).
3. **Compétences structurées quasi absentes** — 1,8 % des offres seulement ; à corriger en amont par
   un formulaire de saisie à choix (tags) plutôt que du texte libre.
4. **TF-IDF plutôt qu'embeddings denses** — uniquement pour une contrainte d'accès réseau de cet
   environnement de développement ; l'architecture (`build_tfidf()` isolé) permet un remplacement par
   Sentence-Transformers + ChromaDB/pgvector sans changer le reste du pipeline.
5. **Pas de Learning-to-Rank supervisé** — volontairement écarté pour ne pas apprendre le bruit du
   référentiel amont ; redevient pertinent dès que de vraies données de résultats existent.
