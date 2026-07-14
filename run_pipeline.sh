#!/usr/bin/env bash
# Runs the full ACPE matching pipeline end to end.
set -e
cd "$(dirname "$0")"
echo "== 1/6 Cleaning raw data =="
python3 src/01_clean_data.py
echo "== 2/6 Building sector taxonomy =="
python3 src/02_build_taxonomy.py
echo "== 3/6 Fitting matching engine (TF-IDF) =="
python3 src/03_matching_engine.py
echo "== 4/6 Generating Top-10 recommendations for all candidates =="
python3 src/04_generate_recommendations.py
echo "== 5/6 Evaluating vs ACPE reference file =="
python3 src/05_evaluate.py
echo "== 6/6 Bonus modules (skill gap sample + search demo) =="
python3 src/06_skill_gap.py
python3 src/07_semantic_search.py
echo ""
echo "Pipeline complete. Launch the dashboard with: streamlit run dashboard.py"
