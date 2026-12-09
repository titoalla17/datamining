# Deployment dan QA Kelompok 3

## Scope
- IntentIQ uses the existing Random Forest (700 trees, threshold 0.354), five-cluster K-Means and eight Streamlit pages. See the [redesign report](REDESIGN.md) for the current workflow and local checks.
- Deploy Streamlit, not the experimental browser extension or the Flask development server. Flask is a local API demonstration using the same Engine.
- Validate the same 17 features in all inference interfaces. Use all features in real requests; example defaults are opt-in only. Numeric values must be finite, nonnegative, rates/SpecialDay in [0,1], counts whole, categories known by model metadata. Numeric input has a defensive maximum of 1 billion, not a learned range. Valid domain input can still be outside the training distribution. No silent clipping, training, or fabricated live tracking.
- CSV supports UTF-8, unique headers, at most 10 MB and 20,000 rows, and no columns reserved for output. Row errors use one-based data-row positions. Do not upload personal data or untrusted spreadsheets. Do not open untrusted extra CSV fields in a spreadsheet application without reviewing them.
- Scores are Random Forest outputs, not calibrated guarantees. The 0.354 threshold comes from the existing UTS model; K-Means produces personas, not purchase probabilities. Marketing actions are hand-written rules, not model-learned prescriptions. What-if and comparison are descriptive, not causal. Analytics such as PageValues must be available at inference time; the model is not validated for real-time Shopee/Tokopedia or another store.

## Architecture

```text
UCI dataset -> training (existing, offline) -> serialized RF pipeline + K-Means/scaler + model_info
                                                     |
Streamlit single / comparison / CSV -----> Engine.frame() [validation]
Flask form / REST API -------------------> Engine.frame() [validation]
                                                     |
                                  Random Forest score + threshold
                                  K-Means persona + rule-based action
                                  Saabas feature contributions
                                                     |
                                              UI / JSON / CSV
```

## Local gate (run from repository root)

Use Python 3.12 and the exact existing scikit-learn version. The other direct dependencies have bounds or pins; transitive dependencies are not fully locked. Do not retrain merely to silence version warnings: investigate the serialized model's provenance first. Only deserialize joblib artifacts trusted by the team.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r purchase-intention-app/requirements-dev.txt
python -m pip check
python purchase-intention-app/scripts/preflight.py
python -m pytest purchase-intention-app/tests -v --junitxml=qa-results.xml
python -m streamlit run purchase-intention-app/streamlit_app.py --server.address 127.0.0.1
```

Use a separate terminal to start the local-only API:

```bash
source .venv/bin/activate
python purchase-intention-app/flask_app/app.py
```

Example full request (in a third terminal):

```bash
curl -fsS http://127.0.0.1:5000/api/health
curl -fsS http://127.0.0.1:5000/api/predict -H 'Content-Type: application/json' -d '{"Administrative":0,"Administrative_Duration":0,"Informational":0,"Informational_Duration":0,"ProductRelated":17,"ProductRelated_Duration":840.233333,"BounceRates":0,"ExitRates":0.001667,"PageValues":109.176,"SpecialDay":0,"Month":"Mar","VisitorType":"New_Visitor","Weekend":false,"OperatingSystems":2,"Browser":2,"Region":9,"TrafficType":2}'
curl -i http://127.0.0.1:5000/api/predict -H 'Content-Type: application/json' -d '{"PageValues":12.5}'
curl -fsS 'http://127.0.0.1:5000/api/predict?example_defaults=1' -H 'Content-Type: application/json' -d '{"PageValues":12.5}'
```

Expect HTTP 200 for the full valid request, 400 for the incomplete strict request, 200 plus `demo_mode` and `defaulted_fields` for the explicitly opted-in example. Use actual scores returned by your model; do not claim illustrative scores.

## CI and release
GitHub Actions workflow `Deployment QA` installs dependencies on Linux/Python 3.12, checks dependency consistency, loads both existing models and checksums, and runs tests for validation, inference, saved test reference scores, API, and Streamlit rendering. A green check is necessary; it does not replace browser and device acceptance tests.

Privacy gate: the old experiment previously committed a captured browsing-session JSON containing full URLs and browser metadata. This patch removes it from the new tree and ignores future generated session data, but **does not erase Git history or revoke any exposed tokens**. Coordinate with the owner before public publishing; review the archived files and any sensitive historical data, revoke exposed credentials if relevant, and follow GitHub's sensitive-data removal guidance if needed. Do not fork or make a private repo public solely for deployment without owner approval. Do not include the old JSON contents in PR screenshots or logs.

Before merging: review the diff, confirm artifact changes are absent (`git diff --name-only <base> -- purchase-intention-app/model purchase-intention-app/online_shoppers_intention.csv` should be empty), get teammate review, and require passing CI. Do not force push master. Record the actual git commit and test output.

## Community Cloud
1. Owner or repo admin signs in at https://share.streamlit.io with GitHub; deploy reviewed branch `master` after merge (or approved feature branch for temporary preview).
2. Repository `titoalla17/datamining`; entrypoint `purchase-intention-app/streamlit_app.py`; Advanced settings Python 3.12. Confirm requirements come from the app subfolder and root config is present.
3. Deploy and read logs. Configure visibility according to repository/data permissions; share only an approved accessible URL. No need to expose Flask.
4. Browser smoke test below on desktop/mobile, ideally incognito when intended audience is public. Record URL and actual result in PR/release notes; do not claim it was deployed without checking.
5. Keep a working local fallback with the same commit and dependency environment.

Official instructions: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy ; https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization ; https://docs.streamlit.io/deploy/streamlit-community-cloud/status

## Acceptance test / demo plan
| Step | Expected | Evidence to record |
|---|---|---|
| Open Ringkasan from root | Historical data renders and both task links open the correct page | screenshot / log |
| Analisis Pengunjung, submit each existing example | Score, classification, segment and contributions. A new selection clears the previous result. | actual scores |
| Bandingkan Sesi, submit two profiles | Real model scores, delta, segment/action summaries, contribution chart and CSV | screenshot / file |
| Edit one comparison numeric input to -1 | validation message, no fabricated prediction | screenshot |
| Analisis Audiens, download template, upload it and click Analisis CSV | Three rows, score filtering and usable output CSV | file / row count |
| Invalid CSV with missing/duplicate column or bad value | clear validation error, no crash | screenshot |
| Segmen Pengunjung, Simulasi Kampanye, Data Uji, Performa Model | Pages render and explain limitations | screenshot |
| Flask local API | full valid payload 200, incomplete strict payload 400 | curl / pytest |
| Cloud desktop and mobile | pages load, actions usable | URL, devices |

Use only completed checks as evidence. If a gate fails, fix/review the specific failure before merging/deploying.

## Presentation (deployment focus)
Explain serialized model artifacts and shared inference layer, then show end-to-end Streamlit usage: example -> score + persona -> compare -> batch -> controlled invalid input. Show test/CI evidence and accessible URL. Explain why the old browser extension is archived; note the limits of using UCI session analytics for live prediction and the rule-based marketing recommendations. Keep prior UTS modelling/evaluation to a brief reminder.
