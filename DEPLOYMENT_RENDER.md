# Render Deployment Guide — Online Shoppers Purchasing Intention Prediction

This guide covers deploying the FastAPI backend and React/Vite static frontend to **Render** using the blueprint in [render.yaml](render.yaml).

> **Status:** Deployment files are prepared locally. Nothing has been pushed to GitHub or deployed yet.

---

## 1. Pre-Deployment Repository & Artifact Checklist

Before connecting Render, ensure the project is pushed to a GitHub repository (currently no `.git` directory exists locally).

### Required Runtime Artifacts (Must Be Present in Repo)
| Path | Size | Role |
| :--- | :---: | :--- |
| `models/best_ml_preprocessor.joblib` | 5.8 KB | Fitted `ColumnTransformer` (17 raw → 74 dense features) |
| `models/best_ml_estimator.joblib` | 45.47 MB | Fitted `RandomForestClassifier` (SHAP-compatible) |
| `models/feature_metadata.json` | 3.7 KB | Raw schema, allowed categories, 74 feature names, threshold (`0.50`) |
| `models/mlp_config.json` | 2.6 KB | Separate MLP configuration metadata (read-only informational) |
| `outputs/metrics.json` | 19.7 KB | Verified Milestone 1 evaluation metrics for `/api/stats` & `/api/metrics` |

### Repo & GitHub File-Size Notes
- Total project size (excluding `.venv`, `node_modules`, `dist`, `__pycache__`): **`95.45 MB`** across `57` files.
- Largest files: `models/best_ml_pipeline.joblib` (`45.50 MB`) and `models/best_ml_estimator.joblib` (`45.47 MB`).
- Both are **below GitHub's 100 MB hard file-size limit** and below the 50 MB warning threshold, so standard Git pushes work.
- **Note:** The FastAPI backend does **not** load `best_ml_pipeline.joblib` at runtime (it loads `best_ml_preprocessor.joblib` + `best_ml_estimator.joblib`), but keep it intact locally to preserve Milestone 1 deliverables. If the repo grows later, consider **Git LFS** for `*.joblib`.
- Ensure `.env` files are **never** committed (already excluded by `.gitignore`).

---

## 2. Backend Service Configuration (FastAPI Web Service)

| Setting | Value |
| :--- | :--- |
| **Service Type** | Web Service |
| **Runtime** | Python (`3.12.8`) |
| **Root Directory** | *(repo root — leave blank)* |
| **Build Command** | `pip install --upgrade pip && pip install -r requirements-api.txt` |
| **Start Command** | `uvicorn api.main:app --host 0.0.0.0 --port $PORT` |
| **Health Check Path** | `/health` |

### Backend Environment Variables
| Key | Value / Notes |
| :--- | :--- |
| `PYTHON_VERSION` | `3.12.8` (matches pinned `scikit-learn==1.10.0` / `numpy==2.3.5` / `shap==0.54.1`) |
| `ALLOWED_ORIGINS` | Your deployed frontend URL with **no trailing slash**, e.g. `https://online-shoppers-dashboard.onrender.com` (comma-separate multiple origins). Do **not** use `*`. |

> **Why `requirements-api.txt`?** The API runtime only needs `fastapi`, `uvicorn`, `pydantic`, `numpy`, `pandas`, `scikit-learn`, `joblib`, and `shap`. Excluding `tensorflow`, `xgboost`, `imbalanced-learn`, `matplotlib`, `seaborn`, and `jupyter` dramatically reduces build time, slug size, and memory usage on Render.

---

## 3. Frontend Configuration (Render Static Site)

| Setting | Value |
| :--- | :--- |
| **Service Type** | Static Site |
| **Root Directory** | `frontend` |
| **Build Command** | `npm ci && npm run build` |
| **Publish Directory** | `dist` |
| **Rewrite Rule (SPA Fallback)** | Source: `/*` → Destination: `/index.html` *(Action: Rewrite)* |

### Frontend Environment Variables (Build-Time)
| Key | Value / Notes |
| :--- | :--- |
| `VITE_API_BASE_URL` | Your deployed FastAPI URL with **no trailing slash**, e.g. `https://online-shoppers-api.onrender.com` |

> **Important:** Vite bakes `VITE_API_BASE_URL` into the static JS bundle at **build time**. If you change the backend URL later, trigger a manual **Clear Build Cache & Deploy** on the frontend static site.
>
> `frontend/public/_redirects` also provides SPA fallback compatibility (`/* /index.html 200`).

---

## 4. Recommended Deployment Order

1. Push the repository to GitHub (verify all 5 required runtime artifacts above are present).
2. Create the **Backend Web Service** (`online-shoppers-api`) first (or deploy via `render.yaml` Blueprint).
3. Copy the backend's live URL (`https://<backend-name>.onrender.com`).
4. Set `VITE_API_BASE_URL` on the **Frontend Static Site** to that backend URL and deploy the frontend.
5. Copy the frontend's live URL (`https://<frontend-name>.onrender.com`).
6. Set `ALLOWED_ORIGINS` on the **Backend Web Service** to that frontend URL (triggers restart).

---

## 5. Post-Deployment Verification Steps

Run these checks against the **live deployed URLs** before announcing success:

1. **Backend Health:** `GET https://<backend-url>/health`
   - Expect HTTP `200`, `"status": "healthy"`, `"artifacts_loaded": true`, `"metrics_loaded": true`, `"transformed_feature_count": 74`.
2. **Backend Stats & Metrics:**
   - `GET https://<backend-url>/api/stats` → verify `raw_rows: 12330`, `rows_after_deduplication: 12205`.
   - `GET https://<backend-url>/api/metrics` → verify all 8 models and `best_traditional_ml_model.name == "Random Forest (SMOTE)"`.
3. **Backend Prediction & SHAP:**
   - `POST https://<backend-url>/api/predict` with a valid 17-feature JSON payload → expect HTTP `200`, `threshold: 0.5`.
   - `POST https://<backend-url>/api/explain` with the same payload → expect HTTP `200`, `positive_class: 1`, `74` entries in `feature_contributions`.
4. **Frontend UI & CORS:**
   - Open `https://<frontend-url>/`, verify Overview loads live stats with no CORS or console errors.
   - Directly refresh `/predict`, `/performance`, and `/features` to confirm SPA rewrite fallback works (no `404`).
   - Run **Load Verified Purchase (Row #5464)** → **Predict Purchase Intention** → **Explain with SHAP** and verify charts render cleanly.

---

## 6. Common Deployment Troubleshooting

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| Backend `/health` returns `503 degraded` | Missing `.joblib` or `outputs/metrics.json` in repo, or `scikit-learn`/`numpy` mismatch | Confirm files are pushed to GitHub and `PYTHON_VERSION=3.12.8` with `requirements-api.txt` versions |
| Frontend shows "Backend Unreachable" or CORS error | Wrong `VITE_API_BASE_URL`, trailing slash, or missing frontend URL in `ALLOWED_ORIGINS` | Remove trailing slashes; set exact origin in `ALLOWED_ORIGINS`; rebuild frontend if `VITE_API_BASE_URL` changed |
| Refreshing `/predict` or `/performance` returns `404` | Missing SPA rewrite rule | Add Render Static Site rewrite rule `/* → /index.html` (also provided via `frontend/public/_redirects`) |
| Backend OOM crash on Free tier | Installing full `requirements.txt` (includes TensorFlow) or running heavy workers | Use `requirements-api.txt` and keep a single Uvicorn worker (`--workers 1`, default) |
| First request is slow after idle time | Render Free tier cold start (spins down after inactivity) | Expected on Free tier; `/health` may take 30–60s to wake up |
| Build fails on `npm ci` | `package-lock.json` missing or out of sync | Commit `frontend/package-lock.json` generated with Node 20/22/24 |
