# Sentimo: Product Sentiment Classification

Classifies product reviews and social posts as **Positive**, **Negative**, **Neutral** or **Cannot Say**.

- **Frontend:** React + Vite (`frontend/`)
- **Backend:** FastAPI (`backend/`)
- **Model:** the research paper's **SBERT-WE DNN Boosted Rules** framework, retrained with the training bugs fixed (`backend/train.py`, outputs in `backend/models/`):
  NLTK preprocessing (lowercase, spelling normalisation, tokenise, stop-word removal, lemmatisation) → SBERT embeddings (`all-mpnet-base-v2`, mean pooling, 768-d) → SMOTE → DNN feature layer (Dense 512 → 256 → 128) → Boosted Rules Classifier.
- **Hosting:** free, with no card, on Render (app) and Neon (database). The server needs under 400 MB of RAM.

## Project layout

```
backend/
  app/main.py            API routes (auth, admin approval, prediction, security checks)
  app/ml.py              inference pipeline (same steps as Main_Jupyter.ipynb)
  app/db.py              users table (SQLite locally, Postgres via DATABASE_URL)
  app/security.py        password hashing + JWT
  export_onnx.py         makes the int8 SBERT model in models/sbert/
  train.py               retrains the DNN and Boosted Rules into models/
  models/                trained DNN (.h5), Boosted Rules (.pkl + .json + rules.txt), SBERT (sbert/), metrics.json
  requirements.txt       server packages (light)
  requirements-train.txt extra packages for export_onnx.py and train.py (PyTorch etc.)
frontend/
  src/pages/             Landing, Login, Register, Dashboard, Admin
  src/styles.css         the whole design system
docs/PROJECT_GUIDE.md    the whole project explained A to Z, in simple terms
Dockerfile               one image: builds the frontend, serves it from FastAPI
render.yaml              Render settings (free web service)
```

These stay on your computer and are not pushed (see `.gitignore`):
- the old Django app (`ProductSentiment/`, `Sentiment/`, `manage.py`);
- the paper's original models (`model/`), notebook (`Main_Jupyter.ipynb`) and charts (`results/`);
- the datasets (`Dataset/`).

## Run locally

Prerequisites: Python 3.12 or 3.13 and Node.js 20+.

```bash
cd frontend
npm install
npm run build            # FastAPI serves the built site
cd ../backend
python -m venv .venv
.venv\Scripts\activate   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Open http://localhost:8000. API docs: http://localhost:8000/docs.

For frontend development with live reload, keep the backend running and run `npm run dev` in `frontend/`, then open http://localhost:5173.

**Admin account:** created on the first start from `ADMIN_USERNAME` (default `admin`) and `ADMIN_PASSWORD`. If `ADMIN_PASSWORD` is not set, a random password is printed once in the server log. New users register, and the admin approves them on the **Approvals** page.

## Environment variables (backend)

| Variable | Default | Purpose |
|---|---|---|
| `SECRET_KEY` | random at each start | Signs login tokens. **Set a long random value (32+ characters) in production**, or everyone is signed out on every restart |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` / `ADMIN_EMAIL` | `admin` / random (see log) | First admin account (created only if no admin exists) |
| `DATABASE_URL` | `sqlite:///./sentiment.db` | Use a Postgres URL (e.g. Neon) for permanent storage |
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated frontend origins (only when hosted separately) |
| `MAX_ROWS` | `1000` | Maximum rows per CSV upload (`render.yaml` sets 300) |
| `MAX_UPLOAD_MB` | `2` | Maximum CSV file size |
| `ORT_THREADS` | `0` (all cores) | CPU threads for SBERT |
| `MODEL_DIR` | `backend/models` | Folder with the trained model files |

## Security

Checked before deployment:

- Passwords are hashed with PBKDF2-SHA256 (200,000 rounds, random salt). They are never stored in plain text.
- Sign-in uses signed JWT tokens (HS256) that expire after 12 hours. Tokens signed with another key or with `alg=none` are rejected.
- There is no fixed secret key or admin password in the code; both come from environment variables.
- After 10 failed sign-ins for one username in 15 minutes, further attempts get HTTP 429.
- Every page and API call re-checks the user in the database, so removed or unapproved users lose access at once.
- Database access goes through SQLAlchemy, which uses parameterised queries (SQL injection tested).
- Uploads are limited to 2 MB and 1,000 rows, and each text cell is cut at 2,000 characters.
- Responses carry security headers (`Content-Security-Policy`, `X-Content-Type-Options`, `Referrer-Policy`). Requests from other websites are blocked by CORS.
- Exported CSV cells that start with `=`, `+`, `-` or `@` get a `'` prefix, so Excel won't run them as formulas.
- On 29-12-2026, `npm audit` and `pip-audit` (server packages) reported no known vulnerabilities.

Before official use, get a security review from the appropriate team. Registration stores email, mobile and address, which is personal data under the DPDP Act 2023: add a privacy notice and collect only what you need.

## Deploy for free (no card): Render + Neon

| Service | What it does | Free plan (checked 29-12-2026) |
|---|---|---|
| **GitHub** | Holds the code | Free |
| **Render** | Runs the app (website + API + model) | 512 MB RAM, 0.1 CPU, 750 hours a month. Sleeps after 15 minutes without visits and wakes in about a minute |
| **Neon** | Stores user accounts permanently | 1 GB Postgres. "No credit card required" |

Render's disk is wiped on every restart, so user accounts must live in Neon. Free plans can change, so check them when you sign up.

### Step 1. Put the code on GitHub

1. Sign up at https://github.com, then create a new **private** repository called `sentimo`. Leave "Add a README" unticked.
2. In the project folder:
   ```bash
   git init -b main
   git add .
   git status            # check: no .db files, no ProductSentiment/, no Dataset/
   git commit -m "Sentimo: product sentiment classification"
   git remote add origin https://github.com/<your-username>/sentimo.git
   git push -u origin main
   ```
   The SBERT model is stored as two parts (94 MB and 58 MB) because GitHub refuses single files over 100 MB. The Dockerfile joins them.

### Step 2. Create the database on Neon

1. Sign up at https://neon.tech (you can use **Continue with GitHub**) and create a project, e.g. `sentimo`, in the region closest to India (Singapore).
2. On the project dashboard, click **Connect** and copy the connection string. It looks like `postgresql://user:password@ep-xxx.aws.neon.tech/neondb?sslmode=require`. Keep it secret.

### Step 3. Deploy on Render

1. Sign up at https://render.com with **GitHub**.
2. Click **New → Blueprint**, pick the `sentimo` repository and click **Apply**. Render reads `render.yaml`: a free Docker web service, with a random `SECRET_KEY` generated for you.
3. When asked, fill in:
   - `ADMIN_PASSWORD`: a strong password for the admin account.
   - `DATABASE_URL`: the Neon connection string from step 2.
4. Wait for the first build (about 10–15 minutes). The app is then live at `https://sentimo-xxxx.onrender.com`.
5. Open `https://sentimo-xxxx.onrender.com/api/health`. It should show `"model_ready": true` and `"self_check": 1.0`. A value below 0.99 would mean the server's CPU computes different numbers.

**Updating later:** `git add . && git commit -m "..." && git push`. Render rebuilds automatically.

**Optional, to avoid the one-minute wake-up:** a free monitor at https://uptimerobot.com can open `/api/health` every 5 minutes so the app never sleeps. One service running all month uses about 744 of a workspace's 750 free hours. So deploy Sentimo in **its own Render workspace** (you can have up to five free ones) if another always-on app already uses your first workspace. When the hours run out, Render pauses every free service in that workspace.

## Notes on the model

The app uses the same techniques as the research paper and `Main_Jupyter.ipynb`:

| Step | Technique |
|---|---|
| 1 | Lowercase, spelling normalisation, NLTK `word_tokenize`, keep alphanumeric tokens, stop-word removal, WordNet lemmatisation |
| 2 | SBERT feature extraction: Sentence-BERT `sentence-transformers/all-mpnet-base-v2`, mean pooling + L2 normalisation → 768-d (standardised) |
| 3 | SMOTE class balancing (training data only) |
| 4 | DNN feature extraction: `feature_layer` of Dense 512 → 256 → 128 → 64 → 4 (ReLU, softmax) |
| 5 | Boosted Rules Classifier → Cannot Say / Negative / Positive / Neutral |

### Why the original trained model (`model/`) was retrained

It gave near-random answers (every class scored about 25%), because of these bugs in the training notebook:

1. **Swapped labels.** In `Train.csv`, label 2 is factual text (Neutral) and label 3 is Positive. The notebook named them the other way round.
2. **IDs in the text.** `Text_ID` and `Product_Type` numbers were appended to every review before embedding, so the model partly learnt the numbers.
3. **Data leakage.** SMOTE ran before the train/test split, and the DNN was trained on all rows, so test rows (and synthetic copies of them) were seen during training. That is why the notebook reported ~99%.
4. **Too narrow data.** 6,364 SXSW tweets, with only 399 negative examples, can't teach everyday product-review language.

### What `train.py` does differently

- Uses the correct label names, and embeds only the review text.
- Splits off a 20% test set **first**. SMOTE, the DNN and the classifier only see training data.
- Adds public, anonymised data: 4,000 Amazon product reviews (SetFit/amazon_reviews_multi_en; 1–2 stars → Negative, 4–5 stars → Positive) and 4,500 tweets (mteb/tweet_sentiment_extraction).
- Keeps negation words (`not`, `no`, `never`) during stop-word removal and fixes simple typos (uselss → useless).
- Uses a real Sentence-BERT model (`all-mpnet-base-v2`) instead of plain `bert-base-uncased`, which the notebook used.
- Standardises the SBERT features, adds dropout 0.5 to the DNN (no extra weights), uses learning rate 0.0001 and early stopping. It's trained with PyTorch and saved in the Keras `.h5` layout.
- Tunes the Boosted Rules Classifier (number of rules 15–100, rule depth 1–2) on validation accuracy. The DNN settings were picked the same way, from a sweep over learning rate, weight decay and dropout.

### Making it fit free hosting (deployment optimisations; the techniques are unchanged)

- **SBERT runs with ONNX Runtime as an int8 model** instead of PyTorch (`export_onnx.py`). The feed-forward output layers of blocks 6–11 stay float32, which keeps the embeddings at 0.98 similarity to the original. Training uses this same model, so training and prediction see identical features.
- **The Boosted Rules are exported to JSON** (`*_rules.json`, plus a readable `rules.txt`) and applied with NumPy. `train.py` checks that the answers are identical to the imodels classifier.
- **WordNet lemmatisation loads only the noun data**, which is what NLTK's lemmatiser uses by default. Results are identical on all 747,572 WordNet word forms, using 16 MB instead of about 130 MB.
- Result: peak memory about **400 MB** instead of about 1.8 GB.

### Results on the held-out test set (2,973 rows never seen in training)

| Metric | Value |
|---|---|
| Accuracy | **68.3%** (69.0% with the full-precision PyTorch SBERT; 66.3% with `bert-base-uncased`) |
| Accuracy on rows from the original `Train.csv` | 63.8% |
| F1: Negative / Positive / Neutral | 0.68 / 0.64 / 0.72 |
| Cannot Say | not learnt (only 111 examples in the dataset) |

These figures are lower than the paper's 98.97%, but they are honest: they come from unseen data. The full report is in `backend/models/metrics.json`.

### Retraining

```bash
cd backend
pip install -r requirements-train.txt
python export_onnx.py    # int8 SBERT into models/sbert/
python train.py          # DNN + Boosted Rules into models/
```

The two public datasets go in `Dataset/extra/` (see the top of `train.py`).
