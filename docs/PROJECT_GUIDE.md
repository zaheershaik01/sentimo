# Project guide: Product Sentiment Classification (A to Z)

This guide explains the whole project in simple terms: the research idea, the data, every model and technique, the code and files, how the parts connect, security, cost, and what can go wrong later.

Last updated: 29-12-2026

---

## 1. What the project does, in one paragraph

You type a product review, or upload a CSV file of reviews. The app reads each review and answers with one of four labels: **Positive**, **Negative**, **Neutral** or **Cannot Say**. To do this it cleans the text, turns it into 768 numbers that capture its meaning (SBERT), squeezes those into 128 sentiment-focused numbers (DNN), and lets a set of simple if-then rules vote on the answer (Boosted Rules Classifier). The website is built with React, and the server that runs the model is built with FastAPI.

---

## 2. The research paper in simple terms

**Title:** *An SBERT and DNN-Enhanced Boosted Rules Classifier Framework* (IJERST)

**Problem:** companies get thousands of reviews and tweets. Reading them all by hand is impossible, so they need a computer to sort them by feeling.

**Idea of the paper:** combine three things, each good at one job:

| Part | Job | Simple analogy |
|---|---|---|
| SBERT | Understand the **meaning** of a sentence | A translator that turns words into a "meaning fingerprint" |
| DNN (deep neural network) | Keep only the parts of the meaning that matter for **sentiment** | A filter that keeps the emotional signal and drops the rest |
| Boosted Rules Classifier | Make the **final decision** with readable rules | A panel of simple judges, each with one rule, voting together |

**Why this mix:** SBERT understands context ("not good" is different from "good"). The DNN makes the features compact. Boosted Rules are **interpretable**: you can print the rules and see why a decision was made, unlike a black-box network.

**Comparison models in the notebook:** Random Forest (RFC), XGBoost (XGB) and LightGBM (LGBM). Their saved files are in `model/` and their charts in `results/`. The app uses only the paper's main framework (SBERT → DNN → Boosted Rules).

**The 98.97% accuracy in the paper:** this number is not reliable. In the notebook, SMOTE and the DNN were run on all the data before the test set was separated, so the model had already seen the test rows. This is called **data leakage**. Measured honestly, on unseen data, the framework scores about 66–69%. See section 9. Please discuss this with your guide.

---

## 3. The data

### 3.1 Your original dataset (`Dataset/Train.csv`)

- **Source:** it matches the MachineHack "Product Sentiment Classification" hackathon dataset. That dataset was built from tweets about Apple and Google products at the **SXSW** tech festival in Austin, USA, labelled by people through CrowdFlower. Please confirm this against where you downloaded it.
- **Size:** 6,364 rows.
- **Columns:**

| Column | Meaning |
|---|---|
| `Text_ID` | Row number / ID. Has no meaning for sentiment |
| `Product_Description` | The tweet text. **This is what the model reads** |
| `Product_Type` | A product category code from 0 to 9, most likely the brand or product the tweet is about (Apple, Google, iPad, iPhone, Android, …). It is a label of the topic, not of the feeling |
| `Sentiment` | The answer: 0 = Cannot Say, 1 = Negative, 2 = Neutral, 3 = Positive |

- **Label counts:** Neutral 3,765 · Positive 2,089 · Negative 399 · Cannot Say 111. The data is very **unbalanced**: Negative and Cannot Say are rare.

**Why `Product_Type` is not used:** the same review must get the same answer whatever its product code. In the old notebook the code was glued onto the text, so "useless" with type 3 and "useless" with type 9 could get different answers. Now only the text is used, and numeric columns are shown in the results but ignored by the model.

### 3.2 `Dataset/Test_Less.csv`

A small 21-row sample in the same format, without the `Sentiment` column. Good for demos.

### 3.3 Extra public data (added when retraining)

The SXSW tweets alone are too few and too narrow to learn everyday review language, so `train.py` adds:

| Dataset | Rows used | How labels were set |
|---|---|---|
| Amazon product reviews (`SetFit/amazon_reviews_multi_en`) | 4,000 | 1–2 stars → Negative, 4–5 stars → Positive |
| Tweets (`mteb/tweet_sentiment_extraction`) | 4,500 | Already labelled negative / neutral / positive |

Both are public and anonymised, with no personal data. **Total for training: 14,864 rows.**

---

## 4. The model pipeline, step by step

This is exactly what happens to one review, for example *"The product is uselss."*

```
 "The product is uselss."
          │
  1. PREPROCESS (NLTK + spell checker)
          │   → "product useless"
  2. SBERT (all-mpnet-base-v2)
          │   → 768 numbers  [0.03, -0.11, 0.07, …]
  3. STANDARDISE
          │   → 768 numbers, each scaled to average 0, spread 1
  4. DNN feature layer (512 → 256 → 128)
          │   → 128 numbers
  5. BOOSTED RULES CLASSIFIER (100 rules)
          │   → "Negative"
```

### Step 1: preprocessing (cleaning the text)

File: `backend/app/ml.py`, class `Preprocessor`. Library: **NLTK** (Natural Language Toolkit) and **pyspellchecker**.

| Sub-step | What it does | Example |
|---|---|---|
| Lowercase | Makes all letters small | "Product" → "product" |
| Tokenise (`word_tokenize`) | Splits the sentence into words | "isn't good" → "is", "n't", "good" |
| Fix "n't" | Turns "n't" into "not" | "n't" → "not" |
| Keep alphanumeric | Drops punctuation and symbols | "." and "#" are removed |
| Remove stop-words | Drops very common words with little meaning | "the", "is", "a" are removed |
| Keep negations | **Keeps** "not", "no", "nor", "never", "against" | "not good" stays "not good" |
| Spell correction | Fixes small typos in words of 5+ letters | "uselss" → "useless" |
| Lemmatise (WordNet) | Turns words into their dictionary form (as nouns, NLTK's default). The server loads only WordNet's noun data: identical results, 16 MB instead of 130 MB | "batteries" → "battery" |

The spell checker has a protected list (`KEEP_WORDS`: app, wifi, iphone, mashallah …) so it never "corrects" real words. It also has a boosted list (`REVIEW_WORDS`: battery, delivery, useless …) so typos resolve to common review words.

The paper's steps are lowercase, tokenise, stop-words and lemmatise. Keeping negations and spell correction were added because without them "not good" became "good" and "uselss" was unknown.

### Step 2: SBERT (Sentence-BERT), the meaning fingerprint

Libraries: **ONNX Runtime** and **tokenizers** on the server (PyTorch and Transformers only when exporting and training). Model: `sentence-transformers/all-mpnet-base-v2`.

- **What BERT is:** a large neural network (a *Transformer*) trained on billions of sentences. It reads each word *together with all the other words* (this is called *attention*), so "bank" in "river bank" and "bank account" get different meanings.
- **What SBERT adds:** plain BERT gives one vector per *word*. SBERT is BERT further trained on pairs of similar and different sentences, so the *average* of its word vectors is a good vector for the whole *sentence*. Sentences with similar meaning get similar numbers.
- **How the 768 numbers are made:**
  1. The **tokenizer** cuts the text into sub-word pieces and maps them to IDs (at most 128 pieces; longer text is cut).
  2. MPNet (12 Transformer layers) produces 768 numbers for each piece.
  3. **Mean pooling:** the vectors of all real pieces are averaged into one 768-number vector.
  4. **L2 normalisation:** the vector is scaled to length 1, as sentence-transformers does.
- **Why this model:** the old notebook used `bert-base-uncased`, which is plain BERT, not SBERT. Switching to a real SBERT model raised the honest accuracy from 66.3% to 69.0%. It is still 768-dimensional, as in the paper.
- **How it is made small enough for free hosting (int8):** the model has 110 million weights. Stored as normal 32-bit numbers they need about 440 MB, and PyTorch adds a few hundred MB more, which is too much for a free 512 MB server. `export_onnx.py` saves the same model in the **ONNX** format and stores most weights as 8-bit whole numbers (**int8 quantisation**), like rounding prices to the nearest rupee. The layers most sensitive to rounding (the feed-forward output layers of blocks 6–11) keep full precision. The SBERT vectors stay 98% similar to the original, and accuracy goes from 69.0% to 68.3%. Training uses the same int8 model, so the DNN and the rules learn exactly the numbers the server produces.
- **Self-check:** at start-up the server re-computes three fixed sentences and compares them with vectors saved during training. `/api/health` shows the result as `self_check`, which should be 1.0.

### Step 3: standardisation

Each of the 768 numbers is shifted and scaled using the average and spread measured on the training data (`input_mean`, `input_std`, saved inside the `.h5` file). This helps the DNN learn evenly from all dimensions.

### Step 4: DNN (deep neural network), the sentiment filter

File: `backend/models/SBERT-WE DNN_Sentiment_dense_model.h5`. Layers are the same as in the paper:

```
768 inputs → Dense 512 (ReLU) → Dense 256 (ReLU) → feature_layer 128 (ReLU) → Dense 64 (ReLU) → Dense 4 (softmax)
```

- **Dense layer:** every input is connected to every output with a learnt weight. Output = ReLU(inputs × weights + bias).
- **ReLU:** keeps positive numbers and turns negatives into 0. It lets the network learn non-straight-line patterns.
- **Softmax:** turns the last 4 numbers into probabilities that add up to 1.
- **Training:** the whole network is trained to predict the 4 labels. The **loss** (cross-entropy) measures how wrong it is, and the **Adam optimiser** adjusts the weights a little after every batch of 32 reviews.
- **Using it as a feature extractor:** after training, the app runs only the first three layers and takes the 128 numbers from `feature_layer`. These 128 numbers are a compact "sentiment summary" of the review.
- **Dropout (0.5) and early stopping:** during training, dropout randomly switches off half the neurons so the network cannot memorise. Early stopping ends training when the validation score stops improving. Neither adds any weights to the saved model.
- **At prediction time** the server does not need TensorFlow or Keras. It reads the weights from the `.h5` file with **h5py** and does the maths with **NumPy** (`dnn_features` in `ml.py`). That's faster to load and gives the same numbers.

### Step 5: Boosted Rules Classifier, the final decision

Files: `backend/models/SBERT-WE DNN_Sentiment_BoostedRules_model.pkl` (the trained imodels classifier) and `..._rules.json` (the same rules as plain data, used by the server). Library: **imodels** for training. The server applies the rules with NumPy using the same voting maths, and `train.py` checks that the answers are identical.

- **One rule** is a tiny decision tree with one question, called a *stump*. For example: *"Is feature 37 greater than 0.42? If yes, lean Negative."*
- **Boosting:** rules are learnt one after another. Each new rule focuses on the reviews the earlier rules got wrong, by giving those reviews more weight.
- **Voting:** every rule has a weight (good rules count more). The final answer is the label with the highest weighted vote.
- **This model has 100 rules** (depth 1), chosen on validation data from 15, 30, 50 and 100 rules at depth 1 or 2.
- **Why "interpretable":** every rule is written out in `backend/models/rules.txt`, for example *"if feature_62 <= 1.01 then Neutral else Negative"*, so you can read exactly what the model checks.

### SMOTE (used only during training)

Library: **imbalanced-learn**. SMOTE stands for Synthetic Minority Over-sampling Technique.

- **Problem:** Negative and Cannot Say are rare, so a model could ignore them and still look accurate.
- **What SMOTE does:** for a rare-class review, it picks one of its 5 nearest neighbours of the same class and creates a **new, synthetic point between them**. It repeats this until every class has the same count (4,510 each here).
- **Important:** SMOTE is applied **only to training data**, after the test set has been separated. Applying it before the split (as the notebook did) leaks test information into training.

---

## 5. How training works (`backend/train.py`)

Run: `cd backend` → `pip install -r requirements-train.txt` → `python train.py` (about 15 minutes on a laptop the first time).

1. **Load data:** your `Train.csv` (with the correct label names) plus the Amazon and tweet data, 14,864 rows in total.
2. **Embed:** clean every text and compute SBERT vectors. These are saved in `Dataset/extra/embeddings_all-mpnet-base-v2.npz`, so later runs are fast.
3. **Split first:**
   - **Test set:** 20%, 2,973 rows, locked away until the end.
   - **Validation set:** 10% of the rest, 1,190 rows, used to choose settings.
   - **Training set:** the remaining 10,701 rows.
   - The split is *stratified*, so each part has the same mix of sources and labels. A fixed random seed (42) makes it reproducible.
4. **Standardise** with training statistics only.
5. **SMOTE** on the training set: 10,701 → 18,040 rows.
6. **Train the DNN** with learning rate 0.0001, dropout 0.5 and early stopping. Save it as `.h5`.
7. **Extract 128 features** for the training, validation and test sets.
8. **Train Boosted Rules** at several sizes and keep the one with the best validation accuracy.
9. **Evaluate once on the test set** and write `backend/models/metrics.json`.

The settings were chosen from a sweep of 24 combinations, using **validation scores only**. Picking by test score would make the result look better than it really is.

---

## 6. How the website and server work

### 6.1 The big picture

```
 ┌───────────────── Browser ─────────────────┐
 │  React app (built by Vite)                 │
 │  Landing · Login · Register · Dashboard ·  │
 │  Admin pages                               │
 └───────────────┬───────────────────────────┘
                 │  HTTPS requests to /api/...  (JSON, login token in header)
 ┌───────────────▼───────────────────────────┐
 │  FastAPI server (run by Uvicorn)           │
 │  main.py     routes + security checks      │
 │  security.py passwords + tokens            │
 │  db.py       users table (SQLAlchemy)  ────┼──► SQLite file or Postgres
 │  ml.py       the 5-step model pipeline ────┼──► models/ (.h5, rules .json, sbert/ .onnx)
 └───────────────────────────────────────────┘
```

In deployment, the **same FastAPI server** also sends the built React files to the browser, so everything runs from one address and one container.

### 6.2 What happens when you click "Analyse"

1. `Dashboard.jsx` calls `api.predictText(text)` in `api.js`.
2. `api.js` sends `POST /api/predict/text` with `{"text": "..."}` and the header `Authorization: Bearer <token>`.
3. FastAPI checks the body with **Pydantic** (1–2,000 characters, not blank).
4. `current_user()` checks the token signature and expiry, then loads the user from the database and checks they are approved.
5. `model.predict_text()` runs the 5 steps in section 4.
6. The server answers `{"sentiment": "Negative", "scores": {...}}`.
7. React shows the coloured label.

**CSV upload** works the same way through `POST /api/predict/file`. The server reads the CSV with **pandas**, finds the text columns, predicts every row, and returns the table and a summary. The browser draws the donut chart and lets you filter, search and download the results.

### 6.3 Accounts and approval

- **Register:** username, email, mobile, address and password. The account starts as *not approved*.
- **Admin:** signs in and approves or removes users on the Approvals page. This is the same flow as the original Django app.
- **Login:** the server checks the password and returns a **JWT** (JSON Web Token), a signed ticket valid for 12 hours. The browser keeps it in `localStorage` and sends it with every request.

---

## 7. Every library and framework, and what it does here

### Backend (Python)

| Library | What it is | Used for |
|---|---|---|
| **FastAPI** | Web framework | Defines the `/api/...` routes, checks input, produces the docs page at `/docs` |
| **Starlette** | The engine under FastAPI | Requests, responses, CORS, static files |
| **Uvicorn** | Web server | Runs the FastAPI app and listens on a port (8000 locally; Render chooses one) |
| **Pydantic** | Data validation | Checks that a username is 3–50 characters, an email is valid, and so on |
| **python-multipart** | Form parser | Reads uploaded CSV files |
| **SQLAlchemy** | Database toolkit (ORM) | Saves and loads users as Python objects, and protects against SQL injection |
| **SQLite** | Tiny file database | Default user storage (`sentiment.db`) |
| **PyJWT** | Token library | Creates and checks login tokens |
| **hashlib (PBKDF2)** | Built into Python | Hashes passwords with salt and 200,000 rounds |
| **pandas** | Table library | Reads CSV uploads |
| **NumPy** | Maths on arrays | DNN maths, standardisation |
| **ONNX Runtime** | Fast model engine | Runs the int8 SBERT model on the server |
| **tokenizers** (Hugging Face) | Tokenizer library | Cuts text into SBERT's word pieces on the server |
| **PyTorch** (training only) | Deep-learning engine | Exports SBERT to ONNX and trains the DNN in `train.py` |
| **Transformers** (training only) | Pre-trained model library | Downloads the SBERT model for the export |
| **ONNX** (training only) | Model file format | Saving and quantising the model |
| **NLTK** | Language toolkit | Tokenising, stop-words, lemmatising |
| **pyspellchecker** | Spell checker | Fixes small typos |
| **h5py** | HDF5 file reader | Reads and writes the DNN `.h5` file |
| **psycopg2** | Postgres driver | Connects to the Neon database |
| **joblib** (training only) | Saving Python objects | Saves the Boosted Rules `.pkl` file |
| **scikit-learn** (training only) | Machine-learning toolkit | Decision stumps inside Boosted Rules, train/test split, metrics |
| **imodels** (training only) | Interpretable models | The **BoostedRulesClassifier** |
| **imbalanced-learn** | Class balancing (training only) | **SMOTE** |
| **pyarrow** | Parquet reader (training only) | Reads the extra Amazon and tweet data |

### Frontend (JavaScript)

| Library | What it is | Used for |
|---|---|---|
| **React 19** | UI library | Builds the pages from components |
| **React Router** | Page routing | `/`, `/login`, `/register`, `/app`, `/admin` without reloading |
| **Vite** | Build tool | Fast dev server, and `npm run build` makes the final files in `frontend/dist` |
| **lucide-react** | Icon set | All icons |
| **Google Fonts** | Fonts | Bricolage Grotesque and DM Sans |

### Deployment

| Tool | Used for |
|---|---|
| **Docker** | Packs the app, Python, the libraries and the SBERT model into one image that runs the same everywhere |
| **GitHub** | Stores the code; Render builds from it |
| **Render** | Free hosting that builds and runs the Docker image (`render.yaml`) |
| **Neon** | Free Postgres database that keeps user accounts |
| **Git** | Uploads the code to the Space |

---

## 8. Code and file structure

```
Product Sentiment Classification/
├── backend/                         ← the server (used by the app)
│   ├── app/
│   │   ├── main.py                  API routes, sign-in limit, upload checks, security headers, serves the website
│   │   ├── ml.py                    the model pipeline: Preprocessor + SentimentModel
│   │   ├── db.py                    users table, first admin account
│   │   └── security.py              password hashing, JWT tokens, secret key
│   ├── models/                      the trained model used by the app
│   │   ├── SBERT-WE DNN_Sentiment_dense_model.h5          DNN weights (+ scaling statistics)
│   │   ├── SBERT-WE DNN_Sentiment_BoostedRules_model.pkl  the trained imodels classifier
│   │   ├── SBERT-WE DNN_Sentiment_BoostedRules_rules.json the same 100 rules as data (used by the server)
│   │   ├── rules.txt                                      the rules in plain English
│   │   ├── sbert/                                         int8 SBERT (model.onnx.part0/1) + tokenizer.json
│   │   ├── SBERT-WE DNN_Sentiment_history.npy             training curve (loss/accuracy per epoch)
│   │   ├── SBERT-WE DNN_Sentiment_features.npy            128-d training features (not pushed)
│   │   └── metrics.json                                   honest test results
│   ├── train.py                     retrains everything
│   ├── requirements.txt             libraries the server needs (exact versions)
│   ├── requirements-train.txt       extra libraries for training
│   └── sentiment.db                 local user database (private, never pushed)
├── frontend/                        ← the website
│   ├── index.html                   page shell, fonts
│   ├── vite.config.js               dev proxy: /api → localhost:8000
│   ├── package.json                 JavaScript libraries (exact versions)
│   └── src/
│       ├── main.jsx                 app start-up and page routes
│       ├── api.js                   every call to the server, stores the token
│       ├── auth.jsx                 who is signed in, protects pages
│       ├── sentiment.js             colours, icons, descriptions of the 4 labels
│       ├── styles.css               the whole design (colours, layout, dark mode)
│       ├── components/              Nav, Footer, Charts (donut + label pill)
│       └── pages/                   Landing, Login, Register, Dashboard, Admin, AuthLayout
├── docs/PROJECT_GUIDE.md            this guide
├── Dockerfile                       how to build the deployable image
├── render.yaml                      Render settings (free plan)
├── .dockerignore / .gitignore       what to leave out of the image / the upload
├── README.md                        how to run, deploy, model notes, security
│
│   ── kept on your computer only (not used by the app, not pushed) ──
├── Main_Jupyter.ipynb               the paper's original training notebook
├── model/                           the paper's original trained models (+ RFC, XGB, LGBM)
├── results/                         the paper's charts (confusion matrices, ROC curves)
├── Dataset/                         Train.csv, Test_Less.csv, extra data, embedding caches
├── ProductSentiment/, Sentiment/, manage.py, database.txt   the old Django + MySQL app
└── graphs.py, metrics_calculator.py, cleaned_data.csv      helper files from the notebook work
```

### Key functions

| Where | Function | What it does |
|---|---|---|
| `ml.py` | `Preprocessor.clean_text` | Step 1 for one text |
| `ml.py` | `SentimentModel.load` | Loads SBERT, the DNN weights and the rules once, in the background at start |
| `ml.py` | `embed` | Step 2: SBERT vectors, 32 texts at a time |
| `ml.py` | `dnn_features` | Steps 3 and 4 |
| `ml.py` | `classify` | Step 5, returns label + scores |
| `ml.py` | `predict_text` / `predict_frame` | Entry points for one text / a CSV table |
| `main.py` | `current_user` / `admin_user` | Check the token and the user's rights on every request |
| `main.py` | `login` | Checks the password, limits guessing, returns a token |
| `main.py` | `predict_file` | Checks the CSV (size, rows, text column) and predicts every row |
| `train.py` | `main` | The whole training process in section 5 |

---

## 9. Results (honest, on 2,973 unseen reviews)

| Metric | Value |
|---|---|
| Accuracy | **68.3%** (69.0% with full-precision SBERT, which is too big for free hosting) |
| Accuracy on rows from your original `Train.csv` | 63.8% |
| Macro-F1 (average over 4 classes) | 0.52 |
| F1: Negative / Positive / Neutral | 0.68 / 0.64 / 0.72 |
| Cannot Say | almost never predicted (only 111 examples to learn from) |

**Terms:**

- **Accuracy:** the share of reviews labelled correctly.
- **Precision:** of the reviews the model called Negative, how many really were Negative.
- **Recall:** of the truly Negative reviews, how many the model found.
- **F1:** the balance of precision and recall, from 0 to 1.
- **Macro-F1:** the average F1 of the 4 classes, where each class counts equally.
- **Confusion matrix:** a table of true label against predicted label, in `metrics.json`.

**Why not higher:**

- Tweet labels are subjective: even people disagree on Neutral vs Positive.
- The dataset is small and unbalanced.
- SBERT is used as it is, without training it further on sentiment.
- Every one of 24 settings tried landed between 63% and 69%.

Going clearly above ~70% would need *fine-tuning* the Transformer itself, which is a different technique from the paper.

---

## 10. Security (tested before deployment)

| Risk | Protection |
|---|---|
| Stolen password database | Passwords are stored only as PBKDF2-SHA256 hashes with a random salt and 200,000 rounds |
| Forged login tokens | Tokens are signed with `SECRET_KEY`. There is no fixed key in the code; a random one is used if none is set. Fake and `alg=none` tokens were tested and rejected |
| Default admin password | Removed. The password comes from `ADMIN_PASSWORD`, or a random one is printed once in the log |
| Password guessing | 10 failed sign-ins per username per 15 minutes, then HTTP 429 |
| Checking whether a username exists | Wrong-user and wrong-password take the same time and give the same message |
| SQL injection | SQLAlchemy uses parameterised queries (tested) |
| Reading server files through the URL | Path traversal tested and blocked |
| Huge uploads tying up the server | 2 MB file limit, 1,000 rows (300 on Render), 2,000 characters per cell |
| Other websites calling the API | Blocked by CORS (tested) |
| Script injection in the page | React escapes all text, and a Content-Security-Policy header limits scripts to the app itself |
| Excel formula injection in downloaded CSV | Cells starting with `=` `+` `-` `@` get a `'` prefix |
| Removed users keeping access | Every request re-checks the user in the database |
| Weak sign-ups | Password at least 8 characters; username and mobile formats checked |
| Known library vulnerabilities | `npm audit`: 0. `pip-audit` on the server packages: 0 (173 were found at first, fixed by upgrading and by removing PyTorch from the server) |

---

## 11. Cost: is it free?

**Yes. Running and hosting cost ₹0, with no credit card: Render (app) + Neon (database) + GitHub (code).**

What is free:

- **No paid API:** the model runs on your own computer or server. Nothing is sent to OpenAI, Google or any paid service, and no API key is needed.
- **The SBERT model is free:** it is downloaded once from Hugging Face without any key, and is open source (Apache-2.0 licence).
- **All libraries are free and open source:** FastAPI, React, ONNX Runtime, NLTK, imodels and the rest.
- **Free hosting:** the server needs about 400 MB of RAM after the int8 and memory work in section 4, so it fits Render's free plan (512 MB, no card). User accounts are kept in Neon's free Postgres ("no credit card required"). The link works while your laptop is off.
- **Limits of the free plans (checked 29-12-2026):**
  - Render sleeps after 15 minutes without visits and takes about a minute to wake.
  - Render gives 0.1 CPU, so a 300-row CSV takes a few minutes, and 750 hours a month.
  - Neon gives 1 GB of storage.

**Why not Hugging Face Spaces (checked 29-12-2026):** the "CPU basic" hardware (2 vCPU, 16 GB RAM) is free, but Hugging Face's docs now say that *creating* a Docker or Gradio Space needs a paid plan: PRO at $9 a month for personal accounts. Free accounts can only create static Spaces, or up to 2 Gradio Spaces on ZeroGPU, which doesn't fit this app.

**When money could come in (only if you choose it):**

- faster hardware or a GPU, or an "always on" server;
- a custom domain name;
- growing beyond Neon's free database limits;
- the providers changing their free-tier rules in future. Check their pricing pages once a year.

---

## 12. Problems that may happen in future, and what to do

| # | Possible problem | Why | What to do |
|---|---|---|---|
| 1 | Users disappear after a restart | Render's disk resets; SQLite is a file on that disk | Always set `DATABASE_URL` to the Neon database (part of the deployment steps) |
| 2 | First visit is slow (about a minute) | Render's free plan sleeps after 15 minutes without visits | Normal. The dashboard shows a warming-up notice. A free UptimeRobot monitor can keep it awake |
| 3 | Everyone gets signed out after a restart | `SECRET_KEY` was not set, so a new random key is made each time | `render.yaml` generates one; don't delete it |
| 4 | Admin can't sign in on a new deployment | `ADMIN_PASSWORD` not set; the random password is only in the log | Set the secret, or read the password from the Space's log |
| 5 | Slow, especially CSV uploads | The free plan has 0.1 CPU; every review goes through a 110-million-weight model | Fine for a demo or viva. Keep CSVs small (300 rows) |
| 5b | Server stops with "out of memory" | The free plan has 512 MB; the app peaks at about 400 MB | Don't raise `MAX_ROWS` much; check Render's Metrics tab |
| 6 | Some answers are wrong | 69% accuracy; sarcasm, mixed feelings and delivery/order messages are hard | Expected. Retrain with more labelled review data |
| 7 | "Cannot Say" never appears | Only 111 training examples | Collect more Cannot Say examples, or merge it into Neutral |
| 8 | Hindi, Telugu or Hinglish reviews are misread | The model and spell checker are English-only | Would need a multilingual SBERT model and retraining |
| 9 | Long reviews judged only on their start | Text is cut at 128 word-pieces | Raise `MAX_TOKENS` (slower), or split long reviews |
| 10 | Library security warnings appear later | New vulnerabilities are found over time | Every few months run `npm audit` and `pip-audit`, upgrade, and retest predictions |
| 11 | Upgrading libraries or moving servers changes predictions | A new ONNX Runtime version or a different CPU could compute slightly different numbers | Check `self_check` at `/api/health` (should be about 1.0); if it drops below 0.99, retrain |
| 12 | pandas 3 breaks CSV uploads | pandas 3 uses a new text column type | Already handled by `is_text()` in `ml.py` |
| 13 | Sign-in limit resets on restart and isn't shared | The failed-login counter lives in memory | Fine for one container; use Redis if you ever run several |
| 14 | No "forgot password" or email check | Not built yet | Admin can remove and re-approve accounts; add a reset flow if needed |
| 15 | Personal data obligations | Registration stores email, mobile and address | Under the DPDP Act 2023: add a privacy notice, collect only what you need, delete on request |
| 16 | Secrets leaked on a public repo | A Space's files are public | `.gitignore` already leaves out databases, old Django settings and datasets. Always run `git status` before pushing |
| 17 | Hosting free-tier rules change | Outside our control. For example, Hugging Face started requiring PRO for Docker Spaces in 2026 | Check the provider's pricing page before signing up, and once a year after that |
| 18 | "Access token has expired" message locally | An old Hugging Face login on your laptop | Harmless; this project no longer needs a Hugging Face login |
| 20 | GitHub push fails with a large-file error | The model parts are 94 MB and 58 MB (GitHub's limit is 100 MB per file) | Run `git config http.postBuffer 524288000` and push again |
| 19 | Paper accuracy questioned | The 98.97% came from data leakage | Report the honest 68.3% (69.0% at full precision) and explain the fix |

---

## 13. Glossary

| Word | Meaning |
|---|---|
| API | A set of web addresses a program can call (here `/api/...`) |
| Batch | A group of examples processed together (32 here) |
| Embedding / vector | A list of numbers that represents meaning |
| Epoch | One full pass over the training data |
| Feature | One number the model uses to decide |
| JWT | A signed login ticket |
| Lemma | The dictionary form of a word |
| Overfitting | Memorising training data instead of learning general patterns |
| Stop-word | A very common word such as "the" or "is" |
| Token | A word or sub-word piece |
| Transformer | The neural-network design behind BERT, which uses attention |
| Validation set | Data used to choose settings, kept apart from the test set |
| Data leakage | When test information reaches training and makes scores look too good |
