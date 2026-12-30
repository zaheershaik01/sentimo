"""
Sentiment inference pipeline: the SBERT-WE DNN Boosted Rules framework from the research paper.

  1. NLP preprocessing  - lowercase, text normalisation (spelling), NLTK word_tokenize, keep
                          alphanumeric tokens, remove English stop-words, WordNet lemmatisation
  2. SBERT features     - Sentence-BERT (all-mpnet-base-v2), mean pooling + L2 normalisation -> 768-d vector
  3. DNN features       - trained Dense 512 -> 256 -> feature_layer (128), ReLU
  4. Boosted Rules      - trained Boosted Rules Classifier (imodels) -> class 0..3

The models are trained by backend/train.py. To keep the server small enough for free 512 MB hosting:
  - SBERT runs with ONNX Runtime as an int8 model (made by export_onnx.py) instead of PyTorch.
    Training uses the same int8 model, so training and prediction see identical features.
  - The DNN forward pass is computed with NumPy from the .h5 weights (same as Model(inputs, feature_layer)).
  - The Boosted Rules are read from a JSON export of the trained imodels classifier and applied with
    NumPy, using the same weighted-vote maths as imodels / scikit-learn (verified identical in train.py).
"""
import json
import os
import threading
import warnings

import h5py
import nltk
import numpy as np
import onnxruntime as ort
import pandas as pd
from spellchecker import SpellChecker
from tokenizers import Tokenizer

warnings.filterwarnings("ignore")

# Sentence-BERT model (768-d). Set SBERT_MODEL only when retraining with a different SBERT model.
BERT_NAME = os.getenv("SBERT_MODEL", "sentence-transformers/all-mpnet-base-v2")
MAX_TOKENS = 128
MAX_CHARS = 2000  # longer cells are cut, so one huge CSV cell can't tie up the server
BATCH_SIZE = 16   # texts per SBERT pass; small batches keep memory low
MODEL_DIR = os.getenv("MODEL_DIR", os.path.join(os.path.dirname(__file__), "..", "models"))

# Negations carry sentiment ("not good"), so they are kept even though NLTK lists them as stop-words
NEGATIONS = {"no", "not", "nor", "never", "against"}
# Tech words and slang the spell checker must never "correct" (e.g. app -> ape)
KEEP_WORDS = {
    "app", "apps", "wifi", "lol", "lmao", "omg", "pls", "plz", "thx", "btw", "imo", "idk", "laggy",
    "sxsw", "ipad", "iphone", "ios", "android", "google", "bluetooth", "smartwatch", "earbuds",
    "airpods", "unboxing", "selfie", "emoji", "online", "offline", "login", "logout", "signup",
    "mashallah", "inshallah", "alhamdulillah", "subhanallah", "yaar", "accha", "bhai", "link", "mention",
}
# Common product-review words, weighted up so typos resolve to them (bettery -> battery, not better)
REVIEW_WORDS = [
    "battery", "delivery", "quality", "camera", "screen", "charger", "charging", "refund", "replacement",
    "display", "packaging", "service", "product", "customer", "support", "warranty", "speaker", "useless",
    "awesome", "terrible", "horrible", "amazing", "excellent", "disappointed", "disappointing", "worst",
    "beautiful", "comfortable", "durable", "broken", "damaged", "defective", "recommend", "satisfied",
]


def is_text(col):
    """True for text columns: object dtype (pandas 2) or the string dtype (pandas 3), even with empty cells."""
    return pd.api.types.is_object_dtype(col) or pd.api.types.is_string_dtype(col)


class NounLemmatizer:
    """WordNet lemmatisation, identical to NLTK's WordNetLemmatizer().lemmatize(word) with its default
    pos="n" (checked on all 747,572 WordNet word forms). It reads only the noun index and the noun
    exception list, so it needs ~16 MB instead of the ~130 MB NLTK uses to load all of WordNet."""

    def __init__(self):
        from nltk.corpus.reader.wordnet import WordNetCorpusReader
        self.substitutions = WordNetCorpusReader.MORPHOLOGICAL_SUBSTITUTIONS["n"]
        root = nltk.data.find("corpora/wordnet.zip/wordnet/")
        with root.join("index.noun").open() as f:
            lines = [line.decode("utf-8") for line in f]
        self.nouns = {line.split(None, 1)[0] for line in lines if not line.startswith(" ")}  # skip licence header
        self.exceptions = {}  # irregular plurals, e.g. mice -> mouse
        with root.join("noun.exc").open() as f:
            for line in f:
                terms = line.decode("utf-8").split()
                self.exceptions[terms[0]] = terms[1:]

    def lemmatize(self, word):
        # Same steps as WordNet's morphy: exceptions, else suffix rules; keep forms that are WordNet nouns
        forms = self.exceptions[word] if word in self.exceptions else [
            word[: -len(old)] + new for old, new in self.substitutions if word.endswith(old)]
        lemmas = [f for f in dict.fromkeys([word] + forms) if f in self.nouns]
        return min(lemmas, key=len) if lemmas else word


class Preprocessor:
    """Step 1, shared by training (train.py) and prediction so both clean text identically."""

    def __init__(self):
        for pkg, path in (("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab"),
                          ("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet.zip")):
            try:
                nltk.data.find(path)
            except LookupError:
                nltk.download(pkg, quiet=True)
        from nltk.corpus import stopwords
        self.stop_words = set(stopwords.words("english")) - NEGATIONS
        self.lemmatizer = NounLemmatizer()
        self.speller = SpellChecker(distance=1)
        self.speller.word_frequency.load_words(KEEP_WORDS)
        for word in REVIEW_WORDS:
            self.speller.word_frequency.add(word, 10_000_000)
        self._cache = {}

    def _spell(self, token):
        # Only plain words of 5+ letters that the dictionary doesn't know (uselss -> useless)
        if len(token) < 5 or not token.isalpha() or token in self.speller:
            return token
        if token not in self._cache:
            self._cache[token] = self.speller.correction(token) or token
        return self._cache[token]

    def clean_text(self, text):
        tokens = ["not" if t == "n't" else t for t in nltk.word_tokenize(str(text).lower())]
        tokens = [self._spell(t) for t in tokens if t.isalnum() and t not in self.stop_words]
        return " ".join(self.lemmatizer.lemmatize(t) for t in tokens)


SBERT_DIR = os.path.join(MODEL_DIR, "sbert")
SBERT_ONNX = os.path.join(SBERT_DIR, "model.onnx")
TOKENIZER_PATH = os.path.join(SBERT_DIR, "tokenizer.json")
PART_SIZE = 90 * 1024 * 1024  # model.onnx is committed in parts below GitHub's 100 MB file limit
DNN_PATH = os.path.join(MODEL_DIR, "SBERT-WE DNN_Sentiment_dense_model.h5")
BRC_PATH = os.path.join(MODEL_DIR, "SBERT-WE DNN_Sentiment_BoostedRules_model.pkl")
RULES_PATH = os.path.join(MODEL_DIR, "SBERT-WE DNN_Sentiment_BoostedRules_rules.json")
DNN_LAYERS = ["dense", "dense_1", "feature_layer"]  # layers up to the 128-d feature layer

# Class order used when the model was trained (index = predicted label)
LABELS = ["Cannot Say", "Negative", "Positive", "Neutral"]
CLASSES = ["Positive", "Negative", "Neutral", "Cannot Say"]
TARGET_COL = "Sentiment"


def join_model_parts():
    """Rebuild models/sbert/model.onnx from its committed parts if needed."""
    if os.path.exists(SBERT_ONNX):
        return
    parts = sorted((f for f in os.listdir(SBERT_DIR) if f.startswith("model.onnx.part")),
                   key=lambda f: int(f.rsplit("part", 1)[1]))
    if not parts:
        raise FileNotFoundError(f"{SBERT_ONNX} not found. Run export_onnx.py first.")
    with open(SBERT_ONNX + ".tmp", "wb") as out:
        for p in parts:
            with open(os.path.join(SBERT_DIR, p), "rb") as f:
                out.write(f.read())
    os.replace(SBERT_ONNX + ".tmp", SBERT_ONNX)


def rules_predict(rules, X):
    """Boosted Rules prediction: each rule (a small decision tree) votes for a class with its weight,
    and the class with the highest total wins. Same maths as scikit-learn's AdaBoost (SAMME), which
    imodels' BoostedRulesClassifier is built on. Returns (class indices, scores that sum to 1)."""
    X = np.asarray(X, dtype=np.float32)  # trees compare in float32, as in scikit-learn
    classes = np.array(rules["classes"])
    k, rows = len(classes), np.arange(len(X))
    votes, total = np.zeros((len(X), k)), 0.0
    for t in rules["trees"]:
        feature, threshold = np.array(t["feature"]), np.array(t["threshold"], dtype=np.float32)
        left, right = np.array(t["left"]), np.array(t["right"])
        node = np.zeros(len(X), dtype=int)
        while (inner := left[node] != -1).any():  # walk down until every row reaches a leaf
            go_left = X[rows, np.where(inner, feature[node], 0)] <= threshold[node]
            node = np.where(inner, np.where(go_left, left[node], right[node]), node)
        pred = np.array(t["leaf_class"])[node]
        votes += np.where(pred[:, None] == classes[None, :], t["weight"], -t["weight"] / (k - 1))
        total += t["weight"]
    votes /= total
    z = votes / (k - 1)
    e = np.exp(z - z.max(1, keepdims=True))
    return classes[np.argmax(votes, 1)], e / e.sum(1, keepdims=True)


class SentimentModel:
    def __init__(self):
        self._lock = threading.Lock()
        self._ready = False
        self.self_check = None

    def load_sbert(self):
        """Step 2 only (also used by train.py)."""
        join_model_parts()
        self.tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("ORT_THREADS", "0"))  # 0 = all CPU cores
        opts.enable_cpu_mem_arena = False  # return memory after each batch instead of keeping a pool
        self.sbert = ort.InferenceSession(SBERT_ONNX, opts, providers=["CPUExecutionProvider"])

    def load(self):
        """Load SBERT, the DNN weights and the Boosted Rules once. Runs in the background at start."""
        with self._lock:
            if self._ready:
                return
            self.pre = Preprocessor()
            self.load_sbert()
            with h5py.File(DNN_PATH, "r") as f:
                self.mean, self.std = f["input_mean"][()], f["input_std"][()]
                weights = f["model_weights"]
                self.dnn = [(weights[n][n]["kernel"][()], weights[n][n]["bias"][()]) for n in DNN_LAYERS]
            with open(RULES_PATH, encoding="utf-8") as f:
                self.rules = json.load(f)
            self._check_embeddings()
            self._ready = True

    def _check_embeddings(self):
        """Compare SBERT output with reference vectors saved at training time. A low value means this
        machine computes different numbers (e.g. a CPU issue with int8 maths) and predictions may suffer."""
        ref = self.rules.get("self_check")
        if not ref:
            return
        now = self.embed(ref["texts"])
        self.self_check = round(float(np.min(np.sum(now * np.array(ref["vectors"]), axis=1))), 4)
        level = "INFO" if self.self_check > 0.99 else "WARN"
        print(f"[{level}] SBERT self-check similarity: {self.self_check}", flush=True)

    @property
    def ready(self):
        return self._ready

    # ---------- 1. NLP preprocessing ----------
    def preprocess_frame(self, df):
        """Clean and join the text columns of a CSV. Numeric columns (IDs, product type codes)
        are not sentiment, so they are carried along but not fed to the model."""
        df = df.drop(columns=[c for c in df.columns if c == TARGET_COL])
        text_cols = [c for c in df.columns if is_text(df[c])]
        cleaned = df[text_cols].fillna("").apply(lambda col: col.apply(lambda t: self.pre.clean_text(str(t)[:MAX_CHARS])))
        return cleaned.astype(str).agg(" ".join, axis=1).tolist(), text_cols

    # ---------- 2. SBERT (mean pooling + L2 normalisation, as in sentence-transformers) ----------
    def embed(self, texts, batch_size=BATCH_SIZE):
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer.encode_batch(list(texts[i:i + batch_size]))
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            tokens = self.sbert.run(None, {"input_ids": ids, "attention_mask": mask})[0]
            pooled = (tokens * mask[..., None]).sum(1) / np.clip(mask.sum(1, keepdims=True), 1e-9, None)
            out.append(pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None))
        return np.vstack(out).astype(np.float32)

    # ---------- 3. DNN feature layer ----------
    def dnn_features(self, x):
        x = (x - self.mean) / self.std  # same scaling as in training
        for kernel, bias in self.dnn:
            x = np.maximum(x @ kernel + bias, 0)
        return x

    # ---------- 4. Boosted Rules ----------
    def classify(self, texts):
        """texts are already preprocessed. Returns one dict per text."""
        preds, probs = rules_predict(self.rules, self.dnn_features(self.embed(texts)))
        return [{
            "sentiment": LABELS[int(p)],
            "scores": {LABELS[j]: round(float(v), 4) for j, v in enumerate(pr)},
        } for p, pr in zip(preds, probs)]

    def predict_text(self, text):
        self.load()
        return self.classify([self.pre.clean_text(text)])[0]

    def predict_frame(self, df):
        """Classify every row of an uploaded CSV. Returns (results, text columns used)."""
        self.load()
        texts, text_cols = self.preprocess_frame(df)
        return self.classify(texts), text_cols


model = SentimentModel()
