"""
Retrain the paper's SBERT-WE DNN Boosted Rules framework with the training bugs fixed.

Same techniques as Main_Jupyter.ipynb:
    NLP preprocessing -> SBERT (all-mpnet-base-v2, mean pooling) -> SMOTE -> DNN feature layer
    -> Boosted Rules Classifier
SBERT runs as the int8 ONNX model made by export_onnx.py, which is exactly what the server uses.
Fixes compared with the notebook:
    1. Label names: in Train.csv label 2 is Neutral and 3 is Positive (the notebook swapped them).
    2. Only the review text is embedded; Text_ID / Product_Type numbers are no longer appended.
    3. The test set is split off first; SMOTE, the DNN and the classifier only see training data.
    4. Extra public product-review data so the model learns everyday review language,
       not only 6,364 SXSW tweets.

Run from the backend folder (takes ~15 min on a laptop CPU, embeddings are cached after the first run):
    pip install -r requirements-train.txt
    python export_onnx.py      # once, makes models/sbert/
    python train.py
Outputs go to backend/models/.
"""
import json
import os
import time

import h5py
import joblib
import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import SMOTE
from imodels import BoostedRulesClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from app.ml import BERT_NAME, BRC_PATH, DNN_PATH, LABELS, MODEL_DIR, RULES_PATH, Preprocessor, SentimentModel, rules_predict

SEED = 42
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "Dataset")
CACHE = os.path.join(DATA, "extra", f"embeddings_{BERT_NAME.split('/')[-1]}-int8.npz")  # one cache per SBERT model
# Fixed sentences whose SBERT vectors are saved with the model; the server re-computes them at start-up
# to confirm that its CPU produces the same numbers as the training machine
SELF_CHECK_TEXTS = ["The product is useless", "Battery life is amazing, totally worth the money!",
                    "The box contains a charger and a cable."]
NEG, POS, NEU, CS = LABELS.index("Negative"), LABELS.index("Positive"), LABELS.index("Neutral"), LABELS.index("Cannot Say")

np.random.seed(SEED)
torch.manual_seed(SEED)


# ---------------- 1. data ----------------
def load_data():
    # Original dataset. Train.csv codes: 0 Cannot Say, 1 Negative, 2 Neutral, 3 Positive
    orig = pd.read_csv(os.path.join(DATA, "Train.csv"), encoding="latin-1")
    orig = pd.DataFrame({"text": orig.Product_Description.fillna(""),
                         "label": orig.Sentiment.map({0: CS, 1: NEG, 2: NEU, 3: POS}), "source": "original"})

    # Public Amazon product reviews (SetFit/amazon_reviews_multi_en). label 0..4 = 1..5 stars
    amz = pd.read_parquet(os.path.join(DATA, "extra", "amazon_train.parquet"))
    amz = amz[amz.text.str.len().between(15, 300)]
    take = lambda df, n: df.sample(n, random_state=SEED)
    amz = pd.concat([
        take(amz[amz.label == 0], 1500).assign(label=NEG), take(amz[amz.label == 1], 500).assign(label=NEG),
        take(amz[amz.label == 4], 1500).assign(label=POS), take(amz[amz.label == 3], 500).assign(label=POS),
    ])[["text", "label"]].assign(source="amazon")

    # Public tweet sentiment (mteb/tweet_sentiment_extraction). 0 negative, 1 neutral, 2 positive
    tw = pd.read_parquet(os.path.join(DATA, "extra", "tweets_train.parquet"))
    tw = tw[tw.text.str.strip().str.len() > 10]
    tw = pd.concat([
        take(tw[tw.label == 1], 2500).assign(label=NEU),
        take(tw[tw.label == 0], 1000).assign(label=NEG),
        take(tw[tw.label == 2], 1000).assign(label=POS),
    ])[["text", "label"]].assign(source="tweets")

    df = pd.concat([orig, amz, tw], ignore_index=True)
    df["label"] = df.label.astype(int)
    return df


# ---------------- 2. preprocessing + SBERT features (cached) ----------------
def features(df):
    if os.path.exists(CACHE):
        c = np.load(CACHE, allow_pickle=True)
        if list(c["texts"]) == df.text.tolist():
            print("[INFO] Loading cached SBERT features")
            return c["X"]
    pre = Preprocessor()
    t0 = time.time()
    cleaned = [pre.clean_text(t) for t in df.text]
    print(f"[INFO] Preprocessed {len(cleaned)} texts in {time.time() - t0:.0f}s")

    m = SentimentModel()
    m.load_sbert()
    X, step = [], 512
    for i in range(0, len(cleaned), step):
        X.append(m.embed(cleaned[i:i + step]))
        print(f"[INFO] SBERT {min(i + step, len(cleaned))}/{len(cleaned)}  ({time.time() - t0:.0f}s)", flush=True)
    X = np.vstack(X).astype(np.float32)
    np.savez_compressed(CACHE, X=X, texts=np.array(df.text.tolist(), dtype=object))
    return X


# ---------------- 3. DNN (same layers as the notebook) ----------------
class DNN(torch.nn.Module):
    def __init__(self, n_in, n_classes, dropout=0.0):
        super().__init__()
        self.drop = torch.nn.Dropout(dropout)  # only active while training; adds no weights
        self.dense = torch.nn.Linear(n_in, 512)
        self.dense_1 = torch.nn.Linear(512, 256)
        self.feature_layer = torch.nn.Linear(256, 128)
        self.dense_2 = torch.nn.Linear(128, 64)
        self.dense_3 = torch.nn.Linear(64, n_classes)

    def features(self, x):
        x = self.drop(torch.relu(self.dense(x)))
        x = self.drop(torch.relu(self.dense_1(x)))
        return torch.relu(self.feature_layer(x))

    def forward(self, x):
        return self.dense_3(torch.relu(self.dense_2(self.features(x))))  # softmax is inside the loss


def train_dnn(X_tr, y_tr, X_val, y_val, epochs=50, batch=32, patience=6, dropout=0.0, lr=1e-3,
              weight_decay=0.0, verbose=True):
    torch.manual_seed(SEED)
    net = DNN(X_tr.shape[1], len(LABELS), dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss()
    Xt, yt = torch.tensor(X_tr), torch.tensor(y_tr)
    Xv, yv = torch.tensor(X_val), torch.tensor(y_val)
    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    best, best_state, wait = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        tot, correct = 0.0, 0
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            out = net(Xt[idx])
            loss = loss_fn(out, yt[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            correct += (out.argmax(1) == yt[idx]).sum().item()
        net.eval()
        with torch.no_grad():
            out = net(Xv)
            vl = loss_fn(out, yv).item()
            va = (out.argmax(1) == yv).float().mean().item()
        history["loss"].append(tot / len(Xt)); history["accuracy"].append(correct / len(Xt))
        history["val_loss"].append(vl); history["val_accuracy"].append(va)
        if verbose:
            print(f"  epoch {ep + 1:2d}  loss {tot / len(Xt):.4f}  acc {correct / len(Xt):.3f}  val_loss {vl:.4f}  val_acc {va:.3f}")
        if vl < best - 1e-4:
            best, wait = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print("  early stopping")
                break
    net.load_state_dict(best_state)
    return net.eval(), history


def save_dnn(net, path, mean, std):
    """Same .h5 layout as Keras (model_weights/<layer>/<layer>/kernel|bias), kernels as (in, out),
    plus the feature-scaling statistics applied before the first layer."""
    with h5py.File(path, "w") as f:
        f["input_mean"], f["input_std"] = mean, std
        g = f.create_group("model_weights")
        for name in ["dense", "dense_1", "feature_layer", "dense_2", "dense_3"]:
            layer = getattr(net, name)
            sub = g.create_group(name).create_group(name)
            sub["kernel"] = layer.weight.detach().numpy().T
            sub["bias"] = layer.bias.detach().numpy()
        f.attrs["layers"] = "Dense 512 relu -> 256 relu -> feature_layer 128 relu -> 64 relu -> 4 softmax"


def dnn_features(net, X):
    with torch.no_grad():
        return net.features(torch.tensor(X)).numpy()


def export_rules(brc, F_check):
    """Save the trained Boosted Rules as plain JSON for the server (no imodels needed there).
    Each rule is a small decision tree plus its vote weight. Also writes a readable rules.txt."""
    trees, lines = [], []
    for i, (est, w) in enumerate(zip(brc.estimators_, brc.estimator_weights_), 1):
        t = est.tree_
        leaf_class = [int(est.classes_[np.argmax(v)]) for v in t.value[:, 0, :]]
        trees.append({"weight": float(w), "feature": t.feature.tolist(), "threshold": t.threshold.tolist(),
                      "left": t.children_left.tolist(), "right": t.children_right.tolist(), "leaf_class": leaf_class})
        if t.children_left[0] != -1 and t.children_left[t.children_left[0]] == -1:  # a one-question rule
            lines.append(f"Rule {i:2d} (weight {w:.2f}): if feature_{t.feature[0]} <= {t.threshold[0]:.4f} "
                         f"then {LABELS[leaf_class[t.children_left[0]]]} else {LABELS[leaf_class[t.children_right[0]]]}")
    sbert = SentimentModel()
    sbert.load_sbert()
    rules = {"classes": [int(c) for c in brc.classes_], "trees": trees,
             "self_check": {"texts": SELF_CHECK_TEXTS, "vectors": sbert.embed(SELF_CHECK_TEXTS).tolist()}}

    # The JSON rules must give exactly the same answers as the imodels classifier
    pred, proba = rules_predict(rules, F_check)
    assert (pred == brc.predict(F_check)).all() and np.allclose(proba, brc.predict_proba(F_check)), "rules export mismatch"
    with open(RULES_PATH, "w", encoding="utf-8") as f:
        json.dump(rules, f)
    with open(os.path.join(MODEL_DIR, "rules.txt"), "w", encoding="utf-8") as f:
        header = ["Boosted Rules Classifier: each rule votes with its weight; the class with the most votes wins.",
                  "feature_N is the N-th of the 128 DNN features.", ""]
        f.write("\n".join(header + lines) + "\n")


# ---------------- main ----------------
def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = load_data()
    print("[INFO] Rows per source/label:\n", df.groupby(["source", "label"]).size().unstack(fill_value=0)
          .rename(columns=dict(enumerate(LABELS))))
    X, y = features(df), df.label.values

    # Split FIRST, so the test set never leaks into SMOTE, the DNN or the classifier
    strat = df.source + "_" + df.label.astype(str)
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED, stratify=strat)
    idx_fit, idx_val = train_test_split(idx_tr, test_size=0.1, random_state=SEED, stratify=strat.iloc[idx_tr])

    # Standardise each SBERT dimension with training statistics only
    mean, std = X[idx_fit].mean(0), X[idx_fit].std(0) + 1e-6
    X = ((X - mean) / std).astype(np.float32)

    X_fit, y_fit = SMOTE(random_state=SEED).fit_resample(X[idx_fit], y[idx_fit])
    X_fit = X_fit.astype(np.float32)
    print(f"[INFO] SMOTE: {len(idx_fit)} -> {len(y_fit)} training rows, per class {np.bincount(y_fit)}")

    print("[TRAIN] DNN feature extractor")
    # lr and dropout chosen by validation accuracy over lr (1e-3, 3e-4, 1e-4) x weight decay x dropout
    net, history = train_dnn(X_fit, y_fit, X[idx_val], y[idx_val], dropout=0.5, lr=1e-4)
    save_dnn(net, DNN_PATH, mean, std)
    np.save(os.path.join(MODEL_DIR, "SBERT-WE DNN_Sentiment_history.npy"), history)

    F_fit, F_val, F_te = dnn_features(net, X_fit), dnn_features(net, X[idx_val]), dnn_features(net, X[idx_te])
    np.save(os.path.join(MODEL_DIR, "SBERT-WE DNN_Sentiment_features.npy"), F_fit)

    print("[TRAIN] Boosted Rules Classifier")
    # Tune the number of rules and the rule length on validation accuracy (15 stumps is the default).
    # Macro-F1 is too noisy here: the validation set has only ~10 Cannot Say rows.
    best = None
    for depth in (1, 2):
        for n in (15, 30, 50, 100):
            brc = BoostedRulesClassifier(estimator=DecisionTreeClassifier(max_depth=depth), n_estimators=n,
                                         random_state=SEED)
            brc.fit(F_fit, y_fit)
            p_val = brc.predict(F_val)
            f1 = f1_score(y[idx_val], p_val, average="macro")
            print(f"  max_depth={depth} n_estimators={n:3d}: validation macro-F1 {f1:.3f}  "
                  f"accuracy {accuracy_score(y[idx_val], p_val):.3f}", flush=True)
            acc = accuracy_score(y[idx_val], p_val)
            if best is None or acc > best[0]:
                best = (acc, (depth, n), brc)
    _, (depth_best, n_best), brc = best
    joblib.dump(brc, BRC_PATH)
    export_rules(brc, F_te)

    # Honest evaluation on the untouched test set
    y_te, p_te = y[idx_te], brc.predict(F_te).astype(int)
    orig_mask = (df.source.values[idx_te] == "original")
    report = classification_report(y_te, p_te, labels=range(len(LABELS)), target_names=LABELS, digits=3, zero_division=0)
    metrics = {
        "sbert_model": BERT_NAME + " (int8 ONNX)",
        "n_estimators": n_best,
        "rule_depth": depth_best,
        "test_rows": int(len(y_te)),
        "accuracy": round(accuracy_score(y_te, p_te), 4),
        "macro_f1": round(f1_score(y_te, p_te, average="macro"), 4),
        "accuracy_original_dataset": round(accuracy_score(y_te[orig_mask], p_te[orig_mask]), 4),
        "confusion_matrix": confusion_matrix(y_te, p_te, labels=range(len(LABELS))).tolist(),
        "labels": LABELS,
    }
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(report)
    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion_matrix"}, indent=2))


if __name__ == "__main__":
    main()
