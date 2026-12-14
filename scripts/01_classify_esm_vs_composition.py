"""Enzyme vs non-enzyme classification: ESM-2 embeddings vs an amino-acid
composition baseline, under a random split and a Pfam-family-held-out split.

The family split is the "new biology" analogue of a scaffold split: whole
protein families are held out, so the test set contains families the model never
trained on. The question is whether a protein language model recognises
enzyme function in unseen families, where a composition baseline can only
memorise family-level cues.

Reads the committed ESM embeddings and composition features; writes
results/classification_metrics.csv (mean +/- sd over seeds).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 43, 44, 45, 46]
TEST_FRAC = 0.25

E = np.load(ROOT / "data" / "esm_embeddings.npy")
C = np.load(ROOT / "data" / "esm_composition.npy")
M = pd.read_csv(ROOT / "data" / "esm_metadata.csv")
y = M["enzyme"].to_numpy()
families = M["family"].to_numpy()

FEATURES = {"esm2_embeddings": E, "aa_composition": C}


def random_split(n, seed):
    idx = np.random.default_rng(seed).permutation(n)
    cut = int(n * (1 - TEST_FRAC))
    return idx[:cut], idx[cut:]


def family_split(fam, seed):
    groups = {}
    for i, f in enumerate(fam):
        groups.setdefault(f, []).append(i)
    ordered = sorted(groups.values(), key=lambda g: fam[g[0]])
    order = np.random.default_rng(seed).permutation(len(ordered))
    n = len(fam)
    target = int(n * TEST_FRAC)
    test = []
    for j in order:
        if len(test) >= target:
            break
        test.extend(ordered[j])
    ts = set(test)
    train = [i for i in range(n) if i not in ts]
    return np.array(train), np.array(test)


def evaluate(X, tr, te):
    scaler = StandardScaler().fit(X[tr])
    model = LogisticRegression(max_iter=2000, C=1.0)
    model.fit(scaler.transform(X[tr]), y[tr])
    proba = model.predict_proba(scaler.transform(X[te]))[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "auc": roc_auc_score(y[te], proba),
        "ap": average_precision_score(y[te], proba),
        "f1": f1_score(y[te], pred),
        "accuracy": accuracy_score(y[te], pred),
    }


def main():
    print(f"{len(y)} proteins, enzyme fraction {y.mean():.3f}, "
          f"{len(set(families))} Pfam families")
    rows = []
    for split_name, splitter in [("random", random_split), ("family", family_split)]:
        for feat_name, X in FEATURES.items():
            acc = {k: [] for k in ("auc", "ap", "f1", "accuracy")}
            n_tests = []
            for seed in SEEDS:
                tr, te = (splitter(len(y), seed) if split_name == "random"
                          else splitter(families, seed))
                if split_name == "family":
                    assert not (set(families[tr]) & set(families[te])), "family leak"
                m = evaluate(X, tr, te)
                for k in acc:
                    acc[k].append(m[k])
                n_tests.append(len(te))
            row = {"features": feat_name, "split": split_name,
                   "mean_n_test": int(np.mean(n_tests))}
            for k in ("auc", "ap", "f1", "accuracy"):
                row[f"mean_{k}"] = round(float(np.mean(acc[k])), 4)
                row[f"sd_{k}"] = round(float(np.std(acc[k])), 4)
            rows.append(row)
            print(f"  [{split_name:7s}] {feat_name:16s} "
                  f"AUC {row['mean_auc']:.3f} (+/-{row['sd_auc']:.3f})  "
                  f"acc {row['mean_accuracy']:.3f}")

    out = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    out.to_csv(ROOT / "results" / "classification_metrics.csv", index=False)
    print("\n" + out.to_string(index=False))
    print("\nWrote results/classification_metrics.csv")


if __name__ == "__main__":
    main()
