"""Claim tests for the ESM-vs-composition protein study.

Checks the findings against the regenerated metrics. Tolerances exceed the
seed-to-seed standard deviation, so the assertions are about the findings, not
exact values.

    python tests/test_claims.py     # or: pytest tests/
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C = pd.read_csv(ROOT / "results" / "classification_metrics.csv")


def cell(features, split):
    return C[(C.features == features) & (C.split == split)].iloc[0]


def test_all_cells_present():
    got = set(map(tuple, C[["features", "split"]].values))
    assert got == {
        ("esm2_embeddings", "random"), ("aa_composition", "random"),
        ("esm2_embeddings", "family"), ("aa_composition", "family"),
    }


def test_esm_beats_composition_on_both_splits():
    # Headline: the protein language model beats the simple baseline.
    for split in ("random", "family"):
        assert cell("esm2_embeddings", split)["mean_auc"] > \
               cell("aa_composition", split)["mean_auc"] + 0.1


def test_esm_is_strong():
    # ESM is well above chance on both splits.
    assert cell("esm2_embeddings", "random")["mean_auc"] > 0.88
    assert cell("esm2_embeddings", "family")["mean_auc"] > 0.82


def test_esm_transfers_to_new_families():
    # The transfer result: ESM drops only modestly on held-out families.
    drop = (cell("esm2_embeddings", "random")["mean_auc"]
            - cell("esm2_embeddings", "family")["mean_auc"])
    assert 0 <= drop < 0.12


def test_composition_is_weak_everywhere():
    for split in ("random", "family"):
        assert cell("aa_composition", split)["mean_auc"] < 0.8


def test_both_above_chance():
    assert (C["mean_auc"] > 0.55).all()


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t(); print(f"PASS {t.__name__}")
        except AssertionError:
            failed += 1; print(f"FAIL {t.__name__}"); traceback.print_exc()
    print(f"\n{len(tests)-failed}/{len(tests)} claim tests passed")
    raise SystemExit(1 if failed else 0)
