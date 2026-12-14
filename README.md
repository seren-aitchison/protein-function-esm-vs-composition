# Protein Function from Language-Model Embeddings: ESM-2 vs Composition

[![Reproduce pipeline](https://github.com/seren-aitchison/protein-function-esm-vs-composition/actions/workflows/reproduce.yml/badge.svg)](https://github.com/seren-aitchison/protein-function-esm-vs-composition/actions/workflows/reproduce.yml)

Do **protein language-model embeddings** actually capture function, or just surface composition — and does that hold for protein families the model has never seen? This repository classifies **enzyme vs non-enzyme** on **6,000 real human Swiss-Prot proteins**, comparing ESM-2 embeddings against a plain amino-acid-composition baseline, under a random split and a **Pfam-family-held-out** split.

The family split is the protein-world analogue of the scaffold split used in the hERG studies ([`herg-qsar-scaffold-split`](https://github.com/seren-aitchison/herg-qsar-scaffold-split)): whole families are held out, so the test set is "new biology" the model never trained on.

## Scientific Focus & Key Takeaways

Logistic-regression classifiers on each feature set, averaged over five seeds:

| Features | Split | AUC | Accuracy |
| :--- | :--- | :--- | :--- |
| **ESM-2 embeddings** | Random | **0.946** | 0.880 |
| AA composition | Random | 0.731 | 0.681 |
| **ESM-2 embeddings** | Family held-out | **0.906** | 0.832 |
| AA composition | Family held-out | 0.715 | 0.664 |

![ESM-2 vs composition AUC](results/esm_vs_composition_auc.png)

**The findings:**

1. **The language model captures real functional signal.** ESM-2 embeddings reach 0.95 AUC for enzyme classification; amino-acid composition manages only 0.73. The difference is not surface statistics — it is structure and function encoded by pre-training on hundreds of millions of sequences.
2. **ESM-2 transfers to unseen families.** On whole Pfam families held out of training, ESM-2 drops only modestly (0.946 → 0.906 AUC). It recognises enzyme function in families it has never been trained on for this task — exactly what a useful representation should do.
3. **The baseline was weak everywhere, so it had little to lose.** Composition barely changes between splits (0.731 → 0.715), because it never learned family-specific structure in the first place.

**This is the deliberate counterpoint to [`herg-gnn-vs-fingerprints`](https://github.com/seren-aitchison/herg-gnn-vs-fingerprints).** There, a graph neural network *lost* to a simple fingerprint baseline on a small, noisy dataset — sophistication did not pay. Here, a representation pre-trained on an enormous corpus *wins decisively* and generalises to new families. The lesson is not "complex models are good" or "simple models are good"; it is that **the right tool depends on the problem and the data, and you decide by measuring both.**

## Pipeline Modules

| Script | Role |
| :--- | :--- |
| `scripts/00_fetch_and_embed.py` | **Provenance only (not run in CI).** Pulls the balanced Swiss-Prot dataset from UniProt and computes ESM-2 embeddings; writes the committed artifacts. |
| `scripts/01_classify_esm_vs_composition.py` | Trains classifiers on both feature sets, under random and family-held-out splits, over five seeds; writes the metrics table. |
| `scripts/02_plot_metrics.py` | Draws the AUC comparison. |
| `scripts/run_all.py` | Runs the pipeline from the committed embeddings. |

## Methodological Safeguards & Caveats

* **Family-disjoint evaluation.** In the family split no Pfam family appears in both train and test (asserted in code), so the held-out score reflects genuinely new families.
* **Balanced classes.** The dataset is 50/50 enzyme/non-enzyme, so AUC and accuracy are directly interpretable and chance is 0.5.
* **Same classifier for both features.** Both feature sets use identical, lightly-regularised logistic regression with standardisation, so the comparison isolates the representation, not the model.
* **Averaged over seeds.** Every number is a mean over five seeds with its standard deviation reported.
* **Embedding choice.** ESM-2 8M (`esm2_t6_8M_UR50D`), mean-pooled over the first 512 residues — the smallest ESM-2, chosen for reproducibility. A larger model would likely raise the absolute numbers but not change the conclusion.
* **Scope.** One organism (human), one task (enzyme vs non-enzyme), one baseline. The transfer result is specific to this setting; the method is general.

## Reproducibility

```
pip install -r requirements.txt
python scripts/run_all.py
```

CI reproduces every result from the **committed embeddings** (`data/esm_embeddings.npy`), so it needs only the scientific-Python stack — no model download. To rebuild the embeddings from scratch, install `requirements-embed.txt` (torch, fair-esm, requests) and run `scripts/00_fetch_and_embed.py`. All seeds are fixed.

## Tests

`tests/test_claims.py` asserts the findings: all four feature×split cells present, ESM-2 beating composition by a wide margin on both splits, ESM-2 transferring to held-out families with only a modest drop, and the baseline staying weak. Run with `python tests/test_claims.py` or `pytest tests/`.

## Data & caveats

* **Data: real.** Reviewed human proteins from UniProt/Swiss-Prot, labelled enzyme (has an EC number) vs non-enzyme, grouped by Pfam family. The query lives in `scripts/00_fetch_and_embed.py`; the committed artifacts are the mean-pooled ESM-2 embeddings, amino-acid composition, and per-protein metadata (accession, label, family, length).
* UniProt data is released under CC BY 4.0 and remains under that licence. ESM-2 is from Lin et al., *Science* (2023); the model weights are Meta's, under their own licence.

## Licence

Code is released under the [MIT Licence](LICENSE). To cite this repository, use [`CITATION.cff`](CITATION.cff).

UniProt data (CC BY 4.0) and the ESM-2 model weights remain under their respective licences and are not covered by this licence.
