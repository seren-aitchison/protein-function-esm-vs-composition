"""Rebuild the dataset and ESM-2 embeddings from scratch (provenance step).

NOT run in CI: it downloads the ESM-2 model weights and queries UniProt, then
writes the committed artifacts (data/esm_embeddings.npy, esm_composition.npy,
esm_metadata.csv). CI reproduces the results from those committed files, so the
study does not depend on the model download or the live API.

Requires the extra dependencies in requirements-embed.txt (torch, fair-esm,
requests). Run it to refresh the dataset against a newer UniProt release.

Dataset : reviewed (Swiss-Prot) human proteins with a Pfam annotation,
          length 30-1022, balanced 1:1 enzyme (has an EC number) vs non-enzyme.
Features: mean-pooled ESM-2 (esm2_t6_8M_UR50D) representations over the first
          512 residues, and 20-dim amino-acid composition.
"""
from pathlib import Path
import csv
import time
import numpy as np

SEED = 42
N_PER_CLASS = 3000
TRUNC = 512
ROOT = Path(__file__).resolve().parents[1]
AAS = "ACDEFGHIKLMNPQRSTVWY"


def fetch_uniprot():
    import requests
    sess = requests.Session()
    url = "https://rest.uniprot.org/uniprotkb/search"
    params = {
        "query": "reviewed:true AND organism_id:9606",
        "fields": "accession,ec,xref_pfam,length,sequence",
        "format": "tsv", "size": 500,
    }
    rows, r = [], sess.get(url, params=params, timeout=90)
    while True:
        rows += r.text.splitlines()[1:]
        nxt = r.links.get("next", {}).get("url")
        if not nxt or len(rows) >= 20000:
            break
        r = sess.get(nxt, timeout=90)
        time.sleep(0.1)
    recs = []
    for ln in rows:
        f = ln.split("\t")
        if len(f) < 5:
            continue
        acc, ec, pfam, length, seq = f[:5]
        if not seq or not pfam.strip():
            continue
        L = int(length) if length.isdigit() else len(seq)
        if L < 30 or L > 1022:
            continue
        fam = pfam.split(";")[0].strip()
        if fam:
            recs.append({"accession": acc, "enzyme": int(bool(ec.strip())),
                         "family": fam, "sequence": seq, "length": L})
    return recs


def main():
    import torch
    import esm
    rng = np.random.default_rng(SEED)
    recs = fetch_uniprot()
    enz = [r for r in recs if r["enzyme"] == 1]
    non = [r for r in recs if r["enzyme"] == 0]
    rng.shuffle(enz); rng.shuffle(non)
    data = enz[:N_PER_CLASS] + non[:N_PER_CLASS]
    rng.shuffle(data)
    print(f"Balanced set: {len(data)} proteins, "
          f"{len(set(d['family'] for d in data))} families")

    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model.eval()
    bc = alphabet.get_batch_converter()
    torch.set_num_threads(8)
    emb = np.zeros((len(data), 320), dtype=np.float32)
    comp = np.zeros((len(data), 20), dtype=np.float32)
    B = 16
    t0 = time.time()
    for i in range(0, len(data), B):
        chunk = data[i:i + B]
        _, _, toks = bc([(d["accession"], d["sequence"][:TRUNC]) for d in chunk])
        with torch.no_grad():
            out = model(toks, repr_layers=[6])["representations"][6]
        mask = (toks != alphabet.padding_idx).unsqueeze(-1).float()
        emb[i:i + len(chunk)] = ((out * mask).sum(1) / mask.sum(1)).numpy()
        for j, d in enumerate(chunk):
            s = d["sequence"][:TRUNC]
            for k, a in enumerate(AAS):
                comp[i + j, k] = s.count(a) / len(s)
        if i % (B * 20) == 0:
            print(f"  {i}/{len(data)} [{time.time()-t0:.0f}s]")

    (ROOT / "data").mkdir(exist_ok=True)
    np.save(ROOT / "data" / "esm_embeddings.npy", emb)
    np.save(ROOT / "data" / "esm_composition.npy", comp)
    with open(ROOT / "data" / "esm_metadata.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["accession", "enzyme", "family", "length"])
        for d in data:
            w.writerow([d["accession"], d["enzyme"], d["family"], d["length"]])
    print(f"Wrote embeddings {emb.shape} and metadata")


if __name__ == "__main__":
    main()
