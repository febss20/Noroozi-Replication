"""Nested cross-validation untuk prosedur "coba semua kombinasi, pilih yang terbaik" (M7b).

Paper melaporkan kombinasi terbaik dari 112 kombinasi FS x classifier. Pemilihan
pemenang memakai hasil evaluasi yang sama, sehingga angka terbaik bias optimis.
Nested CV mengestimasi performa jujur dari seluruh prosedur pemilihan itu:

  loop luar  : 10-fold, urutan acak identik dengan P0/P1 (seed r)
  loop dalam : pada fold latih luar, setiap kandidat FS x classifier dievaluasi
               dengan protokol P1 (FS di dalam fold dalam, 10-fold, seed r)
  pemilihan  : kandidat dengan akurasi dalam tertinggi. Seri diputus oleh urutan
               kandidat yang tetap (urutan metode lalu classifier)
  evaluasi   : FS kandidat terpilih dijalankan pada fold latih luar, classifier
               dilatih, lalu diuji pada fold uji luar

Kandidat (opsi B): tanpa FS + 14 metode FS (semua kecuali GA dan wrapper NN) x 7 classifier = 105.
"""

from __future__ import annotations

from .classifiers import PAPER_CLASSIFIERS, make
from .p1 import ALL_METHODS, LazyFitness, run_repeat, select, strip_id, tag_rows
from .protocols import subset_data

CANDIDATE_METHODS = [m for m in ALL_METHODS if m not in ("GA", "NN")]


def outer_split(data, seed: int, fold: int, folds: int = 10):
    """Fold luar ke-fold dengan urutan acak yang sama dengan crossValidateModel.

    train_cv(…, rand) memakai Random secara berurutan, jadi pemanggilan untuk
    fold sebelumnya diulang agar status Random identik.
    """
    from weka.core.classes import Random

    tagged = tag_rows(data)
    rand = Random(seed)
    tagged.randomize(rand)
    tagged.stratify(folds)
    for f in range(fold):
        tagged.train_cv(folds, f, rand)
    train_t = tagged.train_cv(folds, fold, rand)
    test_t = tagged.test_cv(folds, fold)
    rows = [int(test_t.get_instance(j).get_value(0)) for j in range(test_t.num_instances)]
    return strip_id(train_t), strip_id(test_t), rows


def run_outer_fold(data, seed: int, fold: int, evo_cfg: dict, folds: int = 10, log=print) -> dict:
    train, test, rows = outer_split(data, seed, fold, folds)
    inner = run_repeat(train, seed, CANDIDATE_METHODS, evo_cfg, folds=folds, log=log)
    order = {(m, c): i for i, (m, c) in enumerate((m, c) for m in CANDIDATE_METHODS for c in PAPER_CLASSIFIERS)}
    scores = [(r["accuracy"], -order[(r["method"], r["classifier"])], r["method"], r["classifier"])
              for r in inner.metrics if r["averaging"] == "positive"]
    best_acc = max(s[0] for s in scores)
    ties = [s for s in scores if abs(s[0] - best_acc) < 1e-9]
    _, _, method, clf = max(scores)

    feats = select(method, train, evo_cfg, LazyFitness(train))
    tr, te = subset_data(train, feats), subset_data(test, feats)
    model = make(clf)
    model.build_classifier(tr)
    positive = te.class_attribute.index_of("sakit")
    preds = []
    for j in range(te.num_instances):
        inst = te.get_instance(j)
        dist = model.distribution_for_instance(inst)
        preds.append({"seed": seed, "outer_fold": fold, "row": rows[j],
                      "actual": int(inst.get_value(inst.class_index)),
                      "predicted": int(dist.argmax()), "prob_sakit": float(dist[positive])})
    inner_scores = [{"seed": seed, "outer_fold": fold, "method": r["method"], "classifier": r["classifier"],
                     "inner_accuracy": r["accuracy"]} for r in inner.metrics if r["averaging"] == "positive"]
    return {"selection": {"seed": seed, "outer_fold": fold, "method": method, "classifier": clf,
                          "inner_accuracy": best_acc, "n_seri": len(ties), "n_fitur": len(feats),
                          "fitur": " ".join(feats)},
            "predictions": preds, "inner_scores": inner_scores}
