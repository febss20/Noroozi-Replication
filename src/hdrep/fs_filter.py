"""Lima metode filter feature selection ([P] hal. 6).

Implementasi memakai evaluator Weka 3.9.7:
  CFS                     CfsSubsetEval + BestFirst (search: ASUMSI A3)
  Information Gain        InfoGainAttributeEval + Ranker
  Gain Ratio              GainRatioAttributeEval + Ranker
  Relief                  ReliefFAttributeEval + Ranker (paper menulis "Relief", Weka menyediakan ReliefF)
  Symmetrical Uncertainty SymmetricalUncertAttributeEval + Ranker

Aturan seleksi metode ranker:
  threshold 0 : ambil fitur dengan merit > 0. Untuk Information Gain aturan ini
                FAKTA ("features that receive positive information gain", [P] hal. 6).
                Untuk metode lain ini ASUMSI A4.
  top-k       : ambil k fitur teratas, k = jumlah fitur menurut paper (varian A4).
"""

from __future__ import annotations

from dataclasses import dataclass, field

RANKER_EVALUATORS = {
    "InfoGain": "weka.attributeSelection.InfoGainAttributeEval",
    "GainRatio": "weka.attributeSelection.GainRatioAttributeEval",
    "Relief": "weka.attributeSelection.ReliefFAttributeEval",
    "SymmetricalUncertainty": "weka.attributeSelection.SymmetricalUncertAttributeEval",
}
# Eksploratif, bukan metode paper: dipakai untuk menguji dugaan bahwa "CFS" di paper
# sebenarnya pemeringkatan univariat (lihat README bagian M3).
EXPLORATORY_EVALUATORS = {
    "Correlation": "weka.attributeSelection.CorrelationAttributeEval",
}
CFS_EVALUATOR = "weka.attributeSelection.CfsSubsetEval"
CFS_SEARCHES = {
    "BestFirst": ("weka.attributeSelection.BestFirst", None),
    "GreedyStepwise": ("weka.attributeSelection.GreedyStepwise", None),
}


@dataclass
class Selection:
    method: str
    variant: str
    features: list[str]
    merits: dict[str, float] = field(default_factory=dict)
    setup: str = ""


def _feature_names(data) -> list[str]:
    return [data.attribute(i).name for i in range(data.num_attributes) if i != data.class_index]


def run_attribute_selection(data, evaluator, search):
    """Menjalankan AttributeSelection dengan evaluator dan search yang diberikan.

    Di python-weka-wrapper3, evaluator() dan search() adalah method, bukan
    property. Assignment (attsel.evaluator = ...) tidak memanggil setter Java
    dan Weka diam-diam memakai default CfsSubsetEval + GreedyStepwise.
    Fungsi ini memanggil setter lalu memverifikasi kelas yang terpasang.
    """
    from weka.attribute_selection import AttributeSelection

    attsel = AttributeSelection()
    attsel.evaluator(evaluator)
    attsel.search(search)
    attsel.select_attributes(data)
    text = attsel.results_string
    for classname, marker in _MARKERS.items():
        if classname in (evaluator.classname, search.classname):
            assert marker in text, f"Weka tidak memakai {classname}. Ringkasan hasil:\n{text}"
    return attsel, text


# Penanda di results_string Weka untuk memastikan evaluator dan search benar-benar dipakai
_MARKERS = {
    "weka.attributeSelection.CfsSubsetEval": "CFS Subset Evaluator",
    "weka.attributeSelection.WrapperSubsetEval": "Wrapper Subset Evaluator",
    "weka.attributeSelection.BestFirst": "Best first",
    "weka.attributeSelection.GreedyStepwise": "Greedy Stepwise",
}


def cfs(data, search_name: str = "BestFirst") -> Selection:
    from weka.attribute_selection import ASEvaluation, ASSearch

    classname, opts = CFS_SEARCHES[search_name]
    evaluator = ASEvaluation(classname=CFS_EVALUATOR)
    search = ASSearch(classname=classname, options=opts)
    attsel, text = run_attribute_selection(data, evaluator, search)
    selected = [data.attribute(int(i)).name for i in attsel.selected_attributes if int(i) != data.class_index]
    sel = Selection("CFS", search_name, selected, setup=f"{evaluator.to_commandline()} | {search.to_commandline()}")
    sel.merits = {"results_string": text}
    return sel


def rank(data, method: str) -> tuple[list[tuple[str, float]], str]:
    """Merit semua fitur, diurutkan dari tertinggi.

    Evaluator dibangun pada data lalu evaluateAttribute(i) dipanggil untuk tiap
    fitur. Cara ini setara dengan Ranker tanpa threshold dan membuat aturan
    seleksi (threshold atau top-k) eksplisit di Python.
    """
    from weka.attribute_selection import ASEvaluation

    evaluator = ASEvaluation(classname={**RANKER_EVALUATORS, **EXPLORATORY_EVALUATORS}[method])
    evaluator.build_evaluator(data)
    ranking = [(data.attribute(i).name, float(evaluator.jobject.evaluateAttribute(i)))
               for i in range(data.num_attributes) if i != data.class_index]
    ranking.sort(key=lambda t: t[1], reverse=True)
    return ranking, f"{evaluator.to_commandline()} | evaluateAttribute per fitur"


def ranker_selection(data, method: str, rule: str, k: int | None = None) -> Selection:
    ranking, setup = rank(data, method)
    if rule == "threshold0":
        selected = [name for name, merit in ranking if merit > 0]
    elif rule == "topk":
        selected = [name for name, _ in ranking[:k]]
    else:
        raise ValueError(rule)
    order = _feature_names(data)
    selected = sorted(selected, key=order.index)
    variant = "threshold 0" if rule == "threshold0" else f"top-{k}"
    return Selection(method, variant, selected, merits=dict(ranking), setup=setup)


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0
