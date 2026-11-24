"""M0: memeriksa lingkungan replikasi.

Kriteria selesai (Rencana bagian 7): JVM berjalan, versi Weka tercatat,
J48 berhasil dilatih pada data contoh, AttributeSelectedClassifier tersedia,
dan seluruh kelas pada tabel pemetaan dapat dibuat.
Hasil ditulis ke results/logs/m0_env.json.
"""

import json
import platform
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hdrep import ROOT  # noqa: E402
from hdrep.jvm import java_version, weka_jvm, weka_version  # noqa: E402

CLASSIFIERS = [
    "weka.classifiers.bayes.BayesNet",
    "weka.classifiers.bayes.NaiveBayes",
    "weka.classifiers.functions.MultilayerPerceptron",
    "weka.classifiers.functions.SMO",
    "weka.classifiers.meta.LogitBoost",
    "weka.classifiers.trees.J48",
    "weka.classifiers.trees.RandomForest",
    "weka.classifiers.lazy.IBk",
    "weka.classifiers.functions.Logistic",
    "weka.classifiers.meta.AttributeSelectedClassifier",
]
EVALUATORS = [
    "weka.attributeSelection.CfsSubsetEval",
    "weka.attributeSelection.InfoGainAttributeEval",
    "weka.attributeSelection.GainRatioAttributeEval",
    "weka.attributeSelection.ReliefFAttributeEval",
    "weka.attributeSelection.SymmetricalUncertAttributeEval",
    "weka.attributeSelection.WrapperSubsetEval",
]
SEARCHES = [
    "weka.attributeSelection.Ranker",
    "weka.attributeSelection.BestFirst",
    "weka.attributeSelection.GreedyStepwise",
]
PACKAGES = ["python-weka-wrapper3", "JPype1", "niapy", "mlxtend", "scikit-learn",
            "scipy", "statsmodels", "numpy", "pandas", "matplotlib", "PyYAML", "pytest"]


def iris_arff(path: Path) -> None:
    """Data contoh offline dari scikit-learn, ditulis sebagai ARFF."""
    from sklearn.datasets import load_iris

    iris = load_iris()
    names = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    lines = ["@relation iris", ""]
    lines += [f"@attribute {n} numeric" for n in names]
    lines.append("@attribute class {" + ",".join(iris.target_names) + "}")
    lines += ["", "@data"]
    for row, t in zip(iris.data, iris.target):
        lines.append(",".join(str(v) for v in row) + "," + iris.target_names[t])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: version(p) for p in PACKAGES},
    }
    from niapy.algorithms.basic import ArtificialBeeColonyAlgorithm, GeneticAlgorithm, ParticleSwarmOptimization

    report["niapy_algorithms"] = [c.__name__ for c in
                                  (GeneticAlgorithm, ParticleSwarmOptimization, ArtificialBeeColonyAlgorithm)]

    with weka_jvm():
        from weka.attribute_selection import ASEvaluation, ASSearch
        from weka.classifiers import Classifier, Evaluation
        from weka.core.classes import Random
        from weka.core.converters import Loader

        report["java"] = java_version()
        report["weka"] = weka_version()

        created = {}
        for name in CLASSIFIERS:
            created[name] = Classifier(classname=name).classname == name
        for name in EVALUATORS:
            created[name] = ASEvaluation(classname=name).classname == name
        for name in SEARCHES:
            created[name] = ASSearch(classname=name).classname == name
        report["classes_created"] = created

        with tempfile.TemporaryDirectory() as tmp:
            arff = Path(tmp) / "iris.arff"
            iris_arff(arff)
            data = Loader(classname="weka.core.converters.ArffLoader").load_file(str(arff))
            data.class_is_last()
            j48 = Classifier(classname="weka.classifiers.trees.J48")
            evl = Evaluation(data)
            evl.crossvalidate_model(j48, data, 10, Random(1))
            report["j48_iris_10fold"] = {"instances": int(data.num_instances),
                                         "percent_correct": round(evl.percent_correct, 4)}

    ok = all(report["classes_created"].values()) and report["weka"].startswith("3.9.7")
    report["m0_passed"] = ok
    out = ROOT / "results" / "logs" / "m0_env.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
