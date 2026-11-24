"""M9 langkah 2: tabel rangkuman sensitivitas asumsi A1 sampai A12.

Isi tabel merangkum hasil yang sudah dihitung di M1 sampai M9. Setiap baris
menyebut berkas bukti. Keluaran: results/tables/m9_assumptions.csv
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ROWS = [
    ("A1", "Target num > 0 = sakit", "M1", "Satu aturan diuji, hasil 160/137 sama persis dengan paper",
     "Tidak ada. Aturan terkonfirmasi oleh distribusi kelas", "results/logs/m1_data.json"),
    ("A2", "Encoding numerik (varian nominal)", "M2, M3, M4, M9",
     "SVM tanpa FS seed 1: 82,83 numerik vs 83,84 nominal. Gain Ratio hanya cocok dengan paper pada nominal, IG/SU hanya pada numerik. SVM + CFS/IG paper (P0): +0,64 numerik vs +0,47 nominal",
     "Mengubah identitas subset, tidak mengubah kesimpulan. Tidak ada varian yang mencapai 85,5",
     "results/tables/m2_baseline_runs.csv, m3_filter_subsets.csv, m9_svm_summary.csv"),
    ("A3", "Search BestFirst (varian GreedyStepwise)", "M3, M4",
     "CFS: 7 fitur di kedua search. Wrapper: jumlah fitur berubah (Decision Tree 5 vs 2), Jaccard antar varian 0,364 sampai 0,775",
     "Besar untuk subset wrapper, sehingga subset wrapper paper tidak bisa direkonstruksi", "results/tables/m4_wrapper_subsets.csv"),
    ("A4", "Ranker threshold 0 (varian top-k)", "M3",
     "IG dan SU sama persis dengan paper pada threshold 0 numerik. Relief sama persis hanya pada top-12. Gain Ratio pada nominal",
     "Hanya identitas subset filter", "results/tables/m3_filter_subsets.csv"),
    ("A5", "Forward/backward = wrapper Logistic + GreedyStepwise (varian stepwise AIC)", "M4",
     "Forward/backward wrapper Logistic: 4 dan 10 fitur. Stepwise AIC: 11 dan 10 fitur. Paper: 5 dan 4. Backward selalu berhenti di 10 sampai 11 fitur pada semua varian",
     "Subset backward 4 fitur di paper tidak terulang di varian mana pun", "results/tables/m4_wrapper_subsets.csv"),
    ("A6", "KNN k = 1, inner fold 5 (varian k = 5, 7 dan inner fold 10)", "M4",
     "KNN memilih 3 sampai 12 fitur. Jaccard terhadap paper maksimum 0,462",
     "Subset wrapper sensitif, kesimpulan tidak berubah", "results/tables/m4_wrapper_subsets.csv"),
    ("A7", "Fitness evolusioner = akurasi (varian precision)", "M5",
     "Fitness precision menaikkan precision (87,30 sampai 88,19) dengan akurasi lebih rendah. Subset ABC paper rendah pada keduanya (akurasi 75,76, precision 78,26)",
     "Ketidakkonsistenan subset ABC paper bertahan pada kedua fitness", "results/tables/m5_evolutionary_runs.csv, m5_paper_subsets_fitness.csv"),
    ("A8", "Populasi 20, iterasi 50, 5 seed (varian populasi 40, iterasi 100)", "M5",
     "Rata-rata akurasi 84,92 sampai 85,52. Jaccard terhadap paper 0,28 sampai 0,57",
     "Tidak ada konfigurasi yang mereproduksi subset paper", "results/tables/m5_evolutionary_runs.csv"),
    ("A9", "Default Weka 3.9.7 (varian RF 10/500 pohon, normalisasi SMO, 7 varian kernel dan C SMO)", "M2, M9",
     "RF 10 pohon -2 poin akurasi. Normalisasi SMO tidak mengubah apa pun. SVM + CFS/IG paper: 0 dari 140 run (7 varian x 2 encoding x 10 seed) mencapai 85,5, maksimum 85,19, kenaikan rata-rata maksimum +1,38 (kernel polinomial E2 dengan baseline lemah 80,94), p Holm minimum 0,082",
     "Klaim utama tidak tercapai pada konfigurasi SVM mana pun yang diuji", "results/tables/m2_sensitivity_a9.csv, m9_svm_summary.csv"),
    ("A10", "Metrik untuk kelas sakit (varian weighted average)", "M2, M9",
     "Kelas sakit: 2 dari 7 nilai Tabel 6 paper dalam rentang 10 seed. Weighted: 4 dari 7 (sensitivity, F-measure, ROC, PRC). Akurasi tidak terpengaruh. Specificity weighted makin jauh (80,41 vs paper 91,2)",
     "Tidak ada satu cara rata-rata yang membuat semua angka paper cocok. Klaim akurasi tidak terpengaruh",
     "results/tables/m6_runs_paper.csv"),
    ("A11", "Seed CV 1 (varian seed 1 sampai 10)", "M2, M6",
     "Akurasi SVM tanpa FS 82,83 sampai 84,18 (247/297 = angka paper pada 5 dari 10 seed). Random Forest 81,14 sampai 85,52",
     "Variasi seed lebih besar dari klaim kenaikan paper", "results/tables/m2_baseline_runs.csv"),
    ("A12", "P1 dengan 10 ulangan (wrapper NN 3 ulangan)", "M7, M8",
     "Bias P0 - P1 wrapper NN diestimasi dari 3 seed (+1,54). Uji klaim PRC Bayes Net + NN di P1 hanya 3 seed (p minimum 0,25)",
     "Estimasi NN kurang presisi, kesimpulan umum tidak bergantung padanya", "results/tables/m7_p0_vs_p1.csv, m8_claim_tests.csv"),
]


def main() -> int:
    df = pd.DataFrame(ROWS, columns=["kode", "asumsi", "diuji_di", "rentang_hasil", "dampak_ke_kesimpulan", "bukti"])
    df.to_csv(ROOT / "results" / "tables" / "m9_assumptions.csv", index=False)
    print(df[["kode", "diuji_di"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
