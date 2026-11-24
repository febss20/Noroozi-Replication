# Replikasi Noroozi dkk. (2023)

Replikasi *Analyzing the impact of feature selection methods on machine learning algorithms for heart disease prediction* (Scientific Reports 13:22588).

## Status milestone

| # | Milestone | Status | Bukti |
|---|---|---|---|
| M0 | Lingkungan | Selesai | `results/logs/m0_env.json` |
| M1 | Data | Selesai | `results/logs/m1_data.json`, `tests/test_data.py` |
| M2 | Baseline P0 (7 classifier tanpa FS) | Selesai | `results/tables/m2_*.csv`, `results/logs/m2_baseline.json` |
| M3 | Filter (5 metode) | Selesai | `results/tables/m3_*.csv`, `results/subsets/m3_filter.yaml` |
| M4 | Wrapper (8 metode) | Selesai | `results/tables/m4_wrapper_subsets.csv`, `results/subsets/m4_wrapper.yaml` |
| M5 | Evolusioner (GA, PSO, ABC) | Selesai | `results/tables/m5_*.csv`, `results/subsets/m5_evolutionary.yaml` |
| M6 | Grid P0 (16 metode × 7 classifier × 10 seed) | Selesai | `results/tables/m6_*.csv`, `results/figures/m6_*.png` |
| M7 | Protokol P1 (FS di dalam fold, 10 ulangan) | Selesai | `results/tables/m7_*.csv`, `results/figures/m7_*.png` |
| M7b | Nested CV (105 kandidat, 3 seed) | Selesai | `results/tables/m7b_*.csv`, `results/tables/nested/`, `results/figures/g8_nested_cv.png` |
| M8 | Uji statistik | Selesai | `results/tables/m8_*.csv` |
| M9 | Sensitivitas asumsi A1 sampai A12 | Selesai | `results/tables/m9_*.csv` |
| M10 | Laporan (format MLRC dan format BAB) | Selesai | `../Laporan_Replikasi_Noroozi_2023.{md,docx,pdf}`, `../Laporan_Replikasi_Noroozi_2023_BAB.{md,docx,pdf}`, `results/figures/g*.png` |

## Menjalankan

Pastikan Java 11 atau lebih baru terpasang (diuji dengan OpenJDK 21). Lalu jalankan dari folder ini:

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install --upgrade pip setuptools wheel
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python scripts/00_check_env.py
```

```bash
.venv/bin/python scripts/01_data.py
```

```bash
.venv/bin/python scripts/02_baseline.py
```

```bash
.venv/bin/python scripts/03_filter.py
```

```bash
.venv/bin/python scripts/04_wrapper.py
```

```bash
.venv/bin/python scripts/05a_fitness_table.py
```

```bash
.venv/bin/python scripts/05_evolutionary.py
```

```bash
.venv/bin/python scripts/06_grid_p0.py paper
```

```bash
.venv/bin/python scripts/06_grid_p0.py replikasi
```

```bash
.venv/bin/python scripts/06b_report_p0.py
```

Protokol P1 (13 job, sekitar 45 menit dengan 4 proses paralel):

```bash
(printf "1 nn\n2 nn\n3 nn\n"; seq 1 10 | sed 's/$/ utama/') | xargs -P 4 -L 1 sh -c '.venv/bin/python scripts/07_p1.py $0 $1'
```

```bash
.venv/bin/python scripts/07b_report_p1.py
```

Nested CV (30 job, satu per fold luar, sekitar 45 menit dengan 4 proses paralel):

```bash
(for s in 1 2 3; do for f in 0 1 2 3 4 5 6 7 8 9; do echo "$s $f"; done; done) | xargs -P 4 -L 1 sh -c '.venv/bin/python scripts/07c_nested.py $0 $1 > results/logs/m7b_s$0_f$1.log'
```

```bash
.venv/bin/python scripts/07d_report_nested.py
```

```bash
.venv/bin/python scripts/08a_5x2cv.py
```

```bash
.venv/bin/python scripts/08_stats.py
```

```bash
.venv/bin/python scripts/09_sensitivity_svm.py
```

```bash
.venv/bin/python scripts/09b_assumptions.py
```

Gambar laporan dan laporan DOCX/PDF (`11_laporan_docx.py` memakai Python sistem dengan `python-docx`, serta `pandoc`, LibreOffice, dan `poppler-utils`):

```bash
.venv/bin/python scripts/10_figures.py
```

```bash
python3 scripts/11_laporan_docx.py
```

Versi format BAB (abstrak, BAB I sampai V, daftar tabel dan gambar, nomor halaman romawi untuk bagian awal):

```bash
python3 scripts/11_laporan_docx.py --bab
```

```bash
.venv/bin/python -m pytest -q tests
```

Virtual environment diperlukan. Di Ubuntu/Debian, `setuptools` bawaan sistem gagal membangun `python-weka-wrapper3` dengan galat `AttributeError: install_layout`.

## Demo

Notebook `demo/Demo_Replikasi.ipynb` menjalankan enam langkah demo dalam sekitar 1 menit dan mencocokkan setiap hasil dengan tabel di `results/tables/`. Panduan persiapan laptop untuk Linux, macOS, dan Windows, cara menjalankan, serta solusi masalah yang sudah diketahui ada di [`demo/README.md`](demo/README.md).

## Hasil M0: lingkungan

* Python 3.13.18, OpenJDK 21.0.12.1, python-weka-wrapper3 0.3.3 yang membawa **Weka 3.9.7**.
* Ke-19 kelas Weka pada tabel pemetaan rencana berhasil dibuat, termasuk `AttributeSelectedClassifier` untuk protokol P1.
* `niapy` 2.7.1 menyediakan `GeneticAlgorithm`, `ParticleSwarmOptimization`, dan `ArtificialBeeColonyAlgorithm`.
* Uji asap: J48 dengan 10-fold CV (seed 1) pada iris mencapai 96,0%.
* Paper memakai Weka 3.3.4, MATLAB 2019b, dan R 3.4.0. Versi tersebut tidak dipakai di sini, sehingga perbedaan default algoritma menjadi salah satu sumber selisih.

## Hasil M1: data

| Pemeriksaan | Paper (FAKTA) | Replikasi |
|---|---|---|
| Jumlah record mentah | 303 | 303 |
| Record dengan missing value | 6 | 6 (`ca` 4, `thal` 2) |
| Record setelah dibersihkan | 297 | 297 |
| Sehat / sakit | 160 / 137 | 160 / 137 |

* Sumber: UCI `processed.cleveland.data` (file langsung dan isi `heart+disease.zip`) serta mirror GitHub `lanpa/tensorboardX`. Ketiganya identik dengan SHA-256 `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`.
* Aturan target `num > 0 = sakit` (ASUMSI A1) menghasilkan tepat 160/137. Distribusi `num` setelah dibersihkan: 0 = 160, 1 = 54, 2 = 35, 3 = 35, 4 = 13.
* Sitasi dataset: Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

### Berkas data

| Berkas | Isi |
|---|---|
| `data/raw/processed.cleveland.data` | File mentah UCI (+ `.sha256`) |
| `data/processed/cleveland_297.csv` | 297 baris, 13 fitur, `num` asli, `target` biner |
| `data/processed/cleveland_297_numeric.arff` | Semua fitur numerik (ASUMSI A2, varian utama) |
| `data/processed/cleveland_297_nominal.arff` | `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `thal` nominal (varian sensitivitas A2) |

## Hasil M2: baseline tanpa feature selection (protokol P0)

Konfigurasi utama: encoding numerik (A2), 10-fold CV `crossValidateModel` seed 1 (A11), default Weka 3.9.7 (A9), metrik untuk kelas sakit (A10). Satu instance setara 0,337 poin persen. Opsi lengkap tiap classifier tercatat di `results/logs/m2_baseline.json`.

### Tabel utama (seed 1, kelas sakit, %)

| Classifier | Accuracy | Precision | Sensitivity | Specificity | F-measure | ROC area | PRC area |
|---|---|---|---|---|---|---|---|
| Bayes Net | 82,83 | 83,08 | 78,83 | 86,25 | 80,90 | **90,83** | **90,01** |
| Naive Bayes | 83,50 | 84,38 | 78,83 | 87,50 | 81,51 | 89,51 | 88,14 |
| MLP | 80,13 | 79,10 | 77,37 | 82,50 | 78,23 | 86,39 | 83,26 |
| SVM (SMO) | 82,83 | 83,08 | 78,83 | 86,25 | 80,90 | 82,54 | 75,26 |
| LogitBoost | 82,83 | 82,09 | 80,29 | 85,00 | 81,18 | 89,16 | 87,44 |
| J48 | 77,78 | 77,10 | 73,72 | 81,25 | 75,37 | 76,49 | 69,43 |
| Random Forest | **85,52** | **86,72** | **81,02** | **89,38** | **83,77** | 90,63 | 89,35 |

Versi weighted average dan encoding nominal ada di `results/tables/m2_baseline_runs.csv`.

### Pembanding nilai baseline paper

Nilai paper adalah FAKTA dari teks hasil ([P] hal. 9) dan Tabel 6 ([P] hal. 11).

| Metrik, classifier | Paper | Replikasi seed 1 (sakit) | Rentang seed 1 sampai 10 (sakit) | Replikasi seed 1 (weighted) |
|---|---|---|---|---|
| Accuracy, SVM | 83,165 | 82,83 | 82,8 sampai 84,2 | 82,83 |
| Specificity, SVM | 89,4 | 86,25 | 86,2 sampai 88,8 | 82,25 |
| Precision, SVM | 86 | 83,08 | 83,1 sampai 85,6 | 82,84 |
| Accuracy, Bayes Net | 81,3 / 83,0 / 83,2 | 82,83 | 82,2 sampai 83,5 | 82,83 |
| F-measure, Bayes Net | 81,3 | 80,90 | 80,0 sampai 81,6 | 82,79 |
| ROC area, Bayes Net | 90,3 | 90,83 | 90,1 sampai 90,8 | 90,83 |
| PRC area, Bayes Net | 90 | 90,01 | 89,0 sampai 90,2 | 90,71 |
| Sensitivity, MLP | 81 | 77,37 | 73,0 sampai 78,8 | 80,13 |

### Temuan M2

1. **Akurasi SVM paper tereplikasi.** 83,165% sama dengan 247/297 instance benar. Replikasi menghasilkan tepat 247 benar pada 5 dari 10 seed (3, 4, 7, 9, 10), dan 246 sampai 250 pada seed lainnya.
2. **Bayes Net paling dekat dengan paper.** ROC area, PRC area, dan F-measure berada dalam 0,6 poin dari nilai paper. Akurasinya (82,83) berada di antara tiga angka paper yang saling tidak konsisten (81,3, 83,0, dan 83,2).
3. **Specificity dan precision SVM paper tidak tercapai.** Nilai paper (89,4 dan 86) berada di atas nilai maksimum replikasi pada 10 seed (88,8 dan 85,6). Nilai paper juga tetap tidak tercapai dengan varian standardisasi dan tanpa normalisasi SMO (maksimum specificity 88,75 dan precision 85,60, `results/tables/m2_sensitivity_a9_runs.csv`). Penyebab yang mungkin: implementasi SVM paper di R 3.4.0 dengan pengaturan yang tidak dilaporkan. Ini dugaan, belum terbukti.
4. **Sensitivity MLP paper (81) di luar rentang kelas sakit** (73,0 sampai 78,8), tetapi dekat dengan versi weighted (80,13). Pemilihan rata-rata kelas sakit vs weighted (A10) belum bisa diputuskan dari satu metrik ini. Kelas sakit cocok untuk Bayes Net, weighted cocok untuk MLP.
5. **Variasi seed lebih besar dari klaim perbaikan paper.** Akurasi Random Forest tanpa FS berkisar 81,14 sampai 85,52 (rata-rata 82,96 ± 1,19) hanya karena pembagian fold berbeda. Rentang 4,4 poin ini lebih lebar dari kenaikan terbaik yang diklaim paper (+2,3 poin, SVM + CFS). Pada seed 1, Random Forest tanpa FS (85,52) sudah setara dengan hasil terbaik paper setelah FS (85,5). Temuan ini mendukung kritik review bagian 9.2 soal tidak adanya ukuran variasi.
6. **Model terbaik per metrik berbeda dari paper.** Pada seed 1, Random Forest unggul di lima metrik dan Bayes Net di ROC dan PRC area. Paper menyebut SVM, Bayes Net, dan MLP sebagai yang terbaik sebelum FS. Kesesuaian hanya terjadi pada ROC dan PRC area (Bayes Net).

### Sensitivitas hyperparameter A9 (10 seed, rata-rata ± sd)

| Varian | Accuracy | Sensitivity | Specificity | ROC area |
|---|---|---|---|---|
| Random Forest 10 pohon | 80,91 ± 1,40 | 73,21 ± 1,92 | 87,50 ± 1,95 | 88,08 ± 0,95 |
| Random Forest 100 pohon (default) | 82,96 ± 1,19 | 78,18 ± 1,40 | 87,06 ± 1,38 | 90,03 ± 0,36 |
| Random Forest 500 pohon | 82,93 ± 1,03 | 78,83 ± 1,19 | 86,44 ± 1,14 | 90,09 ± 0,35 |
| SVM normalisasi (default) | 83,30 ± 0,43 | 78,83 ± 0,49 | 87,12 ± 0,84 | 82,98 ± 0,40 |
| SVM standardisasi | 82,90 ± 0,63 | 78,47 ± 1,15 | 86,69 ± 0,78 | 82,58 ± 0,65 |
| SVM tanpa normalisasi | 83,03 ± 0,76 | 78,69 ± 1,02 | 86,75 ± 0,82 | 82,72 ± 0,77 |

Default dipertahankan untuk milestone berikutnya. Varian 10 pohon menurunkan performa Random Forest sekitar 2 poin akurasi.

### Catatan

* ROC dan PRC area SVM rendah karena SMO tanpa kalibrasi probabilitas (`-M` tidak aktif) menghasilkan skor yang hampir biner. Paper tidak melaporkan ROC SVM sehingga tidak ada pembanding.
* Waktu pembangunan model pada data penuh tercatat di `results/tables/m2_baseline_runs.csv` (kolom `build_seconds`). Waktu ini tidak sebanding dengan paper (Core i3, RAM 4 GB) dan hanya dipakai sebagai rasio relatif.
* Prediksi per instance (seed 1, numerik) disimpan di `results/predictions/` untuk uji McNemar di M8. Pemetaan urutan prediksi ke indeks baris diuji di `tests/test_protocols.py`.

## Hasil M3: lima metode filter (protokol P0)

Feature selection dijalankan pada seluruh 297 record, sesuai urutan di paper. Acuan subset paper ada di `config/paper_table4.yaml`. Isinya diekstrak dari koordinat kata Tabel 4 ([P] hal. 8) dengan `pdftotext -bbox`. Jarak setiap bintang ke kolomnya paling jauh 0,1 pt, dan hasilnya identik dengan Tabel 5 untuk tujuh metode yang dirinci di sana.

### Kesesuaian subset dengan paper (Jaccard, 1,000 = sama persis)

| Metode (n paper) | Numerik, threshold 0 | Numerik, top-k | Nominal, threshold 0 | Nominal, top-k |
|---|---|---|---|---|
| CFS (10) | 0,700 (7 fitur, BestFirst) | sama dengan GreedyStepwise | 0,700 | 0,700 |
| Information Gain (10) | **1,000** | **1,000** | 0,909 (+`fbs`) | **1,000** |
| Gain Ratio (11) | 0,909 (tanpa `fbs`) | 0,833 | **1,000** | **1,000** |
| Relief (12) | 0,923 (+`chol`) | **1,000** | **1,000** | **1,000** |
| Symmetrical Uncertainty (10) | **1,000** | **1,000** | 0,909 (+`fbs`) | **1,000** |

Untuk CFS, kolom "threshold 0" dan "top-k" berisi search BestFirst dan GreedyStepwise, karena CFS tidak memakai ranker. Rincian fitur yang hilang atau bertambah ada di `results/tables/m3_filter_subsets.csv`, dan merit setiap fitur di `results/tables/m3_filter_merits.csv`.

### Temuan M3

1. **Information Gain tereplikasi sama persis dengan aturan dari paper.** Aturan "features that receive positive information gain" ([P] hal. 6) pada encoding numerik menghasilkan 10 fitur yang identik dengan Tabel 4. Tiga fitur yang terbuang (`trestbps`, `chol`, `fbs`) bermerit tepat 0 karena diskretisasi MDL Weka tidak menemukan titik potong untuk ketiganya.
2. **Symmetrical Uncertainty juga sama persis** dengan aturan yang sama (threshold 0, numerik).
3. **Gain Ratio dan Relief sama persis pada konfigurasi tertentu.** Gain Ratio cocok pada encoding nominal (`fbs` masuk). Relief cocok pada top-12 di kedua encoding. Pada encoding nominal, `fbs` mendapat merit positif yang sangat kecil (Information Gain 7,2 × 10⁻⁶, Gain Ratio 1,2 × 10⁻⁵, Symmetrical Uncertainty 9,1 × 10⁻⁶). Jadi masuk atau tidaknya `fbs` hanya ditentukan oleh angka mendekati nol. Tidak ada satu konfigurasi encoding dan threshold yang cocok untuk kelima metode sekaligus.
4. **CFS tidak tereplikasi.** `CfsSubsetEval` Weka memilih 7 fitur (`cp`, `restecg`, `thalach`, `exang`, `oldpeak`, `ca`, `thal`) di semua varian search dan encoding. Paper melaporkan 10 fitur yang identik dengan Information Gain dan Symmetrical Uncertainty. Kebetulan, 7 fitur hasil replikasi ini sama persis dengan subset PSO di Tabel 4 paper.
5. **Dugaan soal CFS paper (eksploratif, bukan kesimpulan).** Sepuluh fitur teratas `CorrelationAttributeEval` sama dengan subset CFS paper. Buktinya lemah karena k = 10 diambil dari paper, dan set itu hanyalah "semua fitur kecuali `trestbps`, `chol`, `fbs`", tiga fitur yang berada di peringkat bawah pada hampir semua metode univariat. Yang bisa dinyatakan: hasil CFS paper konsisten dengan pemeringkatan univariat dan tidak konsisten dengan `CfsSubsetEval`. Ini menambah catatan review bagian 9.6 soal metode yang tidak cukup rinci.

### Koreksi setelah M4

Saat M4 ditemukan bug di `src/hdrep/fs_filter.py`. Di python-weka-wrapper3, `evaluator()` dan `search()` pada `AttributeSelection` adalah method, bukan property. Assignment `attsel.evaluator = ...` tidak memanggil setter Java, sehingga Weka diam-diam memakai default `CfsSubsetEval` + `GreedyStepwise`. Dampak ke M3:

* Metode ranker (Information Gain, Gain Ratio, Relief, Symmetrical Uncertainty) **tidak terpengaruh**, karena merit dihitung langsung lewat `evaluateAttribute`.
* CFS sebelumnya selalu berjalan dengan GreedyStepwise. Setelah diperbaiki, CFS + BestFirst benar-benar berjalan (93 subset dievaluasi) dan tetap memilih 7 fitur yang sama. Kesimpulan M3 tidak berubah.

Fungsi `run_attribute_selection` kini memanggil setter dengan benar dan memeriksa nama evaluator serta search di ringkasan hasil Weka. Regresinya diuji di `tests/test_fs_wrapper.py`.

### Keputusan untuk M6

Grid P0 di M6 akan dijalankan pada dua jalur subset:

* **Subset paper** dari `config/paper_table4.yaml` (FAKTA). Jalur ini memisahkan selisih akibat classifier dari selisih akibat feature selection.
* **Subset replikasi** dari konfigurasi utama yang ditetapkan sebelum eksperimen (numerik, CFS BestFirst, ranker threshold 0), disimpan di `results/subsets/m3_filter.yaml`.

## Hasil M4: delapan metode wrapper (protokol P0)

Konfigurasi utama ditetapkan sebelum eksperimen: encoding numerik, `WrapperSubsetEval` + `BestFirst`, inner fold 5, seed 1, J48 untuk DT, IBk k = 1 untuk KNN, MultilayerPerceptron untuk NN. Forward dan backward selection memakai `WrapperSubsetEval(Logistic)` + `GreedyStepwise` maju dan mundur (ASUMSI A5). Grid lengkap berisi 42 run: search BestFirst dan GreedyStepwise, encoding numerik dan nominal, KNN k = 5 dan 7, inner fold 10, serta stepwise logistic berbasis AIC. Waktu total sekitar 12 menit, didominasi wrapper NN (120 sampai 254 detik per run).

### Konfigurasi utama dibandingkan Tabel 4 paper

| Metode | n paper | n replikasi | Jaccard | Fitur replikasi | Hilang dari paper | Tambahan |
|---|---|---|---|---|---|---|
| Forward | 5 | 4 | 0,800 | cp, exang, ca, thal | oldpeak | |
| Backward | 4 | 10 | 0,273 | age, sex, cp, chol, fbs, thalach, exang, slope, ca, thal | oldpeak | 7 fitur |
| NB | 6 | 8 | 0,750 | sex, cp, thalach, exang, oldpeak, slope, ca, thal | | slope, thal |
| Decision Tree | 7 | 5 | 0,500 | sex, cp, trestbps, ca, thal | fbs, restecg, oldpeak | trestbps |
| KNN | 7 | 3 | 0,429 | cp, ca, thal | sex, fbs, restecg, oldpeak | |
| NN | 11 | 5 | 0,455 | sex, cp, thalach, ca, thal | 6 fitur | |
| SVM | 9 | 7 | 0,600 | age, sex, cp, chol, exang, ca, thal | fbs, oldpeak, slope | thal |
| Logistic Regression | 9 | 4 | 0,300 | cp, exang, ca, thal | 6 fitur | exang |

Semua varian ada di `results/tables/m4_wrapper_subsets.csv`. Kolom `subsets_evaluated` bernilai -1 untuk GreedyStepwise, karena search ini tidak mencetak jumlah subset yang dievaluasi.

### Temuan M4

1. **Tidak ada subset wrapper yang tereplikasi persis.** Dari 42 run, tidak ada satu pun yang sama dengan Tabel 4. Jaccard terbaik per metode: Forward 0,800, NB 0,750, Logistic Regression 0,600, SVM 0,600, Decision Tree 0,500, KNN 0,462, NN 0,455, dan Backward 0,364. Ini kontras dengan M3, di mana dua metode filter tereplikasi persis.
2. **Subset wrapper sangat sensitif terhadap pengaturan yang tidak dilaporkan paper.** Rata-rata Jaccard berpasangan antar varian dari metode yang sama hanya 0,364 (Decision Tree) sampai 0,775 (Backward). Jumlah fitur yang dipilih juga berubah jauh, misalnya SVM 1 sampai 10 fitur dan KNN 3 sampai 12 fitur, hanya karena search, inner fold, atau encoding berbeda. Tanpa rincian pengaturan dari paper, subset wrapper paper tidak bisa direkonstruksi.
3. **Pola backward di paper tidak lazim.** Paper melaporkan backward selection memilih 4 fitur, lebih sedikit dari forward selection (5), dan keempatnya merupakan subset dari hasil forward. Pada replikasi, backward elimination dari 13 fitur berhenti di 10 sampai 11 fitur pada semua varian, termasuk stepwise logistic AIC. Pengamatan ini sejalan dengan catatan review bagian 9.6 bahwa penjelasan forward dan backward di paper terbalik. Ini pengamatan, bukan bukti penyebab.
4. **Fitur inti tetap konsisten.** `cp` dan `ca` muncul di kedelapan subset utama replikasi maupun kedelapan wrapper paper, dan `thal` di 8 replikasi dan 6 paper. Perbedaan terbesar ada pada `oldpeak` (paper 8 dari 8, replikasi 1 dari 8), `restecg` (paper 4, replikasi 0), dan `fbs` (paper 4, replikasi 1). Subset replikasi juga lebih kecil, rata-rata 5,75 fitur dibanding 7,25 di paper.

### Implikasi untuk M6

Karena subset wrapper tidak tereplikasi, jalur **subset paper** (FAKTA Tabel 4) menjadi pembanding utama untuk menguji klaim performa wrapper di Tabel 6 (SVM + Wrapper-NB untuk specificity, Bayes Net + Wrapper-LR untuk ROC area, Bayes Net + Wrapper-NN untuk PRC area). Jalur subset replikasi tetap dijalankan untuk mengukur dampak perbedaan subset.

## Hasil M5: GA, PSO, ABC dengan fitness SVM (protokol P0)

Paper tidak melaporkan parameter apa pun selain bahwa fitness berbasis SVM ([P] hal. 6 dan 8). Konfigurasi utama (ASUMSI A7, A8): fitness akurasi 10-fold CV SMO default Weka (seed 1), populasi 20, iterasi 50, ambang biner 0,5, seed 1 sampai 5, parameter lain default niapy 2.7.1 (GA: tournament 5, mutasi 0,25, crossover 0,25. PSO: c1 = c2 = 2. ABC: limit 100). Varian: fitness precision kelas sakit, serta populasi {20, 40} × iterasi {50, 100}.

Karena 13 fitur hanya menghasilkan 8.191 subset tidak kosong, **fitness semua subset dihitung lebih dulu** (`scripts/05a_fitness_table.py`, 343 detik). Hasilnya dipakai sebagai tabel bacaan oleh ketiga algoritma, sekaligus memberi optimum global yang pasti. Subset 13 fitur pada tabel ini menghasilkan akurasi 82,83 dan precision 83,08, sama persis dengan baseline SVM seed 1 di M2.

### Lanskap fitness SVM (8.191 subset, akurasi 10-fold CV seed 1)

* Akurasi maksimum **85,522% (254/297)**, dicapai oleh 4 subset berbeda (7 sampai 9 fitur, `results/tables/m5_global_optimum.csv`).
* Persentil 99 = 84,18, median = 78,11, minimum = 51,18.
* 733 subset (8,9%) lebih akurat dari subset 13 fitur (82,83).

### Fitness subset paper (FAKTA Tabel 4) dengan SVM replikasi

| Subset paper | n | Akurasi SVM | Peringkat dari 8.191 |
|---|---|---|---|
| CFS, Information Gain, Symmetrical Uncertainty | 10 | 82,83 | 734 (sama dengan 13 fitur) |
| Gain Ratio | 11 | 83,84 | 197 |
| Forward | 5 | 83,84 | 197 |
| GA | 9 | 82,83 | 734 |
| PSO | 7 | 83,84 | 197 |
| **ABC** | 7 | **75,76** | **6.406** |
| Semua 13 fitur | 13 | 82,83 | 734 |

Tabel lengkap untuk 16 subset paper ada di `results/tables/m5_paper_subsets_fitness.csv`.

### Hasil konfigurasi utama (5 seed per algoritma)

| Algoritma | Rata-rata akurasi | Mencapai optimum global | Jaccard vs paper (rata-rata / maks) | Fitur yang selalu terpilih (5/5 seed) |
|---|---|---|---|---|
| GA | 85,12 | 1 dari 5 | 0,437 / 0,545 | cp, exang, ca, thal |
| PSO | 85,12 | 2 dari 5 | 0,569 / 0,750 | cp, exang, ca, thal |
| ABC | 84,92 | 2 dari 5 | 0,302 / 0,364 | cp, exang, ca, thal |

Semua run ada di `results/tables/m5_evolutionary_runs.csv`, dan frekuensi fitur per seed di `results/tables/m5_feature_frequency.csv`.

### Temuan M5

1. **Tidak ada subset evolusioner yang tereplikasi persis.** Jaccard tertinggi 0,750 (PSO seed 1). Setiap seed menghasilkan subset berbeda dengan akurasi yang hampir sama. Lanskap fitness datar di bagian atas (4 subset seri di 85,52 dan banyak subset dalam 1 poin di bawahnya), sehingga identitas subset ditentukan oleh seed, bukan oleh struktur data. Hanya `cp`, `exang`, `ca`, dan `thal` yang terpilih di semua seed ketiga algoritma.
2. **Subset ABC paper tidak konsisten dengan fitness yang dinyatakan paper.** Dengan fitness akurasi SVM, subset ABC paper berada di peringkat 6.406 dari 8.191 (21,8% subset terbawah), dengan akurasi 75,76. Dengan fitness precision pun hasilnya rendah (78,26). Sebagai pembanding, ABC replikasi dengan fitness yang sama selalu mencapai 84,18 sampai 85,52. Angka 75,76 juga sejalan dengan catatan review (bagian 6) bahwa subset ABC menurunkan akurasi classifier paper ke kisaran 70 sampai 75%. Kemungkinan penyebabnya (implementasi MATLAB, fold, atau fitness yang berbeda dari yang dilaporkan) tidak bisa dipastikan.
3. **Subset CFS/IG/SU paper tidak memperbaiki SVM pada replikasi.** Pada seed 1, SVM dengan subset tersebut menghasilkan 82,83, sama dengan tanpa feature selection. Paper melaporkan 85,5 untuk kombinasi ini. Klaim ini akan diuji lengkap dengan 10 seed di M6.
4. **Angka 85,5 paper sama dengan optimum global, dan optimum itu sendiri sudah bias optimis.** Akurasi 85,52 hanya dicapai 4 dari 8.191 subset, dan keempatnya bukan subset CFS/IG/SU. Memilih subset terbaik dari ribuan kandidat menggunakan CV pada data yang sama adalah bentuk seleksi pada data uji: nilai maksimum ini tidak bisa dianggap estimasi performa. Protokol P1 di M7 akan mengukur besar biasnya.
5. **Fitness precision menukar akurasi dengan precision.** Precision maksimum global 89,09 dicapai subset dengan akurasi 82,83. Rata-rata precision run evolusioner dengan fitness ini 87,30 sampai 88,19.
6. **Parameter populasi dan iterasi tidak mengubah gambaran.** Rata-rata akurasi per algoritma di semua konfigurasi fitness akurasi berkisar 84,92 sampai 85,52, dan Jaccard terhadap paper tetap rendah (0,28 sampai 0,57).

## Hasil M6: grid P0 lengkap

Grid: 2 jalur subset × (16 metode + tanpa FS) × 7 classifier × seed 1 sampai 10 = 2.380 run 10-fold CV, encoding numerik, metrik kelas sakit. Jalur **paper** memakai subset Tabel 4 (FAKTA). Jalur **replikasi** memakai subset konfigurasi utama M3, M4, dan M5. Kedua jalur berjalan paralel dalam kurang dari 5 menit. Catatan: subset Relief jalur replikasi (threshold 0, numerik) berisi ke-13 fitur, sehingga identik dengan tanpa FS.

### Uji langsung tujuh klaim Tabel 6 paper (jalur subset paper, 10 seed)

| Metrik | Kombinasi yang diklaim | Paper | Replikasi rata-rata ± sd | Rentang 10 seed | Selisih vs classifier yang sama tanpa FS (paper / replikasi) | Seed naik / turun / sama |
|---|---|---|---|---|---|---|
| Accuracy | SVM + CFS/IG/SU | 85,5 | 83,94 ± 0,75 | 82,83 sampai 85,19 | +2,3 / +0,64 | 8 / 0 / 2 |
| Sensitivity | MLP + GA | 82,5 | 78,98 ± 1,85 | 75,91 sampai 81,75 | +1,5 / +1,97 | 7 / 3 / 0 |
| Specificity | SVM + Wrapper-NB | 91,2 | 88,81 ± 0,75 | 87,50 sampai 90,00 | +1,8 / +1,69 | 8 / 1 / 1 |
| Precision | SVM + CFS/IG/SU | 87,9 | 85,37 ± 1,30 | 83,08 sampai 87,20 | +1,9 / +1,38 | 9 / 0 / 1 |
| F-measure | SVM + CFS/IG/SU | 83,5 | 81,89 ± 0,75 | 80,90 sampai 83,21 | +2,2* / +0,56 | 8 / 1 / 1 |
| ROC area | Bayes Net + Wrapper-LR | 90,7 | 90,89 ± 0,20 | 90,54 sampai 91,15 | +0,4 / +0,33 | 9 / 1 / 0 |
| PRC area | Bayes Net + Wrapper-NN | 90,2 | 89,85 ± 0,31 | 89,34 sampai 90,40 | +0,2 / +0,06 | 5 / 5 / 0 |

\* Untuk F-measure, paper membandingkan SVM + CFS (sesudah) dengan Bayes Net (sebelum), jadi selisih +2,2 bukan efek FS pada satu classifier. Tabel lengkap untuk kedua jalur ada di `results/tables/m6_paper_claims.csv`.

### Temuan M6

1. **Klaim utama paper tidak tereplikasi besarnya.** Dengan subset paper sendiri, SVM + CFS/IG/SU rata-rata 83,94 dan tidak pernah mencapai 85,5 pada 10 seed (maksimum 85,19). Kenaikan terhadap SVM tanpa FS rata-rata +0,64 poin, sekitar seperempat dari +2,3 yang diklaim. Arah kenaikannya konsisten (naik di 8 seed, tidak pernah turun), tetapi besarnya setara dengan 2 pasien.
2. **Lima dari tujuh nilai "sesudah FS" paper berada di luar rentang 10 seed replikasi**, yaitu akurasi, sensitivity, specificity, precision, dan F-measure. Hanya ROC area (Bayes Net + Wrapper-LR) dan PRC area (Bayes Net + Wrapper-NN) yang masuk rentang. Pada PRC area, efek FS praktis nol (naik di 5 seed, turun di 5 seed).
3. **Selisih per kombinasi sering mirip paper meskipun levelnya lebih rendah.** Specificity SVM + Wrapper-NB naik +1,69 (paper +1,8) dan ROC Bayes Net + Wrapper-LR naik +0,33 (paper +0,4). Artinya arah efek beberapa kombinasi tereplikasi, sedangkan nilai absolut paper lebih tinggi dari jangkauan replikasi.
4. **Cara paper membandingkan "terbaik sebelum" vs "terbaik sesudah" menghasilkan kenaikan meski kombinasinya berganti.** Jika metode paper diterapkan pada rata-rata 10 seed, akurasi terbaik naik dari 83,33 (Naive Bayes) menjadi 85,39 (Naive Bayes + Wrapper-NN), selisih +2,05, mirip dengan +2,3 paper. Pemenangnya bukan SVM + CFS. Pada seed 1 saja, cara yang sama justru memberi -0,34, karena Random Forest tanpa FS sudah 85,52 (`results/tables/m6_table6_replica.csv`).
5. **Memilih kombinasi terbaik dari 112 kombinasi menghasilkan angka setinggi paper tanpa efek nyata.** Pada setiap seed, akurasi maksimum dari 112 kombinasi metode × classifier rata-rata 85,39 (rentang 84,85 sampai 86,20), padahal rata-rata semua kombinasi hanya 81,23 (`results/tables/m6_best_of_grid.csv`). Angka 85,5 paper berada di dalam rentang "nilai maksimum karena kebetulan" ini. Ini tambahan bukti untuk kritik review bagian 9.2.
6. **Subset ABC paper menurunkan semua classifier ke 71,95 sampai 74,98**, konsisten dengan kisaran 70 sampai 75% yang dicatat review dari Gambar 3 paper. Penurunannya -5,8 sampai -9,5 poin, terbesar di antara semua metode untuk setiap classifier.
7. **Klaim "FS menurunkan MLP dan Random Forest" hanya benar untuk Random Forest.** Dengan subset paper, Random Forest turun pada 15 dari 16 metode dan tidak pernah naik. MLP justru naik pada 14 dari 16 metode (hingga +3,5). J48 naik pada 14 metode (hingga +4,5), sejalan dengan klaim paper bahwa J48 membaik (`results/tables/m6_fs_effect.csv`).
8. **Jalur subset replikasi memberi gambaran serupa**, kecuali kombinasi wrapper yang subsetnya berbeda. Bayes Net + Wrapper-LR (subset replikasi: cp, exang, ca, thal) menurunkan ROC area -2,29 di semua seed. Ini menunjukkan hasil wrapper bergantung pada subset yang tidak bisa direkonstruksi (temuan M4).

### Grafik

Heatmap selisih terhadap tanpa FS (rata-rata 10 seed) untuk akurasi, F-measure, dan ROC area, per jalur, ada di `results/figures/m6_delta_<metrik>_<jalur>.png`. Bentuk heatmap dipilih karena sumbu metode bersifat kategori. Review mencatat grafik garis di Gambar 3 sampai 5 paper kurang tepat untuk sumbu kategori.

![Selisih akurasi, subset paper](results/figures/m6_delta_accuracy_paper.png)

## Hasil M7: protokol P1 (feature selection di dalam fold)

Pada P1, setiap metode FS hanya melihat fold latih. Satu loop fold dipakai bersama oleh 16 metode dan 7 classifier, dengan urutan acak yang sama dengan `crossValidateModel` (`src/hdrep/p1.py`). GA, PSO, dan ABC menghitung fitness SVM ulang dari fold latih (inner 10-fold CV), bukan dari tabel M5 yang dihitung pada seluruh data. Ulangan: seed 1 sampai 10 (10 × 10 = 100 fold latih). Wrapper NN hanya seed 1 sampai 3 karena sekitar 100 detik per fold (ASUMSI A12). Total 13 job, sekitar 45 menit dengan 4 proses paralel.

**Validasi:** baris "Tanpa FS" pada P1 identik dengan P0 untuk ke-7 classifier dan ke-7 metrik (selisih 0, diuji di `tests/test_p1.py` dan diperiksa ulang oleh `scripts/07b_report_p1.py`). Jadi seluruh selisih P0 − P1 berasal dari posisi feature selection, bukan dari perbedaan fold.

### Bias optimis P0 (selisih akurasi P0 − P1, berpasangan per seed)

| Kelompok metode | Rata-rata | Rentang | Kombinasi dengan P0 lebih tinggi > 0,05 poin |
|---|---|---|---|
| Filter (5 metode × 7 classifier) | +0,11 | -0,34 sampai +1,31 | 14 dari 35 |
| Wrapper (8 metode × 7 classifier) | **+2,13** | -0,03 sampai +5,29 | 55 dari 56 |
| Evolusioner (3 metode × 7 classifier) | **+1,41** | -0,74 sampai +3,37 | 18 dari 21 |
| Semua (112 kombinasi) | +1,37 | | 87 positif, 17 negatif |

Rata-rata per metode, dari yang paling bias: KNN +3,46, SVM +2,92, Decision Tree +2,51, Forward +2,34, Logistic Regression +2,31, GA +1,98, NN +1,54, ABC +1,24, Backward +1,09, PSO +1,02, NB +0,90, CFS +0,77, sedangkan Information Gain, Gain Ratio, Symmetrical Uncertainty, dan Relief sekitar 0 (-0,06 sampai -0,03). Bias juga terlihat pada metrik lain: rata-rata +1,55 (precision), +1,53 (F-measure), +1,51 (sensitivity), +1,25 (specificity), dan +0,86 (ROC area). Rincian di `results/tables/m7_p0_vs_p1.csv`.

![Selisih akurasi P0 - P1](results/figures/m7_gap_accuracy_p0_minus_p1.png)

### Klaim Tabel 6 di bawah P1 (subset replikasi, 10 seed)

| Kombinasi | Paper | P0 rata-rata | P1 rata-rata | Selisih vs tanpa FS di P1 | Seed naik / turun di P1 |
|---|---|---|---|---|---|
| SVM + CFS, akurasi | 85,5 | 83,74 | 83,43 | +0,13 | 6 / 2 |
| SVM + Information Gain, akurasi | 85,5 | 83,94 | 83,74 | +0,44 | 6 / 2 |
| MLP + GA, sensitivity | 82,5 | 79,71 | 76,64 | **-0,36** | 3 / 7 |
| SVM + Wrapper-NB, specificity | 91,2 | 88,62 | 87,44 | +0,31 | 4 / 2 |
| SVM + CFS, precision | 87,9 | 84,79 | 84,90 | +0,91 | 8 / 1 |
| SVM + CFS, F-measure | 83,5 | 81,74 | 81,28 | -0,05 | 6 / 3 |
| Bayes Net + Wrapper-LR, ROC area | 90,7 | 88,27 | 88,26 | -2,30 | 0 / 10 |
| Bayes Net + Wrapper-NN, PRC area | 90,2 | 86,90 (seed 1 sampai 3) | 87,72 (3 seed) | -2,21 | 0 / 3 |

Tabel lengkap di `results/tables/m7_paper_claims_p1.csv`.

### Temuan M7

1. **Protokol paper (FS pada seluruh data) menaikkan akurasi secara semu rata-rata +1,37 poin**, dan sampai +5,29 poin (KNN wrapper + J48). Bias terbesar ada pada wrapper (+2,13) dan evolusioner (+1,41), yaitu metode yang memilih subset dengan mengoptimalkan performa classifier. Filter univariat hampir tidak bias (+0,11). Ini konsisten dengan Kapoor dan Narayanan (2023, jenis L1.3) dan dengan Rosenblatt dkk. (2024) yang menyatakan kebocoran lewat feature selection paling parah pada dataset kecil.
2. **Di bawah P1, feature selection lebih sering menurunkan daripada menaikkan akurasi.** Dari 112 kombinasi, 45 naik dan 57 turun (rata-rata -0,64). Kenaikan hanya konsisten untuk classifier yang lemah tanpa FS: J48 (naik pada 14 dari 16 metode, terbaik Forward +3,54) dan MLP (naik pada 15 dari 16, terbaik Gain Ratio +2,36). Untuk SVM, kenaikan terbaik hanya +0,44 (Gain Ratio, Information Gain, Symmetrical Uncertainty). Random Forest turun pada 15 dari 16 metode (rata-rata -3,13).
3. **Klaim utama paper semakin kecil di bawah P1.** SVM + CFS hanya +0,13 terhadap SVM tanpa FS (P0 +0,44, paper +2,3). Information Gain dan Symmetrical Uncertainty +0,44. Sensitivity MLP + GA bahkan berbalik menjadi -0,36.
4. **Angka "terbaik dari banyak kombinasi" turun di bawah P1.** Maksimum dari 105 kombinasi per seed (tanpa wrapper NN) rata-rata 85,32 di P0 dan 84,55 di P1. Rata-rata semua kombinasi turun dari 82,31 menjadi 80,96 (`results/tables/m7_best_of_grid.csv`).
5. **Subset berubah antar fold, terutama untuk wrapper dan evolusioner.** Rata-rata Jaccard antar 100 fold: Relief 0,984, Information Gain/Gain Ratio/Symmetrical Uncertainty 0,948, CFS 0,815, sedangkan SVM wrapper 0,454, Decision Tree 0,431, dan NN 0,469. Wrapper SVM memilih 1 sampai 12 fitur tergantung fold. Fitur `restecg` terpilih di sekitar 48% fold oleh metode filter, sehingga masuk atau tidaknya fitur ini praktis acak (`results/figures/m7_feature_frequency.png`). Ini menjawab usulan review bagian 10 nomor 4 soal stabilitas fitur.
6. **Fitur inti tetap stabil di semua metode:** `ca` (93 sampai 100% fold), `thal` (88 sampai 100%), dan `cp` (49 sampai 100%).

## Hasil M7b: nested CV untuk prosedur "pilih kombinasi terbaik"

Loop luar 10-fold dengan urutan fold yang sama dengan P0/P1. Pada setiap fold latih luar, 105 kandidat (tanpa FS dan 14 metode FS, yaitu semua kecuali GA dan wrapper NN, dikali 7 classifier) dievaluasi dengan protokol P1. Kandidat dengan akurasi dalam tertinggi dilatih ulang pada fold latih luar lalu diuji pada fold uji luar. Seed 1 sampai 3, total 30 fold luar, sekitar 36 menit dengan 4 proses.

| Estimasi (seed 1 sampai 3) | Akurasi | sd antar seed |
|---|---|---|
| Paper, SVM + CFS (Tabel 6) | 85,50 | |
| P0: maksimum dari 105 kombinasi | 85,30 | 0,39 |
| Loop dalam: akurasi kombinasi terpilih | 84,69 | 0,13 |
| P1: maksimum dari 105 kombinasi | 84,62 | 0,78 |
| SVM tanpa FS (pembanding) | 82,94 | |
| **Nested CV: akurasi jujur prosedur** | **81,37** | 1,03 |
| P1: rata-rata semua kombinasi | 80,85 | 0,66 |

### Temuan M7b

* Prosedur memilih pemenang dari 105 kombinasi hanya mencapai 81,37 (239, 245, dan 241 benar dari 297), lebih rendah dari SVM tanpa FS (82,94) dan Naive Bayes tanpa FS (82,83) pada seed yang sama. Sensitivity 76,89, specificity 85,21.
* Bias seleksi: akurasi dalam pemenang 3,32 poin di atas akurasi luar, dan maksimum P0 3,93 poin di atasnya.
* Pemenang tidak stabil: 19 kombinasi berbeda dari 30 fold luar. Naive Bayes 11 kali, SVM 9 kali. Tanpa FS 7, Information Gain 7, CFS 6, wrapper 7, PSO 2. SVM + CFS hanya 2 dari 30.
* Pada 21 dari 30 fold luar, pemenang hanya unggul satu pasien (sekitar 0,37 poin) dari nilai tertinggi berikutnya. Pada 16 fold luar ada 2 sampai 6 kandidat seri di puncak, diputus dengan urutan kandidat tetap.
* Berkas: `results/tables/m7b_summary.csv`, `m7b_per_seed.csv`, `m7b_selections.csv`, rincian per fold di `results/tables/nested/`, gambar `results/figures/g8_nested_cv.png`.

## Hasil M8: uji statistik

Setiap klaim Tabel 6 diuji terhadap classifier yang sama tanpa FS, pada dua versi: **P0** (subset paper, protokol paper) dan **P1** (FS di dalam fold). Pilihan uji mengikuti Rainio dkk. (2024):

* **Wilcoxon signed-rank** atas nilai metrik per seed (10 seed. Wrapper NN di P1 hanya 3 seed, sehingga p minimum 0,25).
* **McNemar eksak** atas prediksi per pasien seed 1: akurasi (297 pasien), sensitivity (137 pasien sakit), dan specificity (160 pasien sehat). Uji ini tidak berlaku untuk precision, F-measure, dan PRC area.
* **DeLong** untuk ROC area, atas probabilitas per pasien seed 1. Implementasinya diuji: AUC sama persis dengan `sklearn` (`tests/test_stats.py`).
* **5×2 CV paired t-test** (Dietterich, 1998): 5 ulangan × 2-fold yang dijalankan ulang di Weka (`scripts/08a_5x2cv.py`). Versi P1 menjalankan FS pada setengah data latih. Wrapper NN tidak dijalankan di dalam fold karena terlalu lambat.
* **Koreksi Holm** per jenis uji atas 16 baris (8 kombinasi × 2 versi).

Catatan dari Rainio dkk. (2024): nilai metrik dari CV berulang tidak independen, sehingga p-value Wilcoxon atas seed cenderung terlalu kecil. McNemar dan 5×2 CV tidak memiliki masalah ini sebesar itu.

### Hasil uji klaim (p-value, dengan koreksi Holm dalam kurung)

| Klaim | Versi | Selisih rata-rata seed | Wilcoxon | McNemar (FS benar, tanpa FS salah / sebaliknya) | DeLong | 5×2 CV |
|---|---|---|---|---|---|---|
| SVM + CFS, akurasi | P0 | +0,64 | 0,008 (0,102) | 1,000 (3 / 3) | | 0,192 (1,000) |
| | P1 | +0,13 | 0,313 (1,000) | 1,000 (5 / 4) | | 0,768 (1,000) |
| SVM + Information Gain, akurasi | P0 | +0,64 | 0,008 (0,102) | 1,000 (3 / 3) | | 0,192 (1,000) |
| | P1 | +0,44 | 0,117 (0,820) | 1,000 (3 / 4) | | 0,215 (1,000) |
| MLP + GA, sensitivity | P0 | +1,97 | 0,068 (0,547) | 0,845 (12 / 14) | | 0,036 (0,538) |
| | P1 | -0,36 | 0,615 (1,000) | 0,383 (8 / 13) | | 0,188 (1,000) |
| SVM + Wrapper-NB, specificity | P0 | +1,69 | 0,012 (0,129) | 0,238 (12 / 6) | | 0,227 (1,000) |
| | P1 | +0,31 | 0,531 (1,000) | 1,000 (2 / 1) | | 0,158 (1,000) |
| SVM + CFS, precision | P0 | +1,38 | 0,004 (0,059) | tidak berlaku | | 0,110 (1,000) |
| | P1 | +0,91 | 0,027 (0,246) | tidak berlaku | | 0,508 (1,000) |
| SVM + CFS, F-measure | P0 | +0,56 | 0,012 (0,129) | tidak berlaku | | 0,310 (1,000) |
| | P1 | -0,05 | 0,551 (1,000) | tidak berlaku | | 0,919 (1,000) |
| Bayes Net + Wrapper-LR, ROC area | P0 | +0,33 | 0,004 (0,059) | tidak berlaku | 0,720 | 0,993 (1,000) |
| | P1 | **-2,30** | 0,002 (**0,031**) | tidak berlaku | **0,027** | 0,794 (1,000) |
| Bayes Net + Wrapper-NN, PRC area | P0 | +0,06 | 0,770 (1,000) | tidak berlaku | | 0,039 (0,544) |
| | P1 (3 seed) | -2,21 | 0,250 (1,000) | tidak berlaku | | tidak dijalankan |

Rincian ada di `results/tables/m8_claim_tests.csv`, termasuk kolom mentah dan nilai per fold 5×2 CV di `results/tables/m8_5x2cv_folds.csv`.

### Friedman dan post-hoc untuk SVM (akurasi, 16 model termasuk tanpa FS, 10 seed)

Friedman signifikan pada kedua protokol (P0: χ² = 126,40, p = 1,1 × 10⁻¹⁹. P1: χ² = 94,34, p = 1,5 × 10⁻¹³), artinya pilihan metode FS memang memengaruhi akurasi SVM. Post-hoc Wilcoxon setiap metode terhadap tanpa FS dengan koreksi Holm (`results/tables/m8_posthoc_svm.csv`):

* **Tidak ada satu pun metode FS yang menaikkan akurasi SVM secara signifikan**, baik di P0 maupun P1. Kenaikan terbesar di P0 adalah CFS, Information Gain, dan Symmetrical Uncertainty (+0,64, p Holm 0,078). Di P1, Gain Ratio, Information Gain, dan Symmetrical Uncertainty (+0,44, p Holm 0,703).
* Yang signifikan hanya **penurunan**. Di P0: ABC (-8,32), wrapper SVM (-3,20), Backward (-2,09), wrapper NB (-1,68), dan wrapper LR (-1,11), semuanya p Holm 0,029. Di P1: wrapper KNN (-4,01) dan wrapper SVM (-2,29), keduanya p Holm 0,029.

### Temuan M8

1. **Tidak ada klaim perbaikan paper yang signifikan setelah koreksi multiple comparison**, di uji mana pun dan protokol mana pun. p Holm terkecil untuk klaim perbaikan adalah 0,059 (precision dan ROC area, keduanya di P0 dan keduanya hanya Wilcoxon atas seed yang tidak independen).
2. **McNemar tidak menemukan perbedaan sama sekali** untuk akurasi, sensitivity, maupun specificity (p ≥ 0,238). Untuk klaim utama SVM + CFS, pada seed 1 jumlah pasien yang "diperbaiki" FS sama dengan yang "dirusak" (3 lawan 3).
3. **5×2 CV juga tidak signifikan** untuk semua klaim setelah Holm. Pada P1, selisih rata-rata SVM + CFS bahkan negatif (-0,94).
4. **Satu-satunya hasil signifikan adalah penurunan**: wrapper LR menurunkan ROC area Bayes Net pada P1 (-2,30, Wilcoxon Holm 0,031, DeLong 0,027).
5. **Paper tidak melaporkan uji statistik apa pun** (review bagian 9.2). Hasil M8 menunjukkan bahwa kenaikan yang dilaporkan paper, setelah direplikasi dan diuji, tidak bisa dibedakan dari variasi acak.

## Hasil M9: sensitivitas asumsi

### Eksperimen baru: konfigurasi SVM dan encoding pada klaim utama

Paper menjalankan model ML di R 3.4.0 tanpa melaporkan hyperparameter SVM, sementara replikasi memakai SMO Weka dengan kernel polinomial. Untuk memastikan klaim utama tidak gagal hanya karena konfigurasi SVM, SVM + CFS/IG diuji dengan 7 varian SMO (kernel polinomial E1 dengan C 0,1, 1, dan 10, polinomial E2, RBF gamma 0,01 dan 0,1, serta RBF gamma 0,1 dengan C 10) × 2 encoding × 10 seed, pada P0 (subset paper) dan P1 (CFS dan Information Gain di dalam fold). Opsi SMO yang benar-benar dipakai Weka tercatat di `results/logs/m9_svm.json`.

* **Tidak ada satu pun dari 140 run P0 yang mencapai 85,5.** Maksimum 85,19 (kernel default, kedua encoding).
* Kenaikan rata-rata terhadap SVM tanpa FS berkisar -0,54 sampai +1,38 di P0 dan -1,52 sampai +1,28 di P1. Kenaikan terbesar terjadi pada kernel polinomial E2, yang baseline-nya paling lemah (80,94). Ini sama dengan pola M7: FS membantu classifier yang lemah.
* **Tidak ada yang signifikan** setelah Holm atas 42 perbandingan (p Holm minimum 0,082, `results/tables/m9_svm_summary.csv`).

### Rangkuman seluruh asumsi

| Kode | Asumsi | Diuji di | Rentang hasil | Dampak ke kesimpulan |
|---|---|---|---|---|
| A1 | Target num > 0 = sakit | M1 | Satu aturan diuji, hasil 160/137 sama persis dengan paper | Tidak ada. Aturan terkonfirmasi oleh distribusi kelas |
| A2 | Encoding numerik (varian nominal) | M2, M3, M4, M9 | SVM tanpa FS seed 1: 82,83 numerik vs 83,84 nominal. Gain Ratio hanya cocok dengan paper pada nominal, IG/SU hanya pada numerik. SVM + CFS/IG paper (P0): +0,64 numerik vs +0,47 nominal | Mengubah identitas subset, tidak mengubah kesimpulan. Tidak ada varian yang mencapai 85,5 |
| A3 | Search BestFirst (varian GreedyStepwise) | M3, M4 | CFS: 7 fitur di kedua search. Wrapper: jumlah fitur berubah (Decision Tree 5 vs 2), Jaccard antar varian 0,364 sampai 0,775 | Besar untuk subset wrapper, sehingga subset wrapper paper tidak bisa direkonstruksi |
| A4 | Ranker threshold 0 (varian top-k) | M3 | IG dan SU sama persis dengan paper pada threshold 0 numerik. Relief sama persis hanya pada top-12. Gain Ratio pada nominal | Hanya identitas subset filter |
| A5 | Forward/backward = wrapper Logistic + GreedyStepwise (varian stepwise AIC) | M4 | Forward/backward wrapper Logistic: 4 dan 10 fitur. Stepwise AIC: 11 dan 10 fitur. Paper: 5 dan 4. Backward selalu berhenti di 10 sampai 11 fitur pada semua varian | Subset backward 4 fitur di paper tidak terulang di varian mana pun |
| A6 | KNN k = 1, inner fold 5 (varian k = 5, 7 dan inner fold 10) | M4 | KNN memilih 3 sampai 12 fitur. Jaccard terhadap paper maksimum 0,462 | Subset wrapper sensitif, kesimpulan tidak berubah |
| A7 | Fitness evolusioner = akurasi (varian precision) | M5 | Fitness precision menaikkan precision (87,30 sampai 88,19) dengan akurasi lebih rendah. Subset ABC paper rendah pada keduanya (akurasi 75,76, precision 78,26) | Ketidakkonsistenan subset ABC paper bertahan pada kedua fitness |
| A8 | Populasi 20, iterasi 50, 5 seed (varian populasi 40, iterasi 100) | M5 | Rata-rata akurasi 84,92 sampai 85,52. Jaccard terhadap paper 0,28 sampai 0,57 | Tidak ada konfigurasi yang mereproduksi subset paper |
| A9 | Default Weka 3.9.7 (varian RF 10/500 pohon, normalisasi SMO, 7 varian kernel dan C SMO) | M2, M9 | RF 10 pohon -2 poin akurasi. Normalisasi SMO tidak mengubah apa pun. SVM + CFS/IG paper: 0 dari 140 run (7 varian x 2 encoding x 10 seed) mencapai 85,5, maksimum 85,19, kenaikan rata-rata maksimum +1,38 (kernel polinomial E2 dengan baseline lemah 80,94), p Holm minimum 0,082 | Klaim utama tidak tercapai pada konfigurasi SVM mana pun yang diuji |
| A10 | Metrik untuk kelas sakit (varian weighted average) | M2, M9 | Kelas sakit: 2 dari 7 nilai Tabel 6 paper dalam rentang 10 seed. Weighted: 4 dari 7 (sensitivity, F-measure, ROC, PRC). Akurasi tidak terpengaruh. Specificity weighted makin jauh (80,41 vs paper 91,2) | Tidak ada satu cara rata-rata yang membuat semua angka paper cocok. Klaim akurasi tidak terpengaruh |
| A11 | Seed CV 1 (varian seed 1 sampai 10) | M2, M6 | Akurasi SVM tanpa FS 82,83 sampai 84,18 (247/297 = angka paper pada 5 dari 10 seed). Random Forest 81,14 sampai 85,52 | Variasi seed lebih besar dari klaim kenaikan paper |
| A12 | P1 dengan 10 ulangan (wrapper NN 3 ulangan) | M7, M8 | Bias P0 - P1 wrapper NN diestimasi dari 3 seed (+1,54). Uji klaim PRC Bayes Net + NN di P1 hanya 3 seed (p minimum 0,25) | Estimasi NN kurang presisi, kesimpulan umum tidak bergantung padanya |

Tabel yang sama tersedia di `results/tables/m9_assumptions.csv`.

### Temuan M9

1. **Kesimpulan utama replikasi tahan terhadap semua asumsi yang diuji.** Tidak ada variasi encoding, search, threshold, hyperparameter, fitness, atau cara rata-rata metrik yang membuat SVM + CFS mencapai 85,5 atau kenaikan +2,3.
2. **Yang sensitif terhadap asumsi adalah identitas subset, bukan besar efeknya.** Subset wrapper dan evolusioner berubah besar dengan pengaturan, sedangkan efek FS pada akurasi tetap kecil dan tidak signifikan.
3. **Dua asumsi masih menyisakan ketidakpastian:** pilihan rata-rata metrik (A10), karena paper tidak menyebutnya dan tidak ada satu pilihan yang cocok dengan semua angka paper, dan estimasi wrapper NN yang hanya 3 ulangan (A12).

## Struktur

```
replikasi/
├── config/                  experiment.yaml (ASUMSI A1 sampai A12), paper_table4.yaml (FAKTA Tabel 4)
├── data/                    raw/ dan processed/
├── src/hdrep/               __init__.py, jvm.py, data.py, classifiers.py, metrics.py, protocols.py, fs_filter.py, fs_wrapper.py, fs_evolutionary.py, p1.py, nested.py, stats.py
├── demo/                    Demo_Replikasi.ipynb (demo 6 langkah), README.md (panduan)
├── scripts/                 00_check_env.py, 01_data.py, 02_baseline.py, 03_filter.py, 04_wrapper.py, 05a_fitness_table.py, 05_evolutionary.py, 06_grid_p0.py, 06b_report_p0.py, 07_p1.py, 07b_report_p1.py, 08a_5x2cv.py, 08_stats.py, 09_sensitivity_svm.py, 09b_assumptions.py, 07c_nested.py, 07d_report_nested.py, 10_figures.py, 11_laporan_docx.py
├── results/                 logs/, tables/, predictions/, subsets/, figures/
└── tests/                   conftest.py, test_data.py, test_protocols.py, test_fs_filter.py, test_fs_wrapper.py, test_fs_evolutionary.py, test_p1.py, test_nested.py, test_stats.py
```
