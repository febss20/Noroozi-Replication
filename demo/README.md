## Isi demo

Setiap hasil yang dihitung ulang di notebook dicocokkan otomatis dengan tabel di `results/tables/`.

1. Data sama dengan paper (checksum, 303 → 297, 160/137).
2. Baseline SVM 247/297 dan efek ganti seed (SVM dan Random Forest, 10 seed).
3. Kebocoran FS: wrapper KNN + J48 dengan P0 (84,85%) lawan P1 (79,46%) pada seed 1.
4. Lanskap 8.191 subset: subset CFS paper 82,83% (peringkat 734), ABC paper 75,76% (peringkat 6.406), optimum 85,52%.
5. McNemar SVM + CFS lawan SVM (3 pasien diperbaiki, 3 dirusak, p = 1) dan ringkasan hasil tersimpan (bias P0 - P1, nested CV, koreksi Holm).
6. Tes otomatis (21 tes).

## Versi yang sudah diuji

| Komponen | Versi |
|---|---|
| Python | 3.13 (diuji dengan 3.13.17) |
| Java | OpenJDK 21 (Java 11 atau lebih baru seharusnya bisa) |
| Weka | 3.9.7, dibawa oleh python-weka-wrapper3 0.3.3 |
| JPype1 | 1.7.1 |

Gunakan Python 3.13. JPype1 1.7.1 belum punya wheel untuk Python 3.15 di Windows, sehingga pip mencoba mengompilasinya sendiri dan gagal karena butuh Apache Ant. Python 3.14 punya wheel, tetapi belum kami uji.

## Linux dan macOS

Periksa Java. Harus Java 11 atau lebih baru. Jika belum ada, pasang OpenJDK (misalnya `sudo apt install openjdk-21-jdk` di Ubuntu).

```bash
java -version
```

Buat virtual environment dengan Python 3.13:

```bash
python3.13 -m venv .venv
```

```bash
.venv/bin/python -m pip install --upgrade pip setuptools wheel
```

```bash
.venv/bin/python -m pip install -r requirements.txt -r requirements-demo.txt
```

Jalankan tes. Jika 21 tes lulus, Weka dan JVM siap.

```bash
.venv/bin/python -m pytest -q tests
```

Buka notebook dengan Jupyter dari venv agar kernel memakai Python yang sama:

```bash
.venv/bin/jupyter notebook demo/Demo_Replikasi.ipynb
```

## Windows (PowerShell)

### 1. Pasang Python 3.13 dan Java

Pasang Python 3.13 dari python.org. Python versi lain yang sudah ada tidak perlu dicopot. Pastikan launcher `py` mengenali versi 3.13:

```bash
py -3.13 -V
```

Periksa Java. Harus Java 11 atau lebih baru. Kami menguji dengan JDK 21.

```bash
java -version
```

Jika Java tidak ditemukan atau JVM gagal menyala di langkah 4, pasang JDK 21 (misalnya Eclipse Temurin 21), lalu arahkan `JAVA_HOME` ke folder instalasinya untuk sesi PowerShell yang sedang dipakai. Sesuaikan path di bawah dengan folder di laptop masing-masing.

```bash
$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-21"
```

### 2. Pastikan file data tidak berubah menjadi CRLF

Git di Windows biasanya mengubah akhir baris LF menjadi CRLF saat checkout. Akibatnya checksum file data mentah berbeda dari file UCI, tes `test_raw_checksum_matches_recorded` gagal, dan langkah 1 demo tampil BERBEDA. File `.gitattributes` di root repo sudah mencegah hal ini untuk clone baru. Untuk clone yang dibuat sebelum aturan itu ada, ambil ulang file datanya dari root repo:

```bash
git pull
```

```bash
Remove-Item data\raw\processed.cleveland.data
```

```bash
git checkout -- data/raw/processed.cleveland.data
```

### 3. Buat virtual environment

Jika sebelumnya sudah ada `.venv` yang dibuat dengan Python lain, hapus dulu:

```bash
Remove-Item -Recurse -Force .venv
```

```bash
py -3.13 -m venv .venv
```

Pastikan hasilnya `Python 3.13.x`:

```bash
.venv\Scripts\python.exe -V
```

```bash
.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
```

```bash
.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-demo.txt
```

Venv tidak perlu diaktifkan. Semua perintah memanggil `python.exe` di dalam `.venv` secara langsung, jadi pengaturan Execution Policy PowerShell tidak berpengaruh.

### 4. Jalankan tes

```bash
.venv\Scripts\python.exe -m pytest -q tests
```

Hasil yang diharapkan `21 passed`. Jika di atas hasil tes muncul potongan traceback seperti `File "...\pytest\__main__.py", line 9`, itu berasal dari modul faulthandler Python yang ikut mencetak sinyal internal JVM saat Weka dinyalakan di Windows. Selama baris terakhir menunjukkan semua tes lulus, potongan itu tidak perlu dipedulikan. Untuk menyembunyikannya:

```bash
.venv\Scripts\python.exe -m pytest -q -p no:faulthandler tests
```

### 5. Buka notebook

```bash
.venv\Scripts\jupyter.exe notebook demo\Demo_Replikasi.ipynb
```

## Saat demo

* Pilih *Kernel → Restart & Run All*.
* JVM hanya bisa dinyalakan sekali per kernel, jadi restart kernel sebelum mengulang demo.
* Variabel `DEMO_SEED` di sel persiapan bisa diganti 1 sampai 10. Langkah 3 tetap dicocokkan dengan hasil tersimpan untuk seed tersebut.
* Tanpa internet, langkah 1 tetap berjalan dan hanya melewati unduh ulang dari UCI.

## Masalah yang sudah diketahui

| Gejala | Penyebab | Solusi |
|---|---|---|
| `Failed building wheel for JPype1`, `Could not find ANT_EXECUTABLE` | Python 3.15, belum ada wheel JPype1 | Buat ulang venv dengan Python 3.13 (Windows langkah 3) |
| Tes checksum gagal, hash diawali `13f2c7cc` | File data berubah menjadi CRLF oleh Git | Ambil ulang file data (Windows langkah 2) |
| JVM gagal menyala | Java tidak ditemukan atau versi tidak cocok | Pasang JDK 21 dan atur `JAVA_HOME` (Windows langkah 1) |
| Sel notebook error setelah dijalankan ulang tanpa restart | JVM tidak bisa dinyalakan dua kali | *Kernel → Restart & Run All* |
| Kernel notebook tidak menemukan `weka` | Jupyter yang dibuka bukan dari `.venv` | Buka Jupyter lewat perintah di Windows langkah 5 |
