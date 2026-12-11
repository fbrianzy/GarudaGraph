# Prediksi Status Starter Timnas Indonesia dengan GNN (Studi Kasus Marselino Ferdinan)

Proyek UAS Graf Sains Data. Status: **feasibility study selesai**, proposal belum dibuat. Ringkasan hasil dan keputusan ada di `feasibility_report.md`, sedangkan daftar tugas tercatat di `docs/STATUS.md`.

Dokumentasi ini merangkum seluruh alur kerja proyek mulai dari akuisisi data FIFA Match Centre, eksplorasi dan pembagian data kronologis, pemodelan knowledge graph dan graf temporal co-starting, eksperimen model (Baseline, MLP, GCN, GraphSAGE, dan ablation), hingga integrasi database graf Neo4j.

---

## 1. Rumusan Masalah

Tugas yang dikerjakan adalah **binary node classification pada graf temporal**: dari daftar pemain (roster) yang didaftarkan Timnas Indonesia senior putra pada suatu laga $t$, model memprediksi siapa yang menjadi **starter** ($y = 1$) dan siapa yang **non-starter** ($y = 0$).

- **Simpul (node):** seluruh pemain yang terdaftar pada daftar laga $t$ (umumnya 23 pemain).
- **Sisi (edge):** pasangan pemain yang pernah sama-sama menjadi starter pada laga-laga sebelum $t$.
- **Bobot sisi:** jumlah laga sebelumnya saat kedua pemain menjadi starter bersama, yaitu $w_{ij}(t) = |\{s < t : i, j \text{ starter di } s\}|$.

**Pertanyaan utama:** apakah struktur jaringan *co-starting* (lewat GNN) membantu memprediksi status starter dibanding riwayat individu pemain saja (heuristik dan MLP), khususnya pada studi kasus Marselino Ferdinan?

---

## 2. Dataset dan Akuisisi Data (`notebooks/01_...`)

### Cakupan dan Sumber
- **Kompetisi:**
  - **Piala Asia AFC 2023** (Jan 2024, 4 laga).
  - **Kualifikasi Piala Dunia 2026 zona AFC** ronde 1 sampai 4 (Okt 2023 sampai Okt 2025, 20 laga).
  - Laga persahabatan (7 laga) dan ASEAN Championship 2024 (4 laga) dikeluarkan dari cakupan dan dicatat di `data/metadata/rejected_matches.csv` untuk audit.
- **Era Marselino:** periode sejak Marselino Ferdinan (`IdPlayer = 475591`) aktif di timnas senior. Tujuh laga saat ia tidak masuk daftar laga tetap disertakan karena target prediksi mencakup seluruh pemain; analisis khusus Marselino hanya memakai 17 laga ketika ia berada di daftar laga.
- **Sumber data:** API publik FIFA Match Centre (`https://api.fifa.com/api/v3`, `IdTeam = 43816`), diambil otomatis dengan jeda 4 detik per request, cache lokal, dan pencatatan checksum SHA-256 di `data/metadata/source_manifest.csv`.

### Pembersihan, Validasi, dan Audit
- **Resolusi ID pemain:** 3 pemain pada data Piala Asia memakai ID alfanumerik FIFA (Yakob Sayuri, Ivar Jenner, Justin Hubner) dan dipetakan tepat satu-ke-satu ke ID numerik kualifikasi (`data/metadata/player_aliases.csv`).
- **Validasi integritas:** 0 nilai hilang; setiap laga tepat 11 starter; tidak ada pemain ganda per laga; tidak ada tanggal laga kembar; cadangan yang masuk selalu berasal dari bangku. Satu laga (Indonesia vs Filipina, 11 Jun 2024) memiliki roster 22 pemain di data FIFA dan dipakai apa adanya.
- **Audit terhadap PDF AFC:** 4 laga Piala Asia 2023 dicocokkan terhadap transkripsi manual PDF resmi AFC (`data/pilot/timnas_pilot_afc.csv`). Daftar 11 starter **100% identik** di keempat laga; perbedaan hanya pada ukuran roster (AFC mencantumkan 26 pemain, FIFA 23 pemain; selisihnya selalu berstatus non-starter). Dataset memakai definisi roster FIFA agar konsisten di seluruh 24 laga (`data/metadata/audit_pilot_afc_vs_fifa.csv`).

### Ringkasan Dataset

| Metrik | Piala Asia 2023 | Kualifikasi PD 2026 | Gabungan |
|---|---|---|---|
| Jumlah laga | 4 | 20 | 24 |
| Periode | 2024-01-15 s.d. 2024-01-28 | 2023-10-12 s.d. 2025-10-11 | 2023-10-12 s.d. 2025-10-11 |
| Observasi pemain-laga | 92 | 459 | 551 |
| Pemain unik | 25 | 54 | 54 |
| Starter (label 1) | 44 | 220 | 264 |
| Non-starter (label 0) | 48 (14 sub, 34 tidak main) | 239 (99 sub, 140 tidak main) | 287 (113 sub, 174 tidak main) |
| Rasio starter | 0,478 | 0,479 | 0,479 |

> **Ketentuan penggunaan data FIFA:** FIFA Terms of Service (diperbarui 27 Jan 2026) mengizinkan penggunaan non-komersial pribadi (pasal 5.3) dan melarang distribusi ulang konten tanpa izin tertulis (pasal 5.3, 6.2). Data mentah `data/raw/fifa/` tidak dibagikan dan masuk `.gitignore`. Sebelum mengunggah `data/processed/` ke GitHub publik, konfirmasikan dulu ke dosen.

---

## 3. EDA, Cold Start, dan Split Kronologis (`notebooks/02_...`)

### Dinamika Skuad dan Pergantian Pelatih
- **Pelatih:** Shin Tae-yong melatih 18 laga pertama (Okt 2023 – Nov 2024) dan Patrick Kluivert melatih 6 laga terakhir (Mar – Okt 2025), sehingga Kualifikasi Ronde 3 terbagi ke dua era pelatih.
- **Risiko *cold start*:** ronde 2 menambah 15 pemain baru (39,5%), Piala Asia 0 pemain baru, ronde 3 menambah 12 pemain baru (30,0%), dan ronde 4 menambah 2 pemain baru (7,4%).

### Split Kronologis (Ditetapkan Sebelum Modeling)
Data diurutkan berdasarkan waktu lintas kompetisi agar riwayat pemain berlanjut secara alami (`data/metadata/split_manifest.csv`):

| Split | Laga | Periode | Observasi | Starter / Non-starter | Cakupan Tahap |
|---|---|---|---|---|---|
| **Train** | 12 | 2023-10-12 s.d. 2024-06-11 | 275 | 132 / 143 | Kualifikasi R1, R2, Piala Asia 2023 |
| **Validation** | 4 | 2024-09-05 s.d. 2024-10-15 | 92 | 44 / 48 | Kualifikasi R3 (awal) |
| **Test** | 8 | 2024-11-15 s.d. 2025-10-11 | 184 | 88 / 96 | Kualifikasi R3 (2 laga Shin, 4 laga Kluivert), R4 (2 laga Kluivert) |

- **Studi kasus Marselino Ferdinan:** masuk roster di 17 dari 24 laga. Pada **train** ia selalu starter (8/8), pada **validation** menjadi rotasi (1/4 starter), dan pada **test** starter 3/5 kali (setiap kali non-starter, ia masuk sebagai pengganti). Model tidak pernah melihat Marselino berlabel 0 saat training.

---

## 4. Knowledge Graph dan Graf Temporal Co-starting (`notebooks/03_...`)

### 4.1 Knowledge Graph Semantik (`data/processed/kg_triples.csv`)
Terdiri dari **6 jenis simpul** (`Player` 54, `Match` 24, `Opponent` 9, `Position` 4, `Competition` 2, `Coach` 2) dan **6 jenis relasi** dengan total **941 triple**:

| Relasi | Arah | Jumlah | Keterangan |
|---|---|---|---|
| `REGISTERED_FOR` | `Player` $\rightarrow$ `Match` | 551 | Pemain masuk daftar laga |
| `STARTED_IN` | `Player` $\rightarrow$ `Match` | 264 | **Label target** (tidak masuk input graf model) |
| `PLAYS_AS` | `Player` $\rightarrow$ `Position` | 54 | Posisi tersering pemain (deskriptif) |
| `AGAINST` | `Match` $\rightarrow$ `Opponent` | 24 | Lawan tanding |
| `PART_OF` | `Match` $\rightarrow$ `Competition` | 24 | Kompetisi |
| `COACHED_BY` | `Match` $\rightarrow$ `Coach` | 24 | Pelatih kepala pada laga tersebut |

### 4.2 Snapshot Graf Temporal (`nodes.csv`, `edges.csv`)
Menghasilkan **551 baris node** dan **2.735 baris edge tak berarah** di seluruh 24 snapshot laga. Seluruh 14 fitur node dan bobot edge dihitung **ketat dari laga sebelum tanggal target** (`history.match_date < target.match_date`):

- **Riwayat keterlibatan & starter:** `prior_squad_count`, `prior_starts`, `prior_start_rate`, `prior_sub_apps`.
- **Performa/keterlibatan terkini:** `starts_last_5`, `squad_last_5`, `started_last_match`.
- **Konteks kompetisi & pelatih:** `comp_prior_starts`, `coach_prior_starts`.
- **Status pemain baru & posisi historis:** `cold_start`, `pos_GK`, `pos_DF`, `pos_MF`, `pos_FW` (posisi yang tercatat pada laga target tidak dipakai untuk mencegah *leakage*).

### 4.3 Tes Otomatis Anti-Leakage & Statistik Graf
- **Tes A (cutoff waktu):** mengacak label, status sub, dan posisi pada laga target beserta seluruh laga sesudahnya menghasilkan snapshot yang identik.
- **Tes B & C (bobot & node terisolasi):** diverifikasi dengan *fixture* sintetis bahwa bobot co-starting tidak terhitung ganda dan pemain baru tanpa edge tetap hadir di tabel node.
- **Node terisolasi:** rata-rata 31% di train, 12% di validation, dan 18% di test (tertinggi 30% pada laga perdana Kluivert vs Australia, 20 Mar 2025).
- **Homophily label (analisis pascalaga):** pada 20 dari 23 snapshot yang memiliki edge, proporsi edge starter–starter berada di atas harapan acak, tetapi selisihnya kecil (rata-rata 0,09).
- **Ego network Marselino (sebelum 15 Nov 2024):** terhubung ke 22 rekan starter dengan total bobot 90 (terkuat: Justin Hubner 9 laga, Rafael Struick 8, Rizky Ridho 7, Ernando Ari 7). Sebanyak 19 dari 22 rekan (bobot 82/90) masih muncul di periode test.

---

## 5. Eksperimen Model dan Hasil (`notebooks/04_...`)

### Protokol Pelatihan dan Evaluasi
- **Pencegahan leakage:** `StandardScaler` di-fit hanya pada data train. Snapshot test memakai skema *walk-forward* (riwayat laga test yang sudah lewat boleh memperbarui fitur/edge laga berikutnya tanpa melatih ulang bobot model).
- **Arsitektur setara:** 2 lapis transformasi (`Linear` / `GCNConv` / `SAGEConv`) dengan 32 unit tersembunyi, ReLU, dropout 0,3, dan 1 logit output. Optimizer Adam (`lr = 0.01`, `weight_decay = 5e-4`), early stopping berdasarkan validation loss (`patience = 30`), threshold dipilih dari Macro F1 validation.
- **Reproduksibilitas:** seluruh model saraf dijalankan pada **5 seed (0–4)** dan dilaporkan rata-rata $\pm$ simpangan baku.

### Hasil pada 8 Laga Test (184 Observasi: 96 Non-starter, 88 Starter)

| Model | Macro F1 | Accuracy | ROC-AUC | Precision@11 | F1 Non-starter | F1 Starter |
|---|---|---|---|---|---|---|
| Mayoritas (non-starter) | 0,343 | 0,522 | 0,562* | 0,523* | 0,686 | 0,000 |
| **Heuristik (`prior_start_rate`)** | **0,701** | **0,701** | 0,715 | 0,670 | **0,709** | 0,693 |
| Ablation: GCN tanpa edge | 0,688 $\pm$ 0,024 | 0,689 $\pm$ 0,023 | **0,750 $\pm$ 0,011** | 0,693 $\pm$ 0,008 | 0,667 $\pm$ 0,034 | **0,708 $\pm$ 0,016** |
| MLP | 0,673 $\pm$ 0,016 | 0,675 $\pm$ 0,015 | 0,738 $\pm$ 0,010 | 0,698 $\pm$ 0,006 | 0,651 $\pm$ 0,032 | 0,694 $\pm$ 0,013 |
| GraphSAGE (unweighted) | 0,650 $\pm$ 0,054 | 0,662 $\pm$ 0,043 | 0,740 $\pm$ 0,016 | 0,673 $\pm$ 0,020 | 0,669 $\pm$ 0,099 | 0,630 $\pm$ 0,084 |
| GCN weighted | 0,625 $\pm$ 0,076 | 0,643 $\pm$ 0,055 | 0,721 $\pm$ 0,025 | **0,702 $\pm$ 0,026** | 0,667 $\pm$ 0,048 | 0,583 $\pm$ 0,159 |
| Ablation: GCN unweighted | 0,524 $\pm$ 0,095 | 0,575 $\pm$ 0,052 | 0,684 $\pm$ 0,020 | 0,682 $\pm$ 0,025 | 0,626 $\pm$ 0,056 | 0,422 $\pm$ 0,242 |

*\*Untuk baseline mayoritas, ROC-AUC dan Precision@11 tidak bermakna karena skor konstan.*

### Interval Kepercayaan Bootstrap 95% (2.000 Resampling per Laga Test, Seed 0)
- **Heuristik:** 0,701 `[0,619 – 0,782]`
- **GraphSAGE (unweighted):** 0,699 `[0,630 – 0,774]`
- **MLP:** 0,665 `[0,593 – 0,738]`
- **GCN weighted:** 0,514 `[0,428 – 0,603]`

### Ringkasan Temuan Eksperimen
1. **Belum ada model yang melampaui heuristik** pada Macro F1 (0,701), dan interval bootstrap antarmodel tumpang tindih lebar karena jumlah laga test kecil (8 laga).
2. **Struktur graf belum terbukti membantu:** menghapus seluruh edge (*GCN tanpa edge*) justru meningkatkan Macro F1 dibanding *GCN weighted*. Homophily yang lemah (0,09 di atas acak), rotasi skuad di era Kluivert, serta ukuran validation yang kecil (4 laga) membuat agregasi tetangga dan pemilihan threshold kurang stabil.
3. **Peringkat skor (tanpa threshold):** pada Precision@11, *GCN weighted* (0,702) dan *MLP* (0,698) sedikit di atas heuristik (0,670).
4. **Analisis Marselino (5 laga test: 3 starter, 2 non-starter):**
   - **Heuristik (3/5 benar):** selalu menebak starter, salah di dua laga melawan Jepang.
   - **MLP (3/5 benar):** benar di Jepang 2024, Australia, dan Bahrain; salah di Arab Saudi dan Jepang 2025.
   - **GCN weighted (3/5 benar):** benar di kedua laga Jepang dan Arab Saudi; salah di Australia dan Bahrain.
   - **GraphSAGE (2/5 benar):** hanya benar di kedua laga Jepang.

---

## 6. Integrasi Knowledge Graph ke Neo4j (`notebooks/05_...`)

Notebook 05 memuat `kg_triples.csv` ke Neo4j Community (versi teruji 5.26.34) khusus untuk **penyimpanan, audit, dan eksplorasi query Cypher** (bukan input training GNN agar tidak terjadi leakage).

- **Data termuat & tervalidasi 100% terhadap CSV:** 54 node `Player`, 24 `Match`, 9 `Opponent`, 4 `Position`, 2 `Competition`, 2 `Coach`, 941 relasi inti, ditambah **1.320 relasi turunan `CO_STARTED`** (24 laga $\times$ 55 pasangan starter).
- **Eksplorasi Cypher utama:**
  1. **Top starter keseluruhan:** Rizky Ridho (17/23, rasio 0,74), Jay Idzes (15/16, 0,94), Rafael Struick (15/21, 0,71), Justin Hubner (14/15, 0,93), Thom Haye (12/15, 0,80), Marselino Ferdinan (12/17, 0,71).
  2. **Riwayat Marselino per tahap & pelatih:** 8/8 starter bersama Shin Tae-yong di Piala Asia dan Kualifikasi R2, turun menjadi 2/6 di R3 bersama Shin, lalu 2/3 bersama Kluivert di R3.
  3. **Verifikasi silang co-starting:** query Cypher dengan filter `m.date < date('2024-11-15')` menghasilkan 22 rekan dengan total bobot 90 — **identik** dengan perhitungan pandas di notebook 03.
  4. **Pasangan starter tersering (seluruh 24 laga):** Jay Idzes–Calvin Verdonk, Marselino–Justin Hubner, Rizky Ridho–Justin Hubner, dan Thom Haye–Jay Idzes (masing-masing 11 laga bersama).

---

## 7. Daftar Istilah

**Status pemain di satu laga**

| Istilah | Artinya | Label |
|---|---|---|
| Daftar laga / roster | 23 pemain yang didaftarkan untuk satu laga (11 starter + 12 cadangan) | – |
| Starter | Pemain yang main dari menit pertama | 1 |
| Non-starter | Semua pemain di daftar laga yang bukan starter | 0 |
| Cadangan dimainkan | Non-starter yang masuk di tengah laga sebagai pengganti | 0 |
| Cadangan tidak dimainkan | Non-starter yang duduk di bangku sampai laga selesai | 0 |
| Tidak di roster / tidak dipanggil | Pemain tidak masuk daftar laga, jadi tidak ikut diprediksi | bukan data |

**Graf**

| Istilah | Artinya |
|---|---|
| Co-starting | Dua pemain sama-sama starter di laga yang sama |
| Bobot edge | Berapa kali dua pemain pernah starter bersama sebelum laga yang ditebak |
| Snapshot | Graf untuk satu laga: node = pemain di daftar laga itu, edge = riwayat co-starting sebelum laga itu |
| Node terisolasi / cold start | Pemain yang belum pernah starter bersama siapa pun di dataset (misalnya pemain baru), sehingga tidak punya edge |
| Ego network | Graf yang berpusat pada satu pemain (Marselino) beserta semua rekan starter-nya |

**Evaluasi**

| Istilah | Artinya |
|---|---|
| Train / validation / test | 12 laga pertama untuk melatih model, 4 laga berikutnya untuk memilih model, 8 laga terakhir untuk menguji |
| Heuristik | Tebakan tanpa model: makin sering pemain starter sebelumnya, makin besar kemungkinan ditebak starter |
| Ablation | Versi model yang sengaja dikurangi bagiannya (misalnya edge dihapus) untuk melihat pengaruh graf |
| Macro F1 | Nilai ketepatan yang adil untuk kelas starter dan non-starter (0 sampai 1, makin tinggi makin baik) |
| Precision@11 | Rata-rata proporsi starter aktual di antara 11 pemain berskor tertinggi per laga (tanpa threshold) |
| Leakage | Model tanpa sengaja memakai informasi dari laga yang ditebak atau laga sesudahnya; dicegah dan dites di notebook 03 |

---

## 8. Struktur Folder

```text
notebooks/
  01_*.ipynb            Akuisisi data FIFA Match Centre, resolusi ID, validasi, audit pilot AFC
  02_*.ipynb            Preprocessing, EDA, analisis cold start, penetapan split kronologis
  03_*.ipynb            Knowledge graph (kg_triples), snapshot temporal, tes anti-leakage, visualisasi graf
  04_*.ipynb            Eksperimen Baseline, MLP, GCN, GraphSAGE, ablation, bootstrap CI, analisis Marselino
  05_*.ipynb            Integrasi knowledge graph ke Neo4j, validasi, dan query Cypher

data/
  pilot/                timnas_pilot_afc.csv (transkripsi manual PDF AFC, khusus audit)
  raw/fifa/             Cache JSON mentah API FIFA (masuk .gitignore, tidak dibagikan)
  processed/            matches.csv, lineups.csv, lineups_with_split.csv, players.csv,
                        labels.csv, nodes.csv, edges.csv, kg_triples.csv
  metadata/             source_manifest.csv, rejected_matches.csv, player_aliases.csv,
                        audit_pilot_afc_vs_fifa.csv, split_manifest.csv

outputs/
  figures/              02_komposisi_roster.png, 02_marselino_status.png, 03_ontologi_kg.png,
                        03_statistik_snapshot.png, 03_heatmap_jpn_2024.png,
                        03_ego_marselino_radial.png, 03_bar_costarting_marselino.png,
                        04_perbandingan_model.png, 04_confusion_matrix.png,
                        04_marselino_test_scores.png
  metrics/              graph_stats_per_snapshot.csv, marselino_costarting.csv,
                        test_metrics_per_seed.csv, test_metrics_summary.csv,
                        training_history.csv, bootstrap_ci_macro_f1.csv,
                        neo4j_top_pasangan_costarting.csv
  predictions/          test_predictions_seed0.csv, marselino_test.csv
  checkpoints/          Bobot model PyTorch per seed (masuk .gitignore, tidak dibagikan)

docs/                   STATUS.md, neo4j_queries.cypher
feasibility_report.md   Ringkasan hasil studi kelayakan dan keputusan desain
```

---

## 9. Cara Menjalankan

### Prasyarat & Lingkungan Teruji
- Python `3.11.0`
- Pustaka teruji: `pandas 2.2.1`, `numpy 1.26.4`, `networkx 3.4.2`, `matplotlib 3.7.5`, `scikit-learn 1.6.1`, `torch 2.6.0`, `torch-geometric 2.6.1`, `requests 2.32.5`, `neo4j 6.4.1`.

### Langkah Eksekusi
1. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan notebook di folder `notebooks/` secara berurutan dari **01 sampai 04**:
   - Notebook 01 akan mengambil data dari API FIFA apabila `data/raw/fifa/` masih kosong (butuh internet, sekitar 2 menit dengan jeda 4 detik per request).
   - Notebook 04 melatih seluruh model pada CPU dalam beberapa menit.
3. Jalankan **Notebook 05 (opsional, butuh Docker & Neo4j)**:
   - Salin `.env.example` menjadi `.env` di root proyek dan isi kredensial (file `.env` masuk `.gitignore`):
     ```env
     NEO4J_URI=bolt://localhost:7687
     NEO4J_USER=neo4j
     NEO4J_PASSWORD=<password>
     ```
   - Jalankan container Neo4j **dengan batas memori 1 GB** agar tidak membebani RAM laptop:
     ```bash
     docker run -d --name neo4j-timnas --memory 1g \
       -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 \
       -e NEO4J_AUTH=neo4j/<password> \
       -e NEO4J_server_memory_heap_max__size=512m \
       -e NEO4J_server_memory_pagecache_size=128m \
       -v neo4j-timnas-data:/data \
       neo4j:5-community
     ```
   - Buka Neo4j Browser di `http://localhost:7474` dan jalankan notebook 05. Contoh query tambahan tersedia di `docs/neo4j_queries.cypher`.
   - Setelah selesai, hentikan container dengan `docker stop neo4j-timnas` (dan nyalakan lagi nanti dengan `docker start neo4j-timnas`).

---

## 10. Keterbatasan dan Yang Belum Dikerjakan

### Keterbatasan Teknis Saat Ini
- Ukuran dataset kecil (24 laga; hanya 4 laga validation dan 8 laga test), sehingga pemilihan checkpoint/threshold sensitif dan selisih antarmodel belum signifikan secara statistik.
- Pergantian pelatih dari Shin Tae-yong ke Patrick Kluivert di tengah periode test serta tingginya rotasi pemain baru (*cold start*) melemahkan relevansi riwayat *co-starting* lama.
- Perbedaan ukuran roster FIFA (23 pemain) vs PDF AFC (26 pemain) pada 4 laga Piala Asia 2023.

### Daftar Tugas yang Belum Dikerjakan
- Pengecekan kebaruan topik di repositori kompetisi.
- Penyusunan proposal, laporan kemajuan, `DATA_CARD`, dan `AI_USAGE`.
- Persetujuan judul dan sumber data FIFA oleh dosen, pelengkapan identitas anggota, repositori GitHub, serta formulir penggunaan AI.