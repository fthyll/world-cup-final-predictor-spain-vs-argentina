# 🏆 World Cup Final Predictor: Spain 🇪🇸 vs Argentina 🇦🇷

Prediksi hasil pertandingan **Final Piala Dunia** antara **Spanyol** dan **Argentina** menggunakan kombinasi **Elo Rating System** dan **Distribusi Poisson** berdasarkan 51.737+ data pertandingan internasional historis.

---

## 📋 Daftar Isi

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Metodologi](#-metodologi)
  - [1. Elo Rating System](#1-elo-rating-system)
  - [2. Distribusi Poisson](#2-distribusi-poisson)
- [Hasil Run](#-hasil-run)
  - [Eksplorasi Data](#eksplorasi-data)
  - [Rating Elo](#rating-elo)
  - [Head-to-Head](#head-to-head)
  - [Prediksi Poisson](#prediksi-poisson)
  - [Probabilitas Juara](#probabilitas-juara)
  - [Faktor Pendukung](#faktor-pendukung)
  - [Kesimpulan](#kesimpulan)
- [Tech Stack](#-tech-stack)
- [Cara Menjalankan](#-cara-menjalankan)

---

## 🎯 Overview

| Item | Detail |
|---|---|
| **Pertandingan** | Final Piala Dunia |
| **Tim 1** | 🇪🇸 Spanyol |
| **Tim 2** | 🇦🇷 Argentina |
| **Dataset** | 51.737 pertandingan (1872-2026) |
| **Metode** | Elo Rating + Distribusi Poisson |
| **Library** | Pandas, NumPy, Matplotlib, Seaborn, KaggleHub |

---

## 📊 Dataset

Dataset diambil dari Kaggle: **[all-international-football-results](https://www.kaggle.com/datasets/patateriedata/all-international-football-results)** oleh `patateriedata`.

**File yang digunakan:**
- `all_matches.csv` — 51.737 pertandingan internasional
- `countries_names.csv` — 290 negara

**Kolom dataset:**

| Kolom | Tipe | Deskripsi |
|---|---|---|
| `date` | object | Tanggal pertandingan |
| `home_team` | object | Tim tuan rumah |
| `away_team` | object | Tim tamu |
| `home_score` | int64 | Gol tuan rumah |
| `away_score` | int64 | Gol tamu |
| `tournament` | object | Jenis turnamen |
| `country` | object | Negara lokasi |
| `neutral` | bool | Venue netral atau tidak |

**Statistik dasar:**
```
home_score:  mean=1.94,  std=1.81,  max=31
away_score:  mean=0.98,  std=1.20,  max=15
```

**Tidak ada missing values** pada seluruh kolom.

---

## 🧠 Metodologi

### 1. Elo Rating System

Sistem rating yang dirancang oleh **Arpad Elo** (sejarahnya untuk catur, kini banyak dipakai di sepak bola). Rating awal setiap tim = **1500**. Setelah setiap pertandingan, rating berubah berdasarkan selisih antara hasil aktual dan hasil yang diharapkan.

**Formula Expected Score:**
$$E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}$$

**Update Rating:**
$$R_A' = R_A + K \cdot (S_A - E_A)$$

Dimana:
- `R_A` = rating tim A
- `E_A` = expected score tim A
- `S_A` = actual score (1=menang, 0.5=seri, 0=kalah)
- `K` = koefisien (digunakan **K=32**)

**Implementasi (potongan kode):**
```python
def calculate_elo_rating(team_matches, team_name, k=32, initial_elo=1500):
    ratings = {}
    current_rating = initial_elo
    team_matches = team_matches.sort_values('date')

    for _, match in team_matches.iterrows():
        is_home = match['home_team'] == team_name
        opponent = match['away_team'] if is_home else match['home_team']

        team_score = match['home_score'] if is_home else match['away_score']
        opponent_score = match['away_score'] if is_home else match['home_score']

        opponent_rating = ratings.get(opponent, initial_elo)
        expected = 1 / (1 + 10 ** ((opponent_rating - current_rating) / 400))

        if team_score > opponent_score:
            actual = 1
        elif team_score == opponent_score:
            actual = 0.5
        else:
            actual = 0

        current_rating = current_rating + k * (actual - expected)
        ratings[team_name] = current_rating

        if opponent not in ratings:
            ratings[opponent] = initial_elo

    return ratings.get(team_name, initial_elo)
```

### 2. Distribusi Poisson

Digunakan untuk memodelkan **jumlah gol** yang dicetak sebuah tim. Pertandingan sepak bola adalah proses Poisson yang baik karena:
- Gol terjadi secara **independen** dalam interval waktu tertentu
- Probabilitas 2 gol di menit yang sama sangat kecil

**Formula Poisson:**
$$P(X = k) = \frac{\lambda^k \cdot e^{-\lambda}}{k!}$$

Dimana `λ` (lambda) adalah **expected goals** yang dihitung dari rasio rating Elo:
$$\lambda_{Spain} = \frac{R_{Spain}}{R_{Argentina}} \times 0.9$$

**Implementasi:**
```python
def poisson_prob(lam, k):
    if lam == 0:
        return 1 if k == 0 else 0
    return (math.exp(-lam) * (lam ** k)) / math.factorial(k)
```

**Koreksi head-to-head:** λ Spain & Argentina dikoreksi dengan rasio win-rate dari 15 pertemuan historis, dengan baseline 33% (imbang sempurna).

---

## 📈 Hasil Run

### Eksplorasi Data

```
📊 Total pertandingan        : 51.737
🌍 Total negara              : 290
🇪🇸 Total pertandingan Spanyol   : 790
🇦🇷 Total pertandingan Argentina : 1.115
```

**Missing values: 0 di semua kolom** ✅

#### Distribusi Pertandingan per Tahun

![Distribusi Pertandingan](images/01-distribusi-pertandingan.png)

*Bar chart distribusi jumlah pertandingan Spanyol (kiri, merah) dan Argentina (kanan, biru) per tahun.*

---

### Rating Elo

```
🇪🇸 Rating Elo Spanyol   : 1780.48
🇦🇷 Rating Elo Argentina : 1784.77
📊 Selisih rating: 4.28
```

![Rating Elo](images/02-rating-elo.png)

*Bandingkan rating Elo kedua tim. Argentina sedikit lebih tinggi (4.28 poin).*

---

### Head-to-Head

```
⚔️ Total pertandingan: 15

📊 Rekor:
🇪🇸 Spanyol menang   : 7 (46.7%)
🇦🇷 Argentina menang : 6 (40.0%)
🤝 Seri              : 2 (13.3%)

⚽ Gol:
🇪🇸 Spanyol   : 20 (rata-rata 1.33/pertandingan)
🇦🇷 Argentina : 18 (rata-rata 1.20/pertandingan)
```

![Head-to-Head](images/03-head-to-head.png)

*Kiri: Pie chart rekor head-to-head. Kanan: Line chart skor per pertandingan ke-n.*

---

### Prediksi Poisson

#### Expected Goals

```
🇪🇸 Expected Goals Spanyol   : 0.93
🇦🇷 Expected Goals Argentina : 0.92
```

#### Heatmap Probabilitas Skor

![Heatmap Probabilitas](images/04-heatmap-probabilitas.png)

*Heatmap probabilitas setiap kemungkinan skor (0-6 gol). Skor 0-0, 1-0, dan 0-1 paling hijau (probabilitas tertinggi).*

---

### Probabilitas Juara

**Sebelum Adu Penalti (90 menit + extra time):**
```
🇪🇸 Spanyol menang   : 34.22%
🇦🇷 Argentina menang : 33.49%
🤝 Seri (lanjut penalti): 32.28%
```

**Setelah Adu Penalti (asumsi 50:50):**
```
🇪🇸 Spanyol JUARA   : 50.36%
🇦🇷 Argentina JUARA : 49.63%
```

#### 10 Skor Paling Mungkin

| Rank | Skor | Probabilitas |
|------|------|--------------|
| 1    | 0-0  | 15.63%       |
| 2    | 1-0  | 14.61%       |
| 3    | 0-1  | 14.40%       |
| 4    | 1-1  | 13.46%       |
| 5    | 2-0  | 6.83%        |
| 6    | 0-2  | 6.63%        |
| 7    | 2-1  | 6.29%        |
| 8    | 1-2  | 6.20%        |
| 9    | 2-2  | 2.90%        |
| 10   | 3-0  | 2.13%        |

![Hasil Prediksi](images/05-hasil-prediksi.png)

*Kiri: Pie chart probabilitas juara. Kanan: Bar chart 5 skor paling mungkin.*

---

### Faktor Pendukung

#### Performa di Piala Dunia
```
🇪🇸 Spanyol   : 206 pertandingan
🇦🇷 Argentina : 267 pertandingan
```

#### Win Rate 10 Pertandingan Terakhir
```
🇪🇸 Spanyol   : 80.0%
🇦🇷 Argentina : 90.0%
```

#### Performa di Venue Netral
```
🇪🇸 Spanyol   : 147 pertandingan (18.6% dari total)
🇦🇷 Argentina : 318 pertandingan (28.5% dari total)
```

#### Tren Performa (2014-2026)
```
🇪🇸 Rating Elo Spanyol (2014-2026)   : 1779.46
🇦🇷 Rating Elo Argentina (2014-2026) : 1784.30
```

![Faktor Pendukung](images/06-faktor-pendukung.png)

*Dashboard 4-panel: Win Rate 10 terakhir, Rating Elo modern, Pengalaman Piala Dunia, dan Venue Netral.*

---

## 🏆 Kesimpulan

```
🎯 JUARA PREDIKSI: SPANYOL 🇪🇸
📊 Probabilitas: 50.4%
⚽ Skor paling mungkin: 0 - 0
```

### Faktor Penentu
- ✅ Argentina memiliki **rating Elo lebih tinggi** (1784.77 vs 1780.48)
- ✅ Argentina memiliki **performa 10 pertandingan terakhir lebih baik** (90% vs 80%)
- ✅ Argentina memiliki **pengalaman Piala Dunia lebih banyak** (267 vs 206)
- ✅ Spanyol **unggul dalam rekor head-to-head** (7-6-2)

![Juara Final](images/07-juara-final.png)

*Donut chart probabilitas juara final — hasilnya sangat ketat: Spanyol 50.36% vs Argentina 49.63%.*

> ⚠️ **Catatan:** Prediksi ini murni statistik berdasarkan data historis. Adu penalti diasumsikan 50:50. Tidak ada jaminan akurasi 100% karena sepak bola dipengaruhi banyak faktor non-statistik (kebugaran pemain, cuaca, taktik, dll).

---

## 🛠️ Tech Stack

- **Python 3.12**
- **Pandas** — manipulasi data
- **NumPy** — operasi numerik
- **Matplotlib + Seaborn** — visualisasi
- **KaggleHub** — download dataset

```
Pandas version: 2.2.2
NumPy version:  2.0.2
```

---

## 🚀 Cara Menjalankan

### Opsi 1: Google Colab (Recommended)
1. Buka [Google Colab](https://colab.research.google.com/)
2. Upload notebook `Prediksi_Final_Piala_Dunia_Spanyol_vs_Argentina.ipynb`
3. Jalankan semua cell secara berurutan (`Runtime > Run all`)

### Opsi 2: Local (Jupyter Notebook)
```bash
# Clone repository
git clone https://github.com/USERNAME/world-cup-final-predictor-spain-vs-argentina.git
cd world-cup-final-predictor-spain-vs-argentina

# Install dependencies
pip install kagglehub pandas numpy matplotlib seaborn

# Jalankan notebook
jupyter notebook Prediksi_Final_Piala_Dunia_Spanyol_vs_Argentina.ipynb
```

---

## 📂 Struktur Project

```
world-cup-final-predictor-spain-vs-argentina/
├── README.md
├── Prediksi_Final_Piala_Dunia_Spanyol_vs_Argentina.ipynb
└── images/
    ├── 01-distribusi-pertandingan.png
    ├── 02-rating-elo.png
    ├── 03-head-to-head.png
    ├── 04-heatmap-probabilitas.png
    ├── 05-hasil-prediksi.png
    ├── 06-faktor-pendukung.png
    └── 07-juara-final.png
```

---

## 📜 Lisensi

Dataset: [all-international-football-results](https://www.kaggle.com/datasets/patateriedata/all-international-football-results) oleh `patateriedata` di Kaggle.

---

## ✨ Credits

Proyek ini dibuat sebagai eksplorasi data science untuk memprediksi hasil pertandingan sepak bola menggunakan metode statistik klasik (Elo + Poisson).
