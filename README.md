# Klasifikasi Kondisi Kipas Pendingin Panel Elektronika (NRP 2 · Soal 45)

> **Demo Aplikasi Live (Streamlit):** https://dashboard-kipas-mimii-anopxhrgvms3dwfwfq4iua.streamlit.app/

Dashboard Streamlit untuk memantau dan mengklasifikasikan kondisi kipas pendingin panel elektronika dari rekaman sinyal audio WAV (`16 kHz`) menggunakan metode **STFT (Jendela Hann) + MFCC (58 Fitur) + Random Forest**.

## Identitas Proyek
- **Penyusun**: Muhammad Rajendra Nesha Atmaja
- **NRP**: 2125600002 (No. Urut Spreadsheet: 2)
- **Kelas**: 2 D4 ELKA A — Program Studi D4 Teknik Elektronika, PENS Surabaya
- **Mata Kuliah**: Matematika 3 (Soal 45)
- **Dosen Pengampu**: Ronny Susetyoko, S.Si., M.Si
- **Metode**: Teorema Nyquist (`16 kHz`), Jendela Hann & STFT (`N = 1024`, `Hop = 512`), Filterbank Mel & DCT-II MFCC (`58 fitur`), dan Random Forest (`Bagging` & `Gini Impurity`)

## Ringkasan Hasil Evaluasi (Dataset MIMII · 240 Klip WAV · 2,0 detik)
- **Akurasi Data Uji (`N = 60`)**: `90,0%` (`54 / 60` sampel tepat)
- **F1-Score Kelas Abnormal**: `87,0%` (Presisi `90,9%` · Recall `83,3%`)
- **ROC-AUC Score**: `0,963`
- **Generalisasi Unit Baru (`id_06`)**: `90,0%` (ROC-AUC `0,961`)
- **Ketahanan Kebisingan (SNR)**: `0 dB` (`100,0%`) · `+6 dB` (`95,0%`) · `-6 dB` (`75,0%`)

## Alur Aplikasi (4 Halaman)
1. **1 · Uji & Prediksi Kipas** — Pilih 4 sampel uji bawaan atau unggah file `.wav`, lihat status kondisi (`NORMAL` / `WASPADA` / `ABNORMAL`), peringatan panel, validasi audio, gelombang suara, spektrum FFT, spektrogram STFT, peta MFCC, dan ringkasan fitur.
2. **2 · Konsep Matematika** — Alur kerja 5 langkah dan 4 fondasi Matematika 3 (*Sampling & Nyquist*, *Jendela Hann & STFT*, *Skala Mel & MFCC / DCT-II*, *Random Forest & Evaluasi*) ditambah demo pengaruh ukuran jendela `N`.
3. **3 · Evaluasi Model** — Metrik utama, Confusion Matrix, Kurva ROC, 10 fitur paling berpengaruh, perbandingan 4 model (`Random Forest`, `SVM`, `Logistic Regression`, `k-NN`), pengaruh kebisingan (SNR), dan demo latih ulang cepat.
4. **4 · Histori & Laporan** — Rekam jejak dan laporan ringkas hasil pengujian sampel, siap unduh dalam format `.csv` dan `.md`.

## Cara Menjalankan di Lokal
```powershell
pip install -r requirements.txt
streamlit run app.py
```

## Tautan Proyek
- **Aplikasi Live**: https://dashboard-kipas-mimii-anopxhrgvms3dwfwfq4iua.streamlit.app/
- **Repositori GitHub**: https://github.com/rajendrassans-afk/dashboard-kipas-mimii

## Catatan Validitas
Hasil klasifikasi berupa **prototipe indikatif**, bukan sertifikasi alat. Status anomali berbasis audio tidak otomatis mengidentifikasi jenis kerusakan fisik tertentu tanpa pengecekan langsung.
