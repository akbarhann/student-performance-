# Sistem Rekomendasi Preskriptif Kebiasaan Belajar

Demo interaktif untuk langkah 4 proyek GraphSAGE: menerjemahkan prediksi kelas prestasi siswa
(Rendah / Sedang / Tinggi) menjadi saran perubahan kebiasaan yang minimal dan realistis.

Model dan graf dilatih di `Notebook_End_to_End_v2.ipynb`. Aplikasi ini hanya memuat artefak hasil
notebook tersebut, tidak melatih ulang.

## Cara kerja

1. Siswa baru di-encode dengan preprocessor yang sama seperti data latih.
2. Siswa disambungkan secara induktif ke 10 siswa latih terdekat (k-NN cosine), dengan bobot koneksi
   berupa cosine similarity. Node latih tidak menerima pesan balik, sehingga representasinya tidak berubah.
3. GraphSAGE weighted mean memprediksi kelasnya.
4. Kalau kelasnya Rendah atau Sedang, sistem mengambil 50 siswa latih terdekat yang kelas aslinya satu
   tingkat di atas, lalu mencoba kombinasi perubahan pada 6 fitur yang bisa diubah siswa.
5. Setiap kombinasi diverifikasi ulang ke model. Yang dipilih adalah yang berhasil naik kelas dengan
   fitur berubah paling sedikit, lalu jarak perubahan paling kecil.

Arah perubahan dibatasi: jam belajar, kehadiran, dan manajemen waktu hanya boleh naik; media sosial dan
screen time hanya boleh turun; jam tidur hanya diubah bila di luar rentang 7-9 jam.

## Isi repositori

| Berkas | Keterangan |
|---|---|
| `app.py` | Aplikasi Streamlit |
| `rekomendasi.py` | Logika langkah 4, diekstrak dari notebook |
| `Notebook_End_to_End_v2.ipynb` | Notebook lengkap langkah 1-4 beserta outputnya |
| `artefak_v2/` | Data olahan, graf, dan checkpoint model hasil notebook |
| `requirements.txt` | Dependensi, memakai wheel torch versi CPU |

## Menjalankan di lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

Pemuatan pertama sekitar 10 detik karena memuat model dan menghitung representasi 56.000 node latih
satu kali. Setelah itu tiap perhitungan rekomendasi sekitar 1 detik.

## Ringkasan hasil

Model utama pada data test: accuracy 0,7101 dan macro-F1 0,6980.

Metrik pendukung pada 200 siswa test yang diprediksi Rendah atau Sedang:

| Model | Accuracy | Macro-F1 | Validity | Feature gap | Sparsity |
|---|---|---|---|---|---|
| GraphSAGE utama | 0,7101 | 0,6980 | 0,030 | 1,113 | 1,167 |
| Tanpa `previous_gpa` | 0,4388 | 0,3960 | 0,625 | 1,120 | 1,200 |

Besar perubahan yang disarankan kedua model hampir sama, tetapi tingkat keberhasilannya melonjak dari
3% ke 62,5% ketika `previous_gpa` dibuang. Artinya yang membatasi bukan algoritma pencarian kandidat,
melainkan dominasi fitur prestasi sebelumnya yang tidak bisa diubah lewat kebiasaan.

Model tanpa `previous_gpa` jauh lebih lemah dalam memprediksi dan hanya dipakai sebagai analisis
sensitivitas, bukan sebagai model yang direkomendasikan.

## Keterbatasan

- Dataset bersifat sintetis dan korelasional, sehingga rekomendasi bersifat asosiatif berdasarkan pola
  siswa serupa, bukan bukti hubungan sebab-akibat.
- Validitas diukur terhadap prediksi model, bukan terhadap nilai ujian sebenarnya.
- Batasan arah perubahan dan rentang tidur 7-9 jam adalah asumsi domain, bukan hasil belajar dari data.
- Selain 7 nilai yang diatur di aplikasi, kolom fitur lainnya mengikuti satu siswa test sebagai template
  dan dikunci. Daftar lengkapnya bisa dibuka pada panel profil di aplikasi.
