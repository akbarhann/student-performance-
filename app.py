# demo langkah 4: sistem rekomendasi preskriptif
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Rekomendasi Kebiasaan Belajar", layout="wide")


@st.cache_resource(show_spinner="memuat model dan graf...")
def loadrec():
    import rekomendasi
    return rekomendasi


rec = loadrec()


@st.cache_data
def loadmetrik():
    # angka diambil dari artefak langkah 3 dan 4, tidak ditulis ulang di sini
    with open(rec.recroot / "models" / "ringkasan_langkah3.json", encoding="utf-8") as fp:
        ringkasan = json.load(fp)
    metrik = {}
    for nama, berkas in [("utama", "recommendation_metrics.json"),
                         ("nogpa", "recommendation_metrics_tanpa_gpa.json")]:
        with open(rec.recroot / "recommendation" / berkas, encoding="utf-8") as fp:
            metrik[nama] = json.load(fp)
    return ringkasan, metrik


ringkasan, metrik = loadmetrik()
skor = {
    "Model utama": (ringkasan["model_utama"]["test_accuracy"],
                    ringkasan["model_utama"]["test_macro_f1"]),
    "Tanpa previous_gpa": (ringkasan["ablation_fitur"][0]["acc tanpa"],
                           ringkasan["ablation_fitur"][0]["macro-f1 tanpa"]),
}

st.title("Sistem Rekomendasi Preskriptif Kebiasaan Belajar")
st.write("GraphSAGE pada graf kemiripan kebiasaan belajar. Siswa dipetakan ke 10 tetangga terdekat di graf latih, "
         "lalu saran perubahan diambil dari siswa satu kelas di atasnya dan diverifikasi ulang ke model.")

# rentang slider mengikuti sebaran data latih
rentang = {
    "study_hours_per_day": (0.0, 12.0, 2.0, 0.1),
    "sleep_hours": (4.0, 12.0, 5.5, 0.1),
    "social_media_hours": (0.0, 5.0, 4.0, 0.1),
    "screen_time": (0.3, 21.0, 9.0, 0.1),
    "attendance_percentage": (40.0, 100.0, 70.0, 0.5),
    "time_management_score": (1.0, 10.0, 3.0, 0.1),
}
aturan = {1: "hanya boleh naik", -1: "hanya boleh turun", 0: "hanya diubah bila di luar 7-9 jam"}

with st.sidebar:
    st.header("Profil siswa")
    # dibungkus form: hasil baru dihitung setelah tombol ditekan, bukan tiap slider bergeser
    with st.form("profil"):
        pilihmodel = st.radio("Model prediksi", list(skor))
        gpa = st.slider("previous_gpa (dikunci, tidak bisa diubah kebiasaan)", 1.6, 4.0, 3.3, 0.1)
        st.write("Fitur yang bisa diubah siswa, beserta arah perubahan yang dianggap wajar:")
        nilai = {}
        for kol in rec.actcols:
            lo3, hi3, awal, langkah = rentang[kol]
            nilai[kol] = st.slider(f"{rec.featurelabel[kol]} - {aturan[rec.direction[kol]]}",
                                   lo3, hi3, awal, langkah)
        st.form_submit_button("Hitung rekomendasi")

    akurasi, makrof1 = skor[pilihmodel]
    st.write(f"Model yang sedang dipakai: {pilihmodel}")
    st.write(f"Performa pada data test: accuracy {akurasi:.4f}, macro-F1 {makrof1:.4f}")
    if pilihmodel != "Model utama":
        st.write("Model ini jauh lebih lemah dalam memprediksi. Dipakai hanya sebagai analisis sensitivitas, "
                 "untuk menguji apakah rendahnya validity disebabkan dominasi previous_gpa.")

predictor = None if pilihmodel == "Model utama" else rec.predictnogpa

siswa = rec.rawtest.iloc[[0]].drop(columns=["student_id", "exam_score"]).reset_index(drop=True)
for kol in rec.actcols:
    siswa.loc[0, kol] = nilai[kol]
siswa.loc[0, "previous_gpa"] = gpa

with st.spinner("mencari rekomendasi..."):
    hasil = rec.recommendhabit(siswa, predictor=predictor)
ctx = hasil["context"]
lo, hi = ctx["estimated_score_range"]

with st.expander(f"Profil lengkap yang dikirim ke model ({len(rec.featcols)} kolom fitur)"):
    st.write("Slider hanya mengatur 7 kolom. Sisanya mengikuti satu siswa test sebagai template dan dikunci, "
             "supaya yang dibandingkan hanya pengaruh kebiasaan dan previous_gpa.")
    asal = []
    for kol in rec.featcols:
        if kol in rec.actcols:
            sumber = "slider (bisa diubah siswa)"
        elif kol == "previous_gpa":
            sumber = "slider (dikunci untuk rekomendasi)"
        elif kol in rec.recmeta["immutable_cols"]:
            sumber = "template, immutable"
        else:
            sumber = "template, dikunci"
        asal.append({"kolom": kol, "nilai": str(siswa.loc[0, kol]), "sumber": sumber})
    st.dataframe(pd.DataFrame(asal), hide_index=True, height=300)

st.header("Prediksi saat ini")
st.write(f"Kelas: **{rec.labelmap[ctx['predicted_class']]}** "
         f"({pilihmodel}, macro-F1 {makrof1:.4f})")
st.write("Probabilitas: " + ", ".join(f"{nama} {nilai2:.3f}" for nama, nilai2 in ctx["class_probabilities"].items()))
st.write(f"Estimasi skor: {lo:.0f} - {hi:.0f} (median {ctx['estimated_score_median']:.0f}), "
         "dihitung dari kuartil exam_score 10 tetangga di bawah ini")

st.header("Tetangga terdekat di graf")
xnew = rec.prep.transform(siswa[rec.featcols]).astype("float32")
jarak, tetangga = rec.knnref.kneighbors(xnew, n_neighbors=10)
tabelnbr = rec.rawtrain.loc[tetangga[0], ["student_id", "exam_score", "previous_gpa"] + rec.actcols].copy()
tabelnbr.insert(1, "bobot koneksi", (1 - jarak[0]).round(4))
tabelnbr.insert(2, "kelas asli", [rec.labelmap[int(c)] for c in rec.ytrain[tetangga[0]]])
st.dataframe(tabelnbr.round(2), hide_index=True)
st.write(f"Bobot koneksi adalah cosine similarity, dipakai sebagai bobot agregasi pesan di GraphSAGE. "
         f"Homophily graf latih {ringkasan['homophily_graf']:.4f}, artinya sekitar "
         f"{ringkasan['homophily_graf'] * 100:.0f}% koneksi menghubungkan siswa berkelas sama.")

# ego-network siswa query, gambarnya ikut berubah tiap slider digeser
graf = nx.Graph()
graf.add_node("query")
posisi = {"query": (0.0, 0.0)}
for urut, idx in enumerate(tetangga[0]):
    sudut = 2 * math.pi * urut / len(tetangga[0])
    posisi[idx] = (math.cos(sudut), math.sin(sudut))
    graf.add_edge("query", idx, weight=float(1 - jarak[0][urut]))

abuabu = {0: "#d9d9d9", 1: "#969696", 2: "#525252"}
warnanode = ["#ffffff"] + [abuabu[int(rec.ytrain[idx])] for idx in tetangga[0]]
labelnode = {"query": "query"}
labelnode.update({idx: f"{rec.rawtrain.loc[idx, 'exam_score']:.0f}" for idx in tetangga[0]})
# bobot antar tetangga berdekatan, jadi tebal garis dipetakan relatif supaya urutannya terbaca
bobotnbr = [graf["query"][idx]["weight"] for idx in tetangga[0]]
bmin, bmax = min(bobotnbr), max(bobotnbr)
lebar = [1.0 + 6.0 * (b - bmin) / (bmax - bmin) if bmax > bmin else 3.0 for b in bobotnbr]

fig, ax = plt.subplots(figsize=(6.5, 5))
nx.draw_networkx_edges(graf, posisi, width=lebar, edge_color="#777777", ax=ax)
nx.draw_networkx_nodes(graf, posisi, node_color=warnanode, node_size=900,
                       edgecolors="#333333", linewidths=1.2, ax=ax)
nx.draw_networkx_labels(graf, posisi, labelnode, font_size=9,
                        font_color="#000000", ax=ax)
for kelas, nama in rec.labelmap.items():
    ax.scatter([], [], c=abuabu[kelas], edgecolors="#333333", s=120, label=f"kelas asli {nama}")
ax.legend(loc="upper left", fontsize=8, frameon=False)
ax.set_axis_off()
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.write(f"Node tengah adalah siswa pada slider, sekelilingnya 10 tetangga terdekat di graf latih. "
         f"Angka pada node tetangga adalah exam_score aslinya dan gelap-terang node menandakan kelas aslinya. "
         f"Bobot cosine kesepuluh tetangga berdekatan ({bmin:.3f} sampai {bmax:.3f}), jadi tebal garis dipetakan "
         f"secara relatif agar urutannya terbaca; nilai persisnya ada di tabel di atas. Gambar ini berubah "
         f"setiap nilai slider diubah, karena tetangga terdekatnya ikut berganti.")

st.header("Rekomendasi perubahan kebiasaan")
if ctx["target_class"] is None:
    st.write("Pola kebiasaan sudah mirip siswa berprestasi tinggi, pertahankan konsistensinya.")
else:
    st.write(f"Target bertahap: {rec.labelmap[ctx['predicted_class']]} menuju "
             f"{rec.labelmap[ctx['target_class']]}, kandidat diambil dari "
             f"{len(ctx['target_candidate_indices'])} siswa latih terdekat yang kelas aslinya sudah target.")
    for nomor, step in enumerate(hasil["steps"], 1):
        st.subheader(f"Langkah {nomor}: menuju {rec.labelmap[step['target']]}")
        if not step["changes"]:
            st.write("Tidak ditemukan perubahan kebiasaan yang wajar.")
            continue
        st.dataframe(pd.DataFrame(
            [{"kebiasaan": rec.featurelabel[kol], "sekarang": round(lama, 1), "disarankan": round(baru, 1),
              "aturan arah": aturan[rec.direction[kol]]}
             for kol, lama, baru in step["changes"]]), hide_index=True)
        pesan = (f"Verifikasi ulang ke model: {rec.labelmap[step['newclass']]} "
                 f"(probabilitas target {step['newprob']:.2f})")
        if step["valid"]:
            st.success(pesan + " - BERHASIL naik kelas")
        else:
            st.error(pesan + " - BELUM CUKUP untuk naik kelas")

st.header("Metrik pendukung pada 200 siswa test")
st.write("Satu siswa di atas hanya contoh. Angka berikut dihitung pada 200 siswa test yang diprediksi "
         "Rendah atau Sedang, dengan alur rekomendasi yang sama persis.")
banding = pd.DataFrame([
    {"model": "Model utama",
     "accuracy": round(skor["Model utama"][0], 4), "macro-F1": round(skor["Model utama"][1], 4),
     "validity": metrik["utama"]["validity"],
     "avg feature gap": round(metrik["utama"]["avg_feature_gap"], 3),
     "sparsity": round(metrik["utama"]["avg_sparsity"], 3),
     "mencapai Tinggi": metrik["utama"]["reach_tinggi"]},
    {"model": "Tanpa previous_gpa",
     "accuracy": round(skor["Tanpa previous_gpa"][0], 4), "macro-F1": round(skor["Tanpa previous_gpa"][1], 4),
     "validity": metrik["nogpa"]["validity"],
     "avg feature gap": round(metrik["nogpa"]["avg_feature_gap"], 3),
     "sparsity": round(metrik["nogpa"]["avg_sparsity"], 3),
     "mencapai Tinggi": metrik["nogpa"]["reach_tinggi"]},
])
st.dataframe(banding, hide_index=True)
st.write("Besar perubahan yang disarankan hampir sama (gap 1,11 lawan 1,12; sparsity 1,17 lawan 1,20), "
         "tetapi validity melonjak dari 3% ke 62,5% ketika previous_gpa dibuang. Jadi yang membatasi bukan "
         "pencarian kandidat, melainkan dominasi fitur prestasi sebelumnya yang tidak bisa diubah siswa.")

st.write("---")
st.write("Rekomendasi bersifat asosiatif dari pola siswa serupa pada dataset, bukan hubungan sebab-akibat. "
         "Validitas diukur terhadap prediksi model, bukan nilai ujian sebenarnya.")
