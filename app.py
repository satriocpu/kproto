import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from kmodes.kprototypes import KPrototypes

st.set_page_config(
    page_title="K-Prototypes Telco Customer",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Clustering Pelanggan Telco dengan K-Prototypes")
st.write(
    "Aplikasi ini melakukan clustering pelanggan telekomunikasi menggunakan "
    "metode K-Prototypes, yang dapat menangani variabel numerik dan kategorik."
)

st.sidebar.header("Pengaturan Analisis")
uploaded_file = st.sidebar.file_uploader(
    "Unggah dataset CSV",
    type=["csv"],
    help="Unggah file WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

if uploaded_file is None:
    st.info("Silakan unggah dataset CSV melalui panel sebelah kiri untuk memulai analisis.")
    st.markdown(
        """
        **Dataset yang digunakan:** Telco Customer Churn

        **Kolom numerik yang distandardisasi:** `tenure`, `MonthlyCharges`, `TotalCharges`

        **Metode clustering:** K-Prototypes  
        **Rentang Elbow:** k = 2 sampai 6  
        **Jumlah cluster awal:** 3
        """
    )
    st.stop()

try:
    datatelcocust = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Dataset tidak dapat dibaca: {e}")
    st.stop()

if datatelcocust.empty:
    st.error("Dataset yang diunggah kosong.")
    st.stop()

st.subheader("1. Data Awal")
st.write(f"Jumlah baris: **{datatelcocust.shape[0]:,}** | Jumlah kolom: **{datatelcocust.shape[1]}**")
st.dataframe(datatelcocust.head(10), use_container_width=True)

# Salinan data untuk proses clustering
df_clust = datatelcocust.copy()

# Hapus customerID jika tersedia
if "customerID" in df_clust.columns:
    df_clust = df_clust.drop(columns=["customerID"])

# Pastikan kolom numerik yang digunakan tersedia
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
missing_required = [col for col in num_cols if col not in df_clust.columns]

if missing_required:
    st.error(
        "Dataset tidak memiliki kolom numerik yang dibutuhkan: "
        + ", ".join(missing_required)
    )
    st.stop()

# Ubah kolom numerik ke tipe angka; nilai yang tidak valid menjadi NaN
for col in num_cols:
    df_clust[col] = pd.to_numeric(df_clust[col], errors="coerce")

# Ubah SeniorCitizen menjadi kategorik seperti pada notebook
if "SeniorCitizen" in df_clust.columns:
    df_clust["SeniorCitizen"] = df_clust["SeniorCitizen"].astype("string")

# Pemeriksaan data
st.subheader("2. Pemeriksaan Data")
col1, col2, col3 = st.columns(3)
col1.metric("Jumlah Observasi", f"{datatelcocust.shape[0]:,}")
col2.metric("Total Missing Value", f"{int(datatelcocust.isnull().sum().sum()):,}")
col3.metric("Jumlah Duplikat", f"{int(datatelcocust.duplicated().sum()):,}")

with st.expander("Lihat statistik deskriptif"):
    st.dataframe(datatelcocust.describe(include="all").transpose(), use_container_width=True)

with st.expander("Lihat jumlah missing value per kolom"):
    missing_table = datatelcocust.isnull().sum().rename("Jumlah Missing").to_frame()
    st.dataframe(missing_table, use_container_width=True)

# Isi missing numerik dengan median
for col in num_cols:
    if df_clust[col].isnull().any():
        median_value = df_clust[col].median()
        if pd.isna(median_value):
            st.error(f"Kolom {col} seluruh nilainya kosong/tidak valid sehingga tidak dapat diproses.")
            st.stop()
        df_clust[col] = df_clust[col].fillna(median_value)

# Identifikasi kolom kategorik dan pastikan tidak ada nilai kategorik kosong
cat_cols = [col for col in df_clust.columns if col not in num_cols]
for col in cat_cols:
    df_clust[col] = df_clust[col].astype("string").fillna("Missing").astype(str)

# Standardisasi numerik menggunakan z-score, mengikuti notebook
z_num_cols = []
for col in num_cols:
    std_val = df_clust[col].std(ddof=0)
    if std_val == 0 or pd.isna(std_val):
        st.error(f"Kolom {col} memiliki standar deviasi nol/tidak valid dan tidak dapat distandardisasi.")
        st.stop()
    z_col = col + "_z"
    df_clust[z_col] = (df_clust[col] - df_clust[col].mean()) / std_val
    z_num_cols.append(z_col)

final_cols = cat_cols + z_num_cols
df_final = df_clust[final_cols]
cat_features_idx = list(range(len(cat_cols)))
X = df_final.to_numpy()

if len(cat_cols) == 0:
    st.error("Dataset harus memiliki setidaknya satu variabel kategorik untuk K-Prototypes.")
    st.stop()

st.subheader("3. Preprocessing")
st.write("Variabel numerik yang distandardisasi:")
st.write(", ".join(num_cols))
st.write("Variabel kategorik yang digunakan:")
st.write(", ".join(cat_cols))
st.caption(
    "Missing value pada variabel numerik diisi menggunakan median. "
    "Variabel kategorik kosong diberi label 'Missing'."
)

with st.expander("Lihat data setelah preprocessing"):
    st.dataframe(df_final.head(10), use_container_width=True)

st.subheader("4. Menentukan Jumlah Cluster dengan Elbow Method")
st.write("Aplikasi menghitung cost untuk k = 2 sampai 6 menggunakan K-Prototypes.")

gamma = st.sidebar.number_input(
    "Nilai gamma",
    min_value=0.01,
    max_value=10.0,
    value=0.5,
    step=0.1,
    help="Bobot kontribusi variabel kategorik pada K-Prototypes."
)
n_init_elbow = st.sidebar.number_input(
    "Jumlah inisialisasi Elbow",
    min_value=1,
    max_value=10,
    value=3,
    step=1
)

if st.button("Hitung Elbow Method", type="primary"):
    costs = []
    k_range = range(2, 7)
    progress = st.progress(0)
    status = st.empty()

    try:
        for i, k in enumerate(k_range):
            status.write(f"Menghitung K-Prototypes untuk k = {k} ...")
            kp_temp = KPrototypes(
                n_clusters=k,
                gamma=gamma,
                init="Cao",
                n_init=int(n_init_elbow),
                random_state=0,
                n_jobs=-1
            )
            kp_temp.fit(X, categorical=cat_features_idx)
            costs.append(kp_temp.cost_)
            progress.progress((i + 1) / len(k_range))

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(list(k_range), costs, marker="o", linestyle="-", linewidth=2)
        ax.set_title("Elbow Method untuk Menentukan K Optimal (K-Prototypes)")
        ax.set_xlabel("Jumlah Klaster (k)")
        ax.set_ylabel("Cost")
        ax.set_xticks(list(k_range))
        ax.grid(True, linestyle="--", alpha=0.7)
        st.pyplot(fig)
        plt.close(fig)

        cost_df = pd.DataFrame({"Jumlah Cluster (k)": list(k_range), "Cost": costs})
        st.dataframe(cost_df, use_container_width=True)
        st.success("Perhitungan Elbow Method selesai.")
        st.info("Berdasarkan interpretasi notebook, jumlah cluster yang dipilih adalah k = 3.")
    except Exception as e:
        st.error(f"Perhitungan Elbow gagal: {e}")
    finally:
        status.empty()
        progress.empty()

st.subheader("5. Clustering K-Prototypes")
default_k = 3
selected_k = st.sidebar.number_input(
    "Jumlah cluster untuk clustering",
    min_value=2,
    max_value=10,
    value=default_k,
    step=1
)
n_init_final = st.sidebar.number_input(
    "Jumlah inisialisasi model akhir",
    min_value=1,
    max_value=20,
    value=5,
    step=1
)

if st.button("Jalankan Clustering", type="primary"):
    try:
        with st.spinner("Model K-Prototypes sedang dijalankan..."):
            kp = KPrototypes(
                n_clusters=int(selected_k),
                gamma=gamma,
                init="Cao",
                n_init=int(n_init_final),
                random_state=0
            )
            labels = kp.fit_predict(X, categorical=cat_features_idx)

        result_df = datatelcocust.copy()
        result_df["Cluster_k-prototype"] = labels

        st.success("Clustering berhasil dilakukan!")

        st.markdown("**Distribusi anggota cluster**")
        cluster_counts = (
            result_df["Cluster_k-prototype"]
            .value_counts()
            .sort_index()
            .rename_axis("Cluster")
            .reset_index(name="Jumlah Pelanggan")
        )
        cluster_counts["Persentase (%)"] = (
            cluster_counts["Jumlah Pelanggan"] / len(result_df) * 100
        ).round(2)

        metric_cols = st.columns(len(cluster_counts))
        for i, row in cluster_counts.iterrows():
            metric_cols[i].metric(
                f"Cluster {int(row['Cluster'])}",
                f"{int(row['Jumlah Pelanggan']):,}",
                f"{row['Persentase (%)']}%"
            )

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(
            cluster_counts["Cluster"].astype(str),
            cluster_counts["Jumlah Pelanggan"]
        )
        ax.set_title("Distribusi Jumlah Pelanggan per Cluster")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Jumlah Pelanggan")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("**Centroid Cluster**")
        centroid_df = pd.DataFrame(
            kp.cluster_centroids_,
            columns=final_cols
        )
        st.dataframe(centroid_df, use_container_width=True)

        st.markdown("**Data dengan label cluster**")
        st.dataframe(result_df.head(20), use_container_width=True)

        csv = result_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Unduh hasil clustering (CSV)",
            data=csv,
            file_name="hasil_clustering_kprototypes.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Clustering gagal dijalankan: {e}")

st.divider()
st.caption("Metode: K-Prototypes | Inisialisasi: Cao | Random state: 0")
