"""Historical audience and campaign decision views."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from core import ACTIONS
from workspace_ui import (
    ACCENT, DOWN, MUTED, display_table, load_dataset, load_persona_map, load_test,
    num, page_header, pct, persona_frame, rupiah, value_text,
)


def segment_summary(personas):
    return personas.assign(Porsi=personas["share"].map(pct), Konversi=personas["conversion"].map(pct),
                           Sesi=personas["size"].map(num)).rename(columns={"name": "Segmen"})


def render_overview(engine, session_page, audience_page):
    page_header("Ringkasan", "Perkirakan peluang pembelian dari satu sesi atau nilai beberapa sesi sekaligus dari CSV.")
    with st.container(key="task-actions"):
        primary, secondary = st.columns(2)
        with primary, st.container(key="primary-task"):
            st.page_link(session_page, label="Mulai analisis pengunjung", width="stretch")
        with secondary, st.container(key="secondary-task"):
            st.page_link(audience_page, label="Unggah CSV audiens", width="stretch")

    historical = load_dataset()
    personas = persona_frame(engine)
    largest = personas.loc[personas["share"].idxmax()]
    highest = personas.iloc[0]
    st.header("Riwayat kunjungan")
    st.caption("UCI Online Shoppers Purchasing Intention · sesi historis setelah duplikat dihapus.")
    with st.container(key="decision"):
        total, converted = st.columns(2)
        total.metric("Sesi tercatat", num(len(historical)))
        converted.metric("Sesi dengan pembelian", pct(historical["Revenue"].mean()))
    st.subheader("Segmen dengan porsi dan konversi berbeda")
    st.write(f"**{largest['name']}** mencakup porsi terbesar, {pct(largest['share'])} sesi latih. "
             f"**{highest['name']}** mencatat konversi tertinggi, {pct(highest['conversion'])}. "
             "Porsi membantu membaca jangkauan segmen, sedangkan konversi menggambarkan riwayat pembeliannya.")
    display_table(segment_summary(personas)[["Segmen", "Porsi", "Konversi"]])
    st.caption("Porsi dan konversi per segmen dihitung pada data latih. Skor sesi baru tersedia di halaman analisis.")

    with st.expander("Lihat konversi historis per bulan"):
        months = engine.options["Month"]
        monthly = historical.groupby("Month", as_index=False).agg(
            Konversi=("Revenue", "mean"), Sesi=("Revenue", "size"),
        )
        chart = alt.Chart(monthly).mark_bar(color=ACCENT).encode(
            x=alt.X("Month:N", sort=months, title="Bulan", axis=alt.Axis(labelAngle=-40)),
            y=alt.Y("Konversi:Q", title="Konversi", axis=alt.Axis(format=".0%")),
            tooltip=[alt.Tooltip("Month", title="Bulan"), "Sesi", alt.Tooltip("Konversi", format=".1%")],
        ).properties(height=230)
        st.altair_chart(chart, width="stretch", theme=None)
        st.caption("Bandingkan volume sesi sebelum menafsirkan perbedaan antarbulan. Januari dan April tidak tercatat.")
        display_table(monthly.set_index("Month").loc[months].reset_index().assign(
            Konversi=lambda frame: frame["Konversi"].map(pct),
        ).rename(columns={"Month": "Bulan"}))


def render_segments(engine):
    page_header("Segmen Pengunjung",
                "Bandingkan lima pola perilaku dari K-Means. Nama segmen merangkum aktivitas halaman yang tercatat.")
    personas = persona_frame(engine)
    st.header("Porsi sesi dan konversi historis")
    st.caption(f"Basis {num(engine.info['n_train'])} sesi latih. K-Means mengelompokkan perilaku, "
               "lalu tim menghitung pembelian yang tercatat di setiap segmen.")
    display_table(segment_summary(personas)[["Segmen", "Sesi", "Porsi", "Konversi"]])
    st.header("Profil segmen")
    name = st.selectbox("Pilih segmen", personas["name"].tolist(), key="draft_persona")
    profile = personas.loc[personas["name"].eq(name)].iloc[0]
    st.write(profile["description"])
    st.caption("Nama segmen tidak mengidentifikasi demografi atau niat individu.")
    median = profile["median"]
    st.markdown("**Perilaku median**")
    fields = {
        "ProductRelated": "Halaman produk",
        "ProductRelated_Duration": "Durasi produk",
        "ExitRates": "Exit rate",
        "PageValues": "Page value",
    }
    display_table(pd.DataFrame({
        "Metrik": fields.values(),
        "Nilai": [value_text(field, median[field]) for field in fields],
    }))
    st.markdown("**Aksi menurut tingkat skor sesi**")
    display_table(pd.DataFrame({
        "Rentang skor": ["Di bawah 15%", f"15% hingga di bawah {pct(engine.threshold)}",
                         f"{pct(engine.threshold)} ke atas"],
        "Saran marketing": list(ACTIONS[name][band] for band in ("low", "mid", "high")),
    }), column_config={"Saran marketing": st.column_config.TextColumn(width="large")})
    st.caption("Tim menetapkan aturan aksi ini. Tinjau konteks kampanye sebelum menerapkannya.")
    with st.expander("Peta perilaku dan pemilihan jumlah segmen"):
        population = load_persona_map()
        population["Segmen"] = population["Persona"].eq(name).map({True: name, False: "Segmen lain"})
        population["Urutan"] = population["Persona"].eq(name).astype(int)
        scatter = alt.Chart(population).mark_circle(size=17).encode(
            x=alt.X("PC1:Q", title="Komponen PCA 1"),
            y=alt.Y("PC2:Q", title="Komponen PCA 2"),
            color=alt.Color("Segmen:N", scale=alt.Scale(domain=["Segmen lain", name], range=["#7C8278", ACCENT]),
                            legend=alt.Legend(orient="top", title=None)),
            order="Urutan:Q",
            tooltip=["Persona", "PC1", "PC2"],
        ).properties(height=240)
        st.altair_chart(scatter, width="stretch", theme=None)
        st.caption(f"Peta memproyeksikan {num(len(population))} sesi latih ke dua komponen PCA. "
                   "Pilih segmen lain untuk mengganti sorotan.")
        ks = pd.DataFrame(engine.info["kmeans"]["search"])
        for field, title in (("inertia", "Inertia (elbow)"), ("silhouette", "Silhouette")):
            chart = alt.Chart(ks).mark_line(color=ACCENT, point=True).encode(
                x=alt.X("k:O", title="Jumlah segmen"),
                y=alt.Y(f"{field}:Q", title=title, scale=alt.Scale(zero=False)),
                tooltip=["k", alt.Tooltip(field, format=".3f")],
            ).properties(height=180)
            st.altair_chart(chart, width="stretch", theme=None)
        best_k = int(ks.loc[ks["silhouette"].idxmax(), "k"])
        st.caption(f"k = {best_k} memberi silhouette tertinggi. Tim memilih k = {engine.kmeans.n_clusters} "
                   "untuk membedakan lebih banyak pola sesi dalam strategi marketing.")


def render_strategy(engine):
    test = load_test()
    page_header("Simulasi Kampanye",
                "Uji biaya promo dan keuntungan per pembeli untuk melihat opsi ambang penargetan pada data uji.")
    st.info(f"Simulasi memakai {num(len(test))} sesi data uji dengan pembelian yang sudah tercatat. "
            "Asumsinya, promo tidak mengubah keputusan membeli. Simulasi ini tidak mengukur uplift promosi.")
    first, second = st.columns(2)
    cost = first.number_input("Biaya promo per sesi (Rp)", 0, 1_000_000, 5_000, step=1_000,
                              key="draft_campaign_cost")
    gain = second.number_input("Keuntungan per pembeli (Rp)", 0, 10_000_000, 60_000, step=5_000,
                               key="draft_campaign_gain")
    st.caption("Hasil simulasi = pembeli historis yang ditarget × keuntungan per pembeli "
               "− semua sesi yang ditarget × biaya per sesi.")

    y, probabilities = test["Revenue"].values, test["Probabilitas"].values
    rows = []
    for threshold in np.round(np.arange(0.02, 0.99, 0.01), 2):
        target = probabilities >= threshold
        buyers = int((target & (y == 1)).sum())
        targets = int(target.sum())
        rows.append({"Ambang": threshold, "Target": targets, "Pembeli": buyers, "Hasil": buyers * gain - targets * cost})
    curve = pd.DataFrame(rows)
    best = curve.loc[curve["Hasil"].idxmax()]
    nearest = curve.loc[(curve["Ambang"] - engine.threshold).abs().idxmin()]
    all_buyers = int(y.sum())
    all_profit = all_buyers * gain - len(y) * cost
    st.header("Hasil berdasarkan skenario")
    with st.container(key="decision"):
        score, profit = st.columns(2)
        score.metric("Ambang terbaik dalam simulasi", pct(best.Ambang, 0))
        profit.metric("Hasil tertinggi dalam simulasi", rupiah(best.Hasil))
        st.caption(f"{num(best.Target)} sesi masuk sasaran pada ambang ini. "
                   f"{num(best.Pembeli)} sesi sasaran tercatat membeli pada data uji.")
    display_table(pd.DataFrame([
        {"Strategi": f"Ambang terbaik · {pct(best.Ambang, 0)}", "Sesi target": num(best.Target),
         "Pembeli historis": num(best.Pembeli), "Hasil": rupiah(best.Hasil)},
        {"Strategi": f"Titik terdekat ambang model · {pct(nearest.Ambang, 0)}", "Sesi target": num(nearest.Target),
         "Pembeli historis": num(nearest.Pembeli), "Hasil": rupiah(nearest.Hasil)},
        {"Strategi": "Promo ke semua sesi", "Sesi target": num(len(y)), "Pembeli historis": num(all_buyers),
         "Hasil": rupiah(all_profit)},
    ]))
    st.caption(f"Ambang model {pct(engine.threshold)}. Simulasi menguji ambang 2% sampai 98% per satu poin persentase. "
               "Jika hasil tertinggi seri, tabel menampilkan ambang terendah di antara opsi yang seri.")
    if gain:
        st.caption(f"Titik impas teoretis membutuhkan proporsi pembeli {pct(cost / gain)} dari sesi target.")
    chart = alt.Chart(curve.assign(Rupiah=curve["Hasil"].map(rupiah))).mark_line(color=ACCENT).encode(
        x=alt.X("Ambang:Q", title="Ambang promo", axis=alt.Axis(format=".0%")),
        y=alt.Y("Hasil:Q", title="Hasil simulasi (Rp)", axis=alt.Axis(format="~s")),
        tooltip=[alt.Tooltip("Ambang:Q", format=".0%"), "Target", "Pembeli", "Rupiah"],
    )
    peak = alt.Chart(pd.DataFrame([best])).mark_point(filled=True, size=90, color=DOWN).encode(
        x="Ambang:Q", y="Hasil:Q",
    )
    st.altair_chart((chart + peak).properties(height=240), width="stretch", theme=None)
    st.header("Sesi yang masuk sasaran")
    selected = st.slider("Ambang promo (%)", 2, 98, round(float(best.Ambang) * 100), key="draft_campaign_threshold")
    target = test[test["Probabilitas"] >= selected / 100]
    if target.empty:
        st.info("Ambang ini tidak menjangkau sesi uji. Turunkan ambang untuk melihat segmen yang terpilih.")
        return
    by = target.groupby("Persona", as_index=False).agg(Ditarget=("Revenue", "size"), Pembeli=("Revenue", "sum"))
    by["Tanpa pembelian"] = by["Ditarget"] - by["Pembeli"]
    by["Konversi historis"] = (by["Pembeli"] / by["Ditarget"]).map(pct)
    display_table(by.rename(columns={"Persona": "Segmen", "Pembeli": "Pembeli historis"}))
