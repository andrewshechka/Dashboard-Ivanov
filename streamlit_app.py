"""
Streamlit Dashboard — Системний аналіз рекламних кампаній
Запуск: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ── Налаштування сторінки ─────────────────────────────────────────
st.set_page_config(
    page_title="Аналіз рекламних кампаній",
    page_icon="📊",
    layout="wide",
)

# ── Кольори ───────────────────────────────────────────────────────
C = {
    "fb":      "#3A86FF",
    "google":  "#2DC653",
    "paid":    "#E63946",
    "organic": "#F4A261",
    "total":   "#457B9D",
    "accent":  "#8338EC",
    "neutral": "#6C757D",
    "male":    "#4895EF",
    "female":  "#F72585",
}
CAMP_COLORS = ["#3A86FF", "#2DC653", "#FF9F1C"]
MONTH_ORDER = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]
DAY_ORDER   = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
AGE_ORDER   = ["30-34","35-39","40-44","45-49"]

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "#F8F9FA",
    "axes.edgecolor":   "#DEE2E6",
    "axes.labelcolor":  "#343A40",
    "xtick.color":      "#6C757D",
    "ytick.color":      "#6C757D",
    "text.color":       "#212529",
    "grid.color":       "#E9ECEF",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "font.family":      "DejaVu Sans",
})

def style(ax, ylabel="", xlabel=""):
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.grid(axis="y", color="#E9ECEF", linewidth=0.8)

# ══════════════════════════════════════════════════════════════════
# ЗАВАНТАЖЕННЯ ТА ОБРОБКА ДАНИХ
# ══════════════════════════════════════════════════════════════════

def clean_numeric(s):
    return pd.to_numeric(s.astype(str).str.replace(",","",regex=False), errors="coerce")

def prep(file, rename=None):
    df = pd.read_csv(file)
    df.rename(columns={"data":"date"}, inplace=True)
    if rename:
        df.rename(columns=rename, inplace=True)
    df["date"] = pd.to_datetime(df["date"])
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    for col in df.columns:
        if col != "date" and df[col].dtype == object:
            df[col] = clean_numeric(df[col])
    df["year"]         = df["date"].dt.year
    df["month_name"]   = df["date"].dt.strftime("%b")
    df["weekday_name"] = df["date"].dt.strftime("%a")
    return df

@st.cache_data
def load_ecom(f_fb, f_gads, f_ga, f_paid, f_org):
    return {
        "fb":      prep(f_fb,   {"cost":"fb_cost"}),
        "gads":    prep(f_gads, {"cost":"gads_cost"}),
        "ga_all":  prep(f_ga),
        "ga_paid": prep(f_paid),
        "ga_org":  prep(f_org),
    }

@st.cache_data
def load_sales(f):
    df = pd.read_csv(f)
    df["CTR"]           = np.where(df["Impressions"]>0,
                            df["Clicks"]/df["Impressions"]*100, 0)
    df["CPC"]           = np.where(df["Clicks"]>0,
                            df["Spent"]/df["Clicks"], 0)
    df["CVR"]           = np.where(df["Clicks"]>0,
                            df["Total_Conversion"]/df["Clicks"]*100, 0)
    df["CPA"]           = np.where(df["Approved_Conversion"]>0,
                            df["Spent"]/df["Approved_Conversion"], 0)
    df["Approval_Rate"] = np.where(df["Total_Conversion"]>0,
                            df["Approved_Conversion"]/df["Total_Conversion"]*100, 0)
    df["camp_label"]    = "Кампанія " + df["xyz_campaign_id"].astype(str)
    return df

# ══════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════

with st.sidebar:
    st.title("📊 Навігація")
    page = st.radio("Розділ:", [
        "🏠 Головна",
        "📈 Витрати FB та Google",
        "🌐 Трафік сайту (GA)",
        "🔄 Порівняння каналів",
        "🎯 Sales Conversion",
    ])
    st.markdown("---")
    st.subheader("📁 Файли — Датасет 1")
    f_fb   = st.file_uploader("fbads_daily.csv",     type="csv", key="fb")
    f_gads = st.file_uploader("googleads_daily.csv", type="csv", key="gads")
    f_ga   = st.file_uploader("ga_daily.csv",        type="csv", key="ga")
    f_paid = st.file_uploader("ga_paid.csv",         type="csv", key="paid")
    f_org  = st.file_uploader("ga_non-paid.csv",     type="csv", key="org")
    st.subheader("📁 Файли — Датасет 2")
    f_sales = st.file_uploader("KAG_conversion_data.csv", type="csv", key="sales")

ecom_ok  = all([f_fb, f_gads, f_ga, f_paid, f_org])
sales_ok = f_sales is not None

# ══════════════════════════════════════════════════════════════════
# ГОЛОВНА
# ══════════════════════════════════════════════════════════════════

if page == "🏠 Головна":
    st.title("Системний аналіз рекламних кампаній інтернет-магазину")
    st.markdown("**Автор:** Іванов Андрій · Група СА-22б · ВНТУ, 2026")
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📦 Датасети")
        st.markdown("""
**Датасет 1 — Real E-Commerce Traffic & Advertising**
- 5 CSV-файлів, 1882 записи
- Щоденні витрати FB Ads та Google Ads
- Сесії Google Analytics за 2016–2021 рр.

**Датасет 2 — Sales Conversion Optimization**
- 1143 записи, 11 ознак
- 3 кампанії, 4 вікові групи, 2 статі
        """)
    with col2:
        st.subheader("🔬 Методи аналізу")
        st.markdown("""
1. **Описова статистика** — розподіли, перцентилі, асиметрія
2. **STL-декомпозиція** — тренд, сезонність, залишок
3. **Кореляція Спірмена** — зв'язки між підсистемами
4. **Порівняльний аналіз** — канали, кампанії, сегменти
5. **Аналіз воронки** — відсів на кожному етапі
        """)

    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Асиметрія витрат FB", "+$26.69", "mean − median")
    m2.metric("Сезонна амплітуда",   "±40 у.о.", "пік листопад +38")
    m3.metric("FB → платний трафік", "r = 0.612", "p < 0.001 ***")
    m4.metric("Spent → Sales",       "r < 0.3",   "нелінійність воронки")
    st.info("👈 Завантаж CSV-файли у бічній панелі та обери розділ.")

# ══════════════════════════════════════════════════════════════════
# ВИТРАТИ FB ТА GOOGLE
# ══════════════════════════════════════════════════════════════════

elif page == "📈 Витрати FB та Google":
    st.title("📈 Витрати Facebook Ads та Google Ads")
    if not ecom_ok:
        st.warning("Завантаж 5 файлів першого датасету.")
        st.stop()

    D    = load_ecom(f_fb, f_gads, f_ga, f_paid, f_org)
    fb   = D["fb"]
    gads = D["gads"]

    years    = sorted(fb["year"].unique())
    sel_yr   = st.multiselect("Фільтр по роках:", years, default=years)
    fb_f     = fb[fb["year"].isin(sel_yr)]
    gads_f   = gads[gads["year"].isin(sel_yr)]

    # ── Рис. 3.1 ─────────────────────────────────────────────────
    st.subheader("Рисунок 3.1 – Декомпозиція часового ряду витрат FB Ads: тренд, сезонність, залишок")
    fb_m = fb.set_index("date")["fb_cost"].resample("ME").mean().dropna()
    if len(fb_m) >= 24:
        res = seasonal_decompose(fb_m, model="additive", period=12)
        fig, axes = plt.subplots(4,1, figsize=(13,9), sharex=True)
        for ax,(ser,lbl,clr) in zip(axes,[
            (fb_m,        "Вихідний ряд", C["fb"]),
            (res.trend,   "Тренд",        C["accent"]),
            (res.seasonal,"Сезонність",   C["paid"]),
            (res.resid,   "Залишок",      C["neutral"]),
        ]):
            ax.plot(ser.index, ser.values, color=clr, lw=1.8)
            ax.set_ylabel(lbl, fontsize=9)
            ax.grid(color="#E9ECEF")
            ax.spines[["top","right"]].set_visible(False)
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Рис. 3.2 та 3.8 ──────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Рисунок 3.2 – Динаміка витрат Facebook Ads із місячним середнім")
        fig, ax = plt.subplots(figsize=(7,3.5))
        ma = fb_f.set_index("date")["fb_cost"].resample("ME").mean()
        ax.fill_between(fb_f["date"], fb_f["fb_cost"], alpha=0.15, color=C["fb"])
        ax.plot(fb_f["date"], fb_f["fb_cost"], color=C["fb"], lw=0.6, alpha=0.5, label="Щоденні")
        ax.plot(ma.index, ma.values, color=C["accent"], lw=2.2, label="Місячне сер.")
        ax.legend(fontsize=9); style(ax,"Витрати ($)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.8 – Динаміка витрат Google Ads із місячним середнім")
        fig, ax = plt.subplots(figsize=(7,3.5))
        ma2 = gads_f.set_index("date")["gads_cost"].resample("ME").mean()
        ax.fill_between(gads_f["date"], gads_f["gads_cost"], alpha=0.15, color=C["google"])
        ax.plot(gads_f["date"], gads_f["gads_cost"], color=C["google"], lw=0.6, alpha=0.5, label="Щоденні")
        ax.plot(ma2.index, ma2.values, color=C["accent"], lw=2.2, label="Місячне сер.")
        ax.legend(fontsize=9); style(ax,"Витрати ($)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Рис. 3.3, 3.4, 3.9, 3.10 ─────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Рисунок 3.3 – Річні витрати FB Ads")
        yt = fb_f.groupby("year")["fb_cost"].sum()
        clr = [C["accent"] if y==yt.idxmax() else C["fb"] for y in yt.index]
        fig, ax = plt.subplots(figsize=(7,3.5))
        bars = ax.bar(yt.index.astype(str), yt.values, color=clr, edgecolor="white", width=0.6)
        for b,v in zip(bars,yt.values):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+200, f"${v/1000:.1f}k", ha="center", fontsize=8)
        style(ax,"Витрати ($)","Рік"); plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.9 – Річні витрати Google Ads")
        yt2 = gads_f.groupby("year")["gads_cost"].sum()
        clr2 = [C["accent"] if y==yt2.idxmax() else C["google"] for y in yt2.index]
        fig, ax = plt.subplots(figsize=(7,3.5))
        bars2 = ax.bar(yt2.index.astype(str), yt2.values, color=clr2, edgecolor="white", width=0.6)
        for b,v in zip(bars2,yt2.values):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+200, f"${v/1000:.1f}k", ha="center", fontsize=8)
        style(ax,"Витрати ($)","Рік"); plt.tight_layout(); st.pyplot(fig); plt.close()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Рисунок 3.4 – Середні витрати по місяцях FB Ads")
        mm = fb_f.groupby("month_name")["fb_cost"].mean().reindex(MONTH_ORDER)
        clr3 = [C["accent"] if v==mm.max() else C["fb"] for v in mm]
        fig, ax = plt.subplots(figsize=(7,3.5))
        ax.bar(MONTH_ORDER, mm.values, color=clr3, edgecolor="white", width=0.7)
        ax.axhline(mm.mean(), color=C["paid"], lw=1.5, ls="--", label=f"Сер. ${mm.mean():.0f}")
        ax.legend(fontsize=9); style(ax,"Витрати ($)","Місяць")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.10 – Середні витрати по місяцях Google Ads")
        mm2 = gads_f.groupby("month_name")["gads_cost"].mean().reindex(MONTH_ORDER)
        clr4 = [C["accent"] if v==mm2.max() else C["google"] for v in mm2]
        fig, ax = plt.subplots(figsize=(7,3.5))
        ax.bar(MONTH_ORDER, mm2.values, color=clr4, edgecolor="white", width=0.7)
        ax.axhline(mm2.mean(), color=C["paid"], lw=1.5, ls="--", label=f"Сер. ${mm2.mean():.0f}")
        ax.legend(fontsize=9); style(ax,"Витрати ($)","Місяць")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Рис. 3.5 та 3.11 — Теплові карти ─────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Рисунок 3.5 – Теплова карта середніх витрат Facebook Ads (рік × місяць)")
        heat = fb_f.groupby(["year","month_name"])["fb_cost"].mean().unstack().reindex(columns=MONTH_ORDER)
        fig, ax = plt.subplots(figsize=(7,3.5))
        sns.heatmap(heat, ax=ax, cmap="Blues", annot=True, fmt=".0f",
                    linewidths=0.4, linecolor="white", annot_kws={"size":8},
                    cbar_kws={"shrink":0.8})
        ax.set_xlabel("Місяць"); ax.set_ylabel("Рік")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.11 – Теплова карта середніх витрат Google Ads (рік × місяць)")
        heat2 = gads_f.groupby(["year","month_name"])["gads_cost"].mean().unstack().reindex(columns=MONTH_ORDER)
        fig, ax = plt.subplots(figsize=(7,3.5))
        sns.heatmap(heat2, ax=ax, cmap="Greens", annot=True, fmt=".0f",
                    linewidths=0.4, linecolor="white", annot_kws={"size":8},
                    cbar_kws={"shrink":0.8})
        ax.set_xlabel("Місяць"); ax.set_ylabel("Рік")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Рис. 3.6, 3.7, 3.12, 3.13 ────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Рисунок 3.6 – Витрати FB Ads по днях тижня")
        wd = fb_f.groupby("weekday_name")["fb_cost"].mean().reindex(DAY_ORDER)
        wc = [C["paid"] if d in ("Sat","Sun") else C["fb"] for d in DAY_ORDER]
        fig, ax = plt.subplots(figsize=(7,3.5))
        ax.bar(DAY_ORDER, wd.values, color=wc, edgecolor="white", width=0.7)
        ax.axhline(wd.mean(), color=C["accent"], lw=1.5, ls="--", label=f"Сер. ${wd.mean():.0f}")
        ax.legend(fontsize=9); style(ax,"Витрати ($)","День")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.7 – Гістограма розподілу витрат FB Ads")
        fig, ax = plt.subplots(figsize=(7,3.5))
        n, bins, patches = ax.hist(fb_f["fb_cost"], bins=35, color=C["fb"], edgecolor="white", alpha=0.85)
        for p, left in zip(patches, bins[:-1]):
            if left > fb_f["fb_cost"].quantile(0.9): p.set_facecolor(C["accent"])
        ax.axvline(fb_f["fb_cost"].median(), color=C["organic"], lw=2, ls="--",
                   label=f"Медіана ${fb_f['fb_cost'].median():.0f}")
        ax.axvline(fb_f["fb_cost"].mean(), color=C["paid"], lw=2, ls=":",
                   label=f"Середня ${fb_f['fb_cost'].mean():.0f}")
        ax.legend(fontsize=9); style(ax,"Частота","Витрати ($)")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Рисунок 3.12 – Витрати Google Ads по днях тижня")
        wd2 = gads_f.groupby("weekday_name")["gads_cost"].mean().reindex(DAY_ORDER)
        wc2 = [C["paid"] if d in ("Sat","Sun") else C["google"] for d in DAY_ORDER]
        fig, ax = plt.subplots(figsize=(7,3.5))
        ax.bar(DAY_ORDER, wd2.values, color=wc2, edgecolor="white", width=0.7)
        ax.axhline(wd2.mean(), color=C["accent"], lw=1.5, ls="--", label=f"Сер. ${wd2.mean():.0f}")
        ax.legend(fontsize=9); style(ax,"Витрати ($)","День")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.13 – Гістограма розподілу витрат Google Ads")
        fig, ax = plt.subplots(figsize=(7,3.5))
        n2, bins2, patches2 = ax.hist(gads_f["gads_cost"], bins=35, color=C["google"], edgecolor="white", alpha=0.85)
        for p, left in zip(patches2, bins2[:-1]):
            if left > gads_f["gads_cost"].quantile(0.9): p.set_facecolor(C["accent"])
        ax.axvline(gads_f["gads_cost"].median(), color=C["organic"], lw=2, ls="--",
                   label=f"Медіана ${gads_f['gads_cost'].median():.0f}")
        ax.axvline(gads_f["gads_cost"].mean(), color=C["paid"], lw=2, ls=":",
                   label=f"Середня ${gads_f['gads_cost'].mean():.0f}")
        ax.legend(fontsize=9); style(ax,"Частота","Витрати ($)")
        plt.tight_layout(); st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════
# ТРАФІК GA
# ══════════════════════════════════════════════════════════════════

elif page == "🌐 Трафік сайту (GA)":
    st.title("🌐 Трафік сайту — Google Analytics")
    if not ecom_ok:
        st.warning("Завантаж 5 файлів першого датасету."); st.stop()

    D      = load_ecom(f_fb, f_gads, f_ga, f_paid, f_org)
    ga_all = D["ga_all"]
    ga_pd  = D["ga_paid"]
    ga_or  = D["ga_org"]
    sc     = "sessions"

    years  = sorted(ga_all["year"].unique())
    sel_yr = st.multiselect("Фільтр по роках:", years, default=years)
    ga_all_f = ga_all[ga_all["year"].isin(sel_yr)]
    ga_pd_f  = ga_pd[ga_pd["year"].isin(sel_yr)]
    ga_or_f  = ga_or[ga_or["year"].isin(sel_yr)]

    # ── Рис. 3.14 ─────────────────────────────────────────────────
    st.subheader("Рисунок 3.14 – Динаміка сесій GA: загальні, платні та органічні (місячне середнє)")
    ma_all  = ga_all_f.set_index("date")[sc].resample("ME").mean()
    ma_paid = ga_pd_f.set_index("date")[sc].resample("ME").mean()
    ma_org  = ga_or_f.set_index("date")[sc].resample("ME").mean()
    fig, ax = plt.subplots(figsize=(13,4))
    ax.fill_between(ma_all.index, ma_all.values, alpha=0.10, color=C["total"])
    ax.plot(ma_all.index,  ma_all.values,  color=C["total"],   lw=2.2, label="Всі сесії")
    ax.plot(ma_paid.index, ma_paid.values, color=C["paid"],    lw=2.0, label="Платні")
    ax.plot(ma_org.index,  ma_org.values,  color=C["organic"], lw=2.0, label="Органічні")
    ax.legend(fontsize=10); style(ax,"Сесії")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Рисунок 3.15 – Загальні сесії по роках")
        yt = ga_all_f.groupby("year")[sc].sum()
        clr = [C["accent"] if y==yt.idxmax() else C["total"] for y in yt.index]
        fig, ax = plt.subplots(figsize=(7,3.5))
        bars = ax.bar(yt.index.astype(str), yt.values, color=clr, edgecolor="white", width=0.6)
        for b,v in zip(bars,yt.values):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+v*0.01, f"{v/1000:.0f}k", ha="center", fontsize=8)
        style(ax,"Сесії","Рік"); plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.16 – Структура платний/органічний трафік")
        paid_yr = ga_pd_f.groupby("year")[sc].sum()
        org_yr  = ga_or_f.groupby("year")[sc].sum()
        yrs = sorted(set(paid_yr.index)|set(org_yr.index))
        x = np.arange(len(yrs))
        fig, ax = plt.subplots(figsize=(7,3.5))
        ax.bar(x, [paid_yr.get(y,0) for y in yrs], color=C["paid"],    edgecolor="white", label="Платні")
        ax.bar(x, [org_yr.get(y,0) for y in yrs],  color=C["organic"], edgecolor="white", label="Органічні",
               bottom=[paid_yr.get(y,0) for y in yrs])
        ax.set_xticks(x); ax.set_xticklabels([str(y) for y in yrs])
        ax.legend(fontsize=9); style(ax,"Сесії","Рік")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")

    st.subheader("Рисунок 3.17 – Теплова карта середніх сесій/день (рік × місяць) — Google Analytics")
    heat3 = ga_all_f.groupby(["year","month_name"])[sc].mean().unstack().reindex(columns=MONTH_ORDER)
    fig, ax = plt.subplots(figsize=(13,4))
    sns.heatmap(heat3, ax=ax, cmap="YlOrBr", annot=True, fmt=".0f",
                linewidths=0.4, linecolor="white", annot_kws={"size":9},
                cbar_kws={"shrink":0.8})
    ax.set_xlabel("Місяць"); ax.set_ylabel("Рік")
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Рисунок 3.18 – Сесії по днях тижня: платні vs органічні")
        wd_p = ga_pd_f.groupby("weekday_name")[sc].mean().reindex(DAY_ORDER)
        wd_o = ga_or_f.groupby("weekday_name")[sc].mean().reindex(DAY_ORDER)
        x5 = np.arange(7); bw = 0.38
        fig, ax = plt.subplots(figsize=(7,3.5))
        ax.bar(x5-bw/2, wd_p.values, width=bw, color=C["paid"],    edgecolor="white", label="Платні")
        ax.bar(x5+bw/2, wd_o.values, width=bw, color=C["organic"], edgecolor="white", label="Органічні")
        ax.set_xticks(x5); ax.set_xticklabels(DAY_ORDER)
        ax.legend(fontsize=9); style(ax,"Сесії","День")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.19 – Сесії по місяцях: платні vs органічні")
        mo_p = ga_pd_f.groupby("month_name")[sc].mean().reindex(MONTH_ORDER)
        mo_o = ga_or_f.groupby("month_name")[sc].mean().reindex(MONTH_ORDER)
        x6 = np.arange(12)
        fig, ax = plt.subplots(figsize=(7,3.5))
        ax.bar(x6-bw/2, mo_p.values, width=bw, color=C["paid"],    edgecolor="white", label="Платні")
        ax.bar(x6+bw/2, mo_o.values, width=bw, color=C["organic"], edgecolor="white", label="Органічні")
        ax.set_xticks(x6); ax.set_xticklabels(MONTH_ORDER, rotation=45, ha="right")
        ax.legend(fontsize=9); style(ax,"Сесії","Місяць")
        plt.tight_layout(); st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════
# ПОРІВНЯННЯ КАНАЛІВ
# ══════════════════════════════════════════════════════════════════

elif page == "🔄 Порівняння каналів":
    st.title("🔄 Порівняльний аналіз FB Ads та Google Ads")
    if not ecom_ok:
        st.warning("Завантаж 5 файлів першого датасету."); st.stop()

    D  = load_ecom(f_fb, f_gads, f_ga, f_paid, f_org)
    fb = D["fb"]; gads = D["gads"]

    # ── Рис. 3.20 ─────────────────────────────────────────────────
    st.subheader("Рисунок 3.20 – Порівняння FB Ads та Google Ads: місячне середнє денних витрат")
    fb_ma   = fb.set_index("date")["fb_cost"].resample("ME").mean()
    gads_ma = gads.set_index("date")["gads_cost"].resample("ME").mean()
    fig, ax = plt.subplots(figsize=(13,4))
    ax.fill_between(fb_ma.index,   fb_ma.values,   alpha=0.10, color=C["fb"])
    ax.fill_between(gads_ma.index, gads_ma.values, alpha=0.10, color=C["google"])
    ax.plot(fb_ma.index,   fb_ma.values,   color=C["fb"],     lw=2.3, label="Facebook Ads")
    ax.plot(gads_ma.index, gads_ma.values, color=C["google"], lw=2.3, label="Google Ads")
    ax.legend(fontsize=10); style(ax,"Витрати ($)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Рисунок 3.21 – Розподіл бюджету між каналами по роках")
        yr_fb   = fb.groupby("year")["fb_cost"].sum().reset_index()
        yr_gads = gads.groupby("year")["gads_cost"].sum().reset_index()
        yr = yr_fb.merge(yr_gads, on="year")
        x = np.arange(len(yr))
        fig, ax = plt.subplots(figsize=(7,3.5))
        ax.bar(x, yr["fb_cost"],   width=0.55, color=C["fb"],    edgecolor="white", label="FB Ads")
        ax.bar(x, yr["gads_cost"], width=0.55, color=C["google"],edgecolor="white", label="Google Ads",
               bottom=yr["fb_cost"])
        ax.set_xticks(x); ax.set_xticklabels(yr["year"].astype(str))
        ax.legend(fontsize=9); style(ax,"Витрати ($)","Рік")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.22 – Частка бюджету за весь період")
        totals = [fb["fb_cost"].sum(), gads["gads_cost"].sum()]
        fig, ax = plt.subplots(figsize=(7,3.5))
        ax.pie(totals, labels=["Facebook Ads","Google Ads"],
               colors=[C["fb"],C["google"]], autopct="%1.1f%%", startangle=140,
               wedgeprops={"edgecolor":"white","linewidth":2})
        ax.set_title("Частка бюджету за весь досліджуваний період", fontsize=11)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Рисунок 3.23 – Порівняння середніх витрат по місяцях — FB vs Google")
        fb_m   = fb.groupby("month_name")["fb_cost"].mean().reindex(MONTH_ORDER)
        gads_m = gads.groupby("month_name")["gads_cost"].mean().reindex(MONTH_ORDER)
        x = np.arange(12); bw = 0.38
        fig, ax = plt.subplots(figsize=(7,3.5))
        ax.bar(x-bw/2, fb_m.values,   width=bw, color=C["fb"],    edgecolor="white", label="FB")
        ax.bar(x+bw/2, gads_m.values, width=bw, color=C["google"],edgecolor="white", label="Google")
        ax.set_xticks(x); ax.set_xticklabels(MONTH_ORDER, rotation=45, ha="right")
        ax.legend(fontsize=9); style(ax,"Витрати ($)","Місяць")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.24 – Порівняння середніх витрат по днях тижня — FB vs Google")
        fb_wd   = fb.groupby("weekday_name")["fb_cost"].mean().reindex(DAY_ORDER)
        gads_wd = gads.groupby("weekday_name")["gads_cost"].mean().reindex(DAY_ORDER)
        x = np.arange(7)
        fig, ax = plt.subplots(figsize=(7,3.5))
        ax.bar(x-bw/2, fb_wd.values,   width=bw, color=C["fb"],    edgecolor="white", label="FB")
        ax.bar(x+bw/2, gads_wd.values, width=bw, color=C["google"],edgecolor="white", label="Google")
        ax.set_xticks(x); ax.set_xticklabels(DAY_ORDER)
        ax.legend(fontsize=9); style(ax,"Витрати ($)","День")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Кореляційний аналіз ───────────────────────────────────────
    st.markdown("---")
    st.subheader("📊 Кореляційний аналіз (таблиця 2.2 зі звіту)")
    mc = fb[["date","fb_cost"]].merge(gads[["date","gads_cost"]],on="date",how="inner")
    mc = mc.merge(D["ga_paid"][["date","sessions"]].rename(columns={"sessions":"paid_s"}),
                  on="date",how="left")
    mc = mc.merge(D["ga_org"][["date","sessions"]].rename(columns={"sessions":"org_s"}),
                  on="date",how="left")
    results = []
    for a, b, label in [
        ("fb_cost","paid_s","FB Ads витрати → Платний трафік"),
        ("gads_cost","paid_s","Google Ads витрати → Платний трафік"),
        ("fb_cost","gads_cost","FB Ads витрати ↔ Google Ads витрати"),
        ("fb_cost","org_s","FB Ads витрати → Органічний трафік"),
    ]:
        sub = mc[[a,b]].dropna()
        r, p = stats.spearmanr(sub[a], sub[b])
        sig = "***" if p<0.001 else ("**" if p<0.01 else ("*" if p<0.05 else "н.з."))
        results.append({"Пара змінних":label, "r (Спірмен)":f"{r:+.3f}",
                         "p-значення":f"{p:.4f}", "Висновок":sig})
    st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════
# SALES CONVERSION
# ══════════════════════════════════════════════════════════════════

elif page == "🎯 Sales Conversion":
    st.title("🎯 Аналіз конверсійної ефективності кампаній")
    if not sales_ok:
        st.warning("Завантаж файл KAG_conversion_data.csv."); st.stop()

    df = load_sales(f_sales)
    camps = sorted(df["xyz_campaign_id"].unique())
    camp_map = {c: CAMP_COLORS[i%3] for i,c in enumerate(camps)}

    # Фільтри
    c1, c2 = st.columns(2)
    with c1:
        sel_camps = st.multiselect("Кампанії:", [f"Кампанія {c}" for c in camps],
                                   default=[f"Кампанія {c}" for c in camps])
    with c2:
        sel_ages = st.multiselect("Вікові групи:", AGE_ORDER, default=AGE_ORDER)

    sel_camp_ids = [int(s.split()[-1]) for s in sel_camps]
    df_f = df[df["xyz_campaign_id"].isin(sel_camp_ids) & df["age"].isin(sel_ages)]

    st.markdown("---")

    # ── Рис. 3.25 та 3.26 ────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Рисунок 3.25 – Витрати та кліки по кампаніях")
        agg = df_f.groupby("xyz_campaign_id").agg(
            Витрати=("Spent","sum"), Кліки=("Clicks","sum")).reset_index()
        x = np.arange(len(agg)); bw = 0.35
        fig, ax = plt.subplots(figsize=(7,3.5))
        ax.bar(x-bw/2, agg["Витрати"], width=bw, color=C["fb"],    edgecolor="white", label="Витрати ($)")
        ax.bar(x+bw/2, agg["Кліки"],   width=bw, color=C["google"],edgecolor="white", label="Кліки")
        ax.set_xticks(x); ax.set_xticklabels([f"Кампанія {c}" for c in agg["xyz_campaign_id"]])
        ax.legend(fontsize=9); style(ax,"Значення")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.26 – Підтверджені продажі по кампаніях")
        sales_agg = df_f.groupby("xyz_campaign_id")["Approved_Conversion"].sum().reset_index()
        clr_s = [camp_map[c] for c in sales_agg["xyz_campaign_id"]]
        fig, ax = plt.subplots(figsize=(7,3.5))
        bars = ax.bar(range(len(sales_agg)), sales_agg["Approved_Conversion"],
                      color=clr_s, edgecolor="white", width=0.5)
        for b,v in zip(bars, sales_agg["Approved_Conversion"]):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+1, str(int(v)), ha="center", fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(sales_agg)))
        ax.set_xticklabels([f"Кампанія {c}" for c in sales_agg["xyz_campaign_id"]])
        style(ax,"Продажі")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Рис. 3.27 та 3.28 ────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Рисунок 3.27 – Середній CTR по кампаніях")
        ctr_agg = df_f.groupby("xyz_campaign_id")["CTR"].mean().reset_index()
        clr_c = [camp_map[c] for c in ctr_agg["xyz_campaign_id"]]
        fig, ax = plt.subplots(figsize=(7,3.5))
        bars = ax.bar(range(len(ctr_agg)), ctr_agg["CTR"], color=clr_c, edgecolor="white", width=0.5)
        for b,v in zip(bars,ctr_agg["CTR"]):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.0005, f"{v:.3f}%", ha="center", fontsize=9)
        ax.set_xticks(range(len(ctr_agg)))
        ax.set_xticklabels([f"Кампанія {c}" for c in ctr_agg["xyz_campaign_id"]])
        style(ax,"CTR (%)")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.28 – Середній CVR по кампаніях")
        cvr_agg = df_f.groupby("xyz_campaign_id")["CVR"].mean().reset_index()
        clr_v = [camp_map[c] for c in cvr_agg["xyz_campaign_id"]]
        fig, ax = plt.subplots(figsize=(7,3.5))
        bars = ax.bar(range(len(cvr_agg)), cvr_agg["CVR"], color=clr_v, edgecolor="white", width=0.5)
        for b,v in zip(bars,cvr_agg["CVR"]):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.2, f"{v:.2f}%", ha="center", fontsize=9)
        ax.set_xticks(range(len(cvr_agg)))
        ax.set_xticklabels([f"Кампанія {c}" for c in cvr_agg["xyz_campaign_id"]])
        style(ax,"CVR (%)")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Рис. 3.29 — Воронка ──────────────────────────────────────
    st.subheader("Рисунок 3.29 – Конверсійна воронка: покази → кліки → зацікавленість → продажі")
    funnel = [
        ("Покази",    df_f["Impressions"].sum()),
        ("Кліки",     df_f["Clicks"].sum()),
        ("Зацікавл.", df_f["Total_Conversion"].sum()),
        ("Продажі",   df_f["Approved_Conversion"].sum()),
    ]
    labels = [f[0] for f in funnel]; values = [f[1] for f in funnel]
    fig, ax = plt.subplots(figsize=(13,3.5))
    fclr = [C["fb"], C["google"], C["organic"], C["paid"]]
    bars = ax.barh(labels[::-1], values[::-1], color=fclr[::-1], edgecolor="white", height=0.5)
    for bar, val in zip(bars, values[::-1]):
        pct = val/values[0]*100
        ax.text(bar.get_width()*1.01, bar.get_y()+bar.get_height()/2,
                f"{val:,.0f}  ({pct:.3f}%)", va="center", fontsize=9)
    ax.set_xlim(0, values[0]*1.35)
    style(ax,"","Кількість")
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Рис. 3.30 — Матриця кореляцій ───────────────────────────
    st.subheader("Рисунок 3.30 – Матриця кореляцій між маркетинговими метриками кампаній")
    corr_cols = ["Impressions","Clicks","Spent","Total_Conversion",
                 "Approved_Conversion","CTR","CVR","CPC"]
    corr_lbls = ["Покази","Кліки","Витрати","Конверсії","Продажі","CTR","CVR","CPC"]
    corr = df_f[corr_cols].corr()
    corr.index = corr_lbls; corr.columns = corr_lbls
    fig, ax = plt.subplots(figsize=(10,6))
    sns.heatmap(corr, ax=ax, cmap="RdYlGn", annot=True, fmt=".2f",
                linewidths=0.4, linecolor="white", vmin=-1, vmax=1,
                annot_kws={"size":9})
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Рис. 3.31 — Топ-10 CVR ───────────────────────────────────
    st.subheader("Рисунок 3.31 – Топ-10 оголошень за CVR (мінімум 10 кліків)")
    top10 = (df_f[df_f["Clicks"]>=10].nlargest(10,"CVR")
             [["ad_id","xyz_campaign_id","age","gender","CVR"]].reset_index(drop=True))
    top10["label"] = top10["ad_id"].astype(str)+"|"+top10["age"]+"|"+top10["gender"]
    clr_top = [camp_map.get(c, C["neutral"]) for c in top10["xyz_campaign_id"]]
    fig, ax = plt.subplots(figsize=(13,4))
    bars = ax.barh(top10["label"], top10["CVR"], color=clr_top, edgecolor="white")
    for bar,val in zip(bars,top10["CVR"]):
        ax.text(bar.get_width()+0.2, bar.get_y()+bar.get_height()/2,
                f"{val:.1f}%", va="center", fontsize=9)
    patches = [mpatches.Patch(color=camp_map[c], label=f"Кампанія {c}") for c in camps]
    ax.legend(handles=patches, fontsize=9, loc="lower right")
    style(ax,"","CVR (%)")
    ax.grid(axis="x", color="#E9ECEF"); ax.grid(axis="y", visible=False)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Рис. 3.32–3.35 — Аудиторія ──────────────────────────────
    c1, c2 = st.columns(2)
    bw = 0.38

    with c1:
        st.subheader("Рисунок 3.32 – Середній CTR по вікових групах та статі")
        agg = df_f.groupby(["age","gender"])["CTR"].mean().unstack(fill_value=0).reindex(AGE_ORDER)
        x = np.arange(len(AGE_ORDER))
        fig, ax = plt.subplots(figsize=(7,3.5))
        if "M" in agg.columns: ax.bar(x-bw/2, agg["M"], width=bw, color=C["male"],   edgecolor="white", label="Чоловіки")
        if "F" in agg.columns: ax.bar(x+bw/2, agg["F"], width=bw, color=C["female"], edgecolor="white", label="Жінки")
        ax.set_xticks(x); ax.set_xticklabels(AGE_ORDER)
        ax.legend(fontsize=9); style(ax,"CTR (%)","Вікова група")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.33 – Середній CVR по вікових групах та статі")
        agg2 = df_f.groupby(["age","gender"])["CVR"].mean().unstack(fill_value=0).reindex(AGE_ORDER)
        fig, ax = plt.subplots(figsize=(7,3.5))
        if "M" in agg2.columns: ax.bar(x-bw/2, agg2["M"], width=bw, color=C["male"],   edgecolor="white", label="Чоловіки")
        if "F" in agg2.columns: ax.bar(x+bw/2, agg2["F"], width=bw, color=C["female"], edgecolor="white", label="Жінки")
        ax.set_xticks(x); ax.set_xticklabels(AGE_ORDER)
        ax.legend(fontsize=9); style(ax,"CVR (%)","Вікова група")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Рисунок 3.34 – Витрати по сегментах")
        agg3 = df_f.groupby(["age","gender"])["Spent"].sum().unstack(fill_value=0).reindex(AGE_ORDER)
        fig, ax = plt.subplots(figsize=(7,3.5))
        if "M" in agg3.columns: ax.bar(x-bw/2, agg3["M"], width=bw, color=C["male"],   edgecolor="white", label="Чоловіки")
        if "F" in agg3.columns: ax.bar(x+bw/2, agg3["F"], width=bw, color=C["female"], edgecolor="white", label="Жінки")
        ax.set_xticks(x); ax.set_xticklabels(AGE_ORDER)
        ax.legend(fontsize=9); style(ax,"Витрати ($)","Вікова група")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.35 – Підтверджені продажі по сегментах")
        agg4 = df_f.groupby(["age","gender"])["Approved_Conversion"].sum().unstack(fill_value=0).reindex(AGE_ORDER)
        fig, ax = plt.subplots(figsize=(7,3.5))
        if "M" in agg4.columns: ax.bar(x-bw/2, agg4["M"], width=bw, color=C["male"],   edgecolor="white", label="Чоловіки")
        if "F" in agg4.columns: ax.bar(x+bw/2, agg4["F"], width=bw, color=C["female"], edgecolor="white", label="Жінки")
        ax.set_xticks(x); ax.set_xticklabels(AGE_ORDER)
        ax.legend(fontsize=9); style(ax,"Продажі","Вікова група")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Рис. 3.36 та 3.37 — Теплові карти ───────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Рисунок 3.36 – Теплова карта: CVR по вікова група × кампанія")
        hc = df_f.groupby(["age","xyz_campaign_id"])["CVR"].mean().unstack(fill_value=0).reindex(AGE_ORDER)
        hc.columns = [f"Кампанія {c}" for c in hc.columns]
        fig, ax = plt.subplots(figsize=(7,4))
        sns.heatmap(hc, ax=ax, cmap="YlOrRd", annot=True, fmt=".2f",
                    linewidths=0.4, linecolor="white", annot_kws={"size":11,"fontweight":"bold"})
        ax.set_xlabel("Кампанія"); ax.set_ylabel("Вікова група")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.37 – Теплова карта: CTR по вікова група × кампанія")
        hctr = df_f.groupby(["age","xyz_campaign_id"])["CTR"].mean().unstack(fill_value=0).reindex(AGE_ORDER)
        hctr.columns = [f"Кампанія {c}" for c in hctr.columns]
        fig, ax = plt.subplots(figsize=(7,4))
        sns.heatmap(hctr, ax=ax, cmap="Blues", annot=True, fmt=".3f",
                    linewidths=0.4, linecolor="white", annot_kws={"size":11})
        ax.set_xlabel("Кампанія"); ax.set_ylabel("Вікова група")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Рис. 3.38 — Scatter ──────────────────────────────────────
    st.subheader("Рисунок 3.38 – Scatter: витрати vs підтверджені продажі по оголошеннях")
    fig, ax = plt.subplots(figsize=(13,4))
    for i,(camp_id,grp) in enumerate(df_f.groupby("xyz_campaign_id")):
        ax.scatter(grp["Spent"], grp["Approved_Conversion"],
                   color=CAMP_COLORS[i%3], label=f"Кампанія {camp_id}",
                   alpha=0.5, s=25, edgecolors="none")
    ax.legend(fontsize=10)
    style(ax,"Продажі","Витрати ($)")
    ax.grid(axis="both", color="#E9ECEF")
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Рисунок 3.39 – Середній CPA по вікових групах")
        cpa_age = df_f[df_f["Approved_Conversion"]>0].groupby("age")["CPA"].mean().reindex(AGE_ORDER)
        clr_cpa = []
        for v in cpa_age:
            if v == cpa_age.min():  clr_cpa.append("#2DC653")
            elif v == cpa_age.max():clr_cpa.append("#E63946")
            else:                   clr_cpa.append(C["fb"])
        fig, ax = plt.subplots(figsize=(7,3.5))
        bars = ax.bar(AGE_ORDER, cpa_age.values, color=clr_cpa, edgecolor="white", width=0.6)
        for b,v in zip(bars,cpa_age.values):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
                    f"${v:.2f}", ha="center", fontsize=10, fontweight="bold")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color="#2DC653",label="Найнижчий CPA"),
                           Patch(color="#E63946",label="Найвищий CPA")], fontsize=9)
        style(ax,"CPA ($)","Вікова група")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c2:
        st.subheader("Рисунок 3.40 – Топ-15 кодів інтересів за середнім CVR")
        int_cvr = (df_f[df_f["Clicks"]>=5].groupby("interest")["CVR"].mean()
                   .sort_values(ascending=False).head(15))
        clr_int = [C["accent"] if v==int_cvr.max() else C["fb"] for v in int_cvr]
        fig, ax = plt.subplots(figsize=(7,3.5))
        ax.barh(int_cvr.index.astype(str), int_cvr.values, color=clr_int, edgecolor="white")
        style(ax,"","CVR (%)")
        ax.grid(axis="x", color="#E9ECEF"); ax.grid(axis="y", visible=False)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Рис. 3.41 — Воронки кампаній ────────────────────────────
    st.subheader("Рисунок 3.41 – Порівняння воронок трьох кампаній по етапах (% від показів, лог. шкала)")
    fc = df_f.groupby("xyz_campaign_id").agg(
        Покази   =("Impressions","sum"),
        Кліки    =("Clicks","sum"),
        Конверсії=("Total_Conversion","sum"),
        Продажі  =("Approved_Conversion","sum"),
    ).reset_index()
    stages = ["Покази","Кліки","Конверсії","Продажі"]
    fp = fc.copy()
    for col in stages[1:]:
        fp[col] = fc[col] / fc["Покази"] * 100
    fp["Покази"] = 100.0
    x = np.arange(len(stages)); bw = 0.25
    fig, ax = plt.subplots(figsize=(13,4))
    for i, row in fp.iterrows():
        offset = (i-1)*bw
        ax.bar(x+offset, [row[s] for s in stages], width=bw,
               color=CAMP_COLORS[i%3], label=f"Кампанія {int(row['xyz_campaign_id'])}",
               edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(stages)
    ax.set_yscale("log")
    ax.legend(fontsize=10)
    style(ax,"% від показів (лог.)","Етап воронки")
    plt.tight_layout(); st.pyplot(fig); plt.close()
