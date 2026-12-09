import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd

# 1. Загружаем твою базу данных
df = pd.read_csv("panel_data_improved.csv")

target_countries = {
    "BLR": {"label": "Беларусь", "color": "#D62728", "lw": 2.8, "ls": "-"},
    "POL": {"label": "Польша", "color": "#1F77B4", "lw": 2.2, "ls": "-"},
    "CZE": {"label": "Чехия", "color": "#2CA02C", "lw": 2.0, "ls": "--"},
    "LTU": {"label": "Литва", "color": "#FF7F0E", "lw": 2.0, "ls": "-."},
}

sub = df[df["country"].isin(target_countries.keys())].copy()

# 2. Создаем фигуру с нормальным экранным DPI (100) и умной версткой constrained_layout
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(13, 5.8), dpi=100, constrained_layout=True
)
fig.patch.set_facecolor("white")

# --- ЛЕВЫЙ ГРАФИК: Реальный ВВП на душу населения по ППС ---
for code, style in target_countries.items():
    country_data = sub[sub["country"] == code].sort_values("year")
    ax1.plot(
        country_data["year"],
        country_data["gdp_pc"],
        label=style["label"],
        color=style["color"],
        linewidth=style["lw"],
        linestyle=style["ls"],
    )

ax1.set_title(
    "Динамика реальных доходов\n(ВВП по ППС на душу, пост. цены)",
    fontsize=11,
    fontweight="bold",
    pad=10,
)
ax1.set_ylabel("Международные доллары ($)", fontsize=9.5)
ax1.set_xlabel("Год", fontsize=9.5)
ax1.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Аннотация точки расхождения трендов
ax1.axvline(x=2011, color="gray", linestyle="--", alpha=0.6)
ax1.text(
    2011.5,
    16500,
    "Расхождение\nтрендов (>2011 г.)",
    fontsize=8.5,
    color="#444444",
)

# --- ПРАВЫЙ ГРАФИК: Доля инвестиций в ВВП (%) ---
for code, style in target_countries.items():
    country_data = sub[sub["country"] == code].sort_values("year")
    ax2.plot(
        country_data["year"],
        country_data["inv"],
        label=style["label"],
        color=style["color"],
        linewidth=style["lw"],
        linestyle=style["ls"],
    )

ax2.set_title(
    "Норма валового накопления капитала\n(Инвестиции в основной капитал, % ВВП)",
    fontsize=11,
    fontweight="bold",
    pad=10,
)
ax2.set_ylabel("Процент от ВВП (%)", fontsize=9.5)
ax2.set_xlabel("Год", fontsize=9.5)
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(
    loc="upper right",
    frameon=True,
    facecolor="white",
    edgecolor="#DDDDDD",
    fontsize=9.5,
)

# Общий заголовок и подпись источника
fig.suptitle(
    "Экономический рост и инвестиционная активность в Беларуси и странах ЦВЕ"
    " (2000–2024 гг.)",
    fontsize=13,
    fontweight="bold",
)
fig.supxlabel(
    "Источник: расчеты автора по данным Всемирного банка (World Development"
    " Indicators).",
    fontsize=8.5,
    color="#555555",
    x=0.02,
    ha="left",
)

# Сохраняем в высоком разрешении с обрезкой пустых полей (bbox_inches="tight")
plt.savefig("convergence_chart.png", dpi=300, bbox_inches="tight")
print("Готово! Открой файл convergence_chart.png в папке проекта.")
plt.show()
