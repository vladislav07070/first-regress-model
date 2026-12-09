import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns

# 1. Загружаем твою финальную объединенную базу
df = pd.read_csv("final_diploma_dataset.csv")

non_oil = [
    "BLR",
    "POL",
    "CZE",
    "SVK",
    "HUN",
    "LTU",
    "LVA",
    "EST",
    "ROU",
    "BGR",
    "HRV",
    "SVN",
    "UKR",
    "ARM",
    "GEO",
    "MDA",
    "SRB",
]

# Берем средние значения по каждой стране за последние 5 лет (2020–2024),
# чтобы сгладить разовые скачки ковида и кризисов и показать устойчивое положение стран
recent = (
    df[(df["country"].isin(non_oil)) & (df["year"] >= 2020)]
    .groupby("country")[["rule_of_law", "gdp_pc"]]
    .mean()
    .dropna()
    .reset_index()
)

# Словарь русских названий для подписей на графике
names_ru = {
    "BLR": "Беларусь",
    "POL": "Польша",
    "CZE": "Чехия",
    "SVK": "Словакия",
    "HUN": "Венгрия",
    "LTU": "Литва",
    "LVA": "Латвия",
    "EST": "Эстония",
    "ROU": "Румыния",
    "BGR": "Болгария",
    "HRV": "Хорватия",
    "SVN": "Словения",
    "UKR": "Украина",
    "ARM": "Армения",
    "GEO": "Грузия",
    "MDA": "Молдова",
    "SRB": "Сербия",
}
recent["name_ru"] = recent["country"].map(names_ru)

# 2. Настраиваем стиль графика
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=100, constrained_layout=True)
fig.patch.set_facecolor("white")

# Рисуем линию регрессии с 95% доверительным интервалом (светло-синяя заливка)
sns.regplot(
    data=recent,
    x="rule_of_law",
    y="gdp_pc",
    ax=ax,
    scatter=False,
    color="#1F77B4",
    line_kws={
        "linewidth": 2.2,
        "label": "Линия линейного тренда (OLS)",
    },
)

# Наносим точки стран: выделяем Беларусь красным, Польшу/Чехию/Литву синим, остальные серым
for _, row in recent.iterrows():
    code = row["country"]
    if code == "BLR":
        color, size, zorder = "#D62728", 130, 5
    elif code in ["POL", "CZE", "LTU", "EST"]:
        color, size, zorder = "#1F77B4", 90, 4
    else:
        color, size, zorder = "#7F7F7F", 65, 3

    ax.scatter(
        row["rule_of_law"],
        row["gdp_pc"],
        color=color,
        s=size,
        zorder=zorder,
        edgecolors="white",
        linewidth=1.2,
    )

    # Аккуратно расставляем подписи стран, чтобы они не налезали друг на друга
    offset_x, offset_y = 0.04, 500
    if code == "BLR":
        offset_x, offset_y = 0.04, -1400
    elif code == "POL":
        offset_x, offset_y = -0.22, 1100
    elif code == "CZE":
        offset_x, offset_y = -0.22, 900
    elif code == "SVN":
        offset_x, offset_y = -0.28, 700
    elif code == "EST":
        offset_x, offset_y = -0.24, -1400
    elif code == "LTU":
        offset_x, offset_y = 0.04, -1100
    elif code == "HUN":
        offset_x, offset_y = 0.04, -1100

    fontweight = "bold" if code in ["BLR", "POL", "CZE"] else "normal"
    text_color = (
        "#D62728"
        if code == "BLR"
        else ("#1F77B4" if code in ["POL", "CZE"] else "#333333")
    )

    ax.text(
        row["rule_of_law"] + offset_x,
        row["gdp_pc"] + offset_y,
        row["name_ru"],
        fontsize=9.5,
        fontweight=fontweight,
        color=text_color,
    )

# Считаем R^2 для этой диаграммы рассеяния и выводим в аккуратной рамке
corr = np.corrcoef(recent["rule_of_law"], recent["gdp_pc"])[0, 1]
r2 = corr**2
ax.text(
    0.04,
    0.88,
    f"Коэффициент корреляции r = {corr:.2f}\nДетерминация R² = {r2:.2f}"
    f" ({r2*100:.0f}% объясненной дисперсии)",
    transform=ax.transAxes,
    fontsize=9.5,
    bbox=dict(
        boxstyle="round,pad=0.5",
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
    ),
)

# Оформление осей и заголовков
ax.set_title(
    "Зависимость уровня доходов населения от качества институтов\n"
    "(17 несырьевых транзитивных экономик, среднее за 2020–2024 гг.)",
    fontsize=12,
    fontweight="bold",
    pad=12,
)
ax.set_xlabel(
    "Индекс верховенства права (Rule of Law, от -2.5 до +2.5)", fontsize=10
)
ax.set_ylabel("ВВП на душу населения по ППС (пост. $)", fontsize=10)
ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
ax.axvline(x=0, color="gray", linestyle=":", alpha=0.6)
ax.grid(True, linestyle=":", alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.supxlabel(
    "Источник: расчеты автора по данным Всемирного банка (WDI и WGI).",
    fontsize=8.5,
    color="#555555",
    x=0.02,
    ha="left",
)

plt.savefig("institutions_scatter.png", dpi=300, bbox_inches="tight")
print(
    "Готово! График сохранен в файл institutions_scatter.png в папке проекта."
)
plt.show()
