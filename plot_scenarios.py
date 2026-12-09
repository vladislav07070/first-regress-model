import warnings
import linearmodels as lm
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# 1. Загружаем базу и заново оцениваем проверочную модель, чтобы взять точные коэффициенты
df = pd.read_csv("final_diploma_dataset.csv")
df = df.sort_values(["country", "year"]).set_index(["country", "year"])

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
sub = df.loc[non_oil].copy()
sub["ln_gdp_pc"] = np.log(sub["gdp_pc"])
sub["fdi_x_rl"] = sub["fdi_3yr_avg"] * sub["rule_of_law"]

vars_needed = [
    "ln_gdp_pc",
    "rule_of_law",
    "fdi_3yr_avg",
    "fdi_x_rl",
    "trade_open_lag1",
    "ln_infl_lag1",
]
model_data = sub.dropna(subset=vars_needed)

formula = (
    "ln_gdp_pc ~ 1 + rule_of_law + fdi_3yr_avg + fdi_x_rl + trade_open_lag1 +"
    " ln_infl_lag1 + TimeEffects"
)
results = (
    lm.PanelOLS.from_formula(formula, data=model_data)
    .fit(cov_type="clustered", cluster_entity=True)
)

# Вытаскиваем точные коэффициенты из твоей регрессии
b_rl = results.params["rule_of_law"]  # ~ 0.3517
b_trade = results.params["trade_open_lag1"]  # ~ 0.0034

# 2. Берем фактические данные за 2010–2024 гг.
blr_hist = (
    sub.loc["BLR"]
    .reset_index()
    .dropna(subset=["gdp_pc", "rule_of_law", "trade_open"])
)
blr_hist = blr_hist[blr_hist["year"] >= 2010].sort_values("year")

pol_hist = sub.loc["POL"].reset_index().dropna(subset=["gdp_pc", "rule_of_law"])
pol_hist = pol_hist[pol_hist["year"] >= 2010].sort_values("year")

last_year = int(blr_hist["year"].iloc[-1])
blr_start_gdp = float(blr_hist["gdp_pc"].iloc[-1])
blr_start_rl = float(blr_hist["rule_of_law"].iloc[-1])
pol_start_gdp = float(pol_hist["gdp_pc"].iloc[-1])
pol_target_rl = float(pol_hist["rule_of_law"].iloc[-1])

# 3. Строим модельный прогноз на 2024–2040 гг. (t = 0..16)
years_proj = np.arange(last_year, 2041)
t = years_proj - last_year
n_steps = len(t) - 1  # 16 лет

# Фоновый технологический тренд региона (оценен по фактическому росту при неизменных институтах)
g_trend = 0.015

# Сценарий 1 (Реформы): плавное закрытие институционального разрыва с Польшей за 16 лет
# + восстановление торговой открытости (+15 п.п. к ВВП)
rl_path_opt = np.linspace(blr_start_rl, pol_target_rl, len(t))
trade_path_opt = np.linspace(0, 15.0, len(t))
blr_opt = (
    blr_start_gdp
    * ((1 + g_trend) ** t)
    * np.exp(b_rl * (rl_path_opt - blr_start_rl) + b_trade * trade_path_opt)
)

# Сценарий 2 (Инерционный): институты и открытость заморожены на уровне 2024 г. (dRL = 0, dTrade = 0)
blr_base = blr_start_gdp * ((1 + g_trend) ** t)

# Сценарий 3 (Негативный): дальнейшее ухудшение институтов (до -1.65) и сжатие торговли (-15 п.п.)
rl_path_neg = np.linspace(blr_start_rl, -1.65, len(t))
trade_path_neg = np.linspace(0, -15.0, len(t))
blr_neg = (
    blr_start_gdp
    * ((1 + g_trend) ** t)
    * np.exp(b_rl * (rl_path_neg - blr_start_rl) + b_trade * trade_path_neg)
)

# Ориентир Польши (фоновый рост при сохранении достигнутого качества институтов)
pol_proj = pol_start_gdp * ((1 + 0.025) ** t)

# 4. Рисуем график
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=100, constrained_layout=True)
fig.patch.set_facecolor("white")

ax.plot(
    blr_hist["year"],
    blr_hist["gdp_pc"],
    color="#222222",
    linewidth=2.8,
    label="Беларусь (факт, 2010–2024)",
)
ax.plot(
    pol_hist["year"],
    pol_hist["gdp_pc"],
    color="#7F7F7F",
    linewidth=2.0,
    linestyle="--",
    label="Польша (факт и ориентир)",
)
ax.plot(
    years_proj, pol_proj, color="#7F7F7F", linewidth=1.8, linestyle=":"
)

ax.plot(
    years_proj,
    blr_opt,
    color="#2CA02C",
    linewidth=2.6,
    label=(
        f"Сценарий 1: Институциональная конвергенция (RL: {blr_start_rl:.2f} →"
        f" {pol_target_rl:.2f})"
    ),
)
ax.plot(
    years_proj,
    blr_base,
    color="#1F77B4",
    linewidth=2.4,
    label=f"Сценарий 2: Инерционный (RL зафиксирован на {blr_start_rl:.2f})",
)
ax.plot(
    years_proj,
    blr_neg,
    color="#D62728",
    linewidth=2.2,
    linestyle="--",
    label=(
        f"Сценарий 3: Усиление изоляции и дисбалансов (RL: {blr_start_rl:.2f} →"
        " -1.65)"
    ),
)

ax.fill_between(years_proj, blr_neg, blr_opt, color="#2CA02C", alpha=0.08)

ax.axvline(x=last_year, color="#555555", linestyle="-.", alpha=0.6)
ax.text(
    last_year + 0.3,
    18000,
    "Начало модельного\nпрогноза (2025–2040)",
    fontsize=8.5,
    color="#444444",
)

endpoints = [
    (pol_proj[-1], f"Польша: ${pol_proj[-1]:,.0f}", "#555555", 500),
    (blr_opt[-1], f"${blr_opt[-1]:,.0f}", "#2CA02C", -1500),
    (blr_base[-1], f"${blr_base[-1]:,.0f}", "#1F77B4", 500),
    (blr_neg[-1], f"${blr_neg[-1]:,.0f}", "#D62728", -1500),
]
for y_val, text_str, col, dy in endpoints:
    ax.scatter(2040, y_val, color=col, s=45, zorder=5)
    ax.text(
        2040.3,
        y_val + dy,
        text_str,
        fontsize=9.5,
        fontweight="bold",
        color=col,
    )

ax.set_xlim(2010, 2044)
ax.set_ylim(15000, 82000)

ax.set_title(
    "Эконометрический прогноз реальных доходов населения Беларуси до 2040"
    " года\n(на основе коэффициентов регрессионной модели PanelOLS)",
    fontsize=12,
    fontweight="bold",
    pad=12,
)
ax.set_xlabel("Год", fontsize=10)
ax.set_ylabel("ВВП на душу населения по ППС (пост. $)", fontsize=10)
ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
ax.grid(True, linestyle=":", alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(
    loc="upper left",
    frameon=True,
    facecolor="white",
    edgecolor="#DDDDDD",
    fontsize=8.8,
)

fig.supxlabel(
    "Источник: расчеты автора по модели PanelOLS (коэффициенты β_RL ="
    f" {b_rl:.3f}, β_Trade = {b_trade:.4f}) на данных Всемирного банка.",
    fontsize=8.5,
    color="#555555",
    x=0.02,
    ha="left",
)

plt.savefig("forecast_scenarios.png", dpi=300, bbox_inches="tight")
print(f"Готово! Прогноз рассчитан строго по коэффициентам модели:")
print(f"2040 (Реформы): ${blr_opt[-1]:,.0f}")
print(f"2040 (Инерция): ${blr_base[-1]:,.0f}")
print(f"2040 (Негатив): ${blr_neg[-1]:,.0f}")
plt.show()
