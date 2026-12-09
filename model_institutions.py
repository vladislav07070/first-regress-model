import warnings
import linearmodels as lm
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# 1. Загружаем твою макроэкономическую базу
df = pd.read_csv("panel_data_improved.csv")

# 2. Загружаем скачанный файл wgi.csv
wgi_raw = pd.read_csv("wgi.csv", encoding="cp1252")


# Оставляем только строку с оценкой Rule of Law (ищем по подстроке, чтобы не ошибиться в названии)
wgi_raw = wgi_raw[
    wgi_raw["Series Name"].str.contains(
        "Rule of Law - Governance estimate", na=False
    )
].copy()

# Переворачиваем таблицу из широкого формата в длинный (Страна - Год)
year_cols = [col for col in wgi_raw.columns if "[YR" in col]
wgi_long = wgi_raw.melt(
    id_vars=["Country Code"],
    value_vars=year_cols,
    var_name="year_str",
    value_name="rule_of_law",
)

wgi_long["year"] = wgi_long["year_str"].str[:4].astype(int)
wgi_long["rule_of_law"] = pd.to_numeric(
    wgi_long["rule_of_law"], errors="coerce"
)
wgi_clean = wgi_long[["Country Code", "year", "rule_of_law"]].rename(
    columns={"Country Code": "country"}
)

# 3. Склеиваем макроэкономику и институты
full_df = pd.merge(df, wgi_clean, on=["country", "year"], how="left")
full_df = full_df.sort_values(["country", "year"]).set_index(
    ["country", "year"]
)

# 4. Создаем лаг институтов и ПЕРЕМЕННУЮ ВЗАИМОДЕЙСТВИЯ (FDI * Институты)
full_df["rl_lag1"] = full_df.groupby(level=0)["rule_of_law"].shift(1)
full_df["fdi_x_rl"] = full_df["fdi_3yr_avg"] * full_df["rl_lag1"]

# Оставляем 17 несырьевых стран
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
sub_df = full_df.loc[non_oil].dropna(
    subset=[
        "gdp_growth",
        "ln_gdp_lag1",
        "fdi_3yr_avg",
        "rl_lag1",
        "fdi_x_rl",
        "ln_infl_lag1",
    ]
)

# 5. Запускаем финальную институциональную модель
formula = (
    "gdp_growth ~ 1 + ln_gdp_lag1 + fdi_3yr_avg + rl_lag1 + fdi_x_rl +"
    " ln_infl_lag1 + EntityEffects + TimeEffects"
)
model = lm.PanelOLS.from_formula(formula, data=sub_df)
results = model.fit(cov_type="clustered", cluster_entity=True)

print("\n" + "=" * 80)
print(results.summary)

full_df.to_csv("final_diploma_dataset.csv")
