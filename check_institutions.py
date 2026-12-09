import warnings
import linearmodels as lm
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# 1. Загружаем твою готовую базу данных
df = pd.read_csv("final_diploma_dataset.csv")
df = df.sort_values(["country", "year"]).set_index(["country", "year"])

# Берем 17 несырьевых транзитивных экономик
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

# 2. Создаем логарифм текущего ВВП на душу и переменную взаимодействия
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

# 3. Запускаем регрессию без EntityEffects (сравниваем страны между собой с учетом общих кризисов TimeEffects)
formula = (
    "ln_gdp_pc ~ 1 + rule_of_law + fdi_3yr_avg + fdi_x_rl + trade_open_lag1 +"
    " ln_infl_lag1 + TimeEffects"
)
model = lm.PanelOLS.from_formula(formula, data=model_data)
results = model.fit(cov_type="clustered", cluster_entity=True)

print("\n" + "=" * 80)
print("ПРОВЕРОЧНАЯ МОДЕЛЬ: ВЛИЯНИЕ ИНСТИТУТОВ НА УРОВЕНЬ ДОХОДОВ (LN_GDP_PC)")
print("=" * 80)
print(results.summary)

# 4. Считаем конкретный прогноз для Беларуси на основе полученных коэффициентов
b_rl = results.params["rule_of_law"]
blr_latest = sub.loc["BLR"].dropna(subset=["gdp_pc", "rule_of_law"]).iloc[-1]
pol_latest = sub.loc["POL"].dropna(subset=["gdp_pc", "rule_of_law"]).iloc[-1]

gap_rl = pol_latest["rule_of_law"] - blr_latest["rule_of_law"]
predicted_growth_pct = (np.exp(b_rl * gap_rl) - 1) * 100
predicted_gdp = blr_latest["gdp_pc"] * np.exp(b_rl * gap_rl)

print("\n" + "-" * 80)
print(f"Индекс Rule of Law в Беларуси: {blr_latest['rule_of_law']:.2f}")
print(f"Индекс Rule of Law в Польше:   {pol_latest['rule_of_law']:.2f}")
print(f"Текущий ВВП по ППС (Беларусь): ${blr_latest['gdp_pc']:,.0f}")
print(
    "Прогноз ВВП по ППС Беларуси при достижении качества институтов Польши:"
    f" ${predicted_gdp:,.0f} (+{predicted_growth_pct:.1f}%)"
)
print("-" * 80)
