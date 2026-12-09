import warnings
import linearmodels as lm
import numpy as np
import pandas as pd
import wbgapi as wb

warnings.filterwarnings("ignore")

# Очищенная выборка: 17 несырьевых транзитивных стран ЦВЕ, Балтии и СНГ
# (исключены крупные нефтегазовые экспортеры: RUS, KAZ, AZE)
countries = [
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

print("1. Скачиваем данные по 17 несырьевым странам из WDI (db=2)...")
indicators = {
    "NY.GDP.PCAP.PP.KD": "gdp_pc",
    "BX.KLT.DINV.WD.GD.ZS": "fdi",
    "NE.GDI.TOTL.ZS": "inv",
    "GC.XPN.TOTL.GD.ZS": "gov_spend",
    "NE.TRD.GNFS.ZS": "trade_open",
    "FP.CPI.TOTL.ZG": "inflation",
}

df = wb.data.DataFrame(
    indicators.keys(), economy=countries, time=range(2000, 2025), db=2
)

df = df.stack().unstack(level=1)
df.columns = [indicators[col] for col in df.columns]
df.index.names = ["country", "year"]
df = df.reset_index()
df["year"] = df["year"].str.replace("YR", "").astype(int)
df = df.sort_values(["country", "year"]).set_index(["country", "year"])

df["gdp_growth"] = df.groupby(level=0)["gdp_pc"].pct_change() * 100
df["ln_gdp_lag1"] = np.log(df.groupby(level=0)["gdp_pc"].shift(1))
df["fdi_3yr_avg"] = df.groupby(level=0)["fdi"].transform(
    lambda x: x.shift(1).rolling(3).mean()
)
df["inv_3yr_avg"] = df.groupby(level=0)["inv"].transform(
    lambda x: x.shift(1).rolling(3).mean()
)
df["gov_spend_lag1"] = df.groupby(level=0)["gov_spend"].shift(1)
df["trade_open_lag1"] = df.groupby(level=0)["trade_open"].shift(1)
df["ln_infl_lag1"] = np.log1p(
    df.groupby(level=0)["inflation"].shift(1).clip(lower=0)
)

vars_needed = [
    "gdp_growth",
    "ln_gdp_lag1",
    "fdi_3yr_avg",
    "inv_3yr_avg",
    "gov_spend_lag1",
    "trade_open_lag1",
    "ln_infl_lag1",
]
model_data = df.dropna(subset=vars_needed)

formula = (
    "gdp_growth ~ 1 + ln_gdp_lag1 + fdi_3yr_avg + inv_3yr_avg + gov_spend_lag1"
    " + trade_open_lag1 + ln_infl_lag1 + EntityEffects + TimeEffects"
)
model = lm.PanelOLS.from_formula(formula, data=model_data)
results = model.fit(cov_type="clustered", cluster_entity=True)

print("\n" + "=" * 80)
print(results.summary)
