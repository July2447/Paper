#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""机制检验 + 异质性分析 + 安慰剂检验（双向固定效应 + 县域聚类）"""
import pandas as pd, numpy as np, os, json
from linearmodels.panel import PanelOLS

BASE = "/Users/qiyue/WorkBuddy/WWWWOK/output/县域DID数据"
df = pd.read_csv(os.path.join(BASE, "县域DID面板.csv"))
df = df[df["年份"] >= 2010].copy()
df = df.replace([np.inf, -np.inf], np.nan)

controls = ["ln_土地面积", "ln_人口", "经济发展水平", "ln_一产增加值", "人力资本水平", "ln_规模工业", "财政自给率"]
df = df.sort_values(["区县代码", "年份"])
for c in controls:
    df[f"{c}_lag"] = df.groupby("区县代码")[c].shift(1)
lag = [f"{c}_lag" for c in controls]

def fit(yvar, xs, sub=None, cluster=True):
    d = df if sub is None else sub
    cols = [yvar] + xs
    d2 = d[cols].dropna()
    X = d2[xs].astype(float)
    y = d2[yvar].astype(float)
    res = PanelOLS(y, X, entity_effects=True, time_effects=True, drop_absorbed=True)
    return res.fit(cov_type="clustered", cluster_entity=cluster)

def report(res, label, key="did"):
    p = res.params.get(key, np.nan)
    se = res.std_errors.get(key, np.nan)
    t = res.tstats.get(key, np.nan)
    pv = res.pvalues.get(key, np.nan)
    star = "***" if pv < 0.01 else ("**" if pv < 0.05 else ("*" if pv < 0.1 else ""))
    print(f"{label:36s} {key} = {p:+.4f}{star}  (se={se:.4f}, t={t:.2f}, p={pv:.4f})  N={int(res.nobs)}")

df = df.set_index(["区县代码", "年份"])

# ============ 一、机制检验 ============
# 思路：政策 did -> 机制变量 M，验证政策是否推动了各机制渠道
# y 篇机制：消费需求(社消)、非农产业集聚、资金流动性、人口流动性、政府规模
print("=" * 84)
print("一、机制检验（did -> 机制变量，双向固定效应 + 县域聚类）")
print("=" * 84)
mechanisms = {
    "ln_社消":       "消费需求（社会消费品零售额对数）",
    "资金流动性":     "资金流动性（贷款/GDP）",
    "人口流动性":     "人口流动性（户籍-常住）",
    "政府规模":       "政府规模（财政支出/GDP）",
}
for m, desc in mechanisms.items():
    res = fit(m, ["did"] + lag)
    report(res, f"did -> {m}（{desc}）")

# ============ 二、异质性分析 ============
print("\n" + "=" * 84)
print("二、异质性分析（分子样本，双向固定效应 + 县域聚类）")
print("=" * 84)

# 2.1 东中西部
print("\n【2.1 东中西部异质性】被解释变量 Upgrade，did + 全部控制变量")
for region in ["东部", "中部", "西部"]:
    sub = df[df["所属地域"] == region]
    res = fit("Upgrade", ["did"] + lag, sub=sub)
    report(res, f"  {region}地区")

# 2.2 政策批次异质性（早批 vs 晚批）
print("\n【2.2 政策批次异质性】2014-2016 早批 vs 2017-2019 晚批（对照组各自对照）")
# 构造：仅保留"该批次处理组 + 从未处理对照组"
never_treated = df[df["treat"] == 0].index
for label, lo, hi in [("早批(2014-2016)", 2014, 2016), ("晚批(2017-2019)", 2017, 2019)]:
    batch_idx = df[(df["入选年份"] >= lo) & (df["入选年份"] <= hi)].index
    idx = batch_idx.union(never_treated)
    sub = df.loc[idx]
    res = fit("Upgrade", ["did"] + lag, sub=sub)
    report(res, f"  {label}")

# 2.3 初始产业结构水平异质性（中位数分组）
print("\n【2.3 初始产业结构异质性】按 2010 年 Upgrade 中位数分组")
dfl = df.reset_index()
base2010 = dfl[dfl["年份"] == 2010][["区县代码", "Upgrade"]].set_index("区县代码")["Upgrade"]
median = base2010.median()
low_counties = base2010[base2010 <= median].index
high_counties = base2010[base2010 > median].index
for label, idx in [("低初始升级水平", low_counties), ("高初始升级水平", high_counties)]:
    sub = df.loc[df.index.get_level_values(0).isin(idx)]
    res = fit("Upgrade", ["did"] + lag, sub=sub)
    report(res, f"  {label}")

# ============ 三、安慰剂检验（随机化推断）============
print("\n" + "=" * 84)
print("三、安慰剂检验（随机化推断，随机抽取伪处理组 500 次）")
print("=" * 84)
rng = np.random.default_rng(42)
# 还原真实数据（非滞后）
real = df.reset_index().copy()
# 处理组区县及入选年份的真实结构：按区县取入选年份
treat_counties = real[real["treat"] == 1].groupby("区县代码")["入选年份"].first()
treat_years = treat_counties.values
n_treat = len(treat_counties)
all_counties = real["区县代码"].unique()
n_iter = 500

# 预先把控制变量滞后列准备好（真实已在上方 df 中 lag 过，这里用 df）
panel_lag = df.reset_index()
placebo_coefs = []
for i in range(n_iter):
    # 随机抽取 n_treat 个区县作为伪处理组
    fake_treat = rng.choice(all_counties, size=n_treat, replace=False)
    fake_year = rng.choice(treat_years, size=n_treat, replace=True)
    fake_map = dict(zip(fake_treat, fake_year))
    p = panel_lag.copy()
    p["fake_year"] = p["区县代码"].map(fake_map)
    p["fake_did"] = ((p["treat"] == 0) | (p["区县代码"].isin(fake_treat))) & \
                    (p["年份"] >= p["fake_year"].fillna(9999)).astype(float)
    # 用 fake_did 跑回归，只取系数
    p = p.dropna(subset=["Upgrade", "fake_did"] + lag)
    p = p.set_index(["区县代码", "年份"])
    X = p[["fake_did"] + lag].astype(float)
    y = p["Upgrade"].astype(float)
    try:
        r = PanelOLS(y, X, entity_effects=True, time_effects=True, drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)
        placebo_coefs.append(r.params["fake_did"])
    except Exception:
        pass
    if (i + 1) % 100 == 0:
        print(f"  已迭代 {i+1}/{n_iter}")

placebo_coefs = np.array(placebo_coefs)
true_coef = 0.0062  # 基准回归(4)的真实 did 系数
p_placebo = np.mean(np.abs(placebo_coefs) >= np.abs(true_coef))
print(f"\n  安慰剂迭代成功次数: {len(placebo_coefs)}/{n_iter}")
print(f"  伪系数均值 = {placebo_coefs.mean():+.4f}，标准差 = {placebo_coefs.std():.4f}")
print(f"  真实系数 = {true_coef:+.4f}")
print(f"  经验 p 值 = |伪系数|>=|真实系数| 的比例 = {p_placebo:.4f}")

# 保存安慰剂结果供画图
np.save(os.path.join(BASE, "安慰剂系数.npy"), placebo_coefs)
with open(os.path.join(BASE, "安慰剂统计.json"), "w", encoding="utf-8") as f:
    json.dump({"true_coef": true_coef, "p_placebo": float(p_placebo),
               "n_success": int(len(placebo_coefs)), "mean": float(placebo_coefs.mean()),
               "std": float(placebo_coefs.std())}, f, ensure_ascii=False, indent=2)
print("\n安慰剂系数已保存。")
