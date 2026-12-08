#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合并合作社数据 + 中介链三段式检验（电商示范县 -> 合作社 -> 产业结构升级）"""
import pandas as pd, numpy as np, os
from linearmodels.panel import PanelOLS

BASE = "/Users/qiyue/WorkBuddy/WWWWOK/output/县域DID数据"
MG34 = "/Users/qiyue/Desktop/MG34"

# ============ 1. 读数据 ============
df = pd.read_csv(os.path.join(BASE, "县域DID面板.csv"))
df = df[df["年份"] >= 2010].copy()
df = df.replace([np.inf, -np.inf], np.nan)

coop = pd.read_stata(os.path.join(MG34, "工商企业注册数据_区县.dta"))
coop = coop[["countycode", "year", "ncooperatives", "nregistration"]].copy()
coop["countycode"] = coop["countycode"].astype("Int64")  # 转成可空 int
coop["ncooperatives"] = pd.to_numeric(coop["ncooperatives"], errors="coerce").fillna(0)

# 面板区县代码是 int64，合作社是 Int64（可空），统一成 int64 后做 key
df["区县代码"] = df["区县代码"].astype("int64")
coop["countycode"] = coop["countycode"].astype("int64")

# ============ 2. 用 countycode 精确合并 ============
panel_codes = set(df["区县代码"].unique())
coop_codes = set(coop["countycode"].dropna().unique())
inter = panel_codes & coop_codes
print(f"面板区县数(2010后): {len(panel_codes)}")
print(f"合作社区县数(2010后): {len(coop_codes)}")
print(f"区县代码交集(匹配率): {len(inter)} ({len(inter)/len(panel_codes)*100:.1f}%)")
print(f"面板有但合作社无: {len(panel_codes - coop_codes)} 个（多为兵团/特区特殊单元）")

merged = df.merge(coop, how="left", left_on=["区县代码", "年份"], right_on=["countycode", "year"])
matched = merged["ncooperatives"].notna().sum()
print(f"合并后 ncooperatives 非空行: {matched} / {len(merged)} ({matched/len(merged)*100:.1f}%)")

# ============ 3. 构造合作社变量 ============
# 存量：当年及之前累计注册数（近似存量，x篇用注册流量或存量均可）
merged = merged.sort_values(["区县代码", "年份"])
merged["累计合作社"] = merged.groupby("区县代码")["ncooperatives"].cumsum()
merged["lnCoopers"] = np.log1p(merged["ncooperatives"])        # 新增（流量）
merged["lnCoopers_stock"] = np.log1p(merged["累计合作社"])      # 存量
merged["lnRegistration"] = np.log1p(merged["nregistration"].fillna(0))

# 保存合并后的面板（含合作社变量）
merged.to_csv(os.path.join(BASE, "县域DID面板_含合作社.csv"), index=False)
print("\n已保存 县域DID面板_含合作社.csv，列数:", merged.shape[1])

# ============ 4. 中介链三段式回归 ============
controls = ["ln_土地面积", "ln_人口", "经济发展水平", "ln_一产增加值", "人力资本水平", "ln_规模工业", "财政自给率"]
merged = merged.sort_values(["区县代码", "年份"])
for c in controls:
    merged[f"{c}_lag"] = merged.groupby("区县代码")[c].shift(1)
lag = [f"{c}_lag" for c in controls]

d = merged.set_index(["区县代码", "年份"])

def fit(yvar, xs, sub=None):
    dd = d if sub is None else sub
    dd2 = dd[[yvar] + xs].dropna()
    X = dd2[xs].astype(float); y = dd2[yvar].astype(float)
    m = PanelOLS(y, X, entity_effects=True, time_effects=True, drop_absorbed=True)
    return m.fit(cov_type="clustered", cluster_entity=True)

def rep(res, label, key="did"):
    p = res.params.get(key, np.nan); se = res.std_errors.get(key, np.nan)
    pv = res.pvalues.get(key, np.nan); t = res.tstats.get(key, np.nan)
    star = "***" if pv<0.01 else ("**" if pv<0.05 else ("*" if pv<0.1 else ""))
    print(f"{label:40s} {key}={p:+.4f}{star} (se={se:.4f}, t={t:.2f}, p={pv:.4f}) N={int(res.nobs)}")

print("\n" + "="*88)
print("中介链检验（双向固定效应 + 县域聚类）")
print("="*88)

print("\n【第一步 总效应】did -> 产业结构升级 Upgrade")
rep(fit("Upgrade", ["did"] + lag), "  电商政策 -> 产业升级")

print("\n【第二步 政策 -> 中介变量】did -> 合作社")
rep(fit("lnCoopers", ["did"] + lag), "  did -> ln新增合作社(流量)")
rep(fit("lnCoopers_stock", ["did"] + lag), "  did -> ln合作社存量")

print("\n【第三步 中介 -> 结果】合作社 -> 产业升级")
rep(fit("Upgrade", ["lnCoopers"] + lag), "  ln新增合作社 -> 产业升级", key="lnCoopers")
rep(fit("Upgrade", ["lnCoopers_stock"] + lag), "  ln合作社存量 -> 产业升级", key="lnCoopers_stock")

print("\n【第三步 同框】did + 合作社 -> 产业升级（中介效应核心检验）")
rep(fit("Upgrade", ["did", "lnCoopers"] + lag), "  did+ln新增合作社 -> 产业升级")
rep(fit("Upgrade", ["did", "lnCoopers_stock"] + lag), "  did+ln存量 -> 产业升级")
