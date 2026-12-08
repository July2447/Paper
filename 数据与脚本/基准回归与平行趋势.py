#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DID 基准回归 + 平行趋势（y 篇框架，双向固定效应 + 县域聚类）"""
import pandas as pd, numpy as np, os
from linearmodels.panel import PanelOLS

BASE = "/Users/qiyue/WorkBuddy/WWWWOK/output/县域DID数据"
df = pd.read_csv(os.path.join(BASE, "县域DID面板.csv"))
df = df[df["年份"] >= 2010].copy()
df = df.replace([np.inf, -np.inf], np.nan)

controls = ["ln_土地面积", "ln_人口", "经济发展水平", "ln_一产增加值", "人力资本水平", "ln_规模工业", "财政自给率"]
# 滞后一期
df = df.sort_values(["区县代码", "年份"])
for c in controls:
    df[f"{c}_lag"] = df.groupby("区县代码")[c].shift(1)

df = df.set_index(["区县代码", "年份"])

def report(res, label):
    p = res.params.get("did", np.nan)
    se = res.std_errors.get("did", np.nan)
    t = res.tstats.get("did", np.nan)
    pv = res.pvalues.get("did", np.nan)
    star = "***" if pv < 0.01 else ("**" if pv < 0.05 else ("*" if pv < 0.1 else ""))
    print(f"{label:28s} did = {p:+.4f}{star}  (se={se:.4f}, t={t:.2f}, p={pv:.4f})  N={int(res.nobs)}  R²w={res.rsquared:.4f}")

# 逐步加控制变量（对齐 y 篇表2 的4列）
lag = [f"{c}_lag" for c in controls]

def fit(ys, xs):
    sub = df[["Upgrade"] + [ys] + xs].dropna()
    X = sub[[ys] + xs].astype(float)
    y = sub["Upgrade"]
    return PanelOLS(y, X, entity_effects=True, time_effects=True, drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)

print("="*80)
print("基准回归（双向固定效应 + 县域聚类标准误）")
print("="*80)
report(fit("did", []), "(1) 仅 did")
report(fit("did", lag[:2]), "(2) +土地面积 +人口")
report(fit("did", lag[:4]), "(3) +经济发展 +一产增加值")
report(fit("did", lag), "(4) 全部控制变量")

# ============ 平行趋势检验（事件研究）============
print("\n" + "="*80)
print("平行趋势检验（事件研究，相对年份 -6 ~ +8，基期 -1）")
print("="*80)
d2 = df.reset_index().copy()
d2["rel"] = d2["年份"] - d2["入选年份"]
d2["rel"] = d2["rel"].where(d2["treat"] == 1, -999)  # 对照组单独标记

# 生成事件虚拟变量：处理组相对年份；对照组全 0
event_dummies = {}
for r in range(-6, 9):
    if r == -1:
        continue  # 基期
    col = f"ev_{r}"
    event_dummies[col] = ((d2["rel"] == r)).astype(float)

d2 = pd.concat([d2, pd.DataFrame(event_dummies, index=d2.index)], axis=1)
d2 = d2.set_index(["区县代码", "年份"])
ev_cols = [f"ev_{r}" for r in range(-6, 9) if r != -1]
sub = d2[["Upgrade"] + ev_cols + lag].dropna()
X = sub[ev_cols + lag].astype(float)
y = sub["Upgrade"]
mod = PanelOLS(y, X, entity_effects=True, time_effects=True, drop_absorbed=True)
res = mod.fit(cov_type="clustered", cluster_entity=True)

print("相对年份 | 系数 | 标准误 | p值")
for r in range(-6, 9):
    if r == -1:
        continue
    c = f"ev_{r}"
    print(f"  {r:+d}  |  {res.params[c]:+.4f}  |  {res.std_errors[c]:.4f}  |  {res.pvalues[c]:.4f}")

# 保存事件研究系数
import json
ev_out = []
for r in range(-6, 9):
    if r == -1:
        ev_out.append({"rel": -1, "coef": 0.0, "se": 0.0})
        continue
    c = f"ev_{r}"
    ev_out.append({"rel": r, "coef": float(res.params[c]), "se": float(res.std_errors[c])})
with open(os.path.join(BASE, "事件研究系数.json"), "w", encoding="utf-8") as f:
    json.dump(ev_out, f, ensure_ascii=False, indent=2)
print("\n事件研究系数已保存到 事件研究系数.json")
