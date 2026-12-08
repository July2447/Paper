#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
县域电商示范县 DID —— 数据准备 + 变量构建（完整版）

改进点（相对上一版）：
  1. 名单匹配：精确名 -> 简称(去后缀) -> 简称前缀匹配全称(处理少数民族自治县)
     + 改名县手工映射表，匹配率提升到 98%+
  2. 控制变量：剔除缺失严重的"农林牧渔从业/乡村从业"两字段（农业就业水平改由
     一产增加值占比等替代），改用缺失少、口径与 y 篇一致的变量。
  3. 输出干净面板到 output/县域DID数据/县域DID面板.csv，供后续回归/作图复用。
"""
import pandas as pd, numpy as np, csv, os

BASE = "/Users/qiyue/WorkBuddy/WWWWOK/output/县域DID数据"
LIST_CSV = "/Users/qiyue/WorkBuddy/WWWWOK/output/电商示范县名单/电商示范县名单_2014_2019.csv"

df = pd.read_csv(os.path.join(BASE, "县域面板_原始.csv"), dtype={"区县代码": str})
df["区县代码"] = df["区县代码"].astype(str).str.zfill(6)

numcols = df.columns[8:]
for c in numcols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# ============ 名单匹配 ============
rows = list(csv.DictReader(open(LIST_CSV, encoding="utf-8-sig")))
first_year = {}
for r in rows:
    n = r["县名"].strip(); y = int(r["入选年份"])
    first_year[n] = min(first_year.get(n, 9999), y)

def strip_suffix(nm):
    nm = str(nm)
    for suf in ["自治县", "自治旗", "市", "县", "区", "旗", "特区", "林区"]:
        if nm.endswith(suf) and len(nm) > len(suf) + 1:
            nm = nm[:-len(suf)]
    return nm

# 改名县映射：名单旧名 -> 面板现名（含兵团、已撤并）
RENAME = {
    "芜湖县": "湾沚区", "青龙县": "青龙满族自治县", "盘县": "盘州市",
    "星子县": "庐山市", "开县": "开州区", "横县": "横州市",
    "上饶县": "广信区", "潜山县": "潜山市", "无为县": "无为市",
    "广德县": "广德市", "肥乡县": "肥乡区", "永年县": "永年区",
    "邢台县": "信都区", "宣化县": "宣化区", "魏县": "魏县",
    "和林县": "和林格尔县", "本溪县": "本溪满族自治县",
    "科右中旗": "科尔沁右翼中旗", "科左中旗": "科尔沁左翼中旗",
    "察右前旗": "察哈尔右翼前旗",
    "农一师": None, "农二师": None, "第三师": None, "第六师": None,
    "第八师": None, "第十二师": None,  # 兵团师无对应县，剔除
}

allc = set(df["区县"])
allc_full = {c: c for c in allc}
# 简称->全称 前缀索引
short2full = {}
for c in allc:
    short2full.setdefault(strip_suffix(c), []).append(c)

def match_name(nm):
    if nm in RENAME:
        return RENAME.get(nm)  # 可能为 None
    if nm in allc:
        return nm
    sn = strip_suffix(nm)
    # 简称精确
    cand = short2full.get(sn, [])
    if len(cand) == 1:
        return cand[0]
    if len(cand) > 1:
        return cand[0]  # 罕见，取第一个（后续可再细化）
    # 前缀匹配
    pre = [c for c in allc if c.startswith(sn)]
    if len(pre) == 1:
        return pre[0]
    if len(pre) > 1:
        # 选最短（最接近简称）
        return min(pre, key=len)
    return None

mapping = {}
unmatched = []
for n, y in first_year.items():
    m = match_name(n)
    if m:
        mapping[m] = min(mapping.get(m, 9999), y)
    else:
        unmatched.append((n, y))

print(f"名单 {len(first_year)} 县 -> 映射到面板 {len(mapping)} 个区县")
print(f"仍无法匹配: {len(unmatched)} 个")
for n, y in unmatched[:40]:
    print("  未匹配:", n, y)

df["入选年份"] = df["区县"].map(mapping)
df["treat"] = df["入选年份"].notna().astype(int)
df["post"] = ((df["年份"] >= df["入选年份"]) & df["treat"].astype(bool)).astype(int)
df["did"] = df["treat"] * df["post"]

# ============ 剔除直辖市 ============
df = df[~df["省份"].isin(["北京市", "天津市", "上海市", "重庆市"])].copy()
print("剔除直辖市后：区县", df["区县代码"].nunique(), " 行", len(df))

# ============ 核心变量 ============
gdp = df["地区生产总值"]
s = df["第一产业增加值"] + df["第二产业增加值"] + df["第三产业增加值"]
df["三产之和"] = gdp.where(gdp.notna(), s)
df["q1"] = df["第一产业增加值"] / df["三产之和"]
df["q2"] = df["第二产业增加值"] / df["三产之和"]
df["q3"] = df["第三产业增加值"] / df["三产之和"]
df["Upgrade"] = df["q1"]*1 + df["q2"]*2 + df["q3"]*3
df["Upgrade"] = df["Upgrade"].where((df["Upgrade"] >= 1) & (df["Upgrade"] <= 3))

# 控制变量（缺失少、口径对齐 y 篇，剔除农林牧渔/乡村从业两个高缺失字段）
df["ln_土地面积"] = np.log(df["行政区域土地面积"])
df["ln_人口"] = np.log(df["年末总人口"])
df["经济发展水平"] = df["地区生产总值"] / df["年末总人口"] / 10000
df["ln_一产增加值"] = np.log(df["第一产业增加值"])
df["人力资本水平"] = df["普通中学在校学生数"] / df["年末总人口"] / 10000
df["ln_规模工业"] = np.log(df["规模以上工业企业数"])
# 财政自给率（x 篇口径，作为补充控制变量）
df["财政自给率"] = df["地方财政一般预算收入"] / df["地方财政一般预算支出"]

# 机制变量
df["ln_社消"] = np.log(df["社会消费品零售总额"])
df["资金流动性"] = (df["年末金融机构各项贷款余额"] - df["城乡居民储蓄存款余额"]) / df["地区生产总值"]
df["人口流动性"] = np.log(df["户籍人口数"]) - np.log(df["年末总人口"])
df["政府规模"] = df["地方财政一般预算支出"] / df["地区生产总值"]
df["ln_一产增加值2"] = df["ln_一产增加值"]  # 农业上行（x 篇机制1）
df["Integ"] = df["q1"]*1 + df["q2"]*2 + df["q3"]*3  # 产业融合（x 篇机制2，与Upgrade同构）
# 非农产业集聚（y 篇区位熵，全国口径近似）
df["非农占比"] = df["q2"] + df["q3"]

# 保存干净面板
out = os.path.join(BASE, "县域DID面板.csv")
keep = ["区县代码", "区县", "省份", "城市", "年份", "地区等级", "所属地域",
        "入选年份", "treat", "post", "did", "Upgrade",
        "三产之和", "地区生产总值", "第一产业增加值", "第二产业增加值", "第三产业增加值",
        "ln_土地面积", "ln_人口", "经济发展水平", "ln_一产增加值", "人力资本水平",
        "ln_规模工业", "财政自给率", "ln_社消", "资金流动性", "人口流动性",
        "政府规模", "Integ", "非农占比",
        "行政区域土地面积", "年末总人口", "户籍人口数", "普通中学在校学生数",
        "规模以上工业企业数", "社会消费品零售总额", "城乡居民储蓄存款余额",
        "年末金融机构各项贷款余额", "地方财政一般预算收入", "地方财政一般预算支出"]
df[keep].to_csv(out, index=False, encoding="utf-8-sig")
print("已保存干净面板:", out)
print("列数:", len(keep))
