# -*- coding: utf-8 -*-
"""把已生成的图表插入论文 docx 的对应章节，居中 + 图题。
支持同一标题下插入多张图（顺序按 PLAN 排列，逐张追加到前一张图题之后）。"""
from docx import Document
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

DOCX = "/Users/qiyue/WorkBuddy/WWWWOK/output/c3b31939-9178-47f0-92cc-4ce028c14e72/stage3/电商示范县政策与县域产业结构升级.docx"
IMG = "/Users/qiyue/WorkBuddy/WWWWOK/output/县域DID数据/"

doc = Document(DOCX)

# (定位标题文本, 图片文件名, 图题, 宽度cm)
PLAN = [
    ("（二）平行趋势检验", "平行趋势检验图.png", "图 1　平行趋势检验", 15.0),
    ("（三）安慰剂检验",   "安慰剂检验图.png",   "图 2　安慰剂检验",   14.5),
    ("（一）机制检验",     "机制检验图.png",     "图 3　机制检验",     14.5),
    ("（二）中介效应：合作社发展的作用", "中介链机制图.png", "图 4　中介效应传导路径", 15.5),
    ("（二）中介效应：合作社发展的作用", "中介链三段式结果图.png", "图 5　中介效应三段式检验结果", 14.5),
    ("（一）区域异质性",   "异质性分析图.png",   "图 6　分地区异质性", 13.5),
]


def set_run_font(run, size=9, name="宋体"):
    run.font.size = Pt(size)
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def make_picture_block(img_path, caption, width_cm):
    """生成图片段落 + 图题段落（两个元素）。"""
    pic_p = doc.add_paragraph()
    pic_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = pic_p.add_run()
    run.add_picture(img_path, width=Cm(width_cm))

    cap_p = doc.add_paragraph()
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.paragraph_format.space_before = Pt(3)
    cap_p.paragraph_format.space_after = Pt(12)
    r = cap_p.add_run(caption)
    set_run_font(r, size=10.5, name="宋体")
    return pic_p, cap_p


def move_after(anchor_el, new_els):
    """把 new_els 逐个插到 anchor_el 之后，保持顺序。"""
    for el in new_els:
        anchor_el.addnext(el)
        anchor_el = el


def find_para(text):
    for p in doc.paragraphs:
        if p.text.strip() == text:
            return p
    return None


# 记录每个标题下最后插入的锚点段落（用于同标题多图顺序追加）
last_anchor_by_heading = {}

for heading_text, fname, caption, w in PLAN:
    heading = find_para(heading_text)
    if heading is None:
        print(f"[跳过] 未找到标题: {heading_text}")
        continue
    pic_p, cap_p = make_picture_block(IMG + fname, caption, w)
    # 若该标题下已有图，则追加到上一张图题之后；否则插到标题之后
    anchor = last_anchor_by_heading.get(heading_text, heading)
    move_after(anchor._p, [pic_p._p, cap_p._p])
    last_anchor_by_heading[heading_text] = cap_p
    print(f"[OK] {heading_text} -> {caption}")

out = DOCX.replace(".docx", "_含图.docx")
doc.save(out)
print("\n已保存:", out)
