"""标题判定、模型标签别名与 DocumentIR 块 kind 共用的标签口径。

放在 src 顶层，是因为它同时被 ``doc_chunking``（DocumentIR→块 kind）、
``chapter_tree``（建树、推理）和脚本（标注、对比、训练）消费；放进包内会形成
``chapter_tree`` 与 ``doc_chunking.model`` 的循环导入。
改这里一处，训练、标注、对比、建树与归一化全链路生效。
"""
from __future__ import annotations

BODY_LABEL = "body"
HEADING_LABEL = "heading"
LABELS = (BODY_LABEL, HEADING_LABEL)

TITLE_RAW_LABELS = frozenset({
    "title", "doc_title", "document_title", "paragraph_title", "section_heading",
})
# 其中这几类在章节树里记为 document_title 而不是普通 section 标题。
DOC_TITLE_RAW_LABELS = frozenset({"title", "doc_title", "document_title"})
HEADING_KINDS = frozenset({"heading", "title", "doc_title", "document_title"})

# 图题／表题、视觉脚注不是章节标题。OCR 对图题给 figure_title、对视觉脚注给
# vision_footnote，通用模型（如 DeepSeek）常把"图5 组网拓扑"、页脚公司名判成标题；
# 这类块即使上游给 heading，训练侧整块排除、建树侧拒绝提升。
CAPTION_RAW_LABELS = frozenset({
    "caption",
    "figure_title", "figure_caption", "image_title", "image_caption",
    "table_title", "table_caption",
    "vision_footnote",
})

HEADER_RAW_LABELS = frozenset({"header", "page_header", "header_image"})
FOOTER_RAW_LABELS = frozenset({"footer", "page_footer", "footer_image"})
PAGE_NUMBER_RAW_LABELS = frozenset({"page_number", "number"})
FURNITURE_LABELS = frozenset(
    HEADER_RAW_LABELS | FOOTER_RAW_LABELS | PAGE_NUMBER_RAW_LABELS | {"watermark"}
)

# 标签文件与模型输出共用的 heading/body 别名（全部小写；比较前先 strip + casefold）。
LABEL_ALIASES = {
    "body": BODY_LABEL, "paragraph": BODY_LABEL, "text": BODY_LABEL,
    "body_text": BODY_LABEL, "正文": BODY_LABEL,
    "heading": HEADING_LABEL, "title": HEADING_LABEL,
    "section_heading": HEADING_LABEL, "document_title": HEADING_LABEL,
    "doc_title": HEADING_LABEL, "paragraph_title": HEADING_LABEL,
    "标题": HEADING_LABEL,
}

# raw_label → normalize_document 后的块 kind。标题项直接由 TITLE_RAW_LABELS 派生；
# 页眉／页脚／页码由各自集合派生，避免和标题判定的标签集合漂移。
# 注意 caption 家族中未列出的标签（caption、table_caption、vision_footnote）在归一化时
# 保留原 kind；它们只在标题判定里按 CAPTION_RAW_LABELS 排除，不改变既有切块行为。
RAW_LABEL_KINDS = {
    "text": "paragraph",
    "body": "paragraph",
    "paragraph": "paragraph",
    **{label: "heading" for label in TITLE_RAW_LABELS},
    "figure": "image",
    "image": "image",
    "figure_caption": "caption",
    "image_caption": "caption",
    "figure_title": "caption",
    "table_title": "caption",
    "display_formula": "formula",
    "equation": "formula",
    "interline_equation": "formula",
    "inline_formula": "formula",
    "inline_equation": "formula",
    "list": "list_item",
    "list_item": "list_item",
    "reference": "paragraph",
    **{label: "header" for label in HEADER_RAW_LABELS},
    **{label: "footer" for label in FOOTER_RAW_LABELS},
    **{label: "page_number" for label in PAGE_NUMBER_RAW_LABELS},
}
