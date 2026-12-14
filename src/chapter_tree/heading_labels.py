"""标题判定共用的上游标签集合（OCR raw_label 口径）。

标注工具、对比脚本、训练脚本与章节树必须用同一份集合，改一处即全链路生效。
"""
from __future__ import annotations

TITLE_RAW_LABELS = frozenset({
    "title", "doc_title", "document_title", "paragraph_title", "section_heading",
})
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
FURNITURE_LABELS = frozenset({
    "header", "page_header", "header_image",
    "footer", "page_footer", "footer_image",
    "page_number", "number", "watermark",
})
