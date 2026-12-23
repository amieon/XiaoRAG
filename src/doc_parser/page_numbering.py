"""印刷页码与 PDF 物理页的偏移推导（纯函数，不加载模型）。

题面里的 "page 9"、"第 9 页" 指的是文档印刷页码，索引的 page_numbers 是物理页号，
两者之间可能差一个常量（前置封面/目录页）。版面检测把页脚页码识别成 raw_label=
`number` 的块，据此用「印刷页码 - 物理页」的众数求偏移；OCR 噪声（如 `t`、`口`）
与 `1/2` 这类非纯整数都不参与投票。
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping

# 至少要有这么多页给出同一个偏移才采信，避免单页 OCR 噪声带偏。
MIN_OFFSET_VOTES = 2


def _block_label_number(block: Mapping[str, Any]) -> int | None:
    metadata = block.get("metadata") or {}
    if metadata.get("raw_label") != "number":
        return None
    text = str(block.get("text") or "").strip()
    if not text or not text.isdigit():
        return None
    value = int(text)
    return value if value >= 1 else None


def derive_page_number_offset(pages: Iterable[Mapping[str, Any]]) -> int | None:
    """返回「印刷页码 - 物理页」的偏移；证据不足或不确定时返回 None。

    输入是 DocumentIR 形状的页列表：每页有 page_no 与 blocks，块有 text 与
    metadata.raw_label。只有每页判定一致且众数至少 MIN_OFFSET_VOTES 票才返回；
    票数打平（两个偏移一样多）时返回 None，不猜。
    """
    votes: Counter[int] = Counter()
    for page in pages:
        if not isinstance(page, Mapping):
            continue
        page_no = page.get("page_no")
        if type(page_no) is not int or page_no < 1:
            continue
        labels = {number for block in (page.get("blocks") or [])
                  if isinstance(block, Mapping)
                  for number in (_block_label_number(block),) if number is not None}
        if len(labels) != 1:
            continue
        votes[next(iter(labels)) - page_no] += 1
    if not votes:
        return None
    ranked = votes.most_common()
    offset, count = ranked[0]
    if count < MIN_OFFSET_VOTES:
        return None
    if len(ranked) > 1 and ranked[1][1] == count:
        return None
    return offset


def physical_pages_for_printed_hints(
    hints: Iterable[int], offset: int | None,
) -> set[int]:
    """把题面印刷页码 hints 换算成物理页；偏移未知时原样返回 hints。"""
    values = {value for value in hints if type(value) is int and value >= 1}
    if type(offset) is not int:
        return values
    # 印刷页码 = 物理页 + offset  =>  物理页 = 印刷页码 - offset
    return {value for hint in values if (value := hint - offset) >= 1}