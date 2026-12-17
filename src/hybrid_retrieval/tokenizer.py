"""确定性中英文分词：中文单字＋相邻二元词，英文数字保留完整 token。

v2 变化：含分隔符（`.`/`-`/`_`）且至少含一个字母的 token 额外产出子 token，
让 `w.wiki` 这类域名/缩写能与查询里的 `wiki` 命中；纯数字 token（如 `18.29`、
`2012-13`）不拆分，避免小数与年份区间被拆碎。
"""
from __future__ import annotations

import re


TOKENIZER_VERSION = "unicode-cjk-bigram-v2"
RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+|[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_SEPARATOR_RE = re.compile(r"[._-]")
_ALPHA_RE = re.compile(r"[a-z]")


def _sub_tokens(value: str) -> list[str]:
    """含字母的复合 token 额外产出长度≥2 的字母子 token。"""
    if not _SEPARATOR_RE.search(value) or not _ALPHA_RE.search(value):
        return []
    parts = [part for part in _SEPARATOR_RE.split(value) if len(part) >= 2]
    # 只保留含字母的子 token，避免把 `2012-13` 里的纯数字段重复计入。
    return [part for part in parts if _ALPHA_RE.search(part) and part != value]


def tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise ValueError("tokenizer_requires_string")
    tokens: list[str] = []
    for match in RUN_RE.finditer(text.casefold()):
        value = match.group(0)
        if _CJK_RE.fullmatch(value):
            # 单字保证长词仍可召回，二元词提高短语和术语的区分度。
            tokens.extend(value)
            tokens.extend(value[index:index + 2] for index in range(len(value) - 1))
        else:
            tokens.append(value)
            tokens.extend(_sub_tokens(value))
    return tokens
