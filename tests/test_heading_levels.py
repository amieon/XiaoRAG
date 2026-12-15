from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chapter_tree.heading_levels import (
    body_like_heading_reason,
    detect_numbering_style,
    heading_family_key,
    resolve_heading_levels,
)
from chapter_tree.tree import ChapterTreeConfig, build_chapter_tree


def item(block_id: str, text: str, *, kind: str = "section", explicit: int | None = None):
    return {"block_id": block_id, "text": text, "kind": kind, "explicit_level": explicit}


def test_detect_numbering_style_covers_document_conventions():
    assert detect_numbering_style("第二章 组织体系") == ("chapter", 1)
    assert detect_numbering_style("第一节 开具发票管理") == ("section", 1)
    assert detect_numbering_style("一、项目概况") == ("cn_dunhao", 1)
    assert detect_numbering_style("（一）文档知识构建") == ("cn_paren", 1)
    assert detect_numbering_style("I. INTRODUCTION") == ("roman", 1)
    assert detect_numbering_style("A. Our Results") == ("letter", 1)
    assert detect_numbering_style("2.1 单页解析") == ("arabic", 2)
    assert detect_numbering_style("1.4.1指令名缩写规则") == ("arabic", 3)
    assert detect_numbering_style("1 引言") == ("arabic", 1)
    assert detect_numbering_style("2019 IEEE Symposium on Security and Privacy") is None
    assert detect_numbering_style("线路一：青春“剧”献") is None


def test_detect_numbering_style_handles_unusual_but_structured_writing():
    # 用 / 代替 . 的多级编号、尾随句点、全角／圈号／大小写混合。
    assert detect_numbering_style("1/1/2 分布式事务") == ("arabic", 3)
    assert detect_numbering_style("1.4.1. 标题") == ("arabic", 3)
    assert detect_numbering_style("（１）背景") == ("arabic_paren", 1)
    assert detect_numbering_style("1）背景") == ("arabic_paren", 1)
    assert detect_numbering_style("一）概述") == ("cn_paren", 1)
    assert detect_numbering_style("a) 子项") == ("letter_paren", 1)
    assert detect_numbering_style("(a) 子项") == ("letter_paren", 1)
    assert detect_numbering_style("(i) 第一点") == ("roman", 1)
    assert detect_numbering_style("Ⅳ. RESULTS") == ("roman", 1)
    assert detect_numbering_style("iii. 第三点") == ("roman", 1)
    assert detect_numbering_style("① 要点") == ("circled", 1)
    assert detect_numbering_style("# 一级") == ("hash", 1)
    assert detect_numbering_style("### 三级") == ("hash", 3)
    assert detect_numbering_style("i.e. something") is None


def test_slash_multilevel_numbering_resolves_to_continuous_levels():
    rows = resolve_heading_levels([
        item("a", "1/1 概述"),
        item("b", "1/2 背景"),
        item("c", "2/1 设计"),
        item("d", "2/1/1 细节"),
    ])
    assert [row["level"] for row in rows] == [2, 2, 2, 3]
    assert all(row["basis"] == "numbering" for row in rows)


def test_explicit_levels_override_default_style_order():
    # 默认先验认为“一、”在“1.”之上；这里显式层级反过来，应听显式的。
    rows = resolve_heading_levels([
        item("a", "1. 概述", explicit=1),
        item("b", "一、背景", explicit=2),
        item("c", "（一）细节", explicit=3),
    ])
    assert [row["level"] for row in rows] == [1, 2, 3]


def test_family_key_without_colon_requires_numbered_prefix():
    assert heading_family_key("Exercise 4 Reading Comprehension") == "exercise#"
    assert heading_family_key("Exercise 5 Vocabulary study") == "exercise#"
    assert heading_family_key("Chapter 1 Introduction") == heading_family_key("Chapter 2 Methods")
    assert heading_family_key("线路一 青春剧献") == heading_family_key("线路二 罗城茶香")
    assert heading_family_key("Design of Systems") is None
    assert heading_family_key("3 Reasons to Go") is None
    rows = resolve_heading_levels([
        item("a", "Exercise 4 Reading Comprehension"),
        item("b", "Exercise 5 Vocabulary study"),
        item("c", "Design of Systems"),
    ])
    assert [row["level"] for row in rows] == [1, 1, 1]
    assert [row["basis"] for row in rows] == ["sibling_family", "sibling_family", "default"]


def test_resolve_levels_for_mixed_chinese_numbering():
    items = [
        item("t", "文档标题", kind="document_title"),
        item("a", "一、项目概况"),
        item("b", "（一）复杂多模态文档解析"),
        item("c", "1. 目标、问题与技术机制"),
        item("d", "2. 多模态解析"),
        item("e", "2.1 单页解析"),
        item("f", "2.2 模型适配"),
    ]
    rows = resolve_heading_levels(items)
    assert [row["level"] for row in rows] == [1, 1, 2, 3, 3, 4, 4]
    assert rows[2]["basis"] == "numbering"


def test_resolve_levels_for_chapter_section_and_english_styles():
    rows = resolve_heading_levels([
        item("a", "第二章 组织体系"),
        item("b", "第一节 开具发票管理"),
    ])
    assert [row["level"] for row in rows] == [1, 2]
    rows = resolve_heading_levels([
        item("a", "I. INTRODUCTION"),
        item("b", "A. Our Results"),
        item("c", "II. BACKGROUND"),
        item("d", "A. Out-of-order Execution"),
    ])
    assert [row["level"] for row in rows] == [1, 2, 1, 2]


def test_sibling_family_is_parallel_even_with_increasing_model_levels():
    lines = [
        "线路一：青春“剧”献·YOUNG探入局（剧本杀桌游局）",
        "线路二：罗城茶香·青年YOUNG茶会（五因子茶叶品鉴）",
        "线路三：咖啡拉花·星巴克YOUNG学院（1.5小时、30人）",
        "线路五：城市猎手·青年夜校（射箭体验）",
        "线路六：“拳”力以赴·青年夜校（活力拳击）",
        "线路七：“鼓”聚你我·青年夜校（非洲鼓派对）",
        "线路八：甬城文脉·“曙”色青年行（博物馆奇妙夜）",
        "线路九：市井烟火·“曙”色青年行（罗小巴环线游）",
        "线路十：三江光影·“曙”色青年行（夜游三江游轮）",
    ]
    items = [item("title", "第二届中国计算机学会（CCF）算法能力大赛", kind="document_title")]
    items += [item(f"l{index}", text) for index, text in enumerate(lines)]
    rows = resolve_heading_levels(items)
    assert [row["level"] for row in rows] == [1] * 10
    assert all(row["basis"] == "sibling_family" for row in rows[1:])
    assert heading_family_key("线路七：“鼓”聚你我") == heading_family_key("线路十：三江光影")


def test_predictions_cannot_nest_parallel_lines_in_built_tree():
    blocks = [{
        "block_id": "b0", "kind": "heading", "native_kind": "doc_title", "text": "第二届中国计算机学会（CCF）算法能力大赛",
        "metadata": {"raw_label": "doc_title"},
    }]
    predictions = []
    raw_levels = [1, 1, 2, 1, 2, 3, 4, 4, 4]
    for index, level in enumerate(raw_levels, 1):
        block_id = f"b{index}"
        blocks.append({
            "block_id": block_id, "kind": "heading", "native_kind": "paragraph_title",
            "text": f"线路{'一二三四五六七八九十'[index - 1]}：活动{index}",
            "metadata": {"raw_label": "paragraph_title"},
        })
        predictions.append({
            "block_id": block_id, "label": "heading", "heading_level": level,
            "mode": "zero_shot_llm",
        })
    tree = build_chapter_tree(
        blocks, document_id="lines",
        config=ChapterTreeConfig(heading_mode="hybrid"), predictions=predictions,
    )
    nodes = [node for node in tree["nodes"] if node["level"] > 0]
    assert len(nodes) == 10
    assert [node["level"] for node in nodes] == [1] * 10
    assert all(node["parent_section_id"] == nodes[0]["section_id"] for node in nodes[1:])
    assert all(node["depth"] == 2 for node in nodes[1:])


def test_explicit_native_levels_calibrate_mixed_numbering_styles():
    rows = resolve_heading_levels([
        item("t", "文档标题", kind="document_title"),
        item("a", "一、项目概况", explicit=1),
        item("b", "（一）复杂多模态文档解析", explicit=2),
        item("c", "1. 目标、问题与技术机制"),  # 原生大纲漏标
        item("d", "2. 多模态解析", explicit=3),
        item("e", "2.1 单页解析", explicit=4),
    ])
    assert [row["level"] for row in rows] == [1, 1, 2, 3, 3, 4]
    assert rows[3]["basis"] == "numbering"


def test_unnumbered_headings_fall_back_to_level_one_not_guessed_nesting():
    rows = resolve_heading_levels([
        item("title", "Unit 2 Motivation"),
        item("a", "2.1 Motivation-Hygiene Factor Theory"),
        item("b", "Pre-text Exercise"),
        item("c", "Exercise 4: Reading Comprehension"),
        item("d", "Exercise 5: Vocabulary study"),
    ])
    assert [row["level"] for row in rows] == [1, 2, 1, 1, 1]
    assert rows[2]["basis"] == "default"
    assert rows[3]["basis"] == "sibling_family"


def test_numbered_ocr_doc_title_is_downgraded_to_section():
    rows = resolve_heading_levels([
        item("t", "Unit 2 Motivation", kind="document_title"),
        item("a", "2.1 Motivation-Hygiene Factor Theory"),
        item("b", "2.2 Maslow's Hierarchy of Needs", kind="document_title"),
    ])
    assert rows[2]["kind"] == "section"
    assert rows[2]["level"] == 2


def test_body_like_heading_reasons():
    assert body_like_heading_reason("第三十六条存货是指在日常活动中持有以备出售的产成品") == "article"
    assert body_like_heading_reason("1.2 这句话是正文。") == "sentence_end"
    assert body_like_heading_reason("B. A small number of traitors cannot cause the loyal generals to adopt a bad plan.") == "sentence_end"
    assert body_like_heading_reason("图1") == "caption_prefix"
    assert body_like_heading_reason("Listing 1: Conditional Branch Example") == "caption_prefix"
    assert body_like_heading_reason("   ") == "empty"
    assert body_like_heading_reason("APPENDIX A REVERSE-ENGINEERED INTEL HASWELL BRANCH PREDICTION INTERNALS") is None
    assert body_like_heading_reason("Exercise 6: Critical Thinking — Career Stages and Employee Needs") is None


def test_tree_drops_body_like_upstream_headings_and_blocks_punctuated_promotion():
    blocks = [
        {"block_id": "t", "kind": "heading", "native_kind": "doc_title", "text": "管理办法",
         "metadata": {"raw_label": "doc_title"}},
        {"block_id": "a", "kind": "heading", "native_kind": "paragraph_title",
         "text": "第二章 组织体系", "metadata": {"raw_label": "paragraph_title"}},
        {"block_id": "b", "kind": "heading", "native_kind": "paragraph_title",
         "text": "第三十六条存货是指在日常活动中持有以备出售的产成品",
         "metadata": {"raw_label": "paragraph_title"}},
        {"block_id": "c", "kind": "paragraph", "native_kind": "text",
         "text": "2. 合同管理部门审核合同款式，登记合同台账；月底将合",
         "metadata": {"raw_label": "text"}},
        {"block_id": "d", "kind": "paragraph", "native_kind": "text",
         "text": "1.1 范围", "metadata": {"raw_label": "text"}},
    ]
    tree = build_chapter_tree(blocks, document_id="filter", config=ChapterTreeConfig(heading_mode="hybrid"))
    decisions = {row["block_id"]: row for row in tree["block_decisions"]}
    assert decisions["a"]["is_heading"] is True
    assert decisions["b"]["is_heading"] is False
    assert decisions["c"]["is_heading"] is False
    assert decisions["d"]["is_heading"] is True
    rejected = [w for w in tree["warnings"] if w["type"] == "body_like_heading_rejected"]
    assert [(w["block_id"], w["reason"]) for w in rejected] == [("b", "article")]
