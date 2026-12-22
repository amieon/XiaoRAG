"""识别后校验：整页轻量 OCR 补未覆盖文字 + VLM 数值接地校验。

本模块只有纯函数，不加载任何模型；模型调用在 scripts/offline/patch_visual_text.py。
覆盖率与坐标容差沿用 doc_parser.routing 的原生文字兜底口径，避免两套语义。
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Sequence

NUMBER_PATTERN = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
# 至少两个字母数字或两个汉字；图标被误识别成的单字符（"$"、"ă"、"華"）据此丢弃。
MEANINGFUL_PATTERN = re.compile(r"[0-9A-Za-z]{2,}|[\u4e00-\u9fff]{2,}")
# 折叠用：数字串整体保留并用哨兵包住，其余只留字母与汉字。
DIGIT_RUN_PATTERN = re.compile(r"\d+")
NON_WORD_PATTERN = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff]+")
DIGIT_SENTINEL = "\x00"
DEFAULT_MIN_COVERAGE = 0.9
DEFAULT_BBOX_TOLERANCE = 4.0
DEFAULT_CLUSTER_PAD_X = 24.0
DEFAULT_CLUSTER_PAD_Y = 12.0
# OCR 一个数值都没读到时，无法区分「VLM 编造」与「OCR 漏读」；
# 只有 VLM 自己的数值也很少时才判 inconclusive，数值很多按编造处理。
INCONCLUSIVE_MAX_VLM_NUMBERS = 3
# 数值洪泛：轻 OCR 几乎没读到文字（说明这不是文字/图表而是照片），VLM 却吐出成串数字。
# 实测（Qwen3-VL-4B，246 个位图块）：命中 1 块，OCR 紧凑字符 4、未接地数字 100；
# 阈值在 20/40/80 与 5/10 之间结果相同，是判断而非实测边界。
PHOTO_MAX_OCR_CHARS = 20
PHOTO_MIN_UNGROUNDED_NUMBERS = 10
# 欠读：轻 OCR 读到了成段文字，VLM 只吐了个标题。实测同样只命中 1 块
# （膨胀比 0.066）；0.9B 第一遍在 0.27/0.29 处还有两块真欠读，所以该阈值偏保守。
UNDERREAD_MIN_OCR_CHARS = 100
UNDERREAD_MAX_RATIO = 0.2


def normalize_numbers(text: Any) -> set[str]:
    """抽取文本里的数值并归一化。

    归一化口径：去千分位、去前导正负号、去前导零、去小数点后尾随零。

    - 前导符号必须去掉：`18-29` 里的 `-29` 不是负数，OCR 写 `+/-2.9` 与 VLM 写
      `+/- 2.9` 是同一个值；否则同一数值会因排版差异被判成编造。
    - 前导零必须去掉：OCR 把 `3.1K` 读成 `O03.1K` 时，`03.1` 与 `3.1` 是同一个值。
    - 整数部分至少保留一位，`0` 不会被清空；`0.5` 保持 `0.5`。
    """
    if not isinstance(text, str):
        return set()
    result: set[str] = set()
    for match in NUMBER_PATTERN.finditer(text):
        token = match.group(0).replace(",", "").lstrip("+-")
        if not token:
            continue
        integer, dot, fraction = token.partition(".")
        integer = integer.lstrip("0") or "0"
        fraction = fraction.rstrip("0")
        result.add(f"{integer}.{fraction}" if dot and fraction else integer)
    return result


def fold_text(text: Any) -> str:
    """折叠文本：去掉全部空白与标点、忽略大小写，数字串整体保留并用哨兵包住。

    折叠是为了容忍 OCR 与 VLM 的排版差异：千分位分隔符常不一致
    （`9.339.686.244` 与 `9,339,686.244`），OCR 也常吞空格（`BUSINESSMETRICS`）。

    数字串必须先切出来再折叠：先删空白会把逐行输出的数字粘成
    `2015330126`（`2015\\n330\\n126`），`330` 就再也找不到了。哨兵保证
    数字只能整段匹配，`16` 不会命中 `2016`，`60` 不会命中 `160`。

    已知代价：千分位写法不同的同一个值（`9,339,686,244` 与 `9,339,686.244`）
    折叠后相同。数值是否一致由 normalize_numbers 负责，这里只判断「这行内容在不在」。
    """
    if not isinstance(text, str):
        return ""
    parts: list[str] = []
    cursor = 0
    for match in DIGIT_RUN_PATTERN.finditer(text):
        parts.append(NON_WORD_PATTERN.sub("", text[cursor:match.start()]).casefold())
        parts.append(f"{DIGIT_SENTINEL}{match.group(0)}{DIGIT_SENTINEL}")
        cursor = match.end()
    parts.append(NON_WORD_PATTERN.sub("", text[cursor:]).casefold())
    return "".join(parts)


def line_absent_from(line: Any, reference: Any) -> bool:
    """一行文本是否真的不在参考文本里。

    裸子串匹配有两个方向的错：跨数字边界偶然命中（OCR 行 `16%` 会因为 VLM
    写了 `2016` 而被判成「已读」，`60%` 会被 `160%` 命中），以及标点差异误报
    （`9.339.686.244` 与 `9,339,686.244` 是同一个值）。

    口径是哨兵折叠（见 fold_text）：字母与汉字彻底折叠以容忍空格差异，
    数字串整段匹配以保住边界。

    折叠后为空的行（纯标点）一律算缺席，由 is_noise_line 负责丢弃。
    """
    needle = fold_text(line)
    if not needle:
        return True
    haystack = fold_text(reference)
    if not haystack:
        return True
    return needle not in haystack


def unverified_numbers(vlm_text: Any, ocr_text: Any) -> list[str]:
    """VLM 文本里出现、但同一裁图 OCR 文本里找不到的数值。

    只能发现「凭空出现的数值」，发现不了「数值存在但配错标签」；
    后者需要行数一致性与标签-数值对齐检查配合。
    """
    missing = normalize_numbers(vlm_text) - normalize_numbers(ocr_text)
    return sorted(missing, key=lambda value: (len(value), value))


def compact_characters(text: Any) -> int:
    """去掉全部空白后的字符数；与 patch 脚本的 _compact 长度口径一致。"""
    if not isinstance(text, str):
        return 0
    return len("".join(text.split()))


def is_number_flood(
    vlm_text: Any,
    ocr_text: Any,
    *,
    max_ocr_chars: int = PHOTO_MAX_OCR_CHARS,
    min_numbers: int = PHOTO_MIN_UNGROUNDED_NUMBERS,
) -> bool:
    """轻 OCR 几乎没读到文字，但 VLM 吐出成串数字：判编造。

    两个条件必须同时成立，只看其一都会误伤：
    - 只看「未接地数字多」会把图表数据标签判成编造（e07 p23 的 UCF-101 折线图，
      OCR 只读到标题，VLM 读全了 64.60/85.43/91.04/93.44/94.90，全是真的）；
    - 只看「OCR 字少」会把照片上的水印、门牌号之类判成编造。

    轻 OCR 不会无中生有：照片上没有文字就是几乎没有字符，此时成串数字只能是编的。
    """
    if compact_characters(ocr_text) > max_ocr_chars:
        return False
    return len(unverified_numbers(vlm_text, ocr_text)) >= min_numbers


def is_underread(
    vlm_text: Any,
    ocr_text: Any,
    *,
    min_ocr_chars: int = UNDERREAD_MIN_OCR_CHARS,
    max_ratio: float = UNDERREAD_MAX_RATIO,
) -> bool:
    """VLM 文本远短于同一裁图的轻 OCR 文本：判欠读。

    OCR 侧必须先有成段文字（min_ocr_chars），否则比值没有意义：小图标上 OCR 读到
    十几个字符、VLM 只写一个词，比值同样很低，但那不是欠读。
    """
    ocr_characters = compact_characters(ocr_text)
    if ocr_characters < min_ocr_chars:
        return False
    return compact_characters(vlm_text) < max_ratio * ocr_characters


# 严格周期循环：VLM 撞满 max_new_tokens 时最常见的退化形态（逐字复读）。
# 实测（Qwen3-VL-4B，246 块）：13 个复读块的周期 5–46 字符、复读起点中位 86 字符；
# 25 组阈值扫描（闸门常数 × repeats × 结构豁免）下召回与未接地完全不变，只有耗时差 13%，
# 所以取中间值。纯结构单元（表格分隔符）与合法表格难区分，要求更多次重复。
LOOP_MIN_PERIOD = 5
LOOP_MAX_PERIOD = 200
LOOP_REPEATS = 6
STRUCTURAL_LOOP_REPEATS = 20
STRUCTURAL_UNIT_CHARACTERS = frozenset("|-: \n\t")


def repetition_period(
    text: Any,
    *,
    repeats: int = LOOP_REPEATS,
    min_period: int = LOOP_MIN_PERIOD,
    max_period: int = LOOP_MAX_PERIOD,
) -> int | None:
    """尾部是否已经进入严格周期循环；返回周期长度（字符），没有则 None。

    判据是末尾连续 `repeats` 个周期逐字相同。先用末字符做廉价过滤，
    避免对每个候选周期都切片比较。
    """
    if not isinstance(text, str) or repeats < 2 or min_period < 1:
        return None
    length = len(text)
    if length < min_period * repeats:
        return None
    last = text[-1]
    upper = min(max_period, length // repeats)
    for period in range(min_period, upper + 1):
        if length - 1 - 2 * period < 0:
            continue
        if text[length - 1 - period] != last or text[length - 1 - 2 * period] != last:
            continue
        if all(
            text[length - (index + 1) * period:length - index * period]
            == text[length - (index + 2) * period:length - (index + 1) * period]
            for index in range(repeats - 1)
        ):
            return period
    return None


def repetition_start(text: Any, period: int) -> int:
    """严格周期循环最早从哪个下标开始。"""
    if not isinstance(text, str):
        return 0
    if period <= 0:
        return len(text)
    start = len(text) - period
    while start - period >= 0 and text[start - period:start] == text[start:start + period]:
        start -= period
    return start


def is_structural_unit(unit: Any) -> bool:
    """周期单元是否只由表格结构字符组成（`|`、`-`、`:` 与空白）。"""
    return isinstance(unit, str) and bool(unit) and set(unit) <= STRUCTURAL_UNIT_CHARACTERS


def cut_repetition_loop(
    text: Any,
    *,
    repeats: int = LOOP_REPEATS,
    structural_repeats: int = STRUCTURAL_LOOP_REPEATS,
) -> tuple[Any, int | None, int | None]:
    """切掉尾部的严格周期循环，返回 (文本, 周期, 起点)；没检测到就原样返回。

    纯结构单元（表格分隔行）要重复 `structural_repeats` 次才算循环：
    `| --- | --- | --- |` 这类合法表格结构只出现几次，不能当复读。
    """
    if not isinstance(text, str) or not text:
        return text, None, None
    period = repetition_period(text, repeats=repeats)
    if period is None:
        return text, None, None
    start = repetition_start(text, period)
    if is_structural_unit(text[start:start + period]):
        period = repetition_period(text, repeats=structural_repeats)
        if period is None:
            return text, None, None
        start = repetition_start(text, period)
    return text[:start], period, start


def box_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def box_intersection(first: Sequence[float], second: Sequence[float]) -> float:
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    return width * height


def line_box(value: Any) -> list[float] | None:
    """PP-OCR 的 rec_boxes 可能是 [x0,y0,x1,y1]、扁平多边形或点列表。"""
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    flattened: list[Any] = []
    for item in value:
        if isinstance(item, (list, tuple)):
            flattened.extend(item)
        else:
            flattened.append(item)
    if len(flattened) < 4 or len(flattened) % 2:
        return None
    try:
        numbers = [float(item) for item in flattened]
    except (TypeError, ValueError):
        return None
    xs, ys = numbers[0::2], numbers[1::2]
    box = [min(xs), min(ys), max(xs), max(ys)]
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box


def coverage_ratio(
    line: Sequence[float], region: Sequence[float], *, tolerance: float = DEFAULT_BBOX_TOLERANCE,
) -> float:
    """行框被单个区域覆盖的比例；容差只放宽判定，不改变行框本身。"""
    area = box_area(line)
    if area <= 0:
        return 0.0
    padded = [
        float(region[0]) - tolerance, float(region[1]) - tolerance,
        float(region[2]) + tolerance, float(region[3]) + tolerance,
    ]
    return box_intersection(padded, line) / area


def uncovered_lines(
    lines: Iterable[Mapping[str, Any]],
    region_boxes: Sequence[Sequence[float]],
    *,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    tolerance: float = DEFAULT_BBOX_TOLERANCE,
) -> list[dict[str, Any]]:
    """返回没有被任何已有区域覆盖够的行；坐标系必须与 region_boxes 一致。"""
    result: list[dict[str, Any]] = []
    for line in lines:
        box = line_box(line.get("box"))
        if box is None:
            continue
        best = max(
            (coverage_ratio(box, region, tolerance=tolerance) for region in region_boxes),
            default=0.0,
        )
        if best < min_coverage:
            result.append({
                "text": line.get("text") if isinstance(line.get("text"), str) else "",
                "bbox": box,
                "score": line.get("score"),
                "coverage": round(best, 6),
            })
    return result


def is_noise_line(text: Any) -> bool:
    """图标、装饰符号被识别成的碎片行；不满足「有实质内容」的一律丢弃。"""
    if not isinstance(text, str):
        return True
    compact = "".join(text.split())
    if not compact:
        return True
    return MEANINGFUL_PATTERN.search(compact) is None


def group_lines(
    lines: Sequence[Mapping[str, Any]],
    *,
    pad_x: float = DEFAULT_CLUSTER_PAD_X,
    pad_y: float = DEFAULT_CLUSTER_PAD_Y,
) -> list[list[dict[str, Any]]]:
    """把相邻行并成块：外扩后的框相交即同组（并查集），结果按阅读顺序排序。"""
    items = [dict(line) for line in lines]
    parent = list(range(len(items)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        root_first, root_second = find(first), find(second)
        if root_first != root_second:
            parent[max(root_first, root_second)] = min(root_first, root_second)

    for first in range(len(items)):
        box_first = items[first]["bbox"]
        for second in range(first + 1, len(items)):
            box_second = items[second]["bbox"]
            if (
                box_first[0] - pad_x <= box_second[2] and box_second[0] - pad_x <= box_first[2]
                and box_first[1] - pad_y <= box_second[3] and box_second[1] - pad_y <= box_first[3]
            ):
                union(first, second)

    buckets: dict[int, list[dict[str, Any]]] = {}
    for index, item in enumerate(items):
        buckets.setdefault(find(index), []).append(item)
    groups = []
    for members in buckets.values():
        members.sort(key=lambda item: (round(item["bbox"][1], 3), round(item["bbox"][0], 3)))
        groups.append(members)
    groups.sort(key=lambda members: (members[0]["bbox"][1], members[0]["bbox"][0]))
    return groups


def merged_block(members: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """把一组行合成一个块的正文、外接框与最低置信度。"""
    boxes = [member["bbox"] for member in members]
    scores = [
        float(member["score"]) for member in members
        if isinstance(member.get("score"), (int, float)) and not isinstance(member.get("score"), bool)
    ]
    return {
        "text": "\n".join(str(member.get("text") or "") for member in members),
        "bbox": [
            min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes),
        ],
        "confidence": min(scores) if scores else None,
        "line_count": len(members),
    }


def verification_record(vlm_text: Any, ocr_text: Any) -> dict[str, Any]:
    """单个视觉块的接地校验结果；ocr_text 是同一张裁图的轻量 OCR 文本。

    verdict 取三值：verified（OCR 支撑了全部数值）、unverified（仍有数值在 OCR 里
    找不到）、inconclusive（OCR 一个数值都没读到且 VLM 数值也很少，无法区分
    VLM 编造与 OCR 漏读）。
    """
    ocr = ocr_text if isinstance(ocr_text, str) else ""
    ocr_numbers = normalize_numbers(ocr)
    vlm_numbers = normalize_numbers(vlm_text)
    missing = sorted(vlm_numbers - ocr_numbers, key=lambda value: (len(value), value))
    ocr_characters = compact_characters(ocr)
    if not missing:
        # 第二读者一个字符都没读到时，"全部数值都被支撑"是空话：VLM 编造的非数值文本
        # （重复句子、假 URL）没有数值可比，会被误判成 verified。
        verdict = "inconclusive" if ocr_characters == 0 else "verified"
    elif not ocr_numbers and len(vlm_numbers) < INCONCLUSIVE_MAX_VLM_NUMBERS:
        verdict = "inconclusive"
    else:
        verdict = "unverified"
    return {
        "ocr_text": ocr,
        "ocr_characters": ocr_characters,
        "unverified_numbers": missing,
        "verdict": verdict,
    }