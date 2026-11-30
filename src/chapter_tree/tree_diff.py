"""剥离原件哈希派生的 document_id 后，只读比较两份 chapter-tree.v1。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


TREE_DIFF_SCHEMA = "chapter-tree-normalized-diff.v1"
NORMALIZED_DOCUMENT_ID = "doc_NORMALIZED_FOR_DIFF"
_MISSING = object()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_tree(path: str | Path) -> tuple[Path, dict[str, Any]]:
    source = Path(path).resolve()
    if not source.is_file():
        raise ValueError(f"chapter_tree_diff_input_not_found:{source}")
    try:
        value = json.loads(
            source.read_text(encoding="utf-8-sig"),
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"chapter_tree_diff_nonfinite_number:{source}:{token}")
            ),
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"chapter_tree_diff_invalid_json:{source}:{exc.msg}") from exc
    if not isinstance(value, dict) or value.get("schema_version") != "chapter-tree.v1":
        raise ValueError(f"chapter_tree_diff_requires_chapter_tree_v1:{source}")
    if not isinstance(value.get("document_id"), str) or not value["document_id"]:
        raise ValueError(f"chapter_tree_diff_invalid_document_id:{source}")
    if not isinstance(value.get("nodes"), list):
        raise ValueError(f"chapter_tree_diff_invalid_nodes:{source}")
    return source, value


def _normalize_document_ids(value: Any, document_id: str) -> Any:
    """只替换当前文档 ID 子串；其他 ID 序号和结构字段仍参与差异。"""
    if isinstance(value, str):
        return value.replace(document_id, NORMALIZED_DOCUMENT_ID)
    if isinstance(value, list):
        return [_normalize_document_ids(item, document_id) for item in value]
    if isinstance(value, dict):
        return {
            key: _normalize_document_ids(item, document_id)
            for key, item in value.items()
        }
    return value


def _pointer_token(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def _collect_differences(
    old: Any, new: Any, path: str, output: list[dict[str, Any]],
) -> None:
    if old == new:
        return
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            child = f"{path}/{_pointer_token(key)}"
            old_value, new_value = old.get(key, _MISSING), new.get(key, _MISSING)
            if old_value is _MISSING:
                output.append({"path": child, "kind": "added", "new": new_value})
            elif new_value is _MISSING:
                output.append({"path": child, "kind": "removed", "old": old_value})
            else:
                _collect_differences(old_value, new_value, child, output)
        return
    if isinstance(old, list) and isinstance(new, list):
        common = min(len(old), len(new))
        for index in range(common):
            _collect_differences(old[index], new[index], f"{path}/{index}", output)
        for index in range(common, len(old)):
            output.append({"path": f"{path}/{index}", "kind": "removed", "old": old[index]})
        for index in range(common, len(new)):
            output.append({"path": f"{path}/{index}", "kind": "added", "new": new[index]})
        return
    output.append({"path": path or "/", "kind": "changed", "old": old, "new": new})


def diff_chapter_tree_files(old: str | Path, new: str | Path) -> dict[str, Any]:
    old_path, old_tree = _read_tree(old)
    new_path, new_tree = _read_tree(new)
    old_normalized = _normalize_document_ids(old_tree, old_tree["document_id"])
    new_normalized = _normalize_document_ids(new_tree, new_tree["document_id"])
    differences: list[dict[str, Any]] = []
    _collect_differences(old_normalized, new_normalized, "", differences)
    counts = {
        kind: sum(item["kind"] == kind for item in differences)
        for kind in ("changed", "added", "removed")
    }
    return {
        "schema_version": TREE_DIFF_SCHEMA,
        "old": {
            "path": str(old_path), "sha256": _sha256(old_path),
            "document_id": old_tree["document_id"], "stats": old_tree.get("stats"),
        },
        "new": {
            "path": str(new_path), "sha256": _sha256(new_path),
            "document_id": new_tree["document_id"], "stats": new_tree.get("stats"),
        },
        "normalization": {
            "method": "replace_each_document_id_substring",
            "placeholder": NORMALIZED_DOCUMENT_ID,
            "document_id_changed": old_tree["document_id"] != new_tree["document_id"],
        },
        "summary": {
            "normalized_equal": not differences,
            "difference_count": len(differences),
            **{f"{kind}_count": count for kind, count in counts.items()},
        },
        "differences": differences,
        "note": (
            "只归一化 document_id 子串，不按标题相似度或行号猜测对应关系；"
            "normalized_equal=false 表示仍有非该 ID 的 JSON 差异，不自动等同于语义错误。"
        ),
    }


def _preview(value: Any, limit: int = 200) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= limit else text[:limit] + "…"


def format_chapter_tree_diff(report: dict[str, Any], *, limit: int = 40) -> str:
    if limit < 0:
        raise ValueError("chapter_tree_diff_limit_must_be_nonnegative")
    summary = report["summary"]
    conclusion = (
        "剥离 document_id 派生部分后，章节树完全一致"
        if summary["normalized_equal"]
        else f"剥离 document_id 派生部分后，仍有 {summary['difference_count']} 处 JSON 差异"
    )
    lines = [
        f"旧文件：{report['old']['path']}",
        f"新文件：{report['new']['path']}",
        f"结论：{conclusion}",
        (
            f"document_id：{report['old']['document_id']} → {report['new']['document_id']}；"
            f"变化 {summary['changed_count']}，新增 {summary['added_count']}，"
            f"删除 {summary['removed_count']}"
        ),
        f"旧统计：{json.dumps(report['old']['stats'], ensure_ascii=False, sort_keys=True)}",
        f"新统计：{json.dumps(report['new']['stats'], ensure_ascii=False, sort_keys=True)}",
    ]
    for item in report["differences"][:limit]:
        lines.append(f"[{item['kind']}] {item['path']}")
        if "old" in item:
            lines.append(f"  - {_preview(item['old'])}")
        if "new" in item:
            lines.append(f"  + {_preview(item['new'])}")
    remaining = len(report["differences"]) - limit
    if remaining > 0:
        lines.append(f"……另有 {remaining} 处差异未展开；完整内容见 --json 或 --output。")
    return "\n".join(lines) + "\n"
