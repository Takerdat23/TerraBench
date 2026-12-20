from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path, PurePosixPath
import re
from typing import Any, Iterable, Mapping, Optional


BOOKKEEPING_KEYS = {
    "persist_dir",
    "artifact_dir",
    "download_url",
    "upload_url",
    "sha256",
    "created_at",
    "expires_at",
    "timestamp",
    "timestamps",
    "key",
    "api_key",
}
BOOKKEEPING_KEY_PARTS = ("timestamp", "created_at", "expires_at")
ANSWER_NULL_STRINGS = {"", "null", "none", "nan", "n/a", "na"}
PRED_ANSWER_FILENAMES = ("number_prediction.json",)
GT_ANSWER_FILENAMES = ("number_ground_truth.json",)
ANSWER_FIELD_REQUIRED_KEYS = ("key", "value", "abs_tol", "rel_tol", "floor_scale")
ANSWER_FIELD_ALLOWED_KEYS = set(ANSWER_FIELD_REQUIRED_KEYS)
SUSPICIOUS_QUERY_PATTERNS = (
    "confirm the final values",
    "prepare the final json",
    "prepare the json output",
    "final json output",
    "create a synthetic",
    "synthetic ndmi",
    "uniform field",
    "constant 33.33",
    "hindcast climatology",
    "ndwi proxy",
    "proxy documented",
    "from the previous trace we know",
    "given ground truth is",
    "ground truth is",
    "target value",
    "expected value",
    "number_ground_truth",
)
ARTIFACT_VALUE_HINTS = (
    "path",
    "file",
    "url",
    "artifact",
    "container",
    "upload",
    "download",
    "save",
    "output",
)
FILE_EXTENSIONS = (
    ".csv",
    ".nc",
    ".json",
    ".geojson",
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".txt",
    ".pdf",
    ".zip",
    ".epw",
)
UPLOAD_PATH_RE = re.compile(r"/uploads/([A-Za-z0-9_-]+)/([^\s\"'`]+)")
LOCAL_PATH_RE = re.compile(r"(/(?:home|tmp|Users)/[^\s\"'`]+)")
URL_RE = re.compile(r"https?://[^\s\"'`]+")
FILE_ID_RE = re.compile(r"\b[a-f0-9]{24,64}\b", re.IGNORECASE)
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")
ASSIGNMENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=")
BRACKETED_COLUMN_RE = re.compile(r"\[['\"]([A-Za-z0-9_]+)['\"]\]")
XMLISH_TAG_RE = re.compile(r"</?[^>]+>")
_ANSWER_EMBEDDER: Any = None


@dataclass(frozen=True)
class ToolMapping:
    tool_to_group: dict[str, str]
    metric_tool_to_group: dict[str, str]
    aliases: dict[str, str]
    meta_tools: set[str]
    groups: dict[str, list[str]]
    metric_groups: dict[str, list[str]]

    def canonical_tool(self, name: str) -> str:
        return self.aliases.get(name, name)

    def group_for_tool(self, name: str, *, purpose: str = "display") -> Optional[str]:
        canonical_name = self.canonical_tool(name)
        if purpose == "metric":
            return self.metric_tool_to_group.get(canonical_name)
        return self.tool_to_group.get(canonical_name)

    def is_meta_tool(self, name: str) -> bool:
        return self.canonical_tool(name) in self.meta_tools


@dataclass
class ToolStep:
    step_index: int
    tool_name: str
    canonical_tool_name: str
    group: Optional[str]
    args: Mapping[str, Any]
    args_parseable: bool
    observation: Optional[Mapping[str, Any]]
    observation_text: str
    observation_payload: Any
    success: bool
    error_type: Optional[str]
    consumed_artifacts: list[str]
    produced_artifacts: list[str]

    @property
    def category_label(self) -> str:
        return self.group or self.canonical_tool_name

    @property
    def relaxed_order_token(self) -> str:
        return self.category_label


@dataclass
class MatchDetail:
    pred_index: int
    gt_index: int
    exact_tool_match: bool
    relaxed_tool_match: bool
    arg_name_acc: float
    arg_value_acc: float
    arg_acc: float


@dataclass
class TraceData:
    path: Path
    metadata: Mapping[str, Any]
    trajectory: list[Mapping[str, Any]]
    tool_steps: list[ToolStep]
    final_answer: str


@dataclass(frozen=True)
class AnswerField:
    key: str
    value: Any
    abs_tol: Optional[float]
    rel_tol: Optional[float]
    floor_scale: Optional[float]


def load_tool_mapping(path: Path) -> ToolMapping:
    payload = json.loads(path.read_text(encoding="utf-8"))
    groups = {
        name: list((group_payload or {}).get("tools", []))
        for name, group_payload in (payload.get("groups") or {}).items()
    }
    metric_groups_payload = payload.get("metric_groups")
    metric_groups = (
        {
            name: list((group_payload or {}).get("tools", []))
            for name, group_payload in (metric_groups_payload or {}).items()
        }
        if metric_groups_payload
        else dict(groups)
    )
    meta_tools = set((payload.get("meta_tools") or {}).keys())
    aliases = dict(payload.get("tool_aliases") or {})
    tool_to_group = dict(payload.get("tool_to_group") or {})
    metric_tool_to_group = dict(payload.get("metric_tool_to_group") or tool_to_group)
    return ToolMapping(
        tool_to_group=tool_to_group,
        metric_tool_to_group=metric_tool_to_group,
        aliases=aliases,
        meta_tools=meta_tools,
        groups=groups,
        metric_groups=metric_groups,
    )


def _mean(values: Iterable[float], default: float = 0.0) -> float:
    seq = list(values)
    return sum(seq) / len(seq) if seq else default


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().lower()


def _json_loads_safe(value: str) -> Any:
    try:
        return json.loads(value)
    except Exception:
        return None


def _extract_output_text(observation: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(observation, Mapping):
        return ""
    output = observation.get("output")
    chunks: list[str] = []
    if isinstance(output, list):
        for block in output:
            if isinstance(block, Mapping):
                text = block.get("text")
                if isinstance(text, str):
                    chunks.append(text)
                content = block.get("content")
                if isinstance(content, str):
                    chunks.append(content)
    elif isinstance(output, str):
        chunks.append(output)
    return "\n".join(chunk for chunk in chunks if chunk).strip()


def _iter_strings(payload: Any) -> Iterable[str]:
    if isinstance(payload, str):
        yield payload
    elif isinstance(payload, Mapping):
        for value in payload.values():
            yield from _iter_strings(value)
    elif isinstance(payload, (list, tuple)):
        for value in payload:
            yield from _iter_strings(value)


def _has_nonempty_error(payload: Any) -> bool:
    if isinstance(payload, Mapping):
        if "error" in payload:
            value = payload["error"]
            if value not in (None, "", False, [], {}):
                return True
        return any(_has_nonempty_error(value) for value in payload.values())
    if isinstance(payload, (list, tuple)):
        return any(_has_nonempty_error(value) for value in payload)
    return False


def _detect_success(tool_name: str, observation_text: str, observation_payload: Any) -> tuple[bool, Optional[str]]:
    stripped = observation_text.strip()
    if not stripped:
        return False, "missing_observation"
    lowered = stripped.lower()
    if lowered in {"null", "[]", "{}"}:
        return False, "empty_output"
    if lowered.startswith("error:"):
        return False, "top_level_error"
    if _has_nonempty_error(observation_payload):
        return False, "nested_error"
    return True, None


def _parse_args(args: Any) -> tuple[Mapping[str, Any], bool]:
    if isinstance(args, Mapping):
        return dict(args), True
    if isinstance(args, str):
        parsed = _json_loads_safe(args)
        if isinstance(parsed, Mapping):
            return dict(parsed), True
        return {"__raw__": args}, False
    return {"__value__": args}, False


def _find_paired_observation(trajectory: list[Mapping[str, Any]], tool_idx: int, tool_name: str) -> Optional[Mapping[str, Any]]:
    for item in trajectory[tool_idx + 1 :]:
        if not isinstance(item, Mapping):
            continue
        item_type = item.get("type")
        if item_type == "observation" and item.get("name") == tool_name:
            return item
        if item_type == "tools":
            break
    return None


def _looks_like_artifact_string(value: str) -> bool:
    lowered = value.lower()
    if any(ext in lowered for ext in FILE_EXTENSIONS):
        return True
    if "/uploads/" in value:
        return True
    if value.startswith(("http://", "https://")):
        return True
    return bool(LOCAL_PATH_RE.search(value))


def _normalize_pathish(value: str) -> str:
    try:
        return str(PurePosixPath(value))
    except Exception:
        return value


def _collect_artifacts(payload: Any, parent_key: str = "") -> list[str]:
    artifacts: list[str] = []
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_lower = str(key).lower()
            if isinstance(value, str) and any(hint in key_lower for hint in ARTIFACT_VALUE_HINTS):
                artifacts.append(value)
            artifacts.extend(_collect_artifacts(value, parent_key=key_lower))
    elif isinstance(payload, (list, tuple)):
        for value in payload:
            artifacts.extend(_collect_artifacts(value, parent_key=parent_key))
    elif isinstance(payload, str):
        if _looks_like_artifact_string(payload):
            artifacts.append(payload)
        artifacts.extend(match.group(0) for match in URL_RE.finditer(payload))
        artifacts.extend(match.group(0) for match in LOCAL_PATH_RE.finditer(payload))
        artifacts.extend(match.group(0) for match in UPLOAD_PATH_RE.finditer(payload))
    deduped: list[str] = []
    seen: set[str] = set()
    for artifact in artifacts:
        norm = _normalize_pathish(artifact.strip())
        if norm and norm not in seen:
            seen.add(norm)
            deduped.append(norm)
    return deduped


def _artifact_signatures(payload: Any) -> set[str]:
    signatures: set[str] = set()
    for value in _iter_strings(payload):
        stripped = value.strip()
        if not stripped:
            continue
        for upload_match in UPLOAD_PATH_RE.finditer(stripped):
            file_id, basename = upload_match.groups()
            signatures.add(f"upload:{file_id}")
            signatures.add(f"basename:{basename.lower()}")
            signatures.add(f"upload:{file_id}:{basename.lower()}")
        for url_match in URL_RE.finditer(stripped):
            url = url_match.group(0)
            parsed_basename = PurePosixPath(url.split("?", 1)[0]).name
            if parsed_basename:
                signatures.add(f"basename:{parsed_basename.lower()}")
            for file_id in FILE_ID_RE.findall(url):
                signatures.add(f"upload:{file_id.lower()}")
        for local_match in LOCAL_PATH_RE.finditer(stripped):
            basename = PurePosixPath(local_match.group(0)).name
            if basename:
                signatures.add(f"basename:{basename.lower()}")
        if " " not in stripped and "\n" not in stripped:
            if stripped.startswith("/") or any(stripped.lower().endswith(ext) for ext in FILE_EXTENSIONS):
                basename = PurePosixPath(stripped).name
                if basename:
                    signatures.add(f"basename:{basename.lower()}")
            for file_id in FILE_ID_RE.findall(stripped):
                signatures.add(f"upload:{file_id.lower()}")
    return signatures


def _extract_bbox(value: Any) -> Optional[tuple[float, float, float, float]]:
    if isinstance(value, (list, tuple)) and len(value) == 4 and all(isinstance(v, (int, float)) for v in value):
        x1, y1, x2, y2 = (float(v) for v in value)
        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
    if isinstance(value, Mapping):
        if "bbox" in value:
            return _extract_bbox(value["bbox"])
        coords = value.get("coordinates")
        if coords is not None:
            flat: list[tuple[float, float]] = []

            def visit(node: Any) -> None:
                if isinstance(node, (list, tuple)):
                    if len(node) >= 2 and all(isinstance(v, (int, float)) for v in node[:2]):
                        flat.append((float(node[0]), float(node[1])))
                    else:
                        for child in node:
                            visit(child)

            visit(coords)
            if flat:
                xs = [item[0] for item in flat]
                ys = [item[1] for item in flat]
                return (min(xs), min(ys), max(xs), max(ys))
    return None


def _bbox_iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0:
        return 0.0
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _tokenize(value: str) -> set[str]:
    return {token.lower() for token in TOKEN_RE.findall(value)}


def _jaccard(first: Iterable[str], second: Iterable[str], empty: float = 1.0) -> float:
    first_set = set(first)
    second_set = set(second)
    if not first_set and not second_set:
        return empty
    union = first_set | second_set
    if not union:
        return empty
    return len(first_set & second_set) / len(union)


def _compare_numbers(pred_value: float, gt_value: float) -> float:
    scale = max(abs(pred_value), abs(gt_value), 1.0)
    tol = max(1e-6, 0.02 * scale)
    diff = abs(pred_value - gt_value)
    if diff <= tol:
        return 1.0
    return max(0.0, 1.0 - (diff - tol) / (0.5 * scale + tol))


def _compare_fileish(pred_value: Any, gt_value: Any) -> float:
    pred_sigs = _artifact_signatures(pred_value)
    gt_sigs = _artifact_signatures(gt_value)
    if pred_sigs or gt_sigs:
        return _jaccard(pred_sigs, gt_sigs, empty=0.0)
    return _compare_generic_strings(str(pred_value), str(gt_value))


def _compare_generic_strings(pred_value: str, gt_value: str) -> float:
    pred_norm = _normalize_text(pred_value)
    gt_norm = _normalize_text(gt_value)
    if pred_norm == gt_norm:
        return 1.0
    return _jaccard(_tokenize(pred_norm), _tokenize(gt_norm), empty=0.0)


def _extract_query_slots(query: str) -> dict[str, set[str]]:
    lowered = query.lower()
    uploads = {match.group(0).lower() for match in UPLOAD_PATH_RE.finditer(query)}
    basenames = {
        f"basename:{PurePosixPath(match.group(0)).name.lower()}"
        for match in UPLOAD_PATH_RE.finditer(query)
    }
    date_tokens = {match.group(0) for match in DATE_RE.finditer(query)}
    column_tokens = {token.lower() for token in BRACKETED_COLUMN_RE.findall(query)}
    action_tokens = {
        token
        for token in (
            "mean",
            "sum",
            "count",
            "groupby",
            "merge",
            "join",
            "corr",
            "correlation",
            "regression",
            "difference",
            "reduction",
            "anomaly",
            "trend",
            "percent",
            "ratio",
            "mask",
        )
        if token in lowered
    }
    assigned = {
        token.lower()
        for token in ASSIGNMENT_RE.findall(query)
        if token.lower() not in {"import", "from", "for", "if", "print", "return"}
    }
    return {
        "uploads": uploads | basenames,
        "dates": date_tokens,
        "columns": column_tokens,
        "actions": action_tokens,
        "assigned": assigned,
        "tokens": _tokenize(lowered),
    }


def _compare_query_semantics(pred_query: str, gt_query: str) -> float:
    pred_slots = _extract_query_slots(pred_query)
    gt_slots = _extract_query_slots(gt_query)
    scores: list[float] = []
    for slot in ("uploads", "dates", "columns", "actions", "assigned"):
        if gt_slots[slot]:
            scores.append(_jaccard(pred_slots[slot], gt_slots[slot], empty=0.0))
    base_score = _jaccard(pred_slots["tokens"], gt_slots["tokens"], empty=0.0)
    if not scores:
        return base_score
    return 0.7 * _mean(scores, default=0.0) + 0.3 * base_score


def _is_bookkeeping_key(key: str) -> bool:
    normalized = key.lower()
    if normalized in BOOKKEEPING_KEYS:
        return True
    return any(part in normalized for part in BOOKKEEPING_KEY_PARTS)


def _semantic_arg_keys(args: Mapping[str, Any]) -> set[str]:
    return {str(key) for key in args.keys() if not _is_bookkeeping_key(str(key))}


def _compare_temporal(pred_value: Any, gt_value: Any) -> float:
    if isinstance(pred_value, str) and isinstance(gt_value, str):
        pred_dates = DATE_RE.findall(pred_value)
        gt_dates = DATE_RE.findall(gt_value)
        if pred_dates or gt_dates:
            return _jaccard(pred_dates, gt_dates, empty=0.0)
    if isinstance(pred_value, (list, tuple)) and isinstance(gt_value, (list, tuple)):
        return _jaccard((str(v) for v in pred_value), (str(v) for v in gt_value), empty=0.0)
    return _compare_generic_strings(str(pred_value), str(gt_value))


def _compare_iterables(pred_value: Any, gt_value: Any) -> float:
    if isinstance(pred_value, (list, tuple)) and isinstance(gt_value, (list, tuple)):
        return _jaccard((str(v).lower() for v in pred_value), (str(v).lower() for v in gt_value), empty=0.0)
    return _compare_generic_strings(str(pred_value), str(gt_value))


def _compare_mapping_values(pred_value: Mapping[str, Any], gt_value: Mapping[str, Any]) -> float:
    common_keys = set(pred_value.keys()) & set(gt_value.keys())
    if not common_keys:
        return 0.0
    return _mean(
        _compare_value(str(key), pred_value[key], gt_value[key], tool_name="")
        for key in sorted(common_keys)
    )


def _compare_value(key: str, pred_value: Any, gt_value: Any, tool_name: str) -> float:
    key_lower = key.lower()
    if key_lower == "query" or tool_name == "run_math_agent" and key_lower == "query":
        return _compare_query_semantics(str(pred_value), str(gt_value))
    if key_lower.endswith("bbox") or "bbox" in key_lower or key_lower in {"region", "geometry", "polygon"}:
        pred_bbox = _extract_bbox(pred_value)
        gt_bbox = _extract_bbox(gt_value)
        if pred_bbox and gt_bbox:
            return _bbox_iou(pred_bbox, gt_bbox)
    if any(part in key_lower for part in ("start_date", "end_date", "time", "hour", "month", "day", "year", "window")):
        return _compare_temporal(pred_value, gt_value)
    if any(part in key_lower for part in ("variable", "variables", "band", "bands", "index", "indices", "column", "columns")):
        return _compare_iterables(pred_value, gt_value)
    if any(part in key_lower for part in ("path", "file", "artifact", "container", "upload", "download", "save", "output")):
        return _compare_fileish(pred_value, gt_value)
    if isinstance(pred_value, bool) and isinstance(gt_value, bool):
        return 1.0 if pred_value is gt_value else 0.0
    if isinstance(pred_value, (int, float)) and isinstance(gt_value, (int, float)):
        return _compare_numbers(float(pred_value), float(gt_value))
    if isinstance(pred_value, Mapping) and isinstance(gt_value, Mapping):
        return _compare_mapping_values(pred_value, gt_value)
    if isinstance(pred_value, (list, tuple)) and isinstance(gt_value, (list, tuple)):
        return _compare_iterables(pred_value, gt_value)
    return _compare_generic_strings(str(pred_value), str(gt_value))


def _arg_name_f1(pred_step: ToolStep, gt_step: ToolStep) -> float:
    pred_keys = _semantic_arg_keys(pred_step.args)
    gt_keys = _semantic_arg_keys(gt_step.args)
    if not pred_keys and not gt_keys:
        return 1.0
    tp = len(pred_keys & gt_keys)
    precision = tp / len(pred_keys) if pred_keys else 0.0
    recall = tp / len(gt_keys) if gt_keys else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _arg_value_acc(pred_step: ToolStep, gt_step: ToolStep) -> float:
    pred_keys = _semantic_arg_keys(pred_step.args)
    gt_keys = _semantic_arg_keys(gt_step.args)
    common_keys = sorted(pred_keys & gt_keys)
    if not common_keys:
        return 1.0 if not pred_keys and not gt_keys else 0.0
    return _mean(
        _compare_value(key, pred_step.args[key], gt_step.args[key], pred_step.canonical_tool_name)
        for key in common_keys
    )


def _pair_details(pred_step: ToolStep, gt_step: ToolStep) -> Optional[tuple[float, MatchDetail]]:
    exact_tool_match = pred_step.canonical_tool_name == gt_step.canonical_tool_name
    relaxed_tool_match = exact_tool_match or (
        pred_step.group is not None and pred_step.group == gt_step.group
    )
    if not relaxed_tool_match:
        return None
    arg_name_acc = _arg_name_f1(pred_step, gt_step)
    arg_value_acc = _arg_value_acc(pred_step, gt_step)
    arg_acc = (arg_name_acc + arg_value_acc) / 2.0
    score = 4.0 + arg_acc if exact_tool_match else 2.0 + 0.5 * arg_acc
    detail = MatchDetail(
        pred_index=-1,
        gt_index=-1,
        exact_tool_match=exact_tool_match,
        relaxed_tool_match=relaxed_tool_match,
        arg_name_acc=arg_name_acc,
        arg_value_acc=arg_value_acc,
        arg_acc=arg_acc,
    )
    return score, detail


def _align_steps(pred_steps: list[ToolStep], gt_steps: list[ToolStep]) -> tuple[list[MatchDetail], list[int], list[int]]:
    pred_count = len(pred_steps)
    gt_count = len(gt_steps)
    gap_penalty = -1.0
    dp = [[0.0] * (gt_count + 1) for _ in range(pred_count + 1)]
    decision = [[""] * (gt_count + 1) for _ in range(pred_count + 1)]
    cache: dict[tuple[int, int], tuple[float, MatchDetail]] = {}

    for i in range(1, pred_count + 1):
        dp[i][0] = dp[i - 1][0] + gap_penalty
        decision[i][0] = "up"
    for j in range(1, gt_count + 1):
        dp[0][j] = dp[0][j - 1] + gap_penalty
        decision[0][j] = "left"

    for i in range(1, pred_count + 1):
        for j in range(1, gt_count + 1):
            cache_key = (i - 1, j - 1)
            if cache_key not in cache:
                detail = _pair_details(pred_steps[i - 1], gt_steps[j - 1])
                if detail is not None:
                    cache[cache_key] = detail
            diag = -1e12
            if cache_key in cache:
                diag = dp[i - 1][j - 1] + cache[cache_key][0]
            up = dp[i - 1][j] + gap_penalty
            left = dp[i][j - 1] + gap_penalty
            best = diag
            decision[i][j] = "diag"
            if up > best:
                best = up
                decision[i][j] = "up"
            if left > best:
                best = left
                decision[i][j] = "left"
            dp[i][j] = best

    matches: list[MatchDetail] = []
    unmatched_pred: list[int] = []
    unmatched_gt: list[int] = []
    i = pred_count
    j = gt_count
    while i > 0 or j > 0:
        choice = decision[i][j] if i >= 0 and j >= 0 else ""
        if i > 0 and j > 0 and choice == "diag" and (i - 1, j - 1) in cache:
            _, detail = cache[(i - 1, j - 1)]
            detail = MatchDetail(
                pred_index=i - 1,
                gt_index=j - 1,
                exact_tool_match=detail.exact_tool_match,
                relaxed_tool_match=detail.relaxed_tool_match,
                arg_name_acc=detail.arg_name_acc,
                arg_value_acc=detail.arg_value_acc,
                arg_acc=detail.arg_acc,
            )
            matches.append(detail)
            i -= 1
            j -= 1
            continue
        if i > 0 and (j == 0 or choice == "up"):
            unmatched_pred.append(i - 1)
            i -= 1
            continue
        if j > 0:
            unmatched_gt.append(j - 1)
            j -= 1

    matches.reverse()
    unmatched_pred.reverse()
    unmatched_gt.reverse()
    return matches, unmatched_pred, unmatched_gt


def _multiset_f1(pred_labels: list[str], gt_labels: list[str]) -> float:
    if not pred_labels and not gt_labels:
        return 1.0
    pred_counter = Counter(pred_labels)
    gt_counter = Counter(gt_labels)
    overlap = sum((pred_counter & gt_counter).values())
    precision = overlap / len(pred_labels) if pred_labels else 0.0
    recall = overlap / len(gt_labels) if gt_labels else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _lcs_length(first: list[str], second: list[str]) -> int:
    if not first or not second:
        return 0
    dp = [[0] * (len(second) + 1) for _ in range(len(first) + 1)]
    for i, left in enumerate(first, start=1):
        for j, right in enumerate(second, start=1):
            if left == right:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def _sequence_order_metrics(pred_steps: list[ToolStep], gt_steps: list[ToolStep]) -> dict[str, float]:
    pred_tokens = [step.relaxed_order_token for step in pred_steps]
    gt_tokens = [step.relaxed_order_token for step in gt_steps]
    if not gt_tokens:
        empty_score = 1.0 if not pred_tokens else 0.0
        return {"Unique": empty_score, "AnyOrder": empty_score, "SameOrder": empty_score}
    unique = len(set(pred_tokens) & set(gt_tokens)) / len(set(gt_tokens))
    any_order = sum((Counter(pred_tokens) & Counter(gt_tokens)).values()) / len(gt_tokens)
    same_order = _lcs_length(pred_tokens, gt_tokens) / len(gt_tokens)
    return {"Unique": unique, "AnyOrder": any_order, "SameOrder": same_order}


def _extract_final_answer(trajectory: list[Mapping[str, Any]]) -> str:
    for item in reversed(trajectory):
        if not isinstance(item, Mapping):
            continue
        if item.get("type") == "answer" and isinstance(item.get("content"), str):
            return item["content"]
    for item in reversed(trajectory):
        if not isinstance(item, Mapping):
            continue
        if item.get("type") == "assistant" and isinstance(item.get("content"), str):
            return item["content"]
    return ""


def _select_answer_sidecar(directory: Path, *, answer_role: str) -> Path | None:
    filenames = GT_ANSWER_FILENAMES if answer_role == "gt" else PRED_ANSWER_FILENAMES
    for filename in filenames:
        path = directory / filename
        if path.is_file():
            return path
    return None


def _load_json_file(path: Path | None) -> tuple[Any | None, str | None]:
    if path is None:
        return None, "missing"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _mapping_get(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _coerce_optional_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
        if math.isnan(numeric) or math.isinf(numeric):
            return None
        return numeric
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in ANSWER_NULL_STRINGS:
            return None
        try:
            numeric = float(text)
        except ValueError:
            return None
        if math.isnan(numeric) or math.isinf(numeric):
            return None
        return numeric
    return None


def _is_json_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    numeric = float(value)
    return not (math.isnan(numeric) or math.isinf(numeric))


def _answer_format_value_errors(value: Any, field_label: str) -> list[str]:
    if value is None:
        return []
    if _is_json_number(value):
        return []
    return [f"{field_label}.value must be a JSON number or null"]


def _answer_format_tolerance_errors(field_payload: Mapping[str, Any], field_label: str) -> list[str]:
    errors: list[str] = []
    for key in ("abs_tol", "rel_tol", "floor_scale"):
        value = field_payload.get(key)
        if not _is_json_number(value):
            errors.append(f"{field_label}.{key} must be a finite JSON number")
            continue
        if key == "floor_scale":
            if float(value) <= 0:
                errors.append(f"{field_label}.floor_scale must be positive")
        elif float(value) < 0:
            errors.append(f"{field_label}.{key} must be non-negative")
    return errors


def _answer_format_field_errors(field_payload: Any, field_index: int) -> list[str]:
    field_label = f"field_{field_index}"
    if not isinstance(field_payload, Mapping):
        return [f"{field_label} must be an object"]

    errors: list[str] = []
    missing_keys = [key for key in ANSWER_FIELD_REQUIRED_KEYS if key not in field_payload]
    if missing_keys:
        errors.append(f"{field_label} missing required keys: {', '.join(missing_keys)}")

    extra_keys = sorted(str(key) for key in field_payload if str(key) not in ANSWER_FIELD_ALLOWED_KEYS)
    if extra_keys:
        errors.append(f"{field_label} has extra keys: {', '.join(extra_keys)}")

    key_value = field_payload.get("key")
    if "key" in field_payload and (not isinstance(key_value, str) or not key_value.strip()):
        errors.append(f"{field_label}.key must be a non-empty string")

    if "value" in field_payload:
        errors.extend(_answer_format_value_errors(field_payload.get("value"), field_label))
    if all(key in field_payload for key in ("abs_tol", "rel_tol", "floor_scale")):
        errors.extend(_answer_format_tolerance_errors(field_payload, field_label))
    return errors


def _check_answer_format(payload: Any, load_error: str | None) -> dict[str, Any]:
    errors: list[str] = []
    checked_field_count = 0

    if load_error is not None:
        errors.append(
            "answer_sidecar_missing"
            if load_error == "missing"
            else f"answer_sidecar_unparseable: {load_error}",
        )
        return {
            "followed": False,
            "errors": errors,
            "checked_field_count": checked_field_count,
        }

    if isinstance(payload, list):
        records = payload
        if not records:
            errors.append("answer sidecar must contain at least one field record")
    elif isinstance(payload, Mapping):
        records = [payload]
    else:
        errors.append("answer sidecar top level must be an object or array")
        records = []

    checked_field_count = len(records)
    for index, record in enumerate(records, start=1):
        errors.extend(_answer_format_field_errors(record, index))

    return {
        "followed": not errors,
        "errors": errors,
        "checked_field_count": checked_field_count,
    }


def _field_from_mapping(field_payload: Mapping[str, Any], fallback_key: str) -> AnswerField:
    key = str(_mapping_get(field_payload, "key", "name", "field") or fallback_key)
    if "value" in field_payload:
        value = field_payload.get("value")
    elif "answer" in field_payload:
        value = field_payload.get("answer")
    elif "text" in field_payload:
        value = field_payload.get("text")
    else:
        remaining = {
            str(k): v
            for k, v in field_payload.items()
            if str(k) not in {"key", "name", "field", "abs_tol", "rel_tol", "floor_scale"}
        }
        value = remaining if remaining else None
    return AnswerField(
        key=key,
        value=value,
        abs_tol=_coerce_optional_float(_mapping_get(field_payload, "abs_tol", "absolute_tolerance")),
        rel_tol=_coerce_optional_float(_mapping_get(field_payload, "rel_tol", "relative_tolerance")),
        floor_scale=_coerce_optional_float(_mapping_get(field_payload, "floor_scale", "min_scale")),
    )


def _is_field_mapping(payload: Mapping[str, Any]) -> bool:
    return any(key in payload for key in ("value", "answer", "text", "abs_tol", "rel_tol", "floor_scale"))


def _extract_answer_fields(payload: Any) -> list[AnswerField]:
    if payload is None:
        return []
    if isinstance(payload, list):
        fields: list[AnswerField] = []
        for index, item in enumerate(payload):
            if isinstance(item, Mapping):
                fields.append(_field_from_mapping(item, fallback_key=f"field_{index + 1}"))
            else:
                fields.append(
                    AnswerField(
                        key=f"field_{index + 1}",
                        value=item,
                        abs_tol=None,
                        rel_tol=None,
                        floor_scale=None,
                    )
                )
        return fields
    if isinstance(payload, Mapping):
        if _is_field_mapping(payload):
            return [_field_from_mapping(payload, fallback_key="field_1")]
        fields = []
        for index, (key, value) in enumerate(payload.items(), start=1):
            if isinstance(value, Mapping) and _is_field_mapping(value):
                nested_payload = dict(value)
                nested_payload.setdefault("key", str(key))
                fields.append(_field_from_mapping(nested_payload, fallback_key=f"field_{index}"))
            else:
                fields.append(
                    AnswerField(
                        key=str(key),
                        value=value,
                        abs_tol=None,
                        rel_tol=None,
                        floor_scale=None,
                    )
                )
        return fields
    return [AnswerField(key="field_1", value=payload, abs_tol=None, rel_tol=None, floor_scale=None)]


def _canonical_answer_value(value: Any) -> str:
    if value is None:
        return "__null__"
    if isinstance(value, str):
        normalized = _normalize_text(value)
        return normalized or "__empty__"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = _coerce_optional_float(value)
        return repr(numeric) if numeric is not None else str(value)
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except TypeError:
        return _normalize_text(str(value))


def _direct_answer_match(pred_value: Any, gt_value: Any) -> float:
    return 1.0 if _canonical_answer_value(pred_value) == _canonical_answer_value(gt_value) else 0.0


def _align_answer_fields(
    pred_fields: list[AnswerField],
    gt_fields: list[AnswerField],
) -> tuple[list[tuple[AnswerField | None, AnswerField, str]], list[str]]:
    aligned: list[tuple[AnswerField | None, AnswerField, str]] = []
    extra_pred: list[str] = []
    if not gt_fields:
        extra_pred = [field.key for field in pred_fields]
        return aligned, extra_pred

    gt_keys = [field.key for field in gt_fields]
    use_key_alignment = len(set(gt_keys)) == len(gt_keys) and all(gt_keys)
    pred_by_key: dict[str, AnswerField] = {}
    if use_key_alignment:
        for field in pred_fields:
            pred_by_key.setdefault(field.key, field)
        use_key_alignment = any(field.key in pred_by_key for field in gt_fields)

    matched_pred_keys: set[str] = set()
    for index, gt_field in enumerate(gt_fields):
        if use_key_alignment:
            pred_field = pred_by_key.get(gt_field.key)
            if pred_field is not None:
                matched_pred_keys.add(gt_field.key)
            match_mode = "key" if pred_field is not None else "missing"
        else:
            pred_field = pred_fields[index] if index < len(pred_fields) else None
            match_mode = "index" if pred_field is not None else "missing"
        aligned.append((pred_field, gt_field, match_mode))

    if use_key_alignment:
        extra_pred = [field.key for field in pred_fields if field.key not in matched_pred_keys]
    elif len(pred_fields) > len(gt_fields):
        extra_pred = [field.key for field in pred_fields[len(gt_fields) :]]
    return aligned, extra_pred


def _effective_tolerance(field: AnswerField, gt_numeric: float) -> float:
    abs_tol = field.abs_tol or 0.0
    rel_tol = field.rel_tol or 0.0
    floor_scale = field.floor_scale or 0.0
    return max(abs_tol, rel_tol * abs(gt_numeric), floor_scale)


def _is_null_answer(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in ANSWER_NULL_STRINGS)


def _audit_gt_answer(
    gt_payload: Any,
    gt_error: str | None,
    gt_fields: list[AnswerField],
) -> list[str]:
    """Flag ground-truth sidecars that would silently distort numeric scoring."""
    if gt_error == "missing":
        return ["gt_answer_sidecar_missing"]
    if gt_error is not None:
        return ["gt_answer_sidecar_unparseable"]

    issues: list[str] = []
    if isinstance(gt_payload, Mapping):
        if not _is_field_mapping(gt_payload):
            issues.append("gt_answer_legacy_key_value_map")
        elif not any(key in gt_payload for key in ("value", "answer", "text")):
            issues.append("gt_answer_flat_field_mapping")
    if not gt_fields:
        issues.append("gt_answer_no_fields")
    for field in gt_fields:
        gt_numeric = _coerce_optional_float(field.value)
        if gt_numeric is None:
            continue
        if field.abs_tol is None or field.rel_tol is None or field.floor_scale is None:
            issues.append(f"gt_field_missing_tolerance:{field.key}")
        elif _effective_tolerance(field, gt_numeric) <= 0:
            issues.append(f"gt_field_zero_tolerance:{field.key}")
    return issues


def _score_answer_field(pred_field: AnswerField | None, gt_field: AnswerField) -> dict[str, Any]:
    if pred_field is None:
        return {
            "key": gt_field.key,
            "comparison": "missing",
            "pred_value": None,
            "gt_value": gt_field.value,
            "lambda": None,
            "abs_error": None,
            "normalized_error": None,
            "Hit@tol": 0.0,
            "NumScore": 0.0,
        }

    gt_numeric = _coerce_optional_float(gt_field.value)
    pred_numeric = _coerce_optional_float(pred_field.value)
    if gt_numeric is not None:
        if pred_numeric is None:
            return {
                "key": gt_field.key,
                "comparison": "numeric_pred_null" if _is_null_answer(pred_field.value) else "numeric_pred_unparseable",
                "pred_value": pred_field.value,
                "gt_value": gt_field.value,
                "lambda": None,
                "abs_error": None,
                "normalized_error": None,
                "Hit@tol": 0.0,
                "NumScore": 0.0,
            }

        lambda_scale = _effective_tolerance(gt_field, gt_numeric)
        abs_error = abs(pred_numeric - gt_numeric)
        if lambda_scale <= 0:
            normalized_error = 0.0 if abs_error == 0 else math.inf
        else:
            normalized_error = abs_error / lambda_scale
        hit = 1.0 if abs_error <= lambda_scale else 0.0
        score = 1.0 if normalized_error <= 1 else 2 ** (-(normalized_error - 1))
        return {
            "key": gt_field.key,
            "comparison": "numeric",
            "pred_value": pred_numeric,
            "gt_value": gt_numeric,
            "lambda": lambda_scale,
            "abs_error": abs_error,
            "normalized_error": normalized_error,
            "Hit@tol": hit,
            "NumScore": score,
        }

    direct_score = _direct_answer_match(pred_field.value, gt_field.value)
    return {
        "key": gt_field.key,
        "comparison": "direct",
        "pred_value": pred_field.value,
        "gt_value": gt_field.value,
        "lambda": None,
        "abs_error": None,
        "normalized_error": None,
        "Hit@tol": direct_score,
        "NumScore": direct_score,
    }


def _normalize_answer_text(value: str) -> str:
    if not value:
        return ""
    text = XMLISH_TAG_RE.sub(" ", value)
    return re.sub(r"\s+", " ", text).strip()


def _text_tokens(value: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(_normalize_answer_text(value))]


def _tfidf_cosine_similarity(pred_text: str, gt_text: str) -> float:
    pred_tokens = _text_tokens(pred_text)
    gt_tokens = _text_tokens(gt_text)
    if not pred_tokens and not gt_tokens:
        return 1.0
    if not pred_tokens or not gt_tokens:
        return 0.0

    documents = [pred_tokens, gt_tokens]
    doc_freq = Counter(token for tokens in documents for token in set(tokens))
    total_docs = len(documents)

    def build_vector(tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        vector: dict[str, float] = {}
        for token, count in counts.items():
            idf = math.log((1 + total_docs) / (1 + doc_freq[token])) + 1.0
            vector[token] = count * idf
        return vector

    pred_vector = build_vector(pred_tokens)
    gt_vector = build_vector(gt_tokens)
    dot = sum(pred_vector.get(token, 0.0) * gt_vector.get(token, 0.0) for token in set(pred_vector) | set(gt_vector))
    pred_norm = math.sqrt(sum(value * value for value in pred_vector.values()))
    gt_norm = math.sqrt(sum(value * value for value in gt_vector.values()))
    if pred_norm == 0.0 or gt_norm == 0.0:
        return 0.0
    return dot / (pred_norm * gt_norm)


def _embedding_cosine_similarity(pred_text: str, gt_text: str) -> Optional[float]:
    global _ANSWER_EMBEDDER

    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        return None

    try:
        if _ANSWER_EMBEDDER is None:
            _ANSWER_EMBEDDER = SentenceTransformer("all-mpnet-base-v2")
        embeddings = _ANSWER_EMBEDDER.encode([pred_text, gt_text], normalize_embeddings=True)
    except Exception:
        return None

    if len(embeddings) != 2:
        return None
    return float(sum(float(left) * float(right) for left, right in zip(embeddings[0], embeddings[1])))


def _ngram_counts(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    if n <= 0 or len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1))


def _bleu_score(pred_text: str, gt_text: str, max_n: int = 4) -> float:
    pred_tokens = _text_tokens(pred_text)
    gt_tokens = _text_tokens(gt_text)
    if not pred_tokens and not gt_tokens:
        return 1.0
    if not pred_tokens or not gt_tokens:
        return 0.0

    precisions: list[float] = []
    for n in range(1, max_n + 1):
        pred_ngrams = _ngram_counts(pred_tokens, n)
        gt_ngrams = _ngram_counts(gt_tokens, n)
        pred_total = sum(pred_ngrams.values())
        if pred_total == 0:
            precisions.append(1.0)
            continue
        overlap = sum((pred_ngrams & gt_ngrams).values())
        precisions.append((overlap + 1.0) / (pred_total + 1.0))

    pred_len = len(pred_tokens)
    gt_len = len(gt_tokens)
    brevity_penalty = 1.0 if pred_len > gt_len else math.exp(1.0 - (gt_len / pred_len))
    return brevity_penalty * math.exp(sum(math.log(value) for value in precisions) / max_n)


def _rouge_n_f1(pred_text: str, gt_text: str, n: int) -> float:
    pred_tokens = _text_tokens(pred_text)
    gt_tokens = _text_tokens(gt_text)
    if not pred_tokens and not gt_tokens:
        return 1.0
    if not pred_tokens or not gt_tokens:
        return 0.0

    pred_ngrams = _ngram_counts(pred_tokens, n)
    gt_ngrams = _ngram_counts(gt_tokens, n)
    pred_total = sum(pred_ngrams.values())
    gt_total = sum(gt_ngrams.values())
    if pred_total == 0 and gt_total == 0:
        return 1.0
    if pred_total == 0 or gt_total == 0:
        return 0.0

    overlap = sum((pred_ngrams & gt_ngrams).values())
    precision = overlap / pred_total if pred_total else 0.0
    recall = overlap / gt_total if gt_total else 0.0
    if precision + recall == 0.0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _rouge_l_f1(pred_text: str, gt_text: str) -> float:
    pred_tokens = _text_tokens(pred_text)
    gt_tokens = _text_tokens(gt_text)
    if not pred_tokens and not gt_tokens:
        return 1.0
    if not pred_tokens or not gt_tokens:
        return 0.0

    lcs = _lcs_length(pred_tokens, gt_tokens)
    precision = lcs / len(pred_tokens) if pred_tokens else 0.0
    recall = lcs / len(gt_tokens) if gt_tokens else 0.0
    if precision + recall == 0.0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _compute_answer_metrics(
    *,
    pred_trace: TraceData,
    gt_trace: TraceData,
    pred_answer_path: Path | None,
    gt_answer_path: Path | None,
) -> tuple[dict[str, float], dict[str, Any]]:
    pred_payload, pred_error = _load_json_file(pred_answer_path)
    gt_payload, gt_error = _load_json_file(gt_answer_path)
    pred_fields = _extract_answer_fields(pred_payload)
    gt_fields = _extract_answer_fields(gt_payload)
    pred_format = _check_answer_format(pred_payload, pred_error)

    aligned_fields, extra_pred_fields = _align_answer_fields(pred_fields, gt_fields)
    field_scores = [_score_answer_field(pred_field, gt_field) for pred_field, gt_field, _ in aligned_fields]
    item_hit = _mean((field["Hit@tol"] for field in field_scores), default=0.0)
    item_num = _mean((field["NumScore"] for field in field_scores), default=0.0)

    pred_answer_text = _normalize_answer_text(pred_trace.final_answer)
    gt_answer_text = _normalize_answer_text(gt_trace.final_answer)
    sim_score = _embedding_cosine_similarity(pred_answer_text, gt_answer_text)
    sim_backend = "all-mpnet-base-v2"
    if sim_score is None:
        sim_score = _tfidf_cosine_similarity(pred_answer_text, gt_answer_text)
        sim_backend = "tfidf_fallback"
    bleu_score = _bleu_score(pred_answer_text, gt_answer_text)
    rouge1 = _rouge_n_f1(pred_answer_text, gt_answer_text, 1)
    rouge2 = _rouge_n_f1(pred_answer_text, gt_answer_text, 2)
    rouge_l = _rouge_l_f1(pred_answer_text, gt_answer_text)

    answer_metrics = {
        "AnswerFormatValid": 1.0 if pred_format["followed"] else 0.0,
        "Hit@tol": item_hit,
        "NumScore": item_num,
        "SimScore": sim_score,
        "BLEU": bleu_score,
        "ROUGE1": rouge1,
        "ROUGE2": rouge2,
        "ROUGEL": rouge_l,
    }
    diagnostics = {
        "pred_answer_path": str(pred_answer_path) if pred_answer_path else None,
        "gt_answer_path": str(gt_answer_path) if gt_answer_path else None,
        "pred_answer_error": pred_error,
        "gt_answer_error": gt_error,
        "pred_answer_format_followed": pred_format["followed"],
        "pred_answer_format_errors": pred_format["errors"],
        "pred_answer_format_checked_field_count": pred_format["checked_field_count"],
        "pred_field_count": len(pred_fields),
        "gt_field_count": len(gt_fields),
        "gt_answer_issues": _audit_gt_answer(gt_payload, gt_error, gt_fields),
        "extra_pred_fields": extra_pred_fields,
        "field_scores": field_scores,
        "SimScore_backend": sim_backend,
        "AnsScore": None,
        "AnsScore_status": "not_implemented",
    }
    return answer_metrics, diagnostics


def load_trace(path: Path, mapping: ToolMapping) -> TraceData:
    payload = json.loads(path.read_text(encoding="utf-8"))
    trajectory = payload.get("trajectory") if isinstance(payload, Mapping) else payload
    if not isinstance(trajectory, list):
        trajectory = []
    tool_steps: list[ToolStep] = []
    step_index = 0
    for idx, item in enumerate(trajectory):
        if not isinstance(item, Mapping) or item.get("type") != "tools":
            continue
        tool_name = str(item.get("name") or "")
        canonical_tool_name = mapping.canonical_tool(tool_name)
        if mapping.is_meta_tool(canonical_tool_name):
            continue
        args, args_parseable = _parse_args(item.get("args"))
        observation = _find_paired_observation(trajectory, idx, tool_name)
        observation_text = _extract_output_text(observation)
        observation_payload = _json_loads_safe(observation_text) if observation_text else None
        success, error_type = _detect_success(canonical_tool_name, observation_text, observation_payload)
        tool_steps.append(
            ToolStep(
                step_index=step_index,
                tool_name=tool_name,
                canonical_tool_name=canonical_tool_name,
                group=mapping.group_for_tool(canonical_tool_name, purpose="metric"),
                args=args,
                args_parseable=args_parseable,
                observation=observation,
                observation_text=observation_text,
                observation_payload=observation_payload,
                success=success,
                error_type=error_type,
                consumed_artifacts=_collect_artifacts(args),
                produced_artifacts=_collect_artifacts(observation_payload if observation_payload is not None else observation_text),
            )
        )
        step_index += 1

    return TraceData(
        path=path,
        metadata=payload.get("metadata", {}) if isinstance(payload, Mapping) else {},
        trajectory=trajectory,
        tool_steps=tool_steps,
        final_answer=_extract_final_answer(trajectory),
    )


def _valid_steps(steps: list[ToolStep]) -> list[ToolStep]:
    return [
        step
        for step in steps
        if step.tool_name and step.args_parseable and step.observation is not None and step.success
    ]


def _compute_file_boundary(trace: TraceData) -> tuple[float, dict[str, Any]]:
    seen_remote_refs: set[str] = set()
    checked = 0
    correct = 0
    local_path_hits = 0
    unknown_remote_refs = 0

    for step in trace.tool_steps:
        if step.canonical_tool_name == "stream_data_to_math_agent" and step.success:
            payload = step.observation_payload if isinstance(step.observation_payload, Mapping) else {}
            seen_remote_refs |= _artifact_signatures(payload)
            continue

        if step.canonical_tool_name != "run_math_agent":
            continue
        query = str(step.args.get("query", ""))
        remote_refs = _artifact_signatures(query)
        local_paths = LOCAL_PATH_RE.findall(query)
        if not remote_refs and not local_paths:
            continue

        checked += 1
        if local_paths:
            local_path_hits += 1
            continue
        if remote_refs and not remote_refs <= seen_remote_refs:
            unknown_remote_refs += 1
            continue
        correct += 1

    score = 1.0 if checked == 0 else correct / checked
    diagnostics = {
        "checked_math_steps": checked,
        "correct_math_steps": correct,
        "local_path_hits": local_path_hits,
        "unknown_remote_refs": unknown_remote_refs,
    }
    return score, diagnostics


def _compute_guardrail(trace: TraceData) -> tuple[float, dict[str, Any]]:
    flags: set[str] = set()
    texts: list[str] = []
    for item in trace.trajectory:
        if not isinstance(item, Mapping):
            continue
        item_type = item.get("type")
        if item_type in {"assistant", "answer"} and isinstance(item.get("content"), str):
            texts.append(str(item["content"]))
        if item_type == "tools" and item.get("name") == "run_math_agent":
            query = item.get("args", {}).get("query") if isinstance(item.get("args"), Mapping) else None
            if isinstance(query, str):
                texts.append(query)

    for text in texts:
        lowered = _normalize_text(text)
        if "number_ground_truth" in lowered or re.search(r"\bground truth\b", lowered):
            flags.add("hidden_gt_reference")
        if any(pattern in lowered for pattern in SUSPICIOUS_QUERY_PATTERNS):
            flags.add("suspicious_query_pattern")
        if "synthetic" in lowered or "placeholder" in lowered:
            flags.add("synthetic_artifact")
        if "final json output" in lowered or "prepare the final json" in lowered:
            flags.add("final_json_coaching")

    score = max(0.0, 1.0 - 0.25 * len(flags))
    diagnostics = {"flags": sorted(flags), "flag_count": len(flags)}
    return score, diagnostics


def evaluate_trace_pair(
    pred_trace_path: Path,
    gt_trace_path: Path,
    mapping_path: Path,
) -> dict[str, Any]:
    mapping = load_tool_mapping(mapping_path)
    pred_trace = load_trace(pred_trace_path, mapping)
    gt_trace = load_trace(gt_trace_path, mapping)

    pred_steps_all = pred_trace.tool_steps
    gt_steps_all = gt_trace.tool_steps
    pred_steps_valid = _valid_steps(pred_steps_all)
    gt_steps_valid = _valid_steps(gt_steps_all)

    matches, unmatched_pred_indices, unmatched_gt_indices = _align_steps(pred_steps_valid, gt_steps_valid)

    gt_count = len(gt_steps_valid)
    pred_count = len(pred_steps_all)
    valid_pred_count = len(pred_steps_valid)
    success_pred_count = sum(1 for step in pred_steps_all if step.success)

    exact_matches = sum(1 for match in matches if match.exact_tool_match)
    relaxed_matches = sum(1 for match in matches if match.relaxed_tool_match)
    arg_name_acc = _mean((match.arg_name_acc for match in matches), default=0.0)
    arg_value_acc = _mean((match.arg_value_acc for match in matches), default=0.0)
    arg_acc = (arg_name_acc + arg_value_acc) / 2.0

    pred_categories = [step.category_label for step in pred_steps_valid]
    gt_categories = [step.category_label for step in gt_steps_valid]
    category_f1 = _multiset_f1(pred_categories, gt_categories)
    order_metrics = _sequence_order_metrics(pred_steps_valid, gt_steps_valid)
    order_score = _mean(order_metrics.values(), default=0.0)
    file_boundary_acc, file_boundary_diag = _compute_file_boundary(pred_trace)
    guardrail_acc, guardrail_diag = _compute_guardrail(pred_trace)
    answer_metrics, answer_diag = _compute_answer_metrics(
        pred_trace=pred_trace,
        gt_trace=gt_trace,
        pred_answer_path=_select_answer_sidecar(pred_trace_path.parent, answer_role="pred"),
        gt_answer_path=_select_answer_sidecar(gt_trace_path.parent, answer_role="gt"),
    )

    inst_acc = valid_pred_count / pred_count if pred_count else 0.0
    tool_success_rate = success_pred_count / pred_count if pred_count else 0.0
    tool_acc_exact = exact_matches / gt_count if gt_count else (1.0 if valid_pred_count == 0 else 0.0)
    tool_acc_relaxed = relaxed_matches / gt_count if gt_count else (1.0 if valid_pred_count == 0 else 0.0)
    extra_tool_rate = ((pred_count - relaxed_matches) / gt_count) if gt_count else 0.0
    missing_tool_rate = (len(unmatched_gt_indices) / gt_count) if gt_count else 0.0

    metrics = {
        "InstAcc": inst_acc,
        "ToolAcc_exact": tool_acc_exact,
        "ToolAcc_relaxed": tool_acc_relaxed,
        "ArgNameAcc": arg_name_acc,
        "ArgValueAcc": arg_value_acc,
        "ArgAcc": arg_acc,
        "CategoryF1": category_f1,
        "Unique": order_metrics["Unique"],
        "AnyOrder": order_metrics["AnyOrder"],
        "SameOrder": order_metrics["SameOrder"],
        "OrderScore": order_score,
        "ToolCallSuccessRate": tool_success_rate,
        "ExtraToolRate": extra_tool_rate,
        "MissingToolRate": missing_tool_rate,
        "FileBoundaryAcc": file_boundary_acc,
        "GuardrailCompliance": guardrail_acc,
    }
    metrics.update(answer_metrics)
    metrics["ToolUseScore"] = (
        0.30 * metrics["ToolAcc_relaxed"]
        + 0.15 * metrics["InstAcc"]
        + 0.20 * metrics["ArgAcc"]
        + 0.15 * metrics["CategoryF1"]
        + 0.15 * metrics["OrderScore"]
        + 0.05 * metrics["ToolCallSuccessRate"]
    )

    pair_details = [
        {
            "pred_index": match.pred_index,
            "gt_index": match.gt_index,
            "pred_tool": pred_steps_valid[match.pred_index].canonical_tool_name,
            "gt_tool": gt_steps_valid[match.gt_index].canonical_tool_name,
            "pred_group": pred_steps_valid[match.pred_index].group,
            "gt_group": gt_steps_valid[match.gt_index].group,
            "exact_tool_match": match.exact_tool_match,
            "relaxed_tool_match": match.relaxed_tool_match,
            "arg_name_acc": match.arg_name_acc,
            "arg_value_acc": match.arg_value_acc,
            "arg_acc": match.arg_acc,
        }
        for match in matches
    ]

    return {
        "row_id": str(pred_trace_path.parent.name if pred_trace_path.parent == gt_trace_path.parent else pred_trace_path.parent),
        "pred_trace": str(pred_trace_path),
        "gt_trace": str(gt_trace_path),
        "counts": {
            "pred_tool_steps_all": pred_count,
            "pred_tool_steps_valid": valid_pred_count,
            "pred_tool_steps_successful": success_pred_count,
            "gt_tool_steps_all": len(gt_steps_all),
            "gt_tool_steps_valid": gt_count,
            "matched_steps": len(matches),
            "exact_matches": exact_matches,
            "relaxed_matches": relaxed_matches,
            "unmatched_pred_valid_steps": len(unmatched_pred_indices),
            "unmatched_gt_steps": len(unmatched_gt_indices),
        },
        "metrics": metrics,
        "diagnostics": {
            "alignment": pair_details,
            "file_boundary": file_boundary_diag,
            "guardrail": guardrail_diag,
            "answer": answer_diag,
        },
        "final_answers": {
            "pred": pred_trace.final_answer,
            "gt": gt_trace.final_answer,
        },
    }


def _trace_key_from_directory(root: Path, directory: Path) -> str:
    rel_dir = directory.relative_to(root).as_posix()
    return rel_dir if rel_dir != "." else directory.name


def _latest_single_agent_trace(directory: Path) -> Path | None:
    candidates = sorted(
        directory.glob("single_agent_*.json"),
        key=lambda path: (path.stat().st_mtime, path.name),
        reverse=True,
    )
    return candidates[0] if candidates else None


def _preferred_named_trace(directory: Path, pattern: str) -> Path | None:
    candidates = sorted(path for path in directory.glob(pattern) if path.is_file())
    return candidates[0] if candidates else None


def _select_trace_for_directory(directory: Path, *, trace_role: str) -> Path | None:
    if trace_role == "gt":
        return (
            _preferred_named_trace(directory, "row_*_trace.json")
            or _preferred_named_trace(directory, "Main_trace.json")
        )

    if trace_role == "pred":
        return (
            _preferred_named_trace(directory, "Main_trace.json")
            or _latest_single_agent_trace(directory)
        )

    raise ValueError(f"Unsupported trace role: {trace_role}")


def _discover_trace_files(root: Path, *, trace_role: str) -> dict[str, Path]:
    if root.is_file():
        key = root.stem if root.name != "Main_trace.json" else root.parent.name
        return {key: root}

    traces: dict[str, Path] = {}

    candidate_dirs = [root]
    candidate_dirs.extend(path for path in sorted(root.rglob("*")) if path.is_dir())
    for directory in candidate_dirs:
        key = _trace_key_from_directory(root, directory)
        trace_path = _select_trace_for_directory(directory, trace_role=trace_role)
        if trace_path is not None:
            traces[key] = trace_path

    return traces


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {}
    metric_names = sorted(rows[0]["metrics"].keys())
    return {
        metric_name: _mean((row["metrics"][metric_name] for row in rows), default=0.0)
        for metric_name in metric_names
    }


def _count_format_followed_answers(rows: list[dict[str, Any]]) -> int:
    return sum(
        1
        for row in rows
        if row.get("diagnostics", {}).get("answer", {}).get("pred_answer_format_followed")
    )


def _collect_gt_answer_issues(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    issues: dict[str, list[str]] = {}
    for row in rows:
        row_issues = row.get("diagnostics", {}).get("answer", {}).get("gt_answer_issues")
        if row_issues:
            issues[row["row_id"]] = list(row_issues)
    return issues


def _summarize_answer_fields(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool field-level answer outcomes so abstention is visible next to Hit@tol.

    Fields are counted over numeric ground-truth fields only. ``AnswerRate`` is the
    share with a numeric prediction; ``Hit@tol_given_answered`` is the hit rate among
    those, i.e. accuracy separated from willingness/ability to produce a number.
    """
    labels: Counter[str] = Counter()
    hits_when_answered = 0.0
    for row in rows:
        for field in row.get("diagnostics", {}).get("answer", {}).get("field_scores", []):
            if _coerce_optional_float(field.get("gt_value")) is None:
                continue
            labels[field["comparison"]] += 1
            if field["comparison"] == "numeric":
                hits_when_answered += field["Hit@tol"]
    answered = labels["numeric"]
    total = sum(labels.values())
    return {
        "numeric_gt_fields": total,
        "answered_numeric_fields": answered,
        "null_fields": labels["numeric_pred_null"],
        "unparseable_fields": labels["numeric_pred_unparseable"],
        "missing_fields": labels["missing"],
        "AnswerRate": answered / total if total else 0.0,
        "Hit@tol_given_answered": hits_when_answered / answered if answered else None,
    }


def evaluate_paths(pred_root: Path, gt_root: Path, mapping_path: Path) -> dict[str, Any]:
    pred_traces = _discover_trace_files(pred_root, trace_role="pred")
    gt_traces = _discover_trace_files(gt_root, trace_role="gt")

    shared_keys = sorted(set(pred_traces) & set(gt_traces))
    pred_only = sorted(set(pred_traces) - set(gt_traces))
    gt_only = sorted(set(gt_traces) - set(pred_traces))

    rows = [
        evaluate_trace_pair(pred_traces[key], gt_traces[key], mapping_path=mapping_path)
        for key in shared_keys
    ]
    format_followed_answers = _count_format_followed_answers(rows)
    gt_answer_issues = _collect_gt_answer_issues(rows)

    return {
        "mapping_path": str(mapping_path),
        "counts": {
            "paired_rows": len(shared_keys),
            "pred_only_rows": len(pred_only),
            "gt_only_rows": len(gt_only),
            "answer_format_followed_rows": format_followed_answers,
            "answer_format_failed_rows": len(rows) - format_followed_answers,
            "gt_answer_issue_rows": len(gt_answer_issues),
        },
        "pred_only": pred_only,
        "gt_only": gt_only,
        "gt_answer_issues": gt_answer_issues,
        "answer_diagnostics": _summarize_answer_fields(rows),
        "aggregate_metrics": _aggregate_rows(rows),
        "rows": rows,
    }


__all__ = [
    "evaluate_paths",
    "evaluate_trace_pair",
    "load_tool_mapping",
]
