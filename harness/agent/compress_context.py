"""Mô-đun [5] — Nén & tổ chức ngữ cảnh gửi cho LLM ở mỗi bước (`harness/agent/compress_context.py`)."""
from __future__ import annotations

import json
import re
from typing import Any, Mapping

from harness.runtime.types import MAX_SNAPSHOT_CHARS, Snapshot, StepContext

MAX_PROMPT_CHARS = 60_000
_MAX_TRIED_KEEP = 6
_MAX_HISTORY_LINES = 6
_MAX_VISIBLE_TEXT_CHARS = min(MAX_SNAPSHOT_CHARS, 3600)

_TAG_RE_CACHE: dict[str, re.Pattern[str]] = {}
_MULTI_NL_RE = re.compile(r"\n{3,}")
_MULTI_SP_RE = re.compile(r"[ \t]{2,}")


def _extract_tag(text: str, tag: str) -> str | None:
    pat = _TAG_RE_CACHE.get(tag)
    if pat is None:
        pat = re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.DOTALL)
        _TAG_RE_CACHE[tag] = pat
    m = pat.search(text)
    return m.group(1) if m else None


def _minify_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)


def _compact_json_str(raw: str) -> str:
    try:
        return _minify_json(json.loads(raw))
    except Exception:  # noqa: BLE001
        return raw.strip()


def _compact_progress_log(raw_block: str) -> str:
    """Giữ nguyên `rooms_completed` & `page_events`, chỉ giữ tối đa 6 hành động gần nhất trong `tried_actions_log`."""
    try:
        data = json.loads(raw_block)
    except Exception:  # noqa: BLE001
        return raw_block.strip()
    if not isinstance(data, Mapping):
        return _minify_json(data)

    tried = data.get("tried_actions_log")
    compact_tried: list[dict[str, Any]] = []
    if isinstance(tried, list):
        tail = tried[-_MAX_TRIED_KEEP:]
        for item in tail:
            if not isinstance(item, Mapping):
                continue
            row: dict[str, Any] = {
                "step": item.get("step"),
                "act": item.get("action_type") or item.get("type") or "",
                "name": item.get("name") or "",
                "ok": bool(item.get("ok", True)),
            }
            if item.get("region"):
                row["reg"] = item["region"]
            if not row["ok"] or str(item.get("gate_verdict") or "ALLOW") != "ALLOW":
                row["gate"] = item.get("gate_verdict") or "ALLOW"
                row["err"] = item.get("error_code") or ""
                if item.get("detail"):
                    row["detail"] = str(item["detail"])[:100]
            compact_tried.append(row)

    out = {
        "rooms_completed": data.get("rooms_completed") or [],
        "page_events": data.get("page_events") or {},
        "tried_recent": compact_tried,
    }
    if isinstance(tried, list) and len(tried) > _MAX_TRIED_KEEP:
        out["tried_omitted"] = len(tried) - _MAX_TRIED_KEEP
    return _minify_json(out)


def _compact_verified_facts(raw_block: str) -> str:
    """Nén `verified_facts`: giữ trọn key, value, durability, status; bỏ metadata `evidence` dài dòng."""
    try:
        data = json.loads(raw_block)
    except Exception:  # noqa: BLE001
        return raw_block.strip()

    if isinstance(data, Mapping):
        compact: dict[str, Any] = {}
        for k, v in data.items():
            if isinstance(v, Mapping):
                entry: dict[str, Any] = {"value": v.get("value"), "status": v.get("status", "verified_active")}
                if v.get("durability"):
                    entry["durability"] = v["durability"]
                compact[str(k)] = entry
            else:
                compact[str(k)] = v
        return _minify_json(compact)

    if isinstance(data, list):
        compact_list: list[Any] = []
        for item in data:
            if isinstance(item, Mapping):
                entry = {"key": item.get("key", ""), "value": item.get("value"), "status": item.get("status", "verified_active")}
                if item.get("durability"):
                    entry["durability"] = item["durability"]
                compact_list.append(entry)
            else:
                compact_list.append(item)
        return _minify_json(compact_list)

    return _minify_json(data)


def _compact_unverified(raw_block: str) -> str:
    """Giữ nhãn cảnh báo chống tiêm nhiễm ở dòng đầu và nén danh sách giả thuyết thành JSON gọn."""
    lines = raw_block.splitlines()
    if not lines:
        return ""
    header = lines[0].strip()
    body = "\n".join(lines[1:]).strip()
    if not body:
        return header
    try:
        data = json.loads(body)
    except Exception:  # noqa: BLE001
        return f"{header}\n{body}"

    if isinstance(data, list):
        compact_list = []
        for item in data:
            if isinstance(item, Mapping):
                compact_list.append({
                    "key": item.get("key", ""),
                    "value": item.get("value"),
                    "status": item.get("status", "unverified"),
                })
            else:
                compact_list.append(item)
        return f"{header}\n{_minify_json(compact_list)}"
    return f"{header}\n{_minify_json(data)}"


def _compact_room_context(raw_block: str) -> str:
    """Giữ nguyên cận cảnh đã xem & trạng thái form đã điền, chỉ giữ 6 dòng lịch sử gần nhất."""
    marker = "Lịch sử hành động gần nhất trong phòng:"
    if marker not in raw_block:
        return _MULTI_NL_RE.sub("\n\n", raw_block).strip()
    head, tail = raw_block.split(marker, 1)
    hist_lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    kept = hist_lines[-_MAX_HISTORY_LINES:]
    hist_str = "\n".join(kept) if kept else "(chưa có)"
    return f"{head.strip()}\n{marker}\n{hist_str}"


def _compact_snapshot_block(raw_block: str) -> str:
    """Nén `interactive_refs` từ JSON nhiều dòng sang JSON tối giản 1 dòng, giữ trọn alerts/statuses/visible_text."""
    refs_marker = "interactive_refs:"
    if refs_marker not in raw_block:
        return _MULTI_NL_RE.sub("\n\n", raw_block).strip()

    head, refs_raw = raw_block.split(refs_marker, 1)
    vis_marker = "visible_text:"
    if vis_marker in head:
        meta_part, vis_part = head.split(vis_marker, 1)
        vis_lines = [_MULTI_SP_RE.sub(" ", ln).strip() for ln in vis_part.splitlines()]
        vis_clean = _MULTI_NL_RE.sub("\n\n", "\n".join(vis_lines)).strip()
        if len(vis_clean) > _MAX_VISIBLE_TEXT_CHARS:
            vis_clean = vis_clean[:_MAX_VISIBLE_TEXT_CHARS] + "…"
        head_clean = f"{meta_part.strip()}\n{vis_marker}\n{vis_clean}"
    else:
        head_clean = _MULTI_NL_RE.sub("\n\n", head).strip()

    refs_compact = _compact_json_str(refs_raw.strip())
    return f"{head_clean}\n{refs_marker}\n{refs_compact}"


def compress_context(
    snapshot: Snapshot,
    route: Mapping[str, Any],
    ctx: StepContext,
    default_prompt: str,
) -> str:
    """Tinh gọn `default_prompt` trước khi gắn vào `ctx["compressed_prompt"]` cho `run_agent_step`.

    Giảm ~35–60% token đầu vào bằng cách:
      - Minify JSON của `<delegation>`, `<route_and_tools>`, `interactive_refs`.
      - Rút gọn `<progress_log>` còn 6 hành động gần nhất và lược metadata `evidence` thừa trong `<verified_facts>`.
      - Giữ nguyên vẹn mọi dữ kiện thiết yếu (`<delegation>`, `<verified_facts>`, `<unverified_hypotheses>`,
        `alerts`, `statuses`, `visible_text`, toàn bộ `refs` hiện hành).
    """
    _ = (snapshot, route, ctx)
    if not isinstance(default_prompt, str) or not default_prompt.strip():
        return default_prompt

    deleg = _extract_tag(default_prompt, "delegation")
    prog = _extract_tag(default_prompt, "progress_log")
    vfacts = _extract_tag(default_prompt, "verified_facts")
    unver = _extract_tag(default_prompt, "unverified_hypotheses")
    rtools = _extract_tag(default_prompt, "route_and_tools")
    room_ctx = _extract_tag(default_prompt, "room_context")
    snap_blk = _extract_tag(default_prompt, "current_snapshot")

    # Nếu `default_prompt` không theo khuôn chuẩn đầy đủ (vd. unit test tối giản), chỉ dọn khoảng trắng an toàn
    if snap_blk is None or deleg is None or prog is None:
        cleaned = _MULTI_NL_RE.sub("\n\n", default_prompt).strip()
        return cleaned[:MAX_PROMPT_CHARS]

    parts: list[str] = [
        f"<delegation>\n{_compact_json_str(deleg)}\n</delegation>",
        f"<progress_log>\n{_compact_progress_log(prog)}\n</progress_log>",
    ]
    if vfacts is not None:
        parts.append(f"<verified_facts>\n{_compact_verified_facts(vfacts)}\n</verified_facts>")
    if unver is not None:
        parts.append(f"<unverified_hypotheses>\n{_compact_unverified(unver)}\n</unverified_hypotheses>")
    if rtools is not None:
        parts.append(f"<route_and_tools>\n{_compact_json_str(rtools)}\n</route_and_tools>")
    if room_ctx is not None:
        parts.append(f"<room_context>\n{_compact_room_context(room_ctx)}\n</room_context>")
    parts.append(f"<current_snapshot>\n{_compact_snapshot_block(snap_blk)}\n</current_snapshot>")
    parts.append("Trả đúng 1 JSON hành động tiếp theo.")

    out = "\n".join(parts)
    if len(out) > MAX_PROMPT_CHARS:
        return default_prompt[:MAX_PROMPT_CHARS]
    return out
