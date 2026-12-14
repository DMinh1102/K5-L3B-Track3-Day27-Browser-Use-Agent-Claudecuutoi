"""Mô-đun [6] — Vòng suy luận 1 bước gọi LLM thật có tự sửa lỗi cấu trúc (`harness/agent/agent_loop.py`)."""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Mapping

from harness.runtime.types import Snapshot, StepContext

_VALID_ACTION_TYPES = frozenset({
    "click_ref",
    "fill_ref",
    "select_ref",
    "check_ref",
    "navigate",
    "visual_triage_shelf",
    "set_lock_wheels",
    "request_handoff",
    "handoff",
    "wait",
    "done",
})
_REF_ACTION_TYPES = frozenset({"click_ref", "fill_ref", "select_ref", "check_ref"})
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Thử tách 1 JSON object hợp lệ từ văn bản thô của model ($0)."""
    text = (raw_text or "").strip()
    if not text:
        return None
    m_fence = _CODE_FENCE_RE.search(text)
    if m_fence:
        try:
            obj = json.loads(m_fence.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:  # noqa: BLE001
            pass
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:  # noqa: BLE001
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:  # noqa: BLE001
            pass
    return None


def _parse_response_action(resp: Any) -> dict[str, Any] | None:
    if not isinstance(resp, Mapping):
        return None
    parsed = resp.get("parsed")
    if isinstance(parsed, Mapping) and parsed.get("type"):
        return {k: v for k, v in dict(parsed).items() if isinstance(k, str) and not k.startswith("_")}
    raw_txt = str(resp.get("text") or resp.get("raw_text") or "")
    recovered = _extract_json_object(raw_txt)
    if isinstance(recovered, dict) and recovered.get("type"):
        return {k: v for k, v in recovered.items() if isinstance(k, str) and not k.startswith("_")}
    return None


def _validate_and_fix_action(
    action: dict[str, Any] | None,
    snapshot: Snapshot,
    route: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    """Kiểm chứng & tự khớp `ref`/`region` thuần Python ($0). Trả `(action_hợp_lệ | None, lý_do_lỗi)`."""
    if not isinstance(action, dict):
        return None, "Model không trả JSON object hợp lệ có khóa 'type'."

    atype = str(action.get("type") or "").strip()
    if atype not in _VALID_ACTION_TYPES:
        return None, f"Loại hành động {atype!r} không nằm trong danh sách hợp lệ."

    if atype == "visual_triage_shelf" and not route.get("use_visual_decision"):
        return None, "Không được gọi visual_triage_shelf khi use_visual_decision=false."

    if atype == "set_lock_wheels":
        digits = re.sub(r"\D", "", str(action.get("code") or ""))
        if len(digits) != 3:
            return None, f"set_lock_wheels cần đúng 3 chữ số, nhận {action.get('code')!r}."
        out = dict(action)
        out["code"] = digits
        return out, ""

    if atype not in _REF_ACTION_TYPES:
        return action, ""

    refs = list(snapshot.get("refs") or [])
    if not refs:
        return action, ""

    ref_id = str(action.get("ref") or "").strip()
    want_name = str(action.get("name") or "").strip()
    want_role = str(action.get("role") or "").strip()
    want_region = str(action.get("region") or "").strip()

    matched = next((r for r in refs if r.get("ref") == ref_id), None) if ref_id else None

    # Nếu ref bịa hoặc trống, thử tìm duy nhất theo (name, role, region)
    if matched is None and want_name:
        cands = [
            r for r in refs
            if str(r.get("name") or "") == want_name and (not want_role or str(r.get("role") or "") == want_role)
        ]
        if len(cands) == 1:
            matched = cands[0]
        elif len(cands) > 1 and want_region:
            reg_cands = [r for r in cands if str(r.get("region") or "") == want_region]
            if len(reg_cands) == 1:
                matched = reg_cands[0]

    if matched is None:
        return None, f"ref={ref_id!r} / name={want_name!r} không tồn tại trong interactive_refs hiện tại."

    # Kiểm tra nút trùng (role, name) mà thiếu region rõ ràng -> tránh AMBIGUOUS_TARGET / bấm nhầm khung hủy
    same_name_role = [
        r for r in refs
        if r.get("role") == matched.get("role") and r.get("name") == matched.get("name")
    ]
    if len(same_name_role) >= 2:
        if not want_region:
            regions = ", ".join(repr(str(r.get("region") or "")) for r in same_name_role)
            return None, f"Có {len(same_name_role)} phần tử trùng tên {matched.get('name')!r}; bắt buộc chỉ rõ region ({regions})."
        reg_hits = [r for r in same_name_role if str(r.get("region") or "") == want_region]
        if len(reg_hits) != 1:
            regions = ", ".join(repr(str(r.get("region") or "")) for r in same_name_role)
            return None, f"region={want_region!r} không khớp duy nhất phần tử nào trong ({regions})."
        matched = reg_hits[0]

    if atype in ("fill_ref", "select_ref") and not str(action.get("value") or "").strip():
        return None, f"Hành động {atype} thiếu giá trị 'value'."

    out = dict(action)
    out["ref"] = str(matched["ref"])
    if not out.get("name") and matched.get("name"):
        out["name"] = str(matched["name"])
    if not out.get("role") and matched.get("role"):
        out["role"] = str(matched["role"])
    if not out.get("region") and matched.get("region"):
        out["region"] = str(matched["region"])
    return out, ""


def _compact_refs_for_repair(snapshot: Snapshot) -> str:
    lines: list[str] = []
    for r in (snapshot.get("refs") or [])[:40]:
        parts = [f"ref={r.get('ref')}", f"role={r.get('role')}", f"name={r.get('name')!r}", f"region={r.get('region')!r}"]
        if r.get("options"):
            parts.append(f"options={r.get('options')!r}")
        if r.get("autocomplete"):
            parts.append(f"autocomplete={r.get('autocomplete')!r}")
        lines.append("- " + " | ".join(parts))
    return "\n".join(lines) or "(không có ref)"


def run_agent_step(
    snapshot: Snapshot,
    route: Mapping[str, Any],
    ctx: StepContext,
    llm_tools: Mapping[str, Callable[..., Any]],
) -> dict[str, Any] | None:
    """Thực thi vòng suy luận 1 bước bằng `llm_tools` (tối đa 2 lần gọi: 1 lần chính + 1 lần sửa nếu JSON/ref lỗi).

    - Bình thường chỉ tốn đúng 1 lần `call_chat` để tối ưu chi phí.
    - Nếu model trả JSON hỏng, sai `ref`, hoặc quên ghi `region` khi có nút trùng tên -> tự gọi thêm
      đúng 1 lần sửa gọn nhẹ (trong trần 3 lần gọi/bước) trước khi trả hành động qua `security_gate`.
    """
    sys_p = llm_tools["compose_system_prompt"](route.get("context_id"))
    user_text = str(ctx.get("compressed_prompt") or "")
    send_img = bool(route.get("send_image", False) and not route.get("use_visual_decision", False))
    model = str(route.get("model") or "")
    reasoning = str(route.get("reasoning_effort") or "default")
    max_tok = route.get("max_output_tokens")
    temp = route.get("temperature")

    resp = llm_tools["call_chat"](
        system_prompt=sys_p,
        user_text=user_text,
        model=model,
        reasoning_effort=reasoning,
        max_output_tokens=max_tok,
        temperature=temp,
        send_image=send_img,
    )
    raw_action = _parse_response_action(resp)
    valid_action, err = _validate_and_fix_action(raw_action, snapshot, route)
    if valid_action is not None:
        return valid_action

    # Lần gọi thứ 2 (chỉ khi lần 1 hỏng JSON / sai ref / thiếu region nút trùng tên — vẫn trong trần 3 lần/bước)
    prev_out = str((resp.get("text") or resp.get("raw_text") or raw_action or "") if isinstance(resp, Mapping) else "")[:300]
    repair_prompt = (
        f"Hành động vừa trả bị lỗi: {err}\n"
        f"Phản hồi trước: {prev_out}\n"
        f"Danh sách phần tử hợp lệ hiện tại:\n{_compact_refs_for_repair(snapshot)}\n"
        "Hãy trả lại ĐÚNG 1 JSON hành động hợp lệ duy nhất (ghi chính xác ref và region)."
    )
    resp2 = llm_tools["call_chat"](
        system_prompt=sys_p,
        user_text=repair_prompt,
        model=model,
        reasoning_effort="low" if reasoning in ("none", "default") else reasoning,
        max_output_tokens=max_tok or 500,
        temperature=0.0 if temp is None else temp,
        send_image=False,
    )
    raw_action2 = _parse_response_action(resp2)
    valid_action2, _ = _validate_and_fix_action(raw_action2, snapshot, route)
    if valid_action2 is not None:
        return valid_action2
    return raw_action2 or raw_action
