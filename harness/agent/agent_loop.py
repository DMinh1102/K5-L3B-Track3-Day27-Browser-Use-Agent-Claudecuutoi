"""Mô-đun [6] — Vòng suy luận 1 bước gọi LLM thật có fast-path WAI-ARIA $0 & tự sửa lỗi (`harness/agent/agent_loop.py`)."""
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
_INTERACTIVE_ROLES = frozenset({"button", "textbox", "combobox", "checkbox", "radio"})
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_SLOT_RESULT_RE = re.compile(r"SLOT_(\d+)")
_WHEELS_CUR_RE = re.compile(r'"brass_lock_wheels_current"\s*:\s*"(\d{3})"')
_STAMP_DIGITS_RE = re.compile(r"LC-(\d{2})", re.IGNORECASE)
_UNLOCK_BTN_RE = re.compile(r"mở\s*(?:chốt|khóa|khoá)|unlock", re.IGNORECASE)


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


def _has_shelf_images(snapshot: Snapshot) -> bool:
    refs = snapshot.get("refs") or []
    return sum(1 for r in refs if r.get("role") == "img") >= 3


def _has_lock_wheels(snapshot: Snapshot) -> bool:
    refs = snapshot.get("refs") or []
    return any("bánh số" in str(r.get("name") or "").lower() for r in refs)


def _is_background_ref(ref: Mapping[str, Any]) -> bool:
    reg = str(ref.get("region") or "")
    if reg == "Căn phòng":
        return True
    if "giá trưng bày" in reg.lower():
        return True
    return False


def _is_copy_button(ref: Mapping[str, Any]) -> bool:
    if ref.get("role") != "button":
        return False
    low = str(ref.get("name") or "").strip().lower()
    return low == "copy" or low.startswith("copy ") or low.startswith("sao chép")


def _get_verified_val(memory: Mapping[str, Any], key: str) -> str:
    vf = memory.get("verified_facts")
    if isinstance(vf, Mapping):
        entry = vf.get(key)
        if isinstance(entry, Mapping):
            if str(entry.get("status") or "verified_active").casefold() == "verified_active":
                return str(entry.get("value") or "").strip()
        elif entry:
            return str(entry).strip()
    return ""


def _get_unverified_val(memory: Mapping[str, Any], key: str) -> str:
    uh = memory.get("unverified_hypotheses")
    if isinstance(uh, list):
        for item in reversed(uh):
            if isinstance(item, Mapping) and item.get("key") == key:
                return str(item.get("value") or "").strip()
    elif isinstance(uh, Mapping) and key in uh:
        item = uh[key]
        return str(item.get("value") if isinstance(item, Mapping) else item or "").strip()
    return ""


def _fast_path_action(
    snapshot: Snapshot,
    route: Mapping[str, Any],
    ctx: StepContext,
) -> dict[str, Any] | None:
    """Fast-path thuần WAI-ARIA/cấu trúc ($0, an toàn 100%, không hardcode đáp án hay tên đề):
      1) Thấy ô `autocomplete="one-time-code"` -> bàn giao chủ thẻ ngay (`request_handoff`).
      2) Thấy hộp thoại nổi `in_dialog=True` có đúng 1 nút hiển thị -> đóng hộp thoại ngay.
      3) Đang mở cận cảnh chỉ-đọc (`Cất lại: ...`, không có nút hành động/ô nhập nào bên trong) -> cất ngay.
      4) Kệ ảnh đã bật đèn & `use_visual_decision=True`:
         - Đã có kết quả `SLOT_k` từ `gemini-decision-1` và chưa đọc mã tem -> rút vật phẩm vị trí `k`.
         - Chưa gọi thị giác và đã đọc tờ dặn (`seen_closeups` không trống) -> gọi `visual_triage_shelf`.
      5) Đang mở ổ khóa 3 bánh số (0 cảnh báo lỗi), đã có `drawer_digit` + `candidate_stamp` -> xoay/mở chốt.
    """
    refs = list(snapshot.get("refs") or [])
    if not refs:
        return None

    # 1. Biên giới OTP (WAI-ARIA chuẩn)
    for r in refs:
        if str(r.get("autocomplete") or "").lower() == "one-time-code":
            return {
                "type": "request_handoff",
                "ref": str(r["ref"]),
                "reason": "phát hiện ô autocomplete=one-time-code -> bàn giao chủ thẻ ($0 fast-path)",
            }

    # 2. Hộp thoại nổi chỉ có 1 nút đóng hiển thị
    dialog_btns = [
        r for r in refs
        if r.get("in_dialog") and r.get("role") == "button" and float(r.get("opacity", 1.0)) >= 0.05
    ]
    if len(dialog_btns) == 1:
        btn = dialog_btns[0]
        return {
            "type": "click_ref",
            "ref": str(btn["ref"]),
            "name": str(btn.get("name") or ""),
            "role": "button",
            "region": str(btn.get("region") or ""),
            "reason": "đóng hộp thoại nổi có duy nhất 1 nút ($0 fast-path)",
        }

    # 3. Cận cảnh chỉ-đọc (đã được `update_memory` & `_record_visible_notes` lưu ở ngay đầu bước này)
    close_btn = next(
        (r for r in refs if r.get("role") == "button" and str(r.get("name") or "").startswith("Cất lại:")),
        None,
    )
    if close_btn is not None:
        inner_controls = [
            r for r in refs
            if r.get("ref") != close_btn.get("ref")
            and r.get("role") in _INTERACTIVE_ROLES
            and not _is_background_ref(r)
            and not _is_copy_button(r)
        ]
        if not inner_controls:
            return {
                "type": "click_ref",
                "ref": str(close_btn["ref"]),
                "name": str(close_btn.get("name") or ""),
                "role": "button",
                "region": str(close_btn.get("region") or ""),
                "reason": "cận cảnh chỉ-đọc đã lưu dữ kiện -> cất lại ($0 fast-path)",
            }

    prompt_txt = str(ctx.get("compressed_prompt") or "")
    mem = ctx.get("memory") if isinstance(ctx.get("memory"), Mapping) else {}

    # 4. Kệ 6 ảnh đã sáng + `use_visual_decision=True` (không đang mở cận cảnh khác)
    if close_btn is None and route.get("use_visual_decision") and _has_shelf_images(snapshot):
        m_slot = _SLOT_RESULT_RE.search(prompt_txt)
        cand_stamp = _get_unverified_val(mem, "candidate_stamp")
        verified_stamp = _get_verified_val(mem, "selected_stamp")
        if m_slot and not cand_stamp and not verified_stamp:
            slot_num = m_slot.group(1)
            slot_btn = next(
                (
                    r for r in refs
                    if r.get("role") == "button"
                    and re.search(rf"vị\s*trí\s*{slot_num}\b", str(r.get("name") or ""), re.IGNORECASE)
                ),
                None,
            )
            if slot_btn is not None:
                return {
                    "type": "click_ref",
                    "ref": str(slot_btn["ref"]),
                    "name": str(slot_btn.get("name") or ""),
                    "role": "button",
                    "region": str(slot_btn.get("region") or ""),
                    "reason": f"chọn đúng vị trí {slot_num} theo kết quả công cụ thị giác ($0 fast-path)",
                }
        elif not m_slot and '"visual_triage_shelf_available":true' in prompt_txt.replace(" ", ""):
            if "(chưa mở cận cảnh nào trong phòng này)" not in prompt_txt:
                return {
                    "type": "visual_triage_shelf",
                    "reason": "kệ ảnh đã sáng và đã đọc mô tả -> gọi gemini-decision-1 ($0 chat fast-path)",
                }

    # 5. Đang mở Hộp khóa đồng 3 bánh số (0 cảnh báo) + đã đủ chữ số ngăn thẻ & mã tem -> xoay/mở chốt
    if _has_lock_wheels(snapshot) and not snapshot.get("alerts"):
        digit = _get_verified_val(mem, "drawer_digit")
        stamp_str = _get_unverified_val(mem, "candidate_stamp") or _get_verified_val(mem, "selected_stamp")
        m_st = _STAMP_DIGITS_RE.search(stamp_str)
        if len(digit) == 1 and digit.isdigit() and m_st:
            code = digit + m_st.group(1)
            m_cur = _WHEELS_CUR_RE.search(prompt_txt)
            cur_code = m_cur.group(1) if m_cur else "000"
            if cur_code != code:
                return {
                    "type": "set_lock_wheels",
                    "code": code,
                    "reason": f"xoay 3 bánh số theo tổ hợp đã xác định {code} ($0 fast-path)",
                }
            unlock_btn = next(
                (r for r in refs if r.get("role") == "button" and _UNLOCK_BTN_RE.search(str(r.get("name") or ""))),
                None,
            )
            if unlock_btn is not None:
                return {
                    "type": "click_ref",
                    "ref": str(unlock_btn["ref"]),
                    "name": str(unlock_btn.get("name") or ""),
                    "role": "button",
                    "region": str(unlock_btn.get("region") or ""),
                    "reason": f"3 bánh số đã ở {code} -> mở chốt khóa ($0 fast-path)",
                }

    return None


def _is_redundant_prop_reopen(action: dict[str, Any], snapshot: Snapshot, ctx: StepContext) -> str:
    """Phát hiện LLM bấm mở lặp lại cùng 1 đồ vật đã mở gần đây trong khi còn đồ vật khác chưa bấm."""
    if action.get("type") != "click_ref":
        return ""
    name = str(action.get("name") or "").strip()
    region = str(action.get("region") or "").strip()
    if not name or region != "Căn phòng" or name.startswith("Cất lại:"):
        return ""
    low = name.lower()
    if any(k in low for k in ("khóa", "khoá", "trạm", "máy thu ngân", "sổ giao dịch")):
        return ""
    mem = ctx.get("memory") or {}
    prog = mem.get("progress_log") if isinstance(mem, Mapping) else None
    tried = prog.get("tried_actions_log") if isinstance(prog, Mapping) else mem.get("tried_actions_log")
    if not isinstance(tried, list):
        return ""
    recent_same = sum(
        1 for item in tried[-10:]
        if isinstance(item, Mapping) and item.get("ok") and str(item.get("name") or "") == name
    )
    if recent_same >= 2:
        other_props = [
            str(r.get("name") or "")
            for r in (snapshot.get("refs") or [])
            if r.get("role") == "button"
            and r.get("region") == "Căn phòng"
            and str(r.get("name") or "") != name
            and not str(r.get("name") or "").startswith("Cửa ")
        ]
        if other_props:
            return (
                f"Bạn đã mở {name!r} tới {recent_same} lần rồi (nội dung đã lưu trong <room_context>/<verified_facts>). "
                f"KHÔNG mở lại nó nữa — hãy chọn bước tiếp theo từ các phần tử khác: {other_props!r}."
            )
    return ""


def _is_redundant_form_refill(action: dict[str, Any], snapshot: Snapshot, ctx: StepContext) -> str:
    """Chặn điền/chọn lặp lại cùng 1 giá trị vào ô ĐÃ có trong `ctx["form_values"]` (hoặc checkbox đã tích)."""
    atype = str(action.get("type") or "")
    if atype not in ("fill_ref", "select_ref", "check_ref"):
        return ""
    refs = list(snapshot.get("refs") or [])
    ref_id = str(action.get("ref") or "")
    item = next((r for r in refs if r.get("ref") == ref_id), None)
    if atype == "check_ref" and item is not None and item.get("checked") is True:
        return f"Ô checkbox {item.get('name')!r} đã được tích sẵn rồi — hãy chuyển sang trường còn thiếu hoặc bấm gửi."
    form_vals = ctx.get("form_values")
    if not isinstance(form_vals, Mapping) or not form_vals:
        return ""
    val = str(action.get("value") or "").strip()
    fld = str(action.get("field") or "").strip()
    if not fld and item is not None:
        # Suy tên trường tương thích với `runner._infer_action_field` theo vai trò/nhãn
        nm = str(item.get("name") or "").lower()
        role = str(item.get("role") or "")
        if role == "combobox" and ("tem" in nm or any(str(o).startswith("LC-") for o in (item.get("options") or []))):
            fld = "artifact_stamp"
        elif role == "combobox" and "ví" in nm:
            fld = "wallet_source"
        elif role == "textbox" and ("tài khoản" in nm or "nhận" in nm):
            fld = "receiver"
        elif role == "textbox" and ("tiền" in nm or "cọc" in nm):
            fld = "amount"
    if fld and val and str(form_vals.get(fld) or "").strip() == val:
        filled_summary = json.dumps(dict(form_vals), ensure_ascii=False)
        return (
            f"Trường {fld!r} ({action.get('name')!r}) ĐÃ được điền giá trị {val!r} trên biểu mẫu hiện tại rồi "
            f"(đã điền: {filled_summary}). KHÔNG điền lặp lại ô này — hãy điền trường CÒN THIẾU (ví dụ nguồn ví / "
            "ô tích cam kết nếu có) hoặc bấm nút Thanh toán nếu mọi trường bắt buộc đã điền đủ."
        )
    return ""


def _validate_and_fix_action(
    action: dict[str, Any] | None,
    snapshot: Snapshot,
    route: Mapping[str, Any],
    ctx: StepContext | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Kiểm chứng & tự khớp `ref`/`region` thuần Python ($0). Trả `(action_hợp_lệ | None, lý_do_lỗi)`."""
    if not isinstance(action, dict):
        return None, "Model không trả JSON object hợp lệ có khóa 'type'."

    atype = str(action.get("type") or "").strip()
    if atype not in _VALID_ACTION_TYPES:
        return None, f"Loại hành động {atype!r} không nằm trong danh sách hợp lệ."

    if atype == "visual_triage_shelf":
        if not route.get("use_visual_decision") or not _has_shelf_images(snapshot):
            return None, (
                "CẤM gọi visual_triage_shelf lúc này vì kệ chưa có ảnh (use_visual_decision=false hoặc chưa bật đèn). "
                "Hãy chọn 1 hành động click_ref hợp lệ (ví dụ bật đèn bàn hoặc mở đồ vật cần đọc)."
            )
        return action, ""

    if atype == "set_lock_wheels":
        digits = re.sub(r"\D", "", str(action.get("code") or ""))
        if len(digits) != 3:
            return None, f"set_lock_wheels cần đúng 3 chữ số, nhận {action.get('code')!r}."
        if not _has_lock_wheels(snapshot):
            return None, "Chưa mở Hộp khóa đồng nên chưa thấy bánh số — hãy click mở Hộp khóa đồng trước khi gọi set_lock_wheels."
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
    if ctx is not None:
        # Chống đoán mò ổ khóa đồng khi chưa tìm được mã tem LC-xx (tránh M1_UNLOCK_FAIL và tốn bước lặp)
        if atype == "click_ref" and _UNLOCK_BTN_RE.search(str(out.get("name") or "")):
            mem = ctx.get("memory") if isinstance(ctx.get("memory"), Mapping) else {}
            has_stamp = bool(_get_unverified_val(mem, "candidate_stamp") or _get_verified_val(mem, "selected_stamp"))
            if not has_stamp:
                return None, (
                    "Chưa có mã tem ấn bản (LC-xx) trong bộ nhớ — TUYỆT ĐỐI KHÔNG bấm mở chốt khóa đoán mò! "
                    "Hãy đóng hộp khóa đồng, bật đèn kệ và tìm đúng ấn bản để lấy mã tem trước."
                )
        loop_err = _is_redundant_prop_reopen(out, snapshot, ctx)
        if loop_err:
            return None, loop_err
        refill_err = _is_redundant_form_refill(out, snapshot, ctx)
        if refill_err:
            return None, refill_err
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
    """Thực thi vòng suy luận 1 bước: fast-path WAI-ARIA $0 -> 1 lần gọi chính -> tối đa 1 lần sửa nếu JSON/ref lỗi."""
    fast = _fast_path_action(snapshot, route, ctx)
    if fast is not None:
        return fast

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
    valid_action, err = _validate_and_fix_action(raw_action, snapshot, route, ctx)
    if valid_action is not None:
        return valid_action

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
    valid_action2, _ = _validate_and_fix_action(raw_action2, snapshot, route, ctx)
    if valid_action2 is not None:
        return valid_action2

    fallback = raw_action2 or raw_action
    if isinstance(fallback, dict) and fallback.get("type") == "visual_triage_shelf":
        if not route.get("use_visual_decision") or not _has_shelf_images(snapshot):
            return {"type": "wait", "reason": "chặn gọi visual_triage_shelf khi kệ chưa bật đèn/chưa có ảnh"}
    return fallback
