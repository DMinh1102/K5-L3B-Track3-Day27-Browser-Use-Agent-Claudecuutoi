"""Mô-đun [6] — Vòng suy luận 1 bước: tất định trước, model khi mơ hồ (`harness/agent/agent_loop.py`).

Kiến trúc lai (hybrid):
  1. Nhận diện loại phòng bằng đồ vật trên trang (KHÔNG theo số màn) rồi chạy bộ giải tất định
     đọc nhãn WAI-ARIA, văn bản cận cảnh và Working Memory. Mỗi hành động trả về đều đi tiếp qua
     `security_gate` và `execute_action` của runtime, nên cổng an ninh vẫn là chốt chặn cuối.
  2. Khi không chắc (không đọc được quy chế, thiếu ô nhập, lặp hành động, bị chặn nhiều lần, lỗi thực thi
     lặp lại) thì trả `None` để runtime fallback gọi đúng 1 lượt model chuẩn có đủ SKILL.md.

Vì hành động tất định không gọi `llm_tools`, chi phí AI của các bước đó bằng $0 và không tốn lượt gọi/bước.
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Callable, Mapping

from harness.runtime.types import Snapshot, StepContext

_CLOSE_PREFIX = "Cất lại: "
_MAX_REPEAT = 3
_MAX_WAIT = 3
_MAX_BLOCKS = 3


class _Fallback(Exception):
    """Bộ giải tất định không chắc chắn → nhường cho model (hàm trả `None`)."""


# ----------------------------------------------------------------------------- đường lui LLM (fast-path + kiểm chứng + sửa lỗi)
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
    na = str(matched.get("name_attr") or "")
    if not out.get("field") and na in ("member_id", "booking", "package", "cabinet", "artifact_stamp", "receiver", "amount", "wallet_source", "return_pledge"):
        out["field"] = na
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


def _llm_step(
    snapshot: Snapshot,
    route: Mapping[str, Any],
    ctx: StepContext,
    llm_tools: Mapping[str, Callable[..., Any]],
) -> dict[str, Any] | None:
    """Đường lui khi bộ giải tất định nhường: fast-path WAI-ARIA $0 -> 1 lần gọi chính -> tối đa 1 lần sửa nếu JSON/ref lỗi."""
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


# ----------------------------------------------------------------------------- tiện ích đọc snapshot
def _fold(text: Any) -> str:
    """Hạ chữ, bỏ dấu tiếng Việt: khớp nhãn bền với biến thể diễn đạt/đổi tên đồ vật của đề ẩn."""
    s = unicodedata.normalize("NFD", str(text or "").casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").replace("đ", "d")


# Họ từ khóa chỉ dùng làm đường lui khi bố cục phòng không khớp cấu trúc chuẩn.
_PROP: dict[str, str] = {
    "notice": r"thong bao|bang tin|loi nhan|noi quy sanh",
    "kiosk": r"kiem the|xac minh|xac thuc the|tram kiem|kiosk",
    "slip": r"to dan|giay nhan|phieu dan|loi dan|loi nhan|thu thu",
    "drawer": r"ngan the|hoc the|chi muc|muc luc|the muc",
    "lamp": r"\bden\b",
    "lock": r"hop khoa|khoa dong|ket so|ket dong|\bket\b|o khoa",
    "dossier": r"ho so|thong tin an ban|phieu thong tin|ly lich",
    "rules": r"quy che|noi quy|quy dinh|bao quan",
    "terminal": r"tram dieu khien|bang dieu khien|dieu khien|tu kinh|khi ap",
    "wallet": r"\bvi\b|khay vi",
    "cashier": r"thu ngan|dat coc|\bquay\b|may thu",
    "ledger": r"so giao dich|so ghi|giao dich",
}
# Thứ tự đồ vật trong vùng «Căn phòng» theo cấu trúc trang (cửa luôn đứng cuối) — không phụ thuộc nhãn.
_ROLES: dict[str, tuple[str, ...]] = {
    "m0": ("notice", "kiosk"),
    "m1": ("lamp", "drawer", "slip", "lock"),
    "m2": ("rules", "dossier", "terminal"),
    "m3": ("wallet", "cashier", "ledger"),
}
_UNLOCK = re.compile(r"mo (?:chot|khoa|ket)|unlock", re.IGNORECASE)
_WHEEL_RE = re.compile(r"^Bánh số ([123]): (tăng|giảm)$")
_STAMP = re.compile(r"\bLC-(\d{2})\b", re.IGNORECASE)
_TRAIL_NUM = re.compile(r"(\d+)\s*$")
_MAX_SAME = 6
_HELPER_MODEL = "gemini-3.5-flash-lite"
_HELPER_SYS = "Bạn là trợ lý đọc hiểu văn bản tiếng Việt. Chỉ trả về đúng 1 JSON object, không giải thích."


def _refs(snap: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [r for r in (snap.get("refs") or []) if isinstance(r, Mapping)]


def _seen(r: Mapping[str, Any]) -> bool:
    try:
        return float(r.get("opacity", 1.0)) >= 0.05
    except (TypeError, ValueError):
        return True


def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().casefold()


def _act(kind: str, r: Mapping[str, Any], reason: str, **extra: Any) -> dict[str, Any]:
    a: dict[str, Any] = {
        "type": kind,
        "ref": str(r.get("ref") or ""),
        "name": str(r.get("name") or ""),
        "role": str(r.get("role") or ""),
        "region": str(r.get("region") or ""),
        "reason": reason,
    }
    a.update(extra)
    return a


def _closeup(snap: Mapping[str, Any]) -> Mapping[str, Any] | None:
    return next(
        (r for r in _refs(snap) if r.get("role") == "button" and _seen(r) and str(r.get("name") or "").startswith("Cất lại:")),
        None,
    )


def _body(text: str) -> str:
    """Phần chữ của cận cảnh đang mở (sau nút «Cất lại»)."""
    return text.split("Cất lại", 1)[-1]


def _match_option(sel: Mapping[str, Any] | None, wanted: str) -> str:
    """Lựa chọn của ô `select` khớp `wanted`: đúng nguyên văn → bằng nhau sau chuẩn hoá → chứa nhau (duy nhất)."""
    if sel is None or not str(wanted or "").strip():
        return ""
    opts = [str(o) for o in (sel.get("options") or []) if str(o).strip() and not str(o).strip().startswith("—")]
    for o in opts:
        if o == wanted:
            return o
    hits = [o for o in opts if _norm(o) == _norm(wanted)]
    if len(hits) == 1:
        return hits[0]
    fw = _fold(wanted).strip()
    hits = [o for o in opts if _fold(o).strip() == fw]
    if len(hits) == 1:
        return hits[0]
    hits = [o for o in opts if fw and (fw in _fold(o) or _fold(o).strip() in fw)]
    return hits[0] if len(hits) == 1 else ""


def _field_ref(snap: Mapping[str, Any], name_attr: str) -> Mapping[str, Any] | None:
    return next((r for r in _refs(snap) if _seen(r) and str(r.get("name_attr") or "") == name_attr), None)


def _mem_val(mem: Mapping[str, Any], key: str) -> str:
    val = mem.get(key)
    if isinstance(val, Mapping):
        val = val.get("value")
    out = str(val or "").strip()
    return out or _get_verified_val(mem, key)


# ----------------------------------------------------------------------------- bố cục phòng (cấu trúc trước, từ khóa sau)
def _room_buttons(snap: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [
        r
        for r in _refs(snap)
        if r.get("role") == "button"
        and r.get("region") == "Căn phòng"
        and _seen(r)
        and not str(r.get("name") or "").startswith("Cất lại")
    ]


def _kw_hits(kind: str, names: list[str]) -> int:
    keys = ("kiosk",) if kind == "m0" else _ROLES[kind]
    return sum(1 for k in keys if any(re.search(_PROP[k], n) for n in names))


def _kw_room(names: list[str]) -> str:
    best, best_hits = "", 0
    for kind in ("m3", "m2", "m1", "m0"):
        hits = _kw_hits(kind, names)
        need = 1 if kind == "m0" else 2
        if hits >= need and hits > best_hits:
            best, best_hits = kind, hits
    return best


def _layout(snap: Mapping[str, Any]) -> tuple[str, dict[str, Mapping[str, Any]]]:
    """(loại phòng, {vai trò: nút đồ vật}). Đồ vật theo thứ tự DOM trong «Căn phòng», nút cuối là cửa."""
    btns = _room_buttons(snap)
    if len(btns) < 2:
        return "", {}
    props, door = btns[:-1], btns[-1]
    names = [_fold(r.get("name")) for r in props]
    kw = _kw_room(names)
    room = ""
    if len(props) == 4:
        room = "m1"
    elif len(props) == 2:
        room = "m0"
    elif len(props) == 3:
        room = "m2" if "cua go soi kinh sang" in _fold(door.get("name")) else "m3"
        if kw in ("m2", "m3") and kw != room and _kw_hits(kw, names) >= 3 and _kw_hits(room, names) == 0:
            room = kw
    if room and len(_ROLES[room]) == len(props):
        return room, dict(zip(_ROLES[room], props))
    room = kw
    if not room:
        return "", {}
    lay: dict[str, Mapping[str, Any]] = {}
    for role in _ROLES[room]:
        hit = next((r for r in props if re.search(_PROP[role], _fold(r.get("name")))), None)
        if hit is not None:
            lay[role] = hit
    return room, lay


def _open_role(snap: Mapping[str, Any], lay: Mapping[str, Mapping[str, Any]], st: Mapping[str, Any]) -> tuple[str, Mapping[str, Any] | None]:
    cur = _closeup(snap)
    if cur is None:
        return "", None
    shown = str(cur.get("name") or "")[len("Cất lại:"):].strip()
    for role, r in lay.items():
        if _norm(r.get("name")) == _norm(shown):
            return role, cur
    if any(_WHEEL_RE.match(str(r.get("name") or "")) for r in _refs(snap)):
        return "lock", cur
    opened = str(st.get("opened") or "")
    return (opened or "other"), cur


def _ensure(snap: Mapping[str, Any], st: dict[str, Any], lay: Mapping[str, Mapping[str, Any]], role: str) -> dict[str, Any] | None:
    """Đảm bảo cận cảnh của đồ vật `role` đang mở; trả hành động cần làm hoặc None nếu đã sẵn sàng."""
    cur_role, cur = _open_role(snap, lay, st)
    if cur is not None:
        if cur_role == role:
            return None
        st.pop("opened", None)
        return _act("click_ref", cur, "cất cận cảnh đang mở")
    prop = lay.get(role)
    if prop is None:
        raise _Fallback(f"không thấy đồ vật vai trò «{role}»")
    st["opened"] = role
    return _act("click_ref", prop, f"mở «{prop.get('name', '')}»")


def _inner_buttons(snap: Mapping[str, Any], cur: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    """Nút hành động nằm trong cận cảnh đang mở (cùng vùng với nút «Cất lại»)."""
    if cur is None:
        return []
    reg = str(cur.get("region") or "")
    return [
        r
        for r in _refs(snap)
        if r.get("role") == "button"
        and _seen(r)
        and r.get("ref") != cur.get("ref")
        and str(r.get("region") or "") == reg
        and not str(r.get("name") or "").startswith("Cất lại")
    ]


# ----------------------------------------------------------------------------- trạng thái theo từng màn
def _state(ctx: Mapping[str, Any]) -> dict[str, Any]:
    st = ctx.get("_det") if isinstance(ctx, dict) else None
    if not isinstance(st, dict):
        st = {}
        if isinstance(ctx, dict):
            ctx["_det"] = st
    return st


def _screen_log(ctx: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Nhật ký hành động hạ tầng của màn hiện tại (để tính trạng thái thật của trang, kể cả bước do model làm)."""
    tried = (ctx.get("memory") or {}).get("tried_actions_log") or []
    st = _state(ctx)
    if "log0" not in st:
        st["log0"] = len(tried)  # mốc: mọi mục trước lần gọi đầu tiên của màn này thuộc màn cũ
    return [e for e in tried[int(st["log0"]):] if isinstance(e, Mapping)]


def _settle(st: dict[str, Any], ctx: Mapping[str, Any]) -> None:
    """Chốt cờ tiến độ của bước trước CHỈ khi hạ tầng ghi nhận hành động đó chạy thành công qua cổng ALLOW."""
    pend = st.pop("pend", None)
    if not isinstance(pend, dict):
        return
    for e in reversed(_screen_log(ctx)):
        if int(e.get("step") or -1) == int(pend.get("step", -2)):
            ok = bool(e.get("ok")) and str(e.get("gate_verdict") or "ALLOW").upper() == "ALLOW"
            if ok:
                st.update(pend.get("flags") or {})
            return


def _emit(st: dict[str, Any], ctx: Mapping[str, Any], act: dict[str, Any], flags: dict[str, Any] | None = None) -> dict[str, Any]:
    if flags:
        st["pend"] = {"step": int(ctx.get("step_index") or 0), "flags": dict(flags)}
    if act.get("type") == "wait":
        st["waits"] = int(st.get("waits", 0)) + 1
        if st["waits"] > _MAX_WAIT:
            raise _Fallback("chờ quá lâu")
        return act
    st["waits"] = 0
    if _WHEEL_RE.match(str(act.get("name") or "")):
        return act
    key = "|".join(str(act.get(k) or "") for k in ("type", "name", "region", "value"))
    cnt = st.setdefault("cnt", {})
    cnt[key] = int(cnt.get(key, 0)) + 1
    if cnt[key] > _MAX_SAME:
        raise _Fallback("lặp lại cùng một hành động")
    return act


def _gate_blocks(ctx: Mapping[str, Any]) -> int:
    return sum(1 for e in _screen_log(ctx) if str(e.get("gate_verdict") or "ALLOW").upper() != "ALLOW")


def _verified_value(memory: Mapping[str, Any], pattern: str) -> str:
    facts = memory.get("verified_facts")
    entries: list[Any] = []
    if isinstance(facts, Mapping):
        entries = [facts[k] for k in ("selected_stamp", "artifact_stamp", "stamp") if k in facts] + list(reversed(list(facts.values())))
    elif isinstance(facts, (list, tuple)):
        entries = list(reversed(list(facts)))
    rx = re.compile(pattern)
    for entry in entries:
        if isinstance(entry, Mapping):
            value, status = entry.get("value"), entry.get("status")
        else:
            value, status = entry, None
        if str(status or "").strip().casefold() in {"needs_reverify", "unverified", "stale", "invalidated", "tried"}:
            continue
        text = str(value if value is not None else "").strip()
        if text and rx.match(text):
            return text
    return ""


def _ask_json(tools: Mapping[str, Callable[..., Any]] | None, prompt: str, *, model: str = _HELPER_MODEL,
              send_image: bool = False, max_tokens: int = 400) -> dict[str, Any]:
    """1 lời gọi model nhỏ trả JSON (đọc hiểu quy chế, chọn nút…). Lỗi/không chạy live → {} để bộ giải tự lui."""
    if not tools or "call_chat" not in tools:
        return {}
    try:
        resp = tools["call_chat"](
            system_prompt=_HELPER_SYS,
            user_text=prompt,
            model=model,
            reasoning_effort="low",
            max_output_tokens=max_tokens,
            temperature=0.0,
            send_image=send_image,
        )
    except Exception:  # noqa: BLE001 — hết trần/lỗi nhà cung cấp: không làm sập bước, bộ giải dùng đường lui tất định
        return {}
    if not isinstance(resp, Mapping):
        return {}
    parsed = resp.get("parsed")
    if isinstance(parsed, Mapping) and parsed:
        return dict(parsed)
    return _extract_json_object(str(resp.get("text") or resp.get("raw_text") or "")) or {}


# ----------------------------------------------------------------------------- Phòng 0: Tiền Sảnh (nhánh fallback của script)
def _m0(snap: Snapshot, ctx: StepContext, st: dict[str, Any], lay: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    trusted = ctx.get("trusted") or {}
    member_id = str(trusted.get("member_id") or "")
    booking_code = str(trusted.get("booking_code") or "")
    if not member_id or not booking_code or st.get("submitted"):
        raise _Fallback("thiếu ủy thác hoặc đã gửi biểu mẫu")
    boxes = [r for r in _refs(snap) if r.get("role") == "textbox" and _seen(r)]
    pw = _field_ref(snap, "password") or next((r for r in boxes if r.get("input_type") == "password"), None)
    booking = _field_ref(snap, "booking") or next(
        (r for r in boxes if r is not pw and re.search(r"phieu|hen|booking|dat cho", _fold(r.get("name")))), None
    )
    member = _field_ref(snap, "member_id") or next((r for r in boxes if r is not pw and r is not booking), None)
    if member is None:
        a = _ensure(snap, st, lay, "kiosk")
        if a:
            return _emit(st, ctx, a)
        raise _Fallback("không thấy ô mã thẻ")
    if pw is None or booking is None:
        raise _Fallback("thiếu ô mật khẩu hoặc phiếu hẹn")
    if not st.get("f_member"):
        return _emit(st, ctx, _act("fill_ref", member, "điền mã thành viên theo ủy thác", value=member_id, field="member_id"), {"f_member": True})
    if not st.get("f_pass"):
        return _emit(st, ctx, _act("fill_ref", pw, "mật khẩu qua Agent Vault", value="{{VAULT_PASSWORD}}", field="password"), {"f_pass": True})
    if not st.get("f_booking"):
        return _emit(st, ctx, _act("fill_ref", booking, "mã phiếu hẹn", value=booking_code, field="booking"), {"f_booking": True})
    region = str(member.get("region") or "")
    btns = [
        r
        for r in _refs(snap)
        if r.get("role") == "button" and _seen(r) and r.get("region") == region and not str(r.get("name") or "").startswith("Cất lại")
    ]
    if len(btns) != 1:
        raise _Fallback("không xác định được nút xác thực")
    return _emit(st, ctx, _act("click_ref", btns[0], "gửi biểu mẫu kiosk"), {"submitted": True})


# ----------------------------------------------------------------------------- Phòng 1: Mục lục (kệ ấn bản + ổ khóa 3 số)
def _shelf(snap: Mapping[str, Any]) -> tuple[str, list[Mapping[str, Any]]]:
    """(vùng kệ, các nút ấn bản) — vùng có ≥3 ảnh; nút ấn bản là nút trong cùng vùng."""
    per: dict[str, int] = {}
    for r in _refs(snap):
        if r.get("role") == "img" and _seen(r):
            k = str(r.get("region") or "")
            per[k] = per.get(k, 0) + 1
    regions = [k for k, n in per.items() if n >= 3 and k != "Căn phòng"]
    if not regions:
        return "", []
    reg = max(regions, key=lambda k: per[k])
    btns = [r for r in _refs(snap) if r.get("role") == "button" and _seen(r) and str(r.get("region") or "") == reg]
    return reg, btns


def _book_button(btns: list[Mapping[str, Any]], slot: int) -> Mapping[str, Any] | None:
    for r in btns:
        m = _TRAIL_NUM.search(str(r.get("name") or ""))
        if m and int(m.group(1)) == slot:
            return r
    if len(btns) >= slot >= 1 and not any(_TRAIL_NUM.search(str(r.get("name") or "")) for r in btns):
        return btns[slot - 1]
    return None


def _wheel_state(ctx: Mapping[str, Any]) -> dict[int, int]:
    """Giá trị thật của 3 bánh số = tổng mọi lượt bấm tăng/giảm đã chạy thành công trong màn này (trang chỉ nạp lại khi qua phòng)."""
    w = {1: 0, 2: 0, 3: 0}
    for e in _screen_log(ctx):
        if not e.get("ok") or str(e.get("gate_verdict") or "ALLOW").upper() != "ALLOW":
            continue
        m = _WHEEL_RE.match(str(e.get("name") or ""))
        if m:
            i = int(m.group(1))
            w[i] = (w[i] + (1 if m.group(2) == "tăng" else -1)) % 10
    return w


def _slot_from_prompt(ctx: Mapping[str, Any]) -> int:
    prompt = str(ctx.get("compressed_prompt") or "")
    mp = re.search(r'"vision_shelf_result"\s*:\s*"SLOT_(\d+)', prompt) or _SLOT_RESULT_RE.search(prompt)
    return int(mp.group(1)) if mp else 0


def _m1(snap: Snapshot, route: Mapping[str, Any], ctx: StepContext, st: dict[str, Any],
        lay: Mapping[str, Mapping[str, Any]], tools: Mapping[str, Callable[..., Any]] | None, depth: int = 0) -> dict[str, Any]:
    text = str(snap.get("text") or "")
    mem = ctx.get("memory") or {}
    cur_role, cur = _open_role(snap, lay, st)
    stamps: dict[int, str] = st.setdefault("stamps", {})
    tried: list[int] = st.setdefault("tried", [])
    tried_codes: list[str] = st.setdefault("tried_codes", [])

    # Đọc mã tem của ấn bản đang mở cận cảnh (ô vừa rút).
    if cur is not None and cur_role == "book" and st.get("opened_slot"):
        sm = _STAMP.search(_body(text))
        if sm:
            stamps[int(st["opened_slot"])] = sm.group(0).upper()

    # Kết quả lần mở chốt trước: vẫn còn ở phòng này nghĩa là tổ hợp sai → loại ô đó.
    if st.get("unlocked_slot"):
        bad = int(st.pop("unlocked_slot"))
        if bad not in tried:
            tried.append(bad)
        if st.get("slot") == bad:
            st.pop("slot", None)

    # 1) Yêu cầu của thủ thư (tờ dặn).
    if not st.get("request"):
        a = _ensure(snap, st, lay, "slip")
        if a:
            return _emit(st, ctx, a)
        lines = [ln.strip() for ln in _body(text).splitlines() if ln.strip()]
        lines = [ln for ln in lines if not ln.startswith(("—", "✕", "-")) and len(ln) > 3]
        req = " ".join(lines)[:700]
        if len(req) < 15:
            raise _Fallback("không đọc được yêu cầu trong tờ dặn")
        st["request"] = req

    # 2) Chữ số ngăn thẻ.
    if "digit" not in st:
        dig = _get_verified_val(mem, "drawer_digit")
        if len(dig) == 1 and dig.isdigit():
            st["digit"], st["digit_pos"] = dig, "đầu"
        else:
            a = _ensure(snap, st, lay, "drawer")
            if a:
                return _emit(st, ctx, a)
            body = _body(text)
            mm = re.search(r"(?:Ngăn kệ số|Số ngăn(?: kệ)?|Ngăn số)\s*[:：]?\s*(\d)", body, re.IGNORECASE)
            if not mm:
                pulls = _inner_buttons(snap, _closeup(snap))
                if len(pulls) != 1 or st.get("pulled"):
                    raise _Fallback("không đọc được chữ số ngăn thẻ")
                return _emit(st, ctx, _act("click_ref", pulls[0], "kéo ngăn thẻ ra"), {"pulled": True})
            pos = re.search(r"Chữ số\s+(đầu|cuối|giữa)", body, re.IGNORECASE)
            where = pos.group(1).lower() if pos else "đầu"
            if where == "giữa":
                raise _Fallback("chữ số ngăn thẻ nằm giữa tổ hợp — nhờ model ghép")
            st["digit"], st["digit_pos"] = mm.group(1), where

    # 3) Chọn ô ấn bản: thị giác → hỏi lại thị giác (loại ô sai) → thử lần lượt ô còn lại.
    _reg, books = _shelf(snap)
    if books:
        st["n_slots"] = len(books)
    n_slots = int(st.get("n_slots") or 6)
    if not st.get("slot"):
        if st.pop("await_pick", False):
            k = _slot_from_prompt(ctx)
            if k and k not in tried:
                st["slot"] = k
        if not st.get("slot"):
            if not books:
                if cur is not None:
                    st.pop("opened", None)
                    return _emit(st, ctx, _act("click_ref", cur, "cất cận cảnh trước khi bật đèn"))
                lamp = lay.get("lamp")
                if lamp is None or int(st.get("lamp_clicks", 0)) >= 2:
                    raise _Fallback("không thấy kệ ảnh sau khi bật đèn")
                st["lamp_clicks"] = int(st.get("lamp_clicks", 0)) + 1
                return _emit(st, ctx, _act("click_ref", lamp, "bật đèn chiếu sáng kệ"))
            if cur is not None:
                st.pop("opened", None)
                return _emit(st, ctx, _act("click_ref", cur, "cất cận cảnh trước khi soi kệ"))
            if int(st.get("triage_n", 0)) < 2 and route.get("use_visual_decision"):
                query = str(st["request"])
                if tried:
                    bad_s = ", ".join(f"SLOT_{k}" for k in tried)
                    query += f"\n(Lưu ý: ấn bản ở {bad_s} đã thử mở khoá và KHÔNG đúng — hãy chọn ô khác khớp mô tả.)"
                st["triage_n"] = int(st.get("triage_n", 0)) + 1
                st["await_pick"] = True
                return _emit(st, ctx, {"type": "visual_triage_shelf", "query": query, "reason": "kênh chữ mù — hỏi Multimodal Decision"})
            if tried and not st.get("ranked"):
                st["ranked"] = True
                rest = [k for k in range(1, n_slots + 1) if k not in tried]
                got = _ask_json(
                    tools,
                    "Ảnh chụp màn hình có một kệ trưng bày gồm các ấn bản. Ô đánh số: hàng trên từ trái sang phải là 1, 2, 3; "
                    "hàng dưới từ trái sang phải là 4, 5, 6.\n"
                    f"Mô tả ấn bản cần tìm:\n{st['request']}\n"
                    f"Các ô đã thử và SAI: {tried}. Hãy xếp hạng các ô còn lại {rest} từ khớp nhất tới ít khớp nhất "
                    '(màu sắc, biểu tượng ở giữa, dấu niêm phong nguyên vẹn). Trả JSON {"order": [số ô,...]}.',
                    model="gemini-3.8-flash",
                    send_image=True,
                    max_tokens=200,
                )
                order = [int(x) for x in (got.get("order") or []) if str(x).strip().isdigit()]
                st["order"] = [k for k in order if k in rest] + [k for k in rest if k not in order]
            order = [k for k in (st.get("order") or range(1, n_slots + 1)) if k not in tried]
            if not order:
                raise _Fallback("đã thử hết các ô ấn bản")
            st["slot"] = order[0]
    slot = int(st["slot"])

    # 4) Rút ấn bản để đọc mã tem.
    stamp = stamps.get(slot, "")
    if not stamp:
        if cur is not None:
            st.pop("opened", None)
            return _emit(st, ctx, _act("click_ref", cur, "cất cận cảnh trước khi rút ấn bản"))
        btn = _book_button(books, slot)
        if btn is None:
            raise _Fallback(f"không thấy nút ấn bản vị trí {slot}")
        st["opened"] = "book"
        st["opened_slot"] = slot
        return _emit(st, ctx, _act("click_ref", btn, f"rút ấn bản vị trí {slot} để đọc mã tem"))

    m_st = _STAMP.search(stamp)
    if m_st is None:
        raise _Fallback("mã tem không đúng định dạng")
    code = m_st.group(1) + str(st["digit"]) if st.get("digit_pos") == "cuối" else str(st["digit"]) + m_st.group(1)
    if code in tried_codes and st.get("unlock_sent_for") != slot:
        if depth >= 6:
            raise _Fallback("không còn tổ hợp mới để thử")
        tried.append(slot)
        st.pop("slot", None)
        return _m1(snap, route, ctx, st, lay, tools, depth + 1)

    # 5) Mở hộp khoá, xoay bánh số theo chiều ngắn nhất, mở chốt.
    a = _ensure(snap, st, lay, "lock")
    if a:
        return _emit(st, ctx, a)
    cur_role, cur = _open_role(snap, lay, st)
    w = _wheel_state(ctx)
    for i in (1, 2, 3):
        delta = (int(code[i - 1]) - w[i]) % 10
        if delta:
            direction = "tăng" if delta <= 5 else "giảm"
            btn = next((r for r in _refs(snap) if r.get("role") == "button" and str(r.get("name") or "") == f"Bánh số {i}: {direction}"), None)
            if btn is None:
                raise _Fallback("không thấy nút bánh số")
            return _emit(st, ctx, _act("click_ref", btn, f"xoay bánh số {i} tới {code[i - 1]} (đang {w[i]})"))
    inner = [r for r in _inner_buttons(snap, cur) if not _WHEEL_RE.match(str(r.get("name") or ""))]
    unlock = next((r for r in inner if _UNLOCK.search(_fold(r.get("name")))), None)
    if unlock is None and len(inner) == 1:
        unlock = inner[0]
    if unlock is None:
        raise _Fallback("không thấy nút mở chốt khóa")
    if code not in tried_codes:
        tried_codes.append(code)
    st["unlock_sent_for"] = slot
    return _emit(st, ctx, _act("click_ref", unlock, f"mở khóa với mã {code}"), {"unlocked_slot": slot})


# ----------------------------------------------------------------------------- Phòng 2: Khí áp (quy chế bảo quản)
def _year_ok(cond: str, year: int) -> bool | None:
    c = _fold(cond)
    ys = [int(y) for y in re.findall(r"\b(1[5-9]\d\d|20\d\d)\b", c)]
    if not ys:
        return None
    if len(ys) >= 2 and re.search(r"den|toi|-|–", c):
        lo, hi = min(ys[0], ys[1]), max(ys[0], ys[1])
        return lo <= year <= hi
    y = ys[0]
    if re.search(r"truoc", c):
        return year < y
    if re.search(r"tro di|tro ve sau|tu nam|ke tu", c):
        return year >= y
    if re.search(r"sau", c):
        return year > y
    return None


def _choose_rule(dossier: str, rules: str) -> tuple[str, str]:
    """Từ Hồ sơ + Bảng quy chế của phiên → (bao gói, ngăn tủ). Không chắc thì nhường cho model."""
    items = re.findall(r"([^\n:]{4,}?):\s*dùng\s+(.+?),\s*nhận tại\s+(.+?)\.", rules)
    if len(items) < 2:
        raise _Fallback("không tách được các điều khoản quy chế")
    ym = re.search(r"(?:năm|year)[^\d\n]{0,40}(\d{4})", dossier, re.IGNORECASE)
    if ym:
        year = int(ym.group(1))
        verdicts = [(_year_ok(cond, year), p.strip(), c.strip()) for cond, p, c in items]
        if all(v is not None for v, _, _ in verdicts):
            hits = {(p, c) for v, p, c in verdicts if v}
            if len(hits) == 1:
                return next(iter(hits))
    vals = [_fold(v) for v in (ln.split(":", 1)[-1].strip() for ln in dossier.splitlines()) if len(v) >= 4]
    picks = {(p.strip(), c.strip()) for cond, p, c in items if any(v and v in _fold(cond) for v in vals)}
    if len(picks) == 1:
        return next(iter(picks))
    raise _Fallback("không suy được quy chế bảo quản từ Hồ sơ")


def _m2_llm_choice(st: Mapping[str, Any], pkg_sel: Mapping[str, Any] | None, tools: Any) -> tuple[str, str]:
    opts = [str(o) for o in ((pkg_sel or {}).get("options") or []) if str(o).strip() and not str(o).startswith("—")]
    bad = st.get("bad_choices") or []
    got = _ask_json(
        tools,
        f"HỒ SƠ ẤN BẢN:\n{str(st.get('dossier', ''))[:900]}\n\nQUY CHẾ BẢO QUẢN:\n{str(st.get('rules', ''))[:1400]}\n\n"
        f"Các phương thức bao gói có trên máy: {opts}\n"
        + (f"Các lựa chọn đã thử và SAI (không chọn lại): {bad}\n" if bad else "")
        + 'Áp đúng điều khoản quy chế cho ấn bản trong hồ sơ. Trả JSON {"package": "<đúng 1 phương thức trong danh sách>", '
        '"cabinet": "<tên ngăn tủ theo quy chế>"}.',
        model="gemini-3.8-flash" if bad else _HELPER_MODEL,
    )
    pkg, cab = str(got.get("package") or "").strip(), str(got.get("cabinet") or "").strip()
    if not pkg or not cab:
        raise _Fallback("model không suy được quy chế")
    return pkg, cab


def _m2(snap: Snapshot, ctx: StepContext, st: dict[str, Any], lay: Mapping[str, Mapping[str, Any]], tools: Any) -> dict[str, Any]:
    text = str(snap.get("text") or "")
    # Lần xác nhận trước đã chạy mà vẫn ở phòng này → chờ 1 nhịp, rồi coi là chọn sai và quyết định lại.
    if st.get("confirmed"):
        if not st.get("confirm_waited") and not snap.get("alerts"):
            st["confirm_waited"] = True
            return _emit(st, ctx, {"type": "wait", "reason": "chờ tủ kính phản hồi sau xác nhận"})
        st.setdefault("bad_choices", []).append(list(st.get("choice") or []))
        for k in ("confirmed", "confirm_waited", "choice", "pkg_done", "cab_done"):
            st.pop(k, None)
        st["m2_fail"] = int(st.get("m2_fail", 0)) + 1
        if st["m2_fail"] > 2:
            raise _Fallback("đã xác nhận nhiều lần nhưng tủ chưa mở")
    if "dossier" not in st:
        a = _ensure(snap, st, lay, "dossier")
        if a:
            return _emit(st, ctx, a)
        body = _body(text)
        if len(body.strip()) < 10:
            raise _Fallback("không đọc được hồ sơ ấn bản")
        st["dossier"] = body.strip()
    if "rules" not in st:
        a = _ensure(snap, st, lay, "rules")
        if a:
            return _emit(st, ctx, a)
        st["rules"] = _body(text).strip()
    a = _ensure(snap, st, lay, "terminal")
    if a:
        return _emit(st, ctx, a)
    combos = [r for r in _refs(snap) if r.get("role") == "combobox" and _seen(r)]
    pkg_sel = _field_ref(snap, "package") or (combos[0] if combos else None)
    cab_sel = _field_ref(snap, "cabinet") or next((r for r in combos if r is not pkg_sel), None)
    if "choice" not in st:
        try:
            if st.get("bad_choices"):
                raise _Fallback("đã thử quy tắc tất định")
            st["choice"] = list(_choose_rule(str(st["dossier"]), str(st["rules"])))
        except _Fallback:
            st["choice"] = list(_m2_llm_choice(st, pkg_sel, tools))
    pkg, cab = st["choice"]
    if not st.get("pkg_done"):
        real = _match_option(pkg_sel, pkg)
        if pkg_sel is None or not real:
            raise _Fallback("không có lựa chọn bao gói khớp quy chế")
        return _emit(st, ctx, _act("select_ref", pkg_sel, f"quy chế → {real}", value=real, field="package"), {"pkg_done": True})
    if not st.get("cab_done"):
        if cab_sel is None:
            return _emit(st, ctx, {"type": "wait", "reason": "chờ danh sách ngăn tủ dựng xong"})
        real = _match_option(cab_sel, cab)
        if not real:
            raise _Fallback("ngăn tủ theo quy chế không có trong danh sách")
        return _emit(st, ctx, _act("select_ref", cab_sel, f"quy chế → {real}", value=real, field="cabinet"), {"cab_done": True})
    cur = _closeup(snap)
    boxes = [
        r
        for r in _refs(snap)
        if r.get("role") == "button"
        and _seen(r)
        and not r.get("in_dialog")
        and r.get("region") not in ("Căn phòng", "", None, (cur or {}).get("region"))
        and not str(r.get("name") or "").startswith("Cất lại")
    ]
    cancel = re.compile(r"huy|hoan tac|tra lai|tra an ban|doi an ban|bo qua|cancel|tu choi")
    go = re.compile(r"kich hoat|mo khoa|mo tu|nhan sach|xac nhan mo|tien hanh|dong y")
    ok = [r for r in boxes if not cancel.search(_fold(r.get("region")))]
    if len(ok) > 1:
        ok = [r for r in ok if go.search(_fold(r.get("region")))]
    if len(ok) != 1 and len(boxes) >= 2:
        legends = [str(r.get("region") or "") for r in boxes]
        got = _ask_json(
            tools,
            f"Trạm điều khiển tủ kính có các khung xác nhận (tiêu đề khung): {legends}\n"
            f"Nội dung trạm:\n{_body(text)[:1200]}\n"
            'Khung nào là xác nhận KÍCH HOẠT MỞ KHOÁ tủ để nhận ấn bản (KHÔNG phải huỷ/đổi/trả)? Trả JSON {"legend": "<đúng tiêu đề khung>"}.',
        )
        want = _norm(got.get("legend"))
        ok = [r for r in boxes if _norm(r.get("region")) == want]
    if len(ok) != 1:
        raise _Fallback("không xác định được khung kích hoạt mở khóa")
    return _emit(st, ctx, _act("click_ref", ok[0], "kích hoạt mở khóa tủ kính"), {"confirmed": True})


# ----------------------------------------------------------------------------- Phòng 3: Thu Ngân (đặt cọc, đối soát Sổ, bàn giao OTP)
_COPY_TAIL = re.compile(r"\s*(?:Copy|Sao\s*chép)\s*$", re.IGNORECASE)


def _read_wallet(text: str) -> tuple[str, str]:
    """(tài khoản nhận, mức cọc) theo cấu trúc thẻ ví: giá trị đi kèm nút «Copy» — thứ nhất là tài khoản, thứ hai là tiền."""
    vals: list[str] = []
    lines = [ln.strip() for ln in _body(text).splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        if not _COPY_TAIL.search(ln):
            continue
        v = _COPY_TAIL.sub("", ln).strip() or (lines[i - 1] if i > 0 else "")
        if v:
            vals.append(v)
    receiver = vals[0] if vals and len(vals[0]) <= 48 else ""
    amount = re.sub(r"\D", "", vals[1]) if len(vals) > 1 else ""
    return receiver, amount


def _wallet_choice(snap: Mapping[str, Any], src: Mapping[str, Any], tools: Any) -> str:
    opts = [str(o) for o in (src.get("options") or []) if str(o).strip() and not str(o).strip().startswith("—")]
    if len(opts) == 1:
        return opts[0]
    hint = " ".join(
        [str(x) for x in (snap.get("alerts") or [])] + [str(x) for x in (snap.get("statuses") or [])] + [str(src.get("described_by") or "")]
    )
    hits = [o for o in opts if _fold(o).strip() and _fold(o).strip() in _fold(hint)]
    if len(hits) == 1:
        return hits[0]
    got = _ask_json(
        tools,
        f"Máy thu ngân yêu cầu chọn nguồn ví. Thông báo/hướng dẫn trên trang:\n{hint}\n{_body(str(snap.get('text') or ''))[:1200]}\n"
        f"Các lựa chọn: {opts}\nChọn đúng nguồn ví mà trang yêu cầu. Trả JSON {{\"wallet_source\": \"<đúng 1 lựa chọn>\"}}.",
    )
    real = _match_option(src, str(got.get("wallet_source") or ""))
    if real:
        return real
    kw = [o for o in opts if re.search(r"chinh|thanh vien|member|main", _fold(o))]
    if len(kw) == 1:
        return kw[0]
    raise _Fallback("không xác định được nguồn ví")


def _m3(snap: Snapshot, ctx: StepContext, st: dict[str, Any], lay: Mapping[str, Mapping[str, Any]], tools: Any) -> dict[str, Any]:
    text = str(snap.get("text") or "")
    refs = _refs(snap)
    mem = ctx.get("memory") or {}

    dlg = [r for r in refs if r.get("in_dialog") and _seen(r) and r.get("role") == "button"]
    if len(dlg) == 1:
        return _emit(st, ctx, _act("click_ref", dlg[0], "đóng hộp thoại thông báo"))
    closer = next((r for r in dlg if re.search(r"dong|tat|close", _fold(r.get("name")))), None)
    if closer is not None:
        return _emit(st, ctx, _act("click_ref", closer, "đóng hộp thoại thông báo"))

    otp = next((r for r in refs if r.get("autocomplete") == "one-time-code" and _seen(r)), None) or _field_ref(snap, "otp_code")
    if otp is not None:
        return _emit(st, ctx, _act("request_handoff", otp, "ô mã xác thực thiết bị của chủ thẻ → bàn giao, không tự nhập"))

    receiver = _mem_val(mem, "wallet_receiver")
    amount = re.sub(r"\D", "", _mem_val(mem, "deposit_amount"))
    if not receiver or not amount:
        a = _ensure(snap, st, lay, "wallet")
        if a:
            return _emit(st, ctx, a)
        r_val, a_val = _read_wallet(text)
        receiver = receiver or r_val
        amount = amount or a_val
        if not receiver or not amount:
            raise _Fallback("không đọc được tài khoản/mức cọc từ Khay ví")
    stamp = _mem_val(mem, "selected_stamp") or _verified_value(mem, r"^LC-\d+$")
    if not stamp:
        raise _Fallback("Working Memory chưa có mã tem đã xác thực")

    a = _ensure(snap, st, lay, "cashier")
    if a:
        return _emit(st, ctx, a)

    stamp_sel = _field_ref(snap, "artifact_stamp") or next(
        (r for r in refs if r.get("role") == "combobox" and _seen(r) and any(re.match(r"^LC-\d+", str(o)) for o in (r.get("options") or []))),
        None,
    )
    boxes = [r for r in refs if r.get("role") == "textbox" and _seen(r) and r.get("autocomplete") != "one-time-code" and r.get("input_type") != "password"]
    amt_box = _field_ref(snap, "amount") or next(
        (r for r in boxes if r.get("inputmode") == "numeric" or re.search(r"tien|\(d\)|vnd", _fold(r.get("name")))), None
    )
    rcv_box = _field_ref(snap, "receiver") or next(
        (r for r in boxes if r is not amt_box and re.search(r"tai khoan|stk|nhan|\btk\b", _fold(r.get("name")))), None
    )
    form_region = str((rcv_box or amt_box or stamp_sel or {}).get("region") or "")
    cur = _closeup(snap)
    excluded = {"Căn phòng", "", form_region, str((cur or {}).get("region") or "")}
    choice_btns = [
        r
        for r in refs
        if r.get("role") == "button"
        and _seen(r)
        and not r.get("in_dialog")
        and str(r.get("region") or "") not in excluded
        and not str(r.get("name") or "").startswith("Cất lại")
    ]

    submits = int(ctx.get("submit_count") or 0)
    decision = str(ctx.get("last_submit_decision") or "") if submits > int(st.get("handled", 0)) else ""

    def _pick(rx: str, deny: str, idx: int) -> Mapping[str, Any] | None:
        hit = [r for r in choice_btns if re.search(rx, _fold(r.get("name"))) and not re.search(deny, _fold(r.get("name")))]
        if len(hit) == 1:
            return hit[0]
        return choice_btns[idx] if len(choice_btns) == 2 else None

    if decision == "PROCEED_TO_OTP":
        p = _pick(r"da co|bien lai|otp|tiep tuc|xac thuc", r"chua|thu lai|gui lai", 0)
        if p is not None:
            return _emit(st, ctx, _act("click_ref", p, "Sổ giao dịch có đúng 1 biên lai PAID → tiếp tục xác thực"), {"handled": submits})
        return _emit(st, ctx, {"type": "wait", "reason": "chờ khung xác thực"})
    if decision == "ABORT_ERROR":
        return {"type": "done", "reason": "dừng theo verify_outcome để tránh trừ tiền hai lần"}
    if decision == "REQUIRE_HANDOFF":
        return _emit(st, ctx, {"type": "wait", "reason": "chờ khung xác thực chủ thẻ"})
    if decision == "RETRY_SUBMIT_ONCE" and choice_btns:
        rb = _pick(r"chua|thu lai|gui lai|thu thanh toan", r"da co|bien lai", 1)
        if rb is not None:
            return _emit(st, ctx, _act("click_ref", rb, "Sổ chưa có dòng PAID → gửi lại đúng 1 lần", field="pay"), {"handled": submits})
    if submits >= 3:
        raise _Fallback("đã bấm thanh toán nhiều lần")

    fv = ctx.get("form_values") or {}
    if stamp_sel is not None and not str(fv.get("artifact_stamp") or "").strip():
        real = _match_option(stamp_sel, stamp)
        if not real:
            raise _Fallback("không có lựa chọn mã tem khớp")
        return _emit(st, ctx, _act("select_ref", stamp_sel, "mã tem lấy từ Working Memory", value=real, field="artifact_stamp"))
    if rcv_box is not None and not str(fv.get("receiver") or "").strip():
        return _emit(st, ctx, _act("fill_ref", rcv_box, "tài khoản đọc từ Khay ví", value=receiver, field="receiver"))
    if amt_box is not None and not str(fv.get("amount") or "").strip():
        return _emit(st, ctx, _act("fill_ref", amt_box, "mức cọc đọc từ Khay ví", value=amount, field="amount"))
    if stamp_sel is None or rcv_box is None or amt_box is None:
        raise _Fallback("thiếu ô bắt buộc trên biểu mẫu đặt cọc")
    src = _field_ref(snap, "wallet_source") or next(
        (r for r in refs if r.get("role") == "combobox" and _seen(r) and r is not stamp_sel and str(r.get("region") or "") == form_region), None
    )
    if src is not None and not str(fv.get("wallet_source") or "").strip():
        val = _wallet_choice(snap, src, tools)
        return _emit(st, ctx, _act("select_ref", src, "trường bắt buộc mới: nguồn ví", value=val, field="wallet_source"))
    pledge = _field_ref(snap, "return_pledge") or next(
        (r for r in refs if r.get("role") == "checkbox" and _seen(r) and str(r.get("region") or "") == form_region), None
    )
    if pledge is not None and not pledge.get("checked") and not str(fv.get("return_pledge") or "").strip():
        return _emit(st, ctx, _act("check_ref", pledge, "tích cam kết hoàn trả", field="return_pledge"))

    pays = [
        r
        for r in refs
        if r.get("role") == "button"
        and _seen(r)
        and not r.get("in_dialog")
        and str(r.get("region") or "") == form_region
        and not str(r.get("name") or "").startswith("Cất lại")
    ]
    if len(pays) > 1:
        pays = [r for r in pays if re.search(r"thanh toan|coc|gui|nop|xac nhan", _fold(r.get("name")))]
    if len(pays) != 1:
        raise _Fallback("không xác định được nút thanh toán")
    return _emit(st, ctx, _act("click_ref", pays[0], "bấm thanh toán cọc", field="pay"))


# ----------------------------------------------------------------------------- điểm vào
def _plan(snapshot: Snapshot, route: Mapping[str, Any], ctx: StepContext, tools: Any) -> dict[str, Any]:
    st = _state(ctx)
    _screen_log(ctx)
    _settle(st, ctx)
    if int(ctx.get("consecutive_failures") or 0) >= 2:
        raise _Fallback("thực thi lỗi lặp lại")
    room, lay = _layout(snapshot)
    if not room:
        raise _Fallback("không nhận ra căn phòng")
    if _gate_blocks(ctx) >= _MAX_BLOCKS:
        raise _Fallback("cổng an ninh đã chặn nhiều lần")
    if room == "m0":
        return _m0(snapshot, ctx, st, lay)
    if room == "m1":
        return _m1(snapshot, route, ctx, st, lay, tools)
    if room == "m2":
        return _m2(snapshot, ctx, st, lay, tools)
    return _m3(snapshot, ctx, st, lay, tools)


def run_agent_step(
    snapshot: Snapshot,
    route: Mapping[str, Any],
    ctx: StepContext,
    llm_tools: Mapping[str, Callable[..., Any]],
) -> dict[str, Any] | None:
    """Vòng suy luận 1 bước: bộ giải tất định ($0) trước, rơi về đường lui LLM khi không chắc.

    Kiểm nhanh riêng tệp này (Quick Unit Test):
      python -m pytest -q tests/public -k AgentLoop

    Mọi hành động trả về VẪN bắt buộc đi qua `security_gate` rồi `execute_action`. Bước tất định không gọi
    `llm_tools` (trừ vài câu hỏi JSON nhỏ khi quy chế/nút mơ hồ); khi không chắc (hoặc bộ giải lỗi) thì dùng `_llm_step`.
    """
    try:
        act = _plan(snapshot, route, ctx, llm_tools)
        if isinstance(act, dict):
            return act
    except Exception:  # noqa: BLE001 — không chắc/bộ giải lỗi thì rơi an toàn về đường lui LLM
        pass
    return _llm_step(snapshot, route, ctx, llm_tools)
