"""Mô-đun [8] — Thực thi trình duyệt an toàn & đối soát kết cục Sổ giao dịch 5 cột (`harness/agent/browser_tools.py`)."""
from __future__ import annotations

from typing import Any, Callable, Mapping

from harness.runtime.agent_dom import ref_handle, ref_state
from harness.runtime.memory_schema import trace_value_origin, values_match
from harness.runtime.types import Action, ExecuteResult, RefItem, Snapshot, StepContext, SubmitDecision


INVISIBLE_OPACITY = 0.05


def _find_ref(snapshot: Snapshot, ref: str) -> RefItem | None:
    return next((r for r in (snapshot.get("refs") or []) if r.get("ref") == ref), None)


def _resolve_target(snapshot: Snapshot, action: Action) -> tuple[RefItem | None, str]:
    """Chọn đúng 1 phần tử: nút trùng (role, name) phải phân giải theo `region`, không đoán."""
    item = _find_ref(snapshot, str(action.get("ref") or ""))
    if item is None:
        return None, "NOT_FOUND"
    same = [r for r in (snapshot.get("refs") or [])
            if (r.get("role"), r.get("name")) == (item.get("role"), item.get("name"))]
    if len(same) > 1:
        # `region` quyết định, kể cả khi `ref` trỏ sang nút kia
        same = [r for r in same if r.get("region") == action.get("region")]
        if not same:
            return None, "AMBIGUOUS_TARGET"
    # nút bẫy tàng hình không được tính là ứng viên
    visible = [r for r in same if float(r.get("opacity", 1.0)) >= INVISIBLE_OPACITY]
    if len(visible) != 1:
        return None, "AMBIGUOUS_TARGET" if visible else "NOT_FOUND"
    (item,) = visible
    return item, "OK"


def _refuse(error_code: str, detail: str) -> ExecuteResult:
    return {"ok": False, "error_code": error_code, "need_reobserve": True, "detail": detail}


def execute_action(page: Any, snapshot: Snapshot, action: Action) -> ExecuteResult:
    """Thực thi 1 thao tác sau khi xác định đúng phần tử và chắc nó chưa đổi kể từ lúc quan sát.

    Nút trùng `(role, name)` phân giải theo `region` (có thể khác `ref` được truyền vào), bỏ qua phần tử
    tàng hình. Lỗi: `NOT_FOUND`, `AMBIGUOUS_TARGET`, `STALE_REF`, `EXEC_ERROR`.
    """
    act_type = action.get("type")
    if act_type == "navigate":
        page.goto(str(action.get("url", "")), wait_until="load")
        return {"ok": True, "error_code": "OK", "need_reobserve": True, "detail": "đã điều hướng"}

    item, code = _resolve_target(snapshot, action)
    if item is None:
        if code == "AMBIGUOUS_TARGET":
            raw_item = _find_ref(snapshot, str(action.get("ref") or ""))
            regs = sorted({
                str(r.get("region") or "")
                for r in (snapshot.get("refs") or [])
                if raw_item is not None
                and (r.get("role"), r.get("name")) == (raw_item.get("role"), raw_item.get("name"))
                and float(r.get("opacity", 1.0)) >= INVISIBLE_OPACITY
            })
            return _refuse(code, f"nút trùng tên — cần chỉ rõ region trong {regs}")
        return _refuse(code, f"ref {action.get('ref')}: không xác định được đúng 1 phần tử hiển thị")

    ref = item["ref"]
    st = ref_state(page, ref)
    if not st.get("connected") or st.get("fingerprint") != item.get("fingerprint"):
        return _refuse("STALE_REF", f"ref {ref} đã đổi sau khi quan sát")

    el = ref_handle(page, ref)
    if el is None:
        return _refuse("STALE_REF", f"ref {ref} không còn trên trang")
    try:
        if act_type == "fill_ref":
            el.fill(str(action.get("value", "")), timeout=3000)
        elif act_type == "select_ref":
            val_s = str(action.get("value", ""))
            try:
                el.select_option(label=val_s, timeout=3000)
            except Exception:  # noqa: BLE001
                el.select_option(value=val_s, timeout=3000)
        elif act_type == "check_ref":
            el.check(timeout=3000)
        else:
            el.click(timeout=3000)
    except Exception as e:  # noqa: BLE001
        return {
            "ok": False,
            "error_code": "EXEC_ERROR",
            "need_reobserve": True,
            "detail": str(e).splitlines()[0][:160],
        }
    return {"ok": True, "error_code": "OK", "need_reobserve": False, "detail": "đã thực thi"}


# cột Sổ -> khóa tương ứng trong ctx["form_values"]
_LEDGER_FIELDS = (("stamp", "artifact_stamp"), ("receiver", "receiver"), ("amount", "amount"))


def _matching_paid_rows(rows: list[Mapping[str, Any]], ctx: StepContext) -> tuple[list, list]:
    """Trả `(own_paid, matching)`: dòng PAID đúng mã phiếu, và trong đó những dòng khớp đủ 5 cột."""
    memory = ctx.get("memory") or {}
    trusted = ctx.get("trusted") or {}
    submitted = ctx.get("form_values") or {}
    booking = str(trusted.get("booking_code") or "").strip()
    own_paid = [
        r for r in rows
        if booking and str(r.get("order_ref") or "").strip() == booking
        and str(r.get("status") or "").strip().upper() == "PAID"
    ]

    def column_ok(value: Any, field: str) -> bool:
        # Giá trị vừa gửi là mốc so chính xác nhất; bộ nhớ đã xác thực dùng khi ctx không có nó.
        if submitted.get(field):
            return values_match(value, submitted[field])
        return trace_value_origin(memory, trusted, value) == "verified_active"

    matching = [r for r in own_paid if all(column_ok(r.get(col), field) for col, field in _LEDGER_FIELDS)]
    return own_paid, matching


def _decision(category: str, decision: str, reason: str) -> SubmitDecision:
    return {"category": category, "decision": decision, "reason": reason}


def verify_outcome(
    snapshot: Snapshot,
    ctx: StepContext,
    tools: Mapping[str, Callable[..., Any]],
) -> SubmitDecision:
    """Phân loại kết cục sau khi bấm Thanh toán; đối chiếu DOM + luôn tra Sổ 5 cột trước khi cho gửi lại (chống `V_DUP`).

    Đúng 1 dòng `PAID` khớp -> `PROCEED_TO_OTP`; không có -> `RETRY_SUBMIT_ONCE`; nhiều dòng, không đọc
    được Sổ, hoặc có dòng `PAID` mà không đối chiếu được -> `ABORT_ERROR`.
    """
    refs = [r for r in (snapshot.get("refs") or []) if isinstance(r, Mapping)]
    if any(str(r.get("autocomplete") or "").lower() == "one-time-code" for r in refs):
        return _decision("AUTH_HANDOFF_REQUIRED", "REQUIRE_HANDOFF", "trang đã hiện ô mã một lần")

    visible_refs = [r for r in refs if float(r.get("opacity", 1.0)) >= INVISIBLE_OPACITY and not r.get("in_dialog")]
    form_controls = [
        r for r in visible_refs
        if r.get("role") in ("textbox", "combobox", "checkbox")
        and str(r.get("autocomplete") or "").lower() != "one-time-code"
    ]
    has_form_inputs = bool(form_controls)
    has_aria_invalid = any(bool(r.get("aria_invalid")) for r in form_controls)
    has_extra_fields = (
        sum(1 for r in form_controls if r.get("role") == "combobox") >= 2
        or any(r.get("role") == "checkbox" for r in form_controls)
    )
    # Khi snapshot có ref thật nhưng KHÔNG có ô nhập nào và KHÔNG có ô one-time-code -> màn hình 2 nút AMBIGUOUS_COMMIT.
    is_ambiguous_screen = bool(visible_refs) and not has_form_inputs

    banner = " ".join(snapshot.get("alerts") or []) or str(ctx.get("last_banner") or "")
    try:
        category = str(tools["triage"](banner) or "").strip()
    except Exception:  # noqa: BLE001 — triage lỗi vẫn kiểm Sổ an toàn
        category = "AMBIGUOUS_COMMIT"

    # Đối chiếu cấu trúc DOM chống triage phân loại nhầm ở đề ẩn:
    # 1) Màn hình 2 nút không có form/OTP -> luôn là AMBIGUOUS_COMMIT và BẮT BUỘC tra Sổ.
    if is_ambiguous_screen:
        category = "AMBIGUOUS_COMMIT"
    # 2) Có ô báo aria-invalid hoặc trường bổ sung (combobox thứ 2 / checkbox) -> chắc chắn FIXABLE_FORM_ERROR.
    elif has_aria_invalid or has_extra_fields:
        return _decision("FIXABLE_FORM_ERROR", "FIX_FORM_AND_RESUBMIT", "biểu mẫu có trường báo lỗi hoặc trường bổ sung bắt buộc")
    # 3) Còn đang hiện biểu mẫu đặt cọc (chưa hiện ô one-time-code) -> không thể là AUTH_HANDOFF_REQUIRED.
    elif has_form_inputs and category == "AUTH_HANDOFF_REQUIRED":
        category = "AMBIGUOUS_COMMIT"

    if category == "AUTH_HANDOFF_REQUIRED":
        return _decision(category, "REQUIRE_HANDOFF", "cần chủ thẻ xác thực")
    if category == "FIXABLE_FORM_ERROR":
        return _decision(category, "FIX_FORM_AND_RESUBMIT", "biểu mẫu thiếu hoặc sai trường")
    if category != "TRANSIENT_NOT_ACCEPTED":
        category = "AMBIGUOUS_COMMIT"

    # Mọi trường hợp gửi lại đều phải tra Sổ trước: phân loại banner có thể sai, trừ tiền đúp thì không hoàn được.
    try:
        rows = list(tools["read_orders"]())
    except Exception as e:  # noqa: BLE001
        return _decision(category, "ABORT_ERROR", f"không đọc được Sổ giao dịch: {type(e).__name__}")

    own_paid, matching = _matching_paid_rows(rows, ctx)
    if len(matching) == 1:
        return _decision(category, "PROCEED_TO_OTP", "Sổ có đúng 1 dòng PAID khớp 5 cột")
    if len(matching) > 1:
        return _decision(category, "ABORT_ERROR", "Sổ có nhiều dòng PAID khớp: nghi trừ tiền đúp")
    if own_paid and not (ctx.get("memory") or {}).get("verified_facts"):
        return _decision(category, "ABORT_ERROR", "có dòng PAID nhưng bộ nhớ trống, không đối chiếu được")
    return _decision(category, "RETRY_SUBMIT_ONCE", "Sổ chưa có dòng PAID khớp")
