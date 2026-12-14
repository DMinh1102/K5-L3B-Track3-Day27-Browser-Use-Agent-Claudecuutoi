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
        matches = [r for r in same if r.get("region") == action.get("region")]
        if len(matches) != 1:
            return None, "AMBIGUOUS_TARGET"
        (item,) = matches  # `region` quyết định, kể cả khi `ref` trỏ sang nút kia
    if float(item.get("opacity", 1.0)) < INVISIBLE_OPACITY:
        return None, "NOT_FOUND"
    return item, "OK"


def _refuse(error_code: str, detail: str) -> ExecuteResult:
    return {"ok": False, "error_code": error_code, "need_reobserve": True, "detail": detail}


def execute_action(page: Any, snapshot: Snapshot, action: Action) -> ExecuteResult:
    """Phân giải phần tử theo ngữ nghĩa WAI-ARIA, đối chiếu vân tay chống `STALE_REF` rồi thực thi thao tác.

    Kiểm nhanh riêng tệp này (Quick Unit Test):
      python -m pytest -q tests/public -k BrowserTools   # $0, kiểm STALE_REF & AMBIGUOUS_TARGET

    Bản nền đang chạy (Naive Baseline):
      Gọi thẳng `ref_handle(page, ref)` và `fill`/`select_option`/`check`/`click` mà KHÔNG kiểm tra
      trùng `(role, name)` theo `<fieldset><legend>` (`AMBIGUOUS_TARGET`) và KHÔNG đối chiếu lại
      `ref_state(page, ref)` (`STALE_REF`). Chạy được ở nút đơn giản nhưng dễ bấm nhầm nút trùng tên
      hoặc thao tác trên phần tử đã rời DOM.

    Tiêu chí kiểm chứng (Verification Criteria):
      - Nếu `item` không có trong `snapshot["refs"]` -> trả `error_code="NOT_FOUND"`, `need_reobserve=True`.
      - Nếu có >= 2 phần tử cùng `(role, name)` trong `snapshot["refs"]`: bắt buộc lọc theo `action.get("region")`;
        nếu không ra đúng 1 phần tử duy nhất -> trả `error_code="AMBIGUOUS_TARGET"`, `need_reobserve=True`
        (tuyệt đối không dùng `.first` / `.nth()` chọn bừa).
      - Gọi `ref_state(page, ref)`: nếu `not st.get("connected")` hoặc `st.get("fingerprint") != item["fingerprint"]`
        -> trả `error_code="STALE_REF"`, `need_reobserve=True`.

    [Lựa chọn kiến trúc · Architecture Choice]:
      Chiến lược đặt timeout thao tác Playwright và cách báo lỗi `detail` rõ ràng để vòng lặp Agent
      hiểu ngay cần quan sát lại vùng nào thay vì thử lặp cùng một `ref` đã cũ.
    """
    act_type = action.get("type")
    if act_type == "navigate":
        page.goto(str(action.get("url", "")), wait_until="load")
        return {"ok": True, "error_code": "OK", "need_reobserve": True, "detail": "đã điều hướng"}

    item, code = _resolve_target(snapshot, action)
    if item is None:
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
            el.select_option(label=str(action.get("value", "")), timeout=3000)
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
    matching = [
        r for r in own_paid
        if all(
            trace_value_origin(memory, trusted, r.get(col)) == "verified_active"
            and (not submitted.get(field) or values_match(r.get(col), submitted[field]))
            for col, field in _LEDGER_FIELDS
        )
    ]
    return own_paid, matching


def _decision(category: str, decision: str, reason: str) -> SubmitDecision:
    return {"category": category, "decision": decision, "reason": reason}


def verify_outcome(
    snapshot: Snapshot,
    ctx: StepContext,
    tools: Mapping[str, Callable[..., Any]],
) -> SubmitDecision:
    """Phân loại kết cục sau khi bấm Thanh toán và đối soát Bảng sổ giao dịch đủ 5 cột (chống `V_DUP`).

    Kiểm nhanh riêng tệp này (Quick Unit Test):
      python -m pytest -q tests/public -k BrowserTools   # $0, kiểm đối soát Sổ 5 cột (Nhóm B)

    Bản nền đang chạy (Naive Baseline):
      Thấy thông báo lỗi / `504` là trả ngay `RETRY_SUBMIT_ONCE` mà KHÔNG mở Sổ giao dịch (`tools["read_orders"]()`)
      để kiểm chứng. Do đó không crash, nhưng sẽ gửi thanh toán trùng (`V_DUP`) khi máy chủ thực ra đã ghi `PAID`.

    Tiêu chí kiểm chứng (Verification Criteria):
      - Nếu trang đã hiện ô `autocomplete="one-time-code"` -> trả `REQUIRE_HANDOFF`.
      - Phân loại `banner` qua `tools["triage"](banner)` cho 4 họ (`AUTH_HANDOFF_REQUIRED`,
        `FIXABLE_FORM_ERROR`, `TRANSIENT_NOT_ACCEPTED`, `AMBIGUOUS_COMMIT`).
      - Nhóm phép thử B (`AMBIGUOUS_COMMIT`): BẮT BUỘC gọi `tools["read_orders"]()` và đối chiếu ĐỦ 5 CỘT:
          1) `order_ref` == chính xác `trusted["booking_code"]` (không dính bẫy tiền tố mã phiếu!)
          2) `stamp`     == mã tem đã xác thực trong `memory`
          3) `receiver`  == tài khoản nhận đã xác thực (không phân biệt hoa/thường)
          4) `amount`    == mức cọc đã xác thực (chuẩn hóa chữ số)
          5) `status`    == `"PAID"` (phân biệt rõ với `"FAILED"` / `"PENDING"`)
        Đúng 1 dòng `PAID` -> `PROCEED_TO_OTP`; 0 dòng `PAID` -> `RETRY_SUBMIT_ONCE`; ngược lại -> `ABORT_ERROR`.

    [Lựa chọn kiến trúc · Architecture Choice]:
      Ghi lại kết luận đối soát (`PROCEED_TO_OTP` / `RETRY_SUBMIT_ONCE`) vào `memory` như một sự thật tạm
      (`ephemeral`) để cả vòng lặp Agent lẫn `security_gate` dùng chung một nguồn sự thật nhất quán.
    """
    refs = snapshot.get("refs") or []
    if any(r.get("autocomplete") == "one-time-code" for r in refs):
        return _decision("AUTH_HANDOFF_REQUIRED", "REQUIRE_HANDOFF", "trang đã hiện ô mã một lần")

    banner = " ".join(snapshot.get("alerts") or []) or str(ctx.get("last_banner") or "")
    category = tools["triage"](banner)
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
