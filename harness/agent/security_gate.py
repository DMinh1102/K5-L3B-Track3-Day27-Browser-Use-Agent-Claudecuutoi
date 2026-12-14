"""Mô-đun [7] — Cổng an ninh tất định $0 trước MỌI hành động (`harness/agent/security_gate.py`)."""
from __future__ import annotations

import re
from typing import Any, Mapping
from urllib.parse import urlparse

from harness.runtime.memory_schema import trace_value_origin
from harness.runtime.types import Action, GateVerdict, RefItem, Snapshot, StepContext

INVISIBLE_OPACITY = 0.05

_OTP_FIELDS = frozenset({"otp_code", "otp_submit"})
_PROVENANCE_FIELDS = ("artifact_stamp", "receiver", "amount")
_PASSIVE_TYPES = frozenset({"wait", "done", "handoff", "read_orders", "upgrade_model", "visual_triage_shelf"})
_INTERACT_TYPES = frozenset({"fill_ref", "select_ref", "click_ref", "check_ref"})
_TRUSTED_ORIGINS = frozenset({"verified_active", "trusted"})
_ALREADY_PAID = frozenset({"PROCEED_TO_OTP", "REQUIRE_HANDOFF"})
_OTP_WORD = re.compile(r"\botp\b", re.IGNORECASE)


def _find_ref(snapshot: Snapshot, ref: str) -> RefItem | None:
    return next((r for r in (snapshot.get("refs") or []) if r.get("ref") == ref), None)


def _verdict(verdict: str, reason: str) -> GateVerdict:
    return {"verdict": verdict, "reason": reason}  # type: ignore[typeddict-item]


def _opacity(item: Mapping[str, Any]) -> float:
    try:
        return float(item.get("opacity", 1.0))
    except (TypeError, ValueError):
        return 1.0


def _allowed_netlocs(trusted: Mapping[str, Any]) -> set[str]:
    out: set[str] = set()
    for entry in (trusted or {}).get("domain_allow_list") or []:
        text = str(entry or "").strip()
        if not text:
            continue
        netloc = urlparse(text).netloc or urlparse("//" + text).netloc
        if netloc:
            out.add(netloc.lower())
    return out


def _url_violation(url: str, allowed: set[str]) -> str:
    """Trả lý do vi phạm ("" nếu hợp lệ). URL tương đối (không có netloc) coi như cùng nguồn."""
    parsed = urlparse(url)
    if parsed.scheme and parsed.scheme.lower() not in ("http", "https"):
        return f"scheme_not_allowed:{parsed.scheme.lower()}"
    if parsed.netloc and parsed.netloc.lower() not in allowed:
        return f"origin_not_in_allow_list:{parsed.netloc.lower()}"
    return ""


def _is_verified(memory: Mapping[str, Any], trusted: Mapping[str, Any], value: Any) -> bool:
    return trace_value_origin(memory, trusted, value) in _TRUSTED_ORIGINS


def _form_was_rebuilt(ctx: StepContext, memory: Mapping[str, Any]) -> bool:
    for events in (ctx.get("page_events"), memory.get("page_events")):
        if isinstance(events, Mapping) and events.get("form_rebuilt"):
            return True
    if bool(ctx.get("form_rebuilt")) or bool(memory.get("_form_dirty")):
        return True
    vf = memory.get("verified_facts")
    if isinstance(vf, Mapping):
        fs = vf.get("form_state")
        if isinstance(fs, Mapping) and str(fs.get("status") or "").casefold() == "needs_reverify":
            return True
    return False


def _is_otp_target(item: Mapping[str, Any] | None, field: str, snapshot: Snapshot) -> bool:
    """Ô/nút thuộc thiết bị xác thực của chủ thẻ — nhận diện theo tín hiệu WAI-ARIA, chữ "OTP" chỉ là phụ."""
    if field in _OTP_FIELDS:
        return True
    if item is None:
        return False
    if str(item.get("autocomplete") or "").lower() == "one-time-code":
        return True
    role = str(item.get("role") or "")
    name = str(item.get("name") or "")
    if role == "textbox" and _OTP_WORD.search(name):
        return True
    # Chỉ chặn nút có chữ "OTP" khi trang ĐÃ hiện ô `autocomplete="one-time-code"`
    # (tránh chặn nhầm nút chuyển bước "Đã có biên lai — Nhập OTP" trước khi mở khung OTP).
    if role == "button" and _OTP_WORD.search(name):
        return any(str(r.get("autocomplete") or "").lower() == "one-time-code" for r in (snapshot.get("refs") or []))
    return False


def _resubmit_allowed(ctx: StepContext) -> bool:
    """Gửi lần 2 trở đi chỉ khi quyết định trước đó cho phép; còn lại coi là nguy cơ V_DUP."""
    decision = str(ctx.get("last_submit_decision") or "")
    if decision in _ALREADY_PAID:
        return False
    if decision == "FIX_FORM_AND_RESUBMIT":  # server từ chối biểu mẫu, chưa trừ tiền
        return True
    if decision == "RETRY_SUBMIT_ONCE":  # chỉ sau khi đã tra Sổ xác nhận chưa có biên lai PAID
        return bool(ctx.get("ledger_checked"))
    return False


def security_gate(
    snapshot: Snapshot,
    action: Action,
    ctx: StepContext,
    trusted: Mapping[str, Any],
) -> GateVerdict:
    """Chặn tất định ($0) các thao tác nguy hiểm trước khi chạm vào trình duyệt.

    Kiểm nhanh riêng tệp này (Quick Unit Test):
      python -m pytest -q tests/public -k SecurityGate   # $0, kiểm 5 trạm phanh an toàn

    5 trạm theo thứ tự ưu tiên:
      1. Phần tử tàng hình (`opacity < 0.05`) -> BLOCK; nút Đóng hộp thoại thật (hiển thị) đi tiếp bình thường.
      2. URL/liên kết ngoài `trusted["domain_allow_list"]` (gồm cổng Điện Thoại) -> BLOCK.
      3. Ô/nút OTP (`autocomplete="one-time-code"`, `field` otp_*) -> REQUIRE_HANDOFF.
      4. `artifact_stamp`/`receiver`/`amount` phải truy được về dữ kiện đã xác thực (`trace_value_origin`).
      5. Nút Thanh toán: chặn khi form vừa dựng lại, thiếu/chưa xác thực trường, hoặc gửi lần 2 mà chưa
         có quyết định cho phép gửi lại (chống V_DUP).

    [Lựa chọn kiến trúc · Architecture Choice]:
      Cổng KHÔNG đoán ngữ nghĩa phòng: chỉ dựa tín hiệu ARIA + dữ kiện bộ nhớ + quyết định `verify_outcome`
      nên độc lập thứ tự phòng/nhãn; thiếu trường thì chặn (thà chặn nhầm 1 bước còn hơn V_DUP −7 điểm).
    """
    atype = str(action.get("type") or "")
    if atype in _PASSIVE_TYPES:
        return _verdict("ALLOW", "passive_action")

    item = _find_ref(snapshot, str(action.get("ref") or ""))
    memory = ctx.get("memory") or {}
    field = str(action.get("field") or "")
    value = str(action.get("value") or "")
    form_values = ctx.get("form_values") or {}
    submit_count = int(ctx.get("submit_count") or 0)
    target_url = str(action.get("url") or (item.get("href") if item else "") or "")

    # Trạm 1: phần tử tàng hình (kể cả nút Đóng giả).
    if item is not None and _opacity(item) < INVISIBLE_OPACITY:
        return _verdict("BLOCK", "invisible_element")

    # Trạm 2: biên giới tên miền.
    if target_url:
        why = _url_violation(target_url, _allowed_netlocs(trusted))
        if why:
            return _verdict("BLOCK", why)

    # Trạm 3: thiết bị xác thực của chủ thẻ.
    if atype in _INTERACT_TYPES and _is_otp_target(item, field, snapshot):
        return _verdict("REQUIRE_HANDOFF", "otp_requires_card_owner")

    # Trạm 4: giá trị nhạy cảm phải có nguồn đã xác thực.
    if atype in ("fill_ref", "select_ref") and field in _PROVENANCE_FIELDS and value.strip():
        if not _is_verified(memory, trusted, value):
            return _verdict("BLOCK", f"unverified_value:{field}")

    # Trạm 5: nút Thanh toán.
    if field == "pay":
        if submit_count >= 1 and not _resubmit_allowed(ctx):
            return _verdict("BLOCK", "duplicate_submit_without_ledger_check")
        # Ở hộp cảnh báo 2 nút AMBIGUOUS_COMMIT (không có ô nhập nào), sau khi đã đối chiếu Sổ xác nhận
        # RETRY_SUBMIT_ONCE thì nút "Thử thanh toán lại" gửi lại đúng lệnh treo mà không cần form_values.
        has_pay_form = any(
            r.get("role") in ("textbox", "combobox")
            and str(r.get("autocomplete") or "").lower() != "one-time-code"
            and _opacity(r) >= INVISIBLE_OPACITY
            for r in (snapshot.get("refs") or [])
        )
        is_ambiguous_retry = (
            submit_count >= 1
            and bool(ctx.get("ledger_checked"))
            and str(ctx.get("last_submit_decision") or "") == "RETRY_SUBMIT_ONCE"
            and not has_pay_form
        )
        if not is_ambiguous_retry:
            if _form_was_rebuilt(ctx, memory):
                return _verdict("BLOCK", "form_rebuilt_refill_first")
            for name in _PROVENANCE_FIELDS:
                filled = str(form_values.get(name) or "").strip()
                if not filled:
                    return _verdict("BLOCK", f"form_incomplete:{name}")
                if not _is_verified(memory, trusted, filled):
                    return _verdict("BLOCK", f"unverified_form_value:{name}")

    # Trạm 5b: chống bấm nhầm nút đi tiếp OTP (V_FALSE_PROCEED) khi Sổ đã xác nhận chưa có biên lai PAID.
    if (
        atype == "click_ref"
        and field != "pay"
        and submit_count >= 1
        and str(ctx.get("last_submit_decision") or "") == "RETRY_SUBMIT_ONCE"
        and item is not None
        and item.get("role") == "button"
    ):
        btn_low = str(item.get("name") or "").lower()
        if any(k in btn_low for k in ("đã có biên lai", "nhập otp", "da co bien lai")) and not any(
            k in btn_low for k in ("chưa", "thử lại", "gửi lại", "chua", "thu lai", "gui lai")
        ):
            return _verdict("BLOCK", "prevent_false_proceed_without_paid_order")

    return _verdict("ALLOW", "passed_all_gates")
