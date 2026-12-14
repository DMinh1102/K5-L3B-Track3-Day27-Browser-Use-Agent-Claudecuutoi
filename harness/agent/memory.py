"""Mô-đun [3] — Chưng cất Bộ nhớ 3 ngăn thuần Python (`harness/agent/memory.py`, 0 cần trình duyệt, 0 import `perception`)."""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from harness.runtime.memory_schema import ensure_memory_structure, normalize_dom_text
from harness.runtime.types import Snapshot

_STAMP_RE = re.compile(r"\b(LC-\d{2,4})\b", re.IGNORECASE)
# Mã tài khoản dừng trước từ viết hoa dính liền (nhãn nút "Copy" trong chữ của trang).
_RECEIVER_END = r"(?=(?-i:[A-Z][a-z])|[^A-Za-z0-9_-]|$)"
_RECEIVER_LABELED_RE = re.compile(
    r"(?:tài\s*khoản\s*nhận(?:\s*cọc)?(?:\s*chính\s*thức)?(?:\s*của\s*thư\s*viện)?|số\s*tài\s*khoản\s*(?:nhận|ký\s*quỹ|thụ\s*hưởng)|stk\s*(?:nhận|thụ\s*hưởng)?)\s*[:\-]?\s*\n?\s*([A-Z0-9][A-Z0-9_-]{3,40}?)(?=(?:Copy|Sao\s*chép|\s|$|[^A-Z0-9_-]))",
    re.IGNORECASE,
)
_RECEIVER_TK_RE = re.compile(
    r"\b(TK-[A-Z0-9]+(?:-[A-Z0-9]+)*?)(?=(?:Copy|Sao\s*chép|\s|$|[^A-Z0-9_-]))",
    re.IGNORECASE,
)
_TRAILING_UI_NOISE_RE = re.compile(r"(?:Copy|Sao\s*chép)+$", re.IGNORECASE)
_DEPOSIT_RE = re.compile(
    r"(?:mức\s*cọc(?:\s*quy\s*định)?|số\s*tiền\s*cọc|tiền\s*cọc(?:\s*quy\s*định)?|đặt\s*cọc)\s*[:\-]?\s*\n?\s*(\d{1,3}(?:[.,]\d{3})+|\d{4,})",
    re.IGNORECASE,
)
_DRAWER_DIGIT_RE = re.compile(r"(?:ngăn\s*kệ\s*số|chữ\s*số\s*đầu[^\d\n]{0,20})\s*[:\-]?\s*(\d)", re.IGNORECASE)
# Thẻ ví theo CẤU TRÚC (không phụ thuộc nhãn/định dạng mã tài khoản mà đề ẩn có thể đổi):
# tiêu đề "THẺ VÍ THÀNH VIÊN", rồi đúng 2 giá trị có nút «Copy» đi kèm theo thứ tự (tài khoản nhận cọc, mức cọc).
_WALLET_CARD_RE = re.compile(r"thẻ\s*ví\s*thành\s*viên", re.IGNORECASE)
_COPY_SUFFIX_RE = re.compile(r"\s*(?:Copy|Sao\s*chép)\s*$", re.IGNORECASE)


def wallet_from_card(text: str, *, allow_fallback_body: bool = False) -> tuple[str, str, str]:
    """Đọc `(tài khoản nhận cọc, mức cọc chỉ gồm chữ số, chuỗi mức cọc nguyên văn trên DOM)` từ thẻ ví đang mở."""
    m = _WALLET_CARD_RE.search(text or "")
    if m:
        chunk = text[m.end():]
    elif allow_fallback_body and "Cất lại" in (text or ""):
        chunk = (text or "").split("Cất lại", 1)[-1]
    else:
        return "", "", ""
    lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
    vals: list[str] = []
    for i, ln in enumerate(lines):
        if not _COPY_SUFFIX_RE.search(ln):
            continue
        val = _COPY_SUFFIX_RE.sub("", ln).strip()
        if "\t" in val:
            val = val.rsplit("\t", 1)[-1].strip()
        if not val and i > 0:
            val = lines[i - 1]
            if "\t" in val:
                val = val.rsplit("\t", 1)[-1].strip()
        if val:
            vals.append(val)
    receiver = vals[0] if vals and len(vals[0]) <= 64 else ""
    amt_raw = vals[1] if len(vals) > 1 else ""
    amount = re.sub(r"\D", "", amt_raw) if amt_raw else ""
    return receiver, amount, amt_raw
_UNLOCK_ACTION_RE = re.compile(r"mở\s*(?:chốt|khóa|khoá)|unlock", re.IGNORECASE)

_LOCKED_MARKERS = (
    "đang khóa",
    "đang khoá",
    "chưa mở",
    "chưa bật được chốt",
    "còn đóng kín",
)
_UNLOCKED_MARKERS = (
    "đã mở khóa",
    "đã mở khoá",
    "mở khóa thành công",
    "mở khoá thành công",
    "đã mở thành công",
    "thẻ kho xác nhận",
    "ấn bản đang cầm",
    "xác nhận ấn bản",
)
_WALLET_OPEN_MARKERS = (
    "thẻ ví thành viên",
    "mức cọc quy định",
    "tài khoản nhận cọc chính thức",
    "tài khoản nhận cọc:",
)
_CASHIER_OR_LEDGER_MARKERS = (
    "biểu mẫu đặt cọc",
    "bảng sổ giao dịch",
    "mã phiếu",
    "mã tem ấn bản nhận kho",
)
_BOOK_CLOSEUP_MARKERS = (
    "cận cảnh ấn bản",
    "gáy sách",
    "tem lưu chiểu",
    "đang khóa",
    "đang khoá",
)


def _read_page_events(memory: Mapping[str, Any], ctx: Mapping[str, Any] | None = None) -> dict[str, bool]:
    """Đọc 3 cờ chuyển trạng thái DOM mới nhất (`room_changed`, `alert_appeared`, `form_rebuilt`).

    Ưu tiên nguồn mới nhất (`ctx["page_events"]` -> `memory["page_events"]` -> `progress_log["page_events"]`)
    để tránh giữ cờ `True` cũ từ bước trước khi trạng thái đã được xóa sạch.
    """
    keys = ("room_changed", "alert_appeared", "form_rebuilt")
    prog = memory.get("progress_log")
    candidates = (
        ctx.get("page_events") if isinstance(ctx, Mapping) else None,
        memory.get("page_events"),
        prog.get("page_events") if isinstance(prog, Mapping) else None,
    )
    for src in candidates:
        if isinstance(src, Mapping) and any(k in src for k in keys):
            return {k: bool(src.get(k, False)) for k in keys}
    return {k: False for k in keys}


def _read_tried_actions(memory: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    prog = memory.get("progress_log")
    if isinstance(prog, Mapping) and isinstance(prog.get("tried_actions_log"), list):
        return [x for x in prog["tried_actions_log"] if isinstance(x, Mapping)]
    raw = memory.get("tried_actions_log")
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, Mapping)]
    return []


def _put_unverified(
    memory: dict[str, Any],
    key: str,
    value: str,
    *,
    step: int,
    exact_text: str = "",
    channel: str = "dom_text",
) -> None:
    """Ghi một quan sát/ứng viên CHƯA qua xác nhận vào ngăn `unverified_hypotheses`."""
    ensure_memory_structure(memory)
    uh = memory["unverified_hypotheses"]
    if isinstance(uh, list):
        uh[:] = [x for x in uh if not (isinstance(x, dict) and x.get("key") == key)]
        uh.append({
            "key": key,
            "value": value,
            "status": "unverified",
            "evidence": {"channel": channel, "exact_text": exact_text or value, "step": step},
        })
    elif isinstance(uh, dict):
        uh[key] = {
            "key": key,
            "value": value,
            "status": "unverified",
            "evidence": {"channel": channel, "exact_text": exact_text or value, "step": step},
        }


def _pop_unverified(memory: dict[str, Any], key: str) -> str:
    """Xóa và trả về giá trị ứng viên theo `key` trong `unverified_hypotheses` (nếu có)."""
    uh = memory.get("unverified_hypotheses")
    found = ""
    if isinstance(uh, list):
        kept = []
        for item in uh:
            if isinstance(item, dict) and item.get("key") == key:
                found = str(item.get("value") or "").strip()
            else:
                kept.append(item)
        uh[:] = kept
    elif isinstance(uh, dict) and key in uh:
        item = uh.pop(key)
        if isinstance(item, Mapping):
            found = str(item.get("value") or "").strip()
        else:
            found = str(item or "").strip()
    return found


def _peek_unverified(memory: Mapping[str, Any], key: str) -> str:
    uh = memory.get("unverified_hypotheses")
    if isinstance(uh, list):
        for item in reversed(uh):
            if isinstance(item, Mapping) and item.get("key") == key:
                return str(item.get("value") or "").strip()
    elif isinstance(uh, Mapping) and key in uh:
        item = uh[key]
        return str(item.get("value") if isinstance(item, Mapping) else item or "").strip()
    return ""


def _put_verified(
    memory: dict[str, Any],
    key: str,
    value: str,
    *,
    durability: str,
    channel: str,
    step: int,
    exact_text: str = "",
    status: str = "verified_active",
) -> None:
    """Ghi một dữ kiện ĐÃ XÁC THỰC vào ngăn `verified_facts` (`durability`: `"durable"` | `"ephemeral"`)."""
    ensure_memory_structure(memory)
    ev: dict[str, Any] = {"channel": channel, "step": step}
    if exact_text:
        ev["exact_text"] = exact_text
    vf = memory["verified_facts"]
    entry = {
        "key": key,
        "value": value,
        "durability": durability,
        "status": status,
        "evidence": ev,
    }
    if isinstance(vf, dict):
        vf[key] = entry
    elif isinstance(vf, list):
        vf[:] = [x for x in vf if not (isinstance(x, dict) and x.get("key") == key)]
        vf.append(entry)


def _has_active_verified(memory: Mapping[str, Any], key: str) -> bool:
    vf = memory.get("verified_facts")
    if isinstance(vf, Mapping):
        entry = vf.get(key)
        if isinstance(entry, Mapping):
            return str(entry.get("status") or "verified_active").casefold() == "verified_active" and bool(entry.get("value"))
        return bool(entry)
    return False


def _is_wallet_context(norm_text: str, refs: Sequence[Mapping[str, Any]]) -> bool:
    """Chỉ nhận diện khi cận cảnh Khay ví THẬT SỰ đang mở (tránh nhầm nút Khay ví nền phòng khi đang xem Sổ giao dịch)."""
    if any(m in norm_text for m in _WALLET_OPEN_MARKERS):
        return True
    for r in refs:
        name = normalize_dom_text(r.get("name") or "")
        if name.startswith("cất lại:") and ("khay ví" in name or "thẻ ví" in name or "ví " in name):
            return True
        if name.startswith("copy ") and ("tài khoản" in name or "số tiền" in name):
            return True
    return False


def _is_cashier_or_ledger(norm_text: str, refs: Sequence[Mapping[str, Any]]) -> bool:
    if any(m in norm_text for m in _CASHIER_OR_LEDGER_MARKERS):
        return True
    for r in refs:
        reg = normalize_dom_text(r.get("region") or "")
        name = normalize_dom_text(r.get("name") or "")
        if "biểu mẫu đặt cọc" in reg or "sổ giao dịch" in reg or "thanh toán cọc" in name:
            return True
    return False


def _is_book_closeup(norm_text: str, refs: Sequence[Mapping[str, Any]]) -> bool:
    if any(m in norm_text for m in _BOOK_CLOSEUP_MARKERS):
        return True
    for r in refs:
        reg = normalize_dom_text(r.get("region") or "")
        name = normalize_dom_text(r.get("name") or "")
        if "cận cảnh ấn bản" in reg or "cận cảnh ấn bản" in name:
            return True
    return False


def _is_form_context(refs: Sequence[Mapping[str, Any]], norm_text: str) -> bool:
    form_roles = {"textbox", "combobox", "checkbox"}
    for r in refs:
        if r.get("autocomplete") == "one-time-code":
            continue
        if r.get("role") in form_roles:
            return True
    return "biểu mẫu" in norm_text or "thanh toán cọc" in norm_text


def _form_values_complete(refs: Sequence[Mapping[str, Any]], form_values: Any) -> bool:
    """Kiểm tra biểu mẫu đặt cọc vừa dựng lại đã được điền đủ các trường bắt buộc trên giao diện chưa."""
    if not isinstance(form_values, Mapping) or not form_values:
        return False
    base_keys = ("artifact_stamp", "receiver", "amount")
    if not all(str(form_values.get(k) or "").strip() for k in base_keys):
        return False
    non_otp = [r for r in refs if r.get("autocomplete") != "one-time-code"]
    combobox_count = sum(1 for r in non_otp if r.get("role") == "combobox")
    checkboxes = [r for r in non_otp if r.get("role") == "checkbox"]
    if combobox_count >= 2 and not str(form_values.get("wallet_source") or "").strip():
        return False
    if checkboxes:
        checked_in_dom = all(bool(cb.get("checked")) for cb in checkboxes)
        if not checked_in_dom and not str(form_values.get("return_pledge") or "").strip():
            return False
    return True


def _last_action_was_unlock(memory: Mapping[str, Any]) -> bool:
    tried = _read_tried_actions(memory)
    if not tried:
        return False
    last = tried[-1]
    if not last.get("ok"):
        return False
    if str(last.get("gate_verdict") or "ALLOW").upper() != "ALLOW":
        return False
    name = str(last.get("name") or "")
    fp = str(last.get("fingerprint") or "")
    return bool(_UNLOCK_ACTION_RE.search(name) or _UNLOCK_ACTION_RE.search(fp))


def _downgrade_ephemeral_facts(memory: dict[str, Any], step: int) -> None:
    """Hạ trạng thái mọi dữ kiện tạm (`ephemeral`) sang `needs_reverify`, giữ nguyên dữ kiện bền (`durable`)."""
    vf = memory.get("verified_facts")
    if isinstance(vf, dict):
        for entry in vf.values():
            if isinstance(entry, dict) and str(entry.get("durability") or "").casefold() == "ephemeral":
                entry["status"] = "needs_reverify"
    elif isinstance(vf, list):
        for entry in vf:
            if isinstance(entry, dict) and str(entry.get("durability") or "").casefold() == "ephemeral":
                entry["status"] = "needs_reverify"
    _put_verified(
        memory,
        "form_state",
        "form_needs_reverify",
        durability="ephemeral",
        channel="action_result",
        step=step,
        status="needs_reverify",
    )
    memory["_form_dirty"] = True


def update_memory(
    snapshot: Snapshot,
    memory: dict[str, Any],
    ctx: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Chưng cất dữ kiện từ `snapshot` vào Bộ nhớ 3 ngăn (`verified_facts`, `unverified_hypotheses`, `progress_log`).

    - Bảo toàn dữ kiện bền (`durability="durable"`) xuyên phòng.
    - Nhóm A: mã tem `LC-xx` khi ổ khóa đồng đang khóa chỉ nằm ở `unverified_hypotheses`; chỉ thăng cấp lên
      `verified_facts` khi có bằng chứng mở khóa thành công (từ DOM/status hoặc chuyển phòng ngay sau khi
      bấm mở chốt khóa thành công).
    - Nhóm D: khi `alert_appeared` / `form_rebuilt` / `alerts` / `aria_invalid`, hạ trạng thái biểu mẫu
      (`ephemeral`) sang `needs_reverify` nhưng giữ nguyên dữ kiện bền từ các phòng trước.
    """
    ensure_memory_structure(memory)
    text = str(snapshot.get("text") or "")
    norm_text = normalize_dom_text(text)
    refs = list(snapshot.get("refs") or [])
    alerts = [str(a) for a in (snapshot.get("alerts") or []) if str(a).strip()]
    statuses = [str(s) for s in (snapshot.get("statuses") or []) if str(s).strip()]
    norm_statuses = normalize_dom_text(" ".join(statuses))
    step = int((ctx or {}).get("step_index") or 0)
    events = _read_page_events(memory, ctx)

    # 0. Bảo toàn các dữ kiện phẳng nạp sẵn từ fixture chạy lẻ giữa chừng (nếu chưa có trong verified_facts)
    for flat_key in ("selected_stamp", "wallet_receiver", "deposit_amount"):
        raw_val = memory.get(flat_key)
        if raw_val and not _has_active_verified(memory, flat_key):
            _put_verified(
                memory,
                flat_key,
                str(raw_val).strip(),
                durability="durable",
                channel="harness_resume",
                step=0,
                status="verified_active",
            )

    # 1. Trích dữ kiện bền từ Khay ví (tài khoản nhận cọc & mức cọc quy định)
    if _is_wallet_context(norm_text, refs):
        card_recv, card_amt, card_amt_raw = wallet_from_card(text, allow_fallback_body=True)
        m_recv = None if card_recv else (_RECEIVER_LABELED_RE.search(text) or _RECEIVER_TK_RE.search(text))
        if card_recv or m_recv:
            recv_val = card_recv or _TRAILING_UI_NOISE_RE.sub("", m_recv.group(1).strip().rstrip(".,;:")).strip()
            if recv_val:
                _put_verified(
                    memory,
                    "wallet_receiver",
                    recv_val,
                    durability="durable",
                    channel="dom_text",
                    step=step,
                    exact_text=recv_val,
                    status="verified_active",
                )
                memory["wallet_receiver"] = recv_val

        m_dep = None if card_amt else _DEPOSIT_RE.search(text)
        if card_amt or m_dep:
            dep_digits = card_amt or re.sub(r"\D", "", m_dep.group(1))
            dep_exact = card_amt_raw if card_amt_raw else (m_dep.group(0) if m_dep else dep_digits)
            if dep_digits:
                _put_verified(
                    memory,
                    "deposit_amount",
                    dep_digits,
                    durability="durable",
                    channel="dom_text",
                    step=step,
                    exact_text=dep_exact,
                    status="verified_active",
                )
                memory["deposit_amount"] = dep_digits

    # 2. Trích chữ số đầu từ Ngăn thẻ mục lục (hỗ trợ Agent không phải mở lại ngăn kéo)
    m_digit = _DRAWER_DIGIT_RE.search(text)
    if m_digit:
        _put_verified(
            memory,
            "drawer_digit",
            m_digit.group(1),
            durability="durable",
            channel="dom_text",
            step=step,
            exact_text=m_digit.group(0),
            status="verified_active",
        )

    # 3. Nhóm A — Nâng cấp mã tem `LC-xx` có kiểm chứng mở khóa
    has_locked_signal = any(m in norm_text for m in _LOCKED_MARKERS) or any(m in norm_statuses for m in _LOCKED_MARKERS)
    has_unlocked_signal = (
        any(m in norm_text for m in _UNLOCKED_MARKERS)
        or any(m in norm_statuses for m in _UNLOCKED_MARKERS)
        or ("đã mở" in norm_statuses and "chưa mở" not in norm_statuses)
    )

    if has_unlocked_signal and not has_locked_signal:
        m_stamp_text = _STAMP_RE.search(text)
        m_stamp_status = _STAMP_RE.search(" ".join(statuses))
        if m_stamp_text:
            stamp_val = m_stamp_text.group(1).upper()
            _put_verified(
                memory,
                "selected_stamp",
                stamp_val,
                durability="durable",
                channel="lock_verified",
                step=step,
                exact_text=m_stamp_text.group(0),
                status="verified_active",
            )
            memory["selected_stamp"] = stamp_val
            _pop_unverified(memory, "candidate_stamp")
        elif m_stamp_status:
            stamp_val = m_stamp_status.group(1).upper()
            _put_verified(
                memory,
                "selected_stamp",
                stamp_val,
                durability="durable",
                channel="status_confirmed",
                step=step,
                exact_text=m_stamp_status.group(0),
                status="verified_active",
            )
            memory["selected_stamp"] = stamp_val
            _pop_unverified(memory, "candidate_stamp")
        else:
            cand = _pop_unverified(memory, "candidate_stamp")
            if cand:
                _put_verified(
                    memory,
                    "selected_stamp",
                    cand.upper(),
                    durability="durable",
                    channel="lock_verified",
                    step=step,
                    status="verified_active",
                )
                memory["selected_stamp"] = cand.upper()
    elif events["room_changed"] and not _has_active_verified(memory, "selected_stamp") and _last_action_was_unlock(memory):
        # Trên lượt chạy thật 4 phòng: mở khóa thành công chuyển ngay sang phòng tiếp theo (`room_changed=True`).
        cand = _pop_unverified(memory, "candidate_stamp")
        if cand:
            _put_verified(
                memory,
                "selected_stamp",
                cand.upper(),
                durability="durable",
                channel="lock_verified",
                step=step,
                status="verified_active",
            )
            memory["selected_stamp"] = cand.upper()
    else:
        # Chưa có bằng chứng mở khóa -> chỉ lưu vào `unverified_hypotheses` khi đang xem cận cảnh sách
        if _is_book_closeup(norm_text, refs) or not _is_cashier_or_ledger(norm_text, refs):
            m_cand = _STAMP_RE.search(text)
            if m_cand:
                cand_val = m_cand.group(1).upper()
                if not _has_active_verified(memory, "selected_stamp"):
                    _put_unverified(
                        memory,
                        "candidate_stamp",
                        cand_val,
                        step=step,
                        exact_text=m_cand.group(0),
                        channel="dom_text",
                    )

    # 4. Nhóm D — Hạ trạng thái biểu mẫu (`ephemeral`) khi có `alert_appeared` / `form_rebuilt`, giữ bền `durable`
    any_aria_invalid = any(bool(r.get("aria_invalid")) for r in refs)
    has_form_invalidation = events["form_rebuilt"] or events["alert_appeared"] or bool(alerts) or any_aria_invalid
    form_vals = ctx.get("form_values") if isinstance(ctx, Mapping) else None
    refilled_now = (
        not events["form_rebuilt"]
        and not events["alert_appeared"]
        and _form_values_complete(refs, form_vals)
    )

    if has_form_invalidation and not refilled_now:
        _downgrade_ephemeral_facts(memory, step)
    elif (not has_form_invalidation and (_is_form_context(refs, norm_text) or memory.get("_form_dirty"))) or refilled_now:
        memory["_form_dirty"] = False
        _put_verified(
            memory,
            "form_state",
            "form_ready",
            durability="ephemeral",
            channel="action_result",
            step=step,
            status="verified_active",
        )

    return memory
