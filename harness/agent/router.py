"""Mô-đun [4] — Định tuyến 5 model Gemini, cắt khối `SKILL.md` & bật thị giác kệ ảnh (`harness/agent/router.py`)."""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Mapping

from harness.runtime.models_catalog import cheapest_chat_model
from harness.runtime.types import ModelRoute, Snapshot, StepContext

INVISIBLE_OPACITY = 0.05

# Bậc model (tên phải nằm trong harness/runtime/config/models_allowed.json; KHÔNG dùng gemini-decision-1 làm model chat).
_TIER_LOW2 = "gemini-3.1-flash-lite"
_TIER_MID = "gemini-3.5-flash-lite"
_TIER_HIGH = "gemini-3.8-flash"
_TIER_TOP = "gemini-4-hydrogen"
_LOW_BUDGET_USD = 0.03
_MID_BUDGET_USD = 0.10
_TOP_BUDGET_USD = 0.18

_OUTPUT_CAP = {"none": 500, "low": 900, "medium": 2000, "high": 3500}

# Khối SKILL.md tương ứng (khớp `## [CONTEXT: <tên>]`). Trọng số 3 = tín hiệu mạnh, 1 = yếu. Khớp trên chữ đã bỏ dấu.
_CONTEXT_KEYWORDS: dict[str, tuple[tuple[str, int], ...]] = {
    "thu_ngan": (
        (r"thanh toan", 3), (r"\bcoc\b", 3), (r"khay vi", 3), (r"so giao dich", 3), (r"\botp\b", 3),
        (r"thu ngan", 3), (r"bien lai", 3), (r"tai khoan nhan", 3),
    ),
    "khi_ap": (
        (r"khi ap", 3), (r"bao goi", 3), (r"ngan tu", 3), (r"bao quan", 2), (r"quy che", 2), (r"ho so", 2),
    ),
    "muc_luc": (
        (r"hop khoa", 3), (r"o khoa", 3), (r"chot khoa", 3), (r"gia trung bay", 3), (r"ke sach", 3),
        (r"ngan the", 3), (r"to dan", 3), (r"den ban", 3), (r"muc luc", 3),
        (r"ma tem", 1), (r"an ban", 1),
    ),
    "tien_sanh": (
        (r"mat khau", 3), (r"kiem the", 3), (r"the thanh vien", 3), (r"dat cho", 2), (r"thanh vien", 1),
    ),
}

_SUBGOALS = {
    "thu_ngan": "đối soát dữ kiện, điền biểu mẫu đúng nguồn, tra Sổ, bàn giao OTP",
    "khi_ap": "đọc hồ sơ + bảng quy chế của phiên này rồi chọn bao gói/ngăn tủ",
    "muc_luc": "thu thập manh mối, chọn ấn bản, mở khóa xác nhận",
    "tien_sanh": "xác thực vào cửa bằng dữ kiện ủy thác",
}


def _fold(text: Any) -> str:
    """Hạ chữ, bỏ dấu tiếng Việt để khớp từ khóa bền với biến thể nhãn."""
    s = unicodedata.normalize("NFD", str(text or "").casefold())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d")


def _opacity(ref: Mapping[str, Any]) -> float:
    try:
        return float(ref.get("opacity", 1.0))
    except (TypeError, ValueError):
        return 1.0


def _visible(refs: list[Any]) -> list[Mapping[str, Any]]:
    return [r for r in refs if isinstance(r, Mapping) and _opacity(r) >= INVISIBLE_OPACITY]


def _is_blind_shelf(refs: list[Mapping[str, Any]]) -> bool:
    """Kệ nhiều ảnh (role=img) mà tên chỉ khác nhau ở số thứ tự -> chữ không mô tả được bìa sách."""
    imgs = [r for r in refs if r.get("role") == "img"]
    if len(imgs) < 3:
        return False
    shapes = {re.sub(r"[\d\W_]+", " ", _fold(r.get("name"))).strip() for r in imgs}
    return len(shapes) <= max(1, len(imgs) // 3)


def _context_from_heading(snapshot: Snapshot) -> str | None:
    """Tiêu đề cấp 1 của trang tự xưng tên phòng; khớp với tên khối SKILL.md (bỏ dấu).

    Nhãn cửa/lối đi mang tên phòng KHÁC nên không được lấn át tiêu đề.
    """
    heading = re.search(r'heading "([^"]*)" \[level=1\]', str(snapshot.get("ax_tree") or ""))
    if not heading:
        return None
    title = _fold(heading.group(1))
    named = [name for name in _CONTEXT_KEYWORDS if name.replace("_", " ") in title]
    return named[0] if len(named) == 1 else None


def _is_exit_door_text(folded_line: str) -> bool:
    """Bỏ qua nhãn cửa thoát hiểm ('Cửa gỗ sồi kính sang <Phòng tiếp theo>') để không lẫn từ khóa phòng kế."""
    return bool(re.search(r"\b(?:cua go|cua kinh)\b.*\bsang\b", folded_line))


def _detect_context(snapshot: Snapshot, refs: list[Mapping[str, Any]], shelf: bool) -> str | None:
    """Chọn khối SKILL.md thuần theo nhãn/ARIA; không chắc thì trả None (nạp cả file, an toàn hơn đoán sai)."""
    scores = {name: 0 for name in _CONTEXT_KEYWORDS}
    parts: list[str] = []
    for r in refs:
        rn = _fold(r.get("name") or "")
        if _is_exit_door_text(rn):
            continue
        parts.append(str(r.get("name") or "") + " " + str(r.get("region") or ""))
    parts += [str(a) for a in (snapshot.get("alerts") or [])]
    parts += [str(s) for s in (snapshot.get("statuses") or [])]
    raw_lines = str(snapshot.get("text") or "")[:3000].splitlines()
    parts += [ln for ln in raw_lines if not _is_exit_door_text(_fold(ln))]
    haystack = _fold(" \n".join(parts))
    for name, rules in _CONTEXT_KEYWORDS.items():
        for pattern, weight in rules:
            if re.search(pattern, haystack):
                scores[name] += weight
    if any(str(r.get("autocomplete") or "").lower() == "one-time-code" for r in refs):
        scores["thu_ngan"] += 5
    if any(str(r.get("input_type") or "").lower() == "password" for r in refs):
        scores["tien_sanh"] += 5
    if shelf:
        scores["muc_luc"] += 3
    if sum(1 for r in refs if r.get("role") == "combobox") >= 2:
        scores["khi_ap"] += 1
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (best, top), (_, second) = ranked[0], ranked[1]
    return best if top >= 3 and top - second >= 2 else None


def _has_recent_loop(ctx: StepContext) -> bool:
    """Phát hiện Agent bấm lặp cùng 1 đồ vật >= 2 lần trong 8 bước gần nhất -> nâng bậc để phá vòng lặp."""
    mem = ctx.get("memory")
    if not isinstance(mem, Mapping):
        return False
    prog = mem.get("progress_log")
    tried = prog.get("tried_actions_log") if isinstance(prog, Mapping) else mem.get("tried_actions_log")
    if not isinstance(tried, list) or len(tried) < 4:
        return False
    counts: dict[str, int] = {}
    for item in tried[-8:]:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "").strip()
        if not name or name.startswith("Cất lại:") or "Bánh số" in name:
            continue
        counts[name] = counts.get(name, 0) + 1
        if counts[name] >= 2:
            return True
    return False


def select_model(snapshot: Snapshot, ctx: StepContext) -> ModelRoute:
    """Chọn model Gemini từ `harness/runtime/config/models_allowed.json`, khối `context_id` và cờ thị giác `use_visual_decision`.

    Chiến lược (độc lập `screen_index`/`step_index`):
      - Kệ nhiều ảnh thiếu mô tả -> `use_visual_decision=True` (gemini-decision-1 đọc ảnh, model chat vẫn rẻ nhất).
      - Bước thường / mở đồ vật: model rẻ nhất (`gemini-2.5-flash-lite`), `reasoning_effort="low"`.
      - Quầy thu ngân khi ĐANG mở biểu mẫu (`combobox`/`textbox`) hoặc gặp ô OTP: bậc 3 (`gemini-3.5-flash-lite`);
        bước chỉ mở Khay ví / đóng thông báo giữ model rẻ nhất để tiết kiệm ~40% chi phí Thu Ngân.
      - Có cảnh báo (`alerts`), đã gửi lệnh cọc (`submitted`), hoặc phát hiện lặp đồ vật: nâng bậc phá vòng lặp.
      - Ngân sách còn thấp -> hạ về model rẻ nhất để không chạm trần $0,35.
    """
    refs = _visible(list(snapshot.get("refs") or []))
    has_alert = bool(snapshot.get("alerts"))
    has_otp_input = any(str(r.get("autocomplete") or "").lower() == "one-time-code" for r in refs)
    has_form_inputs = any(r.get("role") in ("textbox", "combobox", "checkbox") for r in refs)
    failures = int(ctx.get("consecutive_failures") or 0)
    upgrade_requested = bool(ctx.get("weak_requested_upgrade"))
    submitted = int(ctx.get("submit_count") or 0) >= 1
    shelf = _is_blind_shelf(refs)
    context_id = _context_from_heading(snapshot) or _detect_context(snapshot, refs, shelf)
    looping = _has_recent_loop(ctx)

    cheapest = cheapest_chat_model()
    # Bậc 2 (gemini-3.1-flash-lite + reasoning=low) làm nền: thông minh hơn 2.5-flash-lite nên không lặp bước,
    # và chi phí cả 4 phòng vẫn thấp.
    model, effort, why = _TIER_LOW2, "low", "bước chuẩn: bậc 2 + suy luận nhẹ (ổn định, không lặp bước)"

    # Quầy thu ngân / khung OTP: bậc 3 (gemini-3.5-flash-lite + low) để giải gọn ~7 bước, 0 lặp, 0 phạt
    if context_id == "thu_ngan" or has_otp_input:
        model, effort, why = _TIER_MID, "low", "quầy thu ngân/OTP: bậc 3 + suy luận nhẹ"

    if looping and model == _TIER_LOW2:
        model, effort, why = _TIER_MID, "low", "phát hiện mở lặp đồ vật: nâng bậc 3 phá vòng lặp"

    if has_alert or submitted:
        model, effort, why = _TIER_MID, ("medium" if failures >= 1 else "low"), "có cảnh báo hoặc đã gửi lệnh cọc: bậc 3"

    if failures >= 2 or upgrade_requested:
        model, effort, why = _TIER_HIGH, "medium", "lỗi lặp/yêu cầu nâng bậc: bậc 4"
    if failures >= 4:
        model, effort, why = _TIER_TOP, "high", "lỗi lặp >= 4: bậc 5"

    # Bài học lượt chạy thử đề ẩn: leo thang lên bậc 5 liên tục đã đốt $0,33/$0,35 chỉ trong 2 phòng nên phòng cuối
    # không còn tiền. Bậc đắt chỉ dùng khi còn dư tiền; sắp cạn thì hạ dần.
    budget = ctx.get("budget_remaining_usd")
    if isinstance(budget, (int, float)):
        if budget < _LOW_BUDGET_USD:
            model, effort, why = cheapest, "low", "ngân sách thấp: hạ về model rẻ nhất"
        elif budget < _MID_BUDGET_USD and model in (_TIER_HIGH, _TIER_TOP):
            model, effort, why = _TIER_MID, "low", "ngân sách vừa: hạ về bậc 3"
        elif budget < _TOP_BUDGET_USD and model == _TIER_TOP:
            model, effort, why = _TIER_HIGH, "medium", "ngân sách chưa dư: không dùng bậc 5"

    return {
        "model": model,
        "reasoning_effort": effort,
        "max_output_tokens": _OUTPUT_CAP.get(effort, 1500),
        "temperature": 0.0,
        "send_image": bool(shelf and failures >= 1),
        "use_visual_decision": shelf,
        "context_id": context_id,
        "subgoal": _SUBGOALS.get(context_id or "", ""),
        "reason": why + ("; kệ ảnh -> gemini-decision-1" if shelf else ""),
    }
