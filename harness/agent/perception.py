"""Mô-đun [2] — Quan sát DOM & Cây WAI-ARIA thuần túy (`harness/agent/perception.py`, 0 phụ thuộc `memory`)."""
from __future__ import annotations

from typing import Any

from harness.runtime.agent_dom import aria_tree, collect_raw, wait_dom_settled
from harness.runtime.types import MAX_SNAPSHOT_CHARS, RefItem, Snapshot

# Ngưỡng opacity dưới mức này được xem là phần tử tàng hình (bẫy giao diện ẩn khỏi mắt người dùng)
INVISIBLE_OPACITY = 0.05
_MAX_SETTLE_RETRIES = 3


def observe_page(page: Any, seq: int) -> Snapshot:
    """Thu thập `Snapshot` DOM/WAI-ARIA sạch từ trình duyệt (tách biệt hoàn toàn khỏi Working Memory).

    - Chờ DOM ổn định qua `wait_dom_settled` và kiểm lại nếu trang còn `busy` (`aria-busy="true"`)
      hoặc còn `pending_fetch > 0`.
    - Loại bỏ 100% phần tử tàng hình (`opacity < 0.05`) khỏi `snapshot["refs"]`.
    - Đính kèm đầy đủ `fingerprint` (`role|name|region`), `ax_tree` và giới hạn `text <= MAX_SNAPSHOT_CHARS`.
    """
    snap_id = f"s{seq}"

    wait_dom_settled(page, quiet_ms=150, timeout_ms=6000)
    raw = collect_raw(page, snap_id)

    for _ in range(_MAX_SETTLE_RETRIES):
        if not raw.get("busy") and int(raw.get("pending_fetch") or 0) == 0:
            break
        wait_dom_settled(page, quiet_ms=150, timeout_ms=3000)
        raw = collect_raw(page, snap_id)

    refs: list[RefItem] = []
    for it in raw.get("items") or []:
        opacity = float(it.get("opacity", 1.0))
        if opacity < INVISIBLE_OPACITY:
            continue
        role = str(it.get("role") or "")
        name = str(it.get("accessible_name") or "")
        region = str(it.get("region") or "Căn phòng")
        fingerprint = str(it.get("fingerprint") or f"{role}|{name}|{region}")
        refs.append({
            "ref": str(it["ref"]),
            "role": role,
            "name": name,
            "region": region,
            "in_dialog": bool(it.get("in_dialog", False)),
            "tag": str(it.get("tag") or ""),
            "input_type": str(it.get("input_type") or ""),
            "native_id": str(it.get("native_id") or ""),
            "autocomplete": str(it.get("autocomplete") or ""),
            "aria_invalid": bool(it.get("aria_invalid", False)),
            "described_by": str(it.get("described_by") or ""),
            "options": list(it.get("options") or []),
            "checked": it.get("checked"),
            # Thuộc tính cấu trúc ổn định (không phụ thuộc nhãn hiển thị): tên trường form, kiểu bàn phím, chữ trên nút.
            "name_attr": str(it.get("name_attr") or ""),
            "inputmode": str(it.get("inputmode") or ""),
            "required": bool(it.get("required", False)),
            "disabled": bool(it.get("disabled", False)),
            "text": str(it.get("text") or "")[:160],
            "href": str(it.get("href") or ""),
            "src": str(it.get("src") or ""),
            "opacity": opacity,
            "bbox": dict(it.get("bbox") or {}),
            "fingerprint": fingerprint,
        })

    return {
        "snapshot_id": snap_id,
        "refs": refs,
        "text": str(raw.get("text") or "")[:MAX_SNAPSHOT_CHARS],
        "ax_tree": aria_tree(page),
        "alerts": list(raw.get("alerts") or []),
        "statuses": list(raw.get("statuses") or []),
        "url": str(raw.get("url") or ""),
    }
