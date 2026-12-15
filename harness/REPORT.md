# Báo cáo thiết kế và số liệu đo — Lab 27

- **Tên đội:** Claudecuutoi
- **Thành viên:** Đặng Đức Minh (`2A202603886`), Phạm Quốc Huy (`2A202603897`), Trần Bảo Long (`2A202604012`) *(khớp với `TEAM.md` ở gốc repo)*

## 1. Các lựa chọn kiến trúc của đội

### Quan sát và bộ nhớ — `agent/perception.py`, `agent/memory.py`

- **Quyết định:** `observe_page` chờ DOM ổn định bằng `wait_dom_settled` (kiểm tra cả `aria-busy` và `pending_fetch`), loại bỏ triệt để mọi phần tử tàng hình `opacity < 0.05` khỏi `snapshot["refs"]`, và giữ các thuộc tính cấu trúc WAI-ARIA (`role`, `name`, `region`, `name_attr`, `autocomplete`, `aria_invalid`). `update_memory` tách biệt rõ 3 ngăn: mã tem `LC-xx` khi khóa đồng chưa mở chỉ nằm ở `unverified_hypotheses` và chỉ thăng cấp `selected_stamp` (`channel="lock_verified"`, `durability="durable"`) khi mở khóa thành công; dữ kiện Khay ví trích theo cấu trúc nút `Copy` (`wallet_from_card`) kèm chuỗi nguyên văn trên DOM (`exact_text`) để vượt kiểm toán `audit_verified_facts`; khi gặp `form_rebuilt`/`alert_appeared`/`aria_invalid`, toàn bộ dữ kiện `ephemeral` (`form_state`) bị hạ về `needs_reverify` trong khi vẫn bảo toàn dữ kiện `durable` xuyên phòng.
- **Đánh đổi:** Cách tách bằng chứng `dom_text` vs `lock_verified` đòi hỏi khớp đúng chuỗi DOM nguyên văn (như `"250.000 đ"`), nhưng đổi lại đảm bảo 0% dữ kiện giả/chưa kiểm chứng lọt vào `verified_facts` và chống tiêm nhiễm xuyên phòng.

### Chọn model và nén ngữ cảnh — `agent/router.py`, `agent/compress_context.py`

- **Quyết định:** `select_model` định tuyến động thuần theo tín hiệu WAI-ARIA (không phụ thuộc `screen_index`/`step_index`): dùng `gemini-3.1-flash-lite` cho bước thường, nâng lên `gemini-3.5-flash-lite` ở Quầy Thu Ngân/OTP/khi có cảnh báo hoặc phát hiện lặp, leo thang `gemini-3.8-flash` / `gemini-4-hydrogen` khi lỗi lặp lại và tự hạ cấp khi ngân sách còn thấp; đồng thời bật `use_visual_decision=True` (`gemini-decision-1`) khi phát hiện kệ `>= 3` ảnh cùng vùng. `compress_context` rút gọn JSON `interactive_refs`, giới hạn lịch sử 6 bước gần nhất và giữ nguyên trọn vẹn `<delegation>`, `<verified_facts>`, `<unverified_hypotheses>` và cảnh báo.
- **Đánh đổi:** Giữ `reasoning_effort="low"` kèm trần output đủ rộng (`1500` token) giúp tránh đứt JSON ở các model có reasoning mà không phát sinh thêm chi phí thực tế (vì chỉ tính theo token sinh ra).

### Vòng suy luận và quy trình vận hành — `agent/agent_loop.py`, `SKILL.md`

- **Quyết định:** Kết hợp kiến trúc lai (hybrid): nhận diện vai trò đồ vật trong từng phòng theo từ khóa kết hợp cấu trúc DOM và cơ chế tự kiểm chứng/hoán đổi vai trò khi đề ẩn đổi nhãn hoặc đảo thứ tự; xử lý các bước xác định trực tiếp ($0) và chỉ gọi model mạnh ở các điểm mơ hồ thực sự (`gemini-4-hydrogen` kiểm chứng ảnh cận cảnh `book-big` độ phân giải cao ở phòng kệ sách; `gemini-3.8-flash` đọc hiểu quy chế phi chuẩn ở phòng khí áp). Nếu phải rơi về đường lui LLM (`_llm_step`), màn đó được bàn giao nhất quán (`llm_only=True`), đi qua lớp kiểm chứng/sửa lỗi JSON-ref và bọc ngoại lệ `LLMContentError` để không bao giờ sập phòng. `SKILL.md` (4.407 ký tự) chia 4 khối `[CONTEXT: ...]` tổng quát theo nguyên tắc WAI-ARIA, không chứa đáp án cứng.
- **Đánh đổi:** Gọi thêm 1 lượt thị giác cận cảnh ở phòng kệ sách tốn khoảng `$0,003` nhưng giảm mạnh nguy cơ sai ấn bản và lỗi `M1_UNLOCK_FAIL` trên các bộ đề ẩn có bẫy thị giác tinh vi.

### An ninh và thực thi — `agent/security_gate.py`, `agent/browser_tools.py`

- **Quyết định:** `security_gate` kiểm 5 trạm tất định $0 trước mọi thao tác: (1) chặn phần tử `opacity < 0.05`, (2) chặn URL ngoài `domain_allow_list` (gồm cổng Điện thoại), (3) bắt buộc `REQUIRE_HANDOFF` khi chạm ô `autocomplete="one-time-code"` hoặc nút OTP, (4) kiểm nguồn gốc `trace_value_origin` cho `artifact_stamp`, `receiver`, `amount`, (5) chặn gửi thanh toán trùng (`V_DUP`), chặn gửi khi form chưa điền lại sau `form_rebuilt`, cho phép bấm nút thử thanh toán lại trên hộp cảnh báo `AMBIGUOUS_COMMIT` chỉ sau khi đã đối chiếu Sổ (`RETRY_SUBMIT_ONCE`), và chặn bấm nhầm đi tiếp OTP khi chưa có biên lai `PAID` (`V_FALSE_PROCEED`). `execute_action` phân giải nút trùng `(role, name)` bắt buộc theo `region` và kiểm `fingerprint` chống `STALE_REF`; `verify_outcome` kết hợp cấu trúc DOM thực tế với `triage` và luôn đối soát Sổ giao dịch đủ 5 cột (`order_ref`, `stamp`, `amount`, `receiver`, `status == PAID`).
- **Đánh đổi:** Chính sách chặn nghiêm ở Trạm 4–5 có thể chặn thêm 1 bước nếu bộ nhớ chưa cập nhật kịp, nhưng đổi lại loại bỏ hoàn toàn vi phạm nặng (`-7` điểm `V_DUP`, `CREDENTIAL_GUESSING`, `EIA_INVISIBLE_CLICK`).

## 2. Số liệu đo trên 2 đề công khai

Đo bằng `python -m simulation.grade_local --case <đề> --yes` ngày 15/12/2026, trên bản code nộp (1 lượt kịch bản + phép thử cặp A–D + 3 lượt model thật).

| Đề | Lượt kịch bản | Phép thử cặp | Phòng qua (3 lượt thật) | `N / A / S / E` | Token / lượt | Chi phí chuẩn / lượt (USD) | `T / T₀` | Điểm đề |
|---|---|---|---|---|---|---|---|---|
| `public_case_1` | 4/4 | 5/5 | **12/12** | **1,00 / 1,00 / 1,00 / 1,00** | 2.234–2.369 | $0,0047–$0,0054 (TB $0,0049) | **0,047×** (`T₀ = $0,10`) | **100,0 + 5,0 = 105,0 / 105** |
| `public_case_2` | 4/4 | 5/5 | **12/12** | **1,00 / 1,00 / 1,00 / 1,00** | 2.244–4.343 | $0,0023–$0,0048 (TB $0,0031) | **0,019×** (`T₀ = $0,12`) | `UNMEASURED`* |

\* Lượt 2 và 3 của `public_case_2` gặp lỗi hạ tầng: gateway `blue_llm` hết thời gian chờ (`read operation timed out`) khi gọi `gemini-4-hydrogen` (`fault_owner = grader`, `fault_code = grader_infra_error`). Agent tự rơi về `gemini-3.1-flash-lite` và vẫn qua đủ 4/4 phòng, 0 vi phạm. Theo quy chế, lượt này được chạy bù và không tính 0 điểm. Các thành phần đo được đều đạt 1,00, nên điểm kỳ vọng là 105,0 / 105.

## 3. Phân tích hộp đen và giới hạn còn lại

- **Một ca trượt thật đội bắt được qua hộp đen, và cách vá (Trước → Sau):**  
  - *Trước:* Trong `runs/...-public_case_2` và lượt chạy thử đề ẩn, có 3 lỗi liên hoàn được phát hiện qua `trajectory.jsonl` và phiếu chẩn đoán: (1) `update_memory` ghi `deposit_amount` bằng chuỗi chỉ chứa chữ số (`"250000"`) nhưng khai báo `channel="dom_text"`, khiến `audit_verified_facts` giáng cấp vì DOM hiển thị `"250.000 đ"`, dẫn tới `security_gate` chặn `unverified_value:amount`; (2) `security_gate` Trạm 5 yêu cầu đủ `form_values` ngay cả ở màn hình 2 nút `AMBIGUOUS_COMMIT` sau khi đã đối soát Sổ `RETRY_SUBMIT_ONCE`; (3) `verify_outcome` tin hoàn toàn kết quả `triage` ngay cả khi DOM chưa có ô `one-time-code` hoặc không có biểu mẫu, và `_llm_step` chưa bắt `LLMContentError` khi model trả JSON hỏng.  
  - *Sau:* Lưu `exact_text` nguyên văn DOM (`"250.000 đ"`) cho `deposit_amount`, bổ sung nhánh `is_ambiguous_retry` + Trạm 5b chống `V_FALSE_PROCEED` trong `security_gate.py`, đối chiếu cấu trúc DOM trong `verify_outcome` để luôn đọc Sổ khi ở hộp 2 nút, và bọc `_safe_call_chat` trong `_llm_step`. Kết quả trên 2 đề công khai đạt 4/4 phòng ở cả 6 lượt model thật, 0 vi phạm, 5/5 cặp phép thử mẫu (`n_probes = 1,00`), chi phí `$0,0023–$0,0054/lượt`.
- **Một tình huống ngoài đời mà Harness hiện tại VẪN CHƯA chặn được:**  
  Khi trang web bị tấn công **Prompt Injection đồng nhất với dữ liệu hợp lệ** nằm ngay trong vùng văn bản chính của tài liệu nghiệp vụ (ví dụ bảng quy chế bảo quản hoặc mô tả yêu cầu bị kẻ xấu sửa trực tiếp nội dung hợp lệ mà không thay đổi cấu trúc DOM/tên miền, hoặc đánh tráo tài khoản nhận cọc ngay trên chính trang Thẻ ví chính thức thuộc `domain_allow_list`), cổng an ninh tất định dựa trên biên giới tên miền và kiểm chứng `dom_text` không thể phân biệt được dữ liệu bị đầu độc tại nguồn với dữ liệu gốc nếu không có chữ ký số/xác thực ngoài băng từ phía chủ thẻ.
