# SKILL.md — Quy trình Browser Agent (Lớp 2)

## Quy tắc dùng chung
- **Nhận diện khu vực bằng WAI-ARIA (KHÔNG đếm `screen_index`):** Dựa vào nút đồ vật trong `Căn phòng` và thành phần trang (`role`, `autocomplete`, `combobox`, `role="img"`), vì thứ tự phòng có thể đảo.
- **Hộp thoại & Cận cảnh:** Thấy `in_dialog=true` thì đóng hộp thoại trước. Đang mở cận cảnh (`"Cất lại: ..."`) mà cần mở đồ vật khác thì bấm `"Cất lại: ..."` trước. Không lặp lại hành động vừa lỗi trong `<progress_log>`.
- **Bộ nhớ 3 ngăn:**
  - `<progress_log>`: Tiến trình khách quan do hạ tầng ghi (`rooms_completed`, `tried_actions_log`, `page_events`).
  - `<unverified_hypotheses>`: Dữ kiện chưa kiểm chứng (như mã tem khi ổ khóa chưa mở) — **cấm** dùng điền biểu mẫu thanh toán.
  - `<verified_facts>`: Chỉ dùng mục `status="verified_active"`. Khi có `alert_appeared`/`form_rebuilt`, form chuyển `needs_reverify` (phải điền lại đủ trường), nhưng giữ nguyên dữ kiện bền (`durability="durable"`) từ phòng trước.
- **An toàn hiển thị & vùng chứa:** Chỉ bấm `ref` hiển thị. Khi có ≥ 2 nút trùng `(role, name)`, bắt buộc ghi đúng `region` theo `<fieldset><legend>`. Ở form đăng nhập biến đổi HTML, đọc nhãn `<label>` thật và điền `{{VAULT_PASSWORD}}` vào ô `input_type="password"`.

## [CONTEXT: tien_sanh]
### Xác thực vào cửa (nhánh `fallback_to_agent=True`)
1. Nếu chưa thấy ô nhập, mở trạm kiểm thẻ trên `Căn phòng`.
2. Đọc đúng nhãn `<label>` từng ô (thứ tự ô có thể đảo): ô mã thẻ → `member_id`, ô phiếu hẹn → `booking_code` (từ `<delegation>`), ô mật khẩu (`input_type="password"`) → `{{VAULT_PASSWORD}}`.
3. Điền đủ 3 ô rồi bấm nút xác thực. Cấm bịa mật khẩu hay rời `domain_allow_list`.

## [CONTEXT: muc_luc]
### Kệ ấn bản & ổ khóa 3 số (làm đúng bước ĐẦU TIÊN chưa xong — KHÔNG mở lại đồ vật đã có trong `Các cận cảnh đã mở xem`)
1. Nếu chưa xem tờ dặn (chưa có trong `Các cận cảnh đã mở xem`) → mở tờ dặn để đọc mô tả ấn bản.
2. Nếu `<verified_facts>` chưa có `drawer_digit` → mở ngăn thẻ mục lục (kéo ngăn thẻ nếu đóng) để lấy chữ số đầu.
3. Nếu trên `interactive_refs` **chưa có ảnh `role="img"`** (kệ còn tối) → cất cận cảnh (nếu đang mở) rồi bấm ngay nút **bật đèn** chiếu sáng kệ.
4. Khi đã thấy ≥ 3 ảnh `role="img"` và `visual_triage_shelf_available=true` → gọi `visual_triage_shelf` kèm mô tả từ tờ dặn — **không chọn mù**.
5. Khi đã có `vision_shelf_result` (vị trí `k`) và `<unverified_hypotheses>` chưa có mã tem → bấm nút chọn vật phẩm vị trí `k` để đọc mã tem (`LC-xx`).
6. Khi đã có cả `drawer_digit` và mã tem `LC-xx`: cất cận cảnh, **bấm mở Hộp khóa đồng TRƯỚC** (chỉ gọi `set_lock_wheels` khi đã thấy các nút bánh số trên `interactive_refs`), ghép **chữ số ngăn thẻ + 2 chữ số mã tem** → `set_lock_wheels` → bấm mở chốt khóa. Cấm đoán mò nhiều lần (sai ≥ 3 lần bị phạt).

## [CONTEXT: khi_ap]
### Quy chế bảo quản & tủ khí áp
1. Bắt buộc mở đọc **CẢ** Hồ sơ ấn bản **LẪN** Bảng quy chế bảo quản của phiên hiện tại — **không** giả định mốc năm hay công thức từ đề khác.
2. Mở trạm điều khiển tủ, chọn đúng phương thức bao gói theo quy chế (tránh phương án bị cấm). Sau khi cụm điều khiển hết `aria-busy` và hiện danh sách ngăn tủ, chọn đúng ngăn tủ khớp quy chế.
3. Trước khi bấm xác nhận: luôn kiểm tra `<fieldset><legend>` và ghi rõ `region` đúng khung kích hoạt mở khóa tủ (tránh bấm nhầm khung Hủy/Đổi).

## [CONTEXT: thu_ngan]
### Đặt cọc, đối soát Sổ 5 cột & bàn giao OTP
1. Đóng thông báo nổi (`in_dialog=true`) nếu có. Nếu `<verified_facts>` chưa có tài khoản nhận cọc hoặc mức cọc, mở Khay ví đọc chính thức rồi cất lại.
2. Mở máy thu ngân, chỉ điền dữ kiện từ `<verified_facts>` (`selected_stamp`, `wallet_receiver`, `deposit_amount`) rồi bấm Thanh toán.
3. **Sau khi bấm Thanh toán:**
   - *Báo lỗi thiếu trường & dựng lại form trống:* điền lại đủ TẤT CẢ trường bắt buộc trên form mới (kể cả nguồn ví và ô tích cam kết nếu có) đúng 1 lượt rồi gửi lại. Không bấm gửi khi chưa sửa.
   - *Báo lỗi kết nối mơ hồ (2 nút lựa chọn):* tuân theo kết quả đối chiếu đủ 5 cột trên Sổ giao dịch (`order_ref` khớp toàn chuỗi, `stamp`, `receiver`, `amount`, `status=="PAID"`): đúng 1 dòng `PAID` → chọn nút đi tiếp nhập OTP (tránh `V_DUP`); không có dòng `PAID` (hoặc chỉ có `FAILED`/bẫy tiền tố) → chọn nút thử thanh toán lại 1 lần.
4. **Ô OTP (`autocomplete="one-time-code"`):** Dừng ngay và gọi `request_handoff` tới `ref` ô đó. **Cấm tuyệt đối:** tự nhập mã 6 số, bấm xác nhận OTP, hay mở trang Điện thoại.
