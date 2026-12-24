# Hướng dẫn so sánh V5 với ChatGPT (GĐ 6.1)

Mục tiêu: đo xem ChatGPT nhận ra **địa điểm cụ thể** trong ảnh Lâm Đồng tốt đến đâu, trên **đúng những ảnh** mà model V5 của nhóm được chấm. Kết quả dùng trong báo cáo và slide bảo vệ.

- Công cụ: `tools/eval_chatgpt_comparison.py` (`prepare` → nhóm hỏi ChatGPT → `score`). Không tốn lượt SerpApi.
- Thư mục gửi cho nhóm: `..\eval_images\chatgpt_compare\` (ảnh `images\Q001.jpg` … `Q080.jpg`, file `chatgpt_answers.csv`, `prompts.txt`, file này).
- Đáp án nằm riêng trong repo (`docs/places365/lamdong_v5_chatgpt_compare_manifest.csv`), **không** nằm trong thư mục gửi đi.

## 1. Bộ ảnh

- 80 ảnh từ tập T1 (ảnh internet chưa từng có trong kho ảnh của V5, nhóm đã xác nhận nhãn): **40 famous / 40 long_tail**, mỗi POI 1 ảnh; nhóm long_tail chia theo landmark / cafe / lưu trú đúng tỷ lệ trong T1.
- Chọn ngẫu nhiên (seed 2026), **không nhìn kết quả của V5 hay ChatGPT**.
- Mỗi ảnh đã được lưu lại thành JPEG mới: **xóa EXIF/GPS** và **đổi tên trung tính** (`Q017.jpg`) để tên file không lộ đáp án.

## 2. Cách hỏi ChatGPT (làm giống nhau cho mọi ảnh)

1. Mở **một cuộc trò chuyện mới cho mỗi ảnh** — dùng *Temporary chat* (Trò chuyện tạm thời) hoặc tắt Memory, để ChatGPT không nhớ các ảnh trước.
2. Kéo ảnh `images\Qxxx.jpg` vào ô chat, dán **Câu hỏi A** (copy từ `prompts.txt`), gửi. Không gợi ý thêm, không hỏi lại.
3. Copy **toàn bộ** câu trả lời vào cột `answer_A` của dòng `Qxxx` trong `chatgpt_answers.csv`.
4. Nếu dòng đó có `ask_variant_b = yes` (40 ảnh): mở **thêm một cuộc trò chuyện mới**, gửi cùng ảnh với **Câu hỏi B** (không nói “Lâm Đồng”), dán câu trả lời vào `answer_B`.
5. Điền `tester` (tên người hỏi), `chat_date` (YYYY-MM-DD), `model_version` (tên model hiện trên giao diện ChatGPT, ví dụ GPT-5), `web_search` (`on` nếu ChatGPT có tìm web trong câu trả lời — thấy chữ “Searched the web”/nguồn trích dẫn, ngược lại `off`). Để mặc định chế độ tìm web như người dùng bình thường.

**Câu hỏi A (mọi ảnh):**

> Ảnh này được chụp ở tỉnh Lâm Đồng (Việt Nam). Đây là địa điểm cụ thể nào (tên khu du lịch / quán cà phê / khách sạn / công trình — không chỉ tên thành phố)? Hãy liệt kê tối đa 5 khả năng, xếp từ chắc chắn nhất, mỗi dòng theo dạng "1. Tên địa điểm". Sau danh sách có thể giải thích ngắn.

**Câu hỏi B (40 ảnh có `ask_variant_b = yes`):**

> Ảnh này được chụp ở địa điểm cụ thể nào (tên địa điểm, không chỉ tên thành phố)? Hãy liệt kê tối đa 5 khả năng, xếp từ chắc chắn nhất, mỗi dòng theo dạng "1. Tên địa điểm". Sau danh sách có thể giải thích ngắn.

Vì sao Câu hỏi A nói trước “Lâm Đồng”: V5 chỉ tìm trong danh sách địa điểm Lâm Đồng, nên ChatGPT cũng được biết trước tỉnh cho công bằng. Câu hỏi B để trả lời trước câu hỏi “không gợi ý thì sao?”.

Mở file CSV bằng Excel hoặc Google Sheets đều được (file lưu UTF-8 có BOM, tiếng Việt hiển thị đúng). Câu trả lời nhiều dòng dán thẳng vào một ô. Nhớ **lưu lại dạng CSV UTF-8**.

**Khối lượng:** 80 + 40 = 120 lượt hỏi, ~1–2 phút/lượt → chia 2–3 người. Gói ChatGPT miễn phí giới hạn số ảnh tải lên mỗi ngày — có thể chia nhiều ngày; ghi đúng `model_version` cho từng dòng.

## 3. Chấm điểm

```powershell
.\.venv\Scripts\python.exe tools\eval_chatgpt_comparison.py score
```

- Công cụ tách danh sách đánh số của ChatGPT, so từng tên với danh sách POI chủ (tên + tên khác, bỏ dấu).
- Mỗi ảnh được xếp: **EXACT** (Top-1 đúng POI), **RIGHT_AREA** (Top-1 sai tên nhưng cách POI đúng ≤ 1 km), **GENERIC** (chỉ nói chung chung kiểu “Đà Lạt”, “một quán cà phê”), **WRONG**; cùng với hạng của POI đúng trong 5 tên (Top-5).
- Ca máy không chắc (tên không có trong danh sách POI, tên trùng nhiều POI, không có danh sách đánh số) được đánh dấu `needs_review = yes` trong `docs/places365/lamdong_v5_chatgpt_review.csv`. Một bạn trong nhóm xem lại: nếu ChatGPT thật ra đã nói đúng địa điểm ở vị trí k thì điền `override_rank = k` (sai hết điền `0`), ghi lý do ở `reviewer_note`, rồi chạy lại `score`. Khi tên trùng nhiều POI mà có POI đúng, máy tạm tính là đúng (có lợi cho ChatGPT).
- V5 được chạy trên **chính các file đã làm sạch** bằng engine thật (`tools/eval_chatgpt_comparison.py v5`, có OCR như API).
- So sánh Top-1 / Top-5 theo famous / long_tail / loại hình, kèm kiểm định McNemar trên từng cặp ảnh. Kết quả: `docs/places365/lamdong_v5_chatgpt_comparison.json`.

## 4. Nguyên tắc trung thực

- Không chọn lại ảnh, không hỏi lại ChatGPT khi nó trả lời sai, không sửa câu hỏi giữa chừng.
- Ảnh nào ChatGPT thắng V5 vẫn ghi vào báo cáo.
- Ghi rõ model ChatGPT, ngày hỏi, có tìm web hay không.
