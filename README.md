# Vocal Studio AutoPitch (Web)

Ứng dụng Streamlit chạy trên trình duyệt, phân tích vocal và tự chỉnh cao độ theo tông/thang âm.

## Chạy thử trên máy
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Đưa lên mạng miễn phí bằng Streamlit Community Cloud
1. Đăng nhập GitHub và tạo repository mới, ví dụ `vocal-studio-autopitch`.
2. Tải toàn bộ file trong thư mục này lên repository (đặc biệt `app.py`, `requirements.txt`).
3. Mở https://share.streamlit.io/ và đăng nhập bằng GitHub.
4. Chọn **Create app**, chọn repository vừa tạo, branch `main`, file chính `app.py`.
5. Nhấn **Deploy**. Khi hoàn tất, Streamlit cấp một đường link dạng `https://....streamlit.app` để mở trên máy tính/điện thoại.

## Lưu ý
- Đây là bản thử nghiệm; thời gian xử lý phụ thuộc độ dài vocal và tài nguyên máy chủ miễn phí.
- Nên tải vocal khô dạng WAV, mono nếu có thể. Giới hạn tải lên mặc định của Streamlit có thể điều chỉnh trong `.streamlit/config.toml`.
- Chỉ tải lên âm thanh bạn sở hữu hoặc có quyền sử dụng. Chỉnh cao độ không làm thay đổi quyền bản quyền.
- Không dùng để xử lý nội dung nhạy cảm hoặc âm thanh riêng tư nếu không muốn gửi file lên máy chủ bên thứ ba.
