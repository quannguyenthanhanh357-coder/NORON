# CNN nhận diện màu sắc

Project chạy file `cnn_color_main.py` để huấn luyện mô hình CNN nhận diện 3 màu cơ bản: đỏ, xanh lam và xanh lục. Code đã được căn theo nội dung trong `baocaonoron/baocaonoron.md`.

## Cấu trúc thư mục

Trước khi chạy, đặt dữ liệu theo đúng cấu trúc sau:

```text
NeuralColor/
├── cnn_color_main.py
├── requirements.txt
├── train/
│   ├── Mau_Do_train/
│   ├── Mau_Lam7_train/
│   └── Mau_Luc_train/
├── test/
│   ├── Mau_Do_ktra/
│   ├── Mau_Lam_ktra/
│   └── Mau_Luc_ktra/
└── data/
    └── ảnh dùng để thử dự đoán
```

Mỗi thư mục con trong `train/` và `test/` chứa ảnh tương ứng với tên màu của thư mục đó.

## Cài đặt

Mở terminal tại thư mục project, sau đó chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Nếu không dùng môi trường ảo, có thể chỉ chạy:

```powershell
pip install -r requirements.txt
```

## Chạy chương trình

Chạy file chính:

```powershell
python cnn_color_main.py
```

Chương trình sẽ:

1. **Lần đầu chạy:** đọc `train/` và `test/`, huấn luyện 12 epoch, lưu model vào `cnn_color_model.keras`.
2. **Các lần sau:** tải model đã lưu, vào thẳng phần dự đoán (không train lại).
3. Resize ảnh về `64x64`, yêu cầu nhập đường dẫn ảnh để kiểm tra.

Train lại từ đầu (khi đổi dataset hoặc muốn huấn luyện mới):

```powershell
python cnn_color_main.py --retrain
```

Ví dụ khi chương trình hỏi đường dẫn ảnh:

```text
Nhap duong dan(Ex: D:\Noron\NeuralColor\data\image (26).jpg):
```

Nhập đường dẫn đầy đủ tới ảnh cần kiểm tra, ví dụ:

```text
D:\Noron\NeuralColor\data\image (26).jpg
```

Sau khi dự đoán, chương trình sẽ hiển thị ảnh và in kết quả dạng:

```text
Mau du doan: Mau_XanhLam
```

Nhập `Y` để kiểm tra ảnh khác, hoặc nhập `N` để thoát.

## Lưu ý

- Tên thư mục dữ liệu cần đúng như phần cấu trúc thư mục, vì code ép thứ tự class theo báo cáo.
- File `cnn_color_model.keras` là model đã huấn luyện; xóa file này hoặc dùng `--retrain` nếu muốn train lại.
- Ảnh **không phải** đỏ / xanh lam / xanh lục sẽ trả về `Khong nhan dien duoc` (ví dụ: vàng, cam, tím, trắng, đen).
- Nếu cửa sổ ảnh hiện ra, bấm phím bất kỳ trong cửa sổ ảnh để đóng và quay lại terminal.
- Nếu chạy trên máy chưa có Python, cần cài Python 3.10 hoặc 3.11 trước khi cài thư viện.
