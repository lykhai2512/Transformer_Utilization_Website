
# Transformer Utilization Website

Project phục vụ bài toán phân tích và xây dựng mô hình Transformer trên dữ liệu văn bản tiếng Việt. Dữ liệu đầu vào chứa nội dung bình luận trong cột `free_text` và nhãn trong cột `label_id`.

## Cấu trúc thư mục

```text
Transformer_Utilization_Website/
├── README.md
├── data/
│   ├── teencode.json       # Từ điển chuyển teencode sang tiếng Việt chuẩn
│   ├── test.csv            # Dữ liệu test
│   ├── raw/
│   │   ├── train.csv       # Dữ liệu huấn luyện
│   │   └── eval.csv        # Dữ liệu đánh giá
│   └── cleaned/            # Nơi lưu dữ liệu sau khi làm sạch
└── src/
	├── models/             # Mã và artefact của các mô hình
	└── preprocess/
		├── preprocess.py   # Pipeline tiền xử lý văn bản
		└── eda.ipynb       # Phân tích khám phá dữ liệu
```

### Định dạng dữ liệu

Các file CSV chính có cấu trúc:

| Cột | Ý nghĩa |
| --- | --- |
| `free_text` | Nội dung văn bản tiếng Việt cần xử lý |
| `label_id` | Nhãn số của mẫu dữ liệu |

## Quá trình preprocess

Pipeline được cài đặt trong `src/preprocess/preprocess.py`, thông qua hàm `preprocess_text(text)`. Các bước được thực hiện theo thứ tự:

1. **Kiểm tra kiểu dữ liệu:** đầu vào phải là một chuỗi (`str`).
2. **Chuẩn hóa Unicode:** đưa văn bản về dạng NFC để các ký tự tiếng Việt có biểu diễn thống nhất.
3. **Chuyển chữ thường:** chuyển toàn bộ văn bản sang lowercase.
4. **Chuẩn hóa khoảng trắng quanh emoji:** thêm khoảng trắng trước và sau emoji để emoji được tách thành token riêng.
5. **Rút gọn ký tự lặp:** các chữ cái lặp liên tiếp được rút gọn còn một ký tự. Ví dụ: `koooo` trở thành `ko` ở bước này.
6. **Mở rộng teencode:** đọc `data/teencode.json` và thay thế các token teencode có trong từ điển. Việc thay thế được thực hiện theo từng token, đồng thời giữ lại khoảng trắng gốc.
7. **Chuẩn hóa khoảng trắng:** gộp nhiều khoảng trắng thành một khoảng trắng và loại bỏ khoảng trắng ở đầu/cuối chuỗi.

### Ví dụ

```python
from src.preprocess.preprocess import preprocess_text

text = "M.n ơi cho mik hỏi cái này dc koooo ❤️❤️❤️"
clean_text = preprocess_text(text)
print(clean_text)
```

Kết quả phụ thuộc vào nội dung của `data/teencode.json`; các từ như `mik`, `dc` hoặc `koooo` sẽ được chuẩn hóa khi có ánh xạ tương ứng trong từ điển.

## Chạy thử pipeline

Hiện tại `preprocess.py` có sẵn một số câu ví dụ trong khối `__main__`. Có thể chạy từ thư mục `src/preprocess`:

```powershell
cd src/preprocess
python preprocess.py
```

Chương trình sẽ in ra văn bản gốc và văn bản sau tiền xử lý. Script hiện chỉ xử lý từng chuỗi văn bản mẫu, chưa tự động đọc hoặc ghi các file CSV.

## Ghi chú

- `preprocess.py` sử dụng thư viện chuẩn của Python (`json`, `re`, `unicodedata`, `pathlib`), nên hiện chưa cần cài thêm package.
- Đường dẫn mặc định tới từ điển teencode là `../../data/teencode.json`, vì vậy nên chạy script từ `src/preprocess` hoặc truyền đường dẫn phù hợp khi sử dụng các hàm liên quan.
- Dữ liệu sau khi làm sạch có thể được lưu trong `data/cleaned/`; mã mô hình được phát triển trong `src/models/`.
