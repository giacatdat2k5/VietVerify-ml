# VietVerify ML

Dịch vụ Machine Learning độc lập cho VietVerify. Phiên bản đầu tiên dùng TF-IDF + Logistic Regression để tạo baseline phát hiện dấu hiệu tin thật/tin giả.

## Cài đặt

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dữ liệu

Tạo file `data/dataset.csv` với hai cột bắt buộc:

```csv
text,label
"Nội dung bài viết...",real
"Nội dung bài viết...",fake
```

Nhãn hợp lệ: `real`, `fake`, `need_verification`.

Không dùng dữ liệu tổng hợp để đánh giá chính thức. Mỗi bài nên có nguồn và lý do gắn nhãn trong bộ dữ liệu quản lý riêng.

## Huấn luyện

Để đọc trực tiếp các bài đã gắn nhãn trong trang Admin, đặt `ML_DATASET_API_KEY` giống backend rồi chạy:

```bash
python sync_dataset.py --url https://vietverify-backend.onrender.com --key "$env:ML_DATASET_API_KEY"
python train.py --data data/dataset.csv
```

Hoặc đồng bộ và huấn luyện trong một lệnh:

```bash
python train.py --sync-url https://vietverify-backend.onrender.com --sync-key "$env:ML_DATASET_API_KEY"
```

Backend cần có biến môi trường `ML_DATASET_API_KEY`. Chỉ các bài có nhãn `real`, `fake` hoặc `need_verification` mới được trả về; không cần xuất Excel thủ công.

```bash
python train.py --data data/dataset.csv
```

Model được lưu vào thư mục `models/`.

## Dự đoán

```bash
python predict.py --text "Nội dung cần phân tích"
```

## Chạy API

```bash
uvicorn api:app --reload --port 8001
```

Endpoint:

```http
POST /predict
Content-Type: application/json

{"text":"Nội dung cần phân tích"}
```

API chỉ đưa ra dự đoán từ mô hình. Kết luận tin giả của VietVerify vẫn cần kết hợp nguồn đối chứng ở backend chính.
