# Dataset

Đặt dataset huấn luyện tại đây với các cột:

- `text`: nội dung bài viết.
- `label`: `real`, `fake` hoặc `need_verification`.

Nên bổ sung metadata như `source_url`, `source_name`, `checked_by`, `checked_at` ở file quản lý dữ liệu riêng. Không đưa dữ liệu nhạy cảm vào repository.

## Dataset open source đã thêm

Thư mục `VFND-VFND-vietnamese-fake-news-datasets-a52319a` là VFND, gồm các bài tiếng Việt được phân loại `Fake` và `Real`. Script `merge_vfnd.py` chỉ lấy bài tiếng Việt có nội dung dài tối thiểu 20 ký tự, chuẩn hóa về các cột:

`title`, `text`, `label`, `source_url`, `source_domain`, `date_publish`, `dataset_source`.

Chạy lệnh sau để tạo dataset đã gộp:

```powershell
.\.venv\Scripts\python.exe merge_vfnd.py
```

Đầu ra là `data/dataset_merged.csv`. Dataset này có thể dùng để thử nghiệm; cần kiểm tra giấy phép và chất lượng nhãn trước khi dùng cho sản phẩm thương mại.

ViWikiFC được tải và chuẩn hóa bằng:

```powershell
.\.venv\Scripts\python.exe download_viwikifc.py
.\.venv\Scripts\python.exe merge_vfnd.py
```

Ánh xạ nhãn của ViWikiFC:

- `Supports` → `real`
- `Refutes` → `fake`
- `Not_Enough_Information` → `need_verification`

Lưu ý: ViWikiFC là dataset kiểm chứng mệnh đề với bằng chứng Wikipedia, không phải tập bài báo fake/real thuần túy. Vì vậy nên dùng nó cho module đối chiếu mệnh đề; nếu dùng cho bộ phân loại bài báo, cần đánh giá riêng và không trộn kết quả với nhãn bài báo mà không ghi rõ `dataset_source`.

## Một số nguồn mở để bổ sung dữ liệu

- VFND: https://zenodo.org/records/6590948
- ViFN Vietnamese Fake News Dataset: https://github.com/huynhtuan0106/ViFN-Vietnamese_Fake_New_Datasets_Ver2
- ViWikiFC: https://huggingface.co/datasets/High-Will/ViWikiFC
- RMDM Vietnamese Fake News: https://huggingface.co/datasets/nguyenthanhasia/RMDM_Vietnamese_Fake_News
- ViFactCheck: https://github.com/kyzhouhzau/ViFactCheck

Không gộp dữ liệu từ các nguồn này chỉ bằng cách đổi tên nhãn. Cần giữ `dataset_source`, kiểm tra định nghĩa nhãn và loại bỏ dữ liệu trùng trước khi huấn luyện.
