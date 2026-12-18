# Mạng Nơ-ron Đồ thị trong Hệ thống Khuyến nghị Hiện đại: Học cộng tác Thiết bị – Đám mây cho Mạng Nơ-ron Đồ thị

*(Graph Neural Networks in Modern Recommender Systems – Device-Cloud Collaborative Learning for Graph Neural Networks)*

Đồ án cuối kỳ môn **IE233 – Phân tích và Mô hình Mạng xã hội** (Trường Đại học Công nghệ Thông tin – ĐHQG TP.HCM, HK1 2026–2027) — **Bài tập 02**.

## Nhóm thực hiện (Lớp `CN1.K2024.2` — Seminar `23/12/2026`, STT 5)
| STT | Họ và tên | MSSV | Vai trò | Phân công chính | Đóng góp |
| :-: | :--- | :-: | :--- | :--- | :-: |
| 1 | Nguyễn Duy Nhiệm | `24730129` | Thành viên | Kiến trúc Thiết bị – Đám mây, `01_prepare_data.py`, `04_device_tflite.py`, `06_demo_streamlit.py`, tổng hợp báo cáo | 33,33% |
| 2 | Lê Minh Tiến | `24730145` | Thành viên | Phân tích mạng xã hội (`02_sna_analysis.py`), mô hình LightGCN & GraphSAGE tầng Đám mây (`03_cloud_pyg_models.py`), Chương 2–3 | 33,33% |
| 3 | La Văn Tiến | `24730144` | Thành viên | Thực nghiệm so sánh 10 cấu hình TFLite, lượng tử hóa INT8, phân tích $\gamma_u$, t-SNE & tình huống mẫu (`05_evaluate_and_plot.py`), Slide 16:9 | 33,33% |

**Giảng viên hướng dẫn:** ThS. Hà Lê Hoài Trung

---

## Kiến trúc & Dữ liệu
- **Bộ dữ liệu:** Amazon Product Data — Digital Music 5-core (UCSD 2018) kèm siêu dữ liệu `meta_Digital_Music.json.gz`.
- **Tiền xử lý & Giao thức chia dữ liệu:** Khử trùng lặp cặp `(user, item)`, lọc ngưỡng tương tác (`min_inter >= 8`) và lọc sản phẩm (`min_cloud_deg >= 2`, lặp 10 vòng đến khi hội tụ), thu được **5.269 thiết bị**, **9.938 sản phẩm**, **83.175 tương tác** (`67.368` cạnh trên đồ thị toàn cục ở Đám mây, `43.357` cạnh vô hướng giữa các sản phẩm). Dữ liệu được chia theo trục thời gian (`[:-3]` / `[-2]` / `[-1]`) với tập ứng viên cố định `1-vs-99` (`seed = 42`).
- **Tầng Đám mây (PyTorch Geometric):** Huấn luyện LightGCN (3 lớp `LGConv`, đạt giá trị kiểm định tốt nhất tại Epoch 25) và so sánh với GraphSAGE (2 lớp `SAGEConv`); nén bảng biểu diễn sản phẩm toàn cục (`d = 64`) từ `35.382,59 KB` (`34,55 MB`) dạng JSON thô xuống **`640,54 KB` INT8** (**giảm `98,19%`**).
- **Tầng Thiết bị (TensorFlow Lite):** `DeviceEncoderModule` sử dụng cơ chế **Time-Aware Attention** trên đồ thị con cục bộ (1-hop `M1 = 5`, 2-hop `M2 = 12`) kết hợp cổng hợp nhất thích nghi $\gamma_u$, đóng gói thành 6 tệp `.tflite` (`FP32` `56,25 KB` $\rightarrow$ `FP16` `33,55 KB` $\rightarrow$ **`INT8` `21,67 KB`**).

## Kết quả thực nghiệm (tập kiểm thử `5.269` truy vấn trên `tf.lite.Interpreter`)
| Mô hình / Cấu hình | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 | Dung lượng (KB) | Độ trễ (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Popularity (Baseline) | 0,1528 | 0,1072 | 0,2382 | 0,1345 | — | — |
| Cloud-Only (PyG GraphSAGE) | 0,2606 | 0,1766 | 0,3887 | 0,2177 | — | — |
| Cloud-Only (PyG LightGCN) | 0,3671 | 0,2540 | 0,4986 | 0,2967 | — | — |
| Device-Only (Local Content) | 0,1784 | 0,1218 | 0,2615 | 0,1485 | — | — |
| Device-Cloud (1-hop, FP32) | 0,4211 | 0,3063 | 0,5333 | 0,3425 | 56,25 | 0,0801 |
| Device-Cloud (1-hop, FP16) | 0,4211 | 0,3063 | 0,5335 | 0,3425 | 33,55 | 0,0677 |
| **Device-Cloud (1-hop, INT8)** | **0,4211** | **0,3068** | **0,5337** | **0,3431** | **21,67** | **0,0653** |
| Device-Cloud (2-hop, FP32) | 0,4130 | 0,2988 | 0,5284 | 0,3359 | 56,25 | 0,0693 |
| Device-Cloud (2-hop, FP16) | 0,4132 | 0,2989 | 0,5284 | 0,3359 | 33,55 | 0,0684 |
| **Device-Cloud (2-hop, INT8)** | **0,4128** | **0,2989** | **0,5284** | **0,3361** | **21,67** | **0,0696** |

- **Khả năng thích nghi của $\gamma_u$ trên nhóm người dùng biến động mạnh (High Drift, chiếm 35% = `1.844` người dùng, $\cos \le 0,3333$):** với cấu hình `1-hop INT8`, giá trị $\gamma_u = 0,8915$ giúp `NDCG@10` tăng **`+33,58%`** (`0,1784` $\rightarrow$ `0,2383`).
- **Tình huống minh họa (`A16C4WEP3NSNWL`, Index `232`):** độ tương đồng $\cos = -0,1795$, cổng $\gamma_u = 0,9996$ đưa sản phẩm mục tiêu `B00V94HFI6` từ hạng **`100/100`** (Cloud-Only) lên hạng **`1/100`**.

---

## Cấu trúc thư mục
```text
IE233-Device-Cloud-GNN/
├── README.md
├── requirements.txt
├── run_pipeline.py                # Chạy toàn bộ pipeline thực nghiệm từ bước 01 đến 05
├── source_code/
│   ├── 01_prepare_data.py         # Tiền xử lý dữ liệu, lọc đồ thị và chia tập theo thời gian
│   ├── 02_sna_analysis.py         # Phân tích đặc trưng mạng, độ đo trung tâm và khám phá cộng đồng (NetworkX)
│   ├── 03_cloud_pyg_models.py     # Huấn luyện LightGCN & GraphSAGE tầng Đám mây (PyG) và nén FP32/FP16/INT8
│   ├── 04_device_tflite.py        # Huấn luyện DeviceEncoderModule và xuất 6 tệp .tflite
│   ├── 05_evaluate_and_plot.py    # Đánh giá 10 cấu hình trên tf.lite.Interpreter và xuất 12 biểu đồ 300 DPI
│   ├── 06_demo_streamlit.py       # Ứng dụng minh họa gợi ý sản phẩm âm nhạc bằng Streamlit
│   ├── data/                      # Dữ liệu gốc (.json.gz), processed_data.npz, meta_stats.json, id_mappings.json
│   └── outputs/                   # figures/ (12 ảnh PNG 300 DPI), models/ (.npy/.npz/.tflite), *.json, *.csv
├── BaoCao_CuoiKy_IE233_BT02_24730129_24730145_24730144.docx
└── Slide_BaoCao_IE233_BT02_24730129_24730145_24730144.pptx
```

## Hướng dẫn cài đặt và thực thi
```powershell
pip install -r requirements.txt

# Chạy toàn bộ pipeline thực nghiệm (từ thư mục gốc)
python -u run_pipeline.py

# Khởi chạy ứng dụng minh họa Streamlit
streamlit run source_code/06_demo_streamlit.py
```
