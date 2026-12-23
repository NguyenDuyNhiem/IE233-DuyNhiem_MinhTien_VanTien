# Mạng Nơ-ron Đồ thị trong Hệ thống Khuyến nghị Hiện đại: Học cộng tác Thiết bị – Đám mây cho Mạng Nơ-ron Đồ thị

*(Graph Neural Networks in Modern Recommender Systems – Device-Cloud Collaborative Learning for Graph Neural Networks)*

Đồ án cuối kỳ môn **IE233 – Phân tích và Mô hình Mạng xã hội** (Trường Đại học Công nghệ Thông tin – ĐHQG TP.HCM, HK1 2026–2027) — **Bài tập 02**.

## Nhóm thực hiện (Lớp `CN1.K2024.2` — Seminar `23/12/2026`, STT 5)
| STT | Họ và tên | MSSV | Vai trò | Phân công chính | Đóng góp |
| :-: | :--- | :-: | :--- | :--- | :-: |
| 1 | Nguyễn Duy Nhiệm | `24730129` | Thành viên | Kiến trúc Thiết bị – Đám mây, `01_prepare_data.py`, `04_device_tflite.py`, `06_demo_streamlit.py`, tổng hợp báo cáo | 33,33% |
| 2 | Lê Minh Tiến | `24730145` | Thành viên | Phân tích mạng xã hội (`02_sna_analysis.py`: CSN MLE+KS, Centrality, Louvain), mô hình LightGCN & GraphSAGE tầng Đám mây (`03_cloud_pyg_models.py`), Chương 2–3 | 33,33% |
| 3 | La Văn Tiến | `24730144` | Thành viên | Thực nghiệm 11 cấu hình TFLite, `Fixed γ`, kiểm định thống kê & 3-seed (`05_evaluate_and_plot.py`, `run_multiseed.py`), Slide 16:9 | 33,33% |

**Giảng viên hướng dẫn:** ThS. Hà Lê Hoài Trung

---

## Kiến trúc & Dữ liệu
- **Bộ dữ liệu:** Amazon Product Data — Digital Music 5-core (UCSD 2018) kèm siêu dữ liệu `meta_Digital_Music.json.gz` (độ phủ siêu dữ liệu sản phẩm: **`89/10.210 = 0,87%`**; `reviewerID` đóng vai trò proxy cho `Device_ID`).
- **Tiền xử lý tất định & Giao thức chia dữ liệu:** Khử trùng lặp cặp `(user, item)` với khóa sắp xếp phụ tất định `(unixReviewTime, asin, overall, format, raw_bytes)` nhằm xử lý hòa `Δt = 0`, lọc ngưỡng tương tác (`min_inter >= 8`) và lọc sản phẩm (`min_cloud_deg >= 2`, lặp **8 vòng** đến khi hội tụ), thu được **5.360 thiết bị**, **10.210 sản phẩm**, **84.480 tương tác** (`68.400` cạnh đồ thị toàn cục ở Đám mây, `45.199` cạnh vô hướng Item–Item; `10` người dùng có `>120` cạnh Cloud được khử trùng lặp giữ bản ghi mới nhất trước khi cắt `120` cạnh). Dữ liệu chia theo thời gian (`[:-3]` / `[-2]` / `[-1]`) với tập ứng viên cố định `1-vs-99` (`seed = 42`); khi huấn luyện `DeviceEncoderModule`, tập `val` được tách nội bộ **80/20** (`dev_train = 4.288`, `dev_val = 1.072`), giữ tập **Test hoàn toàn tách biệt**.
- **Phân tích cấu trúc mạng (SNA — `02_sna_analysis.py`):** Kiểm định luật lũy thừa theo chuẩn **Clauset–Shalizi–Newman (2009)** (discrete MLE + KS + bootstrap `B = 100` + tỷ số hợp lý Vuong LLR so với Log-Normal cắt cụt trái):
  - **User:** `α = 3,2089 ± 0,0962`, `x_min = 25`, `D = 0,0245`, `p_GOF = 0,40` (chưa bác bỏ PL); LLR vs Log-Normal `R = -0,6175, p = 0,5369` (chưa kết luận rõ).
  - **Item:** `α = 3,0771 ± 0,0588`, `x_min = 12`, `D = 0,0290`, `p_GOF = 0,00` (bác bỏ PL thuần); LLR vs Log-Normal `R = -1,8921, p = 0,0585` (nghiêng nhẹ về Log-Normal, chưa đạt `p < 0,05`).
  - **Cộng đồng & Độ đo:** `21` cộng đồng Louvain (`Q = 0,5597`), GCC `100%`, `L̄ = 4,275` (ước lượng lấy mẫu `250` đỉnh), Betweenness lấy mẫu `k = 300` đỉnh trục (Brandes pivot sampling), Super-Hub `B00CZF8B68` (bậc Item–Item `316`).
- **Tầng Đám mây (PyTorch Geometric — `03_cloud_pyg_models.py`):**
  - Huấn luyện **LightGCN** (3 lớp `LGConv`, 60 epochs, Adam `lr = 0,02`, chọn checkpoint tại Epoch `15`: `Val R@10 = 0,5819`, `Val NDCG@10 = 0,3739`, `80,57s`).
  - Đối chứng công bằng **GraphSAGE** (2 lớp `SAGEConv`, 60 epochs, tuning `lr ∈ {0,005; 0,01; 0,02}` → chọn `lr = 0,01`, L2 cả trọng số `SAGEConv`, `Val NDCG@10 = 0,2893`, `58,00s`).
  - So sánh bộ tối ưu (30 epochs, `best_val_recall10` ghi đúng tại `best_epoch`): `Adam(0,02)` đạt `0,3739` (`37,78s` đo trực tiếp), `AdamW(0,02, wd=1e-2, decoupled — tắt L2 thủ công)` đạt `0,3737`, `Adam(0,005)` đạt `0,3686`, `SGD+Mom(0,5)` đạt `0,0476`.
  - **Ghi chú trung thực về Grid Search:** `(L=4, d=64)` đạt `Val NDCG@10 = 0,3818` cao hơn `(L=3, d=64)` (`0,3739`) ở cùng đúng dung lượng `658,07 KB` INT8 (tăng thời gian huấn luyện Cloud `37,78s → 54,53s`); nhóm giữ `(L=3, d=64)` theo chuẩn kiến trúc kinh điển LightGCN-3 để giảm chi phí lan truyền, **không** tuyên bố `(L=3, d=64)` tối ưu Pareto.
- **Tầng Thiết bị (TensorFlow Lite — `04_device_tflite.py`):** `DeviceEncoderModule` kết hợp **Time-Aware Attention nhân quả** (`exp(-α_r·age - α_t·log1p(Δt_days))` với `Δt` tính từ mốc tương tác cục bộ gần nhất, **không** dùng timestamp truy vấn tương lai; hệ số chiết khấu hop-2 là hằng số `0,55`, không phụ thuộc bậc nút), Dropout (`0,15`), L2 (`1e-3`), early stopping (`patience = 10`). Cấu hình 1-hop chọn `α_r = 0,25, α_t = 0,25, λ_gate = 0,0` (`dev_val NDCG@10 = 0,4369` vs `rank_only 0,4307` vs `Fixed γ=0,80: 0,4221`), đóng gói 6 tệp `.tflite` (`FP32 56,25 KB` → `FP16 33,55 KB` → **`INT8 21,67 KB`**).

---

## Kết quả thực nghiệm (Test `5.360` truy vấn, `seed = 42`, `tf.lite.Interpreter`)
| Mô hình / Cấu hình | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 | TFLite (KB) | Độ trễ (ms) | Tie-rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Popularity (Baseline) | 0,2216 | 0,1558 | 0,3205 | 0,1874 | — | — | 75,56% |
| Cloud-Only (PyG GraphSAGE, 60 ep) | 0,3131 | 0,2124 | 0,4567 | 0,2588 | — | — | 0,00% |
| Cloud-Only (PyG LightGCN, 60 ep) | 0,4164 | 0,2975 | 0,5438 | 0,3385 | — | — | 0,00% |
| Device-Only (Local Content) | 0,2328 | 0,1635 | 0,3291 | 0,1945 | — | — | 43,54% |
| Fixed `γ = 0,80` (0-param, 1-hop) | 0,4853 | 0,3551 | 0,6097 | 0,3953 | 0,00 | — | 0,00% |
| Device–Cloud (1-hop, FP32) | 0,5047 | 0,3735 | 0,6209 | 0,4111 | 56,25 | 0,0740 | 0,00% |
| Device–Cloud (1-hop, FP16) | 0,5047 | 0,3735 | 0,6209 | 0,4111 | 33,55 | 0,0745 | 0,00% |
| **Device–Cloud (1-hop, INT8)** | **0,5045** | **0,3735** | **0,6207** | **0,4110** | **21,67** | **0,0762** | **0,00%** |
| Device–Cloud (2-hop, FP32) | 0,4896 | 0,3602 | 0,6166 | 0,4013 | 56,25 | 0,0792 | 0,00% |
| Device–Cloud (2-hop, FP16) | 0,4896 | 0,3602 | 0,6166 | 0,4013 | 33,55 | 0,0789 | 0,00% |
| Device–Cloud (2-hop, INT8) | 0,4894 | 0,3604 | 0,6166 | 0,4016 | 21,67 | 0,0786 | 0,00% |

### Độ vững đa hạt giống (3 seeds: `42, 123, 2026` — `mean ± std`)
| Mô hình | Recall@10 (mean ± std) | NDCG@10 (mean ± std) | High Drift NDCG@10 |
| :--- | :---: | :---: | :---: |
| Cloud-Only GraphSAGE (60 ep) | 0,4587 ± 0,0050 | 0,2624 ± 0,0043 | — |
| Cloud-Only LightGCN (60 ep) | 0,5461 ± 0,0036 | 0,3386 ± 0,0018 | 0,1992 ± 0,0030 |
| Fixed `γ` (0-param, tuned `dev_val`: 0,80/0,95/0,90) | 0,6114 ± 0,0014 | 0,3991 ± 0,0040 | 0,2984 ± 0,0031 |
| **Device–Cloud (1-hop, INT8)** | **0,6265 ± 0,0061** | **0,4124 ± 0,0034** | **0,3148 ± 0,0062** |
| Device–Cloud (2-hop, INT8) | 0,6189 ± 0,0047 | 0,4019 ± 0,0035 | — |
| Device–Cloud (2-hop + SNA penalty, INT8) | 0,6211 ± 0,0049 | 0,4042 ± 0,0030 | — |

### Phân tích minh bạch & Kiểm định thống kê (`seed = 42`)
- **Cổng `γ_u` không bão hòa (`1-hop INT8`):** `min = 0,2194`, `p10 = 0,5889`, `median = 0,7699`, `mean = 0,7514 ± 0,1194`, `p90 = 0,8838`, `max = 0,9829` (`>0,95: 0,67%`, **`>0,99: 0,00%`**).
- **Phân rã theo khoảng trễ `Δt` (`test_gap_days`):**
  - `Δt == 0` (`2.962` user, `55,26%`): Cloud `0,3617` → Fixed `γ=0,80`: `0,4463` → DC 1h INT8: **`0,4651`** (`p_W = 1,32×10^-78` vs Cloud).
  - `Δt > 0` (`2.398` user, `44,74%`): Cloud `0,3098` → Fixed `γ=0,80`: `0,3322` → DC 1h INT8: **`0,3442`** (`p_W = 1,47×10^-6` vs Fixed `γ` ở NDCG@10; Recall@10 `p_W = 0,0944`, chưa đạt ngưỡng `0,05`).
  - `Δt > 30 ngày` (`1.956` user, `36,49%`): Cloud `0,2960` → Fixed `γ=0,80`: `0,3161` → DC 1h INT8: **`0,3310`** (`p_W = 2,63×10^-8` vs Fixed `γ` ở NDCG@10; Recall@10 `p_W = 0,0637`, chưa có ý nghĩa ở `α = 0,05`).
  - `Δt > 365 ngày` (`547` user, `10,21%`): Cloud `0,2512` → Fixed `γ=0,80`: `0,2730` → DC 1h INT8: **`0,2800`**.
- **Nhóm biến động mạnh (High Drift 35%, `1.876` user):** `γ_u = 0,7736`, NDCG@10 tăng **`+58,63%`** so với Cloud (`0,1963 → 0,3114`, `p_W = 2,31×10^-43`) và vượt Fixed `γ=0,80` (`0,2964 → 0,3114`, `p_W = 3,06×10^-5`; riêng Recall@10 vs Fixed `γ` chưa đạt ý nghĩa: `p_W = 0,1439`).
- **Kiểm định cặp chính (Full `n = 5.360`):**
  - `DC 1h INT8 vs Cloud LightGCN`: NDCG@10 `+0,0726` (`p_W = 7,12×10^-81`), **Win/Tie/Loss (rank)**: `2.549 (47,56%) / 1.318 (24,59%) / 1.493 (27,85%)`.
  - `DC 1h INT8 vs Fixed γ=0,80`: NDCG@10 `+0,0158` (`p_W = 3,46×10^-21`), Recall@10 `+0,0110` (`p_W = 5,19×10^-4`), Win/Tie/Loss (rank): `1.841 / 2.167 / 1.352`.
  - `DC 1h INT8 vs DC 1h FP32`: sai lệch `-0,00003` (`p_W = 0,4776`, không khác biệt có ý nghĩa).
  - `Phạt bậc SNA có chặn trên` `min(1, sqrt(5/d))`: `2h_SNA vs 2h` tăng NDCG@10 `0,4016 → 0,4040` (`p_W = 0,0041`, có ý nghĩa), Recall@10 `0,6166 → 0,6192` (`p_W = 0,1221`, chưa đạt `0,05`); `DC 1h` vẫn vượt `2h_SNA` (`p_W = 6,39×10^-6`). Nhóm không chạm hub (`n = 49 = 0,91%`): `2h` vs `1h` NDCG@10 `0,5269 vs 0,5363` (`p_W = 0,4065`, chưa đủ cỡ mẫu kết luận).
- **So sánh băng thông công bằng (apples-to-apples):** Raw JSON giữ lại `35.874,59 KB` (`35,03 MB`) · `.json.gz` giữ lại `9.447,83 KB` · Binary tuple `(u,i,t) 12 B` `990,00 KB` (phần Cloud `801,56 KB`) · Item Emb INT8 **`658,07 KB`** (giảm `98,17%` vs Raw JSON, `93,03%` vs `.json.gz`, `33,53%` vs Binary `12 B`) · **Tổng gói 1-hop INT8: `679,74 KB`** · **Tổng gói 2-hop INT8 (`item_neighbors` int16 / `.npz` / int32): `779,45 / 758,51 / 879,15 KB`**.
- **Độ trễ đo thực trên CPU (Windows, `10.210` sản phẩm):** `100` ứng viên `0,0776 ms` (`p95 = 0,0868 ms`); toàn danh mục single-pass `0,1617 ms` (`p95 = 0,2608 ms`); chế độ chia lô `chunked-100` của Demo `6,71 ms` (`median = 5,68 ms`, `p95 = 10,06 ms`).
- **Độ tách cụm t-SNE (`700` SP, `6` cộng đồng Louvain):** **Silhouette Score** `64d Euclidean = 0,0518`, `64d Cosine = 0,0972`, `2d t-SNE = 0,1016` — phản ánh sự chồng lấn tự nhiên giữa các thể loại âm nhạc, **không** tách biệt rạch ròi.
- **Tình huống minh họa (`AJUX54YLEM354`, Index `4751`):** `cos = -0,1124`, `Δt = 0,0 ngày`, `γ_u = 0,8351`, đưa sản phẩm mục tiêu `B00CZF8B68` (suy luận tên từ `reviewText`: *"Happy"*, raw summary `"Four Stars"`) từ hạng **`100/100`** (Cloud-Only) lên hạng **`1/100`** (2-hop: hạng `5/100`).
- **Trường hợp lỗi nghiêm trọng nhất (`A24PQQLD9KHVAZ`, Index `1622`):** tụt từ hạng **`3/100`** (Cloud-Only) xuống **`89/100`** (`+86` bậc) do độ trễ lịch sử rất lớn (`Δt = 801 ngày`, `cos = -0,2562`, `γ_u = 0,6804`) khiến ngữ cảnh cũ gây nhiễu thị hiếu mới.

---

## Hạn chế hiện tại (công bố minh bạch)
1. **Quyền riêng tư (chưa có bảo đảm hình thức):** Kiến trúc hiện tại chỉ giữ lịch sử gần nhất ở thiết bị theo hướng tách cục bộ; **chưa tích hợp Differential Privacy (`ε-DP`)** hay Secure Aggregation (chỉ là hướng nghiên cứu tương lai).
2. **Chất lượng siêu dữ liệu & định danh:** `meta_Digital_Music.json.gz` chỉ khớp `89/10.210` ASIN (`0,87%`), đa số nhãn sản phẩm trong bảng minh họa phải trích xuất tạm từ `summary`/`reviewText`; `reviewerID` là proxy cho `Device_ID`.
3. **Đánh giá mô phỏng trên CPU & `val_cands`:** Suy luận TFLite được đo trên CPU máy tính cá nhân (chưa đo trên NPU/Android thực tế và chưa benchmark điện năng); `val_cands` dùng chung cho Cloud early-stopping và tách nội bộ `dev_train/dev_val` tầng biên (tập **Test** hoàn toàn độc lập).
4. **Hiệu năng khi lịch sử cũ & độ chính xác `2-hop`:** Cổng `γ_u` chưa đủ thận trọng trên các trường hợp đứt quãng rất dài (`Δt > 2 năm`); mở rộng `2-hop` vẫn chịu nhiễu khuếch tán hub (`p_W = 6,39×10^-6` nghiêng về `1-hop`) và cỡ mẫu nhóm `non-hub` còn rất nhỏ (`n = 49`).
5. **Độ nhạy đồng điểm:** `Popularity` có tỷ lệ đồng điểm `75,56%` (`strict >` `0,1874` vs `conservative >=` `0,1757`) và `Device-Only` có `43,54%` (`0,1945` vs `0,1905`); các mô hình học có tỷ lệ đồng điểm `0,00%`.

---

## Cấu trúc thư mục
```text
IE233-Device-Cloud-GNN/
├── README.md
├── CHAY_DEMO.bat                  # Khởi chạy nhanh Demo Streamlit trên Windows (tự tạo .venv, cài gói nhẹ, chọn cổng trống)
├── CHAY_DEMO.sh                   # Khởi chạy nhanh Demo Streamlit trên macOS / Linux (tương đương CHAY_DEMO.bat)
├── .gitattributes                 # Chuẩn hóa xuống dòng LF/CRLF giữa các hệ điều hành
├── requirements_demo.txt          # 5 gói nhẹ chỉ để chạy Demo (hỗ trợ Windows, Linux, Mac Apple Silicon & Intel)
├── requirements.txt               # Đủ thư viện để chạy lại toàn bộ pipeline 01–05
├── run_pipeline.py                # Chạy toàn bộ pipeline thực nghiệm từ bước 01 đến 05
├── .streamlit/config.toml         # Cấu hình Light Theme học thuật (chạy từ thư mục gốc)
├── tests/
│   ├── test_pipeline.py           # 12 unit/integration tests cho bước 01–05 (no-leakage, tất định, CSN MLE, TFLite)
│   └── test_demo.py               # 3 kiểm thử tự động giao diện Streamlit, trạng thái & cảnh mã nguồn
├── source_code/
│   ├── .streamlit/config.toml     # Cấu hình Light Theme khi chạy trực tiếp trong source_code/
│   ├── 01_prepare_data.py         # Tiền xử lý tất định, causal Δt_days, lọc đồ thị và chia tập theo thời gian
│   ├── 02_sna_analysis.py         # Phân tích SNA, CSN MLE+KS, Centrality, Louvain (NetworkX)
│   ├── 03_cloud_pyg_models.py     # Huấn luyện LightGCN & GraphSAGE công bằng (PyG), AdamW decoupled, nén INT8
│   ├── 04_device_tflite.py        # Huấn luyện DeviceEncoderModule (split 80/20, Time-Aware Δt) và xuất 6 tệp .tflite
│   ├── 05_evaluate_and_plot.py    # Đánh giá 11 cấu hình, Fixed γ, kiểm định thống kê, độ trễ toàn danh mục & biểu đồ 300 DPI
│   ├── 06_demo_streamlit.py       # Ứng dụng minh họa Stepper 3 bước + Plotly tương tác bằng Streamlit
│   ├── demo_ui.py                 # Giao diện Stepper, bảng màu và cửa sổ mã nguồn đối chiếu tự mở theo bước
│   ├── run_multiseed.py           # Đánh giá độ vững đa hạt giống (seeds = 42, 123, 2026)
│   ├── data/                      # Dữ liệu gốc (.json.gz), processed_data.npz, meta_stats.json, id_mappings.json
│   └── outputs/                   # figures/ (300 DPI), models/ (.npy/.npz/.tflite), *.json, *.csv
├── Report_IE233_BT02_24730129_24730145_24730144.docx
└── Slide_IE233_BT02_24730129_24730145_24730144.pptx
```

---

## Nguồn tải dữ liệu & Yêu cầu môi trường

### 1. Nguồn tải bộ dữ liệu gốc (UCSD Amazon Review Data 2018)
* **Trang chủ bộ dữ liệu:** <https://nijianmo.github.io/amazon/index.html> *(phần Digital Music — 5-core & Metadata)*.
* **Hai tệp cần tải:**
  1. `Digital_Music_5.json.gz` (tương tác đánh giá 5-core: `169.781` bản ghi).
  2. `meta_Digital_Music.json.gz` (siêu dữ liệu tiêu đề và thương hiệu sản phẩm).
* **Vị trí lưu tệp:** Đặt hai tệp nén `.json.gz` vào thư mục `source_code/data/` trước khi chạy `01_prepare_data.py`.

### 2. Môi trường thực thi (đã kiểm chứng trên Windows CPU)
* **Phiên bản Python:** `Python 3.10 – 3.12` *(kiểm chứng ổn định trên `Python 3.12.10`, CPU Windows 10/11)*.
* **Các thư viện cốt lõi trong `requirements.txt`:** `torch 2.13.0+cpu`, `torch-geometric 2.8.1`, `tensorflow-cpu` (`tensorflow 2.22.0`), `scipy`, `networkx 3.6.1`, `scikit-learn 1.9.0`, `numpy 2.4.6`, `pandas 3.0.5`, `matplotlib 3.11.1`, `plotly 7.2.0`, `streamlit 1.64.0`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Hướng dẫn thực thi & Kiểm thử
```powershell
# Chạy toàn bộ pipeline thực nghiệm từ bước 01 đến 05 (từ thư mục gốc)
python -u run_pipeline.py

# Hoặc chạy từng bước lẻ
python -u source_code/01_prepare_data.py
python -u source_code/02_sna_analysis.py
python -u source_code/03_cloud_pyg_models.py
python -u source_code/04_device_tflite.py
python -u source_code/05_evaluate_and_plot.py

# Chạy kiểm chứng độ vững 3 hạt giống (42, 123, 2026) -> outputs/multiseed_results.json
python -u source_code/run_multiseed.py

# Chạy toàn bộ kiểm thử tự động (15/15: 12 pipeline + 3 demo)
python -X utf8 -m unittest discover -s tests -v

# Khởi chạy nhanh Demo (tự tìm Python 3.10–3.12, tự tạo .venv + cài requirements_demo.txt nếu thiếu, tự mở trình duyệt)
.\CHAY_DEMO.bat                    # Windows (hoặc nhấp đúp)
bash CHAY_DEMO.sh                  # macOS / Linux

# Hoặc chạy trực tiếp Streamlit
streamlit run source_code/06_demo_streamlit.py
```
