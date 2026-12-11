# Dự đoán Nồng độ CO và Benzen trong Không khí Đô thị bằng Random Forest Regression
*(Predicting CO and Benzene Concentrations in Urban Air Using Random Forest Regression)*

Dự án ứng dụng các thuật toán Học máy (Machine Learning) nhằm dự đoán nồng độ các chất ô nhiễm trong không khí đô thị dựa trên bộ dữ liệu **Air Quality** từ UCI Machine Learning Repository. Bài toán được tách thành hai nhiệm vụ hồi quy độc lập cho **Nồng độ CO** và **Nồng độ Benzen (C6H6)**, với đầu vào là phản hồi của các cảm biến hóa học và điều kiện khí tượng.

---

## 1. Tổng quan bài toán & Dữ liệu

* **Nguồn dữ liệu:** [UCI Machine Learning Repository - Air Quality (Dataset #360)](https://archive.ics.uci.edu/dataset/360/air+quality)
* **Quy mô:** 9358 mẫu là giá trị trung bình theo giờ, ghi nhận từ tháng 3/2004 đến tháng 2/2005 bởi một thiết bị cảm biến đa khí đặt sát mặt đường trong khu vực ô nhiễm của một thành phố ở Ý. Nồng độ thực (Ground Truth) được cung cấp bởi một máy phân tích chuẩn đặt cùng vị trí.
* **Lưu ý về dữ liệu:**
  * Giá trị khuyết thiếu được mã hóa bằng **`-200`** (không phải ô trống), cần chuyển thành `NaN` trước khi xử lý.
  * Dữ liệu có hiện tượng nhạy chéo giữa các cảm biến (cross-sensitivity) và trôi cảm biến theo thời gian (sensor drift).
  * Dữ liệu chỉ được sử dụng cho mục đích nghiên cứu, không dùng cho mục đích thương mại.

### Bảng ánh xạ biến số chuẩn hóa trong mã nguồn

| Ký hiệu gốc | Tên biến trong Code (Không dấu) | Tên đầy đủ | Vai trò |
| :--- | :--- | :--- | :--- |
| `PT08.S1(CO)` | `cb_s1_co` | Phản hồi cảm biến thiếc oxit (hướng tới CO) | Đặc trưng đầu vào (Feature) |
| `PT08.S2(NMHC)` | `cb_s2_nmhc` | Phản hồi cảm biến titania (hướng tới NMHC) | Đặc trưng đầu vào (Feature) |
| `PT08.S3(NOx)` | `cb_s3_nox` | Phản hồi cảm biến vonfram oxit (hướng tới NOx) | Đặc trưng đầu vào (Feature) |
| `PT08.S4(NO2)` | `cb_s4_no2` | Phản hồi cảm biến vonfram oxit (hướng tới NO2) | Đặc trưng đầu vào (Feature) |
| `PT08.S5(O3)` | `cb_s5_o3` | Phản hồi cảm biến indi oxit (hướng tới O3) | Đặc trưng đầu vào (Feature) |
| `T` | `nhiet_do` | Nhiệt độ (°C) | Đặc trưng đầu vào (Feature) |
| `RH` | `do_am_tuong_doi` | Độ ẩm tương đối (%) | Đặc trưng đầu vào (Feature) |
| `AH` | `do_am_tuyet_doi` | Độ ẩm tuyệt đối | Đặc trưng đầu vào (Feature) |
| `Time` | `gio` | Giờ trong ngày (trích từ cột `Time`) | Đặc trưng đầu vào (Feature) |
| `Date` | `thang` | Tháng trong năm (trích từ cột `Date`) | Đặc trưng đầu vào (Feature) |
| `CO(GT)` | `nong_do_co` | Nồng độ CO thực, mg/m³ (máy phân tích chuẩn) | Biến mục tiêu 1 (Target 1) |
| `C6H6(GT)` | `nong_do_benzen` | Nồng độ Benzen thực, µg/m³ (máy phân tích chuẩn) | Biến mục tiêu 2 (Target 2) |

> **Các cột không sử dụng:** `NMHC(GT)` (tỷ lệ khuyết thiếu rất lớn), `NOx(GT)` và `NO2(GT)` (là nồng độ thực của các chất khác, không đưa vào đầu vào để mô hình chỉ dựa trên tín hiệu cảm biến và khí tượng), cùng hai cột trống ở cuối file CSV gốc.

---

## 2. Phát hiện từ Khám phá Dữ liệu (EDA) & Cơ sở lựa chọn mô hình

Dự án dự kiến kiểm chứng 3 đặc điểm sau của dữ liệu trong giai đoạn EDA (số liệu cụ thể được cập nhật sau khi chạy notebook):

1. **Đa cộng tuyến giữa các cảm biến:**
   * Các cảm biến oxit kim loại cùng đo trong một môi trường nên phản hồi của chúng có thể tương quan mạnh với nhau và với nhiệt độ, độ ẩm. Cặp tương quan cao nhất: `<cập nhật sau EDA>` ($r = \ldots$).
   * **Hệ quả toán học:** Đa cộng tuyến khiến ma trận $\mathbf{X}^T\mathbf{X}$ trong phương pháp bình phương tối thiểu (OLS) của **Linear Regression** kém ổn định, làm phương sai của các trọng số ($w_i$) tăng. Ngược lại, **CART** và **Random Forest** tìm ngưỡng chia nhánh trên từng đặc trưng tại mỗi nút nên ít bị ảnh hưởng bởi đa cộng tuyến.
2. **Quan hệ phi tuyến giữa phản hồi cảm biến và nồng độ thực:**
   * Phản hồi của cảm biến oxit kim loại thường không tuyến tính theo nồng độ khí và chịu ảnh hưởng của nhiệt độ, độ ẩm. Cấu trúc rẽ nhánh của cây quyết định có thể nắm bắt các tương tác phi tuyến này tốt hơn siêu phẳng của hồi quy tuyến tính. Mức độ phi tuyến: `<cập nhật sau EDA>`.
3. **Dữ liệu chuỗi thời gian có trôi cảm biến (drift):**
   * Vì cảm biến bị trôi theo thời gian, việc chia ngẫu nhiên tập Train/Test có thể làm kết quả đẹp hơn thực tế. Dự án chia theo **thứ tự thời gian** để phản ánh đúng khả năng dự đoán trên dữ liệu "tương lai".
   * Hai biến mục tiêu `nong_do_co` và `nong_do_benzen` có thể tương quan cao nhưng khác nhau về khoảng phân phối, nên huấn luyện hai mô hình độc lập để tối ưu cấu trúc cây cho từng mục tiêu. Hệ số tương quan: `<cập nhật sau EDA>`.

---

## 3. Lộ trình triển khai & Phương pháp luận

Dự án được tổ chức thành 5 giai đoạn thực nghiệm khép kín:

1. **Khám phá & Thấu hiểu dữ liệu (EDA):** Đọc file CSV (phân tách bằng dấu `;`, số thập phân dùng dấu `,`), loại bỏ cột trống, đổi `-200` thành `NaN`, thống kê tỷ lệ khuyết thiếu theo cột, vẽ ma trận tương quan (Heatmap), biểu đồ phân phối (Histogram/Boxplot), biểu đồ phân tán và biểu đồ theo thời gian.
2. **Tiền xử lý & Phân chia tập dữ liệu:** Loại bỏ các dòng thiếu giá trị ở các cột sử dụng, tạo đặc trưng `gio`, `thang` từ `Date`/`Time`, sau đó chia theo **thứ tự thời gian** với tỷ lệ **80% Huấn luyện – 20% Kiểm thử** (số mẫu cụ thể cập nhật sau khi làm sạch) để tránh rò rỉ dữ liệu tương lai.
3. **Xây dựng mô hình cơ sở (Baseline Models):** Triển khai song song cho cả hai biến mục tiêu trên 3 thuật toán:
   * **Linear Regression:** Mốc tham chiếu tuyến tính.
   * **CART Regressor:** Cây quyết định hồi quy đơn lẻ (dễ gặp hiện tượng *overfitting* khi không giới hạn độ sâu).
   * **Random Forest Regressor:** Mô hình học tập kết hợp (Ensemble - Bagging) trọng tâm.
4. **Khảo sát siêu tham số (Hyperparameter Tuning):** Đánh giá sự hội tụ sai số và kiểm soát quá khớp thông qua việc khảo sát hai siêu tham số quan trọng (dùng `TimeSeriesSplit` khi cross-validation):
   * Số lượng cây trong rừng: `n_estimators` $\in \{10, 50, 100, 200, 300, 500\}$.
   * Độ sâu tối đa của cây: `max_depth` $\in [2, 20]$ và `None`.
5. **Đánh giá & Rút trích tri thức:** Đối chiếu hiệu năng qua bộ 3 chỉ số **MAE**, **RMSE**, **$R^2$** trên cả hai tập Train/Test và trích xuất mức độ quan trọng của từng đặc trưng (`feature_importances_`).

---

## 4. Cấu trúc thư mục dự án

```text
air-quality-rf/
├── data/
│   └── AirQualityUCI.csv             # Dữ liệu gốc tải từ UCI Machine Learning Repository
├── notebooks/
│   ├── 01_eda.ipynb                  # Notebook khám phá dữ liệu & trực quan hóa
│   └── 02_modeling_tuning.ipynb      # Notebook huấn luyện, so sánh & tinh chỉnh siêu tham số
├── src/
│   ├── preprocess.py                 # Đọc dữ liệu, xử lý -200, đổi tên cột và chia tập Train/Test theo thời gian
│   ├── train.py                      # Huấn luyện 3 mô hình & khảo sát siêu tham số
│   └── evaluate.py                   # Tính toán MAE, RMSE, R2 và xuất biểu đồ đánh giá
├── results/
│   ├── 00_descriptive_stats.csv      # Bảng thống kê mô tả dữ liệu
│   ├── 01_correlation_heatmap.png    # Ma trận tương quan Pearson
│   ├── 02_target_distributions.png   # Biểu đồ phân phối của nong_do_co & nong_do_benzen
│   └── 03_feature_vs_targets.png     # Biểu đồ phân tán giữa đặc trưng chính và biến mục tiêu
├── requirements.txt                  # Danh sách các thư viện Python cần thiết
└── README.md                         # Tài liệu tổng quan và hướng dẫn dự án
```

---

## 5. Hướng dẫn cài đặt và chạy dự án

### Yêu cầu môi trường
* Python 3.9 trở lên
* Các thư viện chính: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `jupyter`

### Các bước thực hiện

1. **Clone repository về máy:**
   ```bash
   git clone https://github.com/<username>/air-quality-rf.git
   cd air-quality-rf
   ```

2. **Tạo môi trường ảo và cài đặt thư viện:**
   ```bash
   python -m venv venv
   source venv/bin/activate        # Trên Linux/macOS
   venv\Scripts\activate           # Trên Windows

   pip install -r requirements.txt
   ```

3. **Tải dữ liệu:** Tải file `AirQualityUCI.csv` từ [trang dataset](https://archive.ics.uci.edu/dataset/360/air+quality) và đặt vào thư mục `data/`.

4. **Chạy thực nghiệm:**
   * Mở và chạy lần lượt các notebook trong thư mục `notebooks/` (`01_eda.ipynb` $\rightarrow$ `02_modeling_tuning.ipynb`) để xem chi tiết biểu đồ và phân tích từng bước.
   * Hoặc chạy trực tiếp pipeline qua dòng lệnh:
     ```bash
     python src/train.py
     ```

---

## 6. Bảng tổng hợp kết quả thực nghiệm *(Cập nhật sau khi chạy mô hình)*

| Biến mục tiêu | Mô hình | MAE (Test) | RMSE (Test) | $R^2$ (Test) |
| :--- | :--- | :---: | :---: | :---: |
| **Nồng độ CO (`nong_do_co`)** | Linear Regression | — | — | — |
| | CART Regressor | — | — | — |
| | **Random Forest Regressor (Tối ưu)** | — | — | — |
| **Nồng độ Benzen (`nong_do_benzen`)** | Linear Regression | — | — | — |
| | CART Regressor | — | — | — |
| | **Random Forest Regressor (Tối ưu)** | — | — | — |

---

## 7. Tài liệu tham khảo

1. **Vito, S. (2008).** *Air Quality* [Dataset]. UCI Machine Learning Repository. DOI: `10.24432/C59K5F`
2. **De Vito, S., Massera, E., Piga, M., Martinotto, L., & Di Francia, G. (2008).** *On field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario*. Sensors and Actuators B: Chemical, 129(2), 750–757.
3. **Breiman, L. (2001).** *Random Forests*. Machine Learning, 45(1), 5–32. DOI: `10.1023/A:1010933404324`
4. **Pedregosa, F., et al. (2011).** *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
