# Phương pháp luận — ATP Match Prediction using Machine Learning

## 1. Tổng quan bài toán

**Bài toán**: Cho thông tin sẵn có TRƯỚC trận đấu quần vợt (ranking, Elo rating, head-to-head record, tỷ lệ cược nhà cái, mặt sân, v.v.), dự đoán tay vợt nào sẽ thắng.

**Loại bài toán**: Binary Classification (phân loại nhị phân)
- Target = 1: Player_A thắng
- Target = 0: Player_B thắng (tức Player_A thua)

**Đặc thù**:
- Dữ liệu có tính thời gian (time-series) → phải chia train/test theo thời gian
- Dữ liệu gốc ở dạng Winner/Loser → phải biến đổi đối xứng để tránh bias

## 2. Pipeline 14 bước

### Bước 01-04: Thu thập & Tiền xử lý

| Bước | Mô tả | Input → Output |
|------|-------|----------------|
| 01 | Load CSV thô → Parquet (tăng tốc I/O) | raw CSV → 01_loaded.parquet |
| 02 | Validation schema, loại duplicate | → 02_validated.parquet |
| 03 | Lowercase tên cột, parse datetime | → 03_cleaned_schema.parquet |
| 04 | Giữ NaN numeric (tránh global imputation leakage), điền 'Unknown' cho categorical | → 04_handled_missing.parquet |

### Bước 05: Loại bỏ Data Leakage

**Nguyên tắc**: Chỉ sử dụng thông tin CÓ TRƯỚC trận đấu. Loại bỏ tất cả thống kê trong/sau trận:

```
Các cột bị loại bỏ:
w_ace, w_df, w_svpt, w_1stin, w_1stwon, w_2ndwon,
l_ace, l_df, l_svpt, l_1stin, l_1stwon, l_2ndwon,
w_svgms, w_bpsaved, w_bpfaced,
l_svgms, l_bpsaved, l_bpfaced,
minutes, score
```

**Lỗi leakage đã sửa**: Bước `03_clean_schema` lowercase toàn bộ tên cột (vd: `w_1stIn` → `w_1stin`), nhưng danh sách drop ban đầu dùng tên viết hoa → không khớp → các cột leakage vẫn tồn tại. Đã sửa bằng cách thống nhất tên cột lowercase trong danh sách.

### Bước 06: Exploratory Data Analysis (EDA)

10+ biểu đồ phân tích:
1. Thống kê mô tả tổng quan
2. Phân bố giải đấu theo cấp độ (Futures 86%, Challenger, ATP...)
3. Phân bố theo mặt sân (Hard, Clay, Grass)
4. Xu hướng số trận theo năm
5. Phân bố tay thuận (R/L)
6. Tương quan rank Winner vs Loser
7. Histogram phân bố rank
8. Correlation heatmap
9. Phân bố odds nhà cái
10. Tỉ lệ upset theo surface/tourney level

### Bước 07: Feature Engineering

#### a) Elo Rating (tự tính từ lịch sử)

- Thuật toán Elo cổ điển, K-factor = 32, base rating = 1500
- **Pre-match**: Với mỗi trận, lấy Elo HIỆN TẠI (trước trận) rồi mới cập nhật
- Công thức: `E_w = 1 / (1 + 10^((R_l - R_w) / 400))`
- Cập nhật: `R_w_new = R_w + K * (1 - E_w)`
- **Surface-specific Elo**: bên cạnh Elo tổng, tính thêm 1 Elo RIÊNG cho từng
  mặt sân (Hard/Clay/Grass/Carpet) — key theo `(player_id, surface)`, mỗi
  cặp khởi điểm 1500 độc lập với Elo ở các mặt sân khác. Nắm bắt trường hợp
  1 tay vợt mạnh trên mặt sân này nhưng yếu ở mặt sân khác mà Elo tổng
  (gộp chung mọi mặt sân) không phân biệt được. Cùng nguyên tắc pre-match/
  no-leakage như Elo tổng. Xem `calculate_elo_by_surface()` trong
  `07_feature_engineering.py`.

#### b) Head-to-Head (H2H)

- Đếm số lần mỗi tay vợt thắng đối thủ TRƯỚC trận hiện tại
- Chỉ dùng thông tin quá khứ → không leakage

#### c) Biến đổi đối xứng (Symmetric Transform)

**Vấn đề**: Dữ liệu gốc luôn ở dạng Winner/Loser → model học "Winner luôn thắng" (target 100% = 1).

**Giải pháp**: Random swap 50% data:
- Nếu không swap: Player_A = Winner, Player_B = Loser, Target = 1
- Nếu swap: Player_A = Loser, Player_B = Winner, Target = 0

→ Target phân bố ~50/50, model phải học từ features thực sự.

**Lỗi leakage đã sửa**: Các biến diff (`rank_diff`, `rank_points_diff`, `odds_implied_prob_diff`) được tính TRƯỚC khi swap → luôn bằng (winner - loser) bất kể target. Đã chuyển toàn bộ phép tính diff xuống SAU bước swap.

#### d) Derived Features

| Feature | Công thức | Ý nghĩa |
|---------|-----------|---------|
| rank_diff | p1_rank - p2_rank | Chênh lệch thứ hạng |
| rank_points_diff | p1_rank_points - p2_rank_points | Chênh lệch điểm ATP |
| elo_diff | p1_elo - p2_elo | Chênh lệch Elo (tổng) |
| elo_surface_diff | p1_elo_surface - p2_elo_surface | Chênh lệch Elo riêng theo mặt sân |
| h2h_diff | p1_h2h_wins - p2_h2h_wins | Chênh lệch H2H |
| age_diff | p1_age - p2_age | Chênh lệch tuổi |
| ht_diff | p1_ht - p2_ht | Chênh lệch chiều cao |
| {odds}_implied_prob_diff | 1/p1_odds - 1/p2_odds | Chênh lệch xác suất ngụ ý |

### Bước 08: Feature Selection

Loại bỏ các cột định danh (ID, tên tay vợt, tourney_id) → chỉ giữ features có ý nghĩa dự đoán.

### Bước 09: Time-Based Split

| Tập | Khoảng thời gian | Mục đích |
|-----|-------------------|---------|
| **Train** | < 2024 | Huấn luyện model |
| **Validation** | 2024 | Chỉnh tham số, early stopping |
| **Test** | ≥ 2025 | Đánh giá cuối cùng (không được nhìn thấy khi train) |

**Tại sao không dùng random split?** Dữ liệu thể thao có tính thời gian — tay vợt thay đổi phong độ, ranking biến động. Random split sẽ để model "nhìn tương lai" để dự đoán quá khứ → kết quả lạc quan giả.

### Bước 10: Train Baseline Models

4 models với hyperparameters mặc định:
1. **CatBoost** — Native categorical support, ordered boosting
2. **LightGBM** — Leaf-wise growth, fast training
3. **XGBoost** — Level-wise growth, regularization mạnh
4. **RandomForest** — Ensemble of decision trees, non-boosting baseline

### Bước 11: Hyperparameter Tuning (Optuna + TimeSeriesSplit)

**Framework**: Optuna (Bayesian optimization)
- **10 trials mỗi model** (tổng 40 trials)
- Objective: maximize ROC-AUC
- Cross-validation: **TimeSeriesSplit** (2 folds) — tôn trọng thứ tự thời gian

**Tại sao không dùng K-Fold?** K-Fold chia ngẫu nhiên → fold train có thể chứa dữ liệu tương lai so với fold val → kết quả CV lạc quan hơn thực tế.

### Bước 12: Đánh giá mô hình toàn diện

**Metrics đánh giá** (trên Test Set):
- AUC (ROC-AUC): Khả năng phân biệt winner/loser
- Accuracy: Tỉ lệ dự đoán đúng
- F1 Score: Harmonic mean Precision-Recall
- Log Loss: Chất lượng xác suất dự đoán
- Brier Score: Calibration quality

**Baseline strategies** (không ML):
1. **Always pick higher-ranked**: Chọn tay vợt có rank thấp hơn (= hạng cao hơn)
2. **Always follow odds**: Chọn tay vợt có odds nhà cái thấp hơn (= được favored)

**Phân tích lỗi**:
- Accuracy breakdown theo mặt sân
- Accuracy theo khoảng cách rank

**Calibration curve**: So sánh predicted probability vs actual win rate

### Bước 13: SHAP Explainability

Sử dụng SHAP (SHapley Additive exPlanations) để giải thích quyết định model:
- Summary plot: Feature importance ranking
- Bar plot: Mean absolute SHAP values

### Bước 14: Đóng gói Model Production

Copy model tốt nhất vào `models/final/`.

## 3. Kiểm định chất lượng (Quality Assurance)

### Unit Tests

| Test Module | Mô tả |
|------------|-------|
| `test_data_loader.py` | Kiểm tra pipeline import, data file |
| `test_feature_engineering.py` | Kiểm tra Elo/H2H logic, target balance |
| `test_leakage_detection.py` | **Kiểm tra không leakage** (|corr| < 0.9) |

### Leakage Detection tự động

Bước 07 tự động kiểm tra |correlation| > 0.9 với target và ghi cảnh báo nếu phát hiện.

## 4. Limitations & Future Work {#limitations}

### Giới hạn hiện tại
1. **Dữ liệu thiên lệch**: ~86% trận đấu là Futures/Challenger (giải nhỏ) → kết quả tổng quát cho ATP Tour chính thức cần được nhìn nhận kèm độ bất định (xem báo cáo tournament robustness).
2. **Chỉ nam (ATP/ITF Men)**: Chưa mở rộng sang WTA (nữ).
3. **Thiếu context đặc thù**: Chấn thương tức thời trong trận, điều kiện thời tiết gió/độ ẩm, jet lag di chuyển xuyên lục địa.
4. **K-factor Elo cố định**: K=32 dùng chung cho mọi tay vợt, chưa điều chỉnh theo kinh nghiệm thi đấu (đã bổ sung Elo riêng theo mặt sân, nhưng K-factor thích ứng vẫn là hướng mở).
5. **Thông tin phong độ**: Đã tích hợp Rolling Form 5/10 và Surface Form 5/10 theo snapshot ngày pre-match; thí nghiệm ablation cho thấy tín hiệu phong độ ngắn hạn phần lớn đã được hấp thụ bởi rating Elo tích lũy.

### Hướng phát triển
1. K-factor Elo thích ứng theo số trận đã đấu (kinh nghiệm càng nhiều, K càng nhỏ).
2. Tích hợp chỉ số mệt mỏi thể lực (số set đấu trong tuần, quãng đường di chuyển giữa các giải).
3. Mở rộng bộ dữ liệu sang giải nữ (WTA Tour).
4. Khám phá các kiến trúc Deep Learning / Sequential Transformers trên chuỗi trận đấu.


### Bước 21: Research Enhancements

Bản hoàn thiện bổ sung các thí nghiệm để tăng **research rigor (độ chặt chẽ nghiên cứu)**:

- **Rolling Form 5/10**: tính phong độ từ lịch sử trước trận; snapshot theo ngày để không dùng kết quả của trận khác cùng ngày.
- **Feature Ablation**: Ranking → +Elo → +H2H → +Form → +Odds, nhằm đo đóng góp của từng nhóm thông tin thay vì chỉ so sánh model.
- **Calibration + ECE**: Isotonic Regression được fit trên validation; test chỉ dùng để đánh giá cuối cùng. ECE bổ sung góc nhìn về độ tin cậy của xác suất.
- **Walk-forward evaluation**: khung đánh giá cuốn chiếu theo thời gian để kiểm tra temporal robustness (độ bền theo thời gian).

Các thí nghiệm này **không được dùng để chọn lại primary model bằng test set**.

## Research Upgrade — protocol khóa chặt

Phiên bản nâng cấp sử dụng 5 lớp kiểm soát chính:

1. **Pre-match state**: Elo, surface Elo, H2H và rolling form chỉ dùng lịch sử trước ngày thi đấu; các trận cùng ngày dùng cùng một snapshot và chỉ cập nhật state sau khi ngày kết thúc.
2. **Temporal split**: Train < 2024, Validation = 2024, Test >= 2025. Không random split cho đánh giá cuối.
3. **Feature ablation**: ranking → +Elo → +H2H → +Form → +Odds. Các thí nghiệm ablation không dùng để chọn lại primary model.
4. **Calibration**: Isotonic Regression chỉ fit trên validation; test chỉ được dùng để đánh giá raw vs calibrated.
5. **Walk-forward**: expanding window theo quý; fold tương lai chỉ được đánh giá sau khi model được huấn luyện từ dữ liệu quá khứ.

Optuna hiện được cấu hình **10 trials mỗi model** với **TimeSeriesSplit 2 folds**. Primary model được khóa trước khi xem test.
