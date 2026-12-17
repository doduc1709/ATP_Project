# Đề bài nghiên cứu (NCKH)

> Bản sửa lại để nhất quán logic với những gì đã xây dựng và **kiểm chứng
> thật** (xem `RUNBOOK.md` để tự chạy lại kiểm tra, `LIMITATIONS_AND_
> INTERPRETATION.md` để xem số liệu chi tiết). Không có mục tiêu nào dưới
> đây được viết ra mà không có bằng chứng thực nghiệm tương ứng trong
> `experiments/`.

## 1. Tên đề tài

**"Ứng dụng học máy Gradient Boosting trong dự đoán kết quả trận đấu quần
vợt nam chuyên nghiệp: Nghiên cứu thực nghiệm và đánh giá độ tin cậy trên
dữ liệu ATP Tour & ITF Men's Circuit giai đoạn 2020–2025"**

*Vì sao đổi tên:* tên cũ ("dự đoán kết quả ATP") ngụ ý dữ liệu là giải đấu
đỉnh cao, trong khi 86% dữ liệu thật là ITF Futures/Challenger — tên mới
ghi rõ **"ATP Tour & ITF Men's Circuit"**, khớp đúng với những gì
`data/raw/` thực sự chứa, đồng thời đưa **"đánh giá độ tin cậy"** vào tên
đề tài — đây mới là phần đóng góp mạnh nhất, khác biệt nhất so với các đề
tài dự đoán thể thao thông thường (xem mục 6).

## 2. Tính cấp thiết

Dự đoán kết quả thể thao bằng ML là hướng nghiên cứu phổ biến, nhưng phần
lớn công trình (kể cả trong y văn, xem `experiments/literature_benchmark.json`)
chỉ báo cáo 1 con số accuracy/AUC duy nhất, **thiếu kiểm định**: model có
thật sự học được tín hiệu có ý nghĩa thống kê hay chỉ là nhiễu ngẫu
nhiên? Model có bị overfitting? Xác suất dự đoán ra có đáng tin (calibrated)
để dùng cho quyết định thực tế không? Model có ổn định qua thời gian, hay
chỉ đúng nhờ may mắn ở 1 giai đoạn cụ thể? Đề tài này đặt trọng tâm vào
đúng khoảng trống đó: không chỉ xây model, mà xây **quy trình đánh giá
nghiêm ngặt** để trả lời từng câu hỏi trên bằng bằng chứng định lượng.

## 3. Câu hỏi nghiên cứu

- **CH1:** Các mô hình Gradient Boosting (CatBoost, LightGBM, XGBoost) có
  dự đoán kết quả trận đấu tốt hơn có ý nghĩa thống kê so với các chiến
  lược đơn giản (luôn chọn hạng cao hơn; và, trên tập con có odds hợp lệ,
  luôn theo tỷ lệ cược thấp nhất) hay không?
- **CH2:** Kết quả đạt được có tương đồng/cạnh tranh với các nghiên cứu
  học thuật đã công bố về cùng bài toán hay không?
- **CH3:** Model có ổn định qua các mốc thời gian khác nhau (không chỉ
  đúng ngẫu nhiên ở 1 giai đoạn), và có dấu hiệu overfitting hay không?
- **CH4 (câu hỏi khám phá, phụ — không phải trọng tâm của đề tài):** Xác
  suất dự đoán của model có mang lại lợi thế thống kê có thể khai thác
  được so với tỷ lệ cược thị trường (market odds) hay không?

## 4. Giả thuyết nghiên cứu

- **H1:** Model ML có chênh lệch AUC dương và có ý nghĩa thống kê so với
  baseline khi hai phương pháp được đánh giá trên cùng quần thể quan sát
  (DeLong + Holm; FollowOdds chỉ xét các trận có odds hợp lệ).
- **H2 (giả thuyết không — null hypothesis, đặt ra để có thể BÁC BỎ một
  cách trung thực):** Model KHÔNG có lợi thế thống kê có thể khai thác
  được so với thị trường cược (H0: ROI = 0). Đặt H2 dưới dạng có thể bị
  bác bỏ, thay vì ngầm giả định model "chắc chắn sinh lời", là điều kiện
  để kết quả (dù là gì) đều có giá trị khoa học.

## 5. Mục tiêu nghiên cứu

**Mục tiêu chung:** Xây dựng và đánh giá một cách nghiêm ngặt, có kiểm
định thống kê, khả năng dự đoán kết quả trận đấu quần vợt nam của các mô
hình Gradient Boosting trên dữ liệu ATP Tour & ITF Men's Circuit
2020–2025.

**Mục tiêu cụ thể** (mỗi mục tiêu trả lời trực tiếp 1 câu hỏi nghiên cứu
ở mục 3, có artifact kiểm chứng tương ứng):

| # | Mục tiêu cụ thể | Trả lời | Bằng chứng |
|---|---|---|---|
| 1 | Xây pipeline ML từ dữ liệu thô đến model, đảm bảo không rò rỉ thông tin tương lai (no data leakage) | (nền tảng) | `05_remove_data_leakage.py`, `16_data_leakage_analysis.py` |
| 2 | So sánh 4 thuật toán, chọn model tốt nhất có kiểm định ý nghĩa thống kê so với baseline | CH1 | `15_statistical_significance.py` |
| 3 | Đối chiếu kết quả với y văn đã công bố | CH2 | `18_literature_benchmark.py` |
| 4 | Đánh giá độ ổn định theo thời gian (walk-forward) và mức overfitting (learning curve, CV stability) | CH3 | `19_overfitting_analysis.py`, `21_research_enhancements.py --walk-forward` |
| 5 | Đánh giá độ tin cậy của xác suất dự đoán (calibration) và diễn giải yếu tố ảnh hưởng (SHAP) | (bổ trợ CH1) | `21_research_enhancements.py --calibration`, `13_explain_model.py` |
| 6 | *(Khám phá, phụ)* Kiểm định xem model có lợi thế khai thác được so với thị trường cược hay không | CH4/H2 | `17_backtest_roi.py`, `20_odds_ablation.py` |

## 6. Đối tượng và phạm vi nghiên cứu

- **Đối tượng:** trận đấu quần vợt đơn nam, dữ liệu 2020–2025.
- **Phạm vi giải đấu:** ATP Tour (Grand Slam, Masters 1000, ATP 500/250)
  **và** giải trực thuộc ITF Men's Circuit (Challenger, Futures) — phần
  lớn mẫu dữ liệu (~86%) thuộc nhóm ITF, cần nêu rõ để tránh hiểu nhầm là
  chỉ dùng dữ liệu đỉnh cao.
- **Phạm vi phương pháp:** chỉ dùng thông tin có TRƯỚC trận đấu (ranking,
  Elo, head-to-head, tỷ lệ cược, mặt sân...); không dùng dữ liệu trong
  trận (ace, break point...), chấn thương, thời tiết.
- **Không thuộc phạm vi:** xây dựng/triển khai hệ thống đặt cược thực tế;
  đề tài KHÔNG khẳng định và KHÔNG kiểm định mục tiêu "sinh lời ổn định"
  — mục 5.6 chỉ là kiểm định khoa học 1 giả thuyết phụ (H2), kết quả có
  thể là bác bỏ.

## 7. Đóng góp mới của đề tài

Không phải "dự đoán tennis bằng ML" (đã có nhiều công trình, xem mục
`experiments/literature_benchmark.json`), mà là:
1. Một **quy trình đánh giá tái lập được, có kiểm định thống kê đầy đủ**
   (DeLong + Holm, bootstrap CI, calibration/ECE, walk-forward, feature
   ablation) áp dụng đồng thời cho bài toán dự đoán thể thao — hiếm gặp ở
   quy mô này trong các đề tài cùng cấp.
2. Báo cáo **trung thực cả kết quả không đạt kỳ vọng ban đầu** và không
   suy diễn từ AUC sang khả năng sinh lời. ROI, độ phủ odds và kiểm định so
   với FollowOdds được báo cáo riêng theo đúng quần thể quan sát —
   tự thân đây là một thực hành khoa học đúng chuẩn cần được ghi nhận,
   không phải điểm yếu cần che giấu.
3. Bộ test tái lập (`tests/`, `RUNBOOK.md`) cho phép bất kỳ ai chạy lại
   toàn bộ pipeline từ dữ liệu thô đến kết quả cuối, xác minh độc lập.

## 8. Giới hạn nghiên cứu (nêu ngay từ đề bài, không đợi bị hỏi)

Xem đầy đủ, kèm số liệu, tại `LIMITATIONS_AND_INTERPRETATION.md`. Tóm tắt:
- Dữ liệu KHÔNG bác bỏ được H2 (giả thuyết không — model không có lợi thế
  khai thác được so với thị trường cược): ROI 95% CI chứa 0 ở mọi ngưỡng
  đặt cược đã thử.
- Độ phủ dữ liệu tỷ lệ cược thấp (~6% số trận trong test set).
- Không dùng dữ liệu trong trận/chấn thương/thời tiết — giới hạn trần AUC
  tự nhiên (~0.80) của mọi phương pháp chỉ dùng thông tin trước trận.
