"""
Single source of truth cho việc chọn PRIMARY MODEL của toàn bộ dự án.

TẠI SAO FILE NÀY TỒN TẠI (MASTER FIX LIST — P0#3, P1#5)
---------------------------------------------------------
Trước đây, tên model chính ("CatBoost_tuned") được HARDCODE ĐỘC LẬP ở
nhiều nơi khác nhau (14_save_model.py, 17_backtest_roi.py,
15_statistical_significance.py, project/services/inference.py...).
Nếu một ngày cần đổi model chính, chỉ cần quên sửa 1 trong các nơi đó là
toàn bộ hệ thống sẽ "lệch nhau" (vd. dashboard nói CatBoost nhưng
inference.py lại load model khác) mà không ai biết. Nay MỌI nơi trong
dự án PHẢI import hằng số từ đúng module này, không tự ý hardcode lại.

QUAN TRỌNG: model chính được CHỐT (lock) dựa trên hiệu năng
cross-validation (TimeSeriesSplit trong Optuna tuning), generalization
gap (train vs validation, xem 19_overfitting_analysis.py), Brier score
và Log Loss trên validation set — TRƯỚC KHI xem kết quả trên test set.
Test set AUC/metrics CHỈ dùng để báo cáo hiệu năng cuối cùng một cách
minh bạch, KHÔNG được dùng để chọn lại/đổi model chính (tránh data
snooping / test-set leakage vào quyết định chọn model).
"""

PRIMARY_MODEL_NAME = "CatBoost_tuned"
PRIMARY_MODEL_FILENAME = "CatBoost_tuned.joblib"
FINAL_MODEL_FILENAME = "final_model.joblib"
MANIFEST_FILENAME = "MODEL_MANIFEST.json"

PRIMARY_MODEL_SELECTION_RATIONALE = (
    "CatBoost_tuned được CHỐT làm model chính dựa trên: (1) hiệu năng "
    "cross-validation (TimeSeriesSplit, 2 fold) trong quá trình Optuna "
    "tuning (11_hyperparameter_tuning.py); (2) generalization gap "
    "(train vs validation) nhỏ hơn so với các model khác (xem "
    "19_overfitting_analysis.py); (3) Brier score và Log Loss trên tập "
    "validation, không chỉ riêng AUC. Quyết định này được chốt TRƯỚC "
    "khi chạy đánh giá trên test set (12_evaluate_models.py) — test set "
    "AUC/metrics sau đó chỉ dùng để BÁO CÁO minh bạch hiệu năng cuối "
    "cùng, tuyệt đối KHÔNG dùng để chọn lại model giữa các ứng viên "
    "(tránh data snooping)."
)


def get_tuned_model_path(config):
    """Đường dẫn tới model chính TRƯỚC khi đóng gói thành final (trong models/tuned/)."""
    from pathlib import Path
    return Path(config['model']['tuned_dir']) / PRIMARY_MODEL_FILENAME


def get_final_model_path(config):
    """Đường dẫn tới bản đóng gói production (models/final/final_model.joblib)."""
    from pathlib import Path
    return Path(config['model']['final_dir']) / FINAL_MODEL_FILENAME


def get_manifest_path(config):
    from pathlib import Path
    return Path(config['model']['final_dir']) / MANIFEST_FILENAME
