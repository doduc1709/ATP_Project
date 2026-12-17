import sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.logger import get_logger, load_config

logger = get_logger(__name__)

def apply_missing_value_strategy(df: pd.DataFrame) -> pd.DataFrame:
    """Áp dụng chiến lược xử lý missing value lên 1 DataFrame (hàm THUẦN,
    không đọc/ghi file — tách riêng để có thể unit-test trực tiếp, xem
    tests/test_master_fix_list.py::TestNoGlobalImputationLeakage).
    """
    df = df.copy()

    # 1. Các cột categorical: Điền 'Unknown'
    cat_cols = ['surface', 'tourney_level', 'winner_hand', 'loser_hand']
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')

    # 2. Các cột numeric thông tin cá nhân (tuổi, chiều cao)
    #
    # LỖI ĐÃ SỬA (P0#10 — MASTER FIX LIST — global imputation leakage):
    # Bản cũ tính `df[col].median()` trên TOÀN BỘ dataset (bao gồm cả các
    # trận sẽ rơi vào val/test sau này ở 09_split_dataset.py, vì bước
    # split chỉ xảy ra RẤT LÂU sau bước này trong pipeline: 04 -> 05 -> 06
    # -> 07 -> 08 -> 09). Nghĩa là giá trị dùng để điền missing cho các
    # dòng TRAIN đã "nhìn thấy" thống kê (median) tính từ cả dữ liệu
    # tương lai (2024/2025 val/test) — một dạng leakage tinh vi nhưng có
    # thật: nó không rò rỉ NHÃN, nhưng rò rỉ THỐNG KÊ phân phối của tập
    # test vào quá trình chuẩn bị dữ liệu train.
    #
    # NAY: KHÔNG impute bằng thống kê toàn cục ở bước này nữa — để NaN đi
    # tiếp qua các bước sau. Không cần thêm bước impute train-only riêng ở
    # 09_split_dataset.py: CatBoost/LightGBM xử lý NaN native theo thiết kế,
    # và đã xác minh RandomForestClassifier/XGBClassifier (phiên bản dùng
    # trong dự án, sklearn>=1.4) cũng hỗ trợ NaN trực tiếp — toàn bộ 4 model
    # trong pipeline (10_train_models.py, 11_hyperparameter_tuning.py) đều
    # nhận thẳng NaN mà không cần bước impute nhân tạo nào thêm, nên không
    # có nguy cơ leakage vì đơn giản là không có thống kê nào được "fit".
    personal_cols = ['winner_ht', 'loser_ht', 'winner_age', 'loser_age']
    logger.info(
        f"Giữ NaN cho các cột {personal_cols} tại bước này (KHÔNG impute bằng "
        f"thống kê toàn cục) — các model (CatBoost/LightGBM/XGBoost/RandomForest) "
        f"đều xử lý NaN native, tránh leakage thống kê từ val/test vào train."
    )

    # 3. Các cột thống kê trong trận (w_ace, l_ace...): Tùy bài toán, có thể điền 0 hoặc trung bình
    # Ở đây chúng ta sẽ giữ lại hoặc xử lý kỹ hơn ở Feature Engineering
    # Tuy nhiên để đảm bảo model không lỗi, fillna = 0 tạm thời
    # LƯU Ý: cột đã được lowercase ở bước 03_clean_schema.py (vd: w_1stIn -> w_1stin)
    stat_cols = ['w_ace', 'w_df', 'w_svpt', 'w_1stin', 'w_1stwon', 'w_2ndwon',
                 'w_svgms', 'w_bpsaved', 'w_bpfaced',
                 'l_ace', 'l_df', 'l_svpt', 'l_1stin', 'l_1stwon', 'l_2ndwon',
                 'l_svgms', 'l_bpsaved', 'l_bpfaced']
    for col in stat_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # Xoá các trận không có thông tin ngày đấu (cực kỳ quan trọng để chia train/test theo time)
    if 'tourney_date' in df.columns:
        before_drop = len(df)
        df = df.dropna(subset=['tourney_date'])
        if len(df) < before_drop:
            logger.info(f"Đã drop {before_drop - len(df)} dòng vì thiếu tourney_date.")

    return df


def handle_missing_values():
    """Xử lý các giá trị NaN/Null trong tập dữ liệu."""
    config = load_config()
    interim_dir = Path(config['data']['interim_dir'])

    input_path = interim_dir / "03_cleaned_schema.parquet"
    output_path = interim_dir / "04_handled_missing.parquet"

    logger.info(f"Bắt đầu xử lý missing values từ: {input_path}")
    df = pd.read_parquet(input_path)

    df = apply_missing_value_strategy(df)

    # Lưu kết quả
    df.to_parquet(output_path, index=False)
    logger.info(f"Đã hoàn thành xử lý missing values và lưu tại: {output_path}")

if __name__ == "__main__":
    handle_missing_values()
