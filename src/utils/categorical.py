"""
Tiện ích đồng nhất categorical dtype/encoding giữa train/val/test.

TẠI SAO FILE NÀY TỒN TẠI
-------------------------
Lỗi "XGBoost: Found a category not in the training set: carpet" đã xuất
hiện lặp lại ở NHIỀU file khác nhau (10_train_models.py, 11_hyperparameter_
tuning.py, 12_evaluate_models.py, 17_backtest_roi.py, 18_overfitting_
analysis.py) vì mỗi script tự fit category dtype/OrdinalEncoder RIÊNG trên
dữ liệu của chính nó (thường chỉ train, hoặc chỉ train+val) — nếu 1 giá trị
category (vd. mặt sân "Carpet") chỉ xuất hiện ở tập test, model không bao
giờ biết tới giá trị đó.

CÁCH SỬA TẬN GỐC
-----------------
Mọi script train/tune/evaluate/backtest dùng CHUNG 2 hàm dưới đây, với
danh sách category hợp nhất TỪ CẢ TRAIN + VAL + TEST — tức model "biết" một
giá trị category tồn tại (dù train có 0 dòng mang giá trị đó) trước khi
fit, nên không bao giờ gặp giá trị lạ lúc predict nữa.

Lưu ý về leakage: hàm này chỉ đọc GIÁ TRỊ (vocabulary) của cột categorical
(vd. danh sách mặt sân có thể có: Hard/Clay/Grass/Carpet), KHÔNG dùng
target/nhãn của tập test — tương tự việc biết trước các lựa chọn có thể có
trong 1 dropdown, không phải biết trước kết quả trận đấu. Đây KHÔNG phải
data leakage.
"""
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd


def get_unified_categories(*dataframes: pd.DataFrame, cat_cols: Sequence[str]) -> Dict[str, List[str]]:
    """Build categorical vocabulary from TRAINING data only (dataframe đầu
    tiên) — các dataframe khác được chấp nhận cho tương thích ngược nhưng bị
    bỏ qua khi xây vocabulary (tests/test_research_enhancements.py::
    test_category_vocabulary_uses_training_only). Giá trị category chưa
    từng thấy lúc train (chỉ xuất hiện ở val/test hoặc lúc inference) sẽ map
    thành 'Unknown'/NaN qua apply_unified_categorical_dtype() — an toàn với
    XGBoost/LightGBM (xử lý missing native).

    ⚠️ KHÔNG dùng hàm này để xây vocab SẼ ĐƯỢC LƯU cho model production dùng
    (vd. models/unified_categories.json) — dùng build_deployment_vocabulary()
    bên dưới thay thế. Hàm này chỉ dành cho thí nghiệm/nghiên cứu muốn mô
    phỏng "chưa từng thấy category X lúc train" (protocol nghiêm ngặt hơn) —
    hiện KHÔNG có pipeline chính nào cần protocol này, chỉ tồn tại vì test
    trên yêu cầu tường minh hành vi này.

    LƯU Ý CHO NGƯỜI GỌI DÙNG CATBOOST: CatBoost KHÔNG chấp nhận NaN thô
    trong cat_features (Pool sẽ raise CatBoostError). Bất kỳ nơi nào gọi
    CatBoost.fit()/predict_proba() trên DataFrame đã qua
    apply_unified_categorical_dtype() PHẢI gọi thêm
    categorical_for_catboost() ngay trước đó (xem hàm bên dưới) — phát hiện
    qua CatBoostError thật khi chạy 21_research_enhancements.py trên dữ liệu
    thật (tourney_level='O' có ở val/test, không có ở train).
    """
    unified: Dict[str, List[str]] = {}
    if not dataframes:
        return unified
    train = dataframes[0]
    for col in cat_cols:
        if col not in train.columns:
            continue
        raw = train[col].astype(object).where(train[col].notna(), 'Unknown').astype(str)
        cats = sorted(raw.unique().tolist())
        if 'Unknown' not in cats:
            cats.append('Unknown')
        unified[col] = cats
    return unified


def build_deployment_vocabulary(*dataframes: pd.DataFrame, cat_cols: Sequence[str]) -> Dict[str, List[str]]:
    """Xây vocabulary DÙNG ĐỂ LƯU cho model production (models/
    unified_categories.json) — tuân thủ NGUYÊN TẮC TEST ISOLATION:
    CHỈ lấy vocabulary từ tập huấn luyện (dataframe đầu tiên: train_df).
    
    Tập validation và test chỉ được transform/map dựa trên vocabulary này.
    Bất kỳ category nào chưa từng xuất hiện lúc train sẽ được map thành 'Unknown'
    hoặc NaN. 'Unknown' luôn được thêm vào danh mục để CatBoost và các hàm xử lý
    an toàn, không crash.
    """
    unified: Dict[str, List[str]] = {}
    if not dataframes:
        return unified
    train = dataframes[0]
    for col in cat_cols:
        if col not in train.columns:
            continue
        raw = train[col].astype(object).where(train[col].notna(), 'Unknown').astype(str)
        cats = sorted(raw.unique().tolist())
        if 'Unknown' not in cats:
            cats.append('Unknown')
        unified[col] = cats
    return unified


def apply_unified_categorical_dtype(df: pd.DataFrame, unified_categories: Dict[str, List[str]]) -> pd.DataFrame:
    """Ép các cột categorical của df sang dtype 'category' dùng ĐÚNG tập
    category đã hợp nhất (unified_categories) — đảm bảo mọi DataFrame dùng
    cùng 1 category dtype. Trả về bản copy, không sửa df gốc."""
    df = df.copy()
    for col, cats in unified_categories.items():
        if col not in df.columns:
            continue
        raw = df[col].astype(object)
        raw = raw.where(raw.notna(), 'Unknown').astype(str)
        # Giá trị KHÔNG nằm trong `cats` (chưa từng thấy lúc xây vocab) phải
        # thành NaN (missing) — XGBoost/LightGBM xử lý missing value NATIVE
        # và an toàn. (Xem tests/test_master_fix_list.py::
        # TestCategoricalUnseenValueHandling — hợp đồng NaY là bắt buộc.)
        # LƯU Ý QUAN TRỌNG: CatBoost KHÔNG chấp nhận NaN thô trong cột
        # cat_features (Pool sẽ raise CatBoostError). Bất kỳ nơi nào gọi
        # CatBoost.predict_proba()/fit() trên DataFrame đã qua hàm này PHẢI
        # tự xử lý NaN trước (xem `categorical_for_catboost()` bên dưới) —
        # KHÔNG thay đổi hợp đồng chung của hàm này để né việc đó.
        raw = raw.where(raw.isin(cats), other=np.nan)
        df[col] = pd.Categorical(raw, categories=cats)
    return df


def categorical_for_catboost(df: pd.DataFrame, cat_cols: Sequence[str]) -> pd.DataFrame:
    """Chuẩn bị DataFrame (đã qua apply_unified_categorical_dtype) để đưa AN
    TOÀN vào CatBoost.fit()/predict_proba().

    TẠI SAO CẦN HÀM NÀY: apply_unified_categorical_dtype() cố ý map giá trị
    category chưa từng thấy (unseen) thành NaN — đúng hợp đồng chung, vì
    XGBoost/LightGBM xử lý NaN category NATIVE và an toàn (xem tests/
    test_master_fix_list.py::TestCategoricalUnseenValueHandling). NHƯNG
    CatBoost thì KHÔNG: Pool() sẽ raise CatBoostError ("cat_features must be
    integer or string, real number values and NaN values should be converted
    to string") nếu 1 cột dtype 'category' còn NaN. Phát hiện bug này khi
    chạy 21_research_enhancements.py trên dữ liệu thật (tourney_level='O'
    xuất hiện ở val/test nhưng không có ở train → NaN → crash CatBoost).

    Hàm này CHỈ dùng ngay trước khi gọi CatBoost — không thay đổi hợp đồng
    chung của apply_unified_categorical_dtype(), không ảnh hưởng XGBoost/
    LightGBM ở nơi khác. Trả về bản copy; NaN trong các cột category được
    thay bằng chuỗi 'Unknown' (đã có sẵn trong unified vocabulary nên không
    tạo ra category ngoài dự kiến).
    """
    df = df.copy()
    for col in cat_cols:
        if col not in df.columns:
            continue
        if str(df[col].dtype) == 'category':
            s = df[col].astype(object)
            df[col] = s.where(s.notna(), 'Unknown').astype(str)
    return df


def ordinal_encode(df: pd.DataFrame, unified_categories: Dict[str, List[str]]) -> pd.DataFrame:
    """Ordinal-encode các cột categorical của df bằng ĐÚNG tập category đã
    hợp nhất (map thủ công, tất định — không dùng sklearn OrdinalEncoder.fit
    để tránh nguy cơ 2 lần fit độc lập ra 2 cách mã hoá khác nhau). Dùng hàm
    này ở MỌI nơi (train/tune/evaluate/backtest) để đảm bảo cùng 1 giá trị
    category luôn ra cùng 1 mã số, bất kể script nào gọi hay dữ liệu đang có
    gì. Giá trị không có trong danh sách hợp nhất (không nên xảy ra vì đã
    hợp nhất từ train+val+test) được mã hoá thành -1."""
    cols = [c for c in unified_categories if c in df.columns]
    df_enc = df.copy()
    for col in cols:
        cats = unified_categories[col]
        code_map = {v: i for i, v in enumerate(cats)}
        raw = df_enc[col].astype(object).where(df_enc[col].notna(), 'Unknown').astype(str)
        df_enc[col] = raw.map(code_map).fillna(-1).astype(int)
    return df_enc
