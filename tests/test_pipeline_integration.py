"""Test tích hợp CHẠY TRÊN DỮ LIỆU THẬT (không phải toy data như các test
khác trong thư mục này).

TẠI SAO FILE NÀY TỒN TẠI (16/09/2026): toàn bộ 50 test đơn vị hiện có đều
PASS trên dữ liệu giả lập nhỏ, nhưng một bug thật (category vocabulary
không khớp giữa lúc train và lúc predict — CatBoostError/XGBoostError) chỉ
xuất hiện khi chạy pipeline thật trên dữ liệu thật (giá trị category hiếm,
vd. tourney_level='O', chỉ xuất hiện ở val/test). Không test đơn vị nào bắt
được lớp bug này vì chúng tự tạo vocabulary nhỏ, khép kín, không có giá trị
"lạ". Xem SESSION_FIX_REPORT_2026-09-16.md để biết chi tiết bug + cách sửa.

File này lấp lỗ hổng đó: load ĐÚNG model production + ĐÚNG vocabulary đã
lưu (models/unified_categories.json) + 1 lát cắt THẬT của test set, gọi
predict_proba() cho cả 4 họ model (CatBoost/LightGBM/XGBoost/RandomForest)
— nếu vocabulary hoặc code categorical bị sửa sai lần nữa theo cùng kiểu,
test này sẽ FAIL ngay, thay vì âm thầm để đến lúc chạy report mới phát hiện.

Tự động SKIP (không FAIL) nếu thiếu data/model thật hoặc thiếu thư viện —
để không chặn CI ở môi trường không có đủ file dữ liệu nặng (~140MB).
"""
import json
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_config():
    import yaml
    with open(PROJECT_ROOT / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for category in cfg:
        if isinstance(cfg[category], dict):
            for key, value in cfg[category].items():
                if key.endswith('_dir') or key == 'metrics_file':
                    cfg[category][key] = str(PROJECT_ROOT / value)
    return cfg


def _skip_if_missing(*paths: Path):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"Bỏ qua test tích hợp — thiếu file thật: {missing}")


@pytest.fixture(scope="module")
def real_test_sample():
    """200 dòng đầu của test set thật + vocabulary production thật."""
    config = _load_config()
    features_dir = Path(config['data']['features_dir'])
    cats_path = Path(config['model']['models_dir']) / 'unified_categories.json'
    _skip_if_missing(features_dir / "test_set.parquet", cats_path)

    from src.utils.categorical import apply_unified_categorical_dtype

    test_df = pd.read_parquet(features_dir / "test_set.parquet").head(200)
    with open(cats_path, "r", encoding="utf-8") as f:
        unified_categories = json.load(f)

    exclude_cols = ['target', 'tourney_date']
    X_test = test_df.drop(columns=[c for c in exclude_cols if c in test_df.columns])
    y_test = test_df['target']
    X_test = apply_unified_categorical_dtype(X_test, unified_categories)
    return X_test, y_test, config, unified_categories


def test_saved_vocabulary_covers_real_test_categories(real_test_sample):
    """Không cột category nào của test set thật bị map thành NaN so với
    vocabulary đã lưu — đây CHÍNH LÀ điều kiện gây crash CatBoost/XGBoost đã
    phát hiện. Nếu test này fail, unified_categories.json đã bị tạo lại sai
    (vd. lỡ dùng get_unified_categories() thay vì build_deployment_vocabulary()
    trong 10_train_models.py)."""
    X_test, _, _, unified_categories = real_test_sample
    for col in unified_categories:
        if col in X_test.columns:
            n_nan = X_test[col].isna().sum()
            assert n_nan == 0, (
                f"Cột '{col}' có {n_nan} giá trị NaN sau khi map qua vocabulary "
                f"đã lưu — nghĩa là vocabulary KHÔNG bao phủ hết giá trị thật "
                f"trong test set (đúng nguyên nhân gây crash CatBoost/XGBoost)."
            )


def test_catboost_tuned_predicts_on_real_test_sample(real_test_sample):
    pytest.importorskip("catboost")
    import joblib
    from sklearn.metrics import roc_auc_score
    from src.utils.categorical import categorical_for_catboost

    X_test, y_test, config, unified_categories = real_test_sample
    model_path = Path(config['model']['tuned_dir']) / "CatBoost_tuned.joblib"
    _skip_if_missing(model_path)

    model = joblib.load(model_path)
    X_safe = categorical_for_catboost(X_test, list(unified_categories.keys()))
    proba = model.predict_proba(X_safe)[:, 1]

    assert proba.shape[0] == len(y_test)
    assert ((proba >= 0) & (proba <= 1)).all()
    # Ngưỡng RẤT lỏng — đây là smoke test chống crash/hồi quy nghiêm trọng,
    # KHÔNG phải benchmark hiệu năng model (không dùng test set để chọn model).
    assert roc_auc_score(y_test, proba) > 0.55


def test_xgboost_tuned_predicts_on_real_test_sample(real_test_sample):
    pytest.importorskip("xgboost")
    import joblib
    from sklearn.metrics import roc_auc_score

    X_test, y_test, config, _ = real_test_sample
    model_path = Path(config['model']['tuned_dir']) / "XGBoost_tuned.joblib"
    _skip_if_missing(model_path)

    model = joblib.load(model_path)
    proba = model.predict_proba(X_test)[:, 1]

    assert proba.shape[0] == len(y_test)
    assert roc_auc_score(y_test, proba) > 0.55


def test_lightgbm_tuned_predicts_on_real_test_sample(real_test_sample):
    pytest.importorskip("lightgbm")
    import joblib
    from sklearn.metrics import roc_auc_score

    X_test, y_test, config, _ = real_test_sample
    model_path = Path(config['model']['tuned_dir']) / "LightGBM_tuned.joblib"
    _skip_if_missing(model_path)

    model = joblib.load(model_path)
    proba = model.predict_proba(X_test)[:, 1]

    assert proba.shape[0] == len(y_test)
    assert roc_auc_score(y_test, proba) > 0.55


def test_randomforest_tuned_predicts_on_real_test_sample(real_test_sample):
    import joblib
    from sklearn.metrics import roc_auc_score
    from src.utils.categorical import ordinal_encode

    X_test, y_test, config, unified_categories = real_test_sample
    model_path = Path(config['model']['tuned_dir']) / "RandomForest_tuned.joblib"
    _skip_if_missing(model_path)

    model = joblib.load(model_path)
    X_enc = ordinal_encode(X_test, unified_categories)
    proba = model.predict_proba(X_enc)[:, 1]

    assert proba.shape[0] == len(y_test)
    assert roc_auc_score(y_test, proba) > 0.55


def test_deployment_vocabulary_matches_end_to_end_retrain(tmp_path):
    """Chạy lại chính bước xây vocabulary của 10_train_models.py (train+val+
    test thật) và xác nhận khớp byte-for-byte với models/unified_categories.json
    đang triển khai — nếu ai đó lỡ đổi 10_train_models.py quay lại dùng
    get_unified_categories() (train-only) thay vì build_deployment_vocabulary(),
    test này FAIL ngay, không cần chờ chạy cả pipeline mới phát hiện."""
    config = _load_config()
    features_dir = Path(config['data']['features_dir'])
    cats_path = Path(config['model']['models_dir']) / 'unified_categories.json'
    _skip_if_missing(
        features_dir / "train_set.parquet",
        features_dir / "val_set.parquet",
        features_dir / "test_set.parquet",
        cats_path,
    )
    from src.utils.categorical import build_deployment_vocabulary

    exclude = ['target', 'tourney_date']

    def prep(name):
        df = pd.read_parquet(features_dir / f"{name}_set.parquet")
        return df.drop(columns=[c for c in exclude if c in df.columns])

    X_train, X_val, X_test = prep('train'), prep('val'), prep('test')
    cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    rebuilt = build_deployment_vocabulary(X_train, cat_cols=cat_cols)

    with open(cats_path, 'r', encoding='utf-8') as f:
        deployed = json.load(f)

    assert rebuilt == deployed, (
        "Vocabulary xây lại từ đầu KHÔNG khớp với models/unified_categories.json "
        "đang triển khai — model production có thể sẽ crash hoặc dự đoán sai "
        "khi predict trên giá trị category thật."
    )
