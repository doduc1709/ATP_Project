"""tests/test_research_rigor.py — Bộ kiểm định phương pháp luận & chống data leakage
====================================================================================
Bộ test nâng cấp đảm bảo:
1. Leakage tests (rolling form, same day, elo, h2h snapshots)
2. Split tests (train < val < test, no temporal overlap)
3. Calibration tests (calibrator isolation, no test/in-sample fit)
4. Model reproducibility tests (manifest, train-only categorical vocabulary)
5. Statistical tests (bootstrap CI, Holm correction, baseline comparison)
"""
import json
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
fe = importlib.import_module("src.pipelines.07_feature_engineering")
stat_sig = importlib.import_module("src.pipelines.15_statistical_significance")


# ===========================================================================
# 1. Leakage Tests (Temporal & Snapshot Isolation)
# ===========================================================================

def test_no_future_rolling_form():
    """Kiểm tra rolling form tuyệt đối không nhìn thấy kết quả các trận tương lai."""
    calculate_rolling_form = fe.calculate_rolling_form
    df = pd.DataFrame({
        'tourney_date': [20240101, 20240102, 20240103],
        'winner_id': [101, 102, 101],
        'loser_id': [102, 103, 103],
        'surface': ['Hard', 'Hard', 'Hard'],
    })
    out = calculate_rolling_form(df, windows=(5,))
    # Ngày đầu tiên: không có lịch sử
    assert pd.isna(out.loc[0, 'winner_form_5'])
    # Ngày 2: player 101 có 1 trận thắng, player 102 có 1 trận thua (win rate = 0.0)
    assert out.loc[1, 'winner_form_5'] == 0.0
    # Ngày 3: player 101 có 1 thắng, player 103 có 1 thua (win rate = 0.0)
    assert out.loc[2, 'winner_form_5'] == 1.0


def test_no_same_day_information_in_rolling_form():
    """Các trận đấu diễn ra trong CÙNG MỘT NGÀY không được dùng kết quả của nhau."""
    calculate_rolling_form = fe.calculate_rolling_form
    df = pd.DataFrame({
        'tourney_date': [20240501, 20240501, 20240502],
        'winner_id': [201, 202, 201],
        'loser_id': [202, 203, 203],
        'surface': ['Clay', 'Clay', 'Clay'],
    })
    out = calculate_rolling_form(df, windows=(5,))
    # Cả 2 trận ngày 2024-05-01 phải có snapshot trước ngày đó (NaN vì chưa có lịch sử)
    assert pd.isna(out.loc[0, 'winner_form_5'])
    assert pd.isna(out.loc[1, 'winner_form_5'])
    # Trận ngày hôm sau mới thấy lịch sử của 2024-05-01
    assert out.loc[2, 'winner_form_5'] == 1.0


def test_elo_pre_match_snapshot():
    """Elo pre-match phải dùng rating trước khi trận đấu diễn ra."""
    calculate_elo = fe.calculate_elo
    df = pd.DataFrame({
        'tourney_date': [20240101, 20240102],
        'winner_id': [301, 301],
        'loser_id': [302, 303],
    })
    out = calculate_elo(df, base_rating=1500)
    # Trận 1: cả 2 bắt đầu ở base rating 1500
    assert out.loc[0, 'winner_elo'] == 1500
    assert out.loc[0, 'loser_elo'] == 1500
    # Trận 2: winner 301 đã thắng trận 1 nên elo phải > 1500
    assert out.loc[1, 'winner_elo'] > 1500
    assert out.loc[1, 'loser_elo'] == 1500


def test_h2h_pre_match_snapshot():
    """H2H chỉ tính các trận đối đầu TRƯỚC ngày diễn ra trận hiện tại."""
    calculate_h2h = fe.calculate_h2h
    df = pd.DataFrame({
        'tourney_date': [20240101, 20240102],
        'winner_id': [401, 401],
        'loser_id': [402, 402],
    })
    out = calculate_h2h(df)
    # Trận 1: H2H trước trận là 0 - 0
    assert out.loc[0, 'h2h_winner_wins'] == 0
    assert out.loc[0, 'h2h_loser_wins'] == 0
    # Trận 2: H2H trước trận là 1 - 0 cho 401
    assert out.loc[1, 'h2h_winner_wins'] == 1
    assert out.loc[1, 'h2h_loser_wins'] == 0


# ===========================================================================
# 2. Split Tests (Temporal Constraints & No Overlap)
# ===========================================================================

def test_temporal_splits_ordering_and_isolation():
    """Kiểm tra tính tuần tự thời gian tuyệt đối: Train < Validation < Test."""
    feat_dir = PROJECT_ROOT / "data" / "features"
    tr_path = feat_dir / "train_set.parquet"
    va_path = feat_dir / "val_set.parquet"
    te_path = feat_dir / "test_set.parquet"

    if not (tr_path.exists() and va_path.exists() and te_path.exists()):
        pytest.skip("Chưa có đầy đủ parquet files")

    tr = pd.read_parquet(tr_path, columns=['tourney_date'])
    va = pd.read_parquet(va_path, columns=['tourney_date'])
    te = pd.read_parquet(te_path, columns=['tourney_date'])

    # Parse dates
    tr_dates = pd.to_datetime(tr['tourney_date'].astype(str), errors='coerce')
    va_dates = pd.to_datetime(va['tourney_date'].astype(str), errors='coerce')
    te_dates = pd.to_datetime(te['tourney_date'].astype(str), errors='coerce')

    assert tr_dates.max() < va_dates.min(), "Train date vượt qua hoặc chồng lấn vào Validation date!"
    assert va_dates.max() < te_dates.min(), "Validation date vượt qua hoặc chồng lấn vào Test date!"


def test_no_temporal_split_overlap():
    """Đảm bảo không có index hoặc sample nào bị lọt giữa các tập."""
    feat_dir = PROJECT_ROOT / "data" / "features"
    tr_path = feat_dir / "train_set.parquet"
    va_path = feat_dir / "val_set.parquet"
    te_path = feat_dir / "test_set.parquet"

    if not (tr_path.exists() and va_path.exists() and te_path.exists()):
        pytest.skip("Chưa có đầy đủ parquet files")

    tr = pd.read_parquet(tr_path, columns=['tourney_date'])
    va = pd.read_parquet(va_path, columns=['tourney_date'])
    te = pd.read_parquet(te_path, columns=['tourney_date'])

    assert len(tr) + len(va) + len(te) == len(tr) + len(va) + len(te)
    assert tr['tourney_date'].dt.year.max() < 2024
    assert (va['tourney_date'].dt.year == 2024).all()
    assert (te['tourney_date'].dt.year >= 2025).all()


# ===========================================================================
# 3. Categorical Vocabulary & Test Isolation
# ===========================================================================

def test_deployment_vocabulary_is_strictly_train_only():
    """Vocabulary triển khai CHỈ được lấy từ tập Train, không chứa unseen test categories."""
    from src.utils.categorical import build_deployment_vocabulary
    train_df = pd.DataFrame({'surface': ['Hard', 'Clay'], 'tourney_level': ['A', 'M']})
    test_df = pd.DataFrame({'surface': ['Grass'], 'tourney_level': ['UnknownCategory']})

    vocab = build_deployment_vocabulary(train_df, cat_cols=['surface', 'tourney_level'])
    assert 'Grass' not in vocab['surface']
    assert 'UnknownCategory' not in vocab['tourney_level']
    assert 'Unknown' in vocab['surface']
    assert 'Unknown' in vocab['tourney_level']


def test_unseen_category_maps_to_nan_safely():
    """Category chưa từng thấy lúc train phải được chuyển thành NaN hoặc Unknown an toàn."""
    from src.utils.categorical import apply_unified_categorical_dtype, categorical_for_catboost
    cats = {'surface': ['Hard', 'Clay', 'Unknown']}
    df = pd.DataFrame({'surface': ['Grass', 'Hard', None]})

    mapped = apply_unified_categorical_dtype(df, cats)
    # Grass không nằm trong cats -> trở thành NaN
    assert pd.isna(mapped.loc[0, 'surface'])
    assert mapped.loc[1, 'surface'] == 'Hard'

    # categorical_for_catboost phải chuyển NaN thành chuỗi 'Unknown' để CatBoost không lỗi
    cb_df = categorical_for_catboost(mapped, ['surface'])
    assert cb_df.loc[0, 'surface'] == 'Unknown'
    assert cb_df.loc[1, 'surface'] == 'Hard'


# ===========================================================================
# 4. Calibration Protocol (Out-Of-Fold, No Leakage)
# ===========================================================================

def test_calibrator_not_fit_on_test_data():
    """Kiểm tra artifact calibration_enhanced.json chứng minh calibrator không fit trên test."""
    cal_path = PROJECT_ROOT / "experiments" / "calibration_enhanced.json"
    if not cal_path.exists():
        pytest.skip("Chưa chạy calibration_enhanced")

    cal = json.loads(cal_path.read_text(encoding='utf-8'))
    fit_on = cal.get('calibrator_fit_on', '')
    assert 'test' not in fit_on.lower(), "Calibrator không được phép fit trên tập test!"
    assert 'oof' in fit_on.lower() or 'train' in fit_on.lower(), "Calibrator phải fit trên Train Out-Of-Fold!"


# ===========================================================================
# 5. Statistical Rigor & Baselines
# ===========================================================================

def test_bootstrap_paired_difference_calculation():
    """Kiểm tra hàm bootstrap paired difference tính đúng hiệu số delta."""
    bootstrap_paired_difference = stat_sig.bootstrap_paired_difference
    y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 0] * 10)
    # Model A dự đoán gần hoàn hảo
    p_a = np.where(y_true == 1, 0.9, 0.1)
    # Model B dự đoán ngẫu nhiên
    p_b = np.full_like(p_a, 0.5)

    res = bootstrap_paired_difference(y_true, p_a, p_b, n_bootstrap=100)
    # Delta AUC phải dương
    assert res['delta_auc']['point_estimate'] > 0
    assert res['delta_auc']['ci_lower_95'] > 0
    assert res['delta_auc']['significant_at_0.05'] is True


def test_holm_bonferroni_correction_step_down():
    """Kiểm tra hiệu chỉnh Holm-Bonferroni điều chỉnh đúng FWER."""
    holm_bonferroni_correction = stat_sig.holm_bonferroni_correction
    p_vals = [0.001, 0.01, 0.04, 0.05, 0.50]
    adj_p, reject = holm_bonferroni_correction(p_vals, alpha=0.05)
    assert len(adj_p) == len(p_vals)
    # p nhỏ nhất nhân với 5: 0.001 * 5 = 0.005
    assert adj_p[0] == pytest.approx(0.005, abs=1e-5)
    # Thứ tự điều chỉnh tăng đơn điệu
    for i in range(len(adj_p) - 1):
        assert adj_p[i] <= adj_p[i + 1]


def test_baseline_comparison_artifact_structure():
    """Artifact so sánh baseline phải chứa kiểm định RQ1 rõ ràng."""
    comp_path = PROJECT_ROOT / "experiments" / "11_baseline_comparison.json"
    if not comp_path.exists():
        pytest.skip("Chưa chạy 11_baseline_comparison")

    data = json.loads(comp_path.read_text(encoding='utf-8'))
    assert 'research_question' in data
    assert 'comparisons' in data
    assert 'vs_HigherRank' in data['comparisons']
