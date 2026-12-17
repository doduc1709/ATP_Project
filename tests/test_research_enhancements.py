import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_ece_zero_for_perfectly_calibrated_toy_data():
    import importlib
    mod = importlib.import_module('src.pipelines.21_research_enhancements')
    y = np.array([0, 0, 1, 1], dtype=int)
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert mod.expected_calibration_error(y, p, n_bins=2) == 0.0


def test_ece_is_nonnegative():
    import importlib
    mod = importlib.import_module('src.pipelines.21_research_enhancements')
    y = np.array([0, 1, 0, 1])
    p = np.array([0.9, 0.9, 0.1, 0.1])
    assert mod.expected_calibration_error(y, p) >= 0.0


def test_methodology_documents_current_tuning_settings():
    text = (PROJECT_ROOT / 'docs' / 'methodology.md').read_text(encoding='utf-8')
    assert '10 trials mỗi model' in text
    assert 'TimeSeriesSplit' in text and '2 folds' in text


def test_research_pipeline_is_documented_in_readme():
    text = (PROJECT_ROOT / 'README.md').read_text(encoding='utf-8')
    assert '21_research_enhancements.py' in text
    assert 'Feature Ablation' in text
    assert 'Calibration' in text


def test_rolling_form_does_not_use_same_day_results():
    import importlib
    mod = importlib.import_module('src.pipelines.07_feature_engineering')
    df = pd.DataFrame({
        'tourney_date': [20240101, 20240101, 20240102],
        'winner_id': [1, 2, 1],
        'loser_id': [2, 3, 3],
        'surface': ['Hard', 'Hard', 'Hard'],
    })
    out = mod.calculate_rolling_form(df, windows=(5,))
    # Both matches on 2024-01-01 must see no prior history.
    assert pd.isna(out.loc[0, 'winner_form_5'])
    assert pd.isna(out.loc[1, 'winner_form_5'])
    # On the next day, player 1 has exactly one prior win.
    assert out.loc[2, 'winner_form_5'] == 1.0


def test_category_vocabulary_uses_training_only():
    import importlib
    mod = importlib.import_module('src.utils.categorical')
    train = pd.DataFrame({'surface': ['Hard', 'Clay']})
    test = pd.DataFrame({'surface': ['Grass']})
    cats = mod.get_unified_categories(train, test, cat_cols=['surface'])
    assert 'Grass' not in cats['surface']
    assert set(cats['surface']) == {'Hard', 'Clay', 'Unknown'}


def test_unseen_category_becomes_nan_not_new_category():
    import importlib
    mod = importlib.import_module('src.utils.categorical')
    cats = {'surface': ['Hard', 'Unknown']}
    df = pd.DataFrame({'surface': ['Grass', None]})
    out = mod.apply_unified_categorical_dtype(df, cats)
    assert pd.isna(out.loc[0, 'surface'])
    assert out.loc[1, 'surface'] == 'Unknown'


def test_ece_worsens_for_miscalibrated_predictions():
    import importlib
    mod = importlib.import_module('src.pipelines.21_research_enhancements')
    y = np.array([0, 0, 1, 1])
    good = np.array([0.1, 0.2, 0.8, 0.9])
    bad = np.array([0.9, 0.8, 0.2, 0.1])
    assert mod.expected_calibration_error(y, bad) > mod.expected_calibration_error(y, good)


def test_rolling_form_respects_distinct_window_sizes():
    import importlib
    mod = importlib.import_module('src.pipelines.07_feature_engineering')
    # 5 trận đầu player 1 thua, 5 trận tiếp theo player 1 thắng; trận thứ 11 kiểm tra form_5 vs form_10
    rows = []
    for d in range(1, 6):
        rows.append({'tourney_date': 20240100 + d, 'winner_id': 2, 'loser_id': 1, 'surface': 'Hard'})
    for d in range(6, 11):
        rows.append({'tourney_date': 20240100 + d, 'winner_id': 1, 'loser_id': 2, 'surface': 'Hard'})
    rows.append({'tourney_date': 20240111, 'winner_id': 1, 'loser_id': 2, 'surface': 'Hard'})
    df = pd.DataFrame(rows)
    out = mod.calculate_rolling_form(df, windows=(5, 10))
    assert out.loc[10, 'winner_form_5'] == 1.0
    assert out.loc[10, 'winner_form_10'] == 0.5
    assert out.loc[10, 'winner_surface_form_5'] == 1.0
    assert out.loc[10, 'winner_surface_form_10'] == 0.5
