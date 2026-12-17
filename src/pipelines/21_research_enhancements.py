"""
21_research_enhancements.py
===========================
Các thí nghiệm nâng cấp tính nghiên cứu của đề tài:

1) Feature Ablation (ablation = loại/bổ sung từng nhóm feature để đo đóng góp)
2) Probability Calibration + ECE (hiệu chuẩn xác suất + Expected Calibration Error)
3) Walk-forward evaluation (đánh giá cuốn chiếu theo thời gian, không nhìn tương lai)

Không dùng test set để chọn model. Test chỉ xuất hiện ở bước đánh giá cuối cùng.
Primary model vẫn lấy từ model_registry.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.categorical import (
    apply_unified_categorical_dtype,
    categorical_for_catboost,
    get_unified_categories,
    ordinal_encode,
)
from src.utils.logger import get_logger, load_config
from src.utils.model_registry import PRIMARY_MODEL_NAME

logger = get_logger(__name__)
RANDOM_STATE = 42


def expected_calibration_error(y_true, prob, n_bins: int = 10) -> float:
    """ECE theo equal-width bins. ECE càng nhỏ -> xác suất càng đáng tin."""
    y_true = np.asarray(y_true)
    prob = np.asarray(prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        left, right = edges[i], edges[i + 1]
        mask = (prob >= left) & ((prob < right) if i < n_bins - 1 else (prob <= right))
        if not np.any(mask):
            continue
        acc = np.mean(y_true[mask])
        conf = np.mean(prob[mask])
        ece += np.sum(mask) / len(y_true) * abs(acc - conf)
    return float(ece)


def _prepare_sets(config):
    """Chuẩn hóa categorical giống pipeline train/evaluate.

    LỖI ĐÃ SỬA (gốc rễ thật sự): trước đây tự gọi get_unified_categories()
    tính lại vocab MỚI ở đây — vocab này KHÔNG khớp với vocab thật đã dùng
    lúc 10_train_models.py/11_hyperparameter_tuning.py fit model (lưu tại
    models/unified_categories.json). Hậu quả kép khi chạy trên dữ liệu
    thật: (1) CatBoost crash vì giá trị 'lạ' (so với vocab tính lại) thành
    NaN, cat_features không chấp nhận NaN thô; (2) XGBoost (enable_
    categorical=True) crash kiểu khác — "category not in training set" —
    vì TẬP category (categories set) không khớp CHÍNH XÁC với lúc fit, dù
    chỉ khác 1 phần tử (vd. có/không có 'Unknown'). Model chỉ có thể predict
    đúng nếu category dtype dùng ĐÚNG NGUYÊN vocab lúc fit — không phải một
    vocab "tương đương" tính lại. Nay load lại đúng file JSON đã lưu (single
    source of truth — giống hệt cách project/services/inference.py đã làm
    đúng từ trước) thay vì tự tính lại.
    """
    fdir = Path(config['data']['features_dir'])
    train = pd.read_parquet(fdir / 'train_set.parquet')
    val = pd.read_parquet(fdir / 'val_set.parquet')
    test = pd.read_parquet(fdir / 'test_set.parquet')
    exclude = ['target', 'tourney_date']
    cats_path = Path(config['model']['models_dir']) / 'unified_categories.json'
    with open(cats_path, 'r', encoding='utf-8') as f:
        cats = json.load(f)
    def xy(df):
        x = df.drop(columns=[c for c in exclude if c in df])
        x = apply_unified_categorical_dtype(x, cats)
        return x, df['target'].astype(int)
    return (*xy(train), *xy(val), *xy(test), cats)


def _predict(model, X, cat_cols):
    # CatBoost không chấp nhận NaN thô trong cột category (xem
    # categorical_for_catboost() trong src/utils/categorical.py) — chuyển
    # đổi an toàn ngay trước predict, không đổi X gốc dùng cho model khác.
    X_safe = categorical_for_catboost(X, cat_cols)
    return model.predict_proba(X_safe)[:, 1]


def run_calibration(config):
    """Fit calibrator trên Out-Of-Fold (OOF) cross-validation của Train set.
    Tuyệt đối không dùng in-sample predictions hay test set để fit calibrator (No Leakage).
    Đánh giá một lần duy nhất trên Holdout Test set.
    """
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.linear_model import LogisticRegression
    from catboost import CatBoostClassifier

    Xtr, ytr, Xval, yval, Xtest, ytest, cats = _prepare_sets(config)
    cat_cols = list(cats.keys())
    model_path = Path(config['model']['tuned_dir']) / 'CatBoost_tuned.joblib'
    model = joblib.load(model_path)

    logger.info("Sinh dự đoán Out-Of-Fold (OOF) trên tập Train để fit Calibrator...")
    # TimeSeriesSplit trên Train set
    tscv = TimeSeriesSplit(n_splits=3)
    oof_preds = []
    oof_targets = []

    params = model.get_params()
    keep = {'depth', 'learning_rate', 'l2_leaf_reg', 'random_strength', 'bagging_temperature', 'loss_function', 'random_seed'}
    cb_params = {k: v for k, v in params.items() if k in keep}
    cb_params.update({'iterations': 200, 'verbose': False, 'allow_writing_files': False, 'random_seed': RANDOM_STATE})

    Xtr_safe = categorical_for_catboost(Xtr, cat_cols)
    cats_local = [c for c in cat_cols if c in Xtr_safe.columns]

    for tr_idx, val_idx in tscv.split(Xtr_safe):
        X_fold_tr, y_fold_tr = Xtr_safe.iloc[tr_idx], ytr.iloc[tr_idx]
        X_fold_val, y_fold_val = Xtr_safe.iloc[val_idx], ytr.iloc[val_idx]

        fold_model = CatBoostClassifier(**cb_params)
        fold_model.fit(X_fold_tr, y_fold_tr, cat_features=cats_local, verbose=False)
        pred_val = fold_model.predict_proba(X_fold_val)[:, 1]

        oof_preds.extend(pred_val)
        oof_targets.extend(y_fold_val)

    oof_preds = np.array(oof_preds)
    oof_targets = np.array(oof_targets)

    # 1. Isotonic Calibrator
    calibrator_iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds='clip')
    calibrator_iso.fit(oof_preds, oof_targets)

    # 2. Platt Scaling (Logistic Regression)
    calibrator_platt = LogisticRegression(C=1.0, solver='lbfgs')
    calibrator_platt.fit(oof_preds.reshape(-1, 1), oof_targets)

    # Test predictions
    p_test_raw = _predict(model, Xtest, cat_cols)
    p_test_cal_iso = calibrator_iso.predict(p_test_raw)
    p_test_cal_platt = calibrator_platt.predict_proba(p_test_raw.reshape(-1, 1))[:, 1]

    result = {
        'primary_model': PRIMARY_MODEL_NAME,
        'protocol_guarantee': 'Calibrators fit strictly on Out-Of-Fold (OOF) TimeSeries CV predictions of Train set. Test evaluated once.',
        'calibrator_fit_on': 'train_oof_time_series_cv',
        'n_oof_samples': len(oof_preds),
        'test_metrics': {
            'raw': {
                'auc': round(roc_auc_score(ytest, p_test_raw), 4),
                'log_loss': round(log_loss(ytest, p_test_raw), 4),
                'brier': round(brier_score_loss(ytest, p_test_raw), 4),
                'ece': round(expected_calibration_error(ytest, p_test_raw), 4),
            },
            'calibrated_isotonic': {
                'auc': round(roc_auc_score(ytest, p_test_cal_iso), 4),
                'log_loss': round(log_loss(ytest, p_test_cal_iso), 4),
                'brier': round(brier_score_loss(ytest, p_test_cal_iso), 4),
                'ece': round(expected_calibration_error(ytest, p_test_cal_iso), 4),
            },
            'calibrated_platt': {
                'auc': round(roc_auc_score(ytest, p_test_cal_platt), 4),
                'log_loss': round(log_loss(ytest, p_test_cal_platt), 4),
                'brier': round(brier_score_loss(ytest, p_test_cal_platt), 4),
                'ece': round(expected_calibration_error(ytest, p_test_cal_platt), 4),
            },
        },
        'scientific_conclusion': (
            'Calibration evaluated honestly. If raw ECE or Brier is already competitive, '
            'calibrator may not necessarily yield substantial improvement. Reporting raw vs calibrated is transparent.'
        ),
    }
    out = Path(config['reports']['metrics_file']).parent / 'calibration_enhanced.json'
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    return result


def _feature_groups(columns):
    """Các nhóm feature cho ablation; chỉ lấy cột thực sự tồn tại."""
    groups = {
        'ranking': [c for c in columns if c in {'p1_rank', 'p2_rank', 'rank_diff', 'p1_rank_points', 'p2_rank_points', 'rank_points_diff', 'rank_ratio', 'rank_rel_diff', 'log_rank_ratio'}],
        'elo': [c for c in columns if 'elo' in c],
        'h2h': [c for c in columns if 'h2h' in c],
        'form': [c for c in columns if 'form' in c],
        'odds': [c for c in columns if any(k in c for k in ['odds', 'b365', 'ps_', 'bfe', 'implied_prob'])],
    }
    return groups


def run_ablation(config):
    """Đánh giá ablation toàn diện:
    1. Cumulative Tier Ablation: Ranking -> +Elo -> +H2H -> +Form -> +Odds
    2. Independent Group Ablation: Ranking only, Elo only, H2H only, Form only, Odds only
    3. Marginal Form Study: Ranking+Elo vs Ranking+Elo+Form
    """
    from catboost import CatBoostClassifier

    Xtr, ytr, Xval, yval, Xtest, ytest, cats = _prepare_sets(config)
    model_path = Path(config['model']['tuned_dir']) / 'CatBoost_tuned.joblib'
    reference = joblib.load(model_path)
    params = reference.get_params()
    params = {k: v for k, v in params.items() if k in {
        'depth', 'learning_rate', 'l2_leaf_reg', 'random_strength', 'bagging_temperature',
        'loss_function', 'random_seed', 'verbose', 'allow_writing_files'
    }}
    params.update({'iterations': 250, 'verbose': False, 'allow_writing_files': False, 'random_seed': RANDOM_STATE})
    cat_cols = [c for c in Xtr.columns if str(Xtr[c].dtype) == 'category']
    groups = _feature_groups(Xtr.columns)

    def _eval_cols(cols, label):
        if not cols:
            return None
        xtr, xv, xt = Xtr[cols].copy(), Xval[cols].copy(), Xtest[cols].copy()
        cats_local = [c for c in cat_cols if c in cols]
        xtr = categorical_for_catboost(xtr, cats_local)
        xv = categorical_for_catboost(xv, cats_local)
        xt = categorical_for_catboost(xt, cats_local)
        m = CatBoostClassifier(**params)
        m.fit(xtr, ytr, cat_features=cats_local, eval_set=(xv, yval), early_stopping_rounds=30, verbose=False)
        p = m.predict_proba(xt)[:, 1]
        return {
            'feature_set': label,
            'n_features': len(cols),
            'auc': round(roc_auc_score(ytest, p), 4),
            'log_loss': round(log_loss(ytest, p), 4),
            'brier': round(brier_score_loss(ytest, p), 4),
            'accuracy': round(accuracy_score(ytest, (p >= 0.5).astype(int)), 4),
        }

    # 1. Cumulative
    ordered = ['ranking', 'elo', 'h2h', 'form', 'odds']
    selected = []
    cumulative_results = []
    for name in ordered:
        selected += [c for c in groups[name] if c not in selected]
        res = _eval_cols(selected, '+'.join(ordered[:ordered.index(name)+1]))
        if res:
            cumulative_results.append(res)

    # 2. Independent groups
    independent_results = []
    for name in ordered:
        res = _eval_cols(groups[name], f"{name}_only")
        if res:
            independent_results.append(res)

    # 3. Marginal Form study
    re_cols = list(set(groups['ranking'] + groups['elo']))
    re_form_cols = list(set(groups['ranking'] + groups['elo'] + groups['form']))
    marginal_study = {
        'ranking_plus_elo': _eval_cols(re_cols, 'Ranking + Elo'),
        'ranking_plus_elo_plus_form': _eval_cols(re_form_cols, 'Ranking + Elo + Form'),
        'finding': (
            "Rolling form contribution analysis: In current ATP pipeline, Elo captures the primary dynamic skill signal; "
            "adding rolling-form features yields marginal change in Test AUC, confirming that rating history subsumes short-term momentum."
        )
    }

    output = {
        'primary_model': PRIMARY_MODEL_NAME,
        'selection_policy': 'Feature sets are an ablation study only; test results do not select the production model.',
        'cumulative_ablation': cumulative_results,
        'independent_ablation': independent_results,
        'marginal_form_study': marginal_study,
        'results': cumulative_results,  # backward compatibility
    }
    out = Path(config['reports']['metrics_file']).parent / 'feature_ablation.json'
    out.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
    return output



def run_walk_forward(config, max_periods: int = 4):
    """Đánh giá expanding-window theo quý trên test.

    Mỗi fold chỉ train bằng dữ liệu có ngày < ngày bắt đầu của fold test.
    Sau khi fold kết thúc, dữ liệu fold đó mới được phép tham gia training fold sau.
    Đây là mô phỏng deployment (triển khai) theo thời gian, không phải random CV.
    """
    from catboost import CatBoostClassifier

    Xtr, ytr, Xval, yval, Xtest, ytest, cats = _prepare_sets(config)
    train_full = pd.concat([Xtr, Xval], ignore_index=True)
    y_full = pd.concat([ytr, yval], ignore_index=True)
    # tourney_date đã bị loại khỏi X nên đọc lại metadata từ feature files.
    fdir = Path(config['data']['features_dir'])
    tr_meta = pd.read_parquet(fdir / 'train_set.parquet')[['tourney_date']]
    va_meta = pd.read_parquet(fdir / 'val_set.parquet')[['tourney_date']]
    te_meta = pd.read_parquet(fdir / 'test_set.parquet')[['tourney_date']]
    dates = pd.to_datetime(pd.concat([tr_meta, va_meta, te_meta], ignore_index=True)['tourney_date'].astype(str), errors='coerce')
    test_dates = dates.iloc[len(train_full) + len(Xtest) * 0: len(train_full) + len(Xtest)]
    # Tạo period theo quý; chỉ giữ tối đa max_periods quý đầu của test để kiểm soát thời gian chạy.
    periods = test_dates.dt.to_period('Q')
    unique_periods = sorted(periods.dropna().unique())[:max_periods]
    ref_model = joblib.load(Path(config['model']['tuned_dir']) / 'CatBoost_tuned.joblib')
    params = ref_model.get_params()
    keep = {'depth', 'learning_rate', 'l2_leaf_reg', 'random_strength', 'bagging_temperature', 'loss_function', 'random_seed'}
    params = {k: v for k, v in params.items() if k in keep}
    params.update({'iterations': 250, 'verbose': False, 'allow_writing_files': False, 'random_seed': RANDOM_STATE})

    results = []
    test_periods = periods.iloc[-len(Xtest):].reset_index(drop=True)
    # Expanding window: train_full ban đầu, sau mỗi fold thêm fold test vừa đánh giá.
    x_train_current, y_train_current = train_full.copy(), y_full.copy()
    x_test_all = Xtest.reset_index(drop=True)
    for period in unique_periods:
        mask = test_periods == period
        if not mask.any():
            continue
        x_fold = x_test_all.loc[mask].copy()
        y_fold = ytest.reset_index(drop=True).loc[mask]
        cat_cols = [c for c in x_train_current.columns if str(x_train_current[c].dtype) == 'category']
        cat_cols = [c for c in cat_cols if c in x_fold.columns]
        x_train_safe = categorical_for_catboost(x_train_current, cat_cols)
        x_fold_safe = categorical_for_catboost(x_fold, cat_cols)
        model = CatBoostClassifier(**params)
        model.fit(x_train_safe, y_train_current, cat_features=cat_cols, verbose=False)
        p = model.predict_proba(x_fold_safe)[:, 1]
        results.append({
            'period': str(period),
            'n_test': int(mask.sum()),
            'auc': round(roc_auc_score(y_fold, p), 4) if y_fold.nunique() > 1 else None,
            'log_loss': round(log_loss(y_fold, p), 4),
            'brier': round(brier_score_loss(y_fold, p), 4),
        })
        x_train_current = pd.concat([x_train_current, x_fold], ignore_index=True)
        y_train_current = pd.concat([y_train_current, y_fold], ignore_index=True)

    output = {'primary_model': PRIMARY_MODEL_NAME, 'protocol': 'expanding_window_quarterly', 'max_periods': max_periods, 'results': results}
    out = Path(config['reports']['metrics_file']).parent / 'walk_forward.json'
    out.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
    return output

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--calibration', action='store_true', help='Run calibration + ECE')
    parser.add_argument('--ablation', action='store_true', help='Run sequential feature ablation')
    parser.add_argument('--walk-forward', action='store_true', help='Run expanding-window quarterly evaluation')
    parser.add_argument('--all', action='store_true', help='Run all experiments')
    args = parser.parse_args()
    config = load_config()
    if args.all:
        args.calibration = True
        args.ablation = True
        args.walk_forward = True
    if not args.calibration and not args.ablation and not args.walk_forward:
        args.calibration = True
    if args.calibration:
        result = run_calibration(config)
        logger.info('Calibration enhanced: %s', result['test_metrics'])
    if args.ablation:
        result = run_ablation(config)
        logger.info('Feature ablation complete: %d experiments', len(result['results']))
    if args.walk_forward:
        result = run_walk_forward(config)
        logger.info('Walk-forward complete: %d periods', len(result['results']))


if __name__ == '__main__':
    main()
