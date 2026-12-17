"""Chạy tuning cho TỪNG model riêng lẻ (CatBoost/LightGBM/XGBoost/RandomForest)
bằng cách import lại đúng các hàm/hằng số từ src/pipelines/11_hyperparameter_tuning.py
(KHÔNG lặp lại/đổi logic) -- chỉ để chia nhỏ runtime cho phù hợp với giới hạn
thời gian mỗi lệnh trong môi trường sandbox hiện tại. Dùng Optuna storage
(SQLite) để CHECKPOINT giữa các lần gọi: mỗi lần chạy chỉ thêm một số trial
giới hạn (BATCH_TRIALS) rồi thoát; lần gọi sau tự resume đúng study đó cho
tới khi đủ N_TRIALS (=10, giống hệt cấu hình gốc), rồi mới refit trên toàn
bộ dữ liệu bằng best_params và lưu model + kết quả — logic tuning hoàn toàn
giống tune_hyperparameters() gốc, chỉ khác cách chia nhỏ theo thời gian.

Usage: python3 scripts/_tune_one_model.py <CatBoost|LightGBM|XGBoost|RandomForest> [batch_trials]
"""
import sys
import time
import json
import importlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import optuna
from optuna.pruners import MedianPruner
from sklearn.model_selection import TimeSeriesSplit
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

from src.utils.logger import get_logger, load_config

mod = importlib.import_module("src.pipelines.11_hyperparameter_tuning")

logger = get_logger(__name__)

MODEL_NAME = sys.argv[1]
assert MODEL_NAME in ("CatBoost", "LightGBM", "XGBoost", "RandomForest")
BATCH_TRIALS = int(sys.argv[2]) if len(sys.argv) > 2 else 2

config = load_config()
tuned_dir = Path(config['model']['tuned_dir'])
tuned_dir.mkdir(parents=True, exist_ok=True)
partial_results_path = Path(config['reports']['metrics_file']).parent / "tuning_results_partial.json"
storage_path = tuned_dir / "_optuna_checkpoint.db"
storage_url = f"sqlite:///{storage_path}"

logger.info(f"Chuẩn bị dữ liệu cho tuning {MODEL_NAME} (batch={BATCH_TRIALS} trial/lần gọi)...")
X, y, cat_cols, unified_categories = mod._prepare_data(config)
tscv = TimeSeriesSplit(n_splits=mod.N_SPLITS)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _make_pruner():
    return MedianPruner(n_startup_trials=3, n_warmup_steps=0)


def _make_sampler():
    return optuna.samplers.TPESampler(seed=mod.RANDOM_STATE)


study = optuna.create_study(
    direction='maximize', study_name=MODEL_NAME, pruner=_make_pruner(), sampler=_make_sampler(),
    storage=storage_url, load_if_exists=True,
)

n_done = len(study.trials)
n_remaining = max(0, mod.N_TRIALS - n_done)
logger.info(f"{MODEL_NAME}: đã có {n_done}/{mod.N_TRIALS} trial từ trước (checkpoint).")

if n_remaining > 0:
    n_this_batch = min(BATCH_TRIALS, n_remaining)
    t0 = time.time()
    if MODEL_NAME == "CatBoost":
        study.optimize(lambda trial: mod._objective_catboost(trial, X, y, cat_cols, tscv), n_trials=n_this_batch, show_progress_bar=False)
    elif MODEL_NAME == "LightGBM":
        study.optimize(lambda trial: mod._objective_lightgbm(trial, X, y, cat_cols, tscv), n_trials=n_this_batch, show_progress_bar=False)
    elif MODEL_NAME == "XGBoost":
        study.optimize(lambda trial: mod._objective_xgboost(trial, X, y, tscv), n_trials=n_this_batch, show_progress_bar=False)
    elif MODEL_NAME == "RandomForest":
        X_enc = mod._get_ordinal_encoded(X, unified_categories)
        study.optimize(lambda trial: mod._objective_rf(trial, X_enc, y, tscv), n_trials=n_this_batch, show_progress_bar=False)
    logger.info(f"{MODEL_NAME}: chạy thêm {n_this_batch} trial mất {time.time()-t0:.0f}s. "
                f"Tổng hiện có: {len(study.trials)}/{mod.N_TRIALS}.")
    print(f"BATCH_DONE {MODEL_NAME} total_trials={len(study.trials)}/{mod.N_TRIALS} best_auc_so_far={study.best_value:.4f}")
else:
    logger.info(f"{MODEL_NAME}: ĐÃ ĐỦ {mod.N_TRIALS} trial — tiến hành refit + lưu model.")
    t0 = time.time()
    best_params = study.best_params.copy()
    fold_iters = None
    final_iter_used = None

    if MODEL_NAME == "CatBoost":
        final_iter_used, fold_iters = mod._recompute_avg_best_iteration(
            'catboost', best_params, X, y, cat_cols, tscv)
        logger.info(f"CatBoost: số vòng lặp hiệu quả trung bình qua CV = {final_iter_used} "
                    f"(từng fold: {fold_iters}; suggest ban đầu: {best_params['iterations']})")
        best_params['iterations'] = final_iter_used
        best_params.update({'verbose': 0, 'random_state': mod.RANDOM_STATE, 'allow_writing_files': False, 'thread_count': -1})
        best_model = CatBoostClassifier(**best_params)
        best_model.fit(X, y, cat_features=cat_cols, verbose=0)
        joblib.dump(best_model, tuned_dir / "CatBoost_tuned.joblib")
    elif MODEL_NAME == "LightGBM":
        final_iter_used, fold_iters = mod._recompute_avg_best_iteration(
            'lightgbm', best_params, X, y, cat_cols, tscv)
        logger.info(f"LightGBM: số vòng lặp hiệu quả trung bình qua CV = {final_iter_used} "
                    f"(từng fold: {fold_iters}; suggest ban đầu: {best_params['n_estimators']})")
        best_params['n_estimators'] = final_iter_used
        best_params.update({'random_state': mod.RANDOM_STATE, 'verbose': -1, 'n_jobs': -1})
        best_model = LGBMClassifier(**best_params)
        best_model.fit(X, y)
        joblib.dump(best_model, tuned_dir / "LightGBM_tuned.joblib")
    elif MODEL_NAME == "XGBoost":
        final_iter_used, fold_iters = mod._recompute_avg_best_iteration(
            'xgboost', best_params, X, y, cat_cols, tscv)
        logger.info(f"XGBoost: số vòng lặp hiệu quả trung bình qua CV = {final_iter_used} "
                    f"(từng fold: {fold_iters}; suggest ban đầu: {best_params['n_estimators']})")
        best_params['n_estimators'] = final_iter_used
        best_params.update({'eval_metric': 'logloss', 'random_state': mod.RANDOM_STATE, 'enable_categorical': True, 'n_jobs': -1})
        best_model = XGBClassifier(**best_params)
        best_model.fit(X, y, verbose=False)
        joblib.dump(best_model, tuned_dir / "XGBoost_tuned.joblib")
    elif MODEL_NAME == "RandomForest":
        X_enc = mod._get_ordinal_encoded(X, unified_categories)
        best_params.update({'random_state': mod.RANDOM_STATE, 'n_jobs': -1})
        best_model = RandomForestClassifier(**best_params)
        best_model.fit(X_enc, y)
        joblib.dump(best_model, tuned_dir / "RandomForest_tuned.joblib")

    result = {
        MODEL_NAME: {
            'best_cv_auc': study.best_value,
            'best_params': study.best_params,
            'final_iterations_used': final_iter_used,
            'fold_best_iterations': fold_iters,
            'n_trials': mod.N_TRIALS,
            'tuning_time_seconds_refit': round(time.time() - t0, 1),
            'n_pruned': sum(1 for t in study.trials if t.state.name == 'PRUNED'),
        }
    }
    logger.info(f"{MODEL_NAME} best AUC (CV): {study.best_value:.4f}; refit mất {time.time()-t0:.0f}s")
    logger.info(f"{MODEL_NAME} best params: {study.best_params}")

    existing = {}
    if partial_results_path.exists():
        existing = json.loads(partial_results_path.read_text(encoding='utf-8'))
    existing.update(result)
    partial_results_path.parent.mkdir(parents=True, exist_ok=True)
    partial_results_path.write_text(json.dumps(existing, indent=4, ensure_ascii=False), encoding='utf-8')
    logger.info(f"Đã ghi kết quả cuối cùng vào {partial_results_path}")
    print(f"MODEL_DONE {MODEL_NAME} auc={study.best_value:.4f}")

