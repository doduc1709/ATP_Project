"""Refit lại CatBoost/LightGBM/XGBoost với best_params ĐÃ CÓ (không search
lại — search space không đổi cho 3 model này), nhưng sửa cách refit để dùng
số vòng lặp thực sự hiệu quả (đo qua CV có early stopping) thay vì giá trị
suggest ban đầu — xem _recompute_avg_best_iteration() trong
11_hyperparameter_tuning.py và IMPROVEMENT_PLAN.md mục 1.

Usage: python3 scripts/_refit_reduce_overfitting.py
"""
import sys
import json
import time
import importlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
from sklearn.model_selection import TimeSeriesSplit
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src.utils.logger import get_logger, load_config

mod = importlib.import_module("src.pipelines.11_hyperparameter_tuning")
logger = get_logger(__name__)

config = load_config()
tuned_dir = Path(config['model']['tuned_dir'])
results_path = Path(config['reports']['metrics_file']).parent / "tuning_results.json"

existing_results = json.loads(results_path.read_text(encoding='utf-8'))

logger.info("Chuẩn bị dữ liệu...")
X, y, cat_cols, unified_categories = mod._prepare_data(config)
tscv = TimeSeriesSplit(n_splits=mod.N_SPLITS)

for model_name, model_type, ModelClass, iter_key, extra_params in [
    ("CatBoost", "catboost", CatBoostClassifier, "iterations",
     {'verbose': 0, 'random_state': mod.RANDOM_STATE, 'allow_writing_files': False, 'thread_count': -1}),
    ("LightGBM", "lightgbm", LGBMClassifier, "n_estimators",
     {'random_state': mod.RANDOM_STATE, 'verbose': -1, 'n_jobs': -1}),
    ("XGBoost", "xgboost", XGBClassifier, "n_estimators",
     {'eval_metric': 'logloss', 'random_state': mod.RANDOM_STATE, 'enable_categorical': True, 'n_jobs': -1}),
]:
    logger.info(f"\n=== {model_name} ===")
    best_params = existing_results[model_name]["best_params"].copy()
    old_iter = best_params[iter_key]

    t0 = time.time()
    final_iter, fold_iters = mod._recompute_avg_best_iteration(
        model_type, best_params, X, y, cat_cols, tscv)
    logger.info(f"{model_name}: suggest ban đầu {iter_key}={old_iter} -> "
                f"số vòng hiệu quả thực tế qua CV = {final_iter} (từng fold: {fold_iters})")

    best_params[iter_key] = final_iter
    best_params.update(extra_params)
    model = ModelClass(**best_params)
    if model_type == "catboost":
        model.fit(X, y, cat_features=cat_cols, verbose=0)
    else:
        model.fit(X, y)
    joblib.dump(model, tuned_dir / f"{model_name}_tuned.joblib")

    existing_results[model_name]["final_iterations_used"] = final_iter
    existing_results[model_name]["fold_best_iterations"] = fold_iters
    existing_results[model_name]["refit_note"] = (
        f"Refit dùng {final_iter} vòng (đo qua CV có early stopping), "
        f"thay vì {old_iter} vòng suggest ban đầu (chỉ là cận trên Optuna thử) "
        f"— xem IMPROVEMENT_PLAN.md mục 1."
    )
    logger.info(f"{model_name}: refit xong, mất {time.time()-t0:.0f}s. Đã lưu {model_name}_tuned.joblib")

results_path.write_text(json.dumps(existing_results, indent=4, ensure_ascii=False), encoding='utf-8')
logger.info(f"\nĐã cập nhật {results_path}")
print("REFIT_DONE CatBoost LightGBM XGBoost")
