"""
20_odds_ablation.py — Tài liệu hoá nguồn gốc (provenance) cột odds + ablation
WITH/WITHOUT odds (MASTER FIX LIST P2#12).

BỐI CẢNH: Bộ dữ liệu có các cột odds (tỷ lệ cược) lấy từ Bet365 (max/avg
qua nhiều nhà cái, xem 07_feature_engineering.py) nhưng ĐỘ PHỦ RẤT THẤP —
xem cảnh báo ở 17_backtest_roi.py ("Độ phủ odds chỉ ~6%"). Điều này quan
trọng vì: (1) nếu odds giúp AUC tăng mạnh, nghĩa là model đang dựa nhiều
vào 1 feature chỉ có ở thiểu số trận (rủi ro khi thiếu odds ở production);
(2) cần biết RÕ đóng góp thực sự của odds để không vô tình diễn giải sai
"model giỏi" trong khi thực ra là "model đang minh hoạ lại chính odds thị
trường".

PHƯƠNG PHÁP: Train 2 phiên bản CatBoost (cùng kiến trúc/tham số baseline,
cùng random_state) — (A) ĐẦY ĐỦ feature (bao gồm odds), (B) LOẠI BỎ toàn bộ
cột có nguồn gốc từ odds — rồi so sánh AUC/Brier/LogLoss trên CÙNG tập
validation & test. Không dùng test set để chọn model nào "tốt hơn" — đây
thuần tuý là NGHIÊN CỨU ĐÓNG GÓP FEATURE, không phải model selection.
"""
import sys
import json
import importlib
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.logger import get_logger, load_config
from src.utils.categorical import get_unified_categories, apply_unified_categorical_dtype, categorical_for_catboost

import pandas as pd
import numpy as np
from catboost import CatBoostClassifier

# Dùng LẠI DeLong test + bootstrap CI đã có (P1#7) thay vì viết lại — đây
# chính là công cụ đúng để trả lời "chênh lệch AUC trên tập con có odds
# (n nhỏ) có phải chỉ là nhiễu hay không", tránh kết luận vội từ 1 con số
# điểm (point estimate) duy nhất (lỗ hổng phát hiện khi chấm điểm lại).
_stat_sig = importlib.import_module("src.pipelines.15_statistical_significance")
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

logger = get_logger(__name__)

ODDS_COLS = [
    'p1_max_odds', 'p2_max_odds', 'p1_avg_odds', 'p2_avg_odds',
    'max_odds_implied_prob_diff', 'avg_odds_implied_prob_diff',
]
RANDOM_STATE = 42


def _fit_eval(X_train, y_train, X_val, y_val, X_test, y_test, cat_cols, label):
    model = CatBoostClassifier(
        iterations=300, depth=6, learning_rate=0.05,
        random_state=RANDOM_STATE, verbose=0, allow_writing_files=False,
    )
    model.fit(X_train, y_train, cat_features=cat_cols, verbose=0)

    out = {}
    for split_name, X, y in [('val', X_val, y_val), ('test', X_test, y_test)]:
        proba = model.predict_proba(X)[:, 1]
        out[split_name] = {
            'auc': round(float(roc_auc_score(y, proba)), 4),
            'brier': round(float(brier_score_loss(y, proba)), 4),
            'log_loss': round(float(log_loss(y, proba)), 4),
        }
    logger.info(f"  [{label}] Val AUC={out['val']['auc']}, Test AUC={out['test']['auc']}, "
                f"Test Brier={out['test']['brier']}, Test LogLoss={out['test']['log_loss']}")
    return out, model


def _eval_on_subset(model, X, y, mask, label):
    """Đánh giá 1 model đã fit trên MỘT TẬP CON của test set (P2#12 mở
    rộng — IMPROVEMENT_PLAN.md mục 3): so sánh WITH vs WITHOUT odds trên
    TOÀN BỘ test set (92% không có odds) sẽ pha loãng đóng góp thực sự của
    odds trên đúng nhóm trận CÓ odds. Đánh giá riêng trên tập con này mới
    trả lời đúng câu hỏi "trong số trận CÓ odds, dùng odds có ích không?".

    Trả về cả `proba` (không đưa vào JSON) để tính DeLong test / bootstrap CI
    ở nơi gọi — CHỈ có point-estimate AUC là không đủ để kết luận với cỡ mẫu
    nhỏ (lỗ hổng phát hiện khi chấm điểm lại: +0.0020 trên n=2016 CÓ THỂ chỉ
    là nhiễu nếu không kiểm định).
    """
    X_sub, y_sub = X[mask], y[mask]
    if len(X_sub) == 0:
        return None
    proba = model.predict_proba(X_sub)[:, 1]
    result = {
        'n_matches': int(mask.sum()),
        'auc': round(float(roc_auc_score(y_sub, proba)), 4),
        'brier': round(float(brier_score_loss(y_sub, proba)), 4),
        'log_loss': round(float(log_loss(y_sub, proba)), 4),
        'proba': proba,
        'y_true': y_sub.to_numpy() if hasattr(y_sub, 'to_numpy') else np.asarray(y_sub),
    }
    logger.info(f"  [{label}, chỉ {result['n_matches']} trận CÓ odds] "
                f"AUC={result['auc']}, Brier={result['brier']}, LogLoss={result['log_loss']}")
    return result


def run_odds_ablation():
    config = load_config()
    features_dir = Path(config['data']['features_dir'])

    train_df = pd.read_parquet(features_dir / "train_set.parquet")
    val_df = pd.read_parquet(features_dir / "val_set.parquet")
    test_df = pd.read_parquet(features_dir / "test_set.parquet")

    odds_cols_present = [c for c in ODDS_COLS if c in train_df.columns]
    n_train_with_odds = int(train_df[odds_cols_present[0]].notna().sum()) if odds_cols_present else 0
    coverage_pct = round(100 * n_train_with_odds / len(train_df), 2) if len(train_df) else 0.0

    logger.info("=" * 60)
    logger.info("ODDS PROVENANCE & ABLATION (WITH vs WITHOUT ODDS)")
    logger.info("=" * 60)
    logger.info(f"Cột odds tìm thấy: {odds_cols_present}")
    logger.info(
        f"Nguồn gốc: p1/p2_max_odds & p1/p2_avg_odds tính từ các cột odds thô "
        f"(vd. B365W/B365L, MaxW/MaxL, AvgW/AvgL...) trong file gốc "
        f"{config['data']['raw_file']}, gán theo player thắng/thua rồi ánh xạ "
        f"lại thành p1/p2 sau bước hoán đổi ngẫu nhiên (xem 07_feature_engineering.py). "
        f"*_implied_prob_diff = chênh lệch xác suất ngầm định (implied probability, "
        f"CHƯA de-vig) suy ra trực tiếp từ odds."
    )
    logger.info(f"Độ phủ odds trên TRAIN: {n_train_with_odds}/{len(train_df)} trận ({coverage_pct}%).")

    target_col = 'target'
    exclude_cols = [target_col, 'tourney_date']

    def _xy(df):
        X = df.drop(columns=[c for c in exclude_cols if c in df.columns])
        y = df[target_col]
        return X, y

    X_train, y_train = _xy(train_df)
    X_val, y_val = _xy(val_df)
    X_test, y_test = _xy(test_df)

    cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    # LỖI ĐÃ SỬA (tận gốc — cùng nguyên nhân với 10/11/12/15/17/19/21): dùng
    # lại ĐÚNG vocab đã lưu lúc train (models/unified_categories.json) thay
    # vì tự tính lại — nhất quán với toàn bộ pipeline, tránh NaN do giá trị
    # category "lạ" so với 1 vocab tính lại độc lập ở đây.
    cats_path = Path(config['model']['models_dir']) / 'unified_categories.json'
    with open(cats_path, 'r', encoding='utf-8') as f:
        unified = json.load(f)
    X_train = apply_unified_categorical_dtype(X_train, unified)
    X_val = apply_unified_categorical_dtype(X_val, unified)
    X_test = apply_unified_categorical_dtype(X_test, unified)
    X_train = categorical_for_catboost(X_train, cat_cols)
    X_val = categorical_for_catboost(X_val, cat_cols)
    X_test = categorical_for_catboost(X_test, cat_cols)

    logger.info("\n[A] Train WITH odds (đầy đủ feature)...")
    result_with, model_with = _fit_eval(X_train, y_train, X_val, y_val, X_test, y_test, cat_cols, "WITH odds")

    logger.info("\n[B] Train WITHOUT odds (loại bỏ toàn bộ cột odds)...")
    drop_cols = [c for c in odds_cols_present if c in X_train.columns]
    cat_cols_no_odds = [c for c in cat_cols if c not in drop_cols]
    X_test_no_odds = X_test.drop(columns=drop_cols)
    result_without, model_without = _fit_eval(
        X_train.drop(columns=drop_cols), y_train,
        X_val.drop(columns=drop_cols), y_val,
        X_test_no_odds, y_test,
        cat_cols_no_odds, "WITHOUT odds",
    )

    auc_delta_test = round(result_with['test']['auc'] - result_without['test']['auc'], 4)

    # --- Phân tích mở rộng (IMPROVEMENT_PLAN.md mục 3): đánh giá CHỈ trên
    # tập con test set CÓ odds thật — trả lời đúng câu hỏi "trong số trận
    # CÓ odds, dùng odds có ích không?" thay vì bị pha loãng bởi ~92% trận
    # không có odds trên toàn bộ test set.
    logger.info("\n[C] Đánh giá riêng trên tập con test set CÓ odds thật...")
    has_odds_mask = X_test[odds_cols_present[0]].notna() if odds_cols_present else pd.Series(False, index=X_test.index)
    subset_with = _eval_on_subset(model_with, X_test, y_test, has_odds_mask, "WITH odds")
    subset_without = _eval_on_subset(model_without, X_test_no_odds, y_test, has_odds_mask, "WITHOUT odds")
    subset_auc_delta = (
        round(subset_with['auc'] - subset_without['auc'], 4)
        if subset_with and subset_without else None
    )

    # --- Kiểm định thống kê cho chênh lệch trên tập con (IMPROVEMENT_PLAN.md
    # mục 3, bản vá sau khi chấm điểm lại): +0.0020 trên n=2016 là 1 point
    # estimate — cần DeLong test (2 model dự đoán trên CÙNG các trận, so
    # sánh AUC có tương quan) + bootstrap CI để biết đây có phải nhiễu hay
    # không, KHÔNG kết luận vội chỉ từ 1 con số chênh lệch.
    subset_significance = None
    if subset_with and subset_without:
        delong_result = _stat_sig.delong_roc_test(
            subset_with['y_true'], subset_with['proba'], subset_without['proba'])
        ci_with = _stat_sig.bootstrap_auc_ci(subset_with['y_true'], subset_with['proba'])
        ci_without = _stat_sig.bootstrap_auc_ci(subset_without['y_true'], subset_without['proba'])
        subset_significance = {
            'delong_test': delong_result,
            'bootstrap_ci_with_odds': ci_with,
            'bootstrap_ci_without_odds': ci_without,
            'interpretation': (
                f"DeLong p={delong_result['p_value_display']} — "
                + ("CÓ ý nghĩa thống kê (p<0.05): có bằng chứng odds giúp ích thật trên nhóm "
                   "trận có odds, dù hiệu ứng nhỏ."
                   if delong_result['significant_at_0.05'] else
                   "KHÔNG có ý nghĩa thống kê (p≥0.05): chênh lệch +{:.4f} AUC quan sát được "
                   "CÓ THỂ chỉ là nhiễu ngẫu nhiên do cỡ mẫu nhỏ (n={}), KHÔNG đủ căn cứ để "
                   "khẳng định odds giúp ích.".format(subset_auc_delta or 0, subset_with['n_matches']))
            ),
        }
        logger.info(f"  DeLong test (WITH vs WITHOUT odds, tập con): "
                    f"p={delong_result['p_value_display']}, "
                    f"{'CÓ' if delong_result['significant_at_0.05'] else 'KHÔNG'} ý nghĩa ở mức 5%")
        # Bỏ mảng proba/y_true thô trước khi ghi JSON (không cần lưu, chỉ dùng để tính)
        del subset_with['proba'], subset_with['y_true']
        del subset_without['proba'], subset_without['y_true']

    output = {
        'odds_columns': odds_cols_present,
        'odds_provenance': (
            "p1/p2_max_odds, p1/p2_avg_odds: tổng hợp (max/trung bình) odds thị trường "
            "từ nhiều nhà cái trong file gốc, gán lại theo p1/p2 sau hoán đổi ngẫu nhiên. "
            "*_implied_prob_diff: chênh lệch 1/odds giữa 2 player (implied probability "
            "THÔ, CHƯA de-vig — de-vig chỉ áp dụng trong 17_backtest_roi.py cho backtest)."
        ),
        'odds_coverage_train_pct': coverage_pct,
        'odds_coverage_note': (
            "Độ phủ odds thấp (~6-10% tuỳ tập) — các trận không có odds được model "
            "(CatBoost, xử lý NaN native) coi là missing, KHÔNG bị loại hay impute giả."
        ),
        'with_odds': result_with,
        'without_odds': result_without,
        'test_auc_delta_with_minus_without': auc_delta_test,
        'subset_with_odds_only': {
            'with_odds_model': subset_with,
            'without_odds_model': subset_without,
            'auc_delta_with_minus_without': subset_auc_delta,
            'significance': subset_significance,
            'note': (
                "Đánh giá CHỈ trên tập con test set thực sự CÓ odds (~8% số trận) — "
                "trả lời câu hỏi 'trong số trận CÓ odds, dùng odds có ích không?', "
                "không bị pha loãng bởi phần lớn trận không có odds như so sánh ở "
                "trên (test_auc_delta_with_minus_without, đo trên 100% test set). "
                "XEM `significance` trước khi kết luận — chênh lệch điểm (point estimate) "
                "một mình KHÔNG đủ để khẳng định odds có ích với cỡ mẫu nhỏ."
            ),
        },
        'methodology_note': (
            "So sánh này CHỈ nhằm đo mức đóng góp của feature odds vào hiệu năng — "
            "KHÔNG dùng kết quả trên để chọn model production (primary_model vẫn cố "
            "định là CatBoost_tuned, xem src/utils/model_registry.py). Có 2 góc nhìn: "
            "(1) trên TOÀN BỘ test set — phản ánh đúng thực tế production nơi phần lớn "
            "trận không có odds; (2) chỉ trên tập con CÓ odds (subset_with_odds_only) — "
            "phản ánh đúng giá trị biên của odds khi nó thực sự tồn tại, không bị pha "
            "loãng bởi cỡ mẫu."
        ),
    }

    out_path = Path(config['reports']['metrics_file']).parent / "odds_ablation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    logger.info(f"\nChênh lệch Test AUC (WITH - WITHOUT odds, toàn bộ test set): {auc_delta_test:+.4f}")
    if subset_auc_delta is not None:
        logger.info(f"Chênh lệch Test AUC (WITH - WITHOUT odds, CHỈ trận có odds, "
                    f"n={subset_with['n_matches']}): {subset_auc_delta:+.4f}")
        logger.info(f"  → {subset_significance['interpretation']}")
    logger.info(f"Report: {out_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    run_odds_ablation()
