"""
15_statistical_significance.py — Kiểm định ý nghĩa thống kê (CẬP NHẬT)
====================================================================

VẤN ĐỀ HỌC THUẬT CẦN GIẢI QUYẾT: bảng so sánh 4 mô hình trong
`experiments/metrics.json` chỉ đưa ra 1 con số AUC duy nhất cho mỗi model
(vd. CatBoost 0.7498 vs LightGBM 0.7466). Câu hỏi mà bất kỳ hội đồng chấm
NCKH nghiêm túc nào cũng sẽ hỏi: **"Chênh lệch 0.0032 đó có ý nghĩa thống kê
hay chỉ là nhiễu ngẫu nhiên do cách chia tập test?"** — một đề tài rigor sẽ
trả lời được câu này bằng số liệu, không phải bằng lời khẳng định suông.

CẬP NHẬT:
- Thêm TẤT CẢ tuned models (LightGBM_tuned, XGBoost_tuned, RandomForest_tuned)
- So sánh pairwise TOÀN DIỆN giữa tất cả models
- Tạo heatmap p-value matrix
- Tạo forest plot cho bootstrap CI

Script này bổ sung 2 phân tích thống kê chuẩn cho bài toán so sánh mô hình:

1. **DeLong's test** — kiểm định thống kê chuẩn (Sun & Xu, 2014) để so sánh
   AUC của 2 mô hình được đánh giá trên CÙNG một tập test (correlated ROC
   curves) — cho ra p-value, khác với so sánh 2 AUC độc lập bằng mắt.
2. **Bootstrap confidence interval** — khoảng tin cậy 95% cho AUC của từng
   model bằng cách resample tập test 1000 lần, cho thấy độ bất định của mỗi
   con số AUC thay vì chỉ là 1 điểm ước lượng.

Kết quả lưu vào `experiments/statistical_significance.json` và hiển thị lại
ở trang Analytics của Streamlit app (project/pages/Analytics.py).
"""

import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.logger import get_logger, load_config
from src.utils.categorical import get_unified_categories, apply_unified_categorical_dtype, ordinal_encode, categorical_for_catboost
from src.utils.model_registry import PRIMARY_MODEL_NAME

logger = get_logger(__name__)

N_BOOTSTRAP = 1000
RANDOM_STATE = 42
ALPHA = 0.05
# LỖI ĐÃ SỬA (P1#7): scipy.stats.norm.cdf/sf có thể underflow về đúng 0.0
# với |z| rất lớn (2 model gần như hoàn toàn khác nhau) -> p-value=0.0
# tuyệt đối là một khẳng định sai (không có p-value nào thực sự bằng 0,
# chỉ là nhỏ hơn độ chính xác float64 có thể biểu diễn). Floor ở một giá
# trị rất nhỏ nhưng khác 0, và đánh dấu rõ khi bị floor để báo cáo đúng
# dạng "p < 1e-300" thay vì "p = 0".
P_VALUE_FLOOR = 1e-300


def _safe_round_p(p_raw: float):
    """Làm tròn p-value về 6 chữ số thập phân — NHƯNG chỉ khi p đủ lớn để
    làm vậy còn giữ được ý nghĩa (>= 1e-6). Dùng chung cho CẢ p-value thô
    (delong_roc_test) VÀ p-value đã hiệu chỉnh Holm-Bonferroni — tách ra
    thành 1 hàm dùng chung để tránh lặp lại đúng bug đã có: round(p, 6) vô
    điều kiện với p cực nhỏ (nhưng có thật) vẫn cho ra "0.000000", tức lại
    báo cáo p=0 tuyệt đối qua 1 đường khác (P1#7). Trả về (p_value, p_display).
    """
    if p_raw <= 0.0:
        return P_VALUE_FLOOR, f"< {P_VALUE_FLOOR:.0e}"
    if p_raw < 1e-6:
        return p_raw, f"{p_raw:.2e}"
    return round(p_raw, 6), f"{round(p_raw, 6):.6f}"


def holm_bonferroni_correction(p_values, alpha: float = ALPHA):
    """Hiệu chỉnh Holm-Bonferroni cho multiple comparisons (P1#7).

    LỖI ĐÃ SỬA: bản cũ báo p-value THÔ cho TỪNG cặp so sánh riêng lẻ mà
    không hiệu chỉnh cho việc so sánh NHIỀU cặp cùng lúc (với 7 model,
    có C(7,2)=21 phép so sánh pairwise) — xác suất có ít nhất 1 kết quả
    "có ý nghĩa" (p<0.05) chỉ do may rủi tăng lên đáng kể (family-wise
    error rate) khi không hiệu chỉnh. Holm-Bonferroni (step-down) kiểm
    soát FWER chặt chẽ, ít bảo thủ hơn Bonferroni thường mà vẫn hợp lệ
    về mặt thống kê, không yêu cầu các test độc lập.

    Trả về (adjusted_p_values, reject) cùng thứ tự với p_values đầu vào.
    """
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    if m == 0:
        return [], []
    order = np.argsort(p_values)
    sorted_p = p_values[order]

    adj_sorted = np.empty(m)
    running_max = 0.0
    for i in range(m):
        val = (m - i) * sorted_p[i]
        running_max = max(running_max, val)
        adj_sorted[i] = min(running_max, 1.0)

    adjusted = np.empty(m)
    adjusted[order] = adj_sorted
    reject = adjusted < alpha
    return adjusted.tolist(), reject.tolist()


# ===========================================================================
# DeLong's test — cài đặt chuẩn theo Sun & Xu (2014)
# "Fast Implementation of DeLong's Algorithm for Comparing the Areas Under
# Correlated Receiver Operating Characteristic Curves"
# ===========================================================================

def _compute_midrank(x):
    """Tính midrank — bước trung gian bắt buộc của thuật toán DeLong gốc."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N - 1 and Z[j] == Z[j + 1]:
            j += 1
        T[i:j + 1] = 0.5 * (i + j) + 1
        i = j + 1
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(preds_sorted_transposed, label_1_count):
    """Tính ma trận hiệp phương sai AUC theo thuật toán DeLong nhanh."""
    m = label_1_count
    n = preds_sorted_transposed.shape[1] - m
    positive_examples = preds_sorted_transposed[:, :m]
    negative_examples = preds_sorted_transposed[:, m:]
    k = preds_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(positive_examples[r, :])
        ty[r, :] = _compute_midrank(negative_examples[r, :])
        tz[r, :] = _compute_midrank(preds_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(y_true: np.ndarray, proba_a: np.ndarray, proba_b: np.ndarray) -> dict:
    """So sánh AUC của 2 mô hình (proba_a, proba_b) trên CÙNG tập test bằng
    DeLong's test. Trả về AUC mỗi model, chênh lệch, và p-value 2 phía."""
    y_true = np.asarray(y_true)
    order = np.argsort(-y_true)  # positive examples trước
    y_sorted = y_true[order]
    m = int(y_sorted.sum())  # số lượng positive

    preds = np.vstack([np.asarray(proba_a)[order], np.asarray(proba_b)[order]])
    aucs, cov = _fast_delong(preds, m)

    auc_a, auc_b = float(aucs[0]), float(aucs[1])
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    var = max(var, 1e-12)  # tránh chia 0 nếu 2 model giống hệt nhau
    z = (auc_a - auc_b) / np.sqrt(var)

    from scipy import stats
    # LỖI ĐÃ SỬA (P1#7): dùng norm.sf (survival function, 1 - cdf) thay vì
    # 1 - norm.cdf() thô — sf ổn định hơn về số học với |z| lớn (tránh
    # catastrophic cancellation khi cdf(|z|) làm tròn về đúng 1.0). Với
    # |z| CỰC lớn, sf vẫn có thể underflow về đúng 0.0 (vượt quá độ chính
    # xác float64) — khi đó floor ở P_VALUE_FLOOR và đánh dấu rõ
    # `p_value_floored=True` thay vì báo cáo p=0 tuyệt đối (một khẳng
    # định sai — không p-value thực nào bằng 0).
    p_raw = float(2 * stats.norm.sf(abs(z)))
    p_value_floored = p_raw <= 0.0
    p_value_report, p_value_display = _safe_round_p(p_raw)
    p_value = p_value_report  # dùng cho "significant_at_0.05" bên dưới (giá trị đầy đủ độ chính xác)

    return {
        "auc_a": round(auc_a, 4),
        "auc_b": round(auc_b, 4),
        "diff": round(auc_a - auc_b, 4),
        "z_score": round(float(z), 4),
        "p_value": p_value_report,
        "p_value_floored": p_value_floored,
        "p_value_display": p_value_display,
        "significant_at_0.05": bool(p_value < 0.05),
    }


def bootstrap_auc_ci(y_true: np.ndarray, proba: np.ndarray, n_bootstrap: int = N_BOOTSTRAP) -> dict:
    """Khoảng tin cậy 95% cho AUC bằng bootstrap resampling (percentile method)."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.RandomState(RANDOM_STATE)
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    n = len(y_true)

    boot_aucs = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        y_boot, p_boot = y_true[idx], proba[idx]
        if len(np.unique(y_boot)) < 2:
            continue  # bỏ qua nếu bootstrap sample chỉ có 1 lớp
        boot_aucs.append(roc_auc_score(y_boot, p_boot))

    boot_aucs = np.array(boot_aucs)
    return {
        "point_estimate": round(float(roc_auc_score(y_true, proba)), 4),
        "ci_lower_95": round(float(np.percentile(boot_aucs, 2.5)), 4),
        "ci_upper_95": round(float(np.percentile(boot_aucs, 97.5)), 4),
        "std": round(float(boot_aucs.std()), 4),
        "n_bootstrap": len(boot_aucs),
    }


def bootstrap_paired_difference(y_true: np.ndarray, proba_a: np.ndarray, proba_b: np.ndarray,
                                n_bootstrap: int = N_BOOTSTRAP) -> dict:
    """Khoảng tin cậy 95% Bootstrap cho paired difference (model_a - model_b):
    - delta_auc = AUC(a) - AUC(b)
    - delta_brier = Brier(b) - Brier(a) (dương = a tốt hơn, sai số thấp hơn)
    - delta_logloss = LogLoss(b) - LogLoss(a) (dương = a tốt hơn, sai số thấp hơn)
    """
    from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

    rng = np.random.RandomState(RANDOM_STATE)
    y_true = np.asarray(y_true)
    pa = np.asarray(proba_a).clip(0.001, 0.999)
    pb = np.asarray(proba_b).clip(0.001, 0.999)
    n = len(y_true)

    d_aucs, d_briers, d_loglosses = [], [], []

    pe_auc = float(roc_auc_score(y_true, pa) - roc_auc_score(y_true, pb))
    pe_brier = float(brier_score_loss(y_true, pb) - brier_score_loss(y_true, pa))
    pe_logloss = float(log_loss(y_true, pb) - log_loss(y_true, pa))

    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        y_b, pa_b, pb_b = y_true[idx], pa[idx], pb[idx]
        if len(np.unique(y_b)) < 2:
            continue
        d_aucs.append(roc_auc_score(y_b, pa_b) - roc_auc_score(y_b, pb_b))
        d_briers.append(brier_score_loss(y_b, pb_b) - brier_score_loss(y_b, pa_b))
        d_loglosses.append(log_loss(y_b, pb_b) - log_loss(y_b, pa_b))

    d_aucs = np.array(d_aucs)
    d_briers = np.array(d_briers)
    d_loglosses = np.array(d_loglosses)

    return {
        "delta_auc": {
            "point_estimate": round(pe_auc, 4),
            "ci_lower_95": round(float(np.percentile(d_aucs, 2.5)), 4),
            "ci_upper_95": round(float(np.percentile(d_aucs, 97.5)), 4),
            "significant_at_0.05": bool(np.percentile(d_aucs, 2.5) > 0 or np.percentile(d_aucs, 97.5) < 0),
        },
        "delta_brier": {
            "point_estimate": round(pe_brier, 4),
            "ci_lower_95": round(float(np.percentile(d_briers, 2.5)), 4),
            "ci_upper_95": round(float(np.percentile(d_briers, 97.5)), 4),
            "note": "Positive values indicate model_a has lower (better) Brier score than model_b",
        },
        "delta_logloss": {
            "point_estimate": round(pe_logloss, 4),
            "ci_lower_95": round(float(np.percentile(d_loglosses, 2.5)), 4),
            "ci_upper_95": round(float(np.percentile(d_loglosses, 97.5)), 4),
            "note": "Positive values indicate model_a has lower (better) LogLoss than model_b",
        },
    }


# ===========================================================================
# Data & model loading — tái sử dụng logic giống 12_evaluate_models.py
# ===========================================================================

def _load_and_prepare_test(config):
    """LỖI ĐÃ SỬA (tận gốc — cùng nguyên nhân với 10/11/12/16/18/21): tự tính
    lại vocab bằng get_unified_categories() ở đây KHÔNG khớp NGUYÊN VẸN với
    vocab thật đã dùng lúc train (lưu tại models/unified_categories.json) —
    gây crash CatBoost (NaN trong cat_features) và XGBoost (category set
    không khớp chính xác) khi chạy lại trên dữ liệu thật. Nay load lại ĐÚNG
    file JSON đã lưu lúc train (single source of truth, giống inference.py)."""
    features_dir = Path(config['data']['features_dir'])
    test_df = pd.read_parquet(features_dir / "test_set.parquet")
    target_col = 'target'
    exclude_cols = [target_col, 'tourney_date']
    X_test = test_df.drop(columns=[c for c in exclude_cols if c in test_df.columns])
    y_test = test_df[target_col]

    cats_path = Path(config['model']['models_dir']) / 'unified_categories.json'
    with open(cats_path, 'r', encoding='utf-8') as f:
        unified_categories = json.load(f)
    cat_cols = list(unified_categories.keys())
    X_test = apply_unified_categorical_dtype(X_test, unified_categories)
    return X_test, y_test, cat_cols, unified_categories, test_df



def _get_ordinal_encoded(X, unified_categories):
    """Map tất định từ tập category đã hợp nhất — khớp đúng mã hoá với lúc
    train (xem src/utils/categorical.py)."""
    return ordinal_encode(X, unified_categories)


def _plot_results(ci_results, delong_results, model_names, reports_dir):
    """Hình 3 (bản in bài báo): forest plot CI (trên) + ma trận p-value DeLong (dưới)."""
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns

    old_rc = plt.rcParams.copy()
    plt.rcParams.update({'font.family': 'serif',
                         'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif']})

    # Chỉ vẽ mô hình đã tinh chỉnh + 2 chiến lược đối chứng cho dễ đọc.
    # Đặt False để vẽ đủ 9 mô hình như bản cũ (khi đó nên tăng figsize).
    PLOT_ONLY_TUNED = True
    if PLOT_ONLY_TUNED:
        model_names = [m for m in model_names
                       if m.endswith('_tuned') or m.startswith('Baseline_')]
    n = len(model_names)

    BLUE, ORANGE = '#0072B2', '#E69F00'
    pretty = {'Baseline_HigherRank': 'Higher rank',
              'Baseline_FollowOdds': 'Follow odds\u2020'}
    def disp(name):
        if name in pretty:
            return pretty[name]
        return name.replace('_tuned', '').replace('_baseline', ' (base)')
    names_disp = [disp(m) for m in model_names]

    fig = plt.figure(figsize=(6.3, 6.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.85, 1.45], hspace=0.42)

    # ---------- (a) Forest plot: bootstrap 95% CI của AUC ----------
    ax = fig.add_subplot(gs[0])
    ypos = np.arange(n)
    for i, m in enumerate(model_names):
        pe = ci_results[m]['point_estimate']
        lo, hi = ci_results[m]['ci_lower_95'], ci_results[m]['ci_upper_95']
        if m.startswith('Baseline_'):
            kw = dict(fmt='s', color=ORANGE, mfc=ORANGE, mec='black')
        elif m.endswith('_tuned'):
            kw = dict(fmt='o', color=BLUE, mfc=BLUE, mec='black')
        else:
            kw = dict(fmt='o', color=BLUE, mfc='white', mec=BLUE)
        ax.errorbar(pe, i, xerr=[[pe - lo], [hi - pe]], markersize=6.5,
                    capsize=3.5, capthick=1.4, elinewidth=1.4, **kw)
    x_max = max(ci_results[m]['ci_upper_95'] for m in model_names)
    x_min = min(ci_results[m]['ci_lower_95'] for m in model_names)
    x_txt = x_max + 0.002
    for i, m in enumerate(model_names):
        r = ci_results[m]
        ax.text(x_txt, i, f"{r['point_estimate']:.4f} [{r['ci_lower_95']:.4f}, {r['ci_upper_95']:.4f}]",
                va='center', ha='left', fontsize=9.5)
    ax.set_xlim(x_min - 0.004, x_max + 0.027)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names_disp, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('AUC (bootstrap 95% CI)', fontsize=10)
    ax.tick_params(axis='x', labelsize=9)
    ax.set_title('(a) AUC and 95% confidence interval', fontsize=10.5, fontweight='bold', loc='left')
    ax.grid(axis='x', alpha=0.3)

    # ---------- (b) Ma trận p-value DeLong ----------
    ax = fig.add_subplot(gs[1])
    p_matrix = np.ones((n, n))
    holm_matrix = np.ones((n, n))
    for pair_key, result in delong_results.items():
        parts = pair_key.split('_vs_')
        if len(parts) == 2 and parts[0] in model_names and parts[1] in model_names:
            i, j = model_names.index(parts[0]), model_names.index(parts[1])
            p_matrix[i, j] = p_matrix[j, i] = result['p_value']
            holm_matrix[i, j] = holm_matrix[j, i] = result.get('holm_adjusted_p', result['p_value'])

    annot = np.empty((n, n), dtype=object)
    for i in range(n):
        for j in range(n):
            if i == j:
                annot[i, j] = ''
                continue
            p, ph = p_matrix[i, j], holm_matrix[i, j]
            sig = '***' if ph < 0.001 else '**' if ph < 0.01 else '*' if ph < 0.05 else 'ns'
            p_str = '<0.001' if p < 0.001 else f'{p:.3f}'
            annot[i, j] = f'{p_str}\n{sig}'

    shade = np.clip(-np.log10(np.clip(holm_matrix, 1e-300, 1.0)), 0, 4)
    sns.heatmap(shade, mask=np.eye(n, dtype=bool), annot=annot, fmt='',
                cmap='Greys', vmin=0, vmax=4, linewidths=0.8, linecolor='white',
                square=False, ax=ax, annot_kws={'fontsize': 9.5, 'linespacing': 1.1},
                xticklabels=names_disp, yticklabels=names_disp,
                cbar_kws={'label': '\u2212log10 (Holm-adjusted p)', 'shrink': 0.85, 'pad': 0.02})
    ax.set_xticklabels(names_disp, rotation=35, ha='right', fontsize=9.5)
    ax.set_yticklabels(names_disp, rotation=0, fontsize=9.5)
    ax.figure.axes[-1].tick_params(labelsize=9)
    ax.figure.axes[-1].yaxis.label.set_size(9.5)
    ax.set_title("(b) DeLong test: raw p (top), Holm significance (bottom)",
                 fontsize=10.5, fontweight='bold', loc='left')

    n_odds = ci_results.get('Baseline_FollowOdds', {}).get('evaluation_n')
    note = ("* p<0.05, ** p<0.01, *** p<0.001, ns: not significant (Holm-adjusted).\n"
            + (f"\u2020 evaluated on the {n_odds:,} matches with valid odds only." if n_odds else
               "\u2020 evaluated only on matches with valid odds."))
    fig.text(0.01, -0.045, note, fontsize=8, ha='left', va='top')

    plt.savefig(reports_dir / 'statistical_significance.png', dpi=300, bbox_inches='tight')
    plt.close()
    plt.rcParams.update(old_rc)


def run_statistical_significance():
    config = load_config()
    models_dir = Path(config['model']['models_dir'])
    tuned_dir = Path(config['model']['tuned_dir'])
    experiments_dir = Path(config.get('experiments_dir', 'experiments'))
    reports_dir = Path(config['reports']['figures_dir'])
    experiments_dir.mkdir(exist_ok=True, parents=True)
    reports_dir.mkdir(exist_ok=True, parents=True)

    logger.info("=" * 60)
    logger.info("KIỂM ĐỊNH Ý NGHĨA THỐNG KÊ — DeLong's Test + Bootstrap CI")
    logger.info("=" * 60)

    logger.info("Đang tải dữ liệu test + các mô hình đã train...")
    X_test, y_test, cat_cols, unified_categories, test_df = _load_and_prepare_test(config)
    X_enc = _get_ordinal_encoded(X_test, unified_categories)

    # CẬP NHẬT: Thêm TẤT CẢ tuned models + baseline
    model_specs = {
        'CatBoost_tuned': (tuned_dir / "CatBoost_tuned.joblib", False),
        'LightGBM_tuned': (tuned_dir / "LightGBM_tuned.joblib", False),
        'XGBoost_tuned': (tuned_dir / "XGBoost_tuned.joblib", False),
        'RandomForest_tuned': (tuned_dir / "RandomForest_tuned.joblib", True),
        'CatBoost_baseline': (models_dir / "CatBoost_baseline.joblib", False),
        'LightGBM_baseline': (models_dir / "LightGBM_baseline.joblib", False),
        'RandomForest_baseline': (models_dir / "RandomForest_baseline.joblib", True),
    }

    model_probas = {}
    for name, (path, use_encoded) in model_specs.items():
        if not path.exists():
            logger.warning(f"Bỏ qua {name}: không tìm thấy {path}")
            continue
        try:
            model = joblib.load(path)
            if use_encoded:
                try:
                    rf_cols = list(model.feature_names_in_)
                    X_input = X_enc[rf_cols]
                except Exception:
                    X_input = X_enc
            else:
                X_input = X_test
                if name.startswith('CatBoost'):
                    X_input = categorical_for_catboost(X_input, cat_cols)
            model_probas[name] = model.predict_proba(X_input)[:, 1]
            logger.info(f"Đã tính prediction cho {name}")
        except Exception as e:
            logger.error(f"Lỗi khi load/predict {name}: {e}")

    # Bổ sung Heuristic Baselines vào model_probas để kiểm định Research Question 1 (P1)
    if 'p1_rank' in test_df.columns and 'p2_rank' in test_df.columns:
        p1_r = test_df['p1_rank'].fillna(9999)
        p2_r = test_df['p2_rank'].fillna(9999)
        rank_diff = p2_r - p1_r
        proba_rank = 1 / (1 + np.exp(-rank_diff / 100))
        model_probas['Baseline_HigherRank'] = np.clip(proba_rank, 0.01, 0.99).values
        logger.info("Đã tạo prediction cho Baseline_HigherRank")

    odds_col_p1, odds_col_p2 = None, None
    for name in ['b365', 'avg_odds', 'ps', 'max_odds']:
        if f'p1_{name}' in test_df.columns and f'p2_{name}' in test_df.columns:
            odds_col_p1, odds_col_p2 = f'p1_{name}', f'p2_{name}'
            break
    # FollowOdds chỉ hợp lệ trên các trận có ĐỦ hai odds dương. Không được
    # fill NaN = 0.5 rồi đem so sánh với model trên toàn bộ test set, vì như
    # vậy ROC-AUC/DeLong sẽ so sánh hai vector trên hai quần thể khác nhau.
    odds_valid_mask = None
    if odds_col_p1 is not None:
        o1 = pd.to_numeric(test_df[odds_col_p1], errors='coerce')
        o2 = pd.to_numeric(test_df[odds_col_p2], errors='coerce')
        odds_valid_mask = np.isfinite(o1.to_numpy()) & np.isfinite(o2.to_numpy()) & (o1.to_numpy() > 0) & (o2.to_numpy() > 0)
        implied_p1 = (1 / o1) / ((1 / o1) + (1 / o2))
        proba_odds = np.full(len(test_df), np.nan, dtype=float)
        proba_odds[odds_valid_mask] = implied_p1.to_numpy()[odds_valid_mask]
        model_probas['Baseline_FollowOdds'] = np.clip(proba_odds, 0.01, 0.99)
        logger.info(
            "Đã tạo prediction cho Baseline_FollowOdds trên %d/%d trận có odds hợp lệ (%.2f%%).",
            int(odds_valid_mask.sum()), len(test_df), 100 * odds_valid_mask.mean()
        )

    if len(model_probas) < 2:
        logger.error("Cần ít nhất 2 model để so sánh. Dừng lại.")
        return

    y_true = y_test.values
    model_names = list(model_probas.keys())

    # --- 1. Bootstrap CI cho từng model ---
    logger.info(f"\n📊 Bootstrap CI ({N_BOOTSTRAP} lần resample) cho từng model...")
    def _pair_mask(name_a, name_b):
        # Mọi model thông thường dùng toàn bộ test. FollowOdds chỉ được
        # so sánh trên đúng tập con có odds hợp lệ; đây là điều kiện bắt buộc
        # để DeLong/paired bootstrap là paired (cùng y_true dan cùng hàng).
        if 'Baseline_FollowOdds' in (name_a, name_b):
            if odds_valid_mask is None:
                return np.zeros(len(y_true), dtype=bool)
            return odds_valid_mask
        return np.ones(len(y_true), dtype=bool)

    ci_results = {}
    for name, proba in model_probas.items():
        mask = odds_valid_mask if name == 'Baseline_FollowOdds' else np.ones(len(y_true), dtype=bool)
        if mask is None or mask.sum() < 2 or len(np.unique(y_true[mask])) < 2:
            continue
        ci_results[name] = bootstrap_auc_ci(y_true[mask], proba[mask])
        ci = ci_results[name]
        ci['evaluation_n'] = int(mask.sum())
        ci['evaluation_population'] = (
            "test rows with valid odds" if name == 'Baseline_FollowOdds' else "full test set"
        )
        logger.info(f"  {name}: AUC = {ci['point_estimate']} "
                     f"(95% CI: [{ci['ci_lower_95']}, {ci['ci_upper_95']}], n={mask.sum()})")

    # --- 2. DeLong pairwise test — TẤT CẢ các cặp ---
    logger.info("\n🔬 DeLong's test — so sánh TẤT CẢ các cặp...")
    delong_results = {}
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            name_a = model_names[i]
            name_b = model_names[j]
            mask = _pair_mask(name_a, name_b)
            if mask.sum() < 2 or len(np.unique(y_true[mask])) < 2:
                continue
            result = delong_roc_test(y_true[mask], model_probas[name_a][mask], model_probas[name_b][mask])
            result["evaluation_n"] = int(mask.sum())
            result["evaluation_population"] = (
                "test rows with valid odds" if 'Baseline_FollowOdds' in (name_a, name_b)
                else "full test set"
            )
            pair_key = f"{name_a}_vs_{name_b}"
            delong_results[pair_key] = result
            sig = "CÓ Ý NGHĨA" if result["significant_at_0.05"] else "KHÔNG có ý nghĩa"
            logger.info(f"  {name_a} vs {name_b}: "
                         f"diff={result['diff']}, p={result['p_value_display']} ({sig} ở mức 5%, CHƯA hiệu chỉnh)")

    # --- 2b. Holm-Bonferroni correction cho multiple comparisons (P1#7) ---
    logger.info(f"\n🔧 Áp dụng hiệu chỉnh Holm-Bonferroni cho {len(delong_results)} phép so sánh...")
    pair_keys = list(delong_results.keys())
    raw_p_values = [delong_results[k]["p_value"] for k in pair_keys]
    adjusted_p, reject = holm_bonferroni_correction(raw_p_values, alpha=ALPHA)
    n_sig_before = sum(1 for k in pair_keys if delong_results[k]["significant_at_0.05"])
    n_sig_after = 0
    for k, adj_p, rej in zip(pair_keys, adjusted_p, reject):
        # LỖI ĐÃ SỬA (phát hiện khi soát lại báo cáo — CÙNG lớp lỗi P1#7 đã
        # sửa cho p-value thô, nhưng lúc đó quên áp dụng cho holm_adjusted_p):
        # round(adj_p, 6) vô điều kiện khiến 1 số cặp so sánh với AUC cực
        # khác biệt (vd. CatBoost_tuned vs RandomForest_baseline, p thô
        # 2.5e-30) có holm_adjusted_p hiển thị đúng "0.0" trong JSON — lại
        # đúng vấn đề "báo cáo p=0 tuyệt đối" mà P1#7 yêu cầu tránh, chỉ là
        # ở p ĐÃ hiệu chỉnh thay vì p thô. Dùng chung _safe_round_p().
        adj_p_report, adj_p_display = _safe_round_p(float(adj_p))
        delong_results[k]["holm_adjusted_p"] = adj_p_report
        delong_results[k]["holm_adjusted_p_display"] = adj_p_display
        delong_results[k]["significant_after_holm"] = bool(rej)
        if rej:
            n_sig_after += 1
    logger.info(
        f"  Trước hiệu chỉnh: {n_sig_before}/{len(pair_keys)} cặp có ý nghĩa (p<0.05 thô). "
        f"Sau Holm-Bonferroni: {n_sig_after}/{len(pair_keys)} cặp còn ý nghĩa."
    )

    # --- 3. Tạo biểu đồ ---
    logger.info("\n🎨 Đang tạo biểu đồ...")
    _plot_results(ci_results, delong_results, model_names, reports_dir)
    logger.info(f"Biểu đồ: {reports_dir / 'statistical_significance.png'}")

    # LỖI ĐÃ SỬA (P0#3 — MASTER FIX LIST): "reference_model" trước đây được
    # chọn bằng bootstrap AUC CAO NHẤT trên chính test set — vẫn là 1 hình
    # thức model selection dựa trên test set, dù chỉ để "tham khảo". Nay
    # tách rõ 2 khái niệm: (a) primary_model — CỐ ĐỊNH từ trước (registry),
    # là model thực sự được deploy; (b) highest_test_auc_model — thông tin
    # tham khảo thuần tuý, ghi rõ KHÔNG dùng để chọn model.
    highest_test_auc_model = max(ci_results, key=lambda k: ci_results[k]['point_estimate'])

    output = {
        "primary_model": PRIMARY_MODEL_NAME,
        "primary_model_note": (
            "Model chính (primary_model) được CHỐT TRƯỚC khi xem test set, dựa trên CV/"
            "generalization gap/Brier/LogLoss trên validation — xem "
            "src/utils/model_registry.py. KHÔNG đổi theo kết quả test set."
        ),
        "highest_test_auc_model": highest_test_auc_model,
        "highest_test_auc_model_note": (
            "CHỈ mang tính thông tin/minh bạch — KHÔNG được và KHÔNG được dùng để chọn "
            "hay thay đổi primary_model ở bất kỳ đâu trong dự án."
        ),
        "bootstrap_confidence_intervals": ci_results,
        "delong_pairwise_tests": delong_results,
        "n_models_compared": len(model_probas),
        "n_pairwise_tests": len(delong_results),
        "multiple_comparison_correction": "Holm-Bonferroni (step-down), alpha=0.05",
        "methodology_note": (
            "DeLong's test (Sun & Xu, 2014) so sánh AUC của 2 mô hình được đánh giá trên "
            "CÙNG 1 tập test (correlated ROC curves), cho ra p-value kiểm định giả thuyết "
            "H0: 2 model có AUC bằng nhau. Với FollowOdds, mọi kiểm định được thực hiện "
            "chỉ trên cùng các hàng test có đủ hai odds hợp lệ; không fill missing odds bằng 0.5. "
            "Bootstrap CI ước lượng khoảng tin cậy 95% cho AUC "
            f"của từng model bằng {N_BOOTSTRAP} lần resample có hoàn lại trên tập test. "
            "p-value thô (`p_value`) CHƯA hiệu chỉnh cho việc so sánh nhiều cặp cùng lúc — "
            "dùng `holm_adjusted_p`/`significant_after_holm` (hiệu chỉnh Holm-Bonferroni) để "
            "kết luận, tránh false positive tăng cao do multiple comparisons. p-value cực nhỏ "
            "(vượt quá độ chính xác float64) được floor và đánh dấu `p_value_floored=True`, "
            "KHÔNG báo cáo là p=0 tuyệt đối. Ký hiệu: * p<0.05, ** p<0.01, *** p<0.001, "
            "ns = not significant (áp dụng cho p thô, xem `significant_after_holm` cho kết "
            "luận đã hiệu chỉnh)."
        ),
    }

    # --- 4. Kiểm định trực tiếp Research Question 1 (RQ1): ML vs Baselines ---
    baseline_comp = {
        "research_question": "Does Machine Learning (CatBoost) outperform simple ranking and betting odds heuristics with statistical significance?",
        "primary_model": PRIMARY_MODEL_NAME,
        "comparisons": {}
    }
    if 'Baseline_HigherRank' in model_probas and PRIMARY_MODEL_NAME in model_probas:
        diff_rank = bootstrap_paired_difference(y_true, model_probas[PRIMARY_MODEL_NAME], model_probas['Baseline_HigherRank'])
        delong_rank = delong_results.get(f"{PRIMARY_MODEL_NAME}_vs_Baseline_HigherRank") or delong_results.get(f"Baseline_HigherRank_vs_{PRIMARY_MODEL_NAME}")
        baseline_comp["comparisons"]["vs_HigherRank"] = {
            "paired_bootstrap": diff_rank,
            "delong_test": delong_rank,
        }
    if 'Baseline_FollowOdds' in model_probas and PRIMARY_MODEL_NAME in model_probas and odds_valid_mask is not None:
        mask = odds_valid_mask
        diff_odds = bootstrap_paired_difference(
            y_true[mask],
            model_probas[PRIMARY_MODEL_NAME][mask],
            model_probas['Baseline_FollowOdds'][mask],
        )
        delong_odds = delong_results.get(f"{PRIMARY_MODEL_NAME}_vs_Baseline_FollowOdds") or delong_results.get(f"Baseline_FollowOdds_vs_{PRIMARY_MODEL_NAME}")
        baseline_comp["comparisons"]["vs_FollowOdds"] = {
            "paired_bootstrap": diff_odds,
            "delong_test": delong_odds,
            "evaluation_n": int(mask.sum()),
            "evaluation_population": "test rows with valid odds only",
        }
    
    comp_path = experiments_dir / "11_baseline_comparison.json"
    comp_path.write_text(json.dumps(baseline_comp, indent=2, ensure_ascii=False), encoding="utf-8")
    output["baseline_comparison"] = baseline_comp

    out_path = experiments_dir / "statistical_significance.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("=" * 60)
    logger.info("HOÀN THÀNH KIỂM ĐỊNH THỐNG KÊ")
    logger.info(f"  Primary model (cố định): {PRIMARY_MODEL_NAME} "
                 f"(AUC = {ci_results.get(PRIMARY_MODEL_NAME, {}).get('point_estimate', 'N/A')})")
    logger.info(f"  [Tham khảo] AUC cao nhất trên test: {highest_test_auc_model} "
                 f"(AUC = {ci_results[highest_test_auc_model]['point_estimate']})")
    logger.info(f"  Số cặp so sánh: {len(delong_results)}")
    sig_count = sum(1 for r in delong_results.values() if r['significant_at_0.05'])
    sig_count_holm = sum(1 for r in delong_results.values() if r['significant_after_holm'])
    logger.info(f"  Có ý nghĩa thống kê (p thô): {sig_count}/{len(delong_results)} cặp")
    logger.info(f"  Có ý nghĩa sau Holm-Bonferroni: {sig_count_holm}/{len(delong_results)} cặp")
    logger.info(f"  Kết quả: {out_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    run_statistical_significance()
