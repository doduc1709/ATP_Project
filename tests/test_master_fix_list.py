"""Regression tests cho MASTER FIX LIST (P0-P1) — 2026-09.

Mỗi test ở đây tương ứng với 1 bug CỤ THỂ đã sửa trong đợt audit này.
Mục đích: nếu ai đó (hoặc chính Claude ở lần sửa sau) vô tình đưa lại
đúng bug cũ, các test này phải FAIL ngay để bắt được, không được sửa
test để che lỗi (yêu cầu tường minh của người dùng).
"""
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ===========================================================================
# P0#1 / P0#4 — final_model.joblib phải THỰC SỰ là CatBoost_tuned
# ===========================================================================
class TestFinalModelIsCatBoostTuned:
    def test_manifest_matches_primary_model_name(self, config):
        """models/final/MODEL_MANIFEST.json phải khai đúng primary_model_name
        và sha256 phải khớp với chính file final_model.joblib đang có."""
        from src.utils.model_registry import PRIMARY_MODEL_NAME, get_manifest_path, get_final_model_path

        manifest_path = get_manifest_path(config)
        final_path = get_final_model_path(config)
        if not manifest_path.exists() or not final_path.exists():
            pytest.skip("Chưa chạy 14_save_model.py")

        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        assert manifest['primary_model_name'] == PRIMARY_MODEL_NAME

        h = hashlib.sha256()
        with open(final_path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        assert h.hexdigest() == manifest['sha256'], (
            "final_model.joblib đã bị thay đổi/ghi đè sau khi manifest được tạo — "
            "manifest không còn phản ánh đúng file thực tế (đây chính xác là bug gốc "
            "đã tìm thấy: final_model.joblib là baseline 71 cây trong khi hệ thống "
            "tưởng là CatBoost_tuned 250 cây)."
        )

    def test_final_model_tree_count_matches_tuned_not_baseline(self, config):
        """final_model.joblib phải có SỐ CÂY khớp với CatBoost_tuned.joblib,
        KHÔNG được khớp với CatBoost_baseline.joblib (71 cây) — đây chính là
        cách bug gốc được phát hiện trong audit."""
        import joblib
        final_path = Path(config['model']['final_dir']) / "final_model.joblib"
        tuned_path = Path(config['model']['tuned_dir']) / "CatBoost_tuned.joblib"
        if not final_path.exists() or not tuned_path.exists():
            pytest.skip("Chưa có final_model.joblib hoặc CatBoost_tuned.joblib")

        final_model = joblib.load(final_path)
        tuned_model = joblib.load(tuned_path)
        assert final_model.tree_count_ == tuned_model.tree_count_


# ===========================================================================
# P0#2 — Tuyệt đối không fallback probability=0.5 khi model lỗi
# ===========================================================================
class TestNoFallbackProbability:
    def test_predict_raises_when_model_is_none(self):
        """PredictionEngine.predict() phải RAISE khi self.model=None, TUYỆT ĐỐI
        không được âm thầm trả về np.full(len, 0.5)."""
        from project.services.inference import PredictionEngine, ModelPredictionError

        engine = PredictionEngine.__new__(PredictionEngine)  # bypass __init__ (không load model thật)
        engine.model = None
        engine.model_name = "None"

        df = pd.DataFrame([{"a": 1}])
        with pytest.raises(ModelPredictionError):
            engine.predict(df)

    def test_predict_raises_on_model_exception_not_returns_half(self):
        """Nếu model.predict_proba() raise, predict() phải RAISE
        ModelPredictionError, không được bắt lỗi rồi trả về 0.5."""
        from project.services.inference import PredictionEngine, ModelPredictionError

        class _BrokenModel:
            def predict_proba(self, X):
                raise ValueError("simulated model failure")

        engine = PredictionEngine.__new__(PredictionEngine)
        engine.model = _BrokenModel()
        engine.model_name = "broken"

        df = pd.DataFrame([{"a": 1}])
        with pytest.raises(ModelPredictionError):
            engine.predict(df)

    def test_predict_single_never_returns_probability_on_error(self):
        """predict_single() không raise (theo thiết kế — trả 'error' key),
        nhưng khi lỗi TUYỆT ĐỐI không được kèm theo key 'probability' (dù
        là 0.5 hay bất kỳ số nào khác)."""
        from project.services.inference import PredictionEngine

        engine = PredictionEngine.__new__(PredictionEngine)
        engine.model = None
        engine.model_name = "None"

        result = engine.predict_single({"a": 1})
        assert 'error' in result
        assert 'probability' not in result

    def test_predict_match_legacy_raises_on_none_model(self):
        from project.services.inference import predict_match, ModelPredictionError
        with pytest.raises(ModelPredictionError):
            predict_match(None, pd.DataFrame([{"a": 1}]))


# ===========================================================================
# P0#3 / P1#5 — Không model selection dựa trên Test AUC; single source of truth
# ===========================================================================
class TestPrimaryModelLocked:
    def test_registry_is_single_source_of_truth(self):
        """primary model phải được định nghĩa Ở ĐÚNG 1 nơi (model_registry.py)
        và mọi module khác phải import từ đó, không hardcode lại chuỗi riêng."""
        from src.utils.model_registry import PRIMARY_MODEL_NAME
        assert PRIMARY_MODEL_NAME == "CatBoost_tuned"

        import inspect
        import src.pipelines
        # Các module quan trọng phải import PRIMARY_MODEL_NAME thay vì tự hardcode
        mod_files = {
            "17_backtest_roi": PROJECT_ROOT / "src/pipelines/17_backtest_roi.py",
            "15_statistical_significance": PROJECT_ROOT / "src/pipelines/15_statistical_significance.py",
            "18_literature_benchmark": PROJECT_ROOT / "src/pipelines/18_literature_benchmark.py",
            "12_evaluate_models": PROJECT_ROOT / "src/pipelines/12_evaluate_models.py",
        }
        for name, path in mod_files.items():
            src = path.read_text(encoding='utf-8')
            assert "from src.utils.model_registry import" in src, (
                f"{name} không import từ model_registry.py — có nguy cơ hardcode "
                f"lại tên primary model riêng, dễ bị lệch khi đổi model."
            )

    def test_statistical_significance_json_has_locked_primary_model(self, config):
        path = Path(config['reports']['metrics_file']).parent / "statistical_significance.json"
        if not path.exists():
            pytest.skip("Chưa chạy 15_statistical_significance.py")
        data = json.loads(path.read_text(encoding='utf-8'))
        from src.utils.model_registry import PRIMARY_MODEL_NAME
        assert data.get('primary_model') == PRIMARY_MODEL_NAME
        # 'reference_model' cũ (chọn theo AUC) không còn được dùng làm khoá chính
        assert 'reference_model' not in data


# ===========================================================================
# P1#6 — expected_value không còn là p-0.5; EV thật = p*odds - 1
# ===========================================================================
class TestExpectedValueFormula:
    def test_no_odds_no_ev_key_only_edge(self):
        from project.services.inference import PredictionEngine

        class _StubModel:
            def predict_proba(self, X):
                return np.array([[0.3, 0.7]])

        engine = PredictionEngine.__new__(PredictionEngine)
        engine.model = _StubModel()
        engine.model_name = "stub"

        result = engine.predict_single({"a": 1})
        assert 'expected_value' not in result, (
            "Không có odds thì không được có key 'expected_value' (tránh hiểu nhầm "
            "model_edge_vs_coinflip là EV thật)."
        )
        assert result['model_edge_vs_coinflip'] == pytest.approx(0.7 - 0.5)

    def test_with_odds_ev_uses_correct_formula(self):
        from project.services.inference import PredictionEngine

        class _StubModel:
            def predict_proba(self, X):
                return np.array([[0.3, 0.7]])

        engine = PredictionEngine.__new__(PredictionEngine)
        engine.model = _StubModel()
        engine.model_name = "stub"

        result = engine.predict_single({"a": 1}, odds_a=2.0)
        assert result['expected_value'] == pytest.approx(0.7 * 2.0 - 1)


# ===========================================================================
# P1#7 — Holm-Bonferroni + p-value không bao giờ báo cáo đúng bằng 0
# ===========================================================================
class TestStatisticalSignificanceFixes:
    def test_holm_correction_is_conservative(self):
        import importlib
        mod = importlib.import_module("src.pipelines.15_statistical_significance")

        raw_p = [0.001, 0.02, 0.03, 0.04, 0.20]
        adjusted, reject = mod.holm_bonferroni_correction(raw_p, alpha=0.05)
        # Holm-adjusted p-values phải >= p thô tương ứng (hiệu chỉnh luôn bảo thủ hơn)
        for p, adj in zip(raw_p, adjusted):
            assert adj >= p - 1e-12
        # Và phải monotone không giảm khi sort theo p tăng dần
        order = np.argsort(raw_p)
        sorted_adj = [adjusted[i] for i in order]
        assert all(sorted_adj[i] <= sorted_adj[i + 1] + 1e-12 for i in range(len(sorted_adj) - 1))

    def test_delong_test_never_reports_exact_zero_p_value(self):
        import importlib
        mod = importlib.import_module("src.pipelines.15_statistical_significance")

        # 2 tập proba tách biệt hoàn toàn -> z rất lớn -> p thật ~ 0
        rng = np.random.default_rng(0)
        n = 500
        y_true = rng.integers(0, 2, n)
        proba_a = np.where(y_true == 1, 0.99, 0.01)  # gần như hoàn hảo
        proba_b = rng.uniform(0, 1, n)  # ngẫu nhiên hoàn toàn

        result = mod.delong_roc_test(y_true, proba_a, proba_b)
        assert result['p_value'] > 0.0, "p-value tuyệt đối bằng 0 là một khẳng định sai"
        if result['p_value_floored']:
            assert result['p_value'] == mod.P_VALUE_FLOOR

    def test_holm_adjusted_p_never_reports_exact_zero(self):
        """Bug thật phát hiện khi soát lại report (cùng lớp lỗi P1#7, nhưng ở
        holm_adjusted_p thay vì p thô): round(adj_p, 6) vô điều kiện khiến 1
        p-value đã hiệu chỉnh CỰC nhỏ (nhưng có thật) hiển thị thành 0.0."""
        import importlib
        mod = importlib.import_module("src.pipelines.15_statistical_significance")

        p_report, p_display = mod._safe_round_p(2.5e-30)
        assert p_report > 0.0
        assert p_report != 0.0
        assert "e-" in p_display  # định dạng khoa học, không phải "0.000000"

        # Mô phỏng chính xác đường đi thật trong run_statistical_significance():
        # nhiều p-value thô cực nhỏ -> nhân với hệ số Holm -> vẫn phải > 0
        raw_p = [2.5e-30, 5.12e-14, 6e-06, 0.18, 0.79, 0.34]
        adjusted, _ = mod.holm_bonferroni_correction(raw_p, alpha=0.05)
        for adj in adjusted:
            reported, _ = mod._safe_round_p(adj)
            assert reported > 0.0, f"holm_adjusted_p bị làm tròn về đúng 0 (giá trị gốc: {adj})"


# ===========================================================================
# P0#10 — Không còn global imputation leakage (fit median trên cả dataset
# trước khi split)
# ===========================================================================
class TestNoGlobalImputationLeakage:
    def test_handle_missing_does_not_impute_personal_cols_with_global_stats(self):
        """apply_missing_value_strategy() KHÔNG được điền NaN của winner_age/
        loser_age/winner_ht/loser_ht bằng bất kỳ thống kê toàn cục nào — đây
        là test HÀNH VI (không phải khớp chuỗi source code, để tránh false
        positive từ chính các dòng comment giải thích bug)."""
        import importlib
        mod = importlib.import_module("src.pipelines.04_handle_missing")

        df = pd.DataFrame({
            'winner_age': [20.0, np.nan, 30.0, np.nan],
            'loser_age': [22.0, 24.0, np.nan, np.nan],
            'winner_ht': [180.0, np.nan, 190.0, np.nan],
            'loser_ht': [175.0, 185.0, np.nan, np.nan],
            'tourney_date': pd.to_datetime(['2021-01-01', '2021-01-02', '2021-01-03', '2021-01-04']),
        })
        out = mod.apply_missing_value_strategy(df)
        for col in ['winner_age', 'loser_age', 'winner_ht', 'loser_ht']:
            assert out[col].isna().sum() == df[col].isna().sum(), (
                f"Cột {col} bị impute (giá trị NaN đã thay đổi số lượng) — "
                f"apply_missing_value_strategy() không được tự fit thống kê "
                f"(median/mean) trên dữ liệu chưa split."
            )

    def test_data_leakage_analysis_fits_median_on_train_only(self):
        """16_data_leakage_analysis.py: median phải được fit SAU khi split,
        chỉ trên X_train, rồi áp dụng lại cho X_test — không phải ngược lại."""
        src = (PROJECT_ROOT / "src/pipelines/16_data_leakage_analysis.py").read_text(encoding='utf-8')
        assert "X = X.fillna(X.median())" not in src
        assert "train_median = X_train.median()" in src


# ===========================================================================
# P1#8 — Optuna TPESampler phải được seed
# ===========================================================================
class TestOptunaReproducibility:
    def test_tuning_studies_use_seeded_sampler(self):
        src = (PROJECT_ROOT / "src/pipelines/11_hyperparameter_tuning.py").read_text(encoding='utf-8')
        assert "TPESampler(seed=" in src
        # Cả 4 study (CatBoost/LightGBM/XGBoost/RandomForest) phải truyền sampler
        assert src.count("sampler=_make_sampler()") == 4

    def test_tpe_sampler_seeded_is_reproducible(self):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            x = trial.suggest_float("x", -10, 10)
            return (x - 2) ** 2

        results = []
        for _ in range(2):
            study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
            study.optimize(objective, n_trials=10)
            results.append(study.best_params["x"])
        assert results[0] == results[1], "Cùng seed nhưng ra kết quả tuning khác nhau"


# ===========================================================================
# P0#9 — XGBoost unseen categorical: không silently skip khỏi consensus
# ===========================================================================
class TestCategoricalUnseenValueHandling:
    def test_unseen_category_becomes_nan_not_crash(self):
        """apply_unified_categorical_dtype: 1 giá trị KHÔNG có trong tập category
        đã hợp nhất phải trở thành NaN (missing, XGBoost xử lý native), không
        được raise lỗi hay giữ nguyên chuỗi lạ (nguồn gốc crash cũ)."""
        from src.utils.categorical import get_unified_categories, apply_unified_categorical_dtype

        train = pd.DataFrame({"surface": ["Hard", "Clay", "Grass"]})
        unified = get_unified_categories(train, cat_cols=["surface"])
        assert "Carpet" not in unified["surface"]

        live_row = pd.DataFrame({"surface": ["Carpet"]})  # giá trị chưa từng thấy lúc "train"
        out = apply_unified_categorical_dtype(live_row, unified)
        assert pd.isna(out["surface"].iloc[0]), (
            "Giá trị category lạ phải thành NaN (missing, an toàn), không giữ "
            "nguyên chuỗi lạ (đây là nguyên nhân crash 'Found a category not in "
            "the training set')."
        )

    def test_consensus_no_longer_hardcodes_xgboost_to_none(self):
        """get_multi_model_consensus() không còn loại XGBoost khỏi bảng đồng
        thuận một cách VÔ ĐIỀU KIỆN (bug cũ) — phải thực sự cố gắng gọi
        XGBoost model bằng category dtype đã hợp nhất."""
        src = (PROJECT_ROOT / "project/services/inference.py").read_text(encoding='utf-8')
        assert "load_unified_categories" in src
        assert "apply_unified_categorical_dtype(base_row.copy(), unified_categories)" in src
        assert 'xgb_model.predict_proba(row_xgb)' in src


# ===========================================================================
# Cải thiện điểm (IMPROVEMENT_PLAN.md) — giảm overfitting LightGBM/RandomForest
# ===========================================================================
class TestOverfittingReduction:
    def test_final_refit_uses_recomputed_iterations_not_raw_suggestion(self):
        """CatBoost/LightGBM/XGBoost refit cuối phải dùng số vòng lặp đo lại
        qua CV (_recompute_avg_best_iteration), không dùng thẳng giá trị
        Optuna suggest ban đầu — đây là nguyên nhân gốc gây overfit LightGBM
        (suggest 300 vòng nhưng số hiệu quả thực tế chỉ 78)."""
        src = (PROJECT_ROOT / "src/pipelines/11_hyperparameter_tuning.py").read_text(encoding='utf-8')
        assert "_recompute_avg_best_iteration" in src
        assert src.count("_recompute_avg_best_iteration(") >= 4  # định nghĩa + 3 lần gọi (CB/LGB/XGB)

    def test_random_forest_search_space_has_anti_overfitting_params(self):
        """RandomForest search space phải có max_samples/ccp_alpha (núm vặn
        chống overfit chuẩn) và max_depth phải bị thu hẹp (không còn cho
        phép tới 20)."""
        src = (PROJECT_ROOT / "src/pipelines/11_hyperparameter_tuning.py").read_text(encoding='utf-8')
        assert "'max_samples'" in src
        assert "'ccp_alpha'" in src
        assert "trial.suggest_int('max_depth', 5, 20)" not in src

    def test_all_tuned_models_are_good_fit(self, config):
        """Sau khi sửa, cả 4 model tuned đều phải GOOD FIT (gap <= 0.05) —
        nếu ai vô tình đưa lại bug refit "mù" (dùng thẳng suggested
        n_estimators), test này phải fail."""
        path = Path(config['reports']['metrics_file']).parent / "overfitting_analysis.json"
        if not path.exists():
            pytest.skip("Chưa chạy 19_overfitting_analysis.py")
        data = json.loads(path.read_text(encoding='utf-8'))
        gap_results = data.get('train_val_test_gap', {})
        for name, res in gap_results.items():
            if not isinstance(res, dict) or 'auc_gap_train_test' not in res:
                continue
            if '_tuned' not in name:
                continue
            assert res['auc_gap_train_test'] <= 0.05, f"{name} bị overfit trở lại (gap={res['auc_gap_train_test']})"


# ===========================================================================
# Cải thiện điểm (lần 2) — kiểm định thống kê cho odds-subset ablation
# ===========================================================================
class TestOddsSubsetSignificance:
    def test_odds_ablation_uses_delong_not_just_point_estimate(self):
        """LỖI ĐÃ SỬA (phát hiện khi chấm điểm lại lần 2): so sánh AUC trên
        tập con test set có odds (n nhỏ, ~2000) chỉ dựa vào 1 con số chênh
        lệch điểm (+0.0020) mà KHÔNG kiểm định — có thể chỉ là nhiễu. Phải
        dùng DeLong test (tái sử dụng từ 15_statistical_significance.py,
        không viết lại logic riêng)."""
        src = (PROJECT_ROOT / "src/pipelines/20_odds_ablation.py").read_text(encoding='utf-8')
        assert "_stat_sig.delong_roc_test" in src
        assert "_stat_sig.bootstrap_auc_ci" in src
        assert 'importlib.import_module("src.pipelines.15_statistical_significance")' in src

    def test_odds_ablation_json_has_significance_block(self, config):
        path = Path(config['reports']['metrics_file']).parent / "odds_ablation.json"
        if not path.exists():
            pytest.skip("Chưa chạy 20_odds_ablation.py")
        data = json.loads(path.read_text(encoding='utf-8'))
        sig = data['subset_with_odds_only'].get('significance')
        assert sig is not None
        assert 'delong_test' in sig and 'p_value' in sig['delong_test']
        assert 'bootstrap_ci_with_odds' in sig and 'bootstrap_ci_without_odds' in sig
        # Không được để lọt mảng numpy thô (proba/y_true) vào JSON đã lưu
        assert 'proba' not in data['subset_with_odds_only']['with_odds_model']
        assert 'y_true' not in data['subset_with_odds_only']['with_odds_model']
