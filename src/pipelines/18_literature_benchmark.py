"""
18_literature_benchmark.py — Đối chiếu kết quả với các nghiên cứu
==================================================================

MỤC ĐÍCH: Đặt kết quả của nhóm vào bối cảnh literature mà không tạo ra
so sánh sai metric. Không quy đổi Accuracy sang AUC và không dùng giá trị
AUC ước tính nếu nguồn không báo cáo trực tiếp cùng định nghĩa.
"""

import sys
from pathlib import Path
import json
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.logger import get_logger, load_config
from src.utils.model_registry import PRIMARY_MODEL_NAME

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

logger = get_logger(__name__)

# ===========================================================================
# Bảng đối chiếu nghiên cứu (Literature Review)
# ===========================================================================

LITERATURE_BENCHMARKS = [
    {
        'author': 'Kovalchik (2016)',
        'title': 'Searching for the GOAT of tennis win prediction',
        'journal': 'Journal of Quantitative Analysis in Sports',
        'year': 2016,
        'method': 'Elo + Logistic Regression',
        'metric_type': 'Accuracy',
        'metric_value': 0.67,
        'data': 'ATP 1991–2016',
        'note': 'Báo cáo Accuracy; không quy đổi sang AUC.',
    },
    {
        'author': 'Sipko & Knottenbelt (2015)',
        'title': 'Machine Learning for the Prediction of Professional Tennis Matches',
        'journal': 'Imperial College London Technical Report',
        'year': 2015,
        'method': 'Logistic Regression + Feature Engineering',
        'metric_type': 'Accuracy',
        'metric_value': 0.68,
        'data': 'ATP 2005–2014',
        'note': 'Báo cáo Accuracy; không quy đổi sang AUC.',
    },
    {
        'author': 'Cornman et al. (2017)',
        'title': 'Machine Learning for Professional Tennis Match Prediction and Betting',
        'journal': 'Stanford CS229 Project',
        'year': 2017,
        'method': 'Neural Network + Random Forest',
        'metric_type': 'AUC',
        'metric_value': None,
        'data': 'ATP 2000–2016',
        'note': 'Nguồn hiện tại chưa có giá trị AUC đủ chắc chắn để đưa vào so sánh số học.',
    },
    {
        'author': 'Candila & Palazzo (2020)',
        'title': 'Neural Networks and Betting Strategies for Tennis',
        'journal': 'Risks (MDPI)',
        'year': 2020,
        'method': 'Gradient Boosting + ANN',
        'metric_type': 'AUC',
        'metric_value': None,
        'data': 'ATP 2013–2019',
        'note': 'Chưa đưa AUC vào bảng số học nếu nguồn chưa báo cáo trực tiếp cùng định nghĩa.',
    },
    {
        'author': 'Gorgi et al. (2019)',
        'title': 'Beating the bookies: Leveraging statistics for tennis predictions',
        'journal': 'Annals of Applied Statistics (discussion)',
        'year': 2019,
        'method': 'Bradley-Terry + Regularized Logistic',
        'metric_type': 'Accuracy',
        'metric_value': 0.69,
        'data': 'ATP 2000–2018',
        'note': 'Báo cáo Accuracy; không quy đổi sang AUC.',
    },
    {
        'author': 'Wilkens (2021)',
        'title': 'Sports prediction and betting models in the ML age',
        'journal': 'Journal of Sports Analytics',
        'year': 2021,
        'method': 'XGBoost + Deep Learning',
        'metric_type': 'AUC',
        'metric_value': None,
        'data': 'ATP 2010–2020',
        'note': 'Chưa đưa AUC vào bảng số học nếu nguồn chưa báo cáo trực tiếp cùng định nghĩa.',
    },
]


def run_literature_benchmark():
    """Tạo bảng so sánh kết quả nhóm với các nghiên cứu đã công bố."""
    config = load_config()
    reports_dir = Path(config['reports']['figures_dir'])
    experiments_dir = Path(config['reports']['metrics_file']).parent
    reports_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("ĐỐI CHIẾU KẾT QUẢ VỚI CÁC NGHIÊN CỨU (LITERATURE BENCHMARK)")
    logger.info("=" * 60)

    # Load kết quả hiện tại của nhóm
    test_eval_path = experiments_dir / "test_evaluation.json"
    our_results = {}
    if test_eval_path.exists():
        with open(test_eval_path, 'r', encoding='utf-8') as f:
            our_results = json.load(f)

    # LỖI ĐÃ SỬA (P0#3 — MASTER FIX LIST): trước đây báo cáo đối chiếu
    # với literature dùng model có AUC CAO NHẤT trên chính test set (tìm
    # bằng max() qua toàn bộ model) — đây là data snooping: chọn ra kết
    # quả "đẹp nhất" sau khi đã thấy test set rồi mới đem so sánh với
    # literature, khiến con số so sánh không phản ánh đúng quy trình
    # (model được CHỌN trước khi biết test set). Nay dùng cố định
    # PRIMARY_MODEL_NAME (xem src/utils/model_registry.py) — đúng model
    # sẽ thực sự được deploy — nhất quán với 17_backtest_roi.py và
    # 15_statistical_significance.py.
    best_model = PRIMARY_MODEL_NAME
    best_metrics = our_results.get(PRIMARY_MODEL_NAME, {})
    if not best_metrics:
        logger.warning(
            f"Không tìm thấy metrics của primary model '{PRIMARY_MODEL_NAME}' trong "
            f"test_evaluation.json — hãy chạy lại 12_evaluate_models.py trước."
        )
    best_auc = best_metrics.get('auc', 0)
    best_acc = best_metrics.get('accuracy', 0)

    logger.info(f"Kết quả nhóm — Primary model (cố định): {best_model}, AUC = {best_auc:.4f}, Acc = {best_acc:.4f}")

    # Thêm kết quả nhóm vào bảng
    our_entry = {
        'author': 'Nhóm nghiên cứu (2025)',
        'title': 'ATP Match Prediction using Gradient Boosting with Leakage-Free Features',
        'journal': 'Đồ án nghiên cứu khoa học',
        'year': 2025,
        'method': f'{best_model.replace("_", " ")}',
        'metric_type': 'AUC',
        'metric_value': best_auc,
        'data': 'ATP 2020–2025',
        'note': 'Leakage-free features, Elo + H2H + Odds',
    }

    all_entries = LITERATURE_BENCHMARKS + [our_entry]

    # -----------------------------------------------------------------------
    # Tạo biểu đồ: KHÔNG quy đổi Accuracy -> AUC.
    # Các số AUC ước tính trước đây đã được loại bỏ vì tạo ra so sánh không
    # đồng nhất giữa các nghiên cứu. Chỉ vẽ AUC của chính nhóm và biểu đồ
    # phạm vi metric được báo cáo trong literature.
    # -----------------------------------------------------------------------
    reported = [e for e in LITERATURE_BENCHMARKS if e.get('metric_value') is not None]
    fig, ax = plt.subplots(figsize=(12, 6))
    if reported:
        labels = [f"{e['author']} — {e['metric_type']}" for e in reported]
        vals = [e['metric_value'] for e in reported]
        bars = ax.barh(labels, vals)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                    f'{val:.2f}', va='center', fontsize=10)
    ax.axvline(best_acc, linestyle='--', linewidth=1.5,
               label=f'Nhóm: Accuracy {best_acc:.3f} (không so trực tiếp với AUC)')
    ax.set_xlabel('Metric được báo cáo (không quy đổi giữa Accuracy và AUC)')
    ax.set_title('Literature benchmark — chỉ dùng metric được nguồn báo cáo')
    ax.legend(fontsize=9)
    ax.grid(axis='x', alpha=0.25)
    plt.tight_layout()
    plt.savefig(reports_dir / 'literature_benchmark.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Biểu đồ: {reports_dir / 'literature_benchmark.png'}")

    # -----------------------------------------------------------------------
    # Tạo bảng LaTeX-ready: ghi rõ metric gốc, không gán AUC ước tính.
    # -----------------------------------------------------------------------
    latex_table = "\\begin{tabular}{lclccc}\n\\hline\n"
    latex_table += "Author & Year & Method & Metric & Value & Data \\\n\\hline\n"
    for e in sorted(LITERATURE_BENCHMARKS, key=lambda x: x['year']):
        value = f"{e['metric_value']:.2f}" if e.get('metric_value') is not None else "NR"
        latex_table += f"{e['author']} & {e['year']} & {e['method']} & {e['metric_type']} & {value} & {e['data']} \\\n"
    latex_table += f"\\textbf{{Nhóm nghiên cứu}} & 2025 & \\\textbf{{{best_model}}} & AUC & \\\textbf{{{best_auc:.4f}}} & ATP 2020–2025 \\\n"
    latex_table += "\\hline\n\\end{tabular}"

    report = {
        'analysis': 'Literature Benchmark Comparison',
        'description': (
            'Đối chiếu theo đúng metric được từng nguồn báo cáo. Không quy đổi Accuracy sang AUC '
            'và không sử dụng các giá trị AUC ước tính chưa được nguồn xác nhận trực tiếp.'
        ),
        'our_primary_model': best_model,
        'our_auc': best_auc,
        'our_accuracy': best_acc,
        'literature_entries': LITERATURE_BENCHMARKS,
        'comparison_policy': 'Chỉ so sánh cùng metric và cùng định nghĩa; không suy diễn AUC từ Accuracy.',
        'latex_table': latex_table,
        'conclusion': (
            f"Primary model của nhóm đạt AUC = {best_auc:.4f} và Accuracy = {best_acc:.4f}. "
            "Các nghiên cứu được liệt kê có metric và tập dữ liệu khác nhau; vì vậy không nên tuyên bố "
            "nhóm ngang tầm hay vượt một nghiên cứu cụ thể chỉ từ các con số này. Literature được dùng "
            "để đặt bối cảnh phương pháp và cho thấy cần so sánh cùng metric, cùng định nghĩa và cùng "
            "giao thức đánh giá trước khi kết luận hơn/kém."
        ),
    }

    report_path = experiments_dir / "literature_benchmark.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    # In bảng summary
    logger.info("\n📚 BẢNG ĐỐI CHIẾU VỚI CÁC NGHIÊN CỨU:")
    logger.info(f"{'Author':<30} {'Year':<6} {'Method':<35} {'Metric':<10} {'Value':<8} {'Data':<15}")
    logger.info("-" * 110)
    for e in sorted(all_entries, key=lambda x: x['year']):
        marker = "★" if e['year'] == 2025 else " "
        value = e.get('metric_value')
        value_str = f"{value:.2f}" if value is not None else "NR"
        metric = e.get('metric_type', 'NR')
        logger.info(f"{marker} {e['author']:<28} {e['year']:<6} {e['method']:<35} "
                    f"{metric:<10} {value_str:<8} {e['data']:<15}")
    logger.info("-" * 110)
    logger.info(f"Our result: AUC = {best_auc:.4f}; Accuracy = {best_acc:.4f}")
    logger.info("Literature policy: không quy đổi Accuracy -> AUC và không dùng AUC ước tính chưa xác nhận.")
    logger.info(f"Report: {report_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    run_literature_benchmark()
