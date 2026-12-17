"""manifest.py — Tạo và kiểm tra Reproducibility Manifest (SHA-256 checksums)
=============================================================================
Đảm bảo mọi artifact đều có provenance (nguồn gốc), mã băm SHA-256 để hội đồng
khoa học có thể kiểm chứng rằng các file số liệu thực sự tương ứng với code.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def calculate_sha256(filepath: Path) -> str:
    """Tính SHA-256 checksum của một file."""
    if not filepath.exists():
        return "FILE_NOT_FOUND"
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def generate_manifest(root_dir: Path) -> dict:
    """Tạo reproducibility manifest cho toàn bộ project artifacts."""
    artifacts_to_hash = [
        "data/processed/05_clean_data.parquet",
        "data/features/07_engineered_features.parquet",
        "data/features/08_selected_features.parquet",
        "data/features/train_set.parquet",
        "data/features/val_set.parquet",
        "data/features/test_set.parquet",
        "models/unified_categories.json",
        "models/tuned/CatBoost_tuned.joblib",
        "models/tuned/LightGBM_tuned.joblib",
        "models/tuned/XGBoost_tuned.joblib",
        "models/tuned/RandomForest_tuned.joblib",
    ]

    hashes = {}
    for rel_path in artifacts_to_hash:
        full_path = root_dir / rel_path
        hashes[rel_path] = calculate_sha256(full_path)

    manifest = {
        "project": "ATP_Prediction_Project_Research_Rigor",
        "protocol_version": "2.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": 42,
        "temporal_protocol": {
            "train_period": "tourney_date < 20240101",
            "validation_period": "20240101 <= tourney_date < 20250101",
            "test_period": "tourney_date >= 20250101"
        },
        "artifact_hashes_sha256": hashes,
        "verification_command": "pytest tests/test_research_rigor.py",
    }

    out_path = root_dir / "experiments" / "90_reproducibility_manifest.json"
    out_path.parent.mkdir(exist_ok=True, parents=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    return manifest


if __name__ == "__main__":
    proj_root = Path(__file__).resolve().parents[2]
    man = generate_manifest(proj_root)
    print(f"Manifest generated: {proj_root / 'experiments' / '90_reproducibility_manifest.json'}")
