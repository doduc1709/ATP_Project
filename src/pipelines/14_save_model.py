import sys
import json
import shutil
import hashlib
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.logger import get_logger, load_config
from src.utils.model_registry import (
    PRIMARY_MODEL_NAME,
    PRIMARY_MODEL_SELECTION_RATIONALE,
    get_tuned_model_path,
    get_final_model_path,
    get_manifest_path,
)

logger = get_logger(__name__)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save_final_model():
    """Dong goi PRIMARY MODEL (xem src/utils/model_registry.py) thanh
    models/final/final_model.joblib cho Inference.

    LOI DA SUA (P0#1, P0#4 -- MASTER FIX LIST):
    Ban cu co fallback AM THAM sang CatBoost_baseline.joblib neu
    CatBoost_tuned.joblib chua ton tai (vd. script chay truoc khi tuning
    hoan tat) -- ket qua la final_model.joblib bi ghi de bang model SAI
    (baseline 71 cay thay vi tuned 250 cay) ma KHONG co bat ky canh bao
    hay dau vet nao de phat hien, va moi lan chay `evaluate`/`report`
    sau do ngo dang dung model tuned trong khi thuc chat khong phai.
    Day chinh xac la stale artifact da phat hien trong audit lan nay.

    NAY: neu CatBoost_tuned.joblib khong ton tai, script DUNG NGAY voi
    loi ro rang thay vi am tham dong goi model khac. Dong thoi ghi
    MODEL_MANIFEST.json ben canh final_model.joblib -- ghi ro ten model,
    duong dan nguon, sha256 hash, thoi diem dong goi, va rationale chon
    model -- de bat ky ai (hoac bat ky test nao) cung co the xac minh
    final_model.joblib THUC SU la gi ma khong can load bang joblib.
    """
    config = load_config()
    final_dir = Path(config['model']['final_dir'])
    final_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Dang dong goi mo hinh cuoi cung (primary model)...")

    source_path = get_tuned_model_path(config)

    if not source_path.exists():
        msg = (
            f"KHONG TIM THAY primary model tai {source_path}. "
            f"Model chinh cua du an la '{PRIMARY_MODEL_NAME}' (xem "
            f"src/utils/model_registry.py) -- KHONG fallback sang model "
            f"khac. Hay chay `python src/pipelines/11_hyperparameter_tuning.py` "
            f"truoc de tao {PRIMARY_MODEL_NAME}.joblib, roi chay lai buoc nay."
        )
        logger.error(msg)
        raise FileNotFoundError(msg)

    target_path = get_final_model_path(config)
    shutil.copy(source_path, target_path)

    source_hash = _sha256(source_path)
    target_hash = _sha256(target_path)
    assert source_hash == target_hash, "Hash mismatch sau khi copy -- file bi hong khi copy."

    manifest = {
        "primary_model_name": PRIMARY_MODEL_NAME,
        "source_path": str(source_path),
        "final_path": str(target_path),
        "sha256": target_hash,
        "size_bytes": target_path.stat().st_size,
        "packaged_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_rationale": PRIMARY_MODEL_SELECTION_RATIONALE,
    }
    manifest_path = get_manifest_path(config)
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info(f"Da luu mo hinh production tai: {target_path} (sha256={target_hash[:12]}...)")
    logger.info(f"Da ghi manifest tai: {manifest_path}")


if __name__ == "__main__":
    save_final_model()
