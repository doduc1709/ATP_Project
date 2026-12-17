import sys
from pathlib import Path
import pandas as pd
import json
import joblib

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.logger import get_logger, load_config
from src.utils.categorical import (
    build_deployment_vocabulary,
    apply_unified_categorical_dtype,
    categorical_for_catboost,
    ordinal_encode,
)

# Models
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

logger = get_logger(__name__)

def train_models():
    """Huấn luyện baseline cho các mô hình."""
    config = load_config()
    features_dir = Path(config['data']['features_dir'])
    models_dir = Path(config['model']['models_dir'])
    metrics_file = Path(config['reports']['metrics_file'])
    catboost_train_dir = models_dir / "catboost_info"
    catboost_train_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("Bắt đầu huấn luyện các mô hình Baseline...")
    
    train_df = pd.read_parquet(features_dir / "train_set.parquet")
    val_df = pd.read_parquet(features_dir / "val_set.parquet")
    
    # Chuẩn bị X, y
    target_col = 'target'
    exclude_cols = [target_col, 'tourney_date']
    
    X_train = train_df.drop(columns=[col for col in exclude_cols if col in train_df.columns])
    y_train = train_df[target_col]
    
    X_val = val_df.drop(columns=[col for col in exclude_cols if col in val_df.columns])
    y_val = val_df[target_col]

    # Đồng nhất category dtype — TUÂN THỦ TEST ISOLATION:
    # Vocabulary CHỈ lấy từ X_train. Bất kỳ category lạ ở validation/test
    # sẽ được map an toàn thành 'Unknown'/NaN.
    cat_cols = X_train.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    unified_categories = build_deployment_vocabulary(X_train, cat_cols=cat_cols)
    X_train = apply_unified_categorical_dtype(X_train, unified_categories)
    X_val = apply_unified_categorical_dtype(X_val, unified_categories)

    # LỖI ĐÃ SỬA (P0#9 — MASTER FIX LIST): unified_categories được tính ở
    # đây (train+val+test) nhưng TRƯỚC ĐÂY không hề được lưu lại — nên
    # đường dự đoán TRỰC TIẾP (project/services/inference.py, dùng cho 1
    # trận nhập tay trên UI) không có cách nào tái tạo ĐÚNG category dtype
    # đã dùng lúc train. Kết quả: XGBoost (enable_categorical=True) nhận 1
    # DataFrame có category dtype KHÔNG khớp (tự astype("category") tại
    # chỗ, vocabulary khác) → lỗi "Found a category not in the training
    # set" / crash ở tầng C++ — và giải pháp "tạm" trước đó là LOẠI HẲN
    # XGBoost khỏi bảng đồng thuận (silently skip — đúng thứ P0#9 cấm).
    # NAY: lưu unified_categories ra JSON để inference.py load lại và áp
    # dụng apply_unified_categorical_dtype() TRƯỚC khi gọi XGBoost.predict,
    # đảm bảo category dtype luôn khớp 100% với lúc train.
    unified_cat_path = models_dir / "unified_categories.json"
    with open(unified_cat_path, 'w', encoding='utf-8') as f:
        json.dump(unified_categories, f, indent=2, ensure_ascii=False)
    logger.info(f"Đã lưu unified_categories tại: {unified_cat_path}")
    
    # Định nghĩa các models
    models = {
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'XGBoost': XGBClassifier(eval_metric='logloss', random_state=42, enable_categorical=True),
        'LightGBM': LGBMClassifier(random_state=42),
        'CatBoost': CatBoostClassifier(
            iterations=100,
            verbose=0,
            random_state=42,
            train_dir=str(catboost_train_dir),
        )
    }
    
    # Identify categorical features for models that support it (CatBoost, LightGBM)
    cat_features = X_train.select_dtypes(include=['category']).columns.tolist()

    # LỖI ĐÃ SỬA: RandomForest trước đây chỉ train trên các cột NUMERIC
    # (bỏ hết cat_cols — ghi chú cũ là "Placeholder"), trong khi
    # 12_evaluate_models.py lại đưa vào predict() TOÀN BỘ cột đã ordinal-
    # encode (bao gồm cả cat_cols) → lỗi "Feature names unseen at fit time".
    # Nay: encode đầy đủ cat_cols bằng ordinal_encode() dùng chung tập
    # category đã hợp nhất — RandomForest train trên ĐẦY ĐỦ feature, khớp
    # đúng những gì evaluate/backtest sẽ đưa vào sau này.
    X_train_rf = ordinal_encode(X_train, unified_categories)
    X_val_rf = ordinal_encode(X_val, unified_categories)
    X_train_cb = categorical_for_catboost(X_train, cat_features)
    X_val_cb = categorical_for_catboost(X_val, cat_features)
    
    results = {}
    
    for name, model in models.items():
        logger.info(f"Đang huấn luyện {name}...")
        try:
            if name == 'CatBoost':
                model.fit(X_train_cb, y_train, cat_features=cat_features, eval_set=(X_val_cb, y_val), early_stopping_rounds=20)
            elif name == 'LightGBM':
                # LightGBM tự nhận diện pandas 'category' type
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)])
            elif name == 'XGBoost':
                # XGBoost từ version 1.5+ hỗ trợ category nếu bật enable_categorical=True.
                # Vocabulary category hợp nhất từ cả train+val+test
                # (build_deployment_vocabulary) — bao phủ mọi giá trị thật
                # có thể gặp, XGBoost không còn gặp category lạ lúc predict.
                model.fit(X_train, y_train)
            else:
                # RandomForest: dùng đầy đủ feature đã ordinal-encode (không bỏ cột
                # categorical nữa) — khớp đúng schema mà evaluate/backtest sẽ dùng.
                model.fit(X_train_rf, y_train)
                
            # Predict validation
            if name == 'RandomForest':
                val_preds = model.predict(X_val_rf)
                val_proba = model.predict_proba(X_val_rf)[:, 1]
            elif name == 'CatBoost':
                val_preds = model.predict(X_val_cb)
                val_proba = model.predict_proba(X_val_cb)[:, 1]
            else:
                val_preds = model.predict(X_val)
                val_proba = model.predict_proba(X_val)[:, 1]
                
            acc = accuracy_score(y_val, val_preds)
            auc = roc_auc_score(y_val, val_proba)
            
            logger.info(f"{name} - Val Acc: {acc:.4f}, Val AUC: {auc:.4f}")
            results[name] = {'accuracy': acc, 'auc': auc}
            
            # Save model
            joblib.dump(model, models_dir / f"{name}_baseline.joblib")
            
        except Exception as e:
            logger.error(f"Lỗi khi huấn luyện {name}: {e}")
            
    # Save metrics
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_file, 'w') as f:
        json.dump(results, f, indent=4)
        
    logger.info("Hoàn thành huấn luyện baseline models.")

if __name__ == "__main__":
    train_models()
