import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.logger import get_logger, load_config

logger = get_logger(__name__)


def _normalize_match_date(series):
    """Parse ATP date an toàn cho cả YYYYMMDD dạng int/string và datetime."""
    raw = series.copy()
    # ATP thường lưu tourney_date dạng YYYYMMDD (int).
    numeric = pd.to_numeric(raw, errors='coerce')
    looks_yyyymmdd = numeric.notna() & numeric.between(19000101, 29991231)
    parsed = pd.to_datetime(raw, errors='coerce')
    if looks_yyyymmdd.any():
        parsed.loc[looks_yyyymmdd] = pd.to_datetime(
            numeric.loc[looks_yyyymmdd].astype('Int64').astype(str),
            format='%Y%m%d', errors='coerce'
        )
    return parsed

def calculate_elo(df, k=32, base_rating=1500):
    """Elo pre-match theo snapshot ngày, không dùng kết quả cùng ngày."""
    logger.info("Đang tính Elo pre-match theo snapshot ngày...")
    from collections import defaultdict
    df = df.copy()
    dates = _normalize_match_date(df['tourney_date'])
    if dates.isna().any():
        raise ValueError("tourney_date chứa giá trị không thể parse")
    df['_date_key'] = dates.dt.normalize()
    elo = defaultdict(lambda: base_rating)
    wpre = np.empty(len(df)); lpre = np.empty(len(df))
    for _, idxs in df.groupby('_date_key', sort=True).groups.items():
        for i in idxs:
            w, l = df.at[i, 'winner_id'], df.at[i, 'loser_id']
            wpre[i], lpre[i] = elo[w], elo[l]
        for i in idxs:
            w, l = df.at[i, 'winner_id'], df.at[i, 'loser_id']
            we, le = wpre[i], lpre[i]
            expected = 1 / (1 + 10 ** ((le - we) / 400))
            elo[w] += k * (1 - expected)
            elo[l] += k * (0 - (1 - expected))
    df['winner_elo'] = wpre
    df['loser_elo'] = lpre
    return df.drop(columns=['_date_key'])

def calculate_elo_by_surface(df, k=32, base_rating=1500):
    """Surface-specific Elo với snapshot trước ngày hiện tại."""
    logger.info("Đang tính Elo theo mặt sân với snapshot ngày...")
    from collections import defaultdict
    df = df.copy()
    dates = _normalize_match_date(df['tourney_date'])
    df['_date_key'] = dates.dt.normalize()
    surfaces = df['surface'].fillna('Unknown') if 'surface' in df.columns else pd.Series(['Unknown'] * len(df), index=df.index)
    elo = defaultdict(lambda: base_rating)
    wpre = np.empty(len(df)); lpre = np.empty(len(df))
    for _, idxs in df.groupby('_date_key', sort=True).groups.items():
        for i in idxs:
            w, l = df.at[i, 'winner_id'], df.at[i, 'loser_id']
            surface = surfaces.loc[i]
            wpre[i], lpre[i] = elo[(w, surface)], elo[(l, surface)]
        for i in idxs:
            w, l = df.at[i, 'winner_id'], df.at[i, 'loser_id']
            surface = surfaces.loc[i]
            we, le = wpre[i], lpre[i]
            expected = 1 / (1 + 10 ** ((le - we) / 400))
            elo[(w, surface)] += k * (1 - expected)
            elo[(l, surface)] += k * (0 - (1 - expected))
    df['winner_elo_surface'] = wpre
    df['loser_elo_surface'] = lpre
    return df.drop(columns=['_date_key'])

def calculate_h2h(df):
    """H2H pre-match; kết quả các trận cùng ngày không được dùng làm feature."""
    logger.info("Đang tính H2H pre-match theo snapshot ngày...")
    from collections import defaultdict
    df = df.copy()
    dates = _normalize_match_date(df['tourney_date'])
    df['_date_key'] = dates.dt.normalize()
    h2h = defaultdict(lambda: defaultdict(int))
    wpre = np.zeros(len(df), dtype=int); lpre = np.zeros(len(df), dtype=int)
    for _, idxs in df.groupby('_date_key', sort=True).groups.items():
        for i in idxs:
            w, l = df.at[i, 'winner_id'], df.at[i, 'loser_id']
            key = (w, l) if w < l else (l, w)
            wpre[i], lpre[i] = h2h[key][w], h2h[key][l]
        for i in idxs:
            w, l = df.at[i, 'winner_id'], df.at[i, 'loser_id']
            key = (w, l) if w < l else (l, w)
            h2h[key][w] += 1
    df['h2h_winner_wins'] = wpre
    df['h2h_loser_wins'] = lpre
    return df.drop(columns=['_date_key'])

def calculate_rolling_form(df, windows=(5, 10)):
    """Tính phong độ *strictly pre-match* (chỉ dùng các trận trước ngày hiện tại).

    Quan trọng: mọi trận cùng ``tourney_date`` đều nhận snapshot lịch sử giống nhau;
    kết quả của một trận trong ngày KHÔNG được dùng làm feature cho trận khác cùng ngày.
    Điều này tránh leakage (rò rỉ dữ liệu) do thứ tự dòng trong cùng một ngày.

    Features được tạo cho winner/loser trước bước swap, sau đó swap sang p1/p2.
    """
    logger.info("Đang tính rolling form strictly pre-match (5/10 trận)...")
    from collections import defaultdict, deque

    if 'tourney_date' not in df.columns:
        raise ValueError("calculate_rolling_form yêu cầu cột tourney_date")

    # Chuẩn hóa ngày nhưng giữ thứ tự ổn định trong ngày.
    dates = _normalize_match_date(df['tourney_date'])
    if dates.isna().any():
        raise ValueError("tourney_date chứa giá trị không thể parse")

    histories = defaultdict(lambda: deque(maxlen=max(windows)))
    surface_histories = defaultdict(lambda: deque(maxlen=max(windows)))

    out = {f'winner_form_{w}': np.full(len(df), np.nan) for w in windows}
    out.update({f'loser_form_{w}': np.full(len(df), np.nan) for w in windows})
    out.update({f'winner_surface_form_{w}': np.full(len(df), np.nan) for w in windows})
    out.update({f'loser_surface_form_{w}': np.full(len(df), np.nan) for w in windows})

    # Xử lý theo từng ngày: snapshot trước ngày -> predict features -> update sau ngày.
    df = df.copy()
    df['_date_key'] = dates.dt.normalize()
    for date_key, idxs in df.groupby('_date_key', sort=True).groups.items():
        # snapshot hoàn toàn trước ngày này
        for i in idxs:
            w = df.at[i, 'winner_id']
            l = df.at[i, 'loser_id']
            surface = df.at[i, 'surface'] if 'surface' in df.columns else 'Unknown'
            surface = 'Unknown' if pd.isna(surface) else str(surface)

            wh = histories[w]
            lh = histories[l]
            wsh = surface_histories[(w, surface)]
            lsh = surface_histories[(l, surface)]

            for win in windows:
                wh_w = list(wh)[-win:]
                lh_w = list(lh)[-win:]
                wsh_w = list(wsh)[-win:]
                lsh_w = list(lsh)[-win:]
                out[f'winner_form_{win}'][i] = (sum(wh_w) / len(wh_w)) if wh_w else np.nan
                out[f'loser_form_{win}'][i] = (sum(lh_w) / len(lh_w)) if lh_w else np.nan
                out[f'winner_surface_form_{win}'][i] = (sum(wsh_w) / len(wsh_w)) if wsh_w else np.nan
                out[f'loser_surface_form_{win}'][i] = (sum(lsh_w) / len(lsh_w)) if lsh_w else np.nan

        # Chỉ sau khi toàn bộ trận trong ngày đã lấy snapshot mới cập nhật history.
        for i in idxs:
            w = df.at[i, 'winner_id']
            l = df.at[i, 'loser_id']
            surface = df.at[i, 'surface'] if 'surface' in df.columns else 'Unknown'
            surface = 'Unknown' if pd.isna(surface) else str(surface)
            histories[w].append(1)
            histories[l].append(0)
            surface_histories[(w, surface)].append(1)
            surface_histories[(l, surface)].append(0)

    for col, values in out.items():
        df[col] = values
    return df.drop(columns=['_date_key'])

def feature_engineering():
    """Tạo ra các đặc trưng (features) để đưa vào mô hình dự đoán."""
    config = load_config()
    processed_dir = Path(config['data']['processed_dir'])
    features_dir = Path(config['data']['features_dir'])
    
    input_path = processed_dir / "05_clean_data.parquet"
    output_path = features_dir / "07_engineered_features.parquet"
    
    logger.info(f"Bắt đầu Feature Engineering từ: {input_path}")
    df = pd.read_parquet(input_path)
    
    # Sort data by date để đảm bảo không rò rỉ khi tính toán các chuỗi thời gian
    if 'tourney_date' in df.columns:
        df = df.sort_values('tourney_date').reset_index(drop=True)
    
    # LƯU Ý QUAN TRỌNG VỀ DATA LEAKAGE:
    # Trước đây rank_diff/rank_points_diff/age_diff/ht_diff/odds_implied_prob được tính
    # NGAY TẠI ĐÂY, tức là TRƯỚC khi dữ liệu được xoay ngẫu nhiên thành Player_A/Player_B
    # (bước swap ở dưới). Vì các cột này không có tiền tố 'winner_'/'loser_' nên vòng lặp
    # swap phía dưới không đảo dấu chúng được, dẫn đến chúng LUÔN bằng (winner - loser)
    # bất kể target là 0 hay 1 -> mô hình chỉ cần nhìn dấu của các cột này là đoán được
    # kết quả gần như tuyệt đối (đây là lý do rank_points_diff/pts_diff chiếm >80% feature
    # importance). Toàn bộ các phép tính diff/odds đã được CHUYỂN XUỐNG dưới, sau khi
    # dữ liệu đã được xoay thành p1/p2, để đảm bảo tính đúng theo target.

    # Các chỉ số nâng cao (Elo, H2H, Form, Fatigue...)
    # Các stateful features đều phải nhìn quá khứ. Rolling form dùng snapshot theo NGÀY
    # để không sử dụng kết quả của trận khác diễn ra cùng ngày.
    df = calculate_elo(df)
    df = calculate_elo_by_surface(df)
    df = calculate_h2h(df)
    df = calculate_rolling_form(df, windows=(5, 10))
    
    # 6. Biến đổi dữ liệu thành dạng đối xứng (Player A vs Player B)
    # Hiện tại data đang là Winner vs Loser. Model sẽ học cách nhận diện "Winner" luôn thắng (Mất cân bằng).
    # Ta cần xoay data lại thành Player A, Player B và Target = 1 (A thắng), 0 (A thua).
    logger.info("Chuyển đổi dữ liệu Winner/Loser thành Player_A/Player_B...")
    
    # Cách đơn giản: lấy nửa data, Player A = Winner, Player B = Loser (Target=1)
    # Nửa còn lại: Player A = Loser, Player B = Winner (Target=0)
    # Dùng numpy để random index.
    np.random.seed(42)
    swap_idx = np.random.rand(len(df)) > 0.5
    
    df_model = pd.DataFrame()
    
    # Các cột sẽ được đổi tên
    prefix_w = 'winner_'
    prefix_l = 'loser_'

    # Các cột dạng cặp winner/loser KHÔNG có tiền tố 'winner_'/'loser_' (tỷ lệ cược nhà cái,
    # h2h). Nếu không xử lý riêng, các cột này sẽ bị copy y nguyên (không đảo) ở nhánh else
    # bên dưới -> lộ luôn ai là winner. Định nghĩa map (cột_w, cột_l) -> tên_p1/p2.
    pair_cols = {
        ('b365w', 'b365l'): 'b365',
        ('psw', 'psl'): 'ps',
        ('maxw', 'maxl'): 'max_odds',
        ('avgw', 'avgl'): 'avg_odds',
        ('bfew', 'bfel'): 'bfe',
        ('h2h_winner_wins', 'h2h_loser_wins'): 'h2h_wins',
        ('winner_form_5', 'loser_form_5'): 'form_5',
        ('winner_form_10', 'loser_form_10'): 'form_10',
        ('winner_surface_form_5', 'loser_surface_form_5'): 'surface_form_5',
        ('winner_surface_form_10', 'loser_surface_form_10'): 'surface_form_10',
    }
    cols_handled = set()
    for (col_w, col_l), out_name in pair_cols.items():
        if col_w in df.columns and col_l in df.columns:
            df_model[f'p1_{out_name}'] = np.where(swap_idx, df[col_w], df[col_l])
            df_model[f'p2_{out_name}'] = np.where(swap_idx, df[col_l], df[col_w])
            cols_handled.update([col_w, col_l])
    
    # Khởi tạo Player_A và Player_B cho các cột có tiền tố winner_/loser_
    for col in df.columns:
        if col in cols_handled:
            continue
        if col.startswith(prefix_w):
            base_col = col.replace(prefix_w, '')
            df_model[f'p1_{base_col}'] = np.where(swap_idx, df[col], df[prefix_l + base_col])
            df_model[f'p2_{base_col}'] = np.where(swap_idx, df[prefix_l + base_col], df[col])
        elif col.startswith(prefix_l):
            pass # Đã xử lý ở trên
        else:
            # Các cột chung, không phân biệt player (tourney_date, surface, tourney_level...)
            df_model[col] = df[col]

    # Tính các đặc trưng chênh lệch (diff) SAU KHI đã swap thành p1/p2 -> đảm bảo đúng chiều
    # với target (không còn luôn bằng winner - loser nữa).
    if 'p1_rank' in df_model.columns and 'p2_rank' in df_model.columns:
        df_model['rank_diff'] = df_model['p1_rank'] - df_model['p2_rank']
    if 'p1_rank_points' in df_model.columns and 'p2_rank_points' in df_model.columns:
        df_model['rank_points_diff'] = df_model['p1_rank_points'] - df_model['p2_rank_points']
    if 'p1_age' in df_model.columns and 'p2_age' in df_model.columns:
        df_model['age_diff'] = df_model['p1_age'] - df_model['p2_age']
    if 'p1_ht' in df_model.columns and 'p2_ht' in df_model.columns:
        df_model['ht_diff'] = df_model['p1_ht'] - df_model['p2_ht']
    if 'p1_elo' in df_model.columns and 'p2_elo' in df_model.columns:
        df_model['elo_diff'] = df_model['p1_elo'] - df_model['p2_elo']
    if 'p1_elo_surface' in df_model.columns and 'p2_elo_surface' in df_model.columns:
        df_model['elo_surface_diff'] = df_model['p1_elo_surface'] - df_model['p2_elo_surface']
    if 'p1_h2h_wins' in df_model.columns and 'p2_h2h_wins' in df_model.columns:
        df_model['h2h_diff'] = df_model['p1_h2h_wins'] - df_model['p2_h2h_wins']
    for form_name in ['form_5', 'form_10', 'surface_form_5', 'surface_form_10']:
        if f'p1_{form_name}' in df_model.columns and f'p2_{form_name}' in df_model.columns:
            df_model[f'{form_name}_diff'] = df_model[f'p1_{form_name}'] - df_model[f'p2_{form_name}']
    # Xác suất ngụ ý từ tỷ lệ cược (implied probability), tính từ odds đã swap đúng chiều
    for odds_name in ['b365', 'ps', 'max_odds', 'avg_odds', 'bfe']:
        p1_col, p2_col = f'p1_{odds_name}', f'p2_{odds_name}'
        if p1_col in df_model.columns and p2_col in df_model.columns:
            df_model[f'{odds_name}_implied_prob_diff'] = (1 / df_model[p1_col]) - (1 / df_model[p2_col])

    # Tạo Target: 1 nếu p1 là Winner (tức là không swap), 0 nếu p1 là Loser (tức là đã swap)
    df_model['target'] = np.where(swap_idx, 1, 0)

    # Kiểm tra an toàn cuối cùng: cảnh báo nếu bất kỳ feature nào tương quan gần như tuyệt đối
    # với target (dấu hiệu leakage vẫn còn sót) để phát hiện sớm ở các lần chạy sau.
    numeric_cols = df_model.select_dtypes(include=[np.number]).columns.drop('target', errors='ignore')
    corrs = df_model[numeric_cols].corrwith(df_model['target']).abs().sort_values(ascending=False)
    suspicious = corrs[corrs > 0.9]
    if len(suspicious) > 0:
        logger.error(f"CẢNH BÁO LEAKAGE: các cột có |corr| > 0.9 với target: \n{suspicious}")
    
    # Lưu
    df_model.to_parquet(output_path, index=False)
    logger.info(f"Đã hoàn thành Feature Engineering. Data shape: {df_model.shape}. Target ratio: {df_model['target'].mean():.2f}")
    logger.info(f"Lưu tại: {output_path}")

if __name__ == "__main__":
    feature_engineering()
