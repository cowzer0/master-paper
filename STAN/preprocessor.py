"""
Foursquare raw CSV → STAN 입력 형식(.npy) 변환

출력:
    data/{dataset}.npy       : (N, 3) int64  → [user_id, location_id, time_minutes]
    data/{dataset}_POI.npy   : (L, 3) float64 → [location_id, latitude, longitude]

Usage:
    python preprocessor.py                          # NYC + TKY (default)
    python preprocessor.py --dataset NYC            # NYC only
    python preprocessor.py --dataset TKY --core 5   # TKY with core-5 filtering
"""

import argparse
import os
import numpy as np
import pandas as pd


def k_core_filter(df: pd.DataFrame, core: int, user_col: str = 'userId', item_col: str = 'venueId') -> pd.DataFrame:
    """
    user/venue 모두 최소 core회 이상 등장할 때까지 반복 필터링.
    POI 추천에서 표준적으로 사용되는 전처리.
    """
    prev_len = -1
    while len(df) != prev_len:
        prev_len = len(df)
        user_counts = df[user_col].value_counts()
        df = df[df[user_col].isin(user_counts[user_counts >= core].index)]
        item_counts = df[item_col].value_counts()
        df = df[df[item_col].isin(item_counts[item_counts >= core].index)]
    return df.reset_index(drop=True)


def process_foursquare(csv_path: str, output_dir: str, dataset_name: str, core: int = 10):
    """
    Foursquare CSV → STAN 입력 .npy 파일 변환.

    Args:
        csv_path: raw CSV 경로
        output_dir: 출력 디렉토리 (e.g. ./data)
        dataset_name: 데이터셋 이름 (e.g. NYC, TKY)
        core: k-core 필터링 임계값
    """
    print(f"\n{'='*50}")
    print(f"Processing: {dataset_name} (core={core})")
    print(f"{'='*50}")

    # 1. CSV 로드
    df = pd.read_csv(csv_path)
    df['timestamp'] = pd.to_datetime(df['utcTimestamp'])
    df = df.sort_values(['userId', 'timestamp']).reset_index(drop=True)
    # venueCategory 컬럼이 있으면 GCF용으로 활용 (없으면 무시)
    has_category = 'venueCategory' in df.columns
    print(f"Raw: {len(df):,} check-ins, {df['userId'].nunique():,} users, {df['venueId'].nunique():,} venues")

    # 2. k-core 필터링 (venue/user 최소 core회)
    df = k_core_filter(df, core=core)
    print(f"After core-{core}: {len(df):,} check-ins, {df['userId'].nunique():,} users, {df['venueId'].nunique():,} venues")

    # 3. User ID 재매핑 (1-indexed, 0은 padding)
    unique_users = sorted(df['userId'].unique())
    user_map = {uid: idx + 1 for idx, uid in enumerate(unique_users)}
    df['user_mapped'] = df['userId'].map(user_map)

    # 4. Venue ID 재매핑 (1-indexed, 0은 padding)
    unique_venues = sorted(df['venueId'].unique())
    venue_map = {vid: idx + 1 for idx, vid in enumerate(unique_venues)}
    df['venue_mapped'] = df['venueId'].map(venue_map)

    # 5. Timestamp → minutes (기준: 데이터셋 내 최소 시간)
    t0 = df['timestamp'].min()
    df['time_minutes'] = ((df['timestamp'] - t0).dt.total_seconds() / 60).astype(np.int64)

    # 6. 체크인 배열: [user_id, location_id, time_minutes]
    checkins = df[['user_mapped', 'venue_mapped', 'time_minutes']].values.astype(np.int64)

    # 7. POI 좌표 배열: [location_id, latitude, longitude]
    # venue_mapped별 첫 번째 좌표 사용 (동일 venue는 같은 좌표)
    poi_df = df.groupby('venue_mapped').agg({
        'latitude': 'first',
        'longitude': 'first'
    }).reset_index().sort_values('venue_mapped')

    L = df['venue_mapped'].max()
    poi_array = np.zeros((L, 3), dtype=np.float64)
    for _, row in poi_df.iterrows():
        idx = int(row['venue_mapped']) - 1
        poi_array[idx] = [row['venue_mapped'], row['latitude'], row['longitude']]

    # 8. 저장
    os.makedirs(output_dir, exist_ok=True)
    checkin_path = os.path.join(output_dir, f'{dataset_name}.npy')
    poi_path = os.path.join(output_dir, f'{dataset_name}_POI.npy')

    np.save(checkin_path, checkins)
    np.save(poi_path, poi_array)

    print(f"\nResult:")
    print(f"  Users: {len(unique_users):,}")
    print(f"  Venues (L): {len(unique_venues):,}")
    print(f"  Check-ins: {len(checkins):,}")
    print(f"  Time range: {df['time_minutes'].min()} ~ {df['time_minutes'].max()} minutes")
    print(f"  Saved: {checkin_path}")
    print(f"  Saved: {poi_path}")

    # [추가] GCF용 item_to_cat.txt 생성 (venueCategory 컬럼이 있을 때만)
    if has_category:
        itc_path = os.path.join(output_dir, f'{dataset_name}_item_to_cat.txt')
        unique_cats = sorted(df['venueCategory'].dropna().unique())
        cat_map = {c: idx + 1 for idx, c in enumerate(unique_cats)}  # 1-indexed, 0=padding
        df['cat_mapped'] = df['venueCategory'].map(cat_map).fillna(0).astype(int)
        # STAN location ID (1-indexed) → category ID (0=padding)
        item_to_cat = np.zeros(len(unique_venues) + 1, dtype=np.int32)
        for _, row in df.drop_duplicates('venue_mapped').iterrows():
            item_to_cat[int(row['venue_mapped'])] = int(row['cat_mapped'])
        np.savetxt(itc_path, item_to_cat, fmt='%d')
        print(f"  Saved: {itc_path} (categories: {len(unique_cats)})")
    # [추가 끝]

    return len(unique_users), len(unique_venues)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Foursquare → STAN 전처리')
    parser.add_argument('--dataset', type=str, default='all', choices=['NYC', 'TKY', 'all'],
                        help='처리할 데이터셋')
    parser.add_argument('--core', type=int, default=10,
                        help='k-core 필터링 임계값 (default: 10)')
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_raw_dir = os.path.join(base_dir, '..', 'SASRec', 'data_raw', 'foursquare')
    output_dir = os.path.join(base_dir, 'data')

    datasets = {
        'NYC': 'dataset_TSMC2014_NYC.csv',
        'TKY': 'dataset_TSMC2014_TKY.csv',
    }

    targets = datasets.keys() if args.dataset == 'all' else [args.dataset]

    for name in targets:
        csv_path = os.path.join(data_raw_dir, datasets[name])
        if not os.path.exists(csv_path):
            print(f"[SKIP] {csv_path} not found")
            continue
        process_foursquare(csv_path, output_dir, name, core=args.core)
