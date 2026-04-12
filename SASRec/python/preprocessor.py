
import pandas as pd
import numpy as np
from datetime import datetime
import os
from typing import Dict, Any, Optional, Tuple
from utils import get_logger


class Preprocessor:
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        
        self.supported_formats = {
            'tsmc': self._process_tsmc,
            'yelp': self._process_yelp,
        }

    def _load_data(self, file_path: str) -> pd.DataFrame:
        """다양한 형식의 파일을 로드"""
        if file_path.endswith('.csv'):
            return pd.read_csv(file_path)
        elif file_path.endswith('.json'):
            return pd.read_json(file_path, lines=True)
        elif file_path.endswith('.parquet'):
            return pd.read_parquet(file_path)
        else:
            raise ValueError(f"Unsupported file extension: {file_path}")


    def _process_tsmc(self, file_path: str) -> pd.DataFrame:
        """TSMC 데이터 처리 (NYC, TKY)"""
        self.logger.info(f"Processing TSMC: {file_path}")

        # 데이터 로드
        data = self._load_data(file_path)
        
        # 필요한 컬럼 확인
        required_cols = ['userId', 'venueId', 'venueCategory', 'utcTimestamp']
        if not all(col in data.columns for col in required_cols):
            raise ValueError(f"Missing required columns: {required_cols}")
        
        # 시간 전처리
        data['timestamp'] = pd.to_datetime(data['utcTimestamp'])
        
        return data[['userId', 'venueId', 'venueCategory', 'timestamp']].copy()
    
    
    def _process_yelp(self, file_path) -> pd.DataFrame:
        """Yelp 데이터 처리 (business + review)"""

        business_path, review_path = file_path

        # 데이터 로드
        self.logger.info(f"Processing Yelp: {business_path}, {review_path}")

        # 1. business.json 로드 (수정)
        business_df = self._load_data(business_path)

        # 대표 카테고리 추출 (다중 카테고리 중 첫 번째)
        business_df["venueCategory"] = business_df["categories"].fillna("").apply(
            lambda x: str(x).split(",")[0].strip() if len(str(x)) > 0 else None
        )

        # 필요한 컬럼만 선택
        business_df = business_df[["business_id", "venueCategory", "city", "state"]]

        # 2. review.json 로드 (수정)
        review_df = self._load_data(review_path)
        review_df = review_df[["user_id", "business_id", "date"]]

        # 날짜 전처리
        review_df["timestamp"] = pd.to_datetime(review_df["date"], errors="coerce")

        # 3. merge
        data = review_df.merge(business_df, on="business_id", how="left")

        # 4. 컬럼명 통일 및 정리
        data = data.rename(
            columns={
                "user_id": "userId",
                "business_id": "venueId",
                "venueCategory": "venueCategory",
            }
        )

        # 5. 샘플 데이터 추출
        self.logger.info(f'Raw Data shape: {data.shape}')
        sample_ratio = 0.1
        unique_users = data['userId'].unique()
        n_sample_users = int(len(unique_users) * sample_ratio)
        np.random.seed(42)
        sampled_users = np.random.choice(unique_users, n_sample_users, replace=False)
        data = data[data['userId'].isin(sampled_users)]
        self.logger.info(f"Sampled {len(sampled_users)} users out of {len(unique_users)} " + f"({sample_ratio*100}%)")
        self.logger.info(f'Sampled Data shape: {data.shape}')

        # 6. 누락 제거 및 정렬
        data = data.dropna(subset=["userId", "venueId", "timestamp"])  #누락 없음(251012)
        data = data.sort_values(["userId", "timestamp"]).reset_index(drop=True)

        return data[["userId", "venueId", "venueCategory", "timestamp"]].copy()

        
    def _build_temporal_context_df(self, data: pd.DataFrame) -> pd.DataFrame:
        """user/item/timestamp로부터 시간 컨텍스트를 파생 (tsmc, yelp 공통)"""
        required = {'user_mapped', 'venue_mapped', 'timestamp'}
        if not required.issubset(set(data.columns)):
            raise ValueError(f"Missing columns for temporal context: {required}")

        df = data[['user_mapped', 'venue_mapped', 'timestamp']].copy()
        df = df.sort_values(['user_mapped', 'timestamp'])

        # pandas datetime64[ns] → epoch seconds
        df['t_epoch'] = (df['timestamp'].astype('int64') // 10**9).astype(np.int64)
        df['hour'] = df['timestamp'].dt.hour.astype(int)
        df['day'] = df['timestamp'].dt.weekday.astype(int)

        # 이전 방문과의 시간 차(시간 단위); 첫 방문은 0.0
        df['delta_hours'] = (
            df.groupby('user_mapped')['t_epoch'].diff().fillna(0) / 3600.0
        ).astype(float)

        return df[['user_mapped', 'venue_mapped', 't_epoch', 'hour', 'day', 'delta_hours']]


    def convert_to_sasrec(self, input_file: str, output_file: str, data_format: Optional[str] = None) -> Dict[str, Any]:
        """
        다양한 형식의 데이터를 SASRec 형식으로 변환
        
        Args:
            input_file: 입력 파일 경로
            output_file: 출력 SASRec 파일 경로
            data_format: 데이터 형식 (None이면 자동 감지)
        
        Returns:
            변환 통계 정보
        """
        # 형식 감지 또는 지정
        if data_format is None:
            raise ValueError('Data format is None')
        
        self.logger.info(f"Detected format: {data_format}")
        
        # 데이터 로드 및 전처리
        if data_format not in self.supported_formats:
            raise ValueError(f"Unsupported format: {data_format}")
        
        data = self.supported_formats[data_format](input_file)
        
        # 공통 전처리
        data = data.sort_values(['userId', 'timestamp'])
        
        # 매핑 생성
        # venueId -> item_id, venueCategory -> cat_id (0은 padding)
        unique_users = data['userId'].astype(str).unique()
        user_mapping = {v: idx + 1 for idx, v in enumerate(unique_users)}
        data['user_mapped'] = data['userId'].astype(str).map(user_mapping)

        unique_venues = data['venueId'].astype(str).unique()
        venue_mapping = {v: idx + 1 for idx, v in enumerate(unique_venues)}
        data['venue_mapped'] = data['venueId'].astype(str).map(venue_mapping)
        
        unique_cats = data['venueCategory'].astype(str).unique()
        category_mapping = {c: idx + 1 for idx, c in enumerate(unique_cats)}
        data['category_mapped'] = data['venueCategory'].astype(str).map(category_mapping)
        
        # SASRec 형식 생성
        # "userId item_id" 라인 출력
        sasrec_data = [f"{row.user_mapped} {row.venue_mapped}" 
                      for _, row in data[['user_mapped','venue_mapped']].iterrows()]
        
        # 파일 저장
        self._save_files(output_file, sasrec_data, 
                        venue_mapping, category_mapping, data)
        
        # 통계 반환
        stats = {
            'total_interactions': len(sasrec_data),
            'unique_users': len(unique_users),
            'unique_venues': len(unique_venues),
            'unique_categories': len(unique_cats)
        }
        self.logger.info('data stats\n', stats)
        
        return stats


   
    def _save_files(self, output_file: str, sasrec_data: list, 
                   venue_mapping: dict, category_mapping: dict, 
                   data: pd.DataFrame):
        """모든 관련 파일들을 저장"""
        # 디렉토리 생성
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        # 1. SASRec 인터랙션 파일
        self.logger.info(f"Saving interactions to {output_file}...")
        with open(output_file, 'w') as f:
            f.writelines(line + '\n' for line in sasrec_data)
        self.logger.info(f"Saved {len(sasrec_data)} interactions.")
        
        # 2. Venue 매핑
        mapping_file = output_file.replace('.txt', '_venue_mapping.txt')
        with open(mapping_file, 'w') as f:
            f.write("original_venue_id,mapped_id\n")
            for venue, mapped_id in venue_mapping.items():
                f.write(f"{venue},{mapped_id}\n")
        self.logger.info(f"Venue mapping saved to {mapping_file}")
        
        # 3. Category 매핑
        cat_map_file = output_file.replace('.txt', '_category_mapping.txt')
        with open(cat_map_file, 'w') as f:
            f.write("original_category,mapped_id\n")
            for cat, mapped_id in category_mapping.items():
                f.write(f"{cat},{mapped_id}\n")
        self.logger.info(f"Category mapping saved to {cat_map_file}")
        
        # 4. Item-to-Category 룩업
        # index=item_id, value=cat_id, 0은 padding
        item_num = int(data['venue_mapped'].max())
        item_to_cat = np.zeros(item_num + 1, dtype=np.int32)
        pairs = data[['venue_mapped', 'category_mapped']].drop_duplicates()
        for _, row in pairs.iterrows():
            item_to_cat[int(row.venue_mapped)] = int(row.category_mapped)
        
        itc_path = output_file.replace('.txt', '_item_to_cat.txt')
        with open(itc_path, 'w') as f:
            for v in item_to_cat:  # index == item_id, value == category_id
                f.write(str(int(v)) + '\n')
        self.logger.info(f"item_to_cat saved to {itc_path} (len={len(item_to_cat)}, cat_max={item_to_cat.max()})")

        # 5. 시간 컨텍스트 생성
        ctx_df = self._build_temporal_context_df(data)

        # 5-1. time (u i t_epoch)
        time_file = output_file.replace('.txt', '_time.txt')
        with open(time_file, 'w') as f:
            for u, i, t in ctx_df[['user_mapped','venue_mapped','t_epoch']].itertuples(index=False):
                f.write(f"{int(u)} {int(i)} {int(t)}\n")
        self.logger.info(f"Time-aware interactions saved to {time_file} ({len(ctx_df)} lines)")

        # 5-2. time_ctx (u i t_epoch hour day delta_hours)
        ctx_path = output_file.replace('.txt', '_time_ctx.txt')
        with open(ctx_path, 'w') as f:
            for r in ctx_df.itertuples(index=False):
                f.write(f"{int(r.user_mapped)} {int(r.venue_mapped)} {int(r.t_epoch)} "
                        f"{int(r.hour)} {int(r.day)} {float(r.delta_hours):.6f}\n")
        self.logger.info(f"time_ctx saved to {ctx_path} ({len(ctx_df)} lines)")



    def batch_convert(self, data_configs: list) -> Dict[str, Any]:
        """
        여러 데이터셋을 일괄 변환
        
        Args:
            data_configs: [{'input': 'path', 'output': 'path', 'format': 'type'}, ...]
        
        Returns:
            각 데이터셋별 변환 통계
        """
        results = {}
        
        for config in data_configs:
            try:
                self.logger.info(f"\n{'='*50}")
                self.logger.info(f"Processing: {config['input']}")
                self.logger.info(f"{'='*50}")
                
                stats = self.convert_to_sasrec(
                    config['input'], 
                    config['output'],
                    config.get('format', None)
                )
                results[config['output']] = stats
                
            except Exception as e:
                self.logger.info(f"Error processing {config['input']}: {e}")
                results[config['output']] = {'error': str(e)}
        
        return results



# 사용 예시
if __name__ == "__main__":

    logger = get_logger(__name__)
    
    from preprocessor import Preprocessor
    preprocessor = Preprocessor()
    
    # 데이터 설정
    # base_dir = '/Users/admin/Documents/Soyoung/School/Paper/Code/MyRec/SASRec'
    # base_dir = '/Users/admin/Library/CloudStorage/GoogleDrive-jsy980426@gmail.com/다른 컴퓨터/내 Mac/Paper/Code/MyRec/SASRec'
    base_dir = '/home/cowzer0/Paper/Code/MyRec/SASRec'
    
    data_configs = [
        # {
        #     'input': f'{base_dir}/data_raw/foursquare/dataset_TSMC2014_NYC.csv',
        #     'output': f'{base_dir}/python/data/tsmc_nyc.txt',
        #     'format': 'tsmc'
        # }
        # {
        #     'input': f'{base_dir}/data_raw/foursquare/dataset_TSMC2014_TKY.csv', 
        #     'output': f'{base_dir}/python/data/tsmc_tky.txt',
        #     'format': 'tsmc'
        # }
        # {
        #     'input': [f'{base_dir}/data_raw/yelp/yelp_academic_dataset_business.json', 
        #               f'{base_dir}/data_raw/yelp/yelp_academic_dataset_review.json'], 
        #     'output': f'{base_dir}/python/data/yelp.txt',
        #     'format': 'yelp'
        # }
        {
            'input': f'{base_dir}/data_raw/foursquare/dataset_TSMC2014_NYC_TKY.csv', 
            'output': f'{base_dir}/python/data/tsmc_nyc_tky.txt',
            'format': 'tsmc'
        }
    ]
    
    # 일괄 변환 실행
    results = preprocessor.batch_convert(data_configs)
    
    # 결과 출력
    logger.info(f"{'='*50}")
    logger.info("CONVERSION SUMMARY")
    logger.info(f"{'='*50}")
    for output_file, stats in results.items():
        logger.info(f"\n{output_file}:")
        if 'error' in stats:
            logger.info(f"  ERROR: {stats['error']}")
        else:
            logger.info(f"  Users: {stats['unique_users']:,}")
            logger.info(f"  Venues: {stats['unique_venues']:,}")
            logger.info(f"  Categories: {stats['unique_categories']:,}")
            logger.info(f"  Interactions: {stats['total_interactions']:,}")