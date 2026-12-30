from datetime import datetime, timedelta
import os

class Config:
    def __init__(self):
        # 获取项目根目录
        self.BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # 数据存储路径（允许通过环境变量 DATA_PATH 覆盖，便于外置盘或自定义目录）
        env_data_path = os.environ.get("DATA_PATH")
        if env_data_path:
            self.DATA_PATH = os.path.abspath(env_data_path)
        else:
            self.DATA_PATH = os.path.join(self.BASE_DIR, 'data')

        self.WEEKLY_DATA_PATH = os.path.join(self.DATA_PATH, 'weekly')
        self.MONTHLY_DATA_PATH = os.path.join(self.DATA_PATH, 'monthly')
        
        # 需要排除的股票（ST股票等）
        self.EXCLUDE_STOCKS = ['ST', '*ST', 'SST']

        # 并发控制（默认为2路历史增量，保持旧版节奏，还可配置批内并发和延迟）
        self.MAX_WORKERS = 3
        self.MAX_WORKERS_REWRITE = 4
        self.MAX_WORKERS_BATCH = 24  # 单批内默认串行
        self.PER_STOCK_DELAY = 0.0  # 每只股票之间的最小间隔（秒）
        
        # 确保数据目录存在
        self._ensure_directories()
    
    def _ensure_directories(self):
        """确保必要的目录存在"""
        directories = [
            self.DATA_PATH,
            os.path.join(self.DATA_PATH, 'raw'),
            os.path.join(self.DATA_PATH, 'processed'),
            os.path.join(self.DATA_PATH, 'cache'),
            os.path.join(self.DATA_PATH, 'weekly'),  # 添加周线数据目录
            os.path.join(self.DATA_PATH, 'monthly'),  # 添加月线数据目录
        ]
        
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory)

    # 数据相关配置
    START_DATE = '20200101'  # AKShare格式
    END_DATE = datetime.now().strftime('%Y%m%d')
    
    # 股票池配置
    EXCLUDE_STOCKS = ['ST', '*ST', 'SST']  # 需要排除的股票
    
    # MA周期配置
    MA_PERIODS = [30, 60, 120]
    
    # 周线数据配置
    UPDATE_WEEKLY_DATA = False  # 周线更新已独立到update_weekly_data.py
    WEEKLY_DATA_PATH = None  # 将在__init__中设置 
    MONTHLY_DATA_PATH = None  # 将在__init__中设置


