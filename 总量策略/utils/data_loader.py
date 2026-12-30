import pandas as pd
import numpy as np
import time
import os
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm  # 添加进度条
from pathlib import Path
from typing import Optional

try:
    import akshare as ak  # 可选依赖，仅在相关函数被调用时需要
except Exception:  # noqa: BLE001
    ak = None

class DataLoader:
    def __init__(self, config, logger=None):
        self.config = config
        self.cache_dir = os.path.join(config.DATA_PATH, 'cache')
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)
        
        # 使用传入的logger或创建一个默认logger
        self.logger = logger or logging.getLogger(__name__)
        
        # 用于汇总统计的字典
        self.warning_stats = {
            'incomplete_data': 0,
            'outdated_data': 0,
            'future_date': 0,
            'error_stocks': []
        }
    
    def get_stock_list(self):
        """获取股票列表"""
        try:
            # 首先尝试从本地文件获取
            processed_dir = os.path.join(self.config.DATA_PATH, 'processed')
            if os.path.exists(processed_dir):
                stock_files = [f.replace('_daily.pkl', '') for f in os.listdir(processed_dir) if f.endswith('_daily.pkl')]
                if stock_files:
                    # 创建DataFrame
                    stock_list = pd.DataFrame({'code': stock_files})
                    self.logger.info(f"从本地文件获取到 {len(stock_files)} 只股票")
                    return stock_list
            
            # 如果本地文件不存在，则尝试在线获取
            for _ in range(3):  # 重试3次
                try:
                    if ak is None:
                        raise ImportError("akshare 未安装，无法在线获取股票列表")
                    stock_list = ak.stock_zh_a_spot_em()
                    if stock_list is not None and not stock_list.empty:
                        stock_list = stock_list[['代码', '名称']]
                        stock_list.columns = ['code', 'name']
                        
                        if hasattr(self.config, 'EXCLUDE_STOCKS'):
                            for prefix in self.config.EXCLUDE_STOCKS:
                                stock_list = stock_list[
                                    ~stock_list['name'].str.contains(prefix, na=False, regex=False)
                                ]
                        
                        stock_list['code'] = stock_list['code'].astype(str)
                        stock_list = stock_list[stock_list['code'].str.len() == 6]
                        
                        if not stock_list.empty:
                            self.logger.info(f"在线获取到 {len(stock_list)} 只股票")
                            return stock_list
                    
                    time.sleep(2)
                except Exception as e:
                    self.logger.error(f"在线获取股票列表失败: {e}")
                    time.sleep(2)
            
            self.logger.error("获取股票列表失败")
            return None
            
        except Exception as e:
            self.logger.error(f"获取股票列表失败: {e}")
            return None
    
    def get_daily_data_batch(self, stock_codes, start=None, end=None, verbose=False):
        """批量获取股票数据"""
        results = {}
        warning_stocks = {'incomplete': [], 'outdated': []}

        max_workers_batch = getattr(self.config, 'MAX_WORKERS_BATCH', 24)
        per_stock_delay = getattr(self.config, 'PER_STOCK_DELAY', 0)

        if max_workers_batch <= 1:
            # 串行抓取，严格控制间隔
            for stock_code in tqdm(stock_codes, desc="获取数据"):
                try:
                    data = self.get_daily_data(stock_code, start, end, verbose)
                    if data is not None and not data.empty:
                        results[stock_code] = data
                except Exception as e:
                    self.logger.debug(f"获取股票 {stock_code} 数据失败: {e}")
                    self.warning_stats['error_stocks'].append(stock_code)
                finally:
                    if per_stock_delay and per_stock_delay > 0:
                        time.sleep(per_stock_delay)
        else:
            # 并发抓取
            with ThreadPoolExecutor(max_workers=max_workers_batch) as executor:
                future_to_code = {
                    executor.submit(self.get_daily_data, code, start, end, verbose): code 
                    for code in stock_codes
                }
                
                for future in tqdm(as_completed(future_to_code), total=len(stock_codes), desc="获取数据"):
                    stock_code = future_to_code[future]
                    try:
                        data = future.result()
                        if data is not None and not data.empty:
                            results[stock_code] = data
                    except Exception as e:
                        self.logger.debug(f"获取股票 {stock_code} 数据失败: {e}")
                        self.warning_stats['error_stocks'].append(stock_code)
                    finally:
                        if per_stock_delay and per_stock_delay > 0:
                            time.sleep(per_stock_delay)
        
        return results
    
    def get_daily_data(self, stock_code, start=None, end=None, verbose=False):
        """获取单个股票的日度数据（带缓存）
        
        参数:
            stock_code: 股票代码
            start: 开始日期，格式为'YYYYMMDD'，默认为'20100101'
            end: 结束日期，格式为'YYYYMMDD'，默认为当前日期
            verbose: 是否输出详细日志
        """
        try:
            status = {}  # 用于返回状态信息
            
            # 设置默认日期范围
            if end is None:
                end_date = datetime.now().strftime("%Y%m%d")
            else:
                end_date = end
            
            if start is None:
                start_date = "20100101"
            else:
                start_date = start
            
            for retry in range(5):
                try:
                    # 增加随机等待时间，避免被限制
                    time.sleep(1 + retry * 0.5)
                    
                    if ak is None:
                        raise ImportError("akshare 未安装，无法获取股票日线数据")
                    df = ak.stock_zh_a_hist(
                        symbol=stock_code,
                        period="daily",
                        start_date=start_date,
                        end_date=end_date,
                        adjust="qfq"
                    )
                    
                    if df is None or df.empty:
                        continue
                    
                    if not df.empty and pd.to_datetime(df['日期'].max()) < pd.to_datetime(end_date):
                        status['outdated'] = True
                        if verbose:
                            self.logger.debug(f"股票{stock_code}的数据不是最新的 "
                                             f"(最新:{df['日期'].max()}, 目标:{end_date})")
                    
                    df = df[['日期', '开盘', '收盘', '最高', '最低', '成交量', '成交额', '振幅', '涨跌幅', '涨跌额', '换手率']]
                    # 添加总市值和流通市值列（历史数据为空值）
                    df['总市值'] = np.nan
                    df['流通市值'] = np.nan
                    df['日期'] = pd.to_datetime(df['日期'])
                    df.set_index('日期', inplace=True)
                    
                    # 检查是否有未来日期
                    now = datetime.now()
                    future_dates = df.index[df.index > now]
                    if len(future_dates) > 0:
                        status['future_date'] = True
                        if verbose:
                            self.logger.debug(f"股票{stock_code}数据包含未来日期，已自动移除")
                        # 移除未来日期
                        df = df[df.index <= now]
                    
                    # 保存到缓存
                    self.save_to_cache(stock_code, df)
                    return df
                
                except Exception as e:
                    if verbose:
                        self.logger.debug(f"第{retry+1}次尝试获取股票{stock_code}数据失败: {e}")
                    if retry < 4:  # 最后一次失败不需要等待
                        time.sleep(2 ** retry)  # 指数退避
            
            return None
            
        except Exception as e:
            if verbose:
                self.logger.error(f"获取股票{stock_code}数据失败: {e}")
            return None
    
    def get_cached_data(self, stock_code):
        """从缓存获取数据"""
        cache_file = os.path.join(self.cache_dir, f'{stock_code}_cache.pkl')
        if os.path.exists(cache_file):
            try:
                data = pd.read_pickle(cache_file)
                # 检查缓存是否是今天的
                cache_date = datetime.fromtimestamp(os.path.getmtime(cache_file)).date()
                if datetime.now().date() == cache_date:
                    return data
            except Exception:
                pass
        return None
    
    def save_to_cache(self, stock_code, data):
        """保存数据到缓存"""
        try:
            cache_file = os.path.join(self.cache_dir, f'{stock_code}_cache.pkl')
            data.to_pickle(cache_file)
        except Exception as e:
            print(f"保存缓存失败: {e}")
    
    def get_industry_data(self):
        """获取申万二级行业分类数据"""
        try:
            # 使用更新后的API
            industry_data = ak.stock_industry_detail_sw()
            return industry_data
        except Exception as e:
            print(f"获取行业数据失败: {e}")
            return None
    
    def process_stock_batch(self, stock_codes):
        """处理一批股票"""
        results = {}
        for code in stock_codes:
            data = self.get_daily_data(code)
            if data is not None:
                results[code] = data
        return results
    
    def get_all_stocks_daily_data(self):
        """使用多线程获取所有股票的日度数据"""
        if self.stock_list is None:
            self.get_stock_list()
        
        all_data = {}
        stock_codes = self.stock_list['code'].tolist()
        temp_files = []  # 用于记录临时文件
        
        # 将股票列表分成多个批次
        batch_size = 50  # 每批处理50只股票
        batches = [stock_codes[i:i + batch_size] for i in range(0, len(stock_codes), batch_size)]
        
        try:
            # 使用多线程处理
            with ThreadPoolExecutor(max_workers=5) as executor:
                future_to_batch = {executor.submit(self.process_stock_batch, batch): batch 
                                 for batch in batches}
                
                # 使用tqdm显示进度
                with tqdm(total=len(batches), desc="处理批次") as pbar:
                    for future in as_completed(future_to_batch):
                        batch_results = future.result()
                        all_data.update(batch_results)
                        pbar.update(1)
                        
                        # 每完成一批次就保存一次
                        temp_file = f'daily_data_batch_{len(all_data)}.pkl'
                        self.save_batch_data(all_data, temp_file)
                        temp_files.append(temp_file)
            
            # 保存最终数据
            final_filename = 'daily_data_final.pkl'
            self.save_data(all_data, final_filename)
            
            # 清理临时文件
            self.cleanup_temp_files(temp_files)
            
            return all_data
            
        except Exception as e:
            print(f"处理数据时发生错误: {e}")
            return None
    
    def save_batch_data(self, data, filename):
        """分批保存数据"""
        if not os.path.exists(self.config.DATA_PATH):
            os.makedirs(self.config.DATA_PATH)
            
        filepath = os.path.join(self.config.DATA_PATH, filename)
        pd.to_pickle(data, filepath)
        print(f"批次数据已保存到: {filepath}")

    def save_data(self, data, filename):
        """保存数据到本地"""
        if not os.path.exists(self.config.DATA_PATH):
            os.makedirs(self.config.DATA_PATH)
            
        filepath = os.path.join(self.config.DATA_PATH, filename)
        data.to_pickle(filepath)
        print(f"数据已保存到: {filepath}")

    def cleanup_temp_files(self, temp_files):
        """清理临时文件"""
        for filename in temp_files:
            try:
                filepath = os.path.join(self.config.DATA_PATH, filename)
                if os.path.exists(filepath):
                    os.remove(filepath)
                    print(f"已删除临时文件: {filename}")
            except Exception as e:
                print(f"删除临时文件 {filename} 失败: {e}")

    def get_trading_dates(self):
        """获取交易日历"""
        try:
            metadata_date = self._load_last_trade_date_from_metadata()
            if metadata_date:
                return [metadata_date]

            if ak is None:
                raise ImportError("akshare 未安装，无法获取交易日历")

            trading_dates = ak.tool_trade_date_hist_sina()
            if trading_dates is not None and not trading_dates.empty:
                trading_dates['trade_date'] = pd.to_datetime(trading_dates['trade_date'])
                return trading_dates['trade_date'].tolist()
            return None
        except Exception as e:
            print(f"获取交易日历失败: {e}")
            return None

    def get_last_valid_trading_date(self):
        """获取最后一个有效交易日"""
        try:
            metadata_date = self._load_last_trade_date_from_metadata()
            if metadata_date:
                return metadata_date

            latest_from_processed = self._find_latest_from_processed()
            if latest_from_processed:
                return latest_from_processed

            trading_dates = self.get_trading_dates()
            if trading_dates:
                current_date = datetime.now()
                valid_dates = [d for d in trading_dates if d <= current_date]
                if valid_dates:
                    return max(valid_dates)
            return None
        except Exception as e:
            print(f"获取最后交易日失败: {e}")
            return None

    def get_daily_data_backup(self, stock_code):
        """备用数据源获取数据"""
        try:
            # 这里可以添加其他数据源的实现
            # 例如 baostock 或其他
            pass
        except Exception as e:
            print(f"备用数据源获取失败: {e}")
            return None

    def get_trading_calendar(self):
        """获取交易日历"""
        return self.get_trading_dates()
        
    def print_warning_stats(self):
        """打印警告统计信息"""
        self.logger.info("\n数据获取统计:")
        self.logger.info(f"数据不完整: {self.warning_stats['incomplete_data']} 只股票")
        self.logger.info(f"数据不是最新: {self.warning_stats['outdated_data']} 只股票")
        self.logger.info(f"包含未来日期: {self.warning_stats['future_date']} 只股票")
        if self.warning_stats['error_stocks']:
            self.logger.info(f"获取失败: {len(self.warning_stats['error_stocks'])} 只股票")
            
        # 重置统计信息
        self.warning_stats = {
            'incomplete_data': 0,
            'outdated_data': 0,
            'future_date': 0,
            'error_stocks': []
        } 

    def _load_last_trade_date_from_metadata(self) -> Optional[pd.Timestamp]:
        """从 Tushare metadata 中获取最近交易日，避免依赖 AkShare。"""
        try:
            candidates = [
                Path(self.config.BASE_DIR).parent / "data" / "market_data" / "metadata.json",
                Path(self.config.DATA_PATH).parent / "market_data" / "metadata.json",
            ]
            for path in candidates:
                if not path.exists():
                    continue
                import json
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                trade_date = (
                    data.get("daily_summary", {}) or {}
                ).get("last_trade_date")
                if trade_date:
                    return pd.to_datetime(trade_date)
        except Exception as e:
            self.logger.debug("读取 metadata.json 失败: %s", e)
        return None

    def _find_latest_from_processed(self) -> Optional[pd.Timestamp]:
        """扫描 processed 数据获取最新交易日（采样若干文件以控时）。"""
        processed_dir = Path(self.config.DATA_PATH) / "processed"
        if not processed_dir.exists():
            return None

        latest: Optional[pd.Timestamp] = None
        sampled = 0
        for pkl_file in processed_dir.glob("*_daily.pkl"):
            sampled += 1
            if sampled > 20:
                break
            try:
                df = pd.read_pickle(pkl_file)
                if df is None or df.empty:
                    continue
                if not isinstance(df.index, pd.DatetimeIndex):
                    df.index = pd.to_datetime(df.index, errors="coerce")
                    df = df[~df.index.isna()]
                if df.empty:
                    continue
                max_date = df.index.max()
                if latest is None or max_date > latest:
                    latest = max_date
            except Exception as e:
                self.logger.debug("读取 %s 失败: %s", pkl_file, e)
        return latest
