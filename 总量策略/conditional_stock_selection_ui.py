import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime
import traceback
import concurrent.futures
import functools
import json # Added for config
import hashlib # Added for caching
import threading
import queue
import time

# 兼容 numpy 2.x pickle 在 numpy 1.x 环境下的加载
from utils.numpy_pickle_compat import install_numpy_pickle_compat

install_numpy_pickle_compat()

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QLabel,
    QLineEdit, QComboBox, QPushButton, QTextEdit, QGroupBox, QWidget,
    QTableWidget, QTableWidgetItem, QMessageBox, QSplitter, QCheckBox,
    QListWidget, QListWidgetItem, QProgressDialog, QFileDialog, QGridLayout, QDialog,
    QDateEdit, QHeaderView, QTabWidget, QProgressBar
)
from PyQt6.QtCore import Qt, QDate, pyqtSignal, QTimer, QProcess, QProcessEnvironment
from PyQt6.QtGui import QColor, QClipboard, QTextCursor
from ui_scaling import apply_screen_scaling

# Add AI analysis imports
try:
    from cozepy import COZE_CN_BASE_URL, Coze, TokenAuth, Message, ChatEventType, CozeAPIError
    coze_available = True
except ImportError:
    coze_available = False
    print("警告: 无法导入 cozepy 库。AI分析功能将不可用。请安装: pip install cozepy")

# Attempt to import TechnicalIndicators from utils
try:
    from utils.technical_indicators import TechnicalIndicators
    technical_indicators_available = True
except ImportError:
    technical_indicators_available = False
    # Define a dummy TechnicalIndicators class if not available
    class TechnicalIndicators:
        @staticmethod
        def calculate_all(data):
            # Return data with a few sample indicator columns if real class is not found
            logger.warning("Fallback TechnicalIndicators: calculate_all returning basic data with placeholder indicators.")
            data_copy = data.copy()
            if not data_copy.empty:
                data_copy['MA5_fallback'] = np.nan
                data_copy['ADX_fallback'] = np.nan
            return data_copy

# Try to import from multi_stock_backtest_ui
try:
    from .multi_stock_backtest_ui import (
        BacktestSystem as OriginalBacktestSystem, # Import original under an alias
        NumericTableItem,
        # _parse_single_condition, # Removed import attempt
        logger as multi_logger
    )
    # Check if the original BacktestSystem needs to be wrapped or replaced
    # For now, we will define our own BacktestSystem that uses the new TechnicalIndicators
    multi_stock_ui_components_available = True
except ImportError:
    try:
        from multi_stock_backtest_ui import (
            BacktestSystem as OriginalBacktestSystem,
            NumericTableItem,
            # _parse_single_condition, # Removed import attempt
            logger as multi_logger
        )
        multi_stock_ui_components_available = True
    except ImportError:
        multi_stock_ui_components_available = False
        multi_logger = logging.getLogger("conditional_selection_fallback_multi_ui")
        multi_logger.warning("Failed to import components from multi_stock_backtest_ui. Using full placeholders.")
        # Placeholders for NumericTableItem and _parse_single_condition if not imported
        class NumericTableItem(QTableWidgetItem):
            def __init__(self, value, display_text=None):
                super().__init__(display_text if display_text is not None else str(value))
                self.value = value
            def __lt__(self, other): return self.value < other.value

        # _parse_single_condition placeholder is no longer needed here as we define a helper below

# --- Helper function for parsing conditions ---
def _parse_single_condition_helper(condition_text):
    """解析单一条件文本，返回 (indicator1, condition_op, indicator2, use_value, value)
       Adapted from MultiStockBacktestUI._parse_single_condition.
    """
    condition_text = condition_text.strip()
    parts = condition_text.split()

    # Basic check for at least 3 parts: Indicator1, Operator, Value/Indicator2
    if len(parts) < 3:
        # Handle simplified conditions like "Indicator1 增加" or "Indicator1 减少" if needed
        # For now, this UI focuses on comparison operators that need 3 parts.
        # Example: "MA5 增加" -> parts = ["MA5", "增加"]
        if len(parts) == 2 and parts[1] in ["增加", "减少"]:
             # This UI's condition dialog doesn't easily support "增加"/"减少" yet.
             # If it were to be supported, it would be parsed here.
             # For now, let's consider it an error for this UI's typical usage.
             logger.warning(f"Simplified condition '{condition_text}' (like '增加') not fully supported by current dialog, but parsing attempt made.")
             # return parts[0], parts[1], "", False, 0 # If we were to support it
        logger.error(f"Condition string '{condition_text}' has too few parts. Expected format: 'Indicator1 Operator Value/Indicator2'.")
        return "", "", "", False, 0 # Invalid format

    indicator1 = parts[0]
    condition_op = parts[1]
    indicator2_or_value_str = " ".join(parts[2:]) # Join remaining parts for value/indicator2

    # Check if indicator2_or_value_str is a number
    try:
        value = float(indicator2_or_value_str)
        # It's a numeric value
        return indicator1, condition_op, "", True, value
    except ValueError:
        # Not a number, so it's indicator2
        # Ensure it's not empty if it was meant to be an indicator
        if not indicator2_or_value_str.strip():
            logger.error(f"Condition '{condition_text}': Parsed as using Indicator2, but Indicator2 string is empty.")
            return "", "", "", False, 0
        return indicator1, condition_op, indicator2_or_value_str, False, 0
# --- End Helper Function ---

# Define a new BacktestSystem or use a placeholder that integrates TechnicalIndicators
class BacktestSystem:
    def __init__(self, data_dir=None):
        if data_dir is None:
            # 动态计算默认路径，相对于脚本位置
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.data_dir = os.path.join(script_dir, "data")
        else:
            self.data_dir = data_dir
        self.processed_data_path = os.path.join(self.data_dir, "processed") # Path for .pkl files
        logger.info(f"BacktestSystem initialized. Data source for .pkl files: {self.processed_data_path}")
        self.stock_list = self._load_stock_list()
        self.available_indicators = self._get_available_indicators_list()
        
        # 添加财务指标数据路径
        # BUG修复：使用传入的 data_dir 构建路径，而不是重新计算
        self.financial_indicators_path = os.path.join(self.data_dir, "financial_indicators")
        logger.info(f"[FIXED] 使用基于 data_dir 的财务指标路径: {self.financial_indicators_path}")
        
        # 添加财务数据缓存
        self.financial_cache = {}  # 缓存字典，key: stock_code, value: DataFrame
        
        # 验证财务指标路径是否存在
        if os.path.exists(self.financial_indicators_path):
            pkl_files = len([f for f in os.listdir(self.financial_indicators_path) if f.endswith('.pkl')])
            logger.debug(f"[OK] 财务指标路径存在: {self.financial_indicators_path}, 包含{pkl_files}个pkl文件")
        else:
            logger.warning(f"[ERROR] 财务指标路径不存在: {self.financial_indicators_path}")
            logger.warning(f"[ERROR] 这将导致财务评分显示-99999，请检查DATA文件夹结构")
            
            # 添加详细的路径调试信息
            script_dir = os.path.dirname(os.path.abspath(__file__))
            logger.warning(f"[DEBUG] 当前脚本目录: {script_dir}")
            logger.warning(f"[DEBUG] 配置的数据目录: {self.data_dir}")
            logger.warning(f"[DEBUG] DATA目录是否存在: {os.path.exists(self.data_dir)}")
            
            if os.path.exists(self.data_dir):
                data_subdirs = [d for d in os.listdir(self.data_dir) if os.path.isdir(os.path.join(self.data_dir, d))]
                logger.warning(f"[DEBUG] DATA目录下的子目录: {data_subdirs}")
            
            # 检查可能的备用路径
            possible_financial_paths = [
                os.path.join(script_dir, "data", "financial"),
                os.path.join(script_dir, "DATA", "financial"),
                os.path.join(self.data_dir, "financial"),
                os.path.join(os.path.dirname(script_dir), "data", "financial")
            ]
            
            logger.warning("[DEBUG] 检查可能的财务数据路径:")
            for path in possible_financial_paths:
                exists = os.path.exists(path)
                logger.warning(f"[DEBUG]   {path}: {'存在' if exists else '不存在'}")
                if exists:
                    try:
                        files = [f for f in os.listdir(path) if f.endswith('.pkl')]
                        logger.warning(f"[DEBUG]     包含{len(files)}个pkl文件")
                        if files:
                            logger.warning(f"[DEBUG]     示例文件: {files[:3]}")
                    except Exception as e:
                        logger.warning(f"[DEBUG]     读取目录失败: {e}")

    def _load_stock_list(self):
        """Loads stock list by scanning for .pkl files in the processed_data_path."""
        if not os.path.isdir(self.processed_data_path):
            logger.warning(f"Processed data directory not found: {self.processed_data_path}. Cannot load stock list.")
            # Attempt to use OriginalBacktestSystem as a fallback if directory structure differs
            if multi_stock_ui_components_available and OriginalBacktestSystem:
                try:
                    original_bs = OriginalBacktestSystem() # Assuming OriginalBacktestSystem might not take data_dir
                    if hasattr(original_bs, 'stock_list') and original_bs.stock_list:
                        logger.debug(f"Loaded stock list from OriginalBacktestSystem as fallback: {len(original_bs.stock_list)} stocks.")
                        return original_bs.stock_list
                except Exception as e_orig_bs:
                    logger.warning(f"Could not use OriginalBacktestSystem for stock list fallback: {e_orig_bs}")
            return []
        try:
            # Files are expected to be like: STOCKCODE_daily.pkl
            files = [f.replace("_daily.pkl", "") 
                     for f in os.listdir(self.processed_data_path) 
                     if f.endswith("_daily.pkl") and not f.startswith('.')]
            if files:
                logger.debug(f"Loaded {len(files)} stocks from directory: {self.processed_data_path}")
                return sorted(files)
            else:
                logger.warning(f"No '_daily.pkl' files found in {self.processed_data_path}.")
                return []
        except Exception as e:
            logger.error(f"Error loading stock list from {self.processed_data_path}: {e}", exc_info=True)
            return []

    def _get_available_indicators_list(self):
        if not technical_indicators_available:
            logger.warning("TechnicalIndicators类不可用。使用备用指标列表。")
            return ["MA5_fallback", "ADX_fallback", "STOCK_NATURE", "NATURE_RATIO", "收盘", "开盘", "最高", "最低", "成交量"]

        try:
            # 不实际计算指标，而是直接返回常用指标列表
            # 这样可以避免在初始化时运行耗时的TechnicalIndicators.calculate_all计算
            basic_indicators = [
                # 启动突破策略新高次数 - 重要指标，放在最前面
                "启动突破策略新高次数",
                
                # 重要评分指标
                "财务评分",  # 季度更新，需特殊处理
                "技术评分",  # 对应TECHNICAL_SCORE
                "股性",      # 对应STOCK_NATURE
                
                # 基础价格和交易量数据
                "收盘", "开盘", "最高", "最低", "成交量", "成交额", "AMOUNT_RANK",
                
                # 移动平均线
                "MA5", "MA6", "MA7", "MA14", "MA20", "MA30", "MA34", "MA60", "MA120", "MA200",
                
                # ADX相关指标
                "ADX", "DMP", "DMN", "ATR", "ADX_CHANGE", 
                
                # 趋势和动量指标
                "STDBIAS", "BASICTREND", "AO",
                
                # 股性指标
                "STOCK_NATURE", "NATURE_RATIO",
                
                # 动量止损相关
                "MOMENTUM_STOP", "MOMENTUM_UPPER",
                
                # 突破指标
                "BREAKTHROUGH_SIGNAL", "BREAKTHROUGH_MOMENTUM_STOP",
                
                # 新高和回撤指标
                "NEW_HIGH_250", "HIGH_250_PULLBACK", "NEW_HIGH_200",
                "PULLBACK_250", "HIGH250",
                
                # 启动和目标点位
                "TARGET_PRICE", "MA30_RATIO", "回踩MA30",
                
                # 买入信号
                "趋势动量回踩", 
                
                # 大趋势短踩买点
                "BIG_TREND_SHORT_STEP_BUY",
                
                # 启动突破信号系列
                "首次突破信号", "二次突破信号", "启动突破信号",
                "TWO_BREAKOUTS_WAITING", "BREAKTHROUGH_COUNT", "SECOND_HIGH",
                
                # 33信号
                "33信号", "33条件预选",
                
                # 策略信号相关
                "策略信号", "策略持续时间",
                
                # 启动突破+MA30策略指标
                "启动突破策略信号", "启动突破策略持有时间", "启动突破策略收益率",
                
                # 第三次创新高策略指标
                "第三次创新高_突破计数", "第三次创新高_首次高点", "第三次创新高_二次高点",
                "第三次创新高_前高价格", "第三次创新高_历史最高", "第三次创新高_等待状态",
                "第三次创新高_买入信号", "第三次创新高_计划价格", "第三次创新高_实际价格",
                "第三次创新高_重置信号", "第三次创新高_持有时间", "第三次创新高_收益率",
                "第三次创新高_减半信号", "第三次创新高_清仓信号", "第三次创新高_仓位状态",
                "第三次创新高_新高次数",
                
                # 未来涨跌幅
                "FUTURE_MAX_GAIN", # 60日
                "FUTURE_MAX_GAIN_20D",
                "FUTURE_MAX_LOSS_20D",
                "FUTURE_GAIN_20D"
            ]
            logger.debug(f"BacktestSystem: 使用预定义指标列表，共 {len(basic_indicators)} 个指标。")
            return basic_indicators
        except Exception as e:
            logger.error(f"BacktestSystem: 加载预定义指标列表失败: {e}. 使用基础指标列表作为后备。", exc_info=True)
            return ["MA5", "MA10", "ADX", "DMP", "DMN", "ATR", "BASICTREND", "STOCK_NATURE", "NATURE_RATIO", "收盘", "开盘", "最高", "最低", "成交量"] # Basic fallback

    def load_stock_data(self, stock_code):
        """Loads stock data from a .pkl file in the processed_data_path."""
        file_name = f"{stock_code}_daily.pkl"
        file_path = os.path.join(self.processed_data_path, file_name)

        if not os.path.exists(file_path):
            logger.warning(f"BacktestSystem: Data file not found for stock {stock_code} at {file_path}.")
            # Fallback: Try common .csv locations if .pkl not found (optional, can be removed if only .pkl is used)
            # This part can be removed if you are certain that only .pkl files from 'processed' will be used.
            csv_file_path_day = os.path.join(self.data_dir, "day", f"{stock_code}.csv")
            csv_file_path_daily = os.path.join(self.data_dir, "daily_data", f"{stock_code}.csv")
            if os.path.exists(csv_file_path_day):
                logger.info(f"Falling back to CSV: {csv_file_path_day}")
                file_path = csv_file_path_day
            elif os.path.exists(csv_file_path_daily):
                logger.info(f"Falling back to CSV: {csv_file_path_daily}")
                file_path = csv_file_path_daily
            else:
                return pd.DataFrame()
        
        try:
            if file_path.endswith(".pkl"):
                # Using pandas to read pickle directly, assuming it handles DataFrame objects
                data = pd.read_pickle(file_path)
                logger.debug(f"Successfully loaded PKL data for {stock_code} from {file_path}. Shape: {data.shape}")
            elif file_path.endswith(".csv"):
                 # CSV loading logic (kept for fallback, can be simplified if only .pkl)
                data = pd.read_csv(file_path)
                if 'date' in data.columns: data['date'] = pd.to_datetime(data['date']); data = data.set_index('date')
                elif '日期' in data.columns: data['日期'] = pd.to_datetime(data['日期']); data = data.set_index('日期')
                else: data = pd.read_csv(file_path, index_col=0, parse_dates=True)
                logger.debug(f"Successfully loaded CSV data for {stock_code} from {file_path}. Shape: {data.shape}")
            else:
                logger.error(f"Unsupported file type for {stock_code}: {file_path}")
                return pd.DataFrame()

            if not isinstance(data.index, pd.DatetimeIndex):
                try: data.index = pd.to_datetime(data.index)
                except: logger.error(f"Failed to convert index to DatetimeIndex for {stock_code}")
            
            rename_map = {'open': '开盘', 'high': '最高', 'low': '最低', 'close': '收盘', 'volume': '成交量', 'amount': '成交额'}
            data.rename(columns={k: v for k, v in rename_map.items() if k in data.columns}, inplace=True)
            for col in ['开盘', '最高', '最低', '收盘', '成交量']: # Ensure OHLCV
                if col not in data.columns: data[col] = np.nan

            # 统一市值字段口径：
            # - TuShare daily_basic: total_mv / circ_mv 单位为“万元”
            # - 系统内 UI/指标默认将“总市值/流通市值”视为“元”
            # 因此这里优先保留已有“总市值/流通市值”，缺失时用 total_mv/circ_mv 转换补齐。
            if '总市值' not in data.columns:
                data['总市值'] = np.nan
            if '流通市值' not in data.columns:
                data['流通市值'] = np.nan
            # 确保为数值列，避免 combine_first 触发 dtype 相关警告
            data['总市值'] = pd.to_numeric(data['总市值'], errors='coerce')
            data['流通市值'] = pd.to_numeric(data['流通市值'], errors='coerce')
            try:
                if 'total_mv' in data.columns:
                    total_mv_wan = pd.to_numeric(data['total_mv'], errors='coerce')
                    data['总市值'] = data['总市值'].combine_first(total_mv_wan * 10000.0)
                if 'circ_mv' in data.columns:
                    circ_mv_wan = pd.to_numeric(data['circ_mv'], errors='coerce')
                    data['流通市值'] = data['流通市值'].combine_first(circ_mv_wan * 10000.0)
            except Exception as e:
                logger.debug(f"补齐市值字段失败 {stock_code}: {e}")
            return data
        except Exception as e:
            logger.error(f"Error loading or processing data for {stock_code} from {file_path}: {e}", exc_info=True)
            return pd.DataFrame()

    def _calculate_indicators(self, data, indicators_to_calc=None):
        if data.empty:
            logger.warning("BacktestSystem: Input data for _calculate_indicators is empty.")
            return data
        if not technical_indicators_available:
            logger.warning("BacktestSystem: TechnicalIndicators class not available. Cannot calculate indicators.")
            # Return data, perhaps with empty columns for requested indicators
            data_copy = data.copy()
            if indicators_to_calc:
                for indicator in indicators_to_calc:
                    if indicator not in data_copy.columns:
                         data_copy[indicator] = np.nan
            return data_copy

        try:
            # Ensure data has DatetimeIndex
            if not isinstance(data.index, pd.DatetimeIndex):
                logger.warning("Data passed to _calculate_indicators does not have DatetimeIndex. Attempting conversion.")
                try:
                    data.index = pd.to_datetime(data.index) # Assuming index is date-like
                except Exception as e_idx:
                    logger.error(f"Failed to convert data index to DatetimeIndex in _calculate_indicators: {e_idx}")
                    return data # Or return data with NaNs for indicators

            # Try minimal on-demand calculation for lightweight indicators first
            if indicators_to_calc:
                try:
                    import re
                    result_df = data.copy()
                    handled = set()
                    # Simple MA on close price (中文列: 收盘 -> '����')
                    for ind in indicators_to_calc:
                        m = re.match(r'^MA(\d+)$', str(ind))
                        if m and ('����' in result_df.columns):
                            window = int(m.group(1))
                            # Only compute if column missing
                            if ind not in result_df.columns:
                                result_df[ind] = result_df['����'].rolling(window, min_periods=window).mean()
                            handled.add(ind)
                    # If all requested indicators are now present, return without heavy calc
                    if all(ind in result_df.columns for ind in indicators_to_calc):
                        logger.debug("BacktestSystem: satisfied requested indicators via lightweight path: %s", indicators_to_calc)
                        return result_df
                except Exception as _e_min:
                    logger.debug(f"BacktestSystem: minimal indicator path skipped due to: {_e_min}")

            # Fall back to full calculation if needed
            calculated_data = TechnicalIndicators.calculate_all(data.copy()) # Use .copy()

            # 保留市值列（避免 TechnicalIndicators.calculate_all 内部丢列导致 UI/条件选股取不到市值）
            for col in ['总市值', '流通市值']:
                if col not in data.columns:
                    continue
                base_series = pd.to_numeric(data[col], errors='coerce').reindex(calculated_data.index)
                if col in calculated_data.columns:
                    calc_series = pd.to_numeric(calculated_data[col], errors='coerce')
                    calculated_data[col] = calc_series.combine_first(base_series)
                else:
                    calculated_data[col] = base_series

            logger.debug(f"BacktestSystem: Indicators calculated via TechnicalIndicators.calculate_all. Output columns: {calculated_data.columns.tolist()[:10]}...")
            return calculated_data
        except Exception as e:
            logger.error(f"BacktestSystem: Error calling TechnicalIndicators.calculate_all: {e}", exc_info=True)
            return data # Return original data on error, or data with NaN columns
    
    def load_financial_score_for_date(self, stock_code, target_date, debug=False):
        """
        获取指定日期的有效财务评分 (使用缓存优化)
        """
        import pickle
        import pandas as pd
        import os
        
        # 检查缓存
        if stock_code not in self.financial_cache:
            file_path = os.path.join(self.financial_indicators_path, f'{stock_code}.pkl')
            
            if not os.path.exists(file_path):
                if debug:
                    print(f"[财务评分] 文件不存在: {file_path}")
                return "/"
            
            try:
                with open(file_path, 'rb') as f:
                    financial_data = pickle.load(f)
                
                if not isinstance(financial_data, pd.DataFrame):
                    if debug:
                        print(f"[财务评分] 文件内容不是DataFrame: {type(financial_data)}")
                    return "/"
                
                if 'ttm_financial_score_total' not in financial_data.columns:
                    if debug:
                        print(f"[财务评分] 缺少ttm_financial_score_total列")
                    return "/"
                
                # 缓存数据
                self.financial_cache[stock_code] = financial_data
                if debug:
                    print(f"[财务评分] 已缓存股票{stock_code}的财务数据")
                    
            except Exception as e:
                if debug:
                    print(f"[财务评分] 读取文件失败: {e}")
                return "/"
        
        # 从缓存获取数据
        financial_data = self.financial_cache[stock_code]
        
        # 日期对齐逻辑
        target_date_ts = pd.Timestamp(target_date)
        valid_dates = financial_data.index[financial_data.index <= target_date_ts]
        
        if len(valid_dates) == 0:
            if debug:
                print(f"[财务评分] 在{target_date_ts}之前没有财务数据")
            return "/"
        
        latest_financial_date = valid_dates[-1]
        financial_score = financial_data.loc[latest_financial_date, 'ttm_financial_score_total']
        
        if pd.isna(financial_score):
            if debug:
                print(f"[财务评分] 评分值为NaN")
            return "/"
        
        return int(financial_score)


# --- Process-level BacktestSystem singleton for worker processes ---
# Toggle to allow quick switch if needed
USE_POOL_INITIALIZER = True
# Progress UI throttle (update every N stocks)
PROGRESS_THROTTLE_N = 10

# Global instance initialized once per worker process
GLOBAL_BS = None

def _init_process_backtest_system(data_dir):
    """Initializer for ProcessPoolExecutor: create one BacktestSystem per process.
    This avoids per-task construction overhead (directory scans, listings).
    """
    import logging
    global GLOBAL_BS
    try:
        GLOBAL_BS = BacktestSystem(data_dir=data_dir)
        logging.getLogger("conditional_stock_selection").info(
            "[Init] Worker BacktestSystem initialized for data_dir=%s", data_dir
        )
    except Exception as e:
        # Do not raise to avoid killing the pool; fallback to lazy init in task
        logging.getLogger("conditional_stock_selection").error(
            "[Init] Failed to init worker BacktestSystem: %s", e, exc_info=True
        )

# Import MarketIndicators (if multi_stock_backtest_ui.py is from utils import)
try:
    from utils.market_indicators import MarketIndicators
except ImportError:
    # Use the multi_logger if it's defined from multi_stock_backtest_ui import
    logger_ref = multi_logger if 'multi_logger' in globals() and multi_logger.handlers else logging.getLogger("conditional_selection_market_ind_fallback")
    logger_ref.warning("Failed to import MarketIndicators from utils. Stock name/industry info will be limited.")
    class MarketIndicators: # Placeholder
        def __init__(self, data_dir="data"): pass
        def get_stock_name(self, stock_code): return ""
        def get_stock_industry(self, stock_code): return ""
        def load_industry_stocks(self): return pd.DataFrame(columns=['代码', '名称', '行业'])


# Configure logging
logger = logging.getLogger("conditional_stock_selection")
if not logger.handlers: # Configure only if not already configured (e.g., by multi_logger)
    if 'multi_logger' in globals() and multi_logger.handlers:
        logger = multi_logger # Use logger from multi_stock_backtest_ui if available
        logger.name = "conditional_stock_selection" # Rename for clarity
    else:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)

        log_file_path = "conditional_selection_log.txt"
        try:
            file_handler = logging.handlers.RotatingFileHandler(log_file_path, maxBytes=10485760, backupCount=3)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            logger.info(f"Logging to {log_file_path}")
        except Exception as e_log:
            logger.error(f"Failed to configure file logging to {log_file_path}: {e_log}")


# === Helper function for parallel stock selection ===
def _enrich_indicators_with_financial_score(indicators_at_date, stock_code, date, backtest_system, need_financial=True):
    """为指标数据添加财务评分（处理季度对齐）"""
    import pandas as pd
    import numpy as np
    
    # 将Series转换为字典
    indicators_at_date_dict = indicators_at_date.to_dict() if hasattr(indicators_at_date, 'to_dict') else dict(indicators_at_date)
    
    # 始终添加技术评分和股性的映射（这些已在内存中，无IO开销）
    indicators_at_date_dict['技术评分'] = indicators_at_date.get('TECHNICAL_SCORE', np.nan)
    indicators_at_date_dict['股性'] = indicators_at_date.get('STOCK_NATURE', np.nan)
    
    # 仅在需要时获取财务评分
    if need_financial:
        financial_score = indicators_at_date.get('FINANCIAL_SCORE', np.nan)
        if pd.isna(financial_score):
            financial_score = backtest_system.load_financial_score_for_date(stock_code, date)
        indicators_at_date_dict['财务评分'] = financial_score if financial_score != "/" else np.nan
    
    return pd.Series(indicators_at_date_dict)

def _get_financial_score_series(backtest_system, stock_code, align_index):
    """Return FINANCIAL_SCORE series aligned to given index using ffill.
    Uses backtest_system.financial_cache to avoid repeated IO.
    """
    import os
    import pickle
    import pandas as pd
    import numpy as np
    try:
        if stock_code not in backtest_system.financial_cache:
            file_path = os.path.join(backtest_system.financial_indicators_path, f"{stock_code}.pkl")
            if not os.path.exists(file_path):
                return pd.Series(index=align_index, dtype=float)
            with open(file_path, 'rb') as f:
                financial_data = pickle.load(f)
            if not isinstance(financial_data, pd.DataFrame):
                return pd.Series(index=align_index, dtype=float)
            backtest_system.financial_cache[stock_code] = financial_data

        financial_data = backtest_system.financial_cache.get(stock_code)
        if financial_data is None or 'ttm_financial_score_total' not in financial_data.columns:
            return pd.Series(index=align_index, dtype=float)

        s = financial_data['ttm_financial_score_total']
        # Ensure datetime index
        try:
            if not isinstance(s.index, pd.DatetimeIndex):
                s.index = pd.to_datetime(s.index)
        except Exception:
            pass

        # Align and ffill
        try:
            if not isinstance(align_index, pd.DatetimeIndex):
                align_index = pd.to_datetime(align_index)
            s_aligned = s.reindex(align_index, method='ffill')
            return s_aligned
        except Exception:
            return pd.Series(index=align_index, dtype=float)
    except Exception:
        return pd.Series(index=align_index, dtype=float)

def _check_single_condition(cond_detail, indicators_at_date, log_msg):
    """检查单个条件是否满足"""
    import pandas as pd
    import numpy as np
    
    indicator1_val = indicators_at_date.get(cond_detail['indicator1'])
    
    # 兼容不同的数据结构
    value2_or_indicator2_val = None
    use_value = cond_detail.get('use_value', not cond_detail.get('is_value2_indicator', True))
    
    if use_value:
        # 使用数值
        value2_or_indicator2_val = cond_detail.get('value', cond_detail.get('value2'))
    else:
        # 使用指标
        indicator2_name = cond_detail.get('indicator2', cond_detail.get('indicator2_or_value'))
        if indicator2_name:
            value2_or_indicator2_val = indicators_at_date.get(indicator2_name)

    if indicator1_val is None or value2_or_indicator2_val is None:
        return False
    
    # 处理财务评分的"/"值
    if indicator1_val == "/" or value2_or_indicator2_val == "/":
        return False

    if pd.isna(indicator1_val) or pd.isna(value2_or_indicator2_val):
        return False
    
    # 兼容不同的操作符字段名
    op = cond_detail.get('condition', cond_detail.get('operator'))
    
    try:
        v1 = float(indicator1_val)
        v2 = float(value2_or_indicator2_val)
    except (ValueError, TypeError):
        return False
    
    condition_met = False
    if op in ["大于", ">"]: condition_met = v1 > v2
    elif op in ["小于", "<"]: condition_met = v1 < v2
    elif op in ["等于", "="]: condition_met = v1 == v2
    elif op in ["大于等于", ">="]: condition_met = v1 >= v2
    elif op in ["小于等于", "<="]: condition_met = v1 <= v2
    else: condition_met = False
    
    return condition_met

def _process_single_stock_for_selection_task(params):
    """
    独立选股任务函数，用于并行处理。
    接收一个包含所有必要参数的字典。
    """
    # Imports needed within the parallel process
    import pandas as pd
    import numpy as np
    import traceback
    import sys
    
    stock_code = params['stock_code']
    
    # 简化的日志函数 - 隐藏详细的单股处理信息
    def log_msg(message):
        pass  # 不输出详细的处理信息，减少刷屏
    target_date_str = params.get('target_date_str')
    start_date_str = params['start_date_str']
    end_date_str = params['end_date_str']
    use_date_range = params['use_date_range']
    conditions_parsed = params['conditions_parsed']
    data_dir_param = params['data_dir'] # data_dir is now passed to BacktestSystem

    # 检查是否需要财务评分（性能优化）
    need_financial_score = any('财务评分' in str(cond.get('indicator1', '')) or '财务评分' in str(cond.get('indicator2', '')) 
                               for cond in conditions_parsed)

    try:
        # 預先拼接财务分数列（如需要），减少逐日读取
        if need_financial_score:
            try:
                fin_series = _get_financial_score_series(backtest_system_task, stock_code, all_indicators_df.index)
                if fin_series is not None and len(fin_series) > 0:
                    all_indicators_df['FINANCIAL_SCORE'] = fin_series
            except Exception:
                pass
        if use_date_range:
            log_msg(f"开始处理股票 {stock_code}, 时间段: {start_date_str} 到 {end_date_str}")
        else:
            log_msg(f"开始处理股票 {stock_code}, 日期: {target_date_str}")
        
        # Prefer process-level singleton to avoid repeated constructor overhead
        global GLOBAL_BS
        if GLOBAL_BS is None:
            try:
                GLOBAL_BS = BacktestSystem(data_dir=data_dir_param)
            except Exception:
                GLOBAL_BS = None
        backtest_system_task = GLOBAL_BS if GLOBAL_BS is not None else BacktestSystem(data_dir=data_dir_param)

        stock_data = backtest_system_task.load_stock_data(stock_code)
        if stock_data is None or stock_data.empty:
            log_msg(f"无法加载股票数据")
            return stock_code, {'met_conditions': False, 'reason': f"无法加载股票 {stock_code} 的数据"}

        log_msg(f"股票数据加载成功，行数: {len(stock_data)}")
        
        if use_date_range:
            start_date = pd.to_datetime(start_date_str)
            end_date = pd.to_datetime(end_date_str)
            log_msg(f"时间段: {start_date} 到 {end_date}")
            
            # 对于时间段筛选，我们需要检查整个时间段的数据
            data_for_indicators = stock_data[stock_data.index <= end_date]
        else:
            target_date = pd.to_datetime(target_date_str)
            log_msg(f"目标日期: {target_date}")
            data_for_indicators = stock_data[stock_data.index <= target_date]
        
        log_msg(f"过滤后的数据行数: {len(data_for_indicators)}")
        
        if data_for_indicators.empty:
            if use_date_range:
                log_msg(f"该时间段内无数据")
                return stock_code, {'met_conditions': False, 'reason': f"股票 {stock_code} 在 {start_date_str} 到 {end_date_str} 时间段内无数据"}
            else:
                log_msg(f"该日期前无数据")
                return stock_code, {'met_conditions': False, 'reason': f"股票 {stock_code} 在 {target_date_str} 或之前无数据"}

        # 获取所有需要的指标名称
        required_indicators_names = set()
        for cond in conditions_parsed:
            if cond['indicator1']: required_indicators_names.add(cond['indicator1'])
            # 兼容不同的字段名格式
            if 'indicator2' in cond and cond['indicator2'] and not cond.get('use_value', True): 
                required_indicators_names.add(cond['indicator2'])
            elif 'indicator2_or_value' in cond and cond.get('is_value2_indicator', False):
                required_indicators_names.add(cond['indicator2_or_value'])
        
        log_msg(f"需要的指标: {required_indicators_names}")
        
        # 检查数据中已有哪些列
        log_msg(f"现有的列: {data_for_indicators.columns.tolist()}")
        
        # 检查所需指标是否已存在于数据中
        missing_indicators = [ind for ind in required_indicators_names if ind not in data_for_indicators.columns]
        
        # 只有在缺少必要指标时才计算
        all_indicators_df = data_for_indicators.copy()
        if missing_indicators:
            try:
                # 只计算缺失的指标
                log_msg(f"缺少指标，需要计算: {missing_indicators}")
                all_indicators_df = backtest_system_task._calculate_indicators(data_for_indicators.copy(), missing_indicators)
                log_msg(f"指标计算完成，结果列: {all_indicators_df.columns.tolist()}")
            except Exception as e_calc:
                log_msg(f"计算指标出错: {e_calc}")
                traceback.print_exc(file=sys.stderr)
                return stock_code, {'met_conditions': False, 'reason': f"计算指标时出错: {e_calc}"}
        else:
            # 所有指标都已存在，无需计算
            log_msg("所有需要的指标已存在，无需计算")

        # 时间段模式和单日模式的不同处理
        if use_date_range:
            # 时间段模式：检查在时间段内的任意一天是否满足所有条件
            log_msg(f"时间段模式，检查从 {start_date_str} 到 {end_date_str} 的数据")
            
            # 获取时间段内的数据
            date_range_data = all_indicators_df[(all_indicators_df.index >= start_date) & 
                                               (all_indicators_df.index <= end_date)]
            
            if date_range_data.empty:
                log_msg(f"时间段内无数据")
                return stock_code, {'met_conditions': False, 'reason': f"股票 {stock_code} 在时间段 {start_date_str} 到 {end_date_str} 内无数据"}
            
            log_msg(f"时间段内数据行数: {len(date_range_data)}")
            
            # 检查每一天是否满足所有条件
            matched_dates = []
            for date_idx in date_range_data.index:
                indicators_at_date = date_range_data.loc[date_idx]
                
                # 添加财务评分和映射其他指标（仅在需要时）
                indicators_at_date = _enrich_indicators_with_financial_score(
                    indicators_at_date, stock_code, date_idx, backtest_system_task, need_financial_score
                )
                
                day_all_met = True
                
                for i, cond_detail in enumerate(conditions_parsed):
                    if not _check_single_condition(cond_detail, indicators_at_date, log_msg):
                        day_all_met = False
                        break
                
                if day_all_met:
                    matched_dates.append(date_idx)
                    log_msg(f"日期 {date_idx.strftime('%Y-%m-%d')} 满足所有条件")
            
            if not matched_dates:
                log_msg(f"时间段内没有日期满足所有条件")
                return stock_code, {'met_conditions': False, 'reason': f"股票 {stock_code} 在时间段内没有满足条件的日期"}
            
            # 使用第一个匹配的日期作为触发日期
            trigger_date = matched_dates[0]
            indicators_at_target_date = date_range_data.loc[trigger_date]
            log_msg(f"找到 {len(matched_dates)} 个满足条件的日期，使用首个触发日期: {trigger_date.strftime('%Y-%m-%d')}")
            
            # 在结果中保存触发日期
            trigger_date_str = trigger_date.strftime('%Y-%m-%d')
            
        else:
            # 单日模式：原有逻辑
            log_msg(f"结果数据索引范围: {all_indicators_df.index.min()} 到 {all_indicators_df.index.max()}")
            if target_date not in all_indicators_df.index:
                log_msg(f"目标日期不在结果数据中")
                # 尝试找到最近的可用日期
                available_dates = all_indicators_df.index[all_indicators_df.index <= target_date]
                if len(available_dates) > 0:
                    nearest_date = available_dates[-1]
                    log_msg(f"使用最近的可用日期: {nearest_date}")
                    indicators_at_target_date = all_indicators_df.loc[nearest_date]
                    # 添加财务评分和映射其他指标（仅在需要时）
                    indicators_at_target_date = _enrich_indicators_with_financial_score(
                        indicators_at_target_date, stock_code, nearest_date, backtest_system_task, need_financial_score
                    )
                    trigger_date_str = nearest_date.strftime('%Y-%m-%d')
                else:
                    log_msg(f"没有可用的较早日期")
                    return stock_code, {'met_conditions': False, 'reason': f"目标日期 {target_date_str} 不在指标数据中 (可能数据不足或日期非交易日)"}
            else:
                indicators_at_target_date = all_indicators_df.loc[target_date]
                # 添加财务评分和映射其他指标（仅在需要时）
                indicators_at_target_date = _enrich_indicators_with_financial_score(
                    indicators_at_target_date, stock_code, target_date, backtest_system_task, need_financial_score
                )
                trigger_date_str = target_date_str

            # 验证条件
            all_met = True
            for i, cond_detail in enumerate(conditions_parsed):
                log_msg(f"验证条件 {i+1}: {cond_detail['original_text']}")
                
                if not _check_single_condition(cond_detail, indicators_at_target_date, log_msg):
                    log_msg(f"条件 {i+1} 不满足")
                    all_met = False
                    break
                else:
                    log_msg(f"条件 {i+1} 满足")

        # 共同的结果处理逻辑
        if use_date_range:
            all_met = len(matched_dates) > 0
        
        if all_met:
            log_msg(f"所有条件都满足")
            # Fetch amount and calculate pct_change
            current_close = indicators_at_target_date.get('收盘', np.nan)
            amount_value = indicators_at_target_date.get('成交额', np.nan)
            total_market_value = indicators_at_target_date.get('总市值', np.nan)
            amount_rank = indicators_at_target_date.get('AMOUNT_RANK', np.nan)
            
            # 获取昨日AMOUNT_RANK数据
            yesterday_amount_rank = np.nan
            try:
                # 从 backtest_system_task 获取股票数据
                # duplicate load removed; reuse existing stock_data
                if stock_data is not None and not stock_data.empty:
                    # 获取前一个交易日的简单实现
                    def get_previous_trading_day(current_date, stock_data):
                        try:
                            current_dt = pd.to_datetime(current_date)
                            # 向前查找最近的交易日（最多查找7天）
                            for i in range(1, 8):
                                test_date = current_dt - pd.Timedelta(days=i)
                                if test_date in stock_data.index:
                                    return test_date
                            return None
                        except Exception:
                            return None
                    
                    previous_date = get_previous_trading_day(target_date, stock_data)
                    if previous_date is not None and previous_date in stock_data.index:
                        previous_data = stock_data.loc[previous_date]
                        yesterday_amount_rank = previous_data.get('AMOUNT_RANK', np.nan)
            except Exception as e:
                log_msg(f"获取昨日排名失败: {e}")
            
            # 调试信息：记录AMOUNT_RANK获取情况
            log_msg(f"调试排名获取 - 股票{stock_code}: AMOUNT_RANK={amount_rank}, 昨日排名={yesterday_amount_rank}, 成交额={amount_value}")
            
            pct_change_value = np.nan
            
            # 获取启动突破策略持有时间和ADX
            strategy_holding_time = indicators_at_target_date.get('启动突破策略持有时间', np.nan)
            adx_value = indicators_at_target_date.get('ADX', np.nan)
            
            # 获取第三次创新高策略相关指标
            third_high_holding_time = indicators_at_target_date.get('第三次创新高_持有时间', np.nan)
            third_high_breakthrough_count = indicators_at_target_date.get('第三次创新高_突破计数', np.nan)
            third_high_waiting_state = indicators_at_target_date.get('第三次创新高_等待状态', np.nan)
            
            # 获取未来60日最大涨幅
            future_60d_max_gain = indicators_at_target_date.get('FUTURE_MAX_GAIN', np.nan)

            # 获取未来20日相关涨跌幅
            future_20d_max_gain = indicators_at_target_date.get('FUTURE_MAX_GAIN_20D', np.nan)
            future_20d_max_loss = indicators_at_target_date.get('FUTURE_MAX_LOSS_20D', np.nan)
            future_20d_gain = indicators_at_target_date.get('FUTURE_GAIN_20D', np.nan)
            
            actual_date_of_data = indicators_at_target_date.name
            try:
                # Ensure all_indicators_df.index is sorted, which it should be from load_stock_data
                current_date_idx_list = all_indicators_df.index.get_indexer([actual_date_of_data])
                current_date_idx = -1
                if len(current_date_idx_list) > 0 and current_date_idx_list[0] != -1 :
                    current_date_idx = current_date_idx_list[0]

                if current_date_idx > 0:
                    previous_date = all_indicators_df.index[current_date_idx - 1]
                    previous_close = all_indicators_df.loc[previous_date, '收盘']
                    if pd.notna(current_close) and pd.notna(previous_close) and previous_close != 0:
                        pct_change_value = ((current_close - previous_close) / previous_close) * 100
                    log_msg(f"涨跌幅计算: 当前收盘 {current_close}, 前收盘 {previous_close}, 涨跌幅 {pct_change_value:.2f}%")
                else:
                    log_msg(f"无法确定前一交易日用于计算涨跌幅 (current_date_idx: {current_date_idx}).")
            except KeyError:
                log_msg(f"计算涨跌幅时，日期 {actual_date_of_data} 不在索引中。")
            except Exception as e_pct:
                log_msg(f"计算涨跌幅时发生错误: {e_pct}")

            # 获取5年涨幅累计天数
            growth_days_value = indicators_at_target_date.get('5年涨幅累计天数', np.nan)
            
            # 获取成交额MA5分位数
            volume_ma5_percentile = indicators_at_target_date.get('成交额MA5分位数', np.nan)
            
            # 获取股性赔率指标
            nature_ratio_value = indicators_at_target_date.get('NATURE_RATIO', np.nan)
            
            # 获取股性指标
            stock_nature_value = indicators_at_target_date.get('STOCK_NATURE', np.nan)
            
            # 获取技术评分
            technical_score = indicators_at_target_date.get('TECHNICAL_SCORE', np.nan)
            
            # 获取财务评分（基于触发日期）
            # 确保我们有正确的触发日期
            if use_date_range and 'trigger_date' in locals():
                financial_trigger_date = trigger_date
            elif 'trigger_date_str' in locals():
                financial_trigger_date = pd.to_datetime(trigger_date_str)
            elif use_date_range:
                # 时间段模式但没有trigger_date，使用end_date
                financial_trigger_date = pd.to_datetime(end_date_str)
            else:
                # 单日模式，使用target_date
                financial_trigger_date = pd.to_datetime(target_date_str)
                    
            # 增强的财务评分加载调试信息
            logger.debug(f"[DEBUG] 开始加载股票{stock_code}的财务评分，触发日期: {financial_trigger_date}")
            
            financial_score = backtest_system_task.load_financial_score_for_date(
                stock_code, 
                financial_trigger_date  # 使用触发日期来查找对应的财务评分
            )
            
            # 详细的返回值调试信息
            logger.debug(f"[DEBUG] 股票{stock_code}财务评分加载完成: {financial_score} (类型: {type(financial_score)})")
            
            if financial_score == "/" or financial_score is None:
                logger.warning(f"[INFO] 股票{stock_code}财务评分为无数据标记，将显示为'/'")
                financial_score = "/"  # 无数据标记
            else:
                logger.debug(f"[INFO] 股票{stock_code}财务评分有效: {financial_score}")
            
            return stock_code, {
                'met_conditions': True, 
                'reason': '符合所有条件',
                'amount': amount_value,
                'total_market_value': total_market_value,
                'amount_rank': amount_rank,
                'yesterday_amount_rank': yesterday_amount_rank,
                'pct_change': pct_change_value,
                'strategy_holding_time': strategy_holding_time,
                'adx': adx_value,
                'future_60d_max_gain': future_60d_max_gain,
                'future_20d_max_gain': future_20d_max_gain,
                'future_20d_max_loss': future_20d_max_loss,
                'future_20d_gain': future_20d_gain,
                '5年涨幅累计天数': growth_days_value,
                '成交额MA5分位数': volume_ma5_percentile,
                'NATURE_RATIO': nature_ratio_value,
                'STOCK_NATURE': stock_nature_value,
                'FINANCIAL_SCORE': financial_score,  # 新增
                'TECHNICAL_SCORE': technical_score,
                'trigger_date': trigger_date_str,
                'third_high_holding_time': third_high_holding_time,
                'third_high_breakthrough_count': third_high_breakthrough_count,
                'third_high_waiting_state': third_high_waiting_state
            }
        else:
            log_msg(f"至少一个条件不满足")
            return stock_code, {'met_conditions': False, 'reason': '未满足至少一个条件'}

    except Exception as e:
        tb_str = traceback.format_exc()
        log_msg(f"处理过程出错: {str(e)}")
        log_msg(tb_str)
        return stock_code, {'met_conditions': False, 'reason': f"并行任务出错: {str(e)}"}
# === End Helper function ===


# === ManageDefaultIndicatorsDialog class ===
class ManageDefaultIndicatorsDialog(QDialog):
    def __init__(self, all_indicators, current_defaults, parent=None):
        super().__init__(parent)
        self.setWindowTitle("管理默认显示指标")
        self.setMinimumSize(400, 500)
        # Ensure unique and sorted, handle potential None or non-iterable all_indicators
        if all_indicators is None:
            self.all_indicators = []
        else:
            try:
                self.all_indicators = sorted(list(set(all_indicators)))
            except TypeError: # Handles cases where all_indicators might not be iterable (e.g. if it's None)
                self.all_indicators = []
        
        self.current_defaults = set(current_defaults if current_defaults is not None else [])
        self.selected_defaults_on_exit = list(self.current_defaults) # Initialize with current

        layout = QVBoxLayout(self)

        description_label = QLabel("请勾选您希望作为默认显示的指标。\n这些指标将在添加条件时优先显示。")
        layout.addWidget(description_label)

        self.list_widget = QListWidget()
        if not self.all_indicators:
            # Handle case where no indicators are available
            no_indicators_label = QLabel("没有可用的指标。")
            no_indicators_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(no_indicators_label)
        else:
            for indicator in self.all_indicators:
                item = QListWidgetItem(indicator)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                if indicator in self.current_defaults:
                    item.setCheckState(Qt.CheckState.Checked)
                else:
                    item.setCheckState(Qt.CheckState.Unchecked)
                self.list_widget.addItem(item)
            layout.addWidget(self.list_widget)

        buttons_layout = QHBoxLayout()
        save_button = QPushButton("保存并关闭")
        save_button.clicked.connect(self._save_and_accept)
        cancel_button = QPushButton("取消")
        cancel_button.clicked.connect(self.reject)
        
        buttons_layout.addStretch()
        buttons_layout.addWidget(save_button)
        buttons_layout.addWidget(cancel_button)
        layout.addLayout(buttons_layout)

    def _save_and_accept(self):
        self.selected_defaults_on_exit = []
        if self.all_indicators: # Only process list_widget if indicators were populated
            for i in range(self.list_widget.count()):
                item = self.list_widget.item(i)
                if item.checkState() == Qt.CheckState.Checked:
                    self.selected_defaults_on_exit.append(item.text())
        self.accept()

    def get_selected_defaults(self):
        # Ensure unique and sorted list is returned
        return sorted(list(set(self.selected_defaults_on_exit)))


# === Stock Selection Dialog for AI Analysis ===
class StockSelectionDialog(QDialog):
    def __init__(self, stocks_list, parent=None):
        super().__init__(parent)
        self.setWindowTitle("选择要进行AI分析的股票")
        self.setMinimumSize(600, 500)
        self.stocks_list = stocks_list
        self.selected_stocks = []
        
        layout = QVBoxLayout(self)
        
        # 说明标签
        description_label = QLabel(f"请选择要进行AI分析的股票（共{len(stocks_list)}只）：")
        layout.addWidget(description_label)
        
        # 全选/全不选按钮
        select_buttons_layout = QHBoxLayout()
        select_all_btn = QPushButton("全选")
        select_all_btn.clicked.connect(self._select_all)
        deselect_all_btn = QPushButton("全不选")
        deselect_all_btn.clicked.connect(self._deselect_all)
        select_buttons_layout.addWidget(select_all_btn)
        select_buttons_layout.addWidget(deselect_all_btn)
        select_buttons_layout.addStretch()
        layout.addLayout(select_buttons_layout)
        
        # 股票列表（带复选框）
        self.stock_list_widget = QListWidget()
        for stock in stocks_list:
            item = QListWidgetItem(f"{stock['name']}({stock['code']}) - {stock['industry']}")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            item.setData(Qt.ItemDataRole.UserRole, stock)  # 存储股票数据
            self.stock_list_widget.addItem(item)
        layout.addWidget(self.stock_list_widget)
        
        # 统计信息
        self.stats_label = QLabel("已选择：0 只股票")
        layout.addWidget(self.stats_label)
        
        # 更新统计信息
        self.stock_list_widget.itemChanged.connect(self._update_stats)
        
        # 按钮
        buttons_layout = QHBoxLayout()
        ok_button = QPushButton("开始分析选中的股票")
        ok_button.clicked.connect(self._accept_selection)
        cancel_button = QPushButton("取消")
        cancel_button.clicked.connect(self.reject)
        
        buttons_layout.addStretch()
        buttons_layout.addWidget(ok_button)
        buttons_layout.addWidget(cancel_button)
        layout.addLayout(buttons_layout)
    
    def _select_all(self):
        """全选所有股票"""
        for i in range(self.stock_list_widget.count()):
            item = self.stock_list_widget.item(i)
            item.setCheckState(Qt.CheckState.Checked)
    
    def _deselect_all(self):
        """取消选择所有股票"""
        for i in range(self.stock_list_widget.count()):
            item = self.stock_list_widget.item(i)
            item.setCheckState(Qt.CheckState.Unchecked)
    
    def _update_stats(self):
        """更新选中股票的统计信息"""
        selected_count = 0
        for i in range(self.stock_list_widget.count()):
            item = self.stock_list_widget.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                selected_count += 1
        self.stats_label.setText(f"已选择：{selected_count} 只股票")
    
    def _accept_selection(self):
        """确认选择并返回选中的股票"""
        self.selected_stocks = []
        for i in range(self.stock_list_widget.count()):
            item = self.stock_list_widget.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                stock_data = item.data(Qt.ItemDataRole.UserRole)
                self.selected_stocks.append(stock_data)
        
        if not self.selected_stocks:
            QMessageBox.warning(self, "未选择股票", "请至少选择一只股票进行分析")
            return
        
        self.accept()
    
    def get_selected_stocks(self):
        """返回选中的股票列表"""
        return self.selected_stocks


class UpdateProgressDialog(QDialog):
    """更新进度对话框"""
    finished = pyqtSignal(bool, str)  # 信号：完成状态(成功/失败)，错误信息
    
    def __init__(self, parent=None, script_path=None, script_name=None):
        super().__init__(parent)
        self.script_path = script_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "daily_update.py")
        self.script_name = script_name or "总量策略更新"
        self.process = None
        self.success = False
        
        # 设置窗口标志，允许最小化和保持在最前面
        self.setWindowFlags(
            Qt.WindowType.Window |
            Qt.WindowType.WindowTitleHint |
            Qt.WindowType.WindowMinimizeButtonHint |
            Qt.WindowType.WindowCloseButtonHint
        )
        
        self.setup_ui()
        self.start_process()
        
    def setup_ui(self):
        """设置UI界面"""
        self.setWindowTitle(f"{self.script_name}进度")
        self.resize(600, 400)  # 更紧凑的尺寸
        
        # 创建布局
        layout = QVBoxLayout(self)
        
        # 添加进度提示标签
        self.status_label = QLabel(f"{self.script_name}正在运行...")
        layout.addWidget(self.status_label)
        
        # 添加文本显示区域
        self.output_text = QTextEdit()
        self.output_text.setReadOnly(True)
        layout.addWidget(self.output_text)
        
        # 添加按钮布局
        button_layout = QHBoxLayout()
        
        # 添加最小化按钮
        self.minimize_button = QPushButton("最小化")
        self.minimize_button.clicked.connect(self.showMinimized)
        button_layout.addWidget(self.minimize_button)
        
        # 添加空白占位
        button_layout.addStretch()
        
        # 添加取消按钮
        self.cancel_button = QPushButton("取消")
        self.cancel_button.clicked.connect(self.cancel_process)
        button_layout.addWidget(self.cancel_button)
        
        layout.addLayout(button_layout)
        
    def decode_output(self, data_bytes):
        """智能解码输出数据，尝试多种编码格式"""
        if not data_bytes:
            return ""
        
        # 尝试的编码格式列表（按优先级排序）
        encodings = ['utf-8', 'gbk', 'cp936', 'gb2312', 'latin1']
        
        for encoding in encodings:
            try:
                return data_bytes.decode(encoding)
            except UnicodeDecodeError:
                continue
        
        # 如果所有编码都失败，使用utf-8并忽略错误
        return data_bytes.decode('utf-8', errors='replace')
    
    def start_process(self):
        """启动进程"""
        self.process = QProcess()
        self.process.readyReadStandardOutput.connect(self.handle_stdout)
        self.process.readyReadStandardError.connect(self.handle_stderr)
        self.process.finished.connect(self.handle_finished)
        
        # 设置进程环境变量来统一编码
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUTF8", "1")
        self.process.setProcessEnvironment(env)
        
        # 启动进程
        self.process.start(sys.executable, [self.script_path])
    
    def handle_stdout(self):
        """处理标准输出"""
        data_bytes = self.process.readAllStandardOutput().data()
        data = self.decode_output(data_bytes)
        self.output_text.append(data)
        # 自动滚动到底部
        cursor = self.output_text.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.output_text.setTextCursor(cursor)
    
    def handle_stderr(self):
        """处理标准错误"""
        data_bytes = self.process.readAllStandardError().data()
        data = self.decode_output(data_bytes)
        # 使用红色显示错误信息
        self.output_text.append(f'<span style="color:red;">{data}</span>')
        # 自动滚动到底部
        cursor = self.output_text.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.output_text.setTextCursor(cursor)
    
    def handle_finished(self, exit_code, exit_status):
        """处理进程完成事件"""
        if exit_code == 0 and exit_status == QProcess.ExitStatus.NormalExit:
            self.status_label.setText(f"{self.script_name}已成功完成！")
            self.output_text.append(f'<span style="color:green;"><b>{self.script_name}已成功完成！</b></span>')
            self.success = True
            # 2秒后自动关闭
            QTimer.singleShot(2000, self.close)
        else:
            self.status_label.setText(f"{self.script_name}运行失败！")
            self.output_text.append(f'<span style="color:red;"><b>{self.script_name}运行失败！退出代码：{exit_code}</b></span>')
            # 修改取消按钮为关闭
            self.cancel_button.setText("关闭")
            self.cancel_button.clicked.disconnect()
            self.cancel_button.clicked.connect(self.close)
        
        # 发送信号
        self.finished.emit(self.success, self.output_text.toPlainText())
    
    def cancel_process(self):
        """取消进程"""
        if self.process and self.process.state() == QProcess.ProcessState.Running:
            reply = QMessageBox.question(
                self, 
                "确认取消", 
                "确定要取消当前运行的更新吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )
            
            if reply == QMessageBox.StandardButton.Yes:
                self.process.kill()
                self.status_label.setText("更新已取消")
                self.output_text.append('<span style="color:orange;"><b>用户已取消更新</b></span>')
                # 修改按钮为关闭
                self.cancel_button.setText("关闭")
                self.cancel_button.clicked.disconnect()
                self.cancel_button.clicked.connect(self.close)
        else:
            self.close()


class ConditionalStockSelectionUI(QMainWindow):
    progress_updated = pyqtSignal(int, int, str)
    CONFIG_FILE = "user_default_indicators_config.json" # Added for config

    def __init__(self, data_dir=None):
        super().__init__()
        sys.excepthook = self._handle_exception

        # 添加用户取消状态标志
        self.user_canceled = False
        self.is_manually_canceled = False # For more precise cancel tracking
        
        # 添加进度跟踪变量，避免进度信息刷屏
        self.last_progress_percentage = -1
        
        if data_dir is None:
            # 动态计算默认路径，相对于脚本位置
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.data_dir = os.path.join(script_dir, "data")
        else:
            self.data_dir = data_dir
        logger.info(f"UI using data directory: {os.path.abspath(self.data_dir)}")

        self.backtest_system = BacktestSystem(data_dir=self.data_dir)
        self.market_indicators = MarketIndicators(data_dir=self.data_dir)
        
        # 添加市场结构数据
        self.market_structure_data = None
        self._load_market_structure_data()

        self.available_stocks = self.backtest_system.stock_list 
        # Rename available_indicators to all_available_indicators for clarity
        # 保持原有顺序，不排序，以确保新高次数指标显示在第一位
        self.all_available_indicators = list(dict.fromkeys(self.backtest_system.available_indicators))
        self.user_default_indicators = []
        self._load_user_config() # Load user-defined default indicators
        
        logger.debug(f"UI initialized. Total available indicators: {len(self.all_available_indicators)}. User default indicators: {len(self.user_default_indicators)}.")

        # AI分析相关配置
        self._init_ai_config()

        self.stock_info_map = {}
        self.industry_list = set()
        try:
            industry_stocks_df = self.market_indicators.load_industry_stocks()
            if industry_stocks_df is not None and not industry_stocks_df.empty:
                for _, row in industry_stocks_df.iterrows():
                    code = str(row['代码']).strip() # Ensure code is string and stripped
                    name = str(row.get('名称', '')).strip()
                    industry = str(row.get('行业', '未知')).strip()
                    self.stock_info_map[code] = {'name': name, 'industry': industry}
                    if industry and industry != '未知':
                        self.industry_list.add(industry)
                self.industry_list = sorted(list(self.industry_list))
                logger.debug(f"成功加载 {len(self.stock_info_map)} 条股票信息, {len(self.industry_list)} 个行业")
            else:
                self._generate_default_stock_info()
        except Exception as e:
            logger.error(f"加载行业个股对应关系失败: {e}", exc_info=True)
            self._generate_default_stock_info()
            
        self.selected_stocks_from_run = []
        
        # 排序状态追踪
        self.column_sort_states = {}  # 每列的排序状态: 0=未排序, 1=升序, 2=降序
        self.last_sorted_column = -1  # 最后排序的列
        
        self.initUI()
        apply_screen_scaling(self, width_ratio=0.88, height_ratio=0.88, min_width=1360, min_height=860)
        logger.info("条件选股界面初始化完成")

    def _init_ai_config(self):
        """初始化AI分析相关配置"""
        # AI分析开关
        self.ai_analysis_enabled = coze_available
        
        # Token文件路径
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.token_file_path = os.path.join(script_dir, ".coze_token")
        except:
            self.token_file_path = os.path.join(os.getcwd(), ".coze_token")
        
        # 默认token：从环境变量 COZE_TOKEN 读取（勿硬编码，见 .coze_token.example）
        self.default_coze_token = os.environ.get("COZE_TOKEN", "")
        
        # 加载保存的token
        self.coze_token = self._load_token_from_file() or self.default_coze_token
        
        # Coze API配置
        self.coze_api_base = COZE_CN_BASE_URL if coze_available else None
        
        # 可用的AI分析模式
        self.available_ai_bots = {
            "个股研究": {
                "type": "single_bot",
                "name": "实时个股研究",
                "id": '7515959400147451939',
                "prompt_template": "{stock_name}{stock_code}"
            }
        }
        
        # 默认选择的AI模式
        self.selected_ai_bot_name = "个股研究"
        
        # AI分析队列
        self.ai_process_queue = queue.Queue()
        self.ai_processing_active = False
        
        # Token计数器锁
        self.ai_token_counter_lock = threading.Lock()
        self.current_ai_batch_total_tokens = 0


    def _load_market_structure_data(self):
        """加载市场结构数据，用于获取行业流动性排名和趋势成交额"""
        try:
            market_structure_file = os.path.join(self.data_dir, 'market_structure', 'daily_market_structure.pkl')
            if os.path.exists(market_structure_file):
                self.market_structure_data = pd.read_pickle(market_structure_file)
                if not self.market_structure_data.empty:
                    # 确保日期列是datetime类型
                    self.market_structure_data['date'] = pd.to_datetime(self.market_structure_data['date'])
                    logger.debug(f"成功加载市场结构数据，共 {len(self.market_structure_data)} 条记录，"
                               f"日期范围: {self.market_structure_data['date'].min().strftime('%Y-%m-%d')} 至 "
                               f"{self.market_structure_data['date'].max().strftime('%Y-%m-%d')}")
                else:
                    logger.warning("市场结构数据文件为空")
                    self.market_structure_data = None
            else:
                logger.warning(f"未找到市场结构数据文件: {market_structure_file}")
                self.market_structure_data = None
        except Exception as e:
            logger.error(f"加载市场结构数据时出错: {e}", exc_info=True)
            self.market_structure_data = None

    def _get_industry_trend_info(self, target_date_str, industry):
        """获取指定日期和行业的趋势流动性排名和趋势成交额"""
        if self.market_structure_data is None:
            return None, np.nan
            
        try:
            target_date = pd.to_datetime(target_date_str)
            
            # 查找目标日期的数据
            date_data = self.market_structure_data[self.market_structure_data['date'] == target_date]
            
            if date_data.empty:
                # 如果没有确切日期，尝试找最近的较早日期
                earlier_dates = self.market_structure_data[self.market_structure_data['date'] <= target_date]
                if not earlier_dates.empty:
                    date_data = earlier_dates.tail(1)
                else:
                    return None, np.nan
            
            # 获取当天的行业成交额数据
            row = date_data.iloc[0]
            industry_amounts = row.get('industry_amounts', {})
            
            if not isinstance(industry_amounts, dict) or not industry_amounts:
                return None, np.nan
            
            # 获取指定行业的成交额
            industry_amount = industry_amounts.get(industry, 0)
            
            # 计算流动性排名（按成交额降序排列）
            sorted_industries = sorted(industry_amounts.items(), key=lambda x: x[1], reverse=True)
            liquidity_rank = None
            
            for rank, (ind_name, amount) in enumerate(sorted_industries, 1):
                if ind_name == industry:
                    liquidity_rank = rank
                    break
            
            return liquidity_rank, industry_amount
            
        except Exception as e:
            logger.warning(f"获取行业趋势信息失败 {industry} @ {target_date_str}: {e}")
            return None, np.nan



    def _generate_default_stock_info(self):
        logger.warning("生成默认股票信息 (仅代码)。")
        # Ensure self.available_stocks is initialized before use
        stocks_for_default_info = self.available_stocks if hasattr(self, 'available_stocks') and self.available_stocks else []
        self.stock_info_map = {code: {'name': code, 'industry': '未知'} for code in stocks_for_default_info}
        self.industry_list = []

    def _handle_exception(self, exc_type, exc_value, exc_traceback):
        logger.error("未捕获的异常", exc_info=(exc_type, exc_value, exc_traceback))
        QMessageBox.critical(
            self,
            "错误",
            f"""发生未捕获错误: {exc_type.__name__}: {exc_value}

请检查日志 conditional_selection_log.txt 获取详细信息。"""
        )
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
    def _load_user_config(self):
        try:
            if os.path.exists(self.CONFIG_FILE):
                with open(self.CONFIG_FILE, 'r', encoding='utf-8') as f:
                    config_data = json.load(f)
                    loaded_defaults = config_data.get("default_indicators", [])
                    # Validate that loaded defaults are still in all_available_indicators
                    self.user_default_indicators = [
                        ind for ind in loaded_defaults if ind in self.all_available_indicators
                    ]
                    logger.debug(f"Loaded {len(self.user_default_indicators)} user default indicators from {self.CONFIG_FILE}")
            else:
                logger.info(f"Config file {self.CONFIG_FILE} not found. Using predefined defaults.")
                self._set_predefined_defaults()
        except Exception as e:
            logger.error(f"Error loading user config from {self.CONFIG_FILE}: {e}", exc_info=True)
            self._set_predefined_defaults()

    def _set_predefined_defaults(self):
        predefined = ["启动突破策略新高次数", "MA5", "MA10", "MA20", "MA30", "MA60", "收盘", "开盘", "最高", "最低", "成交量", "成交额", "AMOUNT_RANK", "ADX", "ATR", "RSI6", "RSI12", "DMP", "DMN", "33信号", "33条件预选", "策略信号", "策略持续时间", "启动突破策略信号", "启动突破策略持有时间", "启动突破策略收益率", "第三次创新高_买入信号", "第三次创新高_持有时间", "第三次创新高_收益率", "第三次创新高_突破计数", "第三次创新高_等待状态", "第三次创新高_新高次数", "BIG_TREND_SHORT_STEP_BUY"]
        # Ensure all_available_indicators is populated before trying to filter
        if hasattr(self, 'all_available_indicators') and self.all_available_indicators:
            self.user_default_indicators = [ind for ind in predefined if ind in self.all_available_indicators]
            # If still empty, and all_available_indicators is not, pick a few
            if not self.user_default_indicators and self.all_available_indicators:
                self.user_default_indicators = self.all_available_indicators[:min(len(self.all_available_indicators), 10)]
        else: # Fallback if all_available_indicators is not ready
            self.user_default_indicators = [] 
        logger.info(f"Set {len(self.user_default_indicators)} predefined default indicators.")

    def _save_user_config(self):
        try:
            config_data = {"default_indicators": self.user_default_indicators}
            with open(self.CONFIG_FILE, 'w', encoding='utf-8') as f:
                json.dump(config_data, f, ensure_ascii=False, indent=4)
            logger.info(f"Saved {len(self.user_default_indicators)} user default indicators to {self.CONFIG_FILE}")
        except Exception as e:
            logger.error(f"Error saving user config to {self.CONFIG_FILE}: {e}", exc_info=True)
            QMessageBox.warning(self, "保存配置失败", f"无法保存默认指标配置: {e}")
            
    def initUI(self):
        self.setWindowTitle('条件选股工具')
        main_layout = QHBoxLayout()
        central_widget = QWidget()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)
        
        # === 左侧面板 (条件配置 + AI配置 + MD管理) ===
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # 选股日期
        date_group = QGroupBox("选股日期")
        date_layout = QGridLayout(date_group)
        
        # 时间段选择开关
        self.use_date_range_cb = QCheckBox("启用时间段筛选")
        self.use_date_range_cb.setToolTip("开启后可以筛选某个时间段内符合条件的公司")
        self.use_date_range_cb.stateChanged.connect(self._toggle_date_range)
        date_layout.addWidget(self.use_date_range_cb, 0, 0, 1, 2)
        
        # 单日选择
        date_layout.addWidget(QLabel("选择日期:"), 1, 0)
        self.target_date_edit = QDateEdit(QDate.currentDate())
        self.target_date_edit.setCalendarPopup(True)
        self.target_date_edit.setDisplayFormat("yyyy-MM-dd")
        date_layout.addWidget(self.target_date_edit, 1, 1)
        
        # 时间段选择（默认隐藏）
        self.start_date_label = QLabel("开始日期:")
        self.start_date_label.setVisible(False)
        date_layout.addWidget(self.start_date_label, 2, 0)
        
        self.start_date_edit = QDateEdit(QDate.currentDate().addDays(-7))
        self.start_date_edit.setCalendarPopup(True)
        self.start_date_edit.setDisplayFormat("yyyy-MM-dd")
        self.start_date_edit.setVisible(False)
        date_layout.addWidget(self.start_date_edit, 2, 1)
        
        self.end_date_label = QLabel("结束日期:")
        self.end_date_label.setVisible(False)
        date_layout.addWidget(self.end_date_label, 3, 0)
        
        self.end_date_edit = QDateEdit(QDate.currentDate())
        self.end_date_edit.setCalendarPopup(True)
        self.end_date_edit.setDisplayFormat("yyyy-MM-dd")
        self.end_date_edit.setVisible(False)
        date_layout.addWidget(self.end_date_edit, 3, 1)
        
        left_layout.addWidget(date_group)
        
        # 选股条件
        cond_group = QGroupBox("选股条件")
        cond_layout = QVBoxLayout(cond_group)
        cond_layout.addWidget(QLabel("条件列表 (AND逻辑):"))
        self.conditions_list_widget = QListWidget()
        self.conditions_list_widget.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        cond_layout.addWidget(self.conditions_list_widget)
        
        cond_buttons_layout = QHBoxLayout()
        add_cond_btn = QPushButton("添加条件")
        add_cond_btn.clicked.connect(self._add_condition_dialog)
        remove_cond_btn = QPushButton("删除选中")
        remove_cond_btn.clicked.connect(self._remove_selected_conditions)
        clear_cond_btn = QPushButton("清空条件")
        clear_cond_btn.clicked.connect(self.conditions_list_widget.clear)
        
        manage_defaults_btn = QPushButton("管理默认指标")
        manage_defaults_btn.clicked.connect(self._open_manage_defaults_dialog)
        
        cond_buttons_layout.addWidget(add_cond_btn)
        cond_buttons_layout.addWidget(remove_cond_btn)
        cond_buttons_layout.addWidget(clear_cond_btn)
        cond_buttons_layout.addWidget(manage_defaults_btn)
        
        cond_layout.addLayout(cond_buttons_layout)
        left_layout.addWidget(cond_group)
        # 默认条件由 _set_default_conditions() 统一设置（见 init 尾部调用）
        
        # 快捷选股条件按钮组
        shortcut_group = QGroupBox("快捷选股条件")
        shortcut_layout = QHBoxLayout(shortcut_group)
        
        # 突破选股按钮
        breakthrough_btn = QPushButton("突破选股")
        breakthrough_btn.setToolTip("使用默认突破选股条件")
        breakthrough_btn.clicked.connect(self._set_breakthrough_conditions)
        shortcut_layout.addWidget(breakthrough_btn)
        
        # 等待三次新高按钮（原“第三次创新高选股”）
        third_high_btn = QPushButton("等待三次新高")
        third_high_btn.setToolTip("选择等待三次新高策略相关股票")
        third_high_btn.clicked.connect(self._set_third_high_conditions)
        shortcut_layout.addWidget(third_high_btn)
        
        # 回踩选股按钮
        pullback_btn = QPushButton("回踩选股")
        pullback_btn.setToolTip("回踩MA30>0 + 成交额大于200000000")
        pullback_btn.clicked.connect(self._set_pullback_conditions)
        shortcut_layout.addWidget(pullback_btn)
        
        # 短踩选股按钮
        short_step_btn = QPushButton("短踩选股")
        short_step_btn.setToolTip("短踩买点=1 + 成交额>4亿")
        short_step_btn.clicked.connect(self._set_short_step_conditions)
        shortcut_layout.addWidget(short_step_btn)
        
        # 策略对比选股按钮
        strategy_compare_btn = QPushButton("策略对比选股")
        strategy_compare_btn.setToolTip("同时运行3个策略并对比选股结果")
        strategy_compare_btn.clicked.connect(self._run_strategy_comparison)
        shortcut_layout.addWidget(strategy_compare_btn)
        
        left_layout.addWidget(shortcut_group)
        
        # 开始选股按钮
        run_button = QPushButton("开始选股")
        run_button.clicked.connect(self._run_stock_selection)
        left_layout.addWidget(run_button)
        
        # AI分析配置
        if self.ai_analysis_enabled:
            ai_group = QGroupBox("AI分析配置")
            ai_layout = QVBoxLayout(ai_group)
            
            # Token配置
            token_layout = QHBoxLayout()
            token_layout.addWidget(QLabel("Coze Token:"))
            self.ai_token_entry = QLineEdit()
            self.ai_token_entry.setEchoMode(QLineEdit.EchoMode.Password)
            self.ai_token_entry.setText(self.coze_token)
            token_layout.addWidget(self.ai_token_entry)
            
            save_token_btn = QPushButton("保存")
            save_token_btn.clicked.connect(self._save_ai_token)
            token_layout.addWidget(save_token_btn)
            ai_layout.addLayout(token_layout)
            
            # 保存目录
            save_dir_layout = QHBoxLayout()
            save_dir_layout.addWidget(QLabel("保存目录:"))
            self.ai_save_dir_entry = QLineEdit()
            self.ai_save_dir_entry.setText(os.path.join(self.data_dir, "ai_analysis"))
            save_dir_layout.addWidget(self.ai_save_dir_entry)
            
            browse_dir_btn = QPushButton("浏览")
            browse_dir_btn.clicked.connect(self._browse_ai_save_dir)
            save_dir_layout.addWidget(browse_dir_btn)
            ai_layout.addLayout(save_dir_layout)
            
            # 批量分析按钮
            self.batch_ai_btn = QPushButton("弹窗选择股票进行批量分析")
            self.batch_ai_btn.clicked.connect(self._run_batch_ai_analysis)
            self.batch_ai_btn.setEnabled(False)
            ai_layout.addWidget(self.batch_ai_btn)
            
            left_layout.addWidget(ai_group)
        
        # MD文档管理
        md_group = QGroupBox("AI分析结果管理")
        md_layout = QVBoxLayout(md_group)
        
        # MD工具栏
        md_toolbar_layout = QHBoxLayout()
        refresh_md_btn = QPushButton("刷新列表")
        refresh_md_btn.clicked.connect(self._load_md_files)
        md_toolbar_layout.addWidget(refresh_md_btn)
        
        open_md_folder_btn = QPushButton("打开文件夹")
        open_md_folder_btn.clicked.connect(self._open_md_folder)
        md_toolbar_layout.addWidget(open_md_folder_btn)
        
        integrate_md_btn = QPushButton("整合分析文件")
        integrate_md_btn.clicked.connect(self._integrate_analysis_files)
        md_toolbar_layout.addWidget(integrate_md_btn)
        
        md_layout.addLayout(md_toolbar_layout)
        
        # MD文件列表
        self.md_listbox = QListWidget()
        self.md_listbox.itemClicked.connect(self._on_md_file_selected)
        md_layout.addWidget(self.md_listbox)
        
        left_layout.addWidget(md_group)
        
        left_layout.addStretch(1)
        
        # === 右侧面板 (选股结果 + MD内容查看) ===
        right_splitter = QSplitter(Qt.Orientation.Vertical)
        
        # 选股结果 (上半部分)
        results_widget = QWidget()
        results_layout = QVBoxLayout(results_widget)
        
        results_group = QGroupBox("选股结果")
        results_group_layout = QVBoxLayout(results_group)
        
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(29)
        self.results_table.setHorizontalHeaderLabels(["选择", "操作", "代码", "名称", "客观评分", "财务评分", "技术评分", "行业", "触发日期", "成交额(亿)", "总市值(亿)", "MA5分位", "成交额排名", "股性", "股性赔率", "5年涨幅累计天数", "ADX", "涨跌幅(%)", "启动突破策略持有时间", "第三次创新高_持有时间", "第三次创新高_突破计数", "第三次创新高_等待状态", "未来60日最大涨幅(%)", "20日最大涨幅(%)", "20日最大跌幅(%)", "20日后涨幅(%)", "行业流动性排名", "行业趋势成交额(亿)", "AI分析"])
        self.results_table.setSortingEnabled(True)
        self.results_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        # Allow column reordering and save order when moved
        self.results_table.horizontalHeader().setSectionsMovable(True)
        self.results_table.horizontalHeader().sectionMoved.connect(self._save_column_order)
        self.results_table.horizontalHeader().sectionClicked.connect(
            lambda index: self._handle_table_sort(self.results_table, index)
        )
        # 添加双击事件：双击股票行自动查询
        self.results_table.cellDoubleClicked.connect(self._on_results_table_double_clicked)
        results_group_layout.addWidget(self.results_table)
        
        # 批量操作控件
        batch_controls_layout = QHBoxLayout()
        
        select_all_btn = QPushButton("全选")
        select_all_btn.clicked.connect(self._select_all_stocks)
        deselect_all_btn = QPushButton("取消全选")
        deselect_all_btn.clicked.connect(self._deselect_all_stocks)
        
        if self.ai_analysis_enabled:
            self.analyze_selected_btn = QPushButton("分析选中股票")
            self.analyze_selected_btn.clicked.connect(self._analyze_selected_stocks)
            self.analyze_selected_btn.setEnabled(False)
        
        export_button = QPushButton("导出结果")
        export_button.clicked.connect(self._export_results)
        
        # 自动更新总量策略控件
        self.auto_update_checkbox = QCheckBox("自动更新总量策略")
        self.auto_update_checkbox.setToolTip("开启后每20分钟自动运行一次总量策略更新")
        self.auto_update_checkbox.stateChanged.connect(self._toggle_auto_update)
        
        # 倒计时状态显示
        self.update_status_label = QLabel("未启用自动更新")
        self.update_status_label.setMinimumWidth(200)
        
        batch_controls_layout.addWidget(select_all_btn)
        batch_controls_layout.addWidget(deselect_all_btn)
        if self.ai_analysis_enabled:
            batch_controls_layout.addWidget(self.analyze_selected_btn)
        batch_controls_layout.addWidget(self.auto_update_checkbox)
        batch_controls_layout.addWidget(self.update_status_label)
        batch_controls_layout.addStretch()
        batch_controls_layout.addWidget(export_button)
        
        results_group_layout.addLayout(batch_controls_layout)
        results_layout.addWidget(results_group)
        
        right_splitter.addWidget(results_widget)
        
        # 行业分布统计 (中间部分)
        industry_stats_widget = QWidget()
        industry_stats_layout = QVBoxLayout(industry_stats_widget)
        
        industry_stats_group = QGroupBox("行业分布统计")
        industry_stats_group_layout = QVBoxLayout(industry_stats_group)
        
        # 行业统计表格
        self.industry_stats_table = QTableWidget()
        self.industry_stats_table.setColumnCount(3)
        self.industry_stats_table.setHorizontalHeaderLabels(["行业", "数量", "占比(%)"])
        self.industry_stats_table.setSortingEnabled(True)
        self.industry_stats_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.industry_stats_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        # 设置较小的高度
        self.industry_stats_table.setMaximumHeight(200)
        self.industry_stats_table.setMinimumHeight(150)
        
        industry_stats_group_layout.addWidget(self.industry_stats_table)
        industry_stats_layout.addWidget(industry_stats_group)
        
        right_splitter.addWidget(industry_stats_widget)
        
        # MD内容查看 (下半部分)
        md_content_widget = QWidget()
        md_content_layout = QVBoxLayout(md_content_widget)
        
        # MD内容显示标签
        self.md_content_label = QLabel("AI分析内容:")
        md_content_layout.addWidget(self.md_content_label)
        
        # MD内容文本区域
        self.md_content_text = QTextEdit()
        self.md_content_text.setReadOnly(True)
        md_content_layout.addWidget(self.md_content_text)
        
        right_splitter.addWidget(md_content_widget)
        right_splitter.setSizes([400, 180, 220])  # 设置初始比例：选股结果400, 行业统计180, AI分析220
        
        # 创建股票查询面板
        stock_query_panel = self._create_stock_query_panel()
        
        # 创建主分割器
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_splitter)
        splitter.addWidget(stock_query_panel)
        splitter.setSizes([350, 700, 350])  # 左侧350, 中间700, 右侧350
        main_layout.addWidget(splitter)
        
        # 进度对话框
        self.progress_dialog = QProgressDialog(self)
        self.progress_dialog.setWindowTitle("选股进度")
        self.progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self.progress_dialog.setMinimumDuration(1000)
        
        cancel_button = QPushButton("取消选股")
        self.progress_dialog.setCancelButton(cancel_button)
        cancel_button.clicked.connect(self._on_cancel_button_clicked)
        self.progress_dialog.close()
        
        self.progress_updated.connect(self._update_progress_dialog_slot)
        
        # 初始化自动更新定时器
        self.auto_update_timer = QTimer()
        self.auto_update_timer.timeout.connect(self._run_auto_strategy_update)
        self.auto_update_timer.setSingleShot(False)
        
        # 初始化倒计时显示定时器
        self.countdown_timer = QTimer()
        self.countdown_timer.timeout.connect(self._update_countdown_display)
        self.countdown_timer.setSingleShot(False)
        
        # 自动更新相关状态变量
        self.update_start_time = None
        self.is_updating = False
        self.countdown_seconds = 0
        self.is_first_update = True  # 标记是否为首次更新
        
        # 设置默认条件
        self._set_default_conditions()
        
        # 初始化MD文件列表
        self._load_md_files()

        # 加载并应用自定义列顺序
        self._load_and_apply_column_order()

    def _create_stock_query_panel(self):
        """创建股票指标查询面板"""
        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        
        # 标题
        title_label = QLabel("股票指标查询")
        title_label.setStyleSheet("font-weight: bold; font-size: 14px; color: #2E86C1;")
        panel_layout.addWidget(title_label)
        
        # 输入区域
        input_group = QGroupBox("查询设置")
        input_layout = QVBoxLayout(input_group)
        
        # 股票代码/名称输入
        input_row_layout = QHBoxLayout()
        input_row_layout.addWidget(QLabel("股票代码/名称:"))
        self.stock_query_input = QLineEdit()
        self.stock_query_input.setPlaceholderText("输入股票代码或名称...")
        self.stock_query_input.returnPressed.connect(self._query_single_stock)
        input_row_layout.addWidget(self.stock_query_input)
        
        # 查询按钮
        self.query_button = QPushButton("查询")
        self.query_button.clicked.connect(self._query_single_stock)
        input_row_layout.addWidget(self.query_button)
        
        input_layout.addLayout(input_row_layout)
        panel_layout.addWidget(input_group)
        
        # 指标显示区域
        indicators_group = QGroupBox("股票指标")
        indicators_layout = QVBoxLayout(indicators_group)
        
        # 指标表格
        self.indicators_table = QTableWidget()
        self.indicators_table.setColumnCount(2)
        self.indicators_table.setHorizontalHeaderLabels(["指标名称", "指标值"])
        self.indicators_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.indicators_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.indicators_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        
        indicators_layout.addWidget(self.indicators_table)
        panel_layout.addWidget(indicators_group)
        
        # 状态标签
        self.query_status_label = QLabel("请输入股票代码或名称进行查询")
        self.query_status_label.setStyleSheet("color: #666; font-size: 12px;")
        panel_layout.addWidget(self.query_status_label)
        
        panel_layout.addStretch()
        return panel

    def _query_single_stock(self):
        """查询单个股票的所有指标"""
        query_text = self.stock_query_input.text().strip()
        if not query_text:
            self.query_status_label.setText("请输入股票代码或名称")
            self.query_status_label.setStyleSheet("color: red; font-size: 12px;")
            return
            
        self.query_status_label.setText("正在查询...")
        self.query_status_label.setStyleSheet("color: blue; font-size: 12px;")
        self.query_button.setEnabled(False)
        
        try:
            # 查找股票
            stock_info = self._find_stock_by_input(query_text)
            if not stock_info:
                self.query_status_label.setText(f"未找到股票: {query_text}")
                self.query_status_label.setStyleSheet("color: red; font-size: 12px;")
                return
            
            # 加载指标数据
            indicators = self._load_single_stock_indicators(stock_info['code'])
            if indicators:
                self._update_indicators_table(indicators, stock_info)
                self.query_status_label.setText(f"查询完成: {stock_info['name']}({stock_info['code']})")
                self.query_status_label.setStyleSheet("color: green; font-size: 12px;")
            else:
                self.query_status_label.setText(f"无法加载股票数据: {stock_info['name']}")
                self.query_status_label.setStyleSheet("color: red; font-size: 12px;")
                
        except Exception as e:
            logger.error(f"查询股票指标时出错: {e}")
            self.query_status_label.setText(f"查询出错: {str(e)}")
            self.query_status_label.setStyleSheet("color: red; font-size: 12px;")
        finally:
            self.query_button.setEnabled(True)

    def _find_stock_by_input(self, query_text):
        """根据输入的代码或名称查找股票"""
        # 先尝试在已加载的股票信息中查找
        for code, info in self.stock_info_map.items():
            if (query_text == code or 
                query_text.upper() == code.upper() or 
                query_text in info.get('name', '') or
                info.get('name', '') == query_text):
                return {'code': code, 'name': info.get('name', code), 'industry': info.get('industry', '未知')}
        
        # 如果没找到，尝试从文件系统查找
        processed_dir = os.path.join(self.backtest_system.data_dir, "processed")
        if os.path.exists(processed_dir):
            for filename in os.listdir(processed_dir):
                if filename.endswith('_daily.pkl'):
                    file_code = filename.replace('_daily.pkl', '')
                    if query_text == file_code or query_text.upper() == file_code.upper():
                        # 尝试获取股票名称
                        try:
                            stock_name = self._get_stock_name_from_data(file_code)
                            return {'code': file_code, 'name': stock_name, 'industry': '未知'}
                        except:
                            return {'code': file_code, 'name': file_code, 'industry': '未知'}
        
        return None

    def _get_stock_name_from_data(self, stock_code):
        """从数据文件中获取股票名称"""
        try:
            # 尝试从财务数据获取
            fin_file = os.path.join(self.backtest_system.data_dir, "financial_indicators", f"{stock_code}.pkl")
            if os.path.exists(fin_file):
                with open(fin_file, 'rb') as f:
                    fin_data = pd.read_pickle(f)
                if 'name' in fin_data.columns and not fin_data.empty:
                    return fin_data.iloc[-1]['name']
            return stock_code
        except Exception as e:
            logger.warning(f"无法获取股票{stock_code}的名称: {e}")
            return stock_code

    def _load_single_stock_indicators(self, stock_code):
        """加载单个股票的所有指标数据，完全按照选股结果表格的指标来显示"""
        indicators = {}
        
        try:
            # === 首先尝试从选股结果中获取完整数据 ===
            stock_from_results = None
            for stock_info in getattr(self, 'selected_stocks_from_run', []):
                if stock_info.get('code') == stock_code:
                    stock_from_results = stock_info
                    break
            
            if stock_from_results:
                # === 使用选股结果中的数据，这是最准确的 ===
                # 2. 代码
                indicators['代码'] = stock_from_results.get('code', 'N/A')
                # 3. 名称  
                indicators['名称'] = stock_from_results.get('name', 'N/A')
                # 4. 客观评分
                indicators['客观评分'] = str(stock_from_results.get('OBJECTIVE_SCORE', 'N/A'))
                # 5. 财务评分
                financial_score = stock_from_results.get('FINANCIAL_SCORE', 'N/A')
                indicators['财务评分'] = str(financial_score) if financial_score != "/" else "/"
                # 6. 技术评分
                technical_score = stock_from_results.get('TECHNICAL_SCORE', 'N/A')
                indicators['技术评分'] = f"{technical_score:.0f}" if pd.notna(technical_score) else "N/A"
                # 7. 行业
                indicators['行业'] = stock_from_results.get('industry', 'N/A')
                # 8. 触发日期
                indicators['触发日期'] = stock_from_results.get('trigger_date', 'N/A')
                
                # 9. 成交额(亿)
                amount_val = stock_from_results.get('amount', np.nan)
                if pd.notna(amount_val) and amount_val != 0:
                    indicators['成交额(亿)'] = f"{amount_val/1e8:.2f}"
                else:
                    indicators['成交额(亿)'] = "N/A"
                
                # 10. 总市值(亿)
                total_market_val = stock_from_results.get('total_market_value', np.nan)
                if pd.notna(total_market_val) and total_market_val != 0:
                    indicators['总市值(亿)'] = f"{total_market_val/1e8:.2f}"
                else:
                    indicators['总市值(亿)'] = "N/A"
                
                # 11. MA5分位
                ma5_percentile = stock_from_results.get('成交额MA5分位数', None)
                if ma5_percentile is not None and pd.notna(ma5_percentile):
                    indicators['MA5分位'] = f"{ma5_percentile:.0f}%"
                else:
                    indicators['MA5分位'] = "N/A"
                
                # 12. 成交额排名
                amount_rank = stock_from_results.get('amount_rank', None)
                yesterday_amount_rank = stock_from_results.get('yesterday_amount_rank', None)
                if amount_rank is not None and pd.notna(amount_rank) and amount_rank > 0:
                    today_rank = int(amount_rank)
                    yesterday_rank = int(yesterday_amount_rank) if yesterday_amount_rank is not None and pd.notna(yesterday_amount_rank) and yesterday_amount_rank > 0 else 0
                    if yesterday_rank > 0:
                        if yesterday_rank > today_rank:
                            change_symbol = "↑"
                        elif yesterday_rank < today_rank:
                            change_symbol = "↓"
                        else:
                            change_symbol = "="
                        indicators['成交额排名'] = f"{today_rank}|{yesterday_rank}{change_symbol}"
                    else:
                        indicators['成交额排名'] = f"{today_rank}"
                else:
                    indicators['成交额排名'] = "N/A"
                
                # 13. 股性
                stock_nature = stock_from_results.get('STOCK_NATURE', np.nan)
                if pd.notna(stock_nature) and stock_nature > 0:
                    indicators['股性'] = f"{stock_nature:.2f}%"
                else:
                    indicators['股性'] = "N/A"
                
                # 14. 股性赔率
                nature_ratio = stock_from_results.get('NATURE_RATIO', np.nan)
                if pd.notna(nature_ratio) and nature_ratio > 0:
                    indicators['股性赔率'] = f"{nature_ratio:.2f}"
                else:
                    indicators['股性赔率'] = "N/A"
                
                # 15. 5年涨幅累计天数
                growth_days = stock_from_results.get('5年涨幅累计天数', np.nan)
                if pd.notna(growth_days):
                    indicators['5年涨幅累计天数'] = f"{int(growth_days)}"
                else:
                    indicators['5年涨幅累计天数'] = "N/A"
                
                # 16. ADX
                adx_val = stock_from_results.get('adx', np.nan)
                if pd.notna(adx_val):
                    indicators['ADX'] = f"{adx_val:.2f}"
                else:
                    indicators['ADX'] = "N/A"
                
                # 17. 涨跌幅(%)
                pct_change = stock_from_results.get('pct_change', np.nan)
                if pd.notna(pct_change):
                    indicators['涨跌幅(%)'] = f"{pct_change:.2f}%"
                else:
                    indicators['涨跌幅(%)'] = "N/A"
                
                # 18. 启动突破策略持有时间
                strategy_holding_time = stock_from_results.get('strategy_holding_time', np.nan)
                if pd.notna(strategy_holding_time):
                    indicators['启动突破策略持有时间'] = f"{int(strategy_holding_time)}"
                else:
                    indicators['启动突破策略持有时间'] = "N/A"
                
                # 19. 第三次创新高_持有时间
                third_high_holding_time = stock_from_results.get('third_high_holding_time', np.nan)
                if pd.notna(third_high_holding_time):
                    indicators['第三次创新高_持有时间'] = f"{int(third_high_holding_time)}"
                else:
                    indicators['第三次创新高_持有时间'] = "N/A"
                
                # 20. 第三次创新高_突破计数
                third_high_breakthrough_count = stock_from_results.get('third_high_breakthrough_count', np.nan)
                if pd.notna(third_high_breakthrough_count):
                    indicators['第三次创新高_突破计数'] = f"{int(third_high_breakthrough_count)}"
                else:
                    indicators['第三次创新高_突破计数'] = "N/A"
                
                # 21. 第三次创新高_等待状态
                third_high_waiting_state = stock_from_results.get('third_high_waiting_state', np.nan)
                if pd.notna(third_high_waiting_state):
                    indicators['第三次创新高_等待状态'] = f"{int(third_high_waiting_state)}"
                else:
                    indicators['第三次创新高_等待状态'] = "N/A"
                
                # 22. 未来60日最大涨幅(%)
                future_60d_max_gain = stock_from_results.get('future_60d_max_gain', np.nan)
                if pd.notna(future_60d_max_gain):
                    indicators['未来60日最大涨幅(%)'] = f"{future_60d_max_gain:.2f}%"
                else:
                    indicators['未来60日最大涨幅(%)'] = "N/A"
                
                # 23. 行业流动性排名
                industry_liquidity_rank = stock_from_results.get('industry_liquidity_rank', None)
                if industry_liquidity_rank is not None:
                    indicators['行业流动性排名'] = f"{industry_liquidity_rank}"
                else:
                    indicators['行业流动性排名'] = "N/A"
                
                # 24. 行业趋势成交额(亿)
                industry_trend_amount = stock_from_results.get('industry_trend_amount', np.nan)
                if pd.notna(industry_trend_amount) and industry_trend_amount > 0:
                    indicators['行业趋势成交额(亿)'] = f"{industry_trend_amount/1e8:.2f}"
                else:
                    indicators['行业趋势成交额(亿)'] = "N/A"
                
                # 25. AI分析 (显示状态)
                indicators['AI分析'] = "可用" if getattr(self, 'ai_analysis_enabled', False) else "不可用"
                
            else:
                # === 如果在选股结果中没找到，则从原始数据文件加载所有可能的指标 ===
                logger.info(f"股票{stock_code}不在选股结果中，从原始数据加载所有指标")
                
                # 尝试获取股票基本信息
                stock_info = self.stock_info_map.get(stock_code, {})
                indicators['代码'] = stock_code
                indicators['名称'] = stock_info.get('name', stock_code)
                indicators['行业'] = stock_info.get('industry', '未知')
                
                # 加载技术数据
                tech_file = os.path.join(self.backtest_system.data_dir, "processed", f"{stock_code}_daily.pkl")
                if os.path.exists(tech_file):
                    try:
                        with open(tech_file, 'rb') as f:
                            tech_data = pd.read_pickle(f)
                        if not tech_data.empty:
                            latest_tech = tech_data.iloc[-1]
                            
                            # === 基础市场数据 ===
                            # 成交额(亿)
                            if 'amount' in tech_data.columns:
                                amount_val = latest_tech.get('amount', 0)
                                indicators['成交额(亿)'] = f"{amount_val/1e8:.2f}" if pd.notna(amount_val) and amount_val > 0 else "N/A"
                            
                            # 总市值(亿) - 尝试从数据中获取
                            market_val_yuan = np.nan
                            # 1) 优先使用“总市值”(元)
                            if '总市值' in tech_data.columns:
                                market_val_yuan = pd.to_numeric(latest_tech.get('总市值', np.nan), errors='coerce')
                            # 2) fallback：TuShare daily_basic 的 total_mv(万元) -> 元
                            if (pd.isna(market_val_yuan) or market_val_yuan <= 0) and 'total_mv' in tech_data.columns:
                                total_mv_wan = pd.to_numeric(latest_tech.get('total_mv', np.nan), errors='coerce')
                                if pd.notna(total_mv_wan) and total_mv_wan > 0:
                                    market_val_yuan = total_mv_wan * 10000.0
                            
                            if pd.notna(market_val_yuan) and market_val_yuan > 0:
                                indicators['总市值(亿)'] = f"{market_val_yuan/1e8:.2f}"
                            else:
                                indicators['总市值(亿)'] = "N/A"
                            
                            # 涨跌幅计算
                            if len(tech_data) > 1 and 'close' in tech_data.columns:
                                try:
                                    prev_close = tech_data.iloc[-2]['close']
                                    current_close = latest_tech.get('close')
                                    if pd.notna(prev_close) and pd.notna(current_close) and prev_close > 0:
                                        pct_change = (current_close - prev_close) / prev_close * 100
                                        indicators['涨跌幅(%)'] = f"{pct_change:.2f}%"
                                except (KeyError, IndexError):
                                    indicators['涨跌幅(%)'] = "N/A"
                            
                            # === 从实际数据文件中读取的技术指标 ===
                            tech_indicators = {
                                # 基础价格数据
                                'close': '收盘价',
                                'volume': '成交量', 
                                # 主要技术指标
                                'ADX': 'ADX',
                                'RSI': 'RSI', 
                                'MACD': 'MACD',
                                'SIGNAL': 'MACD信号线',
                                'HIST': 'MACD柱状',
                                'ATR': 'ATR',
                                # 均线指标
                                'MA5': 'MA5',
                                'MA10': 'MA10',
                                'MA20': 'MA20',
                                'MA60': 'MA60',
                                'MA120': 'MA120',
                                # 布林带
                                'BB_UPPER': '布林上轨',
                                'BB_MIDDLE': '布林中轨',
                                'BB_LOWER': '布林下轨',
                                # 特殊指标（从数据文件中发现的）
                                'STOCK_NATURE': '股性',
                                'NATURE_RATIO': '股性赔率',
                                'TECHNICAL_SCORE': '技术评分',
                                '5年涨幅累计天数': '5年涨幅累计天数',
                                '成交额MA5分位数': 'MA5分位',
                                # 策略相关指标
                                '启动突破策略持有时间': '启动突破策略持有时间',
                                '第三次创新高_突破计数': '第三次创新高_突破计数',
                                '第三次创新高_持有时间': '第三次创新高_持有时间',
                                '第三次创新高_等待状态': '第三次创新高_等待状态',
                                'FUTURE_MAX_GAIN': '未来最大涨幅',
                                'AMOUNT_RANK': '成交额排名'
                            }
                            
                            for tech_col, display_name in tech_indicators.items():
                                if tech_col in tech_data.columns:
                                    val = latest_tech.get(tech_col)
                                    if pd.notna(val):
                                        # 特殊格式化处理
                                        if tech_col in ['STOCK_NATURE']:
                                            indicators[display_name] = f"{val:.2f}%"
                                        elif tech_col in ['FUTURE_MAX_GAIN']:
                                            indicators[display_name] = f"{val:.2f}%"
                                        elif tech_col in ['成交额MA5分位数']:
                                            indicators[display_name] = f"{val:.0f}%"
                                        elif tech_col in ['volume']:
                                            indicators[display_name] = f"{val:.0f}"
                                        elif tech_col in ['AMOUNT_RANK', '启动突破策略持有时间', '第三次创新高_突破计数', 
                                                          '第三次创新高_持有时间', '第三次创新高_等待状态', '5年涨幅累计天数']:
                                            indicators[display_name] = f"{int(val)}" if val == int(val) else f"{val:.1f}"
                                        else:
                                            indicators[display_name] = f"{val:.2f}"
                                    else:
                                        indicators[display_name] = "N/A"
                            
                            # === 成交额分位数计算 ===
                            if 'amount' in tech_data.columns and len(tech_data) >= 5:
                                try:
                                    # 计算最近5日成交额均值
                                    recent_amounts = tech_data['amount'].tail(5)
                                    ma5_amount = recent_amounts.mean()
                                    
                                    # 计算历史分位数（使用过去252个交易日）
                                    hist_amounts = tech_data['amount'].tail(252)
                                    if len(hist_amounts) > 10:
                                        percentile = (hist_amounts < ma5_amount).sum() / len(hist_amounts) * 100
                                        indicators['MA5分位'] = f"{percentile:.0f}%"
                                except Exception:
                                    indicators['MA5分位'] = "N/A"
                            
                    except Exception as e:
                        logger.warning(f"读取股票{stock_code}技术数据文件时出错: {e}")
                
                # === 加载财务指标数据 ===
                fin_file = os.path.join(self.backtest_system.data_dir, "financial_indicators", f"{stock_code}.pkl")
                if os.path.exists(fin_file):
                    try:
                        with open(fin_file, 'rb') as f:
                            fin_data = pd.read_pickle(f)
                        if not fin_data.empty:
                            latest_fin = fin_data.iloc[-1]
                            
                            # 实际财务数据文件中的指标
                            fin_indicators = {
                                # 基础财务数据
                                'operate_income': '营业收入(亿)',
                                'operate_cost': '营业成本(亿)',
                                'net_profit': '净利润(亿)',
                                'parent_net_profit': '归母净利润(亿)',
                                # TTM数据
                                'ttm_operate_income': 'TTM营业收入(亿)',
                                'ttm_net_profit': 'TTM净利润(亿)',
                                'ttm_parent_net_profit': 'TTM归母净利润(亿)',
                                # 利润率指标
                                'gross_margin': '毛利率(%)',
                                'net_margin': '净利率(%)',
                                'parent_net_margin': '归母净利率(%)',
                                'ttm_gross_margin': 'TTM毛利率(%)',
                                'ttm_net_margin': 'TTM净利率(%)',
                                'ttm_parent_net_margin': 'TTM归母净利率(%)',
                                # 增长率指标
                                'revenue_growth_yoy': '营收同比增长率(%)',
                                'ttm_gross_margin_change': 'TTM毛利率变化(%)',
                                'ttm_net_margin_change': 'TTM净利率变化(%)',
                                'ttm_parent_net_margin_change': 'TTM归母净利率变化(%)'
                            }
                            
                            for fin_col, display_name in fin_indicators.items():
                                if fin_col in fin_data.columns:
                                    value = latest_fin.get(fin_col)
                                    if pd.notna(value):
                                        if display_name.endswith('(亿)'):
                                            indicators[display_name] = f"{value/1e8:.2f}"
                                        elif display_name.endswith('(%)'):
                                            indicators[display_name] = f"{value:.2f}"
                                        else:
                                            indicators[display_name] = f"{value:.2f}"
                                    else:
                                        indicators[display_name] = "N/A"
                    except Exception as e:
                        logger.warning(f"读取股票{stock_code}财务数据文件时出错: {e}")
                
                # === 尝试加载财务评分 ===
                try:
                    financial_score = self.backtest_system.load_financial_score_for_date(
                        stock_code, 
                        pd.Timestamp.now()  # 使用当前日期
                    )
                    if financial_score != "/":
                        indicators['财务评分'] = str(financial_score)
                    else:
                        indicators['财务评分'] = "/"
                except Exception as e:
                    logger.warning(f"读取股票{stock_code}财务评分时出错: {e}")
                    indicators['财务评分'] = "N/A"
                
                # 设置无法从文件获取的指标为N/A
                unavailable_indicators = [
                    '客观评分', '技术评分', '触发日期',
                    '成交额排名', '启动突破策略持有时间', '第三次创新高_持有时间', '第三次创新高_突破计数',
                    '第三次创新高_等待状态', '未来60日最大涨幅(%)', '行业流动性排名', '行业趋势成交额(亿)'
                ]
                for indicator in unavailable_indicators:
                    if indicator not in indicators:
                        indicators[indicator] = "N/A"
                
                indicators['AI分析'] = "不可用"
            
            return indicators
            
        except Exception as e:
            logger.error(f"加载股票{stock_code}指标数据时出错: {e}")
            return None

    def _update_indicators_table(self, indicators, stock_info):
        """更新指标显示表格"""
        self.indicators_table.setRowCount(len(indicators))
        self.indicators_table.setSortingEnabled(False)
        
        # 按选股结果表头的顺序显示指标
        display_order = [
            '代码', '名称', '客观评分', '财务评分', '技术评分', '行业', '触发日期',
            '成交额(亿)', '总市值(亿)', 'MA5分位', '成交额排名', '股性', '股性赔率',
            '5年涨幅累计天数', 'ADX', '涨跌幅(%)', '启动突破策略持有时间',
            '第三次创新高_持有时间', '第三次创新高_突破计数', '第三次创新高_等待状态',
            '未来60日最大涨幅(%)', '行业流动性排名', '行业趋势成交额(亿)', 'AI分析'
        ]
        
        row = 0
        # 按指定顺序显示
        for indicator_name in display_order:
            if indicator_name in indicators:
                if row >= self.indicators_table.rowCount():
                    self.indicators_table.setRowCount(row + 1)
                self.indicators_table.setItem(row, 0, QTableWidgetItem(indicator_name))
                self.indicators_table.setItem(row, 1, QTableWidgetItem(str(indicators[indicator_name])))
                row += 1
        
        # 添加其他未在顺序列表中的指标
        for indicator_name, indicator_value in indicators.items():
            if indicator_name not in display_order:
                if row >= self.indicators_table.rowCount():
                    self.indicators_table.setRowCount(row + 1)
                self.indicators_table.setItem(row, 0, QTableWidgetItem(indicator_name))
                self.indicators_table.setItem(row, 1, QTableWidgetItem(str(indicator_value)))
                row += 1
        
        self.indicators_table.setSortingEnabled(True)
        self.indicators_table.resizeColumnsToContents()

    def _on_results_table_double_clicked(self, row, column):
        """处理选股结果表格的双击事件"""
        try:
            # 获取股票代码（第2列）和名称（第3列）
            if row < self.results_table.rowCount():
                code_item = self.results_table.item(row, 2)  # 代码列
                name_item = self.results_table.item(row, 3)  # 名称列
                
                if code_item and name_item:
                    stock_code = code_item.text()
                    stock_name = name_item.text()
                    
                    # 在查询输入框中设置股票代码
                    self.stock_query_input.setText(stock_code)
                    
                    # 自动执行查询
                    self._query_single_stock()
                    
                    logger.info(f"双击查询股票: {stock_name}({stock_code})")
                    
        except Exception as e:
            logger.error(f"双击查询股票时出错: {e}")

    def _set_default_conditions(self):
        """设置默认的选股条件（默认=突破选股）"""
        try:
            # 默认=突破选股，统一入口，避免重复来源
            self._set_breakthrough_conditions()
            try:
                self._deduplicate_conditions_list()
            except Exception:
                pass
            return
            # 添加默认条件
            default_conditions = [
                "财务评分 大于 5",              # 财务评分大于5
                "股性 大于 5",                 # 股性大于5
                "成交额 大于 200000000",        # 成交额大于2亿
                "AMOUNT_RANK 小于 1000",       # 成交额排名小于1000
                "ADX 小于 50",                 # ADX小于50
                "启动突破策略持有时间 等于 1"   # 启动突破策略持有时间等于1
            ]
            
            for condition in default_conditions:
                self.conditions_list_widget.addItem(condition)
                logger.debug(f"已添加默认条件: {condition}")
                
        except Exception as e:
            logger.error(f"设置默认条件时出错: {e}", exc_info=True)

    def _open_manage_defaults_dialog(self):
        dialog = ManageDefaultIndicatorsDialog(self.all_available_indicators, self.user_default_indicators, self)
        if dialog.exec():
            new_defaults = dialog.get_selected_defaults()
            # Check if there's an actual change before saving and showing message
            if sorted(new_defaults) != sorted(self.user_default_indicators):
                self.user_default_indicators = new_defaults
                self._save_user_config()
                QMessageBox.information(self, "配置更新", "默认指标已更新。\n更改将在下次打开\"添加条件\"窗口时生效.")
            logger.info(f"Manage defaults dialog closed. New defaults count: {len(self.user_default_indicators)}")

    def _on_cancel_button_clicked(self):
        """仅处理用户手动点击取消按钮的情况"""
        print("用户手动点击了取消按钮")
        self.is_manually_canceled = True  # 设置我们的自定义标志
        self.user_canceled = True  # 兼容现有代码
        logger.info("用户主动取消了选股操作")
        
    def _update_progress_dialog_slot(self, current_value, total_value, message):
        # 计算当前百分比，避免进度信息刷屏
        if total_value > 0:
            current_percentage = int((current_value / total_value) * 100)
            # 只有在百分比变化超过1%，或者是开始/结束时才显示进度信息
            if (current_percentage != self.last_progress_percentage and 
                (current_percentage % 5 == 0 or  # 每5%显示一次
                 current_value == 0 or           # 开始
                 current_value == total_value)):  # 结束
                print(f"进度更新: {current_percentage}% ({current_value}/{total_value}) - {message}")
                self.last_progress_percentage = current_percentage
        
        # 修改判断逻辑，避免不必要的进度窗口显示
        # 只有在total_value > 0且当前正在执行选股任务时才显示进度窗口
        if not self.progress_dialog.isVisible() and total_value > 0 and current_value < total_value:
            print("显示进度对话框")
            self.progress_dialog.show()
        
        if total_value > 0:  # 确保最大值合法
            self.progress_dialog.setMaximum(total_value)
            self.progress_dialog.setValue(current_value)
            self.progress_dialog.setLabelText(message)
            
            # 检查是否需要关闭对话框
            if current_value >= total_value:
                print("进度完成，关闭对话框")
                # 关闭对话框但不触发取消事件
                self.progress_dialog.close()
        else:
            # 如果total_value无效，确保进度窗口关闭
            if self.progress_dialog.isVisible():
                print("无效total_value，关闭对话框")
                self.progress_dialog.close()
                
        # 强制处理事件，确保UI更新
        QApplication.processEvents()

    def _add_condition_dialog(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("添加选股条件")
        dialog.setMinimumWidth(500)
        layout = QVBoxLayout(dialog)
        form_layout = QGridLayout()
        form_layout.addWidget(QLabel("指标1:"), 0, 0)
        indicator1_combo = QComboBox()
        self._populate_indicator_combobox(indicator1_combo) # New way
        form_layout.addWidget(indicator1_combo, 0, 1)
        form_layout.addWidget(QLabel("条件:"), 1, 0)
        condition_combo = QComboBox()
        condition_combo.addItems(["大于", "小于", "等于", "大于等于", "小于等于"])
        form_layout.addWidget(condition_combo, 1, 1)
        indicator2_container = QWidget()
        indicator2_container_layout = QVBoxLayout(indicator2_container)
        indicator2_layout = QHBoxLayout()
        indicator2_layout.addWidget(QLabel("指标2或数值:"))
        indicator2_combo = QComboBox()
        self._populate_indicator_combobox(indicator2_combo, is_indicator2=True) # New way
        indicator2_combo.setCurrentIndex(0) # Already handled by _populate_indicator_combobox if is_indicator2
        indicator2_layout.addWidget(indicator2_combo)
        indicator2_container_layout.addLayout(indicator2_layout)
        custom_value_widget = QWidget()
        custom_value_layout = QHBoxLayout(custom_value_widget)
        custom_value_label = QLabel("自定义数值:")
        custom_value_edit = QLineEdit()
        custom_value_edit.setPlaceholderText("输入数值")
        custom_value_layout.addWidget(custom_value_label)
        custom_value_layout.addWidget(custom_value_edit)
        custom_value_widget.setVisible(True)
        indicator2_container_layout.addWidget(custom_value_widget)
        indicator2_combo.currentIndexChanged.connect(
            lambda index: custom_value_widget.setVisible(index == 0)
        )
        layout.addLayout(form_layout)
        layout.addWidget(indicator2_container)
        tips_label = QLabel("提示: 例如 'MA5 大于 MA10' 或 'RSI6 小于 30'")
        layout.addWidget(tips_label)
        buttons_layout = QHBoxLayout()
        ok_button = QPushButton("确认")
        cancel_button = QPushButton("取消")
        buttons_layout.addWidget(ok_button)
        buttons_layout.addWidget(cancel_button)
        layout.addLayout(buttons_layout)
        cancel_button.clicked.connect(dialog.reject)
        ok_button.clicked.connect(lambda: self._add_condition_confirmed(
            dialog, indicator1_combo.currentText(), condition_combo.currentText(),
            indicator2_combo.currentText(), custom_value_edit.text()
        ))
        dialog.exec()

    def _add_condition_confirmed(self, dialog, indicator1, condition_op, indicator2_or_custom, custom_value_str):
        if indicator2_or_custom == "[自定义数值]" and not custom_value_str.strip():
            QMessageBox.warning(dialog, "添加条件", "请输入自定义数值"); return
        if indicator2_or_custom == "[自定义数值]":
            try: float(custom_value_str)
            except ValueError: QMessageBox.warning(dialog, "添加条件", "自定义数值必须是有效的数字"); return
        
        # Use _parse_single_condition_helper for consistent parsing
        condition_str = f"{indicator1} {condition_op} {custom_value_str if indicator2_or_custom == '[自定义数值]' else indicator2_or_custom}"
        # 去重：如果列表中已存在同样的条件，则不重复添加
        normalized_new = " ".join(condition_str.split())
        exists = False
        for i in range(self.conditions_list_widget.count()):
            existing_text = self.conditions_list_widget.item(i).text()
            if " ".join(existing_text.split()) == normalized_new:
                exists = True
                break
        if exists:
            QMessageBox.information(self, "提示", f"条件已存在，未重复添加: {condition_str}")
        else:
            self.conditions_list_widget.addItem(condition_str)
        dialog.accept()

    def _remove_selected_conditions(self):
        selected_items = self.conditions_list_widget.selectedItems()
        if not selected_items: QMessageBox.information(self, "提示", "请先在列表中选择要删除的条件。"); return
        for item in selected_items: self.conditions_list_widget.takeItem(self.conditions_list_widget.row(item))
        logger.info(f"删除了 {len(selected_items)} 个选股条件")

    def _parse_conditions_from_list(self):
        parsed_conditions = []
        for i in range(self.conditions_list_widget.count()):
            item_text = self.conditions_list_widget.item(i).text()
            indicator1, condition, indicator2, use_value, value = _parse_single_condition_helper(item_text) # Use the helper
            if not indicator1 or not condition:
                QMessageBox.warning(self, "条件错误", f"条件格式错误: '{item_text}'.\n请确保格式如 '指标1 运算符 指标2/数值'.")
                return None 
            parsed_conditions.append({
                'indicator1': indicator1, 'condition': condition, 'indicator2': indicator2,
                'use_value': use_value, 'value': value, 'original_text': item_text
            })
        return parsed_conditions

    def _deduplicate_conditions_list(self):
        """对左侧条件列表进行去重，保留首次出现的条件，删除后续重复项。"""
        try:
            seen = set()
            removed = 0
            i = 0
            while i < self.conditions_list_widget.count():
                text = self.conditions_list_widget.item(i).text()
                norm = " ".join(text.split())
                if norm in seen:
                    self.conditions_list_widget.takeItem(i)
                    removed += 1
                else:
                    seen.add(norm)
                    i += 1
            if removed > 0:
                logger.info(f"已自动去重 {removed} 个重复条件")
                try:
                    self.statusBar().showMessage(f"已去重 {removed} 个重复条件", 3000)
                except Exception:
                    pass
        except Exception as e:
            logger.warning(f"条件去重失败: {e}")

    def _run_stock_selection(self):
        # 重置取消标志，使用新的标志
        self.user_canceled = False
        self.is_manually_canceled = False
        
        # 检查是否启用时间段筛选
        use_date_range = self.use_date_range_cb.isChecked()
        
        if use_date_range:
            start_date_str = self.start_date_edit.date().toString("yyyy-MM-dd")
            end_date_str = self.end_date_edit.date().toString("yyyy-MM-dd")
            
            # 验证日期范围
            if self.start_date_edit.date() > self.end_date_edit.date():
                QMessageBox.warning(self, "日期错误", "开始日期不能晚于结束日期。")
                return
                
            logger.info(f"开始时间段选股，时间范围: {start_date_str} 到 {end_date_str}")
        else:
            target_date_str = self.target_date_edit.date().toString("yyyy-MM-dd")
            start_date_str = end_date_str = target_date_str
            logger.info(f"开始选股，日期: {target_date_str}")
        
        # 先对条件列表去重，避免重复条件影响解析与执行
        self._deduplicate_conditions_list()
        parsed_conditions = self._parse_conditions_from_list()

        if not parsed_conditions:
            if self.conditions_list_widget.count() > 0:
                 QMessageBox.warning(self, "选股", "条件列表解析失败，请检查条件格式。")
            else:
                 QMessageBox.warning(self, "选股", "请至少添加一个选股条件。")
            return
        
        logger.info(f"条件数量: {len(parsed_conditions)}")
        logger.info(f"条件详情: {[cond['original_text'] for cond in parsed_conditions]}")
        
        # 选股流程
        if use_date_range:
            self.statusBar().showMessage(f"正在为时间段 {start_date_str} 到 {end_date_str} 进行选股...")
        else:
            self.statusBar().showMessage(f"正在为日期 {target_date_str} 进行选股...")
        self.selected_stocks_from_run = []
        self.results_table.setRowCount(0)


        stocks_to_process = self.available_stocks
        if not stocks_to_process:
            QMessageBox.information(self, "选股", "没有可用的股票列表进行选股 (请检查数据目录和股票列表加载)。")
            logger.warning("No stocks available to process for selection.")
            self.statusBar().showMessage("无可用股票列表。", 3000)
            return
        
        logger.info(f"待处理股票数量: {len(stocks_to_process)}")
        # 尝试准备好取消按钮
        self.progress_dialog.setLabelText("准备选股...")
        self.progress_dialog.show()
        QApplication.processEvents()  # 确保UI更新

        tasks_params_to_submit = []
        total_stocks_to_evaluate = len(stocks_to_process)
        self.selected_stocks_from_run = []

        for stock_code in stocks_to_process:
            tasks_params_to_submit.append({
                'stock_code': stock_code, 
                'target_date_str': target_date_str if not use_date_range else None,
                'start_date_str': start_date_str,
                'end_date_str': end_date_str,
                'use_date_range': use_date_range,
                'conditions_parsed': parsed_conditions, 
                'data_dir': self.data_dir
            })

        logger.info(f"总股票数: {total_stocks_to_evaluate}, 需要处理: {len(tasks_params_to_submit)}")
        
        self.progress_updated.emit(0, total_stocks_to_evaluate, f"准备处理 {len(tasks_params_to_submit)} 只股票...")
        
        successful_selections_from_pool = [] 
        processed_for_progress = 0
        max_workers = min(os.cpu_count() if os.cpu_count() else 4, 16)
        logger.info(f"启动 ProcessPoolExecutor，最多使用 {max_workers} 个进程进行选股")

        if tasks_params_to_submit:
            if USE_POOL_INITIALIZER:
                executor = concurrent.futures.ProcessPoolExecutor(
                    max_workers=max_workers,
                    initializer=_init_process_backtest_system,
                    initargs=(self.data_dir,)
                )
            else:
                executor = concurrent.futures.ProcessPoolExecutor(max_workers=max_workers)
            try:
                futures = [executor.submit(_process_single_stock_for_selection_task, params) for params in tasks_params_to_submit] 
                processed_count = 0
                success_count = 0
                
                for future in concurrent.futures.as_completed(futures):
                    if self.is_manually_canceled:
                        logger.warning("用户手动取消了选股操作。")
                        for f_cancel in futures: 
                            f_cancel.cancel()
                        break
                    try:
                        stock_code, result = future.result()
                        processed_count += 1
                        
                        # 详细的单股处理信息改为DEBUG级别
                        logger.debug(f"股票 {stock_code} 处理完成: {result.get('reason', '')}")

                        if result.get('met_conditions'):
                            success_count += 1
                            stock_info = self.stock_info_map.get(stock_code, {'name': stock_code, 'industry': '未知'})
                            successful_selections_from_pool.append({
                                'code': stock_code, 
                                'name': stock_info['name'], 
                                'industry': stock_info['industry'],
                                'amount': result.get('amount', np.nan),
                                'total_market_value': result.get('total_market_value', np.nan),
                                'amount_rank': result.get('amount_rank', np.nan),
                                'yesterday_amount_rank': result.get('yesterday_amount_rank', np.nan),
                                'pct_change': result.get('pct_change', np.nan),
                                'strategy_holding_time': result.get('strategy_holding_time', np.nan),
                                'adx': result.get('adx', np.nan),
                                'future_60d_max_gain': result.get('future_60d_max_gain', np.nan),
                                'future_20d_max_gain': result.get('future_20d_max_gain', np.nan),
                                'future_20d_max_loss': result.get('future_20d_max_loss', np.nan),
                                'future_20d_gain': result.get('future_20d_gain', np.nan),
                                '5年涨幅累计天数': result.get('5年涨幅累计天数', np.nan),
                                '成交额MA5分位数': result.get('成交额MA5分位数', np.nan),
                                'NATURE_RATIO': result.get('NATURE_RATIO', np.nan),
                                'STOCK_NATURE': result.get('STOCK_NATURE', np.nan),
                                'FINANCIAL_SCORE': result.get('FINANCIAL_SCORE', '/'),
                                'TECHNICAL_SCORE': result.get('TECHNICAL_SCORE', np.nan),
                                'third_high_holding_time': result.get('third_high_holding_time', np.nan),
                                'third_high_breakthrough_count': result.get('third_high_breakthrough_count', np.nan),
                                'third_high_waiting_state': result.get('third_high_waiting_state', np.nan),
                                'trigger_date': result.get('trigger_date', 'N/A')
                            })
                            # 符合条件的详细信息也改为DEBUG级别
                            logger.debug(f"股票 {stock_code} 符合条件: {result.get('reason', '')}")
                        
                        # 简化的进度汇总显示（每10只股票显示一次）
                        if processed_count % 10 == 0:
                            progress_pct = round((processed_count / total_stocks_to_evaluate) * 100, 1)
                            logger.info(f"[进度] 已处理 {processed_count}/{total_stocks_to_evaluate} 只股票 ({progress_pct}%), 当前符合条件: {success_count} 只")
                        
                        # GUI进度条更新
                        self.progress_updated.emit(processed_count, total_stocks_to_evaluate, f"已处理 {processed_count}/{total_stocks_to_evaluate}...")
                        QApplication.processEvents()
                        
                    except Exception as e_future:
                        logger.error(f"处理选股结果时发生错误: {e_future}", exc_info=True)  
            finally:
                logger.info("关闭选股的 ProcessPoolExecutor...")
                if 'executor' in locals() and executor is not None: # Ensure executor was defined
                    executor.shutdown(wait=False) 

        # 在添加到结果前计算客观评分
        for stock_info in successful_selections_from_pool:
            financial_score = stock_info.get('FINANCIAL_SCORE', "/")
            technical_score = stock_info.get('TECHNICAL_SCORE', np.nan)
            
            # 计算客观评分
            if (financial_score == "/" or financial_score is None or 
                pd.isna(technical_score) or technical_score is None):
                objective_score = "/"
            else:
                try:
                    # 确保财务评分为数值
                    if isinstance(financial_score, (int, float)) and financial_score >= 0:
                        fin_score = financial_score
                    else:
                        fin_score = 0
                    
                    # 确保技术评分为数值
                    if isinstance(technical_score, (int, float)) and technical_score >= 0:
                        tech_score = technical_score
                    else:
                        tech_score = 0
                    
                    objective_score = fin_score + tech_score
                except:
                    objective_score = "/"
            
            stock_info['OBJECTIVE_SCORE'] = objective_score
        
        self.selected_stocks_from_run.extend(successful_selections_from_pool)
        self.selected_stocks_from_run.sort(key=lambda x: x['code'])

        message = f"选股完成，共评估 {total_stocks_to_evaluate} 只股票。"
        if self.is_manually_canceled:
            message = f"选股已取消 (已处理 {processed_count if 'processed_count' in locals() else 0}/{total_stocks_to_evaluate})。"
            
        self.progress_updated.emit(total_stocks_to_evaluate, total_stocks_to_evaluate, message) 

        if self.is_manually_canceled:
            self.statusBar().showMessage(f"选股已取消 (找到 {len(self.selected_stocks_from_run)} 只)。", 5000)
            self._update_results_table()
            return

        logger.info(f"选股完成，共找到 {len(self.selected_stocks_from_run)} 只符合条件的股票")
        
        # 为选股结果添加行业趋势信息
        if self.selected_stocks_from_run:
            logger.info("正在获取行业趋势信息...")
            # 根据模式选择合适的日期参数
            if use_date_range:
                # 时间段模式：使用结束日期作为参考日期
                reference_date = end_date_str
            else:
                # 单日模式：使用目标日期
                reference_date = target_date_str
            self._add_industry_trend_info_to_results(reference_date)
        
        self._update_results_table()
        status_msg = f"选股完成: 共找到 {len(self.selected_stocks_from_run)} 只 (扫描 {total_stocks_to_evaluate} 只)"
        self.statusBar().showMessage(status_msg, 5000)
        logger.info(status_msg)
        if not self.selected_stocks_from_run and not self.is_manually_canceled:
            if use_date_range:
                QMessageBox.information(self, "选股结果", f"在时间段 {start_date_str} 到 {end_date_str} 未找到符合所有条件的股票。")
            else:
                QMessageBox.information(self, "选股结果", f"在日期 {target_date_str} 未找到符合所有条件的股票。")

    def _update_results_table(self):
        self.results_table.setSortingEnabled(False)
        self.results_table.setRowCount(len(self.selected_stocks_from_run))
        
        
        for row, stock_info in enumerate(self.selected_stocks_from_run):
            # 添加复选框（第0列）
            checkbox = QCheckBox()
            checkbox.stateChanged.connect(self._on_checkbox_changed)
            
            # 检查是否符合自动选中条件：行业流动性前10且行业趋势成交额>100亿
            industry_liquidity_rank = stock_info.get('industry_liquidity_rank', None)
            industry_trend_amount = stock_info.get('industry_trend_amount', np.nan)
            
            if (industry_liquidity_rank is not None and industry_liquidity_rank <= 10 and
                pd.notna(industry_trend_amount) and industry_trend_amount > 100 * 1e8):
                checkbox.setChecked(True)
                logger.debug(f"自动选中股票 {stock_info['name']}({stock_info['code']}): "
                           f"行业排名{industry_liquidity_rank}, 行业成交额{industry_trend_amount/1e8:.1f}亿")
            
            self.results_table.setCellWidget(row, 0, checkbox)
            
            # 添加复制按钮（第1列）
            copy_button = QPushButton("复制")
            copy_button.setMaximumWidth(60)
            copy_button.setToolTip(f"复制 {stock_info['name']} 的查询文本")
            copy_button.clicked.connect(
                lambda checked, code=stock_info['code'], name=stock_info['name']: 
                self._copy_stock_query_text(code, name)
            )
            self.results_table.setCellWidget(row, 1, copy_button)
            
            # 其他列的索引都需要加1
            self.results_table.setItem(row, 2, QTableWidgetItem(stock_info['code']))
            self.results_table.setItem(row, 3, QTableWidgetItem(stock_info['name']))
            
            # 客观评分列（第4列） - 技术评分+财务评分
            financial_score_val = stock_info.get('FINANCIAL_SCORE', "/")
            technical_score_val = stock_info.get('TECHNICAL_SCORE', np.nan)
            
            # 计算客观评分
            if (financial_score_val == "/" or financial_score_val is None or 
                pd.isna(technical_score_val) or technical_score_val is None):
                # 任一评分无效则客观评分显示为"/"
                objective_score_item = NumericTableItem(-999999, "/")
            else:
                try:
                    # 确保财务评分为数值
                    if isinstance(financial_score_val, (int, float)) and financial_score_val >= 0:
                        fin_score = financial_score_val
                    else:
                        fin_score = 0
                    
                    # 确保技术评分为数值
                    if isinstance(technical_score_val, (int, float)) and technical_score_val >= 0:
                        tech_score = technical_score_val
                    else:
                        tech_score = 0
                    
                    objective_score = fin_score + tech_score
                    objective_score_item = NumericTableItem(objective_score, f"{objective_score:.0f}")
                except:
                    objective_score_item = NumericTableItem(-999999, "/")
            
            self.results_table.setItem(row, 4, objective_score_item)
            
            # 财务评分列（第5列，原第4列）
            # 增强的财务评分调试信息
            stock_code = stock_info.get('code', '未知')
            logger.debug(f"[DEBUG] 表格显示 - 股票{stock_code}财务评分: {financial_score_val} (类型: {type(financial_score_val)})")
            
            if financial_score_val == "/":
                # 显示无数据标记
                financial_score_item = NumericTableItem(-999999, "/")
                logger.debug(f"[DEBUG] 股票{stock_code}财务评分显示为'/'（无数据）")
            elif pd.notna(financial_score_val) and isinstance(financial_score_val, (int, float)) and financial_score_val >= 0:
                # 显示所有有效的财务评分（包括0分）
                financial_score_item = NumericTableItem(financial_score_val, f"{financial_score_val:.0f}")
                logger.debug(f"[DEBUG] 股票{stock_code}财务评分显示为{financial_score_val:.0f}")
            else:
                # 其他异常情况显示/
                financial_score_item = NumericTableItem(-999999, "/")
                logger.warning(f"[ERROR] 股票{stock_code}财务评分异常: {financial_score_val} (类型: {type(financial_score_val)})")
                logger.warning(f"[ERROR] stock_info的FINANCIAL_SCORE: {stock_info.get('FINANCIAL_SCORE', '键不存在')}")
            self.results_table.setItem(row, 5, financial_score_item)
            
            # 技术评分列（第6列，原来是第5列）
            if pd.notna(technical_score_val):
                technical_score_item = NumericTableItem(technical_score_val, f"{technical_score_val:.0f}")
            else:
                technical_score_item = NumericTableItem(-999999, "N/A")
            self.results_table.setItem(row, 6, technical_score_item)
            
            self.results_table.setItem(row, 7, QTableWidgetItem(stock_info['industry']))
            
            # 添加触发日期列（第8列，原来是第7列）
            trigger_date = stock_info.get('trigger_date', 'N/A')
            self.results_table.setItem(row, 8, QTableWidgetItem(trigger_date))
            
            amount_val = stock_info.get('amount', np.nan)
            pct_change_val = stock_info.get('pct_change', np.nan)
            strategy_holding_time_val = stock_info.get('strategy_holding_time', np.nan)
            adx_val = stock_info.get('adx', np.nan)
            future_60d_max_gain_val = stock_info.get('future_60d_max_gain', np.nan)
            
            # 获取行业趋势信息
            industry_liquidity_rank = stock_info.get('industry_liquidity_rank', None)
            industry_trend_amount = stock_info.get('industry_trend_amount', np.nan)

            # 将成交额从元转换为亿元
            if pd.notna(amount_val) and amount_val != 0:
                amount_in_yi = amount_val / 1e8  # 转换为亿
                amount_display_text = f"{amount_in_yi:.2f}"
            else:
                amount_display_text = "N/A"
                amount_in_yi = 0
            
            # 成交额(亿)列（第9列，原来是第8列）
            self.results_table.setItem(row, 9, NumericTableItem(amount_in_yi, amount_display_text))
            
            # 总市值（第10列，原来是第9列）
            total_market_val = stock_info.get('total_market_value', np.nan)
            if pd.notna(total_market_val) and total_market_val != 0:
                total_market_in_yi = total_market_val / 1e8  # 转换为亿
                total_market_display_text = f"{total_market_in_yi:.2f}"
                total_market_item = NumericTableItem(total_market_in_yi, total_market_display_text)
                self.results_table.setItem(row, 10, total_market_item)
            else:
                self.results_table.setItem(row, 10, NumericTableItem(-999999, "N/A"))

            # 成交额MA5分位数（第11列，原来是第10列）
            volume_ma5_percentile = stock_info.get('成交额MA5分位数', None)
            if volume_ma5_percentile is not None and pd.notna(volume_ma5_percentile):
                percentile_text = f"{volume_ma5_percentile:.0f}%"
                percentile_item = NumericTableItem(volume_ma5_percentile, percentile_text)
                # 根据分位数设置颜色：>80%红色，<20%绿色
                if volume_ma5_percentile > 80:
                    percentile_item.setForeground(QColor('red'))
                elif volume_ma5_percentile < 20:
                    percentile_item.setForeground(QColor('green'))
                self.results_table.setItem(row, 11, percentile_item)
            else:
                self.results_table.setItem(row, 11, QTableWidgetItem("-"))

            # 全市场成交额排名（第8列）- 仿照market_structure_viewer的显示格式
            amount_rank = stock_info.get('amount_rank', None)
            yesterday_amount_rank = stock_info.get('yesterday_amount_rank', None)
            
            # 调试信息：打印前3个股票的排名数据
            if row < 3:
                logger.info(f"调试排名 - 股票{stock_info['code']}: amount_rank={amount_rank}, yesterday_amount_rank={yesterday_amount_rank}")
            
            if amount_rank is not None and pd.notna(amount_rank) and amount_rank > 0:
                today_rank = int(amount_rank)
                yesterday_rank = int(yesterday_amount_rank) if yesterday_amount_rank is not None and pd.notna(yesterday_amount_rank) and yesterday_amount_rank > 0 else 0
                
                # 计算排名变动
                if yesterday_rank > 0:
                    if yesterday_rank > today_rank:
                        change_symbol = "↑"
                        rank_color = QColor('red')  # 排名上升用红色
                    elif yesterday_rank < today_rank:
                        change_symbol = "↓"
                        rank_color = QColor('green')  # 排名下降用绿色
                    else:
                        change_symbol = "="
                        rank_color = QColor('black')  # 排名不变用黑色
                    rank_display_text = f"{today_rank}|{yesterday_rank}{change_symbol}"
                else:
                    rank_display_text = f"{today_rank}"
                    rank_color = QColor('blue')  # 新上榜用蓝色
                
                rank_item = NumericTableItem(amount_rank, rank_display_text)
                rank_item.setForeground(rank_color)
                self.results_table.setItem(row, 12, rank_item)
            else:
                self.results_table.setItem(row, 12, NumericTableItem(float('inf'), "N/A"))

            # 股性指标（第13列，原第12列）
            stock_nature_val = stock_info.get('STOCK_NATURE', np.nan)
            if pd.notna(stock_nature_val):
                stock_nature_display_text = f"{stock_nature_val:.2f}%"
                stock_nature_item = NumericTableItem(stock_nature_val, stock_nature_display_text)
                
                # 根据股性指标值设置字体颜色: >8红色, 4-8橙色, <4黑色
                if stock_nature_val > 8:
                    stock_nature_item.setForeground(QColor('red'))
                elif stock_nature_val >= 4:
                    stock_nature_item.setForeground(QColor('orange'))
                else:
                    stock_nature_item.setForeground(QColor('black'))
                    
                self.results_table.setItem(row, 13, stock_nature_item)
            else:
                self.results_table.setItem(row, 13, NumericTableItem(-999999, "N/A"))

            # 股性赔率（第14列，原第13列）
            nature_ratio_val = stock_info.get('NATURE_RATIO', np.nan)
            if pd.notna(nature_ratio_val):
                nature_ratio_display_text = f"{nature_ratio_val:.2f}"
                nature_ratio_item = NumericTableItem(nature_ratio_val, nature_ratio_display_text)
                
                # 根据股性赔率值设置字体颜色: >5红色, 2-5橙色, <2黑色
                if nature_ratio_val > 5:
                    nature_ratio_item.setForeground(QColor('red'))
                elif nature_ratio_val >= 2:
                    nature_ratio_item.setForeground(QColor('orange'))
                else:
                    nature_ratio_item.setForeground(QColor('black'))
                    
                self.results_table.setItem(row, 14, nature_ratio_item)
            else:
                self.results_table.setItem(row, 14, NumericTableItem(-999999, "N/A"))

            # 5年涨幅累计天数（第15列，原第14列）
            growth_days_val = stock_info.get('5年涨幅累计天数', np.nan)
            if pd.notna(growth_days_val):
                growth_days_display_text = f"{int(growth_days_val)}"
                growth_days_item = NumericTableItem(growth_days_val, growth_days_display_text)
                
                # 如果累计天数超过500天，设置绿色显示
                if growth_days_val > 500:
                    growth_days_item.setForeground(QColor('green'))
                self.results_table.setItem(row, 15, growth_days_item)
            else:
                self.results_table.setItem(row, 15, NumericTableItem(-1, "N/A"))

            # ADX（第16列，原第15列）
            adx_display_text = f"{adx_val:.2f}" if pd.notna(adx_val) else "N/A"
            adx_item = NumericTableItem(adx_val if pd.notna(adx_val) else 0, adx_display_text)
            
            # 根据ADX值设置字体颜色: >30红色, 20-30橙色, <20黑色
            if pd.notna(adx_val):
                if adx_val > 30:
                    adx_item.setForeground(QColor('red'))
                elif adx_val >= 20:
                    adx_item.setForeground(QColor('orange'))
                else:
                    adx_item.setForeground(QColor('black'))
            
            self.results_table.setItem(row, 16, adx_item)

            # 涨跌幅（第17列，原第16列）
            pct_change_display_text = f"{pct_change_val:.2f}%" if pd.notna(pct_change_val) else "N/A"
            self.results_table.setItem(row, 17, NumericTableItem(pct_change_val if pd.notna(pct_change_val) else 0, pct_change_display_text))

            # 启动突破策略持有时间（第18列，原第17列）
            strategy_holding_time_display_text = f"{int(strategy_holding_time_val)}" if pd.notna(strategy_holding_time_val) else "N/A"
            self.results_table.setItem(row, 18, NumericTableItem(strategy_holding_time_val if pd.notna(strategy_holding_time_val) else 0, strategy_holding_time_display_text))

            # 第三次创新高_持有时间（第19列，原第18列）
            third_high_holding_time_val = stock_info.get('third_high_holding_time', np.nan)
            third_high_holding_time_display_text = f"{int(third_high_holding_time_val)}" if pd.notna(third_high_holding_time_val) else "N/A"
            self.results_table.setItem(row, 19, NumericTableItem(third_high_holding_time_val if pd.notna(third_high_holding_time_val) else 0, third_high_holding_time_display_text))

            # 第三次创新高_突破计数（第20列，原第19列）
            third_high_breakthrough_count_val = stock_info.get('third_high_breakthrough_count', np.nan)
            third_high_breakthrough_count_display_text = f"{int(third_high_breakthrough_count_val)}" if pd.notna(third_high_breakthrough_count_val) else "N/A"
            self.results_table.setItem(row, 20, NumericTableItem(third_high_breakthrough_count_val if pd.notna(third_high_breakthrough_count_val) else 0, third_high_breakthrough_count_display_text))

            # 第三次创新高_等待状态（第21列，原第20列）
            third_high_waiting_state_val = stock_info.get('third_high_waiting_state', np.nan)
            third_high_waiting_state_display_text = f"{int(third_high_waiting_state_val)}" if pd.notna(third_high_waiting_state_val) else "N/A"
            self.results_table.setItem(row, 21, NumericTableItem(third_high_waiting_state_val if pd.notna(third_high_waiting_state_val) else 0, third_high_waiting_state_display_text))

            # 未来60日最大涨幅（第22列）
            future_gain_display_text = f"{future_60d_max_gain_val:.2f}%" if pd.notna(future_60d_max_gain_val) else "N/A"
            future_gain_item = NumericTableItem(future_60d_max_gain_val if pd.notna(future_60d_max_gain_val) else 0, future_gain_display_text)
            
            # 如果未来60日最大涨幅大于20%，设置红色显示
            if pd.notna(future_60d_max_gain_val) and future_60d_max_gain_val > 20:
                future_gain_item.setForeground(QColor('red'))
                # 同时为整行设置红色背景（淡红色）
                for col in range(self.results_table.columnCount()):
                    if col == 0:  # 跳过复选框列（widget类型）
                        checkbox = self.results_table.cellWidget(row, 0)
                        if checkbox:
                            checkbox.setStyleSheet("QCheckBox { background-color: rgb(255, 200, 200); }")
                    elif col == 1:  # 跳过复制按钮列（widget类型）
                        copy_button = self.results_table.cellWidget(row, 1)
                        if copy_button:
                            copy_button.setStyleSheet("QPushButton { background-color: rgb(255, 200, 200); }")
                    else:
                        item = self.results_table.item(row, col)
                        if item:
                            item.setBackground(QColor(255, 240, 240))  # 淡红色背景
            
            self.results_table.setItem(row, 22, future_gain_item)

            # 20日最大涨幅(%) (第23列)
            future_20d_max_gain_val = stock_info.get('future_20d_max_gain', np.nan)
            gain_20d_text = f"{future_20d_max_gain_val:.2f}%" if pd.notna(future_20d_max_gain_val) else "N/A"
            gain_20d_item = NumericTableItem(future_20d_max_gain_val if pd.notna(future_20d_max_gain_val) else 0, gain_20d_text)
            if pd.notna(future_20d_max_gain_val) and future_20d_max_gain_val > 20:
                gain_20d_item.setForeground(QColor('red'))
            self.results_table.setItem(row, 23, gain_20d_item)

            # 20日最大跌幅(%) (第24列)
            future_20d_max_loss_val = stock_info.get('future_20d_max_loss', np.nan)
            loss_20d_text = f"{future_20d_max_loss_val:.2f}%" if pd.notna(future_20d_max_loss_val) else "N/A"
            loss_20d_item = NumericTableItem(future_20d_max_loss_val if pd.notna(future_20d_max_loss_val) else 0, loss_20d_text)
            if pd.notna(future_20d_max_loss_val) and future_20d_max_loss_val < -20:
                loss_20d_item.setForeground(QColor('green'))
            self.results_table.setItem(row, 24, loss_20d_item)

            # 20日后涨幅(%) (第25列)
            future_20d_gain_val = stock_info.get('future_20d_gain', np.nan)
            gain_after_20d_text = f"{future_20d_gain_val:.2f}%" if pd.notna(future_20d_gain_val) else "N/A"
            gain_after_20d_item = NumericTableItem(future_20d_gain_val if pd.notna(future_20d_gain_val) else 0, gain_after_20d_text)
            if pd.notna(future_20d_gain_val):
                if future_20d_gain_val > 10:
                    gain_after_20d_item.setForeground(QColor('red'))
                elif future_20d_gain_val < -10:
                    gain_after_20d_item.setForeground(QColor('green'))
            self.results_table.setItem(row, 25, gain_after_20d_item)
            
            # 行业流动性排名（第26列）
            if industry_liquidity_rank is not None:
                rank_display_text = f"{industry_liquidity_rank}"
                rank_item = NumericTableItem(industry_liquidity_rank, rank_display_text)
                # 如果排名在前5名，设置绿色显示
                if industry_liquidity_rank <= 5:
                    rank_item.setForeground(QColor('green'))
                self.results_table.setItem(row, 26, rank_item)
            else:
                self.results_table.setItem(row, 26, NumericTableItem(float('inf'), "N/A"))
            
            # 行业趋势成交额（第27列）
            if pd.notna(industry_trend_amount) and industry_trend_amount > 0:
                trend_amount_in_yi = industry_trend_amount / 1e8  # 转换为亿元
                trend_amount_display_text = f"{trend_amount_in_yi:.2f}"
                trend_amount_item = NumericTableItem(trend_amount_in_yi, trend_amount_display_text)
                # 如果行业成交额超过500亿，设置蓝色显示
                if trend_amount_in_yi > 500:
                    trend_amount_item.setForeground(QColor('blue'))
                self.results_table.setItem(row, 27, trend_amount_item)
            else:
                self.results_table.setItem(row, 27, NumericTableItem(-999999, "N/A"))

            # AI分析按钮（第28列）
            if self.ai_analysis_enabled:
                ai_button = QPushButton("AI分析")
                ai_button.setMaximumWidth(80)
                ai_button.setToolTip(f"对 {stock_info['name']} 进行AI分析")
                ai_button.clicked.connect(
                    lambda checked, code=stock_info['code'], name=stock_info['name'], industry=stock_info['industry']: 
                    self._single_ai_analysis(code, name, industry)
                )
                self.results_table.setCellWidget(row, 28, ai_button)
            else:
                self.results_table.setItem(row, 28, QTableWidgetItem("不可用"))

        self.results_table.resizeColumnsToContents()
        self.results_table.setSortingEnabled(True)
        logger.debug(f"结果表格已更新，显示 {len(self.selected_stocks_from_run)} 只股票。")
        
        # 更新行业分布统计
        if hasattr(self, 'industry_stats_table'):
            self._update_industry_stats_table()
        
        # 更新批量AI分析按钮状态
        if hasattr(self, 'batch_ai_btn') and self.ai_analysis_enabled:
            self.batch_ai_btn.setEnabled(len(self.selected_stocks_from_run) > 0)
        
        # 手动触发一次复选框状态检查，以更新"分析选中股票"按钮状态
        if hasattr(self, 'analyze_selected_btn') and self.ai_analysis_enabled:
            self._on_checkbox_changed()  # 触发状态检查

    def _calculate_industry_distribution(self):
        """计算选股结果的行业分布统计"""
        if not self.selected_stocks_from_run:
            return []
        
        # 统计每个行业的股票数量
        industry_count = {}
        total_stocks = len(self.selected_stocks_from_run)
        
        for stock in self.selected_stocks_from_run:
            industry = stock.get('industry', '未知')
            industry_count[industry] = industry_count.get(industry, 0) + 1
        
        # 转换为列表格式并按数量排序
        industry_stats = []
        for industry, count in industry_count.items():
            percentage = (count / total_stocks) * 100
            industry_stats.append({
                'industry': industry,
                'count': count,
                'percentage': percentage
            })
        
        # 按数量降序排序
        industry_stats.sort(key=lambda x: x['count'], reverse=True)
        return industry_stats
    
    def _update_industry_stats_table(self):
        """更新行业分布统计表格"""
        industry_stats = self._calculate_industry_distribution()
        
        self.industry_stats_table.setSortingEnabled(False)
        self.industry_stats_table.setRowCount(len(industry_stats))
        
        for row, stat in enumerate(industry_stats):
            # 行业名称
            self.industry_stats_table.setItem(row, 0, QTableWidgetItem(stat['industry']))
            # 数量
            self.industry_stats_table.setItem(row, 1, QTableWidgetItem(str(stat['count'])))
            # 占比
            percentage_text = f"{stat['percentage']:.1f}%"
            self.industry_stats_table.setItem(row, 2, QTableWidgetItem(percentage_text))
        
        self.industry_stats_table.resizeColumnsToContents()
        self.industry_stats_table.setSortingEnabled(True)
        logger.debug(f"行业分布统计已更新，共 {len(industry_stats)} 个行业")

    def _export_results(self):
        if not self.selected_stocks_from_run:
            QMessageBox.warning(self, "导出结果", "没有选股结果可导出。")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(self, "导出选股结果", "", "CSV文件 (*.csv);;所有文件 (*)")
        if not file_path:
            return
            
        try:
            df_to_export = pd.DataFrame(self.selected_stocks_from_run)
            if df_to_export.empty:
                QMessageBox.information(self, "导出结果", "没有数据可导出。")
                return

            # --- Data Transformations ---
            if 'amount' in df_to_export.columns:
                df_to_export['amount_yi'] = df_to_export['amount'] / 1e8
            if 'total_market_value' in df_to_export.columns:
                df_to_export['total_market_value_yi'] = df_to_export['total_market_value'] / 1e8
            if 'industry_trend_amount' in df_to_export.columns:
                df_to_export['industry_trend_amount_yi'] = df_to_export['industry_trend_amount'] / 1e8

            # --- Column Renaming ---
            rename_map = {
                'code': '代码', 'name': '名称', 'OBJECTIVE_SCORE': '客观评分',
                'FINANCIAL_SCORE': '财务评分', 'TECHNICAL_SCORE': '技术评分',
                'industry': '行业', 'trigger_date': '触发日期',
                'amount_yi': '成交额(亿)', 'total_market_value_yi': '总市值(亿)',
                '成交额MA5分位数': 'MA5分位', 'amount_rank': '成交额排名',
                'STOCK_NATURE': '股性', 'NATURE_RATIO': '股性赔率',
                '5年涨幅累计天数': '5年涨幅累计天数', 'adx': 'ADX',
                'pct_change': '涨跌幅(%)', 'strategy_holding_time': '启动突破策略持有时间',
                'third_high_holding_time': '第三次创新高_持有时间',
                'third_high_breakthrough_count': '第三次创新高_突破计数',
                'third_high_waiting_state': '第三次创新高_等待状态',
                'future_60d_max_gain': '未来60日最大涨幅(%)',
                'future_20d_max_gain': '20日最大涨幅(%)',
                'future_20d_max_loss': '20日最大跌幅(%)',
                'future_20d_gain': '20日后涨幅(%)',
                'industry_liquidity_rank': '行业流动性排名',
                'industry_trend_amount_yi': '行业趋势成交额(亿)'
            }
            df_to_export.rename(columns=rename_map, inplace=True)

            # --- Column Selection and Ordering ---
            cols_in_order = [self.results_table.horizontalHeaderItem(i).text() for i in range(self.results_table.columnCount())]
            
            export_columns = [col for col in cols_in_order if col not in ["选择", "操作", "AI分析"]]
            
            final_cols = [col for col in export_columns if col in df_to_export.columns]
            df_final = df_to_export[final_cols]

            # --- Rounding for display ---
            for col in df_final.columns:
                if pd.api.types.is_numeric_dtype(df_final[col]):
                    if any(k in col for k in ['(%)', '股性', '赔率', '(亿)', 'ADX']):
                         df_final[col] = df_final[col].round(2)

            # --- Save to CSV ---
            if '代码' in df_final.columns:
                # Prepend tab to force Excel to treat as text
                df_final['代码'] = df_final['代码'].apply(lambda x: f"	{x}")

            df_final.to_csv(file_path, index=False, encoding='utf-8-sig')
            self.statusBar().showMessage(f"结果成功导出到: {file_path}", 5000)
            logger.info(f"选股结果已导出到 {file_path}")

        except Exception as e:
            logger.error(f"导出结果失败: {e}", exc_info=True)
            QMessageBox.critical(self, "导出错误", f"导出结果时发生错误: {str(e)}")

    def _save_column_order(self):
        """Saves the current column order to the config file."""
        try:
            header = self.results_table.horizontalHeader()
            # Use visualIndex to get the displayed order
            current_order = [self.results_table.horizontalHeaderItem(header.logicalIndex(i)).text() for i in range(header.count())]
            
            config_data = {}
            if os.path.exists(self.CONFIG_FILE):
                with open(self.CONFIG_FILE, 'r', encoding='utf-8') as f:
                    config_data = json.load(f)
            
            config_data["column_order"] = current_order
            
            with open(self.CONFIG_FILE, 'w', encoding='utf-8') as f:
                json.dump(config_data, f, ensure_ascii=False, indent=4)
            logger.debug("Saved new column order.")

        except Exception as e:
            logger.error(f"Error saving column order: {e}", exc_info=True)

    def _load_and_apply_column_order(self):
        """Loads and applies the saved column order on startup."""
        try:
            if not os.path.exists(self.CONFIG_FILE):
                return

            with open(self.CONFIG_FILE, 'r', encoding='utf-8') as f:
                config_data = json.load(f)
            
            saved_order = config_data.get("column_order")
            if not saved_order:
                return

            header = self.results_table.horizontalHeader()
            current_labels = [self.results_table.horizontalHeaderItem(i).text() for i in range(header.count())]

            # If the columns have changed, the saved order is invalid. Reset it.
            if set(saved_order) != set(current_labels):
                logger.warning("Saved column order is incompatible with current columns. Ignoring and resetting.")
                self._save_column_order() # Save the new default order
                return

            # A map from label to its current logical index
            logical_index_map = {label: i for i, label in enumerate(current_labels)}

            # Move sections to match the saved order
            for new_visual_index, label in enumerate(saved_order):
                logical_idx_to_move = logical_index_map[label]
                current_visual_index = header.visualIndex(logical_idx_to_move)
                if current_visual_index != new_visual_index:
                    header.moveSection(current_visual_index, new_visual_index)
            
            logger.info("Applied saved column order.")

        except Exception as e:
            logger.error(f"Error applying saved column order: {e}", exc_info=True)

    def _handle_table_sort(self, table: QTableWidget, logicalIndex: int):
        """处理表格列头点击排序，实现：未排序 → 降序 → 升序 → 降序... 的循环"""
        try:
            # 获取当前列的排序状态
            current_state = self.column_sort_states.get(logicalIndex, 0)
            
            # 如果点击的是不同的列，重置所有列状态，当前列开始降序
            if self.last_sorted_column != logicalIndex:
                self.column_sort_states.clear()
                current_state = 0
                self.last_sorted_column = logicalIndex
            
            # 状态切换：0(未排序) → 2(降序) → 1(升序) → 2(降序)...
            if current_state == 0:  # 未排序 → 降序
                new_state = 2
                new_order = Qt.SortOrder.DescendingOrder
            elif current_state == 2:  # 降序 → 升序
                new_state = 1
                new_order = Qt.SortOrder.AscendingOrder
            else:  # 升序 → 降序
                new_state = 2
                new_order = Qt.SortOrder.DescendingOrder
            
            # 更新状态
            self.column_sort_states[logicalIndex] = new_state
            
            # 执行排序
            table.sortByColumn(logicalIndex, new_order)
            table.scrollToTop()
            
            # 调试信息
            sort_text = "降序" if new_order == Qt.SortOrder.DescendingOrder else "升序"
            logger.debug(f"列 {logicalIndex} 排序状态: {sort_text}")
            
        except Exception as e:
            logger.error(f"表格排序时出错: {e}", exc_info=True)

    def _populate_indicator_combobox(self, combo_box: QComboBox, is_indicator2=False):
        combo_box.clear()
        
        current_selection = combo_box.currentText() # Try to preserve selection

        effective_defaults = [ind for ind in self.user_default_indicators if ind in self.all_available_indicators]
        secondary_indicators = [ind for ind in self.all_available_indicators if ind not in effective_defaults]

        added_items = []

        if is_indicator2:
            combo_box.addItem("[自定义数值]")
            added_items.append("[自定义数值]")

        if effective_defaults:
            for indicator in effective_defaults:
                combo_box.addItem(indicator)
                added_items.append(indicator)
        
        if effective_defaults and secondary_indicators:
            # Separator index needs to account for "[自定义数值]" if present
            separator_index = (1 if is_indicator2 else 0) + len(effective_defaults)
            combo_box.insertSeparator(separator_index)

        if secondary_indicators:
            for indicator in secondary_indicators:
                combo_box.addItem(indicator)
                added_items.append(indicator)
        
        # Attempt to restore previous selection if it's still valid
        if current_selection in added_items:
            combo_box.setCurrentText(current_selection)
        elif is_indicator2:
            combo_box.setCurrentIndex(0) # Default to "[自定义数值]" if previous selection is gone
        elif combo_box.count() > 0:
            combo_box.setCurrentIndex(0) # Default to first item if any exist

    def _refresh_additional_info_for_results(self, target_date_str):
        """为快速选股结果刷新成交额、涨跌幅、启动突破策略持有时间、ADX和行业趋势信息"""
        if not self.selected_stocks_from_run:
            return
        
        logger.debug("开始刷新选股结果的成交额、涨跌幅、启动突破策略持有时间、ADX和行业趋势信息...")
        self.statusBar().showMessage("正在刷新成交额、涨跌幅、启动突破策略持有时间、ADX和行业趋势信息...")
        
        # 准备要处理的股票列表
        stocks_to_refresh = [stock['code'] for stock in self.selected_stocks_from_run]
        
        # 使用多线程来加载数据（比多进程快，因为只是读取文件）
        import threading
        from queue import Queue
        
        def load_stock_additional_info(stock_code, target_date_str, result_queue):
            try:
                # 加载股票数据
                stock_data = self.backtest_system.load_stock_data(stock_code)
                if stock_data.empty:
                    result_queue.put((stock_code, np.nan, np.nan, np.nan, np.nan, np.nan))
                    return
                
                target_date = pd.to_datetime(target_date_str)
                
                # 找到目标日期的数据
                if target_date in stock_data.index:
                    data_at_date = stock_data.loc[target_date]
                    amount = data_at_date.get('成交额', np.nan)
                    total_market_value = data_at_date.get('总市值', np.nan)
                    amount_rank = data_at_date.get('AMOUNT_RANK', np.nan)
                    strategy_holding_time = data_at_date.get('启动突破策略持有时间', np.nan)
                    adx = data_at_date.get('ADX', np.nan)
                    future_60d_max_gain = data_at_date.get('FUTURE_MAX_GAIN', np.nan)
                    nature_ratio = data_at_date.get('NATURE_RATIO', np.nan)
                    stock_nature = data_at_date.get('STOCK_NATURE', np.nan)
                    
                    # 获取昨日AMOUNT_RANK数据 (使用self.get_previous_trading_day方法)
                    yesterday_amount_rank = np.nan
                    previous_date = self.get_previous_trading_day(target_date, stock_data)
                    if previous_date is not None and previous_date in stock_data.index:
                        previous_data = stock_data.loc[previous_date]
                        yesterday_amount_rank = previous_data.get('AMOUNT_RANK', np.nan)
                    
                    # 计算涨跌幅
                    current_close = data_at_date.get('收盘', np.nan)
                    pct_change = np.nan
                    
                    date_idx = stock_data.index.get_loc(target_date)
                    if date_idx > 0:
                        prev_date = stock_data.index[date_idx - 1]
                        prev_close = stock_data.loc[prev_date, '收盘']
                        if pd.notna(current_close) and pd.notna(prev_close) and prev_close != 0:
                            pct_change = ((current_close - prev_close) / prev_close) * 100
                    
                    result_queue.put((stock_code, amount, total_market_value, amount_rank, yesterday_amount_rank, pct_change, strategy_holding_time, adx, future_60d_max_gain, nature_ratio, stock_nature))
                else:
                    result_queue.put((stock_code, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan))
                    
            except Exception as e:
                logger.warning(f"获取 {stock_code} 的额外信息失败: {e}")
                result_queue.put((stock_code, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan))
        
        # 创建线程池
        result_queue = Queue()
        threads = []
        max_threads = min(len(stocks_to_refresh), 10)  # 最多10个线程
        
        for stock_code in stocks_to_refresh:
            thread = threading.Thread(target=load_stock_additional_info, 
                                    args=(stock_code, target_date_str, result_queue))
            threads.append(thread)
            thread.start()
            
            # 控制并发线程数
            if len(threads) >= max_threads:
                for t in threads:
                    t.join()
                threads = []
        
        # 等待剩余线程完成
        for thread in threads:
            thread.join()
        
        # 收集结果
        additional_info = {}
        while not result_queue.empty():
            stock_code, amount, total_market_value, amount_rank, yesterday_amount_rank, pct_change, strategy_holding_time, adx, future_60d_max_gain, nature_ratio, stock_nature = result_queue.get()
            additional_info[stock_code] = {
                'amount': amount,
                'total_market_value': total_market_value,
                'amount_rank': amount_rank,
                'yesterday_amount_rank': yesterday_amount_rank,
                'pct_change': pct_change,
                'strategy_holding_time': strategy_holding_time,
                'adx': adx,
                'future_60d_max_gain': future_60d_max_gain,
                'NATURE_RATIO': nature_ratio,
                'STOCK_NATURE': stock_nature
            }
        
        # 更新结果
        for stock in self.selected_stocks_from_run:
            info = additional_info.get(stock['code'], {})
            stock['amount'] = info.get('amount', np.nan)
            stock['total_market_value'] = info.get('total_market_value', np.nan)
            stock['amount_rank'] = info.get('amount_rank', np.nan)
            stock['yesterday_amount_rank'] = info.get('yesterday_amount_rank', np.nan)
            stock['pct_change'] = info.get('pct_change', np.nan)
            stock['strategy_holding_time'] = info.get('strategy_holding_time', np.nan)
            stock['adx'] = info.get('adx', np.nan)
            stock['future_60d_max_gain'] = info.get('future_60d_max_gain', np.nan)
            stock['NATURE_RATIO'] = info.get('NATURE_RATIO', np.nan)
            stock['STOCK_NATURE'] = info.get('STOCK_NATURE', np.nan)
            
            # 获取行业趋势信息
            try:
                industry = stock.get('industry', '未知')
                if industry and industry != '未知':
                    liquidity_rank, trend_amount = self._get_industry_trend_info(target_date_str, industry)
                    stock['industry_liquidity_rank'] = liquidity_rank
                    stock['industry_trend_amount'] = trend_amount
                else:
                    stock['industry_liquidity_rank'] = None
                    stock['industry_trend_amount'] = np.nan
            except Exception as e:
                logger.warning(f"获取 {stock['code']} 行业趋势信息失败: {e}")
                stock['industry_liquidity_rank'] = None
                stock['industry_trend_amount'] = np.nan
        
        # 更新表格显示
        self._update_results_table()
        self.statusBar().showMessage(f"信息刷新完成: 共 {len(self.selected_stocks_from_run)} 只股票", 3000)
        logger.debug("成交额、涨跌幅、启动突破策略持有时间、ADX和行业趋势信息刷新完成")

    def refresh_data(self):
        """刷新数据，重新加载股票和指标列表等"""
        try:
            logger.debug("开始刷新条件选股界面数据...")
            
            # 重新加载数据（缓存功能已删除）
            
            # 重新加载市场结构数据
            self._load_market_structure_data()
            market_structure_info = "已加载" if self.market_structure_data is not None and not self.market_structure_data.empty else "未找到"
            
            # 重新加载股票列表
            self.available_stocks = self.backtest_system.stock_list
            
            # 重新加载可用指标
            old_indicators_count = len(self.all_available_indicators)
            # 保持原有顺序，不排序，以确保新高次数指标显示在第一位
            self.all_available_indicators = list(dict.fromkeys(self.backtest_system.available_indicators))
            
            
            logger.debug(f"数据刷新完成: 股票数量 {len(self.available_stocks)}, "
                       f"指标数量 {old_indicators_count} -> {len(self.all_available_indicators)}, "
                       f"市场结构数据 {market_structure_info}")
            
            # 更新状态栏
            self.statusBar().showMessage(f"数据已刷新: {len(self.available_stocks)} 只股票, 市场结构 {market_structure_info}", 5000)
            
        except Exception as e:
            logger.error(f"刷新数据时出错: {e}", exc_info=True)
            self.statusBar().showMessage("数据刷新失败", 3000)

    def _copy_stock_query_text(self, stock_code, stock_name):
        """复制股票查询文本到剪贴板"""
        try:
            query_text = f"{stock_name}{stock_code}最近的核心逻辑是什么？最大变化的业务是哪块？下一个重要关键节点是什么时候？"
            
            # 获取系统剪贴板
            clipboard = QApplication.clipboard()
            clipboard.setText(query_text)
            
            # 显示提示信息
            self.statusBar().showMessage(f"已复制查询文本: {stock_name}{stock_code}", 2000)
            logger.info(f"已复制股票查询文本到剪贴板: {query_text}")
            
        except Exception as e:
            logger.error(f"复制查询文本失败: {e}", exc_info=True)
            QMessageBox.warning(self, "复制失败", f"复制查询文本时发生错误: {e}")

    def _add_industry_trend_info_to_results(self, target_date_str):
        """为选股结果添加行业趋势信息"""
        if not self.selected_stocks_from_run:
            return
        
        logger.info("正在获取行业趋势信息...")
        self.statusBar().showMessage("正在获取行业趋势信息...")
        
        # 为每只股票获取行业趋势信息
        for stock in self.selected_stocks_from_run:
            try:
                industry = stock.get('industry', '未知')
                if industry and industry != '未知':
                    liquidity_rank, trend_amount = self._get_industry_trend_info(target_date_str, industry)
                    stock['industry_liquidity_rank'] = liquidity_rank
                    stock['industry_trend_amount'] = trend_amount
                else:
                    stock['industry_liquidity_rank'] = None
                    stock['industry_trend_amount'] = np.nan
            except Exception as e:
                logger.warning(f"获取 {stock['code']} 行业趋势信息失败: {e}")
                stock['industry_liquidity_rank'] = None
                stock['industry_trend_amount'] = np.nan
        
        self.statusBar().showMessage(f"行业趋势信息获取完成: 共 {len(self.selected_stocks_from_run)} 只股票", 3000)
        logger.debug("行业趋势信息获取完成")

    def _integrate_analysis_files(self):
        """整合AI分析文件，按第一行进行分类"""
        try:
            save_dir = self.ai_save_dir_entry.text().strip() if hasattr(self, 'ai_save_dir_entry') else os.path.join(self.data_dir, "ai_analysis")
            if not save_dir:
                save_dir = os.path.join(self.data_dir, "ai_analysis")
            
            if not os.path.exists(save_dir) or not os.path.isdir(save_dir):
                QMessageBox.warning(self, "目录不存在", "AI分析目录不存在，请先进行AI分析")
                return
            
            # 收集所有MD文件（排除现有的整合文件）
            md_files = []
            for item_name in os.listdir(save_dir):
                if (item_name.lower().endswith(".md") and 
                    not item_name.startswith("整合分析_")):
                    file_path = os.path.join(save_dir, item_name)
                    if os.path.isfile(file_path):
                        md_files.append((item_name, file_path))
            
            if not md_files:
                QMessageBox.information(self, "无文件", "没有找到可整合的AI分析文件")
                return
            
            # 按第一行内容分类
            categories = {}
            processed_count = 0
            
            for filename, file_path in md_files:
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read().strip()
                    
                    if not content:
                        continue
                    
                    # 获取第一行作为分类依据
                    lines = content.split('\n')
                    first_line = lines[0].strip()
                    
                    # 清理第一行，去掉可能的markdown标记
                    first_line = first_line.replace('#', '').replace('*', '').replace('_', '').strip()
                    
                    if not first_line:
                        first_line = "未分类"
                    
                    # 限制分类名长度
                    if len(first_line) > 50:
                        first_line = first_line[:50] + "..."
                    
                    if first_line not in categories:
                        categories[first_line] = []
                    
                    categories[first_line].append({
                        'filename': filename,
                        'content': content
                    })
                    
                    processed_count += 1
                    
                except Exception as e:
                    logger.warning(f"处理文件 {filename} 时出错: {e}")
                    continue
            
            if not categories:
                QMessageBox.information(self, "无有效内容", "没有从文件中提取到有效内容")
                return
            
            # 生成整合文件
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            integrated_filename = f"整合分析_{timestamp}.md"
            integrated_filepath = os.path.join(save_dir, integrated_filename)
            
            with open(integrated_filepath, 'w', encoding='utf-8') as f:
                f.write(f"# AI分析整合报告\n\n")
                f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"**处理文件数**: {processed_count}\n")
                f.write(f"**分类数量**: {len(categories)}\n\n")
                f.write("---\n\n")
                
                # 按分类输出
                for category, files in sorted(categories.items()):
                    f.write(f"## 📊 {category}\n\n")
                    f.write(f"**包含文件数**: {len(files)}\n\n")
                    
                    for file_info in files:
                        f.write(f"### 📄 {file_info['filename']}\n\n")
                        f.write(file_info['content'])
                        f.write("\n\n" + "="*80 + "\n\n")
                    
                    f.write("\n" + "-"*60 + "\n\n")
            
            # 刷新文件列表
            self._load_md_files()
            
            # 显示成功消息
            category_info = ", ".join([f"{cat}({len(files)}个)" for cat, files in categories.items()])
            QMessageBox.information(
                self, 
                "整合完成", 
                f"成功整合 {processed_count} 个分析文件\n\n"
                f"分类情况:\n{category_info}\n\n"
                f"整合文件: {integrated_filename}"
            )
            
            logger.debug(f"AI分析文件整合完成: {integrated_filename}, 处理了 {processed_count} 个文件")
            
        except Exception as e:
            logger.error(f"整合分析文件失败: {e}", exc_info=True)
            QMessageBox.critical(self, "整合失败", f"整合分析文件时发生错误: {e}")

    # AI分析相关方法
    def _load_token_from_file(self):
        """从文件加载Coze API token"""
        try:
            if os.path.exists(self.token_file_path):
                with open(self.token_file_path, 'r') as f:
                    saved_token = f.read().strip()
                    if saved_token.startswith("pat_"):
                        logger.debug(f"已从文件加载Coze token: {self.token_file_path}")
                        return saved_token
                    else:
                        logger.warning(f"Token文件格式无效: {self.token_file_path}")
                        return None
            else:
                logger.info(f"Token文件不存在: {self.token_file_path}")
                return None
        except Exception as e:
            logger.error(f"加载token失败: {e}")
            return None

    def _save_token_to_file(self, token):
        """保存token到文件"""
        if not token or not token.startswith("pat_"):
            logger.warning("尝试保存无效的token")
            return False
        
        try:
            with open(self.token_file_path, 'w') as f:
                f.write(token)
            logger.info(f"Token已保存到: {self.token_file_path}")
            return True
        except Exception as e:
            logger.error(f"保存token失败: {e}")
            QMessageBox.warning(self, "保存失败", f"无法保存Token到文件: {e}")
            return False

    def _save_ai_token(self):
        """保存AI Token"""
        token = self.ai_token_entry.text().strip()
        if not token or not token.startswith("pat_"):
            QMessageBox.warning(self, "Token格式错误", "请输入有效的Coze API Token (以 'pat_' 开头)")
            return
        
        self.coze_token = token
        if self._save_token_to_file(token):
            QMessageBox.information(self, "保存成功", "Token已保存")
            self._update_ai_status("Token已保存并验证")
        
    def _browse_ai_save_dir(self):
        """浏览保存目录"""
        dir_path = QFileDialog.getExistingDirectory(self, "选择AI分析结果保存目录")
        if dir_path:
            self.ai_save_dir_entry.setText(dir_path)
            self._update_ai_status(f"保存目录已设置为: {dir_path}")
    
    def _update_ai_status(self, message, append=True):
        """更新AI分析状态显示"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted_message = f"[{timestamp}] {message}"
        
        # 在状态栏显示状态信息
        self.statusBar().showMessage(formatted_message, 5000)
        
        # 同时记录到日志
        logger.info(f"AI状态: {message}")

    def _single_ai_analysis(self, stock_code, stock_name, industry):
        """对单个股票进行AI分析"""
        if not self.ai_analysis_enabled:
            QMessageBox.warning(self, "功能不可用", "AI分析功能不可用，请安装 cozepy 库")
            return
        
        if self.ai_processing_active:
            QMessageBox.warning(self, "分析中", "AI分析正在进行中，请等待完成")
            return
        
        # 验证token
        current_token = self.ai_token_entry.text().strip()
        if not current_token or not current_token.startswith("pat_"):
            QMessageBox.warning(self, "Token无效", "请先设置有效的Coze API Token")
            return
        
        self._update_ai_status(f"开始分析单个股票: {stock_name}({stock_code})")
        
        # 创建分析参数
        analysis_params = [{
            'code': stock_code,
            'name': stock_name,
            'industry': industry
        }]
        
        # 启动分析线程
        self._start_ai_analysis_thread(analysis_params, is_batch=False)
    
    def _run_batch_ai_analysis(self):
        """批量AI分析选中的股票"""
        if not self.ai_analysis_enabled:
            QMessageBox.warning(self, "功能不可用", "AI分析功能不可用，请安装 cozepy 库")
            return
        
        if self.ai_processing_active:
            QMessageBox.warning(self, "分析中", "AI分析正在进行中，请等待完成")
            return
        
        if not self.selected_stocks_from_run:
            QMessageBox.warning(self, "无数据", "没有选股结果可以分析，请先进行选股")
            return
        
        # 验证token
        current_token = self.ai_token_entry.text().strip()
        if not current_token or not current_token.startswith("pat_"):
            QMessageBox.warning(self, "Token无效", "请先设置有效的Coze API Token")
            return
        
        # 显示股票选择对话框
        selection_dialog = StockSelectionDialog(self.selected_stocks_from_run, self)
        if selection_dialog.exec() != QDialog.DialogCode.Accepted:
            return  # 用户取消了选择
        
        selected_stocks = selection_dialog.get_selected_stocks()
        if not selected_stocks:
            QMessageBox.warning(self, "未选择股票", "未选择任何股票进行分析")
            return
        
        # 确认批量分析
        reply = QMessageBox.question(
            self, 
            "确认批量分析", 
            f"即将对选中的 {len(selected_stocks)} 只股票进行AI分析，"
            f"这可能需要较长时间并消耗大量Token。\n\n是否继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        
        if reply != QMessageBox.StandardButton.Yes:
            return
        
        # 准备分析参数（使用选中的股票）
        analysis_params = []
        for stock in selected_stocks:
            analysis_params.append({
                'code': stock['code'],
                'name': stock['name'], 
                'industry': stock['industry']
            })
        
        self._update_ai_status(f"开始批量分析选中的 {len(analysis_params)} 只股票")
        
        # 启动分析线程
        self._start_ai_analysis_thread(analysis_params, is_batch=True)
    
    def _start_ai_analysis_thread(self, analysis_params, is_batch=False):
        """启动AI分析线程"""
        self.ai_processing_active = True
        self.batch_ai_btn.setEnabled(False) if hasattr(self, 'batch_ai_btn') else None
        
        # 重置token计数器
        with self.ai_token_counter_lock:
            self.current_ai_batch_total_tokens = 0
        
        # 确保保存目录存在
        save_dir = self.ai_save_dir_entry.text().strip()
        if not save_dir:
            save_dir = os.path.join(self.data_dir, "ai_analysis")
            self.ai_save_dir_entry.setText(save_dir)
        
        try:
            os.makedirs(save_dir, exist_ok=True)
        except Exception as e:
            self._update_ai_status(f"创建保存目录失败: {e}")
            QMessageBox.critical(self, "目录错误", f"无法创建保存目录: {e}")
            self.ai_processing_active = False
            self.batch_ai_btn.setEnabled(True) if hasattr(self, 'batch_ai_btn') else None
            return
        
        # 启动后台分析线程
        thread = threading.Thread(
            target=self._ai_analysis_background,
            args=(analysis_params, save_dir, is_batch),
            daemon=True
        )
        thread.start()
        
        # 启动队列检查
        self._check_ai_queue()

    def _check_ai_queue(self):
        """检查AI分析队列并处理消息"""
        try:
            while True:
                message_tuple = self.ai_process_queue.get_nowait()
                message_type = message_tuple[0]
                
                if message_type == "status":
                    _, message_content = message_tuple
                    self._update_ai_status(message_content)
                    
                elif message_type == "finished":
                    _, message_content, total_tokens = message_tuple
                    self._update_ai_status(message_content)
                    
                    # 重新启用按钮
                    self.ai_processing_active = False
                    if hasattr(self, 'batch_ai_btn'):
                        self.batch_ai_btn.setEnabled(len(self.selected_stocks_from_run) > 0)
                    
                    # 显示完成消息
                    QMessageBox.information(
                        self, 
                        "分析完成", 
                        f"{message_content}\n\n总消耗Token: {total_tokens}"
                    )
                    return  # 停止检查队列
                    
        except queue.Empty:
            pass
        
        # 如果分析仍在进行，继续检查
        if self.ai_processing_active:
            QTimer.singleShot(500, self._check_ai_queue)

    def _ai_analysis_background(self, analysis_params, save_directory, is_batch):
        """后台执行AI分析"""
        try:
            # 初始化Coze客户端
            current_token = self.ai_token_entry.text().strip()
            coze_client = Coze(auth=TokenAuth(token=current_token), base_url=self.coze_api_base)
            
            total_params = len(analysis_params)
            processed_count = 0
            batch_size = 100  # 每批处理100个
            
            for i in range(0, total_params, batch_size):
                batch = analysis_params[i:min(i + batch_size, total_params)]
                threads = []
                
                self.ai_process_queue.put(("status", f"开始处理批次 {i//batch_size + 1}/{(total_params + batch_size - 1)//batch_size} (条目 {i+1}-{min(i + batch_size, total_params)})"))
                
                for j, params in enumerate(batch):
                    thread = threading.Thread(
                        target=self._process_single_ai_entry,
                        args=(
                            coze_client,
                            save_directory,
                            params,
                            i + j,
                            total_params
                        ),
                        daemon=True
                    )
                    threads.append(thread)
                    thread.start()
                    time.sleep(0.05)  # 减小延迟，提高并发效率
                
                # 等待当前批次完成
                for thread in threads:
                    thread.join()
                
                processed_count += len(batch)
                self.ai_process_queue.put(("status", f"批次 {i//batch_size + 1} 完成。已处理 {processed_count}/{total_params} 条"))
            
            # 分析完成
            completion_message = f"AI分析完成，共处理 {total_params} 条数据"
            self.ai_process_queue.put(("finished", completion_message, self.current_ai_batch_total_tokens))
            
        except Exception as e:
            error_msg = f"AI分析过程出错: {e}"
            logger.error(error_msg, exc_info=True)
            self.ai_process_queue.put(("status", error_msg))
            self.ai_process_queue.put(("finished", "AI分析异常结束", self.current_ai_batch_total_tokens))

    def _process_single_ai_entry(self, coze_client, save_directory, params, global_index, total_count):
        """处理单个股票的AI分析"""
        code = params["code"]
        name = params["name"]
        
        # 获取当前选择的AI模式配置
        bot_config = self.available_ai_bots[self.selected_ai_bot_name]
        user_id_base = f"stock-analysis-{global_index}-{int(time.time())}"
        
        status_prefix = f"({global_index+1}/{total_count}) {name}({code})"
        tokens_used_this_entry = 0
        
        try:
            self.ai_process_queue.put(("status", f"{status_prefix} - 模式: {bot_config['name']} - 正在分析..."))
            
            prompt_content = bot_config['prompt_template'].format(
                stock_name=name, stock_code=code
            )
            
            messages = [Message.build_user_question_text(prompt_content)]
            assistant_reply, tokens_api = self._execute_coze_call(
                coze_client,
                bot_config['id'],
                f"{user_id_base}-s1",
                messages,
                f"{name}({code})[{bot_config['name']}]"
            )
            tokens_used_this_entry = tokens_api
            
            if assistant_reply is not None:
                self._save_ai_result(
                    assistant_reply, save_directory, code, name,
                    prompt_content, bot_config['name']
                )
            
            # 更新token计数
            if tokens_used_this_entry > 0:
                with self.ai_token_counter_lock:
                    self.current_ai_batch_total_tokens += tokens_used_this_entry
                    
        except Exception as e:
            error_msg = f"处理 {name}({code}) 时出错: {e}"
            logger.error(error_msg, exc_info=True)
            self.ai_process_queue.put(("status", error_msg))

    def _execute_coze_call(self, coze_client, bot_id, user_id, messages, entry_log_name):
        """执行Coze API调用"""
        accumulated_content = ""
        tokens_used = 0
        assistant_reply_received = False
        
        try:
            stream = coze_client.chat.stream(
                bot_id=bot_id,
                user_id=user_id,
                additional_messages=messages,
            )
            
            for event in stream:
                if event.event == ChatEventType.CONVERSATION_MESSAGE_DELTA:
                    if event.message and event.message.content:
                        delta_content = event.message.content
                        accumulated_content += delta_content
                        assistant_reply_received = True
                        
                elif event.event == ChatEventType.CONVERSATION_CHAT_COMPLETED:
                    # 获取token使用情况
                    if hasattr(event, 'chat') and hasattr(event.chat, 'usage'):
                        usage = event.chat.usage
                        if hasattr(usage, 'token_count'):
                            try:
                                tokens_used = int(usage.token_count)
                            except (ValueError, TypeError):
                                logger.warning(f"无法解析token_count for {entry_log_name}: {getattr(usage, 'token_count', 'N/A')}")
                        elif hasattr(usage, 'total_tokens'):
                            try:
                                tokens_used = int(usage.total_tokens)
                            except (ValueError, TypeError):
                                logger.warning(f"无法解析total_tokens for {entry_log_name}: {getattr(usage, 'total_tokens', 'N/A')}")
                    
                    if not assistant_reply_received and not accumulated_content:
                        self.ai_process_queue.put(("status", f"处理 {entry_log_name} 成功，但API未返回内容"))
                        return None, tokens_used
                    
                    return accumulated_content, tokens_used
                    
                elif event.event == ChatEventType.ERROR:
                    err_msg = f"处理 {entry_log_name} 时发生流错误: {event.error.message} (Code: {event.error.code})"
                    self.ai_process_queue.put(("status", err_msg))
                    return None, tokens_used
            
            # 处理流异常结束的情况
            if assistant_reply_received:
                self.ai_process_queue.put(("status", f"处理 {entry_log_name}: 流结束但未收到完成信号，返回部分内容"))
                return accumulated_content, tokens_used
            else:
                self.ai_process_queue.put(("status", f"处理 {entry_log_name} 失败: 流结束且未收到任何内容"))
                return None, tokens_used
                
        except CozeAPIError as api_err:
            err_msg = f"处理 {entry_log_name} 失败: Coze API错误 - Code: {api_err.code}, Msg: {api_err.msg}"
            self.ai_process_queue.put(("status", err_msg))
            return None, 0
        except Exception as e:
            err_msg = f"处理 {entry_log_name} 失败: 意外错误 - {e}"
            self.ai_process_queue.put(("status", err_msg))
            return None, 0

    def _save_ai_result(self, assistant_reply, save_directory, code, name, 
                       prompt_content, mode_name):
        """保存AI分析结果，只保存纯粹的AI回复内容"""
        try:
            # 提取分类用于文件名
            classification = "AI分析"
            if assistant_reply:
                lines = assistant_reply.splitlines()
                for line in lines:
                    stripped_line = line.strip()
                    if stripped_line:
                        classification = stripped_line
                        break
            
            # 清理文件名中的无效字符
            invalid_chars = ['/', '\\', ':', '*', '?', '"', '<', '>', '|', '\n', '\r']
            safe_classification = classification
            for char in invalid_chars:
                safe_classification = safe_classification.replace(char, '-')
            safe_classification = safe_classification.rstrip('. ')[:50]  # 限制长度
            
            # 构建文件名（去掉模式名称，只保留分类、代码和名称）
            filename = f"{safe_classification}_{code}_{name}.md"
            
            # 再次清理文件名
            for char in invalid_chars:
                filename = filename.replace(char, '-')
            
            filepath = os.path.join(save_directory, filename)
            
            # 写入文件 - 只保存AI回复内容，不包含标题和输入内容
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(assistant_reply)
            
            success_msg = f"处理 {name}({code}) 成功。结果已保存到: {filename}"
            self.ai_process_queue.put(("status", success_msg))
            
        except OSError as e:
            err_msg = f"处理 {name}({code}) 成功，但保存文件失败: {e}"
            self.ai_process_queue.put(("status", err_msg))
        except Exception as e:
            err_msg = f"处理 {name}({code}) 成功，但保存过程出错: {e}"
            self.ai_process_queue.put(("status", err_msg))

    def _on_checkbox_changed(self):
        """当复选框状态改变时的回调"""
        # 检查是否有选中的股票，更新分析按钮状态
        if hasattr(self, 'analyze_selected_btn'):
            has_selected = False
            for row in range(self.results_table.rowCount()):
                checkbox = self.results_table.cellWidget(row, 0)
                if checkbox and checkbox.isChecked():
                    has_selected = True
                    break
            self.analyze_selected_btn.setEnabled(has_selected)

    def _select_all_stocks(self):
        """全选所有股票"""
        for row in range(self.results_table.rowCount()):
            checkbox = self.results_table.cellWidget(row, 0)
            if checkbox and hasattr(checkbox, 'setChecked'):
                checkbox.setChecked(True)
    
    def _deselect_all_stocks(self):
        """取消选择所有股票"""
        for row in range(self.results_table.rowCount()):
            checkbox = self.results_table.cellWidget(row, 0)
            if checkbox and hasattr(checkbox, 'setChecked'):
                checkbox.setChecked(False)
    
    def _analyze_selected_stocks(self):
        """分析选中的股票"""
        if not self.ai_analysis_enabled:
            QMessageBox.warning(self, "功能不可用", "AI分析功能不可用，请安装 cozepy 库")
            return
        
        if self.ai_processing_active:
            QMessageBox.warning(self, "分析中", "AI分析正在进行中，请等待完成")
            return
        
        # 验证token
        current_token = self.ai_token_entry.text().strip() if hasattr(self, 'ai_token_entry') else self.coze_token
        if not current_token or not current_token.startswith("pat_"):
            QMessageBox.warning(self, "Token无效", "请先在AI分析配置选项卡中设置有效的Coze API Token")
            return
        
        # 获取选中的股票
        selected_stocks = []
        for row in range(self.results_table.rowCount()):
            checkbox = self.results_table.cellWidget(row, 0)
            if checkbox and hasattr(checkbox, 'isChecked') and checkbox.isChecked():
                # 从表格获取股票信息（修正列索引）
                code = self.results_table.item(row, 2).text()  # 代码列
                name = self.results_table.item(row, 3).text()  # 名称列
                industry = self.results_table.item(row, 5).text()  # 行业列
                selected_stocks.append({
                    'code': code,
                    'name': name,
                    'industry': industry
                })
        
        if not selected_stocks:
            QMessageBox.warning(self, "未选择股票", "请先勾选要分析的股票")
            return
        
        # 确认分析
        reply = QMessageBox.question(
            self, 
            "确认分析", 
            f"即将对选中的 {len(selected_stocks)} 只股票进行AI分析，"
            f"这可能需要较长时间并消耗大量Token。\n\n是否继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        
        if reply != QMessageBox.StandardButton.Yes:
            return
        
        # 准备分析参数
        analysis_params = []
        for stock in selected_stocks:
            analysis_params.append({
                'code': stock['code'],
                'name': stock['name'],
                'industry': stock['industry']
            })
        
        # 更新状态（如果AI状态文本框不存在，则在状态栏显示）
        if hasattr(self, 'ai_status_text'):
            self._update_ai_status(f"开始分析选中的 {len(analysis_params)} 只股票")
        else:
            self.statusBar().showMessage(f"开始AI分析选中的 {len(analysis_params)} 只股票...")
        
        # 启动分析线程
        self._start_ai_analysis_thread(analysis_params, is_batch=True)

    def _load_md_files(self):
        """加载AI分析结果MD文件列表"""
        try:
            self.md_listbox.clear()
            
            # 获取AI分析保存目录
            save_dir = self.ai_save_dir_entry.text().strip() if hasattr(self, 'ai_save_dir_entry') else os.path.join(self.data_dir, "ai_analysis")
            if not save_dir:
                save_dir = os.path.join(self.data_dir, "ai_analysis")
            
            if not os.path.exists(save_dir):
                self.md_listbox.addItem("(AI分析目录不存在)")
                return
            
            # 收集所有MD文件
            md_files = []
            for item_name in os.listdir(save_dir):
                if item_name.lower().endswith(".md"):
                    file_path = os.path.join(save_dir, item_name)
                    if os.path.isfile(file_path):
                        # 检查是否是整合文件
                        if item_name.startswith("整合分析_"):
                            md_files.append((item_name, "integrated", file_path))
                        else:
                            md_files.append((item_name, "single", file_path))
            
            if not md_files:
                self.md_listbox.addItem("(没有找到AI分析文件)")
                return
            
            # 按类型和名称排序：整合文件优先，然后是单个文件
            md_files.sort(key=lambda x: (0 if x[1] == "integrated" else 1, x[0].lower()))
            
            # 添加到列表并设置样式
            for item_name, file_type, _ in md_files:
                self.md_listbox.addItem(item_name)
                # 为整合文件设置特殊颜色
                if file_type == "integrated":
                    item = self.md_listbox.item(self.md_listbox.count() - 1)
                    item.setForeground(QColor('red'))
            
            logger.debug(f"已加载 {len(md_files)} 个AI分析文件")
            
        except Exception as e:
            logger.error(f"加载MD文件列表失败: {e}", exc_info=True)
            self.md_listbox.clear()
            self.md_listbox.addItem("(加载文件列表出错)")
    
    def _on_md_file_selected(self, item):
        """处理MD文件选择"""
        try:
            if not item:
                return
            
            filename = item.text()
            
            # 跳过特殊项目
            if filename.startswith("(") and filename.endswith(")"):
                return
            
            # 获取文件路径
            save_dir = self.ai_save_dir_entry.text().strip() if hasattr(self, 'ai_save_dir_entry') else os.path.join(self.data_dir, "ai_analysis")
            if not save_dir:
                save_dir = os.path.join(self.data_dir, "ai_analysis")
            
            file_path = os.path.join(save_dir, filename)
            
            if not os.path.exists(file_path):
                self.md_content_text.setPlainText(f"文件不存在: {filename}")
                self.md_content_label.setText("AI分析内容: (文件不存在)")
                return
            
            # 读取文件内容
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 更新显示
            self.md_content_text.setPlainText(content)
            self.md_content_label.setText(f"AI分析内容: {filename}")
            
            logger.debug(f"已加载MD文件: {filename}")
            
        except Exception as e:
            logger.error(f"加载MD文件内容失败: {e}", exc_info=True)
            self.md_content_text.setPlainText(f"读取文件失败: {e}")
            self.md_content_label.setText("AI分析内容: (读取失败)")
    
    def _open_md_folder(self):
        """打开AI分析结果文件夹"""
        try:
            save_dir = self.ai_save_dir_entry.text().strip() if hasattr(self, 'ai_save_dir_entry') else os.path.join(self.data_dir, "ai_analysis")
            if not save_dir:
                save_dir = os.path.join(self.data_dir, "ai_analysis")
            
            # 确保目录存在
            os.makedirs(save_dir, exist_ok=True)
            
            # 打开文件夹
            import subprocess
            import platform
            
            system = platform.system()
            if system == "Windows":
                subprocess.run(["explorer", save_dir])
            elif system == "Darwin":  # macOS
                subprocess.run(["open", save_dir])
            else:  # Linux
                subprocess.run(["xdg-open", save_dir])
            
            logger.info(f"已打开AI分析结果文件夹: {save_dir}")
            
        except Exception as e:
            logger.error(f"打开文件夹失败: {e}", exc_info=True)
            QMessageBox.warning(self, "打开失败", f"无法打开文件夹: {e}")
    
    def _toggle_date_range(self, state):
        """切换时间段选择显示"""
        is_enabled = (state == 2)  # Qt.CheckState.Checked
        
        # 控制时间段相关控件的显示/隐藏
        self.start_date_edit.setVisible(is_enabled)
        self.end_date_edit.setVisible(is_enabled)
        self.start_date_label.setVisible(is_enabled)
        self.end_date_label.setVisible(is_enabled)
        
        # 控制单日选择的启用/禁用
        self.target_date_edit.setEnabled(not is_enabled)
        
        if is_enabled:
            self.statusBar().showMessage("已启用时间段筛选模式", 2000)
        else:
            self.statusBar().showMessage("已切换到单日选择模式", 2000)
    
    def _toggle_auto_update(self, state):
        """切换自动更新总量策略状态"""
        try:
            if state == 2:  # Qt.CheckState.Checked
                # 标记为首次更新
                self.is_first_update = True
                
                # 首次更新10秒后开始
                self.auto_update_timer.start(10 * 1000)  # 10秒
                
                # 开启倒计时显示 - 每秒更新
                self.countdown_seconds = 10  # 首次10秒
                self.countdown_timer.start(1000)  # 每秒更新一次
                
                self.update_status_label.setText("下次更新: 00:10")
                logger.info("自动更新总量策略已开启，10秒后首次更新，后续每20分钟运行一次")
                self.statusBar().showMessage("自动更新总量策略已开启，10秒后首次更新", 3000)
            else:
                # 关闭自动更新
                self.auto_update_timer.stop()
                self.countdown_timer.stop()
                
                # 重置首次更新标记
                self.is_first_update = True
                
                self.update_status_label.setText("未启用自动更新")
                logger.info("自动更新总量策略已关闭")
                self.statusBar().showMessage("自动更新总量策略已关闭", 3000)
        except Exception as e:
            logger.error(f"切换自动更新状态失败: {e}", exc_info=True)
            QMessageBox.warning(self, "错误", f"切换自动更新状态失败: {e}")
    
    def _update_countdown_display(self):
        """更新倒计时显示"""
        try:
            if self.is_updating:
                # 如果正在更新，不更新倒计时
                return
                
            if self.countdown_seconds > 0:
                self.countdown_seconds -= 1
                minutes = self.countdown_seconds // 60
                seconds = self.countdown_seconds % 60
                self.update_status_label.setText(f"下次更新: {minutes:02d}:{seconds:02d}")
            else:
                # 倒计时结束，重置
                if self.is_first_update:
                    # 首次更新后，重置为20分钟间隔
                    self.countdown_seconds = 20 * 60  # 20分钟
                else:
                    self.countdown_seconds = 20 * 60  # 20分钟
        except Exception as e:
            logger.error(f"更新倒计时显示失败: {e}", exc_info=True)
    
    def _run_auto_strategy_update(self):
        """运行自动策略更新"""
        try:
            # 设置更新状态
            self.is_updating = True
            self.update_start_time = time.time()
            
            # 如果是首次更新，设置后续定时器为20分钟间隔
            if self.is_first_update:
                self.is_first_update = False
                # 重新设置定时器为20分钟间隔
                self.auto_update_timer.stop()
                self.auto_update_timer.start(20 * 60 * 1000)  # 20分钟
                logger.info("首次自动更新开始，后续将每20分钟更新一次")
            else:
                logger.info("定期自动更新总量策略开始...")
            
            # 创建并显示进度弹窗，使用和tradesystem.py完全一样的方式
            script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "daily_update.py")
            self.update_progress_dialog = UpdateProgressDialog(self, script_path, "总量策略更新")
            
            # 连接完成信号
            self.update_progress_dialog.finished.connect(self._on_update_finished)
            
            # 显示弹窗（非模态）
            self.update_progress_dialog.show()
            logger.info("总量策略更新弹窗已显示")
            
        except Exception as e:
            logger.error(f"自动更新总量策略失败: {e}", exc_info=True)
            self._finish_update_with_error(f"启动更新失败: {e}")
    
    def _on_update_finished(self, success, output):
        """更新完成的回调（与tradesystem.py保持一致）"""
        try:
            if success:
                logger.info("自动总量策略更新成功完成")
                self._finish_update_successfully()
            else:
                logger.error("自动总量策略更新失败")
                self._finish_update_with_error("更新脚本执行失败")
        except Exception as e:
            logger.error(f"处理更新完成事件失败: {e}")
            self._finish_update_with_error(f"处理更新完成事件失败: {e}")
    
    def _finish_update_successfully(self):
        """成功完成更新"""
        try:
            self.is_updating = False
            elapsed = time.time() - self.update_start_time if self.update_start_time else 0
            
            # 重置倒计时为20分钟（后续更新间隔）
            self.countdown_seconds = 20 * 60  # 重置为20分钟
            self.update_status_label.setText("下次更新: 20:00")
            
            logger.info(f"总量策略更新完成，耗时: {int(elapsed)}秒，下次更新将在20分钟后")
            self.statusBar().showMessage(f"策略更新完成 (耗时{int(elapsed)}秒)", 5000)
            
        except Exception as e:
            logger.error(f"完成更新处理失败: {e}", exc_info=True)
    
    def _finish_update_with_error(self, error_msg):
        """更新失败处理"""
        try:
            self.is_updating = False
            
            # 重置倒计时为20分钟（后续更新间隔）
            self.countdown_seconds = 20 * 60  # 重置为20分钟
            self.update_status_label.setText("更新失败，下次: 20:00")
            
            logger.error(f"总量策略更新失败: {error_msg}，下次更新将在20分钟后")
            self.statusBar().showMessage(f"策略更新失败: {error_msg}", 8000)
                
        except Exception as e:
            logger.error(f"更新失败处理失败: {e}", exc_info=True)
    
    def _set_breakthrough_conditions(self):
        """设置突破选股条件（使用现有默认条件）"""
        try:
            # 清空现有条件
            self.conditions_list_widget.clear()
            
            # 添加突破选股默认条件
            breakthrough_conditions = [
                "财务评分 大于 5",              # 财务评分大于5
                "股性 大于 5",                 # 股性大于5
                "技术评分 大于 20",             # 技术评分大于20
                "成交额 大于 200000000",        # 成交额大于2亿
                "AMOUNT_RANK 小于 1000",       # 成交额排名小于1000
                "ADX 小于 50",                 # ADX小于50
                "启动突破策略持有时间 等于 1"   # 启动突破策略持有时间等于1
            ]
            
            for condition in breakthrough_conditions:
                self.conditions_list_widget.addItem(condition)
            # 去重防止因外部调用或扩展导致重复
            self._deduplicate_conditions_list()
            
            logger.info("已设置突破选股条件")
            self.statusBar().showMessage("已应用突破选股条件", 3000)
                
        except Exception as e:
            logger.error(f"设置突破选股条件时出错: {e}", exc_info=True)
            QMessageBox.warning(self, "错误", f"设置突破选股条件失败: {e}")

    def _set_third_high_conditions(self):
        """设置等待三次新高条件（由原“第三次创新高选股”调整）"""
        try:
            # 清空现有条件
            self.conditions_list_widget.clear()
            
            # 添加等待三次新高默认条件
            third_high_conditions = [
                "财务评分 大于 5",                 # 财务评分大于5
                "股性 大于 5",                    # 股性大于5
                "技术评分 大于 20",                # 技术评分大于20
                "成交额 大于 200000000",           # 成交额大于2亿
                "ADX 小于 50",                    # ADX小于50
                "第三次创新高_新高次数 大于等于 3"  # 等待出现三次新高后再筛选
            ]
            
            for condition in third_high_conditions:
                self.conditions_list_widget.addItem(condition)
            self._deduplicate_conditions_list()
            
            logger.info("已设置等待三次新高条件")
            self.statusBar().showMessage("已应用等待三次新高条件", 3000)
                
        except Exception as e:
            logger.error(f"设置等待三次新高条件时出错: {e}", exc_info=True)
            QMessageBox.warning(self, "错误", f"设置等待三次新高条件失败: {e}")

    def _set_pullback_conditions(self):
        """设置回踩选股条件（回踩MA30>0 + 成交额大于200000000）"""
        try:
            # 清空现有条件
            self.conditions_list_widget.clear()
            
            # 添加回踩选股条件
            pullback_conditions = [
                "财务评分 大于 5",              # 财务评分大于5
                "股性 大于 5",                 # 股性大于5
                "成交额 大于 200000000",        # 成交额大于2亿
                "回踩MA30 大于 0"              # 回踩MA30大于0
            ]
            
            for condition in pullback_conditions:
                self.conditions_list_widget.addItem(condition)
            self._deduplicate_conditions_list()
            
            logger.info("已设置回踩选股条件")
            self.statusBar().showMessage("已应用回踩选股条件", 3000)
                
        except Exception as e:
            logger.error(f"设置回踩选股条件时出错: {e}", exc_info=True)
            QMessageBox.warning(self, "错误", f"设置回踩选股条件失败: {e}")
    
    def _set_short_step_conditions(self):
        """设置短踩选股条件（短踩买点=1 + 成交额>4亿）"""
        try:
            # 清空现有条件
            self.conditions_list_widget.clear()
            
            # 添加短踩选股条件
            short_step_conditions = [
                "财务评分 大于 5",                  # 财务评分大于5
                "股性 大于 5",                     # 股性大于5
                "BIG_TREND_SHORT_STEP_BUY 等于 1",  # 短踩买点等于1
                "成交额 大于 400000000"             # 成交额大于4亿
            ]
            
            for condition in short_step_conditions:
                self.conditions_list_widget.addItem(condition)
            self._deduplicate_conditions_list()
            
            logger.info("已设置短踩选股条件")
            self.statusBar().showMessage("已应用短踩选股条件", 3000)
                
        except Exception as e:
            logger.error(f"设置短踩选股条件时出错: {e}", exc_info=True)
            QMessageBox.warning(self, "错误", f"设置短踩选股条件失败: {e}")
    
    def _run_strategy_comparison(self):
        """运行3个策略的对比选股"""
        try:
            target_date_str = self.target_date_edit.date().toString("yyyy-MM-dd")
            logger.info(f"开始策略对比选股，目标日期: {target_date_str}")
            
            # 检查可用股票
            if not self.available_stocks:
                QMessageBox.information(self, "策略对比", "没有可用的股票列表进行选股。请先加载股票数据。")
                logger.warning("策略对比选股：无可用股票列表")
                return
            
            # 显示进度对话框
            self.statusBar().showMessage("正在执行策略对比选股...")
            logger.debug(f"可用股票数量: {len(self.available_stocks)}")
            
            # 定义3个策略的条件
            strategies = {
                "突破选股": [
                    "财务评分 大于 5",
                    "股性 大于 5",
                    "技术评分 大于 20",
                    "成交额 大于 200000000",
                    "AMOUNT_RANK 小于 1000", 
                    "ADX 小于 50",
                    "启动突破策略持有时间 等于 1"
                ],
                "回踩选股": [
                    "财务评分 大于 5",
                    "股性 大于 5",
                    "成交额 大于 200000000",
                    "回踩MA30 大于 0"
                ],
                "短踩选股": [
                    "财务评分 大于 5",
                    "股性 大于 5",
                    "BIG_TREND_SHORT_STEP_BUY 等于 1",
                    "成交额 大于 400000000"
                ]
            }
            
            # 执行每个策略的选股
            strategy_results = {}
            total_strategies = len(strategies)
            current_strategy = 0
            
            for strategy_name, conditions in strategies.items():
                current_strategy += 1
                self.statusBar().showMessage(f"正在执行{strategy_name}... ({current_strategy}/{total_strategies})")
                QApplication.processEvents()
                logger.info(f"开始执行策略: {strategy_name}")
                
                try:
                    result_stocks = self._execute_single_strategy(strategy_name, conditions, target_date_str)
                    strategy_results[strategy_name] = result_stocks
                    logger.info(f"{strategy_name} 选股完成，共选出 {len(result_stocks)} 只股票")
                except Exception as e:
                    logger.error(f"执行策略 {strategy_name} 失败: {e}", exc_info=True)
                    strategy_results[strategy_name] = []
                    QMessageBox.warning(self, "策略执行警告", f"策略 {strategy_name} 执行失败: {e}")
            
            # 显示对比结果
            logger.info("开始显示策略对比结果")
            self._show_strategy_comparison_dialog(strategy_results, target_date_str)
            
            self.statusBar().showMessage("策略对比选股完成", 3000)
            logger.info("策略对比选股完成")
            
        except Exception as e:
            logger.error(f"策略对比选股失败: {e}", exc_info=True)
            QMessageBox.critical(self, "错误", f"策略对比选股失败: {e}")
            self.statusBar().showMessage("策略对比选股失败", 5000)
    
    def _execute_single_strategy(self, strategy_name, conditions, target_date_str):
        """执行单个策略的选股"""
        try:
            logger.info(f"开始执行策略: {strategy_name}, 条件数量: {len(conditions)}")
            
            # 解析条件
            parsed_conditions = []
            for condition_text in conditions:
                try:
                    indicator1, condition, indicator2, use_value, value = _parse_single_condition_helper(condition_text)
                    if indicator1 and condition:
                        parsed_conditions.append({
                            'indicator1': indicator1, 'condition': condition, 'indicator2': indicator2,
                            'use_value': use_value, 'value': value, 'original_text': condition_text
                        })
                        logger.debug(f"条件解析成功: {condition_text}")
                    else:
                        logger.warning(f"条件解析失败: {condition_text}")
                except Exception as e:
                    logger.error(f"解析条件时出错 '{condition_text}': {e}")
            
            if not parsed_conditions:
                logger.warning(f"{strategy_name} 所有条件解析失败")
                return []
                
            logger.info(f"{strategy_name} 成功解析 {len(parsed_conditions)} 个条件")
            
            # 执行选股逻辑，使用与主选股功能相同的逻辑
            selected_stocks = []
            stocks_to_process = self.available_stocks[:50]  # 限制处理数量以提高速度（减少到50）
            logger.info(f"开始处理 {len(stocks_to_process)} 只股票")
            
            processed_count = 0
            success_count = 0
            
            for stock_code in stocks_to_process:
                try:
                    processed_count += 1
                    
                    # 使用现有的任务参数格式
                    task_params = {
                        'stock_code': stock_code,
                        'target_date_str': target_date_str,
                        'conditions_parsed': parsed_conditions,
                        'data_dir': self.data_dir
                    }
                    
                    # 调用现有的选股任务函数
                    stock_code_result, result = _process_single_stock_for_selection_task(task_params)
                    
                    # 如果满足条件，添加到结果中
                    if result.get('met_conditions'):
                        selected_stocks.append({
                            '股票代码': stock_code,
                            '策略': strategy_name,
                            '日期': target_date_str
                        })
                        success_count += 1
                        logger.debug(f"股票 {stock_code} 满足 {strategy_name} 条件")
                
                except Exception as e:
                    logger.debug(f"处理股票 {stock_code} 时出错: {e}")
                    continue
            
            logger.info(f"{strategy_name} 选股完成: 处理 {processed_count} 只股票，选出 {success_count} 只")
            return selected_stocks
            
        except Exception as e:
            logger.error(f"执行{strategy_name}选股失败: {e}", exc_info=True)
            return []
    
    def _show_strategy_comparison_dialog(self, strategy_results, target_date_str):
        """显示策略对比结果的弹窗"""
        try:
            # 创建对话框
            dialog = QDialog(self)
            dialog.setWindowTitle(f"策略对比选股结果 - {target_date_str}")
            dialog.resize(1200, 600)
            
            # 创建布局
            layout = QVBoxLayout(dialog)
            
            # 添加标题信息
            info_label = QLabel(f"选股日期: {target_date_str}")
            info_label.setStyleSheet("font-weight: bold; font-size: 14px; margin: 10px;")
            layout.addWidget(info_label)
            
            # 创建水平布局来放置3列
            columns_layout = QHBoxLayout()
            
            # 为每个策略创建一列
            for strategy_name, results in strategy_results.items():
                # 创建策略组
                strategy_group = QGroupBox(f"{strategy_name} ({len(results)}只)")
                strategy_layout = QVBoxLayout(strategy_group)
                
                # 创建列表显示选中的股票
                stock_list = QListWidget()
                stock_list.setMinimumWidth(300)
                
                # 添加选中的股票到列表
                for stock_info in results:
                    stock_code = stock_info['股票代码']
                    stock_list.addItem(stock_code)
                
                strategy_layout.addWidget(stock_list)
                columns_layout.addWidget(strategy_group)
            
            layout.addLayout(columns_layout)
            
            # 添加统计信息
            stats_layout = QHBoxLayout()
            total_breakthrough = len(strategy_results.get("突破选股", []))
            total_pullback = len(strategy_results.get("回踩选股", []))
            total_shortstep = len(strategy_results.get("短踩选股", []))
            
            stats_label = QLabel(f"统计: 突破选股 {total_breakthrough}只 | 回踩选股 {total_pullback}只 | 短踩选股 {total_shortstep}只")
            stats_label.setStyleSheet("color: blue; font-size: 12px; margin: 10px;")
            stats_layout.addWidget(stats_label)
            layout.addLayout(stats_layout)
            
            # 添加按钮
            button_layout = QHBoxLayout()
            
            # 导出按钮
            export_btn = QPushButton("导出结果")
            export_btn.clicked.connect(lambda: self._export_strategy_comparison(strategy_results, target_date_str))
            button_layout.addWidget(export_btn)
            
            # 关闭按钮
            close_btn = QPushButton("关闭")
            close_btn.clicked.connect(dialog.accept)
            button_layout.addWidget(close_btn)
            
            layout.addLayout(button_layout)
            
            # 显示对话框
            dialog.exec()
            
        except Exception as e:
            logger.error(f"显示策略对比结果失败: {e}", exc_info=True)
            QMessageBox.critical(self, "错误", f"显示结果失败: {e}")
    
    def _export_strategy_comparison(self, strategy_results, target_date_str):
        """导出策略对比结果"""
        try:
            # 选择保存文件
            file_path, _ = QFileDialog.getSaveFileName(
                self, 
                "保存策略对比结果", 
                f"策略对比_{target_date_str}.csv",
                "CSV文件 (*.csv)"
            )
            
            if file_path:
                # 准备导出数据
                export_data = []
                for strategy_name, results in strategy_results.items():
                    for stock_info in results:
                        export_data.append({
                            '股票代码': stock_info['股票代码'],
                            '策略': strategy_name,
                            '日期': target_date_str
                        })
                
                # 创建DataFrame并保存
                df = pd.DataFrame(export_data)
                df.to_csv(file_path, index=False, encoding='utf-8-sig')
                
                QMessageBox.information(self, "导出成功", f"结果已保存到: {file_path}")
                logger.info(f"策略对比结果已导出到: {file_path}")
        
        except Exception as e:
            logger.error(f"导出策略对比结果失败: {e}", exc_info=True)
            QMessageBox.critical(self, "导出失败", f"导出失败: {e}")

    def get_previous_trading_day(self, current_date, stock_data=None):
        """获取前一个交易日"""
        try:
            current_dt = pd.to_datetime(current_date)
            # 向前查找最近的交易日（最多查找7天）
            for i in range(1, 8):
                test_date = current_dt - pd.Timedelta(days=i)
                # 如果提供了股票数据，检查该日期是否存在
                if stock_data is not None and not stock_data.empty:
                    if test_date in stock_data.index:
                        return test_date
                else:
                    # 简单的工作日检查（排除周末）
                    if test_date.weekday() < 5:  # 0-4 表示周一到周五
                        return test_date
            return None
        except Exception as e:
            logger.warning(f"获取前一个交易日失败: {e}")
            return None

def main():
    app = QApplication(sys.argv)
    # 使用绝对路径确保无论从哪个目录启动都能正确找到数据
    script_dir = os.path.dirname(os.path.abspath(__file__))  # 获取脚本所在目录
    data_dir = os.path.join(script_dir, "data")  # 数据在同级的data目录下
    ui = ConditionalStockSelectionUI(data_dir=data_dir) 
    ui.show(); sys.exit(app.exec())

if __name__ == "__main__":
    if not logger.handlers: # Ensure logger is configured if run directly
        # This block might be redundant if global logger config runs first, but good for safety.
        _main_handler = logging.StreamHandler(sys.stdout)
        _main_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s (%(filename)s:%(lineno)d)')
        _main_handler.setFormatter(_main_formatter)
        # Add handler to the root logger or specific loggers as needed.
        # For simplicity, reconfigure the "conditional_stock_selection" logger if it was missed.
        logger.addHandler(_main_handler)
        logger.setLevel(logging.DEBUG)
        logger.info("Logger configured for direct run of conditional_stock_selection_ui.py.")
    main() 
