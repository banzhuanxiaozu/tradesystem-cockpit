import os
import re
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import tushare as ts
from typing import Callable, Dict, Iterable, List, Optional, Tuple


TUSHARE_CLIENT: Optional[ts.pro.client.DataApi] = None
_INDEX_INFO_CACHE: Dict[str, Dict[str, str]] = {}
_INDEX_INFO_LOADED = False

# 部分指数在 index_basic 有代码，但 index_daily 无数据；这里提供少量“可回填”的替代 ts_code。
# 规则：先尝试原始 ts_code，若无数据再尝试 fallback。
_TS_CODE_FALLBACKS: Dict[str, List[str]] = {
    # 930605.CSI(中国互联网30(USD)) 在 index_daily 无数据，但 H20605.CSI(中国互联网30(全)USD) 有数据
    "930605": ["H20605.CSI"],
}


class TuShareRateLimiter:
    def __init__(self, min_interval_seconds: float) -> None:
        self._min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._lock = threading.Lock()
        self._next_time = 0.0

    def wait(self) -> None:
        if self._min_interval_seconds <= 0:
            return

        with self._lock:
            now = time.monotonic()
            wait_seconds = max(0.0, self._next_time - now)
            self._next_time = max(self._next_time, now) + self._min_interval_seconds

        if wait_seconds > 0:
            time.sleep(wait_seconds)


_RATE_LIMITER = TuShareRateLimiter(float(os.getenv("TUSHARE_MIN_INTERVAL_SECONDS", "0.35")))
_MAX_RETRIES = max(1, int(os.getenv("TUSHARE_MAX_RETRIES", "5")))


def _should_retry_tushare_error(exc: Exception) -> bool:
    message = str(exc)
    lowered = message.lower()
    if "超时" in message or "timeout" in lowered:
        return True
    if "每分钟" in message and ("超" in message or "限制" in message or "次数" in message):
        return True
    if "频率" in message or "访问过于频繁" in message:
        return True
    if "http" in lowered and ("429" in lowered or "502" in lowered or "503" in lowered or "504" in lowered):
        return True
    return False


def call_tushare_api(api: Callable[..., pd.DataFrame], api_name: str, **kwargs) -> pd.DataFrame:
    """统一封装 TuShare 接口调用：全局限频 + 重试退避。"""
    last_exc: Optional[Exception] = None
    for attempt in range(1, _MAX_RETRIES + 1):
        _RATE_LIMITER.wait()
        try:
            df = api(**kwargs)
            return df if df is not None else pd.DataFrame()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < _MAX_RETRIES and _should_retry_tushare_error(exc):
                backoff = min(60.0, 1.2 * (2 ** (attempt - 1)))
                print(f"[WARN] TuShare {api_name} 调用失败（{attempt}/{_MAX_RETRIES}）：{exc}，{backoff:.1f}s 后重试")
                time.sleep(backoff)
                continue
            break
    raise RuntimeError(f"TuShare {api_name} 调用失败：{last_exc}") from last_exc


def load_tushare_token() -> str:
    """读取 Tushare token（优先环境变量，其次仓库根目录的 .tushare_token 文件）。"""
    env_token = os.getenv("TUSHARE_TOKEN", "").strip()
    if env_token:
        return env_token

    token_path = Path(__file__).resolve().parents[1] / ".tushare_token"
    if token_path.exists():
        token = token_path.read_text(encoding="utf-8").strip()
        if token:
            return token
    raise RuntimeError("未找到 Tushare token，请在环境变量 TUSHARE_TOKEN 或项目根目录 .tushare_token 中配置。")


def init_tushare_client() -> Optional[ts.pro.client.DataApi]:
    """初始化 Tushare Pro 客户端（仅执行一次）。"""
    global TUSHARE_CLIENT
    if TUSHARE_CLIENT is not None:
        return TUSHARE_CLIENT

    try:
        token = load_tushare_token()
        ts.set_token(token)
        TUSHARE_CLIENT = ts.pro_api(token)
        return TUSHARE_CLIENT
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] 初始化 Tushare 客户端失败: {exc}")
        TUSHARE_CLIENT = None
        return None


def get_tushare_client() -> ts.pro.client.DataApi:
    """获取已初始化的 Tushare 客户端，若失败则抛出异常。"""
    client = init_tushare_client()
    if client is None:
        raise RuntimeError("Tushare 客户端未就绪，无法执行数据请求。")
    return client


def ensure_index_info_cache():
    """加载常见市场的指数基础信息，供代码与 ts_code 映射使用。"""
    global _INDEX_INFO_CACHE, _INDEX_INFO_LOADED
    if _INDEX_INFO_LOADED:
        return

    client = get_tushare_client()
    # 覆盖常用指数市场：A股主板/深市/中证/申万 + 国证/中金/其它 + MSCI
    markets = ["SSE", "SZSE", "CSI", "SW", "CNI", "CICC", "OTH", "MSCI"]
    frames = []
    for market in markets:
        try:
            df = call_tushare_api(
                client.index_basic,
                "index_basic",
                market=market,
                fields="ts_code,name,market,publisher,category",
            )
            if df is not None and not df.empty:
                frames.append(df)
                print(f"[INFO] 已加载 {market} 市场 {len(df)} 条指数基础信息")
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] 获取市场 {market} 指数列表失败: {exc}")

    cache: Dict[str, Dict[str, str]] = {}
    if frames:
        combined = pd.concat(frames, ignore_index=True)
        combined["raw_code"] = combined["ts_code"].str.split(".").str[0].str.upper()

        for row in combined.itertuples():
            raw_code = getattr(row, "raw_code", "")
            if not raw_code:
                continue
            ts_code = str(getattr(row, "ts_code")).upper()
            # 避免不同 market 之间重复覆盖：优先保留先加载市场的记录
            if raw_code in cache:
                continue
            cache[raw_code] = {
                "ts_code": ts_code,
                "name": getattr(row, "name"),
                "market": getattr(row, "market"),
                "publisher": getattr(row, "publisher"),
                "category": getattr(row, "category"),
                "source": "sw" if getattr(row, "market") == "SW" or ts_code.endswith(".SI") else "index",
            }
    _INDEX_INFO_CACHE = cache
    _INDEX_INFO_LOADED = True


def resolve_index_metadata(index_code: str) -> Optional[Dict[str, str]]:
    """根据指数代码解析对应的 Tushare ts_code 及数据源类型。"""
    ensure_index_info_cache()
    raw_code = str(index_code).strip().upper()
    if not raw_code:
        return None

    cached = _INDEX_INFO_CACHE.get(raw_code)
    if cached:
        return cached

    candidates = []
    if raw_code.startswith("8") and len(raw_code) == 6:
        candidates.append(f"{raw_code}.SI")
    elif raw_code.startswith("H") and len(raw_code) == 6:
        candidates.append(f"{raw_code}.CSI")
    elif raw_code.startswith("399") and len(raw_code) == 6:
        candidates.extend([f"{raw_code}.SZ", f"{raw_code}.CSI"])
    elif raw_code.isdigit() and len(raw_code) == 6:
        candidates.extend(
            [
                f"{raw_code}.SH",
                f"{raw_code}.SZ",
                f"{raw_code}.CSI",
                f"{raw_code}.CNI",
                f"{raw_code}.CICC",
                f"{raw_code}.OTH",
                f"{raw_code}.MI",
            ]
        )
    else:
        candidates.extend(
            [
                f"{raw_code}.CSI",
                f"{raw_code}.CNI",
                f"{raw_code}.SZ",
                f"{raw_code}.SH",
                f"{raw_code}.CICC",
                f"{raw_code}.OTH",
                f"{raw_code}.MI",
            ]
        )

    client = get_tushare_client()
    for ts_code in candidates:
        try:
            df = call_tushare_api(
                client.index_basic,
                "index_basic",
                ts_code=ts_code,
                fields="ts_code,name,market,publisher,category",
            )
            if df is not None and not df.empty:
                row = df.iloc[0]
                normalized_code = str(row["ts_code"]).split(".")[0].upper()
                info = {
                    "ts_code": str(row["ts_code"]).upper(),
                    "name": row["name"],
                    "market": row["market"],
                    "publisher": row["publisher"],
                    "category": row["category"],
                    "source": "sw" if row["market"] == "SW" or str(row["ts_code"]).upper().endswith(".SI") else "index",
                }
                _INDEX_INFO_CACHE[normalized_code] = info
                if normalized_code != raw_code:
                    _INDEX_INFO_CACHE[raw_code] = info
                return info
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] 使用候选 ts_code {ts_code} 获取指数基础信息失败: {exc}")

    # 部分中证固收等指数（如 Hxxxx）不在 index_basic 中，但可通过 index_daily_vip 获取
    if raw_code.startswith("H") and len(raw_code) == 6:
        info = {
            "ts_code": f"{raw_code}.CSI",
            "name": raw_code,
            "market": "CSI",
            "publisher": "",
            "category": "",
            "source": "index",
            "prefer_vip": "1",
        }
        _INDEX_INFO_CACHE[raw_code] = info
        return info

    return None

def get_indices_from_excel():
    """从本地Excel文件读取指数列表"""
    try:
        def normalize_index_code(value) -> str:
            text = "" if pd.isna(value) else str(value)
            text = text.strip().upper()
            text = re.sub(r"\.0+$", "", text)
            if text.isdigit() and len(text) < 6:
                text = text.zfill(6)
            return text

        # 获取当前脚本所在目录，然后构建相对路径
        script_dir = os.path.dirname(os.path.abspath(__file__))

        # 读取申万指数.xlsx (先处理申万指数)
        sw_excel_path = os.path.join(script_dir, "代码清单", "申万指数.xlsx")
        sw_df = pd.DataFrame()
        if os.path.exists(sw_excel_path):
            sw_indices_df = pd.read_excel(sw_excel_path)
            # 申万指数文件的列名为"证券代码"和"证券名称"
            sw_df = pd.DataFrame({
                'index_code': sw_indices_df['证券代码'].map(normalize_index_code).str.replace('.SL', '', regex=False),
                'index_name': sw_indices_df['证券名称'].astype(str).fillna("")
            })
            print(f"[OK] 从申万指数.xlsx读取了 {len(sw_df)} 个指数，已去除.SL后缀")
        else:
            print(f"[INFO] 未找到文件 {sw_excel_path}")

        # 读取ETF代码.xlsx (后处理ETF代码)
        etf_excel_path = os.path.join(script_dir, "代码清单", "ETF代码.xlsx")
        etf_df = pd.DataFrame()
        if os.path.exists(etf_excel_path):
            etf_indices_df = pd.read_excel(etf_excel_path)
            code_column = '指数代码'
            name_column = etf_indices_df.columns[1]
            etf_df = pd.DataFrame({
                'index_code': etf_indices_df[code_column].map(normalize_index_code),
                'index_name': etf_indices_df[name_column].astype(str).fillna("")
            })
            print(f"[OK] 从ETF代码.xlsx读取了 {len(etf_df)} 个指数")
        else:
            print(f"[INFO] 未找到文件 {etf_excel_path}")

        # 合并两个DataFrame (申万指数在前，ETF代码在后)
        if not sw_df.empty and not etf_df.empty:
            result_df = pd.concat([sw_df, etf_df], ignore_index=True)
        elif not sw_df.empty:
            result_df = sw_df
        elif not etf_df.empty:
            result_df = etf_df
        else:
            print("[ERROR] 未能读取任何指数文件")
            return pd.DataFrame()

        # 去重处理
        result_df = result_df.drop_duplicates(subset=['index_code'], keep='first')

        # 移除已知不支持/无数据的指数，避免后续更新/回测反复提示
        excluded_codes = {"746059", "000201"}
        before_count = len(result_df)
        result_df = result_df[~result_df["index_code"].isin(excluded_codes)].reset_index(drop=True)
        removed = before_count - len(result_df)
        if removed:
            print(f"[INFO] 已从更新列表移除 {removed} 个不支持指数: {', '.join(sorted(excluded_codes))}")

        print(f"[OK] 合并后共 {len(result_df)} 个指数（已去重）")

        return result_df
    except Exception as e:
        print(f"[ERROR] 读取Excel文件时出错: {e}")
        return pd.DataFrame()

def get_csi_indices():
    """获取所有中证指数列表（兼容保留，基于 Tushare）。"""
    try:
        client = get_tushare_client()
        df = client.index_basic(market="CSI", fields="ts_code,name,market,publisher,category")
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.copy()
        df["index_code"] = df["ts_code"].str.split(".").str[0].str.upper()
        return df
    except Exception as e:
        print(f"获取中证指数列表时出错: {e}")
        return pd.DataFrame()

def get_latest_data(index_code, index_name, start_date, end_date):
    """获取单个指数的最新数据（Tushare 版本）。"""
    try:
        raw_code = str(index_code).strip().upper()
        metadata = resolve_index_metadata(index_code)
        if not metadata:
            return pd.DataFrame(), f"未找到指数 {index_name}({index_code}) 对应的 Tushare ts_code"

        client = get_tushare_client()
        fetch_kwargs = {"ts_code": metadata["ts_code"], "start_date": start_date, "end_date": end_date}

        apis_to_try: List[Tuple[str, Callable[..., pd.DataFrame]]] = []
        if metadata.get("source") == "sw":
            apis_to_try.append(("sw_daily", client.sw_daily))
        else:
            prefer_vip = str(metadata.get("prefer_vip", "")).strip() not in ("", "0", "False", "false")
            if prefer_vip:
                apis_to_try.append(("index_daily_vip", client.index_daily_vip))
            apis_to_try.append(("index_daily", client.index_daily))
            if not prefer_vip:
                apis_to_try.append(("index_daily_vip", client.index_daily_vip))

        ts_codes_to_try = [fetch_kwargs["ts_code"]]
        for fallback_ts_code in _TS_CODE_FALLBACKS.get(raw_code, []):
            fallback_ts_code = str(fallback_ts_code).strip().upper()
            if fallback_ts_code and fallback_ts_code not in ts_codes_to_try:
                ts_codes_to_try.append(fallback_ts_code)

        df = pd.DataFrame()
        errors: List[str] = []
        used_ts_code = fetch_kwargs["ts_code"]
        for ts_code in ts_codes_to_try:
            fetch_kwargs["ts_code"] = ts_code
            for api_name, api in apis_to_try:
                try:
                    df = call_tushare_api(api, api_name, **fetch_kwargs)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{api_name}({ts_code}): {exc}")
                    continue

                if df is not None and not df.empty:
                    used_ts_code = ts_code
                    break

            if df is not None and not df.empty:
                break

        if df is None:
            df = pd.DataFrame()

        if df is None or df.empty:
            details = f"（尝试: {', '.join([name for name, _ in apis_to_try])}；ts_code: {', '.join(ts_codes_to_try)}）"
            if errors:
                details += f" | 错误: {'; '.join(errors[:3])}"
            return pd.DataFrame(), f"指数 {index_name}({index_code}) 在 {start_date} 至 {end_date} 期间没有可用数据{details}"

        df = df.copy()
        df["trade_date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d", errors="coerce")
        df = df.dropna(subset=["trade_date"])
        if df.empty:
            return pd.DataFrame(), f"指数 {index_name}({index_code}) 日期字段解析失败"

        df = df.sort_values("trade_date").reset_index(drop=True)
        df["date"] = df["trade_date"].dt.strftime("%Y-%m-%d")

        # 数值字段标准化
        for col in ["open", "high", "low", "close"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        if "vol" in df.columns:
            df["volume"] = pd.to_numeric(df["vol"], errors="coerce")
        else:
            df["volume"] = pd.NA

        if "amount" in df.columns:
            df["amount"] = pd.to_numeric(df["amount"], errors="coerce") * 1000.0
        else:
            df["amount"] = pd.NA

        # 计算振幅
        pre_close = None
        if "pre_close" in df.columns:
            pre_close = pd.to_numeric(df["pre_close"], errors="coerce")
        elif "change" in df.columns:
            pre_close = df["close"] - pd.to_numeric(df["change"], errors="coerce")

        if pre_close is not None:
            safe_pre_close = pre_close.replace(0, pd.NA)
            df["振幅"] = ((df["high"] - df["low"]) / safe_pre_close).mul(100)
        else:
            df["振幅"] = pd.NA

        # 涨跌幅和涨跌额
        pct_col = "pct_chg" if "pct_chg" in df.columns else ("pct_change" if "pct_change" in df.columns else None)
        if pct_col:
            df["涨跌幅"] = pd.to_numeric(df[pct_col], errors="coerce")
        else:
            df["涨跌幅"] = df["close"].pct_change().mul(100)

        if "change" in df.columns:
            df["涨跌额"] = pd.to_numeric(df["change"], errors="coerce")
        else:
            df["涨跌额"] = df["close"].diff()

        df["涨跌幅"] = df["涨跌幅"].fillna(0)
        df["涨跌额"] = df["涨跌额"].fillna(0)

        df["指数代码"] = index_code
        df["指数名称"] = index_name

        keep_cols = ["date", "open", "close", "high", "low", "volume", "amount", "振幅", "涨跌幅", "涨跌额", "指数代码", "指数名称"]
        for col in keep_cols:
            if col not in df.columns:
                df[col] = pd.NA

        df = df[keep_cols]

        ts_code_note = ""
        if used_ts_code and used_ts_code.upper() != str(metadata.get("ts_code", "")).upper():
            ts_code_note = f"（使用替代 ts_code: {used_ts_code}）"
        return df, f"成功获取 {index_name}({index_code}) 的数据，共 {len(df)} 条记录{ts_code_note}"
    except Exception as e:
        return pd.DataFrame(), f"获取指数 {index_name}({index_code}) 的最新数据时出错: {e}"

def get_last_date(file_path):
    """获取CSV文件中的最后一个日期"""
    try:
        if not os.path.exists(file_path):
            return None
        
        df = pd.read_csv(file_path)
        if df.empty:
            return None
        
        # 确保日期列存在
        if 'date' in df.columns:
            # 将日期转换为datetime格式
            df['date'] = pd.to_datetime(df['date'])
            # 获取最新日期
            last_date = df['date'].max()
            
            # 获取当前日期，确保总是获取包括今天在内的日期范围
            current_date = datetime.now().date()
            if last_date.date() >= current_date:
                # 如果最后日期是今天或未来，返回昨天的日期，确保重新获取今天的数据
                return (current_date - timedelta(days=1)).strftime('%Y%m%d')
            
            # 返回下一个日期作为起始日期
            next_date = last_date + timedelta(days=1)
            return next_date.strftime('%Y%m%d')
        
        return None
    except Exception as e:
        print(f"读取文件 {file_path} 获取最后日期时出错: {e}")
        return None

def process_index(args):
    """处理单个指数数据的函数，用于顺序执行"""
    index_code, index_name, start_date, end_date, index_file, output_dir = args
    
    result = {
        "index_code": index_code,
        "index_name": index_name,
        "new_df": pd.DataFrame(),
        "message": "",
        "updated": False
    }
    
    # 如果起始日期大于结束日期，跳过
    if start_date > end_date:
        result["message"] = f"指数 {index_name}({index_code}) 数据已是最新，无需更新"
        return result
    
    # 获取最新数据
    new_df, message = get_latest_data(index_code, index_name, start_date, end_date)
    result["message"] = message
    
    if not new_df.empty:
        # 清理全为空值的记录，避免后续 concat 出现 FutureWarning
        clean_new_df = new_df.dropna(how="all")
        clean_new_df = clean_new_df.drop(columns=["换手率"], errors="ignore")
        if clean_new_df.empty:
            result["message"] += " | 获取的数据仅包含空值记录，已跳过更新"
            return result

        result["new_df"] = clean_new_df
        result["updated"] = True
        
        # 获取当前时间
        current_time = datetime.now()
        current_date = current_time.strftime('%Y-%m-%d')
        
        # 如果文件已存在，读取现有数据
        if os.path.exists(index_file):
            try:
                existing_df = pd.read_csv(index_file).dropna(how="all")
                existing_df = existing_df.drop(columns=["换手率"], errors="ignore")
                if existing_df.empty:
                    combined_df = clean_new_df.copy()
                else:
                    combined_df = pd.concat([existing_df, clean_new_df], ignore_index=True)
                
                # 将日期转换为datetime格式用于处理
                combined_df['date'] = pd.to_datetime(combined_df['date'])
                
                # 始终使用最新数据（覆盖模式）
                combined_df = combined_df.drop_duplicates(subset=['date'], keep='last')
                result["message"] += f" | 更新并覆盖当日({current_date})数据"
                
                # 按日期排序
                combined_df = combined_df.sort_values('date')
                if index_code.startswith('8'):
                    combined_df['close'] = pd.to_numeric(combined_df['close'], errors='coerce')
                    combined_df['涨跌幅'] = combined_df['close'].pct_change().mul(100)
                    combined_df['涨跌幅'] = combined_df['涨跌幅'].fillna(0)
                # 将日期转回字符串格式
                combined_df['date'] = combined_df['date'].dt.strftime('%Y-%m-%d')
                
                # 保存合并后的数据
                combined_df.to_csv(index_file, index=False, encoding='utf-8-sig')
            except Exception as e:
                result["message"] += f" | 更新文件时出错: {e}"
                result["updated"] = False
        else:
            # 文件不存在，直接保存新数据
            clean_new_df.to_csv(index_file, index=False, encoding='utf-8-sig')
    
    return result


def process_index_with_logging(position: int, total: int, args):
    """包装 process_index，增加进度输出。"""
    index_code, index_name = args[0], args[1]
    print(f"正在处理第 {position}/{total} 个: {index_name}({index_code})...")
    return process_index(args)


def update_index_data(selected_codes: Optional[Iterable[str]] = None, max_workers: Optional[int] = None):
    """更新所有指数的最新数据（支持多市场 + 并行）。"""
    try:
        get_tushare_client()
        ensure_index_info_cache()
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] 无法初始化 Tushare 客户端: {exc}")
        return

    # 设置数据目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, "csi_data")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建数据目录: {output_dir}")
    
    # 设置当前日期作为结束日期
    end_date = datetime.now().strftime('%Y%m%d')
    
    # 从Excel文件获取指数列表
    print("从Excel文件读取指数列表...")
    indices_df = get_indices_from_excel()
    
    if indices_df.empty:
        print("未能从Excel文件获取指数列表，请检查文件是否存在且格式正确")
        return
    
    if selected_codes:
        selected_set = {str(code).strip().upper() for code in selected_codes if str(code).strip()}
        indices_df = indices_df[indices_df["index_code"].astype(str).str.upper().isin(selected_set)]
        indices_df = indices_df.reset_index(drop=True)
        print(f"已按 --codes 过滤，剩余 {len(indices_df)} 个指数需要更新")
    else:
        print(f"共找到 {len(indices_df)} 个需要更新的指数")
    
    # 准备单线程处理的参数
    process_args = []
    
    # 获取当前日期，用于确保总是获取今天的数据
    # 遍历所有指数准备参数
    for _, row in indices_df.iterrows():
        index_code = row['index_code']
        index_name = row['index_name']
        
        # 构建指数数据文件路径，使用"代码-名称"格式
        index_file = os.path.join(output_dir, f"{index_code}-{index_name}.csv")
        
        # 获取最后更新日期
        last_date = get_last_date(index_file)
        
        # 如果没有最后日期(文件不存在)，使用默认起始日期
        if last_date is None:
            # 尝试检查是否存在旧格式文件（只用代码命名的文件）
            old_format_file = os.path.join(output_dir, f"{index_code}.csv")
            if os.path.exists(old_format_file):
                # 如果旧文件存在，则重命名为新格式
                print(f"检测到旧格式文件: {old_format_file}, 重命名为新格式")
                try:
                    os.rename(old_format_file, index_file)
                    last_date = get_last_date(index_file)
                    if last_date is None:
                        start_date = "20000101"
                    else:
                        start_date = last_date
                except Exception as e:
                    print(f"重命名文件时出错: {e}")
                    start_date = "20000101"
            else:
                start_date = "20000101"
        else:
            # 检查是否需要覆盖当日数据
            today_date = datetime.now().date()
            # 将last_date转换为datetime对象进行比较
            try:
                last_date_obj = datetime.strptime(last_date, '%Y%m%d').date()
                # 如果最后日期是今天，则从昨天开始获取数据以确保覆盖今天的数据
                if last_date_obj >= today_date:
                    yesterday = (today_date - timedelta(days=1)).strftime('%Y%m%d')
                    start_date = yesterday
                    print(f"将重新获取并覆盖指数 {index_name}({index_code}) 的当日数据")
                else:
                    start_date = last_date
            except:
                # 如果日期格式转换失败，直接使用last_date
                start_date = last_date
        
        process_args.append((index_code, index_name, start_date, end_date, index_file, output_dir))
    
    # 创建一个用于保存所有新数据的列表
    all_new_data = []
    updated_indices_count = 0
    total_tasks = len(process_args)
    if total_tasks == 0:
        print("没有可处理的指数任务。")
        return

    if max_workers is None:
        max_workers = int(os.getenv("TUSHARE_MAX_WORKERS", "8"))
    max_workers = max(1, min(int(max_workers), total_tasks))
    print(f"开始并行处理 {total_tasks} 个指数（{max_workers} 线程）...")

    results = [None] * total_tasks
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_pos = {}
        for pos, args in enumerate(process_args, start=1):
            future = executor.submit(process_index_with_logging, pos, total_tasks, args)
            future_to_pos[future] = pos - 1

        for future in as_completed(future_to_pos):
            pos = future_to_pos[future]
            index_code, index_name = process_args[pos][0], process_args[pos][1]
            try:
                results[pos] = future.result()
            except Exception as exc:
                print(f"处理 {index_name}({index_code}) 时出错: {exc}")
                results[pos] = {
                    "index_code": index_code,
                    "index_name": index_name,
                    "new_df": pd.DataFrame(),
                    "message": f"处理 {index_name}({index_code}) 时出错: {exc}",
                    "updated": False,
                }

    print("处理完成")

    # 处理结果
    missing_after_update = []
    for idx, result in enumerate(results):
        print(result["message"])
        if result["updated"] and not result["new_df"].empty:
            all_new_data.append(result["new_df"])
            updated_indices_count += 1
            continue

        index_file = process_args[idx][4]
        if not os.path.exists(index_file):
            missing_after_update.append(
                {
                    "index_code": result.get("index_code", ""),
                    "index_name": result.get("index_name", ""),
                    "reason": result.get("message", ""),
                    "expected_file": index_file,
                }
            )

    if missing_after_update:
        report_name = f"missing_indices_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        report_path = os.path.join(output_dir, report_name)
        pd.DataFrame(missing_after_update).to_csv(report_path, index=False, encoding="utf-8-sig")
        print(f"[WARN] 仍有 {len(missing_after_update)} 个指数缺少数据文件，已生成报告: {report_path}")
    
    # 更新合并的总文件
    if all_new_data:
        combined_file = os.path.join(output_dir, "all_custom_indices_data.csv")
        
        # 获取当前时间
        current_time = datetime.now()
        current_date = current_time.strftime('%Y-%m-%d')
        
        # 如果总文件存在，更新它
        if os.path.exists(combined_file):
            try:
                # 读取现有的总文件
                existing_combined_df = pd.read_csv(combined_file).dropna(how="all")
                existing_combined_df = existing_combined_df.drop(columns=["换手率"], errors="ignore")

                frames_to_concat = []
                if not existing_combined_df.empty:
                    frames_to_concat.append(existing_combined_df)

                for df in all_new_data:
                    cleaned_df = df.dropna(how="all")
                    cleaned_df = cleaned_df.drop(columns=["换手率"], errors="ignore")
                    if not cleaned_df.empty:
                        frames_to_concat.append(cleaned_df)

                if frames_to_concat:
                    # 合并新数据，忽略完全为空的 DataFrame，避免 pandas FutureWarning
                    new_combined_data = pd.concat(frames_to_concat, ignore_index=True)
                else:
                    new_combined_data = pd.DataFrame(columns=all_new_data[0].columns)
                new_combined_data = new_combined_data.drop(columns=["换手率"], errors="ignore")
                # 将日期转换为datetime格式用于处理
                new_combined_data['date'] = pd.to_datetime(new_combined_data['date'])
                
                # 始终使用最新数据（覆盖模式）
                new_combined_data = new_combined_data.drop_duplicates(subset=['date', '指数代码'], keep='last')
                print(f"更新并覆盖当日({current_date})数据")
                
                # 按日期和指数代码排序
                new_combined_data = new_combined_data.sort_values(['date', '指数代码'])
                # 将日期转回字符串格式
                new_combined_data['date'] = new_combined_data['date'].dt.strftime('%Y-%m-%d')
                
                # 保存更新后的总文件
                new_combined_data.to_csv(combined_file, index=False, encoding='utf-8-sig')
                print(f"已更新总数据文件: {combined_file}")
            except Exception as e:
                print(f"更新总数据文件时出错: {e}")
        else:
            # 如果总文件不存在，创建新的
            frames_to_concat = []
            for df in all_new_data:
                cleaned_df = df.dropna(how="all")
                cleaned_df = cleaned_df.drop(columns=["换手率"], errors="ignore")
                if not cleaned_df.empty:
                    frames_to_concat.append(cleaned_df)

            if frames_to_concat:
                new_combined_data = pd.concat(frames_to_concat, ignore_index=True)
            else:
                new_combined_data = pd.DataFrame(columns=all_new_data[0].columns)
            new_combined_data = new_combined_data.drop(columns=["换手率"], errors="ignore")
            new_combined_data.to_csv(combined_file, index=False, encoding='utf-8-sig')
            print(f"已创建总数据文件: {combined_file}")
        
        print(f"更新完成，共更新了 {updated_indices_count} 个指数的数据")
    else:
        print("没有获取到任何新数据，所有指数数据均为最新")

    print(f"更新完成，当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="使用 TuShare 更新指数数据到 csi_data/")
    parser.add_argument("--codes", nargs="*", default=None, help="只更新指定指数代码（空格分隔）")
    parser.add_argument("--max-workers", type=int, default=None, help="并行线程数（默认读取 TUSHARE_MAX_WORKERS）")
    args = parser.parse_args()

    print(f"开始更新指数数据，当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    update_index_data(selected_codes=args.codes, max_workers=args.max_workers)
