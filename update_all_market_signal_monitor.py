import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "交易仪表盘"))
from signal_logic import calculate_all_signals


def _setup_logger(base_dir: Path) -> logging.Logger:
    log_dir = base_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f'all_market_signal_update_{datetime.now().strftime("%Y%m%d")}.log'
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler()],
    )
    return logging.getLogger(__name__)


def _latest_trade_date(snapshot_dir: Path) -> str | None:
    if not snapshot_dir.exists():
        return None
    candidates = [p.stem for p in snapshot_dir.glob("*.parquet")]
    return max(candidates) if candidates else None


def _list_snapshot_dates(snapshot_dir: Path) -> list[str]:
    if not snapshot_dir.exists():
        return []
    dates = [p.stem for p in snapshot_dir.glob("*.parquet")]
    return sorted(dates)


def _load_latest_meta(meta_path: Path) -> dict:
    if not meta_path.exists():
        return {}
    try:
        with meta_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return {}


def _normalize_last_done(last_done: str | None, snapshot_dates: list[str]) -> str | None:
    if not last_done:
        return None
    if last_done in snapshot_dates:
        return last_done
    return None


def _expected_columns() -> list[str]:
    return [
        "code",
        "name",
        "industry",
        "industry_crowding",
        "industry_hot_level",
        "momentum_signal",
        "momentum_state",
        "percent_b",
        "squeeze",
        "volume_power",
        "energy_value",
        "spectrum_strength",
        "holding_state",
        "holding_days",
        "holding_return",
        "entry_date",
        "entry_price",
        "max_return",
        "max_drawdown",
        "max_return_date",
        "max_drawdown_date",
        "peak_price",
        "trough_price",
        "drawdown_days",
        "win_rate",
        "industry_strength",
        "industry_hot",
        "opportunity_hint",
        "last_signal",
        "last_signal_date",
        "sell_hint",
    ]


def _validate_output(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        data = pd.read_parquet(path)
    except Exception:
        return False
    if data.empty:
        return False
    return all(col in data.columns for col in _expected_columns())


def _get_daily_latest_date(daily_path: Path) -> str | None:
    try:
        data = pd.read_parquet(daily_path, columns=["trade_date"])
        if data.empty:
            return None
        return str(data["trade_date"].max())
    except Exception:
        return None


def _validate_date_alignment(latest_date: str, daily_path: Path) -> bool:
    daily_latest = _get_daily_latest_date(daily_path)
    if daily_latest is None:
        return False
    return daily_latest == latest_date


def _validate_sample_consistency(
    daily_path: Path,
    target_date: str,
    snapshot: pd.DataFrame,
    samples: int = 5,
) -> bool:
    if snapshot.empty:
        return False
    candidates = snapshot["code"].dropna().unique().tolist()
    if not candidates:
        return False
    rng = np.random.default_rng(20260126)
    sample_codes = rng.choice(candidates, size=min(samples, len(candidates)), replace=False)
    daily = pd.read_parquet(
        daily_path,
        columns=["ts_code", "trade_date", "open_qfq", "high_qfq", "low_qfq", "close_qfq", "vol"],
    )
    daily = daily[daily["trade_date"] <= target_date]
    daily = daily.sort_values(["ts_code", "trade_date"]).groupby("ts_code", sort=False).tail(140)

    for code in sample_codes:
        group = daily[daily["ts_code"] == code].dropna(subset=["close_qfq", "vol"])
        if len(group) < 90:
            continue
        history = group.rename(
            columns={
                "open_qfq": "Open",
                "high_qfq": "High",
                "low_qfq": "Low",
                "close_qfq": "Close",
                "vol": "Volume",
            }
        )
        signals = calculate_all_signals(history)
        last = signals.iloc[-1]
        row = snapshot[snapshot["code"] == code]
        if row.empty:
            return False
        row = row.iloc[0]
        if str(row["momentum_signal"]) != str(last["Momentum_Signal"]):
            return False
        if str(row["momentum_state"]) != str(last["Momentum_State"]):
            return False
        if bool(row["squeeze"]) != bool(last["Squeeze"]):
            return False
        if bool(row["volume_power"]) != bool(last["Volume_Power"]):
            return False
        if abs(float(row["percent_b"]) - float(last["Percent_B"] if pd.notna(last["Percent_B"]) else 0)) > 1e-6:
            return False
    return True


def _load_name_map(stock_list_path: Path) -> dict:
    if not stock_list_path.exists():
        return {}
    data = pd.read_parquet(stock_list_path, columns=["ts_code", "name"])
    return dict(zip(data["ts_code"], data["name"]))


def _load_industry_map(stock_list_path: Path) -> dict:
    if not stock_list_path.exists():
        return {}
    data = pd.read_parquet(stock_list_path, columns=["ts_code", "industry"])
    data["industry"] = data["industry"].fillna("-")
    return dict(zip(data["ts_code"], data["industry"]))


def _load_industry_crowding_map(base_dir: Path, latest_date: str) -> dict:
    crowding_path = base_dir / "总量策略" / "data" / "market_indicators" / "industry_crowding.pkl"
    if not crowding_path.exists():
        return {}
    try:
        data = pd.read_pickle(crowding_path)
    except Exception:
        return {}
    if not isinstance(data, pd.DataFrame) or "date" not in data.columns:
        return {}
    if "industry" not in data.columns or "crowding" not in data.columns:
        return {}
    dates = data["date"]
    if isinstance(dates.iloc[0], (pd.Timestamp, datetime)):
        data = data.assign(date=dates.dt.strftime("%Y%m%d"))
    else:
        data = data.assign(date=dates.astype(str))
    latest = data[data["date"] == latest_date]
    if latest.empty:
        return {}
    return dict(zip(latest["industry"], latest["crowding"]))


def _build_rows(daily_path: Path, latest_date: str, industry_map: dict) -> pd.DataFrame:
    columns = [
        "ts_code",
        "trade_date",
        "open_qfq",
        "high_qfq",
        "low_qfq",
        "close_qfq",
        "pre_close_qfq",
        "vol",
    ]
    lookback_days = 240
    start_date = None
    try:
        latest_dt = datetime.strptime(latest_date, "%Y%m%d")
        start_date = (latest_dt - pd.Timedelta(days=lookback_days)).strftime("%Y%m%d")
    except Exception:
        start_date = None

    try:
        if start_date:
            daily = pd.read_parquet(
                daily_path,
                columns=columns,
                filters=[("trade_date", ">=", start_date)],
            )
        else:
            daily = pd.read_parquet(daily_path, columns=columns)
    except Exception:
        daily = pd.read_parquet(daily_path, columns=columns)

    daily = daily[daily["trade_date"] <= latest_date]
    daily = daily.sort_values(["ts_code", "trade_date"])
    daily = daily.groupby("ts_code", sort=False).tail(140)

    latest_slice = daily[daily["trade_date"] == latest_date].copy()
    latest_slice["industry"] = latest_slice["ts_code"].map(industry_map).fillna("-")
    latest_slice["return"] = (
        latest_slice["close_qfq"] / latest_slice["pre_close_qfq"].replace(0, np.nan) - 1.0
    )
    industry_strength = latest_slice.groupby("industry")["return"].mean().dropna().to_dict()
    industry_crowding = _load_industry_crowding_map(BASE_DIR, latest_date)

    strength_rank = pd.Series(industry_strength).sort_values(ascending=False)
    crowding_rank = pd.Series(industry_crowding).sort_values(ascending=False)
    top_strength = set(strength_rank.head(10).index.tolist())
    top_crowding = set(crowding_rank.head(10).index.tolist())

    rows = []
    for code, group in daily.groupby("ts_code", sort=False):
        group = group.dropna(subset=["close_qfq", "vol"])
        if len(group) < 90:
            continue
        history = group.rename(
            columns={
                "open_qfq": "Open",
                "high_qfq": "High",
                "low_qfq": "Low",
                "close_qfq": "Close",
                "vol": "Volume",
            }
        )
        signals = calculate_all_signals(history)
        signals = signals.assign(trade_date=group["trade_date"].values)
        last = signals.iloc[-1]
        if pd.isna(last["Buy_Line"]) or pd.isna(last["Sell_Line"]) or pd.isna(last["Close"]):
            continue
        spectrum_strength = float(
            np.clip(abs(last["Buy_Line"] - last["Sell_Line"]) / max(last["Close"], 1e-6), 0, 1)
        )
        holding_state = "空仓"
        holding_days = 0
        holding_return = 0.0
        entry_date = "-"
        entry_price = 0.0
        max_return = 0.0
        max_drawdown = 0.0
        max_return_date = "-"
        max_drawdown_date = "-"
        peak_price = 0.0
        trough_price = 0.0
        drawdown_days = 0
        win_rate = 0.0
        last_signal = "-"
        last_signal_date = "-"
        signal_series = signals["Momentum_Signal"]
        last_signal_idx = signal_series[signal_series.isin(["B", "S"])].index.max() if signal_series.isin(["B", "S"]).any() else None
        if last_signal_idx is not None:
            last_signal = str(signals.loc[last_signal_idx, "Momentum_Signal"])
            last_signal_date = str(signals.loc[last_signal_idx, "trade_date"])
        last_b_idx = signal_series[signal_series == "B"].index.max() if (signal_series == "B").any() else None
        last_s_idx = signal_series[signal_series == "S"].index.max() if (signal_series == "S").any() else None
        if last_b_idx is not None and (last_s_idx is None or last_b_idx > last_s_idx):
            holding_state = "持有中"
            entry_close = float(signals.loc[last_b_idx, "Close"])
            entry_price = entry_close
            if entry_close > 0:
                close_series = signals.loc[last_b_idx:, "Close"]
                returns = close_series / entry_close - 1.0
                holding_return = float(returns.iloc[-1]) * 100
                max_return = float(returns.max()) * 100
                max_drawdown = float(returns.min()) * 100
                peak_idx = returns.idxmax()
                trough_idx = returns.idxmin()
                peak_price = float(close_series.loc[peak_idx])
                trough_price = float(close_series.loc[trough_idx])
                max_return_date = str(signals.loc[peak_idx, "trade_date"])
                max_drawdown_date = str(signals.loc[trough_idx, "trade_date"])
                win_rate = float((returns > 0).mean()) * 100
            entry_date = str(signals.loc[last_b_idx, "trade_date"])
            last_date = str(signals.loc[signals.index[-1], "trade_date"])
            try:
                entry_dt = datetime.strptime(entry_date, "%Y%m%d")
                last_dt = datetime.strptime(last_date, "%Y%m%d")
                holding_days = max((last_dt - entry_dt).days, 0)
                if max_drawdown_date != "-":
                    drawdown_dt = datetime.strptime(max_drawdown_date, "%Y%m%d")
                    drawdown_days = max((drawdown_dt - entry_dt).days, 0)
            except Exception:
                holding_days = int(signals.index[-1] - last_b_idx)
                drawdown_days = int(trough_idx - last_b_idx) if "trough_idx" in locals() else 0
        sell_hint = "卖出信号" if str(last["Momentum_Signal"]) == "S" else "-"
        industry = industry_map.get(code, "-")
        industry_strength_value = float(industry_strength.get(industry, 0.0))
        industry_crowding_value = float(industry_crowding.get(industry, 0.0))
        if industry in top_strength and industry in top_crowding:
            industry_hot_level = "强热点"
        elif industry in top_strength or industry in top_crowding:
            industry_hot_level = "热点"
        else:
            industry_hot_level = "-"

        opportunity_hint = "-"
        if industry_hot_level == "强热点" and last_signal == "B" and last_signal_date == latest_date:
            opportunity_hint = "强热点买入"
        elif industry_hot_level in ("强热点", "热点") and last_signal == "B":
            opportunity_hint = "热点B机会"
        elif industry_hot_level in ("强热点", "热点") and last_signal == "S":
            opportunity_hint = "热点回撤警惕"
        rows.append(
            {
                "code": code,
                "industry": industry,
                "industry_crowding": industry_crowding_value,
                "industry_hot_level": industry_hot_level,
                "momentum_signal": str(last["Momentum_Signal"]),
                "momentum_state": str(last["Momentum_State"]),
                "percent_b": float(last["Percent_B"] if pd.notna(last["Percent_B"]) else 0),
                "squeeze": bool(last["Squeeze"]),
                "volume_power": bool(last["Volume_Power"]),
                "energy_value": float(last["Energy_Value"]),
                "spectrum_strength": spectrum_strength,
                "holding_state": holding_state,
                "holding_days": holding_days,
                "holding_return": holding_return,
                "entry_date": entry_date,
                "entry_price": entry_price,
                "max_return": max_return,
                "max_drawdown": max_drawdown,
                "max_return_date": max_return_date,
                "max_drawdown_date": max_drawdown_date,
                "peak_price": peak_price,
                "trough_price": trough_price,
                "drawdown_days": drawdown_days,
                "win_rate": win_rate,
                "industry_strength": industry_strength_value,
                "industry_hot": industry_hot_level != "-",
                "opportunity_hint": opportunity_hint,
                "last_signal": last_signal,
                "last_signal_date": last_signal_date,
                "sell_hint": sell_hint,
            }
        )
    return pd.DataFrame(rows)


def main() -> bool:
    base_dir = BASE_DIR
    logger = _setup_logger(base_dir)

    daily_path = base_dir / "data" / "market_data" / "daily" / "daily_qfq.parquet"
    stock_list_path = base_dir / "data" / "market_data" / "stock_list.parquet"
    snapshot_dir = base_dir / "data" / "market_data" / "daily_snapshots"
    indicator_dir = base_dir / "data" / "market_indicators"
    indicator_dir.mkdir(parents=True, exist_ok=True)
    snapshot_indicator_dir = indicator_dir / "all_market_signal_snapshots"
    snapshot_indicator_dir.mkdir(parents=True, exist_ok=True)

    if not daily_path.exists():
        logger.error("找不到日线数据文件: %s", daily_path)
        return False

    latest_date = _latest_trade_date(snapshot_dir)
    if not latest_date:
        logger.error("未找到最新交易日快照目录: %s", snapshot_dir)
        return False

    latest_path = indicator_dir / "all_market_signal_latest.parquet"
    meta_path = indicator_dir / "all_market_signal_latest.json"
    meta = _load_latest_meta(meta_path)

    snapshot_dates = _list_snapshot_dates(snapshot_dir)
    if not snapshot_dates:
        logger.error("未找到任何交易日快照: %s", snapshot_dir)
        return False

    last_done = meta.get("latest_date")
    last_done = _normalize_last_done(last_done, snapshot_dates)
    if last_done and last_done > latest_date:
        logger.warning("检测到最新日期回退，重置增量起点: meta=%s, latest=%s", last_done, latest_date)
        last_done = None
    pending_dates = [d for d in snapshot_dates if (not last_done or d > last_done)]
    if not pending_dates and latest_path.exists():
        logger.info("全市场信号已是最新，跳过计算: %s", latest_date)
        return True
    if not pending_dates:
        pending_dates = [latest_date]

    name_map = _load_name_map(stock_list_path)
    industry_map = _load_industry_map(stock_list_path)
    computed_rows = 0
    for date in pending_dates:
        logger.info("开始计算全市场信号：%s", date)
        rows = _build_rows(daily_path, date, industry_map)
        if rows.empty:
            logger.warning("日期 %s 计算结果为空，跳过", date)
            continue
        rows["name"] = rows["code"].map(name_map).fillna("-")
        rows["industry"] = rows["code"].map(industry_map).fillna("-")
        rows = rows.drop_duplicates(subset=["code"], keep="last")
        rows = rows[_expected_columns()].sort_values("code").reset_index(drop=True)
        snapshot_path = snapshot_indicator_dir / f"{date}.parquet"
        rows.to_parquet(snapshot_path, index=False)
        if not _validate_output(snapshot_path):
            logger.error("快照文件校验失败: %s", snapshot_path)
            return False
        computed_rows = len(rows)

        if date == pending_dates[-1]:
            rows.to_parquet(latest_path, index=False)
            meta = {
                "latest_date": date,
                "rows": int(len(rows)),
                "schema_version": 1,
                "columns": list(rows.columns),
                "source": str(daily_path),
                "snapshot_count": len(_list_snapshot_dates(snapshot_indicator_dir)),
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(meta_path, "w", encoding="utf-8") as handle:
                json.dump(meta, handle, ensure_ascii=False, indent=2)

            if not _validate_output(latest_path):
                logger.error("latest 文件校验失败: %s", latest_path)
                return False
            if not _validate_date_alignment(date, daily_path):
                logger.error("最新交易日与日线数据不一致: %s", date)
                return False
            if not _validate_sample_consistency(daily_path, date, rows):
                logger.error("抽样一致性校验失败: %s", date)
                return False

    if computed_rows == 0:
        logger.error("全市场信号计算失败，未生成有效快照")
        return False

    logger.info("全市场信号增量计算完成，最新日期: %s", meta.get("latest_date", latest_date))
    return True


if __name__ == "__main__":
    success = main()
    raise SystemExit(0 if success else 1)
