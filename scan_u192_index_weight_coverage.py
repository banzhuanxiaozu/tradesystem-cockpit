"""
扫描 U192 指数在 TuShare 的成分权重(index_weight)覆盖情况，并缓存可用权重数据。

目标：
1) 基于交易明细（母池 U192 = 约 192 个指数代码）构建指数列表；
2) 使用 TuShare 的 index_basic 做代码映射（raw_code -> ts_code candidates）；
3) 对每个指数按回测窗口拉取 index_weight 全历史（按 TuShare 的分页 limit/offset），避免默认截断；
4) 输出缺失清单与覆盖报告（Excel），并将权重缓存到本地（parquet）。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd
import tushare as ts


def _load_tushare_token() -> str:
    token = os.environ.get("TUSHARE_TOKEN", "").strip()
    if token:
        return token

    for candidate in (Path(".tushare_token"), Path("config/tushare_token.txt")):
        if candidate.exists():
            content = candidate.read_text(encoding="utf-8").strip()
            if content:
                return content

    raise RuntimeError(
        "未找到 TuShare Token：请设置环境变量 TUSHARE_TOKEN，或在项目根目录放置 .tushare_token / config/tushare_token.txt"
    )


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _safe_filename(ts_code: str) -> str:
    return ts_code.replace("/", "_").replace("\\", "_").replace(":", "_").replace(".", "_")


def _parse_yyyymmdd(value: str | float | int | None) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return None
    # accept YYYYMMDD only
    digits = "".join(ch for ch in s if ch.isdigit())
    if len(digits) == 8:
        return digits
    return None


def _max_date(a: str | None, b: str | None) -> str | None:
    if not a:
        return b
    if not b:
        return a
    return a if a >= b else b


def _min_date(a: str | None, b: str | None) -> str | None:
    if not a:
        return b
    if not b:
        return a
    return a if a <= b else b


def _read_u192_from_trades(trades_xlsx: Path) -> pd.DataFrame:
    df = pd.read_excel(
        trades_xlsx,
        usecols=["指数代码", "指数名称"],
        dtype={"指数代码": str, "指数名称": str},
    )
    df["指数代码"] = df["指数代码"].astype(str).str.strip()
    df["指数名称"] = df["指数名称"].astype(str).str.strip()
    df = df[df["指数代码"].notna() & (df["指数代码"] != "")]
    return df


def _fetch_index_basic_all(pro: ts.pro_api, markets: Iterable[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for m in markets:
        df = pro.index_basic(market=m)
        df["market_src"] = m
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["ts_code"] = out["ts_code"].astype(str)
    return out


def _build_candidates(raw_code: str, index_basic: pd.DataFrame) -> list[str]:
    raw_code = str(raw_code).strip()
    if not raw_code:
        return []
    if "." in raw_code:
        return [raw_code]

    # Special-case vendor codes like "H30182" used in本项目：
    # TuShare 的 index_basic 中常见对应形式为 "h20182.CSI"（H3xxxx -> h2xxxx）或 "h11059.CSI"（H1xxxx -> h1xxxx）。
    if raw_code[0].isalpha() and raw_code[1:].isdigit():
        ts_lower_set = set(index_basic["ts_code"].astype(str).str.lower().tolist())
        candidates: list[str] = []

        # 1) lower + .CSI
        c1 = f"{raw_code.lower()}.CSI"
        if c1.lower() in ts_lower_set:
            candidates.append(c1)

        # 2) H3xxxx -> h2xxxx.CSI
        if raw_code.upper().startswith("H3") and len(raw_code) == 6:
            c2 = f"h2{raw_code[2:]}.CSI"
            if c2.lower() in ts_lower_set:
                candidates.append(c2)

        if candidates:
            return candidates

    # Keep only the "simple" codes: 000300.SH / 930986.CSI / 980017.CNI etc.
    pattern = rf"^{raw_code}\.[A-Z]{{2,4}}$"
    hits = index_basic[index_basic["ts_code"].str.match(pattern, na=False)]
    if hits.empty:
        return []

    suffix_priority = {
        "CSI": 0,
        "CNI": 1,
        "SH": 2,
        "SZ": 3,
        "CIC": 4,
        "SI": 5,
        "CJ": 6,
        "MI": 7,
    }

    def _key(ts_code: str) -> tuple[int, str]:
        suffix = ts_code.split(".")[-1].upper()
        return (suffix_priority.get(suffix, 99), ts_code)

    candidates = sorted(hits["ts_code"].dropna().unique().tolist(), key=_key)
    return candidates


@dataclass(frozen=True)
class WeightFetchResult:
    ok: bool
    ts_code: str | None
    rows: int
    unique_trade_dates: int
    min_trade_date: str | None
    max_trade_date: str | None
    unique_constituents: int
    reason: str


class _OffsetOverflowError(RuntimeError):
    """TuShare 的 offset 分页已到上限，但仍有剩余数据需要拉取。"""


class _RateLimiter:
    def __init__(self, min_interval: float) -> None:
        self.min_interval = float(min_interval)
        self._last_call_ts = 0.0

    def wait(self) -> None:
        now = time.time()
        wait = self.min_interval - (now - self._last_call_ts)
        if wait > 0:
            time.sleep(wait)

    def mark(self) -> None:
        self._last_call_ts = time.time()


def _fetch_index_weight_paged(
    pro: ts.pro_api,
    ts_code: str,
    start_date: str,
    end_date: str,
    *,
    limit: int,
    min_interval: float,
    max_retries: int,
    limiter: _RateLimiter | None = None,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    offset = 0
    last_call_ts = 0.0

    while True:
        # rate limit
        if limiter is not None:
            limiter.wait()
        else:
            now = time.time()
            wait = min_interval - (now - last_call_ts)
            if wait > 0:
                time.sleep(wait)

        attempt = 0
        while True:
            try:
                df = pro.query(
                    "index_weight",
                    index_code=ts_code,
                    start_date=start_date,
                    end_date=end_date,
                    limit=limit,
                    offset=offset,
                )
                if limiter is not None:
                    limiter.mark()
                else:
                    last_call_ts = time.time()
                break
            except Exception as e:  # noqa: BLE001
                attempt += 1
                if attempt > max_retries:
                    raise RuntimeError(
                        f"index_weight 拉取失败: ts_code={ts_code} offset={offset} retries={max_retries}"
                    ) from e
                base = limiter.min_interval if limiter is not None else min_interval
                time.sleep(base * (2**attempt))

        if df is None or df.empty:
            break

        frames.append(df)
        if len(df) < limit:
            break

        next_offset = offset + limit
        # TuShare 的 offset 通常有上限（经验上 >100000 会报错）。
        # 若还需要继续翻页但 next_offset 将超限，则需要改用“按日期窗口切片”的方式拉取。
        if next_offset > 100000:
            raise _OffsetOverflowError(
                f"offset overflow: ts_code={ts_code} start={start_date} end={end_date} offset={offset} limit={limit}"
            )
        offset = next_offset

    if not frames:
        return pd.DataFrame(columns=["index_code", "con_code", "trade_date", "weight"])
    return pd.concat(frames, ignore_index=True)


def _dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y%m%d")


def _ds(d: datetime) -> str:
    return d.strftime("%Y%m%d")


def _fetch_index_weight_range(
    pro: ts.pro_api,
    ts_code: str,
    start_date: str,
    end_date: str,
    *,
    limit: int,
    min_interval: float,
    max_retries: int,
    limiter: _RateLimiter,
    depth: int = 0,
    max_depth: int = 32,
) -> pd.DataFrame:
    if depth > max_depth:
        raise RuntimeError(
            f"index_weight range split too deep: ts_code={ts_code} start={start_date} end={end_date}"
        )

    try:
        return _fetch_index_weight_paged(
            pro,
            ts_code,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
            min_interval=min_interval,
            max_retries=max_retries,
            limiter=limiter,
        )
    except _OffsetOverflowError:
        pass

    if start_date >= end_date:
        raise _OffsetOverflowError(
            f"offset overflow but cannot split: ts_code={ts_code} start={start_date} end={end_date}"
        )

    start_dt = _dt(start_date)
    end_dt = _dt(end_date)
    mid_dt = start_dt + (end_dt - start_dt) / 2
    mid_str = _ds(mid_dt)

    # avoid degenerate split
    if mid_str <= start_date:
        mid_str = start_date
    if mid_str >= end_date:
        mid_str = end_date

    left = _fetch_index_weight_range(
        pro,
        ts_code,
        start_date=start_date,
        end_date=mid_str,
        limit=limit,
        min_interval=min_interval,
        max_retries=max_retries,
        limiter=limiter,
        depth=depth + 1,
        max_depth=max_depth,
    )

    right_start = _ds(_dt(mid_str) + timedelta(days=1))
    if right_start > end_date:
        out = left
    else:
        right = _fetch_index_weight_range(
            pro,
            ts_code,
            start_date=right_start,
            end_date=end_date,
            limit=limit,
            min_interval=min_interval,
            max_retries=max_retries,
            limiter=limiter,
            depth=depth + 1,
            max_depth=max_depth,
        )
        out = pd.concat([left, right], ignore_index=True)

    out = out.drop_duplicates(subset=["index_code", "con_code", "trade_date"], keep="first")
    return out


def _fetch_index_weight_full(
    pro: ts.pro_api,
    ts_code: str,
    start_date: str,
    end_date: str,
    *,
    limit: int,
    min_interval: float,
    max_retries: int,
) -> pd.DataFrame:
    """拉取 index_weight 全量（必要时按年份切片，规避 offset 上限）。"""
    limiter = _RateLimiter(min_interval=min_interval)
    try:
        return _fetch_index_weight_paged(
            pro,
            ts_code,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
            min_interval=min_interval,
            max_retries=max_retries,
            limiter=limiter,
        )
    except _OffsetOverflowError:
        pass

    start_year = int(start_date[:4])
    end_year = int(end_date[:4])

    frames: list[pd.DataFrame] = []
    for y in range(start_year, end_year + 1):
        chunk_start = _max_date(start_date, f"{y}0101") or start_date
        chunk_end = _min_date(end_date, f"{y}1231") or end_date
        if chunk_start > chunk_end:
            continue
        df = _fetch_index_weight_range(
            pro,
            ts_code,
            start_date=chunk_start,
            end_date=chunk_end,
            limit=limit,
            min_interval=min_interval,
            max_retries=max_retries,
            limiter=limiter,
        )
        if df is not None and not df.empty:
            frames.append(df)

    if not frames:
        return pd.DataFrame(columns=["index_code", "con_code", "trade_date", "weight"])

    out = pd.concat(frames, ignore_index=True)
    # 安全去重（防止边界日期重复/接口异常重复）
    out = out.drop_duplicates(subset=["index_code", "con_code", "trade_date"], keep="first")
    return out

def _summarize_weight_df(df: pd.DataFrame) -> WeightFetchResult:
    if df is None or df.empty:
        return WeightFetchResult(
            ok=False,
            ts_code=None,
            rows=0,
            unique_trade_dates=0,
            min_trade_date=None,
            max_trade_date=None,
            unique_constituents=0,
            reason="empty",
        )

    trade_dates = df["trade_date"].astype(str)
    con_codes = df["con_code"].astype(str)
    return WeightFetchResult(
        ok=True,
        ts_code=str(df["index_code"].iloc[0]) if "index_code" in df.columns else None,
        rows=int(len(df)),
        unique_trade_dates=int(trade_dates.nunique()),
        min_trade_date=str(trade_dates.min()),
        max_trade_date=str(trade_dates.max()),
        unique_constituents=int(con_codes.nunique()),
        reason="ok",
    )


def main() -> None:
    p = argparse.ArgumentParser(description="扫描 U192 指数在 TuShare index_weight 的覆盖情况，并缓存权重数据")
    p.add_argument(
        "--trades-xlsx",
        default="归档_20260106_稳健版/trades/交易明细_generated_position_fee1bp_to20260109.xlsx",
        help="用于提取 U192 指数代码的交易明细（需含列：指数代码/指数名称）",
    )
    p.add_argument("--start-date", default="20100101", help="回测窗口起始日期 YYYYMMDD")
    p.add_argument("--end-date", default="20260109", help="回测窗口结束日期 YYYYMMDD")
    p.add_argument(
        "--cache-dir",
        default="总量策略/data/cache/index_weight_u192",
        help="权重缓存目录（parquet，每个 ts_code 一个文件）",
    )
    p.add_argument(
        "--out-xlsx",
        default="",
        help="覆盖报告输出路径（xlsx），为空则自动生成到 归档_20260106_稳健版/xlsx/",
    )
    p.add_argument("--limit", type=int, default=5000, help="TuShare 分页 limit（建议 5000）")
    p.add_argument("--min-interval", type=float, default=0.25, help="TuShare 调用最小间隔（秒）")
    p.add_argument("--max-retries", type=int, default=3, help="每页最大重试次数")
    p.add_argument("--resume", action="store_true", help="若缓存文件存在则跳过拉取")
    p.add_argument(
        "--markets",
        default="CSI,SSE,SZSE,CNI,CICC,OTH,SW,MSCI",
        help="用于 index_basic 的 market 列表（逗号分隔）",
    )
    args = p.parse_args()

    trades_xlsx = Path(str(args.trades_xlsx))
    if not trades_xlsx.exists():
        raise FileNotFoundError(f"交易明细不存在: {trades_xlsx}")

    start_date = _parse_yyyymmdd(args.start_date)
    end_date = _parse_yyyymmdd(args.end_date)
    if not start_date or not end_date:
        raise ValueError("start/end date 必须为 YYYYMMDD")
    if start_date > end_date:
        raise ValueError("start-date 不能晚于 end-date")

    cache_dir = Path(str(args.cache_dir))
    _ensure_dir(cache_dir)

    token = _load_tushare_token()
    pro = ts.pro_api(token)

    markets = [m.strip() for m in str(args.markets).split(",") if m.strip()]
    index_basic = _fetch_index_basic_all(pro, markets=markets)

    trades_df = _read_u192_from_trades(trades_xlsx)
    # map raw_code -> a stable name (mode)
    name_by_code = (
        trades_df.groupby("指数代码")["指数名称"]
        .agg(lambda s: s.dropna().astype(str).value_counts().index[0] if len(s.dropna()) else "")
        .to_dict()
    )
    raw_codes = sorted(trades_df["指数代码"].dropna().astype(str).unique().tolist())

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_xlsx = str(args.out_xlsx).strip()
    if not out_xlsx:
        out_dir = Path("归档_20260106_稳健版/xlsx")
        _ensure_dir(out_dir)
        out_xlsx = str(out_dir / f"u192_index_weight_coverage_{timestamp}.xlsx")

    rows_out: list[dict] = []

    print(f"U192 codes: {len(raw_codes)} | window: {start_date}..{end_date}")
    print(f"cache_dir: {cache_dir}")
    print(f"out_xlsx: {out_xlsx}")

    for i, raw_code in enumerate(raw_codes, start=1):
        raw_name = name_by_code.get(raw_code, "")
        candidates = _build_candidates(raw_code, index_basic=index_basic)

        record: dict = {
            "raw_code": raw_code,
            "raw_name": raw_name,
            "candidates": json.dumps(candidates, ensure_ascii=False),
            "selected_ts_code": "",
            "selected_name": "",
            "selected_market": "",
            "selected_publisher": "",
            "selected_category": "",
            "selected_list_date": "",
            "status": "",
            "reason": "",
            "weight_rows": 0,
            "weight_unique_trade_dates": 0,
            "weight_min_trade_date": "",
            "weight_max_trade_date": "",
            "weight_unique_constituents": 0,
            "cache_file": "",
        }

        if not candidates:
            record["status"] = "missing"
            record["reason"] = "not_in_index_basic"
            rows_out.append(record)
            print(f"[{i:3d}/{len(raw_codes)}] {raw_code} {raw_name} -> missing (not_in_index_basic)")
            continue

        selected_df: pd.DataFrame | None = None
        selected_ts_code: str | None = None
        selected_cache_file: Path | None = None
        fail_reasons: list[str] = []

        for ts_code in candidates:
            cache_file = cache_dir / f"{_safe_filename(ts_code)}.parquet"
            if args.resume and cache_file.exists():
                try:
                    df_cached = pd.read_parquet(cache_file)
                    if df_cached is not None and not df_cached.empty:
                        selected_df = df_cached
                        selected_ts_code = ts_code
                        selected_cache_file = cache_file
                        break
                except Exception as e:  # noqa: BLE001
                    fail_reasons.append(f"cache_read_error:{type(e).__name__}")

            # use list_date to reduce useless range
            ib = index_basic[index_basic["ts_code"] == ts_code]
            list_date = _parse_yyyymmdd(ib["list_date"].iloc[0]) if not ib.empty else None
            local_start = _max_date(start_date, list_date) or start_date

            try:
                df = _fetch_index_weight_full(
                    pro,
                    ts_code,
                    start_date=local_start,
                    end_date=end_date,
                    limit=int(args.limit),
                    min_interval=float(args.min_interval),
                    max_retries=int(args.max_retries),
                )
            except Exception as e:  # noqa: BLE001
                fail_reasons.append(f"fetch_error:{type(e).__name__}")
                continue

            if df is None or df.empty:
                fail_reasons.append("empty")
                continue

            df.to_parquet(cache_file, index=False, compression="zstd")
            selected_df = df
            selected_ts_code = ts_code
            selected_cache_file = cache_file
            break

        if selected_df is None or selected_df.empty or not selected_ts_code:
            record["status"] = "missing"
            record["reason"] = "no_weight_data" if "empty" in fail_reasons else ",".join(fail_reasons)[:200]
            rows_out.append(record)
            print(
                f"[{i:3d}/{len(raw_codes)}] {raw_code} {raw_name} -> missing ({record['reason']})"
            )
            continue

        summary = _summarize_weight_df(selected_df)
        record["selected_ts_code"] = selected_ts_code
        record["status"] = "ok"
        record["reason"] = summary.reason
        record["weight_rows"] = summary.rows
        record["weight_unique_trade_dates"] = summary.unique_trade_dates
        record["weight_min_trade_date"] = summary.min_trade_date or ""
        record["weight_max_trade_date"] = summary.max_trade_date or ""
        record["weight_unique_constituents"] = summary.unique_constituents
        record["cache_file"] = str(selected_cache_file) if selected_cache_file else ""

        ib2 = index_basic[index_basic["ts_code"] == selected_ts_code]
        if not ib2.empty:
            record["selected_name"] = str(ib2["name"].iloc[0])
            record["selected_market"] = str(ib2["market"].iloc[0])
            record["selected_publisher"] = str(ib2["publisher"].iloc[0])
            record["selected_category"] = str(ib2["category"].iloc[0])
            record["selected_list_date"] = str(ib2["list_date"].iloc[0])

        rows_out.append(record)
        print(
            f"[{i:3d}/{len(raw_codes)}] {raw_code} {raw_name} -> {selected_ts_code} | "
            f"dates={summary.unique_trade_dates} rows={summary.rows}"
        )

    report = pd.DataFrame(rows_out)
    report = report.sort_values(["status", "raw_code"], ascending=[True, True])

    missing = report[report["status"] != "ok"].copy()

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
        report.to_excel(w, sheet_name="coverage", index=False)
        missing.to_excel(w, sheet_name="missing", index=False)

    print("\n=== done ===")
    print("ok:", int((report["status"] == "ok").sum()))
    print("missing:", int((report["status"] != "ok").sum()))
    print("report:", out_xlsx)
    print("cache_dir:", str(cache_dir))


if __name__ == "__main__":
    main()
