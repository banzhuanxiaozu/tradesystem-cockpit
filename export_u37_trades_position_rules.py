"""
导出 U37（期望值>1% 且 显著性=有效）轮动策略的“已执行交易明细” + POSITION 策略规则（交付研究员用）

内容：
- executed_trades_2022plus：按U37轮动选池实际执行的交易（从交易明细中筛出，附带所属季度/角色）
- all_trades_u37_2022plus：U37池子内“所有信号交易”（不考虑轮动是否执行，便于研究员做对照）
- pool_by_period_2022plus：每季度选池变化（代码+名称）
- position_rules：POSITION / POSITION_OPT / POSITION_OPT_HOLD 的计算与默认回测条件说明
- position_opt_params：position_opt_params.json 内容

说明：
- “已执行交易”通过重放固定权重回测的选池结果（source-xlsx 的 fixed_test_sel）得到；
  不重新训练、不重新打分，确保与回测报告一致。
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import optimize_rotation_score as ors


def parse_codes(s: object) -> List[str]:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return []
    text = str(s).strip()
    if not text:
        return []
    out: List[str] = []
    for part in text.split(","):
        c = ors.normalize_index_code(part)
        if c:
            out.append(c)
    return list(dict.fromkeys(out))


def load_name_map(classification_xlsx: str, sheet: str = "全部指数") -> Dict[str, str]:
    df = pd.read_excel(classification_xlsx, sheet_name=sheet, usecols=["指数代码", "指数名称"])
    df["code"] = df["指数代码"].map(ors.normalize_index_code)
    df["name"] = df["指数名称"].astype(str)
    df = df.dropna(subset=["code", "name"]).copy()
    return {str(r["code"]): str(r["name"]) for _, r in df.iterrows() if str(r["code"]).strip()}


def codes_to_names(codes: List[str], name_map: Dict[str, str]) -> List[str]:
    return [name_map.get(c, "") for c in codes]


def join_codes(codes: List[str]) -> str:
    return ",".join([c for c in codes if c])


def join_names(names: List[str]) -> str:
    return ",".join([n for n in names if n])


class Slot:
    def __init__(self, role: str) -> None:
        self.role = role  # "core" | "satellite"
        self.code: Optional[str] = None
        self.open_sell: Optional[pd.Timestamp] = None

    @property
    def is_open(self) -> bool:
        return self.open_sell is not None


def apply_period_selection(
    *,
    slots: List[Slot],
    desired_core: List[str],
    desired_sat: List[str],
) -> None:
    # 保持 open slot 不动，只更新空闲槽位，使最终代码集合匹配 desired
    core_slots = [s for s in slots if s.role == "core"]
    sat_slots = [s for s in slots if s.role == "satellite"]

    core_open_codes = [str(s.code) for s in core_slots if s.code and s.is_open]
    sat_open_codes = [str(s.code) for s in sat_slots if s.code and s.is_open]

    desired_core_left = [c for c in desired_core if c not in set(core_open_codes)]
    desired_sat_left = [c for c in desired_sat if c not in set(sat_open_codes)]

    # core
    for s in core_slots:
        if s.is_open:
            continue
        s.code = None
    for s, c in zip([s for s in core_slots if not s.is_open], desired_core_left):
        s.code = c

    # satellite
    for s in sat_slots:
        if s.is_open:
            continue
        s.code = None
    for s, c in zip([s for s in sat_slots if not s.is_open], desired_sat_left):
        s.code = c


def main() -> int:
    parser = argparse.ArgumentParser(description="导出U37交易明细+POSITION规则（交付研究员）")
    parser.add_argument(
        "--source-xlsx",
        default="归档_20260105_稳健版/xlsx/walk_forward_fixedWeights_U37_withGaps_period_end_core3_buffer8_corrWithCore.xlsx",
        help="U37固定权重walk-forward结果xlsx（作为选池与净值口径来源）",
    )
    parser.add_argument(
        "--classification-xlsx",
        default="归档_20260105_稳健版/xlsx/指数有效性分类_20260104_061444.xlsx",
        help="指数有效性分类Excel（用于U37定义 & 代码->名称映射）",
    )
    parser.add_argument("--classification-sheet", default="全部指数")
    parser.add_argument("--trades", default="交易明细_20260103_211114.xlsx", help="原始交易明细（信号来源）")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--position-opt-params", default="指数策略/position_opt_params.json")
    parser.add_argument("--out", default="", help="输出xlsx（默认写到归档目录）")
    args = parser.parse_args()

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)

    name_map = load_name_map(str(args.classification_xlsx), sheet=str(args.classification_sheet))

    # U37 universe（定义：expect>1.0 且 显著性=有效）
    universe = ors.load_universe_from_effectiveness_xlsx(
        str(args.classification_xlsx),
        sheet=str(args.classification_sheet),
        expect_min=1.0,
        sig_label="有效",
    )
    uni_df = pd.DataFrame({"code": universe, "name": codes_to_names(universe, name_map)})

    # 读取选池（按季度起始日）
    sel_df = pd.read_excel(str(args.source_xlsx), sheet_name="fixed_test_sel")
    sel_df["date"] = pd.to_datetime(sel_df["date"])
    sel_df["decision_date"] = pd.to_datetime(sel_df["decision_date"])
    sel_df = sel_df[(sel_df["date"] >= start) & (sel_df["date"] <= end)].sort_values("date").reset_index(drop=True)
    if sel_df.empty:
        raise RuntimeError("source-xlsx 内 fixed_test_sel 在该区间为空")

    # 读取净值日期作为“交易日历”（与回测报告一致）
    equity_df = pd.read_excel(str(args.source_xlsx), sheet_name="fixed_test")
    equity_df["date"] = pd.to_datetime(equity_df["date"])
    calendar = equity_df[(equity_df["date"] >= start) & (equity_df["date"] <= end)]["date"].dropna().tolist()
    calendar = [pd.to_datetime(d) for d in calendar]
    if not calendar:
        raise RuntimeError("source-xlsx 内 fixed_test 在该区间无净值数据")

    # 读取交易明细（全量字段），并筛出 U37 内 2022+ 的交易信号
    trades_df = pd.read_excel(str(args.trades))
    trades_df["code"] = trades_df["指数代码"].map(ors.normalize_index_code)
    trades_df["买入日期"] = pd.to_datetime(trades_df["买入日期"])
    trades_df["卖出日期"] = pd.to_datetime(trades_df["卖出日期"])
    trades_df = trades_df.dropna(subset=["code", "买入日期", "卖出日期"]).copy()

    u37_trades = trades_df[(trades_df["code"].isin(set(universe))) & (trades_df["买入日期"] >= start) & (trades_df["卖出日期"] <= end)].copy()
    u37_trades = u37_trades.sort_values(["买入日期", "卖出日期", "code"]).reset_index(drop=False).rename(columns={"index": "_rowid"})

    # lookup: (code,buy_date)->rowid
    lookup: Dict[Tuple[str, pd.Timestamp], int] = {}
    dup = 0
    for _, r in u37_trades.iterrows():
        key = (str(r["code"]), pd.to_datetime(r["买入日期"]))
        if key in lookup:
            dup += 1
            continue
        lookup[key] = int(r["_rowid"])
    if dup:
        print(f"[WARN] U37交易明细中发现重复买入日记录 {dup} 条，已按首次出现去重。")

    # period map: rebalance_date -> row
    sel_map = {pd.to_datetime(r["date"]): r for _, r in sel_df.iterrows()}

    # 初始化槽位（按当前回测：core=3, satellite=1）
    slots = [Slot("core"), Slot("core"), Slot("core"), Slot("satellite")]

    current_period_start: Optional[pd.Timestamp] = None
    current_decision_date: Optional[pd.Timestamp] = None

    executed_rows = []
    pool_rows = []

    for d in calendar:
        d = pd.to_datetime(d)

        # close
        for s in slots:
            if s.is_open and s.open_sell == d:
                s.open_sell = None

        # rebalance (apply recorded selection)
        if d in sel_map:
            r = sel_map[d]
            desired_core = parse_codes(r.get("core"))
            desired_sat = parse_codes(r.get("satellite"))
            # 防御：有时 satellite 会被读成 685 之类
            desired_core = [c for c in desired_core if c]
            desired_sat = [c for c in desired_sat if c]

            apply_period_selection(slots=slots, desired_core=desired_core, desired_sat=desired_sat)

            current_period_start = d
            current_decision_date = pd.to_datetime(r.get("decision_date"))

            selected_codes = [s.code for s in slots if s.code]
            selected_codes = list(dict.fromkeys([str(c) for c in selected_codes if str(c)]))
            pool_rows.append(
                {
                    "period_start": d.date().isoformat(),
                    "decision_date": current_decision_date.date().isoformat() if current_decision_date is not None else "",
                    "core_codes": join_codes([s.code for s in slots if s.role == "core" and s.code]),
                    "core_names": join_names(codes_to_names([s.code for s in slots if s.role == "core" and s.code], name_map)),
                    "satellite_codes": join_codes([s.code for s in slots if s.role == "satellite" and s.code]),
                    "satellite_names": join_names(codes_to_names([s.code for s in slots if s.role == "satellite" and s.code], name_map)),
                    "selected_codes": join_codes(selected_codes),
                    "selected_names": join_names(codes_to_names(selected_codes, name_map)),
                }
            )

        # open
        for s in slots:
            if s.code is None or s.is_open:
                continue
            key = (str(s.code), d)
            rid = lookup.get(key)
            if rid is None:
                continue
            # locate the row in u37_trades by _rowid
            row = u37_trades[u37_trades["_rowid"] == rid]
            if row.empty:
                continue
            row0 = row.iloc[0]
            sell_date = pd.to_datetime(row0["卖出日期"])
            s.open_sell = sell_date

            selected_now = [x.code for x in slots if x.code]
            selected_now = list(dict.fromkeys([str(c) for c in selected_now if str(c)]))

            executed_rows.append(
                {
                    "period_start": current_period_start.date().isoformat() if current_period_start is not None else "",
                    "decision_date": current_decision_date.date().isoformat() if current_decision_date is not None else "",
                    "role": s.role,
                    "pool_selected_codes": join_codes(selected_now),
                    "pool_selected_names": join_names(codes_to_names(selected_now, name_map)),
                    "code": str(s.code),
                    "name": name_map.get(str(s.code), str(row0.get("指数名称", ""))),
                    "buy_date": pd.to_datetime(row0["买入日期"]).date().isoformat(),
                    "sell_date": pd.to_datetime(row0["卖出日期"]).date().isoformat(),
                    "_rowid": int(rid),
                }
            )

    executed_meta = pd.DataFrame(executed_rows)
    if executed_meta.empty:
        raise RuntimeError("未识别到任何已执行交易（请检查source-xlsx与交易明细是否匹配）")

    # join back to full trade fields
    executed = executed_meta.merge(u37_trades, how="left", left_on="_rowid", right_on="_rowid", suffixes=("", "_t"))
    # 移除重复列
    if "code_t" in executed.columns:
        executed = executed.drop(columns=[c for c in executed.columns if c.endswith("_t")])

    # 统计
    executed["buy_date_dt"] = pd.to_datetime(executed["买入日期"], errors="coerce")
    executed["year"] = executed["buy_date_dt"].dt.year
    executed_summary = (
        executed.groupby(["year", "code", "指数名称"], dropna=False)
        .size()
        .reset_index(name="trades")
        .sort_values(["year", "trades"], ascending=[True, False])
    )

    # POSITION 规则说明（给研究员）
    pos_rules_rows = []
    pos_rules_rows.append(("默认信号策略（UI默认）- 买入条件", "POSITION > 20"))
    pos_rules_rows.append(("默认信号策略（UI默认）- 卖出条件", "POSITION < 50"))
    pos_rules_rows.append(("POSITION 指标实现", "指数策略/custom_indicators.py:790 calculate_position()"))
    pos_rules_rows.append(("POSITION 公式摘要", "A1=50; A2=LIQUIDITY_SCORE*10; A3=(STATE in {1,-1}?+10:-10); A4=(MAADXSTATE>0?+10:-10); A51=(HHV(STDBIAS,4)>2?-20:0); A52=(STDBIAS<-1?+10:0); A53=(STDBIAS<-2?+10:0); A=sum; AA=(A>65?A+5:A-5) clamp[0,100]; AA2_AVG=(AA2+REF(AA2,1))/2; POSITION=AA3+AA4"))
    pos_rules_rows.append(("POSITION_OPT 指标实现", "指数策略/custom_indicators.py:997 calculate_position_optimized()"))
    pos_rules_rows.append(("POSITION_OPT_HOLD 指标实现", "指数策略/custom_indicators.py:1065 calculate_position_optimized_hold()"))
    pos_rules_rows.append(("POSITION_OPT_HOLD 迟滞阈值", "enter>=70 / exit<=45（见 position_opt_params.json）"))
    pos_rules_rows.append(("轮动因子 poshold 的口径", "optimize_rotation_score.py: add_derived_features(): poshold = rolling_mean(POSITION_OPT_HOLD, smooth_window=20)"))
    pos_rules_rows.append(("轮动打分中 poshold 权重（本次权重）", "来自 weights_json.selection.weights['poshold']（见另一个U37报告的 weights sheet）"))
    pos_rules_rows.append(("回测信号来源", "交易明细_20260103_211114.xlsx（由 multi_index_backtest_ui 默认策略或你配置的策略生成）"))
    pos_rules_rows.append(("UI默认策略入口文件", "指数策略/multi_index_backtest_ui.py（默认文本：POSITION > 20 / POSITION < 50）"))
    position_rules = pd.DataFrame(pos_rules_rows, columns=["item", "detail"])

    # position_opt_params.json
    try:
        opt_params = json.loads(Path(str(args.position_opt_params)).read_text(encoding="utf-8"))
        opt_params_df = pd.DataFrame([{"key": k, "value": v} for k, v in opt_params.items()])
    except Exception as e:
        opt_params_df = pd.DataFrame([{"key": "error", "value": str(e)}])

    pool_df = pd.DataFrame(pool_rows).drop_duplicates(subset=["period_start"]).sort_values("period_start")

    out_path = str(args.out).strip()
    if not out_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"归档_20260105_稳健版/xlsx/U37_交易明细_position规则_2022plus_{ts}.xlsx"

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        # 基础信息
        pd.DataFrame(
            [
                {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
                {"source_xlsx": str(args.source_xlsx)},
                {"classification_xlsx": str(args.classification_xlsx)},
                {"trades_xlsx": str(args.trades)},
                {"window": f"{start.date().isoformat()}..{end.date().isoformat()}"},
                {"u37_size": len(universe)},
                {"executed_trades": int(len(executed_meta))},
                {"all_signal_trades_u37": int(len(u37_trades))},
            ]
        ).to_excel(writer, sheet_name="meta", index=False)

        uni_df.to_excel(writer, sheet_name="u37_universe", index=False)
        pool_df.to_excel(writer, sheet_name="pool_by_period_2022plus", index=False)

        executed.to_excel(writer, sheet_name="executed_trades_2022plus", index=False)
        executed_summary.to_excel(writer, sheet_name="executed_summary", index=False)
        u37_trades.to_excel(writer, sheet_name="all_trades_u37_2022plus", index=False)

        position_rules.to_excel(writer, sheet_name="position_rules", index=False)
        opt_params_df.to_excel(writer, sheet_name="position_opt_params", index=False)

    print(f"OK -> {out_path}")
    print(f"Executed trades: {len(executed_meta)}  |  All U37 signal trades: {len(u37_trades)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
