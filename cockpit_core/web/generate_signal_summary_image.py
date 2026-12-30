#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
投资驾驶舱信号汇总高级信息图（浅色极简主义版）

设计风格：
- 浅灰色背景，仿真皮质感
- 白色卡片带柔和阴影
- 大字体，宽松排版
- 主色调为蓝色，红绿作为涨跌点缀
- 9:16 竖屏，手机友好
"""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cockpit_core.utils.paths import SIGNALS_DIR, EXPORT_DIR
from cockpit_core.utils.market_liquidity import get_latest_state, MarketLiquidityState


FONT_PATHS = [
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]
FONT_PATH = next((p for p in FONT_PATHS if Path(p).exists()), None)


def get_font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


# 配色
BG = (248, 250, 252)
CARD = (255, 255, 255)
SHADOW = (200, 210, 220)
TEXT_MAIN = (15, 23, 42)
TEXT_SUB = (71, 85, 105)
TEXT_LIGHT = (148, 163, 184)
BLUE = (37, 99, 235)
BLUE_LIGHT = (219, 234, 254)
CYAN = (14, 165, 233)
CYAN_LIGHT = (224, 242, 254)
PURPLE = (147, 51, 234)
PURPLE_LIGHT = (243, 232, 255)
GREEN = (34, 197, 94)
GREEN_LIGHT = (220, 252, 231)
AMBER = (245, 158, 11)
AMBER_LIGHT = (254, 243, 199)
RED = (220, 38, 38)
RED_LIGHT = (254, 226, 226)
UP = (220, 38, 38)
DOWN = (22, 163, 74)

STRATEGY_MAP = {
    "signal_ma_bullish": "均线多头",
    "signal_pullback_to_ma20": "回踊MA20",
    "signal_trend_breakout": "趋势突破",
    "signal_macd_golden_cross": "MACD金叉",
    "signal_volume_price_rise": "量价齐升",
}
STRATEGY_COLORS = [BLUE, CYAN, PURPLE, (236, 72, 153), GREEN]
STRATEGY_BG = [BLUE_LIGHT, CYAN_LIGHT, PURPLE_LIGHT, (252, 231, 243), GREEN_LIGHT]


def load_current_signals():
    signals = []
    idx_path = SIGNALS_DIR / "latest_index_signals.parquet"
    if idx_path.exists():
        df = pd.read_parquet(idx_path)
        for _, row in df.iterrows():
            signals.append({
                "kind": "index",
                "date": str(row.get("trade_date", "")),
                "code": str(row.get("index_code", "")),
                "name": str(row.get("index_name", "")),
                "strategy": str(row.get("strategy", "")),
                "close": row.get("close"),
                "pct_change": row.get("pct_change"),
            })
    stock_path = SIGNALS_DIR / "latest_stock_signals.parquet"
    if stock_path.exists():
        df = pd.read_parquet(stock_path)
        for _, row in df.iterrows():
            signals.append({
                "kind": "stock",
                "date": str(row.get("date", "")),
                "code": str(row.get("code", "")),
                "name": str(row.get("name", "")),
                "strategy": str(row.get("signals", "")),
                "close": row.get("close"),
                "pct_change": row.get("pct_change"),
            })
    return signals


def draw_card(draw, img, bbox, radius=24, color=CARD, shadow=True):
    x1, y1, x2, y2 = bbox
    if shadow:
        # 柔和阴影
        for i in range(8, 0, -1):
            alpha = int(15 - i * 1.5)
            overlay = Image.new('RGBA', img.size, (0, 0, 0, 0))
            ImageDraw.Draw(overlay).rounded_rectangle(
                [(x1 + i, y1 + i), (x2 + i, y2 + i)],
                radius=radius,
                fill=(200, 210, 220, alpha)
            )
            img = Image.alpha_composite(img.convert('RGBA'), overlay).convert('RGB')
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(bbox, radius=radius, fill=color)
    return img, draw


def create_summary_image(signals, output_path, as_of=None):
    if as_of is None:
        as_of = datetime.now().strftime("%Y-%m-%d %H:%M")

    index_signals = [s for s in signals if s["kind"] == "index"]
    stock_signals = [s for s in signals if s["kind"] == "stock"]
    strategies = Counter(s["strategy"] for s in index_signals if s["strategy"])
    top5 = sorted(index_signals, key=lambda x: abs(x.get('pct_change', 0) or 0), reverse=True)[:5]

    W, H = 1080, 2200
    img = Image.new('RGB', (W, H), BG)
    draw = ImageDraw.Draw(img)

    # 装饰性顶部渐变条
    for y in range(180):
        alpha = int(255 * (1 - y / 180))
        c = (37, 99, 235)
        draw.line([(0, y), (W, y)], fill=(BG[0] + (c[0]-BG[0])*alpha//255, BG[1] + (c[1]-BG[1])*alpha//255, BG[2] + (c[2]-BG[2])*alpha//255))

    # 字体
    f_h1 = get_font(92)
    f_h2 = get_font(60)
    f_kpi = get_font(140)
    f_label = get_font(38)
    f_body = get_font(36)
    f_small = get_font(32)
    f_tiny = get_font(26)

    M = 80
    y = 110

    # 标题
    draw.text((M, y), "投资驾驶舱", font=f_h1, fill=TEXT_MAIN)
    y += 110
    draw.text((M, y), f"{as_of}  信号汇总", font=f_label, fill=TEXT_SUB)
    y += 130

    # KPI 卡片
    kpi_h = 250
    kpi_gap = 36
    kpi_w = (W - 2*M - 2*kpi_gap) // 3
    kpi_data = [
        ("指数策略", str(len(index_signals)), BLUE, BLUE_LIGHT, "个"),
        ("自选股", str(len(stock_signals)), PURPLE, PURPLE_LIGHT, "只"),
        ("数据日期", (index_signals[0]["date"] if index_signals else "-"), CYAN, CYAN_LIGHT, ""),
    ]
    for i, (label, val, color, bg, unit) in enumerate(kpi_data):
        x1 = M + i * (kpi_w + kpi_gap)
        x2 = x1 + kpi_w
        img, draw = draw_card(draw, img, (x1, y, x2, y+kpi_h), radius=28, shadow=True)
        # 颜色块
        draw.rounded_rectangle([(x1+25, y+25), (x1+25+12, y+25+12)], radius=6, fill=color)
        draw.text((x1+50, y+22), label, font=f_small, fill=TEXT_SUB)
        draw.text((x1+25, y+85), val, font=f_kpi, fill=TEXT_MAIN)
        if unit:
            draw.text((x1+25+f_kpi.getlength(val)+12, y+145), unit, font=f_small, fill=TEXT_LIGHT)

    y += kpi_h + 60

    # 市场流动性指标卡片
    liquidity = get_latest_state()
    liq_h = 340
    img, draw = draw_card(draw, img, (M, y, W-M, y+liq_h), radius=28, shadow=True)
    draw.text((M+35, y+30), "市场流动性指标", font=f_h2, fill=TEXT_MAIN)

    if liquidity.ok:
        # 状态标签
        state_label = liquidity.market_state or "-"
        if liquidity.is_winter:
            state_color = BLUE
            state_bg = BLUE_LIGHT
        elif liquidity.is_offensive:
            state_color = GREEN
            state_bg = GREEN_LIGHT
        elif liquidity.is_attempting:
            state_color = AMBER
            state_bg = AMBER_LIGHT
        else:
            state_color = TEXT_SUB
            state_bg = (241, 245, 249)

        bw = f_body.getlength(state_label) + 50
        draw.rounded_rectangle([(W - M - 35 - bw, y+25), (W - M - 35, y+75)], radius=14, fill=state_bg)
        draw.text((W - M - 35 - 20, y+50), state_label, font=f_body, fill=state_color, anchor="rm")

        # 一行 KPI
        kpi_items = [
            ("TLR", f"{liquidity.tlr:.2f}%", liquidity.tlr_zone or ""),
            ("KAMA", f"{liquidity.kama:.2f}%", ""),
            ("差值", f"{liquidity.tlr_kama_diff:+.2f}", ""),
        ]
        kpi_y = y + 100
        item_w = (W - 2*M - 2*35) // 3
        for i, (label, val, sub) in enumerate(kpi_items):
            x = M + 35 + i * item_w
            draw.text((x, kpi_y), label, font=f_small, fill=TEXT_SUB)
            draw.text((x, kpi_y+42), val, font=get_font(52), fill=TEXT_MAIN)
            if sub:
                subw = f_tiny.getlength(sub)
                draw.rounded_rectangle([(x, kpi_y+105), (x+subw+20, kpi_y+135)], radius=8, fill=(241,245,249))
                draw.text((x+10, kpi_y+120), sub, font=f_tiny, fill=TEXT_SUB, anchor="lm")

        # MACD 信号
        macd_y = y + 230
        draw.text((M+35, macd_y), f"MACD: {liquidity.macd_signal}  DIF={liquidity.dif:.2f}  DEA={liquidity.dea:.2f}  Hist={liquidity.hist:.2f}", font=f_small, fill=TEXT_SUB)
        # 幅度（部分辅助字段可能为 None）
        def _fmt(v, spec, dash="-", suffix=""):
            return f"{v:{spec}}{suffix}" if v is not None else dash
        liq_detail = (
            f"趋势个股={_fmt(liquidity.trend_count, '.0f')}"
            f" 新高={_fmt(liquidity.new_high_250, '.0f')}"
            f" 涨停={_fmt(liquidity.limit_up, '.0f')}"
            f" 跌停={_fmt(liquidity.limit_down, '.0f')}"
            f" top10={_fmt(liquidity.top10_amount, '.2f', suffix='%')}"
        )
        draw.text((M+35, macd_y+45), liq_detail, font=f_tiny, fill=TEXT_LIGHT)
    else:
        draw.text((M+35, y+100), f"获取失败: {liquidity.error}", font=f_body, fill=RED)

    y += liq_h + 60

    # 策略分布（图标 + 进度条）
    img, draw = draw_card(draw, img, (M, y, W-M, y+340), radius=28, shadow=True)
    draw.text((M+35, y+35), "策略分布", font=f_h2, fill=TEXT_MAIN)
    row_y = y + 105
    row_h = 48
    for i, (k, v) in enumerate(strategies.most_common(5)):
        label = STRATEGY_MAP.get(k, k.replace('signal_', '').upper())
        color = STRATEGY_COLORS[i]
        bg = STRATEGY_BG[i]
        pct = v / max(strategies.values())
        # 图标
        draw.rounded_rectangle([(M+35, row_y+8), (M+67, row_y+40)], radius=10, fill=bg)
        draw.text((M+51, row_y+24), str(i+1), font=f_tiny, fill=color, anchor="mm")
        # 名称
        draw.text((M+85, row_y+24), label, font=f_small, fill=TEXT_MAIN, anchor="lm")
        # 进度条背景
        bar_x = M + 260
        bar_w = W - M - 35 - bar_x
        draw.rounded_rectangle([(bar_x, row_y+14), (bar_x + bar_w, row_y+34)], radius=10, fill=(241, 245, 249))
        # 进度
        draw.rounded_rectangle([(bar_x, row_y+14), (bar_x + int(bar_w * pct), row_y+34)], radius=10, fill=color)
        # 数值
        draw.text((W - M - 35, row_y+24), str(v), font=f_small, fill=color, anchor="rm")
        row_y += row_h + 12

    y += 340 + 60

    # 行情热度
    img, draw = draw_card(draw, img, (M, y, W-M, y+650), radius=28, shadow=True)
    draw.text((M+35, y+35), "行情热度 TOP 5", font=f_h2, fill=TEXT_MAIN)
    row_y = y + 110
    row_h = 95
    for idx, s in enumerate(top5):
        name = s["name"]
        code = s["code"]
        pct = s.get("pct_change")
        if pd.notna(pct):
            pct_str = f"{pct:+.2f}%"
            c = UP if pct > 0 else DOWN
            bg = (254, 226, 226) if pct > 0 else (220, 252, 231)
        else:
            pct_str = "-"
            c = TEXT_LIGHT
            bg = (241, 245, 249)

        # 排名
        rank_color = [AMBER, TEXT_SUB, TEXT_LIGHT, TEXT_LIGHT, TEXT_LIGHT][idx]
        draw.text((M+40, row_y + row_h//2), f"#{idx+1}", font=f_label, fill=rank_color, anchor="lm")

        # 名称
        draw.text((M+120, row_y + row_h//2 - 8), name, font=f_body, fill=TEXT_MAIN, anchor="lm")
        draw.text((M+120, row_y + row_h//2 + 30), code, font=f_tiny, fill=TEXT_LIGHT, anchor="lm")

        # 涨跌幅
        bw = f_body.getlength(pct_str) + 50
        bx = W - M - 35 - bw
        draw.rounded_rectangle([(bx, row_y + 22), (W - M - 35, row_y + row_h - 22)], radius=14, fill=bg)
        draw.text((W - M - 35 - 20, row_y + row_h//2), pct_str, font=f_body, fill=c, anchor="rm")

        row_y += row_h + 10

    y += 650 + 60

    # 自选股
    if stock_signals:
        img, draw = draw_card(draw, img, (M, y, W-M, y + len(stock_signals)*120 + 120), radius=28, shadow=True)
        draw.text((M+35, y+35), "自选股信号", font=f_h2, fill=TEXT_MAIN)
        row_y = y + 110
        for s in stock_signals:
            name = s["name"]
            code = s["code"]
            strategy = s.get("strategy", "") or "策略"
            pct = s.get("pct_change")
            if pd.notna(pct):
                pct_str = f"{pct:+.2f}%"
                c = UP if pct > 0 else DOWN
            else:
                pct_str = "-"
                c = TEXT_LIGHT

            draw.text((M+35, row_y+35), name, font=f_body, fill=TEXT_MAIN, anchor="lm")
            draw.text((M+35+f_body.getlength(name)+25, row_y+35), f"{code} · {strategy}", font=f_small, fill=TEXT_SUB, anchor="lm")
            draw.text((W-M-35, row_y+35), pct_str, font=f_body, fill=c, anchor="rm")
            row_y += 100
        y += len(stock_signals)*120 + 120

    # 底部
    draw.text((W//2, H-80), "查看完整报告  ·  dashboard.html", font=f_small, fill=TEXT_LIGHT, anchor="mm")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, quality=95)
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str)
    parser.add_argument("--as-of", type=str)
    parser.add_argument("--json-output", action="store_true")
    args = parser.parse_args()

    signals = load_current_signals()
    as_of = args.as_of or datetime.now().strftime("%Y-%m-%d %H:%M")
    output_path = Path(args.output) if args.output else EXPORT_DIR / f"signal_summary_{datetime.now().strftime('%Y%m%d_%H%M')}.png"
    create_summary_image(signals, output_path, as_of)

    result = {
        "success": True,
        "image_path": str(output_path),
        "signals_count": len(signals),
        "as_of": as_of,
    }
    print(json.dumps(result, ensure_ascii=False) if args.json_output else f"[信息图已生成] {output_path}")


if __name__ == "__main__":
    main()
