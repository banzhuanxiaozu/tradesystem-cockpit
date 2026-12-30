#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
拥挤度可视化服务器
提供API接口用于获取指数拥挤度数据
"""

import os
import sys
import json
from datetime import datetime
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
import pandas as pd

app = Flask(__name__)
CORS(app)  # 允许跨域请求

# 数据目录
DATA_DIR = os.path.join(os.path.dirname(__file__), 'processed_data')
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
# 趋势流动性比例数据文件
TREND_LIQUIDITY_RATIO_FILE = os.path.join(
    BASE_DIR,
    '总量策略',
    'data',
    'market_indicators',
    'trend_liquidity_ratio_latest.pkl'
)
ALL_MARKET_SIGNAL_LATEST = os.path.join(
    BASE_DIR,
    'data',
    'market_indicators',
    'all_market_signal_latest.parquet'
)
ALL_MARKET_SIGNAL_SNAPSHOTS = os.path.join(
    BASE_DIR,
    'data',
    'market_indicators',
    'all_market_signal_snapshots'
)
ALL_MARKET_SIGNAL_META = os.path.join(
    BASE_DIR,
    'data',
    'market_indicators',
    'all_market_signal_latest.json'
)

def get_all_indices():
    """获取所有指数信息"""
    indices = []

    try:
        # 扫描processed_data目录
        for filename in os.listdir(DATA_DIR):
            if filename.endswith('_indicators.csv'):
                # 解析文件名获取指数代码和名称
                # 格式: 980017-国证半导体芯片指数收益率_indicators.csv
                parts = filename.replace('_indicators.csv', '').split('-', 1)
                if len(parts) == 2:
                    index_code = parts[0]
                    index_name = parts[1]
                    indices.append({
                        'code': index_code,
                        'name': index_name,
                        'filename': filename
                    })

        # 按指数代码排序
        indices.sort(key=lambda x: x['code'])

    except Exception as e:
        print(f"[ERROR] 获取指数列表失败: {e}")

    return indices

def read_crowding_data(filename, start_date=None, end_date=None):
    """读取单个指数的拥挤度数据"""
    try:
        filepath = os.path.join(DATA_DIR, filename)

        # 尝试多种编码方式读取CSV
        encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb2312']
        df = None

        for encoding in encodings:
            try:
                df = pd.read_csv(filepath, encoding=encoding)
                break
            except:
                continue

        if df is None:
            return None

        # 检查必需的列
        if 'date' not in df.columns or 'CROWDING' not in df.columns:
            return None

        # 转换日期列
        df['date'] = pd.to_datetime(df['date'])

        # 过滤日期范围
        if start_date:
            start_dt = pd.to_datetime(start_date)
            df = df[df['date'] >= start_dt]

        if end_date:
            end_dt = pd.to_datetime(end_date)
            df = df[df['date'] <= end_dt]

        # 提取date和CROWDING列
        df = df[['date', 'CROWDING']].copy()

        # 转换为字符串格式
        df['date'] = df['date'].dt.strftime('%Y-%m-%d')

        # 处理NaN值
        df['CROWDING'] = df['CROWDING'].fillna(0)

        # 转换为列表
        dates = df['date'].tolist()
        crowding = df['CROWDING'].tolist()

        return {
            'dates': dates,
            'crowding': crowding
        }

    except Exception as e:
        print(f"[ERROR] 读取文件 {filename} 失败: {e}")
        return None

def load_trend_liquidity_ratio(start_date=None, end_date=None):
    """加载趋势流动性比例数据"""
    if not os.path.exists(TREND_LIQUIDITY_RATIO_FILE):
        return None

    try:
        data = pd.read_pickle(TREND_LIQUIDITY_RATIO_FILE)
    except Exception as e:
        print(f"[ERROR] 读取趋势流动性比例数据失败: {e}")
        return None

    # 将数据转换为Series
    if isinstance(data, pd.Series):
        series = data
    elif isinstance(data, pd.DataFrame):
        candidate_cols = [
            col for col in data.columns
            if any(key in str(col) for key in ['趋势', 'ratio', '比例', 'value'])
        ]
        if candidate_cols:
            series = data[candidate_cols[0]]
        else:
            series = data.iloc[:, 0]
    else:
        print(f"[ERROR] 无法识别的趋势流动性比例数据类型: {type(data)}")
        return None

    # 如果Series的索引不是日期，尝试处理
    if not isinstance(series.index, pd.DatetimeIndex):
        try:
            series.index = pd.to_datetime(series.index)
        except Exception:
            # 如果索引不可转换，尝试从DataFrame中特殊列获取
            if hasattr(series, 'reset_index'):
                temp_df = series.reset_index()
                date_col = None
                for col in temp_df.columns:
                    if any(key in str(col).lower() for key in ['date', '日期']):
                        date_col = col
                        break
                if date_col is not None:
                    temp_df[date_col] = pd.to_datetime(temp_df[date_col], errors='coerce')
                    temp_df = temp_df.dropna(subset=[date_col])
                    series = temp_df.set_index(date_col)[temp_df.columns[-1]]
                else:
                    print("[ERROR] 趋势流动性比例数据缺少日期索引")
                    return None
            else:
                print("[ERROR] 趋势流动性比例数据缺少日期索引")
                return None

    series = series.sort_index()

    # 过滤日期
    if start_date:
        try:
            start_dt = pd.to_datetime(start_date)
            series = series[series.index >= start_dt]
        except Exception as e:
            print(f"[WARN] 无法解析开始日期 {start_date}: {e}")

    if end_date:
        try:
            end_dt = pd.to_datetime(end_date)
            series = series[series.index <= end_dt]
        except Exception as e:
            print(f"[WARN] 无法解析结束日期 {end_date}: {e}")

    if series.empty:
        return None

    dates = [idx.strftime('%Y-%m-%d') for idx in series.index]
    values = [
        None if pd.isna(val) else float(val)
        for val in series.to_list()
    ]

    return {
        'dates': dates,
        'values': values
    }


def load_all_market_signal_snapshot(target_date: str | None = None) -> pd.DataFrame | None:
    """加载全市场信号快照数据"""
    if target_date:
        snapshot_path = os.path.join(ALL_MARKET_SIGNAL_SNAPSHOTS, f"{target_date}.parquet")
        if os.path.exists(snapshot_path):
            return pd.read_parquet(snapshot_path)
    if os.path.exists(ALL_MARKET_SIGNAL_LATEST):
        return pd.read_parquet(ALL_MARKET_SIGNAL_LATEST)
    return None


def load_all_market_signal_meta() -> dict:
    """读取全市场信号元信息"""
    if not os.path.exists(ALL_MARKET_SIGNAL_META):
        return {}
    try:
        with open(ALL_MARKET_SIGNAL_META, 'r', encoding='utf-8') as handle:
            return json.load(handle)
    except Exception:
        return {}

@app.route('/')
def index():
    """返回折线图HTML页面"""
    html_path = os.path.join(os.path.dirname(__file__), 'crowding_line_chart.html')
    return send_file(html_path)

@app.route('/dashboard')
def dashboard():
    """返回一页多标签看板"""
    html_path = os.path.join(os.path.dirname(__file__), 'crowding_dashboard_tabs.html')
    return send_file(html_path)

@app.route('/race')
def race():
    """返回动态排序图HTML页面"""
    html_path = os.path.join(os.path.dirname(__file__), 'crowding_race_chart.html')
    return send_file(html_path)

@app.route('/trend-liquidity')
def trend_liquidity_page():
    """返回趋势流动性比例页面"""
    html_path = os.path.join(os.path.dirname(__file__), 'crowding_trend_liquidity.html')
    if not os.path.exists(html_path):
        return jsonify({
            'status': 'error',
            'message': '趋势流动性比例页面不存在'
        }), 404
    return send_file(html_path)

@app.route('/api/indices', methods=['GET'])
def api_get_indices():
    """API: 获取所有指数列表"""
    try:
        indices = get_all_indices()
        return jsonify({
            'status': 'success',
            'data': indices,
            'count': len(indices)
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/crowding_data', methods=['POST'])
def api_get_crowding_data():
    """API: 获取拥挤度数据"""
    try:
        # 获取请求参数
        data = request.get_json()
        index_codes = data.get('indices', [])
        start_date = data.get('start_date')
        end_date = data.get('end_date')

        if not index_codes:
            return jsonify({
                'status': 'error',
                'message': '请选择至少一个指数'
            }), 400

        # 获取所有指数信息
        all_indices = get_all_indices()
        index_map = {idx['code']: idx['filename'] for idx in all_indices}

        # 读取每个指数的数据
        result = {}
        all_dates = set()

        for code in index_codes:
            if code not in index_map:
                continue

            filename = index_map[code]
            crowding_data = read_crowding_data(filename, start_date, end_date)

            if crowding_data:
                result[code] = crowding_data
                all_dates.update(crowding_data['dates'])

        # 统一日期轴
        unified_dates = sorted(list(all_dates))

        # 对齐所有指数的数据到统一日期列表
        # 为每个指数填充缺失日期的数据
        aligned_series = {}
        for code, data_dict in result.items():
            # 创建日期到拥挤度的映射
            date_to_crowding = dict(zip(data_dict['dates'], data_dict['crowding']))

            # 对齐到统一日期列表，缺失的日期用null填充
            aligned_crowding = [date_to_crowding.get(date, None) for date in unified_dates]

            aligned_series[code] = {
                'crowding': aligned_crowding
            }

        return jsonify({
            'status': 'success',
            'data': {
                'dates': unified_dates,
                'series': aligned_series
            }
        })

    except Exception as e:
        import traceback
        print(f"[ERROR] 获取拥挤度数据失败: {e}")
        print(traceback.format_exc())
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/trend_liquidity_ratio', methods=['GET'])
def api_trend_liquidity_ratio():
    """API: 获取趋势流动性比例数据"""
    try:
        start_date = request.args.get('start_date')
        end_date = request.args.get('end_date')

        data = load_trend_liquidity_ratio(start_date, end_date)
        if not data:
            return jsonify({
                'status': 'error',
                'message': '无法加载趋势流动性比例数据'
            }), 404

        latest_value = None
        latest_date = None
        if data['dates']:
            latest_date = data['dates'][-1]
            latest_value = data['values'][-1]

        return jsonify({
            'status': 'success',
            'data': data,
            'latest': {
                'date': latest_date,
                'value': latest_value
            },
            'count': len(data['dates'])
        })
    except Exception as e:
        import traceback
        print(f"[ERROR] 获取趋势流动性比例数据失败: {e}")
        print(traceback.format_exc())
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/all_market_signals/dates', methods=['GET'])
def api_all_market_signal_dates():
    """API: 获取全市场信号可用日期列表"""
    if not os.path.exists(ALL_MARKET_SIGNAL_SNAPSHOTS):
        return jsonify({'status': 'error', 'message': '信号快照目录不存在'}), 404
    dates = sorted([name.replace('.parquet', '') for name in os.listdir(ALL_MARKET_SIGNAL_SNAPSHOTS) if name.endswith('.parquet')])
    return jsonify({'status': 'success', 'data': dates, 'count': len(dates)})


@app.route('/api/all_market_signals/latest', methods=['GET'])
def api_all_market_signals_latest():
    """API: 获取最新全市场信号"""
    df = load_all_market_signal_snapshot()
    if df is None or df.empty:
        return jsonify({'status': 'error', 'message': '未找到最新全市场信号数据'}), 404
    return _build_all_market_signal_response(df)


@app.route('/api/all_market_signals/snapshot', methods=['GET'])
def api_all_market_signals_snapshot():
    """API: 获取指定交易日全市场信号"""
    target_date = request.args.get('date')
    if not target_date:
        return jsonify({'status': 'error', 'message': '缺少 date 参数'}), 400
    df = load_all_market_signal_snapshot(target_date)
    if df is None or df.empty:
        return jsonify({'status': 'error', 'message': '未找到指定日期数据'}), 404
    return _build_all_market_signal_response(df, target_date)


def _build_all_market_signal_response(df: pd.DataFrame, target_date: str | None = None):
    """构造全市场信号API响应"""
    code = request.args.get('code')
    sort_by = request.args.get('sort_by', 'energy_value')
    order = request.args.get('order', 'desc')
    limit = int(request.args.get('limit', 0))
    offset = int(request.args.get('offset', 0))

    if code:
        df = df[df['code'] == code]

    if sort_by in df.columns:
        ascending = order.lower() == 'asc'
        df = df.sort_values(sort_by, ascending=ascending)

    total = len(df)
    if offset:
        df = df.iloc[offset:]
    if limit > 0:
        df = df.iloc[:limit]

    records = df.to_dict(orient='records')
    meta = load_all_market_signal_meta()
    if target_date:
        meta = {**meta, 'date': target_date}

    return jsonify({
        'status': 'success',
        'data': records,
        'meta': meta,
        'count': len(records),
        'total': total
    })

def main():
    """启动Flask服务器"""
    print("[INFO] 启动拥挤度可视化服务器...")
    print(f"[INFO] 数据目录: {DATA_DIR}")
    port = int(os.environ.get("PORT", 5001))

    # 检查数据目录
    if not os.path.exists(DATA_DIR):
        print(f"[ERROR] 数据目录不存在: {DATA_DIR}")
        return

    # 获取指数数量
    indices = get_all_indices()
    print(f"[INFO] 找到 {len(indices)} 个指数")

    # 启动服务器
    print(f"[INFO] 服务器地址: http://localhost:{port}")
    print("[INFO] 按Ctrl+C停止服务器")

    app.run(host='0.0.0.0', port=port, debug=False)

if __name__ == '__main__':
    main()
