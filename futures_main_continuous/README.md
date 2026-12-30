# Futures Main Continuous

Fetch all futures main continuous daily data from TuShare, compute indicators, and generate weekly/monthly data.

## Usage

End-to-end update:

```bash
python3 futures_main_continuous/update_futures_main_continuous.py
```

Fetch daily data only:

```bash
python3 futures_main_continuous/fetch_fut_main_continuous.py
```

Daily indicators:

```bash
python3 futures_main_continuous/process_fut_daily_indicators.py
```

Weekly/monthly aggregation:

```bash
python3 futures_main_continuous/process_fut_weekly_monthly.py
```

Weekly/monthly indicators:

```bash
python3 futures_main_continuous/update_fut_weekly_indicators.py
python3 futures_main_continuous/update_fut_monthly_indicators.py
```

Common options:

- `--start-date 19900101` (default)
- `--end-date YYYYMMDD` (default: today)
- `--exchanges DCE,SHFE,CZCE,INE,CFFEX,GFEX`
- `--min-interval 0.2`
- `--force`

Output:

- Daily raw PKL: `futures_main_continuous/data/`
- Daily indicators PKL: `futures_main_continuous/processed_daily/`
- Weekly PKL (with indicators): `futures_main_continuous/weekly/`
- Monthly PKL (with indicators): `futures_main_continuous/monthly/`
- Logs: `futures_main_continuous/logs/`
