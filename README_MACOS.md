# macOS 运行说明（Apple Silicon，含数据源码包）

## 0) 建议解压位置
建议解压到较短路径，例如 `~/TS/`，避免中文路径/路径过长导致第三方库或工具异常。

## 1) 前置要求
- macOS 12+（Apple Silicon）
- Python 3.11（建议与离线依赖包匹配），命令行可用 `python3`
- 本包自带 `wheels/`，可离线安装依赖；但 `update` 拉取新数据仍需要联网

## 2) 一键安装依赖
双击运行：
- `setup_macos.command`

若提示“无法打开/来自未识别开发者”，可在“系统设置 → 隐私与安全性”中允许，或右键打开。
若目录内存在 `wheels/`，`setup_macos.command` 会优先使用本地 wheelhouse 离线安装依赖。
若离线安装失败且机器当时可联网，脚本会提示是否改为联网安装。

## 3) 更新数据（可选）
双击运行：
- `run_update.command`

默认写入项目目录内：`总量策略/data`、`指数策略/csi_data` 等。
注意：更新数据需要联网（Tushare/AkShare 等数据源）。

## 4) 启动 Tradesystem（含全部子标签）
双击运行：
- `run_tradesystem.command`

## 4.1) 用 IDE 直接运行（可选）
- 先执行一次 `setup_macos.command`（会创建 `.venv/` 并安装依赖）
- IDE 里把解释器切到 `./.venv/bin/python`
- 直接运行：
  - `tradesystem.py`（启动主界面）
  - `update.py --dry-run`（检查更新脚本是否齐全）

## 5) 验收清单
- `setup_macos.command` 执行完成且无依赖报错
- `run_tradesystem.command` 可打开主界面
- 逐个切换 12 个子标签，无“加载失败/初始化失败”
- `run_update.command` 能正常启动并开始更新（需要联网）
