"""全局配置"""
import os

# === 路径配置 ===
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE_DIR, "data", "cache")
MODEL_DIR = os.path.join(BASE_DIR, "models", "saved")

# === 股票池 ===
UNIVERSE = "csi300"  # 沪深300
INDEX_CODE = "000300"  # 沪深300指数代码

# === 数据配置 ===
START_DATE = "20210101"
LOOKBACK_YEARS = 5

# === 模型配置 ===
TRAIN_WINDOW = 480  # 训练窗口（交易日，约2年）
TEST_WINDOW = 20    # 预测窗口（交易日，约1个月）
FORWARD_DAYS = 5    # 标签：未来N日收益率
MODEL_PARAMS = {
    "n_estimators": 200,
    "max_depth": 5,
    "learning_rate": 0.1,
    "eval_metric": "auc",
    "use_label_encoder": False,
    "verbosity": 0,
    "random_state": 42,
}

# === 策略配置 ===
INITIAL_CAPITAL = 1_000_000  # 初始资金100万
TOP_N = 10                    # 持仓股票数量
REBALANCE_FREQ = "W-FRI"     # 每周五调仓

# === 交易费用（A股） ===
COMMISSION_RATE = 0.0003  # 佣金 0.03%
STAMP_TAX_RATE = 0.0005   # 印花税 0.05%（仅卖出）
SLIPPAGE = 0.001           # 滑点 0.1%

# === 绩效评估 ===
RISK_FREE_RATE = 0.025    # 无风险利率
TRADING_DAYS_PER_YEAR = 244
