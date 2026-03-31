"""技术指标特征模块"""
import pandas as pd
import numpy as np
import ta


def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """给单只股票的DataFrame添加技术指标特征"""
    df = df.copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # --- 均线类 ---
    df["sma_5"] = ta.trend.sma_indicator(close, window=5)
    df["sma_10"] = ta.trend.sma_indicator(close, window=10)
    df["sma_20"] = ta.trend.sma_indicator(close, window=20)
    df["sma_60"] = ta.trend.sma_indicator(close, window=60)
    # 均线比值（价格相对位置）
    df["close_sma5_ratio"] = close / df["sma_5"]
    df["close_sma20_ratio"] = close / df["sma_20"]
    df["close_sma60_ratio"] = close / df["sma_60"]
    df["sma5_sma20_ratio"] = df["sma_5"] / df["sma_20"]

    # --- 动量类 ---
    df["rsi_14"] = ta.momentum.rsi(close, window=14)
    df["rsi_6"] = ta.momentum.rsi(close, window=6)
    df["macd"] = ta.trend.macd(close)
    df["macd_signal"] = ta.trend.macd_signal(close)
    df["macd_diff"] = ta.trend.macd_diff(close)
    # 收益率
    df["return_1d"] = close.pct_change(1)
    df["return_5d"] = close.pct_change(5)
    df["return_10d"] = close.pct_change(10)
    df["return_20d"] = close.pct_change(20)

    # --- 波动类 ---
    df["bband_pct"] = ta.volatility.bollinger_pband(close, window=20, window_dev=2)
    df["bband_width"] = ta.volatility.bollinger_wband(close, window=20, window_dev=2)
    df["atr_14"] = ta.volatility.average_true_range(high, low, close, window=14)
    df["atr_ratio"] = df["atr_14"] / close  # ATR相对于价格

    # --- 量价类 ---
    vol_sma20 = volume.rolling(20).mean()
    df["volume_ratio"] = volume / vol_sma20.replace(0, np.nan)
    df["volume_change"] = volume.pct_change(1)

    # --- KDJ ---
    stoch = ta.momentum.StochasticOscillator(high, low, close, window=14, smooth_window=3)
    df["stoch_k"] = stoch.stoch()
    df["stoch_d"] = stoch.stoch_signal()

    # --- 威廉指标 ---
    df["williams_r"] = ta.momentum.williams_r(high, low, close, lbp=14)

    return df


FEATURE_COLUMNS = [
    "sma_5", "sma_10", "sma_20", "sma_60",
    "close_sma5_ratio", "close_sma20_ratio", "close_sma60_ratio", "sma5_sma20_ratio",
    "rsi_14", "rsi_6",
    "macd", "macd_signal", "macd_diff",
    "return_1d", "return_5d", "return_10d", "return_20d",
    "bband_pct", "bband_width", "atr_14", "atr_ratio",
    "volume_ratio", "volume_change",
    "stoch_k", "stoch_d", "williams_r",
]
