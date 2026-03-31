"""特征矩阵构建模块：合并所有特征+生成标签"""
import pandas as pd
import numpy as np
from features.technical import add_technical_features, FEATURE_COLUMNS
from config import settings


def build_features_for_stock(df: pd.DataFrame, code: str) -> pd.DataFrame:
    """为单只股票构建特征+标签"""
    df = add_technical_features(df)
    df["code"] = code
    # 标签：未来N日收益率
    df["forward_return"] = df["close"].shift(-settings.FORWARD_DAYS) / df["close"] - 1
    return df


def build_feature_matrix(all_data: dict, progress_callback=None) -> pd.DataFrame:
    """
    构建全部股票的特征矩阵
    返回 DataFrame: 行=(date, code), 列=特征+标签
    """
    frames = []
    total = len(all_data)
    for i, (code, df) in enumerate(all_data.items()):
        if progress_callback:
            progress_callback(i + 1, total, code)
        try:
            feat_df = build_features_for_stock(df, code)
            frames.append(feat_df)
        except Exception as e:
            print(f"[警告] {code} 特征计算失败: {e}")
            continue
    if not frames:
        return pd.DataFrame()
    matrix = pd.concat(frames, ignore_index=True)
    return matrix


def prepare_training_data(matrix: pd.DataFrame):
    """
    准备训练数据：特征X + 标签y
    标签：forward_return > 当期中位数 = 1, 否则 = 0
    """
    df = matrix.dropna(subset=FEATURE_COLUMNS + ["forward_return"]).copy()
    # 按日期分组，计算每天的中位数收益
    median_returns = df.groupby("date")["forward_return"].transform("median")
    df["label"] = (df["forward_return"] > median_returns).astype(int)
    X = df[FEATURE_COLUMNS].values
    y = df["label"].values
    meta = df[["date", "code", "forward_return"]].copy()
    return X, y, meta, df
