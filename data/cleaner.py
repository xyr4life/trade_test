"""数据清洗模块"""
import pandas as pd
import numpy as np


def clean_stock_data(df: pd.DataFrame) -> pd.DataFrame:
    """清洗单只股票数据"""
    if df.empty:
        return df
    df = df.copy()
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["volume"] > 0].reset_index(drop=True)
    df = df[df["close"] > 0].reset_index(drop=True)
    df = df.drop_duplicates(subset=["date"]).reset_index(drop=True)
    return df


def clean_all_stocks(all_data: dict, min_days: int = 120) -> dict:
    """批量清洗，过滤数据不足的股票"""
    cleaned = {}
    for code, df in all_data.items():
        df = clean_stock_data(df)
        if len(df) >= min_days:
            cleaned[code] = df
    return cleaned


def build_price_matrix(all_data: dict, field: str = "close") -> pd.DataFrame:
    """构建价格矩阵：行=日期，列=股票代码"""
    frames = {}
    for code, df in all_data.items():
        s = df.set_index("date")[field]
        s.name = code
        frames[code] = s
    if not frames:
        return pd.DataFrame()
    matrix = pd.DataFrame(frames).sort_index()
    return matrix


def build_return_matrix(price_matrix: pd.DataFrame) -> pd.DataFrame:
    """构建日收益率矩阵"""
    return price_matrix.pct_change()
