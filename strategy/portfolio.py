"""选股策略与仓位管理"""
import pandas as pd
import numpy as np
from config import settings


def select_top_stocks(scores_df: pd.DataFrame, top_n: int = None) -> pd.DataFrame:
    """从打分结果中选出Top N股票"""
    if top_n is None:
        top_n = settings.TOP_N
    return scores_df.nlargest(top_n, "score").reset_index(drop=True)


def equal_weight_allocation(selected: pd.DataFrame, capital: float = None) -> pd.DataFrame:
    """等权重分配仓位"""
    if capital is None:
        capital = settings.INITIAL_CAPITAL
    n = len(selected)
    if n == 0:
        return selected
    selected = selected.copy()
    selected["weight"] = 1.0 / n
    selected["allocation"] = capital / n
    return selected


def generate_signals(scores_df: pd.DataFrame, current_holdings: list = None) -> dict:
    """
    生成交易信号
    返回: {"buy": [...], "sell": [...], "hold": [...]}
    """
    if current_holdings is None:
        current_holdings = []

    top = select_top_stocks(scores_df)
    new_codes = set(top["code"].tolist())
    old_codes = set(current_holdings)

    buy = list(new_codes - old_codes)
    sell = list(old_codes - new_codes)
    hold = list(new_codes & old_codes)

    return {
        "buy": buy,
        "sell": sell,
        "hold": hold,
        "selected": top,
    }
