"""向量化回测引擎"""
import pandas as pd
import numpy as np
from config import settings


class BacktestEngine:
    """简单的向量化回测引擎"""

    def __init__(self, initial_capital=None, top_n=None,
                 commission=None, stamp_tax=None, slippage=None):
        self.initial_capital = initial_capital or settings.INITIAL_CAPITAL
        self.top_n = top_n or settings.TOP_N
        self.commission = commission or settings.COMMISSION_RATE
        self.stamp_tax = stamp_tax or settings.STAMP_TAX_RATE
        self.slippage = slippage or settings.SLIPPAGE

    def run(self, pred_df: pd.DataFrame, price_matrix: pd.DataFrame) -> dict:
        """
        运行回测
        pred_df: 包含 date, code, pred_score 的预测结果
        price_matrix: 行=日期, 列=股票代码 的价格矩阵

        返回回测结果字典
        """
        # 按日期分组，每天选Top N
        daily_scores = pred_df.pivot_table(
            index="date", columns="code", values="pred_score"
        )

        # 获取调仓日（每周五或每个测试窗口的第一天）
        all_dates = sorted(daily_scores.index)
        rebalance_dates = pd.DatetimeIndex(all_dates).to_series().groupby(
            pd.Grouper(freq=settings.REBALANCE_FREQ)
        ).first().dropna().values
        rebalance_dates = [d for d in rebalance_dates if d in daily_scores.index]

        if not rebalance_dates:
            # 无法按周分组，就用所有日期
            rebalance_dates = all_dates[::settings.TEST_WINDOW]

        # 对齐价格矩阵
        common_dates = price_matrix.index.intersection(
            pd.DatetimeIndex(all_dates)
        )
        if len(common_dates) == 0:
            return self._empty_result()

        portfolio_values = [self.initial_capital]
        portfolio_dates = []
        holdings_history = []
        trade_log = []

        capital = self.initial_capital
        current_holdings = {}  # {code: (shares, buy_price)}

        for i, reb_date in enumerate(rebalance_dates):
            # 下一个调仓日
            next_reb = rebalance_dates[i + 1] if i + 1 < len(rebalance_dates) else all_dates[-1]

            # 当天的股票评分
            if reb_date not in daily_scores.index:
                continue
            day_scores = daily_scores.loc[reb_date].dropna().sort_values(ascending=False)
            selected_codes = day_scores.head(self.top_n).index.tolist()
            # 过滤掉价格矩阵中没有的股票
            selected_codes = [c for c in selected_codes if c in price_matrix.columns]

            if not selected_codes:
                continue

            # 计算当前持仓价值
            total_value = capital
            for code, (shares, _) in current_holdings.items():
                if code in price_matrix.columns and reb_date in price_matrix.index:
                    total_value += shares * price_matrix.loc[reb_date, code]

            # 卖出不在新选股中的持仓
            sell_codes = [c for c in current_holdings if c not in selected_codes]
            for code in sell_codes:
                shares, buy_price = current_holdings[code]
                if code in price_matrix.columns and reb_date in price_matrix.index:
                    sell_price = price_matrix.loc[reb_date, code] * (1 - self.slippage)
                    proceeds = shares * sell_price
                    cost = proceeds * (self.commission + self.stamp_tax)
                    capital += proceeds - cost
                    trade_log.append({
                        "date": reb_date, "code": code, "action": "SELL",
                        "shares": shares, "price": sell_price,
                    })
                del current_holdings[code]

            # 等权买入新股票
            n_to_buy = len(selected_codes)
            per_stock = total_value / n_to_buy if n_to_buy > 0 else 0
            new_holdings = {}

            for code in selected_codes:
                if code in current_holdings:
                    new_holdings[code] = current_holdings[code]
                    continue
                if code not in price_matrix.columns or reb_date not in price_matrix.index:
                    continue
                buy_price = price_matrix.loc[reb_date, code] * (1 + self.slippage)
                if buy_price <= 0:
                    continue
                shares = int(per_stock / buy_price / 100) * 100  # 整手
                if shares <= 0:
                    shares = 100
                cost_total = shares * buy_price * (1 + self.commission)
                if cost_total <= capital:
                    capital -= cost_total
                    new_holdings[code] = (shares, buy_price)
                    trade_log.append({
                        "date": reb_date, "code": code, "action": "BUY",
                        "shares": shares, "price": buy_price,
                    })

            current_holdings = new_holdings
            holdings_history.append({
                "date": reb_date,
                "holdings": list(current_holdings.keys()),
                "n_stocks": len(current_holdings),
            })

            # 计算持仓期间每日净值
            period_dates = price_matrix.index[
                (price_matrix.index >= reb_date) & (price_matrix.index <= next_reb)
            ]
            for d in period_dates:
                day_value = capital
                for code, (shares, _) in current_holdings.items():
                    if code in price_matrix.columns and d in price_matrix.index:
                        day_value += shares * price_matrix.loc[d, code]
                portfolio_values.append(day_value)
                portfolio_dates.append(d)

        if not portfolio_dates:
            return self._empty_result()

        # 构建净值序列
        equity = pd.Series(portfolio_values[1:], index=portfolio_dates)
        equity = equity[~equity.index.duplicated(keep='last')]
        nav = equity / self.initial_capital

        return {
            "equity": equity,
            "nav": nav,
            "trade_log": pd.DataFrame(trade_log) if trade_log else pd.DataFrame(),
            "holdings_history": holdings_history,
            "initial_capital": self.initial_capital,
            "final_value": equity.iloc[-1] if len(equity) > 0 else self.initial_capital,
        }

    def _empty_result(self):
        return {
            "equity": pd.Series(dtype=float),
            "nav": pd.Series(dtype=float),
            "trade_log": pd.DataFrame(),
            "holdings_history": [],
            "initial_capital": self.initial_capital,
            "final_value": self.initial_capital,
        }
