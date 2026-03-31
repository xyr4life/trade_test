"""回测绩效指标计算"""
import pandas as pd
import numpy as np
from config import settings


def calc_metrics(equity: pd.Series, benchmark: pd.Series = None) -> dict:
    """
    计算策略绩效指标
    equity: 每日组合净值序列
    benchmark: 基准指数价格序列（可选）
    """
    if equity.empty or len(equity) < 2:
        return _empty_metrics()

    # 日收益率
    returns = equity.pct_change().dropna()
    n_days = len(returns)
    n_years = n_days / settings.TRADING_DAYS_PER_YEAR

    # 总收益率
    total_return = equity.iloc[-1] / equity.iloc[0] - 1

    # 年化收益率
    if n_years > 0:
        annual_return = (1 + total_return) ** (1 / n_years) - 1
    else:
        annual_return = 0

    # 年化波动率
    annual_vol = returns.std() * np.sqrt(settings.TRADING_DAYS_PER_YEAR)

    # 夏普比率
    if annual_vol > 0:
        sharpe = (annual_return - settings.RISK_FREE_RATE) / annual_vol
    else:
        sharpe = 0

    # 最大回撤
    cummax = equity.cummax()
    drawdown = (equity - cummax) / cummax
    max_drawdown = drawdown.min()
    # 最大回撤持续天数
    dd_start = drawdown.idxmin()

    # 胜率（日胜率）
    win_rate = (returns > 0).mean()

    # 盈亏比
    avg_win = returns[returns > 0].mean() if (returns > 0).any() else 0
    avg_loss = abs(returns[returns < 0].mean()) if (returns < 0).any() else 1
    profit_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 0

    # Calmar比率
    calmar = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0

    result = {
        "总收益率": f"{total_return:.2%}",
        "年化收益率": f"{annual_return:.2%}",
        "年化波动率": f"{annual_vol:.2%}",
        "夏普比率": f"{sharpe:.2f}",
        "最大回撤": f"{max_drawdown:.2%}",
        "日胜率": f"{win_rate:.2%}",
        "盈亏比": f"{profit_loss_ratio:.2f}",
        "Calmar比率": f"{calmar:.2f}",
        "交易天数": n_days,
        "总收益率_raw": total_return,
        "年化收益率_raw": annual_return,
        "最大回撤_raw": max_drawdown,
        "夏普比率_raw": sharpe,
    }

    # 基准对比
    if benchmark is not None and not benchmark.empty:
        bench_aligned = benchmark.reindex(equity.index).ffill().dropna()
        if len(bench_aligned) >= 2:
            bench_return = bench_aligned.iloc[-1] / bench_aligned.iloc[0] - 1
            bench_returns = bench_aligned.pct_change().dropna()
            bench_annual = (1 + bench_return) ** (1 / n_years) - 1 if n_years > 0 else 0
            alpha = annual_return - bench_annual

            result["基准收益率"] = f"{bench_return:.2%}"
            result["基准年化"] = f"{bench_annual:.2%}"
            result["超额收益(Alpha)"] = f"{alpha:.2%}"
            result["超额收益_raw"] = alpha

    return result


def calc_monthly_returns(equity: pd.Series) -> pd.DataFrame:
    """计算月度收益率表（用于热力图）"""
    monthly = equity.resample("ME").last()
    monthly_ret = monthly.pct_change()
    df = pd.DataFrame({
        "year": monthly_ret.index.year,
        "month": monthly_ret.index.month,
        "return": monthly_ret.values,
    }).dropna()
    pivot = df.pivot_table(index="year", columns="month", values="return")
    pivot.columns = [f"{m}月" for m in pivot.columns]
    return pivot


def calc_drawdown_series(equity: pd.Series) -> pd.Series:
    """计算回撤序列"""
    cummax = equity.cummax()
    return (equity - cummax) / cummax


def _empty_metrics():
    return {
        "总收益率": "0.00%", "年化收益率": "0.00%", "年化波动率": "0.00%",
        "夏普比率": "0.00", "最大回撤": "0.00%", "日胜率": "0.00%",
        "盈亏比": "0.00", "Calmar比率": "0.00", "交易天数": 0,
        "总收益率_raw": 0, "年化收益率_raw": 0, "最大回撤_raw": 0, "夏普比率_raw": 0,
    }
