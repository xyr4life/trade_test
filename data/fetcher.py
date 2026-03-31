"""数据获取模块：从akshare下载A股数据并本地缓存"""
import os
import pandas as pd
import akshare as ak
from config import settings


def ensure_cache_dir():
    os.makedirs(settings.CACHE_DIR, exist_ok=True)


def get_stock_list() -> pd.DataFrame:
    """获取沪深300成分股列表"""
    cache_path = os.path.join(settings.CACHE_DIR, "csi300_stocks.csv")
    if os.path.exists(cache_path):
        import time
        if time.time() - os.path.getmtime(cache_path) < 86400:
            return pd.read_csv(cache_path, dtype={"code": str})
    try:
        df = ak.index_stock_cons_csindex(symbol=settings.INDEX_CODE)
        df = df.rename(columns={"成分券代码": "code", "成分券名称": "name"})
        if "code" not in df.columns:
            cols = df.columns.tolist()
            df.columns = ["index_code", "code", "name"] + cols[3:]
        df = df[["code", "name"]].copy()
        df["code"] = df["code"].astype(str).str.zfill(6)
        ensure_cache_dir()
        df.to_csv(cache_path, index=False)
        return df
    except Exception as e:
        print(f"[警告] 获取成分股列表失败: {e}，使用备用方案")
        return _fallback_stock_list()


def _fallback_stock_list() -> pd.DataFrame:
    """备用：用代表性股票做演示"""
    codes = [
        ("600519", "贵州茅台"), ("000858", "五粮液"), ("601318", "中国平安"),
        ("600036", "招商银行"), ("000333", "美的集团"), ("600276", "恒瑞医药"),
        ("601888", "中国中免"), ("300750", "宁德时代"), ("600900", "长江电力"),
        ("000001", "平安银行"), ("601166", "兴业银行"), ("600309", "万华化学"),
        ("000568", "泸州老窖"), ("002714", "牧原股份"), ("600585", "海螺水泥"),
        ("601012", "隆基绿能"), ("002594", "比亚迪"), ("600887", "伊利股份"),
        ("000651", "格力电器"), ("601398", "工商银行"),
    ]
    return pd.DataFrame(codes, columns=["code", "name"])


def get_stock_daily(code: str, start_date: str = None, end_date: str = None) -> pd.DataFrame:
    """获取单只股票日线数据（前复权），带增量缓存"""
    ensure_cache_dir()
    if start_date is None:
        start_date = settings.START_DATE
    if end_date is None:
        end_date = pd.Timestamp.now().strftime("%Y%m%d")

    cache_path = os.path.join(settings.CACHE_DIR, f"{code}.csv")
    cached_df = None
    if os.path.exists(cache_path):
        cached_df = pd.read_csv(cache_path, parse_dates=["date"])
        last_date = cached_df["date"].max().strftime("%Y%m%d")
        if last_date >= end_date:
            mask = (cached_df["date"] >= pd.Timestamp(start_date)) & (cached_df["date"] <= pd.Timestamp(end_date))
            return cached_df[mask].reset_index(drop=True)
        start_date_fetch = (cached_df["date"].max() + pd.Timedelta(days=1)).strftime("%Y%m%d")
    else:
        start_date_fetch = start_date

    try:
        df = ak.stock_zh_a_hist(
            symbol=code, period="daily",
            start_date=start_date_fetch, end_date=end_date, adjust="qfq",
        )
        if df is None or df.empty:
            return cached_df if cached_df is not None else pd.DataFrame()

        col_map = {
            "日期": "date", "开盘": "open", "收盘": "close",
            "最高": "high", "最低": "low", "成交量": "volume",
            "成交额": "turnover", "振幅": "amplitude",
            "涨跌幅": "pct_change", "涨跌额": "change", "换手率": "turnover_rate",
        }
        df = df.rename(columns=col_map)
        if "date" not in df.columns and len(df.columns) >= 6:
            df.columns = ["date", "open", "close", "high", "low", "volume",
                         "turnover", "amplitude", "pct_change", "change", "turnover_rate"]
        df["date"] = pd.to_datetime(df["date"])

        if cached_df is not None and not df.empty:
            df = pd.concat([cached_df, df]).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        df.to_csv(cache_path, index=False)
        mask = (df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))
        return df[mask].reset_index(drop=True)
    except Exception as e:
        print(f"[警告] 获取 {code} 数据失败: {e}")
        return cached_df if cached_df is not None else pd.DataFrame()


def get_index_daily(code: str = "000300", start_date: str = None, end_date: str = None) -> pd.DataFrame:
    """获取指数日线数据"""
    ensure_cache_dir()
    if start_date is None:
        start_date = settings.START_DATE
    if end_date is None:
        end_date = pd.Timestamp.now().strftime("%Y%m%d")

    cache_path = os.path.join(settings.CACHE_DIR, f"index_{code}.csv")
    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path, parse_dates=["date"])
        last_date = df["date"].max().strftime("%Y%m%d")
        if last_date >= end_date:
            mask = (df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))
            return df[mask].reset_index(drop=True)

    try:
        df = ak.stock_zh_index_daily(symbol=f"sh{code}")
        if df is None or df.empty:
            df = ak.index_zh_a_hist(symbol=code, period="daily",
                                     start_date=start_date, end_date=end_date)
        df = df.rename(columns={
            "日期": "date", "开盘": "open", "收盘": "close",
            "最高": "high", "最低": "low", "成交量": "volume",
        })
        if "date" not in df.columns:
            df = df.reset_index()
            df.columns = ["date"] + list(df.columns[1:])
        df["date"] = pd.to_datetime(df["date"])
        df = df[["date", "open", "high", "low", "close", "volume"]].copy()
        df = df.sort_values("date").reset_index(drop=True)
        df.to_csv(cache_path, index=False)
        mask = (df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))
        return df[mask].reset_index(drop=True)
    except Exception as e:
        print(f"[警告] 获取指数 {code} 数据失败: {e}")
        return pd.DataFrame()


def fetch_all_stocks(stock_list: pd.DataFrame = None, progress_callback=None) -> dict:
    """批量获取所有股票数据，返回 {code: DataFrame}"""
    if stock_list is None:
        stock_list = get_stock_list()
    all_data = {}
    total = len(stock_list)
    for i, row in stock_list.iterrows():
        code = row["code"]
        if progress_callback:
            progress_callback(i + 1, total, code)
        df = get_stock_daily(code)
        if not df.empty and len(df) >= 60:
            all_data[code] = df
    return all_data
