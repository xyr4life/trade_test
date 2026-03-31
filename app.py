"""AQuant - AI量化交易系统 Streamlit主应用"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# ========== 页面配置 ==========
st.set_page_config(
    page_title="AQuant · AI量化交易系统",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ========== 自定义样式 ==========
st.markdown("""
<style>
    /* 全局字体和背景 */
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 1rem;
        max-width: 1200px;
    }

    /* 指标卡片 */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 20px 24px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    .metric-card.green {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        box-shadow: 0 4px 15px rgba(17, 153, 142, 0.3);
    }
    .metric-card.orange {
        background: linear-gradient(135deg, #F2994A 0%, #F2C94C 100%);
        box-shadow: 0 4px 15px rgba(242, 153, 74, 0.3);
    }
    .metric-card.red {
        background: linear-gradient(135deg, #ED213A 0%, #93291E 100%);
        box-shadow: 0 4px 15px rgba(237, 33, 58, 0.3);
    }
    .metric-card .value {
        font-size: 28px;
        font-weight: 700;
        margin: 4px 0;
    }
    .metric-card .label {
        font-size: 13px;
        opacity: 0.85;
    }

    /* 侧边栏样式 */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    [data-testid="stSidebar"] .stMarkdown {
        color: #e0e0e0;
    }

    /* 标题样式 */
    .page-header {
        font-size: 14px;
        color: #888;
        margin-bottom: 0;
    }
    .page-title {
        font-size: 28px;
        font-weight: 700;
        margin-top: 0;
        margin-bottom: 24px;
        background: linear-gradient(90deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* 表格优化 */
    .dataframe th {
        background-color: #f8f9fa !important;
        font-weight: 600 !important;
    }

    /* 选股卡片 */
    .stock-card {
        background: #fff;
        border: 1px solid #e8e8e8;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 8px;
        transition: all 0.2s;
    }
    .stock-card:hover {
        border-color: #667eea;
        box-shadow: 0 2px 12px rgba(102, 126, 234, 0.15);
    }
    .stock-name {
        font-size: 16px;
        font-weight: 600;
        color: #333;
    }
    .stock-code {
        font-size: 12px;
        color: #999;
    }
    .stock-score {
        font-size: 22px;
        font-weight: 700;
        color: #667eea;
    }

    /* 隐藏默认footer */
    footer {visibility: hidden;}

    /* tab样式 */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 8px 20px;
    }
</style>
""", unsafe_allow_html=True)


# ========== 工具函数 ==========
def metric_card(label, value, color=""):
    cls = f"metric-card {color}"
    return f"""
    <div class="{cls}">
        <div class="label">{label}</div>
        <div class="value">{value}</div>
    </div>
    """


@st.cache_data(ttl=3600, show_spinner=False)
def load_stock_list():
    from data.fetcher import get_stock_list
    return get_stock_list()


@st.cache_data(ttl=3600, show_spinner=False)
def load_stock_data(_stock_list, max_stocks=20):
    """加载股票数据（限制数量以加快速度）"""
    from data.fetcher import get_stock_daily
    from data.cleaner import clean_stock_data
    all_data = {}
    sl = _stock_list.head(max_stocks)
    for _, row in sl.iterrows():
        code = row["code"]
        df = get_stock_daily(code)
        if not df.empty and len(df) >= 120:
            df = clean_stock_data(df)
            all_data[code] = df
    return all_data


@st.cache_data(ttl=3600, show_spinner=False)
def load_index_data():
    from data.fetcher import get_index_daily
    return get_index_daily()


# ========== 侧边栏 ==========
with st.sidebar:
    st.markdown("## 🤖 AQuant")
    st.markdown("**AI 量化交易系统**")
    st.markdown("---")

    page = st.radio(
        "导航",
        ["🏠 系统总览", "🔍 智能选股", "📊 策略回测", "📈 信号看板", "⚙️ 系统设置"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; opacity:0.5; font-size:12px;'>"
        "AQuant v1.0<br>Powered by XGBoost</div>",
        unsafe_allow_html=True,
    )


# ========== 页面：系统总览 ==========
def page_overview():
    st.markdown('<p class="page-header">DASHBOARD</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-title">系统总览</p>', unsafe_allow_html=True)

    # 核心指标卡片
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(metric_card("股票池", "沪深300"), unsafe_allow_html=True)
    with col2:
        st.markdown(metric_card("策略类型", "ML选股", "green"), unsafe_allow_html=True)
    with col3:
        st.markdown(metric_card("调仓周期", "每周", "orange"), unsafe_allow_html=True)
    with col4:
        st.markdown(metric_card("持仓数量", f"{settings.TOP_N}只"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 系统状态
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown("#### 📋 系统架构")
        st.markdown("""
        | 模块 | 说明 | 状态 |
        |------|------|------|
        | 数据引擎 | akshare获取A股日线数据 | ✅ 就绪 |
        | 特征工程 | 26个技术指标特征 | ✅ 就绪 |
        | ML模型 | XGBoost分类器(Walk-Forward) | ✅ 就绪 |
        | 回测引擎 | 向量化回测+A股规则 | ✅ 就绪 |
        | 选股策略 | 周度调仓Top-N等权重 | ✅ 就绪 |
        """)

    with col_right:
        st.markdown("#### ⚡ 快速开始")
        st.info(
            "**第1步** → 智能选股：获取数据并训练模型\n\n"
            "**第2步** → 策略回测：验证策略历史表现\n\n"
            "**第3步** → 信号看板：查看最新推荐股票"
        )

    # 策略说明
    st.markdown("---")
    st.markdown("#### 📐 策略逻辑")
    st.markdown("""
    1. **数据获取** — 从akshare获取沪深300成分股历史日线数据（前复权）
    2. **特征计算** — 计算26个技术指标（均线、RSI、MACD、布林带、KDJ等）
    3. **模型训练** — XGBoost分类器，滚动窗口Walk-Forward训练，预测未来5日相对强弱
    4. **智能选股** — 按模型打分排序，选取Top 10只股票
    5. **仓位分配** — 等权重分配，每只10%仓位
    6. **周度调仓** — 每周五收盘后重新评分，周一开盘调仓
    """)

    st.caption("⚠️ 本系统仅供学习研究，不构成投资建议。投资有风险，入市需谨慎。")


# ========== 页面：智能选股 ==========
def page_stock_picking():
    st.markdown('<p class="page-header">STOCK PICKING</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-title">智能选股</p>', unsafe_allow_html=True)

    # 参数设置
    col1, col2, col3 = st.columns(3)
    with col1:
        max_stocks = st.slider("分析股票数量", 10, 50, 20, 5,
                               help="选择更多股票需要更长的数据下载和训练时间")
    with col2:
        top_n = st.slider("选股数量 (Top N)", 5, 20, settings.TOP_N)
    with col3:
        train_mode = st.selectbox("训练模式", ["快速模式（推荐）", "完整Walk-Forward"])

    st.markdown("---")

    if st.button("🚀 开始智能选股", type="primary", use_container_width=True):
        _run_stock_picking(max_stocks, top_n, train_mode)


def _run_stock_picking(max_stocks, top_n, train_mode):
    """执行选股流程"""
    from data.fetcher import get_stock_list, get_stock_daily
    from data.cleaner import clean_stock_data, build_price_matrix
    from features.builder import build_feature_matrix, prepare_training_data
    from models.trainer import walk_forward_train, save_model, get_feature_importance
    from models.predictor import predict_scores
    from strategy.portfolio import select_top_stocks, equal_weight_allocation

    progress = st.progress(0, text="准备中...")

    # 1. 获取股票列表
    progress.progress(5, text="📋 获取沪深300成分股列表...")
    stock_list = get_stock_list()
    st.success(f"获取到 {len(stock_list)} 只成分股")

    # 2. 下载数据
    progress.progress(10, text="📥 下载历史行情数据...")
    all_data = {}
    sl = stock_list.head(max_stocks)
    for i, (_, row) in enumerate(sl.iterrows()):
        code = row["code"]
        pct = 10 + int(40 * (i + 1) / len(sl))
        progress.progress(pct, text=f"📥 下载数据: {row['name']} ({code}) [{i+1}/{len(sl)}]")
        df = get_stock_daily(code)
        if not df.empty and len(df) >= 120:
            df = clean_stock_data(df)
            all_data[code] = df

    st.success(f"成功加载 {len(all_data)} 只股票数据")

    # 3. 特征工程
    progress.progress(55, text="🔧 计算技术指标特征...")
    feature_matrix = build_feature_matrix(all_data)
    if feature_matrix.empty:
        st.error("特征矩阵为空，请检查数据")
        return
    st.success(f"特征矩阵: {feature_matrix.shape[0]} 行 × {feature_matrix.shape[1]} 列")

    # 4. 准备训练数据
    progress.progress(65, text="🧹 准备训练数据...")
    X, y, meta, train_df = prepare_training_data(feature_matrix)
    st.success(f"训练样本: {len(X)} 条，正样本比例: {y.mean():.2%}")

    # 5. 训练模型
    progress.progress(70, text="🤖 训练XGBoost模型...")

    def train_progress(fold, total, auc):
        pct = 70 + int(20 * fold / max(total, 1))
        progress.progress(pct, text=f"🤖 训练中: 第{fold}/{total}折, AUC={auc:.4f}")

    model, pred_df, auc_scores = walk_forward_train(train_df, progress_callback=train_progress)

    avg_auc = np.mean(auc_scores)
    st.success(f"模型训练完成! 平均AUC: {avg_auc:.4f} ({len(auc_scores)}折)")

    # 保存模型
    model_path = save_model(model)
    progress.progress(92, text="💾 保存模型...")

    # 6. 预测打分
    progress.progress(95, text="📊 生成最新选股推荐...")
    scores = predict_scores(model, all_data, latest_only=True)
    selected = select_top_stocks(scores, top_n)
    selected = equal_weight_allocation(selected)

    progress.progress(100, text="✅ 完成!")

    # 保存到session
    st.session_state["model"] = model
    st.session_state["all_data"] = all_data
    st.session_state["pred_df"] = pred_df
    st.session_state["auc_scores"] = auc_scores
    st.session_state["scores"] = scores
    st.session_state["selected"] = selected
    st.session_state["feature_matrix"] = feature_matrix
    st.session_state["stock_list"] = stock_list
    st.session_state["train_df"] = train_df

    st.markdown("---")

    # === 展示结果 ===
    st.markdown("### 🏆 推荐持仓")

    # 合并股票名称
    name_map = dict(zip(stock_list["code"], stock_list["name"]))
    selected["name"] = selected["code"].map(name_map).fillna("--")

    cols = st.columns(min(5, len(selected)))
    for i, (_, row) in enumerate(selected.iterrows()):
        with cols[i % len(cols)]:
            score_pct = row["score"] * 100
            color = "#11998e" if score_pct >= 60 else "#F2994A" if score_pct >= 50 else "#999"
            st.markdown(f"""
            <div class="stock-card">
                <div class="stock-name">{row['name']}</div>
                <div class="stock-code">{row['code']}</div>
                <div class="stock-score" style="color:{color}">{score_pct:.1f}分</div>
                <div style="font-size:12px;color:#999">权重 {row['weight']:.1%}</div>
            </div>
            """, unsafe_allow_html=True)

    # 完整排名表
    st.markdown("### 📋 完整评分排名")
    display_scores = scores.head(30).copy()
    display_scores["name"] = display_scores["code"].map(name_map).fillna("--")
    display_scores["score"] = display_scores["score"].round(4)
    display_scores["排名"] = range(1, len(display_scores) + 1)
    st.dataframe(
        display_scores[["排名", "code", "name", "score", "date"]].rename(
            columns={"code": "代码", "name": "名称", "score": "ML评分", "date": "日期"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    # 特征重要性
    st.markdown("### 🔬 特征重要性")
    fi = get_feature_importance(model)
    fig = px.bar(
        fi.head(15), x="importance", y="feature", orientation="h",
        color="importance", color_continuous_scale="Viridis",
    )
    fig.update_layout(
        height=400, yaxis=dict(autorange="reversed"),
        margin=dict(l=0, r=0, t=30, b=0),
        coloraxis_showscale=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    # AUC曲线
    if len(auc_scores) > 1:
        st.markdown("### 📈 Walk-Forward AUC")
        fig_auc = go.Figure()
        fig_auc.add_trace(go.Scatter(
            y=auc_scores, mode="lines+markers",
            line=dict(color="#667eea", width=2),
            marker=dict(size=6),
        ))
        fig_auc.add_hline(y=0.5, line_dash="dash", line_color="red",
                          annotation_text="随机基准 (0.5)")
        fig_auc.add_hline(y=avg_auc, line_dash="dot", line_color="green",
                          annotation_text=f"平均 ({avg_auc:.4f})")
        fig_auc.update_layout(
            height=300, xaxis_title="折数", yaxis_title="AUC",
            margin=dict(l=0, r=0, t=30, b=0),
        )
        st.plotly_chart(fig_auc, use_container_width=True)


# ========== 页面：策略回测 ==========
def page_backtest():
    st.markdown('<p class="page-header">BACKTEST</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-title">策略回测</p>', unsafe_allow_html=True)

    if "pred_df" not in st.session_state or "all_data" not in st.session_state:
        st.warning("⚠️ 请先在「智能选股」页面运行模型训练")
        return

    pred_df = st.session_state["pred_df"]
    all_data = st.session_state["all_data"]

    # 计算可选日期范围
    pred_dates = pd.to_datetime(pred_df["date"])
    min_date = pred_dates.min().date()
    max_date = pred_dates.max().date()

    # 参数
    col1, col2, col3 = st.columns(3)
    with col1:
        capital = st.number_input("初始资金(万)", 10, 1000, 100, 10) * 10000
    with col2:
        bt_top_n = st.slider("持仓数量", 3, 20, settings.TOP_N)
    with col3:
        commission = st.number_input("佣金(%)", 0.01, 0.10, 0.03, 0.01) / 100

    # 回测时间范围
    st.markdown("##### 回测时间范围")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        bt_start = st.date_input("开始日期", value=min_date, min_value=min_date, max_value=max_date)
    with col_d2:
        bt_end = st.date_input("结束日期", value=max_date, min_value=min_date, max_value=max_date)

    if bt_start >= bt_end:
        st.error("开始日期必须早于结束日期")
        return

    # 按日期过滤预测数据
    filtered_pred = pred_df[
        (pd.to_datetime(pred_df["date"]).dt.date >= bt_start) &
        (pd.to_datetime(pred_df["date"]).dt.date <= bt_end)
    ]
    st.caption(f"回测区间: {bt_start} ~ {bt_end}，共 {filtered_pred['date'].nunique()} 个交易日")

    if st.button("🔄 运行回测", type="primary", use_container_width=True):
        _run_backtest(filtered_pred, all_data, capital, bt_top_n, commission)


def _run_backtest(pred_df, all_data, capital, bt_top_n, commission):
    from data.cleaner import build_price_matrix
    from backtest.engine import BacktestEngine
    from backtest.metrics import calc_metrics, calc_monthly_returns, calc_drawdown_series
    from data.fetcher import get_index_daily

    with st.spinner("正在回测..."):
        price_matrix = build_price_matrix(all_data)
        engine = BacktestEngine(
            initial_capital=capital, top_n=bt_top_n, commission=commission,
        )
        result = engine.run(pred_df, price_matrix)

    equity = result["equity"]
    if equity.empty:
        st.error("回测无结果，可能是数据不足")
        return

    # 获取基准
    index_data = get_index_daily()
    benchmark = None
    if not index_data.empty:
        benchmark = index_data.set_index("date")["close"]

    metrics = calc_metrics(equity, benchmark)

    st.session_state["bt_result"] = result
    st.session_state["bt_metrics"] = metrics

    # === 核心指标卡片 ===
    st.markdown("### 📊 回测结果")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        color = "green" if metrics.get("总收益率_raw", 0) > 0 else "red"
        st.markdown(metric_card("总收益率", metrics["总收益率"], color), unsafe_allow_html=True)
    with c2:
        color = "green" if metrics.get("年化收益率_raw", 0) > 0 else "red"
        st.markdown(metric_card("年化收益率", metrics["年化收益率"], color), unsafe_allow_html=True)
    with c3:
        sharpe_v = metrics.get("夏普比率_raw", 0)
        color = "green" if sharpe_v > 1 else "orange" if sharpe_v > 0 else "red"
        st.markdown(metric_card("夏普比率", metrics["夏普比率"], color), unsafe_allow_html=True)
    with c4:
        st.markdown(metric_card("最大回撤", metrics["最大回撤"], "red"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 第二行指标
    if "超额收益(Alpha)" in metrics:
        c5, c6, c7, c8 = st.columns(4)
        with c5:
            st.markdown(metric_card("基准收益率", metrics["基准收益率"]), unsafe_allow_html=True)
        with c6:
            alpha_v = metrics.get("超额收益_raw", 0)
            color = "green" if alpha_v > 0 else "red"
            st.markdown(metric_card("超额收益", metrics["超额收益(Alpha)"], color), unsafe_allow_html=True)
        with c7:
            st.markdown(metric_card("日胜率", metrics["日胜率"], "orange"), unsafe_allow_html=True)
        with c8:
            st.markdown(metric_card("Calmar比率", metrics["Calmar比率"]), unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

    # === 净值曲线 ===
    st.markdown("### 📈 净值曲线")
    nav = result["nav"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=nav.index, y=nav.values, mode="lines",
        name="策略净值",
        line=dict(color="#667eea", width=2),
        fill="tozeroy", fillcolor="rgba(102,126,234,0.08)",
    ))
    # 基准
    if benchmark is not None and not benchmark.empty:
        bench_aligned = benchmark.reindex(nav.index).ffill().dropna()
        if len(bench_aligned) >= 2:
            bench_nav = bench_aligned / bench_aligned.iloc[0]
            fig.add_trace(go.Scatter(
                x=bench_nav.index, y=bench_nav.values, mode="lines",
                name="沪深300",
                line=dict(color="#999", width=1.5, dash="dot"),
            ))
    fig.update_layout(
        height=400,
        xaxis_title="日期", yaxis_title="净值",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=0, r=0, t=30, b=0),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    # === 回撤曲线 ===
    col_dd, col_monthly = st.columns(2)

    with col_dd:
        st.markdown("### 📉 回撤曲线")
        dd = calc_drawdown_series(equity)
        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(
            x=dd.index, y=dd.values, mode="lines",
            line=dict(color="#ED213A", width=1.5),
            fill="tozeroy", fillcolor="rgba(237,33,58,0.1)",
        ))
        fig_dd.update_layout(
            height=300, yaxis_tickformat=".1%",
            margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig_dd, use_container_width=True)

    with col_monthly:
        st.markdown("### 🗓️ 月度收益")
        monthly = calc_monthly_returns(equity)
        if not monthly.empty:
            fig_heat = px.imshow(
                monthly.values * 100,
                x=monthly.columns, y=monthly.index.astype(str),
                color_continuous_scale="RdYlGn",
                aspect="auto",
                labels=dict(color="收益率(%)"),
            )
            fig_heat.update_layout(
                height=300,
                margin=dict(l=0, r=0, t=10, b=0),
            )
            st.plotly_chart(fig_heat, use_container_width=True)

    # === 详细指标 ===
    st.markdown("### 📋 详细指标")
    display_metrics = {k: v for k, v in metrics.items() if not k.endswith("_raw")}
    metrics_df = pd.DataFrame(list(display_metrics.items()), columns=["指标", "数值"])
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    # === 交易记录 ===
    trade_log = result["trade_log"]
    if not trade_log.empty:
        st.markdown("### 📝 交易记录")
        stock_list = st.session_state.get("stock_list", pd.DataFrame())
        if not stock_list.empty:
            name_map = dict(zip(stock_list["code"], stock_list["name"]))
            trade_log["name"] = trade_log["code"].map(name_map).fillna("--")
        trade_log["price"] = trade_log["price"].round(2)
        st.dataframe(
            trade_log.sort_values("date", ascending=False).head(50),
            use_container_width=True, hide_index=True,
        )


# ========== 页面：信号看板 ==========
def page_signals():
    st.markdown('<p class="page-header">SIGNALS</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-title">信号看板</p>', unsafe_allow_html=True)

    if "scores" not in st.session_state:
        st.warning("⚠️ 请先在「智能选股」页面运行模型训练")
        return

    scores = st.session_state["scores"]
    selected = st.session_state["selected"]
    stock_list = st.session_state.get("stock_list", pd.DataFrame())
    name_map = dict(zip(stock_list["code"], stock_list["name"])) if not stock_list.empty else {}

    # 今日推荐
    st.markdown("### 🎯 今日推荐持仓")

    if selected is not None and not selected.empty:
        for i in range(0, len(selected), 5):
            cols = st.columns(5)
            for j, col in enumerate(cols):
                idx = i + j
                if idx >= len(selected):
                    break
                row = selected.iloc[idx]
                name = name_map.get(row["code"], "--")
                score_pct = row["score"] * 100
                with col:
                    if score_pct >= 65:
                        color_cls = "green"
                    elif score_pct >= 55:
                        color_cls = "orange"
                    else:
                        color_cls = ""
                    st.markdown(
                        metric_card(f'{name}<br><small>{row["code"]}</small>',
                                    f"{score_pct:.1f}分", color_cls),
                        unsafe_allow_html=True,
                    )
            st.markdown("<br>", unsafe_allow_html=True)

    # 分数分布图
    st.markdown("### 📊 全市场评分分布")
    fig_dist = px.histogram(
        scores, x="score", nbins=30,
        color_discrete_sequence=["#667eea"],
        labels={"score": "ML评分", "count": "股票数量"},
    )
    fig_dist.update_layout(
        height=300,
        margin=dict(l=0, r=0, t=30, b=0),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    # 完整信号列表
    st.markdown("### 📋 完整评分列表")
    display = scores.copy()
    display["name"] = display["code"].map(name_map).fillna("--")
    display["score"] = display["score"].round(4)
    display["rank"] = range(1, len(display) + 1)

    # 高亮选中的
    selected_codes = set(selected["code"].tolist()) if selected is not None else set()
    display["推荐"] = display["code"].apply(lambda x: "⭐" if x in selected_codes else "")

    st.dataframe(
        display[["rank", "推荐", "code", "name", "score"]].rename(
            columns={"rank": "排名", "code": "代码", "name": "名称", "score": "评分"}
        ),
        use_container_width=True,
        hide_index=True,
        height=500,
    )


# ========== 页面：系统设置 ==========
def page_settings():
    st.markdown('<p class="page-header">SETTINGS</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-title">系统设置</p>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["策略参数", "数据配置", "关于"])

    with tab1:
        st.markdown("#### 策略参数")
        col1, col2 = st.columns(2)
        with col1:
            st.number_input("初始资金(万)", value=settings.INITIAL_CAPITAL // 10000, disabled=True)
            st.number_input("持仓数量", value=settings.TOP_N, disabled=True)
            st.text_input("调仓频率", value="每周五", disabled=True)
        with col2:
            st.number_input("佣金率(%)", value=settings.COMMISSION_RATE * 100, disabled=True)
            st.number_input("印花税(%)", value=settings.STAMP_TAX_RATE * 100, disabled=True)
            st.number_input("滑点(%)", value=settings.SLIPPAGE * 100, disabled=True)

        st.info("💡 参数修改请编辑 `config/settings.py` 文件后重启应用")

    with tab2:
        st.markdown("#### 数据配置")
        st.text_input("股票池", value="沪深300 (CSI 300)", disabled=True)
        st.text_input("数据起始日期", value=settings.START_DATE, disabled=True)
        st.text_input("缓存目录", value=settings.CACHE_DIR, disabled=True)
        st.text_input("模型目录", value=settings.MODEL_DIR, disabled=True)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ 清除数据缓存"):
                import shutil
                if os.path.exists(settings.CACHE_DIR):
                    shutil.rmtree(settings.CACHE_DIR)
                    os.makedirs(settings.CACHE_DIR)
                    st.success("缓存已清除")
        with col2:
            if st.button("🗑️ 清除模型缓存"):
                import shutil
                if os.path.exists(settings.MODEL_DIR):
                    shutil.rmtree(settings.MODEL_DIR)
                    os.makedirs(settings.MODEL_DIR)
                    st.success("模型缓存已清除")

    with tab3:
        st.markdown("#### 关于 AQuant")
        st.markdown("""
        **AQuant** 是一个基于机器学习的A股量化选股系统。

        **技术栈**：
        - 数据源：akshare（免费A股数据）
        - ML模型：XGBoost（梯度提升树）
        - 特征工程：ta库（26个技术指标）
        - 回测引擎：自研向量化回测
        - 前端：Streamlit + Plotly

        **核心策略**：
        - 使用Walk-Forward训练避免过拟合
        - 周度调仓，等权重持有Top N
        - 完整模拟A股交易规则（T+1、涨跌停、手续费）

        **免责声明**：
        本系统仅供学习研究使用，不构成任何投资建议。
        股市有风险，投资需谨慎。
        """)


# ========== 路由 ==========
from config import settings

if page == "🏠 系统总览":
    page_overview()
elif page == "🔍 智能选股":
    page_stock_picking()
elif page == "📊 策略回测":
    page_backtest()
elif page == "📈 信号看板":
    page_signals()
elif page == "⚙️ 系统设置":
    page_settings()
