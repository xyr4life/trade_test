"""模型预测模块：加载模型给股票打分"""
import pandas as pd
import numpy as np
from features.technical import FEATURE_COLUMNS
from features.builder import build_features_for_stock


def predict_scores(model, all_data: dict, latest_only: bool = True) -> pd.DataFrame:
    """
    用训练好的模型给所有股票打分
    latest_only: True则只返回最新一天的分数
    返回 DataFrame: code, score, date
    """
    results = []
    for code, df in all_data.items():
        try:
            feat_df = build_features_for_stock(df, code)
            feat_df = feat_df.dropna(subset=FEATURE_COLUMNS)
            if feat_df.empty:
                continue
            if latest_only:
                feat_df = feat_df.tail(1)
            X = feat_df[FEATURE_COLUMNS].values
            scores = model.predict_proba(X)[:, 1]
            for idx, (_, row) in enumerate(feat_df.iterrows()):
                results.append({
                    "code": code,
                    "date": row["date"],
                    "score": scores[idx],
                })
        except Exception as e:
            continue
    if not results:
        return pd.DataFrame(columns=["code", "date", "score"])
    return pd.DataFrame(results).sort_values("score", ascending=False).reset_index(drop=True)
