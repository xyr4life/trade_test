"""ML模型训练模块：Walk-Forward滚动训练XGBoost"""
import os
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
import joblib
from config import settings
from features.technical import FEATURE_COLUMNS


def walk_forward_train(full_df: pd.DataFrame, progress_callback=None):
    """
    滚动窗口训练
    full_df: 包含 date, code, 特征列, label 的完整数据
    返回: (模型, 预测结果DataFrame, 各折AUC列表)
    """
    df = full_df.dropna(subset=FEATURE_COLUMNS + ["label"]).copy()
    dates = sorted(df["date"].unique())

    train_win = settings.TRAIN_WINDOW
    test_win = settings.TEST_WINDOW

    all_preds = []
    auc_scores = []
    best_model = None
    best_auc = 0

    n_folds = (len(dates) - train_win) // test_win
    if n_folds <= 0:
        # 数据不足，用全量训练
        X = df[FEATURE_COLUMNS].values
        y = df["label"].values
        model = XGBClassifier(**settings.MODEL_PARAMS)
        model.fit(X, y)
        df["pred_score"] = model.predict_proba(X)[:, 1]
        return model, df[["date", "code", "pred_score", "label", "forward_return"]], [0.5]

    for fold in range(n_folds):
        train_start = fold * test_win
        train_end = train_start + train_win
        test_end = min(train_end + test_win, len(dates))

        if test_end <= train_end:
            break

        train_dates = dates[train_start:train_end]
        test_dates = dates[train_end:test_end]

        train_mask = df["date"].isin(train_dates)
        test_mask = df["date"].isin(test_dates)

        X_train = df.loc[train_mask, FEATURE_COLUMNS].values
        y_train = df.loc[train_mask, "label"].values
        X_test = df.loc[test_mask, FEATURE_COLUMNS].values
        y_test = df.loc[test_mask, "label"].values

        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            continue

        model = XGBClassifier(**settings.MODEL_PARAMS)
        model.fit(X_train, y_train)

        pred_proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, pred_proba)
        auc_scores.append(auc)

        if progress_callback:
            progress_callback(fold + 1, n_folds, auc)

        if auc > best_auc:
            best_auc = auc
            best_model = model

        test_result = df.loc[test_mask, ["date", "code", "label", "forward_return"]].copy()
        test_result["pred_score"] = pred_proba
        all_preds.append(test_result)

    if not all_preds:
        X = df[FEATURE_COLUMNS].values
        y = df["label"].values
        model = XGBClassifier(**settings.MODEL_PARAMS)
        model.fit(X, y)
        df["pred_score"] = model.predict_proba(X)[:, 1]
        return model, df[["date", "code", "pred_score", "label", "forward_return"]], [0.5]

    pred_df = pd.concat(all_preds, ignore_index=True)
    return best_model, pred_df, auc_scores


def save_model(model, name: str = "latest"):
    """保存模型"""
    os.makedirs(settings.MODEL_DIR, exist_ok=True)
    path = os.path.join(settings.MODEL_DIR, f"model_{name}.pkl")
    joblib.dump(model, path)
    return path


def load_model(name: str = "latest"):
    """加载模型"""
    path = os.path.join(settings.MODEL_DIR, f"model_{name}.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return None


def get_feature_importance(model) -> pd.DataFrame:
    """获取特征重要性"""
    importance = model.feature_importances_
    fi = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": importance,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return fi
