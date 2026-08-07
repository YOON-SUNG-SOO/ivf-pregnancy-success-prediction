"""Missing-value preprocessing utilities."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def impute_basic(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    num_cols: Sequence[str],
    cat_cols: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    학습 데이터 기준으로 수치형과 범주형 결측치를 대치한다.

    수치형 변수는 학습 데이터의 중앙값으로 대치하고,
    범주형 변수는 'Unknown'으로 대치한 뒤 문자열형으로 변환한다.
    """
    train_df = train_df.copy()
    valid_df = valid_df.copy()

    for col in num_cols:
        median_value = train_df[col].median()

        train_df[col] = train_df[col].fillna(median_value)
        valid_df[col] = valid_df[col].fillna(median_value)

    for col in cat_cols:
        train_df[col] = (
            train_df[col]
            .fillna("Unknown")
            .astype(str)
        )

        valid_df[col] = (
            valid_df[col]
            .fillna("Unknown")
            .astype(str)
        )

    return train_df, valid_df


def preprocess_m3(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    num_cols: Sequence[str],
    cat_cols: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    최종 결측 처리 전략 M3를 적용한다.

    학습 데이터에서 결측치가 존재하는 열을 기준으로
    결측 indicator를 생성한 뒤 기본 결측 대치를 수행한다.
    """
    tr = X_train.copy()
    va = X_valid.copy()

    missing_cols = tr.columns[
        tr.isnull().any()
    ].tolist()

    for col in missing_cols:
        tr[f"{col}_missing"] = (
            tr[col]
            .isnull()
            .astype(int)
        )

        va[f"{col}_missing"] = (
            va[col]
            .isnull()
            .astype(int)
        )

    tr, va = impute_basic(
        train_df=tr,
        valid_df=va,
        num_cols=num_cols,
        cat_cols=cat_cols,
    )

    return tr, va, missing_cols