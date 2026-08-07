"""Utilities for loading models and aligning model input features."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Sequence

import joblib
import pandas as pd
from catboost import CatBoostClassifier


def load_model_and_artifacts(
    model_path: str | Path,
    artifacts_path: str | Path,
    required_artifact_keys: Sequence[str] = ("feature_columns",),
) -> tuple[CatBoostClassifier, dict[str, Any]]:
    """
    저장된 CatBoost 모델과 전처리 artifacts를 불러온다.

    Parameters
    ----------
    model_path
        CatBoost 모델 파일 경로.
        예: models/final_catboost_model.cbm
    artifacts_path
        joblib로 저장한 artifacts 파일 경로.
        예: models/final_catboost_artifacts.pkl
    required_artifact_keys
        artifacts에 반드시 포함되어야 하는 키 목록.
        기본값은 ("feature_columns",)이다.

    Returns
    -------
    tuple[CatBoostClassifier, dict[str, Any]]
        불러온 CatBoost 모델과 artifacts 딕셔너리.

    Raises
    ------
    FileNotFoundError
        모델 파일 또는 artifacts 파일이 존재하지 않는 경우 발생한다.
    TypeError
        artifacts가 딕셔너리가 아닌 경우 발생한다.
    KeyError
        필요한 artifacts 항목이 존재하지 않는 경우 발생한다.
    """
    model_path = Path(model_path)
    artifacts_path = Path(artifacts_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"모델 파일을 찾을 수 없습니다: {model_path.resolve()}"
        )

    if not artifacts_path.is_file():
        raise FileNotFoundError(
            "artifacts 파일을 찾을 수 없습니다: "
            f"{artifacts_path.resolve()}"
        )

    model = CatBoostClassifier()
    model.load_model(str(model_path))

    artifacts = joblib.load(artifacts_path)

    if not isinstance(artifacts, dict):
        raise TypeError(
            "불러온 artifacts는 딕셔너리여야 합니다. "
            f"현재 자료형: {type(artifacts).__name__}"
        )

    missing_keys = [
        key
        for key in required_artifact_keys
        if key not in artifacts
    ]

    if missing_keys:
        raise KeyError(
            "artifacts에 필요한 항목이 없습니다: "
            f"{missing_keys}"
        )

    feature_columns = artifacts.get("feature_columns")

    if feature_columns is not None:
        if not isinstance(feature_columns, (list, tuple)):
            raise TypeError(
                "artifacts['feature_columns']는 "
                "list 또는 tuple이어야 합니다."
            )

        if len(feature_columns) == 0:
            raise ValueError(
                "artifacts['feature_columns']가 비어 있습니다."
            )

    return model, artifacts


def align_feature_columns(
    X: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    drop_extra: bool = True,
) -> pd.DataFrame:
    """
    입력 데이터의 열을 검증하고 학습 당시 Feature 순서로 정렬한다.

    다음 작업을 수행한다.

    1. 중복 열 확인
    2. 학습에 필요한 열의 누락 여부 확인
    3. 학습에 사용하지 않은 추가 열 확인
    4. 학습 당시 Feature 순서로 정렬

    Parameters
    ----------
    X
        모델에 입력할 pandas DataFrame.
    feature_columns
        모델 학습 당시 사용한 Feature 이름과 순서.
        일반적으로 artifacts["feature_columns"]를 전달한다.
    drop_extra
        True이면 학습에 사용되지 않은 추가 열을 제거하고 경고한다.
        False이면 추가 열이 존재할 때 ValueError를 발생시킨다.

    Returns
    -------
    pd.DataFrame
        학습 당시 Feature 순서로 정렬된 데이터프레임.

    Raises
    ------
    TypeError
        X가 pandas DataFrame이 아닌 경우 발생한다.
    ValueError
        중복 열이나 누락 열이 존재하는 경우 발생한다.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            "X는 pandas DataFrame이어야 합니다. "
            f"현재 자료형: {type(X).__name__}"
        )

    expected_columns = list(feature_columns)

    if not expected_columns:
        raise ValueError("feature_columns가 비어 있습니다.")

    duplicated_expected = pd.Index(
        expected_columns
    )[pd.Index(expected_columns).duplicated()].tolist()

    if duplicated_expected:
        raise ValueError(
            "feature_columns에 중복된 열이 있습니다: "
            f"{duplicated_expected}"
        )

    duplicated_input = X.columns[
        X.columns.duplicated()
    ].tolist()

    if duplicated_input:
        raise ValueError(
            "입력 데이터 X에 중복된 열이 있습니다: "
            f"{duplicated_input}"
        )

    missing_columns = [
        col
        for col in expected_columns
        if col not in X.columns
    ]

    if missing_columns:
        raise ValueError(
            "모델 입력에 필요한 열이 누락되었습니다.\n"
            f"누락 열 개수: {len(missing_columns)}\n"
            f"누락 열: {missing_columns}"
        )

    expected_column_set = set(expected_columns)

    extra_columns = [
        col
        for col in X.columns
        if col not in expected_column_set
    ]

    if extra_columns and not drop_extra:
        raise ValueError(
            "학습에 사용하지 않은 추가 열이 존재합니다.\n"
            f"추가 열 개수: {len(extra_columns)}\n"
            f"추가 열: {extra_columns}"
        )

    if extra_columns and drop_extra:
        warnings.warn(
            "학습에 사용하지 않은 추가 열을 제거합니다. "
            f"추가 열 개수: {len(extra_columns)}, "
            f"추가 열: {extra_columns}",
            UserWarning,
            stacklevel=2,
        )

    return X.loc[:, expected_columns].copy()