"""Binary classification evaluation utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)


def calculate_binary_metrics(
    y_true: Any,
    y_pred_proba: Any,
) -> dict[str, float]:
    """
    이진 분류 모델의 주요 평가 지표를 계산한다.

    Parameters
    ----------
    y_true
        실제 타깃값. 각 값은 0 또는 1이어야 한다.
    y_pred_proba
        양성 클래스(1)에 대한 예측 확률.

    Returns
    -------
    dict[str, float]
        다음 세 가지 평가 지표를 포함한 딕셔너리.

        - roc_auc
        - pr_auc
        - brier_score

    Raises
    ------
    ValueError
        실제값과 예측값의 길이가 다르거나,
        결측값 또는 무한값이 포함되어 있거나,
        타깃값이 0과 1로 구성되지 않았거나,
        예측 확률이 0~1 범위를 벗어난 경우 발생한다.
    """
    y_true_array = np.asarray(y_true).reshape(-1)
    y_pred_proba_array = np.asarray(
        y_pred_proba,
        dtype=float,
    ).reshape(-1)

    if len(y_true_array) != len(y_pred_proba_array):
        raise ValueError(
            "y_true와 y_pred_proba의 길이가 일치하지 않습니다. "
            f"y_true={len(y_true_array)}, "
            f"y_pred_proba={len(y_pred_proba_array)}"
        )

    if len(y_true_array) == 0:
        raise ValueError("평가 데이터가 비어 있습니다.")

    if not np.isfinite(y_pred_proba_array).all():
        raise ValueError(
            "y_pred_proba에 결측값 또는 무한값이 포함되어 있습니다."
        )

    if np.any((y_pred_proba_array < 0) | (y_pred_proba_array > 1)):
        raise ValueError(
            "y_pred_proba는 0 이상 1 이하의 확률값이어야 합니다."
        )

    unique_targets = set(np.unique(y_true_array).tolist())

    if not unique_targets.issubset({0, 1}):
        raise ValueError(
            "y_true는 0과 1로 구성된 이진 타깃이어야 합니다. "
            f"확인된 값: {sorted(unique_targets)}"
        )

    if len(unique_targets) < 2:
        raise ValueError(
            "ROC-AUC와 PR-AUC를 계산하려면 "
            "y_true에 0과 1이 모두 포함되어야 합니다."
        )

    return {
        "roc_auc": float(
            roc_auc_score(y_true_array, y_pred_proba_array)
        ),
        "pr_auc": float(
            average_precision_score(
                y_true_array,
                y_pred_proba_array,
            )
        ),
        "brier_score": float(
            brier_score_loss(
                y_true_array,
                y_pred_proba_array,
            )
        ),
    }