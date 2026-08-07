# Model Guide

## 1. 문서 목적

이 문서는 IVF 임신 성공 예측 프로젝트에서 최종적으로 선정한 모델의 구성, 학습 조건, 저장 및 불러오기 방법, 예측 입력 데이터 조건과 재사용 절차를 설명한다.

프로젝트의 분석 과정과 모델 선정 근거는 루트 `README.md`와 각 분석 노트북에서 다루며, 이 문서는 저장된 최종 모델을 다시 불러와 예측에 활용하는 과정에 초점을 둔다.

주요 목적은 다음과 같다.

* 최종 모델과 관련 파일의 역할을 설명한다.
* 모델 학습에 사용된 주요 조건을 기록한다.
* 모델과 전처리 아티팩트의 저장 및 불러오기 방법을 설명한다.
* 새로운 데이터에 모델을 적용할 때 필요한 입력 조건을 정의한다.
* 모델 재현과 활용 과정에서 발생할 수 있는 제한사항을 명시한다.

---

## 2. 최종 모델 개요

이 프로젝트의 최종 모델은 `CatBoostClassifier`이다.

최종 모델 구성은 다음과 같다.

| 항목             | 최종 설정                        |
| -------------- | ---------------------------- |
| 예측 목표          | 출산까지 이어진 임신 성공 여부 예측         |
| 예측 시점          | 배아 이식 직전                     |
| 모델             | CatBoostClassifier           |
| 학습 범위          | IVF와 DI 데이터를 통합한 ALL 모델      |
| 최종 Feature Set | B3-lite                      |
| 결측치 처리 전략      | M3                           |
| 수치형 결측치        | 학습 데이터 기준 중앙값 대치             |
| 범주형 결측치        | `"Unknown"`으로 대치             |
| 결측 여부 변수       | 학습 데이터에서 결측이 존재한 컬럼을 기준으로 생성 |
| 주요 평가 지표       | ROC-AUC, PR-AUC, Brier Score |
| 확률 출력          | `predict_proba()`의 양성 클래스 확률 |

최종 Feature Set인 B3-lite는 임상 정보, 배아 관련 정보, 이식 정보, 시점 및 프로토콜 관련 변수 가운데 예측 시점인 배아 이식 직전까지 확인 가능한 변수로 구성된다.

시술 결과 이후에 생성되는 변수와 예측 시점을 위반하는 변수는 데이터 누수 방지를 위해 제외하였다.

---

## 3. 모델 디렉터리 및 파일 구성

`models/` 디렉터리는 최종 모델 파일과 모델 재사용에 필요한 아티팩트를 관리하기 위한 공간이다.

예시 구조는 다음과 같다.

```text
models/
├── README.md
├── final_catboost_model.cbm
└── final_catboost_artifacts.pkl
```

각 파일의 역할은 다음과 같다.

| 파일                             | 설명                                         |
| ------------------------------ | ------------------------------------------ |
| `README.md`                    | 최종 모델의 구성과 사용 방법 설명                        |
| `final_catboost_model.cbm`     | 학습이 완료된 CatBoost 모델                        |
| `final_catboost_artifacts.pkl` | 입력 컬럼, 자료형 구분, 결측 처리 정보 등 모델 재사용에 필요한 아티팩트 |

모델 파일과 아티팩트 파일은 반드시 함께 관리해야 한다.

`final_catboost_model.cbm`만으로도 모델 객체를 불러올 수 있지만, 학습 당시 사용한 입력 컬럼과 전처리 기준을 복원할 수 없으면 동일한 조건의 예측을 수행하기 어렵다.

---

## 4. 저장된 아티팩트 구성

`final_catboost_artifacts.pkl`에는 모델 자체가 아닌 모델 재사용에 필요한 전처리 정보와 메타데이터가 저장된다.

권장 아티팩트 구성은 다음과 같다.

```python
artifacts = {
    "feature_columns": feature_columns,
    "cat_cols": cat_cols,
    "num_cols": num_cols,
    "missing_indicator_columns": missing_indicator_columns,
    "numeric_fill_values": numeric_fill_values,
    "categorical_fill_value": "Unknown",
    "target_column": "임신 성공 여부",
    "feature_set": "B3-lite",
    "missing_strategy": "M3",
    "prediction_time": "배아 이식 직전",
    "random_seed": 2024,
}
```

각 항목의 역할은 다음과 같다.

| 항목                          | 설명                            |
| --------------------------- | ----------------------------- |
| `feature_columns`           | 모델 학습에 최종적으로 사용된 전체 컬럼 목록과 순서 |
| `cat_cols`                  | CatBoost에 범주형 변수로 전달한 컬럼 목록   |
| `num_cols`                  | 수치형 변수 목록                     |
| `missing_indicator_columns` | 결측 여부 파생변수를 생성해야 하는 원본 컬럼 목록  |
| `numeric_fill_values`       | 학습 데이터에서 계산한 수치형 컬럼별 중앙값      |
| `categorical_fill_value`    | 범주형 결측치 대체값                   |
| `target_column`             | 예측 대상 변수 이름                   |
| `feature_set`               | 최종 Feature Set 이름             |
| `missing_strategy`          | 적용한 결측치 처리 전략                 |
| `prediction_time`           | 모델이 가정하는 예측 시점                |
| `random_seed`               | 학습 및 데이터 분할에 사용한 기준 seed      |

`feature_columns`, `cat_cols`, `num_cols`는 모델 입력을 다시 구성하기 위해 필요한 정보이다.

`missing_indicator_columns`와 `numeric_fill_values`는 새로운 데이터에 학습 당시와 동일한 M3 전처리를 적용하기 위해 필요하다.

메타데이터 항목은 모델 입력에 직접 사용되지는 않지만, 저장된 모델의 실험 조건과 용도를 확인하는 데 도움이 된다.

---

## 5. 최종 모델 선정 이유

최종 모델은 단일 성능 지표만으로 결정하지 않고, 여러 모델을 동일한 조건에서 비교한 결과를 종합하여 선정하였다.

비교에 포함된 모델은 다음과 같다.

* Logistic Regression
* Random Forest
* LightGBM
* XGBoost
* CatBoost
* Soft Voting Ensemble

모든 모델은 동일한 Feature Set인 B3-lite, 동일한 M3 결측치 처리 전략, 동일한 학습·검증 데이터 분할과 동일한 평가 지표를 기준으로 비교하였다.

CatBoost를 최종 모델로 선정한 주요 이유는 다음과 같다.

첫째, CatBoost는 여러 random seed 실험에서 ROC-AUC와 PR-AUC가 전반적으로 가장 높거나 최고 수준과 유사하게 나타났다.

둘째, Brier Score에서도 안정적인 결과를 보여 단순한 분류 순위뿐 아니라 예측 확률의 정확성 측면에서도 경쟁력이 있었다.

셋째, 범주형 변수가 포함된 데이터 구조를 직접 처리할 수 있어 과도한 인코딩 없이 모델을 구성할 수 있었다.

넷째, SHAP을 이용해 변수별 영향 방향과 개별 예측 근거를 분석할 수 있어 모델 해석 가능성을 확보할 수 있었다.

다섯째, IVF 전용 모델과 DI 전용 모델을 별도로 학습한 뒤 시술 유형에 따라 예측 모델을 선택하는 Rule-based ensemble도 실험했지만, 통합 ALL 모델보다 PR-AUC가 감소하고 Brier Score가 증가하였다.

따라서 모델 구조를 복잡하게 분리하는 것보다 IVF와 DI 데이터를 함께 학습한 단일 CatBoost 모델을 유지하는 것이 성능, 안정성, 관리 편의성 측면에서 더 적절하다고 판단하였다.

---

## 6. 학습 데이터와 주요 학습 설정

### 6.1 학습 데이터 범위

최종 모델은 IVF와 DI 데이터를 통합한 전체 학습 데이터를 사용한다.

데이터 분할은 타깃 비율을 유지하기 위해 stratified split을 적용하였다. 모델 비교 과정에서는 모든 모델에 동일한 학습·검증 데이터 분할을 사용하였다.

독립 test 데이터에는 정답인 `임신 성공 여부` 컬럼이 존재하지 않으므로, test 데이터는 최종 확률 예측 생성에만 사용할 수 있다.

### 6.2 Feature Set

최종 Feature Set은 B3-lite이다.

B3-lite에는 다음 변수 그룹이 포함된다.

* 환자의 기본 임상 정보
* 난임 및 시술 관련 정보
* 배아 생성 관련 정보
* 배아 이식 관련 정보
* 시술 시점과 프로토콜 관련 정보
* 학습 데이터 기준 결측 여부 파생변수

B3-full에서는 추가적인 시점 파생변수를 실험했지만, B3-lite 대비 ROC-AUC와 PR-AUC 증가 폭이 매우 작았다.

추가 복잡도에 비해 성능 이득이 제한적이었으므로 최종 Feature Set은 B3-lite로 유지하였다.

### 6.3 결측치 처리

최종 결측치 처리 전략은 M3이다.

M3의 처리 원칙은 다음과 같다.

1. 수치형 변수의 결측치는 학습 데이터에서 계산한 중앙값으로 대치한다.
2. 범주형 변수의 결측치는 `"Unknown"` 문자열로 대치한다.
3. 학습 데이터에서 결측치가 하나 이상 존재한 컬럼에 대해 결측 여부 변수를 생성한다.
4. 검증 데이터와 새로운 예측 데이터에도 학습 데이터에서 확정한 동일한 기준을 적용한다.

검증 데이터나 예측 데이터만을 이용해 중앙값이나 결측 여부 변수 목록을 새로 계산하면 데이터마다 전처리 기준이 달라질 수 있으므로 주의해야 한다.

### 6.4 CatBoost 주요 설정

최종 모델에서 사용한 주요 설정은 다음과 같다.

```python
final_params = {
    "iterations": 3000,
    "learning_rate": 0.03,
    "depth": 5,
    "l2_leaf_reg": 10,
    "bagging_temperature": 0.5,
    "bootstrap_type": "Bayesian",
    "eval_metric": "AUC",
    "random_seed": 2024,
    "task_type": "GPU",
    "devices": "0",
    "verbose": 200,
}
```

학습 과정에서는 검증 데이터 성능이 일정 횟수 이상 개선되지 않을 경우 학습을 종료하도록 early stopping을 적용하였다.

```python
early_stopping_rounds = 150
```

GPU를 사용할 수 없는 환경에서는 다음과 같이 실행 장치를 CPU로 변경해야 한다.

```python
final_params["task_type"] = "CPU"
final_params.pop("devices", None)
```

CPU와 GPU 환경에서는 내부 연산 방식의 차이로 인해 예측값이나 평가 지표가 매우 미세하게 달라질 수 있다.

---

## 7. 모델 및 아티팩트 저장 방법

### 7.1 CatBoost 모델 저장

학습이 완료된 CatBoost 모델은 CatBoost 전용 모델 형식으로 저장한다.

```python
from pathlib import Path

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODEL_DIR / "final_catboost_model.cbm"

final_model.save_model(str(model_path))
```

저장된 `.cbm` 파일에는 학습이 완료된 CatBoost 모델 구조와 파라미터가 포함된다.

### 7.2 수치형 중앙값 저장

새로운 데이터에도 동일한 결측치 처리를 적용하려면 학습 데이터에서 계산한 중앙값을 저장해야 한다.

```python
numeric_fill_values = (
    X_train_b3_lite[num_cols]
    .median()
    .to_dict()
)
```

### 7.3 결측 indicator 대상 컬럼 저장

결측 여부 변수는 학습 데이터에서 결측치가 존재한 컬럼만을 기준으로 생성한다.

```python
missing_indicator_columns = [
    col
    for col in X_train_b3_lite.columns
    if X_train_b3_lite[col].isna().any()
]
```

이미 전처리 후 데이터만 보유하고 있다면, 결측 indicator 대상 컬럼은 전처리 함수 실행 과정에서 별도로 기록해야 한다.

### 7.4 아티팩트 저장

```python
import joblib

artifacts = {
    "feature_columns": X_train_b3_lite.columns.tolist(),
    "cat_cols": list(cat_cols),
    "num_cols": list(num_cols),
    "missing_indicator_columns": missing_indicator_columns,
    "numeric_fill_values": numeric_fill_values,
    "categorical_fill_value": "Unknown",
    "target_column": "임신 성공 여부",
    "feature_set": "B3-lite",
    "missing_strategy": "M3",
    "prediction_time": "배아 이식 직전",
    "random_seed": 2024,
}

artifact_path = MODEL_DIR / "final_catboost_artifacts.pkl"

joblib.dump(artifacts, artifact_path)
```

모델과 아티팩트를 저장한 후에는 두 파일이 모두 생성되었는지 확인한다.

```python
print(model_path.exists())
print(artifact_path.exists())
```

---

## 8. 모델 및 아티팩트 불러오기 방법

### 8.1 CatBoost 모델 불러오기

```python
from pathlib import Path
from catboost import CatBoostClassifier

MODEL_DIR = Path("models")
model_path = MODEL_DIR / "final_catboost_model.cbm"

loaded_model = CatBoostClassifier()
loaded_model.load_model(str(model_path))
```

### 8.2 아티팩트 불러오기

```python
import joblib

artifact_path = MODEL_DIR / "final_catboost_artifacts.pkl"
artifacts = joblib.load(artifact_path)
```

필요한 항목은 다음과 같이 가져온다.

```python
feature_columns = artifacts["feature_columns"]
cat_cols = artifacts["cat_cols"]
num_cols = artifacts["num_cols"]

missing_indicator_columns = artifacts["missing_indicator_columns"]
numeric_fill_values = artifacts["numeric_fill_values"]
categorical_fill_value = artifacts["categorical_fill_value"]
```

### 8.3 파일 존재 여부 확인

모델을 불러오기 전에 파일 존재 여부를 확인하면 경로 오류를 빠르게 확인할 수 있다.

```python
if not model_path.exists():
    raise FileNotFoundError(
        f"모델 파일을 찾을 수 없습니다: {model_path}"
    )

if not artifact_path.exists():
    raise FileNotFoundError(
        f"아티팩트 파일을 찾을 수 없습니다: {artifact_path}"
    )
```

---

## 9. 예측 입력 데이터 조건

새로운 데이터에 최종 모델을 적용하려면 학습 당시와 동일한 입력 구조를 유지해야 한다.

### 9.1 예측 시점

입력 데이터는 배아 이식 직전까지 확인 가능한 정보만 포함해야 한다.

다음 정보는 사용할 수 없다.

* 배아 이식 이후에 생성된 정보
* 임신 확인 이후의 결과 정보
* 출산 결과와 직접 연결된 정보
* 실제 운영 시점에 확인할 수 없는 사후 변수
* 타깃 또는 타깃을 사실상 직접 나타내는 변수

예측 시점 이후의 변수를 입력하면 데이터 누수가 발생하여 모델 성능을 실제보다 높게 평가할 수 있다.

### 9.2 컬럼 이름

입력 데이터의 컬럼 이름은 학습 데이터와 동일해야 한다.

```python
missing_columns = [
    col
    for col in feature_columns
    if col not in X_new.columns
]
```

필수 컬럼이 누락된 경우에는 예측을 중단하고 입력 데이터를 점검해야 한다.

```python
if missing_columns:
    raise ValueError(
        f"예측 입력 데이터에 필요한 컬럼이 누락되었습니다: "
        f"{missing_columns}"
    )
```

### 9.3 컬럼 순서

CatBoost 모델에 입력하기 전에는 반드시 학습 당시의 컬럼 순서로 정렬한다.

```python
X_new = X_new[feature_columns]
```

동일한 이름의 컬럼이 존재하더라도 순서가 다르면 잘못된 입력으로 처리될 수 있으므로, `feature_columns`를 이용한 재정렬 과정이 필요하다.

### 9.4 자료형

범주형 컬럼은 문자열로 통일한다.

```python
for col in cat_cols:
    X_new[col] = X_new[col].astype(str)
```

수치형 컬럼은 숫자형으로 변환할 수 있어야 한다.

```python
import pandas as pd

for col in num_cols:
    X_new[col] = pd.to_numeric(
        X_new[col],
        errors="coerce",
    )
```

숫자로 변환할 수 없는 값은 `NaN`으로 변환한 뒤 학습 데이터 기준 중앙값으로 대치한다.

### 9.5 추가 컬럼

입력 데이터에 모델이 사용하지 않는 추가 컬럼이 존재해도 최종 입력 단계에서 `feature_columns`만 선택하면 모델에 전달되지 않는다.

다만 컬럼명이 중복되거나, 같은 의미의 변수가 서로 다른 이름으로 저장된 경우에는 별도로 정리해야 한다.

---

## 10. 예측 확률 생성 방법

CatBoost 분류 모델의 `predict_proba()`를 사용하면 각 클래스에 대한 예측 확률을 얻을 수 있다.

```python
pred_proba = loaded_model.predict_proba(X_new)
```

이진 분류 문제에서는 일반적으로 다음 형태의 결과가 반환된다.

```text
[
    [실패 확률, 성공 확률],
    [실패 확률, 성공 확률],
    ...
]
```

출산까지 이어진 임신 성공 확률은 두 번째 열을 선택한다.

```python
success_probability = loaded_model.predict_proba(X_new)[:, 1]
```

예측 결과를 데이터프레임에 추가할 수 있다.

```python
prediction_result = X_new.copy()
prediction_result["predicted_success_probability"] = (
    success_probability
)
```

필요한 식별자와 예측 확률만 별도로 저장하는 것이 일반적이다.

```python
prediction_output = pd.DataFrame({
    "predicted_success_probability": success_probability,
})
```

식별자 컬럼이 존재한다면 다음과 같이 함께 저장할 수 있다.

```python
prediction_output = pd.DataFrame({
    "patient_id": patient_ids,
    "predicted_success_probability": success_probability,
})
```

`predict()`를 사용하면 모델의 기본 임계값을 기준으로 0 또는 1의 분류 결과를 얻을 수 있다.

```python
predicted_class = loaded_model.predict(X_new)
```

그러나 이 프로젝트는 불균형 이진 분류 문제이며 예측 확률의 활용과 평가도 중요하므로, 기본적으로 `predict_proba()`의 성공 확률을 사용한다.

분류 임계값은 운영 목적에 따라 별도로 결정해야 하며, 기본값인 0.5가 항상 최적이라고 볼 수는 없다.

---

## 11. 모델 재사용 절차

최종 모델을 새로운 데이터에 재사용하는 전체 절차는 다음과 같다.

### 11.1 모델과 아티팩트 불러오기

```python
from pathlib import Path

import joblib
import pandas as pd
from catboost import CatBoostClassifier

MODEL_DIR = Path("models")

model_path = MODEL_DIR / "final_catboost_model.cbm"
artifact_path = MODEL_DIR / "final_catboost_artifacts.pkl"

loaded_model = CatBoostClassifier()
loaded_model.load_model(str(model_path))

artifacts = joblib.load(artifact_path)
```

### 11.2 아티팩트 복원

```python
feature_columns = artifacts["feature_columns"]
cat_cols = artifacts["cat_cols"]
num_cols = artifacts["num_cols"]

missing_indicator_columns = artifacts[
    "missing_indicator_columns"
]
numeric_fill_values = artifacts["numeric_fill_values"]

categorical_fill_value = artifacts.get(
    "categorical_fill_value",
    "Unknown",
)
```

### 11.3 새로운 데이터 복사

```python
X_new_processed = X_new.copy()
```

### 11.4 결측 indicator 생성

결측 indicator는 결측치를 대치하기 전에 생성해야 한다.

```python
for col in missing_indicator_columns:
    indicator_col = f"{col}_missing"

    if col in X_new_processed.columns:
        X_new_processed[indicator_col] = (
            X_new_processed[col]
            .isna()
            .astype("int8")
        )
    else:
        X_new_processed[indicator_col] = 1
```

원본 컬럼 자체가 새로운 데이터에 없다면 해당 값은 결측된 것으로 간주할 수 있지만, 원칙적으로 필수 원본 컬럼이 누락된 데이터는 예측 전에 별도로 점검하는 것이 안전하다.

### 11.5 수치형 결측치 처리

```python
for col in num_cols:
    if col not in X_new_processed.columns:
        continue

    X_new_processed[col] = pd.to_numeric(
        X_new_processed[col],
        errors="coerce",
    )

    fill_value = numeric_fill_values[col]

    X_new_processed[col] = (
        X_new_processed[col]
        .fillna(fill_value)
    )
```

### 11.6 범주형 결측치 처리

```python
for col in cat_cols:
    if col not in X_new_processed.columns:
        continue

    X_new_processed[col] = (
        X_new_processed[col]
        .fillna(categorical_fill_value)
        .astype(str)
    )
```

### 11.7 필수 컬럼 확인 및 순서 정렬

```python
missing_columns = [
    col
    for col in feature_columns
    if col not in X_new_processed.columns
]

if missing_columns:
    raise ValueError(
        f"모델 입력에 필요한 컬럼이 누락되었습니다: "
        f"{missing_columns}"
    )

X_new_processed = X_new_processed[feature_columns]
```

### 11.8 예측 확률 생성

```python
success_probability = (
    loaded_model
    .predict_proba(X_new_processed)[:, 1]
)
```

### 11.9 결과 저장

```python
prediction_output = pd.DataFrame({
    "predicted_success_probability": success_probability,
})

prediction_output.to_csv(
    "predictions.csv",
    index=False,
    encoding="utf-8-sig",
)
```

전체 재사용 과정에서 가장 중요한 원칙은 새로운 데이터에 임의의 전처리 기준을 적용하지 않고, 학습 데이터에서 저장한 컬럼 목록과 결측치 처리 기준을 그대로 사용하는 것이다.

---

## 12. 버전 및 실행 환경 주의사항

모델을 안정적으로 재사용하려면 학습 당시와 가능한 한 동일한 Python 및 라이브러리 환경을 사용하는 것이 좋다.

주요 라이브러리는 다음과 같다.

* Python
* pandas
* NumPy
* CatBoost
* scikit-learn
* joblib
* SHAP

정확한 버전은 저장소 루트의 `requirements.txt` 또는 별도의 환경 파일을 기준으로 확인한다.

현재 설치된 버전은 다음과 같이 확인할 수 있다.

```python
import sys

import catboost
import joblib
import numpy as np
import pandas as pd
import sklearn

print("Python:", sys.version)
print("CatBoost:", catboost.__version__)
print("pandas:", pd.__version__)
print("NumPy:", np.__version__)
print("scikit-learn:", sklearn.__version__)
print("joblib:", joblib.__version__)
```

CatBoost의 버전 차이가 크면 저장된 모델을 불러오는 과정이나 예측 결과에서 호환성 문제가 발생할 수 있다.

또한 다음 사항에 주의해야 한다.

* GPU 학습과 CPU 학습 결과는 미세하게 달라질 수 있다.
* CatBoost 버전이 달라지면 내부 알고리즘 구현 차이로 결과가 달라질 수 있다.
* pandas 버전에 따라 범주형 및 결측치 처리 동작이 달라질 수 있다.
* 컬럼 자료형이 학습 당시와 다르면 예측 오류가 발생할 수 있다.
* `joblib`으로 저장한 객체는 Python과 라이브러리 버전에 영향을 받을 수 있다.
* 재학습 결과와 저장된 모델의 예측 결과는 구분해서 관리해야 한다.

가능하면 모델을 저장할 때 실행 환경 정보도 메타데이터에 함께 저장하는 것이 좋다.

```python
import platform
import sys

import catboost
import numpy as np
import pandas as pd
import sklearn

environment_info = {
    "python_version": sys.version,
    "platform": platform.platform(),
    "catboost_version": catboost.__version__,
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__,
    "sklearn_version": sklearn.__version__,
}
```

---

## 13. 공개 저장소 포함 여부

모델 파일과 아티팩트 파일의 공개 저장소 포함 여부는 파일 크기, 데이터 이용 조건, 라이선스와 개인정보 보호 기준을 확인한 뒤 결정해야 한다.

권장 관리 원칙은 다음과 같다.

### 13.1 README와 코드는 공개

다음 파일은 모델 구조와 재현 절차를 설명하기 위해 공개 저장소에 포함할 수 있다.

* `models/README.md`
* 모델 학습 코드
* 모델 저장 및 불러오기 코드
* 전처리 함수
* 예측 예제 코드
* `requirements.txt`
* 민감한 값이 제거된 예제 입력 형식

### 13.2 모델 파일과 아티팩트는 조건부 공개

다음 파일은 데이터 이용 조건과 개인정보 유출 가능성을 확인한 뒤 공개 여부를 결정한다.

* `final_catboost_model.cbm`
* `final_catboost_artifacts.pkl`

학습된 모델에는 원본 데이터가 직접 저장되지는 않지만, 데이터 제공 조건에 따라 학습 결과물의 재배포가 제한될 수 있다.

아티팩트 파일에도 실제 데이터 행을 저장하지 않는 것이 원칙이다. 컬럼 목록, 중앙값, 변수 구분과 같은 통계 및 메타데이터만 저장한다.

데이터 제공처의 재배포 조건을 명확하게 확인하지 못했다면 모델 파일과 아티팩트는 공개 저장소에 포함하지 않는 보수적인 방식을 권장한다.

### 13.3 Git 추적 제외

공개하지 않는 경우 `.gitignore`에 다음 항목을 추가할 수 있다.

```gitignore
# Trained model files
models/*.cbm
models/*.pkl
models/*.joblib

# Prediction outputs
predictions/
*.prediction.csv
```

특정 예시 파일만 저장소에 유지해야 한다면 전체 확장자를 제외하기보다 파일명을 직접 지정한다.

```gitignore
models/final_catboost_model.cbm
models/final_catboost_artifacts.pkl
```

공개 저장소에는 실제 파일 대신 필요한 파일명을 안내하는 `.gitkeep` 또는 README 설명을 남길 수 있다.

---

## 14. 재현 및 활용 한계

이 프로젝트의 모델은 분석에 사용된 데이터와 실험 환경을 기준으로 개발되었으며, 다음과 같은 한계가 있다.

### 14.1 원본 데이터 공개 제한

원본 데이터의 재배포가 제한되는 경우 저장소만으로 전체 학습 과정을 완전히 재현하기 어렵다.

코드와 전처리 절차는 공개할 수 있지만, 사용자는 데이터 제공처에서 원본 데이터를 별도로 확보하고 저장소의 디렉터리 구조에 맞게 배치해야 한다.

### 14.2 데이터 출처 정보의 제한

프로젝트 데이터는 데이콘을 통해 제공받았지만, 정확한 대회명과 데이터 페이지 주소가 확인되지 않은 상태라면 출처를 임의로 작성하지 않는다.

정확한 출처가 확인되기 전까지는 데이터가 데이콘을 통해 제공되었다는 수준으로만 기록한다.

### 14.3 외부 검증 부재

모델은 제공된 데이터 내부의 학습·검증 분할을 기준으로 평가하였다.

서로 다른 병원, 지역, 시기 또는 환자 집단에서 수집된 독립적인 외부 데이터에 대한 검증은 수행하지 않았다.

따라서 현재 평가 결과가 실제 의료기관이나 다른 환자군에서도 동일하게 유지된다고 보장할 수 없다.

### 14.4 데이터 분포 변화

난임 시술 방법, 병원 운영 방식, 환자 특성, 기록 체계가 달라지면 학습 데이터와 실제 입력 데이터의 분포가 달라질 수 있다.

새로운 환경에 모델을 적용할 때는 다음 사항을 다시 확인해야 한다.

* 컬럼 정의와 단위
* 범주형 값의 종류
* 결측률 변화
* 환자 연령과 시술 유형 분포
* 임신 성공률 변화
* 모델의 ROC-AUC, PR-AUC와 Brier Score
* 예측 확률의 calibration 상태

### 14.5 인과관계 해석 불가

SHAP 분석은 모델이 예측 과정에서 어떤 변수를 중요하게 사용했는지를 설명한다.

특정 변수의 SHAP 중요도가 높거나 변수 값에 따라 예측 확률이 달라진다고 해서, 해당 변수가 임신 성공 여부의 직접적인 원인이라고 해석할 수는 없다.

모델 해석 결과는 예측 관계를 보여주는 것이며, 임상적 인과관계를 입증하는 결과가 아니다.

### 14.6 의료적 의사결정 용도 제한

이 모델은 데이터 분석 및 포트폴리오 목적으로 개발되었다.

의료기기로 검증되거나 승인된 모델이 아니며, 실제 환자의 시술 여부, 치료 방법 또는 의학적 판단을 단독으로 결정하는 용도로 사용할 수 없다.

실제 의료 환경에서 활용하려면 다음 과정이 추가로 필요하다.

* 독립 외부 검증
* 전향적 검증
* 병원별 성능 평가
* 환자군별 편향 분석
* 임상 전문가 검토
* 개인정보 보호 검토
* 의료기기 및 관련 규제 검토
* 운영 환경에서의 지속적인 성능 모니터링

### 14.7 확률 해석의 제한

모델이 출력한 값은 학습 데이터에서 관찰된 패턴을 기반으로 계산한 예측 확률이다.

개별 환자에게 실제로 임신 또는 출산이 성공할 것을 보장하는 확률이 아니며, 입력 데이터의 품질과 학습 데이터의 대표성에 영향을 받는다.

또한 기본 분류 임계값인 0.5는 운영 목적에 따라 적절하지 않을 수 있다. 실제 활용 시에는 false positive와 false negative의 비용을 고려해 별도의 임계값을 설정해야 한다.

### 14.8 완전한 재현성의 제한

동일한 코드와 random seed를 사용하더라도 다음 요인으로 평가 결과가 미세하게 달라질 수 있다.

* CPU와 GPU 연산 차이
* CatBoost 버전
* CUDA 및 GPU 드라이버 버전
* 운영체제
* 라이브러리 버전
* 병렬 연산 순서
* 하드웨어 환경

따라서 소수점 이하의 아주 작은 차이보다는 모델 간 전체적인 성능 수준과 반복 실험에서의 일관성을 중심으로 결과를 해석해야 한다.

이 문서의 모델 재사용 절차는 저장된 최종 모델을 동일한 데이터 구조에 적용하기 위한 기준이며, 새로운 환경에서의 성능을 보장하는 절차는 아니다.
