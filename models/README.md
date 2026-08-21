# Model Guide

## 1. 문서 목적

이 문서는 IVF 임신 성공 예측 프로젝트에서 최종적으로 선정한 모델의 구성, 학습 조건, 로컬 모델 파일 관리 방식과 재사용 시 주의사항을 설명합니다.

프로젝트의 전체 분석 과정과 모델 선정 근거는 루트 `README.md`, `reports/experiment_summary.md`와 각 분석 노트북에서 다룹니다. 이 문서에서는 `models/` 디렉터리와 최종 모델 재사용에 필요한 내용을 중심으로 정리합니다.

## 2. 최종 모델 개요

| 항목 | 최종 설정 |
|---|---|
| 예측 목표 | 출산까지 이어진 임신 성공 여부 예측 |
| 예측 시점 | 배아 이식 직전 |
| 모델 | `CatBoostClassifier` |
| 학습 범위 | IVF와 DI를 통합한 ALL 모델 |
| 최종 Feature Set | B3-lite |
| 결측치 처리 전략 | M3 |
| 수치형 결측치 | 학습 데이터 기준 중앙값 대치 |
| 범주형 결측치 | `"Unknown"`으로 대치 |
| 결측 여부 변수 | 학습 데이터에서 결측이 존재한 컬럼을 기준으로 생성 |
| 주요 평가 지표 | ROC-AUC, PR-AUC, Brier Score |
| 확률 출력 | `predict_proba()`의 양성 클래스 확률 |

B3-lite는 예측 시점인 배아 이식 직전까지 확인 가능한 임상·시술·배아·이식 관련 정보로 구성됩니다. 시술 결과 이후 생성되는 변수와 예측 시점을 위반하는 변수는 데이터 누수 방지를 위해 제외했습니다.

## 3. `models/` 디렉터리 구성과 공개 정책

GitHub 공개 저장소에는 모델 설명 문서만 포함합니다.

```text
models/
└── README.md
```

프로젝트를 수행한 로컬 환경에서는 다음 파일을 함께 관리합니다.

```text
models/
├── README.md
├── final_catboost_model.cbm
└── final_catboost_artifacts.pkl
```

| 파일 | 역할 | GitHub 공개 여부 |
|---|---|---|
| `README.md` | 최종 모델 구성과 관리 원칙 설명 | 공개 |
| `final_catboost_model.cbm` | 학습이 완료된 CatBoost 모델 | 비공개 |
| `final_catboost_artifacts.pkl` | 모델 입력 구조와 재사용에 필요한 메타데이터 | 비공개 |

현재 저장소에서는 원본 데이터의 이용 조건과 모델 아티팩트 관리 원칙을 고려해 `.cbm`, `.pkl` 파일을 Git 추적 대상에서 제외합니다.

## 4. 모델 아티팩트의 역할

`final_catboost_artifacts.pkl`은 모델 자체가 아니라 모델 입력 구조를 다시 맞추기 위한 정보를 저장하는 로컬 아티팩트입니다.

모델 재사용 시 특히 중요한 항목은 다음과 같습니다.

| 항목 | 역할 |
|---|---|
| `feature_columns` | 모델 학습에 사용된 최종 컬럼 목록과 순서 |
| `cat_cols` | CatBoost에 범주형 변수로 전달한 컬럼 목록 |
| `num_cols` | 수치형 변수 목록 |

아티팩트 파일을 사용할 때는 실제 저장된 키를 먼저 확인하는 것이 안전합니다.

```python
import joblib

artifacts = joblib.load("models/final_catboost_artifacts.pkl")
print(artifacts.keys())
```

M3 전처리를 새로운 원본 데이터부터 완전히 재현하려면 학습 데이터에서 결정된 수치형 대치값과 결측 indicator 대상 컬럼 등도 동일하게 유지되어야 합니다. 새로운 데이터만 이용해 중앙값이나 결측 indicator 기준을 다시 계산해서는 안 됩니다.

## 5. 최종 모델 선정 이유

최종 모델은 단일 성능 지표만으로 결정하지 않고 여러 모델을 동일한 조건에서 비교한 결과를 종합해 선정했습니다.

비교 대상은 다음과 같습니다.

- Logistic Regression
- Random Forest
- LightGBM
- XGBoost
- CatBoost
- Soft Voting Ensemble

비교 과정에서는 동일한 B3-lite Feature Set, M3 결측치 처리 전략, 학습·검증 분할과 평가 지표를 사용했습니다.

CatBoost를 최종 모델로 유지한 이유는 다음과 같습니다.

1. ROC-AUC와 PR-AUC에서 전반적으로 가장 높은 수준의 성능을 보였습니다.
2. Brier Score에서도 경쟁력 있는 결과를 보여 확률 예측 관점에서도 안정적이었습니다.
3. 범주형 변수가 포함된 데이터 구조를 직접 처리할 수 있어 복잡한 외부 인코딩을 줄일 수 있었습니다.
4. SHAP을 이용해 변수별 영향과 개별 예측 근거를 분석할 수 있었습니다.
5. IVF 전용 모델과 DI 전용 모델을 분리한 뒤 시술 유형에 따라 선택하는 Rule-based ensemble은 통합 ALL 모델보다 성능이 개선되지 않았습니다.

따라서 성능, 해석 가능성, 관리 복잡도를 함께 고려해 IVF와 DI를 통합한 단일 CatBoost 모델을 최종 모델로 선정했습니다.

## 6. 학습 조건

### 6.1 데이터 분할

최종 모델은 원본 `train.csv`를 학습 데이터와 검증 데이터로 분리해 평가했습니다.

- 타깃 비율을 유지하는 stratified split 적용
- 동일한 학습·검증 분할을 주요 실험에 공통 적용
- 기준 random seed: `2024`
- 대회 `test.csv`는 정답이 없으므로 최종 성능 평가에는 사용하지 않음

### 6.2 Feature Set

최종 Feature Set은 **B3-lite**입니다.

B3-full에서는 추가적인 시점 파생변수를 실험했지만 B3-lite 대비 성능 증가 폭이 매우 작았습니다. 추가 복잡도에 비해 이득이 제한적이어서 B3-lite를 최종 구성으로 유지했습니다.

### 6.3 결측치 처리

최종 결측치 처리 전략은 **M3**입니다.

1. 수치형 변수의 결측치는 학습 데이터에서 계산한 중앙값으로 대치합니다.
2. 범주형 변수의 결측치는 `"Unknown"`으로 대치합니다.
3. 학습 데이터에서 결측치가 존재한 컬럼에 대해 결측 여부 변수를 생성합니다.
4. 검증 데이터와 새로운 입력 데이터에는 학습 데이터에서 확정한 동일한 기준을 적용합니다.

### 6.4 CatBoost 주요 설정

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

학습 과정에서는 다음과 같이 early stopping을 적용했습니다.

```python
early_stopping_rounds = 150
```

GPU를 사용할 수 없는 환경에서는 실행 장치를 CPU로 변경할 수 있습니다.

```python
final_params["task_type"] = "CPU"
final_params.pop("devices", None)
```

CPU와 GPU 환경의 내부 연산 차이로 인해 결과가 미세하게 달라질 수 있습니다.

## 7. 로컬 모델 저장과 불러오기

### 7.1 모델 저장

```python
from pathlib import Path

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODEL_DIR / "final_catboost_model.cbm"
final_model.save_model(str(model_path))
```

### 7.2 아티팩트 저장

모델 입력 컬럼과 자료형 구분 등 재사용에 필요한 정보를 함께 저장합니다.

```python
import joblib

artifacts = {
    "feature_columns": X_train_b3_lite.columns.tolist(),
    "cat_cols": list(cat_cols),
    "num_cols": list(num_cols),
}

artifact_path = MODEL_DIR / "final_catboost_artifacts.pkl"
joblib.dump(artifacts, artifact_path)
```

추가적인 전처리 상태를 아티팩트에 저장하는 경우에는 학습 데이터에서 계산된 값만 저장해야 합니다.

### 7.3 모델과 아티팩트 불러오기

```python
from catboost import CatBoostClassifier
import joblib

loaded_model = CatBoostClassifier()
loaded_model.load_model("models/final_catboost_model.cbm")

artifacts = joblib.load("models/final_catboost_artifacts.pkl")

feature_columns = artifacts["feature_columns"]
cat_cols = artifacts["cat_cols"]
num_cols = artifacts["num_cols"]
```

모델 파일과 아티팩트 파일은 모두 로컬에 존재해야 하며, 공개 GitHub 저장소에서는 제공하지 않습니다.

## 8. 새로운 데이터에 모델을 적용할 때의 조건

새로운 입력 데이터는 다음 조건을 충족해야 합니다.

### 8.1 예측 시점 준수

배아 이식 직전까지 확인 가능한 정보만 사용해야 합니다. 배아 이식 이후, 임신 확인 이후 또는 출산 결과와 연결된 정보는 입력에 포함하면 안 됩니다.

### 8.2 동일한 전처리 기준

M3 전처리 기준은 학습 데이터에서 결정된 값을 사용해야 합니다. 새로운 데이터 자체에서 중앙값이나 결측 indicator 대상 열을 다시 계산하면 학습 당시와 다른 입력 구조가 만들어질 수 있습니다.

### 8.3 컬럼 이름과 순서

필수 컬럼이 모두 존재하는지 확인하고 모델 입력 직전에 학습 당시 컬럼 순서로 정렬합니다.

```python
missing_columns = [
    col for col in feature_columns
    if col not in X_new.columns
]

if missing_columns:
    raise ValueError(
        f"예측 입력 데이터에 필요한 컬럼이 누락되었습니다: {missing_columns}"
    )

X_new = X_new[feature_columns]
```

### 8.4 자료형

범주형 컬럼은 학습 당시와 동일한 방식으로 문자열 형태를 유지하고, 수치형 컬럼은 숫자형으로 처리해야 합니다.

입력 구조가 다르면 모델이 실행되더라도 잘못된 예측 결과를 만들 수 있으므로 컬럼 이름, 순서, 자료형을 모두 확인해야 합니다.

## 9. 예측 확률 생성

이 프로젝트에서는 기본적으로 분류 결과 자체보다 성공 확률을 사용합니다.

```python
success_probability = loaded_model.predict_proba(X_new)[:, 1]
```

`predict_proba()`의 두 번째 열은 양성 클래스인 `1`의 예측 확률입니다.

기본 임계값 0.5가 항상 최적이라고 볼 수 없으므로, 실제 운영 환경에서 분류 결과를 사용할 경우 false positive와 false negative의 비용을 고려해 별도의 임계값을 결정해야 합니다.

## 10. 재현을 위한 실행 환경

정확한 패키지 버전은 저장소 루트의 `requirements.txt`를 기준으로 합니다.

주요 라이브러리는 다음과 같습니다.

- pandas
- NumPy
- CatBoost
- scikit-learn
- joblib
- SHAP

동일한 코드와 random seed를 사용하더라도 GPU/CPU, CatBoost 버전, CUDA 및 드라이버, 병렬 연산 순서 등의 차이로 평가 결과가 미세하게 달라질 수 있습니다.

## 11. Git 추적 제외

현재 공개 저장소에서는 학습된 모델과 아티팩트를 포함하지 않습니다.

프로젝트 최상위 `.gitignore`에서 다음 형식의 파일을 제외합니다.

```gitignore
# Model artifacts
models/*.cbm
models/*.pkl
models/*.pickle
models/*.joblib
```

따라서 로컬 `models/`에는 모델 파일이 존재하더라도 GitHub에는 `models/README.md`만 공개됩니다.

## 12. 재현 및 활용 한계

### 12.1 원본 데이터와 모델 파일 비공개

원본 데이터와 학습된 모델 파일은 공개 저장소에 포함하지 않습니다. 저장소만 내려받은 사용자가 전체 학습 또는 저장 모델의 직접 재사용을 하려면 원본 데이터를 별도로 확보하거나 자신의 환경에서 모델을 다시 학습해야 합니다.

### 12.2 외부 검증 부재

모델은 제공된 데이터 내부의 학습·검증 분할을 기준으로 평가했습니다. 서로 다른 병원, 지역, 시기 또는 환자 집단의 독립적인 외부 데이터에 대한 검증은 수행하지 않았습니다.

### 12.3 데이터 분포 변화

난임 시술 방법, 환자 특성, 기록 체계 또는 임신 성공률이 달라지면 학습 데이터와 실제 입력 데이터의 분포가 달라질 수 있습니다. 새로운 환경에 적용할 때는 입력 분포와 모델 성능, 확률 보정 상태를 다시 확인해야 합니다.

### 12.4 SHAP 해석의 범위

SHAP은 모델이 예측 과정에서 어떤 변수를 중요하게 사용했는지를 설명합니다. 특정 변수의 SHAP 중요도가 높다고 해서 해당 변수가 임신 성공 여부의 직접적인 원인이라는 의미는 아닙니다.

### 12.5 의료적 의사결정 용도 제한

이 모델은 데이터 분석 및 포트폴리오 목적으로 개발되었습니다. 의료기기로 검증되거나 승인된 모델이 아니며, 실제 환자의 시술 여부, 치료 방법 또는 의학적 판단을 단독으로 결정하는 용도로 사용할 수 없습니다.

### 12.6 확률 해석의 제한

모델이 출력한 값은 학습 데이터의 패턴을 기반으로 계산한 예측 확률입니다. 개별 환자의 실제 결과를 보장하지 않으며 입력 데이터 품질과 학습 데이터의 대표성에 영향을 받습니다.

### 12.7 완전한 재현성의 제한

동일한 코드와 random seed를 사용하더라도 CPU/GPU 연산, 라이브러리와 드라이버 버전, 운영체제와 하드웨어 환경 차이로 결과가 미세하게 달라질 수 있습니다. 소수점 이하의 매우 작은 차이보다는 모델 간 전체적인 성능 수준과 반복 실험에서의 일관성을 중심으로 결과를 해석해야 합니다.
