# Model Guide

최종 모델의 구성과 로컬 모델 파일 사용법만 정리합니다. 모델 선정 과정은 루트 [`README.md`](../README.md)와 [`reports/experiment_summary.md`](../reports/experiment_summary.md)를 참고하세요.

## 최종 모델

| 항목 | 설정 |
|---|---|
| 모델 | `CatBoostClassifier` (IVF·DI 통합 단일 모델) |
| 입력 | B3-lite 변수 64개 + 결측 여부 변수 28개 = 92개 (배아 이식 직전 시점 정보만 사용) |
| 전처리 (M3) | 수치형은 Train 중앙값, 범주형은 `"Unknown"`으로 대치 + Train에서 결측이 있던 컬럼에 `_missing` 변수 추가 |
| 파라미터 | `iterations=3000, learning_rate=0.03, depth=5, l2_leaf_reg=10, bagging_temperature=0.5, bootstrap_type="Bayesian", eval_metric="AUC", early_stopping_rounds=150` ([`src/features.py`](../src/features.py)) |
| 출력 | `predict_proba(X)[:, 1]` = 출산까지 이어질 확률. 분류가 필요하면 목적에 맞는 임계값 사용 (노트북 09 참고, 0.5는 부적절) |

## 파일 구성과 공개 범위

| 파일 | 내용 | GitHub |
|---|---|---|
| `README.md` | 이 문서 | 공개 |
| `final_catboost_model.cbm` | 학습된 CatBoost 모델 | 비공개 (`.gitignore`) |
| `final_catboost_artifacts.pkl` | `feature_columns`(입력 컬럼과 순서), `cat_cols`, `num_cols` | 비공개 (`.gitignore`) |

모델 파일은 원본 데이터 이용 조건을 고려해 저장소에 올리지 않았습니다. 재사용하려면 DACON 데이터로 노트북을 실행해 직접 학습해야 합니다.

## 사용 시 주의사항

- 불러오기는 [`src/model_utils.py`](../src/model_utils.py)의 `load_model_and_artifacts()`, 컬럼 정렬은 `align_feature_columns()`를 사용합니다.
- 새 데이터에도 **학습 당시 Train 기준**의 중앙값과 결측 여부 변수를 그대로 적용해야 합니다. 새 데이터로 다시 계산하면 입력 구조가 달라집니다.
- 학습 장치(GPU/CPU)나 라이브러리 버전에 따라 소수점 이하 결과가 조금 달라질 수 있습니다.
- 연구·포트폴리오 목적의 모델이며, 의료적 판단에 사용할 수 없습니다.
