"""Feature set definitions shared across notebooks.

모든 변수는 '배아 이식 직전' 시점에 확인 가능한 정보만 포함한다.
B1 → B2A → B2B → B3-lite 순서로 정보 범위를 넓혀 가며 비교했다.
"""

TARGET = "임신 성공 여부"
GROUP_COL = "시술 유형"
SEED = 2024

basic_cols = [
    "시술 시기 코드",
    "시술 당시 나이",
    "임신 시도 또는 마지막 임신 경과 연수",
    "시술 유형",
    "특정 시술 유형",
]

protocol_cols = [
    "배란 자극 여부",
    "배란 유도 유형",
    "착상 전 유전 검사 사용 여부",
    "착상 전 유전 진단 사용 여부",
]

cause_cols = [
    "남성 주 불임 원인",
    "남성 부 불임 원인",
    "여성 주 불임 원인",
    "여성 부 불임 원인",
    "부부 주 불임 원인",
    "부부 부 불임 원인",
    "불명확 불임 원인",
    "불임 원인 - 난관 질환",
    "불임 원인 - 남성 요인",
    "불임 원인 - 배란 장애",
    "불임 원인 - 여성 요인",
    "불임 원인 - 자궁경부 문제",
    "불임 원인 - 자궁내막증",
    "불임 원인 - 정자 농도",
    "불임 원인 - 정자 면역학적 요인",
    "불임 원인 - 정자 운동성",
    "불임 원인 - 정자 형태",
]

history_cols = [
    "총 시술 횟수",
    "클리닉 내 총 시술 횟수",
    "IVF 시술 횟수",
    "DI 시술 횟수",
    "총 임신 횟수",
    "IVF 임신 횟수",
    "DI 임신 횟수",
    "총 출산 횟수",
    "IVF 출산 횟수",
    "DI 출산 횟수",
]

embryology_basic_cols = [
    "배아 생성 주요 이유",
    "총 생성 배아 수",
    "미세주입된 난자 수",
    "미세주입에서 생성된 배아 수",
    "혼합된 난자 수",
    "파트너 정자와 혼합된 난자 수",
    "기증자 정자와 혼합된 난자 수",
    "난자 출처",
    "정자 출처",
    "난자 기증자 나이",
    "정자 기증자 나이",
]

# '이식된 배아 수'는 이식 시점에 확정되는 이식 예정 배아 수로 해석한다.
embryology_transfer_cols = [
    "이식된 배아 수",
    "미세주입 배아 이식 수",
    "단일 배아 이식 여부",
    "동결 배아 사용 여부",
    "신선 배아 사용 여부",
    "기증 배아 사용 여부",
    "저장된 배아 수",
    "미세주입 후 저장된 배아 수",
    "해동된 배아 수",
    "해동 난자 수",
    "저장된 신선 난자 수",
    "수집된 신선 난자 수",
]

timing_cols = [
    "난자 채취 경과일",
    "난자 해동 경과일",
    "난자 혼합 경과일",
    "배아 이식 경과일",
    "배아 해동 경과일",
]

B1_COLS = basic_cols + protocol_cols + cause_cols + history_cols
B2A_COLS = B1_COLS + embryology_basic_cols
B2B_COLS = B2A_COLS + embryology_transfer_cols
B3_LITE_COLS = B2B_COLS + timing_cols

# 최종 CatBoost 설정 (03 노트북에서 Optuna 결과 대신 유지하기로 결정한 baseline 설정)
FINAL_CATBOOST_PARAMS = dict(
    iterations=3000,
    learning_rate=0.03,
    depth=5,
    l2_leaf_reg=10,
    bagging_temperature=0.5,
    bootstrap_type="Bayesian",
    eval_metric="AUC",
    early_stopping_rounds=150,
)
