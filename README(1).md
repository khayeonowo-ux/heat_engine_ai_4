# Stirling Engine AI - 물리 모델 + 실측 데이터 잔차 학습

## 실행
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Gemini + Google 검색 설정
터미널에서 환경변수 `GEMINI_API_KEY`를 설정하세요.
- macOS/Linux: `export GEMINI_API_KEY="발급받은_API_키"`
- Windows PowerShell: `$env:GEMINI_API_KEY="발급받은_API_키"`
Streamlit Cloud에서는 앱 설정의 Secrets를 이용하고, 코드에 키를 직접 적지 마세요.

## 실측 데이터 학습
사이드바에서 `research_data_template.csv` 형식의 CSV를 업로드합니다.
필수 열: `source, TH, TC, pressure, rpm, fluid, physics_efficiency, measured_efficiency`
- 온도: K
- 압력: MPa
- 회전수: RPM
- 효율: 0~1 비율 (32%는 0.32)
- source: 논문/보고서 식별자. 같은 논문 데이터는 같은 source로 기록
- 최소 10개 행, 3개 이상의 서로 다른 출처가 있어야 학습/검증 실행

검증 시 같은 논문 데이터가 학습·검증에 섞이지 않도록 논문 출처 단위로 분리합니다.

## 중요한 한계
- `physics.py`는 기존 프로젝트의 간이 손실 모형입니다. 모든 엔진 구조를 구분한 완전한 Schmidt/열교환기 해석기가 아닙니다.
- 입력한 자유 재료명은 기록 및 Gemini 조사에 사용됩니다. 검색된 물성값이 검증되지 않은 채 물리식에 자동 투입되지는 않습니다.
- 자유 입력 재료를 기존 간이 손실 계수로 변환하지 않습니다. 기존 기준 재료 구성의 근사 계산이라는 한계를 결과에 표시합니다.
- 머신러닝은 실제 측정값과 물리 모델값의 차이를 학습합니다. 데이터가 적거나 출처가 편향되면 예측 신뢰도가 낮습니다.
- CSV 예시 행은 형식 설명용 가상값입니다. 실제 학습에는 사용하지 마세요.
- 열효율 정의의 시스템 경계(축출력/전기출력, 공급열량 측정 위치)가 서로 같은 데이터만 함께 학습해야 합니다.
- 본 프로그램은 연구·교육용이며 실제 엔진 설계/안전 검증용이 아닙니다.
