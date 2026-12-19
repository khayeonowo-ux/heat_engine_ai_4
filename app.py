"""Streamlit app: Stirling Engine AI (paper-data-based hybrid prototype)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from material_ai import explain_results, lookup_material
from model import PARTS, predict_efficiency, train_paper_model
from physics import carnot_efficiency, celsius_to_kelvin, measured_efficiency, validate_conditions

st.set_page_config(page_title="Stirling Engine AI", page_icon="⚙️", layout="wide")
st.title("⚙️ Stirling Engine AI")
st.caption("Gemini 재료 조사 · 카르노 이론 상한 · 논문 실험 데이터 기반 머신러닝")
st.info(
    "이 앱은 탐구용 프로토타입입니다. 실제 스털링 엔진의 정밀 해석에는 "
    "엔진 치수, 압력-부피 선도, 열교환기 구조, 사체적, 위상각 등의 정보가 추가로 필요합니다."
)

st.header("1. 엔진 운전 조건")
c1, c2, c3 = st.columns(3)
with c1:
    engine_type = st.selectbox("엔진 유형", ["선택 안 함", "베타형", "알파형", "감마형"])
    hot_c = st.number_input("고온부 온도 (°C)", min_value=-100.0, max_value=1500.0, value=850.0, step=10.0)
with c2:
    working_gas = st.selectbox("작동 기체", ["선택 안 함", "공기", "헬륨", "수소", "질소", "기타"])
    cold_c = st.number_input("저온부 온도 (°C)", min_value=-70.0, max_value=200.0, value=20.0, step=1.0)
with c3:
    pressure_mpa = st.number_input("평균 충전 압력 (MPa)", min_value=0.001, max_value=30.0, value=0.8, step=0.1, format="%.3f")
    rpm = st.number_input("회전 속도 (RPM)", min_value=1, max_value=20000, value=1400, step=50)

regenerator_type = st.selectbox(
    "재생기", ["선택 안 함", "No. 120 wire mesh", "스테인리스 메시 (SUS304)",
             "스테인리스 메시 (SUS316)", "다공성 세라믹", "구리 폼", "재생기 없음", "기타"]
)

st.header("2. 부품별 재료 입력")
st.caption("재료명이나 화학 조성을 자유롭게 입력하세요. 모르는 항목은 비워 두어도 됩니다.")
part_labels = {
    "cylinder": "실린더", "piston": "피스톤", "displacer": "디스플레이서",
    "heater": "가열기", "cooler": "냉각기", "regenerator": "재생기", "bearing": "베어링",
}
materials = {}
cols = st.columns(2)
for i, (key, label) in enumerate(part_labels.items()):
    with cols[i % 2]:
        materials[key] = st.text_input(f"{label} 재료 / 성분", key=f"material_{key}", placeholder="예: SUS304, Inconel 625, Al₂O₃")

if "material_results" not in st.session_state:
    st.session_state.material_results = {}
if st.button("🔎 Gemini로 재료 물성치 검색", type="primary"):
    entered = [(key, part_labels[key], name.strip()) for key, name in materials.items() if name.strip()]
    if not entered:
        st.warning("먼저 한 개 이상의 부품 재료를 입력해 주세요.")
    else:
        results = {}
        progress = st.progress(0)
        status = st.empty()
        for i, (key, label, name) in enumerate(entered):
            status.write(f"{label} 재료 조사 중: {name}")
            try:
                results[key] = lookup_material(name, label)
            except Exception as exc:
                results[key] = {"material": name, "part": label, "error": str(exc)}
            progress.progress((i + 1) / len(entered))
        st.session_state.material_results = results
        status.success("재료 조사 완료")

if st.session_state.material_results:
    st.subheader("Gemini 재료 조사 결과")
    for key, result in st.session_state.material_results.items():
        with st.expander(f"{part_labels.get(key, key)} · {result.get('material', '')}", expanded=False):
            if result.get("error"):
                st.error(result["error"])
                continue
            if result.get("raw_response"):
                st.write(result["raw_response"])
            st.write("조성:", result.get("composition", "미확인"))
            st.write("열전도율 (W/m·K):", result.get("thermal_conductivity_W_mK"))
            st.write("비열 (J/kg·K):", result.get("specific_heat_J_kgK"))
            st.write("밀도 (kg/m³):", result.get("density_kg_m3"))
            st.write("사용 온도 한계 (°C):", result.get("max_service_temperature_C"))
            st.caption(result.get("notes", ""))
            for source in result.get("sources", []):
                if isinstance(source, dict) and source.get("url"):
                    st.markdown(f"- [{source.get('title', '출처')}]({source['url']})")

st.header("3. 열량 및 출력 (알고 있다면 입력)")
p1, p2 = st.columns(2)
with p1:
    heat_input_w = st.number_input("열 입력률 (W)", min_value=0.0, value=0.0, step=10.0,
                                    help="실험에서 엔진에 공급된 열량/시간입니다. 모르면 0으로 둡니다.")
with p2:
    shaft_power_w = st.number_input("공급 축출력 / 실제 축출력 (W)", min_value=0.0, value=0.0, step=10.0,
                                    help="실험에서 측정한 축출력입니다. 모르면 0으로 둡니다.")

try:
    th_k, tc_k = celsius_to_kelvin(hot_c), celsius_to_kelvin(cold_c)
    validate_conditions(th_k, tc_k)
    carnot = carnot_efficiency(th_k, tc_k)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

st.header("4. 계산 결과")
r1, r2, r3 = st.columns(3)
r1.metric("고온부", f"{th_k:.2f} K", f"{hot_c:.1f} °C")
r2.metric("저온부", f"{tc_k:.2f} K", f"{cold_c:.1f} °C")
r3.metric("카르노 효율 상한", f"{carnot * 100:.2f}%")
st.caption("카르노 효율은 이상적인 최대 효율이며, 실제 엔진 효율이나 AI 예측값이 아닙니다.")

observed_eff = None
if heat_input_w > 0 and shaft_power_w > 0:
    observed_eff = measured_efficiency(heat_input_w, shaft_power_w)
    st.metric("입력한 열량·축출력으로 계산한 효율", f"{observed_eff * 100:.2f}%")
    if observed_eff > carnot + 1e-9:
        st.error("입력한 효율이 카르노 상한보다 큽니다. 열 입력률·축출력·온도 단위를 다시 확인해 주세요.")
    else:
        st.success("입력한 열효율은 카르노 상한 이내입니다.")
elif heat_input_w > 0 or shaft_power_w > 0:
    st.warning("실험 열효율을 계산하려면 열 입력률과 축출력을 모두 입력해야 합니다.")
else:
    st.info("열 입력률과 축출력을 입력하지 않았으므로 실제 열효율은 계산하지 않았습니다.")

st.header("5. 논문 데이터로 머신러닝 학습")
st.write("논문에서 확인한 실험 데이터를 CSV로 올리면 Random Forest가 카르노 효율과 실제 효율의 차이를 학습합니다.")
template_path = Path(__file__).with_name("research_data_template.csv")
st.download_button("논문 데이터 입력용 CSV 양식 다운로드", template_path.read_bytes(),
                   file_name="research_data_template.csv", mime="text/csv")
upload = st.file_uploader("논문 실험 데이터 CSV 업로드", type=["csv"])
if "trained_model" not in st.session_state:
    st.session_state.trained_model = None
if upload is not None:
    try:
        uploaded_df = pd.read_csv(upload)
        st.write("업로드 데이터 미리보기", uploaded_df.head(10))
        if st.button("논문 데이터로 Random Forest 학습", type="primary"):
            with st.spinner("논문 출처별로 데이터를 나누어 학습·검증하고 있습니다..."):
                model, metrics, clean_data = train_paper_model(uploaded_df)
            st.session_state.trained_model = model
            st.session_state.model_metrics = metrics
            st.session_state.paper_data = clean_data
            st.success("학습 완료")
    except Exception as exc:
        st.error(f"CSV 처리 오류: {exc}")

if st.session_state.trained_model is not None:
    st.subheader("머신러닝 검증 결과")
    st.dataframe(pd.DataFrame([st.session_state.model_metrics]), hide_index=True, use_container_width=True)
    st.caption("검증은 논문 출처 단위로 분리했습니다. 데이터 수와 논문 종류가 적으면 지표의 신뢰도도 낮습니다.")

    feature_row = {
        "engine_type": engine_type, "working_gas": working_gas,
        "regenerator_type": regenerator_type, "TH_K": th_k, "TC_K": tc_k,
        "pressure_MPa": pressure_mpa, "rpm": float(rpm),
        "heat_input_W": heat_input_w if heat_input_w > 0 else None,
        "shaft_power_W": shaft_power_w if shaft_power_w > 0 else None,
        "carnot_efficiency_percent": carnot * 100,
    }
    for key, label in part_labels.items():
        feature_row[f"{key}_material"] = materials.get(key, "") or "미입력"
        result = st.session_state.material_results.get(key, {})
        feature_row[f"{key}_k_W_mK"] = result.get("thermal_conductivity_W_mK")
        feature_row[f"{key}_cp_J_kgK"] = result.get("specific_heat_J_kgK")
        feature_row[f"{key}_density_kg_m3"] = result.get("density_kg_m3")
    predicted = predict_efficiency(st.session_state.trained_model, pd.DataFrame([feature_row]))
    st.metric("논문 데이터 기반 ML 효율 예측", f"{predicted:.2f}%")
    if observed_eff is not None:
        st.metric("ML 예측과 입력 실험값 차이", f"{abs(predicted - observed_eff * 100):.2f}%p")
else:
    st.info("아직 학습된 논문 데이터 모델이 없습니다. CSV 양식을 채워 업로드한 뒤 학습 버튼을 눌러 주세요. 데이터가 부족하면 ML 예측은 표시하지 않습니다.")

st.header("6. Gemini 결과 해설")
if st.button("현재 조건과 결과를 Gemini에게 설명받기"):
    context = (
        f"엔진 유형={engine_type}, 고온부={th_k:.2f} K, 저온부={tc_k:.2f} K, "
        f"작동 기체={working_gas}, 압력={pressure_mpa} MPa, 회전수={rpm} RPM, "
        f"재생기={regenerator_type}, 카르노 상한={carnot*100:.2f}%. "
        f"열 입력률={heat_input_w} W, 축출력={shaft_power_w} W, "
        f"계산된 실험 효율={None if observed_eff is None else observed_eff*100}. "
        f"부품 재료={materials}. 이 앱은 정밀한 Schmidt 해석을 하지 않으며, 재료 물성치만으로 열손실을 계산하지 않습니다."
    )
    try:
        with st.spinner("Gemini가 결과를 분석하고 있습니다..."):
            st.write(explain_results(context))
    except Exception as exc:
        st.error(str(exc))

with st.expander("모델의 한계와 해석 방법"):
    st.markdown(
        """
- **카르노 효율:** 고온부·저온부 절대온도(K)로 계산하는 이론적 상한입니다.
- **실험 효율:** 실제 열 입력률과 축출력이 모두 있을 때만 `축출력 ÷ 열 입력률`로 계산합니다.
- **Gemini:** 재료 물성 자료를 검색·요약합니다. 검색 결과는 출처와 함께 확인해야 합니다.
- **머신러닝:** 사용자가 업로드한 논문 데이터만 학습합니다. 가상 데이터는 만들거나 학습에 섞지 않습니다.
- **재료 물성치의 직접 반영:** 열전도율만으로 효율 손실을 계산할 수는 없습니다. 열교환 면적·두께·유량·기하 구조가 있어야 정량적인 열전달 계산이 가능합니다. 현재 물성치는 ML 입력 특성으로 사용됩니다.
- **정밀도:** 이 앱은 교육·탐구용 프로토타입이며 실제 엔진 설계 검증 도구가 아닙니다.
        """
    )
