"""실행: streamlit run app.py"""
import os
import tempfile
import pandas as pd
import streamlit as st

from physics import carnot_efficiency, simulated_efficiency, FLUIDS, TH_RANGE, TC_RANGE, RPM_RANGE, PRESSURES
from model import train_from_csv, predict_corrected
from material_ai import research_material

st.set_page_config(page_title="Stirling Engine AI", page_icon="⚙️", layout="wide")
st.title("⚙️ 스털링 엔진 물리 모델 + 머신러닝 분석")
st.caption("물리 모델을 기준으로 계산하고, 실제 논문 실측 데이터가 제공된 경우에만 머신러닝으로 오차를 보정합니다.")

with st.sidebar:
    st.header("연구 데이터")
    uploaded = st.file_uploader("논문 실측 데이터 CSV", type=["csv"])
    st.caption("CSV 템플릿은 프로젝트의 research_data_template.csv를 사용하세요. 효율은 0~1 비율로 입력합니다.")
    ml_model = None
    metrics = None
    if uploaded is not None:
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as f:
                f.write(uploaded.getvalue())
                temp_path = f.name
            ml_model, metrics, n_rows = train_from_csv(temp_path)
            os.unlink(temp_path)
            st.success(f"실측 데이터 {n_rows}행으로 학습 완료")
            st.json(metrics)
        except Exception as e:
            st.error(str(e))
            st.info("데이터가 부족하거나 열 이름/단위가 맞지 않으면 ML 보정은 실행하지 않습니다.")

st.subheader("1. 작동 조건")
col1, col2, col3 = st.columns(3)
with col1:
    engine_type = st.selectbox("엔진 구조", ["Alpha", "Beta", "Gamma", "Free-piston", "미기록"])
    TH = st.number_input("고온부 온도 (K)", min_value=TH_RANGE[0], max_value=TH_RANGE[1], value=950)
    TC = st.number_input("저온부 온도 (K)", min_value=TC_RANGE[0], max_value=TC_RANGE[1], value=288)
with col2:
    fluid = st.selectbox("작동 기체", list(FLUIDS.keys()))
    pressure = st.select_slider("평균 충전 압력 (MPa)", options=PRESSURES, value=6.9 if 6.9 in PRESSURES else 7.0)
    rpm = st.slider("회전 속도 (RPM)", RPM_RANGE[0], RPM_RANGE[1], 1500, 50)
with col3:
    st.markdown("**온도 입력은 절대온도(K) 기준**")
    st.write(f"온도 차이: **{TH-TC} K**")
    st.write(f"카르노 효율 상한: **{carnot_efficiency(TH, TC):.1%}**")
    if TH <= TC:
        st.error("고온부 온도는 저온부보다 높아야 합니다.")

st.subheader("2. 부품별 재료 (자유 입력)")
material_fields = [
    ("heater_material", "히터"), ("cooler_material", "쿨러"),
    ("regenerator_material", "재생기"), ("hot_cylinder_material", "고온 실린더"),
    ("cold_cylinder_material", "저온 실린더"), ("piston_material", "피스톤"),
    ("displacer_material", "디스플레이서"), ("seal_material", "씰"),
]
mat_cols = st.columns(2)
materials = {}
for i, (key, label) in enumerate(material_fields):
    materials[key] = mat_cols[i % 2].text_input(label, placeholder="재료명 또는 화학 성분 직접 입력")

st.subheader("3. 열전달·출력 정보 (선택 입력)")
a, b, c = st.columns(3)
with a:
    heater_ua = st.number_input("히터 열전달률 UA (W/K)", min_value=0.0, value=0.0, help="모르면 0으로 두세요. 현재 간이 모델에는 직접 반영하지 않습니다.")
with b:
    cooler_ua = st.number_input("쿨러 열전달률 UA (W/K)", min_value=0.0, value=0.0)
with c:
    shaft_power = st.number_input("공급/축 출력 (W)", min_value=0.0, value=0.0, help="측정값이 있다면 별도 기록에 활용할 수 있습니다.")

if st.button("엔진 분석하기", type="primary", disabled=(TH <= TC)):
    # 기존 물리 모듈은 제한된 재료 분류표 기반의 근사 손실 모형이다.
    # 사용자 자유 입력 재료명은 기록·조사에 사용하지만, 미확인 물성값을 임의로 물리식에 넣지 않는다.
    from physics import REFERENCE
    x = {**REFERENCE, "TH": float(TH), "TC": float(TC), "pressure": float(pressure),
         "rpm": int(rpm), "fluid": fluid}
    eta_physics = float(simulated_efficiency(pd.DataFrame([x]))[0])
    eta_final, residual = eta_physics, None
    if ml_model is not None:
        row = {"TH": TH, "TC": TC, "pressure": pressure, "rpm": rpm,
               "fluid": fluid, "engine_type": engine_type, "physics_efficiency": eta_physics}
        eta_final, residual = predict_corrected(ml_model, row)
    st.session_state["analysis"] = {
        "engine_type": engine_type, "TH": TH, "TC": TC, "fluid": fluid,
        "pressure": pressure, "rpm": rpm, "eta_physics": eta_physics,
        "eta_final": eta_final, "residual": residual, "materials": materials,
        "heater_ua": heater_ua, "cooler_ua": cooler_ua, "shaft_power": shaft_power,
        "carnot": carnot_efficiency(TH, TC), "ml_used": ml_model is not None,
    }

if "analysis" in st.session_state:
    r = st.session_state["analysis"]
    st.divider()
    st.subheader("4. 분석 결과")
    p1, p2, p3 = st.columns(3)
    p1.metric("물리 모델 계산값", f"{r['eta_physics']:.1%}")
    p2.metric("머신러닝 보정 예상값" if r["ml_used"] else "최종 표시값 (ML 미적용)", f"{r['eta_final']:.1%}",
              None if not r["ml_used"] else f"{r['residual']*100:+.2f}%p")
    p3.metric("카르노 효율 상한", f"{r['carnot']:.1%}")
    if not r["ml_used"]:
        st.warning("실측 논문 데이터가 충분하지 않아 머신러닝 보정을 적용하지 않았습니다. 물리 모델 값도 간이 근사치이며 실험 검증값이 아닙니다.")
    else:
        st.success("실측 데이터 기반 잔차 모델을 적용했습니다. 검증 오차와 학습 데이터 범위를 함께 확인하세요.")
    st.markdown("**입력 재료 목록**")
    st.dataframe(pd.DataFrame([{"부품": label, "입력 재료": r["materials"][key] or "선택 안 함"}
                               for key, label in material_fields]), hide_index=True, use_container_width=True)
    st.caption("현재 물리 손실 모형은 기존 재료 분류표의 근사 계수를 사용합니다. 자유 입력 재료의 검색 물성값은 자동으로 효율식에 반영하지 않습니다.")
    st.markdown("**계산 해석**")
    st.write(f"고온부 {r['TH']} K, 저온부 {r['TC']} K 조건의 카르노 상한은 {r['carnot']:.1%}입니다. 물리 모델의 간이 계산값은 {r['eta_physics']:.1%}입니다.")
    if r["ml_used"]:
        st.write(f"머신러닝은 실측값과 물리 모델값의 차이를 학습해 {r['residual']*100:+.2f}%p 보정했습니다.")
    st.download_button("입력·결과 CSV 다운로드", pd.DataFrame([{**{k:v for k,v in r.items() if k != 'materials'}, **r['materials']}]).to_csv(index=False).encode("utf-8-sig"), "stirling_analysis.csv", "text/csv")

st.divider()
st.subheader("5. 재료 정보 조사 (Gemini + Google 검색)")
mat_name = st.text_input("조사할 재료명/화학 성분", placeholder="예: Inconel 625, SUS310S, CuCrZr")
component = st.selectbox("적용 부품", ["히터", "쿨러", "재생기", "실린더", "피스톤", "디스플레이서", "씰", "기타"])
if st.button("Google 검색 기반 재료 조사"):
    if not mat_name.strip():
        st.warning("재료명을 입력해 주세요.")
    else:
        with st.spinner("검색 결과와 재료 물성을 조사하고 있어요..."):
            try:
                st.markdown(research_material(mat_name.strip(), component))
            except Exception as e:
                st.error(str(e))
                st.info("GEMINI_API_KEY를 설정하고 google-genai를 설치했는지 확인하세요.")

with st.expander("데이터 CSV 형식 보기"):
    st.code("source,engine_type,TH,TC,pressure,rpm,fluid,physics_efficiency,measured_efficiency\nPaper_A,Beta,950,288,6.9,1500,헬륨 (He),0.24,0.213\nPaper_B,Alpha,900,300,5.0,1200,수소 (H₂),0.28,0.251", language="csv")
    st.warning("위 두 행은 열 형식 설명용 예시일 뿐 실제 학습 데이터가 아닙니다. 실제 논문에서 확인한 값으로 교체하고, 출처별로 충분한 사례를 확보하세요.")
