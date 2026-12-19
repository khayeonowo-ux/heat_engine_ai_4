"""Gemini + Google 검색 기반 재료 정보 조사. API 키는 환경변수 GEMINI_API_KEY로 설정."""
import os


def research_material(material_name, component):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY 환경변수가 설정되지 않았습니다.")
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError("google-genai 패키지를 설치해 주세요: pip install google-genai") from exc

    client = genai.Client(api_key=key)
    prompt = f"""
스털링 엔진의 {component} 부품에 사용할 후보 재료 '{material_name}'을 조사해줘.
Google 검색을 활용하고, 다음 항목을 표로 정리해줘.
- 정확한 재료명/등급 및 화학 조성(확인 가능한 경우)
- 열전도율 W/(m·K), 비열 J/(kg·K), 밀도 kg/m³
- 열팽창계수 1/K, 권장 사용 온도 범위
- 각 값의 측정 온도와 출처 URL
확인되지 않은 값은 추정하지 말고 '확인 필요'라고 써줘.
재료의 일반적 대표값과 특정 제품/열처리 상태의 값을 구분하고, 출처가 없는 수치를 만들지 마.
결과 마지막에 이 정보만으로 스털링 엔진 효율을 직접 계산할 수 있는지 한계를 설명해줘.
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.2,
        ),
    )
    return response.text or "검색 결과를 텍스트로 받지 못했습니다."
