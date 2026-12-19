"""결과가 나온 이유 설명 + 효율을 올리는 방안 추천"""
import numpy as np
import pandas as pd

from physics import (FLUIDS, PARTS, PRESSURES, RPM_RANGE, TC_RANGE,
                     TEMP_LIMIT, TH_RANGE, carnot_efficiency, loss_terms,
                     regenerator_efficiency_limit, simulated_efficiency)

# '은/는'을 붙인 기체 이름
TOPIC = {"헬륨 (He)": "헬륨은", "수소 (H₂)": "수소는",
         "질소 (N₂)": "질소는", "공기": "공기는"}


def breakdown(x):
    """카르노 효율에서 모의 효율까지, 원인별로 잃는 양 (손실 모델 기준)"""
    d = pd.DataFrame([x])
    eps, F = loss_terms(d)
    carnot = carnot_efficiency(x["TH"], x["TC"])
    ideal = regenerator_efficiency_limit(d, eps)[0]
    sim = simulated_efficiency(d)[0]
    weights = {name: np.log1p(value[0]) for name, value in F.items()}
    losses = {"재생기": carnot - ideal}
    for name, weight in weights.items():
        losses[name] = (ideal - sim) * weight / sum(weights.values())
    return eps[0], losses


def _reason(name, x, eps):
    fluid, pressure, rpm = x["fluid"], x["pressure"], x["rpm"]
    gas, topic = FLUIDS[fluid], TOPIC[fluid]

    if name == "재생기":
        if x["regenerator"] == "재생기 없음":
            return ("재생기가 없어 뜨거운 기체의 열이 냉각기로 그대로 버려지고, "
                    "다음 순환에서 가열기가 그 열을 다시 채워야 해요.")
        kept = round(eps * 100)
        text = (f"{x['regenerator']}의 열회수율이 이 조건에서 약 {kept}%예요. "
                f"돌려받지 못한 {100 - kept}%는 가열기가 다시 채워야 해요.")
        if x["regenerator"] == "구리 폼":
            text += " 구리는 열전도율이 높아 재생기를 타고 열이 새요."
        if rpm > 2000:
            text += " 회전수가 높아 열을 주고받을 시간이 짧아요."
        if gas["heat"] < 1:
            text += f" {topic} 열전달이 느려 회수가 덜 돼요."
        if gas["cv"] > 2:
            text += " 이원자 기체는 헬륨보다 비열이 커서 다시 채울 열도 많아요."
        return text

    if name == "가열기·냉각기 열전달":
        text = ("열이 금속 벽을 지나면서, 기체는 가열기보다 덜 뜨거워지고 "
                "냉각기보다 덜 식어요.")
        if x["cooler"] == "스테인리스강":
            text += " 스테인리스 냉각기는 열전도율이 낮아 특히 불리해요."
        if x["heater"] in ("인코넬 625", "SUS310S", "SUS304"):
            text += " 내열 합금 가열기는 튼튼하지만 구리보다 열을 덜 전달해요."
        if rpm > 2000:
            text += " 빨리 돌수록 열을 주고받을 시간이 줄어요."
        return text

    if name == "씰 마찰·누설":
        if pressure < 1:
            text = "압력이 낮아 만드는 일이 작다 보니, 마찰로 잃는 몫이 커요."
        else:
            text = "피스톤의 마찰과, 틈새로 새는 기체 때문이에요."
        if x["seal"] == "주철 피스톤 링":
            text += " 주철 링은 마찰이 커요."
        if pressure >= 8 and gas["leak"] >= 1:
            text += " 압력이 높고 분자가 작은 기체라 새는 양이 늘어요."
        if rpm < 600:
            text += " 천천히 돌면 한 바퀴 동안 새는 시간이 길어져요."
        return text

    if name == "디스플레이서 열 누설":
        text = ("뜨거운 쪽 열이 일을 하지 않고 벽과 디스플레이서를 타고 "
                "차가운 쪽으로 넘어가요.")
        if x["displacer"] == "알루미늄 합금":
            text += " 알루미늄은 열전도율이 높아 많이 새요."
        if pressure < 3 or rpm < 600:
            text += " 압력이나 회전수가 낮아, 만드는 일에 비해 새는 열이 많아요."
        return text

    if name == "구동계 마찰":
        text = "크랭크축과 베어링에서 생기는 마찰이에요."
        if x["bearing"] == "미끄럼 베어링":
            text += " 미끄럼 베어링은 볼베어링보다 마찰이 커요."
        if pressure < 1:
            text += " 압력이 낮아 마찰의 비중이 더 커요."
        return text

    text = ("기체를 가열기·재생기·냉각기의 좁은 통로로 밀어 옮기는 데 일을 써요. "
            "회전수가 올라가면 빠르게 커져요.")
    if gas["flow"] > 2:
        text += f" {topic} 헬륨·수소보다 무거워 저항이 훨씬 커요."
    return text


def explain(x, eta):
    """(원인, 잃은 효율, 설명) 목록. 합계는 '카르노 효율 - AI 예측'과 같다"""
    eps, losses = breakdown(x)
    lost = carnot_efficiency(x["TH"], x["TC"]) - eta
    scale = lost / sum(losses.values())
    rows = [(name, max(value * scale, 0.0), _reason(name, x, eps))
            for name, value in losses.items()]
    return sorted(rows, key=lambda row: row[1], reverse=True)


def over_limit(x):
    """고온부 온도를 버티지 못하는 부품"""
    messages = []
    for key, limits in TEMP_LIMIT.items():
        limit = limits.get(x[key])
        if limit is not None and x["TH"] > limit:
            messages.append(
                f"{PARTS[key][0]} '{x[key]}'의 한계는 약 {limit} K예요. "
                f"고온 {x['TH']} K는 실제로 버티기 어려워요.")
    return messages


def _options(x):
    """바꿔 볼 수 있는 방안: (종류, 표시 이름, 바꾼 조건)"""
    for name in FLUIDS:
        if name != x["fluid"]:
            yield ("작동 유체", f"작동 유체: {x['fluid']} → {name}",
                   {**x, "fluid": name})
    for p in PRESSURES:
        if p != x["pressure"]:
            yield ("봉입 압력", f"평균 봉입 압력: {x['pressure']} → {p} MPa",
                   {**x, "pressure": p})
    for rpm in range(RPM_RANGE[0], RPM_RANGE[1] + 1, 100):
        if rpm != x["rpm"]:
            yield ("회전수", f"회전수: {x['rpm']} → {rpm} RPM",
                   {**x, "rpm": rpm})
    for key, (label, table) in PARTS.items():
        for name in table:
            limit = TEMP_LIMIT.get(key, {}).get(name, TH_RANGE[1])
            if name != x[key] and x["TH"] <= limit:
                yield label, f"{label}: {x[key]} → {name}", {**x, key: name}
    hottest = min([TH_RANGE[1]] + [limits[x[key]]
                                   for key, limits in TEMP_LIMIT.items()
                                   if x[key] in limits])
    for step in (50, 100):
        if x["TH"] + step <= hottest:
            yield ("고온부 온도", f"고온 열원: {x['TH']} → {x['TH'] + step} K",
                   {**x, "TH": x["TH"] + step})
    for step in (10, 20):
        if x["TC"] - step >= TC_RANGE[0]:
            yield ("저온부 온도", f"저온 열원: {x['TC']} → {x['TC'] - step} K",
                   {**x, "TC": x["TC"] - step})


def _loss_sizes(x):
    """원인별 손실 크기. 다른 원인의 영향을 받지 않도록 로그 값으로 비교"""
    d = pd.DataFrame([x])
    eps, F = loss_terms(d)
    ideal = regenerator_efficiency_limit(d, eps)[0]
    sizes = {"재생기": np.log(carnot_efficiency(x["TH"], x["TC"]) / ideal)}
    sizes.update({name: np.log1p(value[0]) for name, value in F.items()})
    return sizes


def _effect(old, new):
    """이 방안이 왜 효과가 있는지"""
    if (old["TH"], old["TC"]) != (new["TH"], new["TC"]):
        return (f"카르노 상한이 {carnot_efficiency(old['TH'], old['TC']):.1%}에서 "
                f"{carnot_efficiency(new['TH'], new['TC']):.1%}로 올라가요.")
    before, after = _loss_sizes(old), _loss_sizes(new)
    change = {name: after[name] - before[name] for name in before}
    best, worst = min(change, key=change.get), max(change, key=change.get)
    text = f"주로 '{best}' 손실이 줄어요."
    if change[worst] > 0.03:
        text += f" 대신 '{worst}' 손실은 늘어요."
    return text


def _caution(old, new):
    notes = []
    if new["fluid"] != old["fluid"]:
        if new["fluid"] == "수소 (H₂)":
            notes.append("수소는 폭발·금속 취성 위험이 있어 시뮬레이션 비교용으로만 보세요.")
        if new["fluid"] == "헬륨 (He)":
            notes.append("헬륨은 비싸고 새기 쉬워 밀폐가 중요해요.")
    if new["pressure"] > old["pressure"]:
        notes.append("고압 용기는 파열 위험이 있어 직접 만든 모형에는 적용하지 마세요.")
        if new["fluid"] == "공기" and new["pressure"] >= 5:
            notes.append("고압 공기는 윤활유에 불이 붙을 수 있어요.")
    if new["rpm"] < old["rpm"]:
        notes.append("효율은 올라도 회전이 느려져 출력(W)은 줄 수 있어요.")
    if new["TH"] > old["TH"]:
        notes.append("가열 온도를 올릴 때는 화상과 내열 한계에 주의하세요.")
    if new["TC"] < old["TC"]:
        notes.append("냉각 장치가 쓰는 에너지는 계산하지 않았어요.")
    return " ".join(notes)


def recommend(predict, x, min_gain=0.003):
    """종류별로 가장 좋은 방안 하나씩, 상승폭이 큰 순서로.

    AI가 0.3%p 이상 오른다고 예측하고, 손실 모델로 다시 계산해도
    오르는 방안만 남긴다.
    """
    options = list(_options(x))
    d = pd.DataFrame([x] + [new for _, _, new in options])
    eta, check = predict(d), simulated_efficiency(d)
    best = {}
    for i, (kind, label, new) in enumerate(options, start=1):
        gain = eta[i] - eta[0]
        if gain < min_gain or check[i] <= check[0]:
            continue
        if kind not in best or gain > best[kind]["gain"]:
            best[kind] = {"kind": kind, "label": label, "new": new,
                          "before": eta[0], "eta": eta[i], "gain": gain}
    return sorted(best.values(), key=lambda r: r["gain"], reverse=True)


def roadmap(predict, x, steps=3):
    """가장 좋은 방안을 적용하고, 바뀐 조건에서 다음 방안을 다시 찾는다"""
    plan, used = [], set()
    for _ in range(steps):
        options = [r for r in recommend(predict, x) if r["kind"] not in used]
        if not options:
            break
        step = options[0]
        step["how"] = _effect(x, step["new"])
        step["caution"] = _caution(x, step["new"])
        # 수소를 추천할 때는 더 안전한 헬륨의 결과도 함께 알려 준다
        if (step["new"]["fluid"] == "수소 (H₂)"
                and x["fluid"] not in ("수소 (H₂)", "헬륨 (He)")):
            helium = predict(pd.DataFrame([{**x, "fluid": "헬륨 (He)"}]))[0]
            if helium - step["before"] >= 0.003:
                step["caution"] += f" 더 안전한 헬륨으로 바꾸면 {helium:.1%}예요."
        plan.append(step)
        used.add(step["kind"])
        x = step["new"]
    return plan
