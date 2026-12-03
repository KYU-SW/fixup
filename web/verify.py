# 웹앱 v2 사후 검증(2026-11-28 CJ 승인 W4). 추론 결과(점수)와 사후 자료(라벨·사건 표)를 맞대어 연구 사건 평가를 그대로 다시 계산한다.
#
# 분리: 이 모듈은 추론 경로(infer_data·저장 모델)의 '출력 점수'만 받는다. 추론 모듈은 이 모듈·라벨·CGM을 읽지 않는다(W1-4 검사).
# 연구 정의 그대로(새 계산식 없음, 연구 코드 수정 없음):
#   - 평가 행 = 층 A, 지평 H 라벨 y in {0, 1}(model_nested eval_set 'main'과 같음)
#   - 사건 키 = 환자:event, 사건 시작 = event_onset(양성 창만), 시각 = t_label(예측 시점 = 창 끝). model_nested.assemble과 같은 식
#   - 경보·귀속·탐지·선행 시간·오경보 = event_eval.patient_eval(불응기 R분, 주 R30)
#   - 경보 판단 = 원점수 >= 임계값(저장 모델 thr = checkpoint thr). 백분위를 쓰지 않는다
# 평가 제외 구분(성공·실패 어느 쪽에도 넣지 않음):
#   - ECG 품질 미통과(L0~L3): 창이 없어 예측하지 않음
#   - 층 B: 보조 적용 점수는 있으나 연구 사건 평가에 들어가지 않음
#   - CGM 기반 평가 제외: 층 A이지만 라벨 y = -1(state·회복기 제외 사유)
# 사건 표: 동결 입력 사건 표(labels_final_20261125_a events.csv, 동결 manifest 등재)에서 시연 환자의 시작 확실 사건(event >= 0).
#   평가 가능 = 층 A y = 1 창이 있는 사건(patient_eval 사건과 같음). 그 밖은 웹앱 분류 사유(아래 reason_of)로 표시만 한다.
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_d) for _d in (REPO / "scripts").iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록

import event_eval as EE  # noqa: E402

KEY = ["dataset", "patient", "session", "record", "win"]
EVENTS = REPO / "data" / "processed" / "v2" / "labels_final_20261125_a" / "physiocgm" / "events.csv"
MIN_NS = 60 * 10**9
STATE_KO = {"negative": "음성", "positive": "양성", "recent_hypo": "최근 저혈당(현재 70 이하 포함)", "no_recent": "최근 CGM 관측 없음",
            "ambiguous_short": "짧은 저혈당 판정 불가", "recent_pending": "최근 저혈당 회복 판정 보류", "in_event": "저혈당 사건 진행 중"}
# 위에 없는 state 값은 원래 이름 그대로 표시한다(이름을 추측해 붙이지 않음). 회복기 제외는 rec_excl로 따로 표시


def read_events(patient):
    """시연 환자의 사건 표(읽기만). 출력: DataFrame(event, onset_ns, end_ns, end_status), 시작 불확실 사건 수."""
    E = pd.read_csv(EVENTS, dtype={"patient": str})
    E = E[(E.dataset == "physiocgm") & (E.patient == patient)]
    n_unc = int((E.event < 0).sum())
    E = E[E.event >= 0].copy()
    E["onset_ns"] = pd.to_datetime(E.onset).astype("int64")
    E["end_ns"] = pd.to_datetime(E.end_time).astype("int64")
    return E[["event", "onset_ns", "end_ns", "end_status"]].sort_values("onset_ns").reset_index(drop=True), n_unc


def window_table(quality, keys, score, labels):
    """품질 격자 창 전체에 점수·라벨·평가 구분을 붙인다. 출력: DataFrame(격자 시간순).
    quality = infer_data 품질 표(격자), keys/score = 추론 결과(품질 통과 창), labels = eval_data.labels_h(H)."""
    Q = quality[["session", "record", "win", "t_start_ns", "category", "fail_level", "tier"]].copy()
    S = keys[["session", "record", "win", "t_ns"]].assign(score=np.asarray(score, float))
    Lb = labels[["session", "record", "win", "state", "rec_excl", "y", "event", "event_onset"]]
    W = Q.merge(S, on=["session", "record", "win"], how="left", validate="one_to_one").merge(Lb, on=["session", "record", "win"], how="left",
                                                                                             validate="one_to_one")
    W["t_ns"] = W.t_ns.fillna(W.t_start_ns + 5 * MIN_NS).astype("int64")
    cat = np.where(W.category != "pass", "ecg_fail",
                   np.where(W.tier == "B", "tier_b", np.where(W.y == 1, "pos", np.where(W.y == 0, "neg", "cgm_excl"))))
    W["eval_cat"] = cat
    return W.sort_values(["t_ns", "session", "win"], kind="mergesort").reset_index(drop=True)


def evaluate(W, thr, patient, R):
    """연구 사건 평가(event_eval.patient_eval)를 평가 행(층 A, y 0/1)에 적용. 출력: (요약 dict, 사건 행 목록, 평가 행 DataFrame + 발령·억제)."""
    M = W[W.eval_cat.isin(["pos", "neg"])].copy()
    pos = M.y == 1
    M["ev_key"] = np.where(pos, patient + ":" + M.event.astype("int64").astype(str), "")
    M["onset_ns"] = np.where(pos, pd.to_datetime(M.event_onset.where(pos)).astype("int64"), -1)
    t, y = M.t_ns.to_numpy("int64"), M.y.to_numpy(int)
    s = M.score.to_numpy(float)
    summ, ev_rows = EE.patient_eval(t, y, M.ev_key.to_numpy(object), M.onset_ns.to_numpy("int64"), s, thr, R)
    fired, sup = EE.fire_alarms(t, s, thr, R)
    M["fired"], M["suppressed"] = fired, sup
    return summ, ev_rows, M


def reason_of(onset, H, W):
    """평가 가능하지 않은 사건의 표시 사유(웹앱 분류). 입력: 사건 시작, 지평, 창 표. 출력: 문자열."""
    m = (W.t_ns > onset - H * MIN_NS) & (W.t_ns <= onset)
    if not m.any():
        return "직전 예측 시간에 ECG 기록 없음"
    c = set(W.loc[m, "eval_cat"])
    if c <= {"ecg_fail"}:
        return "직전 예측 시간 ECG 품질 미통과"
    if "tier_b" in c and not (c & {"cgm_excl"}):
        return "층 B 창만 있음(사건 평가 미포함)"
    return "직전 예측 시간 창이 CGM 기반 평가 제외"


def event_table(E, ev_rows, M, W, H, patient):
    """사건 표(ECG 기록 기간에 걸친 사건만 행으로, 나머지는 수만). 출력: (행 목록, 기록 기간 밖 사건 수)."""
    by = {r["event"]: r for r in ev_rows}
    lo, hi = int(W.t_ns.min()) - 5 * MIN_NS, int(W.t_ns.max()) + H * MIN_NS
    rows, n_out = [], 0
    for e in E.itertuples():
        k = f"{patient}:{e.event}"
        if k in by:
            r = by[k]
            res = "예측 성공" if r["detected"] else ("불응기로 가려짐" if r["refractory_masked"] else "미탐지")
            rows.append(dict(event=int(e.event), onset_ns=int(e.onset_ns), end_ns=int(e.end_ns), evaluable=True, result=res,
                             n_pos_windows=r["n_pos_windows"], n_fired=r["n_fired"], lead_min=None if np.isnan(r["lead_min"]) else float(r["lead_min"]),
                             first_alarm_ns=int(M.t_ns[(M.ev_key == k) & M.fired].min()) if r["detected"] else None, reason=""))
        elif lo <= e.onset_ns <= hi:
            rows.append(dict(event=int(e.event), onset_ns=int(e.onset_ns), end_ns=int(e.end_ns), evaluable=False, result="평가 제외",
                             n_pos_windows=0, n_fired=0, lead_min=None, first_alarm_ns=None, reason=reason_of(e.onset_ns, H, W)))
        else:
            n_out += 1
    if len(by) != sum(r["evaluable"] for r in rows):
        raise ValueError("평가 사건이 사건 표에 모두 있지 않음")
    return rows, n_out
