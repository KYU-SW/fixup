# v2 ECG 품질 소규모 파일럿(PhysioCGM 환자 1명): L0~L3 품질 지표와 RR 이상치 처리 후보 비교.
#
# 목적: 5분 ECG 입력 창마다 L0(파일·시각·샘플링) / L1(평탄·포화·잡음) / L2(R파·RR 이상) / L3(MeanNN·RMSSD·SDNN 계산 가능)
#   지표를 계산하고 탈락 사유를 창별로 남긴다. 기준값은 확정하지 않는다(아래 PILOT_* 값은 잠정 표시용, 실데이터 전에 고정).
# 근거: CJ 2026-11-19 파일럿 승인(L0~L3 잠정 채택, 입력 5분, 특징 MeanNN·RMSSD·SDNN, NeuroKit2 기본 검출기 = 기준 후보,
#   RR 이상치 처리·임계값 미확정, v1 S1은 참고·표본 선정에만, ECG-CGM 절대 시각 정렬 미검증).
#
# 표본: 주 CGM 조건(A_pending·strict7.5·B_flag), 지속 15분, 병합 없음, 지평 30분, 입력 5분(기존 pilot_event_all_20261119_b와 같은 정의)
#   양성 = ECG 확보 양성 시점이 있는 사건마다 1개(사건 시작에서 가장 먼 양성 시점 = 약 30분 전)
#   음성(무작위) = 사건 수 x 2, ECG 확보 음성 시점 중 사건 [시작 - 120분, 끝 + 120분] 밖에서 무작위(시드 고정). 양성과 비교에 쓴다
#   음성(v1 낮음) = v1 S1 RR 후보 조각 < 24/30인 음성 시점 10개(나쁜 품질 대비용, 양성·음성 비교에서 뺀다)
#   예측 시점 분류는 메모리에서만 다시 계산하고 저장하지 않는다(라벨 생성·변경 아님). 기존 집계 수와 맞지 않으면 중단.
#
# 방법(라이브러리: NeuroKit2 0.2.13, SciPy, pandas):
#   읽기: 세션 ECG CSV에서 창과 앞 20초 맥락만 행 번호로 읽는다(<환자ID> 세션은 v1 표상 단절 0, 읽은 행의 시각으로 다시 확인).
#   L0: 창 행 수(75,000), 4 ms 간격 위반, 역행, 0·4095 값, 다른 세션 겹침, 세션 경계 걸침
#   L1: 10초 조각 30개마다 flat_min_range(2초 블록 범위 최소)·max_run_len(같은 값 최장 연속) = v1 정의,
#       kSQI(첨도, fisher=False), 고주파 잡음 비(40~100 Hz / 0.5~40 Hz), 기저선 비(< 0.5 Hz / 0.5~40 Hz). 잡음 지표는 기록만
#   L2: NeuroKit2 ecg_clean(기본) -> ecg_peaks(기본). 비교 검출기 Pan-Tompkins(ecg_clean·ecg_peaks method="pantompkins1985").
#       검출기 일치는 참고 지표이며 정확도 판정이 아니다.
#       RR 이상치 처리 후보(어느 것도 확정 아님): M0 범위만 / M1 범위 + 바로 앞 원래 RR 대비 20% / M2 범위 + Kubios 탐지(제외만)
#       / M3 Kubios 보정(signal_fixpeaks iterative, 피크를 옮기거나 넣고 뺌) 뒤 범위
#   L3: 방법별 남은 NN으로 MeanNN·SDNN(ddof 1)·RMSSD(이웃 둘 다 남은 쌍만) 직접 계산(selftest에서 nk.hrv_time과 대조)
#   v1 비교: v1 S1 조각 상태·RR 후보 수, v1 후보 R피크 vs v2 NeuroKit 피크(±1샘플)
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\preprocessing\ecg_quality_pilot.py selftest
#   .venv\Scripts\python.exe -B scripts\preprocessing\ecg_quality_pilot.py run --tag 20261119_a --patient <환자ID>
#   .venv\Scripts\python.exe -B scripts\preprocessing\ecg_quality_pilot.py run --tag <tag> --patient <환자ID> --dataset d1namo   (기본 physiocgm)
#   .venv\Scripts\python.exe -B scripts\preprocessing\ecg_quality_pilot.py k3compare --tag <tag> --l2s-tags <l2s 태그...> --base-tags <run 태그...>
#   .venv\Scripts\python.exe -B scripts\preprocessing\ecg_quality_pilot.py diag --tag <tag> --base-tag <run 태그>
#   .venv\Scripts\python.exe -B scripts\preprocessing\ecg_quality_pilot.py detdiag --tag <tag> --base-tag <run 태그> [--l2s-tag <l2status 태그>]
#   .venv\Scripts\python.exe -B scripts\preprocessing\ecg_quality_pilot.py l2status --tag <tag> --base-tag <run 태그> [--prev-tag <l2consist 태그>]
#   .venv\Scripts\python.exe -B scripts\preprocessing\ecg_quality_pilot.py morphdiag --tag <tag> --base-tag <run 태그> --l2s-tag <l2status 태그>   (진단만, 2026-11-20)
#   .venv\Scripts\python.exe -B scripts\preprocessing\ecg_quality_pilot.py polflip --tag <tag> --base-tag <run 태그>   (극성 반전 탐색 비교, 2026-11-20)
#   .venv\Scripts\python.exe -B scripts\preprocessing\ecg_quality_pilot.py fullscan --tag <tag> [--datasets ...] [--patients ...] [--workers 6] [--max-windows N] [--resume]
#     (전체 기록 시계 정각 5분 격자 창, 기존 기준 그대로, 2026-11-20. 출력 results/v2/ecg_quality_full_<tag>/)
#   출력: results/v2/ecg_quality_pilot_<tag>/(이미 있으면 중단). 중간 결과(data/processed) 저장 없음.
# 읽기(읽기만): 원본 ECG CSV(PhysioCGM raw/<id>/zephyr, D1NAMO diabetes_subset_ecg_data/<id>/sensor_data), v1 세션 표(데이터셋별), v1 S1 출력(segments·rpeaks_candidate), 단위 4 CGM 관측·계단 구간 표
# 읽지 않음: CGM 원본 외 라벨 표, 보호 자료(판정표·열쇠·매핑). ECG 파형 그림은 만들지 않는다.
import argparse
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import neurokit2 as nk  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
from scipy import signal as sps, stats  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
RAW = REPO_ROOT / "data" / "PhysioCGM" / "raw"
D1_ECG = REPO_ROOT / "data" / "D1NAMO" / "diabetes_subset_ecg_data"
OUT_RESULTS = REPO_ROOT / "results" / "v2"
SESSIONS_CSV = REPO_ROOT / "results" / "ecg_quality" / "physiocgm_sessions.csv"
# 데이터셋별 입력(2026-11-19 CJ 승인: D1NAMO 지원은 입력 처리만 분리, 알고리즘 변경 없음)
SESSIONS_CSV_BY_DS = {"physiocgm": SESSIONS_CSV, "d1namo": REPO_ROOT / "results" / "ecg_quality" / "d1namo_sessions.csv"}
DATASETS = tuple(SESSIONS_CSV_BY_DS)
S1_DIR = REPO_ROOT / "data" / "processed" / "ecg_quality_s1" / "s1full_20261115_a" / "sessions"
EVENT_RUN = OUT_RESULTS / "pilot_event_all_20261119_b"   # 표본 수 대조용(읽기만)

FS = 250
DT_NS = 4_000_000
# ---- 표본 정의(기존 집계와 같은 조건)
SEL_MODE, SEL_GAP, SEL_CLOCK, SEL_PERSIST, SEL_HORIZON, WIN_MIN = "A_pending", "strict7.5", "B_flag", 15, 30, 5
SEL_NEG_PER_EVENT = 2
SEL_NEG_GUARD_MIN = 120
SEL_NEG_V1LOW = 10
SEL_V1_GOOD = 24          # v1 S1 RR 후보 조각 >= 24/30(v1 hr_ok의 조각 조건, 선정 층으로만 씀)
SEED = 0
CONTEXT_S = 20            # 검출용 앞 맥락(v1 bSQI 여유 20초와 같음). 창 뒤(미래) 신호는 쓰지 않는다
# ---- 잠정 표시 기준(확정 아님, 실데이터 전에 고정, 결과를 보고 바꾸지 않음)
PILOT_SEG_S, PILOT_BLOCK_S = 10, 2
PILOT_FLAT_T = 39.5       # v1 FLAT_T_MAIN(참고)
PILOT_RUN_T = 401.5       # v1 RUN_T(참고)
PILOT_SEG_GOOD_MIN = 24   # L1: 10초 조각 중 평탄·포화 아님 >= 24/30
PILOT_RR_MIN_MS, PILOT_RR_MAX_MS = 300, 2000   # 생리 범위 후보(v1 336~1500 ms는 참고로 따로 셈)
V1_RR_MIN_MS, V1_RR_MAX_MS = 84 * 4, 375 * 4
PILOT_REL_DIFF = 0.20     # M1: 바로 앞 원래 RR 대비 변화율
PILOT_EXCL_MAX = 0.05     # L2: 방법별 제외(또는 보정) RR 비율 <= 5%
PILOT_MIN_NN_S = 240      # L3: 남은 NN 시간(또는 RMSSD 쌍 시간) >= 240초(v1 E2 기준과 같음)
PILOT_DET_MATCH_MS = 50   # 검출기 일치 허용(참고 지표)
KSQI_REF = 5.0            # Li 2008 kSQI = 1 if 첨도 > 5(기록만)
METHODS = ("M0_range", "M1_prev20", "M2_kubios_flag", "M3_kubios_correct")


# ============================================================ 표본 선정
def ecg_path(dataset, patient, session, ecg_file):
    """데이터셋별 원본 ECG 경로. PhysioCGM = raw/<id>/zephyr/<세션>/<파일>, D1NAMO = diabetes_subset_ecg_data/<id>/sensor_data/<세션>/<파일>."""
    if dataset == "physiocgm":
        return RAW / patient / "zephyr" / session / ecg_file
    if dataset == "d1namo":
        return D1_ECG / patient / "sensor_data" / session / ecg_file
    raise ValueError(f"모르는 dataset: {dataset}")


def norm_record(record):
    """record 값 정규화. D1NAMO처럼 비어 있으면(NaN·None·빈 문자열) "na"(v1 S1 폴더 이름 규칙과 같음)."""
    if record is None or (isinstance(record, float) and np.isnan(record)) or str(record).strip() == "":
        return "na"
    return str(record)


def load_sessions(patient, dataset="physiocgm"):
    """v1 세션 표에서 환자 세션(시작·끝·파일·행 수). 시각 없는 세션은 뺀다(사유 출력). record 결측은 "na"로 둔다."""
    s = pd.read_csv(SESSIONS_CSV_BY_DS[dataset], dtype={"patient": str})
    s = s[s["patient"] == patient].copy()
    miss = s[s["ecg_first"].isna()]
    if len(miss):
        print(f"[!] 시각 없는 세션 {len(miss)}개 제외: {miss['session'].tolist()}")
    s = s[s["ecg_first"].notna()].copy()
    s["first"], s["last"] = pd.to_datetime(s["ecg_first"]), pd.to_datetime(s["ecg_last"])
    s["record"] = [norm_record(x) for x in s["record"]]
    s["path"] = [ecg_path(dataset, patient, a, b) for a, b in zip(s["session"], s["ecg_file"])]
    return s.sort_values("first").reset_index(drop=True)


def grid_status(patient, dataset="physiocgm"):
    """메모리에서 예측 시점 분류(기존 파일럿 함수 재사용). 출력: (T ns, 결과 배열, 5분 ECG full 배열, 사건 표[onset, end])."""
    import pilot_event_def as P
    import unit4_availability as U
    obs_all, _ = P.load_unit4()
    win, _ = P.load_clock_windows(P.CLOCK_TAG)
    sessions = P.load_sessions()
    obs = obs_all[(obs_all["dataset"] == dataset) & (obs_all["patient"] == patient)].drop(columns=["dataset", "patient"]).reset_index(drop=True)
    wp = win[(win["dataset"] == dataset) & (win["patient"] == patient)].reset_index(drop=True)
    T = U.grid_times(np.unique(obs["time"].to_numpy("datetime64[ns]").astype("int64")))
    us, ue, _ = U.ecg_union(dataset, patient, sessions)
    full = U.ecg_window_status(us, ue, T - WIN_MIN * U.MIN_NS, T)[0] == "full"
    cg = P.prepare(obs, SEL_MODE, SEL_GAP, SEL_CLOCK, wp)
    d = P.add_recovery_uncertain(cg, P.units_df(P.build_variant(cg, SEL_PERSIST, P.BASE_V, {})), dataset)
    res = U.classify_times(T, cg["pt"], cg["ps"], cg["seg"], d, d["qual"].to_numpy(), P.RECENT_MIN, SEL_HORIZON)
    ev = d[(d["qual"] == "yes") & (d["start_uncertain"] == "")][["onset", "end_time"]].astype("int64").sort_values("onset").reset_index(drop=True)
    ev_all = d[d["qual"] == "yes"][["onset", "end_time"]].astype("int64")
    return T, res, full, ev, ev_all


def check_counts(patient, res, full, T, ev, dataset="physiocgm"):
    """기존 t_counts(같은 조건) 값과 메모리 재계산이 같은지. 다르면 중단. 출력: dict."""
    tc = pd.read_csv(EVENT_RUN / "t_counts.csv", dtype={"patient": str}, low_memory=False)
    row = tc_row(tc, dataset, patient)
    pos = (res == "positive") & full
    ids = np.searchsorted(ev["onset"].to_numpy(), T[pos], "right")
    got = dict(n_positive_full=int(pos.sum()), n_negative_full=int(((res == "negative") & full).sum()), n_pos_events_full=int(len(np.unique(ids))))
    exp = {k: int(row[k].iloc[0]) for k in got} if len(row) == 1 else None
    if exp != got:
        sys.exit(f"[중단] 기존 집계와 다름: 기존 {exp}, 재계산 {got}")
    return got


def tc_row(tc, dataset, patient):
    """기존 t_counts에서 표본 조건과 같은 행(데이터셋·환자 필터). 정상이면 1행."""
    m = ((tc["dataset"] == dataset) & (tc["patient"] == patient) & (tc["clock"] == SEL_CLOCK) & (tc["mode"] == SEL_MODE) & (tc["gap"] == SEL_GAP) &
         (tc["persist_min"] == SEL_PERSIST) & (tc["order"] == "base") & (tc["measure"] == "a_first_to_next") & (tc["boundary"] == "lt") &
         (tc["horizon_min"] == SEL_HORIZON) & (tc["input_min"] == WIN_MIN))
    return tc[m]


def pick_negatives(t_pool, ev_all, guard_min, n, rng):
    """음성 후보 중 모든 사건 [시작 - guard, 끝 + guard] 밖만 남기고 n개 무작위(비복원). 출력: (선택 t, 남은 후보 수)."""
    g = guard_min * 60 * 10**9
    ok = np.ones(len(t_pool), bool)
    for a, b in zip(ev_all["onset"].to_numpy(), ev_all["end_time"].to_numpy()):
        ok &= ~((t_pool >= a - g) & (t_pool <= b + g))
    pool = t_pool[ok]
    k = min(n, len(pool))
    return np.sort(rng.choice(pool, k, replace=False)) if k else np.array([], "int64"), int(len(pool))


def s1_dir(patient, session, record, dataset="physiocgm"):
    """v1 S1 세션 출력 폴더(마지막 완료 try). 없으면 None. 폴더 이름 = <dataset>__<환자>__<세션>__<record(공백 _, 결측 na)>__<해시>."""
    pat = f"{dataset}__{patient}__{session}__{norm_record(record).replace(' ', '_')}__*"
    for d in sorted(S1_DIR.glob(pat)):
        tries = [t for t in sorted(d.glob("try*")) if (t / "DONE.json").exists()]
        if tries:
            return tries[-1]
    return None


def load_s1(patient, sessions, dataset="physiocgm"):
    """v1 S1 조각 표(seg_start, state_main, rr_candidate_within_main). 참고·선정 전용."""
    parts = []
    for r in sessions.itertuples():
        d = s1_dir(patient, r.session, r.record, dataset)
        if d is None:
            continue
        x = pd.read_csv(d / "segments.csv", usecols=["seg_start", "state_main", "rr_candidate_within_main"])
        x["session"], x["record"] = r.session, r.record
        parts.append(x)
    s = pd.concat(parts, ignore_index=True)
    s["seg_start"] = pd.to_datetime(s["seg_start"])
    s["rr_candidate_within_main"] = s["rr_candidate_within_main"].astype(str).eq("True")
    return s


def v1_window(s1, w0, w1):
    """창 [w0, w1) 안 v1 조각 수·RR 후보 수·상태별 수."""
    x = s1[(s1["seg_start"] >= w0) & (s1["seg_start"] < w1)]
    vc = x["state_main"].value_counts().to_dict()
    return dict(v1_n_seg=len(x), v1_n_rr_cand=int(x["rr_candidate_within_main"].sum()),
                v1_states=";".join(f"{k}:{v}" for k, v in sorted(vc.items())))


def select_windows(patient, sessions, s1, dataset="physiocgm"):
    """양성·음성(무작위)·음성(v1 낮음) 창 선택. 출력: (DataFrame, 선정 요약 dict)."""
    T, res, full, ev, ev_all = grid_status(patient, dataset)
    cnt = check_counts(patient, res, full, T, ev, dataset)
    rng = np.random.default_rng(SEED)
    pos = (res == "positive") & full
    tp = T[pos]
    ids = np.searchsorted(ev["onset"].to_numpy(), tp, "right")
    rows = []
    for k in np.unique(ids):
        cand = tp[ids == k]
        t = int(cand.min())   # 사건 시작에서 가장 먼 양성 시점
        rows.append(dict(t=t, group="pos", event_onset=int(ev["onset"].iloc[k]), n_pos_t_in_event=len(cand)))
    n_ev = len(rows)
    tn = T[(res == "negative") & full]
    neg, n_pool = pick_negatives(tn, ev_all, SEL_NEG_GUARD_MIN, n_ev * SEL_NEG_PER_EVENT, rng)
    rows += [dict(t=int(t), group="neg_random", event_onset=np.nan, n_pos_t_in_event=np.nan) for t in neg]
    # v1 낮음 층: 남은 음성 후보(무작위로 안 뽑힌 것) 중 v1 RR 후보 < 24/30
    rest = np.setdiff1d(tn, neg)
    g = SEL_NEG_GUARD_MIN * 60 * 10**9
    ok = np.ones(len(rest), bool)
    for a, b in zip(ev_all["onset"].to_numpy(), ev_all["end_time"].to_numpy()):
        ok &= ~((rest >= a - g) & (rest <= b + g))
    rest = rest[ok]
    low = []
    for t in rest:
        w0, w1 = pd.Timestamp(t - WIN_MIN * 60 * 10**9), pd.Timestamp(t)
        v = v1_window(s1, w0, w1)
        if v["v1_n_rr_cand"] < SEL_V1_GOOD:
            low.append(t)
    low = np.array(low, "int64")
    pick = np.sort(rng.choice(low, min(SEL_NEG_V1LOW, len(low)), replace=False)) if len(low) else low
    rows += [dict(t=int(t), group="neg_v1low", event_onset=np.nan, n_pos_t_in_event=np.nan) for t in pick]
    w = pd.DataFrame(rows)
    w["t_end"] = pd.to_datetime(w["t"])
    w["t_start"] = w["t_end"] - pd.Timedelta(minutes=WIN_MIN)
    w["min_to_onset"] = (w["event_onset"] - w["t"]) / 60e9
    w["event_onset"] = pd.to_datetime(w["event_onset"])
    info = dict(counts_check=cnt, n_events_with_pos=n_ev, neg_pool_after_guard=n_pool, neg_v1low_pool=int(len(low)))
    return w.sort_values("t").reset_index(drop=True), info


# ============================================================ 읽기·L0
def find_session(sessions, w0, w1):
    """창을 완전히 담는 세션과 겹치는 다른 세션 수. 출력: (세션 행 또는 None, 겹침 세션 수)."""
    ov = sessions[(sessions["first"] < w1) & (sessions["last"] >= w0)]
    inside = ov[(ov["first"] <= w0) & (ov["last"] >= w1 - pd.Timedelta(milliseconds=4))]
    return (inside.iloc[0] if len(inside) else None), len(ov)


def read_segment(sess, a, b):
    """세션 파일에서 시각 [a, b) 행을 행 번호로 읽는다(4 ms 연속 가정, 읽은 시각으로 다시 확인).
    출력: (times ns 배열, 값 배열 float, 읽기 메모)."""
    r0 = max(int(round((a - sess["first"]).value / DT_NS)), 0)
    n = int(round((b - max(a, sess["first"])).value / DT_NS)) + 2
    df = pd.read_csv(sess["path"], header=None, skiprows=r0 + 1, nrows=n, names=["Time", "EcgWaveform"],
                     dtype={"Time": str}, encoding="utf-8")
    t = pd.to_datetime(df["Time"], format="%d/%m/%Y %H:%M:%S.%f").to_numpy("datetime64[ns]").astype("int64")
    v = pd.to_numeric(df["EcgWaveform"], errors="coerce").to_numpy(float)
    m = (t >= a.value) & (t < b.value)
    return t[m], v[m], dict(row_offset=r0, n_read=len(df))


def l0_metrics(t, v, w0, w1, n_overlap_sessions, has_session):
    """창 구조 지표와 실패 사유. 출력: dict."""
    exp = int(round((w1 - w0).value / DT_NS))
    d = np.diff(t) if len(t) > 1 else np.array([], "int64")
    out = dict(l0_n_rows=len(t), l0_n_expected=exp, l0_n_step_ne_4ms=int((d != DT_NS).sum()), l0_n_backward=int((d < 0).sum()),
               l0_max_step_ms=float(d.max() / 1e6) if len(d) else np.nan, l0_n_nan=int(np.isnan(v).sum()),
               l0_n_0_or_4095=int(((v == 0) | (v == 4095)).sum()), l0_n_overlap_sessions=n_overlap_sessions,
               l0_first_offset_ms=float((t[0] - w0.value) / 1e6) if len(t) else np.nan)
    why = []
    if not has_session:
        why.append("spans_sessions_or_none")
    else:
        # 4 ms 표본 위상을 보존한 채 끝 표본 하나가 빠진 경우만 행 수 예외로 허용한다.
        tail_missing = len(t) == exp - 1 and len(t) > 0 and 0 <= t[0] - w0.value < DT_NS
        if len(t) != exp and not tail_missing:
            why.append("row_count")
        if len(t) and (t[0] < w0.value or t[-1] >= w1.value):
            why.append("time_bounds")
        if out["l0_n_step_ne_4ms"] or out["l0_n_backward"]:
            why.append("time_step")
        if out["l0_n_nan"]:
            why.append("nan_value")
        if out["l0_n_0_or_4095"]:
            why.append("invalid_0_4095")
        if n_overlap_sessions > 1:
            why.append("overlap_other_session")
    out["l0_ok"] = not why
    out["l0_reason"] = ";".join(why)
    return out


# ============================================================ L1
def longest_run(x):
    """같은 값 최장 연속 길이(샘플)."""
    if len(x) == 0:
        return 0
    ch = np.flatnonzero(np.diff(x) != 0)
    edges = np.concatenate([[-1], ch, [len(x) - 1]])
    return int(np.diff(edges).max())


def band_power(f, p, lo, hi):
    m = (f >= lo) & (f < hi)
    return float(np.trapezoid(p[m], f[m])) if m.sum() > 1 else 0.0


def l1_segments(v_raw, v_clean):
    """10초 조각 30개 지표. 출력: DataFrame(조각별), 창 요약 dict."""
    n = PILOT_SEG_S * FS
    bn = PILOT_BLOCK_S * FS
    rows = []
    for k in range(len(v_raw) // n):
        x = v_raw[k * n:(k + 1) * n]
        c = v_clean[k * n:(k + 1) * n]
        br = [float(np.ptp(x[j:j + bn])) for j in range(0, n, bn)]
        f, p = sps.welch(x - x.mean(), fs=FS, nperseg=n)
        base = band_power(f, p, 0.5, 40)
        kurt = float(stats.kurtosis(c, fisher=False)) if np.std(c) > 0 else np.nan
        r = dict(seg=k, flat_min_range=min(br), max_run_len=longest_run(x), ksqi_kurtosis=kurt,
                 hf_ratio=band_power(f, p, 40, 100) / base if base > 0 else np.nan,
                 baseline_ratio=band_power(f, p, 0, 0.5) / base if base > 0 else np.nan)
        r["flat"] = r["flat_min_range"] < PILOT_FLAT_T
        r["run"] = r["max_run_len"] > PILOT_RUN_T
        r["seg_bad"] = bool(r["flat"] or r["run"])
        rows.append(r)
    s = pd.DataFrame(rows)
    n_good = int((~s["seg_bad"]).sum()) if len(s) else 0
    summ = dict(l1_n_seg=len(s), l1_n_seg_good=n_good, l1_n_flat=int(s["flat"].sum()) if len(s) else 0, l1_n_run=int(s["run"].sum()) if len(s) else 0,
                l1_ksqi_med=float(s["ksqi_kurtosis"].median()) if len(s) else np.nan,
                l1_n_ksqi_le5=int((s["ksqi_kurtosis"] <= KSQI_REF).sum()) if len(s) else 0,
                l1_hf_ratio_med=float(s["hf_ratio"].median()) if len(s) else np.nan,
                l1_hf_ratio_max=float(s["hf_ratio"].max()) if len(s) else np.nan,
                l1_baseline_ratio_med=float(s["baseline_ratio"].median()) if len(s) else np.nan)
    summ["l1_ok"] = n_good >= PILOT_SEG_GOOD_MIN
    summ["l1_reason"] = "" if summ["l1_ok"] else f"seg_good_{n_good}_lt_{PILOT_SEG_GOOD_MIN}"
    return s, summ


# ============================================================ L2·L3
def detect(v_full, method):
    """NeuroKit2 정리·검출(같은 method). 출력: R피크 샘플 위치 배열."""
    c = nk.ecg_clean(v_full, sampling_rate=FS, method=method)
    _, info = nk.ecg_peaks(c, sampling_rate=FS, method=method)
    return np.asarray(info["ECG_R_Peaks"], dtype="int64")


def agreement(a, b, tol_ms):
    """피크 a의 각 위치에서 가장 가까운 b까지 거리. 출력: dict(일치 비율 양방향, 부호 있는 차이 중앙값 ms)."""
    if len(a) == 0 or len(b) == 0:
        return dict(det_frac_a_matched=np.nan, det_frac_b_matched=np.nan, det_med_diff_ms=np.nan, det_med_absdiff_ms=np.nan)
    tol = tol_ms / 1000 * FS

    def nearest(x, y):
        j = np.clip(np.searchsorted(y, x), 1, len(y) - 1) if len(y) > 1 else np.zeros(len(x), int)
        cand = np.stack([y[np.maximum(j - 1, 0)], y[j]])
        k = np.argmin(np.abs(cand - x), axis=0)
        return cand[k, np.arange(len(x))] - x

    da, db = nearest(a, b), nearest(b, a)
    ma = np.abs(da) <= tol
    return dict(det_frac_a_matched=float(ma.mean()), det_frac_b_matched=float((np.abs(db) <= tol).mean()),
                det_med_diff_ms=float(np.median(da[ma]) * 1000 / FS) if ma.any() else np.nan,
                det_med_absdiff_ms=float(np.median(np.abs(da[ma])) * 1000 / FS) if ma.any() else np.nan)


def rr_from_peaks(peaks, start_idx):
    """창 안에 끝나는 RR(앞 맥락의 마지막 피크 포함). 출력: (rr ms 배열, 끝 피크 위치 배열)."""
    k = np.searchsorted(peaks, start_idx)
    p = peaks[max(k - 1, 0):]
    if len(p) and p[0] < start_idx and len(p) < 2:
        return np.array([]), np.array([], "int64")
    rr = np.diff(p) * 1000 / FS
    return rr, p[1:]


def kubios_flags(peaks):
    """Kubios(Lipponen 2019) 탐지만(iterative=False). 출력: RR 위치(np.diff(peaks) 기준) 집합, 유형별 수.
    NeuroKit 내부 rr[j] = peaks[j] - peaks[j-1]이므로 j -> diff 위치 j - 1."""
    info, _ = nk.signal_fixpeaks(peaks, sampling_rate=FS, iterative=False, method="Kubios")
    idx = set()
    n = {}
    for key in ("ectopic", "missed", "extra", "longshort"):
        n[key] = len(info[key])
        idx |= {int(j) - 1 for j in info[key] if int(j) >= 1}
    return idx, n


def keep_masks(peaks_all, start_idx):
    """방법 M0~M2의 남길 RR 표시와 M3 보정 RR. 출력: dict(method -> (rr, keep, 메모))."""
    out = {}
    rr_all = np.diff(peaks_all) * 1000 / FS
    end_pos = peaks_all[1:]
    inwin = end_pos >= start_idx                     # 창 안에서 끝나는 RR
    rng_ok = (rr_all >= PILOT_RR_MIN_MS) & (rr_all <= PILOT_RR_MAX_MS)
    rel = np.zeros(len(rr_all), bool)
    rel[1:] = np.abs(rr_all[1:] - rr_all[:-1]) > PILOT_REL_DIFF * rr_all[:-1]
    kidx, kn = kubios_flags(peaks_all) if len(peaks_all) >= 5 else (set(), {})
    kub = np.zeros(len(rr_all), bool)
    kub[[i for i in kidx if 0 <= i < len(rr_all)]] = True
    rr = rr_all[inwin]
    out["M0_range"] = (rr, rng_ok[inwin], {})
    out["M1_prev20"] = (rr, (rng_ok & ~rel)[inwin], {})
    out["M2_kubios_flag"] = (rr, (rng_ok & ~kub)[inwin], {f"kubios_n_{k}": v for k, v in kn.items()})
    if len(peaks_all) >= 5:
        _, pc = nk.signal_fixpeaks(peaks_all, sampling_rate=FS, iterative=True, method="Kubios")
        pc = np.unique(np.round(np.asarray(pc)).astype("int64"))
        rrc = np.diff(pc) * 1000 / FS
        mc = pc[1:] >= start_idx
        n_changed = len(np.setdiff1d(pc[pc >= start_idx], peaks_all[peaks_all >= start_idx])) + \
            len(np.setdiff1d(peaks_all[peaks_all >= start_idx], pc[pc >= start_idx]))
        rrc = rrc[mc]
        out["M3_kubios_correct"] = (rrc, (rrc >= PILOT_RR_MIN_MS) & (rrc <= PILOT_RR_MAX_MS), dict(n_peaks_changed=int(n_changed)))
    else:
        out["M3_kubios_correct"] = (np.array([]), np.array([], bool), dict(n_peaks_changed=0))
    return out


def hrv3(rr, keep):
    """남은 NN으로 MeanNN·SDNN(ddof 1)·RMSSD(이웃 둘 다 남은 쌍만). 출력: dict."""
    nn = rr[keep]
    pair = keep[1:] & keep[:-1] if len(keep) > 1 else np.array([], bool)
    d = (rr[1:] - rr[:-1])[pair] if len(rr) > 1 else np.array([])
    # 가장 긴 연속 제외 구간(시간)
    gap, cur = 0.0, 0.0
    for x, k in zip(rr, keep):
        cur = 0.0 if k else cur + x
        gap = max(gap, cur)
    return dict(n_rr=len(rr), n_nn=len(nn), excl_frac=float(1 - keep.mean()) if len(keep) else np.nan,
                nn_time_s=float(nn.sum() / 1000), pair_time_s=float(rr[1:][pair].sum() / 1000) if len(d) else 0.0,
                n_pairs=int(len(d)), max_excl_gap_s=gap / 1000,
                MeanNN=float(nn.mean()) if len(nn) else np.nan, SDNN=float(nn.std(ddof=1)) if len(nn) > 1 else np.nan,
                RMSSD=float(np.sqrt(np.mean(d ** 2))) if len(d) else np.nan)


def rr_exclusion_ok(n_rr, n_nn):
    """RR 개수와 남은 NN 개수로 L2 제외율 5% 포함 여부를 반환한다."""
    # 비율 표시의 부동소수점 오차가 경계 판정에 전파되지 않게 한다.
    return n_rr > 0 and (n_rr - n_nn) * 20 <= n_rr


def analyze_window(t, v, w0_ns, ctx_n):
    """맥락 + 창 신호 하나를 분석. 입력: 시각 ns·값(맥락 포함), 창 시작 ns, 맥락 샘플 수.
    출력: (창 dict, 조각 DataFrame, 방법별 행 list, NeuroKit 창 안 피크 위치(시각 ns))."""
    out, mrows = {}, []
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        c_nk = nk.ecg_clean(v, sampling_rate=FS)
        segs, l1 = l1_segments(v[ctx_n:], c_nk[ctx_n:])
        out.update(l1)
        try:
            pk = detect(v, "neurokit")
            out["l2_detector_error"] = ""
        except Exception as e:  # 검출 실패는 숨기지 않고 사유로 남김
            pk = np.array([], "int64")
            out["l2_detector_error"] = f"{type(e).__name__}: {e}"
        try:
            pt = detect(v, "pantompkins1985")
            out["l2_pt_error"] = ""
        except Exception as e:
            pt = np.array([], "int64")
            out["l2_pt_error"] = f"{type(e).__name__}: {e}"
        pw, ptw = pk[pk >= ctx_n], pt[pt >= ctx_n]
        out.update(l2_n_peaks=len(pw), l2_n_peaks_pt=len(ptw), **agreement(pw, ptw, PILOT_DET_MATCH_MS))
        rr0, _ = rr_from_peaks(pk, ctx_n)
        out["l2_n_rr"] = len(rr0)
        out["l2_frac_out_pilot_range"] = float(((rr0 < PILOT_RR_MIN_MS) | (rr0 > PILOT_RR_MAX_MS)).mean()) if len(rr0) else np.nan
        out["l2_frac_out_v1_range"] = float(((rr0 < V1_RR_MIN_MS) | (rr0 > V1_RR_MAX_MS)).mean()) if len(rr0) else np.nan
        out["l2_hr_bpm"] = float(60000 / np.median(rr0)) if len(rr0) else np.nan
        try:
            km = keep_masks(pk, ctx_n) if len(pk) >= 2 else {m: (np.array([]), np.array([], bool), {}) for m in METHODS}
            out["l2_rr_method_error"] = ""
        except Exception as e:
            km = {m: (np.array([]), np.array([], bool), {}) for m in METHODS}
            out["l2_rr_method_error"] = f"{type(e).__name__}: {e}"
        for m in METHODS:
            rr, keep, memo = km[m]
            h = hrv3(rr, keep)
            l2_ok = rr_exclusion_ok(h["n_rr"], h["n_nn"])
            if m == "M3_kubios_correct":
                # 보정 방법은 "제외"가 아니라 "피크 변경"이라 바뀐 피크 수 비율을 함께 본다
                h["changed_frac"] = memo.get("n_peaks_changed", 0) / max(len(pw), 1)
                l2_ok = l2_ok and h["changed_frac"] <= PILOT_EXCL_MAX
            l3 = dict(MeanNN_ok=h["nn_time_s"] >= PILOT_MIN_NN_S, SDNN_ok=h["nn_time_s"] >= PILOT_MIN_NN_S,
                      RMSSD_ok=h["pair_time_s"] >= PILOT_MIN_NN_S)
            mrows.append(dict(method=m, l2_ok=l2_ok, **h, **l3, **memo))
    out["n_warnings"] = len(wl)
    out["warning_types"] = ";".join(sorted({w.category.__name__ for w in wl}))
    peaks_ns = t[pw] if len(pw) else np.array([], "int64")
    return out, segs, mrows, peaks_ns


# ============================================================ v1 피크 비교
def v1_peaks(patient, sess, w0, w1, dataset="physiocgm"):
    """v1 후보 R피크 시각(ns) 중 창 안. S1 출력 없으면 None."""
    d = s1_dir(patient, sess["session"], sess["record"], dataset)
    if d is None:
        return None
    x = pd.read_csv(d / "rpeaks_candidate.csv", usecols=["peak_time"])
    t = pd.to_datetime(x["peak_time"]).to_numpy("datetime64[ns]").astype("int64")
    return np.unique(t[(t >= w0.value) & (t < w1.value)])


def peak_match(a, b, tol_ns=DT_NS):
    """두 피크 시각 목록의 ±tol 일치 수. 출력: dict(both, only_a, only_b)."""
    if a is None:
        return dict(v1_peaks=np.nan, v1v2_both=np.nan, v1_only=np.nan, v2_only=np.nan)
    ma = np.array([np.any(np.abs(b - x) <= tol_ns) for x in a], bool) if len(b) else np.zeros(len(a), bool)
    mb = np.array([np.any(np.abs(a - x) <= tol_ns) for x in b], bool) if len(a) else np.zeros(len(b), bool)
    return dict(v1_peaks=len(a), v1v2_both=int(ma.sum()), v1_only=int((~ma).sum()), v2_only=int((~mb).sum()))


# ============================================================ 실행
def run(args):
    out = OUT_RESULTS / f"ecg_quality_pilot_{args.tag}"
    if out.exists():
        print(f"[!] 출력 폴더가 이미 있음(덮어쓰지 않음): {out}")
        return 1
    t_start = time.time()
    ds = args.dataset
    sessions = load_sessions(args.patient, ds)
    s1 = load_s1(args.patient, sessions, ds)
    w, sel = select_windows(args.patient, sessions, s1, ds)
    print(f"선정: 양성 {int((w.group == 'pos').sum())}, 음성 무작위 {int((w.group == 'neg_random').sum())}, 음성 v1 낮음 {int((w.group == 'neg_v1low').sum())} | {sel}")
    rows, seg_rows, m_rows, fails = [], [], [], []
    for i, r in enumerate(w.itertuples()):
        w0, w1 = r.t_start, r.t_end
        base = dict(win=i, group=r.group, t_start=str(w0), t_end=str(w1), event_onset=str(r.event_onset), min_to_onset=r.min_to_onset)
        base.update(v1_window(s1, w0, w1))
        sess, n_ov = find_session(sessions, w0, w1)
        try:
            if sess is None:
                base.update(l0_metrics(np.array([], "int64"), np.array([]), w0, w1, n_ov, False))
                rows.append(base)
                continue
            ctx0 = max(w0 - pd.Timedelta(seconds=CONTEXT_S), sess["first"])
            t, v, memo = read_segment(sess, ctx0, w1)
            ctx_n = int((t < w0.value).sum())
            base.update(session=sess["session"], record=sess["record"], context_s=ctx_n / FS, **memo)
            base.update(l0_metrics(t[ctx_n:], v[ctx_n:], w0, w1, n_ov, True))
            if not base["l0_ok"]:
                rows.append(base)
                continue
            res, segs, mr, pk_ns = analyze_window(t, v, w0.value, ctx_n)
            base.update(res)
            base.update(peak_match(v1_peaks(args.patient, sess, w0, w1, ds), pk_ns))
            seg_rows.append(segs.assign(win=i, group=r.group))
            m_rows += [dict(win=i, group=r.group, **x) for x in mr]
        except Exception as e:  # 한 창 실패해도 계속하되 숨기지 않는다
            base["error"] = f"{type(e).__name__}: {e}"
            fails.append(dict(win=i, error=base["error"]))
            print(f"[!] 창 {i} 실패: {base['error']}")
        rows.append(base)
        print(f"  창 {i + 1}/{len(w)} {r.group} {w0} L0 {base.get('l0_ok')} L1 {base.get('l1_ok')} 피크 {base.get('l2_n_peaks')}")
    W = pd.DataFrame(rows)
    M = pd.DataFrame(m_rows)
    S = pd.concat(seg_rows, ignore_index=True) if seg_rows else pd.DataFrame()
    W["fail_level"] = [first_fail(x, M) for x in W.itertuples()]
    summ = summarize(W, M)
    out.mkdir(parents=True)
    W.to_csv(out / "windows.csv", index=False, encoding="utf-8")
    M.to_csv(out / "rr_methods.csv", index=False, encoding="utf-8")
    S.to_csv(out / "segments.csv", index=False, encoding="utf-8")
    summ.to_csv(out / "group_summary.csv", index=False, encoding="utf-8")
    figs = make_figures(out, W, M)
    info = dict(tag=args.tag, dataset=ds, patient=args.patient, selection=sel, n_windows=len(W), fails=fails, seconds=round(time.time() - t_start, 1),
                constants={k: v for k, v in globals().items() if k.startswith(("PILOT_", "SEL_", "V1_RR", "KSQI", "CONTEXT", "SEED", "WIN_MIN"))},
                methods=METHODS, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                neurokit2=nk.__version__, figures=figs,
                note="잠정 표시 기준(확정 아님). ECG-CGM 시각 보정·라벨 변경 없음. 검출기 일치는 정확도 판정이 아님")
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    write_report(out, info, W, M, summ)
    print(f"완료: 창 {len(W)}개, 실패 {len(fails)}건, {info['seconds']}초 | {out}")
    return 0


def first_fail(x, M):
    """창의 첫 실패 단계(잠정 기준, M0 기준 L2·L3). 출력: 문자열."""
    if isinstance(getattr(x, "error", None), str) and x.error:
        return "error"
    if not x.l0_ok:
        return f"L0:{x.l0_reason}"
    if not x.l1_ok:
        return f"L1:{x.l1_reason}"
    m0 = M[(M["win"] == x.win) & (M["method"] == "M0_range")]
    if m0.empty or not bool(m0["l2_ok"].iloc[0]):
        return "L2:M0_excl_gt_5pct"
    if not bool(m0[["MeanNN_ok", "SDNN_ok", "RMSSD_ok"]].all(axis=1).iloc[0]):
        return "L3:M0_lt_240s"
    return "pass(M0)"


def summarize(W, M):
    """집단별 요약(창 수·사건 수·단계 통과율·방법별 L2·L3). 출력: DataFrame."""
    rows = []
    for g, x in W.groupby("group"):
        r = dict(group=g, n_windows=len(x), n_events=int(x["event_onset"].replace("NaT", np.nan).nunique()),
                 l0_ok=int(x["l0_ok"].sum()), l1_ok=int(x["l1_ok"].fillna(False).astype(bool).sum()),
                 v1_rr_cand_ge24=int((x["v1_n_rr_cand"] >= SEL_V1_GOOD).sum()),
                 l1_seg_good_med=float(x["l1_n_seg_good"].median()))
        for m in METHODS:
            y = M[(M["group"] == g) & (M["method"] == m)]
            r[f"{m}_l2_ok"] = int(y["l2_ok"].sum())
            r[f"{m}_all3_ok"] = int(y[["MeanNN_ok", "SDNN_ok", "RMSSD_ok"]].all(axis=1).sum())
            r[f"{m}_excl_med"] = float(y["excl_frac"].median()) if len(y) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ============================================================ 그림·보고서
def make_figures(out, W, M):
    """품질 지표 분포(집단별)와 방법별 특징 비교. 파형 그림은 만들지 않는다."""
    figs = []
    order = ["pos", "neg_random", "neg_v1low"]
    fig, axs = plt.subplots(1, 4, figsize=(15, 4))
    for ax, col, lab in zip(axs, ["l1_n_seg_good", "l1_hf_ratio_med", "det_frac_a_matched", "l2_frac_out_pilot_range"],
                            ["L1 정상 조각 수(/30)", "고주파 잡음 비(중앙)", "NK 피크 중 PT와 일치 비율", "범위 밖 RR 비율(M0)"]):
        for j, g in enumerate(order):
            y = W.loc[W["group"] == g, col].dropna() if col in W else pd.Series(dtype=float)
            ax.plot(np.full(len(y), j) + np.random.default_rng(j).uniform(-0.15, 0.15, len(y)), y, "o", alpha=0.6, ms=4)
        ax.set_xticks(range(3), ["양성", "음성 무작위", "음성 v1 낮음"], fontsize=8)
        ax.set_title(lab, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "quality_by_group.png", dpi=120)
    plt.close(fig)
    figs.append("quality_by_group.png")
    if len(M):
        fig, axs = plt.subplots(1, 3, figsize=(13, 4))
        base = M[M["method"] == "M0_range"].set_index("win")
        for ax, feat in zip(axs, ["MeanNN", "SDNN", "RMSSD"]):
            for m in METHODS[1:]:
                y = M[M["method"] == m].set_index("win")[feat]
                xx = base[feat].reindex(y.index)
                ax.plot(xx, y, "o", ms=4, alpha=0.6, label=m)
            lim = [np.nanmin(base[feat]), np.nanmax(base[feat])]
            ax.plot(lim, lim, "k:", lw=1)
            ax.set_xlabel(f"{feat} M0(범위만)")
            ax.set_ylabel(f"{feat} 다른 방법")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "methods_feature_compare.png", dpi=120)
        plt.close(fig)
        figs.append("methods_feature_compare.png")
    return figs


def md(df, index=True):
    """DataFrame을 마크다운 표 문자열로(tabulate 미설치라 직접 만든다)."""
    d = df.reset_index() if index else df
    f = lambda x: f"{x:.3g}" if isinstance(x, float) else str(x)  # noqa: E731
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(f(x) for x in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def write_report(out, info, W, M, summ):
    """report.md: 선정, 집단 요약, 창별 표, 방법별 비교."""
    L = [f"# ECG 품질 파일럿 {info['tag']} (환자 {info['patient']})", "",
         "- 잠정 표시 기준이며 확정 기준이 아니다. 검출기 일치는 정확도 판정이 아니다. ECG-CGM 시각 보정·라벨 변경 없음.",
         f"- 선정: {json.dumps(info['selection'], ensure_ascii=False)}",
         f"- 소요 {info['seconds']}초, 실패 {len(info['fails'])}건", "", "## 집단 요약", "", md(summ, False), "",
         "## 창별(첫 실패 단계, M0 기준)", "",
         md(W[["win", "group", "t_start", "min_to_onset", "l0_ok", "l1_n_seg_good", "l2_n_peaks", "l2_hr_bpm", "det_frac_a_matched",
               "l2_frac_out_pilot_range", "v1_n_rr_cand", "v1_only", "v2_only", "fail_level"]], False), "",
         "## 방법별 중앙값(창 x 방법)", "",
         md(M.groupby("method")[["excl_frac", "nn_time_s", "pair_time_s", "MeanNN", "SDNN", "RMSSD"]].median()), ""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


# ============================================================ L2 검출 일관성 비교(2026-11-19 CJ 승인, 같은 70창 재평가)
# 기준은 재평가 실행 전에 고정한다(잠정 후보, 확정 아님). 기존 _b 결과·판정은 바꾸지 않고 새 폴더에 쓴다.
# 검출기(NeuroKit2 0.2.13): NK = ecg_clean 기본 -> neurokit(기준 후보), DF = hamilton2002(ecg_clean hamilton2002),
#   LT = manikandan2012(ecg_clean 기본) = v1 bSQI 쌍(ecg_bsqi.detect_df_lt와 같은 입력), PT = pantompkins1985(ecg_clean pantompkins1985).
# 짝짓기: v1 match_beats와 같은 가까운 쌍부터 일대일(허용 거리 이하). bSQI = N_matched / (N_a + N_b - N_matched)(Li 2008).
# 위치 차이와 박동 수 차이를 나눠 본다: 수 차이 = |n_d - n_NK| / n_NK, 위치 = 짝의 부호 있는 차이(중앙·IQR).
# PT·DF 체계적 위치 차이 = (L0·L1 통과 창의 ±150 ms 짝) 부호 있는 차이 합동 중앙값. 라벨과 무관한 보정값이다.
L2C_TOL_V1_MS = 150       # v1 γ(Li 2008)
L2C_SEG_MIS_MAX = 1       # K1: 10초 조각의 어긋난 박동 수 <= 1(v1 BSQI_T_MIS_MAIN)
L2C_SEG_PASS_MIN = 24     # K1: 통과 조각 >= 24/30
L2C_BSQI_MIN = 0.90       # K2·K5: 창 bSQI >= 0.90(문헌 기준값 없음, 임의 잠정 후보)
L2C_COUNT_DIFF_MAX = 0.05 # K3: 세 검출기(DF·LT·PT) 모두 박동 수 차이 <= 5%
L2C_TOL_FINE_MS = 50      # K4: PT 위치를 체계적 차이만큼 옮긴 뒤 ±50 ms
L2C_FINE_MIN = 0.90       # K4: 보정 후 bSQI(NK, PT) >= 0.90
L2C_CTRL_N = 6            # CJ 확인 목록의 대조(모든 후보 통과) 창 수(블라인드 균형용)
DETS = {"NK": ("neurokit", "neurokit"), "DF": ("hamilton2002", "hamilton2002"), "LT": ("neurokit", "manikandan2012"),
        "PT": ("pantompkins1985", "pantompkins1985")}
K_RULES = ("K1_v1seg", "K2_bsqi_dflt", "K3_count", "K4_pt_fine", "K5_bsqi_nklt")


def detect_all(v, fault=None):
    """네 검출기 R피크(맥락 포함 신호 기준 위치). 실패는 숨기지 않고 오류 문자열로. 출력: (dict 위치, dict 오류).
    fault: selftest 전용 고장 주입 함수(name, v) -> None(예외를 던지면 그 검출기 오류). 실제 실행은 None."""
    pk, err = {}, {}
    cache = {}
    for name, (clean_m, det_m) in DETS.items():
        try:
            if fault is not None:
                fault(name, v)
            if clean_m not in cache:
                cache[clean_m] = nk.ecg_clean(v, sampling_rate=FS, method=clean_m)
            _, info = nk.ecg_peaks(cache[clean_m], sampling_rate=FS, method=det_m)
            pk[name] = np.asarray(info["ECG_R_Peaks"], dtype="int64")
            err[name] = ""
        except Exception as e:
            pk[name] = np.array([], "int64")
            err[name] = f"{type(e).__name__}: {e}"
    return pk, err


def match_pairs(a, b, tol_n):
    """가까운 쌍부터 일대일 짝짓기(v1 match_beats와 같은 규칙, 이웃 후보만 만들어 빠르게).
    출력: (짝 배열 [k, 2](a 위치, b 위치), 짝 없는 a, 짝 없는 b)."""
    a, b = np.asarray(a, "int64"), np.asarray(b, "int64")
    cand = []
    for i, x in enumerate(a):
        lo, hi = np.searchsorted(b, x - tol_n), np.searchsorted(b, x + tol_n, "right")
        cand += [(abs(int(x) - int(b[j])), int(x), int(b[j]), i, j) for j in range(lo, hi)]
    cand.sort()
    ui, uj, pairs = set(), set(), []
    for _, x, y, i, j in cand:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        pairs.append((x, y))
    pairs = np.array(sorted(pairs), "int64").reshape(-1, 2)
    return pairs, np.array([a[i] for i in range(len(a)) if i not in ui], "int64"), np.array([b[j] for j in range(len(b)) if j not in uj], "int64")


def bsqi(a, b, tol_n):
    """bSQI = 짝 / (n_a + n_b - 짝). 둘 다 0개면 NaN. 출력: (bSQI, 짝 배열, 짝 없는 a, 짝 없는 b)."""
    p, ua, ub = match_pairs(a, b, tol_n)
    n_all = len(a) + len(b) - len(p)
    return (len(p) / n_all if n_all else np.nan), p, ua, ub


def seg_mismatch_pass(ua, ub, n_a_seg, n_b_seg, start, n_seg, seg_n):
    """10초 조각별 어긋난 박동 수(짝 없는 a + b)와 v1 규칙 통과(N_mis <= 1, 박동 0개 아님). 출력: 통과 조각 수, 조각별 N_mis."""
    mis = np.zeros(n_seg, int)
    for x in np.concatenate([ua, ub]):
        k = (int(x) - start) // seg_n
        if 0 <= k < n_seg:
            mis[k] += 1
    ok = (mis <= L2C_SEG_MIS_MAX) & ((n_a_seg + n_b_seg) > 0)
    return int(ok.sum()), mis


def consistency_window(v, ctx_n, pt_off_n, df_off_n):
    """한 창의 검출 일관성 지표. 입력: 맥락 포함 신호, 맥락 샘플 수, PT·DF 체계적 위치 차이(샘플).
    출력: (지표 dict, 검출기별 창 안 위치 dict)."""
    pk, err = detect_all(v)
    w = {k: x[x >= ctx_n] for k, x in pk.items()}
    tol, fine = int(L2C_TOL_V1_MS * FS / 1000), int(round(L2C_TOL_FINE_MS * FS / 1000))
    out = {f"err_{k}": e for k, e in err.items()}
    out.update({f"n_{k}": len(x) for k, x in w.items()})
    nk_n = max(len(w["NK"]), 1)
    for k in ("DF", "LT", "PT"):
        out[f"count_diff_{k}"] = abs(len(w[k]) - len(w["NK"])) / nk_n
        q, p, _, _ = bsqi(w["NK"], w[k], tol)
        out[f"bsqi_nk_{k}"] = q
        lag = (p[:, 1] - p[:, 0]) * 1000 / FS if len(p) else np.array([])
        out[f"lag_med_ms_{k}"] = float(np.median(lag)) if len(lag) else np.nan
        out[f"lag_iqr_ms_{k}"] = float(np.subtract(*np.percentile(lag, [75, 25]))) if len(lag) else np.nan
    q, p, ua, ub = bsqi(w["DF"], w["LT"], tol)
    out["bsqi_dflt"] = q
    out["n_mismatch_dflt"] = len(ua) + len(ub)
    seg_n, n_seg = PILOT_SEG_S * FS, (len(v) - ctx_n) // (PILOT_SEG_S * FS)
    cnt = lambda x: np.bincount(np.clip((x - ctx_n) // seg_n, 0, n_seg - 1), minlength=n_seg) if len(x) else np.zeros(n_seg, int)  # noqa: E731
    out["k1_seg_pass"], _ = seg_mismatch_pass(ua, ub, cnt(w["DF"]), cnt(w["LT"]), ctx_n, n_seg, seg_n)
    # PT 위치 보정 후 ±50 ms
    q2, _, _, _ = bsqi(w["NK"], w["PT"] - pt_off_n, fine)
    out["bsqi_nk_pt_fine"] = q2
    q0, _, _, _ = bsqi(w["NK"], w["PT"], fine)
    out["bsqi_nk_pt_raw50"] = q0
    q3, _, _, _ = bsqi(w["NK"], w["DF"] - df_off_n, fine)
    out["bsqi_nk_df_fine"] = q3
    # 후보 규칙(잠정)
    out["K1_v1seg"] = out["k1_seg_pass"] >= L2C_SEG_PASS_MIN
    out["K2_bsqi_dflt"] = bool(q >= L2C_BSQI_MIN) if np.isfinite(q) else False
    out["K3_count"] = bool(max(out["count_diff_DF"], out["count_diff_LT"], out["count_diff_PT"]) <= L2C_COUNT_DIFF_MAX) and len(w["NK"]) > 0
    out["K4_pt_fine"] = bool(q2 >= L2C_FINE_MIN) if np.isfinite(q2) else False
    out["K5_bsqi_nklt"] = bool(out["bsqi_nk_LT"] >= L2C_BSQI_MIN) if np.isfinite(out["bsqi_nk_LT"]) else False
    return out, w


def run_l2consist(args):
    """기존 _b 창 목록으로 L2 검출 일관성 재평가. 출력: results/v2/ecg_quality_l2c_<tag>/."""
    base = OUT_RESULTS / f"ecg_quality_pilot_{args.base_tag}"
    out = OUT_RESULTS / f"ecg_quality_l2c_{args.tag}"
    if out.exists():
        print(f"[!] 출력 폴더가 이미 있음(덮어쓰지 않음): {out}")
        return 1
    t0 = time.time()
    W = pd.read_csv(base / "windows.csv")
    M = pd.read_csv(base / "rr_methods.csv")
    _ri = json.loads((base / "run_info.json").read_text(encoding="utf-8"))
    patient, dataset = _ri["patient"], _ri.get("dataset", "physiocgm")   # 이전 run_info에는 dataset이 없다(PhysioCGM)
    sessions = load_sessions(patient, dataset).set_index("session")
    # 1단계: 신호 읽기 + 검출(위치 보정 전). 체계적 위치 차이는 L0·L1 통과 창에서만 합동 추정
    sig, fails = {}, []
    for r in W.itertuples():
        if not (r.l0_ok is True or str(r.l0_ok) == "True") or not isinstance(r.session, str):
            continue
        sess = sessions.loc[r.session]
        w0, w1 = pd.Timestamp(r.t_start), pd.Timestamp(r.t_end)
        t, v, _ = read_segment(sess, max(w0 - pd.Timedelta(seconds=CONTEXT_S), sess["first"]), w1)
        sig[r.win] = (v, int((t < w0.value).sum()))
    lags = {"PT": [], "DF": []}
    tol = int(L2C_TOL_V1_MS * FS / 1000)
    for r in W.itertuples():
        if r.win in sig and str(r.l1_ok) == "True":
            v, c = sig[r.win]
            pk, _ = detect_all(v)
            for k in lags:
                p, _, _ = match_pairs(pk["NK"][pk["NK"] >= c], pk[k][pk[k] >= c], tol)
                lags[k] += list(p[:, 1] - p[:, 0])
    off = {k: int(np.median(x)) if len(x) else 0 for k, x in lags.items()}
    rows = []
    for r in W.itertuples():
        row = dict(win=r.win, group=r.group, t_start=r.t_start, t_end=r.t_end, session=getattr(r, "session", ""),
                   record=getattr(r, "record", ""), base_fail_level=r.fail_level, v1_n_rr_cand=r.v1_n_rr_cand)
        if r.win in sig:
            try:
                v, c = sig[r.win]
                res, _ = consistency_window(v, c, off["PT"], off["DF"])
                row.update(res)
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
                fails.append(dict(win=r.win, error=row["error"]))
        rows.append(row)
    R = pd.DataFrame(rows)
    # RR 정제 결과와 연결(기존 _b 값, 바꾸지 않음)
    piv = M.pivot(index="win", columns="method", values="excl_frac").add_prefix("excl_")
    piv["changed_M3"] = M[M["method"] == "M3_kubios_correct"].set_index("win")["changed_frac"]
    for f in ("RMSSD", "MeanNN"):
        piv[f"{f}_M0"] = M[M["method"] == "M0_range"].set_index("win")[f]
    R = R.merge(piv, left_on="win", right_index=True, how="left")
    R["base_pass_M0"] = R["base_fail_level"].eq("pass(M0)")
    for k in K_RULES:
        R[k] = R[k].fillna(False).astype(bool) if k in R else False
        R[f"pass_M0_and_{k}"] = R["base_pass_M0"] & R[k]
    cj = cj_candidates(R)
    out.mkdir(parents=True)
    R.to_csv(out / "l2c_windows.csv", index=False, encoding="utf-8")
    cj.to_csv(out / "cj_review_candidates.csv", index=False, encoding="utf-8")
    S = l2c_summary(R)
    S.to_csv(out / "l2c_group_summary.csv", index=False, encoding="utf-8")
    figs = l2c_figures(out, R)
    info = dict(tag=args.tag, base_tag=args.base_tag, patient=patient, n_windows=len(R), n_with_signal=len(sig), fails=fails,
                offset_samples=off, offset_ms={k: v * 1000 / FS for k, v in off.items()}, n_lag_pairs={k: len(x) for k, x in lags.items()},
                constants={k: v for k, v in globals().items() if k.startswith("L2C_")}, detectors=DETS, rules=K_RULES,
                seconds=round(time.time() - t0, 1), neurokit2=nk.__version__, figures=figs,
                note="잠정 후보 규칙(확정 아님). 검출기 불일치 = 실제 R파 오류라고 단정하지 않음. CJ 확인 목록은 블라인드 표시 전 계획용")
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (out / "report.md").write_text("\n".join([f"# L2 검출 일관성 {args.tag} (기준 {args.base_tag}, {patient})", "",
                                              f"- 위치 차이 보정값(샘플): {off}", f"- 소요 {info['seconds']}초, 실패 {len(fails)}건", "",
                                              "## 집단 요약", "", md(S, False), "", "## CJ 확인 후보", "", md(cj, False), ""]), encoding="utf-8")
    print(f"완료: 창 {len(R)}개(신호 {len(sig)}), 실패 {len(fails)}건, 위치 보정 {info['offset_ms']} ms, {info['seconds']}초 | {out}")
    return 0


def cj_candidates(R):
    """CJ 육안 확인 후보(사유별). 사유: M0 통과인데 후보 규칙 하나라도 실패 / v1 낮음인데 M0 통과 / 후보 규칙끼리 불일치 / 대조.
    출력: DataFrame(win, 시각, 세션, 사유). 블라인드 표시는 별도 승인 단계에서 사유·집단을 숨겨 만든다."""
    rows = []
    allk = R[list(K_RULES)].all(axis=1)
    anyk = R[list(K_RULES)].any(axis=1)
    for r in R.itertuples():
        why = []
        if r.base_pass_M0 and not allk[r.Index]:
            why.append("M0통과_후보규칙실패:" + ",".join(k for k in K_RULES if not getattr(r, k)))
        if r.group == "neg_v1low" and r.base_pass_M0:
            why.append("v1낮음_M0통과")
        if (not r.base_pass_M0) and allk[r.Index]:
            why.append("M0실패_후보규칙모두통과")
        if why:
            rows.append(dict(win=r.win, t_start=r.t_start, t_end=r.t_end, session=r.session, record=r.record, reason=" / ".join(why)))
    picked = {x["win"] for x in rows}
    ctrl = R[R["base_pass_M0"] & allk & ~R["win"].isin(picked)]
    ctrl = ctrl.sample(min(L2C_CTRL_N, len(ctrl)), random_state=SEED) if len(ctrl) else ctrl
    rows += [dict(win=r.win, t_start=r.t_start, t_end=r.t_end, session=r.session, record=r.record, reason="대조_모두통과") for r in ctrl.itertuples()]
    return pd.DataFrame(rows).sort_values("win").reset_index(drop=True)


def l2c_summary(R):
    """집단별 통과 수: 창 수와 사건 수(양성은 창 = 사건)를 함께. 출력: DataFrame."""
    rows = []
    for g, x in R.groupby("group"):
        r = dict(group=g, n_windows=len(x), n_events=len(x) if g == "pos" else 0, base_pass_M0=int(x["base_pass_M0"].sum()))
        for k in K_RULES:
            r[k] = int(x[k].sum())
            r[f"M0_and_{k}"] = int(x[f"pass_M0_and_{k}"].sum())
        r["M0_and_all_K"] = int((x["base_pass_M0"] & x[list(K_RULES)].all(axis=1)).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def l2c_figures(out, R):
    """지표 분포(집단별)와 RR 정제 비율과의 관계."""
    figs = []
    fig, axs = plt.subplots(1, 4, figsize=(15, 4))
    cols = [("bsqi_dflt", "bSQI DF-LT(±150 ms)"), ("bsqi_nk_LT", "bSQI NK-LT(±150 ms)"),
            ("count_diff_PT", "박동 수 차이 PT/NK"), ("bsqi_nk_pt_fine", "bSQI NK-PT 보정 후 ±50 ms")]
    for ax, (c, lab) in zip(axs, cols):
        for j, g in enumerate(["pos", "neg_random", "neg_v1low"]):
            x = R[R["group"] == g]
            y = x[c]
            col = np.where(x["base_pass_M0"], "C0", "C3")
            ax.scatter(np.full(len(y), j) + np.random.default_rng(j).uniform(-0.15, 0.15, len(y)), y, c=col, s=14, alpha=0.7)
        ax.set_xticks(range(3), ["양성", "음성 무작위", "음성 v1 낮음"], fontsize=8)
        ax.set_title(lab + "\n(파랑 = 기존 M0 통과, 빨강 = 실패)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "l2c_by_group.png", dpi=120)
    plt.close(fig)
    figs.append("l2c_by_group.png")
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    for ax, c in zip(axs, ["excl_M1_prev20", "excl_M2_kubios_flag", "changed_M3"]):
        ax.scatter(R["bsqi_dflt"], R[c], c=np.where(R["base_pass_M0"], "C0", "C3"), s=14)
        ax.set_xlabel("bSQI DF-LT")
        ax.set_ylabel(c)
    fig.tight_layout()
    fig.savefig(out / "l2c_vs_rr_methods.png", dpi=120)
    plt.close(fig)
    figs.append("l2c_vs_rr_methods.png")
    return figs


# ============================================================ L2 상태 구분(2026-11-19 CJ 승인: 검출기 오류 ≠ 신호 품질 실패)
# 실데이터 재평가 전에 고정한다. 잠정 기준값(K1 24/30·N_mis <= 1, K3 5%)은 l2consist와 같고 바꾸지 않는다. K4는 후보에서 뺀다.
# 상태: pass / fail(검출은 됐고 기준 미달) / undetermined(필요한 검출기 실행 오류 = detector_error, 판정 불가).
#   K1은 DF·LT, K3는 DF·LT·PT가 필요하다(NK는 기준이라 NK 오류면 둘 다 판정 불가).
#   예외 없이 박동 0개를 돌려준 경우는 정상적인 검출 결과로 보고 기준대로 판정한다(평탄 신호 등).
# 조합 K1&K3: 둘 다 pass = pass, 하나라도 fail = fail, 그 밖(fail 없이 판정 불가 포함) = undetermined.
# 재시도 후보(별도 변형, 주 결과 아님): 오류 난 검출기만 신호 끝을 1초, 그래도 오류면 2초 잘라 다시 실행.
#   v1 재시도(창 뒤 여유 추가)는 예측 시점 뒤 신호를 쓰므로 쓰지 않는다. 자른 경우 모든 검출기 비교를 같은 끝까지로 줄인다.
#   NeuroKit2 manikandan2012의 끝부분 결함(data-notes: 끝 18·19샘플 조건)을 피하려는 것이며 품질 확인이 아니다.
L2S_RETRY_TRIM_S = (1, 2)
L2S_RULES = ("K1", "K3")


def _k_status(err, need, ok):
    """필요 검출기 오류가 있으면 undetermined, 아니면 ok에 따라 pass/fail."""
    if any(err.get(k) for k in need):
        return "undetermined"
    return "pass" if ok else "fail"


def combine_status(a, b):
    """K1&K3 조합 상태."""
    if "fail" in (a, b):
        return "fail"
    if a == "pass" and b == "pass":
        return "pass"
    return "undetermined"


def k_metrics(pk, err, ctx_n, end_n):
    """K1·K3 값과 상태. 입력: 검출기별 위치(맥락 포함 기준), 오류 dict, 창 시작·끝 샘플(끝 미포함).
    출력: dict(K1·K3 값, 상태, 조합)."""
    w = {k: x[(x >= ctx_n) & (x < end_n)] for k, x in pk.items()}
    tol = int(L2C_TOL_V1_MS * FS / 1000)
    seg_n = PILOT_SEG_S * FS
    n_seg = int(np.ceil((end_n - ctx_n) / seg_n))
    out = {f"n_{k}": len(x) for k, x in w.items()}
    if not (err.get("DF") or err.get("LT")):
        _, _, ua, ub = bsqi(w["DF"], w["LT"], tol)
        cnt = lambda x: np.bincount(np.clip((x - ctx_n) // seg_n, 0, n_seg - 1), minlength=n_seg) if len(x) else np.zeros(n_seg, int)  # noqa: E731
        out["k1_seg_pass"], _ = seg_mismatch_pass(ua, ub, cnt(w["DF"]), cnt(w["LT"]), ctx_n, n_seg, seg_n)
    else:
        out["k1_seg_pass"] = np.nan
    nk_n = max(len(w["NK"]), 1)
    for k in ("DF", "LT", "PT"):
        out[f"count_diff_{k}"] = abs(len(w[k]) - len(w["NK"])) / nk_n if not (err.get(k) or err.get("NK")) else np.nan
    out["K1"] = _k_status(err, ("NK", "DF", "LT"), bool(out["k1_seg_pass"] >= L2C_SEG_PASS_MIN) if np.isfinite(out["k1_seg_pass"]) else False)
    k3_ok = len(w["NK"]) > 0 and all(np.isfinite(out[f"count_diff_{k}"]) and out[f"count_diff_{k}"] <= L2C_COUNT_DIFF_MAX for k in ("DF", "LT", "PT"))
    out["K3"] = _k_status(err, ("NK", "DF", "LT", "PT"), k3_ok)
    out["K1K3"] = combine_status(out["K1"], out["K3"])
    return out


def evaluate_status(v, ctx_n, fault=None):
    """한 창: 재시도 없는 판정(주)과 재시도 후보 판정(별도). 출력: dict(접두 none_·retry_, 오류·재시도 기록)."""
    pk, err = detect_all(v, fault)
    out = {f"err_{k}": e for k, e in err.items()}
    out.update({f"none_{k}": x for k, x in k_metrics(pk, err, ctx_n, len(v)).items()})
    bad = [k for k, e in err.items() if e]
    out["detector_error"] = ";".join(bad)
    if not bad:
        out.update({f"retry_{k}": x for k, x in k_metrics(pk, err, ctx_n, len(v)).items()})
        out["retry_trim_s"], out["retry_result"] = 0, "not_needed"
        return out
    for trim in L2S_RETRY_TRIM_S:
        end = len(v) - trim * FS
        pk2, err2 = dict(pk), dict(err)
        sub, e2 = detect_all(v[:end], fault)
        for k in bad:
            pk2[k], err2[k] = sub[k], e2[k]
        if not any(err2[k] for k in bad):
            out.update({f"retry_{k}": x for k, x in k_metrics(pk2, err2, ctx_n, end).items()})
            out["retry_trim_s"], out["retry_result"] = trim, "ok"
            return out
    out.update({f"retry_{k}": x for k, x in k_metrics(pk2, err2, ctx_n, end).items()})
    out["retry_trim_s"], out["retry_result"] = L2S_RETRY_TRIM_S[-1], "still_error"
    return out


def run_l2status(args):
    """같은 창(기존 ECG 품질 파일럿 run)으로 L2 상태 구분 재평가. 기존 l2consist 결과와 비교. 출력: results/v2/ecg_quality_l2s_<tag>/."""
    base = OUT_RESULTS / f"ecg_quality_pilot_{args.base_tag}"
    prev = OUT_RESULTS / f"ecg_quality_l2c_{args.prev_tag}" if args.prev_tag else None   # 없으면 이전 비교·재현 검사 생략
    out = OUT_RESULTS / f"ecg_quality_l2s_{args.tag}"
    if out.exists():
        print(f"[!] 출력 폴더가 이미 있음(덮어쓰지 않음): {out}")
        return 1
    t0 = time.time()
    W = pd.read_csv(base / "windows.csv")
    M = pd.read_csv(base / "rr_methods.csv")
    P = pd.read_csv(prev / "l2c_windows.csv").set_index("win") if prev else None
    _ri = json.loads((base / "run_info.json").read_text(encoding="utf-8"))
    patient, dataset = _ri["patient"], _ri.get("dataset", "physiocgm")   # 이전 run_info에는 dataset이 없다(PhysioCGM)
    sessions = load_sessions(patient, dataset).set_index("session")
    rows, fails = [], []
    for r in W.itertuples():
        row = dict(win=r.win, group=r.group, t_start=r.t_start, base_fail_level=r.fail_level, v1_n_rr_cand=r.v1_n_rr_cand)
        if str(r.l0_ok) == "True" and isinstance(r.session, str):
            try:
                sess = sessions.loc[r.session]
                w0, w1 = pd.Timestamp(r.t_start), pd.Timestamp(r.t_end)
                t, v, _ = read_segment(sess, max(w0 - pd.Timedelta(seconds=CONTEXT_S), sess["first"]), w1)
                row.update(evaluate_status(v, int((t < w0.value).sum())))
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
                fails.append(dict(win=r.win, error=row["error"]))
        else:
            row["l0_skip"] = True
        rows.append(row)
    R = pd.DataFrame(rows)
    # 기존 l2consist 판정(불리언)과 비교 + 재현 검사(재시도 없는 검출 수가 같아야 함)
    rep = None
    if P is not None:
        for k, old in (("K1", "K1_v1seg"), ("K3", "K3_count")):
            R[f"prev_{k}"] = R["win"].map(P[old]).map({True: "pass", False: "fail"})
        rep = {k: int((R[f"none_n_{k}"].fillna(-1).to_numpy() != R["win"].map(P[f"n_{k}"]).fillna(-1).to_numpy()).sum()) for k in DETS}
    piv = M.pivot(index="win", columns="method", values="excl_frac").add_prefix("excl_")
    for f in ("RMSSD", "SDNN", "MeanNN"):
        piv[f"{f}_M0"] = M[M["method"] == "M0_range"].set_index("win")[f]
    for m in METHODS:
        piv[f"all3_ok_{m}"] = M[M["method"] == m].set_index("win")[["MeanNN_ok", "SDNN_ok", "RMSSD_ok"]].all(axis=1)
    R = R.merge(piv, left_on="win", right_index=True, how="left")
    R["base_pass_M0"] = R["base_fail_level"].eq("pass(M0)")
    S = l2s_summary(R)
    D = R[(R["none_K1"] != R["none_K3"]) | (R["retry_K1"] != R["retry_K3"])][
        ["win", "group", "base_fail_level", "detector_error", "none_K1", "none_K3", "retry_K1", "retry_K3", "none_k1_seg_pass",
         "none_count_diff_DF", "none_count_diff_LT", "none_count_diff_PT", "RMSSD_M0", "excl_M1_prev20"]]
    out.mkdir(parents=True)
    R.to_csv(out / "l2s_windows.csv", index=False, encoding="utf-8")
    S.to_csv(out / "l2s_summary.csv", index=False, encoding="utf-8")
    D.to_csv(out / "k1_k3_disagree.csv", index=False, encoding="utf-8")
    info = dict(tag=args.tag, base_tag=args.base_tag, prev_tag=args.prev_tag, patient=patient, n_windows=len(R), fails=fails,
                repro_count_mismatch_vs_prev=rep, constants={k: v for k, v in globals().items() if k.startswith(("L2S_", "L2C_SEG", "L2C_COUNT", "L2C_TOL_V1"))},
                seconds=round(time.time() - t0, 1), neurokit2=nk.__version__,
                note="잠정 기준. detector_error는 판정 불가이며 신호 불량이 아님. 재시도 성공은 품질 확인이 아님")
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (out / "report.md").write_text("\n".join([f"# L2 상태 구분 {args.tag} (창 {args.base_tag}, 비교 {args.prev_tag}, {patient})", "",
                                              f"- 재현 검사(재시도 없는 검출 수 vs 이전): {rep}", f"- 소요 {info['seconds']}초, 실패 {len(fails)}건", "",
                                              "## 요약", "", md(S, False), "", "## K1·K3 불일치", "", md(D, False), ""]), encoding="utf-8")
    print(f"완료: 창 {len(R)}개, 실패 {len(fails)}건, 재현 차이 {rep}, {info['seconds']}초 | {out}")
    return 0


def l2s_summary(R):
    """집단 x 변형(none·retry) x 규칙(K1·K3·K1K3)별 pass·fail·undetermined 수(창 수, 양성은 창 = 사건)."""
    rows = []
    for g, x in R.groupby("group"):
        for var in ("none", "retry"):
            for k in ("K1", "K3", "K1K3"):
                vc = x[f"{var}_{k}"].value_counts()
                base = x[x["base_pass_M0"]][f"{var}_{k}"].value_counts()
                rows.append(dict(group=g, variant=var, rule=k, n_windows=len(x), n_events=len(x) if g == "pos" else 0,
                                 pass_=int(vc.get("pass", 0)), fail=int(vc.get("fail", 0)), undetermined=int(vc.get("undetermined", 0)),
                                 not_evaluated_L0=int(x[f"{var}_{k}"].isna().sum()), M0pass_and_pass=int(base.get("pass", 0)),
                                 M0pass_and_undetermined=int(base.get("undetermined", 0))))
        if "prev_K1" in x:
            for k in ("K1", "K3"):
                vc = x[f"prev_{k}"].value_counts()
                rows.append(dict(group=g, variant="prev_l2c", rule=k, n_windows=len(x), n_events=len(x) if g == "pos" else 0,
                                 pass_=int(vc.get("pass", 0)), fail=int(vc.get("fail", 0)), undetermined=0,
                                 not_evaluated_L0=int(x[f"prev_{k}"].isna().sum())))
    return pd.DataFrame(rows)


# ============================================================ K3 PT 제외 탐색 비교(2026-11-19 CJ 승인, 주 기준 채택 아님)
# 재검출 없이 기존 l2status 결과(박동 수 차이·오류·재시도 결과)만 읽어 다시 계산한다. 임계값(5%)·K1·조합 규칙은 그대로다.
# K3-original = DF·LT·PT 모두 <= 5%(기존 K3와 같아야 함, 재현 검사), K3-noPT = DF·LT만 판정, PT는 기록만.
# 오류: 판정에 쓰는 검출기(NK + dets)의 오류만 판정 불가로 본다. 재시도 변형은 재시도로 해결된 오류를 빼고 본다.
K3_ORIG_DETS = ("DF", "LT", "PT")
K3_NOPT_DETS = ("DF", "LT")


def k3_status_from(count_diff, err, n_nk, dets):
    """기존 결과 값으로 K3 상태. 입력: 검출기별 수 차이 dict, 검출기별 오류 문자열 dict, NK 박동 수, 판정 검출기.
    dets에 없는 검출기의 값·오류는 쓰지 않는다. 출력: pass / fail / undetermined."""
    if any(err.get(k) for k in ("NK",) + tuple(dets)):
        return "undetermined"
    ok = n_nk > 0 and all(np.isfinite(count_diff.get(k, np.nan)) and count_diff[k] <= L2C_COUNT_DIFF_MAX for k in dets)
    return "pass" if ok else "fail"


def _row_err(r, var):
    """행의 검출기별 오류(재시도 변형은 재시도로 해결된 오류 제외)."""
    e = {k: (str(r.get(f"err_{k}")) if isinstance(r.get(f"err_{k}"), str) and r.get(f"err_{k}") else "") for k in DETS}
    if var == "retry" and r.get("retry_result") in ("ok", "not_needed"):
        e = {k: "" for k in DETS}
    return e


def run_k3compare(args):
    """환자별 기존 l2status 결과로 K3-original vs K3-noPT 비교. 출력: results/v2/ecg_quality_k3cmp_<tag>/."""
    out = OUT_RESULTS / f"ecg_quality_k3cmp_{args.tag}"
    if out.exists():
        print(f"[!] 출력 폴더가 이미 있음(덮어쓰지 않음): {out}")
        return 1
    if len(args.l2s_tags) != len(args.base_tags):
        print("[!] --l2s-tags와 --base-tags 개수가 다름")
        return 1
    t0 = time.time()
    parts, repro = [], {}
    for lt, bt in zip(args.l2s_tags, args.base_tags):
        L = pd.read_csv(OUT_RESULTS / f"ecg_quality_l2s_{lt}" / "l2s_windows.csv")
        Mm = pd.read_csv(OUT_RESULTS / f"ecg_quality_pilot_{bt}" / "rr_methods.csv")
        patient = json.loads((OUT_RESULTS / f"ecg_quality_pilot_{bt}" / "run_info.json").read_text(encoding="utf-8"))["patient"]
        rows = []
        for r in L.to_dict("records"):
            row = dict(patient=patient, win=r["win"], group=r["group"], base_fail_level=r["base_fail_level"],
                       detector_error=r.get("detector_error") if isinstance(r.get("detector_error"), str) else "",
                       retry_result=r.get("retry_result"), retry_trim_s=r.get("retry_trim_s"))
            for var in ("none", "retry"):
                if not isinstance(r.get(f"{var}_K1"), str):   # L0 제외
                    for k in ("K3orig", "K3noPT", "K1K3orig", "K1K3noPT"):
                        row[f"{var}_{k}"] = "L0skip"
                    row[f"{var}_K1"] = row[f"{var}_K3_stored"] = row[f"{var}_K1K3_stored"] = "L0skip"
                    continue
                cd = {k: r.get(f"{var}_count_diff_{k}") for k in ("DF", "LT", "PT")}
                cd = {k: (float(x) if x is not None and x == x else np.nan) for k, x in cd.items()}
                err = _row_err(r, var)
                n_nk = r.get(f"{var}_n_NK") if r.get(f"{var}_n_NK") == r.get(f"{var}_n_NK") else 0
                row[f"{var}_K1"] = r[f"{var}_K1"]
                row[f"{var}_K3_stored"], row[f"{var}_K1K3_stored"] = r[f"{var}_K3"], r[f"{var}_K1K3"]
                row[f"{var}_K3orig"] = k3_status_from(cd, err, n_nk, K3_ORIG_DETS)
                row[f"{var}_K3noPT"] = k3_status_from(cd, err, n_nk, K3_NOPT_DETS)
                row[f"{var}_K1K3orig"] = combine_status(r[f"{var}_K1"], row[f"{var}_K3orig"])
                row[f"{var}_K1K3noPT"] = combine_status(r[f"{var}_K1"], row[f"{var}_K3noPT"])
            for k in ("NK", "DF", "LT", "PT"):
                row[f"n_{k}"] = r.get(f"retry_n_{k}")
            for k in ("DF", "LT", "PT"):
                row[f"count_diff_{k}"] = r.get(f"retry_count_diff_{k}")
            row["k1_seg_pass"] = r.get("retry_k1_seg_pass")
            rows.append(row)
        X = pd.DataFrame(rows)
        # RR·HRV(기존 run 값, 바꾸지 않음)
        for m in METHODS:
            mm = Mm[Mm["method"] == m].set_index("win")
            col = "changed_frac" if m.startswith("M3") else "excl_frac"
            X[f"{m}_{col}"] = X["win"].map(mm[col])
            for f in ("MeanNN", "SDNN", "RMSSD"):
                X[f"{m}_{f}_ok"] = X["win"].map(mm[f"{f}_ok"])
            X[f"{m}_RMSSD"] = X["win"].map(mm["RMSSD"])
        X["MeanNN_M0"] = X["win"].map(Mm[Mm["method"] == "M0_range"].set_index("win")["MeanNN"])
        # 재현 검사: K3-original, K1K3-original이 저장된 값과 같아야 한다
        repro[patient] = {f"{var}_{k}": int((X[f"{var}_{k}orig"] != X[f"{var}_{k}_stored"]).sum())
                          for var in ("none", "retry") for k in ("K3", "K1K3")}
        parts.append(X)
    X = pd.concat(parts, ignore_index=True)
    X["changed_K3"] = X["retry_K3orig"] != X["retry_K3noPT"]
    X["changed_K1K3"] = X["retry_K1K3orig"] != X["retry_K1K3noPT"]
    rows = []
    for (p, g), x in X.groupby(["patient", "group"]):
        for var in ("none", "retry"):
            for k in ("K3orig", "K3noPT", "K1K3orig", "K1K3noPT"):
                vc = x[f"{var}_{k}"].value_counts()
                rows.append(dict(patient=p, group=g, variant=var, rule=k, n_windows=len(x), n_events=len(x) if g == "pos" else 0,
                                 pass_=int(vc.get("pass", 0)), fail=int(vc.get("fail", 0)), undetermined=int(vc.get("undetermined", 0)),
                                 L0skip=int(vc.get("L0skip", 0))))
    S = pd.DataFrame(rows)
    C = X[X["changed_K3"] | X["changed_K1K3"]]
    out.mkdir(parents=True)
    X.to_csv(out / "k3cmp_windows.csv", index=False, encoding="utf-8")
    S.to_csv(out / "k3cmp_summary.csv", index=False, encoding="utf-8")
    C.to_csv(out / "k3cmp_changed.csv", index=False, encoding="utf-8")
    info = dict(tag=args.tag, l2s_tags=args.l2s_tags, base_tags=args.base_tags, repro_mismatch=repro, n_windows=len(X),
                n_changed_K3=int(X["changed_K3"].sum()), n_changed_K1K3=int(X["changed_K1K3"].sum()),
                count_diff_max=L2C_COUNT_DIFF_MAX, dets_orig=K3_ORIG_DETS, dets_noPT=K3_NOPT_DETS, seconds=round(time.time() - t0, 1),
                note="탐색 비교. K3-noPT는 주 기준 아님. 통과 증가는 품질 확인이 아님. 두 환자 결과를 보고 만든 후보라 독립 검증 필요")
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (out / "report.md").write_text("\n".join([f"# K3 PT 제외 탐색 비교 {args.tag}", "", f"- 재현 검사(저장값과 다른 창 수): {repro}",
                                              f"- K3 바뀐 창 {info['n_changed_K3']}, K1K3 바뀐 창 {info['n_changed_K1K3']}", "",
                                              "## 요약", "", md(S, False), ""]), encoding="utf-8")
    print(f"완료: 창 {len(X)}개, 재현 차이 {repro}, K3 변경 {info['n_changed_K3']}, K1K3 변경 {info['n_changed_K1K3']} | {out}")
    return 0


# ============================================================ 진단(기록만, 판정에 쓰지 않음, 2026-11-19 CJ 승인 D1NAMO 파일럿 6장 A·B)
# A. K1 검출기 불일치: 10초 조각별 DF·LT·NK 박동 수, DF 0개·LT 0개 조각 수, 조각별 어긋난 박동 수(K1과 같은 짝짓기).
#    LT 오류는 l2status 재시도와 같은 규칙(오류 검출기만 끝 1초 -> 2초 제거)으로 다시 검출한다.
# B. 포화 의심(실데이터 전에 고정, 새 판정 기준 아님): 창(맥락 제외)의 최댓값·최솟값 각각에서
#    같은 값 연속 >= DIAG_SAT_RUN 샘플 구간 수를 세고, 그 수 >= DIAG_SAT_MIN_RUNS이면 sat_suspect_max/min = True(표시만).
#    0·4095는 L0가 이미 보므로 여기서는 값과 상관없이 창의 극값을 본다. 극값 값·빈도·최장 연속을 함께 기록한다.
DIAG_SAT_RUN = 5          # 20 ms
DIAG_SAT_MIN_RUNS = 3


def extreme_runs(x, val, min_len):
    """x에서 값 == val인 연속 구간 중 길이 >= min_len인 구간 수와 최장 길이."""
    m = np.concatenate([[False], x == val, [False]])
    d = np.diff(m.astype(int))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    lens = ends - starts
    return int((lens >= min_len).sum()), int(lens.max()) if len(lens) else 0


def saturation_diag(v):
    """창 신호의 극값 진단. 출력: dict(극값, 극값 샘플 수, 최장 연속, 긴 연속 수, 포화 의심 표시)."""
    out = {}
    for name, val in (("max", float(np.max(v))), ("min", float(np.min(v)))):
        n_runs, longest = extreme_runs(v, val, DIAG_SAT_RUN)
        out.update({f"sat_{name}_value": val, f"sat_{name}_n_samples": int((v == val).sum()), f"sat_{name}_longest_run": longest,
                    f"sat_{name}_n_runs_ge{DIAG_SAT_RUN}": n_runs, f"sat_suspect_{name}": n_runs >= DIAG_SAT_MIN_RUNS})
    return out


def detect_with_retry(v, fault=None):
    """detect_all + l2status와 같은 LT 등 오류 재시도. 출력: (검출기별 위치, 오류 dict, 사용한 끝 샘플, 재시도 기록)."""
    pk, err = detect_all(v, fault)
    bad = [k for k, e in err.items() if e]
    if not bad:
        return pk, err, len(v), "not_needed"
    for trim in L2S_RETRY_TRIM_S:
        end = len(v) - trim * FS
        sub, e2 = detect_all(v[:end], fault)
        pk2, err2 = dict(pk), dict(err)
        for k in bad:
            pk2[k], err2[k] = sub[k], e2[k]
        if not any(err2[k] for k in bad):
            return pk2, err2, end, f"ok_trim{trim}s"
    return pk2, err2, end, "still_error"


def k1_seg_diag(pk, err, ctx_n, end_n):
    """10초 조각별 DF·LT·NK 수와 어긋남. 출력: (창 요약 dict, 조각 DataFrame)."""
    seg_n = PILOT_SEG_S * FS
    n_seg = int(np.ceil((end_n - ctx_n) / seg_n))
    w = {k: x[(x >= ctx_n) & (x < end_n)] for k, x in pk.items()}
    cnt = lambda x: np.bincount(np.clip((x - ctx_n) // seg_n, 0, n_seg - 1), minlength=n_seg) if len(x) else np.zeros(n_seg, int)  # noqa: E731
    seg = pd.DataFrame({"seg": range(n_seg), "n_DF": cnt(w["DF"]), "n_LT": cnt(w["LT"]), "n_NK": cnt(w["NK"])})
    if err.get("DF") or err.get("LT"):
        seg["n_mis"] = np.nan
    else:
        _, _, ua, ub = bsqi(w["DF"], w["LT"], int(L2C_TOL_V1_MS * FS / 1000))
        _, mis = seg_mismatch_pass(ua, ub, seg["n_DF"].to_numpy(), seg["n_LT"].to_numpy(), ctx_n, n_seg, seg_n)
        seg["n_mis"] = mis
    seg["k1_seg_ok"] = (seg["n_mis"] <= L2C_SEG_MIS_MAX) & ((seg["n_DF"] + seg["n_LT"]) > 0)
    out = dict(diag_n_seg=n_seg, diag_n_seg_df0=int((seg["n_DF"] == 0).sum()), diag_n_seg_lt0=int((seg["n_LT"] == 0).sum()),
               diag_n_seg_nk0=int((seg["n_NK"] == 0).sum()), diag_n_seg_df0_lt_pos=int(((seg["n_DF"] == 0) & (seg["n_LT"] > 0)).sum()),
               diag_n_seg_mis_gt1=int((seg["n_mis"] > L2C_SEG_MIS_MAX).sum()) if seg["n_mis"].notna().all() else np.nan,
               diag_n_DF=len(w["DF"]), diag_n_LT=len(w["LT"]), diag_n_NK=len(w["NK"]), diag_k1_seg_pass=int(seg["k1_seg_ok"].sum()))
    return out, seg


def run_diag(args):
    """기존 run 창으로 진단 A·B(기록만). 출력: results/v2/ecg_quality_diag_<tag>/."""
    base = OUT_RESULTS / f"ecg_quality_pilot_{args.base_tag}"
    out = OUT_RESULTS / f"ecg_quality_diag_{args.tag}"
    if out.exists():
        print(f"[!] 출력 폴더가 이미 있음(덮어쓰지 않음): {out}")
        return 1
    t0 = time.time()
    W = pd.read_csv(base / "windows.csv")
    _ri = json.loads((base / "run_info.json").read_text(encoding="utf-8"))
    patient, dataset = _ri["patient"], _ri.get("dataset", "physiocgm")
    sessions = load_sessions(patient, dataset).set_index("session")
    rows, segs, fails = [], [], []
    for r in W.itertuples():
        row = dict(win=r.win, group=r.group, t_start=r.t_start, base_fail_level=r.fail_level)
        if str(r.l0_ok) == "True" and isinstance(r.session, str):
            try:
                sess = sessions.loc[r.session]
                w0, w1 = pd.Timestamp(r.t_start), pd.Timestamp(r.t_end)
                t, v, _ = read_segment(sess, max(w0 - pd.Timedelta(seconds=CONTEXT_S), sess["first"]), w1)
                c = int((t < w0.value).sum())
                row.update(saturation_diag(v[c:]))
                pk, err, end, rtry = detect_with_retry(v)
                row.update({f"diag_err_{k}": e for k, e in err.items()}, diag_retry=rtry)
                o, sg = k1_seg_diag(pk, err, c, end)
                row.update(o)
                segs.append(sg.assign(win=r.win, group=r.group))
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
                fails.append(dict(win=r.win, error=row["error"]))
        else:
            row["l0_skip"] = True
            row["l0_reason"] = getattr(r, "l0_reason", "")
        rows.append(row)
    D = pd.DataFrame(rows)
    out.mkdir(parents=True)
    D.to_csv(out / "diag_windows.csv", index=False, encoding="utf-8")
    (pd.concat(segs, ignore_index=True) if segs else pd.DataFrame()).to_csv(out / "diag_segments.csv", index=False, encoding="utf-8")
    info = dict(tag=args.tag, base_tag=args.base_tag, dataset=dataset, patient=patient, n_windows=len(D), fails=fails,
                constants=dict(DIAG_SAT_RUN=DIAG_SAT_RUN, DIAG_SAT_MIN_RUNS=DIAG_SAT_MIN_RUNS, L2S_RETRY_TRIM_S=L2S_RETRY_TRIM_S),
                seconds=round(time.time() - t0, 1), note="진단 기록만. 판정 기준 아님. 포화 의심은 표시이며 확정 아님")
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"완료: 창 {len(D)}개, 실패 {len(fails)}건, {info['seconds']}초 | {out}")
    return 0


# ============================================================ 검출기 불일치 원인 진단(2026-11-19 CJ 승인, 기록만, 판정·검출기 변경 없음)
# 실험 A: 쌍 DF-LT(기존 K1), NK-LT, NK-DF를 K1과 같은 규칙(±150 ms, 원시 위치, 보정 없음, 조각 N_mis <= 1, 박동 0개 아님)으로 조각별 계산.
#   기존 K1은 위치 보정을 하지 않는다(보정은 K4 탐색에만 썼고 K4는 제외됨). 그래서 세 쌍 모두 보정 없이 계산하고 원시 위치 차이를 따로 기록한다.
# 실험 B: DF 재시작 = 창 시작부터 60초 단위로 잘라 각 조각을 맥락 없이 새로 정제·검출(ecg_clean hamilton2002 -> ecg_peaks hamilton2002).
#   재시작 첫 10초 조각(각 60초 조각의 시작)은 필터·내부 상태 초기화 영향이 있을 수 있어 경계 조각으로 표시한다.
# 내부 임계값 추적: NeuroKit2 0.2.13 _ecg_findpeaks_hamilton을 그대로 옮긴 복제(라이브러리 수정 없음). 실행마다 라이브러리 출력과 같은지 확인한다.
# 고착 의심 조각(실데이터 전에 고정, 진단 표시만): 연속 분석 DF 0개 AND NK 박동 > 0 AND (NK 박동 근처 ma 최댓값의 중앙값 < 그 조각 임계값 중앙값).
#   NK 박동 근처 = [피크 - 10, 피크 + 40] 샘플(DF ma는 인과 필터라 늦게 나타남).
DET_PAIRS = (("DF", "LT"), ("NK", "LT"), ("NK", "DF"))
DF_RESTART_S = 60
HAM_BEAT_WIN = (-10, 40)


def hamilton_trace(signal, sampling_rate=FS):
    """NeuroKit2 0.2.13 Hamilton 검출 복제 + 내부 상태 기록. 출력: (QRS 위치, 극대점 표[위치, ma, 판단 전 임계값, 채택, 신호 평균, 잡음 평균], ma)."""
    from bisect import insort
    from collections import deque
    diff = np.abs(np.diff(signal))
    b = np.ones(int(0.08 * sampling_rate))
    b = b / int(0.08 * sampling_rate)
    ma = sps.lfilter(b, [1], diff)
    ma[0: len(b) * 2] = 0
    n_pks, s_pks, RR = deque([], maxlen=8), deque([], maxlen=8), deque([], maxlen=8)
    n_pks_ave = s_pks_ave = RR_ave = th = 0.0
    QRS, idx, peaks, tr = [0], [], [], []
    for i in range(1, len(ma) - 1):
        if ma[i - 1] < ma[i] and ma[i + 1] < ma[i]:
            peak = i
            peaks.append(peak)
            th_before, acc = th, False
            if ma[peak] > th and (peak - QRS[-1]) > 0.3 * sampling_rate:
                QRS.append(peak)
                idx.append(peak)
                s_pks.append(ma[peak])
                s_pks_ave = np.mean(s_pks)
                acc = True
                if RR_ave != 0.0 and QRS[-1] - QRS[-2] > 1.5 * RR_ave:
                    missed_peaks = peaks[idx[-2] + 1: idx[-1]]
                    added = False
                    for mp in missed_peaks:
                        if mp - peaks[idx[-2]] > int(0.36 * sampling_rate) and ma[mp] > 0.5 * th:
                            insort(QRS, mp)
                            added = True
                            break
                    if added:   # 라이브러리처럼 continue(임계값 갱신 없이)
                        tr.append((peak, ma[peak], th_before, acc, s_pks_ave, n_pks_ave))
                        continue
                if len(QRS) > 2:
                    RR.append(QRS[-1] - QRS[-2])
                    RR_ave = int(np.mean(RR))
            else:
                n_pks.append(ma[peak])
                n_pks_ave = np.mean(n_pks)
            th = n_pks_ave + 0.45 * (s_pks_ave - n_pks_ave)
            tr.append((peak, ma[peak], th_before, acc, s_pks_ave, n_pks_ave))
    QRS.pop(0)
    return np.array(QRS, dtype="int64"), np.array(tr, dtype=float).reshape(-1, 6), ma


def pair_seg_stats(a, b, ctx_n, end_n):
    """두 검출기 위치로 K1과 같은 조각 규칙 계산(원시 위치). 출력: (조각별 n_mis·ok 배열, 원시 위치 차이(b - a, ms) 배열)."""
    seg_n = PILOT_SEG_S * FS
    n_seg = int(np.ceil((end_n - ctx_n) / seg_n))
    a = a[(a >= ctx_n) & (a < end_n)]
    b = b[(b >= ctx_n) & (b < end_n)]
    cnt = lambda x: np.bincount(np.clip((x - ctx_n) // seg_n, 0, n_seg - 1), minlength=n_seg) if len(x) else np.zeros(n_seg, int)  # noqa: E731
    _, p, ua, ub = bsqi(a, b, int(L2C_TOL_V1_MS * FS / 1000))
    _, mis = seg_mismatch_pass(ua, ub, cnt(a), cnt(b), ctx_n, n_seg, seg_n)
    ok = (mis <= L2C_SEG_MIS_MAX) & ((cnt(a) + cnt(b)) > 0)
    lag = (p[:, 1] - p[:, 0]) * 1000 / FS if len(p) else np.array([])
    return mis, ok, lag


def df_restart(v, ctx_n, end_n, chunk_s=DF_RESTART_S):
    """창 시작부터 chunk_s초 단위로 DF를 맥락 없이 새로 실행. 출력: 전체 신호 기준 위치(오류 조각은 건너뛰고 기록)."""
    out, errs = [], []
    for k0 in range(ctx_n, end_n, chunk_s * FS):
        ch = v[k0:min(k0 + chunk_s * FS, end_n)]
        try:
            c = nk.ecg_clean(ch, sampling_rate=FS, method="hamilton2002")
            p = np.asarray(nk.ecg_peaks(c, sampling_rate=FS, method="hamilton2002")[1]["ECG_R_Peaks"], dtype="int64")
            out.append(p + k0)
        except Exception as e:
            errs.append(f"{k0}:{type(e).__name__}")
    return (np.concatenate(out) if out else np.array([], "int64")), errs


def detdiag_window(v, ctx_n, fault=None):
    """한 창의 실험 A·B 진단. 출력: (창 요약 dict, 조각 DataFrame)."""
    pk, err, end, rtry = detect_with_retry(v, fault)
    seg_n = PILOT_SEG_S * FS
    n_seg = int(np.ceil((end - ctx_n) / seg_n))
    w = {k: x[(x >= ctx_n) & (x < end)] for k, x in pk.items()}
    cnt = lambda x: np.bincount(np.clip((x - ctx_n) // seg_n, 0, n_seg - 1), minlength=n_seg) if len(x) else np.zeros(n_seg, int)  # noqa: E731
    seg = pd.DataFrame({"seg": range(n_seg), **{f"n_{k}": cnt(w[k]) for k in ("NK", "DF", "LT")}})
    out = dict(retry=rtry, **{f"err_{k}": e for k, e in err.items()})
    for a, b in DET_PAIRS:
        nm = f"{a}_{b}"
        if err.get(a) or err.get(b):
            seg[f"mis_{nm}"], seg[f"ok_{nm}"] = np.nan, np.nan
            out.update({f"pass_{nm}": np.nan, f"lag_med_{nm}": np.nan, f"lag_iqr_{nm}": np.nan, f"n_pair_{nm}": np.nan})
            continue
        mis, ok, lag = pair_seg_stats(pk[a], pk[b], ctx_n, end)
        seg[f"mis_{nm}"], seg[f"ok_{nm}"] = mis, ok
        out.update({f"pass_{nm}": int(ok.sum()), f"n_pair_{nm}": len(lag),
                    f"lag_med_{nm}": float(np.median(lag)) if len(lag) else np.nan,
                    f"lag_iqr_{nm}": float(np.subtract(*np.percentile(lag, [75, 25]))) if len(lag) else np.nan})
    # 실험 B: 재시작
    rs, rs_err = df_restart(v, ctx_n, end)
    seg["n_DF_restart"] = cnt(rs[(rs >= ctx_n) & (rs < end)])
    seg["restart_boundary"] = (seg["seg"] * PILOT_SEG_S) % DF_RESTART_S == 0
    if not (err.get("NK") or err.get("LT")):
        mis_r, ok_r, _ = pair_seg_stats(rs, pk["LT"], ctx_n, end)
        seg["ok_DFrestart_LT"] = ok_r
    out["restart_errors"] = ";".join(rs_err)
    # 내부 임계값 추적(연속 분석과 같은 입력: 맥락 포함 전체 신호의 hamilton 정제)
    c = nk.ecg_clean(v, sampling_rate=FS, method="hamilton2002")
    q, tr, ma = hamilton_trace(c)
    out["ham_replica_equal"] = bool(np.array_equal(q, pk["DF"])) if not err.get("DF") else np.nan
    lm_seg = (tr[:, 0].astype("int64") - ctx_n) // seg_n if len(tr) else np.array([], "int64")
    th_med, beat_med, n_lm, n_acc = [], [], [], []
    for k in range(n_seg):
        m = lm_seg == k
        th_med.append(float(np.median(tr[m, 2])) if m.any() else np.nan)
        n_lm.append(int(m.sum()))
        n_acc.append(int(tr[m, 3].sum()) if m.any() else 0)
        nkp = w["NK"][(w["NK"] - ctx_n) // seg_n == k]
        bm = [ma[max(p + HAM_BEAT_WIN[0], 0): min(p + HAM_BEAT_WIN[1], len(ma))].max() for p in nkp if p + HAM_BEAT_WIN[0] < len(ma)]
        beat_med.append(float(np.median(bm)) if bm else np.nan)
    seg["ham_th_med"], seg["ham_beat_ma_med"], seg["ham_n_localmax"], seg["ham_n_accept"] = th_med, beat_med, n_lm, n_acc
    seg["ham_beat_over_th"] = seg["ham_beat_ma_med"] / seg["ham_th_med"]
    seg["lock_suspect"] = (seg["n_DF"] == 0) & (seg["n_NK"] > 0) & (seg["ham_beat_ma_med"] < seg["ham_th_med"])
    out.update(n_seg=n_seg, n_seg_df0=int((seg["n_DF"] == 0).sum()), n_seg_df0_restart=int((seg["n_DF_restart"] == 0).sum()),
               n_seg_lock_suspect=int(seg["lock_suspect"].sum()), n_seg_nk0=int((seg["n_NK"] == 0).sum()), n_seg_lt0=int((seg["n_LT"] == 0).sum()))
    return out, seg


def run_detdiag(args):
    """기존 run 창으로 실험 A·B 진단(기록만). 출력: results/v2/ecg_quality_detdiag_<tag>/."""
    base = OUT_RESULTS / f"ecg_quality_pilot_{args.base_tag}"
    out = OUT_RESULTS / f"ecg_quality_detdiag_{args.tag}"
    if out.exists():
        print(f"[!] 출력 폴더가 이미 있음(덮어쓰지 않음): {out}")
        return 1
    t0 = time.time()
    W = pd.read_csv(base / "windows.csv")
    _ri = json.loads((base / "run_info.json").read_text(encoding="utf-8"))
    patient, dataset = _ri["patient"], _ri.get("dataset", "physiocgm")
    sessions = load_sessions(patient, dataset).set_index("session")
    rows, segs, fails = [], [], []
    for r in W.itertuples():
        row = dict(win=r.win, group=r.group, t_start=r.t_start, base_fail_level=r.fail_level)
        if str(r.l0_ok) == "True" and isinstance(r.session, str):
            try:
                sess = sessions.loc[r.session]
                w0, w1 = pd.Timestamp(r.t_start), pd.Timestamp(r.t_end)
                t, v, _ = read_segment(sess, max(w0 - pd.Timedelta(seconds=CONTEXT_S), sess["first"]), w1)
                o, sg = detdiag_window(v, int((t < w0.value).sum()))
                row.update(o)
                segs.append(sg.assign(win=r.win, group=r.group))
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
                fails.append(dict(win=r.win, error=row["error"]))
        else:
            row["l0_skip"] = True
        rows.append(row)
    D = pd.DataFrame(rows)
    chk = {}
    if args.l2s_tag:   # 기존 K1 재현: DF-LT 통과 조각 = l2status 재시도 결과의 k1_seg_pass
        L = pd.read_csv(OUT_RESULTS / f"ecg_quality_l2s_{args.l2s_tag}" / "l2s_windows.csv").set_index("win")
        a, b = D.set_index("win")["pass_DF_LT"], L["retry_k1_seg_pass"]
        chk["k1_seg_pass_mismatch"] = int((a.fillna(-1) != b.reindex(a.index).fillna(-1)).sum())
    chk["ham_replica_not_equal"] = int((D.get("ham_replica_equal") == False).sum())  # noqa: E712
    out.mkdir(parents=True)
    D.to_csv(out / "detdiag_windows.csv", index=False, encoding="utf-8")
    (pd.concat(segs, ignore_index=True) if segs else pd.DataFrame()).to_csv(out / "detdiag_segments.csv", index=False, encoding="utf-8")
    info = dict(tag=args.tag, base_tag=args.base_tag, l2s_tag=args.l2s_tag, dataset=dataset, patient=patient, n_windows=len(D), fails=fails,
                checks=chk, pairs=DET_PAIRS, df_restart_s=DF_RESTART_S, ham_beat_win=HAM_BEAT_WIN, neurokit2=nk.__version__,
                seconds=round(time.time() - t0, 1), note="진단 기록만. 판정·검출기 변경 없음. 위치 보정 없음(원시). 재시작 회복은 고착 증명이 아님")
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"완료: 창 {len(D)}개, 실패 {len(fails)}건, 검사 {chk}, {info['seconds']}초 | {out}")
    return 0


# ============================================================ 박동 모양·추가 박동·위치 차이 진단(2026-11-20 CJ 승인 진단 1·2, 기록만)
# 탐색 진단이다. 검출기 정확도·T파 오검출 여부를 판정하지 않고, K1·K3·검출기 설정·RR 정제·라벨을 바꾸지 않는다. 파형 그림은 만들지 않는다.
# 검출: detect_with_retry(detdiag와 같은 검출기·재시도). 모양 지표는 NK 정제 신호(ecg_clean neurokit, NK 검출 입력과 같음)에서 계산한다.
# 진단 1(박동 모양·추가 박동):
#   공통 박동 = NK–LT ±150 ms 짝(K1과 같은 허용 거리). 공통 박동의 NK 위치 ±60 ms에서 양의 최대 pos, 음의 최대 neg(절댓값),
#   QRS 관련 진폭 ptp = pos + neg(원시 단위), 극성 지수 = (pos - neg) / (pos + neg)(+1 = 위쪽 편향 우세, -1 = 아래쪽 우세).
#   검출 위치 부호 = 각 검출기 위치의 정제 신호 값 > 0 비율(어느 편향을 잡는지의 기록, 정답 아님).
#   추가 박동 = 상대 검출기와 짝이 없는 박동(NK 기준 LT 대비, LT 기준 NK 대비). 각 추가 박동의 직전 공통 박동부터의 시간(ms)과
#   창의 공통 박동 RR 중앙값에 대한 비. 비 구간은 실행 전 고정: [0, 0.3), [0.3, 0.7), [0.7, 1.3), >= 1.3.
#   0.3~0.7은 "RR 중간쯤"이라는 위치 기록일 뿐 T파라는 뜻이 아니다. 추가 박동 진폭 비 = 그 위치 ptp / 창 공통 박동 ptp 중앙값.
# 진단 2(위치 차이 분해): 쌍 DF–LT, NK–DF, NK–LT(참고)의 ±150 ms 짝 위치 차이(b - a, ms, detdiag와 같은 부호)를
#   창 중앙값(일정한 지연)과 박동별 편차(차이 - 창 중앙값)로 나눈다. 편차 지표: IQR, MAD, |편차| > 20·40 ms 비율.
#   좋은 창(실행 전 고정) = l2status 재시도 K1&K3 pass AND base M0 통과. K1이 DF–LT 일치를 조건으로 하므로 이 선택은 일치 쪽으로 치우친다(기록).
MORPH_HALF_MS = 60
MORPH_RATIO_BINS = (0.0, 0.3, 0.7, 1.3, np.inf)
MORPH_DEV_MS = (20, 40)
MORPH_PAIRS = (("DF", "LT"), ("NK", "DF"), ("NK", "LT"))


def qrs_shape(c, pos_n, half_n):
    """정제 신호 c의 위치 pos_n 주변 ±half_n 샘플 모양. 출력: dict(pos, neg, ptp, pol, signed) 배열(위치 수 길이)."""
    pos_n = np.asarray(pos_n, "int64")
    P, N, S = [], [], []
    for p in pos_n:
        s = c[max(p - half_n, 0): min(p + half_n + 1, len(c))]
        P.append(max(float(s.max()), 0.0) if len(s) else np.nan)
        N.append(max(-float(s.min()), 0.0) if len(s) else np.nan)
        S.append(float(c[p]) if 0 <= p < len(c) else np.nan)
    P, N = np.array(P, float), np.array(N, float)
    ptp = P + N
    with np.errstate(invalid="ignore", divide="ignore"):
        pol = np.where(ptp > 0, (P - N) / ptp, np.nan)
    return dict(pos=P, neg=N, ptp=ptp, pol=pol, signed=np.array(S, float))


def extra_beat_stats(a, b, tol_n):
    """a 중 b와 짝 없는 박동(추가 박동)의 직전 공통 박동(a 위치)부터 시간. 출력: (추가 위치, 직전 공통부터 샘플, 공통 RR 중앙값 샘플, 공통 a 위치)."""
    p, ua, _ = match_pairs(a, b, tol_n)
    common = p[:, 0] if len(p) else np.array([], "int64")
    rr_ref = float(np.median(np.diff(common))) if len(common) > 2 else np.nan
    k = np.searchsorted(common, ua) - 1
    since = np.where(k >= 0, ua - common[np.clip(k, 0, None)] if len(common) else np.nan, np.nan).astype(float) if len(ua) else np.array([], float)
    return ua, since, rr_ref, common


def lag_components(lag_ms):
    """위치 차이 배열(ms)을 일정한 지연(중앙값)과 박동별 편차로 나눈다. 출력: dict."""
    lag_ms = np.asarray(lag_ms, float)
    if len(lag_ms) == 0:
        return dict(n=0, med=np.nan, iqr=np.nan, dev_iqr=np.nan, dev_mad=np.nan, **{f"frac_dev_gt{t}": np.nan for t in MORPH_DEV_MS})
    med = float(np.median(lag_ms))
    dev = lag_ms - med
    return dict(n=len(lag_ms), med=med, iqr=float(np.subtract(*np.percentile(lag_ms, [75, 25]))),
                dev_iqr=float(np.subtract(*np.percentile(dev, [75, 25]))), dev_mad=float(np.median(np.abs(dev))),
                **{f"frac_dev_gt{t}": float((np.abs(dev) > t).mean()) for t in MORPH_DEV_MS})


def morph_window(v, ctx_n, fault=None):
    """한 창의 진단 1·2. 출력: (창 요약 dict, 추가 박동 DataFrame, 짝 위치 차이 DataFrame)."""
    pk, err, end, rtry = detect_with_retry(v, fault)
    w = {k: x[(x >= ctx_n) & (x < end)] for k, x in pk.items()}
    tol = int(L2C_TOL_V1_MS * FS / 1000)
    half = int(round(MORPH_HALF_MS * FS / 1000))
    c = nk.ecg_clean(v, sampling_rate=FS, method="neurokit")
    out = dict(retry=rtry, **{f"err_{k}": e for k, e in err.items()}, **{f"n_{k}": len(x) for k, x in w.items()})
    for k in ("DF", "LT", "PT"):
        out[f"ratio_NK_{k}"] = len(w["NK"]) / len(w[k]) if len(w[k]) else np.nan
    for k, x in w.items():
        out[f"signed_pos_frac_{k}"] = float((qrs_shape(c, x, 0)["signed"] > 0).mean()) if len(x) and not err.get(k) else np.nan
    extras, lags = [], []
    if not (err.get("NK") or err.get("LT")):
        _, _, rr_ref, common = extra_beat_stats(w["NK"], w["LT"], tol)
        sh = qrs_shape(c, common, half)
        ptp_ref = float(np.nanmedian(sh["ptp"])) if len(common) else np.nan
        out.update(n_common_NK_LT=len(common), rr_common_med_ms=rr_ref * 1000 / FS if np.isfinite(rr_ref) else np.nan,
                   common_ptp_med=ptp_ref, common_pos_med=float(np.nanmedian(sh["pos"])) if len(common) else np.nan,
                   common_neg_med=float(np.nanmedian(sh["neg"])) if len(common) else np.nan,
                   common_pol_med=float(np.nanmedian(sh["pol"])) if len(common) else np.nan,
                   common_pol_neg_frac=float((sh["pol"] < 0).mean()) if len(common) else np.nan)
        for det, other in (("NK", "LT"), ("LT", "NK")):
            ua, since, rr, _ = extra_beat_stats(w[det], w[other], tol)
            se = qrs_shape(c, ua, half)
            ratio = since / rr if np.isfinite(rr) and rr > 0 else np.full(len(ua), np.nan)
            out[f"n_extra_{det}_vs_{other}"] = len(ua)
            for i, (lo, hi) in enumerate(zip(MORPH_RATIO_BINS[:-1], MORPH_RATIO_BINS[1:])):
                out[f"extra_{det}_ratio_bin{i}"] = int(((ratio >= lo) & (ratio < hi)).sum())
            out[f"extra_{det}_ratio_nan"] = int(np.isnan(ratio).sum())
            out[f"extra_{det}_since_med_ms"] = float(np.nanmedian(since) * 1000 / FS) if np.isfinite(since).any() else np.nan
            out[f"extra_{det}_ratio_med"] = float(np.nanmedian(ratio)) if np.isfinite(ratio).any() else np.nan
            out[f"extra_{det}_ptp_rel_med"] = float(np.nanmedian(se["ptp"]) / ptp_ref) if len(ua) and ptp_ref > 0 else np.nan
            extras.append(pd.DataFrame(dict(det=det, vs=other, pos_s=(ua - ctx_n) / FS, since_ms=since * 1000 / FS, ratio_rr=ratio,
                                            ptp=se["ptp"], ptp_rel=se["ptp"] / ptp_ref if ptp_ref > 0 else np.nan, pol=se["pol"], signed=se["signed"])))
    for a, b in MORPH_PAIRS:
        nm = f"{a}_{b}"
        if err.get(a) or err.get(b):
            continue
        p, _, _ = match_pairs(w[a], w[b], tol)
        lag = (p[:, 1] - p[:, 0]) * 1000 / FS if len(p) else np.array([])
        out.update({f"lag_{nm}_{k}": x for k, x in lag_components(lag).items()})
        if len(p):
            lags.append(pd.DataFrame(dict(pair=nm, pos_s=(p[:, 0] - ctx_n) / FS, lag_ms=lag, dev_ms=lag - np.median(lag))))
    return out, (pd.concat(extras, ignore_index=True) if extras else pd.DataFrame()), (pd.concat(lags, ignore_index=True) if lags else pd.DataFrame())


def run_morphdiag(args):
    """기존 run·l2status 창으로 진단 1·2(기록만). 출력: results/v2/ecg_quality_morph_<tag>/."""
    base = OUT_RESULTS / f"ecg_quality_pilot_{args.base_tag}"
    out = OUT_RESULTS / f"ecg_quality_morph_{args.tag}"
    if out.exists():
        print(f"[!] 출력 폴더가 이미 있음(덮어쓰지 않음): {out}")
        return 1
    t0 = time.time()
    W = pd.read_csv(base / "windows.csv")
    L = pd.read_csv(OUT_RESULTS / f"ecg_quality_l2s_{args.l2s_tag}" / "l2s_windows.csv").set_index("win")
    _ri = json.loads((base / "run_info.json").read_text(encoding="utf-8"))
    patient, dataset = _ri["patient"], _ri.get("dataset", "physiocgm")
    sessions = load_sessions(patient, dataset).set_index("session")
    rows, ex, lg, fails = [], [], [], []
    for r in W.itertuples():
        good = bool(r.win in L.index and L.loc[r.win, "retry_K1K3"] == "pass" and bool(L.loc[r.win, "base_pass_M0"]))
        row = dict(win=r.win, group=r.group, t_start=r.t_start, base_fail_level=r.fail_level, good_window=good)
        if str(r.l0_ok) == "True" and isinstance(r.session, str):
            try:
                sess = sessions.loc[r.session]
                w0, w1 = pd.Timestamp(r.t_start), pd.Timestamp(r.t_end)
                t, v, _ = read_segment(sess, max(w0 - pd.Timedelta(seconds=CONTEXT_S), sess["first"]), w1)
                o, e, g = morph_window(v, int((t < w0.value).sum()))
                row.update(o)
                if len(e):
                    ex.append(e.assign(win=r.win, group=r.group))
                if len(g):
                    lg.append(g.assign(win=r.win, group=r.group, good_window=good))
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
                fails.append(dict(win=r.win, error=row["error"]))
        else:
            row["l0_skip"] = True
        rows.append(row)
    D = pd.DataFrame(rows)
    G = pd.concat(lg, ignore_index=True) if lg else pd.DataFrame()
    # 좋은 창 합동 요약(박동 단위, 쌍별): 창 중앙값의 분포(일정한 지연) + 박동별 편차
    summ = []
    for a, b in MORPH_PAIRS:
        nm = f"{a}_{b}"
        for sel, gg in (("good", G[(G["pair"] == nm) & G["good_window"]] if len(G) else G), ("all_l0", G[G["pair"] == nm] if len(G) else G)):
            meds = gg.groupby("win")["lag_ms"].median() if len(gg) else pd.Series(dtype=float)
            dev = gg["dev_ms"].to_numpy(float) if len(gg) else np.array([])
            summ.append(dict(pair=nm, windows=sel, n_win=len(meds), n_beats=len(dev),
                             win_med_median=float(meds.median()) if len(meds) else np.nan,
                             win_med_min=float(meds.min()) if len(meds) else np.nan, win_med_max=float(meds.max()) if len(meds) else np.nan,
                             win_med_iqr=float(np.subtract(*np.percentile(meds, [75, 25]))) if len(meds) else np.nan,
                             dev_iqr=float(np.subtract(*np.percentile(dev, [75, 25]))) if len(dev) else np.nan,
                             dev_mad=float(np.median(np.abs(dev))) if len(dev) else np.nan,
                             **{f"frac_dev_gt{t}": float((np.abs(dev) > t).mean()) if len(dev) else np.nan for t in MORPH_DEV_MS}))
    out.mkdir(parents=True)
    D.to_csv(out / "morph_windows.csv", index=False, encoding="utf-8")
    (pd.concat(ex, ignore_index=True) if ex else pd.DataFrame()).to_csv(out / "morph_extra_beats.csv", index=False, encoding="utf-8")
    G.to_csv(out / "morph_lags.csv", index=False, encoding="utf-8")
    pd.DataFrame(summ).to_csv(out / "morph_lag_summary.csv", index=False, encoding="utf-8")
    info = dict(tag=args.tag, base_tag=args.base_tag, l2s_tag=args.l2s_tag, dataset=dataset, patient=patient, n_windows=len(D),
                n_good_windows=int(D["good_window"].sum()), fails=fails, half_ms=MORPH_HALF_MS, ratio_bins=[str(x) for x in MORPH_RATIO_BINS],
                dev_ms=MORPH_DEV_MS, pairs=MORPH_PAIRS, tol_ms=L2C_TOL_V1_MS, neurokit2=nk.__version__, seconds=round(time.time() - t0, 1),
                note="탐색 진단 기록만. 검출기 정확도·T파 여부 판정 아님. K1·K3·검출기·RR 정제·라벨 변경 없음. 좋은 창 선택은 DF-LT 일치 쪽으로 치우침")
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"완료: 창 {len(D)}개(좋은 창 {info['n_good_windows']}), 실패 {len(fails)}건, {info['seconds']}초 | {out}")
    return 0


# ============================================================ 극성 반전 비교(2026-11-20 CJ 승인, 탐색, 기존 판정에 적용하지 않음)
# 설계(실행 전 고정):
#   조건: orig = 원본 신호, flip = 부호 반전(-v, 맥락 포함 창 전체). 정제 필터가 선형이라 정제 신호도 부호만 바뀐다(selftest 확인).
#     두 조건 모두 같은 검출기(DETS)·같은 재시도(detect_with_retry)·같은 맥락·같은 창 끝·같은 시간 좌표를 쓴다. 검출기 상태는 조건마다 처음부터 새로 실행된다.
#   지표: K1·K3·K1&K3(k_metrics = l2status 재시도와 같은 계산), 세 쌍 조각 통과·위치 차이(pair_seg_stats = detdiag와 같음),
#     DF 0개 조각·고착 의심(detdiag와 같은 규칙, DF 재시작은 생략), 극성 지수·검출 위치 부호(morphdiag와 같은 정의).
#   극성 분류(원본 조건 값만 사용): 공통 박동(NK–LT ±150 ms 짝) 극성 지수 중앙값 < -POLFLIP_T = neg, > +POLFLIP_T = pos, 그 사이 = mixed, 공통 박동 없음 = unknown.
#     이 분류는 NK·LT 검출 위치에 의존한다(NK가 위쪽 편향을 잡는 경향이 있어 치우칠 수 있음, 기록).
#   rule 조건 = neg 창만 flip 값, 나머지는 orig 값(원본 극성만 보고 정하며 결과를 보고 고르지 않는다).
#   M0(RR 범위)은 다시 계산하지 않는다. 반전 결과는 기존 품질 판정에 쓰지 않는다.
POLFLIP_T = 0.2
POLFLIP_CONDS = ("orig", "flip")


def polflip_cond(x, ctx_n, fault=None):
    """한 조건(신호 x)의 지표. 출력: dict(K1·K3, 박동 수, 쌍 통과·위치 차이, DF 0개·고착 의심, 극성)."""
    pk, err, end, rtry = detect_with_retry(x, fault)
    out = dict(retry=rtry, **{f"err_{k}": e for k, e in err.items()})
    out.update(k_metrics(pk, err, ctx_n, end))
    seg_n = PILOT_SEG_S * FS
    n_seg = int(np.ceil((end - ctx_n) / seg_n))
    w = {k: y[(y >= ctx_n) & (y < end)] for k, y in pk.items()}
    cnt = lambda y: np.bincount(np.clip((y - ctx_n) // seg_n, 0, n_seg - 1), minlength=n_seg) if len(y) else np.zeros(n_seg, int)  # noqa: E731
    out["n_seg"] = n_seg
    for a, b in DET_PAIRS:
        nm = f"{a}_{b}"
        if err.get(a) or err.get(b):
            out.update({f"pass_{nm}": np.nan, f"n_pair_{nm}": np.nan, f"lag_med_{nm}": np.nan, f"lag_iqr_{nm}": np.nan})
            continue
        _, ok, lag = pair_seg_stats(pk[a], pk[b], ctx_n, end)
        out.update({f"pass_{nm}": int(ok.sum()), f"n_pair_{nm}": len(lag),
                    f"lag_med_{nm}": float(np.median(lag)) if len(lag) else np.nan,
                    f"lag_iqr_{nm}": float(np.subtract(*np.percentile(lag, [75, 25]))) if len(lag) else np.nan})
    # DF 0개·고착 의심(detdiag_window와 같은 규칙)
    n_df, n_nk = cnt(w["DF"]), cnt(w["NK"])
    c_h = nk.ecg_clean(x, sampling_rate=FS, method="hamilton2002")
    q, tr, ma = hamilton_trace(c_h)
    lm_seg = (tr[:, 0].astype("int64") - ctx_n) // seg_n if len(tr) else np.array([], "int64")
    lock = []
    for k in range(n_seg):
        m = lm_seg == k
        th = float(np.median(tr[m, 2])) if m.any() else np.nan
        nkp = w["NK"][(w["NK"] - ctx_n) // seg_n == k]
        bm = [ma[max(p + HAM_BEAT_WIN[0], 0): min(p + HAM_BEAT_WIN[1], len(ma))].max() for p in nkp if p + HAM_BEAT_WIN[0] < len(ma)]
        bmed = float(np.median(bm)) if bm else np.nan
        lock.append(bool(n_df[k] == 0 and n_nk[k] > 0 and bmed < th))
    out.update(n_seg_df0=int((n_df == 0).sum()), n_seg_lock_suspect=int(sum(lock)),
               ham_replica_equal=bool(np.array_equal(q, pk["DF"])) if not err.get("DF") else np.nan)
    # 극성(morphdiag와 같은 정의)
    c = nk.ecg_clean(x, sampling_rate=FS, method="neurokit")
    for k, y in w.items():
        out[f"signed_pos_frac_{k}"] = float((qrs_shape(c, y, 0)["signed"] > 0).mean()) if len(y) and not err.get(k) else np.nan
    if not (err.get("NK") or err.get("LT")):
        p, _, _ = match_pairs(w["NK"], w["LT"], int(L2C_TOL_V1_MS * FS / 1000))
        sh = qrs_shape(c, p[:, 0] if len(p) else np.array([], "int64"), int(round(MORPH_HALF_MS * FS / 1000)))
        out["common_pol_med"] = float(np.nanmedian(sh["pol"])) if len(p) else np.nan
        out["common_ptp_med"] = float(np.nanmedian(sh["ptp"])) if len(p) else np.nan
    else:
        out["common_pol_med"] = out["common_ptp_med"] = np.nan
    return out


def polarity_class(pol):
    """원본 극성 지수 중앙값 -> neg/pos/mixed/unknown(POLFLIP_T 고정)."""
    if pol is None or not np.isfinite(pol):
        return "unknown"
    return "neg" if pol < -POLFLIP_T else ("pos" if pol > POLFLIP_T else "mixed")


def polflip_window(v, ctx_n, fault=None):
    """한 창의 orig·flip 지표와 원본 극성 분류. 출력: dict(접두 orig_·flip_, pol_class)."""
    o, f = polflip_cond(v, ctx_n, fault), polflip_cond(-np.asarray(v, float), ctx_n, fault)
    out = {**{f"orig_{k}": x for k, x in o.items()}, **{f"flip_{k}": x for k, x in f.items()}}
    out["pol_class"] = polarity_class(o["common_pol_med"])
    return out


def polflip_summary(D, patient):
    """조건(orig·flip·rule) x 극성 집단 요약. 출력: DataFrame. rule = neg 창만 flip."""
    rows = []
    E = D[D["l0_skip"] != True].copy() if "l0_skip" in D else D.copy()   # noqa: E712
    keys = [c[len("orig_"):] for c in E.columns if c.startswith("orig_")]
    for k in keys:
        E[f"rule_{k}"] = np.where(E["pol_class"] == "neg", E[f"flip_{k}"], E[f"orig_{k}"])
    for grp in ("all", "neg", "mixed", "pos", "unknown"):
        G = E if grp == "all" else E[E["pol_class"] == grp]
        for cond in ("orig", "flip", "rule"):
            r = dict(patient=patient, pol_group=grp, cond=cond, n_win=len(G))
            for kk in ("K1", "K3", "K1K3"):
                s = G[f"{cond}_{kk}"].astype(str) if len(G) else pd.Series(dtype=str)
                r[f"{kk}_pass"], r[f"{kk}_undet"] = int((s == "pass").sum()), int((s == "undetermined").sum())
            n_seg = G[f"{cond}_n_seg"].sum() if len(G) else 0
            for a, b in DET_PAIRS:
                nm = f"{a}_{b}"
                r[f"seg_ok_{nm}"] = float(G[f"{cond}_pass_{nm}"].sum() / n_seg) if n_seg else np.nan
                r[f"win_pass24_{nm}"] = int((G[f"{cond}_pass_{nm}"] >= L2C_SEG_PASS_MIN).sum()) if len(G) else 0
                r[f"lag_iqr_med_{nm}"] = float(G[f"{cond}_lag_iqr_{nm}"].median()) if len(G) else np.nan
                r[f"lag_med_med_{nm}"] = float(G[f"{cond}_lag_med_{nm}"].median()) if len(G) else np.nan
            r["n_seg"] = int(n_seg)
            r["df0"], r["lock"] = int(G[f"{cond}_n_seg_df0"].sum()) if len(G) else 0, int(G[f"{cond}_n_seg_lock_suspect"].sum()) if len(G) else 0
            for d in ("NK", "DF", "LT", "PT"):
                r[f"n_{d}_sum"] = int(G[f"{cond}_n_{d}"].sum()) if len(G) else 0
                r[f"signed_pos_med_{d}"] = float(G[f"{cond}_signed_pos_frac_{d}"].median()) if len(G) else np.nan
            r["pol_med"] = float(G[f"{cond}_common_pol_med"].median()) if len(G) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def run_polflip(args):
    """기존 run 창으로 원본·극성 반전 비교(탐색, 기록만). 출력: results/v2/ecg_quality_polflip_<tag>/."""
    base = OUT_RESULTS / f"ecg_quality_pilot_{args.base_tag}"
    out = OUT_RESULTS / f"ecg_quality_polflip_{args.tag}"
    if out.exists():
        print(f"[!] 출력 폴더가 이미 있음(덮어쓰지 않음): {out}")
        return 1
    t0 = time.time()
    W = pd.read_csv(base / "windows.csv")
    _ri = json.loads((base / "run_info.json").read_text(encoding="utf-8"))
    patient, dataset = _ri["patient"], _ri.get("dataset", "physiocgm")
    sessions = load_sessions(patient, dataset).set_index("session")
    rows, fails = [], []
    for r in W.itertuples():
        row = dict(win=r.win, group=r.group, t_start=r.t_start, base_fail_level=r.fail_level)
        if str(r.l0_ok) == "True" and isinstance(r.session, str):
            try:
                sess = sessions.loc[r.session]
                w0, w1 = pd.Timestamp(r.t_start), pd.Timestamp(r.t_end)
                t, v, _ = read_segment(sess, max(w0 - pd.Timedelta(seconds=CONTEXT_S), sess["first"]), w1)
                row.update(polflip_window(v, int((t < w0.value).sum())))
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
                fails.append(dict(win=r.win, error=row["error"]))
        else:
            row["l0_skip"] = True
        rows.append(row)
    D = pd.DataFrame(rows)
    S = polflip_summary(D, patient)
    out.mkdir(parents=True)
    D.to_csv(out / "polflip_windows.csv", index=False, encoding="utf-8")
    S.to_csv(out / "polflip_summary.csv", index=False, encoding="utf-8")
    info = dict(tag=args.tag, base_tag=args.base_tag, dataset=dataset, patient=patient, n_windows=len(D), fails=fails,
                polflip_t=POLFLIP_T, conds=POLFLIP_CONDS, rule="neg 창만 flip", pairs=DET_PAIRS, neurokit2=nk.__version__,
                pol_class_counts=D["pol_class"].value_counts().to_dict() if "pol_class" in D else {}, seconds=round(time.time() - t0, 1),
                note="탐색 비교. 반전 결과를 기존 품질 판정에 쓰지 않음. K1·K3·검출기·임계값·RR 정제 변경 없음. M0 재계산 없음. 극성 분류는 NK·LT 위치 의존")
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"완료: 창 {len(D)}개, 극성 {info['pol_class_counts']}, 실패 {len(fails)}건, {info['seconds']}초 | {out}")
    return 0


# ============================================================ selftest
# ============================================================ 전체 기록 분석(fullscan, 2026-11-20 CJ 요청: 전체 환자 확대)
# 목적: 세션마다 시계 정각 5분 격자 창(세션 안에 완전히 들어가는 것만, 서로 겹치지 않음)에 기존 파일럿과 같은 계산을 적용한다.
#   창 격자는 파일럿 창(예측 시점 T = 시계 정각 5분, 창 [T - 5분, T))과 같은 격자다. CGM·라벨은 쓰지 않는다(ECG 기록만으로 창을 정함).
# 판정·임계값·검출기·재시도·맥락은 기존 함수 그대로: analyze_window(L1·L2 M0~M3·L3), l0_metrics, first_fail,
#   detect_all + k_metrics(재시도 없는 none), detect_with_retry + k_metrics(재시도 retry = l2status와 같음), pair_seg_stats(detdiag 세 쌍).
# 바뀐 것은 입력 방식뿐: 세션 파일을 청크로 한 번 읽고 시각으로 창을 자른다(파일 반복 읽기를 피함). 4 ms 연속 구간에서는 read_segment와 같은 행.
# 하지 않음: DF 재시작·Hamilton 임계값 추적(진단 전용, 시간 절약), v1 피크 비교, 그림.
# 세션이 겹치는 시각의 창은 세션마다 한 번씩 계산되며, find_session이 고르는 세션이 아닌 쪽은 dup_other_session = True로 표시한다(집계에서 뺀다).
FULL_WIN_S = WIN_MIN * 60
FULL_WORKERS = 6
FULL_READ_CHUNK = 2_000_000
FULL_SEG_COLS = ("seg", "n_NK", "n_DF", "n_LT", "n_PT", "seg_bad", "ok_DF_LT", "ok_NK_LT", "ok_NK_DF")


def full_window_starts(first_ns, last_ns, win_s=FULL_WIN_S):
    """세션 [first, last] 안에 완전히 들어가는 시계 정각 격자 창 시작(ns 배열).
    마지막 샘플 시각이 세션 끝이라 창 끝 - 4 ms <= last면 포함한다(find_session의 '완전히 담음' 조건과 같음)."""
    step = int(win_s) * 10**9
    a = -(-int(first_ns) // step) * step
    s = np.arange(a, int(last_ns) + 1, step, dtype="int64")
    return s[s + step - DT_NS <= last_ns]


def read_session_full(path, bad_time=None):
    """세션 ECG CSV 전체를 청크로 읽는다. 출력: (시각 ns 배열, 값 float 배열). 값 변환 실패는 NaN(read_segment와 같음).
    시각 형식이 깨진 행(예: D1NAMO D02 "07:21:01.y11")은 대체 시각을 만들지 않고 행을 뺀다. 뺀 행 수·예시는 bad_time(list)에 남긴다.
    그 행이 있던 창은 시각 간격 8 ms가 생겨 기존 L0(time_step)에서 탈락한다(판정 기준 변경 없음)."""
    ts, vs = [], []
    for ch in pd.read_csv(path, header=0, names=["Time", "EcgWaveform"], dtype={"Time": str}, encoding="utf-8", chunksize=FULL_READ_CHUNK):
        tt = pd.to_datetime(ch["Time"], format="%d/%m/%Y %H:%M:%S.%f", errors="coerce")
        bad = tt.isna().to_numpy()
        if bad.any() and bad_time is not None:
            bad_time += ch["Time"][bad].astype(str).tolist()
        ts.append(tt[~bad].to_numpy("datetime64[ns]").astype("int64"))
        vs.append(pd.to_numeric(ch["EcgWaveform"], errors="coerce").to_numpy(float)[~bad])
    return np.concatenate(ts), np.concatenate(vs)


def slice_time(t, v, a_ns, b_ns, monotonic):
    """시각 [a, b) 행. 시각이 정렬돼 있으면 이분 탐색, 아니면 마스크(read_segment의 시각 마스크와 같은 결과)."""
    if monotonic:
        i0, i1 = np.searchsorted(t, a_ns, "left"), np.searchsorted(t, b_ns, "left")
        return t[i0:i1], v[i0:i1]
    m = (t >= a_ns) & (t < b_ns)
    return t[m], v[m]


def fullscan_window(t, v, w0_ns, ctx_n, fault=None):
    """맥락 + 창 신호 하나의 전체 기록 분석. 기존 함수만 조합한다.
    출력: (창 dict, 조각 DataFrame[FULL_SEG_COLS]). 창 dict 접두: l1_·l2_(analyze_window), m0_·방법별, none_·retry_(K1·K3), pass_·lag_med_(세 쌍)."""
    from types import SimpleNamespace
    out = {}
    res, segs, mr, _ = analyze_window(t, v, w0_ns, ctx_n)
    out.update(res)
    M = pd.DataFrame([dict(win=0, **x) for x in mr])
    for x in mr:
        out[f"l2_ok_{x['method']}"] = bool(x["l2_ok"])
        out[f"all3_ok_{x['method']}"] = bool(x["MeanNN_ok"] and x["SDNN_ok"] and x["RMSSD_ok"])
        out[f"excl_{x['method']}"] = x["excl_frac"]
    m0 = next((x for x in mr if x["method"] == "M0_range"), {})
    out.update({f"{k}_M0": m0.get(k, np.nan) for k in ("MeanNN", "SDNN", "RMSSD", "nn_time_s", "pair_time_s")})
    out["fail_level"] = first_fail(SimpleNamespace(win=0, error=None, l0_ok=True, l1_ok=res["l1_ok"], l1_reason=res["l1_reason"]), M)
    # K1·K3: 재시도 없는(none)과 재시도(retry). retry는 evaluate_status·detect_with_retry와 같은 규칙
    pk0, err0 = detect_all(v, fault)
    out.update({f"err_{k}": e for k, e in err0.items()})
    out.update({f"none_{k}": x for k, x in k_metrics(pk0, err0, ctx_n, len(v)).items()})
    bad = [k for k, e in err0.items() if e]
    out["detector_error"] = ";".join(bad)
    if bad:
        pk, err, end, rtry = detect_with_retry(v, fault)
    else:
        pk, err, end, rtry = pk0, err0, len(v), "not_needed"
    out.update({f"retry_{k}": x for k, x in k_metrics(pk, err, ctx_n, end).items()})
    out.update(retry=rtry, retry_trim_s=(len(v) - end) / FS, retry_err=";".join(k for k, e in err.items() if e))
    # 세 쌍 조각 일치(detdiag와 같은 규칙, 원시 위치)
    seg_n = PILOT_SEG_S * FS
    n_seg = int(np.ceil((end - ctx_n) / seg_n))
    w = {k: x[(x >= ctx_n) & (x < end)] for k, x in pk.items()}
    cnt = lambda x: np.bincount(np.clip((x - ctx_n) // seg_n, 0, n_seg - 1), minlength=n_seg) if len(x) else np.zeros(n_seg, int)  # noqa: E731
    seg = pd.DataFrame({"seg": range(n_seg), **{f"n_{k}": cnt(w[k]) for k in DETS}})
    bad_seg = segs.set_index("seg")["seg_bad"] if len(segs) else pd.Series(dtype=bool)
    seg["seg_bad"] = seg["seg"].map(bad_seg)
    for a, b in DET_PAIRS:
        nm = f"{a}_{b}"
        if err.get(a) or err.get(b):
            seg[f"ok_{nm}"] = np.nan
            out.update({f"pass_{nm}": np.nan, f"n_pair_{nm}": np.nan, f"lag_med_{nm}": np.nan})
            continue
        _, ok, lag = pair_seg_stats(pk[a], pk[b], ctx_n, end)
        seg[f"ok_{nm}"] = ok
        out.update({f"pass_{nm}": int(ok.sum()), f"n_pair_{nm}": len(lag), f"lag_med_{nm}": float(np.median(lag)) if len(lag) else np.nan})
    out.update(n_seg=n_seg, n_seg_df0=int((seg["n_DF"] == 0).sum()), n_seg_nk0=int((seg["n_NK"] == 0).sum()),
               n_seg_lt0=int((seg["n_LT"] == 0).sum()), n_seg_pt0=int((seg["n_PT"] == 0).sum()))
    out["hrv_candidate"] = bool(out["retry_K1K3"] == "pass" and out["fail_level"] == "pass(M0)")
    return out, seg[list(FULL_SEG_COLS)]


def fullscan_session(job):
    """세션 하나: 통째로 읽고 격자 창마다 fullscan_window. 결과는 parts 폴더에 세션별 파일 + DONE 표시(다른 파일을 덮어쓰지 않음).
    입력 job = dict(dataset, patient, session, parts, max_windows). 출력: dict(세션 요약, 실패 목록)."""
    warnings.filterwarnings("ignore")
    ds, p, ses, parts = job["dataset"], job["patient"], job["session"], Path(job["parts"])
    t_job = time.time()
    sessions = load_sessions(p, ds)
    sess = sessions[sessions["session"] == ses].iloc[0]
    key = f"{ds}__{p}__{ses}"
    rows, segs, fails, bad_time = [], [], [], []
    try:
        t, v = read_session_full(sess["path"], bad_time)
    except Exception as e:  # 파일 읽기 실패는 세션 실패로 남긴다
        info = dict(key=key, dataset=ds, patient=p, session=ses, read_error=f"{type(e).__name__}: {e}", n_windows=0, fails=[], seconds=0)
        (parts / f"{key}__DONE.json").write_text(json.dumps(info, ensure_ascii=False, default=str), encoding="utf-8")
        return info
    d = np.diff(t)
    mono = bool((d >= 0).all())
    starts = full_window_starts(sess["first"].value, sess["last"].value)
    if job.get("max_windows"):
        starts = starts[: job["max_windows"]]
    for i, w0n in enumerate(starts):
        w0, w1 = pd.Timestamp(int(w0n)), pd.Timestamp(int(w0n) + FULL_WIN_S * 10**9)
        row = dict(dataset=ds, patient=p, session=ses, record=sess["record"], win=i, t_start=str(w0), t_end=str(w1))
        pick, n_ov = find_session(sessions, w0, w1)
        row["dup_other_session"] = bool(pick is not None and pick["session"] != ses)
        try:
            ctx0 = max(w0 - pd.Timedelta(seconds=CONTEXT_S), sess["first"])
            tt, vv = slice_time(t, v, ctx0.value, w1.value, mono)
            ctx_n = int((tt < w0.value).sum())
            row["context_s"] = ctx_n / FS
            row.update(l0_metrics(tt[ctx_n:], vv[ctx_n:], w0, w1, n_ov, True))
            if row["l0_ok"]:
                o, sg = fullscan_window(tt, vv, w0.value, ctx_n)
                row.update(o)
                segs.append(sg.assign(dataset=ds, patient=p, session=ses, win=i))
            else:
                row["fail_level"] = f"L0:{row['l0_reason']}"
        except Exception as e:  # 한 창 실패해도 계속하되 숨기지 않는다
            row["error"] = f"{type(e).__name__}: {e}"
            row["fail_level"] = "error"
            fails.append(dict(win=i, error=row["error"]))
        rows.append(row)
    pd.DataFrame(rows).to_csv(parts / f"{key}__windows.csv", index=False, encoding="utf-8")
    (pd.concat(segs, ignore_index=True) if segs else pd.DataFrame(columns=list(FULL_SEG_COLS))).to_csv(
        parts / f"{key}__segments.csv.gz", index=False, encoding="utf-8")
    info = dict(key=key, dataset=ds, patient=p, session=ses, n_rows_file=len(t) + len(bad_time), n_rows_used=len(t), n_bad_time_dropped=len(bad_time),
                bad_time_examples=bad_time[:5], monotonic=mono, n_step_ne_4ms_session=int((d != DT_NS).sum()),
                n_windows=len(rows), fails=fails, seconds=round(time.time() - t_job, 1))
    if job.get("previous"):   # --resume으로 다시 계산한 읽기 실패 세션: 이전 실패 기록을 함께 남긴다
        info["previous_attempt"] = job["previous"]
    (parts / f"{key}__DONE.json").write_text(json.dumps(info, ensure_ascii=False, default=str), encoding="utf-8")
    return info


def run_fullscan(args):
    """전체 기록 분석. 출력: results/v2/ecg_quality_full_<tag>/(parts/ 세션별, windows_all.csv, segments_all.csv.gz, run_info.json).
    폴더가 있으면 중단한다. --resume이면 DONE이 있는 세션만 건너뛰고 나머지를 이어서 계산한다(기존 파일 덮어쓰기 없음)."""
    from multiprocessing import Pool
    out = OUT_RESULTS / f"ecg_quality_full_{args.tag}"
    parts = out / "parts"
    if out.exists() and not args.resume:
        print(f"[!] 출력 폴더가 이미 있음(덮어쓰지 않음): {out}")
        return 1
    parts.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs, skipped_no_time = [], []
    for ds in args.datasets:
        S = pd.read_csv(SESSIONS_CSV_BY_DS[ds], dtype={"patient": str})
        pats = sorted(S["patient"].unique()) if not args.patients else [x for x in args.patients if x in set(S["patient"])]
        for p in pats:
            sp = S[S["patient"] == p]
            skipped_no_time += [dict(dataset=ds, patient=p, session=x) for x in sp.loc[sp["ecg_first"].isna(), "session"]]
            for ses in sp.loc[sp["ecg_first"].notna(), "session"]:
                dn = parts / f"{ds}__{p}__{ses}__DONE.json"
                prev = None
                if dn.exists():
                    prev = json.loads(dn.read_text(encoding="utf-8"))
                    if not prev.get("read_error"):   # 읽기 실패로 끝난 세션만 다시 계산(이전 기록은 새 DONE의 previous_attempt로 보존)
                        continue
                jobs.append(dict(dataset=ds, patient=p, session=ses, parts=str(parts), max_windows=args.max_windows, previous=prev))
    print(f"세션 작업 {len(jobs)}개(이미 완료 건너뜀), 시각 없는 세션 제외 {len(skipped_no_time)}개, 작업자 {args.workers}")
    with Pool(args.workers) as pool:
        for k, info in enumerate(pool.imap_unordered(fullscan_session, jobs), 1):
            print(f"  {k}/{len(jobs)} {info['key']} 창 {info['n_windows']} 실패 {len(info['fails'])} {info.get('read_error', '')} {info['seconds']}초", flush=True)
    done = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(parts.glob("*__DONE.json"))]
    # 창 0개 세션(5분 격자 창이 들어가지 않는 짧은 세션)은 빈 파일이라 읽지 않는다(DONE의 n_windows = 0으로 남음)
    W = pd.concat([pd.read_csv(parts / f"{d['key']}__windows.csv", dtype={"patient": str}) for d in done
                   if d["n_windows"] > 0 and (parts / f"{d['key']}__windows.csv").exists()], ignore_index=True)
    W.to_csv(out / "windows_all.csv", index=False, encoding="utf-8")
    seg_files = [parts / f"{d['key']}__segments.csv.gz" for d in done if d["n_windows"] > 0 and (parts / f"{d['key']}__segments.csv.gz").exists()]
    pd.concat([pd.read_csv(f, dtype={"patient": str}) for f in seg_files], ignore_index=True).to_csv(out / "segments_all.csv.gz", index=False, encoding="utf-8")
    fails = [dict(key=d["key"], **f) for d in done for f in d["fails"]] + [dict(key=d["key"], error=d["read_error"]) for d in done if d.get("read_error")]
    info = dict(tag=args.tag, datasets=args.datasets, patients=args.patients, max_windows=args.max_windows, workers=args.workers,
                n_sessions_done=len(done), n_windows=len(W), skipped_no_time=skipped_no_time, fails=fails, seconds_this_call=round(time.time() - t0, 1),
                constants={k: v for k, v in globals().items() if k.startswith(("PILOT_", "V1_RR", "KSQI", "CONTEXT", "WIN_MIN", "L2S_", "L2C_SEG", "L2C_COUNT",
                                                                               "L2C_TOL_V1", "FULL_"))},
                methods=METHODS, dets=DETS, pairs=DET_PAIRS, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                scipy=scipy.__version__, neurokit2=nk.__version__,
                note="잠정 기준(확정 아님). 창 = 세션 안 시계 정각 5분 격자, CGM·라벨 미사용. 검출기 일치는 R파 정확도가 아님. dup_other_session 창은 집계에서 뺀다")
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"완료: 세션 {len(done)}개, 창 {len(W)}개, 실패 {len(fails)}건, {info['seconds_this_call']}초 | {out}")
    return 0


def _synth_ecg(dur_s, hr, seed):
    """합성 ECG(원시 단위 근사: mV x 160 + 2048, 정수). 출력: (시각 ns, 값)."""
    e = nk.ecg_simulate(duration=dur_s, sampling_rate=FS, heart_rate=hr, method="simple", random_state=seed, noise=0.01)
    v = np.round(e * 160 + 2048)
    t = 1_600_000_000 * 10**9 + np.arange(len(v), dtype="int64") * DT_NS
    return t, v


def selftest():
    res = []

    def ok(name, cond):
        res.append((name, bool(cond)))

    ctx_n = CONTEXT_S * FS
    t, v = _synth_ecg(CONTEXT_S + 300, 70, 1)
    w0, w1 = pd.Timestamp(int(t[ctx_n])), pd.Timestamp(int(t[ctx_n]) + 300 * 10**9)
    l0 = l0_metrics(t[ctx_n:], v[ctx_n:], w0, w1, 1, True)
    ok("L0: 깨끗한 합성은 통과(행 75,000, 4 ms)", l0["l0_ok"] and l0["l0_n_rows"] == 75000)
    a, segs, mr, _ = analyze_window(t, v, int(t[ctx_n]), ctx_n)
    m = {x["method"]: x for x in mr}
    ok("L1: 깨끗한 합성은 30/30 정상 조각", a["l1_n_seg_good"] == 30 and a["l1_ok"])
    ok("L2: NK 피크 수 = 70 x 5 ± 3", abs(a["l2_n_peaks"] - 350) <= 3)
    ok("L2·L3: 4방법 모두 제외 <= 1%, MeanNN 857 ms ± 2%",
       all(m[k]["excl_frac"] <= 0.01 and abs(m[k]["MeanNN"] - 60000 / 70) / (60000 / 70) <= 0.02 for k in METHODS))
    # hrv3 vs nk.hrv_time(빈틈 없는 피크)
    rng = np.random.default_rng(0)
    rr = rng.normal(800, 40, 400)
    pk = np.round(np.concatenate([[0], np.cumsum(rr)]) * FS / 1000).astype("int64")
    h = hrv3(np.diff(pk) * 1000 / FS, np.ones(len(pk) - 1, bool))
    ref = nk.hrv_time(pk, sampling_rate=FS)
    ok("hrv3 = nk.hrv_time(MeanNN·SDNN·RMSSD, 상대 1e-6)",
       all(abs(h[k] - float(ref[f"HRV_{k}"].iloc[0])) <= 1e-6 * abs(h[k]) for k in ("MeanNN", "SDNN", "RMSSD")))
    h = hrv3(np.array([800., 810, 400, 820, 830]), np.array([True, True, False, True, True]))
    ok("hrv3: RMSSD는 이웃 둘 다 남은 쌍만(손계산 10 ms)", abs(h["RMSSD"] - 10.0) < 1e-9 and h["n_pairs"] == 2)
    # 평탄 70초 -> L1 실패
    v2 = v.copy()
    v2[ctx_n + 10 * FS: ctx_n + 80 * FS] = 3916
    a2, _, _, _ = analyze_window(t, v2, int(t[ctx_n]), ctx_n)
    ok("L1: 3916 고정 70초면 정상 조각 < 24 -> 실패", (not a2["l1_ok"]) and a2["l1_n_seg_good"] <= 23)
    # 시각 단절 -> L0 실패
    t3 = t.copy()
    t3[ctx_n + 1000:] += 10**9
    l0 = l0_metrics(t3[ctx_n:], v[ctx_n:], w0, w1, 1, True)
    ok("L0: 1초 시각 점프면 time_step 실패", (not l0["l0_ok"]) and "time_step" in l0["l0_reason"])
    l0 = l0_metrics(np.array([], "int64"), np.array([]), w0, w1, 2, False)
    ok("L0: 세션 경계 걸침이면 실패", not l0["l0_ok"] and "spans" in l0["l0_reason"])
    # 피크 누락·추가 -> M1·M2가 표시, M3가 보정
    p_miss = np.delete(pk, 200)
    km = keep_masks(p_miss, 0)
    ok("RR: 피크 1개 누락 -> M1·M2 제외 >= 1, M0는 범위 안(1.6초)이라 제외 0",
       (~km["M1_prev20"][1]).sum() >= 1 and (~km["M2_kubios_flag"][1]).sum() >= 1 and (~km["M0_range"][1]).sum() == 0)
    ok("RR: Kubios 보정은 누락 피크를 채움(피크 수 원래 ±1)", abs(len(km["M3_kubios_correct"][0]) - (len(pk) - 1)) <= 1)
    p_extra = np.sort(np.append(pk, pk[150] + 50))
    km = keep_masks(p_extra, 0)
    ok("RR: 피크 1개 추가(200 ms) -> M0 범위 밖 >= 1, M2 표시 >= 1",
       (~km["M0_range"][1]).sum() >= 1 and (~km["M2_kubios_flag"][1]).sum() >= 1)
    # 검출기 일치 지표
    ag = agreement(pk[10:50], pk[10:50] + 5, 50)
    ok("검출기 일치: 5샘플(20 ms) 밀림 -> 일치 1.0, 차이 중앙 +20 ms", ag["det_frac_a_matched"] == 1.0 and abs(ag["det_med_diff_ms"] - 20) < 1e-9)
    # 음성 선정 guard
    tp = np.arange(0, 100, dtype="int64") * 60 * 10**9
    ev = pd.DataFrame(dict(onset=[50 * 60 * 10**9], end_time=[55 * 60 * 10**9]))
    sel, n_pool = pick_negatives(tp, ev, 10, 5, np.random.default_rng(0))
    ok("선정: 사건 [시작 - 10분, 끝 + 10분] 안 시점은 빠짐(40~65분 26개 제외, 남은 후보 74)",
       n_pool == 74 and not np.any((sel >= 40 * 60 * 10**9) & (sel <= 65 * 60 * 10**9)))
    ok("longest_run: [1,1,2,2,2,3] -> 3", longest_run(np.array([1, 1, 2, 2, 2, 3])) == 3)
    ok("md: 표 머리·구분·행 3줄", md(pd.DataFrame(dict(a=[1.23456], b=["x"])), False).count("\n") == 2)
    # ---- L2 검출 일관성
    p, ua, ub = match_pairs(np.array([100, 200, 300]), np.array([105, 190, 210, 500]), 37)
    ok("match_pairs: 가까운 쌍부터 일대일(200은 190·210 중 하나만), 300은 짝 없음, 짝 없는 b 2개(500 포함)",
       len(p) == 2 and ua.tolist() == [300] and len(ub) == 2 and 500 in ub.tolist())
    q, _, _, _ = bsqi(np.array([100, 200, 300, 400]), np.array([102, 198, 302, 700, 800]), 37)
    ok("bsqi: 짝 3 / (4 + 5 - 3) = 0.5", abs(q - 0.5) < 1e-12)
    a = pk[10:110]
    q_raw, _, _, _ = bsqi(a, a + 20, int(round(L2C_TOL_FINE_MS * FS / 1000)))
    q_fix, _, _, _ = bsqi(a, a + 20 - 20, int(round(L2C_TOL_FINE_MS * FS / 1000)))
    ok("위치 보정: 80 ms 밀림은 ±50 ms에서 0, 보정 뒤 1.0", q_raw == 0 and q_fix == 1.0)
    n_ok, mis = seg_mismatch_pass(np.array([5, 6]), np.array([2600]), np.array([3, 3, 3]), np.array([3, 3, 3]), 0, 3, 2500)
    ok("조각 규칙: 조각0 어긋남 2 -> 실패, 조각1 1 -> 통과, 조각2 0 -> 통과", n_ok == 2 and mis.tolist() == [2, 1, 0])
    res_c, _ = consistency_window(v, ctx_n, 0, 0)
    ok("깨끗한 합성: K1·K2·K3·K5 통과, 수 차이 <= 5%", res_c["K1_v1seg"] and res_c["K2_bsqi_dflt"] and res_c["K3_count"] and res_c["K5_bsqi_nklt"])
    # ---- L2 상태 구분(검출기 오류 vs 신호 품질 실패)
    ok("조합 규칙: pass+pass=pass, fail+미정=fail, pass+미정=미정",
       combine_status("pass", "pass") == "pass" and combine_status("fail", "undetermined") == "fail"
       and combine_status("pass", "undetermined") == "undetermined")
    st = evaluate_status(v, ctx_n)
    ok("상태: 깨끗한 합성 = K1·K3 pass, 오류 없음, 재시도 불필요",
       st["none_K1"] == "pass" and st["none_K3"] == "pass" and st["detector_error"] == "" and st["retry_result"] == "not_needed")
    n_full = len(v)

    def fault_full(name, x):   # 전체 길이 신호에서만 LT 오류(끝부분 결함 흉내), 자르면 정상
        if name == "LT" and len(x) == n_full:
            raise IndexError("synthetic end defect")
    st = evaluate_status(v, ctx_n, fault_full)
    ok("상태: LT 오류(깨끗한 신호) = K1·K3 판정 불가(fail 아님), 조합도 판정 불가",
       st["none_K1"] == "undetermined" and st["none_K3"] == "undetermined" and st["none_K1K3"] == "undetermined")
    ok("재시도: 끝 1초 자르면 LT 정상 -> K1·K3 pass, 기록 trim 1초",
       st["retry_result"] == "ok" and st["retry_trim_s"] == 1 and st["retry_K1"] == "pass" and st["retry_K3"] == "pass")

    def fault_always(name, x):
        if name == "LT":
            raise TypeError("synthetic persistent")
    st = evaluate_status(v, ctx_n, fault_always)
    ok("재시도: 계속 오류면 still_error, 판정 불가 유지", st["retry_result"] == "still_error" and st["retry_K1"] == "undetermined")
    noisy = v.copy()
    noisy[ctx_n:] = 2048 + np.random.default_rng(3).normal(0, 120, len(noisy) - ctx_n).round()
    st = evaluate_status(noisy, ctx_n)
    ok("상태: 잡음 신호(오류 없음) = 실제 품질 실패(K1 또는 K3 fail), 판정 불가 아님",
       st["detector_error"] == "" and "fail" in (st["none_K1"], st["none_K3"]) and st["none_K1K3"] == "fail")
    flat = v.copy()
    flat[ctx_n:] = 2048.0
    st = evaluate_status(flat, ctx_n)
    ok("상태: 평탄 신호에서 예외 없이 0개면 정상 검출 결과로 판정(판정 불가 아님)",
       all(st[f"none_{k}"] in ("pass", "fail") for k in ("K1", "K3")) if st["detector_error"] == "" else st["none_K1K3"] != "pass")
    # ---- K3 PT 제외 탐색 비교
    no_err = {k: "" for k in DETS}
    cd = dict(DF=0.01, LT=0.02, PT=0.90)
    ok("K3: PT만 90% 어긋남 -> original fail, noPT pass",
       k3_status_from(cd, no_err, 300, K3_ORIG_DETS) == "fail" and k3_status_from(cd, no_err, 300, K3_NOPT_DETS) == "pass")
    pt_vals = [0.0, 0.049, 0.051, 0.5, 1.0, 50.0, np.nan]
    ok("K3-noPT: PT 값(0~5000%, NaN)을 바꿔도 결과 불변",
       len({k3_status_from(dict(DF=0.01, LT=0.02, PT=x), no_err, 300, K3_NOPT_DETS) for x in pt_vals}) == 1
       and len({k3_status_from(dict(DF=0.01, LT=0.08, PT=x), no_err, 300, K3_NOPT_DETS) for x in pt_vals}) == 1)
    ok("K3-noPT: PT 오류는 판정에 안 씀(original은 판정 불가)",
       k3_status_from(cd, dict(no_err, PT="IndexError"), 300, K3_NOPT_DETS) == "pass"
       and k3_status_from(cd, dict(no_err, PT="IndexError"), 300, K3_ORIG_DETS) == "undetermined")
    ok("K3-noPT: LT·NK 오류는 판정 불가, DF 6%는 fail, NK 0개는 fail",
       k3_status_from(cd, dict(no_err, LT="TypeError"), 300, K3_NOPT_DETS) == "undetermined"
       and k3_status_from(cd, dict(no_err, NK="x"), 300, K3_NOPT_DETS) == "undetermined"
       and k3_status_from(dict(DF=0.06, LT=0.0, PT=0.0), no_err, 300, K3_NOPT_DETS) == "fail"
       and k3_status_from(dict(DF=0.0, LT=0.0, PT=0.0), no_err, 0, K3_NOPT_DETS) == "fail")
    st = evaluate_status(v, ctx_n, fault_full)
    rr = {**st, **{f"err_{k}": st[f"err_{k}"] for k in DETS}}
    cdr = {k: st[f"retry_count_diff_{k}"] for k in ("DF", "LT", "PT")}
    ok("K3-original 재계산 = evaluate_status의 K3(재시도 전 판정 불가, 재시도 후 같음)",
       k3_status_from({k: st[f"none_count_diff_{k}"] for k in ("DF", "LT", "PT")}, _row_err(rr, "none"), st["none_n_NK"], K3_ORIG_DETS) == st["none_K3"]
       and k3_status_from(cdr, _row_err(rr, "retry"), st["retry_n_NK"], K3_ORIG_DETS) == st["retry_K3"])
    # ---- 데이터셋 입력 처리(D1NAMO 지원)
    import constants_v2 as _cv   # 실제 환자 ID는 비공개 설정(pid_aliases)에서 읽는다
    _ph = _cv.pid("P03")
    _pd = _cv.pid("D03")   # D1NAMO 시험 환자(별칭 D03)
    _exp = _cv.load_private("pilot_tc_expected", {})   # 환자별 파생 건수는 비공개 설정에서 읽는다(없으면 건수 비교만 생략)
    ok("ecg_path: PhysioCGM 기존 경로 그대로, D1NAMO sensor_data 경로",
       ecg_path("physiocgm", _ph, "S", "f.csv") == RAW / _ph / "zephyr" / "S" / "f.csv"
       and ecg_path("d1namo", _pd, "S", "f.csv") == D1_ECG / _pd / "sensor_data" / "S" / "f.csv")
    ok("norm_record: NaN·None·빈 문자열 -> na, Record 3 유지",
       norm_record(np.nan) == "na" and norm_record(None) == "na" and norm_record(" ") == "na" and norm_record("Record 3") == "Record 3")
    ses_p = load_sessions(_ph)
    ses_d = load_sessions(_pd, "d1namo")
    ok("load_sessions: P03 경로 = 기존 식, record 원래 값 유지, 파일 존재",
       all(Path(x) == RAW / _ph / "zephyr" / a / b for x, a, b in zip(ses_p["path"], ses_p["session"], ses_p["ecg_file"]))
       and ses_p["record"].str.startswith("Record").all() and all(Path(x).exists() for x in ses_p["path"]))
    ok("load_sessions: D1NAMO D03 = 기대 세션 수(비공개 설정, 없으면 생략), record 모두 na, 파일 존재",
       (not _exp.get("d1_n_sessions") or len(ses_d) == _exp["d1_n_sessions"]) and (ses_d["record"] == "na").all() and all(Path(x).exists() for x in ses_d["path"]))
    s1d = s1_dir(_pd, ses_d["session"].iloc[0], np.nan, "d1namo")
    s1p = s1_dir(_ph, ses_p["session"].iloc[0], ses_p["record"].iloc[0])
    ok("s1_dir: D1NAMO 이름 d1namo__<환자>__<세션>__na__, PhysioCGM 기존 이름",
       s1d is not None and s1d.parent.name.startswith(f"d1namo__{_pd}__{ses_d['session'].iloc[0]}__na__")
       and s1p is not None and s1p.parent.name.startswith(f"physiocgm__{_ph}__"))
    tc = pd.read_csv(EVENT_RUN / "t_counts.csv", dtype={"patient": str}, low_memory=False)
    rd, rp = tc_row(tc, "d1namo", _pd), tc_row(tc, "physiocgm", _ph)
    ok("tc_row: 데이터셋 필터 각 1행, 다른 데이터셋으로는 0행, P03 기존 값(비공개 설정, 없으면 비교 생략)",
       len(rd) == 1 and len(rp) == 1 and len(tc_row(tc, "physiocgm", _pd)) == 0
       and (not _exp.get("tc_p03") or rp[["n_positive_full", "n_negative_full", "n_pos_events_full"]].iloc[0].tolist() == _exp["tc_p03"]))
    # ---- 진단(포화 의심·DF 0개 조각)
    clip = v[ctx_n:].copy()
    top = clip.max() + 50
    for k in range(5):   # 최댓값에서 8샘플(32 ms) 평탄 구간 5개
        clip[1000 + k * 5000: 1008 + k * 5000] = top
    sd = saturation_diag(clip)
    ok("포화 진단: 최댓값 8샘플 평탄 5구간 합성 = max 쪽 의심 표시, min 쪽 없음",
       sd["sat_suspect_max"] and sd[f"sat_max_n_runs_ge{DIAG_SAT_RUN}"] == 5 and not sd["sat_suspect_min"])
    sd0 = saturation_diag(v[ctx_n:] + np.random.default_rng(5).normal(0, 3, len(v) - ctx_n).round())
    ok("포화 진단: 잡음 섞인 깨끗한 합성 = 의심 표시 없음", not sd0["sat_suspect_max"] and not sd0["sat_suspect_min"])
    pk_s, err_s = detect_all(v)
    pk_s["DF"] = pk_s["DF"][(pk_s["DF"] < ctx_n) | (pk_s["DF"] >= ctx_n + 2500)]   # 첫 조각 DF 제거
    o, sg = k1_seg_diag(pk_s, err_s, ctx_n, len(v))
    ok("DF 0개 조각 진단: 첫 조각 DF 제거 -> df0 1, 그 조각 K1 실패", o["diag_n_seg_df0"] == 1 and not sg["k1_seg_ok"].iloc[0])
    pk_r, err_r, end_r, rt = detect_with_retry(v, fault_full)
    ok("detect_with_retry: LT 끝부분 결함 -> 1초 제거 후 정상", rt == "ok_trim1s" and not err_r["LT"] and end_r == len(v) - FS)
    # ---- 검출기 불일치 원인 진단
    c_h = nk.ecg_clean(v, sampling_rate=FS, method="hamilton2002")
    q_h, tr_h, _ = hamilton_trace(c_h)
    lib_h = np.asarray(nk.ecg_peaks(c_h, sampling_rate=FS, method="hamilton2002")[1]["ECG_R_Peaks"], dtype="int64")
    ok("Hamilton 복제 = 라이브러리(깨끗한 합성)", np.array_equal(q_h, lib_h) and len(tr_h) > 0)
    o_c, sg_c = detdiag_window(v, ctx_n)
    o_k, _ = k1_seg_diag(*detect_with_retry(v)[:2], ctx_n, len(v))
    ok("진단(깨끗한 합성): 세 쌍 30/30, DF 0개 0, 고착 의심 0, 재시작 0개 0, DF-LT = k1_seg_diag",
       all(o_c[f"pass_{a}_{b}"] == 30 for a, b in DET_PAIRS) and o_c["n_seg_df0"] == 0 and o_c["n_seg_lock_suspect"] == 0
       and o_c["n_seg_df0_restart"] == 0 and o_c["pass_DF_LT"] == o_k["diag_k1_seg_pass"] and o_c["ham_replica_equal"])
    burst = v.copy()
    b0 = ctx_n + 40 * FS
    burst[b0:b0 + 2 * FS] += np.random.default_rng(0).normal(0, 5000 / 3, 2 * FS)   # 큰 진폭 잡음 2초
    o_b, sg_b = detdiag_window(burst, ctx_n)
    after = sg_b[sg_b["seg"] >= 6]
    ok("큰 진폭 2초 합성: 연속 DF 0개 >= 20조각, 고착 의심 >= 20, 복제 = 라이브러리",
       o_b["n_seg_df0"] >= 20 and o_b["n_seg_lock_suspect"] >= 20 and o_b["ham_replica_equal"])
    ok("큰 진폭 2초 합성: 재시작하면 잡음 조각(4) 뒤 60초 조각부터 DF 회복(조각 6~29 재시작 0개 0)",
       int((after["n_DF_restart"] == 0).sum()) == 0 and int((after["n_DF"] == 0).sum()) >= 20)
    ok("큰 진폭 2초 합성: NK-LT 쌍은 잡음 조각 외 통과(>= 28/30), DF-LT는 크게 실패(<= 10)",
       o_b["pass_NK_LT"] >= 28 and o_b["pass_DF_LT"] <= 10)
    mis_t, ok_t, lag_t = pair_seg_stats(np.array([100, 2600, 5100]), np.array([110, 2610]), 0, 7500)
    ok("pair_seg_stats: 조각 2에 짝 없는 1개 -> 3조각 모두 통과(N_mis <= 1), 위치 차이 +40 ms",
       ok_t.tolist() == [True, True, True] and mis_t.tolist() == [0, 0, 1] and np.allclose(lag_t, 40.0))
    # ---- 박동 모양·추가 박동·위치 차이 진단(morphdiag)
    c_n = nk.ecg_clean(v, sampling_rate=FS, method="neurokit")
    pk_n = detect_all(v)[0]["NK"]
    pk_n = pk_n[pk_n >= ctx_n]
    half_t = int(round(MORPH_HALF_MS * FS / 1000))
    sh_u, sh_d = qrs_shape(c_n, pk_n, half_t), qrs_shape(-c_n, pk_n, half_t)
    ok("qrs_shape: 합성 R파 극성 지수 중앙 > 0.3, 부호 반전 신호는 < -0.3, ptp 같음",
       np.median(sh_u["pol"]) > 0.3 and np.median(sh_d["pol"]) < -0.3 and np.allclose(sh_u["ptp"], sh_d["ptp"]))
    a_t = np.arange(10) * 200 + 100
    b_t = a_t.copy()
    a_x = np.sort(np.concatenate([a_t, a_t[2:5] + 100]))   # 공통 RR 200의 중간(0.5)에 추가 3개
    ua_t, since_t, rr_t, com_t = extra_beat_stats(a_x, b_t, 10)
    ok("extra_beat_stats: RR 중간 추가 3개 -> 추가 3, 직전 공통부터 100샘플, 비 0.5, 공통 10",
       len(ua_t) == 3 and np.allclose(since_t, 100) and rr_t == 200 and len(com_t) == 10)
    ua_0, since_0, _, _ = extra_beat_stats(np.array([50, 300, 500]), np.array([300, 500]), 10)
    ok("extra_beat_stats: 첫 공통 박동 앞의 추가 박동은 직전 공통 없음(NaN)", len(ua_0) == 1 and np.isnan(since_0[0]))
    lc = lag_components(np.full(100, 60.0) + np.tile([-4.0, 0.0, 4.0, 0.0], 25))
    lc2 = lag_components(np.concatenate([np.full(90, 60.0), np.full(10, 120.0)]))
    ok("lag_components: 일정 60 ms + ±4 흔들림 = 중앙 60, 편차 MAD <= 4, 20 ms 넘는 편차 0 / 10% 박동 +60 -> 20 ms 초과 0.1",
       lc["med"] == 60 and lc["dev_mad"] <= 4 and lc["frac_dev_gt20"] == 0 and lc2["med"] == 60 and abs(lc2["frac_dev_gt20"] - 0.1) < 1e-9)
    o_m, e_m, g_m = morph_window(v, ctx_n)
    ok("morph_window(깨끗한 합성): NK·LT 추가 박동 <= 2, 공통 극성 중앙 > 0.3, NK/LT 비 0.98~1.02, NK–LT 편차 MAD <= 8 ms",
       o_m["n_extra_NK_vs_LT"] <= 2 and o_m["n_extra_LT_vs_NK"] <= 2 and o_m["common_pol_med"] > 0.3
       and 0.98 <= o_m["ratio_NK_LT"] <= 1.02 and o_m["lag_NK_LT_dev_mad"] <= 8 and len(g_m) > 0)
    o_r, _, _ = morph_window(v, ctx_n)
    o_dd, _ = detdiag_window(v, ctx_n)
    ok("morph_window: 같은 입력 두 번 같은 결과, 짝 수 = detdiag 짝 수(DF–LT·NK–DF·NK–LT)",
       all((o_m[k] == o_r[k]) or (pd.isna(o_m[k]) and pd.isna(o_r[k])) for k in o_m)
       and all(o_m[f"lag_{a}_{b}_n"] == o_dd[f"n_pair_{a}_{b}"] for a, b in MORPH_PAIRS))
    # ---- 극성 반전 비교(polflip)
    cl = {m: nk.ecg_clean(v, sampling_rate=FS, method=m) for m in ("neurokit", "hamilton2002", "pantompkins1985")}
    ok("polflip: 정제 필터 선형성 = ecg_clean(-v) == -ecg_clean(v)(neurokit·hamilton2002·pantompkins1985)",
       all(np.allclose(nk.ecg_clean(-v, sampling_rate=FS, method=m), -c, atol=1e-6 * max(1.0, np.abs(c).max())) for m, c in cl.items()))
    pw = polflip_window(v, ctx_n)
    st_o = evaluate_status(v, ctx_n)
    ok("polflip: 원본 조건 = l2status 재시도 K1·K3·K1&K3·박동 수, detdiag 쌍 통과·DF 0개·고착 의심, morphdiag 극성",
       all(pw[f"orig_{k}"] == st_o[f"retry_{k}"] for k in ("K1", "K3", "K1K3", "n_NK", "n_DF", "n_LT", "n_PT", "k1_seg_pass"))
       and all(pw[f"orig_pass_{a}_{b}"] == o_dd[f"pass_{a}_{b}"] for a, b in DET_PAIRS)
       and pw["orig_n_seg_df0"] == o_dd["n_seg_df0"] and pw["orig_n_seg_lock_suspect"] == o_dd["n_seg_lock_suspect"]
       and np.isclose(pw["orig_common_pol_med"], o_m["common_pol_med"]) and pw["orig_ham_replica_equal"])
    pw_inv = polflip_window(-v, ctx_n)
    same = [k for k in pw if k.startswith("orig_") and k != "orig_retry" and not k.startswith("orig_err_")]
    ok("polflip: 뒤집힌 신호의 flip 조건 = 원래 신호의 orig 조건(같은 박동 수·K1·K3·쌍 통과·극성)",
       all((pw_inv["flip_" + k[5:]] == pw[k]) or (pd.isna(pw_inv["flip_" + k[5:]]) and pd.isna(pw[k]))
           or (isinstance(pw[k], float) and np.isclose(pw_inv["flip_" + k[5:]], pw[k])) for k in same))
    ok("polflip: 합성(위쪽 R) 원본 = pos, 뒤집힌 신호 원본 = neg, flip 극성 지수 부호 반대",
       pw["pol_class"] == "pos" and pw_inv["pol_class"] == "neg" and pw["flip_common_pol_med"] < -POLFLIP_T)
    ok("polarity_class: 경계값 -0.2·+0.2는 mixed, NaN은 unknown",
       polarity_class(-0.2) == "mixed" and polarity_class(0.2) == "mixed" and polarity_class(-0.21) == "neg"
       and polarity_class(0.21) == "pos" and polarity_class(np.nan) == "unknown")
    Dt = pd.DataFrame([{"win": 0, **pw}, {"win": 1, **pw_inv}])
    St = polflip_summary(Dt, "t").set_index(["pol_group", "cond"])
    ok("polflip_summary: rule = neg 창만 flip(neg 집단 rule = flip, pos 집단 rule = orig), all 창 수 2",
       St.loc[("neg", "rule"), "pol_med"] == St.loc[("neg", "flip"), "pol_med"] and St.loc[("pos", "rule"), "pol_med"] == St.loc[("pos", "orig"), "pol_med"]
       and St.loc[("all", "orig"), "n_win"] == 2)
    # ---- 전체 기록 분석(fullscan)
    base_ns = 1_600_000_000 * 10**9 // (300 * 10**9) * (300 * 10**9)   # 시계 정각 5분
    fs_ = full_window_starts(base_ns + 60 * 10**9 + 441_000_000, base_ns + 960 * 10**9 + 437_000_000)
    fs_b = full_window_starts(base_ns, base_ns + 600 * 10**9 - DT_NS)
    ok("full_window_starts: 세션 안 정각 5분 창만(앞 부분 창·끝 넘는 창 제외), 창 끝 - 4 ms = 마지막 샘플이면 포함",
       list((fs_ - base_ns) // 10**9) == [300, 600] and list((fs_b - base_ns) // 10**9) == [0, 300])
    o_f, sg_f = fullscan_window(t, v, int(t[ctx_n]), ctx_n)
    st_f = evaluate_status(v, ctx_n)
    a_f, _, mr_f, _ = analyze_window(t, v, int(t[ctx_n]), ctx_n)
    ok("fullscan_window(깨끗한 합성) = analyze_window(L1·L2)·evaluate_status(none·retry K1·K3·박동 수)·detdiag(세 쌍 통과·DF 0개), fail_level pass(M0), HRV 후보",
       all(o_f[k] == a_f[k] or (pd.isna(o_f[k]) and pd.isna(a_f[k])) for k in a_f if k not in ("n_warnings", "warning_types"))
       and all(o_f[k] == st_f[k] or (pd.isna(o_f[k]) and pd.isna(st_f[k])) for k in st_f if k.startswith(("none_", "retry_K", "retry_n_", "retry_k1", "retry_count")))
       and all(o_f[f"pass_{a}_{b}"] == o_dd[f"pass_{a}_{b}"] for a, b in DET_PAIRS) and o_f["n_seg_df0"] == o_dd["n_seg_df0"]
       and o_f["fail_level"] == "pass(M0)" and o_f["hrv_candidate"] and len(sg_f) == 30 and list(sg_f.columns) == list(FULL_SEG_COLS)
       and o_f["l2_ok_M0_range"] == next(x["l2_ok"] for x in mr_f if x["method"] == "M0_range"))
    o_ff, _ = fullscan_window(t, v, int(t[ctx_n]), ctx_n, fault_full)
    st_ff = evaluate_status(v, ctx_n, fault_full)
    o_df, _ = detdiag_window(v, ctx_n, fault_full)
    ok("fullscan_window(LT 끝 결함 주입) = evaluate_status 재시도(1초 자름)·detdiag 재시도 쌍 통과, none K1 = undetermined",
       o_ff["none_K1"] == "undetermined" and o_ff["retry_trim_s"] == 1 and o_ff["retry"] == "ok_trim1s"
       and all(o_ff[f"retry_{k}"] == st_ff[f"retry_{k}"] for k in ("K1", "K3", "K1K3", "n_LT", "k1_seg_pass"))
       and all(o_ff[f"pass_{a}_{b}"] == o_df[f"pass_{a}_{b}"] for a, b in DET_PAIRS))
    import tempfile
    with tempfile.TemporaryDirectory() as td:   # 시스템 임시 폴더(프로젝트 파일 아님)
        fp = Path(td) / "s_ECG.csv"
        tt0 = base_ns + 7 * 10**9 + 441_000_000 + np.arange(len(v), dtype="int64") * DT_NS
        pd.DataFrame({"Time": pd.to_datetime(tt0).strftime("%d/%m/%Y %H:%M:%S.%f").str[:-3], "EcgWaveform": v[: len(tt0)].astype(int)}).to_csv(fp, index=False)
        sess_t = pd.Series(dict(first=pd.Timestamp(int(tt0[0])), path=fp))
        ta, va = read_session_full(fp)
        a_, b_ = pd.Timestamp(base_ns + 100 * 10**9), pd.Timestamp(base_ns + 300 * 10**9)
        tr_, vr_, _ = read_segment(sess_t, a_, b_)
        ts_, vs_ = slice_time(ta, va, a_.value, b_.value, True)
        tm_, vm_ = slice_time(ta, va, a_.value, b_.value, False)
        ok("read_session_full + slice_time = read_segment(D1NAMO 시각 형식 임시 CSV, 이분 탐색·마스크 둘 다)",
           len(ta) == len(tt0) and np.array_equal(ta, tt0) and np.array_equal(tr_, ts_) and np.array_equal(vr_, vs_)
           and np.array_equal(tr_, tm_) and np.array_equal(vr_, vm_) and len(ts_) > 0)
        txt = fp.read_text(encoding="utf-8").splitlines()
        j_bad = 1 + 150 * FS                                  # 헤더 다음 150초 위치 행의 시각을 깨뜨림
        txt[j_bad] = txt[j_bad].replace(txt[j_bad].split(",")[0][-3:] + ",", "y11,", 1)
        fp2 = Path(td) / "s2_ECG.csv"
        fp2.write_text("\n".join(txt) + "\n", encoding="utf-8")
        bt = []
        tb, vb = read_session_full(fp2, bt)
        a2_, b2_ = pd.Timestamp(int(tt0[0]) + 100 * 10**9), pd.Timestamp(int(tt0[0]) + 200 * 10**9)
        tq, vq = slice_time(tb, vb, a2_.value, b2_.value, True)
        l0b = l0_metrics(tq, vq, a2_, b2_, 1, True)
        ok("read_session_full: 깨진 시각 행 1개는 빼고 기록(대체 시각 없음), 그 행이 든 창은 L0 time_step 탈락",
           len(bt) == 1 and bt[0].endswith("y11") and len(tb) == len(tt0) - 1 and (not l0b["l0_ok"]) and "time_step" in l0b["l0_reason"])
    n_fail = sum(not x for _, x in res)
    for name, x in res:
        print(f"[{'OK' if x else '실패'}] {name}")
    print(f"selftest: {len(res) - n_fail}/{len(res)} 통과, 실패 {n_fail}건 {[k for k, x in res if not x]}")
    return 1 if n_fail else 0


def main():
    ap = argparse.ArgumentParser(description="v2 ECG 품질 소규모 파일럿(환자 1명)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--patient", required=True)
    r.add_argument("--dataset", choices=DATASETS, default="physiocgm", help="입력 데이터셋(기본 physiocgm, 기존 실행과 같음)")
    c = sub.add_parser("l2consist", help="기존 run 창 목록으로 L2 검출 일관성 재평가(새 폴더)")
    c.add_argument("--tag", required=True)
    c.add_argument("--base-tag", required=True)
    dd = sub.add_parser("detdiag", help="기존 run 창으로 검출기 쌍 비교·DF 재시작·Hamilton 임계값 추적(진단만, 새 폴더)")
    dd.add_argument("--tag", required=True)
    dd.add_argument("--base-tag", required=True)
    dd.add_argument("--l2s-tag", default=None, help="기존 K1 재현 검사용 l2status 태그(선택)")
    g = sub.add_parser("diag", help="기존 run 창으로 진단 기록(DF 0개 조각·포화 의심, 판정 아님, 새 폴더)")
    g.add_argument("--tag", required=True)
    g.add_argument("--base-tag", required=True)
    k = sub.add_parser("k3compare", help="기존 l2status 결과로 K3-original vs K3-noPT 탐색 비교(재검출 없음, 새 폴더)")
    k.add_argument("--tag", required=True)
    k.add_argument("--l2s-tags", nargs="+", required=True)
    k.add_argument("--base-tags", nargs="+", required=True, help="l2s 태그와 같은 순서의 run 태그")
    s = sub.add_parser("l2status", help="같은 창으로 L2 상태 구분(pass/fail/판정 불가) 재평가(새 폴더)")
    s.add_argument("--tag", required=True)
    s.add_argument("--base-tag", required=True, help="ECG 품질 파일럿 run 태그(창 목록)")
    s.add_argument("--prev-tag", default=None, help="비교할 l2consist 태그(없으면 비교 생략)")
    md = sub.add_parser("morphdiag", help="기존 run·l2status 창으로 박동 모양·추가 박동·위치 차이 분해 진단(기록만, 새 폴더)")
    md.add_argument("--tag", required=True)
    md.add_argument("--base-tag", required=True, help="ECG 품질 파일럿 run 태그(창 목록)")
    md.add_argument("--l2s-tag", required=True, help="좋은 창 선택용 l2status 태그(retry K1&K3 pass AND M0 통과)")
    pf = sub.add_parser("polflip", help="기존 run 창으로 원본·극성 반전 검출 비교(탐색, 기존 판정에 적용 안 함, 새 폴더)")
    pf.add_argument("--tag", required=True)
    pf.add_argument("--base-tag", required=True, help="ECG 품질 파일럿 run 태그(창 목록)")
    fu = sub.add_parser("fullscan", help="전체 ECG 기록을 시계 정각 5분 격자 창으로 같은 기준 분석(세션 병렬, 새 폴더)")
    fu.add_argument("--tag", required=True)
    fu.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    fu.add_argument("--patients", nargs="+", default=None, help="환자 목록(없으면 데이터셋 전체)")
    fu.add_argument("--workers", type=int, default=FULL_WORKERS)
    fu.add_argument("--max-windows", type=int, default=None, help="세션당 앞쪽 창 수 제한(시험용)")
    fu.add_argument("--resume", action="store_true", help="같은 태그 폴더에서 DONE 없는 세션만 이어서 계산")
    a = ap.parse_args()
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    sys.exit({"selftest": selftest, "run": lambda: run(a), "l2consist": lambda: run_l2consist(a),
              "l2status": lambda: run_l2status(a), "k3compare": lambda: run_k3compare(a), "diag": lambda: run_diag(a),
              "detdiag": lambda: run_detdiag(a), "morphdiag": lambda: run_morphdiag(a),
              "polflip": lambda: run_polflip(a), "fullscan": lambda: run_fullscan(a)}[a.cmd]())


if __name__ == "__main__":
    main()
