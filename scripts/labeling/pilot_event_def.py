# v2 2단계 첫 분석: CGM 저혈당 사건 정의 파일럿(⑧ 지속 0·5·10·15분 x ⑨ 회복 15·30·45·60분 x 적용 순서 P1·P2·P3 x 회복 구간 처리 G1~G4)
#
# 기준: v2/design-notes.md 결정 기록 2026-11-18(초기 설계·보완·파일럿 실행 조건·파일럿 보완), 값은 scripts/common/constants_v2.py.
#   모든 조건은 비교 후보다(최종 사건 정의 아님). 우선 검토 기준 P3·G1, CGM 처리 주 A_pending·strict7.5, 비교 B_meaning·v1_15.
#   연결 = 앞 단위 끝 -> 다음 <= 70 시작. 사이 구간 유형(먼저 맞는 것): T3 끊김, T2 High·70 걸친 충돌, T1 Low만(> 70 관측 0),
#     T1b Low + > 70, T0 정상 회복 확인(> 70만, 앞 묶음이 회복으로 끝남). T4(기록 시작·끝)는 사건 표시.
#   앞 끝 시각(단위 4 find_runs): 회복이면 첫 > 70, 보류면 첫 보류 관측, 끊김·기록 끝이면 마지막 <= 70.
#   회복시간: a = 다음 시작 - 앞 끝(기존), b = 연속 > 70 관측 구간 길이의 합(관측된 시간만),
#     c = > 70 관측 수 x 명목 5분(실제 관측 간격과 다름). Low 보류 경과시간(T1만, 첫 Low 관측 -> 다음 <= 70)은 회복시간이 아니다.
#   병합: T0는 회복 < R(경계 변형 le·lt_minus1·lt_plus1 비교). 불확실(T1~T3): G1 분리 + 독립 불확실 표시(주),
#     G2 회복 a < R이면 병합(기존 동작), G3 분리·표시 없음, G4 T1만 Low 보류 경과시간 < R이면 병합(나머지 G1).
#   "회복이 관측되지 않음"은 "회복이 없었음"이 아니다. ECG는 v1 세션 표 시각 기반 "시간상 확보"만(품질·R파·HRV 아님).
#   시각 계단 처리(2026-11-18 CJ 승인 3단계, 비교 방법): 입력 = clock_steps.py 검증 통과본 clock_windows.csv(구간만, 송신기 시각 안 씀).
#     none = 기존과 같음(구간을 쓰지 않음). B_flag = 관측·병합 판정 그대로, 묶음·연결·사건에 시각 불확실 표시만
#       (연결: type = base_type 그대로, clock_flag = overlap/fake_gap, clock_tc = 표시 여부. TC는 병합 판정에 쓰지 않음).
#     D_exclude = 뒤로 간 계단 겹침 구간 관측을 양쪽 시간대 모두 빼고 같은 규칙 적용(새 끊김 = excluded 표시),
#       앞으로 간 계단(fake_gap)은 표시만. 표시는 사건 수를 바로잡지 않는다. 기존 ALIGN_UNCERTAIN은 쓰지 않는다(이중 집계 없음).
#   회복 불확실 표시(2026-11-19 CJ 조건부 승인): recovery_uncertain = end_status가 recovered이고 최종 회복 관측 시각(end_time)이
#     뒤로 간 계단 겹침 구간 안(양 끝 포함)이면 1, 아니면 0, 송신기 시각으로 확인할 수 없는 자료(D1NAMO)는 NA. 구간 번호 = recovery_uncertain_step.
#     none은 구간을 쓰지 않아 0(회복이 확실하다는 뜻 아님), D는 겹침 관측이 없어 0. end_status·회복·병합 판정은 바꾸지 않는다.
#     송신기 순서 분류 R1/R2/R3(recovery_uncertain_diag.csv)는 진단만(판정·시각 보정에 안 씀). 영향 가능 구간
#     (회복 관측, 구간 끝 + CONTROL_EVENT_POST_MIN]은 탐색 진단이며 실제 회복 시각이나 라벨 규칙이 아니다.
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\labeling\pilot_event_def.py selftest
#       합성 자료로 T0~T4 분류, G1~G4 처리, 측정 a·b·c, 경계 4종, P1/P2/P3, 4분 59초 간격, ECG 창, 대조 불변을 확인. 실패하면 종료 코드 1
#   .venv\Scripts\python.exe -B scripts\labeling\pilot_event_def.py run --tag test_20261118_b --patients physiocgm/<환자ID>,physiocgm/<환자ID>,d1namo/<환자ID>
#       지정 환자만. 출력 results/v2/pilot_event_<tag>/, data/processed/v2/pilot_event_<tag>/(이미 있으면 중단, 덮어쓰기 없음)
#   전체 19명은 --all 이 있어야 실행된다(CJ 별도 승인 후에만).
#   --clock none,B_flag,D_exclude(기본 셋 다), --clock-tag 20261118_b(계단 구간 표, validation.csv 전부 통과일 때만 사용)
#   --regress-prev clock_test_20261118_d(직전 실행 결과와 공통 환자의 기존 열을 식별 열 기준 비교, 빈 값이면 생략)
#
# 읽기(읽기만): data/processed/v2/unit4_full_20261117_a/cgm_observations.csv·hypo_runs.csv(단위 4 중간 결과),
#   results/v2/unit4_full_20261117_a/의 cgm_summary·events_summary·event_ecg·t_counts·controls(재현 대조),
#   results/ecg_quality/<dataset>_sessions.csv(ECG 시작·끝 시각, 가용성 조사 한정 재사용 승인),
#   results/v2/pilot_event_test_20261118_a/·data/processed/v2/pilot_event_test_20261118_a/(기존 2명 파일럿, 회귀 대조),
#   results/v2/pilot_event_test_20261118_b/·data/processed/v2/pilot_event_test_20261118_b/(기존 3명 파일럿, none 회귀 대조),
#   results/v2/clock_steps_20261118_b/validation.csv·data/processed/v2/clock_steps_20261118_b/clock_windows.csv(계단 구간)
#   data/PhysioCGM/<환자>/cgm.csv(읽기만, 회복 불확실 사건이 있을 때 진단 표의 송신기 순서 확인에만. 송신기 ID는 저장하지 않음)
# 읽지 않음: ECG 본문, 후보 R피크, block_valid(v1 품질), v1 라벨 표, 보호 자료
# 저장하지 않음: 예측 시점별 양성·음성 상태 표(학습 라벨이 될 수 있어 집계 수만 남김)
import argparse
import json
import platform
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import constants_v2 as C  # noqa: E402
import unit4_availability as U  # noqa: E402  (함수만 재사용, 파일은 수정하지 않음)
import clock_steps as K  # noqa: E402  (원본 송신기 시각 읽기 함수만 재사용)

UNIT4_TAG = "full_20261117_a"
UNIT4_RES = REPO_ROOT / "results" / "v2" / f"unit4_{UNIT4_TAG}"
UNIT4_PROC = REPO_ROOT / "data" / "processed" / "v2" / f"unit4_{UNIT4_TAG}"
OLD_PILOT_TAG = "test_20261118_a"   # 기존 2명 파일럿(회귀 대조용, 읽기만)
OLD_PILOT_RES = REPO_ROOT / "results" / "v2" / f"pilot_event_{OLD_PILOT_TAG}"
OLD_PILOT_PROC = REPO_ROOT / "data" / "processed" / "v2" / f"pilot_event_{OLD_PILOT_TAG}"
OUT_RESULTS = REPO_ROOT / "results" / "v2"
OUT_PROCESSED = REPO_ROOT / "data" / "processed" / "v2"
OLD_B_TAG = "test_20261118_b"       # 기존 3명 파일럿(none 회귀 대조용, 읽기만)
OLD_B_RES = OUT_RESULTS / f"pilot_event_{OLD_B_TAG}"
OLD_B_PROC = OUT_PROCESSED / f"pilot_event_{OLD_B_TAG}"
CLOCK_TAG = "20261118_b"            # 검증 통과한 계단 구간 표(공식 입력). 20261118_a(실패 실행)는 쓰지 않는다
CLOCK_LOCAL_MARGIN_MIN = max(C.RECOVERY_CANDIDATES_MIN)   # D에서 바뀐 사건은 제외 구간 ± 최대 R 안에 있어야 함(검사)
# 겹침 구간과 만나는 단위 4 묶음 수(A_pending·strict7.5, 묶음 [시작, 끝] ∩ 겹침 구간, 2026-11-18 읽기 전용 재검증 값). 추적 대상 수 검사에만 쓴다
CLOCK_TRACKED_EXPECTED = {("physiocgm", p): n for p, n in C.load_private("pilot_clock_tracked_expected", [])}   # 실제 값은 비공개 설정
REF_NOTE = "참고 계산값(a - 앞으로 간 계단 크기). 실제 회복시간 아님, 병합 판정에 쓰지 않음"
# 회복 불확실 표시를 확인할 수 있는 자료(송신기 시각 있음). 그 밖(D1NAMO)은 NA
RU_VERIFIABLE = ("physiocgm",)
RU_COLS = ("recovery_uncertain", "recovery_uncertain_step")
PREV_TAG = "clock_test_20261118_d"   # 직전 8명 실행(기존 열 회귀 대조용, 읽기만)
# 2026-11-19 읽기 전용 조사 값(B_flag, 주 CGM 조건, 측정 a·경계 lt). 검사에만 쓴다
#   병합 없음 N0/N5/N10/N15 회복 불확실 사건 수, P3 G1·G4 N15(R15~60 각각) 수, 병합 없음 N0 송신기 순서 분류 수
RU_EXPECTED_BASE = {("physiocgm", p): tuple(v) for p, v in C.load_private("pilot_ru_expected_base", [])}   # 실제 값은 비공개 설정
RU_EXPECTED_P3_N15 = {("physiocgm", p): n for p, n in C.load_private("pilot_ru_expected_p3_n15", [])}   # 실제 값은 비공개 설정
RU_EXPECTED_TT_BASE_N0 = {(ds, p): dict(v) for ds, p, v in C.load_private("pilot_ru_expected_tt_base_n0", [])}   # 실제 값은 비공개 설정
TT_CONT_MAX_S = 450     # 송신기 순서 진단에서 "이어진 관측"으로 보는 송신기 시각 간격 상한(초, 명목 5분 + 2.5분). 조사와 같은 값
MIN_NS = U.MIN_NS
RECENT_MIN = 5          # 예측 시점 분류의 최근 CGM 허용 시간: 단위 4 주 조건 5분만
NEAR_MIN = 1.0          # 경계 근처(|회복 - R| <= 1분) 집계
STEP = C.CGM_NOMINAL_STEP_MIN
MEAS = {m: m[0] for m in C.RECOVERY_MEASURES}          # 측정 이름 -> 연결 표 열 접미사(a·b·c)
MEAS_A, BOUND_LT = C.RECOVERY_MEASURES[0], C.BOUNDARY_VARIANTS[0]
UNC_TYPES = ("T1", "T1b", "T2", "T3")
LINK_TYPES = ("T0",) + UNC_TYPES
OUTCOMES = ("positive", "positive_start_uncertain", "negative", "ambiguous_short", "undecidable_persist", "undecidable_pending",
            "undecidable_gap", "in_event", "recent_hypo", "recent_pending", "no_recent")
MAIN = dict(mode="A_pending", gap="strict7.5", order="P3", G="G1", persist_min=15)
CTX_OLD = ["dataset", "patient", "mode", "gap", "persist_min", "order", "recovery_min", "G"]   # 기존 2명 파일럿 표의 열쇠
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")   # 검증된 기본 범주 팔레트 1~4번(고정 순서)
COLOR_TEXT, COLOR_TEXT2, COLOR_GRID, COLOR_SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


# ============================================================ CGM 상태·묶음 준비(단위 4 함수 재사용)
def clock_arrays(win, clock):
    """처리 방식별 계단 구간 배열(ns). none이거나 구간이 없으면 빈 배열(구간을 쓰지 않음).
    입력: 환자 1명의 clock_windows 행(kind overlap = 양 끝 포함, fake_gap = 양 끝 제외), clock 처리 방식.
    출력: dict(ovl_s, ovl_e, fake_s, fake_e, ovl_label(B overlap, D excluded), clock)."""
    e = np.array([], dtype="int64")
    label = "excluded" if clock == "D_exclude" else "overlap"
    if clock == "none" or win is None or not len(win):
        return dict(ovl_s=e, ovl_e=e, fake_s=e, fake_e=e, ovl_label=label, clock=clock, ovl_step=e)
    o, f = win[win["kind"] == "overlap"], win[win["kind"] == "fake_gap"]
    # clock_steps.py 구간 정의와 같은지 확인(겹침은 양 끝 포함, 가짜 결측은 양 끝 제외)
    if not (o["start_inclusive"].all() and o["end_inclusive"].all() and not f["start_inclusive"].any() and not f["end_inclusive"].any()):
        raise ValueError("clock_windows의 구간 경계 정의가 예상과 다르다")
    ns = lambda s: pd.to_datetime(s).to_numpy("datetime64[ns]").astype("int64")  # noqa: E731
    # 구간 번호(recovery_uncertain_step 기록용). 합성 시험 구간처럼 번호가 없으면 1부터 차례로
    step = o["step_no"].to_numpy("int64") if "step_no" in o.columns else np.arange(1, len(o) + 1, dtype="int64")
    return dict(ovl_s=ns(o["start"]), ovl_e=ns(o["end"]), fake_s=ns(f["start"]), fake_e=ns(f["end"]), ovl_label=label, clock=clock, ovl_step=step)


def _hit_window(cw, a, b):
    """닫힌 구간 [a, b]가 겹침(B)·제외(D) 구간과 만나는지."""
    return bool(((cw["ovl_s"] <= b) & (cw["ovl_e"] >= a)).any())


def _gap_kinds(cw, a, b):
    """관측 없는 열린 구간 (a, b)(끊김) 안에 있는 계단 구간 종류. 출력: "fake_gap", "excluded" 등을 +로 이은 문자열(없으면 "")."""
    k = []
    if ((cw["fake_s"] < b) & (cw["fake_e"] > a)).any():
        k.append("fake_gap")
    if ((cw["ovl_s"] < b) & (cw["ovl_e"] > a)).any():
        k.append(cw["ovl_label"])
    return "+".join(k)


def _in_windows_ns(t_ns, cw):
    """관측 시각이 겹침 구간(양 끝 포함) 안인지. 출력: bool 배열."""
    m = np.zeros(len(t_ns), bool)
    for s, e in zip(cw["ovl_s"], cw["ovl_e"]):
        m |= (t_ns >= s) & (t_ns <= e)
    return m


def run_clock_flags(runs, pt, cw):
    """묶음별 계단 표시: window = [시작, 끝]이 겹침·제외 구간과 만남, start/end = 끊김으로 시작·끝났고 그 끊김에 계단 구간이 있음.
    출력: (window bool 배열, start 문자열 배열, end 문자열 배열)."""
    n = len(runs)
    win = np.zeros(n, bool)
    st, en = np.full(n, "", dtype=object), np.full(n, "", dtype=object)
    if not (len(cw["ovl_s"]) or len(cw["fake_s"])):
        return win, st, en
    on, et, lh = runs["onset"].to_numpy("int64"), runs["end_time"].to_numpy("int64"), runs["last_hypo"].to_numpy("int64")
    es, su, pv = runs["end_status"].to_numpy(), runs["start_uncertain"].to_numpy(), runs["prev_time"].to_numpy(float)
    for i in range(n):
        win[i] = _hit_window(cw, on[i], et[i])
        if es[i] == "gap":
            j = int(np.searchsorted(pt, lh[i], "left"))
            en[i] = _gap_kinds(cw, lh[i], pt[j + 1])
        if su[i] == "after_gap":
            st[i] = _gap_kinds(cw, int(pv[i]), on[i])
    return win, st, en


def prepare(obs, mode, gap, clock="none", win=None):
    """정리된 CGM 관측으로 측정 시각 상태·연속 구간·저혈당 묶음·지속 판정과 연결 계산용 누적 배열을 만든다.
    입력: obs(단위 4 cgm_observations 형식), mode(A_pending/B_meaning), gap(strict7.5/v1_15),
      clock(none/B_flag/D_exclude), win(환자 1명 계단 구간, none이면 쓰지 않음). D는 겹침 구간 관측을 양쪽 시간대 모두 뺀다.
    출력: dict(pts, pt, ps, seg, runs, recs, qual{N}, qualc{N}, 누적 배열, 연결 캐시, cw(계단 구간), 묶음 계단 표시, n_obs_excluded)."""
    cw = clock_arrays(win, clock)
    n_excl = 0
    if clock == "D_exclude" and len(cw["ovl_s"]):
        m = _in_windows_ns(obs["time"].to_numpy("datetime64[ns]").astype("int64"), cw)
        n_excl = int(m.sum())
        obs = obs[~m].reset_index(drop=True)
    pts = U.build_points(obs, mode)
    pt, ps = pts["time"].to_numpy("int64"), pts["status"].to_numpy()
    seg = U.segment_ids(pt, gap)
    runs = U.find_runs(pt, ps, seg, pts["conflict"].to_numpy(), pts["has_low"].to_numpy())
    hi_t = np.unique(obs.loc[obs["kind"] == C.CGM_HIGH_TEXT, "time"].to_numpy("datetime64[ns]").astype("int64"))
    has_high = np.isin(pt, hi_t)
    pend = ps == "pending"
    split = pts["conflict_split"].to_numpy(bool)
    low_p = pend & pts["has_low"].to_numpy(bool) & ~split & ~has_high   # Low 보류만
    t2_p = pend & ~low_p                                                # High·70 걸친 충돌·그 밖 보류
    cum = lambda m: np.concatenate([[0], np.cumsum(m)])  # noqa: E731
    rw, rs, re_ = run_clock_flags(runs, pt, cw)
    return dict(cw=cw, run_window=rw, run_start_flag=rs, run_end_flag=re_, n_obs_excluded=n_excl,
                pts=pts, pt=pt, ps=ps, seg=seg, runs=runs, recs=runs.to_dict("records"),
                qual={N: U.qualify(runs, N, "time") for N in C.PERSIST_MIN}, qualc={N: U.qualify(runs, N, "count") for N in C.PERSIST_MIN},
                cp=cum(pend), ch=cum(ps == "hypo"), cn=cum(ps == "normal"), cl=cum(low_p), c2=cum(t2_p),
                c_high=cum(pend & has_high), c_split=cum(split), norm_idx=np.nonzero(ps == "normal")[0], low_idx=np.nonzero(low_p)[0], cache={})


def _stretch_sum(cg, idx):
    """연속(지점 번호가 이어지고 같은 CGM 구간) 관측 묶음별 첫~마지막 시각 차의 합(분). 관측되지 않은 시간은 넣지 않는다."""
    if len(idx) == 0:
        return 0.0
    brk = (np.diff(idx) != 1) | (cg["seg"][idx[1:]] != cg["seg"][idx[:-1]])
    st = np.concatenate([[0], np.nonzero(brk)[0] + 1])
    en = np.concatenate([np.nonzero(brk)[0], [len(idx) - 1]])
    return float((cg["pt"][idx[en]] - cg["pt"][idx[st]]).sum() / MIN_NS)


def link_info(cg, e_ns, e_status, o_ns):
    """앞 단위의 끝(e_ns, e_status)과 다음 저혈당 시작(o_ns) 사이 구간을 본다(캐시).
    출력: dict(type T0~T3, certain(= T0), r_a·r_b·r_c(분), low_hold_elapsed_min(T1만, 정상 회복시간 아님), 사이 관측 수 등)."""
    key = (e_ns, e_status, o_ns)
    if key in cg["cache"]:
        return cg["cache"][key]
    a = int(np.searchsorted(cg["pt"], e_ns, "left"))
    b = int(np.searchsorted(cg["pt"], o_ns, "left"))
    rec = e_status == "recovered"
    n_pend = int(cg["cp"][b] - cg["cp"][a])
    brk = bool(cg["seg"][a] != cg["seg"][b])
    n_norm, n_low, n_t2 = int(cg["cn"][b] - cg["cn"][a]), int(cg["cl"][b] - cg["cl"][a]), int(cg["c2"][b] - cg["c2"][a])
    certain = bool(rec and n_pend == 0 and not brk)
    if brk:
        typ = "T3"
    elif n_t2 > 0:
        typ = "T2"
    elif n_low > 0:
        typ = "T1" if n_norm == 0 else "T1b"
    else:
        typ = "T0" if certain else "Tx"   # Tx는 나오면 안 됨(검사에서 0건 확인)
    ni = cg["norm_idx"][np.searchsorted(cg["norm_idx"], a):np.searchsorted(cg["norm_idx"], b)]
    li = cg["low_idx"][np.searchsorted(cg["low_idx"], a):np.searchsorted(cg["low_idx"], b)]
    r_a = (o_ns - e_ns) / MIN_NS
    out = dict(type=typ, certain=certain, r_a=r_a, r_b=_stretch_sum(cg, ni), r_c=float(n_norm * STEP),
               low_hold_elapsed_min=r_a if typ == "T1" else np.nan,
               low_span_min=float((cg["pt"][li[-1]] - cg["pt"][li[0]]) / MIN_NS) if len(li) else np.nan,
               n_normal=n_norm, n_low=n_low, n_high=int(cg["c_high"][b] - cg["c_high"][a]), n_conflict_split=int(cg["c_split"][b] - cg["c_split"][a]),
               n_pending=n_pend, seg_break=brk, prev_end_status=e_status,
               n_hypo_between=float(cg["ch"][b] - cg["ch"][a]) if rec else np.nan)
    # 시각 계단 표시(병합 판정과 분리): type은 그대로 두고 base_type·clock_flag·clock_tc를 따로 둔다
    cw = cg["cw"]
    fl = []
    if _hit_window(cw, e_ns, o_ns):
        fl.append(cw["ovl_label"])
    if ((cw["fake_s"] < o_ns) & (cw["fake_e"] > e_ns)).any():
        fl.append("fake_gap")
    out.update(base_type=typ, clock_flag="+".join(fl), clock_tc=bool(fl))
    cg["cache"][key] = out
    return out


def below(r, R, bound):
    """경계 비교(반올림 없음). lt: r < R, le: r <= R, lt_minus1: r < R - 1, lt_plus1: r < R + 1."""
    if bound == "lt":
        return r < R
    if bound == "le":
        return r <= R
    if bound == "lt_minus1":
        return r < R - 1
    if bound == "lt_plus1":
        return r < R + 1
    raise ValueError(bound)


def merge_decision(li, R, G, measure=MEAS_A, bound=BOUND_LT):
    """병합 여부. 출력: (merge, uncertain_short). uncertain_short = 불확실 연결이고 회복(측정 방식) 짧음(G1·G4 표시 대상).
    G2는 측정 방식과 무관하게 기존 회복 a를 쓴다(CJ 결정). G4는 T1만 Low 보류 경과시간으로 판정한다."""
    if R is None:
        return False, False
    short = bool(below(li["r_" + MEAS[measure]], R, bound))
    if li["type"] == "T0":
        return short, False
    if G == "G2":
        return bool(below(li["r_a"], R, bound)), short
    if G == "G4" and li["type"] == "T1":
        return bool(below(li["low_hold_elapsed_min"], R, bound)), short
    return False, short


def unit_from_run(rec, i, own_qual):
    """묶음 1개를 사건 후보 단위로. 시각은 ns 정수."""
    u = dict(onset=int(rec["onset"]), last_hypo=int(rec["last_hypo"]), end_time=int(rec["end_time"]), end_status=rec["end_status"],
             start_uncertain=rec["start_uncertain"] or "", first_run=i, last_run=i, n_runs=1, obs_span_min=float(rec["span_min"]),
             n_obs=int(rec["n_obs"]), any_conflict=bool(rec["any_conflict"]), any_low=bool(rec["any_low"]), own_qual=own_qual,
             qual=own_qual, n_merge_uncertain=0, n_blip_links=0, indep_uncertain=False, flag_type="", prev_r_obs=np.nan, prev_certain=np.nan,
             prev_type="", n_clock_merge=0)
    for t in UNC_TYPES:
        u[f"n_merge_{t}"] = 0
    return u


def absorb(cur, nxt, li):
    """cur 단위에 nxt를 합친다(시작 시각은 cur 유지 = 최초 저혈당 관측)."""
    cur.update(last_hypo=nxt["last_hypo"], end_time=nxt["end_time"], end_status=nxt["end_status"], last_run=nxt["last_run"])
    for k in ("n_runs", "obs_span_min", "n_obs", "n_merge_uncertain", "n_blip_links") + tuple(f"n_merge_{t}" for t in UNC_TYPES):
        cur[k] += nxt[k]
    cur["any_conflict"] |= nxt["any_conflict"]
    cur["any_low"] |= nxt["any_low"]
    if not li["certain"]:
        cur["n_merge_uncertain"] += 1
        cur[f"n_merge_{li['type']}"] += 1
    cur["n_blip_links"] += int(li["n_hypo_between"] > 0) if np.isfinite(li["n_hypo_between"]) else 0
    # 시각 계단 표시 연결을 넘어 병합한 수(병합 판정은 바꾸지 않고 세기만)
    cur["n_clock_merge"] += nxt["n_clock_merge"] + int(li["clock_tc"])


def mark_prev(u, li, unc, G):
    flag = bool(G in ("G1", "G4") and unc)
    u.update(prev_r_obs=li["r_a"], prev_certain=float(li["certain"]), prev_type=li["type"], indep_uncertain=flag, flag_type=li["type"] if flag else "")


# ============================================================ 적용 순서별 사건 만들기
def build_base(cg, N):
    """병합 없음(단위 4와 같음): 모든 묶음이 단위, 지속 판정은 묶음별."""
    q = cg["qual"][N]
    return [unit_from_run(r, i, q[i]) for i, r in enumerate(cg["recs"])]


def _link_step(cg, prev, u, R, G, measure, bound):
    li = link_info(cg, prev["end_time"], prev["end_status"], u["onset"])
    return (li,) + merge_decision(li, R, G, measure, bound)


def build_p1(cg, N, R, G, measure=MEAS_A, bound=BOUND_LT):
    """P1 지속 -> 병합: 지속 충족 묶음만 사건 후보로 두고, 이웃 사건끼리 판정해 병합. 사이의 미충족 묶음은 무시(n_blip_links로 표시)."""
    q = cg["qual"][N]
    ev = []
    for i in np.nonzero(q == "yes")[0]:
        u = unit_from_run(cg["recs"][i], int(i), "yes")
        if ev:
            li, m, unc = _link_step(cg, ev[-1], u, R, G, measure, bound)
            if m:
                absorb(ev[-1], u, li)
                continue
            mark_prev(u, li, unc, G)
        ev.append(u)
    covered = np.zeros(len(q), bool)
    for u in ev:
        covered[u["first_run"]:u["last_run"] + 1] = True
    others = [unit_from_run(cg["recs"][i], i, q[i]) for i in range(len(q)) if not covered[i] and q[i] != "yes"]
    return sorted(ev + others, key=lambda u: u["onset"])


def merge_all(cg, R, G, measure=MEAS_A, bound=BOUND_LT):
    """P2 1단계: 모든 묶음을 판정해 병합(지속 판정 전). 출력: 단위 목록(qual 미정)."""
    units = []
    for i, r in enumerate(cg["recs"]):
        u = unit_from_run(r, i, None)
        if units:
            li, m, unc = _link_step(cg, units[-1], u, R, G, measure, bound)
            if m:
                absorb(units[-1], u, li)
                continue
            mark_prev(u, li, unc, G)
        units.append(u)
    return units


def build_p2(merged, N, how):
    """P2 2단계: 병합 단위의 지속 판정. how = elapsed(첫~마지막 <= 70 경과, 사이 정상 구간 포함) 또는 observed(묶음별 <= 70 관측 지속의 합)."""
    out = []
    for u in merged:
        v = dict(u)
        span = (v["last_hypo"] - v["onset"]) / MIN_NS if how == "elapsed" else v["obs_span_min"]
        v["qual"] = "yes" if span >= N else ("no" if v["end_status"] == "recovered" else "unknown")
        out.append(v)
    return out


def build_p3(cg, N, R, G, measure=MEAS_A, bound=BOUND_LT):
    """P3 시작 조건 + 회복 종료: 첫 묶음이 지속 N분을 충족해야 사건이 시작되고, 이후 묶음은 지속과 무관하게 연결 판정으로 같은 사건."""
    q = cg["qual"][N]
    units = []
    for i, r in enumerate(cg["recs"]):
        u = unit_from_run(r, i, q[i])
        if units:
            prev = units[-1]
            li, m, unc = _link_step(cg, prev, u, R, G, measure, bound)
            if prev["qual"] == "yes" and m:
                absorb(prev, u, li)
                continue
            mark_prev(u, li, unc, G)
        units.append(u)
    return units


def build_variant(cg, N, v, p2cache):
    """변형 하나의 단위 목록. v = (order, R, G, measure, bound)."""
    order, R, G, me, bo = v
    if order == "base":
        return build_base(cg, N)
    if order == "P1":
        return build_p1(cg, N, R, G, me, bo)
    if order == "P3":
        return build_p3(cg, N, R, G, me, bo)
    k = (R, G, me, bo)
    if k not in p2cache:
        p2cache[k] = merge_all(cg, R, G, me, bo)
    return build_p2(p2cache[k], N, "elapsed" if order == "P2_elapsed" else "observed")


BASE_V = ("base", None, "-", MEAS_A, BOUND_LT)


def variants_set1():
    """① 순서 4 x 회복 4 x G1~G4(측정 a, 경계 lt) + 병합 없음. 모든 CGM 처리 조합·N(기존 결과 회귀 포함)."""
    return [BASE_V] + [(o, R, G, MEAS_A, BOUND_LT) for o in C.EVENT_ORDER_VARIANTS for R in C.RECOVERY_CANDIDATES_MIN
                       for G in C.RECOVERY_GAP_VARIANTS_EXT]


def variants_set2():
    """② P3 x 회복 4 x (G1, G4) x 측정 3 x 경계 4 중 ①과 겹치지 않는 것. 주 CGM 조건에서만."""
    return [("P3", R, G, me, bo) for R in C.RECOVERY_CANDIDATES_MIN for G in ("G1", "G4") for me in C.RECOVERY_MEASURES
            for bo in C.BOUNDARY_VARIANTS if not (me == MEAS_A and bo == BOUND_LT)]


def t_set():
    """예측 시점·사건 ECG 집계 대상(주 CGM 조건 N15): 병합 없음, P3 x R x (G1, G4), P1·P2_observed x R x G1(측정 a, 경계 lt)."""
    s = [BASE_V] + [("P3", R, G, MEAS_A, BOUND_LT) for R in C.RECOVERY_CANDIDATES_MIN for G in ("G1", "G4")]
    s += [(o, R, "G1", MEAS_A, BOUND_LT) for o in ("P1", "P2_observed") for R in C.RECOVERY_CANDIDATES_MIN]
    return s


def units_df(units):
    cols = ["onset", "last_hypo", "end_time", "end_status", "start_uncertain", "first_run", "last_run", "n_runs", "obs_span_min", "n_obs",
            "any_conflict", "any_low", "own_qual", "qual", "n_merge_uncertain", "n_blip_links", "indep_uncertain", "flag_type",
            "prev_r_obs", "prev_certain", "prev_type"] + [f"n_merge_{t}" for t in UNC_TYPES] + ["n_clock_merge"]
    d = pd.DataFrame(units, columns=cols)
    return d.sort_values("onset", kind="stable").reset_index(drop=True)


# ============================================================ 회복 불확실 표시(판정과 무관, 표시·집계만)
def add_recovery_uncertain(cg, d, ds):
    """단위 표에 recovery_uncertain(1/0/NA)·recovery_uncertain_step(겹침 구간 번호, 없으면 "")을 붙인다. 다른 열은 바꾸지 않는다.
    1 = end_status recovered이고 end_time(최종 회복 관측 = 마지막 묶음의 첫 > 70)이 겹침 구간 [시작, 끝] 안.
    none(구간을 쓰지 않음)·구간 없는 환자는 0, 송신기 시각이 없는 자료(D1NAMO)는 NA. 입력: 준비 결과, 단위 표, dataset. 출력: 열이 붙은 단위 표."""
    n = len(d)
    if ds not in RU_VERIFIABLE:
        return d.assign(recovery_uncertain=pd.array([pd.NA] * n, dtype="Int64"), recovery_uncertain_step=[""] * n)
    cw = cg["cw"]
    ru, st = np.zeros(n, dtype="int64"), [""] * n
    if n and len(cw["ovl_s"]):
        et = d["end_time"].to_numpy("int64")
        rec = d["end_status"].to_numpy() == "recovered"
        hit = (cw["ovl_s"][None, :] <= et[:, None]) & (cw["ovl_e"][None, :] >= et[:, None]) & rec[:, None]
        ru = hit.any(axis=1).astype("int64")
        st = ["+".join(str(s) for s in cw["ovl_step"][h]) for h in hit]
    return d.assign(recovery_uncertain=pd.array(ru, dtype="Int64"), recovery_uncertain_step=st)


def _ru_ok(d, ctx):
    """회복 불확실 표시를 셀 수 있는지: 표시 열이 있고 확인 가능한 자료(송신기 시각 있음). 아니면 집계 열은 NA."""
    return "recovery_uncertain" in d.columns and ctx.get("dataset") in RU_VERIFIABLE


def recovery_impact_mask(T, cg, d):
    """회복 불확실 사건(지속 충족)의 영향 가능 구간 (회복 관측, 해당 겹침 구간 끝 + CONTROL_EVENT_POST_MIN]의 합집합에 드는 시점.
    탐색 진단일 뿐 실제 회복 시각·라벨 규칙이 아니다. 구간이 겹쳐도 한 시점은 한 번만 센다.
    출력: (mask bool 배열 또는 None(확인 불가), 구간 수, 비정상 구간 수(시작 >= 끝))."""
    if "recovery_uncertain" not in d.columns or d["recovery_uncertain"].isna().any():
        return None, 0, 0
    cw = cg["cw"]
    m = np.zeros(len(T), bool)
    ev = d[(d["qual"] == "yes") & (d["recovery_uncertain"] == 1)]
    n_bad = 0
    for et, sv in zip(ev["end_time"].to_numpy("int64"), ev["recovery_uncertain_step"]):
        steps = [int(x) for x in sv.split("+")]
        we = int(cw["ovl_e"][np.isin(cw["ovl_step"], steps)].max())
        hi = we + C.CONTROL_EVENT_POST_MIN * MIN_NS
        if not et < hi:
            n_bad += 1
            continue
        m |= (T > et) & (T <= hi)
    return m, len(ev), n_bad


def load_tt_rows(p):
    """원본 cgm.csv EGV 행을 송신기별 송신기 시각 순서로(읽기만). 송신기 시각은 순서 확인에만 쓴다. 송신기 ID는 번호로만 둔다."""
    r = K.load_clock_rows(p)
    r["val"] = pd.to_numeric(r["raw_value"], errors="coerce")
    r["low"] = (r["val"] <= C.HYPO_MGDL) | (r["raw_value"] == C.CGM_LOW_TEXT)
    r = r.sort_values(["tx_no", "tt", "file_index"], kind="stable").reset_index(drop=True)
    r["disp_ns"] = r["disp"].to_numpy("datetime64[ns]").astype("int64")
    return r


def tt_order_class(r, lh_ns, end_ns):
    """사건의 마지막 <= 70 관측과 최종 회복 관측을 송신기 순서로 비교(진단만, 판정·시각 보정에 안 씀).
    R1 = 회복 관측이 송신기 순서상 바로 다음 관측, R2 = 송신기 순서상 다음 관측도 <= 70(Low 포함),
    R3 = 다음 관측은 > 70이지만 회복 관측과 다른 행, ambiguous = 마지막 <= 70 관측 행을 하나로 정할 수 없음, no_next = 같은 송신기 다음 관측 없음.
    tt_hypo_continues_min = 송신기 순서로 <= 70이 더 이어진 시간(참고, 실제 시각 아님)."""
    out = dict(tt_class="ambiguous", tt_next_value="", tt_next_gap_s=np.nan, tt_hypo_continues_min=np.nan)
    lh = np.nonzero(((r["disp_ns"] == lh_ns) & r["low"]).to_numpy())[0]
    if len(lh) != 1:
        return out
    i = int(lh[0])
    tx, tt, low = r["tx_no"].to_numpy(), r["tt"].to_numpy(), r["low"].to_numpy(bool)
    nx = i + 1 if i + 1 < len(r) and tx[i + 1] == tx[i] else None
    en = np.nonzero(((r["disp_ns"] == end_ns) & (r["val"] > C.HYPO_MGDL)).to_numpy())[0]
    if nx is None:
        out["tt_class"] = "no_next"
    elif len(en) == 1 and nx == int(en[0]):
        out["tt_class"] = "R1"
    elif low[nx]:
        out["tt_class"] = "R2"
    else:
        out["tt_class"] = "R3"
    if nx is not None:
        out.update(tt_next_value=str(r.at[nx, "raw_value"]), tt_next_gap_s=float(tt[nx] - tt[i]))
    j = i
    while j + 1 < len(r) and tx[j + 1] == tx[i] and tt[j + 1] - tt[j] <= TT_CONT_MAX_S and low[j + 1]:
        j += 1
    out["tt_hypo_continues_min"] = float((tt[j] - tt[i]) / 60)
    return out


def recovery_checks_accumulate(cg, d, clock, ru_ok, T, cnt):
    """변형 하나의 회복 불확실 표시 점검 값을 누적한다(환자당 한 번 보고).
    none·D는 0이어야 함, 확인 불가 자료는 모두 NA, 표시는 recovered에만, 표시 사건은 사건 [시작, 끝]이 겹침 구간과 만남(event_window 부분집합),
    영향 가능 구간은 시작 < 끝."""
    ruv = d["recovery_uncertain"]
    cnt["n_variants"] += 1
    if not ru_ok:
        cnt["unverifiable_not_na"] += int(ruv.notna().sum())
        return
    m1 = (ruv == 1).fillna(False).to_numpy(bool)
    n1 = int(m1.sum())
    cnt[f"n_flag_{clock}"] += n1
    cnt["flag_not_recovered"] += int((m1 & (d["end_status"].to_numpy() != "recovered")).sum())
    cnt["flag_step_missing"] += int(sum(1 for f, s in zip(m1, d["recovery_uncertain_step"]) if f != (s != "")))
    if n1:
        on, et = d["onset"].to_numpy("int64")[m1], d["end_time"].to_numpy("int64")[m1]
        cnt["flag_outside_event_window"] += int(sum(not _hit_window(cg["cw"], a, b) for a, b in zip(on, et)))
        _, n_iv, n_bad = recovery_impact_mask(T, cg, d)
        cnt["impact_intervals"] += n_iv
        cnt["impact_interval_bad"] += n_bad


def recovery_checks_report(cnt, ru_ok, ds, p, rows):
    """recovery_checks_accumulate 누적 값을 검사 행으로 남긴다."""
    tgt = f"{ds}/{p} ({cnt['n_variants']}개 변형)"
    if not ru_ok:
        chk(rows, "ru_unverifiable_all_na", tgt, 0, cnt["unverifiable_not_na"])
        return
    chk(rows, "ru_none_zero", tgt, 0, cnt["n_flag_none"])
    chk(rows, "ru_D_exclude_zero", tgt, 0, cnt["n_flag_D_exclude"])
    chk(rows, "ru_only_recovered", tgt, 0, cnt["flag_not_recovered"])
    chk(rows, "ru_step_iff_flag", tgt, 0, cnt["flag_step_missing"])
    chk(rows, "ru_subset_of_event_window", tgt, 0, cnt["flag_outside_event_window"])
    chk(rows, "ru_impact_interval_valid", f"{tgt}, 구간 {cnt['impact_intervals']}개", 0, cnt["impact_interval_bad"])


def recovery_diag_rows(flagged, ds, p):
    """회복 불확실 사건 진단 행. flagged = [(ctx, onset, last_hypo, end_time, step)] (ns). 같은 (마지막 <= 70, 회복) 쌍은 한 번만 분류한다."""
    if not flagged:
        return []
    r = load_tt_rows(p)
    cache, rows = {}, []
    for ctx, on, lh, et, st in flagged:
        if (lh, et) not in cache:
            cache[(lh, et)] = tt_order_class(r, lh, et)
        rows.append(dict(**ctx, onset=pd.Timestamp(on), last_hypo=pd.Timestamp(lh), end_time=pd.Timestamp(et), recovery_uncertain_step=st,
                         **cache[(lh, et)], note="송신기 순서 진단만(판정·시각 보정에 쓰지 않음)"))
    return rows


# ============================================================ 집계 함수
def pre_short_info(cg, d):
    """사건(yes)마다 직전 묶음이 사건에 속하지 않으면 그 연결 정보. 출력: DataFrame[dist_a, type, short_span_min, shift_if_included_min](없으면 NaN)."""
    in_event = np.zeros(len(cg["recs"]), bool)
    ev = d[d["qual"] == "yes"]
    for f, l in zip(ev["first_run"], ev["last_run"]):
        in_event[f:l + 1] = True
    rows = []
    for f, on in zip(ev["first_run"].to_numpy(), ev["onset"].to_numpy("int64")):
        if f > 0 and not in_event[f - 1]:
            r = cg["recs"][f - 1]
            li = link_info(cg, int(r["end_time"]), r["end_status"], int(on))
            rows.append(dict(dist_a=li["r_a"], type=li["type"], short_span_min=float(r["span_min"]), shift_if_included_min=(on - int(r["onset"])) / MIN_NS))
        else:
            rows.append(dict(dist_a=np.nan, type="", short_span_min=np.nan, shift_if_included_min=np.nan))
    return pd.DataFrame(rows, columns=["dist_a", "type", "short_span_min", "shift_if_included_min"])


def event_summary(cg, d, ctx):
    """변형 하나의 사건 수·신뢰성·지속 분포 요약(기존 열 유지 + 유형별 열)."""
    ev = d[d["qual"] == "yes"]
    el = (ev["last_hypo"] - ev["onset"]) / MIN_NS
    ob = ev["obs_span_min"]
    te = (ev["end_time"] - ev["onset"]) / MIN_NS
    ps = pre_short_info(cg, d)
    pre = np.where(ps["type"].to_numpy() == "T0", ps["dist_a"].to_numpy(float), np.nan)
    day = pd.to_datetime(ev["onset"].to_numpy("int64")).hour >= C.DAY_START_HOUR
    elv, obv = el.to_numpy(float), ob.to_numpy(float)
    share = np.where(elv > 0, 1 - obv / np.where(elv > 0, elv, 1), 0.0)
    q = lambda s, x: float(np.quantile(s, x)) if len(s) else np.nan  # noqa: E731
    N = ctx["persist_min"]
    row = dict(**ctx, n_units=len(d), n_events=len(ev), n_events_start_certain=int((ev["start_uncertain"] == "").sum()),
               n_start_uncertain=int((ev["start_uncertain"] != "").sum()), n_end_unknown=int((ev["end_status"] != "recovered").sum()),
               n_indep_uncertain=int(ev["indep_uncertain"].sum()), n_events_merged=int((ev["n_runs"] > 1).sum()),
               n_runs_absorbed=int((ev["n_runs"] - 1).sum()), n_merge_across_uncertain=int(ev["n_merge_uncertain"].sum()),
               n_blip_links=int(ev["n_blip_links"].sum()), n_with_conflict=int(ev["any_conflict"].sum()), n_with_low=int(ev["any_low"].sum()),
               n_qual_no=int((d["qual"] == "no").sum()), n_qual_unknown=int((d["qual"] == "unknown").sum()),
               n_day=int(day.sum()), n_night=int((~day).sum()),
               elapsed_median=q(el, 0.5), elapsed_p75=q(el, 0.75), elapsed_max=q(el, 1.0),
               observed_median=q(ob, 0.5), observed_p75=q(ob, 0.75), observed_max=q(ob, 1.0), to_end_median=q(te, 0.5))
    for R in C.RECOVERY_CANDIDATES_MIN:
        row[f"n_preceded_short_run_lt{R}"] = int((pre < R).sum())
    for t in UNC_TYPES:
        row[f"n_indep_uncertain_{t}"] = int((ev["flag_type"] == t).sum())
        row[f"n_merge_{t}"] = int(ev[f"n_merge_{t}"].sum())
    row.update(n_record_start=int((ev["start_uncertain"] == "record_start").sum()), n_record_end=int((ev["end_status"] == "record_end").sum()),
               n_start_after_pending=int((ev["start_uncertain"] == "after_pending").sum()), n_start_after_gap=int((ev["start_uncertain"] == "after_gap").sum()),
               normal_share_median=q(share, 0.5), normal_share_max=q(share, 1.0), n_normal_share_ge50=int((share >= 0.5).sum()),
               n_elapsed_only=int(((elv >= N) & (obv < N)).sum()))
    row.update(clock_summary(cg, d, ev))
    # 회복 불확실(표시만): 포함·제외 사건 수. 확인 불가 자료는 NA
    if _ru_ok(d, ctx):
        nru = int((ev["recovery_uncertain"] == 1).sum())
        row.update(n_recovery_uncertain=nru, n_events_excl_recovery_uncertain=len(ev) - nru,
                   n_recovered_excl_recovery_uncertain=int((ev["end_status"] == "recovered").sum()) - nru)
    else:
        row.update(n_recovery_uncertain=np.nan, n_events_excl_recovery_uncertain=np.nan, n_recovered_excl_recovery_uncertain=np.nan)
    return row


def clock_event_flags(cg, d):
    """사건(yes)별 시각 계단 표시. prev = 바로 앞 단위(지속 충족 여부 무관)의 끝 -> 이 사건 시작 연결의 clock_flag.
    출력: DataFrame[window, prev_flag, start_flag, end_flag](사건 순서)."""
    cols = ["window", "prev_flag", "start_flag", "end_flag"]
    cw = cg["cw"]
    yes = np.nonzero(d["qual"].to_numpy() == "yes")[0]
    if not (len(cw["ovl_s"]) or len(cw["fake_s"])):
        return pd.DataFrame(dict(window=np.zeros(len(yes), bool), prev_flag="", start_flag="", end_flag=""), index=range(len(yes)), columns=cols)
    on, et, es = d["onset"].to_numpy("int64"), d["end_time"].to_numpy("int64"), d["end_status"].to_numpy()
    fr, lr = d["first_run"].to_numpy(int), d["last_run"].to_numpy(int)
    rows = []
    for k in yes:
        pf = link_info(cg, int(et[k - 1]), es[k - 1], int(on[k]))["clock_flag"] if k > 0 else ""
        rows.append(dict(window=_hit_window(cw, on[k], et[k]), prev_flag=pf, start_flag=cg["run_start_flag"][fr[k]], end_flag=cg["run_end_flag"][lr[k]]))
    return pd.DataFrame(rows, columns=cols)


def clock_summary(cg, d, ev):
    """사건 수 표에 붙일 시각 계단 표시 열(n_clock_*). none·구간 없는 환자는 모두 0.
    n_clock_free_events = 표시가 하나도 없는 사건 수(불확실 범위의 참고값, 바로잡은 사건 수 아님)."""
    f = clock_event_flags(cg, d)
    mg = ev["n_clock_merge"].to_numpy(int)
    has = lambda s, k: s.str.split("+").apply(lambda x: k in x).to_numpy(bool) if len(s) else np.zeros(0, bool)  # noqa: E731
    anyf = f["window"].to_numpy(bool) | (f["prev_flag"] != "").to_numpy() | (f["start_flag"] != "").to_numpy() | \
        (f["end_flag"] != "").to_numpy() | (mg > 0)
    return dict(n_clock_event_window=int(f["window"].sum()), n_clock_prev_link=int((f["prev_flag"] != "").sum()),
                n_clock_prev_overlap=int(has(f["prev_flag"], "overlap").sum()), n_clock_prev_excluded=int(has(f["prev_flag"], "excluded").sum()),
                n_clock_prev_fake_gap=int(has(f["prev_flag"], "fake_gap").sum()), n_clock_start_flag=int((f["start_flag"] != "").sum()),
                n_clock_end_flag=int((f["end_flag"] != "").sum()), n_clock_merge=int(mg.sum()), n_clock_events_merged=int((mg > 0).sum()),
                n_clock_any=int(anyf.sum()), n_clock_free_events=int(len(ev) - anyf.sum()))


def crosswalk(base_d, d, ctx):
    """병합 없음(같은 mode·gap·N) 사건과 변형 사건의 대응: 시작 시각 유지·이동·새 사건, 기준 사건 흡수·탈락."""
    b = base_d[base_d["qual"] == "yes"]["onset"].to_numpy("int64")
    v = d[d["qual"] == "yes"]
    von, vlh = v["onset"].to_numpy("int64"), v["last_hypo"].to_numpy("int64")
    j = np.searchsorted(von, b, "right") - 1
    cont = (j >= 0) & (b <= vlh[np.where(j >= 0, j, 0)]) if len(von) else np.zeros(len(b), bool)
    same_onset = cont & np.isin(b, von)
    first_of = np.zeros(len(von), np.int64) - 1
    for k in np.nonzero(cont)[0]:
        if first_of[j[k]] < 0:
            first_of[j[k]] = b[k]
    same_v = np.isin(von, b)
    shifted = (~same_v) & (first_of >= 0)
    shift_min = (first_of[shifted] - von[shifted]) / MIN_NS
    return dict(**ctx, n_base_events=len(b), n_events=len(von), n_same_onset=int(same_v.sum()), n_shifted_earlier=int(shifted.sum()),
                shift_median_min=float(np.median(shift_min)) if len(shift_min) else np.nan,
                shift_max_min=float(shift_min.max()) if len(shift_min) else np.nan,
                n_new=int(((~same_v) & (first_of < 0)).sum()),
                n_base_kept_as_onset=int(same_onset.sum()), n_base_absorbed=int((cont & ~same_onset).sum()) - int(shifted.sum()),
                n_base_first_of_shifted=int(shifted.sum()), n_base_dropped=int((~cont).sum()))


def event_ecg_rows(us, ue, d, ctx):
    """사건별 [시작 - H - L, 시작 - H) ECG 시간상 확보(지평 x 입력 길이)."""
    ev = d[d["qual"] == "yes"]
    on = ev["onset"].to_numpy("int64")
    cert = (ev["start_uncertain"] == "").to_numpy()
    flag = ev["indep_uncertain"].to_numpy(bool)
    ok_ru = _ru_ok(d, ctx)
    ru = (ev["recovery_uncertain"] == 1).fillna(False).to_numpy(bool) if ok_ru else np.zeros(len(ev), bool)
    rows = []
    for H in C.HORIZONS_MIN:
        for L in C.ECG_INPUT_CANDIDATES_MIN:
            st, _ = U.ecg_window_status(us, ue, on - (H + L) * MIN_NS, on - H * MIN_NS)
            f = st == "full"
            rows.append(dict(**ctx, horizon_min=H, input_min=L, n_events=len(on), n_ecg_full=int(f.sum()),
                             n_ecg_full_certain_start=int((f & cert).sum()), n_ecg_full_indep_uncertain=int((f & flag).sum()),
                             n_ecg_full_recovery_uncertain=int((f & ru).sum()) if ok_ru else np.nan))
    return rows


def t_level_rows(T, cg, grid_ecg, d, ctx):
    """예측 시점 분류(단위 4 classify_times, 최근 CGM 5분) 후 입력 길이별 ECG 시간상 확보 집계. 시점별 상태는 저장하지 않는다."""
    q = d["qual"].to_numpy()
    yes_c = (q == "yes") & (d["start_uncertain"].to_numpy() == "")
    oy = d["onset"].to_numpy("int64")[yes_c]
    fl = d["indep_uncertain"].to_numpy(bool)[yes_c]
    near, _, _ = recovery_impact_mask(T, cg, d)   # 회복 불확실 영향 가능 시점(탐색 진단, None = 확인 불가)
    rows = []
    for H in C.HORIZONS_MIN:
        res = U.classify_times(T, cg["pt"], cg["ps"], cg["seg"], d, q, RECENT_MIN, H)
        pos = res == "positive"
        ev_idx = np.searchsorted(oy, T, "right")
        for L in C.ECG_INPUT_CANDIDATES_MIN:
            full = grid_ecg[L] == "full"
            ids = ev_idx[pos & full]
            bc = np.bincount(ids, minlength=len(oy)) if len(ids) else np.zeros(len(oy), int)
            row = dict(**ctx, horizon_min=H, input_min=L, n_grid_t=len(T), n_positive_all=int(pos.sum()), n_negative_all=int((res == "negative").sum()),
                       n_pos_events_full=int((bc > 0).sum()), max_pos_windows_per_event=int(bc.max()) if len(bc) else 0,
                       n_pos_full_indep_uncertain=int(fl[ids].sum()) if len(ids) else 0)
            for o in OUTCOMES:
                row[f"n_{o}_full"] = int(((res == o) & full).sum())
            row.update(n_grid_t_near_recovery_uncertain=int(near.sum()) if near is not None else np.nan,
                       n_grid_t_near_recovery_uncertain_full=int((near & full).sum()) if near is not None else np.nan)
            rows.append(row)
    return rows


def run_case_rows(cg, ctx):
    """묶음 단위 경계 사례 집계(변형과 무관)."""
    r = cg["runs"]
    row = dict(**ctx, n_runs=len(r), n_single_obs=int((r["n_obs"] == 1).sum()))
    for s in ("recovered", "gap", "pending", "record_end"):
        row[f"n_end_{s}"] = int((r["end_status"] == s).sum())
    for s in ("after_gap", "after_pending", "record_start"):
        row[f"n_start_{s}"] = int((r["start_uncertain"] == s).sum())
    row.update(n_with_conflict=int(r["any_conflict"].sum()), n_with_low=int(r["any_low"].sum()))
    row.update(n_clock_run_window=int(cg["run_window"].sum()), n_clock_run_start_flag=int((cg["run_start_flag"] != "").sum()),
               n_clock_run_end_flag=int((cg["run_end_flag"] != "").sum()), n_clock_obs_excluded=cg["n_obs_excluded"])
    for N in C.PERSIST_MIN:
        a, b = cg["qual"][N], cg["qualc"][N]
        row[f"n_time_no_count_yes_{N}"] = int(((b == "yes") & (a != "yes")).sum())
    return row


def link_tables(cg, ctx):
    """이웃 묶음 사이 연결 표(모든 묶음, 지속 15분 충족 묶음끼리)와 요약.
    출력: (연결 목록, 유형 요약 행, 측정 x R 경계 행, G2·G4 후보 비교 행)."""
    out, types, meas, gcmp = [], [], [], []
    sets = {"all_runs": np.arange(len(cg["recs"])), "qual15_runs": np.nonzero(cg["qual"][15] == "yes")[0]}
    for name, idx in sets.items():
        L = []
        for a, b in zip(idx[:-1], idx[1:]):
            ra, rb = cg["recs"][a], cg["recs"][b]
            li = link_info(cg, int(ra["end_time"]), ra["end_status"], int(rb["onset"]))
            L.append(dict(**ctx, link_set=name, prev_run=int(a), next_run=int(b), prev_end=pd.Timestamp(int(ra["end_time"])),
                          next_onset=pd.Timestamp(int(rb["onset"])), r_obs=li["r_a"], **li))
        out += L
        df = pd.DataFrame(L)
        for t in LINK_TYPES + ("Tx",):
            x = df[df["type"] == t] if len(df) else df
            row = dict(**ctx, link_set=name, type=t, n_links=len(x))
            if len(x):
                for k in ("r_a", "r_b", "r_c", "low_hold_elapsed_min"):
                    row[f"{k}_median"] = float(x[k].median())
                row.update(n_low_between=int(x["n_low"].sum()), n_high_between=int(x["n_high"].sum()), n_conflict_between=int(x["n_conflict_split"].sum()))
                for R in C.RECOVERY_CANDIDATES_MIN:
                    row[f"n_r_a_lt{R}"] = int((x["r_a"] < R).sum())
                    row[f"n_obs_b_ge{R}"] = int((x["r_b"] >= R).sum())   # 관측된 회복(b)이 R 이상(불확실 유형에서는 "관측상 충족" 표시)
                row["n_clock_flag"] = int(x["clock_tc"].sum())   # 이 유형 중 시각 계단 표시 연결(TC)
            types.append(row)
        if not len(df):
            continue
        t0 = df[df["type"] == "T0"]
        for me in C.RECOVERY_MEASURES:
            col = "r_" + MEAS[me]
            for R in C.RECOVERY_CANDIDATES_MIN:
                r = t0[col]
                row = dict(**ctx, link_set=name, measure=me, recovery_min=R, n_T0=len(t0), n_eq=int((r == R).sum()),
                           n_near=int(((r - R).abs() <= NEAR_MIN).sum()))
                for bo in C.BOUNDARY_VARIANTS:
                    row[f"n_merge_{bo}"] = int(below(r, R, bo).sum())
                if me != MEAS_A:
                    row["n_disagree_with_a_lt"] = int((below(r, R, "lt") != below(t0["r_a"], R, "lt")).sum())
                meas.append(row)
        unc = df[df["type"] != "T0"]
        for R in C.RECOVERY_CANDIDATES_MIN:
            g2 = below(unc["r_a"], R, "lt")
            g4 = (unc["type"] == "T1") & below(unc["low_hold_elapsed_min"].fillna(np.inf), R, "lt")
            row = dict(**ctx, link_set=name, recovery_min=R, n_uncertain=len(unc), n_g2_merge=int(g2.sum()), n_g4_merge=int(g4.sum()),
                       n_g4_not_in_g2=int((g4 & ~g2).sum()))
            for t in UNC_TYPES:
                row[f"n_g2_merge_{t}"] = int((g2 & (unc["type"] == t)).sum())
                row[f"n_g4_merge_{t}"] = int((g4 & (unc["type"] == t)).sum())
            gcmp.append(row)
    return out, types, meas, gcmp


# ============================================================ 단위 4 재현 대조(기존과 같음)
def chk(rows, name, target, expected, got):
    ok = bool(expected == got)
    rows.append(dict(check=name, target=target, expected=expected, got=got, ok=ok))
    return ok


def repro_runs(cg, u4runs, ctx, rows):
    """다시 만든 묶음이 단위 4 hypo_runs.csv와 같은지(시작·마지막·개수·끝 상태·지속 판정)."""
    tgt = f"{ctx['dataset']}/{ctx['patient']} {ctx['mode']} {ctx['gap']}"
    h = u4runs[(u4runs["dataset"] == ctx["dataset"]) & (u4runs["patient"] == ctx["patient"]) & (u4runs["mode"] == ctx["mode"]) &
               (u4runs["gap"] == ctx["gap"])].reset_index(drop=True)
    r = cg["runs"]
    if not chk(rows, "runs_n", tgt, len(h), len(r)):
        return
    same = (pd.to_datetime(h["onset"]).to_numpy("datetime64[ns]").astype("int64") == r["onset"].to_numpy("int64")).all() and \
           (pd.to_datetime(h["last_hypo"]).to_numpy("datetime64[ns]").astype("int64") == r["last_hypo"].to_numpy("int64")).all() and \
           (h["n_obs"].to_numpy() == r["n_obs"].to_numpy()).all() and (h["end_status"].to_numpy() == r["end_status"].to_numpy()).all()
    chk(rows, "runs_rows_same", tgt, True, bool(same))
    qs = all((h[f"qual_time_{N}"].to_numpy() == cg["qual"][N]).all() and (h[f"qual_count_{N}"].to_numpy() == cg["qualc"][N]).all()
             for N in C.PERSIST_MIN)
    chk(rows, "runs_qual_same", tgt, True, bool(qs))


def repro_events(base_d, u4ev, ctx, N, rows):
    """병합 없음 사건 수·시작 불확실·끝 미상·재발 표시 수가 단위 4 events_summary와 같은지."""
    tgt = f"{ctx['dataset']}/{ctx['patient']} {ctx['mode']} {ctx['gap']} N{N}"
    e = u4ev[(u4ev["dataset"] == ctx["dataset"]) & (u4ev["patient"] == ctx["patient"]) & (u4ev["mode"] == ctx["mode"]) &
             (u4ev["gap"] == ctx["gap"]) & (u4ev["persist_min"] == N)].iloc[0]
    ev = base_d[base_d["qual"] == "yes"]
    on, en = ev["onset"].to_numpy("int64"), ev["end_time"].to_numpy("int64")
    gp = (on[1:] - en[:-1]) / MIN_NS
    chk(rows, "events_n", tgt, int(e["n_events"]), len(ev))
    chk(rows, "events_start_uncertain", tgt, int(e["n_start_uncertain"]), int((ev["start_uncertain"] != "").sum()))
    chk(rows, "events_end_unknown", tgt, int(e["n_end_unknown"]), int((ev["end_status"] != "recovered").sum()))
    chk(rows, "events_qual_unknown", tgt, int(e["n_qual_unknown"]), int((base_d["qual"] == "unknown").sum()))
    chk(rows, "relapse_le30", tgt, int(e["n_relapse_le30"]), int((gp <= C.RELAPSE_MARK_MIN[0]).sum()))
    chk(rows, "relapse_le60", tgt, int(e["n_relapse_le60"]), int((gp <= C.RELAPSE_MARK_MIN[1]).sum()))


def repro_event_ecg(eer, u4ee, ctx, N, rows):
    """입력 5분·병합 없음의 사건별 ECG 확보 수가 단위 4 event_ecg와 같은지."""
    for H in C.HORIZONS_MIN:
        e = u4ee[(u4ee["dataset"] == ctx["dataset"]) & (u4ee["patient"] == ctx["patient"]) & (u4ee["mode"] == ctx["mode"]) &
                 (u4ee["gap"] == ctx["gap"]) & (u4ee["persist_min"] == N) & (u4ee["horizon_min"] == H)].iloc[0]
        g = [r for r in eer if r["horizon_min"] == H and r["input_min"] == C.ECG_INPUT_MIN][0]
        chk(rows, "event_ecg_full", f"{ctx['dataset']}/{ctx['patient']} {ctx['mode']} {ctx['gap']} N{N} H{H}", int(e["n_ecg_full"]), g["n_ecg_full"])


def repro_t(tr, u4t, ctx, N, rows):
    """입력 5분·병합 없음·최근 CGM 5분의 예측 시점 결과(ECG full)가 단위 4 t_counts와 같은지(결과 범주별)."""
    sel = u4t[(u4t["dataset"] == ctx["dataset"]) & (u4t["patient"] == ctx["patient"]) & (u4t["mode"] == ctx["mode"]) &
              (u4t["gap"] == ctx["gap"]) & (u4t["persist_min"] == N) & (u4t["recent_min"] == RECENT_MIN) & (u4t["ecg"] == "full")]
    for H in C.HORIZONS_MIN:
        exp = sel[sel["horizon_min"] == H].groupby("outcome")["n"].sum()
        g = [r for r in tr if r["horizon_min"] == H and r["input_min"] == C.ECG_INPUT_MIN][0]
        same = all(int(exp.get(o, 0)) == g[f"n_{o}_full"] for o in OUTCOMES)
        chk(rows, "t_outcomes_ecg_full", f"{ctx['dataset']}/{ctx['patient']} {ctx['mode']} {ctx['gap']} N{N} H{H}", True, bool(same))


# ============================================================ 기존 2명 파일럿 회귀 대조
def load_old_pilot(patients):
    """기존 2명 파일럿 결과(읽기만). 대상 환자 중 기존 결과에 있는 환자만. 출력: dict 또는 None."""
    if not OLD_PILOT_RES.exists():
        return None
    rd = lambda p: pd.read_csv(p, dtype={"patient": str}, keep_default_na=False, na_values=[""])  # noqa: E731
    old = {n: rd(OLD_PILOT_RES / f"{n}.csv") for n in ("event_counts", "crosswalk", "event_ecg", "t_counts")}
    old["links"] = rd(OLD_PILOT_PROC / "links.csv")
    ev = rd(OLD_PILOT_PROC / "events_variants.csv")
    keep = {f"{d}/{p}" for d, p in patients}
    for k in list(old):
        old[k] = old[k][(old[k]["dataset"] + "/" + old[k]["patient"]).isin(keep)].reset_index(drop=True)
    ev = ev[(ev["dataset"] + "/" + ev["patient"]).isin(keep)]
    evd = {}
    for key, g in ev.groupby(CTX_OLD, sort=False):
        evd[tuple(key)] = (pd.to_datetime(g["onset"]).to_numpy("datetime64[ns]").astype("int64"),
                           pd.to_datetime(g["end_time"]).to_numpy("datetime64[ns]").astype("int64"), g["n_runs"].to_numpy(int))
    old["events"] = evd
    old["patients"] = sorted(set(old["event_counts"]["dataset"] + "/" + old["event_counts"]["patient"]))
    return old


def _same_values(a, b):
    """두 열 값이 같은지(수치는 상대 1e-12, NaN끼리는 같음; 그 밖은 문자열 비교)."""
    an, bn = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    if an.notna().sum() == a.notna().sum() and bn.notna().sum() == b.notna().sum():
        return np.isclose(an.to_numpy(float), bn.to_numpy(float), rtol=1e-12, atol=1e-9, equal_nan=True)
    return (a.fillna("").astype(str) == b.fillna("").astype(str)).to_numpy()


def regress_table(new, old, keys, name, rows, expect_all):
    """기존 표의 모든 열이 새 결과(측정 a·경계 lt)에서 같은지. expect_all = 기존 행이 모두 새 결과에 있어야 하는지."""
    n = new[(new["measure"] == MEAS_A) & (new["boundary"] == BOUND_LT)].drop(columns=["measure", "boundary"])
    m = old.merge(n, on=keys, how="left", suffixes=("_old", ""), indicator=True)
    found = (m["_merge"] == "both").to_numpy()
    m = m[found].reset_index(drop=True)
    n_found = int(found.sum())
    bad = np.zeros(len(m), bool)
    bad_cols = []
    for c in [c for c in old.columns if c not in keys]:
        if c not in n.columns:
            bad_cols.append(f"{c}(없음)")
            continue
        s = _same_values(m[c + "_old"], m[c])
        if (~s).any():
            bad_cols.append(c)
        bad |= ~s
    if expect_all:
        chk(rows, f"regress_{name}_rows_found", f"기존 2명 파일럿 {name}", len(old), n_found)
    else:
        rows.append(dict(check=f"regress_{name}_rows_found", target=f"기존 {len(old)}행 중 축소 집계와 겹치는 행", expected=">0", got=n_found,
                         ok=n_found > 0))
    chk(rows, f"regress_{name}_rows_mismatch", f"기존 2명 파일럿 {name} ({n_found}행 비교)" + (" 열: " + ",".join(bad_cols[:8]) if bad_cols else ""),
        0, int(bad.sum()))


# ============================================================ 환자 1명 처리
def p3_pre_short_row(ps, ctx):
    """P3(및 병합 없음) 사건의 직전 미충족 묶음 영향 요약(사건 시작 시각은 바꾸지 않음)."""
    has = (ps["type"] != "").to_numpy()
    R = ctx["recovery_min"] if ctx["recovery_min"] > 0 else max(C.RECOVERY_CANDIDATES_MIN)
    dist = ps["dist_a"].to_numpy(float)
    win = has & (dist < R)
    typ = ps["type"].to_numpy()
    row = dict(**{k: ctx[k] for k in CTX_OLD}, clock=ctx.get("clock", "none"), n_events=len(ps), n_pre_short_any=int(has.sum()), window_min=R,
               n_pre_short_within=int(win.sum()),
               n_pre_short_within_T0=int((win & (typ == "T0")).sum()), n_pre_short_within_uncertain=int((win & (typ != "T0")).sum()),
               shift_if_included_median=float(np.median(ps["shift_if_included_min"].to_numpy()[win])) if win.any() else np.nan,
               shift_if_included_max=float(np.max(ps["shift_if_included_min"].to_numpy()[win])) if win.any() else np.nan,
               short_span_median=float(np.median(ps["short_span_min"].to_numpy()[win])) if win.any() else np.nan)
    for r in C.RECOVERY_CANDIDATES_MIN:
        row[f"n_pre_short_T0_lt{r}"] = int((has & (typ == "T0") & (dist < r)).sum())
    return row


def p2_share_row(ev, ctx):
    """P2 사건의 정상 혈당 포함 비율(1 - 관측 <= 70 지속 / 첫~마지막 경과) 요약."""
    el = ((ev["last_hypo"] - ev["onset"]) / MIN_NS).to_numpy(float)
    ob = ev["obs_span_min"].to_numpy(float)
    sh = np.where(el > 0, 1 - ob / np.where(el > 0, el, 1), 0.0)
    N = ctx["persist_min"]
    q = lambda x: float(np.quantile(sh, x)) if len(sh) else np.nan  # noqa: E731
    return dict(**{k: ctx[k] for k in CTX_OLD}, clock=ctx.get("clock", "none"), n_events=len(ev), n_merged=int((ev["n_runs"] > 1).sum()),
                share_median=q(0.5), share_p90=q(0.9),
                share_max=q(1.0), n_share_gt0=int((sh > 0).sum()), n_share_ge50=int((sh >= 0.5).sum()), n_elapsed_only=int(((el >= N) & (ob < N)).sum()))


def _cmp_rows(a, b):
    """두 행 목록(같은 순서로 만든 것)을 시각 계단 열(clock, clock_*, n_clock_*)을 빼고 비교. 출력: (행 수 a, 행 수 b, 다른 행 수)."""
    A = a if isinstance(a, pd.DataFrame) else pd.DataFrame(a)
    B = b if isinstance(b, pd.DataFrame) else pd.DataFrame(b)
    if len(A) != len(B):
        return len(A), len(B), max(len(A), len(B))
    # 회복 불확실 열(recovery_uncertain*)도 표시라서 B·D와 none 비교에서 뺀다
    drop = lambda df: df.drop(columns=[c for c in df.columns if c == "clock" or c.startswith(("clock_", "n_clock_")) or  # noqa: E731
                                       "recovery_uncertain" in c]).reset_index(drop=True)
    A, B = drop(A), drop(B)
    if list(A.columns) != list(B.columns):
        return len(A), len(B), len(A)
    bad = np.zeros(len(A), bool)
    for c in A.columns:
        bad |= ~_same_values(A[c], B[c])
    return len(A), len(B), int(bad.sum())


CLOCK_CMP_TABLES = ("event_counts", "crosswalk", "event_ecg", "t_counts", "controls", "run_cases", "links", "link_types", "measure_compare",
                    "g_compare", "p3_pre_short", "p2_normal_share", "events")


def d_exclusion_checks(cg, ctx, rows):
    """D_exclude 한 조합 점검: 제외 구간 안 관측 0, 구간 양쪽 관측 사이 끊김, 제외 구간을 가로지르는 연결은 모두 T3·excluded 표시."""
    cw = cg["cw"]
    if not len(cw["ovl_s"]):
        return
    tgt = f"{ctx['dataset']}/{ctx['patient']} {ctx['mode']} {ctx['gap']}"
    pt, seg = cg["pt"], cg["seg"]
    chk(rows, "D_no_obs_in_window", tgt, 0, int(_in_windows_ns(pt, cw).sum()))
    n_both, n_brk = 0, 0
    for s, e in zip(cw["ovl_s"], cw["ovl_e"]):
        i, j = int(np.searchsorted(pt, s, "left")) - 1, int(np.searchsorted(pt, e, "right"))
        if i >= 0 and j < len(pt):
            n_both += 1
            n_brk += int(seg[i] != seg[j])
    chk(rows, "D_break_at_each_window", tgt, n_both, n_brk)
    rec = cg["recs"]
    lis = [link_info(cg, int(a["end_time"]), a["end_status"], int(b["onset"])) for a, b in zip(rec[:-1], rec[1:])]
    ex = [x for x in lis if "excluded" in x["clock_flag"].split("+")]
    chk(rows, "D_excluded_links_T3", f"{tgt} ({len(ex)}개)", len(ex), sum(1 for x in ex if x["type"] == "T3"))


def compare_clocks(out, ev_sets, win, ds, p, clocks):
    """처리 방식 사이 비교: B는 모든 표가 none과 같아야(표시 열 제외), 구간 없는 환자는 D도 같아야, none은 표시 0,
    D에서 바뀐 사건은 제외 구간 ± 최대 R 안. 비교 결과는 clock_compare 행으로도 남긴다."""
    tgt = f"{ds}/{p}"
    n_win = 0 if win is None else len(win)
    rows = out["checks"]
    tabs = {t: (pd.concat(out[t], ignore_index=True) if t == "events" and out[t] else pd.DataFrame(out[t])) for t in CLOCK_CMP_TABLES}
    for t, df in tabs.items():
        if not len(df) or "clock" not in df.columns:
            continue
        base = df[df["clock"] == "none"]
        for c in clocks:
            if c == "none":
                continue
            na, nb, nbad = _cmp_rows(base, df[df["clock"] == c])
            out["clock_compare"].append(dict(dataset=ds, patient=p, n_windows=n_win, clock=c, table=t, n_rows_none=na, n_rows_clock=nb, n_rows_diff=nbad))
            if c == "B_flag" or n_win == 0:
                chk(rows, f"{c}_equals_none_{t}", f"{tgt} (none {na}행, {c} {nb}행)", 0, nbad)
    ec, lk = tabs["event_counts"], tabs["links"]
    flag_cols = [c for c in ec.columns if c.startswith("n_clock_") and c != "n_clock_free_events"]
    for c in clocks:
        zero_expected = c == "none" or n_win == 0
        if not zero_expected:
            continue
        e = ec[ec["clock"] == c]
        nflag = int(e[flag_cols].to_numpy().sum()) + int((lk[lk["clock"] == c]["clock_flag"] != "").sum()) if len(lk) else int(e[flag_cols].to_numpy().sum())
        chk(rows, f"clock_flags_zero_{c}", f"{tgt} ({'none' if c == 'none' else '구간 없음'})", 0, nflag)
    if n_win and "D_exclude" in clocks:
        o = win[win["kind"] == "overlap"]
        s = pd.to_datetime(o["start"]).to_numpy("datetime64[ns]").astype("int64") - CLOCK_LOCAL_MARGIN_MIN * MIN_NS
        e = pd.to_datetime(o["end"]).to_numpy("datetime64[ns]").astype("int64") + CLOCK_LOCAL_MARGIN_MIN * MIN_NS
        n_diff, n_far, n_var = 0, 0, 0
        for k, (on, en) in ev_sets.items():
            if k[0] != "D_exclude":
                continue
            bon, ben = ev_sets[("none",) + k[1:]]
            a, b = set(zip(bon.tolist(), ben.tolist())), set(zip(on.tolist(), en.tolist()))
            dif = a ^ b
            n_var += int(bool(dif))
            n_diff += len(dif)
            n_far += sum(1 for x, y in dif if not ((s <= y) & (e >= x)).any())
        chk(rows, "D_changes_within_window_pm_R", f"{tgt} (바뀐 사건 {n_diff}개, 변형 {n_var}개, 여유 {CLOCK_LOCAL_MARGIN_MIN}분)", 0, n_far)


# ============================================================ 8명 실행용 진단(판정 로직과 무관, 집계만)
def _ns(s):
    return pd.to_datetime(s).to_numpy("datetime64[ns]").astype("int64")


def tracked_runs(u4runs, ds, p, win):
    """추적 대상 = 단위 4 hypo_runs(주 CGM 조건) 중 [시작, 끝]이 겹침 구간(뒤로 간 계단, 양 끝 포함)과 만나는 묶음.
    출력: DataFrame(단위 4 열 + run_no(환자·조건 안 순번 = 다시 만든 묶음 번호), window_steps(만나는 계단 번호))."""
    h = u4runs[(u4runs["dataset"] == ds) & (u4runs["patient"] == p) & (u4runs["mode"] == MAIN["mode"]) & (u4runs["gap"] == MAIN["gap"])].reset_index(drop=True)
    o = win[win["kind"] == "overlap"] if win is not None and len(win) else None
    if o is None or not len(o) or not len(h):
        return h.iloc[0:0].assign(run_no=pd.Series(dtype=int), window_steps=pd.Series(dtype=str))
    on, et = _ns(h["onset"]), _ns(h["end_time"])
    s, e, st = _ns(o["start"]), _ns(o["end"]), o["step_no"].to_numpy()
    hit = (s[None, :] <= et[:, None]) & (e[None, :] >= on[:, None])
    keep = np.nonzero(hit.any(axis=1))[0]
    t = h.iloc[keep].copy()
    t["run_no"] = keep
    t["window_steps"] = ["+".join(str(x) for x in st[hit[i]]) for i in keep]
    return t.reset_index(drop=True)


def _relation(n_kept, n_hit, n_runs_in, solo_each):
    """묶음 -> 사건 대응 상태(일대일을 강제하지 않음). removed = 묶음의 <= 70 관측이 모두 제외(D), no_event = 사건에 안 들어감,
    1:1, many:1 = 다른 단위 4 묶음과 한 사건, 1:many = 이 묶음만 든 사건 여러 개(분리), many:many = 그 밖."""
    if n_kept == 0:
        return "removed"
    if n_hit == 0:
        return "no_event"
    if n_hit == 1:
        return "1:1" if n_runs_in == 1 else "many:1"
    return "1:many" if solo_each else "many:many"


def clock_impact_rows(tr, store, cgs, ds, p):
    """추적 묶음별·처리 방식별·N별·변형별 사건 대응. 묶음의 <= 70 관측 시각(none 기준)이 어느 사건(지속 충족) [시작, 마지막 <= 70] 안에 드는지로 판단.
    입력: tracked_runs 결과, store[(clock, N, order, R)] = 단위 표, cgs[clock] = 주 CGM 조건 준비 결과. 출력: 행 목록."""
    rows = []
    if not len(tr):
        return rows
    cn = cgs["none"]
    pt, ps = cn["pt"], cn["ps"]
    ron, rlh = cn["runs"]["onset"].to_numpy("int64"), cn["runs"]["last_hypo"].to_numpy("int64")
    times = {}
    for _, r in tr.iterrows():
        a, b = int(np.searchsorted(pt, _ns([r["onset"]])[0], "left")), int(np.searchsorted(pt, _ns([r["last_hypo"]])[0], "right"))
        times[int(r["run_no"])] = pt[a:b][ps[a:b] == "hypo"]
    base_sets = {}
    for (clock, N, order, R), d in store.items():
        ev = d[d["qual"] == "yes"]
        on, lh, et = ev["onset"].to_numpy("int64"), ev["last_hypo"].to_numpy("int64"), ev["end_time"].to_numpy("int64")
        f = clock_event_flags(cgs[clock], d)
        flag = f["window"].to_numpy(bool) | (f["prev_flag"] != "").to_numpy() | (f["start_flag"] != "").to_numpy() | \
            (f["end_flag"] != "").to_numpy() | (ev["n_clock_merge"].to_numpy(int) > 0)
        for _, r in tr.iterrows():
            rn = int(r["run_no"])
            tm = times[rn]
            kept = tm[np.isin(tm, cgs[clock]["pt"])] if clock == "D_exclude" else tm
            j = np.searchsorted(on, kept, "right") - 1
            inside = (j >= 0) & (kept <= lh[np.clip(j, 0, None)]) if len(on) else np.zeros(len(kept), bool)
            hits = np.unique(j[inside])
            runs_each = [int(((ron <= lh[h]) & (rlh >= on[h])).sum()) for h in hits]
            runs_union = int(np.logical_or.reduce([(ron <= lh[h]) & (rlh >= on[h]) for h in hits]).sum()) if len(hits) else 0
            rel = _relation(len(kept), len(hits), runs_union, all(x == 1 for x in runs_each))
            hs = tuple((int(on[h]), int(et[h])) for h in hits)
            if clock == "none":
                base_sets[(N, order, R, rn)] = hs
            rows.append(dict(dataset=ds, patient=p, run_no=rn, run_onset=r["onset"], run_last_hypo=r["last_hypo"], run_end_time=r["end_time"],
                             run_end_status=r["end_status"], run_n_obs=int(r["n_obs"]), run_span_min=float(r["span_min"]), window_steps=r["window_steps"],
                             u4_qual=str(r[f"qual_time_{N}"]), clock=clock, persist_min=N, order=order, recovery_min=R, G="-" if order == "base" else "G1",
                             n_hypo_obs=len(tm), n_hypo_obs_kept=len(kept), n_obs_in_events=int(inside.sum()), n_hit_events=len(hits),
                             n_u4_runs_in_hit_events=runs_union, relation=rel,
                             hit_event_onsets=";".join(str(pd.Timestamp(x)) for x, _ in hs), n_hit_events_clock_flag=int(flag[hits].sum()) if len(hits) else 0,
                             same_events_as_none=hs == base_sets.get((N, order, R, rn))))
    return rows


def forward_step_rows(links, win, ds, p):
    """앞으로 간 계단(가짜 결측)을 가로지르는 연결(모든 묶음 사이, none 연결 표) 진단.
    r_a = 기존 회복 a(표시 시각 기준), fake_step_total_min = 가로지른 계단 크기 합, ref_a_minus_step_min = 참고 계산값(실제 회복시간 아님, 판정에 안 씀)."""
    rows = []
    if win is None or not len(win):
        return rows
    f, o = win[win["kind"] == "fake_gap"], win[win["kind"] == "overlap"]
    if not len(f):
        return rows
    fs, fe, fh, fn = _ns(f["start"]), _ns(f["end"]), f["window_h"].to_numpy(float), f["step_no"].to_numpy()
    os_, oe = _ns(o["start"]), _ns(o["end"])
    for x in links:
        if x["link_set"] != "all_runs":
            continue
        pe, no = pd.Timestamp(x["prev_end"]).value, pd.Timestamp(x["next_onset"]).value
        hit = (fs < no) & (fe > pe)
        if not hit.any():
            continue
        step_min = float(fh[hit].sum() * 60)
        rows.append(dict(dataset=ds, patient=p, mode=x["mode"], gap=x["gap"], prev_run=x["prev_run"], next_run=x["next_run"], prev_end=x["prev_end"],
                         next_onset=x["next_onset"], type=x["type"], certain=x["certain"], r_a_min=x["r_a"], n_fake_steps=int(hit.sum()),
                         fake_step_nos="+".join(str(v) for v in fn[hit]), fake_step_total_min=step_min,
                         also_crosses_overlap=bool(((os_ <= no) & (oe >= pe)).any()), ref_a_minus_step_min=x["r_a"] - step_min, ref_note=REF_NOTE))
    return rows


def align_uncertain_rows(cg, win, ds, p):
    """기존 ALIGN_UNCERTAIN과 새 계단 표시의 관계(주 CGM 조건 묶음 기준). 파일럿은 계단 구간만 세므로 둘 다에 걸린 묶음도 한 번만 센다.
    n_align_only = ALIGN_UNCERTAIN 범위에만 걸리고 계단 겹침 구간에는 안 걸리는 묶음(계단 표시로 대신할 때 빠지는 묶음). 출력: 행 목록."""
    rows = []
    for dsa, pa, a, b in C.ALIGN_UNCERTAIN:
        if dsa != ds or pa != p:
            continue
        r = cg["runs"]
        on, et = r["onset"].to_numpy("int64"), r["end_time"].to_numpy("int64")
        in_al = (on <= pd.Timestamp(b).value) & (et >= pd.Timestamp(a).value)
        o = win[win["kind"] == "overlap"] if win is not None and len(win) else win
        cov = 0 if o is None or not len(o) else int(((pd.to_datetime(o["start"]) >= pd.Timestamp(a)) & (pd.to_datetime(o["end"]) <= pd.Timestamp(b))).sum())
        cw = clock_arrays(win, "B_flag")
        in_w = np.array([_hit_window(cw, x, y) for x, y in zip(on, et)], bool) if len(on) else np.zeros(0, bool)
        rows.append(dict(dataset=ds, patient=p, align_range=f"{a}~{b}", n_clock_windows_inside=cov, n_runs_align=int(in_al.sum()),
                         n_runs_clock_window=int(in_w.sum()), n_runs_both=int((in_al & in_w).sum()), n_align_only=int((in_al & ~in_w).sum()),
                         note="파일럿은 계단 구간만 쓰고 ALIGN_UNCERTAIN은 세지 않음(이중 집계 없음)"))
    return rows


def impact_checks(rows, tr, ds, p, out_checks):
    """추적 대상 수(단위 4 재검증 값), none 병합 없음 대응(지속 충족 = 1:1, 아니면 no_event), B 대응 = none 대응."""
    tgt = f"{ds}/{p}"
    if (ds, p) in CLOCK_TRACKED_EXPECTED:
        chk(out_checks, "impact_tracked_runs_n", tgt, CLOCK_TRACKED_EXPECTED[(ds, p)], len(tr))
    df = pd.DataFrame(rows)
    if not len(df):
        return
    b = df[(df["clock"] == "none") & (df["order"] == "base")]
    exp = np.where(b["u4_qual"] == "yes", "1:1", "no_event")
    chk(out_checks, "impact_none_base_relation", f"{tgt} ({len(b)}행)", 0, int((b["relation"].to_numpy() != exp).sum()))
    bb = df[df["clock"] == "B_flag"]
    if len(bb):
        chk(out_checks, "impact_B_same_events_as_none", f"{tgt} ({len(bb)}행)", 0, int((~bb["same_events_as_none"].astype(bool)).sum()))


def process_patient(ds, p, obs_all, sessions, u4, old, clocks=("none",), win=None):
    """환자 1명: 시각 계단 처리 방식 x CGM 처리 조합·N·변형별 사건·연결·ECG 확보·예측 시점 집계·재현·회귀 대조.
    단위 4 재현·기존 2명 회귀는 none에서만 한다(B·D는 none과 비교)."""
    key = dict(dataset=ds, patient=p)
    obs = obs_all[(obs_all["dataset"] == ds) & (obs_all["patient"] == p)].drop(columns=["dataset", "patient"]).reset_index(drop=True)
    out = defaultdict(list)
    cs = u4["cgm_summary"]
    chk(out["checks"], "obs_rows", f"{ds}/{p}", int(cs[(cs.dataset == ds) & (cs.patient == p)]["n_obs_after_dedup"].iloc[0]), len(obs))
    ut = np.unique(obs["time"].to_numpy("datetime64[ns]").astype("int64"))
    T = U.grid_times(ut)
    us, ue, _ = U.ecg_union(ds, p, sessions)
    grid_ecg = {L: U.ecg_window_status(us, ue, T - L * MIN_NS, T)[0] for L in C.ECG_INPUT_CANDIDATES_MIN}
    for L, st in grid_ecg.items():
        out["grid_ecg"].append(dict(**key, input_min=L, n_grid_t=len(T), **{f"n_{k}": int((st == k).sum()) for k in ("full", "partial_edge", "partial_break", "none")},
                                    share_full=float((st == "full").mean())))
    tset = set(t_set())
    in_old = old is not None and f"{ds}/{p}" in old["patients"]
    n_ev_cmp, n_ev_bad = 0, 0
    ev_sets, impact_store, cgs_main = {}, {}, {}
    ru_cnt, ru_flagged = defaultdict(int), []   # 회복 불확실 점검 누적, 진단 대상(B·주 CGM 조건·측정 a·경계 lt·병합 없음/P3 G1·G4)
    ru_ok = ds in RU_VERIFIABLE
    for clock in clocks:
        for mode, gv in [(m, g) for m in C.LOW_HIGH_MODES for g in C.GAP_VARIANTS]:
            is_none = clock == "none"
            ctx0 = dict(**key, clock=clock, mode=mode, gap=gv)
            cg = prepare(obs, mode, gv, clock, win)
            if is_none:
                repro_runs(cg, u4["hypo_runs"], ctx0, out["checks"])
            if clock == "D_exclude":
                d_exclusion_checks(cg, ctx0, out["checks"])
            out["run_cases"].append(run_case_rows(cg, ctx0))
            lk, lt_, lm, lg = link_tables(cg, ctx0)
            out["links"] += lk
            out["link_types"] += lt_
            out["measure_compare"] += lm
            out["g_compare"] += lg
            n_t1 = sum(1 for x in lk if x["link_set"] == "all_runs" and x["type"] == "T1")
            chk(out["checks"], "link_type_Tx_zero", f"{ds}/{p} {clock} {mode} {gv}", 0, sum(1 for x in lk if x["type"] == "Tx"))
            chk(out["checks"], "g4_subset_of_g2", f"{ds}/{p} {clock} {mode} {gv}", 0, int(sum(r["n_g4_not_in_g2"] for r in lg)))
            main_cg = mode == MAIN["mode"] and gv == MAIN["gap"]
            if main_cg and is_none:
                out["_main"] = dict(cg=cg, obs=obs)
            if main_cg:
                cgs_main[clock] = cg
            p2cache = {}
            variants = variants_set1() + (variants_set2() if main_cg else [])
            for N in C.PERSIST_MIN:
                base_d, g1_onsets = None, {}
                for v in variants:
                    order, R, G, me, bo = v
                    ctx = dict(**ctx0, persist_min=N, order=order, recovery_min=R if R is not None else -1, G=G, measure=me, boundary=bo)
                    d = add_recovery_uncertain(cg, units_df(build_variant(cg, N, v, p2cache)), ds)
                    ev = d[d["qual"] == "yes"]
                    if order == "base":
                        base_d = d
                        if is_none:
                            repro_events(d, u4["events_summary"], ctx0, N, out["checks"])
                    erow = event_summary(cg, d, ctx)
                    out["event_counts"].append(erow)
                    recovery_checks_accumulate(cg, d, clock, ru_ok, T, ru_cnt)
                    if clock == "B_flag" and main_cg and me == MEAS_A and bo == BOUND_LT and (ds, p) in RU_EXPECTED_BASE:
                        if order == "base":
                            chk(out["checks"], "ru_expected_base", f"{ds}/{p} N{N}", RU_EXPECTED_BASE[(ds, p)][C.PERSIST_MIN.index(N)],
                                erow["n_recovery_uncertain"])
                        elif order == "P3" and G in ("G1", "G4") and N == 15:
                            chk(out["checks"], "ru_expected_p3_n15", f"{ds}/{p} {G} R{R}", RU_EXPECTED_P3_N15[(ds, p)], erow["n_recovery_uncertain"])
                    if ru_ok and clock == "B_flag" and main_cg and me == MEAS_A and bo == BOUND_LT and \
                            (order == "base" or (order == "P3" and G in ("G1", "G4"))):
                        fx = ev[ev["recovery_uncertain"] == 1]
                        vctx = dict(dataset=ds, patient=p, clock=clock, mode=mode, gap=gv, persist_min=N, order=order,
                                    recovery_min=R if R is not None else -1, G=G)
                        ru_flagged += [(vctx, int(a), int(b), int(c), s) for a, b, c, s in
                                       zip(fx["onset"], fx["last_hypo"], fx["end_time"], fx["recovery_uncertain_step"])]
                    out["crosswalk"].append(crosswalk(base_d, d, ctx))
                    on = ev["onset"].to_numpy("int64")
                    ev_sets[(clock, mode, gv, N, v)] = (on, ev["end_time"].to_numpy("int64"))
                    a_lt = me == MEAS_A and bo == BOUND_LT
                    if main_cg and a_lt and (order == "base" or (order == "P3" and G == "G1")):
                        impact_store[(clock, N, order, R if R is not None else -1)] = d
                    if a_lt:
                        if G == "G1":
                            g1_onsets[(order, R)] = on
                        tg = f"{ds}/{p} {clock} {mode} {gv} N{N} {order} R{R}"
                        if G == "G3":
                            chk(out["checks"], "g3_equals_g1_events", tg, True, bool(np.array_equal(g1_onsets[(order, R)], on)))
                        if G == "G4" and n_t1 == 0:
                            chk(out["checks"], "g4_equals_g1_without_T1", tg, True, bool(np.array_equal(g1_onsets[(order, R)], on)))
                        okey = tuple(ctx[k] for k in CTX_OLD)
                        if is_none and in_old and okey in old["events"]:
                            o_on, o_en, o_nr = old["events"][okey]
                            n_ev_cmp += 1
                            n_ev_bad += int(not (np.array_equal(o_on, on) and np.array_equal(o_en, ev["end_time"].to_numpy("int64")) and
                                                 np.array_equal(o_nr, ev["n_runs"].to_numpy(int))))
                    main15 = main_cg and N == MAIN["persist_min"]
                    in_t = main15 and v in tset
                    if main15 and a_lt and order in ("base", "P3") and G in ("-", "G1", "G4"):
                        out["p3_pre_short"].append(p3_pre_short_row(pre_short_info(cg, d), ctx))
                    if main_cg and a_lt and order.startswith("P2") and G == "G1":
                        out["p2_normal_share"].append(p2_share_row(ev, ctx))
                    if in_t:
                        ps = pre_short_info(cg, d)
                        out["events"].append(ev.reset_index(drop=True).join(ps.add_prefix("pre_")).assign(**ctx))
                    if order == "base" or in_t:
                        eer = event_ecg_rows(us, ue, d, ctx)
                        out["event_ecg"] += eer
                        tr = t_level_rows(T, cg, grid_ecg, d, ctx)
                        out["t_counts"] += tr
                        if order == "base" and is_none:
                            repro_event_ecg(eer, u4["event_ecg"], ctx0, N, out["checks"])
                            repro_t(tr, u4["t_counts"], ctx0, N, out["checks"])
                    # 정상 대조 후보(단위 4 잠정 규칙): 병합 없음은 단위 4와 대조, 주 CGM 조건 N15 병합 변형은 불변 확인
                    if (order == "base" and N == 15) or (main15 and a_lt and order in ("P3", "P2_elapsed") and G in ("G1", "G2", "G4")):
                        near, _, _ = recovery_impact_mask(T, cg, d)
                        for rng in (False, True):
                            cm = U.control_mask(T, cg["pts"], cg["seg"], d, rng)
                            row = dict(**ctx, range="70-180" if rng else ">70", n_cgm_control_t=int(cm.sum()),
                                       n_control_t_ecg_full_5=int((cm & (grid_ecg[5] == "full")).sum()))
                            # 회복 불확실 영향 가능 구간 안의 대조 후보(탐색 진단, 제외 규칙 아님). 확인 불가 자료는 NA
                            row.update(n_control_t_near_recovery_uncertain=int((cm & near).sum()) if near is not None else np.nan,
                                       n_control_t_near_recovery_uncertain_ecg_full_5=int((cm & near & (grid_ecg[5] == "full")).sum())
                                       if near is not None else np.nan)
                            out["controls"].append(row)
                            if order == "base" and is_none:
                                u = u4["controls"]
                                e = u[(u.dataset == ds) & (u.patient == p) & (u["mode"] == mode) & (u.gap == gv) & (u["range"] == row["range"])].iloc[0]
                                chk(out["checks"], "controls_n", f"{ds}/{p} {mode} {gv} {row['range']}", int(e["n_cgm_control_t"]), row["n_cgm_control_t"])
                                chk(out["checks"], "controls_ecg_full", f"{ds}/{p} {mode} {gv} {row['range']}", int(e["n_control_t_ecg_full"]),
                                    row["n_control_t_ecg_full_5"])
                            elif order != "base":
                                bc = [r for r in out["controls"] if r["clock"] == clock and r["mode"] == mode and r["gap"] == gv and r["order"] == "base"
                                      and r["range"] == row["range"]][0]
                                chk(out["checks"], "controls_invariant", f"{ds}/{p} {clock} {mode} {gv} {order} R{R} {G} {row['range']}",
                                    bc["n_cgm_control_t"], row["n_cgm_control_t"])
    compare_clocks(out, ev_sets, win, ds, p, clocks)
    # 회복 불확실 점검과 송신기 순서 진단
    recovery_checks_report(ru_cnt, ru_ok, ds, p, out["checks"])
    if ru_ok:
        dg = recovery_diag_rows(ru_flagged, ds, p)
        out["recovery_uncertain_diag"] += dg
        if (ds, p) in RU_EXPECTED_BASE:
            b0 = [x for x in dg if x["order"] == "base" and x["persist_min"] == 0]
            got = {k: sum(1 for x in b0 if x["tt_class"] == k) for k in ("R1", "R2", "R3", "ambiguous", "no_next")}
            exp = {k: RU_EXPECTED_TT_BASE_N0.get((ds, p), {}).get(k, 0) for k in got}
            chk(out["checks"], "ru_tt_class_base_n0", f"{ds}/{p} {exp}", True, got == exp)
    # 8명 실행용 진단(집계만): 추적 묶음 대응, 앞으로 간 계단 연결, ALIGN_UNCERTAIN 관계
    tr = tracked_runs(u4["hypo_runs"], ds, p, win)
    ir = clock_impact_rows(tr, impact_store, cgs_main, ds, p)
    out["clock_impact"] += ir
    impact_checks(ir, tr, ds, p, out["checks"])
    fw = forward_step_rows([x for x in out["links"] if x["clock"] == "none"], win, ds, p)
    out["forward_step_diag"] += fw
    if fw:
        chk(out["checks"], "forward_links_T3", f"{ds}/{p} ({len(fw)}개 연결, 모든 CGM 조건)", len(fw), sum(1 for x in fw if x["type"] == "T3"))
    al = align_uncertain_rows(cgs_main["none"], win, ds, p)
    out["align_check"] += al
    for x in al:
        chk(out["checks"], "align_uncertain_covered_by_clock_window", f"{ds}/{p} {x['align_range']}", True, x["n_clock_windows_inside"] >= 1)
    if in_old:
        chk(out["checks"], "regress_events_onset_end_nruns", f"{ds}/{p} ({n_ev_cmp}개 변형 비교)", 0, n_ev_bad)
        chk(out["checks"], "regress_events_variants_compared", f"{ds}/{p}", int(sum(1 for k in old["events"] if k[0] == ds and k[1] == p)), n_ev_cmp)
        ol = old["links"]
        ol = ol[(ol.dataset == ds) & (ol.patient == p)]
        nl = pd.DataFrame(out["links"])
        nl = nl[nl["clock"] == "none"]
        m = ol.merge(nl, on=["dataset", "patient", "mode", "gap", "link_set", "prev_run", "next_run"], suffixes=("_old", ""))
        same = np.isclose(m["r_obs_old"].to_numpy(float), m["r_a"].to_numpy(float), rtol=0, atol=1e-9) & \
            (m["certain_old"].astype(str).to_numpy() == m["certain"].astype(str).to_numpy())
        chk(out["checks"], "regress_links_r_certain", f"{ds}/{p} ({len(ol)}개 연결)", len(ol), int(same.sum()))
    out["_ecg"] = (us, ue)
    return out


# ============================================================ 보고서·그림
def md(df):
    return U.md_table(df)


def boundary_effect(ec):
    """P3 x R x (G1, G4) x 측정 x 경계 사건 수(주 CGM 조건) -> 경계별 사건 수와 lt 대비 차이."""
    x = ec[(ec["mode"] == MAIN["mode"]) & (ec.gap == MAIN["gap"]) & (ec.order == "P3") & ec.G.isin(["G1", "G4"])]
    idx = ["dataset", "patient"] + (["clock"] if "clock" in ec.columns else []) + ["persist_min", "G", "measure", "recovery_min"]
    pv = x.pivot_table(index=idx, columns="boundary", values="n_events", aggfunc="first").reset_index()
    pv = pv[idx + list(C.BOUNDARY_VARIANTS)]
    for bo in C.BOUNDARY_VARIANTS[1:]:
        pv[f"diff_{bo}"] = pv[bo] - pv["lt"]
    return pv


def write_report(out_r, tb, info):
    """report.md: 회귀·재현, 연결 유형, G1~G4, 사건 수, 측정·경계, P3·P2, ECG, 대조. 사실 위주이고 결정이 아니다."""
    ec, cw, ee, tc, ck = tb["event_counts"], tb["crosswalk"], tb["event_ecg"], tb["t_counts"], tb["checks"]
    mm = lambda d: d[(d["mode"] == MAIN["mode"]) & (d["gap"] == MAIN["gap"])]  # noqa: E731
    a_lt = lambda d: d[(d["measure"] == MEAS_A) & (d["boundary"] == BOUND_LT)]  # noqa: E731
    L = [f"# v2 2단계 CGM 저혈당 사건 정의 파일럿 보완 ({info['tag']})", "",
         "> 비교 조사다. 최종 사건 정의·지속시간·회복시간·측정 방식·경계·적용 순서를 정하지 않는다.",
         "> 주 분석 = A_pending·strict7.5, P3(우선 검토 기준, 확정 아님), G1, 회복 측정 a, 경계 lt(회복 < R). G2·G3·G4·측정 b·c·경계 le·lt_minus1·lt_plus1은 민감도.",
         "> T1(두 묶음 사이 Low만, > 70 관측 0)은 '정상 회복이 관측되지 않음'이며 '회복이 없었음'이 아니다. Low·High 의미는 공식 확인 전이다([문헌-미확인]).",
         "> Low 보류 경과시간(T1, 첫 Low 관측 -> 다음 <= 70)은 정상 회복시간이 아니다(G4 판정에만 씀). 측정 c는 명목 간격 5분이며 실제 관측 간격과 다르다.",
         "> ECG = v1 세션 표 시각 기반 **시간상 확보**(품질·R파·HRV 아님). 미래 CGM은 사건·결과 분류에만 쓴다.",
         f"> 환자: {', '.join(info['patients'])}. 실행 {info['seconds']}초, 실패 {info['n_failed']}건.", ""]
    g = ck.groupby("check").agg(n=("ok", "size"), n_ok=("ok", "sum")).reset_index()
    L += ["## 1. 단위 4 재현·기존 2명 파일럿 회귀·불변 검사", "", f"- 검사 {len(ck)}개 중 일치 {int(ck['ok'].sum())}개, 불일치 {int((~ck['ok']).sum())}개.",
          "- regress_* = 기존 `pilot_event_test_20261118_a`(<환자ID>·008)와 측정 a·경계 lt 결과 비교(사건 시작·끝·묶음 수, 사건 수 표, 대응표, 사건 ECG, 예측 시점 집계 중 겹치는 행, 연결 회복 a·확실 여부).", "",
          md(g), ""]
    bad = ck[~ck["ok"]]
    if len(bad):
        L += ["불일치 목록:", "", md(bad.head(40)), ""]
    lt = tb["link_types"]
    x = lt[(lt.link_set == "all_runs") & lt["type"].isin(LINK_TYPES)]
    pv = x.pivot_table(index=["dataset", "patient", "mode", "gap"], columns="type", values="n_links", aggfunc="first").reset_index()
    L += ["## 2. 연결 유형(이웃 묶음 사이, 모든 묶음)", "",
          "- T0 정상 회복 확인, T1 Low만(> 70 관측 0), T1b Low + > 70, T2 High·70 걸친 충돌, T3 CGM 끊김. T4(기록 시작·끝)는 사건 표시(3장 표).", "",
          md(pv), ""]
    y = x[(x["mode"] == MAIN["mode"]) & (x.gap == MAIN["gap"]) & (x.n_links > 0)]
    y = y[[c for c in ["dataset", "patient", "type", "n_links", "r_a_median", "r_b_median", "r_c_median", "low_hold_elapsed_min_median", "n_low_between",
                       "n_high_between", "n_conflict_between", "n_r_a_lt30", "n_r_a_lt60", "n_obs_b_ge15", "n_obs_b_ge60"] if c in y.columns]]
    L += ["### 2-1. 주 CGM 조건 유형별 값(중앙값, 분)", "",
          "- r_a·r_b·r_c = 회복시간 측정 a·b·c, low_hold = Low 보류 경과시간(T1만, 회복시간 아님). n_obs_b_geR = 관측된 > 70 구간 합이 R 이상", "",
          md(y.round(2)), ""]
    gc = mm(tb["g_compare"])
    gc = gc[gc.link_set == "all_runs"][["dataset", "patient", "recovery_min", "n_uncertain", "n_g2_merge", "n_g4_merge", "n_g4_not_in_g2"] +
                                       [f"n_g2_merge_{t}" for t in UNC_TYPES]]
    L += ["### 2-2. 연결 수준 G2·G4 병합 후보 비교(주 CGM 조건, 측정 a·경계 lt, 모든 묶음 사이)", "",
          "- G2 = 불확실 연결 전부 회복 a < R이면 후보, G4 = T1만 Low 보류 경과시간 < R. n_g4_not_in_g2 = 0이면 G4 ⊂ G2", "", md(gc), ""]
    for (ds, p), gg in a_lt(mm(ec)).groupby(["dataset", "patient"]):
        g1 = gg[gg["G"].isin(["-", "G1"])].copy()
        g1["variant"] = np.where(g1["order"] == "base", "병합 없음(단위 4)", g1["order"] + " R" + g1["recovery_min"].astype(str))
        pv = g1.pivot_table(index="variant", columns="persist_min", values="n_events", aggfunc="first", sort=False)
        pv.columns = [f"N{c}" for c in pv.columns]
        L += [f"## 3. {ds}/{p}", "", "### 사건 수(G1, 측정 a, 경계 lt, 열 = 지속 N분)", "", md(pv.reset_index()), ""]
        gt = gg[(gg.persist_min == 15) & (gg.order.isin(["base", "P3", "P1"]))][
            ["order", "recovery_min", "G", "n_events", "n_indep_uncertain"] + [f"n_indep_uncertain_{t}" for t in UNC_TYPES] +
            [f"n_merge_{t}" for t in UNC_TYPES] + ["n_start_uncertain", "n_start_after_pending", "n_end_unknown", "n_record_start", "n_record_end"]]
        L += ["### G1~G4 (N15, P1·P3): 유형별 독립 불확실 표시·불확실 병합, T4 표시", "",
              "- n_indep_uncertain_T* = G1·G4에서 그 유형 연결로 독립 불확실 표시된 사건(독립 확정 아님), n_merge_T* = 그 유형 연결을 넘어 병합한 수", "",
              md(gt), ""]
        c = a_lt(mm(cw))
        c = c[(c.dataset == ds) & (c.patient == p) & (c.persist_min == 15) & (c.G.isin(["-", "G1", "G4"]))][
            ["order", "recovery_min", "G", "n_base_events", "n_events", "n_same_onset", "n_shifted_earlier", "shift_median_min", "shift_max_min",
             "n_new", "n_base_absorbed", "n_base_dropped"]]
        L += ["### 병합 없음 대비 시작 시각 변화(N15, G1·G4)", "", md(c.round(1)), ""]
    be = boundary_effect(ec)
    L += ["## 4. 회복시간 측정 a·b·c와 경계(P3, 주 CGM 조건, N15)", "", "- 사건 수. diff_* = lt 대비 차이. 시각은 반올림하지 않았다", "",
          md(be[be.persist_min == 15]), ""]
    mc = mm(tb["measure_compare"])
    mc = mc[mc.link_set == "all_runs"][["dataset", "patient", "measure", "recovery_min", "n_T0", "n_eq", "n_near"] +
                                       [f"n_merge_{b}" for b in C.BOUNDARY_VARIANTS] + ["n_disagree_with_a_lt"]]
    L += ["### 4-1. T0 연결 수준: 측정·경계별 병합 대상 수(모든 묶음 사이)", "",
          "- n_eq = 회복이 정확히 R, n_near = |회복 - R| <= 1분, n_disagree_with_a_lt = 측정 a·lt와 판정이 갈린 T0 연결", "", md(mc), ""]
    L += ["## 5. P3 직전 짧은 묶음, P2 정상 혈당 포함 비율", "",
          "- P3 사건 시작은 바꾸지 않는다. within = 직전 미충족 묶음이 회복 a < 창(R, 병합 없음은 60분) 안에 있음, shift = 그 묶음을 포함했다면 앞당겨질 분", "",
          md(pd.DataFrame(tb["p3_pre_short"]).round(1)), "",
          "- P2 정상 비율 = 1 - 관측 <= 70 지속 / 첫~마지막 경과. elapsed_only = 경과로는 N 충족, 관측으로는 미충족(P2_elapsed에서만 사건)", "",
          md(pd.DataFrame(tb["p2_normal_share"]).query("persist_min == 15").round(2)), ""]
    L += ["## 6. ECG 입력 길이별 시간상 확보", "", "### 6-1. 예측 시점 격자 중 직전 L분 ECG가 다 있는 비율", "", md(tb["grid_ecg"].round(3)), ""]
    e6 = a_lt(mm(ee))
    e6 = e6[(e6.persist_min == 15) & (e6.horizon_min == 30) & ((e6.order == "base") | ((e6.order == "P3") & e6.G.isin(["G1", "G4"])))]
    e6 = e6.assign(variant=np.where(e6.order == "base", "base", "P3 " + e6.G + " R" + e6.recovery_min.astype(str)))
    pv = e6.pivot_table(index=["dataset", "patient", "variant"], columns="input_min", values="n_ecg_full", aggfunc="first", sort=False)
    pv.columns = [f"L{c}" for c in pv.columns]
    L += ["### 6-2. 지평 30분: [시작-30-L, 시작-30) ECG가 다 있는 사건 (N15)", "", md(pv.reset_index()), ""]
    t = a_lt(mm(tc))
    t = t[(t.persist_min == 15) & (t.horizon_min == 30) & (t.input_min.isin([5, 30, 60])) & ((t.order == "base") | ((t.order == "P3") & t.G.isin(["G1", "G4"])))]
    L += ["### 6-3. 지평 30분 예측 시점(ECG 시간상 확보, N15, L5·30·60)", "",
          "- 양성 시점은 같은 사건에서 여러 개(max_pos_windows_per_event), 이웃 창은 L-5분 겹친다. 독립 수가 아니다", "",
          md(t[["dataset", "patient", "order", "recovery_min", "G", "input_min", "n_positive_full", "n_negative_full", "n_pos_events_full",
                "max_pos_windows_per_event", "n_pos_full_indep_uncertain"]]), ""]
    ct = tb["controls"]
    L += ["## 7. 정상 대조 후보(단위 4 잠정 규칙) 불변", "",
          f"- 병합 변형 {int((ct.order != 'base').sum())}행이 병합 없음과 같은지는 1장 `controls_invariant` 검사.", ""]
    L += ["## 8. 그림", "", *[f"- `figures/{f}`" for f in info.get("figures", [])], ""]
    (out_r / "report.md").write_text("\n".join(L), encoding="utf-8")


def clock_section(tb, info):
    """report.md 9장: 시각 계단 처리 방식 비교(none·B_flag·D_exclude). 사실 위주, 결정 아님."""
    ec, lt, cc, ck = tb["event_counts"], tb["link_types"], tb["clock_compare"], tb["checks"]
    L = ["## 9. 시각 계단 처리 비교(none·B_flag·D_exclude)", "",
         f"- 계단 구간: `clock_steps_{info['clock_tag']}/clock_windows.csv`(검증 {info['clock_validation_rows']}개 모두 통과본). "
         f"환자별 구간 수: {info['clock_windows_used']}. 송신기 시각은 쓰지 않았다(구간만).",
         "- none = 기존과 같음. B_flag = 관측·병합 판정 그대로, 표시만(연결 type 그대로, clock_flag·clock_tc 별도). "
         "D_exclude = 뒤로 간 계단 겹침 구간 관측을 양쪽 시간대 모두 빼고 같은 규칙 적용(새 끊김은 excluded 표시), 앞으로 간 계단(fake_gap)은 표시만.",
         "- 표시는 사건 수를 바로잡지 않는다. n_clock_free_events = 표시가 하나도 없는 사건 수(참고값, 정답 아님).",
         "- D1NAMO는 송신기 시각이 없어 계단을 확인할 수 없다(구간 0 = 확인 불가이지 계단 없음 확인이 아님).", ""]
    cl = ck[ck["check"].str.startswith(("B_flag_", "D_exclude_", "D_", "clock_", "regress_b_"))]
    g = cl.groupby("check").agg(n=("ok", "size"), n_ok=("ok", "sum")).reset_index()
    L += ["### 9-1. 시각 계단 관련 검사", "", md(g), ""]
    x = ec[(ec["mode"] == MAIN["mode"]) & (ec.gap == MAIN["gap"]) & (ec.measure == MEAS_A) & (ec.boundary == BOUND_LT) & (ec.persist_min == 15) &
           ((ec.order == "base") | ((ec.order == "P3") & ec.G.isin(["G1", "G4"])))]
    cols = ["dataset", "patient", "order", "recovery_min", "G", "clock", "n_events", "n_clock_any", "n_clock_free_events", "n_clock_event_window",
            "n_clock_prev_link", "n_clock_start_flag", "n_clock_end_flag", "n_clock_merge", "n_start_after_gap", "n_end_unknown", "n_indep_uncertain"]
    L += ["### 9-2. 사건 수와 시각 표시(주 CGM 조건, N15, 병합 없음·P3 G1·G4, 측정 a·경계 lt)", "",
          "- n_clock_event_window = 사건 [시작, 끝]이 겹침(B)·제외(D) 구간과 만남, prev_link = 앞 단위 -> 이 사건 연결에 표시, "
          "start·end_flag = 끊김으로 시작·끝났고 그 끊김에 계단 구간, merge = 표시 연결을 넘어 병합한 수", "",
          md(x[cols]), ""]
    y = lt[(lt["mode"] == MAIN["mode"]) & (lt.gap == MAIN["gap"]) & (lt.link_set == "all_runs") & lt["type"].isin(LINK_TYPES)]
    pv = y.pivot_table(index=["dataset", "patient", "clock"], columns="type", values="n_links", aggfunc="first", sort=False).reset_index()
    pf = y.groupby(["dataset", "patient", "clock"], sort=False)["n_clock_flag"].sum().rename("n_TC").reset_index()
    L += ["### 9-3. 연결 유형(주 CGM 조건, 모든 묶음 사이)과 시각 표시 연결 수(n_TC)", "", md(pv.merge(pf, on=["dataset", "patient", "clock"])), ""]
    L += ["### 9-4. 표별 none 대비 다른 행 수", "", "- B_flag는 표시 열을 빼면 모두 0이어야 한다. D_exclude는 구간이 있는 환자에서만 달라질 수 있다", "",
          md(cc), ""]
    ct = tb["controls"]
    cb = ct[(ct.order == "base") & (ct.persist_min == 15)].pivot_table(index=["dataset", "patient", "mode", "gap", "range"], columns="clock",
                                                                        values=["n_cgm_control_t", "n_control_t_ecg_full_5"], aggfunc="first")
    cb.columns = [f"{a}_{b}" for a, b in cb.columns]
    L += ["### 9-5. 정상 대조 후보(병합 없음, N15): CGM 조건만·ECG 5분 확보", "", md(cb.reset_index()), ""]
    im = tb["clock_impact"]
    L += ["### 9-6. 겹침 구간에 걸친 단위 4 묶음 추적(주 CGM 조건, 병합 없음·P3 G1, 측정 a·경계 lt)", "",
          "- 기준 = 단위 4 hypo_runs. 대응은 묶음의 <= 70 관측 시각이 어느 사건(지속 충족) [시작, 마지막 <= 70] 안에 드는지로 판단(일대일 강제 없음).",
          "- removed = <= 70 관측이 모두 제외(D), no_event = 사건 아님, 1:1, many:1 = 다른 묶음과 한 사건, 1:many = 분리, many:many = 그 밖.",
          "- 실행한 환자만 집계했다(실행하지 않은 환자 값은 채우지 않음). 행 목록은 `clock_impact.csv`", ""]
    if len(im):
        im = im.assign(variant=np.where(im["order"] == "base", "base", "P3 R" + im["recovery_min"].astype(str)))
        pv = im.pivot_table(index=["dataset", "patient", "persist_min", "variant", "clock"], columns="relation", values="run_no", aggfunc="count",
                            fill_value=0, sort=False).reset_index()
        L += [md(pv), ""]
    else:
        L += ["- 이번 실행 환자 중 추적 대상 묶음이 없다.", ""]
    fw = tb["forward_step_diag"]
    L += ["### 9-7. 앞으로 간 계단(가짜 결측)을 가로지르는 연결(모든 묶음 사이, none 연결 표)", "",
          f"- r_a_min = 기존 회복 a(표시 시각 기준). ref_a_minus_step_min = {REF_NOTE}.", ""]
    if len(fw):
        x = fw[(fw["mode"] == MAIN["mode"]) & (fw["gap"] == MAIN["gap"])]
        L += [md(x[["dataset", "patient", "prev_end", "next_onset", "type", "r_a_min", "fake_step_nos", "fake_step_total_min", "also_crosses_overlap",
                    "ref_a_minus_step_min"]].round(2)), ""]
        for R in C.RECOVERY_CANDIDATES_MIN:
            L.append(f"- 주 CGM 조건 참고값 < {R}분인 연결: {int((x['ref_a_minus_step_min'] < R).sum())}개(판정에 쓰지 않음)")
        L.append("")
    else:
        L += ["- 이번 실행 환자 중 해당 연결이 없다.", ""]
    al = tb["align_check"]
    L += ["### 9-8. 기존 ALIGN_UNCERTAIN과 계단 표시의 관계", "",
          md(al) if len(al) else "- 이번 실행 환자 중 ALIGN_UNCERTAIN 항목이 있는 환자가 없다(현재 항목은 physiocgm/<환자ID> 하나).", ""]
    L += recovery_section(tb)
    return "\n".join(L) + "\n"


def recovery_section(tb):
    """report.md 9-9: 회복 불확실 표시(B_flag, 주 CGM 조건, 측정 a·경계 lt). 표시·진단만, 라벨 규칙 아님."""
    ec, ee, ct, tc, dg = tb["event_counts"], tb["event_ecg"], tb["controls"], tb["t_counts"], tb["recovery_uncertain_diag"]
    sel = lambda x: x[(x["clock"] == "B_flag") & (x["mode"] == MAIN["mode"]) & (x.gap == MAIN["gap"]) & (x.measure == MEAS_A) &  # noqa: E731
                      (x.boundary == BOUND_LT) & ((x.order == "base") | ((x.order == "P3") & x.G.isin(["G1", "G4"])))]
    L = ["### 9-9. 회복 불확실 표시(B_flag, 주 CGM 조건, 병합 없음·P3 G1·G4, 측정 a·경계 lt)", "",
         "- recovery_uncertain = end_status recovered이고 최종 회복 관측(end_time)이 뒤로 간 계단 겹침 구간 안(양 끝 포함). "
         "end_status·회복·병합 판정은 그대로다. none은 구간을 쓰지 않아 0(회복이 확실하다는 뜻 아님), D는 겹침 관측이 없어 0, D1NAMO는 NA(확인 불가).",
         "- 표시 사건은 n_clock_event_window에 이미 들어 있다(부분집합, n_clock_any 변화 없음). 사건 시작 불확실(start_uncertain)과는 별개다.",
         f"- 영향 가능 구간 = (회복 관측, 겹침 구간 끝 + {C.CONTROL_EVENT_POST_MIN}분]의 합집합. 탐색 진단이며 실제 회복 시각·라벨 규칙이 아니다.", ""]
    x = sel(ec)
    if not len(x):
        return L + ["- 해당 행 없음", ""]
    x = x.assign(variant=np.where(x["order"] == "base", "base", x["G"] + " R" + x["recovery_min"].astype(str)))
    pv = x.pivot_table(index=["dataset", "patient", "variant"], columns="persist_min", values="n_recovery_uncertain", aggfunc="first",
                       sort=False, dropna=False).reset_index()
    L += ["- 회복 불확실 사건 수(열 = 지속 N분, NA = 확인 불가)", "", md(pv), ""]
    y = x[x.persist_min == 15][["dataset", "patient", "variant", "n_events", "n_recovery_uncertain", "n_events_excl_recovery_uncertain",
                                "n_recovered_excl_recovery_uncertain", "n_end_unknown", "n_clock_event_window"]]
    L += ["- N15 포함·제외 사건 수", "", md(y), ""]
    e = sel(ee)
    e = e[(e.persist_min == 15) & (e.horizon_min.isin(C.HORIZONS_MIN)) & (e.input_min == C.ECG_INPUT_MIN)]
    if len(e):
        e = e.assign(variant=np.where(e["order"] == "base", "base", e["G"] + " R" + e["recovery_min"].astype(str)))
        L += [f"- ECG 확보 사건 중 회복 불확실(N15, 입력 {C.ECG_INPUT_MIN}분)", "",
              md(e.pivot_table(index=["dataset", "patient", "variant"], columns="horizon_min", values="n_ecg_full_recovery_uncertain",
                               aggfunc="first", sort=False, dropna=False).reset_index()), ""]
    c = ct[(ct["clock"] == "B_flag") & (ct["mode"] == MAIN["mode"]) & (ct.gap == MAIN["gap"]) & (ct.order == "base")]
    if len(c):
        L += ["- 정상 대조 후보 중 영향 가능 구간 안(병합 없음 N15)", "",
              md(c[["dataset", "patient", "range", "n_cgm_control_t", "n_control_t_near_recovery_uncertain", "n_control_t_ecg_full_5",
                    "n_control_t_near_recovery_uncertain_ecg_full_5"]]), ""]
    t = tc[(tc["clock"] == "B_flag") & (tc["mode"] == MAIN["mode"]) & (tc.gap == MAIN["gap"]) & (tc.order == "base") & (tc.horizon_min == 15) &
           (tc.input_min == C.ECG_INPUT_MIN)]
    if len(t):
        L += [f"- 예측 시점 중 영향 가능 구간 안(병합 없음, 입력 {C.ECG_INPUT_MIN}분; 지평과 무관한 시점 수)", "",
              md(t[["dataset", "patient", "persist_min", "n_grid_t", "n_grid_t_near_recovery_uncertain", "n_grid_t_near_recovery_uncertain_full"]]), ""]
    if len(dg):
        g = dg[(dg.order == "base")].groupby(["dataset", "patient", "persist_min", "tt_class"]).size().unstack("tt_class", fill_value=0).reset_index()
        L += ["- 송신기 순서 진단(병합 없음, 진단만): R1 = 회복 관측이 순서상 바로 다음, R2 = 순서상 다음도 <= 70, R3 = 다음은 > 70이나 다른 행", "",
              md(g), "", "- 행 목록은 `recovery_uncertain_diag.csv`", ""]
    return L


def _save(plt, fig, f, made, dpi=130):
    fig.savefig(f, dpi=dpi, facecolor=COLOR_SURF)
    plt.close(fig)
    made.append(f.name)


def make_figures(out_r, tb, mains):
    """그림: 사건 수 열지도, 연결 유형, 측정별 회복시간 분포, 경계별 사건 수, 입력 길이별 ECG, 유형별 CGM 사례."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": COLOR_TEXT2, "xtick.color": COLOR_TEXT2, "ytick.color": COLOR_TEXT2,
                         "axes.labelcolor": COLOR_TEXT2})
    fd = out_r / "figures"
    fd.mkdir()
    made = []
    ec, lk = tb["event_counts"], tb["links"]
    pats = sorted(set(zip(ec.dataset, ec.patient)))
    # 1. 사건 수 열지도(주 조건, G1, a, lt)
    for ds, p in pats:
        g = ec[(ec.dataset == ds) & (ec.patient == p) & (ec["mode"] == MAIN["mode"]) & (ec.gap == MAIN["gap"]) & ec.G.isin(["-", "G1"]) &
               (ec.measure == MEAS_A) & (ec.boundary == BOUND_LT)].copy()
        g["variant"] = np.where(g["order"] == "base", "병합 없음", g["order"] + " R" + g["recovery_min"].astype(str))
        pv = g.pivot_table(index="variant", columns="persist_min", values="n_events", aggfunc="first", sort=False)
        fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(pv) + 1.4))
        im = ax.imshow(pv.to_numpy(), cmap="Blues", aspect="auto")
        vmax = np.nanmax(pv.to_numpy())
        for i in range(pv.shape[0]):
            for j in range(pv.shape[1]):
                v = pv.iat[i, j]
                ax.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=7, color="#ffffff" if v > 0.6 * vmax else COLOR_TEXT)
        ax.set_xticks(range(pv.shape[1]), [f"{c}분" for c in pv.columns])
        ax.set_yticks(range(pv.shape[0]), pv.index, fontsize=7)
        ax.set_xlabel("저혈당 지속 조건 N")
        fig.colorbar(im, ax=ax, shrink=0.6, label="사건 수")
        ax.set_title(f"{ds} {p}: 사건 정의 변형별 사건 수\n(A_pending·strict7.5·G1·측정 a·회복 < R)", fontsize=9, loc="left", color=COLOR_TEXT)
        fig.tight_layout()
        _save(plt, fig, fd / f"event_counts_{ds}_{p}.png", made)
    # 2. 연결 유형(주 조건, 모든 묶음 사이) 환자별 막대(단일 색)
    lt = tb["link_types"]
    x = lt[(lt["mode"] == MAIN["mode"]) & (lt.gap == MAIN["gap"]) & (lt.link_set == "all_runs") & lt["type"].isin(LINK_TYPES)]
    fig, axes = plt.subplots(1, len(pats), figsize=(3.3 * len(pats), 2.8), squeeze=False)
    for ax, (ds, p) in zip(axes[0], pats):
        y = x[(x.dataset == ds) & (x.patient == p)].set_index("type").reindex(list(LINK_TYPES))["n_links"].fillna(0)
        ax.barh(range(len(y)), y.to_numpy(), color=COLORS[0], height=0.6)
        for i, v in enumerate(y.to_numpy()):
            ax.text(v, i, f" {int(v)}", va="center", fontsize=7, color=COLOR_TEXT)
        ax.set_yticks(range(len(y)), ["T0 정상 회복", "T1 Low만", "T1b Low+정상", "T2 High·충돌", "T3 끊김"], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("연결 수")
        ax.set_title(f"{ds} {p}", fontsize=9, loc="left", color=COLOR_TEXT)
        ax.grid(axis="x", color=COLOR_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("이웃 저혈당 묶음 사이 연결 유형(A_pending·strict7.5)", fontsize=9, x=0.01, ha="left", color=COLOR_TEXT)
    fig.tight_layout()
    _save(plt, fig, fd / "link_types.png", made)
    # 3. 측정 방식별 T0 회복시간 분포(행 = 환자, 열 = 측정)
    t0 = lk[(lk["mode"] == MAIN["mode"]) & (lk.gap == MAIN["gap"]) & (lk.link_set == "all_runs") & (lk["type"] == "T0")]
    fig, axes = plt.subplots(len(pats), 3, figsize=(11, 2.3 * len(pats)), squeeze=False)
    for i, (ds, p) in enumerate(pats):
        r = t0[(t0.dataset == ds) & (t0.patient == p)]
        for j, me in enumerate(C.RECOVERY_MEASURES):
            ax = axes[i, j]
            v = r["r_" + MEAS[me]].clip(upper=120)
            ax.hist(v, bins=np.arange(0, 125, 2.5), color=COLORS[0], edgecolor=COLOR_SURF, linewidth=0.6)
            for R in C.RECOVERY_CANDIDATES_MIN:
                ax.axvline(R, color=COLOR_TEXT, lw=0.7, ls="--")
            ax.set_title(f"{ds} {p}: {me} (T0 {len(v)}개, 120분 이상은 120)", fontsize=8, loc="left", color=COLOR_TEXT)
            ax.grid(axis="y", color=COLOR_GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            if j == 0:
                ax.set_ylabel("연결 수")
    for j in range(3):
        axes[-1, j].set_xlabel("회복시간(분), 점선 = R 15·30·45·60")
    fig.tight_layout()
    _save(plt, fig, fd / "recovery_by_measure.png", made)
    # 4. 경계별 사건 수(P3 G1 N15, 측정 a)
    be = boundary_effect(ec)
    b = be[(be.persist_min == 15) & (be.G == "G1") & (be.measure == MEAS_A)]
    fig, axes = plt.subplots(1, len(pats), figsize=(3.6 * len(pats), 3.0), squeeze=False)
    for ax, (ds, p) in zip(axes[0], pats):
        y = b[(b.dataset == ds) & (b.patient == p)].sort_values("recovery_min")
        for k, bo in enumerate(C.BOUNDARY_VARIANTS):
            ax.plot(y["recovery_min"], y[bo], marker="o", ms=5, lw=2, color=COLORS[k], label=bo)
        ax.set_xticks(C.RECOVERY_CANDIDATES_MIN)
        ax.set_xlabel("회복시간 후보 R(분)")
        ax.set_ylabel("사건 수")
        ax.set_title(f"{ds} {p}", fontsize=9, loc="left", color=COLOR_TEXT)
        ax.grid(axis="y", color=COLOR_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0, -1].legend(frameon=False, fontsize=7, title="경계", title_fontsize=7)
    fig.suptitle("경계 변형별 사건 수(P3·G1·N15·측정 a, 주 CGM 조건)", fontsize=9, x=0.01, ha="left", color=COLOR_TEXT)
    fig.tight_layout()
    _save(plt, fig, fd / "boundary_effect.png", made)
    # 5. 입력 길이별 ECG(두 칸 따로, 이중 축 없음)
    gr, ee = tb["grid_ecg"], tb["event_ecg"]
    e = ee[(ee["mode"] == MAIN["mode"]) & (ee.gap == MAIN["gap"]) & (ee.order == "base") & (ee.persist_min == 15) & (ee.horizon_min == 30)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for k, (ds, p) in enumerate(pats):
        g = gr[(gr.dataset == ds) & (gr.patient == p)]
        axes[0].plot(g["input_min"], g["share_full"] * 100, marker="o", ms=5, lw=2, color=COLORS[k % 4], label=f"{ds} {p}")
        h = e[(e.dataset == ds) & (e.patient == p)].sort_values("input_min")
        n = int(h["n_events"].iloc[0]) if len(h) else 0
        axes[1].plot(h["input_min"], h["n_ecg_full"], marker="o", ms=5, lw=2, color=COLORS[k % 4], label=f"{ds} {p} (사건 {n})")
    for ax, t_, yl in ((axes[0], "예측 시점 중 직전 L분 ECG가 다 있는 비율", "%"), (axes[1], "지평 30분: [시작-30-L, 시작-30) ECG가 다 있는 사건(병합 없음, N15)", "사건 수")):
        ax.set_xticks(C.ECG_INPUT_CANDIDATES_MIN)
        ax.set_xlabel("ECG 입력 길이 L(분)")
        ax.set_ylabel(yl)
        ax.set_title(t_, fontsize=8.5, loc="left", color=COLOR_TEXT)
        ax.grid(axis="y", color=COLOR_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("ECG 시간상 확보(세션 표 기준, 품질 아님)", fontsize=9, x=0.01, ha="left", color=COLOR_TEXT)
    fig.tight_layout()
    _save(plt, fig, fd / "ecg_by_input_length.png", made)
    # 6. 유형별 CGM 사례(환자별, 유형마다 첫 사례)
    for (ds, p), mm_ in mains.items():
        obs = mm_["obs"]
        Lk = lk[(lk.dataset == ds) & (lk.patient == p) & (lk["mode"] == MAIN["mode"]) & (lk.gap == MAIN["gap"]) & (lk.link_set == "all_runs")]
        picks = []
        for t_ in UNC_TYPES:
            q = Lk[(Lk["type"] == t_) & (Lk["r_a"] < 60)]
            q = q if len(q) else Lk[Lk["type"] == t_]
            if len(q):
                picks.append((t_, q.iloc[0]))
        q = Lk[(Lk["type"] == "T0") & np.logical_or.reduce([(Lk["r_a"] - R).abs() <= NEAR_MIN for R in C.RECOVERY_CANDIDATES_MIN])]
        if len(q):
            picks.append(("T0 회복 = R +-1분", q.iloc[0]))
        if not picks:
            continue
        fig, axes = plt.subplots(len(picks), 1, figsize=(8.5, 2.2 * len(picks)), squeeze=False)
        num = obs[obs.kind == "num"]
        for ax, (name, r) in zip(axes[:, 0], picks):
            pe, no = pd.Timestamp(r["prev_end"]), pd.Timestamp(r["next_onset"])
            a, b = pe - pd.Timedelta(minutes=60), no + pd.Timedelta(minutes=60)
            w = num[(num.time >= a) & (num.time <= b)]
            lo = obs[(obs.time >= a) & (obs.time <= b) & (obs.kind == C.CGM_LOW_TEXT)]
            hi = obs[(obs.time >= a) & (obs.time <= b) & (obs.kind == C.CGM_HIGH_TEXT)]
            ax.plot(w["time"], w["value_mgdl"], marker="o", ms=3, lw=1, color=COLOR_TEXT2, label="CGM 숫자")
            if len(lo):
                ax.plot(lo["time"], np.full(len(lo), 38.0), "v", ms=6, color=COLORS[1], label="Low(값 없음, 위치는 표시용)")
            if len(hi):
                ax.plot(hi["time"], np.full(len(hi), 400.0), "^", ms=6, color=COLORS[3], label="High(값 없음)")
            ax.axhline(C.HYPO_MGDL, color=COLOR_TEXT, lw=0.8, ls="--")
            ax.axvline(pe, color=COLORS[0], lw=1.2)
            ax.axvline(no, color=COLORS[1], lw=1.2)
            lh = f", Low 보류 경과 {r['low_hold_elapsed_min']:.2f}분" if np.isfinite(r["low_hold_elapsed_min"]) else ""
            ax.set_title(f"{name}: 회복 a {r['r_a']:.2f}·b {r['r_b']:.2f}·c {r['r_c']:.0f}분{lh}, 앞 끝 = {r['prev_end_status']}",
                         fontsize=8, loc="left", color=COLOR_TEXT)
            ax.set_ylabel("mg/dL")
            ax.legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.suptitle(f"{ds} {p}: 연결 유형별 사례(파란 선 = 앞 단위 끝, 주황 선 = 다음 <= 70 시작, 점선 70 mg/dL)", fontsize=9, x=0.01, ha="left")
        fig.tight_layout()
        _save(plt, fig, fd / f"link_cases_{ds}_{p}.png", made, dpi=120)
    return made


# ============================================================ 실행
def load_unit4():
    """단위 4 중간 결과·대조용 표(읽기만)."""
    rd = lambda p, **k: pd.read_csv(p, dtype={"patient": str}, **k)  # noqa: E731
    obs = rd(UNIT4_PROC / "cgm_observations.csv", keep_default_na=False, na_values=[""])
    obs["time"] = pd.to_datetime(obs["time"])
    obs["raw_value"] = obs["raw_value"].astype(str)
    for c in ("conflict", "align_uncertain"):
        obs[c] = obs[c].astype(str).eq("True")
    u4 = dict(hypo_runs=rd(UNIT4_PROC / "hypo_runs.csv"), cgm_summary=rd(UNIT4_RES / "cgm_summary.csv"),
              events_summary=rd(UNIT4_RES / "events_summary.csv"), event_ecg=rd(UNIT4_RES / "event_ecg.csv"),
              t_counts=rd(UNIT4_RES / "t_counts.csv"), controls=rd(UNIT4_RES / "controls.csv"))
    for N in C.PERSIST_MIN:
        for b in ("time", "count"):
            u4["hypo_runs"][f"qual_{b}_{N}"] = u4["hypo_runs"][f"qual_{b}_{N}"].astype(str)
    return obs, u4


def load_clock_windows(tag):
    """검증 통과한 계단 구간 표(읽기만). validation.csv가 없거나 하나라도 불일치면 중단한다.
    출력: DataFrame[dataset, patient, kind, start, end, start_inclusive, end_inclusive, ...]."""
    vr, wp = OUT_RESULTS / f"clock_steps_{tag}" / "validation.csv", OUT_PROCESSED / f"clock_steps_{tag}" / "clock_windows.csv"
    if not vr.exists() or not wp.exists():
        sys.exit(f"[중단] 계단 구간 표나 검증 결과가 없다: {vr}, {wp}")
    v = pd.read_csv(vr)
    if not v["ok"].astype(str).eq("True").all():
        sys.exit(f"[중단] 계단 검증에 불일치가 있다({int((~v['ok'].astype(str).eq('True')).sum())}건): {vr}")
    w = pd.read_csv(wp, dtype={"patient": str})
    for c in ("start", "end", "prev_disp", "next_disp"):
        w[c] = pd.to_datetime(w[c])
    for c in ("start_inclusive", "end_inclusive"):
        w[c] = w[c].astype(str).eq("True")
    return w, len(v)


_EV_KEY = ["dataset", "patient", "mode", "gap", "persist_min", "order", "recovery_min", "G", "measure", "boundary"]
# 회귀 비교용 표별 식별 열. 행 순서(환자 실행 순서)와 무관하게 이 열로 행을 맞춘다. 중복·한쪽에만 있는 키는 실패
REGRESS_KEYS = {
    "event_counts": _EV_KEY, "crosswalk": _EV_KEY,
    "event_ecg": _EV_KEY + ["horizon_min", "input_min"], "t_counts": _EV_KEY + ["horizon_min", "input_min"],
    "run_cases": ["dataset", "patient", "mode", "gap"],
    "link_types": ["dataset", "patient", "mode", "gap", "link_set", "type"],
    "measure_compare": ["dataset", "patient", "mode", "gap", "link_set", "measure", "recovery_min"],
    "g_compare": ["dataset", "patient", "mode", "gap", "link_set", "recovery_min"],
    "grid_ecg": ["dataset", "patient", "input_min"],
    "controls": _EV_KEY + ["range"],
    "p3_pre_short": ["dataset", "patient", "mode", "gap", "persist_min", "order", "recovery_min", "G", "window_min"],
    "p2_normal_share": ["dataset", "patient", "mode", "gap", "persist_min", "order", "recovery_min", "G"],
    "boundary_effect": ["dataset", "patient", "persist_min", "G", "measure", "recovery_min"],
    "links": ["dataset", "patient", "mode", "gap", "link_set", "prev_run", "next_run"],
    "events_variants": _EV_KEY + ["onset"],
}


def _key_strings(df, keys):
    """식별 열을 문자열 키로 만든다. 숫자 열은 float로 통일(같은 값이 파일마다 15 / 15.0으로 읽히는 차이 제거), 빈 값은 <NA>."""
    parts = []
    for c in keys:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            parts.append(s.astype(float).map(lambda v: "<NA>" if pd.isna(v) else repr(float(v))))
        else:
            parts.append(s.map(lambda v: "<NA>" if pd.isna(v) else str(v)))
    if not parts:
        return pd.Series([""] * len(df), index=df.index)
    out = parts[0]
    for x in parts[1:]:
        out = out + "\x1f" + x
    return out.reset_index(drop=True)


def compare_keyed(o, w, keys):
    """기존 표 o와 새 표 w를 식별 열 keys로 맞춰 비교(행 순서 무관). 대응을 임의로 정하지 않는다.
    출력: dict(n_bad = 문제 수 합(0이면 일치), dup_old, dup_new, only_old, only_new, missing_cols, n_value_diff)."""
    r = dict(n_bad=0, dup_old=0, dup_new=0, only_old=0, only_new=0, missing_cols=[], n_value_diff=0)
    miss = [c for c in keys if c not in o.columns or c not in w.columns] + [c for c in o.columns if c not in w.columns]
    if miss:
        r["missing_cols"] = miss
        r["n_bad"] = max(len(o), len(w), 1)
        return r
    o, w = o.reset_index(drop=True), w.reset_index(drop=True)
    ko, kw = _key_strings(o, keys), _key_strings(w, keys)
    r["dup_old"], r["dup_new"] = int(ko.duplicated(keep=False).sum()), int(kw.duplicated(keep=False).sum())
    r["only_old"], r["only_new"] = int((~ko.isin(set(kw))).sum()), int((~kw.isin(set(ko))).sum())
    if r["dup_old"] or r["dup_new"] or r["only_old"] or r["only_new"]:
        r["n_bad"] = r["dup_old"] + r["dup_new"] + r["only_old"] + r["only_new"]
        return r
    pos = pd.Series(np.arange(len(w)), index=kw.to_numpy())
    w2 = w.iloc[pos.loc[ko.to_numpy()].to_numpy()].reset_index(drop=True)
    bad = np.zeros(len(o), bool)
    for c in o.columns:
        bad |= ~_same_values(o[c], w2[c])
    r["n_value_diff"] = r["n_bad"] = int(bad.sum())
    return r


def regress_old_b(out_r, out_p, patients, rows):
    """새 결과의 none 행을 기존 3명 파일럿(test_20261118_b) 표와 대조한다(두 쪽 모두 저장된 CSV를 같은 방식으로 읽어 비교).
    공통 환자만, 표별 식별 열(REGRESS_KEYS)로 행을 맞춰 기존 표의 모든 열 값이 같아야 한다(행 순서 무관).
    식별 열 중복·한쪽에만 있는 행은 실패. 새 열(clock, clock_*, n_clock_* 등)은 비교하지 않는다."""
    if not OLD_B_RES.exists():
        rows.append(dict(check="regress_b_available", target=str(OLD_B_RES), expected=True, got=False, ok=False))
        return
    rd = lambda p: pd.read_csv(p, dtype={"patient": str}, keep_default_na=False, na_values=[""], low_memory=False)  # noqa: E731
    keep = {f"{d}/{p}" for d, p in patients}
    names = [(n, OLD_B_RES, out_r) for n in ("event_counts", "crosswalk", "event_ecg", "t_counts", "run_cases", "link_types", "measure_compare",
                                             "g_compare", "grid_ecg", "controls", "p3_pre_short", "p2_normal_share", "boundary_effect")]
    names += [(n, OLD_B_PROC, out_p) for n in ("links", "events_variants")]
    for n, od, nd in names:
        o, w = rd(od / f"{n}.csv"), rd(nd / f"{n}.csv")
        o = o[(o["dataset"] + "/" + o["patient"]).isin(keep)].reset_index(drop=True)
        # 비교 대상 = 이번 실행 환자 중 기존 3명 결과에 있는 환자만(기존에 없는 환자는 대조할 값이 없다)
        both = set(o["dataset"] + "/" + o["patient"])
        w = w[(w["dataset"] + "/" + w["patient"]).isin(both)]
        if "clock" in w.columns:
            w = w[w["clock"] == "none"]
        w = w.reset_index(drop=True)
        r = compare_keyed(o, w, REGRESS_KEYS[n])
        tgt = (f"기존 {len(both)}명 {n} ({len(o)}행 x {len(o.columns)}열, 새 {len(w)}행): 키 중복 기존 {r['dup_old']}·새 {r['dup_new']}, "
               f"한쪽에만 기존 {r['only_old']}·새 {r['only_new']}, 값 다른 행 {r['n_value_diff']}, 없는 열 {r['missing_cols'][:5]}")
        chk(rows, f"regress_b_{n}", tgt, 0, r["n_bad"])


# 직전 실행 비교용 추가 식별 열(REGRESS_KEYS에 없는 표). clock 열이 있는 표는 clock을 식별 열에 더한다
PREV_KEYS = {
    "clock_compare": ["dataset", "patient", "clock", "table"],
    "clock_impact": ["dataset", "patient", "run_no", "clock", "persist_min", "order", "recovery_min"],
    "forward_step_diag": ["dataset", "patient", "mode", "gap", "prev_run", "next_run"],
    "align_check": ["dataset", "patient", "align_range"],
    # 회복 불확실 진단(2026-11-19 추가 표). 변형 열 + 사건 시작·최종 회복 관측으로 행이 유일함을 _e·all_a 112행에서 확인(중복·NA 0)
    "recovery_uncertain_diag": ["dataset", "patient", "clock", "mode", "gap", "persist_min", "order", "recovery_min", "G", "onset", "end_time"],
}


def prev_keys_for(name, columns):
    """직전 실행 비교에 쓸 표 name의 식별 열을 돌려준다. 입력: 표 이름, 기존 표의 열 목록.
    출력: 식별 열 목록, 등록되지 않은 표면 None(호출 쪽에서 검증 실패로 기록한다. 임의 키로 비교하지 않는다)."""
    if name in PREV_KEYS:
        return list(PREV_KEYS[name])
    if name in REGRESS_KEYS:
        return REGRESS_KEYS[name] + (["clock"] if "clock" in columns else [])
    return None


def regress_prev(out_r, out_p, tag, patients, rows):
    """직전 실행(pilot_event_<tag>)의 모든 표(checks 제외)와 이번 결과를, 이번 실행 환자 중 직전 실행에도 있던 환자 행만 남겨
    식별 열 기준으로 비교(기존 열만, 행 순서 무관). 새 열(회복 불확실 등)은 비교하지 않는다. 빈 표는 열 없는 빈 표로 다룬다(양쪽 모두 0행이면 일치)."""
    pr, pp = OUT_RESULTS / f"pilot_event_{tag}", OUT_PROCESSED / f"pilot_event_{tag}"
    if not pr.exists():
        chk(rows, "regress_prev_available", str(pr), True, False)
        return
    rd = lambda f: (pd.read_csv(f, dtype={"patient": str}, keep_default_na=False, na_values=[""], low_memory=False)  # noqa: E731
                    if f.stat().st_size > 2 else None)
    prev_pts = set(json.loads((pr / "run_info.json").read_text(encoding="utf-8"))["patients"])
    keep = {f"{a}/{b}" for a, b in patients} & prev_pts
    pid = lambda x: x["dataset"] + "/" + x["patient"]  # noqa: E731
    for od, nd in ((pr, out_r), (pp, out_p)):
        for f in sorted(od.glob("*.csv")):
            n = f.stem
            if n == "checks":
                continue
            nf = nd / f.name
            if not nf.exists():
                chk(rows, f"regress_prev_{n}", f"{tag} {n}: 새 결과에 표 없음", True, False)
                continue
            o, w = rd(f), rd(nf)
            o = o[pid(o).isin(keep)].reset_index(drop=True) if o is not None else None
            w = w[pid(w).isin(keep)].reset_index(drop=True) if w is not None else None
            if o is None or w is None or not len(o) or not len(w):
                no, nw = (0 if o is None else len(o)), (0 if w is None else len(w))
                chk(rows, f"regress_prev_{n}", f"{tag} {n}, 비교 환자 {len(keep)}명: 행 {no} vs {nw}(한쪽 이상 0행)", 0, abs(no - nw))
                continue
            keys = prev_keys_for(n, o.columns)
            if keys is None:
                # 식별 열이 등록되지 않은 표는 비교하지 못한 것이므로 성공으로 두지 않고 실패로 기록한 뒤 다음 표로 넘어간다
                chk(rows, f"regress_prev_{n}", f"{tag} {n}: 식별 열 미등록(PREV_KEYS·REGRESS_KEYS에 없음), 비교 안 됨", "registered", "unregistered")
                continue
            r = compare_keyed(o, w, keys)
            tgt = (f"{tag} {n}, 비교 환자 {len(keep)}명 ({len(o)}행 x {len(o.columns)}열, 새 {len(w)}행): 키 중복 {r['dup_old']}·{r['dup_new']}, "
                   f"한쪽에만 {r['only_old']}·{r['only_new']}, 값 다른 행 {r['n_value_diff']}, 없는 열 {r['missing_cols'][:5]}")
            chk(rows, f"regress_prev_{n}", tgt, 0, r["n_bad"])


def load_sessions():
    s = []
    for ds in ("d1namo", "physiocgm"):
        x = pd.read_csv(U.SESSIONS_DIR / f"{ds}_sessions.csv", dtype={"patient": str})
        s.append(x[["patient", "ecg_first", "ecg_last"]].assign(dataset=ds))
    return pd.concat(s, ignore_index=True)


def run(args):
    out_r, out_p = OUT_RESULTS / f"pilot_event_{args.tag}", OUT_PROCESSED / f"pilot_event_{args.tag}"
    for o in (out_r, out_p):
        if o.exists():
            sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {o}")
    if not args.patients and not args.all:
        sys.exit("[중단] --patients를 주거나, CJ 별도 승인 후 --all로 전체를 실행한다")
    patients = U.ALL_PATIENTS if args.all else [tuple(x.split("/")) for x in args.patients.split(",")]
    bad = [p for p in patients if p not in U.ALL_PATIENTS]
    if bad:
        sys.exit(f"[중단] 모르는 환자: {bad}")
    clocks = tuple(args.clock.split(","))
    if clocks[0] != "none" or any(c not in C.CLOCK_HANDLING_VARIANTS for c in clocks) or len(set(clocks)) != len(clocks):
        sys.exit(f"[중단] --clock은 none으로 시작하고 {C.CLOCK_HANDLING_VARIANTS} 중에서 골라야 한다: {clocks}")
    windows, n_clock_val = load_clock_windows(args.clock_tag)
    t0 = time.time()
    obs_all, u4 = load_unit4()
    sessions = load_sessions()
    old = load_old_pilot(patients)
    res, fails, timing = {}, [], {}
    for ds, p in patients:
        t1 = time.time()
        try:
            wp = windows[(windows["dataset"] == ds) & (windows["patient"] == p)].reset_index(drop=True)
            res[(ds, p)] = process_patient(ds, p, obs_all, sessions, u4, old, clocks, wp)
        except Exception as e:  # 한 환자 실패해도 계속하되 숨기지 않는다
            fails.append(dict(dataset=ds, patient=p, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()))
            print(traceback.format_exc())
        timing[f"{ds}/{p}"] = round(time.time() - t1, 1)
        print(f"{ds}/{p}: {timing[f'{ds}/{p}']}초")
    names = ("checks", "event_counts", "crosswalk", "event_ecg", "t_counts", "run_cases", "link_types", "measure_compare", "g_compare",
             "grid_ecg", "controls", "p3_pre_short", "p2_normal_share", "links", "clock_compare", "clock_impact", "forward_step_diag", "align_check",
             "recovery_uncertain_diag")
    tb = {n: pd.DataFrame([x for r in res.values() for x in r[n]]) for n in names}
    none_only = lambda df: df[df["clock"] == "none"] if "clock" in df.columns else df  # noqa: E731
    if old is not None and len(tb["event_counts"]):
        # 기존 2명 파일럿 표 회귀(측정 a·경계 lt, none만). 사건 수·대응표는 모든 행, 사건 ECG·예측 시점은 축소 집계와 겹치는 행
        rows = []
        for n, keys, full in (("event_counts", CTX_OLD, True), ("crosswalk", CTX_OLD, True),
                              ("event_ecg", CTX_OLD + ["horizon_min", "input_min"], False), ("t_counts", CTX_OLD + ["horizon_min", "input_min"], False)):
            regress_table(none_only(tb[n]), old[n], keys, n, rows, full)
        tb["checks"] = pd.concat([tb["checks"], pd.DataFrame(rows)], ignore_index=True)
    out_r.mkdir(parents=True)
    out_p.mkdir(parents=True)
    for n in names:
        if n not in ("links", "checks"):
            tb[n].to_csv(out_r / f"{n}.csv", index=False, encoding="utf-8")
    boundary_effect(tb["event_counts"]).to_csv(out_r / "boundary_effect.csv", index=False, encoding="utf-8")
    ev = pd.concat([x for r in res.values() for x in r["events"]], ignore_index=True) if res else pd.DataFrame()
    for c in ("onset", "last_hypo", "end_time"):
        if c in ev:
            ev[c] = pd.to_datetime(ev[c].astype("int64"))
    ev.to_csv(out_p / "events_variants.csv", index=False, encoding="utf-8")
    tb["links"].to_csv(out_p / "links.csv", index=False, encoding="utf-8")
    # 기존 3명 파일럿(test_20261118_b) 회귀: 저장한 none 행을 기존 CSV와 같은 방식으로 읽어 모든 열·행 비교
    rows = []
    regress_old_b(out_r, out_p, patients, rows)
    if args.regress_prev:
        regress_prev(out_r, out_p, args.regress_prev, patients, rows)
    tb["checks"] = pd.concat([tb["checks"], pd.DataFrame(rows)], ignore_index=True)
    tb["checks"].to_csv(out_r / "checks.csv", index=False, encoding="utf-8")
    info = dict(tag=args.tag, patients=[f"{a}/{b}" for a, b in patients], n_failed=len(fails), failures=fails, seconds=round(time.time() - t0, 1),
                per_patient_seconds=timing, python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
                inputs=[str(x.relative_to(REPO_ROOT)) for x in (UNIT4_PROC, UNIT4_RES, U.SESSIONS_DIR, OLD_PILOT_RES, OLD_PILOT_PROC, OLD_B_RES, OLD_B_PROC)],
                clock=list(clocks), clock_tag=args.clock_tag, clock_validation_rows=n_clock_val,
                clock_windows_used={f"{a}/{b}": int(((windows["dataset"] == a) & (windows["patient"] == b)).sum()) for a, b in patients},
                recent_cgm_min=RECENT_MIN, n_variants_set1=len(variants_set1()), n_variants_set2=len(variants_set2()), n_t_set=len(t_set()),
                note="비교 조사, 최종 사건 정의 아님. ECG = 시간상 확보(품질 아님). 예측 시점 상태는 저장하지 않음. 사건 표는 예측 시점 집계 대상 변형만 저장. "
                     "B_flag는 표시만(병합 판정 그대로), D_exclude는 겹침 구간 관측 제외 민감도. 송신기 시각은 쓰지 않음(계단 구간만). "
                     "D1NAMO는 계단 확인 불가(구간 0 = 확인 불가)")
    mains = {k: r["_main"] for k, r in res.items() if "_main" in r}
    tbn = {n: (none_only(df) if n != "checks" else df) for n, df in tb.items()}
    info["figures"] = make_figures(out_r, tbn, mains) if res else []
    write_report(out_r, tbn, info)
    if len(clocks) > 1:
        with open(out_r / "report.md", "a", encoding="utf-8") as f:
            f.write("\n" + clock_section(tb, info))
    (out_r / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    ck = tb["checks"]
    print(f"완료: {len(res)}명 성공, 실패 {len(fails)}건, 검사 {int(ck['ok'].sum())}/{len(ck)} 일치, {info['seconds']}초")
    if (~ck["ok"]).any():
        print(ck[~ck["ok"]].to_string())
    print(f"결과 {out_r.relative_to(REPO_ROOT)}, 중간 결과 {out_p.relative_to(REPO_ROOT)}")
    return 1 if (fails or not ck["ok"].all()) else 0


# ============================================================ 합성 시험
def _obs(times_min, vals):
    """합성 CGM 관측. vals 원소: 숫자(mg/dL), "L"(Low), "H"(High). 같은 시각을 두 번 주면 같은 시각 충돌."""
    t0 = pd.Timestamp("2022-01-01 06:00:00")
    t = (t0 + pd.to_timedelta(np.asarray(times_min, float), unit="m")).round("s")
    kind = np.array(["Low" if v == "L" else "High" if v == "H" else "num" for v in vals], dtype=object)
    v = np.array([np.nan if isinstance(x, str) else float(x) for x in vals])
    return pd.DataFrame(dict(time=t, raw_value=[str(x) for x in vals], kind=kind, value_raw=v, value_mgdl=v, conflict=False, align_uncertain=False))


def _seq(spec):
    """spec: [(시작 분, 끝 분, 값)] 5분 간격 구간 목록 -> (times, vals)."""
    ts, vs = [], []
    for a, b, v in spec:
        for x in np.arange(a, b + 1e-9, 5):
            ts.append(float(x))
            vs.append(v)
    return ts, vs


def _win(spec):
    """합성 계단 구간. spec: [(kind, 시작 분, 끝 분)]. overlap은 양 끝 포함, fake_gap은 양 끝 제외(clock_steps.py와 같음)."""
    t0 = pd.Timestamp("2022-01-01 06:00:00")
    cols = ["kind", "start", "end", "start_inclusive", "end_inclusive"]
    return pd.DataFrame([dict(kind=k, start=t0 + pd.Timedelta(minutes=a), end=t0 + pd.Timedelta(minutes=b), start_inclusive=k == "overlap",
                              end_inclusive=k == "overlap") for k, a, b in spec], columns=cols)


def _cg(spec, mode="A_pending", extra=None):
    t, v = _seq(spec)
    if extra:
        t, v = t + [x[0] for x in extra], v + [x[1] for x in extra]
        o = sorted(range(len(t)), key=lambda i: t[i])
        t, v = [t[i] for i in o], [v[i] for i in o]
    return prepare(_obs(t, v), mode, "strict7.5")


def _n(units):
    return int((units_df(units)["qual"] == "yes").sum())


def _l0(cg):
    r0, r1 = cg["recs"][0], cg["recs"][1]
    return link_info(cg, r0["end_time"], r0["end_status"], r1["onset"])


def selftest():
    """합성 자료 시험. 출력: 종료 코드(0 = 모두 통과)."""
    res = []

    def ok(name, cond):
        res.append((name, bool(cond)))

    # ---- 기존 시험(기본 설정 = 측정 a·경계 lt, 기존 동작)
    cg = _cg([(0, 5, 100), (10, 10, 60), (15, 60, 100)])
    ok("단발: 묶음 1개·측정 1개", len(cg["runs"]) == 1 and cg["runs"]["n_obs"].iloc[0] == 1)
    ok("단발: N0 사건 1, N5 사건 0(no)", _n(build_base(cg, 0)) == 1 and _n(build_base(cg, 5)) == 0 and build_base(cg, 5)[0]["qual"] == "no")
    cg = _cg([(0, 15, 60), (20, 45, 100), (50, 65, 60), (70, 120, 100)])
    li = _l0(cg)
    ok("경계: 회복 a 30·T0", abs(li["r_a"] - 30) < 1e-9 and li["type"] == "T0" and li["certain"])
    for o in ("P1", "P3"):
        ok(f"경계 {o}: R30 lt 병합 안 함, R45 병합", _n(build_variant(cg, 15, (o, 30, "G1", MEAS_A, "lt"), {})) == 2 and
           _n(build_variant(cg, 15, (o, 45, "G1", MEAS_A, "lt"), {})) == 1)
    ok("경계 le: R30에서 병합", _n(build_p3(cg, 15, 30, "G1", MEAS_A, "le")) == 1)
    ok("경계 lt_plus1: R30에서 병합, lt_minus1: R31에서 병합 안 함", _n(build_p3(cg, 15, 30, "G1", MEAS_A, "lt_plus1")) == 1 and
       _n(build_p3(cg, 15, 31, "G1", MEAS_A, "lt_minus1")) == 2)
    ok("경계 lt_minus1: R31.5에서 병합(30 < 30.5)", _n(build_p3(cg, 15, 31.5, "G1", MEAS_A, "lt_minus1")) == 1)
    t, v = _seq([(0, 15, 60), (20, 45, 100)])
    t2, v2 = _seq([(55, 70, 60), (75, 120, 100)])
    cg = prepare(_obs(t + [50 - 1 / 60] + t2, v + [60] + v2), "A_pending", "strict7.5")
    ok("경계 1초 전(29.98): R30 lt 병합, lt_minus1 병합 안 함", _n(build_p3(cg, 15, 30, "G1")) == 1 and _n(build_p3(cg, 15, 30, "G1", MEAS_A, "lt_minus1")) == 2)
    cg = _cg([(0, 15, 60), (20, 25, 100), (30, 45, 60), (50, 55, 100), (60, 75, 60), (80, 400, 100)])
    ok("연쇄: 병합 없음 3", _n(build_base(cg, 15)) == 3)
    for o in ("P1", "P3", "P2_elapsed", "P2_observed"):
        d = units_df(build_variant(cg, 15, (o, 15, "G1", MEAS_A, "lt"), {}))
        ok(f"연쇄 {o}: R15 사건 1·흡수 2", _n(d.to_dict("records")) == 1 and int(d[d.qual == "yes"]["n_runs"].iloc[0]) == 3)
    d = units_df(build_p3(cg, 15, 15, "G1"))
    x = crosswalk(units_df(build_base(cg, 15)), d, {})
    ok("연쇄 대응표: 유지 1·흡수 2", x["n_same_onset"] == 1 and x["n_base_absorbed"] == 2 and x["n_base_dropped"] == 0 and x["n_new"] == 0)
    sc = dict(dataset="", patient="", mode="", gap="", persist_min=15, order="P2_elapsed", recovery_min=15, G="G1")
    ok("연쇄 정상 비율: 경과 75·관측 45 -> 0.4", abs(p2_share_row(d[d.qual == "yes"], sc)["share_max"] - 0.4) < 1e-9)
    T = U.grid_times(cg["pt"])
    ok("대조: 병합 전후 같음", (U.control_mask(T, cg["pts"], cg["seg"], units_df(build_base(cg, 15)), False) ==
                           U.control_mask(T, cg["pts"], cg["seg"], d, False)).all())
    t25 = np.array([pd.Timestamp("2022-01-01 06:25:00").value])
    b = units_df(build_base(cg, 15))
    ok("예측 시점: 병합 없음 양성·P3 R15 진행 중",
       U.classify_times(t25, cg["pt"], cg["ps"], cg["seg"], b, b["qual"].to_numpy(), 5, 15)[0] == "positive" and
       U.classify_times(t25, cg["pt"], cg["ps"], cg["seg"], d, d["qual"].to_numpy(), 5, 15)[0] == "in_event")
    # ---- 측정 a·b·c
    cg = _cg([(0, 15, 60), (20, 30, 100), (35, 50, 60), (55, 100, 100)])
    li = _l0(cg)
    ok("측정 규칙적: a 15, b 10, c 15", abs(li["r_a"] - 15) < 1e-9 and abs(li["r_b"] - 10) < 1e-9 and li["r_c"] == 15)
    cg = prepare(_obs([0, 5, 10, 15, 19.9833, 24.9667, 29.95, 34.9333, 40, 45, 50], [60] * 4 + [100] * 3 + [60] * 4), "A_pending", "strict7.5")
    li = _l0(cg)
    ok("측정 불규칙(4분 59초): a < 15, c = 15(명목), b ~ 9.97", li["r_a"] < 15 and li["r_c"] == 15 and abs(li["r_b"] - (29.95 - 19.9833)) < 0.01)
    ok("불규칙: R15 lt에서 a는 병합, c는 병합 안 함", _n(build_p3(cg, 15, 15, "G1")) == 1 and _n(build_p3(cg, 15, 15, "G1", "c_normal_count")) == 2)
    cg = _cg([(0, 15, 60), (20, 20, 100), (25, 40, 60), (45, 90, 100)])
    li = _l0(cg)
    ok("> 70 관측 1개: a 5, b 0, c 5", abs(li["r_a"] - 5) < 1e-9 and li["r_b"] == 0 and li["r_c"] == 5)
    # ---- T1: Low만
    cg = _cg([(0, 15, 60), (20, 30, "L"), (35, 50, 60), (55, 100, 100)])
    li = _l0(cg)
    ok("T1: 유형·Low 3·정상 0·앞 끝 pending", li["type"] == "T1" and li["n_low"] == 3 and li["n_normal"] == 0 and li["prev_end_status"] == "pending")
    ok("T1: Low 보류 경과 15(첫 Low -> 다음 <= 70), b 0, c 0, Low 구간 10", abs(li["low_hold_elapsed_min"] - 15) < 1e-9 and li["r_b"] == 0 and
       li["r_c"] == 0 and abs(li["low_span_min"] - 10) < 1e-9)
    g1, g2, g3, g4 = (units_df(build_p3(cg, 15, 30, G)) for G in ("G1", "G2", "G3", "G4"))
    ok("T1 R30: G1 사건 2·표시 T1", _n(g1.to_dict("records")) == 2 and int(g1["indep_uncertain"].sum()) == 1 and (g1["flag_type"] == "T1").sum() == 1)
    ok("T1 R30: G2 사건 1·병합 T1 1", _n(g2.to_dict("records")) == 1 and int(g2["n_merge_T1"].sum()) == 1)
    ok("T1 R30: G3 사건 2·표시 0", _n(g3.to_dict("records")) == 2 and int(g3["indep_uncertain"].sum()) == 0)
    ok("T1 R30: G4 사건 1·병합 T1 1", _n(g4.to_dict("records")) == 1 and int(g4["n_merge_T1"].sum()) == 1)
    g4_10 = units_df(build_p3(cg, 15, 10, "G4"))
    ok("T1 R10: G4 병합 안 함(Low 보류 15 >= 10)·표시 없음", _n(g4_10.to_dict("records")) == 2 and int(g4_10["indep_uncertain"].sum()) == 0)
    ok("T1 R15: G4 lt 병합 안 함(정확히 R), le 병합", _n(build_p3(cg, 15, 15, "G4")) == 2 and _n(build_p3(cg, 15, 15, "G4", MEAS_A, "le")) == 1)
    ok("T1 측정 b R15: G1 표시(관측 회복 0 < 15)", int(units_df(build_p3(cg, 15, 15, "G1", "b_normal_span"))["indep_uncertain"].sum()) == 1)
    ok("T1 B_meaning: Low가 저혈당 쪽이라 묶음 1개", len(_cg([(0, 15, 60), (20, 30, "L"), (35, 50, 60), (55, 100, 100)], "B_meaning")["runs"]) == 1)
    # ---- T1b: Low + > 70
    cg = _cg([(0, 15, 60), (20, 20, "L"), (25, 30, 100), (35, 50, 60), (55, 100, 100)])
    li = _l0(cg)
    ok("T1b: 유형·a 15(첫 Low부터)·b 5·c 10·Low 보류 경과 NaN", li["type"] == "T1b" and abs(li["r_a"] - 15) < 1e-9 and abs(li["r_b"] - 5) < 1e-9 and li["r_c"] == 10
       and np.isnan(li["low_hold_elapsed_min"]))
    g1, g4 = units_df(build_p3(cg, 15, 30, "G1")), units_df(build_p3(cg, 15, 30, "G4"))
    ok("T1b R30: G1·G4 분리·표시 T1b, G2 병합", _n(g1.to_dict("records")) == 2 and (g1["flag_type"] == "T1b").sum() == 1 and
       _n(g4.to_dict("records")) == 2 and (g4["flag_type"] == "T1b").sum() == 1 and _n(build_p3(cg, 15, 30, "G2")) == 1)
    # ---- T2: High, 같은 시각 충돌(70을 사이에 둠)
    cg = _cg([(0, 15, 60), (20, 20, 100), (25, 25, "H"), (30, 30, 100), (35, 50, 60), (55, 100, 100)])
    ok("T2 High: 유형 T2·High 1", _l0(cg)["type"] == "T2" and _l0(cg)["n_high"] == 1)
    cg = _cg([(0, 15, 60), (20, 20, 100), (30, 45, 60), (50, 100, 100)], extra=[(25, 60), (25, 100)])
    ok("T2 충돌: 유형 T2·충돌 1", _l0(cg)["type"] == "T2" and _l0(cg)["n_conflict_split"] == 1)
    ok("T2 R30: G4 = G1(분리·표시 T2)", (units_df(build_p3(cg, 15, 30, "G4"))["flag_type"] == "T2").sum() == 1 and _n(build_p3(cg, 15, 30, "G4")) == 2)
    # ---- T3: 끊김
    t, v = _seq([(0, 15, 60)])
    t2, v2 = _seq([(30, 45, 60), (50, 120, 100)])
    cg = prepare(_obs(t + t2, v + v2), "A_pending", "strict7.5")
    li = _l0(cg)
    ok("T3 끊김: 유형 T3·앞 끝 gap·a 15·b 0", li["type"] == "T3" and li["prev_end_status"] == "gap" and abs(li["r_a"] - 15) < 1e-9 and li["r_b"] == 0)
    ok("T3 R30: G1 표시 T3, G2 사건 1, G4 = G1", (units_df(build_p3(cg, 15, 30, "G1"))["flag_type"] == "T3").sum() == 1 and
       _n(build_p3(cg, 15, 30, "G2")) == 1 and _n(build_p3(cg, 15, 30, "G4")) == 2)
    t, v = _seq([(0, 15, 60), (20, 60, 100)])
    t2, v2 = _seq([(75, 80, 100), (85, 100, 60), (105, 150, 100)])
    cg = prepare(_obs(t + t2, v + v2), "A_pending", "strict7.5")
    li = _l0(cg)
    ok("T3 관측 회복: a 65, b 45(끊김 시간 제외), c 55", li["type"] == "T3" and abs(li["r_a"] - 65) < 1e-9 and abs(li["r_b"] - 45) < 1e-9 and li["r_c"] == 55)
    # ---- G2와 G4 범위: T1 + T3 둘 다 짧을 때
    t, v = _seq([(0, 15, 60), (20, 25, "L"), (30, 45, 60)])
    t2, v2 = _seq([(60, 75, 60), (80, 200, 100)])
    cg = prepare(_obs(t + t2, v + v2), "A_pending", "strict7.5")
    g2, g4 = units_df(build_p3(cg, 15, 30, "G2")), units_df(build_p3(cg, 15, 30, "G4"))
    ok("G2 vs G4: G2 사건 1(T1·T3 병합), G4 사건 2(T1만 병합·T3 표시)", _n(g2.to_dict("records")) == 1 and int(g2["n_merge_T3"].sum()) == 1 and
       _n(g4.to_dict("records")) == 2 and int(g4["n_merge_T1"].sum()) == 1 and (g4["flag_type"] == "T3").sum() == 1)
    _, _, _, gc = link_tables(cg, dict(dataset="s", patient="s", mode="A_pending", gap="strict7.5"))
    r30 = [r for r in gc if r["link_set"] == "all_runs" and r["recovery_min"] == 30][0]
    ok("연결 수준: G4 후보 ⊂ G2 후보(G2 2, G4 1)", r30["n_g4_not_in_g2"] == 0 and r30["n_g2_merge"] == 2 and r30["n_g4_merge"] == 1)
    # ---- T4: 기록 시작·끝
    cg = _cg([(0, 15, 60), (20, 60, 100), (65, 85, 60)])
    e = event_summary(cg, units_df(build_base(cg, 15)), dict(persist_min=15))
    ok("T4: 기록 시작 1·기록 끝 1", e["n_record_start"] == 1 and e["n_record_end"] == 1)
    # ---- 순서 차이(단발 사이)
    cg = _cg([(0, 15, 60), (20, 25, 100), (30, 30, 60), (35, 40, 100), (45, 60, 60), (65, 200, 100)])
    ok("순서 P1 R15: 사건 2, R30: 사건 1·미충족 링크 1", _n(build_p1(cg, 15, 15, "G1")) == 2 and _n(build_p1(cg, 15, 30, "G1")) == 1 and
       int(units_df(build_p1(cg, 15, 30, "G1"))["n_blip_links"].sum()) == 1)
    ok("순서 P3·P2 R15: 사건 1", _n(build_p3(cg, 15, 15, "G1")) == 1 and _n(build_variant(cg, 15, ("P2_elapsed", 15, "G1", MEAS_A, "lt"), {})) == 1)
    ps = pre_short_info(cg, units_df(build_base(cg, 15)))
    ok("P3 직전 짧은 묶음: 거리 10·T0·포함 시 15분 앞당김·묶음 지속 0",
       np.isnan(ps["dist_a"].iloc[0]) and abs(ps["dist_a"].iloc[1] - 10) < 1e-9 and ps["type"].iloc[1] == "T0" and
       abs(ps["shift_if_included_min"].iloc[1] - 15) < 1e-9 and ps["short_span_min"].iloc[1] == 0)
    # ---- P2 지속 측정
    cg = _cg([(0, 5, 60), (10, 10, 100), (15, 20, 60), (25, 120, 100)])
    ok("P2 경과 N15 사건 1, 관측 N15 사건 0, P1·P3 0", _n(build_variant(cg, 15, ("P2_elapsed", 15, "G1", MEAS_A, "lt"), {})) == 1 and
       _n(build_variant(cg, 15, ("P2_observed", 15, "G1", MEAS_A, "lt"), {})) == 0 and _n(build_p1(cg, 15, 15, "G1")) == 0 and _n(build_p3(cg, 15, 15, "G1")) == 0)
    e = event_summary(cg, units_df(build_variant(cg, 15, ("P2_elapsed", 15, "G1", MEAS_A, "lt"), {})), dict(persist_min=15))
    ok("P2 경과: 경과로만 충족 1·정상 비율 0.5", e["n_elapsed_only"] == 1 and abs(e["normal_share_max"] - 0.5) < 1e-9)
    # ---- 4분 59초 지속, ECG 창, 변형 수
    cg = prepare(_obs([0, 4.983, 9.967, 14.95, 19.933, 25], [60, 60, 60, 60, 100, 100]), "A_pending", "strict7.5")
    ok("4분 59초: 시각 기준 N15 no·개수 기준 yes", cg["qual"][15][0] == "no" and cg["qualc"][15][0] == "yes")
    t0 = pd.Timestamp("2022-01-01 06:00:00").value
    us, ue = np.array([t0 - 50 * MIN_NS]), np.array([t0 - 15 * MIN_NS])
    d = pd.DataFrame(dict(onset=[t0], qual=["yes"], start_uncertain=[""], indep_uncertain=[False]))
    rows = {(r["horizon_min"], r["input_min"]): r["n_ecg_full"] for r in event_ecg_rows(us, ue, d, {})}
    ok("ECG: H15 L30 full, H15 L45 아님, H30 L15 full, H30 L30 아님, H60 L5 아님",
       rows[(15, 30)] == 1 and rows[(15, 45)] == 0 and rows[(30, 15)] == 1 and rows[(30, 30)] == 0 and rows[(60, 5)] == 0)
    ok("변형 수: ① 65, ② 88, 예측 시점 17", len(variants_set1()) == 65 and len(variants_set2()) == 88 and len(t_set()) == 17)
    # ---- 시각 계단 처리(none·B_flag·D_exclude)
    t, v = _seq([(0, 15, 60), (20, 45, 100), (50, 65, 60), (70, 200, 100)])
    o1, w1 = _obs(t, v), _win([("overlap", 25, 40)])
    cn, cb, cd = (prepare(o1, "A_pending", "strict7.5", c, w1) for c in ("none", "B_flag", "D_exclude"))
    ln, lb, ld = _l0(cn), _l0(cb), _l0(cd)
    ok("계단 none: 구간이 있어도 쓰지 않음(T0·표시 없음)", ln["type"] == "T0" and ln["clock_flag"] == "" and not ln["clock_tc"])
    ok("계단 B: type·base_type T0 그대로, clock_flag overlap, TC 표시", lb["type"] == "T0" and lb["base_type"] == "T0" and lb["clock_flag"] == "overlap"
       and lb["clock_tc"] and abs(lb["r_a"] - ln["r_a"]) < 1e-9)
    pn, pb = units_df(build_p3(cn, 15, 45, "G1")), units_df(build_p3(cb, 15, 45, "G1"))
    sn, sb = event_summary(cn, pn, dict(persist_min=15)), event_summary(cb, pb, dict(persist_min=15))
    ok("계단 B: 병합 판정 그대로(P3 G1 R45 사건 1 = none), 표시 연결 넘어 병합 1·표시 사건 1·표시 없는 사건 0",
       _n(pn.to_dict("records")) == 1 and _n(pb.to_dict("records")) == 1 and sb["n_clock_merge"] == 1 and sb["n_clock_any"] == 1
       and sb["n_clock_free_events"] == 0 and sb["n_clock_event_window"] == 1)
    ok("계단 none: 사건 표시 열 모두 0", all(v_ == 0 for k_, v_ in sn.items() if k_.startswith("n_clock_") and k_ != "n_clock_free_events"))
    ok("계단 B: 표시 열을 빼면 사건 수 표 행이 none과 같음", _cmp_rows([sn], [sb])[2] == 0)
    ok("계단 D: 겹침 구간 관측 4개 제외, 연결 T3·excluded", cd["n_obs_excluded"] == 4 and ld["type"] == "T3" and ld["base_type"] == "T3"
       and ld["clock_flag"] == "excluded")
    ok("계단 D: P3 G1 R45 사건 2(T3 분리·표시), G2 R45 사건 1", _n(build_p3(cd, 15, 45, "G1")) == 2 and
       (units_df(build_p3(cd, 15, 45, "G1"))["flag_type"] == "T3").sum() == 1 and _n(build_p3(cd, 15, 45, "G2")) == 1)
    rr = []
    d_exclusion_checks(cd, dict(dataset="s", patient="s", mode="A_pending", gap="strict7.5"), rr)
    ok("계단 D 점검 함수: 구간 안 관측 0·구간 끊김·excluded 연결 T3 모두 통과", len(rr) == 3 and all(r_["ok"] for r_ in rr))
    t, v = _seq([(0, 30, 60), (35, 100, 100)])
    o2, w2 = _obs(t, v), _win([("overlap", 20, 40)])
    b2, d2 = prepare(o2, "A_pending", "strict7.5", "B_flag", w2), prepare(o2, "A_pending", "strict7.5", "D_exclude", w2)
    ok("계단 B: 묶음 [시작, 끝]이 구간과 만남, 끝 회복이라 끝 표시 없음", bool(b2["run_window"][0]) and b2["run_end_flag"][0] == "" and
       b2["runs"]["end_status"].iloc[0] == "recovered")
    ok("계단 D: 제외로 묶음이 끊김으로 끝남 -> 끝 표시 excluded", d2["runs"]["end_status"].iloc[0] == "gap" and d2["run_end_flag"][0] == "excluded")
    t, v = _seq([(0, 15, 60), (20, 30, 100), (400, 415, 60), (420, 500, 100)])
    o3, w3 = _obs(t, v), _win([("fake_gap", 30, 400)])
    n3, b3, d3 = (prepare(o3, "A_pending", "strict7.5", c, w3) for c in ("none", "B_flag", "D_exclude"))
    ok("계단 가짜 결측: none 표시 없음, B·D 연결 T3·fake_gap, 다음 묶음 시작 표시 fake_gap, D 제외 0",
       _l0(n3)["clock_flag"] == "" and _l0(b3)["type"] == "T3" and _l0(b3)["clock_flag"] == "fake_gap" and _l0(d3)["clock_flag"] == "fake_gap"
       and b3["run_start_flag"][1] == "fake_gap" and n3["run_start_flag"][1] == "" and d3["n_obs_excluded"] == 0)
    t, v = _seq([(0, 15, 60), (20, 25, 100), (30, 45, 60), (50, 55, 100), (60, 75, 60), (80, 400, 100)])
    o4 = _obs(t, v)
    base4 = prepare(o4, "A_pending", "strict7.5")
    same = True
    for c in ("B_flag", "D_exclude"):
        c4 = prepare(o4, "A_pending", "strict7.5", c, _win([]))
        for vv in (BASE_V, ("P1", 30, "G1", MEAS_A, "lt"), ("P3", 15, "G2", MEAS_A, "lt"), ("P2_elapsed", 30, "G4", "b_normal_span", "le")):
            same &= _cmp_rows(units_df(build_variant(base4, 15, vv, {})), units_df(build_variant(c4, 15, vv, {})))[2] == 0
    ok("계단 구간 없음: B·D 단위 목록이 none과 같음(4개 변형)", same)
    # ---- 8명 실행용 진단: 추적 묶음 대응, 앞으로 간 계단 연결, ALIGN_UNCERTAIN
    t, v = _seq([(0, 30, 60), (35, 100, 100), (105, 115, 60), (120, 145, 100), (150, 155, 60), (160, 300, 100)])
    o5 = _obs(t, v)
    w5 = _win([("overlap", 10, 20), ("overlap", 148, 157)]).assign(step_no=[1, 2])
    cgs5 = {c: prepare(o5, "A_pending", "strict7.5", c, w5) for c in ("none", "B_flag", "D_exclude")}
    u5 = cgs5["none"]["runs"].copy()
    for c_ in ("onset", "last_hypo", "end_time"):
        u5[c_] = pd.to_datetime(u5[c_].astype("int64"))
    for N_ in C.PERSIST_MIN:
        u5[f"qual_time_{N_}"] = cgs5["none"]["qual"][N_]
    u5 = u5.assign(dataset="s", patient="s", mode="A_pending", gap="strict7.5")
    tr5 = tracked_runs(u5, "s", "s", w5)
    ok("추적: 겹침 구간과 만나는 묶음 2개(0~30분, 150~155분), 계단 번호 1·2", list(tr5["run_no"]) == [0, 2] and list(tr5["window_steps"]) == ["1", "2"])
    st5 = {}
    for c_ in ("none", "B_flag", "D_exclude"):
        for N_ in (0, 15):
            for vv in (BASE_V, ("P3", 45, "G1", MEAS_A, BOUND_LT)):
                st5[(c_, N_, vv[0], vv[1] if vv[1] is not None else -1)] = units_df(build_variant(cgs5[c_], N_, vv, {}))
    ir5 = pd.DataFrame(clock_impact_rows(tr5, st5, cgs5, "s", "s"))
    rel = lambda c_, N_, o_, rn: ir5[(ir5.clock == c_) & (ir5.persist_min == N_) & (ir5.order == o_) & (ir5.run_no == rn)]["relation"].iloc[0]  # noqa: E731
    ok("대응 none: 병합 없음 N0 두 묶음 1:1, P3 R45 N0에서 150분 묶음은 앞 묶음과 한 사건(many:1)",
       rel("none", 0, "base", 0) == "1:1" and rel("none", 0, "base", 2) == "1:1" and rel("none", 0, "P3", 2) == "many:1")
    ok("대응 D: 0~30분 묶음은 가운데 제외로 둘로 나뉨(N0 1:many), N15 사건 아님, 150분 묶음은 관측 모두 제외(removed)",
       rel("D_exclude", 0, "base", 0) == "1:many" and rel("D_exclude", 15, "base", 0) == "no_event" and rel("D_exclude", 0, "base", 2) == "removed")
    ok("대응 B: 모든 행이 none과 같은 사건", bool(ir5[ir5.clock == "B_flag"]["same_events_as_none"].all()))
    rr = []
    impact_checks(ir5.to_dict("records"), tr5, "s", "s", rr)
    ok("대응 점검 함수: none 병합 없음 대응·B = none 통과", len(rr) == 2 and all(r_["ok"] for r_ in rr))
    w3f = w3.assign(step_no=[1], window_h=[370 / 60])
    lk3, _, _, _ = link_tables(n3, dict(dataset="s", patient="s", mode="A_pending", gap="strict7.5", clock="none"))
    fw3 = forward_step_rows(lk3, w3f, "s", "s")
    ok("앞으로 간 계단 진단: 연결 1개(T3), a 380, 계단 370분, 참고값 10(따로 열)", len(fw3) == 1 and fw3[0]["type"] == "T3" and
       abs(fw3[0]["r_a_min"] - 380) < 1e-9 and abs(fw3[0]["fake_step_total_min"] - 370) < 1e-9 and abs(fw3[0]["ref_a_minus_step_min"] - 10) < 1e-9)
    ok("앞으로 간 계단 진단은 판정을 바꾸지 않음: B 연결 type T3·병합 판정 none과 같음",
       _l0(b3)["type"] == _l0(n3)["type"] == "T3" and _n(build_p3(b3, 0, 60, "G2")) == _n(build_p3(n3, 0, 60, "G2")))
    saved = C.ALIGN_UNCERTAIN
    t0s = pd.Timestamp("2022-01-01 06:00:00")
    try:
        C.ALIGN_UNCERTAIN = (("s", "s", str(t0s), str(t0s + pd.Timedelta(minutes=120))),)
        al5 = align_uncertain_rows(cgs5["none"], w5, "s", "s")
    finally:
        C.ALIGN_UNCERTAIN = saved
    ok("ALIGN_UNCERTAIN 점검: 범위 안 계단 구간 1, 범위 묶음 2 중 계단에도 걸린 것 1·범위에만 걸린 것 1",
       len(al5) == 1 and al5[0]["n_clock_windows_inside"] == 1 and al5[0]["n_runs_align"] == 2 and al5[0]["n_runs_both"] == 1 and al5[0]["n_align_only"] == 1)
    # ---- 회귀 비교: 식별 열 기준(행 순서 무관)
    ko_ = ["dataset", "patient", "R"]
    old_ = pd.DataFrame(dict(dataset="d", patient=["p1", "p1", "p2", "p2", "p3"], R=[15.0, 30.0, 15.0, 30.0, 15.0], v=[1, 2, 3, 4, np.nan]))
    new_ = pd.concat([old_[old_.patient == "p2"], old_[old_.patient == "p3"], old_[old_.patient == "p1"]]).assign(extra=9)
    new_["R"] = new_["R"].astype(int)
    ok("회귀 비교: 환자 순서가 바뀌고 숫자 형식(15 / 15.0)·새 열이 달라도 일치", compare_keyed(old_, new_, ko_)["n_bad"] == 0)
    nv_ = new_.copy()
    nv_.loc[nv_.patient.eq("p2") & nv_.R.eq(30), "v"] = 5
    r_ = compare_keyed(old_, nv_, ko_)
    ok("회귀 비교: 값 하나가 다르면 실패(값 다른 행 1)", r_["n_bad"] == 1 and r_["n_value_diff"] == 1)
    nn_ = new_.copy()
    nn_.loc[nn_.patient.eq("p3"), "v"] = 0
    ok("회귀 비교: 빈 값이 숫자로 바뀌어도 실패", compare_keyed(old_, nn_, ko_)["n_value_diff"] == 1)
    r_ = compare_keyed(old_, pd.concat([new_, new_.iloc[[0]]]), ko_)
    ok("회귀 비교: 식별 열 중복은 대응시키지 않고 실패", r_["n_bad"] > 0 and r_["dup_new"] == 2 and r_["n_value_diff"] == 0)
    r_ = compare_keyed(old_, new_.iloc[1:], ko_)
    ok("회귀 비교: 한쪽에만 있는 행은 실패", r_["n_bad"] == 1 and r_["only_old"] == 1)
    r_ = compare_keyed(old_, new_.drop(columns="v"), ko_)
    ok("회귀 비교: 기존 열이 새 표에 없으면 실패", r_["n_bad"] > 0 and r_["missing_cols"] == ["v"])
    r_ = compare_keyed(old_.assign(R=15.0), new_, ko_)
    ok("회귀 비교: 식별 열이 부족해 키가 겹치면 실패", r_["n_bad"] > 0 and r_["dup_old"] > 0)
    # ---- 직전 실행 비교(regress_prev): 식별 열 등록·미등록 표·회복 불확실 진단 표
    ok("직전 비교 식별 열: 진단 표 등록(변형 9열 + onset·end_time), 미등록 표는 None, REGRESS_KEYS 표는 clock 열 추가",
       prev_keys_for("recovery_uncertain_diag", [])[-2:] == ["onset", "end_time"] and prev_keys_for("no_such_table", ["clock"]) is None
       and prev_keys_for("run_cases", ["clock"]) == REGRESS_KEYS["run_cases"] + ["clock"] and prev_keys_for("run_cases", []) == REGRESS_KEYS["run_cases"])
    dg_ = pd.DataFrame(dict(dataset="physiocgm", patient=["p1", "p1", "p1", "p9"], clock="B_flag", mode="A_pending", gap="strict7.5",
                            persist_min=[0, 0, 0, 0], order=["base", "P3", "P3", "base"], recovery_min=[-1, 15, 30, -1], G=["-", "G1", "G1", "-"],
                            onset=["2022-01-01 10:00:00"] * 3 + ["2022-01-02 10:00:00"],
                            end_time=["2022-01-01 10:35:00", "2022-01-01 10:50:00", "2022-01-01 10:50:00", "2022-01-02 10:30:00"],
                            tt_class=["R2", "R3", "R3", "R2"]))
    kd_ = prev_keys_for("recovery_uncertain_diag", dg_.columns)
    ok("진단 표 식별 열: 같은 사건 시작이 여러 변형에 있어도 행이 유일", not dg_.duplicated(kd_).any())
    dv_ = dg_.copy()
    dv_.loc[1, "tt_class"] = "R1"
    ok("진단 표 비교: 같은 행 순서 바뀜 = 일치, R 분류 하나 다르면 실패", compare_keyed(dg_, dg_.iloc[::-1], kd_)["n_bad"] == 0
       and compare_keyed(dg_, dv_, kd_)["n_value_diff"] == 1)
    de_ = dg_.copy()
    de_.loc[0, "end_time"] = "2022-01-01 10:40:00"
    r_ = compare_keyed(dg_, de_, kd_)
    ok("진단 표 비교: 최종 회복 관측 시각이 바뀌면 한쪽에만 있는 행으로 실패", r_["n_bad"] == 2 and r_["only_old"] == 1 and r_["only_new"] == 1)
    saved_out = (globals()["OUT_RESULTS"], globals()["OUT_PROCESSED"])
    with tempfile.TemporaryDirectory() as td_:
        try:
            globals()["OUT_RESULTS"], globals()["OUT_PROCESSED"] = Path(td_) / "r", Path(td_) / "p"
            pr_, pp_ = OUT_RESULTS / "pilot_event_prevx", OUT_PROCESSED / "pilot_event_prevx"
            nr_, np_ = Path(td_) / "nr", Path(td_) / "np"
            for d_ in (pr_, pp_, nr_, np_):
                d_.mkdir(parents=True)
            (pr_ / "run_info.json").write_text(json.dumps(dict(patients=["physiocgm/p1", "physiocgm/p9"])), encoding="utf-8")
            unreg_ = pd.DataFrame(dict(dataset=["physiocgm"], patient=["p1"], x=[1]))
            for d_, df_ in ((pr_, dg_), (nr_, dg_[dg_.patient == "p1"].iloc[::-1])):
                df_.to_csv(d_ / "recovery_uncertain_diag.csv", index=False, encoding="utf-8")
                unreg_.to_csv(d_ / "zz_unregistered.csv", index=False, encoding="utf-8")
            rows_ = []
            regress_prev(nr_, np_, "prevx", [("physiocgm", "p1")], rows_)
            got_ = {r["check"]: r for r in rows_}
            ok("regress_prev: 진단 표 공통 환자(p1)만 비교해 일치, 미등록 표는 중단 없이 실패로 기록",
               got_["regress_prev_recovery_uncertain_diag"]["ok"] and not got_["regress_prev_zz_unregistered"]["ok"] and len(rows_) == 2)
            dv_[dv_.patient == "p1"].to_csv(nr_ / "recovery_uncertain_diag.csv", index=False, encoding="utf-8")
            rows_ = []
            regress_prev(nr_, np_, "prevx", [("physiocgm", "p1")], rows_)
            ok("regress_prev: 진단 표 값이 다르면 실패", not {r["check"]: r for r in rows_}["regress_prev_recovery_uncertain_diag"]["ok"])
        finally:
            globals()["OUT_RESULTS"], globals()["OUT_PROCESSED"] = saved_out
    # ---- 회복 불확실 표시(판정 불변, 표시·집계만)
    def ru_case(spec, wspec, clock="B_flag", ds="physiocgm", v=BASE_V, N=15):
        t_, v_ = _seq(spec)
        cg_ = prepare(_obs(t_, v_), "A_pending", "strict7.5", clock, _win(wspec) if wspec else _win([]))
        raw_ = units_df(build_variant(cg_, N, v, {}))
        return cg_, raw_, add_recovery_uncertain(cg_, raw_, ds)

    def ru_yes(d_):
        e_ = d_[d_["qual"] == "yes"]
        return list(e_["recovery_uncertain"].astype(object)), list(e_["recovery_uncertain_step"])

    S1 = [(0, 20, 100), (25, 45, 60), (50, 100, 100)]   # 25~45분 <= 70(N15 충족), 50분 첫 > 70(회복)
    ok("회복 불확실: 회복 관측(50분)이 겹침 구간 [50, 55] 시작 = 1·구간 번호 1", ru_yes(ru_case(S1, [("overlap", 50, 55)])[2]) == ([1], ["1"]))
    ok("회복 불확실: 구간 끝 = 회복 관측 [48, 50] = 1(양 끝 포함)", ru_yes(ru_case(S1, [("overlap", 48, 50)])[2]) == ([1], ["1"]))
    ok("회복 불확실: 구간이 회복 관측 1초 뒤에서 시작하면 0", ru_yes(ru_case(S1, [("overlap", 50 + 1 / 60, 60)])[2]) == ([0], [""]))
    ok("회복 불확실: 끝이 끊김(gap)이면 구간 안이어도 0",
       ru_yes(ru_case([(0, 20, 100), (25, 45, 60), (60, 100, 100)], [("overlap", 44, 46)])[2]) == ([0], [""]))
    ok("회복 불확실: 끝이 보류(Low)면 0", ru_yes(ru_case([(0, 20, 100), (25, 45, 60), (50, 50, "L"), (55, 100, 100)], [("overlap", 49, 51)])[2])[0] == [0])
    S2 = [(0, 20, 100), (25, 45, 60), (50, 50, 100), (55, 60, 60), (65, 120, 100)]   # P3 R45: 50분 회복 뒤 55분 재저혈당 -> 병합, 최종 회복 65분
    P3v = ("P3", 45, "G1", MEAS_A, BOUND_LT)
    cgm_, _, dm_ = ru_case(S2, [("overlap", 49, 51)], v=P3v)
    ok("회복 불확실 P3: 중간 묶음 회복만 구간 안 -> 사건 0, 중간 연결은 clock 표시(n_clock_merge 1)",
       ru_yes(dm_) == ([0], [""]) and int(dm_[dm_["qual"] == "yes"]["n_clock_merge"].iloc[0]) == 1)
    ok("회복 불확실 P3: 최종 묶음 회복(65분)이 구간 안 -> 1", ru_yes(ru_case(S2, [("overlap", 64, 66)], v=P3v)[2]) == ([1], ["1"]))
    ok("회복 불확실 병합 없음: 첫 사건 회복(50분)이 구간 안 -> 첫 사건 1", ru_yes(ru_case(S2, [("overlap", 49, 51)])[2])[0] == [1])
    ok("회복 불확실: none 0, D 0(겹침 관측 제외로 끝이 gap), 구간 없는 환자 0",
       ru_yes(ru_case(S1, [("overlap", 48, 52)], clock="none")[2])[0] == [0] and
       ru_yes(ru_case(S1, [("overlap", 48, 52)], clock="D_exclude")[2])[0] == [0] and ru_yes(ru_case(S1, [])[2])[0] == [0])
    _, _, dd1 = ru_case(S1, [("overlap", 48, 52)], ds="d1namo")
    e1 = event_summary(ru_case(S1, [("overlap", 48, 52)], ds="d1namo")[0], dd1, dict(dataset="d1namo", persist_min=15))
    ok("회복 불확실: 송신기 시각 없는 자료(d1namo)는 NA(0과 구분), 사건 수 표 열도 NA",
       bool(dd1["recovery_uncertain"].isna().all()) and np.isnan(e1["n_recovery_uncertain"]) and np.isnan(e1["n_events_excl_recovery_uncertain"]))
    cg1, raw1, d1_ = ru_case(S1, [("overlap", 50, 55)])
    s_raw, s_ru = event_summary(cg1, raw1, dict(dataset="physiocgm", persist_min=15)), event_summary(cg1, d1_, dict(dataset="physiocgm", persist_min=15))
    same_cols = all((s_raw[k] == s_ru[k]) or (pd.isna(s_raw[k]) and pd.isna(s_ru[k])) for k in s_raw if "recovery_uncertain" not in k)
    ok("회복 불확실: 표시 사건은 event_window 안(부분집합), n_clock_any·사건 수 등 기존 열 그대로, 포함 1·제외 0",
       _hit_window(cg1["cw"], int(d1_["onset"].iloc[0]), int(d1_["end_time"].iloc[0])) and same_cols and s_ru["n_clock_event_window"] == 1 and
       s_ru["n_recovery_uncertain"] == 1 and s_ru["n_events_excl_recovery_uncertain"] == s_ru["n_events"] - 1 and
       s_ru["n_recovered_excl_recovery_uncertain"] == 0)
    ok("회복 불확실: end_status·start_uncertain 등 단위 표 기존 열 불변",
       d1_.drop(columns=list(RU_COLS)).equals(raw1) and list(d1_["end_status"]) == list(raw1["end_status"]))
    # 영향 가능 구간: (회복 관측, 구간 끝 + 60분] 합집합, 중복 없이
    t0n = pd.Timestamp("2022-01-01 06:00:00").value
    Tg = t0n + np.arange(0, 205, 5) * MIN_NS
    cwm = dict(ovl_s=np.array([t0n + 48 * MIN_NS]), ovl_e=np.array([t0n + 55 * MIN_NS]), ovl_step=np.array([1]))
    dm2 = pd.DataFrame(dict(qual=["yes", "yes", "no"], recovery_uncertain=pd.array([1, 1, 1], dtype="Int64"), recovery_uncertain_step=["1", "1", "1"],
                            end_time=[t0n + 50 * MIN_NS, t0n + 53 * MIN_NS, t0n + 54 * MIN_NS]))
    mk, niv, nbad = recovery_impact_mask(Tg, dict(cw=cwm), dm2)
    ok("영향 가능 구간: 겹치는 두 사건 합집합 (50, 115] = 시점 13개(중복 계산 없음), 지속 미충족 단위 제외", int(mk.sum()) == 13 and niv == 2 and nbad == 0)
    dm3 = dm2.assign(end_time=[t0n + 200 * MIN_NS, t0n + 53 * MIN_NS, t0n])
    ok("영향 가능 구간: 시작 >= 끝인 비정상 구간은 세고 마스크에 넣지 않음", recovery_impact_mask(Tg, dict(cw=cwm), dm3)[2] == 1)
    ok("영향 가능 구간: 표시 열 NA(확인 불가)면 None", recovery_impact_mask(Tg, dict(cw=cwm), dm2.assign(recovery_uncertain=pd.array([pd.NA] * 3, dtype="Int64")))[0] is None)

    # 송신기 순서 진단(R1/R2/R3): 합성 원본 행. (tt 초, 표시 초, 값)
    def tt_rows(spec):
        r_ = pd.DataFrame([dict(tx_no=0, tt=a, file_index=i, disp_ns=t0n + int(b * 1e9), raw_value=str(c)) for i, (a, b, c) in enumerate(spec)])
        r_["val"] = pd.to_numeric(r_["raw_value"], errors="coerce")
        r_["low"] = (r_["val"] <= C.HYPO_MGDL) | (r_["raw_value"] == C.CGM_LOW_TEXT)
        return r_.sort_values(["tx_no", "tt", "file_index"]).reset_index(drop=True)
    lhn, enn = t0n, t0n + int(300e9)
    r1_ = tt_order_class(tt_rows([(0, 0, 60), (300, 300, 80)]), lhn, enn)
    r2_ = tt_rows([(0, 0, 60), (300, 301, 55), (600, 601, 58), (900, 901, 75), (4000, 300, 130)])
    r3_ = tt_order_class(tt_rows([(0, 0, 60), (300, 301, 80), (4000, 300, 130)]), lhn, enn)
    c2_ = tt_order_class(r2_, lhn, enn)
    ok("송신기 순서 진단: R1(회복 관측 = 순서상 다음), R2(순서상 다음도 <= 70, <= 70 10분 더 이어짐), R3(다음 > 70이나 다른 행)",
       r1_["tt_class"] == "R1" and c2_["tt_class"] == "R2" and abs(c2_["tt_hypo_continues_min"] - 10) < 1e-9 and r3_["tt_class"] == "R3")
    ok("송신기 순서 진단: 마지막 <= 70 행이 둘이면 ambiguous", tt_order_class(tt_rows([(0, 0, 60), (5, 0, 61), (300, 300, 80)]), lhn, enn)["tt_class"] == "ambiguous")
    n_fail = sum(not r for _, r in res)
    for name, r in res:
        print(f"[{'OK' if r else '실패'}] {name}")
    print(f"selftest: {len(res) - n_fail}/{len(res)} 통과, 실패 {n_fail}건 {[n for n, r in res if not r]}")
    return 1 if n_fail else 0


def main():
    ap = argparse.ArgumentParser(description="v2 2단계 CGM 저혈당 사건 정의 파일럿(비교 조사)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="합성 자료 시험")
    r = sub.add_parser("run", help="지정 환자 실행")
    r.add_argument("--tag", required=True, help="출력 폴더 이름 끝(예: test_20261118_b)")
    r.add_argument("--patients", default="", help="dataset/patient 쉼표 목록")
    r.add_argument("--all", action="store_true", help="전체 19명(CJ 별도 승인 후에만)")
    r.add_argument("--clock", default=",".join(C.CLOCK_HANDLING_VARIANTS), help="시각 계단 처리 방식(none으로 시작, 쉼표 목록)")
    r.add_argument("--clock-tag", default=CLOCK_TAG, help="계단 구간 표 태그(clock_steps_<tag>, 검증 통과본만)")
    r.add_argument("--regress-prev", default=PREV_TAG, help="기존 열을 비교할 직전 실행 태그(빈 값이면 생략)")
    a = ap.parse_args()
    sys.exit(selftest() if a.cmd == "selftest" else run(a))


if __name__ == "__main__":
    main()
