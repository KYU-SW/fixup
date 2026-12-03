# v2 D1 최종 라벨 생성·검증(2026-11-25 CJ 승인, 정의 15항목은 v2/design-notes.md 결정 기록 2026-11-25 "D1 최종 라벨 정의 확정")
#
# 무엇을 하나: CGM 관측으로 예측 시점 t(시계 정각 5분 격자)마다 지평 H15·H30·H45·H60 라벨을 만들고 데이터셋별로 따로 저장·집계한다.
#   - 주 정의(기존 구현 그대로): <= 70 mg/dL, N15(첫~마지막 <= 70 측정 실제 시각 차 >= 15분), A_pending, strict7.5, B_flag,
#     사건 P3·R30·G1(측정 a·경계 lt), 회복기 제외 X30 입력 겹침([e, e+35)), 최근 CGM 5분, 음성 D1', 입력 ECG [t-5, t).
#   - 민감도 표시(주 라벨을 바꾸지 않는 열): N0 라벨(y_N0), D2 근처(near_event_d2), 회복 불확실(pos_event_ru, t_ru_impact),
#     양성 중간 결측·보류(pos_gap_to_onset, pos_pending_to_onset), 미래 끊김 없음(reach_horizon).
#   - 기존 함수만 import(unit4_availability, pilot_event_def, label_yield_compare, model_dataset, ecg_cgm_availability). 기존 파일 수정 없음.
#
# 검증: V1 selftest(합성 규칙), V2 기존 결과 재현(model_dataset 메모리 라벨·저장 집계, label_yield 집계), V3 원 CGM 관측으로 독립 재검사,
#       V4 새 집계(중간 결측 양성 등), V5 라벨 파일 열 규칙(CGM 값·HRV 특징 열 없음).
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\labeling\label_final.py selftest
#   .venv\Scripts\python.exe -B scripts\labeling\label_final.py run --tag test_<환자ID>_20261125_a --patients physiocgm/<환자ID>
#   .venv\Scripts\python.exe -B scripts\labeling\label_final.py run --tag 20261125_a --allow-full      (전체, 별도 승인 후)
#   출력: data/processed/v2/labels_final_<tag>/<dataset>/(labels.csv.gz, events.csv)
#         results/v2/label_final_<tag>/(<dataset>/summary.csv·checks.csv, figures/, report.md, run_info.json)
#   출력 폴더가 있으면 중단(덮어쓰기 없음).

import argparse
import json
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import constants_v2 as C  # noqa: E402
import unit4_availability as U  # noqa: E402  (함수만 재사용)
import pilot_event_def as P  # noqa: E402  (함수만 재사용)
import label_yield_compare as LY  # noqa: E402  (함수·고정값만 재사용)
import model_dataset as MD  # noqa: E402  (라벨 조립·재현 대조용)
import ecg_cgm_availability as A  # noqa: E402  (사건 근처 표시)

RES = REPO_ROOT / "results" / "v2"
PROC = REPO_ROOT / "data" / "processed" / "v2"
MD_RUN = RES / "model_dataset_20261121_a"
LY_RUN = LY.RES / "label_yield_20261120_a"
MIN_NS = U.MIN_NS
HORIZONS = tuple(C.HORIZONS_MIN)
N_MAIN, N_SENS = 15, 0
VARIANT = LY.CONDS["P3_R30"]          # ("P3", 30, "G1", 측정 a, 경계 lt)
X_MIN, XMODE = 30, "input_overlap"    # 회복기 제외 [e, e+30+5)
RECENT = LY.RECENT                    # 최근 CGM 5분
INPUT_MIN = C.ECG_INPUT_MIN
MODE, GAP, CLOCK = LY.MODE, LY.GAP, LY.CLOCK
LABEL_COLS = ["dataset", "patient", "t", "horizon", "state", "rec_excl", "y", "event", "event_onset", "tier", "day",
              "t_obs_coincident", "reach_horizon", "pos_gap_to_onset", "pos_pending_to_onset", "pos_short_to_onset",
              "near_event_d2", "pos_event_ru", "t_ru_impact", "y_N0", "event_N0"]
# 라벨 파일에 있으면 안 되는 열 이름 조각(CGM 값·HRV 특징·식사·인슐린·활동). V5 검사용
FORBIDDEN_COL_PARTS = ("value", "mgdl", "glucose", "cgm_", "meannn", "sdnn", "rmssd", "pnn50", "sd1", "sd2", "meal", "insulin", "activity")


def ns_str(x):
    """ns 정수 배열 -> 'YYYY-MM-DD HH:MM:SS' 문자열(빈 값은 '')."""
    x = np.asarray(x, dtype="int64")
    s = pd.to_datetime(x).strftime("%Y-%m-%d %H:%M:%S").to_numpy(dtype=object)
    s[x < 0] = ""
    return s


def count_between(sorted_x, lo, hi):
    """정렬된 배열에서 열린 구간 (lo, hi) 안 원소 수(벡터)."""
    return np.searchsorted(sorted_x, hi, "left") - np.searchsorted(sorted_x, lo, "right")


# ============================================================ 환자 1명 라벨
def event_units(cg, N, ds):
    """사건 단위 표(P3·R30·G1)와 파생 배열. 출력: dict(d, q, yes, oy(확실한 시작 충족 사건 시작 정렬), ends(회복 관측 충족 사건 끝))."""
    d = P.units_df(P.build_variant(cg, N, VARIANT, {}))
    d = P.add_recovery_uncertain(cg, d, ds)
    q = d["qual"].to_numpy()
    yes = q == "yes"
    rec = d["end_status"].to_numpy() == "recovered"
    cert = d["start_uncertain"].to_numpy() == ""
    oy = np.sort(d["onset"].to_numpy("int64")[yes & cert])
    ends = np.sort(d["end_time"].to_numpy("int64")[yes & rec])
    return dict(d=d, q=q, yes=yes, oy=oy, ends=ends)


def label_patient(ds, p, obs, wp, tier_map=None, horizons=HORIZONS):
    """환자 1명의 시점별 라벨과 사건 표를 만든다(메모리).
    입력: obs(단위 4 cgm_observations 형식, 환자 1명), wp(계단 구간 행), tier_map(Series: 창 시작 w0 ns -> 층 'A'/'B').
    출력: (라벨 DataFrame(t_ns 열 포함), 사건 DataFrame, 부가 정보 dict)."""
    cg = P.prepare(obs, MODE, GAP, CLOCK, wp)
    pt, ps, seg = cg["pt"], cg["ps"], cg["seg"]
    T = U.grid_times(np.unique(obs["time"].to_numpy("datetime64[ns]").astype("int64")))
    ev = event_units(cg, N_MAIN, ds)
    ev0 = event_units(cg, N_SENS, ds)
    d = ev["d"]
    ex = LY.recovery_mask(T, ev["ends"], X_MIN, XMODE)
    ex0 = LY.recovery_mask(T, ev0["ends"], X_MIN, XMODE)
    near = A.near_event(T, d, ev["yes"])
    ru_mask, n_ru_events, n_ru_bad = P.recovery_impact_mask(T, cg, d)
    # 층: 입력 창 [t-5, t)의 시작 w0 = t - 5분이 HRV 특징 창 시작과 같으면 그 층, 없으면 none
    if tier_map is not None and len(tier_map):
        tier = tier_map.reindex(T - INPUT_MIN * MIN_NS).fillna("none").to_numpy(dtype=object)
    else:
        tier = np.full(len(T), "none", dtype=object)
    day = pd.to_datetime(T).hour.to_numpy() >= C.DAY_START_HOUR
    coinc = np.isin(T, pt)
    idx = np.searchsorted(pt, T, "right") - 1
    has = idx >= 0
    ii = np.where(has, idx, 0)
    seg_last = pd.Series(pt).groupby(seg).max().to_numpy()
    pend_t = pt[ps == "pending"]
    short_on = np.sort(d["onset"].to_numpy("int64")[ev["q"] == "no"])
    # 충족 사건의 회복 불확실 값(사건 시작 -> 값). D1NAMO는 NA
    ru_by_onset = pd.Series(d["recovery_uncertain"].to_numpy(), index=d["onset"].to_numpy("int64"))
    parts = []
    for H in horizons:
        res = U.classify_times(T, pt, ps, seg, d, ev["q"], RECENT, H)
        y = MD.assemble_labels(res, ex, near, "D1p")
        evid = np.searchsorted(ev["oy"], T, "right")
        posm = res == "positive"
        on = np.full(len(T), -1, dtype="int64")
        okv = posm & (evid < len(ev["oy"]))
        on[okv] = ev["oy"][evid[okv]]
        event = np.where(y == 1, evid, -1)
        reach = has & (seg_last[seg[ii]] >= T + H * MIN_NS)
        io = np.searchsorted(pt, np.where(posm, on, 0), "left")
        io = np.clip(io, 0, len(pt) - 1)
        gap_on = posm & (seg[ii] != seg[io])
        pend_on = posm & (count_between(pend_t, T, np.where(posm, on, T)) > 0)
        short_on_b = posm & (count_between(short_on, T, np.where(posm, on, T)) > 0)
        pos_ru = pd.array([pd.NA] * len(T), dtype="Int64")
        if posm.any():
            vals = ru_by_onset.reindex(on[posm]).to_numpy()
            pos_ru[np.nonzero(posm)[0]] = pd.array(vals, dtype="Int64")
        pos_ru[y != 1] = pd.NA
        res0 = U.classify_times(T, pt, ps, seg, ev0["d"], ev0["q"], RECENT, H)
        y0 = MD.assemble_labels(res0, ex0, near, "D1p")
        ev0id = np.where(y0 == 1, np.searchsorted(ev0["oy"], T, "right"), -1)
        parts.append(pd.DataFrame(dict(
            dataset=ds, patient=p, t_ns=T, horizon=H, state=res, rec_excl=ex, y=y, event=event,
            event_onset_ns=np.where(y == 1, on, -1), tier=tier, day=day, t_obs_coincident=coinc, reach_horizon=reach,
            pos_gap_to_onset=gap_on, pos_pending_to_onset=pend_on, pos_short_to_onset=short_on_b, near_event_d2=near,
            pos_event_ru=pos_ru,
            t_ru_impact=pd.array(ru_mask.astype(int), dtype="Int64") if ru_mask is not None else pd.array([pd.NA] * len(T), dtype="Int64"),
            y_N0=y0, event_N0=ev0id)))
    L = pd.concat(parts, ignore_index=True)
    E = events_table(ds, p, d, ev)
    info = dict(n_grid=len(T), n_events_qual=int(ev["yes"].sum()), n_events_certain=len(ev["oy"]), n_ru_events=n_ru_events,
                n_ru_bad_interval=n_ru_bad, n_events_qual_N0=int(ev0["yes"].sum()))
    return L, E, info


def events_table(ds, p, d, ev):
    """N15 충족 사건 표. event = 확실한 시작 사건의 환자 안 번호(라벨 event와 같음), 시작 불확실은 -1."""
    dy = d[ev["yes"]].copy()
    on = dy["onset"].to_numpy("int64")
    cert = dy["start_uncertain"].to_numpy() == ""
    eid = np.where(cert, np.searchsorted(ev["oy"], on, "left"), -1)
    return pd.DataFrame(dict(dataset=ds, patient=p, event=eid, onset=ns_str(on), last_hypo=ns_str(dy["last_hypo"].to_numpy("int64")),
                             end_time=ns_str(dy["end_time"].to_numpy("int64")), end_status=dy["end_status"].to_numpy(),
                             start_uncertain=dy["start_uncertain"].to_numpy(), n_runs=dy["n_runs"].to_numpy(),
                             obs_span_min=dy["obs_span_min"].to_numpy(), indep_uncertain=dy["indep_uncertain"].to_numpy(),
                             flag_type=dy["flag_type"].to_numpy(), any_low=dy["any_low"].to_numpy(),
                             n_merge_uncertain=dy["n_merge_uncertain"].to_numpy(),
                             recovery_uncertain=dy["recovery_uncertain"].to_numpy(), recovery_uncertain_step=dy["recovery_uncertain_step"].to_numpy(),
                             onset_day=pd.to_datetime(on).hour.to_numpy() >= C.DAY_START_HOUR))


def to_file_frame(L):
    """저장용 라벨 표(t·사건 시작을 문자열로, 열 순서 고정)."""
    F = L.assign(t=ns_str(L["t_ns"].to_numpy()), event_onset=ns_str(L["event_onset_ns"].to_numpy()))
    return F[LABEL_COLS]


# ============================================================ V3: 원 CGM 관측으로 독립 재검사
def independent_check(obs, L, E):
    """라벨 경로와 다른 방식(원 관측 시각·값 직접 조회)으로 양성·음성 조건을 다시 확인한다.
    입력: obs(환자 1명), L(label_patient 결과), E(사건 표). 출력: 위반 건수 dict(항목 -> 수)."""
    tt = obs["time"].to_numpy("datetime64[ns]").astype("int64")
    num = obs["kind"].to_numpy() == "num"
    v = obs["value_mgdl"].to_numpy(dtype=float)
    g = pd.DataFrame(dict(t=tt, ok=num & (v > C.HYPO_MGDL), hy=num & (v <= C.HYPO_MGDL))).groupby("t")
    ut = g.size().index.to_numpy("int64")
    all_ok = g["ok"].all().to_numpy()                 # 그 시각의 모든 값이 숫자 > 70
    all_hy = g["hy"].all().to_numpy()                 # 그 시각의 모든 값이 숫자 <= 70
    bad = ~all_ok                                     # <= 70 또는 Low·High·기타 문자열이 하나라도 있음
    gaps = np.diff(ut) > 7.5 * MIN_NS                 # strict7.5 끊김
    cg_ = np.concatenate([[0], np.cumsum(gaps)])
    bad_t = ut[bad]
    # 사건 구간·회복기(사건 표에서 직접)
    on_e = pd.to_datetime(E["onset"]).to_numpy("datetime64[ns]").astype("int64")
    en_e = pd.to_datetime(E["end_time"]).to_numpy("datetime64[ns]").astype("int64")
    rec_e = en_e[E["end_status"].to_numpy() == "recovered"]
    out = {}
    for H, LH in L.groupby("horizon"):
        T = LH["t_ns"].to_numpy("int64")
        y = LH["y"].to_numpy()
        j = np.searchsorted(ut, T, "right") - 1
        hasj = j >= 0
        jj = np.where(hasj, j, 0)
        recent_ok = hasj & ((T - ut[jj]) <= RECENT * MIN_NS) & all_ok[jj]
        in_ev = np.zeros(len(T), bool)
        for a, b in zip(on_e, en_e):
            in_ev |= (T >= a) & (T < b)
        in_rec = np.zeros(len(T), bool)
        for e in rec_e:
            in_rec |= (T >= e) & (T < e + (X_MIN + INPUT_MIN) * MIN_NS)
        neg, pos = y == 0, y == 1
        # 음성: 최근 정상, (t, t+H]에 <= 70·문자열 없음, t의 마지막 관측부터 t+H 이상 첫 관측까지 끊김 없음, 사건 중·회복기 아님
        n_bad_future = np.searchsorted(bad_t, T + H * MIN_NS, "right") - np.searchsorted(bad_t, T, "right")
        k1 = np.searchsorted(ut, T + H * MIN_NS, "left")
        reach = hasj & (k1 < len(ut)) & (cg_[np.minimum(k1, len(ut) - 1)] == cg_[jj])
        out[f"H{H}_neg_not_recent_ok"] = int((neg & ~recent_ok).sum())
        out[f"H{H}_neg_future_hypo_or_text"] = int((neg & (n_bad_future > 0)).sum())
        out[f"H{H}_neg_not_continuous"] = int((neg & ~reach).sum())
        out[f"H{H}_neg_in_event_or_recovery"] = int((neg & (in_ev | in_rec)).sum())
        # 양성: 최근 정상, 사건 시작이 (t, t+H], 시작 직전 관측이 같은 연속 구간의 정상, 시작부터 <= 70 연속 묶음 >= 15분, 사건 중·회복기 아님
        on = LH["event_onset_ns"].to_numpy("int64")
        k = np.searchsorted(ut, on, "left")
        kk = np.clip(k, 1, len(ut) - 1)
        prev_ok = (k >= 1) & (k < len(ut)) & (ut[np.minimum(k, len(ut) - 1)] == on) & all_ok[kk - 1] & ((on - ut[kk - 1]) <= 7.5 * MIN_NS)
        span_ok = np.zeros(len(T), bool)
        for i in np.nonzero(pos)[0]:
            a = k[i]
            if a >= len(ut) or ut[a] != on[i] or not all_hy[a]:
                continue
            b = a
            while b + 1 < len(ut) and all_hy[b + 1] and (ut[b + 1] - ut[b]) <= 7.5 * MIN_NS:
                b += 1
            span_ok[i] = (ut[b] - ut[a]) >= N_MAIN * MIN_NS
        out[f"H{H}_pos_not_recent_ok"] = int((pos & ~recent_ok).sum())
        out[f"H{H}_pos_onset_outside_horizon"] = int((pos & ~((on > T) & (on <= T + H * MIN_NS))).sum())
        out[f"H{H}_pos_onset_prev_not_normal"] = int((pos & ~prev_ok).sum())
        out[f"H{H}_pos_run_lt_15min"] = int((pos & ~span_ok).sum())
        out[f"H{H}_pos_in_event_or_recovery"] = int((pos & (in_ev | in_rec)).sum())
    return out


# ============================================================ 검사·집계
def structure_checks(L, Ffile):
    """구조 검사(V5 포함). 출력: 검사 행 목록."""
    ck = []

    def add(name, exp, got):
        ck.append(dict(check=name, target="all", expected=exp, got=got, ok=bool(exp == got)))
    add("unique_t_horizon", 0, int(L.duplicated(["dataset", "patient", "t_ns", "horizon"]).sum()))
    add("y_values", True, bool(L["y"].isin([-1, 0, 1]).all()))
    add("pos_has_event", True, bool((L.loc[L.y == 1, "event"] >= 0).all()))
    add("pos_state_positive", True, bool((L.loc[L.y == 1, "state"] == "positive").all()))
    add("neg_state_negative", True, bool((L.loc[L.y == 0, "state"] == "negative").all()))
    add("rec_excl_not_labeled", 0, int(((L["rec_excl"]) & (L["y"] >= 0)).sum()))
    add("neg_reach_horizon", True, bool(L.loc[L.y == 0, "reach_horizon"].all()))
    # 지평 포함 관계: 같은 t에서 짧은 지평 양성이면 긴 지평도 양성(회복기 제외는 지평과 무관)
    piv = L.pivot_table(index=["dataset", "patient", "t_ns"], columns="horizon", values="y", aggfunc="first")
    nb = 0
    hs = sorted(piv.columns)
    for a, b in zip(hs[:-1], hs[1:]):
        nb += int(((piv[a] == 1) & (piv[b] != 1)).sum())
    add("horizon_nesting_pos", 0, nb)
    # V5: 열 규칙
    bad_cols = [c for c in Ffile.columns if any(s in c.lower() for s in FORBIDDEN_COL_PARTS)]
    add("V5_forbidden_columns", "[]", str(bad_cols))
    add("V5_column_order", str(LABEL_COLS), str(list(Ffile.columns)))
    return ck


def count_rows(L, by):
    """양성 창·독립 사건(환자:사건)·음성 창·양성 환자 수와 V4 새 집계."""
    W = L.assign(is_pos=(L.y == 1).astype(int), is_neg=(L.y == 0).astype(int),
                 ev_key=np.where(L.y == 1, L["patient"].astype(str) + ":" + L["event"].astype(str), None),
                 pos_pat=np.where(L.y == 1, L["patient"].astype(str), None),
                 pos_gap=((L.y == 1) & L.pos_gap_to_onset).astype(int), pos_pend=((L.y == 1) & L.pos_pending_to_onset).astype(int),
                 pos_short=((L.y == 1) & L.pos_short_to_onset).astype(int),
                 pos_fullcont=((L.y == 1) & ~L.pos_gap_to_onset & ~L.pos_pending_to_onset).astype(int),
                 pos_not_reach=((L.y == 1) & ~L.reach_horizon).astype(int),
                 pos_day=((L.y == 1) & L.day).astype(int), neg_day=((L.y == 0) & L.day).astype(int),
                 coinc=((L.y >= 0) & L.t_obs_coincident).astype(int),
                 pos_ru=((L.y == 1) & (L.pos_event_ru.fillna(0) == 1)).astype(int),
                 t_ru=((L.y >= 0) & (L.t_ru_impact.fillna(0) == 1)).astype(int),
                 neg_d2=((L.y == 0) & ~L.near_event_d2).astype(int),
                 pos_n0=(L.y_N0 == 1).astype(int), neg_n0=(L.y_N0 == 0).astype(int),
                 ev_n0=np.where(L.y_N0 == 1, L["patient"].astype(str) + ":" + L["event_N0"].astype(str), None))
    g = W.groupby(by, sort=True)
    return pd.DataFrame(dict(
        n_pos=g.is_pos.sum(), n_events=g.ev_key.nunique(), n_neg=g.is_neg.sum(), n_patients_with_pos=g.pos_pat.nunique(),
        n_pos_gap_to_onset=g.pos_gap.sum(), n_pos_pending_to_onset=g.pos_pend.sum(), n_pos_short_to_onset=g.pos_short.sum(),
        n_pos_fullcont=g.pos_fullcont.sum(), n_pos_not_reach_horizon=g.pos_not_reach.sum(),
        n_pos_day=g.pos_day.sum(), n_neg_day=g.neg_day.sum(), n_labeled_t_obs_coincident=g.coinc.sum(),
        n_pos_event_ru=g.pos_ru.sum(), n_labeled_t_ru_impact=g.t_ru.sum(), n_neg_D2=g.neg_d2.sum(),
        n_pos_N0=g.pos_n0.sum(), n_events_N0=g.ev_n0.nunique(), n_neg_N0=g.neg_n0.sum())).reset_index()


def mark_ru_na(ds, S):
    """회복 불확실을 확인할 수 없는 데이터셋(D1NAMO)은 회복 불확실 집계 열을 0이 아니라 NA로 둔다(0으로 대체하지 않음)."""
    if ds not in P.RU_VERIFIABLE:
        S = S.astype({"n_pos_event_ru": object, "n_labeled_t_ru_impact": object})
        S.loc[:, ["n_pos_event_ru", "n_labeled_t_ru_impact"]] = "NA"
    return S


def state_counts(L):
    """지평·층별 상태(회복기 제외는 따로) 분포."""
    st = np.where(L["rec_excl"] & L["state"].isin(["positive", "negative"]), "recovery_excluded_" + L["state"], L["state"])
    return L.assign(state2=st).groupby(["dataset", "horizon", "tier", "state2"]).size().rename("n").reset_index()


def reproduce_checks(ds, p, L, obs, wp, F):
    """V2: model_dataset 메모리 라벨(같은 환자)과 저장 집계(model_dataset·label_yield)를 대조한다. 출력: 검사 행 목록."""
    ck = []

    def add(name, target, exp, got):
        ck.append(dict(check=name, target=target, expected=str(exp), got=str(got), ok=bool(exp == got)))
    Fp = F[(F["dataset"] == ds) & (F["patient"] == p)]
    if len(Fp):
        Lm, _ = MD.patient_labels(ds, p, Fp, obs, wp)
        m = Lm[Lm.cond_set == "main_R30_X30io_D1p"]
        a = set(zip(m.t.astype("int64"), m.horizon.astype(int), m.y.astype(int), m.event.astype(int), m.tier))
        mine = L[(L.y >= 0) & L.tier.isin(["A", "B"])]
        b = set(zip(mine.t_ns.astype("int64"), mine.horizon.astype(int), mine.y.astype(int), mine.event.astype(int), mine.tier))
        add("V2_model_dataset_rows_main", f"{ds}/{p}", len(a), len(b))
        add("V2_model_dataset_rows_identical", f"{ds}/{p}", 0, len(a ^ b))
        md2 = Lm[Lm.cond_set == "sens_R30_X30io_D2"]
        d2 = L[(L.y == 0) & ~L.near_event_d2 & L.tier.isin(["A", "B"])]
        add("V2_model_dataset_D2_neg", f"{ds}/{p}", int((md2.y == 0).sum()), len(d2))
    else:
        add("V2_model_dataset_features", f"{ds}/{p}", "특징 창 있음", "없음")
    cbp = pd.read_csv(MD_RUN / "counts_by_patient.csv", dtype={"patient": str})
    cbp = cbp[(cbp.dataset == ds) & (cbp.patient == p) & (cbp.cond_set == "main_R30_X30io_D1p")]
    cnt = count_rows(L[L.tier.isin(["A", "B"])], ["horizon", "tier"]).set_index(["horizon", "tier"])
    for _, r in cbp.iterrows():
        k = (int(r.horizon), r.tier)
        got = tuple(int(x) for x in cnt.loc[k, ["n_pos", "n_events", "n_neg"]]) if k in cnt.index else (0, 0, 0)
        add("V2_saved_model_dataset_counts", f"{ds}/{p} H{r.horizon} {r.tier}", (int(r.n_pos), int(r.n_events), int(r.n_neg)), got)
    pyy = pd.read_csv(LY_RUN / "patient_yield.csv", dtype={"patient": str})
    pyy = pyy[(pyy.dataset == ds) & (pyy.patient == p) & (pyy.cond == "P3_R30") & (pyy.ecg == "hrv") & (pyy.X == X_MIN) & (pyy.xmode == XMODE)]
    cA = count_rows(L[L.tier == "A"], ["horizon"]).set_index("horizon")
    for _, r in pyy.iterrows():
        H = int(r.horizon_min)
        got = tuple(int(x) for x in cA.loc[H, ["n_pos", "n_events", "n_neg"]]) if H in cA.index else (0, 0, 0)
        add("V2_saved_label_yield_tierA", f"{ds}/{p} H{H}", (int(r.n_pos_t), int(r.n_events), int(r.n_neg_d1prime)), got)
    return ck


# ============================================================ 그림
def make_figures(out, ds, L, obs, E):
    """환자 x 지평 층 A 양성·음성 막대, H30 층 A 상태 분포, 첫 양성 사건이 있는 날의 CGM과 H30 라벨 예시. 출력: 파일 이름 목록."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"   # 다른 v2 그림과 같은 한글 글꼴
    plt.rcParams["axes.unicode_minus"] = False
    fd = out / "figures"
    fd.mkdir(exist_ok=True)
    names = []
    A_ = L[L.tier == "A"]
    c = count_rows(A_, ["patient", "horizon"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, (col, lab) in enumerate((("n_pos", "양성 창"), ("n_neg", "음성 창"))):
        pv = c.pivot(index="patient", columns="horizon", values=col).fillna(0)
        pv.plot.bar(ax=ax[i], color=["#9ecae1", "#6baed6", "#3182bd", "#08519c"], width=0.8, edgecolor="white", linewidth=1)
        ax[i].set_title(f"{ds} 층 A {lab}(지평별)")
        ax[i].set_xlabel("")
        ax[i].grid(axis="y", color="#e0e0e0")
        ax[i].set_axisbelow(True)
    fig.tight_layout()
    f = f"{ds}_counts_tierA.png"
    fig.savefig(fd / f, dpi=120)
    plt.close(fig)
    names.append(f)
    pos30 = L[(L.horizon == 30) & (L.y == 1) & (L.tier == "A")]
    if len(pos30):
        r0 = pos30.iloc[0]
        # pd.Timedelta(hours=...)는 현재 pandas·NumPy 조합에서 DeprecationWarning을 내므로 ns 정수로 계산
        on_ns = int(r0.event_onset_ns)
        lo, hi = pd.Timestamp(on_ns - 240 * MIN_NS), pd.Timestamp(on_ns + 180 * MIN_NS)
        o = obs[(obs["patient"] == r0.patient) & (obs["time"] >= lo) & (obs["time"] <= hi)] if "patient" in obs.columns else obs[(obs["time"] >= lo) & (obs["time"] <= hi)]
        Lw = L[(L.patient == r0.patient) & (L.horizon == 30)]
        tw = pd.to_datetime(Lw.t_ns)
        Lw = Lw[(tw >= lo) & (tw <= hi)]
        fig, ax = plt.subplots(figsize=(11, 3.8))
        num = o[o.kind == "num"]
        ax.plot(num.time, num.value_mgdl, "-o", ms=3, lw=1, color="#555555", label="CGM(mg/dL)")
        txt = o[o.kind != "num"]
        for _, rr in txt.iterrows():
            ax.annotate(str(rr.raw_value), (rr.time, 45), fontsize=7, color="#555555")
        ax.axhline(C.HYPO_MGDL, color="#999999", ls="--", lw=1)
        ymin = 30
        for lab, col, m in (("양성(H30)", "#c0392b", Lw.y == 1), ("음성(H30)", "#2e86c1", Lw.y == 0),
                            ("회복기 제외", "#f39c12", Lw.rec_excl), ("기타 제외", "#bbbbbb", (Lw.y == -1) & ~Lw.rec_excl)):
            ts = pd.to_datetime(Lw.t_ns[m])
            ax.scatter(ts, np.full(len(ts), ymin), marker="|", s=120, color=col, label=lab)
        Ep = E[E.patient == r0.patient]
        for _, er in Ep.iterrows():
            a, b = pd.Timestamp(er.onset), pd.Timestamp(er.end_time)
            if b >= lo and a <= hi:
                ax.axvspan(a, b, color="#e74c3c", alpha=0.12)
        ax.set_ylim(20, max(200, float(num.value_mgdl.max()) + 10) if len(num) else 200)
        ax.set_title(f"{ds}/{r0.patient} 예시: 사건(붉은 영역)과 예측 시점 t 라벨(H30, 아래 눈금)")
        ax.legend(fontsize=7, ncol=5, loc="upper right")
        ax.grid(color="#eeeeee")
        fig.tight_layout()
        f = f"{ds}_{r0.patient}_example_H30.png"
        fig.savefig(fd / f, dpi=120)
        plt.close(fig)
        names.append(f)
    return names


# ============================================================ 실행
def load_tier_maps():
    """HRV 특징 표(읽기만)에서 (dataset, patient) -> Series(w0 ns -> 층)."""
    F = MD.load_features()
    maps = {k: pd.Series(g["tier"].to_numpy(), index=g["w0"].to_numpy("int64")) for k, g in F.groupby(["dataset", "patient"])}
    return F, maps


def write_report(out, info, summ, ck):
    lines = [f"# D1 최종 라벨 생성 ({info['tag']})", "",
             "> 정의 = v2/design-notes.md 2026-11-25 D1 최종 라벨 정의 15항목(기존 구현 그대로). 데이터셋별 독립 저장·집계.",
             f"> 환자 {info['patients']}, 실패 {info['n_failed']}건, 검사 {info['checks_pass']}/{info['checks_total']}, {info['seconds']}초.",
             "> n_pos_fullcont = 양성 중 t~사건 시작 사이 끊김·보류가 없는 창(양성 전체 연속성 민감도 후보, 주 라벨 아님).", "",
             "## 1. 지평·층별 집계", "",
             "| dataset | horizon | tier | n_pos | n_events | n_neg | n_pos_gap_to_onset | n_pos_pending_to_onset | n_pos_fullcont | n_pos_not_reach_horizon | n_pos_day | n_labeled_t_obs_coincident | n_pos_event_ru | n_neg_D2 | n_pos_N0 | n_events_N0 | n_neg_N0 |",
             "|" + "---|" * 17]
    for _, r in summ.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in ["dataset", "horizon", "tier", "n_pos", "n_events", "n_neg", "n_pos_gap_to_onset",
                                                             "n_pos_pending_to_onset", "n_pos_fullcont", "n_pos_not_reach_horizon", "n_pos_day",
                                                             "n_labeled_t_obs_coincident", "n_pos_event_ru", "n_neg_D2", "n_pos_N0", "n_events_N0", "n_neg_N0"]) + " |")
    lines += ["", "## 2. 검사", "", "| check | target | expected | got | ok |", "|---|---|---|---|---|"]
    for _, r in ck.iterrows():
        lines.append(f"| {r['check']} | {r['target']} | {r['expected']} | {r['got']} | {r['ok']} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    """지정 환자(또는 --allow-full이면 전체)의 라벨을 만들고 검증한 뒤 데이터셋별로 저장한다. 실패는 건수·대상을 출력하고 계속한다."""
    out_r, out_p = RES / f"label_final_{args.tag}", PROC / f"labels_final_{args.tag}"
    for o in (out_r, out_p):
        if o.exists():
            sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {o}")
    if args.patients:
        patients = [tuple(x.split("/")) for x in args.patients.split(",")]
    elif args.allow_full:
        patients = list(U.ALL_PATIENTS)
    else:
        sys.exit("[중단] --patients를 주거나 전체 실행이면 --allow-full을 붙인다")
    bad = [x for x in patients if x not in U.ALL_PATIENTS]
    if bad:
        sys.exit(f"[중단] 모르는 환자: {bad}")
    t0 = time.time()
    obs_all, _ = P.load_unit4()
    win, _ = P.load_clock_windows(LY.CLOCK_TAG)
    F, tmaps = load_tier_maps()
    Ls, Es, cks, infos, fails = {}, {}, [], {}, []
    for ds, p in patients:
        t1 = time.time()
        try:
            obs = obs_all[(obs_all["dataset"] == ds) & (obs_all["patient"] == p)].drop(columns=["dataset", "patient"]).reset_index(drop=True)
            wp = win[(win["dataset"] == ds) & (win["patient"] == p)].reset_index(drop=True)
            L, E, inf = label_patient(ds, p, obs, wp, tmaps.get((ds, p)))
            v3 = independent_check(obs, L, E)
            for k, v in v3.items():
                cks.append(dict(dataset=ds, check="V3_" + k, target=f"{ds}/{p}", expected="0", got=str(v), ok=v == 0))
            for r in reproduce_checks(ds, p, L, obs, wp, F):
                cks.append(dict(dataset=ds, **r))
            Ls.setdefault(ds, []).append(L)
            Es.setdefault(ds, []).append(E)
            infos[f"{ds}/{p}"] = dict(**inf, seconds=round(time.time() - t1, 1))
            print(f"{ds}/{p}: 라벨 행 {len(L)}, 충족 사건 {inf['n_events_qual']}, {time.time() - t1:.1f}초", flush=True)
        except Exception as e:  # 다음 환자로 진행하되 숨기지 않는다
            fails.append(dict(dataset=ds, patient=p, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()))
            print(f"[실패] {ds}/{p}: {e}\n{traceback.format_exc()}", flush=True)
    out_r.mkdir(parents=True)
    out_p.mkdir(parents=True)
    summ_all, ck_all, figs = [], [], []
    for ds in sorted(Ls):
        L = pd.concat(Ls[ds], ignore_index=True)
        E = pd.concat(Es[ds], ignore_index=True)
        Ff = to_file_frame(L)
        for r in structure_checks(L, Ff):
            cks.append(dict(dataset=ds, **r))
        (out_p / ds).mkdir()
        Ff.to_csv(out_p / ds / "labels.csv.gz", index=False, encoding="utf-8", compression="gzip")
        E.to_csv(out_p / ds / "events.csv", index=False, encoding="utf-8")
        summ = count_rows(L.assign(tier=L.tier), ["dataset", "horizon", "tier"])
        summ_tot = count_rows(L.assign(tier="all"), ["dataset", "horizon", "tier"])
        summ = mark_ru_na(ds, pd.concat([summ, summ_tot], ignore_index=True))
        (out_r / ds).mkdir()
        summ.to_csv(out_r / ds / "summary.csv", index=False, encoding="utf-8")
        mark_ru_na(ds, count_rows(L, ["dataset", "patient", "horizon", "tier"])).to_csv(out_r / ds / "summary_by_patient.csv", index=False, encoding="utf-8")
        state_counts(L).to_csv(out_r / ds / "state_counts.csv", index=False, encoding="utf-8")
        obs_ds = obs_all[obs_all["dataset"] == ds]
        figs += make_figures(out_r, ds, L, obs_ds, E)
        summ_all.append(summ)
    ck = pd.DataFrame(cks)
    for ds in sorted(Ls):
        ck[ck.dataset == ds].to_csv(out_r / ds / "checks.csv", index=False, encoding="utf-8")
    ck.to_csv(out_r / "checks.csv", index=False, encoding="utf-8")
    info = dict(tag=args.tag, patients=[f"{a}/{b}" for a, b in patients], n_failed=len(fails), failures=fails,
                checks_pass=int(ck["ok"].sum()) if len(ck) else 0, checks_total=len(ck), seconds=round(time.time() - t0, 1),
                per_patient=infos, figures=figs,
                definition=dict(hypo_mgdl=C.HYPO_MGDL, persist_min=N_MAIN, mode=MODE, gap=GAP, clock=CLOCK, variant=[str(x) for x in VARIANT],
                                recovery_exclusion=f"X{X_MIN} {XMODE}", recent_min=RECENT, negative="D1'", horizons=list(HORIZONS),
                                input_min=INPUT_MIN, day_start_hour=C.DAY_START_HOUR),
                outputs=dict(labels=str(out_p.relative_to(REPO_ROOT)), results=str(out_r.relative_to(REPO_ROOT))),
                inputs=[str(x.relative_to(REPO_ROOT)) for x in (P.UNIT4_PROC, MD.FEATURES, MD_RUN, LY_RUN)],
                python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__)
    write_report(out_r, info, pd.concat(summ_all, ignore_index=True) if summ_all else pd.DataFrame(), ck)
    (out_r / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"완료: {len(infos)}명, 실패 {len(fails)}건, 검사 {info['checks_pass']}/{info['checks_total']}, {info['seconds']}초")
    print(f"  라벨: {out_p.relative_to(REPO_ROOT)}  결과: {out_r.relative_to(REPO_ROOT)}")
    if len(ck) and (~ck["ok"]).any():
        print(ck[~ck["ok"]].to_string())
    return 1 if fails or info["checks_pass"] != info["checks_total"] else 0


# ============================================================ V1: 합성 selftest
BASE = pd.Timestamp("2022-01-01 08:00:00")


def tmin(m):
    """기준 시각 + m분(ns 정수)."""
    return int(BASE.value + round(float(m) * MIN_NS))


def mk(spec):
    """spec: [(기준 시각부터 분, 원래 값 문자열)] -> 단위 4 cgm_observations 형식(환자 1명)."""
    raw = pd.Series([v for _, v in spec], dtype=object)
    val = pd.to_numeric(raw, errors="coerce")
    kind = np.where(val.notna(), "num", np.where(raw == "Low", "Low", np.where(raw == "High", "High", "other")))
    return pd.DataFrame({"time": pd.to_datetime([tmin(m) for m, _ in spec]), "raw_value": raw.astype(str), "kind": kind,
                         "value_raw": val, "value_mgdl": val, "conflict": False, "align_uncertain": False})


def series(hypo=None, extra=None, start=0.5, end=240.5, skip=()):
    """5분 간격 정상(100) 관측에 hypo{분: 값 문자열}을 덮어쓰고 skip(분) 관측은 뺀다. extra는 그대로 추가."""
    hypo = hypo or {}
    spec = []
    m = start
    while m <= end + 1e-9:
        if not any(abs(m - s) < 1e-9 for s in skip):
            spec.append((m, hypo.get(m, "100")))
        m += 5
    spec += list(extra or [])
    return mk(sorted(spec, key=lambda x: x[0]))


def at(L, minute, H=30):
    """합성 라벨에서 t = 기준 + minute 행 하나."""
    t = tmin(minute)
    r = L[(L.t_ns == t) & (L.horizon == H)]
    return r.iloc[0] if len(r) == 1 else None


def selftest():
    """합성 CGM으로 정의 15항목의 경계 사례와 V3·V5 검사를 확인한다. 실패가 있으면 1."""
    fails, n = [], [0]

    def ok(name, cond):
        n[0] += 1
        print(("[OK] " if cond else "[실패] ") + name)
        if not cond:
            fails.append(name)
    lab = lambda o: label_patient("physiocgm", "synth", o, None)  # noqa: E731
    # A) 기본 사건: 10:05:30~10:20:30 <= 70(시각 차 15분), 10:25:30 회복
    oA = series({125.5: "68", 130.5: "66", 135.5: "65", 140.5: "70", 145.5: "80"})
    L, E, _ = lab(oA)
    pos = sorted(int((x - BASE.value) // MIN_NS) for x in L[(L.horizon == 30) & (L.y == 1)].t_ns)
    ok("A N15 충족(70 포함 <= 70), 사건 1개, 시작 10:05:30", len(E) == 1 and E.onset.iloc[0] == "2022-01-01 10:05:30" and E.event.iloc[0] == 0)
    ok("A H30 양성 = 시작이 (t, t+30]인 t 6개(100~125분)", pos == list(range(100, 130, 5)))
    ok("A t=130 현재 <= 70 -> recent_hypo, 제외", at(L, 130).state == "recent_hypo" and at(L, 130).y == -1)
    ok("A 회복기 [e, e+35) = 150~180분 제외(rec_excl), 185분 음성", all(at(L, m).rec_excl and at(L, m).y == -1 for m in range(150, 185, 5)) and at(L, 185).y == 0)
    ok("A t=95 H30 음성(시작이 t+30 밖), D2 근처 표시", at(L, 95).y == 0 and bool(at(L, 95).near_event_d2))
    ok("A D2 근처 경계: t=5 아님(시작-120 = 5.5분), t=10 근처", (not at(L, 5).near_event_d2) and bool(at(L, 10).near_event_d2))
    ok("A 사건 끝 = 첫 > 70 측정(10:25:30), recovered", E.end_time.iloc[0] == "2022-01-01 10:25:30" and E.end_status.iloc[0] == "recovered")
    ok("A 낮 표시(06:00 이후)", bool(at(L, 100).day))
    # B) 단발(시각 차 10분): 주 라벨은 양성·음성 모두 제외, N0 민감도는 양성
    oB = series({125.5: "68", 130.5: "66", 135.5: "65", 140.5: "80"})
    L, E, _ = lab(oB)
    r = at(L, 110)
    ok("B 단발 N15 미충족: 사건 0, t=110 ambiguous_short 제외", len(E) == 0 and r.state == "ambiguous_short" and r.y == -1)
    ok("B N0 민감도에서는 t=110 양성", r.y_N0 == 1)
    # C) T3 끊김 연결(G1): 회복 20분 뒤 끊김 다음 묶음은 분리, 시작 불확실 -> 양성 아님
    oC = series({125.5: "68", 130.5: "66", 135.5: "65", 140.5: "67", 145.5: "80", 150.5: "75", 165.5: "64", 170.5: "62", 175.5: "60", 180.5: "63", 185.5: "90"},
                skip=(155.5, 160.5))
    L, E, _ = lab(oC)
    e2 = E[E.onset == "2022-01-01 10:45:30"]
    ok("C T3 분리: 사건 2개, 두 번째 시작 불확실(after_gap)·독립 불확실(T3)·번호 -1",
       len(E) == 2 and len(e2) == 1 and e2.start_uncertain.iloc[0] == "after_gap" and bool(e2.indep_uncertain.iloc[0]) and e2.flag_type.iloc[0] == "T3" and e2.event.iloc[0] == -1)
    ok("C 시작 불확실 사건을 가리키는 양성 없음", not (L[L.y == 1].event_onset_ns == tmin(165.5)).any())
    # D) T0 회복 20분 < R30 -> 병합, 끝은 두 번째 묶음 뒤
    oD = series({125.5: "68", 130.5: "66", 135.5: "65", 140.5: "67", 145.5: "80", 150.5: "85", 155.5: "90", 160.5: "95",
                 165.5: "64", 170.5: "62", 175.5: "60", 180.5: "63", 185.5: "90"})
    L, E, _ = lab(oD)
    ok("D T0 병합: 사건 1개, 끝 11:05:30, 묶음 2", len(E) == 1 and E.end_time.iloc[0] == "2022-01-01 11:05:30" and E.n_runs.iloc[0] == 2)
    ok("D 병합 사이 정상 구간 t=155 = 사건 중(in_event) 제외", at(L, 155).state == "in_event" and at(L, 155).y == -1)
    # E1) 양성 쪽 비대칭: t=105 뒤 끊김(100.5 -> 110.5)이 있어도 시작 직전 정상이면 양성, 끊김 표시
    oE1 = series({120.5: "65", 125.5: "64", 130.5: "63", 135.5: "66", 140.5: "90"}, skip=(105.5,))
    L, E, _ = lab(oE1)
    r = at(L, 105)
    ok("E1 중간 끊김 양성: y=1, pos_gap_to_onset, reach_horizon 아님", r.y == 1 and bool(r.pos_gap_to_onset) and not r.reach_horizon)
    oE1n = series({}, skip=(105.5,))
    r = at(lab(oE1n)[0], 105)
    ok("E1 같은 끊김, 사건 없음 -> undecidable_gap 제외", r.state == "undecidable_gap" and r.y == -1)
    # E2) 미래 Low 보류: 사건이 있으면 양성(보류 표시), 없으면 판정 제외
    oE2 = series({110.5: "Low", 120.5: "65", 125.5: "64", 130.5: "63", 135.5: "66", 140.5: "90"})
    r = at(lab(oE2)[0], 105)
    ok("E2 시작 전 Low가 있어도 양성, pos_pending_to_onset", r.y == 1 and bool(r.pos_pending_to_onset))
    r = at(lab(series({110.5: "Low"}))[0], 105)
    ok("E2 Low만 있으면 undecidable_pending 제외", r.state == "undecidable_pending" and r.y == -1)
    # E3) t와 같은 시각 관측: 현재 상태로 쓰고 미래에 넣지 않음, t+H 시작은 양성
    oE3 = series({120.0: "65", 125.0: "64", 130.0: "63", 135.0: "66", 140.0: "90"}, start=0.0, end=240.0)
    L, E, _ = lab(oE3)
    ok("E3 t=120 관측 <= 70 -> recent_hypo(양성 아님), 같은 시각 표시", at(L, 120).state == "recent_hypo" and bool(at(L, 120).t_obs_coincident))
    ok("E3 t=90 H30 양성(시작 = t+H 포함), t=85 음성 아님", at(L, 90).y == 1 and at(L, 85).y != 1)
    ok("E3 회복기 경계: t = e(140) 제외, t = e+35(175) 음성", bool(at(L, 140).rec_excl) and at(L, 140).y == -1 and at(L, 175).y == 0)
    # E4) 최근 CGM 5분 경계
    oE4a = mk([(m, "100") for m in np.arange(0, 100.1, 5)] + [(m, "100") for m in np.arange(105.5, 240.6, 5)])
    ok("E4 마지막 관측 5분 전 = 최근 통과(음성)", at(lab(oE4a)[0], 105).y == 0)
    oE4b = mk([(m, "100") for m in np.arange(-0.5, 99.6, 5)] + [(m, "100") for m in np.arange(105.5, 240.6, 5)])
    ok("E4 5.5분 전 = no_recent 제외", at(lab(oE4b)[0], 105).state == "no_recent")
    # E5) strict7.5: 7.5분 간격은 이어짐, 8분은 끊김
    oE5a = mk([(m, "100") for m in np.arange(0.5, 100.6, 5)] + [(108.0, "100")] + [(m, "100") for m in np.arange(113.0, 240.1, 5)])
    oE5b = mk([(m, "100") for m in np.arange(0.5, 100.6, 5)] + [(108.5, "100")] + [(m, "100") for m in np.arange(113.5, 240.6, 5)])
    ok("E5 7.5분 간격 = 이어짐(t=105 음성), 8분 = 끊김(판정 제외)", at(lab(oE5a)[0], 105).y == 0 and at(lab(oE5b)[0], 105).state == "undecidable_gap")
    # E6) 높은 값 High도 보류
    r = at(lab(series({110.5: "High"}))[0], 105)
    ok("E6 High = 보류(undecidable_pending)", r.state == "undecidable_pending")
    # E7) 지평 포함 관계와 구조·V5 검사
    L, E, _ = lab(oA)
    ck = structure_checks(L, to_file_frame(L))
    ok("구조·V5 검사 전부 통과(합성 A)", all(r["ok"] for r in ck))
    # V3 독립 재검사: 정상 라벨은 위반 0, 일부러 틀린 라벨은 검출
    for nm, o in (("A", oA), ("C", oC), ("D", oD), ("E1", oE1), ("E2", oE2), ("E3", oE3)):
        L, E, _ = lab(o)
        v = independent_check(o, L, E)
        ok(f"V3 합성 {nm}: 위반 0", sum(v.values()) == 0)
    L, E, _ = lab(oA)
    Lb = L.copy()
    i = Lb[(Lb.horizon == 30) & (Lb.t_ns == tmin(110))].index[0]
    Lb.loc[i, "y"] = 0   # 양성을 음성으로 바꿈
    j = Lb[(Lb.horizon == 30) & (Lb.t_ns == tmin(155))].index[0]
    Lb.loc[j, ["y", "event_onset_ns"]] = [1, tmin(125.5)]   # 회복기 시점을 양성으로 바꿈
    v = independent_check(oA, Lb, E)
    ok("V3 고장 주입 검출(미래 <= 70인 음성, 회복기 양성)", v["H30_neg_future_hypo_or_text"] >= 1 and v["H30_pos_in_event_or_recovery"] >= 1)
    Fb = to_file_frame(L).assign(value_mgdl=1.0)
    ok("V5 금지 열(value_mgdl) 검출", not [r for r in structure_checks(L, Fb) if r["check"] == "V5_forbidden_columns"][0]["ok"])
    print(f"selftest {'통과' if not fails else '실패'}: {n[0] - len(fails)}/{n[0]}")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description="v2 D1 최종 라벨 생성·검증(데이터셋별 저장)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--patients", default="", help="예: physiocgm/<환자ID> (쉼표 구분)")
    r.add_argument("--allow-full", action="store_true", help="--patients 없이 전체 실행(별도 승인 후)")
    a = ap.parse_args()
    sys.exit(selftest() if a.cmd == "selftest" else run(a))


if __name__ == "__main__":
    main()
