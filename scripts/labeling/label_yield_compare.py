# v2 사건·음성 정의별 데이터량 재집계(비교 조건, 최종 기준 아님)
#
# 목적(2026-11-20 CJ 승인 작업): 사건 병합(병합 없음 / P3 G1 R30 / P3 G1 R60) x 회복기 제외(X = 0·30·60분) x 음성 정의(D1·D1'·D2·D3·D4)
#   x 지평(15·30·45·60분) x ECG(시간 확보 / HRV 후보)에서 양성 시점·독립 사건·양성 사건 보유 환자·음성 후보 창 수를 센다.
#   - 고정 조건: <= 70 mg/dL, N15(첫~마지막 연속 <= 70 측정 시각 차 >= 15분, 기존 정의 그대로), Low·High A_pending, 끊김 strict7.5,
#     시각 계단 B_flag(표시만, 판정 불변), 최근 CGM 5분, 측정 a, 경계 lt, 입력 ECG [t-5분, t). 시각 이동 없음.
#   - 사건·병합: pilot_event_def.prepare·build_variant, 시점 분류: unit4_availability.classify_times,
#     HRV 후보: ecg_cgm_availability.load_fullscan·ecg_state_for(재시도 K1&K3 pass AND pass(M0)), 사건 근처: ecg_cgm_availability.near_event,
#     정상 대조: unit4_availability.control_mask. 기존 스크립트는 import만 하고 수정하지 않는다.
#   - 회복기 제외(새 계산): 사건(지속 충족 단위) 중 회복으로 끝난 것의 끝 e = 마지막 <= 70 다음 첫 > 70 측정 시각.
#       t_only        : 예측 시점 t가 [e, e+X) 안이면 제외
#       input_overlap : t_only + 입력 [t-5, t)이 [e, e+X)와 겹치면 제외 = t가 [e, e+X+5) 안
#     X = 0이면 제외 없음. 제외된 시점은 양성·음성 모두 집계에서 빠지고 다른 결과로 재분류하지 않는다.
#     회복이 관측되지 않은 사건(끊김·보류·기록 끝)은 e가 없어 제외를 적용하지 않고 수만 센다.
#   - 음성: D1 = classify_times "negative", D1' = D1 - 회복기 제외, D2 = D1 - 사건 [시작-120, 끝+60],
#     D3·D4 = 정상 대조 후보(단위 4 잠정 규칙, > 70 / 70~180). D3·D4는 통계 비교용이며 D1 부분집합이 아니다.
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\labeling\label_yield_compare.py selftest
#   .venv\Scripts\python.exe -B scripts\labeling\label_yield_compare.py run --tag 20261120_a [--patients physiocgm/<환자ID>,d1namo/<환자ID>]
#   출력: results/v2/label_yield_<tag>/ (집계 CSV, report.md, figures/, run_info.json). 폴더가 있으면 중단(덮어쓰기 없음)
#
# 읽기(읽기만): data/processed/v2/unit4_full_20261117_a/cgm_observations.csv, results/ecg_quality/<dataset>_sessions.csv,
#   results/v2/ecg_quality_full_20261120_a/windows_all.csv, clock_steps_20261118_b(계단 구간), 재현 대조용
#   results/v2/ecg_cgm_avail_20261120_a/(patient_main·event_yield), results/v2/pilot_event_all_20261119_b/(t_counts·controls·event_counts)
# 저장하지 않음: 예측 시점별 양성·음성 상태(학습 라벨이 될 수 있어 집계 수만), ECG 본문, 보호 자료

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
import ecg_cgm_availability as A  # noqa: E402  (함수만 재사용)

RES = REPO_ROOT / "results" / "v2"
AVAIL = RES / "ecg_cgm_avail_20261120_a"
PILOT = RES / "pilot_event_all_20261119_b"
CLOCK_TAG = "20261118_b"
MIN_NS = U.MIN_NS
N_PERSIST = 15
RECENT = 5
INPUT_MIN = C.ECG_INPUT_MIN
MODE, GAP, CLOCK = "A_pending", "strict7.5", "B_flag"
CONDS = {"none": P.BASE_V,
         "P3_R30": ("P3", 30, "G1", P.MEAS_A, P.BOUND_LT),
         "P3_R60": ("P3", 60, "G1", P.MEAS_A, P.BOUND_LT)}
XS = (0, 30, 60)
XMODES = ("t_only", "input_overlap")
ECGS = ("time_full", "hrv")
KEYS = ["dataset", "cond", "horizon_min", "ecg", "X", "xmode"]


# ============================================================ 회복기 제외
def recovery_mask(T, ends, X, how):
    """회복기 제외 시점. ends = 회복으로 끝난 사건 끝 e(첫 > 70 측정 시각, ns).
    t_only: t in [e, e+X), input_overlap: t in [e, e+X+입력 길이) (입력 [t-5, t)이 [e, e+X)와 겹치는 경우 포함). X <= 0이면 제외 없음.
    가장 가까운 앞쪽 e만 보면 충분하다(더 앞의 e는 더 멀다). 출력: bool 배열."""
    if X <= 0 or len(ends) == 0:
        return np.zeros(len(T), dtype=bool)
    e = np.sort(np.asarray(ends, dtype="int64"))
    width = (X + (INPUT_MIN if how == "input_overlap" else 0)) * MIN_NS
    j = np.searchsorted(e, T, "right") - 1
    has = j >= 0
    d = T - e[np.where(has, j, 0)]
    return has & (d < width)


# ============================================================ 환자 1명 집계(합성 시험과 공용)
def patient_rows(cg, T, ecg_masks, key):
    """준비된 CGM(cg)과 격자 T, ECG 마스크(dict 이름 -> bool 배열)로 조건별 집계 행을 만든다. 시점별 상태는 돌려주지 않는다.
    출력: (집계 행 목록, 사건 수 행 목록)"""
    rows, ev_rows = [], []
    for cname, v in CONDS.items():
        d = P.units_df(P.build_variant(cg, N_PERSIST, v, {}))
        q = d["qual"].to_numpy()
        yes = q == "yes"
        rec = d["end_status"].to_numpy() == "recovered"
        cert = d["start_uncertain"].to_numpy() == ""
        oy = np.sort(d["onset"].to_numpy("int64")[yes & cert])
        ends = np.sort(d["end_time"].to_numpy("int64")[yes & rec])
        ev_rows.append(dict(**key, cond=cname, n_events=int(yes.sum()), n_events_start_certain=int((yes & cert).sum()),
                            n_events_end_recovered=int((yes & rec).sum()), n_events_end_unobserved=int((yes & ~rec).sum())))
        near = A.near_event(T, d, yes)
        ctrl = {r: U.control_mask(T, cg["pts"], cg["seg"], d, r) for r in (False, True)}
        xm = {(X, h): recovery_mask(T, ends, X, h) for X in XS for h in XMODES}
        for H in C.HORIZONS_MIN:
            res = U.classify_times(T, cg["pt"], cg["ps"], cg["seg"], d, q, RECENT, H)
            pos, neg = res == "positive", res == "negative"
            evid = np.searchsorted(oy, T, "right")
            for el, em in ecg_masks.items():
                ids0 = np.unique(evid[pos & em])
                base = dict(**key, cond=cname, horizon_min=H, ecg=el, n_pos_t_x0=int((pos & em).sum()), n_events_x0=len(ids0),
                            n_neg_d1=int((neg & em).sum()), n_neg_d2=int((neg & em & ~near).sum()),
                            n_ctrl_d3=int((ctrl[False] & em).sum()), n_ctrl_d4=int((ctrl[True] & em).sum()),
                            n_in_event=int(((res == "in_event") & em).sum()), n_pos_start_uncertain=int(((res == "positive_start_uncertain") & em).sum()),
                            n_ambiguous_short=int(((res == "ambiguous_short") & em).sum()))
                for X in XS:
                    for h in XMODES:
                        ex = xm[(X, h)]
                        pk, nk = pos & em & ~ex, neg & em & ~ex
                        ids = np.unique(evid[pk])
                        # t_only로 남았지만 입력 [t-5, t)이 회복기와 겹치는 시점(두 방식의 차이)
                        diff = xm[(X, "input_overlap")] & ~xm[(X, "t_only")]
                        rows.append(dict(**base, X=X, xmode=h, n_pos_t=int(pk.sum()), n_events=len(ids), n_neg_d1prime=int(nk.sum()),
                                         removed_pos_t=int((pos & em & ex).sum()), removed_neg_t=int((neg & em & ex).sum()),
                                         removed_events=int(len(np.setdiff1d(ids0, ids))),
                                         n_pos_input_overlap_only=int((pos & em & diff).sum()), n_neg_input_overlap_only=int((neg & em & diff).sum())))
    return rows, ev_rows


def ecg_basis_diag(T, tf, fs_state, sess, cg, key):
    """647 대 648 원인 조사: 병합 없음 N15 시점 결과를 ECG 시간 확보(세션 합집합 full)와 fullscan 창 유무로 교차한다.
    시간 확보인데 fullscan 창이 없는 시점이 세션 2개 이상에 걸치는지(세션 경계) 센다. 출력: 행 목록(지평별)."""
    d = P.units_df(P.build_variant(cg, N_PERSIST, P.BASE_V, {}))
    q = d["qual"].to_numpy()
    a = pd.to_datetime(sess["ecg_first"]).to_numpy("datetime64[ns]").astype("int64")
    b = pd.to_datetime(sess["ecg_last"]).to_numpy("datetime64[ns]").astype("int64")
    w0, w1 = T - INPUT_MIN * MIN_NS, T
    n_sess = ((a[:, None] < w1[None, :]) & (b[:, None] > w0[None, :])).sum(axis=0) if len(a) else np.zeros(len(T), int)
    inside_one = ((a[:, None] <= w0[None, :]) & (b[:, None] >= w1[None, :] - 4 * 10**6)).any(axis=0) if len(a) else np.zeros(len(T), bool)
    has_fs = fs_state != "no_window"
    rows = []
    for H in C.HORIZONS_MIN:
        res = U.classify_times(T, cg["pt"], cg["ps"], cg["seg"], d, q, RECENT, H)
        for o in ("positive", "negative"):
            m = res == o
            x = m & tf & ~has_fs
            rows.append(dict(**key, horizon_min=H, outcome=o, n_timefull=int((m & tf).sum()), n_fs_window=int((m & has_fs).sum()),
                             n_timefull_no_fs=int(x.sum()), n_timefull_no_fs_multi_session=int((x & (n_sess >= 2)).sum()),
                             n_timefull_no_fs_inside_one_session=int((x & inside_one).sum()),
                             n_fs_not_timefull=int((m & has_fs & ~tf).sum())))
    return rows


def process_patient(ds, p, obs_all, sessions, fs, win):
    """환자 1명: 관측 준비 -> 격자 -> ECG 마스크(시간 확보, HRV 후보) -> 조건별 집계."""
    key = dict(dataset=ds, patient=p)
    obs = obs_all[(obs_all["dataset"] == ds) & (obs_all["patient"] == p)].drop(columns=["dataset", "patient"]).reset_index(drop=True)
    cg = P.prepare(obs, MODE, GAP, CLOCK, win)
    ut = np.unique(obs["time"].to_numpy("datetime64[ns]").astype("int64"))
    T = U.grid_times(ut)
    us, ue, _ = U.ecg_union(ds, p, sessions)
    tf = U.ecg_window_status(us, ue, T - INPUT_MIN * MIN_NS, T)[0] == "full"
    fw = fs[(fs["dataset"] == ds) & (fs["patient"] == p)]
    fs_state = A.ecg_state_for(T, fw)
    rows, ev_rows = patient_rows(cg, T, {"time_full": tf, "hrv": fs_state == "hrv"}, key)
    sess = sessions[(sessions["dataset"] == ds) & (sessions["patient"] == p) & sessions["ecg_first"].notna()]
    diag = ecg_basis_diag(T, tf, fs_state, sess, cg, key)
    return dict(rows=rows, events=ev_rows, diag=diag, n_grid=len(T))


# ============================================================ 집계 표
def dataset_yield(py):
    """환자별 행을 데이터셋 합으로. 양성 사건 보유 환자 = n_events > 0인 환자 수."""
    num = [c for c in py.columns if c.startswith(("n_", "removed_"))]
    g = py.groupby(KEYS)
    out = g[num].sum().reset_index()
    out["n_patients"] = g["patient"].nunique().to_numpy()
    out["n_patients_with_pos"] = g["n_events"].apply(lambda s: int((s > 0).sum())).to_numpy()
    out["n_patients_with_pos_x0"] = g["n_events_x0"].apply(lambda s: int((s > 0).sum())).to_numpy()
    return out


def recovery_loss(py, yb):
    """X30·X60의 손실(데이터셋 합 + 환자별). 비율은 X0 대비 %."""
    cols = ["n_pos_t_x0", "n_pos_t", "removed_pos_t", "n_events_x0", "n_events", "removed_events", "n_neg_d1", "n_neg_d1prime", "removed_neg_t",
            "n_pos_input_overlap_only", "n_neg_input_overlap_only"]
    a = yb[yb["X"] > 0][KEYS + cols + ["n_patients_with_pos_x0", "n_patients_with_pos"]].assign(patient="ALL")
    b = py[py["X"] > 0][KEYS + ["patient"] + cols]
    out = pd.concat([a, b], ignore_index=True)
    for n, d in (("pos_t", "n_pos_t_x0"), ("events", "n_events_x0"), ("neg_t", "n_neg_d1")):
        out[f"pct_removed_{n}"] = (100 * out[f"removed_{n}" if n != "neg_t" else "removed_neg_t"] / out[d].where(out[d] > 0)).round(1)
    return out[["dataset", "patient"] + [k for k in KEYS if k != "dataset"] + [c for c in out.columns if c not in KEYS + ["patient"]]]


def negatives_compare(yb):
    """음성 정의 비교(데이터셋 합): D1, D1'(X30·X60 x 두 방식), D2, D3, D4와 D1 대비 %."""
    rows = []
    for (ds, cn, H, e), g in yb.groupby(["dataset", "cond", "horizon_min", "ecg"]):
        g = g.set_index(["X", "xmode"])
        d1 = int(g.loc[(0, "t_only"), "n_neg_d1"])
        r = dict(dataset=ds, cond=cn, horizon_min=H, ecg=e, D1=d1)
        for X in (30, 60):
            for h in XMODES:
                r[f"D1p_X{X}_{h}"] = int(g.loc[(X, h), "n_neg_d1prime"])
        r.update(D2=int(g.loc[(0, "t_only"), "n_neg_d2"]), D3_ctrl_gt70=int(g.loc[(0, "t_only"), "n_ctrl_d3"]),
                 D4_ctrl_70_180=int(g.loc[(0, "t_only"), "n_ctrl_d4"]))
        for k in [c for c in r if c.startswith(("D1p", "D2", "D3", "D4"))]:
            r[f"{k}_pct_of_D1"] = round(100 * r[k] / d1, 1) if d1 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ============================================================ 재현 대조
def chk(rows, name, target, expected, got):
    rows.append(dict(check=name, target=target, expected=expected, got=got, ok=bool(expected == got)))


def validate(py, yb, ev, diag):
    """기존 결과 재현과 내부 일관성 검사. 기존 결과에 맞추려고 값을 고치지 않는다(불일치는 그대로 기록)."""
    rows = []
    x0 = py[(py["X"] == 0) & (py["xmode"] == "t_only")]
    # 1) HRV 병합 없음 = ecg_cgm_avail patient_main(환자 x 지평)
    pm = pd.read_csv(AVAIL / "patient_main.csv", dtype={"patient": str})
    pm["patient"] = np.where(pm["dataset"] == "d1namo", pm["patient"].str.zfill(3), pm["patient"])
    for _, r in x0[(x0["cond"] == "none") & (x0["ecg"] == "hrv")].iterrows():
        e = pm[(pm.dataset == r.dataset) & (pm.patient == r.patient)]
        if not len(e):
            chk(rows, "avail_patient_missing", f"{r.dataset}/{r.patient}", "row", "none")
            continue
        e = e.iloc[0]
        sfx = f"N15_H{r.horizon_min}"
        chk(rows, "avail_hrv_pos_ev_neg", f"{r.dataset}/{r.patient} H{r.horizon_min}",
            (int(e[f"pos_hrv_{sfx}"]), int(e[f"evpos_hrv_{sfx}"]), int(e[f"neg_hrv_{sfx}"])), (r.n_pos_t, r.n_events, r.n_neg_d1))
    # 2) D2 = avail event_yield(hrv) n_neg_t - n_neg_t_near_event
    ey = pd.read_csv(AVAIL / "event_yield.csv", dtype={"patient": str})
    ey["patient"] = np.where(ey["dataset"] == "d1namo", ey["patient"].str.zfill(3), ey["patient"])
    ey = ey[(ey.persist_min == 15) & (ey.ecg == "hrv")]
    for _, r in x0[(x0["cond"] == "none") & (x0["ecg"] == "hrv")].iterrows():
        e = ey[(ey.dataset == r.dataset) & (ey.patient == r.patient) & (ey.horizon_min == r.horizon_min)]
        if len(e):
            chk(rows, "avail_hrv_D2", f"{r.dataset}/{r.patient} H{r.horizon_min}", int(e.iloc[0].n_neg_t - e.iloc[0].n_neg_t_near_event), r.n_neg_d2)
    # 3) ECG 시간 확보 = pilot t_counts(B_flag, 주 CGM 조건, N15, 입력 5분)
    tc = pd.read_csv(PILOT / "t_counts.csv", dtype={"patient": str})
    tc = tc[(tc.clock == CLOCK) & (tc["mode"] == MODE) & (tc.gap == GAP) & (tc.persist_min == 15) & (tc.input_min == 5) & (tc.boundary == "lt")]
    cmap = {"none": ("base", -1, "-"), "P3_R30": ("P3", 30, "G1"), "P3_R60": ("P3", 60, "G1")}
    for _, r in x0[x0["ecg"] == "time_full"].iterrows():
        o, R, G = cmap[r.cond]
        e = tc[(tc.dataset == r.dataset) & (tc.patient == r.patient) & (tc.horizon_min == r.horizon_min) & (tc.order == o) & (tc.recovery_min == R) & (tc.G == G)]
        if len(e) != 1:
            chk(rows, "pilot_t_row", f"{r.dataset}/{r.patient} {r.cond} H{r.horizon_min}", 1, len(e))
            continue
        e = e.iloc[0]
        chk(rows, "pilot_timefull_pos_ev_neg_inevent", f"{r.dataset}/{r.patient} {r.cond} H{r.horizon_min}",
            (int(e.n_positive_full), int(e.n_pos_events_full), int(e.n_negative_full), int(e.n_in_event_full)),
            (r.n_pos_t, r.n_events, r.n_neg_d1, r.n_in_event))
    # 4) D3·D4 시간 확보 = pilot controls
    ct = pd.read_csv(PILOT / "controls.csv", dtype={"patient": str})
    ct = ct[(ct.clock == CLOCK) & (ct["mode"] == MODE) & (ct.gap == GAP) & (ct.persist_min == 15) & (ct.measure == "a_first_to_next") & (ct.boundary == "lt")]
    for _, r in x0[(x0["ecg"] == "time_full") & (x0["horizon_min"] == 30)].iterrows():
        o, R, G = cmap[r.cond]
        for rng, col in ((">70", "n_ctrl_d3"), ("70-180", "n_ctrl_d4")):
            e = ct[(ct.dataset == r.dataset) & (ct.patient == r.patient) & (ct.order == o) & (ct.recovery_min == R) & (ct.G == G) & (ct["range"] == rng)]
            if len(e) == 1:
                chk(rows, "pilot_controls_timefull", f"{r.dataset}/{r.patient} {r.cond} {rng}", int(e.iloc[0].n_control_t_ecg_full_5), int(r[col]))
            else:
                chk(rows, "pilot_controls_row", f"{r.dataset}/{r.patient} {r.cond} {rng}", 1, len(e))
    # 5) 사건 수 = pilot event_counts
    ec = pd.read_csv(PILOT / "event_counts.csv", dtype={"patient": str})
    ec = ec[(ec.clock == CLOCK) & (ec["mode"] == MODE) & (ec.gap == GAP) & (ec.persist_min == 15) & (ec.measure == "a_first_to_next") & (ec.boundary == "lt")]
    for _, r in ev.iterrows():
        o, R, G = cmap[r.cond]
        e = ec[(ec.dataset == r.dataset) & (ec.patient == r.patient) & (ec.order == o) & (ec.recovery_min == R) & (ec.G == G)]
        chk(rows, "pilot_event_counts", f"{r.dataset}/{r.patient} {r.cond}", int(e.iloc[0].n_events) if len(e) == 1 else None, int(r.n_events))
    # 6) 요청서에 적힌 데이터셋 합
    def tot(ds, cn, e, H=30):
        g = yb[(yb.dataset == ds) & (yb.cond == cn) & (yb.ecg == e) & (yb.horizon_min == H) & (yb.X == 0) & (yb.xmode == "t_only")]
        return (int(g.n_pos_t.sum()), int(g.n_events.sum()), int(g.n_neg_d1.sum())) if len(g) else None
    if set(py["dataset"]) >= {"physiocgm", "d1namo"} and py["patient"].nunique() == 19:
        chk(rows, "stated_hrv_none_H30", "physiocgm", (406, 100, 20658), tot("physiocgm", "none", "hrv"))
        chk(rows, "stated_hrv_none_H30", "d1namo", (34, 8, 1176), tot("d1namo", "none", "hrv"))
        chk(rows, "stated_timefull_R30_H30", "physiocgm", (636, 116), tot("physiocgm", "P3_R30", "time_full")[:2])
        chk(rows, "stated_timefull_R60_H30", "physiocgm", (566, 103), tot("physiocgm", "P3_R60", "time_full")[:2])
        chk(rows, "stated_hrv_D2_H30", "physiocgm", 18976, int(yb[(yb.dataset == "physiocgm") & (yb.cond == "none") & (yb.ecg == "hrv") & (yb.horizon_min == 30) & (yb.X == 0) & (yb.xmode == "t_only")].n_neg_d2.sum()))
        chk(rows, "stated_hrv_D2_H30", "d1namo", 989, int(yb[(yb.dataset == "d1namo") & (yb.cond == "none") & (yb.ecg == "hrv") & (yb.horizon_min == 30) & (yb.X == 0) & (yb.xmode == "t_only")].n_neg_d2.sum()))
    # 7) 내부 일관성
    z = py[py["X"] == 0]
    chk(rows, "X0_D1prime_eq_D1", "all", True, bool((z.n_neg_d1prime == z.n_neg_d1).all() and (z.n_pos_t == z.n_pos_t_x0).all() and (z.removed_events == 0).all()))
    idx = ["dataset", "patient", "cond", "horizon_min", "ecg", "xmode"]
    a30 = py[py.X == 30].set_index(idx)
    a60 = py[py.X == 60].set_index(idx).loc[a30.index]
    for c in ("removed_pos_t", "removed_neg_t", "removed_events"):
        chk(rows, f"X60_ge_X30_{c}", "all", True, bool((a60[c] >= a30[c]).all()))
    idx2 = ["dataset", "patient", "cond", "horizon_min", "ecg", "X"]
    to = py[py.xmode == "t_only"].set_index(idx2)
    io = py[py.xmode == "input_overlap"].set_index(idx2).loc[to.index]
    chk(rows, "input_overlap_ge_t_only_removed", "all", True, bool(((io.removed_pos_t >= to.removed_pos_t) & (io.removed_neg_t >= to.removed_neg_t)).all()))
    chk(rows, "neg_d2_le_d1", "all", True, bool((py.n_neg_d2 <= py.n_neg_d1).all()))
    chk(rows, "d4_le_d3", "all", True, bool((py.n_ctrl_d4 <= py.n_ctrl_d3).all()))
    chk(rows, "hrv_le_timefull_D1_x0", "all", True, bool(
        (z[z.ecg == "hrv"].set_index(["dataset", "patient", "cond", "horizon_min", "xmode"]).n_neg_d1 <=
         z[z.ecg == "time_full"].set_index(["dataset", "patient", "cond", "horizon_min", "xmode"]).n_neg_d1).all()))
    return pd.DataFrame(rows)


# ============================================================ 그림·보고서
def make_figures(out, py):
    """환자별 H30 HRV 후보 독립 사건 수: 병합 조건(X0)과 R30에서 X30·X60(t_only). 출력: 그림 경로 목록."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (out / "figures").mkdir()
    g = py[(py.horizon_min == 30) & (py.xmode == "t_only")]
    pts = g[["dataset", "patient"]].drop_duplicates().sort_values(["dataset", "patient"], ascending=[False, True])
    lab = (pts["dataset"].str[:1].str.upper() + ":" + pts["patient"]).tolist()
    series = [("none X0", "none", 0), ("R30 X0", "P3_R30", 0), ("R60 X0", "P3_R60", 0), ("R30 X30", "P3_R30", 30), ("R30 X60", "P3_R30", 60)]
    colors = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a63d2")
    files = []
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5))
    x = np.arange(len(pts))
    w = 0.16
    for ax, e in zip(axes, ECGS):
        for k, (nm, cn, X) in enumerate(series):
            s = g[(g.ecg == e) & (g.cond == cn) & (g.X == X)].set_index(["dataset", "patient"])["n_events"]
            vals = [int(s.get((a, b), 0)) for a, b in zip(pts.dataset, pts.patient)]
            ax.bar(x + (k - 2) * w, vals, w, label=nm, color=colors[k])
        ax.set_xticks(x, lab, rotation=60, fontsize=8)
        ax.set_ylabel("independent events (H30)")
        ax.set_title(f"H30 independent events with >=1 positive t, ECG = {e} (N15, recovery exclusion t_only)", fontsize=10)
        ax.legend(fontsize=8, ncol=5)
    fig.tight_layout()
    f = out / "figures" / "patient_events_H30.png"
    fig.savefig(f, dpi=120)
    plt.close(fig)
    files.append(str(f.relative_to(REPO_ROOT)))
    return files


def write_report(out, py, yb, nc, ev, ck, diag, info):
    """report.md: H30 중심 조건별 손실, 환자별 양성 사건 분포, 음성 정의 비교, 647/648 진단, 대조."""
    md = U.md_table
    h30 = yb[yb.horizon_min == 30]
    t1 = h30[h30.xmode == "t_only"][["dataset", "ecg", "cond", "X", "n_pos_t", "n_events", "n_patients_with_pos", "n_neg_d1prime",
                                    "removed_pos_t", "removed_events", "removed_neg_t"]].sort_values(["dataset", "ecg", "cond", "X"])
    t2 = h30[(h30.X > 0)][["dataset", "ecg", "cond", "X", "xmode", "n_pos_t", "n_events", "n_neg_d1prime", "n_pos_input_overlap_only",
                          "n_neg_input_overlap_only"]].sort_values(["dataset", "ecg", "cond", "X", "xmode"])
    allH = yb[(yb.xmode == "t_only") & (yb.X == 0)][["dataset", "ecg", "cond", "horizon_min", "n_pos_t", "n_events", "n_patients_with_pos", "n_neg_d1",
                                                       "n_neg_d2", "n_ctrl_d3", "n_ctrl_d4"]].sort_values(["dataset", "ecg", "cond", "horizon_min"])
    p30 = py[(py.horizon_min == 30) & (py.ecg == "hrv") & (py.xmode == "t_only")]
    pv = p30.pivot_table(index=["dataset", "patient"], columns=["cond", "X"], values="n_events", aggfunc="sum")
    pv.columns = [f"{a}_X{b}" for a, b in pv.columns]
    pn = p30[p30.cond == "P3_R30"].pivot_table(index=["dataset", "patient"], columns="X", values="n_neg_d1prime", aggfunc="sum")
    pn.columns = [f"negD1p_R30_X{c}" for c in pn.columns]
    ptab = pv.join(pn).reset_index()
    evt = ev.groupby(["dataset", "cond"])[["n_events", "n_events_start_certain", "n_events_end_recovered", "n_events_end_unobserved"]].sum().reset_index()
    dg = diag.groupby(["dataset", "horizon_min", "outcome"])[[c for c in diag.columns if c.startswith("n_")]].sum().reset_index()
    dg = dg[dg.horizon_min == 30]
    s = [f"# 사건·음성 정의별 데이터량 재집계 ({info['tag']})", "",
         "> 비교 조건이며 최종 연구 기준이 아니다(R30·X30/X60·D1'는 비교 조건). 시점별 상태는 저장하지 않았다. 시각 이동 없음.",
         "> 고정: <= 70 mg/dL, N15(첫~마지막 연속 <= 70 측정 시각 차 >= 15분), A_pending, strict7.5, B_flag, 최근 CGM 5분, 입력 [t-5, t).",
         "> 단위: n_pos_t = 양성 예측 시점(= 양성 입력 창 수), n_events = 양성 시점이 1개 이상인 독립 사건, n_patients_with_pos = 그런 사건이 있는 환자, "
         "n_neg = 음성 예측 시점(= 음성 입력 창 수). ECG time_full = 세션 시각상 5분 확보(품질 아님), hrv = fullscan HRV 후보 창.",
         "> 회복기 제외: e = 회복으로 끝난 사건의 첫 > 70 측정. t_only = t in [e, e+X), input_overlap = t in [e, e+X+5). 제외 시점은 재분류하지 않음.",
         f"> 대조 {info['checks_pass']}/{info['checks_total']} 일치, 실패 환자 {info['n_failed']}건, {info['seconds']}초.", "",
         "## 1. H30 조건별 데이터량(회복기 제외 t_only)", "", md(t1), "",
         "## 2. H30 회복기 제외 두 방식 비교(X30·X60)", "",
         "- n_pos_input_overlap_only / n_neg_input_overlap_only = t_only로는 남지만 입력 [t-5, t)이 회복기와 겹치는 시점 수(두 방식의 차이).", "",
         md(t2), "",
         "## 3. 환자별 H30 HRV 후보 독립 사건(t_only)과 R30 D1' 음성", "", md(ptab), "",
         "## 4. 지평별 데이터량(X0) 과 음성 정의 D1·D2·D3·D4", "",
         "- D3·D4는 정상 대조 후보(통계 비교용)로 지평 조건과 무관하고 D1의 부분집합이 아니다.", "", md(allH), "",
         "## 5. 음성 정의 비교(D1 대비 %)", "", md(nc[nc.horizon_min == 30]), "",
         "## 6. 사건 수와 회복 관측 여부(N15)", "",
         "- n_events_end_unobserved = 끊김·보류·기록 끝으로 끝나 회복(첫 > 70)이 관측되지 않은 사건. 회복기 제외를 적용하지 않았다.", "", md(evt), "",
         "## 7. ECG 시간 확보와 fullscan 창 차이(병합 없음, H30)", "",
         "- n_timefull_no_fs = 세션 합집합 기준 5분 확보인데 fullscan 창이 없는 시점, _multi_session = 그중 세션 2개 이상에 걸침(세션 경계), "
         "_inside_one_session = 한 세션 안에 완전히 포함.", "", md(dg), "",
         "## 8. 대조", "", md(ck[~ck["ok"]]) if (~ck["ok"]).any() else "- 모두 일치", "",
         f"- 대조 항목 수: {ck.groupby('check').size().to_dict()}", ""]
    (out / "report.md").write_text("\n".join(s), encoding="utf-8")


# ============================================================ 실행
def run(args):
    """전체(또는 지정) 환자 처리 후 집계·대조·보고서를 새 폴더에 저장한다. 실패는 건수와 대상을 출력하고 계속한다."""
    out = RES / f"label_yield_{args.tag}"
    if out.exists():
        sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {out}")
    patients = U.ALL_PATIENTS if not args.patients else [tuple(x.split("/")) for x in args.patients.split(",")]
    bad = [x for x in patients if x not in U.ALL_PATIENTS]
    if bad:
        sys.exit(f"[중단] 모르는 환자: {bad}")
    t0 = time.time()
    obs_all, _ = P.load_unit4()
    sessions = P.load_sessions()
    fs, fs_info = A.load_fullscan()
    win, n_val = P.load_clock_windows(CLOCK_TAG)
    res, fails = {}, []
    for ds, p in patients:
        t1 = time.time()
        try:
            wp = win[(win["dataset"] == ds) & (win["patient"] == p)].reset_index(drop=True)
            res[(ds, p)] = process_patient(ds, p, obs_all, sessions, fs, wp)
            print(f"{ds}/{p}: {time.time() - t1:.1f}초", flush=True)
        except Exception as e:  # 한 환자 실패해도 계속하되 숨기지 않는다
            fails.append(dict(dataset=ds, patient=p, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()))
            print(f"{ds}/{p}: 실패 {e}\n{traceback.format_exc()}", flush=True)
    py = pd.DataFrame([x for r in res.values() for x in r["rows"]])
    ev = pd.DataFrame([x for r in res.values() for x in r["events"]])
    diag = pd.DataFrame([x for r in res.values() for x in r["diag"]])
    yb = dataset_yield(py)
    nc = negatives_compare(yb)
    rl = recovery_loss(py, yb)
    ck = validate(py, yb, ev, diag)
    info = dict(tag=args.tag, patients=[f"{a}/{b}" for a, b in patients], n_failed=len(fails), failures=fails, seconds=round(time.time() - t0, 1),
                checks_pass=int(ck["ok"].sum()), checks_total=len(ck), conds={k: [str(x) for x in v] for k, v in CONDS.items()},
                fixed=dict(persist_min=N_PERSIST, mode=MODE, gap=GAP, clock=CLOCK, recent_min=RECENT, input_min=INPUT_MIN, hypo_mgdl=C.HYPO_MGDL),
                X=list(XS), xmodes=list(XMODES), clock_tag=CLOCK_TAG, clock_validation_rows=n_val, fullscan_info=fs_info,
                inputs=[str(x.relative_to(REPO_ROOT)) for x in (P.UNIT4_PROC, U.SESSIONS_DIR, A.FULLSCAN, AVAIL, PILOT)],
                python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
                note="비교 조건(최종 기준 아님). 시점별 상태 저장 없음. 시각 이동 없음. 회복기 제외는 회복이 관측된 사건에만 적용.")
    out.mkdir(parents=True)
    py.to_csv(out / "patient_yield.csv", index=False, encoding="utf-8")
    yb.to_csv(out / "yield_by_condition.csv", index=False, encoding="utf-8")
    rl.to_csv(out / "recovery_loss.csv", index=False, encoding="utf-8")
    nc.to_csv(out / "negatives_compare.csv", index=False, encoding="utf-8")
    ev.to_csv(out / "event_counts.csv", index=False, encoding="utf-8")
    diag.to_csv(out / "ecg_basis_diag.csv", index=False, encoding="utf-8")
    ck.to_csv(out / "checks.csv", index=False, encoding="utf-8")
    info["figures"] = make_figures(out, py)
    write_report(out, py, yb, nc, ev, ck, diag, info)
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"완료: {len(res)}명, 실패 {len(fails)}건, 대조 {info['checks_pass']}/{info['checks_total']}, {info['seconds']}초 -> {out.relative_to(REPO_ROOT)}")
    if (~ck["ok"]).any():
        print(ck[~ck["ok"]].to_string())
    return 1 if fails or info["checks_pass"] != info["checks_total"] else 0


# ============================================================ 합성 시험
def selftest():
    """합성 자료로 회복기 제외 경계, 두 방식 차이, X0 무제외, 병합 효과, 회복기 안 재발 사건 제외를 확인한다. 실패가 있으면 1."""
    fails = []

    def ok(name, cond):
        print(("[OK] " if cond else "[실패] ") + name)
        if not cond:
            fails.append(name)
    t0 = int(pd.Timestamp("2022-01-01 06:00").value)
    T = t0 + np.arange(0, 60) * 5 * MIN_NS
    e = [t0 + 100 * MIN_NS]
    m = recovery_mask(T, e, 30, "t_only")
    mins = (T[m] - t0) // MIN_NS
    ok("t_only X30 = [e, e+30)", mins.tolist() == [100, 105, 110, 115, 120, 125])
    m2 = recovery_mask(T, e, 30, "input_overlap")
    ok("input_overlap X30 = [e, e+35)", ((T[m2] - t0) // MIN_NS).tolist() == [100, 105, 110, 115, 120, 125, 130])
    ok("X0 제외 없음", not recovery_mask(T, e, 0, "t_only").any() and not recovery_mask(T, e, 0, "input_overlap").any())
    ok("e 이전 시점은 제외 안 함", not recovery_mask(T[:20], e, 60, "input_overlap").any())
    rng = np.random.default_rng(0)
    ends = np.sort(t0 + rng.integers(0, 300, 6) * MIN_NS)
    ok("X60 제외 >= X30 제외(무작위 끝)", bool((recovery_mask(T, ends, 60, "t_only") >= recovery_mask(T, ends, 30, "t_only")).all()))
    # 사건 1: 105~125 <= 70(지속 20분), 회복 130~150(> 70), 사건 2: 155~175 <= 70, 이후 정상. 회복시간 a = 155 - 130 = 25분
    cg = P._cg([(0, 100, 120), (105, 125, 60), (130, 150, 110), (155, 175, 60), (180, 400, 120)])
    ut = cg["pt"]
    Tg = U.grid_times(ut)
    rows, evr = patient_rows(cg, Tg, {"all": np.ones(len(Tg), bool)}, dict(dataset="syn", patient="s1"))
    r = pd.DataFrame(rows)
    evd = pd.DataFrame(evr).set_index("cond")["n_events"]
    ok("병합 없음 사건 2, R30·R60 사건 1", (evd["none"], evd["P3_R30"], evd["P3_R60"]) == (2, 1, 1))
    g = r[(r.cond == "none") & (r.horizon_min == 30) & (r.xmode == "t_only")].set_index("X")
    ok("병합 없음 H30 X0: 두 사건 모두 양성 사건", int(g.loc[0, "n_events"]) == 2)
    # 사건 2 양성 시점(t = 130~150)은 사건 1 끝 e = 130의 X30 회복기 [130, 160) 안 -> 제외, 사건 2 소실
    ok("X30에서 회복기 안 재발 사건 양성 제외", int(g.loc[30, "n_events"]) == 1 and int(g.loc[30, "removed_events"]) == 1)
    ok("X0 D1' = D1", int(g.loc[0, "n_neg_d1prime"]) == int(g.loc[0, "n_neg_d1"]))
    ok("X60 음성 제외 >= X30", int(g.loc[60, "removed_neg_t"]) >= int(g.loc[30, "removed_neg_t"]))
    gm = r[(r.cond == "P3_R30") & (r.horizon_min == 30) & (r.X == 0) & (r.xmode == "t_only")].iloc[0]
    ok("R30 병합 시 사건 사이 시점은 in_event(양성 아님)", int(gm["n_in_event"]) > 0 and int(gm["n_events"]) == 1)
    print(f"selftest {('통과' if not fails else '실패')}: {11 - len(fails)}/11")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description="사건·음성 정의별 데이터량 재집계(비교 조건)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--patients", default="")
    a = ap.parse_args()
    sys.exit(selftest() if a.cmd == "selftest" else run(a))


if __name__ == "__main__":
    main()
