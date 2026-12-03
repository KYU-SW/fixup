# v2 ECG–CGM 시간 정렬 근거 정리 + 저혈당 사건·예측 지평별 후보량과 ECG 품질(fullscan HRV 후보 창) 교차 집계
#
# 목적(2026-11-20 CJ 요청 작업 A): 실제 저혈당 예측에 쓸 수 있는 데이터가 얼마나 되는지 "잠정" 추정.
#   - 사건·예측 시점 상태는 단위 4 함수(unit4_availability.py)를 import해서 그대로 계산한다(코드 변경 없음).
#     주 조건 = 단위 4 주 조건(A_pending, 끊김 strict7.5, 최근 CGM 5분, 병합 없음), 지속 0·5·10·15분은 비교.
#     사건 정의(지속·병합·회복)는 미확정이라 최종 라벨이 아니다.
#   - ECG 품질 = fullscan(`ecg_quality_full_20261120_a`) 창. 예측 시점 t의 입력 [t-5분, t) = fullscan 창 시작 t-5분(같은 5분 격자).
#     HRV 후보 = 재시도 K1&K3 pass AND pass(M0) (기준 변경 없음).
#   - ECG–CGM 시각 정렬은 기존 근거(v1 alignment_check, 단위 4, 계단 탐지)를 환자별로 모으고, 새 시각 이동(오프셋)은 하지 않는다.
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\preprocessing\ecg_cgm_availability.py selftest
#   .venv\Scripts\python.exe -B scripts\preprocessing\ecg_cgm_availability.py run --tag 20261120_a [--patients d1namo/<환자ID>,physiocgm/<환자ID>]
#   출력: results/v2/ecg_cgm_avail_<tag>/ (집계 CSV, report.md, figures/, run_info.json). 폴더가 있으면 중단(덮어쓰기 없음)
#
# 읽기(읽기만): 원본 CGM(단위 4 loader), v1 세션 표(단위 4 load_inputs), fullscan windows_all.csv, 단위 4 결과 표(재현 대조),
#   v1 alignment_check_20261116_b(swap_by_patient·e4_vs_zephyr), alignment_check_20261116_c_pkl/pkl_check.csv,
#   clock_steps_20261118_b/clock_windows.csv, fullsum inventory.csv
# 저장하지 않음: 예측 시점별 양성·음성 상태(학습 라벨이 될 수 있어 집계 수만, 단위 4와 같은 방침), ECG 본문, 보호 자료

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
import unit4_availability as U  # noqa: E402

RES = REPO_ROOT / "results" / "v2"
FULLSCAN = RES / "ecg_quality_full_20261120_a" / "windows_all.csv"
FULLSUM_INV = RES / "ecg_quality_fullsum_20261120_b" / "inventory.csv"
UNIT4 = RES / "unit4_full_20261117_a"
ALIGN_V1 = REPO_ROOT / "results" / "alignment_check_20261116_b"
PKL_V1 = REPO_ROOT / "results" / "alignment_check_20261116_c_pkl" / "pkl_check.csv"
CLOCK_WIN = REPO_ROOT / "data" / "processed" / "v2" / "clock_steps_20261118_b" / "clock_windows.csv"

MIN_NS = U.MIN_NS
MAIN = dict(mode="A_pending", gap="strict7.5", recent=5)   # 단위 4 주 조건(잠정)
MAIN_N = 15                                                # 보고 기본 지속 조건(단위 4 주 조건, 미확정)
ECG_STATES = ("hrv", "l0_pass_not_hrv", "l0_fail", "no_window")
E4_TOL_H = 2 / 60                                          # v1 기록(정수 시간 ±2분 쌍)과 같은 허용


def truthy(s):
    """True/False가 문자열·1.0/0.0으로 저장돼도 참 여부를 읽는다. 입력: Series. 출력: bool Series."""
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


# ============================================================ ECG 품질 창
def load_fullscan():
    """fullscan 창 표에서 필요한 열만 읽고 (환자, 창 시작)마다 상태 하나로 모은다.
    상태: hrv / l0_pass_not_hrv / l0_fail. 세션 겹침으로 같은 시각 창이 둘이면 hrv > l0 통과 > l0 실패 순으로 남긴다.
    출력: DataFrame[dataset, patient, w0(ns), state, day_hour]"""
    w = pd.read_csv(FULLSCAN, usecols=["dataset", "patient", "t_start", "l0_ok", "hrv_candidate", "dup_other_session"],
                    dtype={"patient": str})
    w["patient"] = np.where(w["dataset"] == "d1namo", w["patient"].str.zfill(3), w["patient"])
    hrv, l0 = truthy(w["hrv_candidate"]), truthy(w["l0_ok"])
    w["rank"] = np.where(hrv, 2, np.where(l0, 1, 0))
    w["w0"] = pd.to_datetime(w["t_start"]).to_numpy("datetime64[ns]").astype("int64")
    g = w.groupby(["dataset", "patient", "w0"], as_index=False)["rank"].max()
    g["state"] = np.array(["l0_fail", "l0_pass_not_hrv", "hrv"])[g["rank"].to_numpy()]
    return g.drop(columns="rank"), dict(n_rows=len(w), n_dup_time_rows=int(len(w) - len(g)))


def ecg_state_for(T, fw):
    """예측 시점 T의 입력 창 [T-5분, T) 상태. fullscan 창 시작이 T-5분과 정확히 같아야 한다(같은 시계 정각 5분 격자).
    입력: T(ns 배열), fw(한 환자 fullscan 표). 출력: 상태 문자열 배열(없으면 no_window)."""
    m = dict(zip(fw["w0"].to_numpy("int64"), fw["state"].to_numpy()))
    w0 = T - C.ECG_INPUT_MIN * MIN_NS
    return np.array([m.get(int(x), "no_window") for x in w0], dtype=object)


# ============================================================ 시각 정렬 근거
def clock_flags(T, H, dataset, patient, cw):
    """입력 창 [T-5, T) 또는 정답 창 (T, T+H]이 CGM 시각 계단 구간(겹침·가짜 결측)에 걸치는지. 출력: bool 배열."""
    m = np.zeros(len(T), dtype=bool)
    c = cw[(cw["dataset"] == dataset) & (cw["patient"] == patient)]
    for a, b in zip(pd.to_datetime(c["start"]).to_numpy("datetime64[ns]").astype("int64"),
                    pd.to_datetime(c["end"]).to_numpy("datetime64[ns]").astype("int64")):
        m |= (T + H * MIN_NS >= a) & (T - C.ECG_INPUT_MIN * MIN_NS <= b)
    return m


def alignment_table(fs, cgm_sum, ecg_sum, inv, cw):
    """환자별 ECG·CGM 기록 현황과 시각 정렬 근거를 모은다(기존 결과만, 새 시각 이동 없음).
    분류 규칙(분석 전 고정):
      unalignable = ECG·CGM 동시 기록 0시간
      tz_consistent_minute_unverified = 날짜 형식 확인 + ECG 시계의 시간대 근거(E4 UTC 대비 정수 시간 쌍) + CGM 시간대 변경이 같은 방향
      date_consistent_tz_unverified = 날짜 형식만 확인, 시간대·분 단위 근거 없음
      confirmed = 분 단위 독립 근거가 있을 때만(현재 해당 근거 없음)
    출력: DataFrame"""
    sw = pd.read_csv(ALIGN_V1 / "swap_by_patient.csv", dtype={"patient": str})
    e4 = pd.read_csv(ALIGN_V1 / "e4_vs_zephyr.csv", dtype={"patient": str})
    e4["near"] = (e4["diff_h"] - e4["diff_h"].round()).abs() <= E4_TOL_H
    e4["int_h"] = e4["diff_h"].round()
    pk = pd.read_csv(PKL_V1, dtype={"patient": str}) if PKL_V1.exists() else pd.DataFrame(columns=["patient"])
    rows = []
    for (ds, p), f in fs.groupby(["dataset", "patient"]):
        cs = cgm_sum[(cgm_sum.dataset == ds) & (cgm_sum.patient == p)].iloc[0]
        es = ecg_sum[(ecg_sum.dataset == ds) & (ecg_sum.patient == p)].iloc[0]
        iv = inv[(inv.dataset == ds) & (inv.patient == p)].iloc[0]
        s = sw[(sw.dataset == ds) & (sw.patient == p)].iloc[0]
        e = e4[e4.patient == p]
        k = pk[pk.patient == p]
        c = cw[(cw.dataset == ds) & (cw.patient == p)]
        w0 = f["w0"].to_numpy("int64")
        n_clock_win = 0
        for a, b in zip(pd.to_datetime(c["start"]).to_numpy("datetime64[ns]").astype("int64"),
                        pd.to_datetime(c["end"]).to_numpy("datetime64[ns]").astype("int64")):
            n_clock_win += int(((w0 + 5 * MIN_NS >= a) & (w0 <= b)).sum())
        n_iv = sum(cs[f"iv_{x}"] for x in U.INTERVAL_LABELS)
        r = dict(dataset=ds, patient=p, ecg_first=pd.Timestamp(w0.min()), ecg_last=pd.Timestamp(w0.max() + 5 * MIN_NS),
                 ecg_raw_h=iv["ecg_raw_h"], ecg_sessions=iv["n_sessions"], ecg_sessions_no_time=iv["n_sessions_no_time"],
                 ecg_fs_250hz=iv["fs_250hz_all_rows"], ecg_windows=len(f),
                 cgm_first=cs["first"], cgm_last=cs["last"], cgm_days=round(cs["span_days"], 2), cgm_n=cs["n_cgm_rows"],
                 cgm_unit=cs["unit_raw"], cgm_interval_median_min=cs["interval_median_min"],
                 cgm_iv_4p5_5p5_share=round(cs["iv_4.5-5.5"] / n_iv, 4) if n_iv else np.nan,
                 cgm_gaps_ge15min=int(cs["iv_15-60"] + cs["iv_60-1440"] + cs["iv_>=1440"]),
                 cgm_exact_dup_removed=cs["n_exact_dup_removed"], cgm_same_time_conflict_times=cs["n_conflict_times"],
                 cgm_low=cs["n_low"], cgm_high=cs["n_high"],
                 ecg_cgm_corecord_h=round(es["ecg_cgm_corecord_h_strict"], 2),
                 date_format_folder_max_abs_s=s["folder_vs_dm_max_abs_s"], date_files_ambiguous=s["n_ambiguous_files"],
                 # 시간대 근거는 America/Chicago 현지 시각에 해당하는 -5·-6시간 쌍만 센다(다른 정수 시차는 우연 쌍, v1 기록)
                 e4_pairs=len(e), e4_pairs_int_hour_2min=int((e["near"] & e["int_h"].isin([-5, -6])).sum()),
                 e4_int_hours=";".join(f"{int(h)}:{n}" for h, n in e[e["near"]]["int_h"].value_counts().sort_index().items()),
                 author_pkl_checked=len(k), author_pkl_cgm_same=int(truthy(k["cgm_same"]).sum()) if len(k) else 0,
                 clock_steps=len(c), clock_step_ecg_windows=n_clock_win)
        if r["ecg_cgm_corecord_h"] <= 0:
            cls, why = "unalignable", "ECG·CGM 동시 기록 0시간"
        elif ds == "physiocgm" and r["date_format_folder_max_abs_s"] < 1 and r["e4_pairs_int_hour_2min"] > 0:
            cls = "tz_consistent_minute_unverified"
            why = ("날짜 형식 = 폴더 이름(<1초); Zephyr 시작이 E4(UTC)와 정수 시간(" + r["e4_int_hours"] +
                   ") ±2분 쌍 있음 = 현지 시각; CGM 표시 시각도 현지(<환자ID> 서머타임 -1시간 계단이 Zephyr -5->-6시간과 같은 시점);"
                   " 두 시계 사이 분 단위 차이는 독립 근거 없음")
            if r["author_pkl_checked"]:
                why += f"; 저자 pkl {r['author_pkl_cgm_same']}/{r['author_pkl_checked']} CGM 시각·ECG 구간이 우리 짝짓기와 같음(저자도 같은 가정)"
        elif r["date_format_folder_max_abs_s"] < 1:
            cls = "date_consistent_tz_unverified"
            why = "날짜 형식 = 폴더 이름(<1초)이나 일/월 13 이상 값이 없어 형식만으로는 구분 불가; 시간대 정보·다른 기기 기준 없음; 분 단위 근거 없음"
        else:
            cls, why = "unalignable", "날짜 형식 확인 실패"
        r.update(align_class=cls, align_basis=why)
        rows.append(r)
    return pd.DataFrame(rows)


# ============================================================ 환자 1명
def process_patient(ds, p, sessions, fw, cw):
    """환자 1명: 단위 4 함수로 사건·예측 시점 상태를 만들고 fullscan ECG 상태와 교차해 집계만 돌려준다.
    출력: dict(events, horizon, yield_, check)"""
    loader = U.load_physiocgm if ds == "physiocgm" else U.load_d1namo
    obs0, _, _ = loader(p)
    obs, _ = U.clean_observations(obs0, ds, p)
    ut = np.unique(obs["time"].to_numpy("datetime64[ns]").astype("int64"))
    T = U.grid_times(ut)
    us, ue, _ = U.ecg_union(ds, p, sessions)
    u4_state, _ = U.ecg_window_status(us, ue, T - C.ECG_INPUT_MIN * MIN_NS, T)
    est = ecg_state_for(T, fw)
    day = pd.to_datetime(T).hour >= C.DAY_START_HOUR
    pts = U.build_points(obs, MAIN["mode"])
    pt, ps = pts["time"].to_numpy("int64"), pts["status"].to_numpy()
    seg = U.segment_ids(pt, MAIN["gap"])
    runs = U.find_runs(pt, ps, seg, pts["conflict"].to_numpy(), pts["has_low"].to_numpy())
    key = dict(dataset=ds, patient=p)
    ev_rows, hz_rows, yd_rows, chk = [], [], [], []
    for N in C.PERSIST_MIN:
        q = U.qualify(runs, N, "time")
        yes = q == "yes"
        cert = runs["start_uncertain"].to_numpy() == ""
        on = runs["onset"].to_numpy("int64")
        onc = np.sort(on[yes & cert])
        ev_rows.append(dict(**key, persist_min=N, n_runs_le70=len(runs), n_events=int(yes.sum()),
                            n_events_start_certain=int((yes & cert).sum()), n_events_end_unknown=int((yes & (runs["end_status"].to_numpy() != "recovered")).sum()),
                            n_events_day=int((yes & (pd.to_datetime(on).hour >= C.DAY_START_HOUR)).sum()) if len(runs) else 0,
                            n_events_in_ecg_period=int((yes & (on >= us.min()) & (on <= ue.max())).sum()) if len(runs) and len(us) else 0))
        for H in C.HORIZONS_MIN:
            res = U.classify_times(T, pt, ps, seg, runs, q, MAIN["recent"], H)
            clk = clock_flags(T, H, ds, p, cw)
            au = U.align_mask(T.astype("datetime64[ns]"), ds, p, C.ECG_INPUT_MIN * MIN_NS, H * MIN_NS)
            g = pd.DataFrame({"outcome": res, "ecg": est, "day": day, "clock_step": clk, "align_uncertain": au})
            cnt = g.value_counts().rename("n").reset_index()
            hz_rows.append(cnt.assign(**key, persist_min=N, horizon_min=H))
            # 단위 4 재현 대조용: 결과 x 단위 4 ECG 상태
            chk.append(pd.DataFrame({"outcome": res, "u4_ecg": u4_state}).value_counts().rename("n").reset_index()
                       .assign(**key, persist_min=N, horizon_min=H))
            # 양성 시점 -> 사건(시작 확실한 첫 사건 onset in (T, T+H]) 대응
            pos = (res == "positive")
            j = np.searchsorted(onc, T, "right")
            ev_id = np.where(pos & (j < len(onc)), j, -1)
            for lab, m in (("any_ecg_window", est != "no_window"), ("l0_pass", np.isin(est, ["hrv", "l0_pass_not_hrv"])), ("hrv", est == "hrv")):
                ids = ev_id[pos & m]
                per = pd.Series(ids).value_counts() if len(ids) else pd.Series(dtype=int)
                yd_rows.append(dict(**key, persist_min=N, horizon_min=H, ecg=lab, n_pos_t=int((pos & m).sum()),
                                    n_events_with_pos=int(per.size), pos_per_event_max=int(per.max()) if per.size else 0,
                                    pos_per_event_median=float(per.median()) if per.size else np.nan,
                                    n_events_with_pos_day=int(len(set(ids[day[pos & m]]))) if len(ids) else 0,
                                    n_neg_t=int(((res == "negative") & m).sum()),
                                    n_neg_t_near_event=int(((res == "negative") & m & near_event(T, runs, yes)).sum()),
                                    n_pos_clock=int((pos & m & clk).sum()), n_neg_clock=int(((res == "negative") & m & clk).sum()),
                                    n_neg_days=int(pd.Series(pd.to_datetime(T[(res == "negative") & m]).date).nunique())))
    return dict(events=pd.DataFrame(ev_rows), horizon=pd.concat(hz_rows, ignore_index=True), yield_=pd.DataFrame(yd_rows),
                check=pd.concat(chk, ignore_index=True), ecg_state_counts=pd.Series(est).value_counts().rename_axis("ecg").reset_index(name="n").assign(**key),
                n_fs_windows=len(fw), n_fs_matched=int(np.isin(fw["w0"].to_numpy("int64") + C.ECG_INPUT_MIN * MIN_NS, T).sum()),
                n_fs_in_grid_range=int(((fw["w0"].to_numpy("int64") + C.ECG_INPUT_MIN * MIN_NS >= T.min()) &
                                        (fw["w0"].to_numpy("int64") + C.ECG_INPUT_MIN * MIN_NS <= T.max())).sum()),
                n_fs_hrv_outside_cgm=int(((fw["state"] == "hrv").to_numpy() & ~np.isin(fw["w0"].to_numpy("int64") + C.ECG_INPUT_MIN * MIN_NS, T)).sum()))


def near_event(T, runs, yes):
    """음성 시점 T가 지속 충족 사건의 [시작-120분, 끝+60분](단위 4 대조 후보 제외 범위와 같은 폭) 안인지. 누출·경계 위험 표시용."""
    m = np.zeros(len(T), dtype=bool)
    for o, e in zip(runs["onset"].to_numpy("int64")[yes], runs["end_time"].to_numpy("int64")[yes]):
        m |= (T >= o - C.CONTROL_EVENT_PRE_MIN * MIN_NS) & (T <= e + C.CONTROL_EVENT_POST_MIN * MIN_NS)
    return m


CLOCK_WIN_DF = None


# ============================================================ 실행
def run(args):
    """전체(또는 지정) 환자를 처리하고 집계·대조·보고서를 새 폴더에 저장한다. 실패는 건수와 대상을 출력하고 계속한다."""
    global CLOCK_WIN_DF
    out = RES / f"ecg_cgm_avail_{args.tag}"
    if out.exists():
        sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {out}")
    patients = U.ALL_PATIENTS if not args.patients else [tuple(x.split("/")) for x in args.patients.split(",")]
    t0 = time.time()
    sessions, _ = U.load_inputs()
    fs, fs_info = load_fullscan()
    CLOCK_WIN_DF = pd.read_csv(CLOCK_WIN, dtype={"patient": str})
    res, fails = {}, []
    for ds, p in patients:
        t1 = time.time()
        try:
            res[(ds, p)] = process_patient(ds, p, sessions, fs[(fs.dataset == ds) & (fs.patient == p)], CLOCK_WIN_DF)
            print(f"{ds}/{p}: {time.time() - t1:.1f}초", flush=True)
        except Exception as e:  # 한 환자 실패해도 계속하되 숨기지 않는다
            fails.append(dict(dataset=ds, patient=p, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()))
            print(f"{ds}/{p}: 실패 {e}", flush=True)
    R = list(res.values())
    T = dict(events=pd.concat([r["events"] for r in R], ignore_index=True),
             horizon_counts=pd.concat([r["horizon"] for r in R], ignore_index=True),
             event_yield=pd.concat([r["yield_"] for r in R], ignore_index=True),
             ecg_state_counts=pd.concat([r["ecg_state_counts"] for r in R], ignore_index=True),
             fullscan_coverage=pd.DataFrame([dict(dataset=k[0], patient=k[1], n_fs_windows=r["n_fs_windows"],
                                                  n_fs_in_cgm_grid_range=r["n_fs_in_grid_range"], n_fs_matched=r["n_fs_matched"],
                                                  n_fs_hrv_outside_cgm_grid=r["n_fs_hrv_outside_cgm"]) for k, r in res.items()]))
    cgm_sum = pd.read_csv(UNIT4 / "cgm_summary.csv", dtype={"patient": str})
    ecg_sum = pd.read_csv(UNIT4 / "ecg_summary.csv", dtype={"patient": str})
    inv = pd.read_csv(FULLSUM_INV, dtype={"patient": str})
    T["alignment"] = alignment_table(fs[fs.set_index(["dataset", "patient"]).index.isin(list(res))], cgm_sum, ecg_sum, inv, CLOCK_WIN_DF)
    checks = validate(res, T)
    T["checks"] = checks
    T["patient_main"] = patient_main(T)
    T["dataset_main"] = dataset_main(T)
    out.mkdir(parents=True)
    for name, df in T.items():
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    info = dict(tag=args.tag, patients=[f"{a}/{b}" for a, b in patients], n_failed=len(fails), failures=fails,
                seconds=round(time.time() - t0, 1), main_condition=MAIN, report_persist_min=MAIN_N, fullscan_info=fs_info,
                checks_pass=int(checks["ok"].sum()), checks_total=len(checks), python=platform.python_version(),
                pandas=pd.__version__, numpy=np.__version__,
                inputs=[str(x.relative_to(REPO_ROOT)) for x in (FULLSCAN, FULLSUM_INV, UNIT4, ALIGN_V1, PKL_V1, CLOCK_WIN)],
                note="예측 시점 상태는 학습 라벨이 아니다(사건 정의 미확정). 시점별 상태는 저장하지 않고 집계만. 시각 이동 없음.")
    info["figures"] = make_figures(out, T)
    write_report(out, T, info)
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"완료: {len(res)}명, 실패 {len(fails)}건, 대조 {info['checks_pass']}/{info['checks_total']}, {info['seconds']}초 -> {out.relative_to(REPO_ROOT)}")
    return 1 if fails or info["checks_pass"] != info["checks_total"] else 0


def validate(res, T):
    """재현 대조: (1) 사건 수 = 단위 4 events_summary(A_pending·strict7.5) (2) 결과 x 단위 4 ECG 상태 = 단위 4 t_counts
    (3) fullscan 창(겹침 정리 후)이 모두 격자 시점에 대응 (4) ECG 상태 합 = 격자 시점 수. 출력: DataFrame[check, ok, detail]"""
    rows = []
    es = pd.read_csv(UNIT4 / "events_summary.csv", dtype={"patient": str})
    es = es[(es["mode"] == MAIN["mode"]) & (es["gap"] == MAIN["gap"])]
    tc = pd.read_csv(UNIT4 / "t_counts.csv", dtype={"patient": str})
    tc = tc[(tc["mode"] == MAIN["mode"]) & (tc["gap"] == MAIN["gap"]) & (tc["recent_min"] == MAIN["recent"])]
    u4 = tc.groupby(["dataset", "patient", "persist_min", "horizon_min", "outcome", "ecg"])["n"].sum()
    for (ds, p), r in res.items():
        a = r["events"].set_index("persist_min")["n_events"]
        b = es[(es.dataset == ds) & (es.patient == p)].set_index("persist_min")["n_events"]
        rows.append(dict(check=f"{ds}/{p} 사건 수 = 단위 4(N0~15)", ok=bool((a.sort_index() == b.sort_index()).all()), detail=f"{a.tolist()} vs {b.tolist()}"))
        mine = r["check"].groupby(["dataset", "patient", "persist_min", "horizon_min", "outcome", "u4_ecg"])["n"].sum()
        mine.index = mine.index.set_names("ecg", level=5)
        try:
            ref = u4.xs((ds, p), level=[0, 1])
        except KeyError:
            ref = pd.Series(dtype=float)
        mm = mine.xs((ds, p), level=[0, 1])
        d = mm.sub(ref, fill_value=0).abs().sum()
        rows.append(dict(check=f"{ds}/{p} 예측 시점 결과 x ECG 시간 확보 = 단위 4 t_counts", ok=bool(d == 0), detail=f"abs diff {d}"))
        rows.append(dict(check=f"{ds}/{p} CGM 격자 범위 안 fullscan 창은 모두 격자에 대응", ok=r["n_fs_matched"] == r["n_fs_in_grid_range"],
                         detail=f"{r['n_fs_matched']}/{r['n_fs_in_grid_range']} (전체 창 {r['n_fs_windows']}, 범위 밖 HRV 후보 {r['n_fs_hrv_outside_cgm']})"))
        h = r["horizon"]
        tot = h[(h.persist_min == MAIN_N) & (h.horizon_min == 15)]["n"].sum()
        rows.append(dict(check=f"{ds}/{p} ECG 상태 합 = 격자 시점 수", ok=int(tot) == int(r["ecg_state_counts"]["n"].sum()),
                         detail=f"{tot} vs {r['ecg_state_counts']['n'].sum()}"))
    return pd.DataFrame(rows)


def patient_main(T):
    """환자별 핵심 표(지속 15분 주 조건 + 지속 0분 비교): 사건 수, 지평별 양성·음성(ECG 시간 확보/HRV 후보), 유효 사건 수."""
    ev = T["events"].set_index(["dataset", "patient", "persist_min"])
    y = T["event_yield"]
    al = T["alignment"].set_index(["dataset", "patient"])
    rows = []
    for (ds, p), _ in al.iterrows():
        r = dict(dataset=ds, patient=p, align_class=al.loc[(ds, p), "align_class"],
                 ecg_cgm_corecord_h=al.loc[(ds, p), "ecg_cgm_corecord_h"])
        for N in C.PERSIST_MIN:
            r[f"ev_N{N}"] = int(ev.loc[(ds, p, N), "n_events"])
            r[f"ev_N{N}_in_ecg_period"] = int(ev.loc[(ds, p, N), "n_events_in_ecg_period"])
        for N in (MAIN_N, 0):
            for H in C.HORIZONS_MIN:
                s = y[(y.dataset == ds) & (y.patient == p) & (y.persist_min == N) & (y.horizon_min == H)].set_index("ecg")
                sfx = f"N{N}_H{H}"
                r[f"pos_ecg_{sfx}"] = int(s.loc["any_ecg_window", "n_pos_t"])
                r[f"pos_hrv_{sfx}"] = int(s.loc["hrv", "n_pos_t"])
                r[f"evpos_hrv_{sfx}"] = int(s.loc["hrv", "n_events_with_pos"])
                r[f"neg_ecg_{sfx}"] = int(s.loc["any_ecg_window", "n_neg_t"])
                r[f"neg_hrv_{sfx}"] = int(s.loc["hrv", "n_neg_t"])
        rows.append(r)
    return pd.DataFrame(rows)


def dataset_main(T):
    """데이터셋별 합(합산은 데이터셋 안에서만)과 환자 단위 분포(사건 있는 환자 수 등). 지속 N, 지평 H, ECG 단계별."""
    y = T["event_yield"]
    rows = []
    for (ds, N, H, e), g in y.groupby(["dataset", "persist_min", "horizon_min", "ecg"]):
        rows.append(dict(dataset=ds, persist_min=N, horizon_min=H, ecg=e, n_patients=g["patient"].nunique(),
                         n_patients_with_pos=int((g["n_pos_t"] > 0).sum()), n_pos_t=int(g["n_pos_t"].sum()),
                         n_events_with_pos=int(g["n_events_with_pos"].sum()), n_neg_t=int(g["n_neg_t"].sum()),
                         n_neg_t_near_event=int(g["n_neg_t_near_event"].sum()), pos_per_event_max=int(g["pos_per_event_max"].max()),
                         n_pos_clock=int(g["n_pos_clock"].sum()), n_neg_clock=int(g["n_neg_clock"].sum()),
                         pos_share_of_pos_neg=round(g["n_pos_t"].sum() / max(g["n_pos_t"].sum() + g["n_neg_t"].sum(), 1), 4)))
    return pd.DataFrame(rows)


def make_figures(out, T):
    """환자별 지평 30분(N15) 양성 시점: ECG 창 있음 vs HRV 후보, 유효 사건 수 막대. 출력: 그림 경로 목록."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (out / "figures").mkdir()
    pm = T["patient_main"]
    files = []
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    lab = pm["dataset"].str[:1].str.upper() + ":" + pm["patient"]
    x = np.arange(len(pm))
    for ax, (a, b, ttl) in zip(axes, ((f"pos_ecg_N{MAIN_N}_H30", f"pos_hrv_N{MAIN_N}_H30", "positive t (H30, N15): ECG window vs HRV candidate"),
                                      (f"ev_N{MAIN_N}", f"evpos_hrv_N{MAIN_N}_H30", "events (N15) vs events with >=1 HRV-candidate positive (H30)"))):
        ax.bar(x - 0.2, pm[a], 0.4, label=a, color="#9aa7b8")
        ax.bar(x + 0.2, pm[b], 0.4, label=b, color="#2f6db5")
        ax.set_xticks(x, lab, rotation=60, fontsize=8)
        ax.set_yscale("symlog")
        ax.set_title(ttl, fontsize=10)
        ax.legend(fontsize=8)
    fig.tight_layout()
    f = out / "figures" / "patient_pos_events_H30.png"
    fig.savefig(f, dpi=120)
    plt.close(fig)
    files.append(str(f.relative_to(REPO_ROOT)))
    return files


def md(df):
    """DataFrame -> markdown 표(tabulate 없이)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def write_report(out, T, info):
    """report.md: 정렬 분류, 사건 수, 지평별 후보량(ECG 시간 확보/L0/HRV 후보), 데이터셋 합, 대조 결과."""
    al = T["alignment"][["dataset", "patient", "ecg_raw_h", "ecg_cgm_corecord_h", "cgm_days", "cgm_interval_median_min",
                         "cgm_gaps_ge15min", "cgm_exact_dup_removed", "cgm_same_time_conflict_times", "e4_pairs_int_hour_2min",
                         "clock_steps", "clock_step_ecg_windows", "align_class"]]
    pm = T["patient_main"]
    cols = ["dataset", "patient"] + [f"ev_N{N}" for N in C.PERSIST_MIN] + [f"ev_N{MAIN_N}_in_ecg_period"] + \
        [f"{k}_N{MAIN_N}_H{H}" for H in C.HORIZONS_MIN for k in ("pos_hrv", "evpos_hrv", "neg_hrv")]
    dm = T["dataset_main"]
    dmain = dm[dm.persist_min.isin([MAIN_N, 0])].pivot_table(index=["dataset", "persist_min", "horizon_min"], columns="ecg",
                                                              values=["n_pos_t", "n_events_with_pos", "n_neg_t"]).astype(int)
    dmain.columns = [f"{a}|{b}" for a, b in dmain.columns]
    s = [f"# ECG–CGM 정렬·저혈당 사건·지평별 후보량 ({info['tag']})", "",
         "> 잠정 추정. 사건 정의(지속·병합·회복)는 미확정이고 예측 시점 상태는 학습 라벨이 아니다. 시각 이동(오프셋) 없음.",
         f"> 주 조건(단위 4 잠정): {MAIN}, 저혈당 <= 70 mg/dL, 병합 없음. 보고 기본 지속 {MAIN_N}분, 0분 비교.",
         "> ECG: any_ecg_window = fullscan 5분 창 있음(세션 안 완전 포함), l0_pass, hrv = 재시도 K1&K3 pass AND pass(M0). 검출기 일치는 R파 정확도가 아니다.",
         f"> 대조 {info['checks_pass']}/{info['checks_total']} 통과, 실패 환자 {info['n_failed']}건, {info['seconds']}초.", "",
         "## 1. 시각 정렬 근거(환자별)", "", md(al), "",
         "- 분류: confirmed(분 단위 독립 근거) / tz_consistent_minute_unverified / date_consistent_tz_unverified / unalignable. 근거 문장은 alignment.csv `align_basis`.", "",
         "## 2. 환자별 사건 수와 HRV 후보 양성·음성(지속 15분)", "", md(pm[cols]), "",
         "- pos_hrv = 양성 예측 시점 중 입력 창이 HRV 후보, evpos_hrv = 그런 양성 시점이 1개 이상인 사건 수(유효 사건), neg_hrv = 음성 시점 중 HRV 후보.", "",
         "## 3. 데이터셋별 합(지속 15분·0분)", "", md(dmain.reset_index()), "",
         "## 4. 대조", "", md(T["checks"][~T["checks"]["ok"]]) if (~T["checks"]["ok"]).any() else "- 모두 통과", ""]
    (out / "report.md").write_text("\n".join(s), encoding="utf-8")


# ============================================================ 합성 시험
def selftest():
    """합성 자료로 ECG 창 대응·사건 대응·근처 판정·계단 표시를 확인한다. 실패가 있으면 1."""
    fails = []

    def chk(name, cond):
        print(("[OK] " if cond else "[실패] ") + name)
        if not cond:
            fails.append(name)
    base = int(pd.Timestamp("2022-01-01 10:00").value)
    T = base + np.arange(0, 12) * 5 * MIN_NS
    fw = pd.DataFrame({"w0": [T[1] - 5 * MIN_NS, T[2] - 5 * MIN_NS, T[3] - 5 * MIN_NS], "state": ["hrv", "l0_fail", "l0_pass_not_hrv"]})
    st = ecg_state_for(T, fw)
    chk("입력 창 [T-5, T) = 창 시작 T-5", list(st[:5]) == ["no_window", "hrv", "l0_fail", "l0_pass_not_hrv", "no_window"])
    chk("1초 어긋난 창은 대응 안 함", ecg_state_for(np.array([T[1] + 10**9]), fw)[0] == "no_window")
    runs = pd.DataFrame({"onset": [T[6]], "end_time": [T[8]]})
    ne = near_event(T, runs, np.array([True]))
    chk("사건 근처 = [시작-120, 끝+60]", ne.all())
    far = near_event(np.array([T[6] - 121 * MIN_NS, T[8] + 61 * MIN_NS]), runs, np.array([True]))
    chk("사건 근처 경계 밖", not far.any())
    cw = pd.DataFrame({"dataset": ["x"], "patient": ["y"], "start": [pd.Timestamp(T[5])], "end": [pd.Timestamp(T[5] + MIN_NS)]})
    f15 = clock_flags(T, 15, "x", "y", cw)
    chk("계단 표시: 정답 창 (T, T+15]·입력 창 [T-5, T)에 걸침", f15[2] and f15[5] and f15[6] and not f15[1] and not f15[7])
    chk("truthy 1.0/True/true", truthy(pd.Series(["1.0", "True", "true", "0.0", "False", "nan"])).tolist() == [True, True, True, False, False, False])
    # 양성 시점 -> 사건 대응: onset 정렬 배열에서 T 다음 첫 사건
    onc = np.array([T[4] + MIN_NS, T[9]])
    j = np.searchsorted(onc, np.array([T[3], T[4], T[5]]), "right")
    chk("양성 -> 첫 다음 사건", j.tolist() == [0, 0, 1])
    print(f"selftest {('통과' if not fails else '실패')}: {7 - len(fails)}/7")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--patients", default="")
    a = ap.parse_args()
    sys.exit(selftest() if a.cmd == "selftest" else run(a))


if __name__ == "__main__":
    main()
