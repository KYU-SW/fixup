# v2 HRV 특징 추출 1차(2026-11-20 CJ 승인): 기존 fullscan 5분 창의 품질 판정을 그대로 쓰고 특징만 새로 계산한다.
#
# 대상 창(fullscan `ecg_quality_full_20261120_a/windows_all.csv`, 다른 세션 중복 창 dup_other_session 제외 = fullscan 집계 규칙):
#   층 A(주) = hrv_candidate(재시도 K1&K3 pass AND fail_level pass(M0))
#   층 B(탐색) = fail_level pass(M0) 이지만 재시도 K1&K3가 pass 아님(fail·undetermined). 주 학습 데이터에 넣지 않는다.
# 처리(기존 함수 재사용, 기준 변경 없음): 세션 ECG를 한 번 읽고(ecg_quality_pilot.read_session_full) 창마다 앞 20초 맥락
#   (CONTEXT_S)을 붙여 NeuroKit2 기본 정리·검출(detect "neurokit") -> RR(rr_from_peaks와 같은 창 안 끝 RR)
#   -> keep_masks: M0 범위(주), M2 Kubios 탐지 제외(민감도), M3 Kubios 보정(보조, 주 결과에 섞지 않음) -> hrv3(L3 시간)
#   -> 특징: v1 e2_hrv_stats.window_features(남긴 RR, 끝 시각, 이웃 쌍; 보정·보간 없음, 주파수는 실제 RR 시각 Lomb)
# 특징별 계산 가능 판정(기존 L2·L3 기준만, 새 임계값 없음):
#   L2(방법별 제외·보정 비율 <= 5%) 실패면 그 방법의 모든 특징 NaN(l2_excl_gt_5pct)
#   MeanNN·SDNN·LF·HF·LFHF: 남은 NN 시간 >= 240초(L3 MeanNN_ok·SDNN_ok), 아니면 NaN(nn_time_lt_240s)
#   RMSSD·pNN50·SD1·SD2(이웃 쌍 기반): 이웃 쌍 시간 >= 240초(L3 RMSSD_ok), 아니면 NaN(pair_time_lt_240s)
#   그 밖에 v1 함수가 계산 불가로 돌려준 사유(예: band_power_0_or_nan)는 그대로 기록
# 라벨 연결(메모리에서만, 저장 안 함): 사건·시점 분류는 label_yield_compare와 같은 함수(P3 G1 R30 등, N15, B_flag, A_pending, strict7.5),
#   비교 조건 = 병합 없음 + X0, P3 G1 R30 + X30(입력 구간 겹침 제외). H30.
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\features\hrv_features.py selftest
#   .venv\Scripts\python.exe -B scripts\features\hrv_features.py run --tag test_20261120_a --patients d1namo/<환자ID> --max-windows 40 [--no-peaks]
#   .venv\Scripts\python.exe -B scripts\features\hrv_features.py run --tag 20261120_a [--workers 6]
#   출력: data/processed/v2/hrv_features_<tag>/(features.csv.gz 라벨 없음, peaks_nk.npz 재현용 NK 피크),
#         results/v2/hrv_features_<tag>/(집계 CSV, checks.csv, report.md, run_info.json). 폴더가 있으면 중단(덮어쓰기 없음)
# 읽기(읽기만): 원본 ECG CSV, v1 세션 표, fullscan windows_all.csv, 단위 4 CGM 관측, 계단 구간 표, label_yield_20261120_a(대조)
# 저장하지 않음: 예측 시점별 라벨, ECG 본문, 보호 자료

import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import constants_v2 as C  # noqa: E402
import ecg_quality_pilot as Q  # noqa: E402  (함수만 재사용)
import unit4_availability as U  # noqa: E402
import pilot_event_def as P  # noqa: E402
import ecg_cgm_availability as A  # noqa: E402
import label_yield_compare as LY  # noqa: E402
import e2_hrv_stats as E2  # noqa: E402  (v1 특징 함수만 재사용)
import neurokit2 as nk  # noqa: E402

RES = REPO_ROOT / "results" / "v2"
PROC = REPO_ROOT / "data" / "processed" / "v2"
FULLSCAN = RES / "ecg_quality_full_20261120_a" / "windows_all.csv"
LY_RUN = RES / "label_yield_20261120_a"
FS = Q.FS
MIN_NS = U.MIN_NS
METHODS = ("M0_range", "M2_kubios_flag", "M3_kubios_correct")
MSHORT = {"M0_range": "M0", "M2_kubios_flag": "M2", "M3_kubios_correct": "M3"}
FEATS = ("MeanNN", "SDNN", "RMSSD", "pNN50", "SD2", "SD1", "LF", "HF", "LFHF")
MAIN_FEATS = ("MeanNN", "SDNN", "RMSSD", "pNN50", "SD2")
NN_FEATS = ("MeanNN", "SDNN", "LF", "HF", "LFHF")          # L3 남은 NN 시간 조건
PAIR_FEATS = ("RMSSD", "pNN50", "SD1", "SD2")              # L3 이웃 쌍 시간 조건
LINK_CONDS = {"none_X0": ("none", 0), "R30_X30io": ("P3_R30", 30)}
HORIZON = 30
def _lomb_available():
    """nk.hrv_frequency(psd_method="lomb")가 쓰는 astropy LombScargle을 불러올 수 있는지. 출력: (bool, 오류 문자열)."""
    try:
        import astropy.timeseries  # noqa: F401
        return True, ""
    except Exception as e:  # 2026-11-20 확인: Windows 애플리케이션 제어 정책이 astropy cython DLL을 차단
        return False, f"{type(e).__name__}: {str(e)[:200]}"


LOMB_OK, LOMB_ERR = _lomb_available()


class _NoLombNK:
    """Lomb를 쓸 수 없을 때 v1 window_features 안의 nk.hrv_frequency만 NaN을 돌려주게 하는 대리 객체(다른 함수는 neurokit2 그대로).
    LF·HF·LFHF는 사유 'lomb_unavailable'로 기록한다(값을 다른 방법으로 대체하지 않음). v1 파일은 수정하지 않는다."""
    def __getattr__(self, k):
        return getattr(nk, k)

    def hrv_frequency(self, *a, **k):
        return pd.DataFrame({"HRV_LF": [np.nan], "HRV_HF": [np.nan]})


if not LOMB_OK:
    E2._nk = lambda: _NoLombNK()   # 실행 중에만 적용(파일 변경 없음)

WCOLS = ["dataset", "patient", "session", "record", "win", "t_start", "dup_other_session", "context_s", "l0_ok", "fail_level", "l2_n_rr",
         "retry_K1", "retry_K3", "retry_K1K3", "retry_k1_seg_pass", "retry_count_diff_DF", "retry_count_diff_LT", "retry_count_diff_PT",
         "retry_err", "hrv_candidate", "MeanNN_M0", "SDNN_M0", "RMSSD_M0", "nn_time_s_M0", "pair_time_s_M0",
         "excl_M0_range", "excl_M2_kubios_flag", "excl_M3_kubios_correct"]


# ============================================================ 대상 창
def load_targets():
    """fullscan 창에서 층 A·B 대상(다른 세션 중복 창 제외)을 고른다. 출력: (대상 DataFrame, 전체 창 수 정보)."""
    w = pd.read_csv(FULLSCAN, usecols=WCOLS, dtype={"patient": str, "retry_err": str}, low_memory=False)
    w["patient"] = np.where(w["dataset"] == "d1namo", w["patient"].str.zfill(3), w["patient"])
    for c in ("dup_other_session", "l0_ok", "hrv_candidate"):
        w[c] = A.truthy(w[c])
    nd = w[~w["dup_other_session"]].copy()
    pm0 = nd["fail_level"].astype(str) == "pass(M0)"
    nd["tier"] = np.where(nd["hrv_candidate"], "A", np.where(pm0, "B", ""))
    t = nd[nd["tier"] != ""].reset_index(drop=True)
    t["w0"] = pd.to_datetime(t["t_start"]).to_numpy("datetime64[ns]").astype("int64")
    info = dict(n_windows_all=len(w), n_windows_nondup=len(nd), n_tier_A=int((t.tier == "A").sum()), n_tier_B=int((t.tier == "B").sum()),
                n_hrv_candidate_in_dup=int((w["dup_other_session"] & w["hrv_candidate"]).sum()))
    return t, info


# ============================================================ 창 하나의 특징
def rr_parts(pk, ctx_n):
    """창 안에서 끝나는 RR과 끝 피크 위치(keep_masks의 M0·M2 RR과 같은 순서). 출력: (rr ms, 끝 위치)."""
    rr_all = np.diff(pk) * 1000 / FS
    end = pk[1:]
    m = end >= ctx_n
    return rr_all[m], end[m]


def m3_parts(pk, ctx_n):
    """keep_masks M3와 같은 보정 피크(signal_fixpeaks iterative Kubios)로 RR·끝 위치. 피크 5개 미만이면 빈 배열."""
    if len(pk) < 5:
        return np.array([]), np.array([], "int64")
    _, pc = nk.signal_fixpeaks(pk, sampling_rate=FS, iterative=True, method="Kubios")
    pc = np.unique(np.round(np.asarray(pc)).astype("int64"))
    return rr_parts(pc, ctx_n)


def gated_features(rr, end, keep, h, l2_ok):
    """남긴 RR로 v1 window_features를 부르고 L2·L3 조건으로 특징별 사용 가능 여부를 정한다.
    입력: rr(ms, 창 안 전체), end(끝 피크 위치, 샘플), keep(bool), h(hrv3 결과), l2_ok. 출력: (값 dict, 사유 dict, 경고 수, v1 원값 dict)."""
    idx = np.nonzero(keep)[0]
    rrk, tk = rr[idx], end[idx] / FS
    pair = np.diff(idx) == 1 if len(idx) > 1 else np.zeros(0, bool)
    raw, why, nw = E2.window_features(rrk, tk, pair) if len(idx) else ({f: np.nan for f in E2.FEATURES}, {f: "no_rr" for f in E2.FEATURES}, 0)
    raw = dict(raw, LFHF=raw.get("LFHF", np.nan))
    val, rsn = {}, {}
    for f in FEATS:
        if not l2_ok:
            r = "l2_excl_gt_5pct"
        elif f in NN_FEATS and not h["nn_time_s"] >= Q.PILOT_MIN_NN_S:
            r = "nn_time_lt_240s"
        elif f in PAIR_FEATS and not h["pair_time_s"] >= Q.PILOT_MIN_NN_S:
            r = "pair_time_lt_240s"
        elif f in ("LF", "HF", "LFHF") and not LOMB_OK:
            r = "lomb_unavailable"
        else:
            r = why.get(f, "ok")
        rsn[f] = r
        val[f] = float(raw[f]) if r == "ok" and np.isfinite(raw[f]) else np.nan
        if r == "ok" and not np.isfinite(raw[f]):
            rsn[f] = "nonfinite"
    return val, rsn, nw, raw


def window_row(tt, vv, ctx_n):
    """창 하나(맥락 포함 신호): NK 검출 -> M0·M2·M3 -> 특징. 출력: (행 dict, NK 피크 배열, 검사 dict)."""
    out, chk = {}, {}
    pk = Q.detect(vv, "neurokit")
    pw = pk[pk >= ctx_n]
    km = Q.keep_masks(pk, ctx_n) if len(pk) >= 2 else {m: (np.array([]), np.array([], bool), {}) for m in Q.METHODS}
    parts = {"M0_range": rr_parts(pk, ctx_n), "M2_kubios_flag": rr_parts(pk, ctx_n), "M3_kubios_correct": m3_parts(pk, ctx_n)}
    out["n_peaks_nk"] = len(pw)
    for m in METHODS:
        rr, keep, memo = km[m]
        rr2, end = parts[m]
        chk[f"rr_same_{MSHORT[m]}"] = bool(len(rr) == len(rr2) and np.allclose(rr, rr2, rtol=0, atol=1e-9))
        h = Q.hrv3(rr, keep)
        l2 = Q.rr_exclusion_ok(h["n_rr"], h["n_nn"])
        if m == "M3_kubios_correct":
            changed = memo.get("n_peaks_changed", 0) / max(len(pw), 1)
            l2 = l2 and changed <= Q.PILOT_EXCL_MAX
            out["M3_changed_frac"] = changed
        s = MSHORT[m]
        out.update({f"{s}_n_rr": h["n_rr"], f"{s}_n_nn": h["n_nn"], f"{s}_excl_frac": h["excl_frac"], f"{s}_nn_time_s": h["nn_time_s"],
                    f"{s}_pair_time_s": h["pair_time_s"], f"{s}_l2_ok": l2, f"{s}_hrv3_MeanNN": h["MeanNN"], f"{s}_hrv3_SDNN": h["SDNN"],
                    f"{s}_hrv3_RMSSD": h["RMSSD"]})
        if len(rr2) == len(rr):
            val, rsn, nw, raw = gated_features(rr, end, keep, h, l2)
        else:
            val = {f: np.nan for f in FEATS}
            rsn = {f: "rr_mismatch" for f in FEATS}
            nw, raw = 0, {f: np.nan for f in FEATS}
        out.update({f"{s}_{f}": val[f] for f in FEATS})
        out.update({f"{s}_why_{f}": rsn[f] for f in FEATS})
        out[f"{s}_n_warn"] = nw
        # v1 함수 시간 영역 = hrv3(같은 RR·쌍이면 같아야 함)
        chk[f"v1_eq_hrv3_{s}"] = bool(all(_eq(raw[a], h[b]) for a, b in (("MeanNN", "MeanNN"), ("SDNN", "SDNN"), ("RMSSD", "RMSSD"))))
    return out, pk, chk


def _eq(a, b, tol=1e-9):
    a, b = float(a), float(b)
    if np.isnan(a) and np.isnan(b):
        return True
    return bool(np.isclose(a, b, rtol=tol, atol=tol))


# ============================================================ 세션 작업(병렬)
def session_job(job):
    """세션 하나: 원본 ECG를 한 번 읽고 대상 창마다 window_row. 출력: dict(rows, peaks, fails, 검사 집계)."""
    warnings.filterwarnings("ignore")
    ds, p, ses = job["dataset"], job["patient"], job["session"]
    sessions = Q.load_sessions(p, ds)
    sess = sessions[sessions["session"] == ses].iloc[0]
    rows, peaks, fails = [], {}, []
    t0 = time.time()
    try:
        bad = []
        t, v = Q.read_session_full(sess["path"], bad)
    except Exception as e:  # 세션 읽기 실패는 숨기지 않고 대상 창 전부 실패로 남긴다
        return dict(rows=[], peaks={}, fails=[dict(key=k, error=f"read: {type(e).__name__}: {e}") for k in job["keys"]], seconds=0.0)
    mono = bool((np.diff(t) >= 0).all())
    for key, w0n, ctx_ref in zip(job["keys"], job["w0"], job["context_s"]):
        try:
            w0 = pd.Timestamp(int(w0n))
            w1 = w0 + pd.Timedelta(seconds=Q.FULL_WIN_S)
            ctx0 = max(w0 - pd.Timedelta(seconds=Q.CONTEXT_S), sess["first"])
            tt, vv = Q.slice_time(t, v, ctx0.value, w1.value, mono)
            ctx_n = int((tt < w0.value).sum())
            row, pk, chk = window_row(tt, vv, ctx_n)
            row.update(key=key, context_s_now=ctx_n / FS, context_same=bool(abs(ctx_n / FS - float(ctx_ref)) < 1e-9), **chk)
            rows.append(row)
            peaks[key] = np.asarray(pk, dtype="int32")
        except Exception as e:  # 한 창 실패해도 계속(건수·대상 기록)
            fails.append(dict(key=key, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-800:]))
    return dict(rows=rows, peaks=peaks, fails=fails, seconds=round(time.time() - t0, 1), key=f"{ds}/{p}/{ses}")


def make_jobs(tg):
    """세션별 작업 목록. 창 키 = 대상 표 행 번호."""
    jobs = []
    for (ds, p, ses), g in tg.groupby(["dataset", "patient", "session"], sort=True):
        jobs.append(dict(dataset=ds, patient=p, session=ses, keys=g.index.tolist(), w0=g["w0"].tolist(), context_s=g["context_s"].tolist()))
    return jobs


# ============================================================ 라벨 연결(메모리)
def label_link(F, rep_state):
    """H30 비교 조건별로 예측 시점 상태를 메모리에서 만들고 층 A·B 특징 창과 연결해 집계만 돌려준다.
    입력: F(특징 표, 행마다 dataset·patient·w0·tier), rep_state(load_fullscan 상태, 대조용).
    출력: (집계 행 목록, 사유 행 목록, LY 대조 행 목록)."""
    obs_all, _ = P.load_unit4()
    sessions = P.load_sessions()
    win, _ = P.load_clock_windows(LY.CLOCK_TAG)
    agg, why, rep = [], [], []
    for (ds, p), Fp in F.groupby(["dataset", "patient"]):
        obs = obs_all[(obs_all["dataset"] == ds) & (obs_all["patient"] == p)].drop(columns=["dataset", "patient"]).reset_index(drop=True)
        wp = win[(win["dataset"] == ds) & (win["patient"] == p)].reset_index(drop=True)
        cg = P.prepare(obs, LY.MODE, LY.GAP, LY.CLOCK, wp)
        T = U.grid_times(np.unique(obs["time"].to_numpy("datetime64[ns]").astype("int64")))
        fmap = pd.Series(np.arange(len(Fp)), index=Fp["w0"].to_numpy("int64"))
        j = fmap.reindex(T - C.ECG_INPUT_MIN * MIN_NS).to_numpy()
        has = ~np.isnan(j)
        ji = np.where(has, j, 0).astype(int)
        tier = np.where(has, Fp["tier"].to_numpy()[ji], "")
        st = rep_state.get((ds, p), {})
        ly_hrv = np.array([st.get(int(x), "") == "hrv" for x in T - C.ECG_INPUT_MIN * MIN_NS])
        for cname, (cond, X) in LINK_CONDS.items():
            d = P.units_df(P.build_variant(cg, LY.N_PERSIST, LY.CONDS[cond], {}))
            q = d["qual"].to_numpy()
            yes, rec = q == "yes", d["end_status"].to_numpy() == "recovered"
            oy = np.sort(d["onset"].to_numpy("int64")[yes & (d["start_uncertain"].to_numpy() == "")])
            ends = np.sort(d["end_time"].to_numpy("int64")[yes & rec])
            res = U.classify_times(T, cg["pt"], cg["ps"], cg["seg"], d, q, LY.RECENT, HORIZON)
            ex = LY.recovery_mask(T, ends, X, "input_overlap")
            evid = np.searchsorted(oy, T, "right")
            for o in ("positive", "negative"):
                m = (res == o) & ~ex
                rep.append(dict(dataset=ds, patient=p, cond=cname, outcome=o, n_tierA=int((m & (tier == "A")).sum()),
                                n_ly_hrv=int((m & ly_hrv).sum()), n_events_tierA=len(np.unique(evid[m & (tier == "A")])) if o == "positive" else 0))
                for tr in ("A", "B"):
                    mm = m & (tier == tr)
                    r = dict(dataset=ds, patient=p, cond=cname, outcome=o, tier=tr, n_windows=int(mm.sum()),
                             n_events=len(np.unique(evid[mm])) if o == "positive" else np.nan)
                    if o == "positive" and tr == "B":
                        r["n_events_new_vs_A"] = len(np.setdiff1d(np.unique(evid[mm]), np.unique(evid[m & (tier == "A")])))
                        r["n_events_A_or_B"] = len(np.unique(evid[m & np.isin(tier, ["A", "B"])]))
                    sub = Fp.iloc[ji[mm]]
                    for f in FEATS:
                        r[f"valid_M0_{f}"] = int(sub[f"M0_{f}"].notna().sum())
                    r["valid_M0_all_main"] = int(sub[[f"M0_{f}" for f in MAIN_FEATS]].notna().all(axis=1).sum())
                    agg.append(r)
                    for f in FEATS:
                        for k, n in sub[f"M0_why_{f}"].value_counts().items():
                            why.append(dict(dataset=ds, patient=p, cond=cname, outcome=o, tier=tr, feature=f, reason=k, n=int(n)))
    return agg, why, rep


# ============================================================ 집계
def feature_success(F):
    """층·방법·특징별 계산 성공 수(데이터셋·환자). 출력: DataFrame."""
    rows = []
    for (ds, p, tr), g in F.groupby(["dataset", "patient", "tier"]):
        for m in METHODS:
            s = MSHORT[m]
            r = dict(dataset=ds, patient=p, tier=tr, method=s, n_windows=len(g), l2_ok=int(g[f"{s}_l2_ok"].sum()))
            for f in FEATS:
                r[f"ok_{f}"] = int(g[f"{s}_{f}"].notna().sum())
            r["ok_all_main"] = int(g[[f"{s}_{f}" for f in MAIN_FEATS]].notna().all(axis=1).sum())
            rows.append(r)
    return pd.DataFrame(rows)


def feature_reasons(F):
    """층·방법·특징별 실패 사유 수. 출력: DataFrame."""
    rows = []
    for (ds, tr), g in F.groupby(["dataset", "tier"]):
        for m in METHODS:
            s = MSHORT[m]
            for f in FEATS:
                for k, n in g[f"{s}_why_{f}"].value_counts().items():
                    rows.append(dict(dataset=ds, tier=tr, method=s, feature=f, reason=k, n=int(n)))
    return pd.DataFrame(rows)


def method_compare(F):
    """M2/M0, M3/M0 특징 비(두 방법 모두 계산 가능한 창). 환자·층별 중앙값, |비-1| <= 10% 비율. 출력: DataFrame."""
    rows = []
    for (ds, p, tr), g in F.groupby(["dataset", "patient", "tier"]):
        for alt in ("M2", "M3"):
            for f in ("MeanNN", "SDNN", "RMSSD", "pNN50", "SD2", "LF", "HF"):
                a, b = g[f"M0_{f}"].to_numpy(float), g[f"{alt}_{f}"].to_numpy(float)
                ok = np.isfinite(a) & np.isfinite(b) & (a != 0)
                rt = b[ok] / a[ok]
                rows.append(dict(dataset=ds, patient=p, tier=tr, alt=alt, feature=f, n_both=int(ok.sum()),
                                 n_M0_only=int((np.isfinite(a) & ~np.isfinite(b)).sum()),
                                 ratio_med=float(np.median(rt)) if len(rt) else np.nan,
                                 ratio_q1=float(np.quantile(rt, .25)) if len(rt) else np.nan,
                                 ratio_q3=float(np.quantile(rt, .75)) if len(rt) else np.nan,
                                 share_within_10pct=float(np.mean(np.abs(rt - 1) <= 0.10)) if len(rt) else np.nan))
    return pd.DataFrame(rows)


def tierB_causes(F):
    """층 B 창의 K1·K3 상태와 K3 기준(박동 수 차 > 5%)을 넘긴 검출기. 출력: DataFrame(환자별)."""
    B = F[F.tier == "B"]
    rows = []
    for (ds, p), g in B.groupby(["dataset", "patient"]):
        r = dict(dataset=ds, patient=p, n_B=len(g))
        for k in ("retry_K1", "retry_K3"):
            for s in ("pass", "fail", "undetermined"):
                r[f"{k}_{s}"] = int((g[k].astype(str) == s).sum())
        for det in ("DF", "LT", "PT"):
            r[f"k3_over_{det}"] = int((g[f"retry_count_diff_{det}"].astype(float) > Q.L2C_COUNT_DIFF_MAX).sum())
        r["k1_seg_pass_med"] = float(g["retry_k1_seg_pass"].astype(float).median())
        r["retry_err_any"] = int(g["retry_err"].fillna("").astype(str).str.len().gt(0).sum())
        rows.append(r)
    return pd.DataFrame(rows)


# ============================================================ 검사
def checks_for(F, fails, tg, rerun, nk_cmp, rep, full_run):
    rows = []

    def ck(name, target, expected, got):
        rows.append(dict(check=name, target=target, expected=str(expected), got=str(got), ok=bool(expected == got)))
    ck("windows_processed", "all", len(tg), len(F))
    ck("window_failures", "all", 0, len(fails))
    for s, col in (("M0_hrv3_MeanNN", "MeanNN_M0"), ("M0_hrv3_SDNN", "SDNN_M0"), ("M0_hrv3_RMSSD", "RMSSD_M0"),
                   ("M0_nn_time_s", "nn_time_s_M0"), ("M0_pair_time_s", "pair_time_s_M0"), ("M0_excl_frac", "excl_M0_range"),
                   ("M2_excl_frac", "excl_M2_kubios_flag"), ("M3_excl_frac", "excl_M3_kubios_correct")):
        a, b = F[s].to_numpy(float), F[col].to_numpy(float)
        same = np.isclose(a, b, rtol=1e-9, atol=1e-9) | (np.isnan(a) & np.isnan(b))
        ck(f"fullscan_reproduce_{col}", "tier A+B", len(F), int(same.sum()))
    ck("fullscan_reproduce_n_rr", "tier A+B", len(F), int((F["M0_n_rr"].astype(int) == F["l2_n_rr"].astype(int)).sum()))
    ck("context_s_same", "tier A+B", len(F), int(F["context_same"].sum()))
    for s in ("M0", "M2", "M3"):
        ck(f"rr_same_as_keep_masks_{s}", "tier A+B", len(F), int(F[f"rr_same_{s}"].sum()))
        ck(f"v1_window_features_eq_hrv3_{s}", "tier A+B", len(F), int(F[f"v1_eq_hrv3_{s}"].sum()))
    ck("M0_l2_ok_all", "tier A+B(pass(M0))", len(F), int(F["M0_l2_ok"].sum()))
    ck("M0_main_time_features_all_computed", "tier A+B(pass(M0) = L3 통과)", len(F),
       int(F[[f"M0_{f}" for f in ("MeanNN", "SDNN", "RMSSD")]].notna().all(axis=1).sum()))
    ck("rerun_identical", f"{rerun['n']} windows", True, rerun["same"])
    ck("neurokit_hrv_time_compare", f"{nk_cmp['n']} windows(M0 제외 0)", True, nk_cmp["ok"])
    if full_run and rep is not None:
        R = pd.DataFrame(rep)
        ck("tierA_eq_label_yield_hrv(window level)", "all", 0, int((R["n_tierA"] != R["n_ly_hrv"]).sum()))
        yb = pd.read_csv(LY_RUN / "yield_by_condition.csv")
        for cname, (cond, X, xm) in (("none_X0", ("none", 0, "t_only")), ("R30_X30io", ("P3_R30", 30, "input_overlap"))):
            for ds in ("physiocgm", "d1namo"):
                y = yb[(yb.dataset == ds) & (yb.cond == cond) & (yb.horizon_min == 30) & (yb.ecg == "hrv") & (yb.X == X) & (yb.xmode == xm)].iloc[0]
                g = R[(R.dataset == ds) & (R.cond == cname)]
                pos, neg = g[g.outcome == "positive"], g[g.outcome == "negative"]
                ck(f"label_yield_reproduce_{cname}", ds, (int(y.n_pos_t), int(y.n_events), int(y.n_neg_d1prime)),
                   (int(pos.n_tierA.sum()), int(pos.n_events_tierA.sum()), int(neg.n_tierA.sum())))
    return pd.DataFrame(rows)


def nk_compare(F, peaks, n_max=300):
    """M0에서 제외 RR이 0인 층 A 창 일부: 맥락 마지막 피크부터의 피크로 nk.hrv_time·hrv_nonlinear와 비교. 출력: dict."""
    sel = F[(F.tier == "A") & (F["M0_excl_frac"] == 0) & F["M0_pNN50"].notna() & F["M0_SD2"].notna()].head(n_max)
    worst = {}
    for _, r in sel.iterrows():
        pk = peaks[r["key"]].astype("int64")
        ctx_n = int(round(r["context_s_now"] * FS))
        k = np.searchsorted(pk, ctx_n)
        pp = pk[max(k - 1, 0):]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ht = nk.hrv_time(pp, sampling_rate=FS)
            hn = nk.hrv_nonlinear(pp, sampling_rate=FS)
        n_rr = len(pp) - 1
        for f, v in (("MeanNN", ht["HRV_MeanNN"].iloc[0]), ("SDNN", ht["HRV_SDNN"].iloc[0]), ("RMSSD", ht["HRV_RMSSD"].iloc[0]),
                     ("pNN50", ht["HRV_pNN50"].iloc[0]), ("SD1", hn["HRV_SD1"].iloc[0]), ("SD2", hn["HRV_SD2"].iloc[0])):
            ours = float(r[f"M0_{f}"]) * ((n_rr - 1) / n_rr if f == "pNN50" else 1.0)   # pNN50 분모 n-1 -> n 환산
            d = abs(float(v) - ours) / max(abs(ours), 1e-12) if ours != 0 else abs(float(v))
            worst[f] = max(worst.get(f, 0.0), d)
    return dict(n=len(sel), max_rel_diff=worst, ok=bool(len(sel) > 0 and all(v < 1e-6 for v in worst.values())))


# ============================================================ 보고서
def write_report(out, info, ck, fs_, ag, mc, tb, rsn):
    md = U.md_table
    a = ag.groupby(["dataset", "cond", "outcome", "tier"])[["n_windows", "n_events", "valid_M0_all_main"] +
                                                         [f"valid_M0_{f}" for f in FEATS]].sum(min_count=1).reset_index()
    newB = ag[(ag.outcome == "positive") & (ag.tier == "B")].groupby(["dataset", "cond"])[["n_events_new_vs_A", "n_events_A_or_B"]].sum().reset_index()
    pt = ag[(ag.tier == "A")].pivot_table(index=["dataset", "patient"], columns=["cond", "outcome"], values="n_windows", aggfunc="sum")
    pt.columns = [f"{c}_{o}" for c, o in pt.columns]
    pe = ag[(ag.tier == "A") & (ag.outcome == "positive")].pivot_table(index=["dataset", "patient"], columns="cond", values="n_events", aggfunc="sum")
    pe.columns = [f"{c}_events" for c in pe.columns]
    pb = ag[(ag.tier == "B")].pivot_table(index=["dataset", "patient"], columns=["cond", "outcome"], values="n_windows", aggfunc="sum")
    pb.columns = [f"B_{c}_{o}" for c, o in pb.columns]
    ptab = pt.join(pe).join(pb).fillna(0).astype(int).reset_index()
    sd = fs_.groupby(["dataset", "tier", "method"])[["n_windows", "l2_ok", "ok_all_main"] + [f"ok_{f}" for f in FEATS]].sum().reset_index()
    for f in FEATS + ("all_main",):
        sd[f"pct_{f}"] = (100 * sd[f"ok_{f}"] / sd["n_windows"]).round(1)
    sdv = sd[["dataset", "tier", "method", "n_windows", "l2_ok"] + [f"pct_{f}" for f in FEATS + ("all_main",)]]
    rs = rsn[(rsn.method == "M0") & (rsn.reason != "ok")]
    m2 = mc[(mc.feature.isin(["RMSSD", "SDNN", "pNN50", "MeanNN"])) & (mc.n_both > 0)][["dataset", "patient", "tier", "alt", "feature", "n_both",
                                                                                      "n_M0_only", "ratio_med", "share_within_10pct"]]
    m2 = m2.round(3)
    s = [f"# HRV 특징 추출 1차 ({info['tag']})", "",
         "> 탐색적 특징 확보 단계. ECG–CGM 분 단위 동기화 미검증(시각 보정 없음). 품질 기준·사건 정의 변경 없음. 시점별 라벨 저장 없음.",
         "> 층 A = HRV 후보(주), 층 B = pass(M0)이나 K1&K3 미통과(탐색, 주 학습에 넣지 않음). 주 RR = M0(범위), M2 = 민감도, M3 = 보조(주 결과에 섞지 않음).",
         "> 특징 사용 가능 = 기존 L2(제외 <= 5%)·L3(NN 시간 또는 이웃 쌍 시간 >= 240초) + v1 함수 계산 가능. 불가 특징만 NaN + 사유, 창은 유지.",
         f"> 검사 {info['checks_pass']}/{info['checks_total']} 일치, 창 실패 {info['n_window_failures']}건, {info['seconds']}초.", "",
         "## 1. H30 라벨 연결(층별 창 수, M0 특징 사용 가능 수)", "",
         "- n_windows = 예측 시점 = 입력 5분 창 수, n_events = 양성 창이 1개 이상인 독립 사건, valid_M0_all_main = 주요 5개 특징 모두 사용 가능.", "",
         md(a), "", "### 층 B가 더하는 양성 사건", "", md(newB), "",
         "## 2. 환자별 H30 창 수(층 A, 사건 수, 층 B 추가)", "", md(ptab), "",
         "## 3. 특징별 계산 성공률(%, 전체 대상 창)", "", md(sdv), "",
         "## 4. M0 실패 사유(층·특징별)", "", md(rs), "",
         "## 5. RR 처리 비교(M2/M0, M3/M0 비, 환자별)", "", md(m2), "",
         "## 6. 층 B 원인(K1·K3 상태, K3 기준 넘긴 검출기)", "", md(tb), "",
         "## 7. 검사", "", md(ck[~ck.ok]) if (~ck.ok).any() else "- 모두 일치", "", md(ck), ""]
    (out / "report.md").write_text("\n".join(s), encoding="utf-8")


# ============================================================ 실행
def run(args):
    out_r, out_p = RES / f"hrv_features_{args.tag}", PROC / f"hrv_features_{args.tag}"
    for o in (out_r, out_p):
        if o.exists():
            sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {o}")
    t0 = time.time()
    tg, tinfo = load_targets()
    if args.patients:
        want = [tuple(x.split("/")) for x in args.patients.split(",")]
        tg = tg[tg.set_index(["dataset", "patient"]).index.isin(want)]
    if args.max_windows:
        tg = tg.groupby(["dataset", "patient", "tier"], group_keys=False).head(args.max_windows)
    full_run = not args.patients and not args.max_windows
    jobs = make_jobs(tg)
    print(f"대상 창 {len(tg)}(A {int((tg.tier == 'A').sum())}, B {int((tg.tier == 'B').sum())}), 세션 {len(jobs)}, 작업자 {args.workers}", flush=True)
    rows, peaks, fails, secs = [], {}, [], {}
    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            for k, r in enumerate(pool.imap_unordered(session_job, jobs), 1):
                rows += r["rows"]
                peaks.update(r["peaks"])
                fails += r["fails"]
                secs[r.get("key", k)] = r["seconds"]
                print(f"  {k}/{len(jobs)} {r.get('key')} 창 {len(r['rows'])} 실패 {len(r['fails'])} {r['seconds']}초", flush=True)
    else:
        for k, j in enumerate(jobs, 1):
            r = session_job(j)
            rows += r["rows"]
            peaks.update(r["peaks"])
            fails += r["fails"]
            secs[r.get("key", k)] = r["seconds"]
            print(f"  {k}/{len(jobs)} {r.get('key')} 창 {len(r['rows'])} 실패 {len(r['fails'])} {r['seconds']}초", flush=True)
    R = pd.DataFrame(rows).set_index("key").sort_index()
    F = tg.join(R, how="inner")
    F["key"] = F.index
    # 재실행 일치: 첫 세션 작업에서 창 최대 30개를 다시 계산해 모든 값 비교
    j0 = dict(jobs[0], keys=jobs[0]["keys"][:30], w0=jobs[0]["w0"][:30], context_s=jobs[0]["context_s"][:30])
    r2 = pd.DataFrame(session_job(j0)["rows"]).set_index("key").sort_index()
    r1 = R.loc[r2.index, r2.columns]
    same = bool(all(((r1[c] == r2[c]) | (r1[c].isna() & r2[c].isna())).all() for c in r2.columns))
    rerun = dict(n=len(r2), same=same)
    nkc = nk_compare(F, peaks)
    # 라벨 연결(주 상태 대조용 load_fullscan 상태)
    fsl, _ = A.load_fullscan()
    rep_state = {k: dict(zip(g["w0"].to_numpy("int64"), g["state"])) for k, g in fsl.groupby(["dataset", "patient"])}
    agg, why, rep = label_link(F, rep_state)
    ag, wy = pd.DataFrame(agg), pd.DataFrame(why)
    fs_, rsn, mc, tb = feature_success(F), feature_reasons(F), method_compare(F), tierB_causes(F)
    ck = checks_for(F, fails, tg, rerun, nkc, rep, full_run)
    # 저장(라벨 없음): 특징 표 + NK 피크(재현용, 창 시작 기준 맥락 포함 샘플 위치)
    out_r.mkdir(parents=True)
    out_p.mkdir(parents=True)
    keep_cols = ["dataset", "patient", "session", "record", "win", "t_start", "tier", "context_s_now", "n_peaks_nk", "M3_changed_frac"] + \
        [c for c in F.columns if c.startswith(("M0_", "M2_", "M3_")) and "hrv3" not in c and c != "M3_changed_frac"]
    F[keep_cols].to_csv(out_p / "features.csv.gz", index=False, encoding="utf-8")
    peak_bytes = 0
    if not args.no_peaks:
        keys = np.array(sorted(peaks), dtype="int64")
        lens = np.array([len(peaks[k]) for k in keys], dtype="int64")
        allp = np.concatenate([peaks[k] for k in keys]) if len(keys) else np.array([], "int32")
        np.savez_compressed(out_p / "peaks_nk.npz", row=keys, offsets=np.concatenate([[0], np.cumsum(lens)]), peaks=allp,
                            t_start=F.loc[keys, "t_start"].to_numpy(str), dataset=F.loc[keys, "dataset"].to_numpy(str),
                            patient=F.loc[keys, "patient"].to_numpy(str), session=F.loc[keys, "session"].to_numpy(str))
        peak_bytes = (out_p / "peaks_nk.npz").stat().st_size
    for name, df in (("feature_success", fs_), ("feature_reasons", rsn), ("method_compare", mc), ("tierB_causes", tb),
                     ("label_link_h30", ag), ("label_link_reasons", wy), ("label_link_reproduce", pd.DataFrame(rep)), ("checks", ck)):
        df.to_csv(out_r / f"{name}.csv", index=False, encoding="utf-8")
    pd.DataFrame(fails).to_csv(out_r / "window_failures.csv", index=False, encoding="utf-8")
    h = hashlib.sha256((out_p / "features.csv.gz").read_bytes()).hexdigest()
    info = dict(tag=args.tag, patients=args.patients or "all", max_windows=args.max_windows, full_run=full_run, workers=args.workers,
                targets=tinfo, n_targets_run=len(tg), n_jobs=len(jobs), n_window_failures=len(fails), seconds=round(time.time() - t0, 1),
                session_seconds=secs, rerun=rerun, nk_compare=nkc, features_sha256=h,
                features_bytes=(out_p / "features.csv.gz").stat().st_size, peaks_bytes=peak_bytes,
                checks_pass=int(ck.ok.sum()), checks_total=len(ck),
                conditions=dict(detector="neurokit ecg_clean+ecg_peaks", context_s=Q.CONTEXT_S, rr_range_ms=(Q.PILOT_RR_MIN_MS, Q.PILOT_RR_MAX_MS),
                                l2_excl_max=Q.PILOT_EXCL_MAX, l3_min_s=Q.PILOT_MIN_NN_S, nn50_ms=E2.NN50_MS, lf=E2.LF_BAND, hf=E2.HF_BAND,
                                freq="nk.hrv_frequency lomb, interpolation_rate None, normalize False (v1 window_features)",
                                label_conds=LINK_CONDS, horizon=HORIZON),
                versions=dict(python=platform.python_version(), neurokit2=nk.__version__, numpy=np.__version__, pandas=pd.__version__,
                              scipy=__import__("scipy").__version__),
                inputs=[str(x.relative_to(REPO_ROOT)) for x in (FULLSCAN, LY_RUN, P.UNIT4_PROC, U.SESSIONS_DIR)],
                note="탐색적 특징 확보. 품질 기준·사건 정의 변경 없음. 층 B는 주 학습에 넣지 않음. M3는 보조 비교. 시점별 라벨 저장 없음.")
    write_report(out_r, info, ck, fs_, ag, mc, tb, rsn)
    (out_r / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"완료: 창 {len(F)}, 실패 {len(fails)}, 검사 {info['checks_pass']}/{info['checks_total']}, {info['seconds']}초, "
          f"features {info['features_bytes'] / 1e6:.1f}MB, peaks {peak_bytes / 1e6:.1f}MB -> {out_r.relative_to(REPO_ROOT)}")
    if (~ck.ok).any():
        print(ck[~ck.ok].to_string())
    return 1 if fails or not ck.ok.all() else 0


# ============================================================ 합성 시험
def selftest():
    """합성 ECG·RR로 피크->RR 대응, v1 특징 = hrv3·neurokit, 특징별 판정(L2·L3), M3 RR 재현, 결정성을 확인한다."""
    fails = []

    def ok(name, cond):
        print(("[OK] " if cond else "[실패] ") + name)
        if not cond:
            fails.append(name)
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    rr = 800 + rng.normal(0, 40, 400)
    pk = np.concatenate([[1000], 1000 + np.cumsum(np.round(rr / 1000 * FS))]).astype("int64")
    ctx_n = 2000
    r0, e0 = rr_parts(pk, ctx_n)
    rrq, _ = Q.rr_from_peaks(pk, ctx_n)
    ok("rr_parts = rr_from_peaks", np.allclose(r0, rrq))
    km = Q.keep_masks(pk, ctx_n)
    ok("rr_parts = keep_masks M0", np.allclose(km["M0_range"][0], r0))
    r3, _ = m3_parts(pk, ctx_n)
    ok("m3_parts = keep_masks M3", len(r3) == len(km["M3_kubios_correct"][0]) and np.allclose(r3, km["M3_kubios_correct"][0]))
    keep = np.ones(len(r0), bool)
    h = Q.hrv3(r0, keep)
    val, rsn, _, raw = gated_features(r0, e0, keep, h, True)
    ok("v1 MeanNN·SDNN·RMSSD = hrv3", all(_eq(raw[f], h[f]) for f in ("MeanNN", "SDNN", "RMSSD")))
    k = np.searchsorted(pk, ctx_n)
    ht = nk.hrv_time(pk[k - 1:], sampling_rate=FS)
    hn = nk.hrv_nonlinear(pk[k - 1:], sampling_rate=FS)
    # pNN50 분모: v1 = 이웃 차이 수(n-1), neurokit2 = RR 수(n). 분모만 바꿔 대조(정의 차이, 오류 아님)
    ok("v1 = nk.hrv_time(MeanNN·SDNN·RMSSD, pNN50은 분모 n-1 -> n 환산)",
       all(_eq(val[f], ht[f"HRV_{f}"].iloc[0], 1e-6) for f in ("MeanNN", "SDNN", "RMSSD")) and
       _eq(val["pNN50"] * (len(r0) - 1) / len(r0), ht["HRV_pNN50"].iloc[0], 1e-6))
    ok("v1 = nk.hrv_nonlinear(SD1·SD2)", all(_eq(val[f], hn[f"HRV_{f}"].iloc[0], 1e-6) for f in ("SD1", "SD2")))
    freq_ok = all(rsn[f] == "ok" for f in ("LF", "HF", "LFHF")) if LOMB_OK else all(rsn[f] == "lomb_unavailable" for f in ("LF", "HF", "LFHF"))
    ok(f"시간·비선형 특징 사용 가능(300초 이상), 주파수 {'계산' if LOMB_OK else 'lomb_unavailable 표시'}",
       all(rsn[f] == "ok" for f in ("MeanNN", "SDNN", "RMSSD", "pNN50", "SD1", "SD2")) and freq_ok)
    # 짧은 창: NN 시간 < 240초 -> 시간·주파수 NaN, 사유 기록
    sh = np.ones(len(r0), bool)
    sh[200:] = False
    h2 = Q.hrv3(r0, sh)
    v2, w2, _, _ = gated_features(r0, e0, sh, h2, True)
    ok("NN 시간 < 240초 -> MeanNN·LF NaN + 사유", np.isnan(v2["MeanNN"]) and w2["MeanNN"] == "nn_time_lt_240s" and w2["LF"] == "nn_time_lt_240s")
    # 이웃 쌍 끊김: 한 칸씩 건너 남기면 쌍 0 -> RMSSD NaN(pair), MeanNN은 NN 시간 충분하면 계산
    alt = np.ones(len(r0), bool)
    alt[1::3] = False          # 세 개 중 하나를 빼면 이웃 쌍이 줄어든다
    h3 = Q.hrv3(r0, alt)
    v3, w3, _, _ = gated_features(r0, e0, alt, h3, True)
    ok("쌍 시간 판정은 이웃 쌍만(hrv3 pair_time)", (w3["RMSSD"] == "ok") == (h3["pair_time_s"] >= 240))
    v4, w4, _, _ = gated_features(r0, e0, keep, h, False)
    ok("L2 실패 -> 전 특징 NaN + l2 사유", all(np.isnan(v4[f]) and w4[f] == "l2_excl_gt_5pct" for f in FEATS))
    # 합성 ECG 전체 경로 + 결정성
    sig = nk.ecg_simulate(duration=330, sampling_rate=FS, heart_rate=70, random_state=0)
    a1, p1, c1 = window_row(np.arange(len(sig)), sig, 20 * FS)
    a2, p2, c2 = window_row(np.arange(len(sig)), sig, 20 * FS)
    ok("합성 ECG: 같은 입력 재실행 = 같은 결과", np.array_equal(p1, p2) and all(_eq(a1[k], a2[k]) if isinstance(a1[k], float) else a1[k] == a2[k] for k in a1))
    ok("합성 ECG: MeanNN 약 857 ms(70 bpm)", abs(a1["M0_MeanNN"] - 60000 / 70) < 30)
    ok("합성 ECG: 내부 검사 모두 참", all(c1.values()))
    n = 13
    print(f"selftest {('통과' if not fails else '실패')}: {n - len(fails)}/{n}")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description="v2 HRV 특징 추출 1차")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--patients", default="")
    r.add_argument("--max-windows", type=int, default=0, help="환자·층마다 앞에서 N창만(시험용)")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--no-peaks", action="store_true")
    a = ap.parse_args()
    sys.exit(selftest() if a.cmd == "selftest" else run(a))


if __name__ == "__main__":
    main()
