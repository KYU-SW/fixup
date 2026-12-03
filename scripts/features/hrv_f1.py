# v2 F1 HRV 특징 확장(2026-11-26 CJ 승인 범위 = 코드·합성 selftest). 결정 기록: v2/design-notes.md 2026-11-26 "F1·F2 HRV 특징 확장 설계 승인".
#
# 무엇을 하나: D2 공식 동결본(frozen_20261125_c)의 창(층 A·B 전부)·저장 NK 피크로 NeuroKit2 0.2.13 `hrv_time`(25)·`hrv_nonlinear`(60) = F1 85개를 계산한다.
#   - RR = M0 규칙(본체 피크, 창 안에서 끝나는 RR, 300~2000 ms 밖 제외). NK 입력 = {"RRI": 남은 RR ms, "RRI_Time": 끝 피크 시각 초}.
#   - F0(M0 직접 계산)는 바꾸지 않고 비교 검증용으로 읽기만 한다. 라벨·CGM은 읽지 않는다(입력 경로에 없음). 창을 버리지 않는다.
#   - 결측값 대체·정규화·특징 선택은 하지 않는다(모델 단계에서 학습 폴드 안에서만).
# 검증 Y1~Y14(정의는 결정 기록·아래 함수 docstring):
#   Y1 입력 불변 / Y2 행 보존 / Y3 라벨·CGM 미사용 / Y4 RR 수 = F0 / Y5 연속성(제외 RR 경계·내부, 내부 단절, M0 쌍, NK 연속 쌍, NK 결측 판정, 10 ms 허용) /
#   Y6 F0 대조(정의 차이 분류, 상대·절대 오차) / Y7 특징별 결측 사유 / Y8 비정상 수치 / Y9 상수 특징 / Y10 계산 가능률(구간별) /
#   Y11 박동 변화 민감도(사전 규칙) / Y12 재현성 / Y13 F0 기준 모델 입력 보존 / Y14 selftest
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\features\hrv_f1.py selftest
#   .venv\Scripts\python.exe -B scripts\features\hrv_f1.py run --tag test_<환자ID>_d1n<환자ID>_20261126_a --patients physiocgm/<환자ID>,d1namo/<환자ID> --workers 2   (파일럿, 별도 승인)
#   .venv\Scripts\python.exe -B scripts\features\hrv_f1.py run --tag 20261126_a --allow-full --workers 5                                           (전체, 별도 승인)
#   출력: data/processed/v2/features_F1_<tag>/<dataset>/(features_F1.csv.gz, reasons_F1.csv.gz, continuity_F1.csv.gz), manifest.json
#         results/v2/hrv_f1_<tag>/(checks.csv, f0_compare.csv.gz, f0_compare_summary.csv, reason_counts.csv, range_violations.csv,
#         constant_features.csv, success_strata.csv, sensitivity_long.csv.gz, sensitivity_summary.csv, nk_warnings.csv, report.md, run_info.json)
#   출력 폴더가 있으면 중단(덮어쓰기 없음).

import argparse
import hashlib
import json
import platform
import sys
import tempfile
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
# import 단계 경고를 기록해 v1(scripts/analysis/e1_hr.py 등)·v2·라이브러리 출처로 나눈다(v1 코드는 수정하지 않음)
with warnings.catch_warnings(record=True) as _import_w:
    warnings.simplefilter("always")
    import ecg_quality_pilot as Q  # noqa: E402  (M0 범위 상수·keep_masks 대조용)
    import hrv_features as H  # noqa: E402  (rr_parts, gated_features = F0 계산 경로, selftest 합성 F0용)
    import data_freeze as DF  # noqa: E402  (재현 가능한 쓰기·해시·코드 상태)
    import neurokit2 as nk  # noqa: E402
    from neurokit2.hrv.intervals_utils import _intervals_sanitize, _intervals_successive  # noqa: E402  (진단용 비공개 함수, 0.2.13 소스 확인)
IMPORT_WARNINGS = [(w.filename, w.lineno, w.category.__name__, str(w.message)[:120]) for w in _import_w]


V1_SCRIPT_NAMES = ("constants.py", "e1_hr.py", "e1_stats_patient_mean.py", "e2_hrv_stats.py", "web_v2_check.py")   # 원래 v1(scripts/ 바로 아래)이던 파일


def warn_source(filename):
    """경고 출처 분류: v1(V1_SCRIPT_NAMES), v2(그 밖의 scripts/ 하위, F1 포함), library(그 밖)."""
    f = str(filename).replace("\\", "/")
    if "/scripts/" in f:
        if f.rsplit("/", 1)[-1] in V1_SCRIPT_NAMES:
            return "v1"
        return "v2_F1" if f.endswith("hrv_f1.py") else "v2_other"
    return "library"

FS = H.FS
PROC = REPO_ROOT / "data" / "processed" / "v2"
RES = REPO_ROOT / "results" / "v2"
FROZEN = PROC / "frozen_20261125_c"
KEY = list(DF.KEY)
DATASETS = DF.DATASETS
RR_MIN, RR_MAX = Q.PILOT_RR_MIN_MS, Q.PILOT_RR_MAX_MS
NK_TOL_MS = 10          # NK _intervals_successive thresh_unequal 기본값(0.2.13)
TOL_REL, TOL_ABS = 1e-6, 1e-9   # F0 대조 일치: 상대 < 1e-6 또는 절대 < 1e-9(0 근처 값)
SEED = 20261126
NK_VERSION = "0.2.13"
# 설치 NK 0.2.13 실제 출력(합성 RR 호출로 확인, 2026-11-26). 순서 = NK 출력 순서
TIME_FEATS = ["MeanNN", "SDNN", "SDANN1", "SDNNI1", "SDANN2", "SDNNI2", "SDANN5", "SDNNI5", "RMSSD", "SDSD", "CVNN", "CVSD", "MedianNN",
              "MadNN", "MCVNN", "IQRNN", "SDRMSSD", "Prc20NN", "Prc80NN", "pNN50", "pNN20", "MinNN", "MaxNN", "HTI", "TINN"]
_MF = ["Width", "Peak", "Mean", "Max", "Delta", "Asymmetry", "Fluctuation", "Increment"]
NONLIN_FEATS = ["SD1", "SD2", "SD1SD2", "S", "CSI", "CVI", "CSI_Modified", "PIP", "IALS", "PSS", "PAS", "GI", "SI", "AI", "PI", "C1d", "C1a",
                "SD1d", "SD1a", "C2d", "C2a", "SD2d", "SD2a", "Cd", "Ca", "SDNNd", "SDNNa", "DFA_alpha1"] + [f"MFDFA_alpha1_{x}" for x in _MF] + \
               ["DFA_alpha2"] + [f"MFDFA_alpha2_{x}" for x in _MF] + ["ApEn", "SampEn", "ShanEn", "FuzzyEn", "MSEn", "CMSEn", "RCMSEn", "CD",
                                                                       "HFD", "KFD", "LZC"] + [f"Symbolic_EqualProb4_{x}" for x in ("0V", "1V", "2LV", "2UV")]
FREQ_FEATS = ["ULF", "VLF", "LF", "HF", "VHF", "TP", "LFHF", "LFn", "HFn", "LnHF"]   # F2 후보(이 스크립트에서 계산하지 않음)
F1_FEATS = TIME_FEATS + NONLIN_FEATS
assert len(TIME_FEATS) == 25 and len(NONLIN_FEATS) == 60 and len(FREQ_FEATS) == 10
PFX = "NK_"
# 연속성 처리 분류(NK 0.2.13 소스): 연속 쌍만 쓰는 특징 / 남은 RR 전체 / 남은 RR을 이어 붙여 쓰는 특징
SUCCESSIVE_FEATS = {"RMSSD", "SDSD", "CVSD", "SDRMSSD", "pNN50", "pNN20", "SD1", "SD2", "SD1SD2", "S", "CSI", "CVI", "CSI_Modified",
                    "PIP", "IALS", "PSS", "PAS", "GI", "SI", "AI", "PI", "C1d", "C1a", "SD1d", "SD1a", "C2d", "C2a", "SD2d", "SD2a",
                    "Cd", "Ca", "SDNNd", "SDNNa"}
DFA_FEATS = {f for f in NONLIN_FEATS if "DFA" in f}
SDANN_FEATS = {f for f in TIME_FEATS if f.startswith(("SDANN", "SDNNI"))}
OVERLAP = ("MeanNN", "SDNN", "RMSSD", "pNN50", "SD1", "SD2")   # F0와 같은 이름(F0 = M0_<이름>)
REASONS = ("ok", "no_rr_lt3", "nk_error_time", "nk_error_nonlinear", "nonfinite", "sdann_windows_lt3", "sdann_kept_rr_span_lt3", "dfa_rr_lt12", "nk_not_returned", "nk_nan")
Y6_CLASSES = ("match", "def_diff_denominator", "def_diff_continuity_10ms", "not_comparable_f0_gated", "not_comparable_nk_nan", "unexplained")
SENS_N = 20             # Y11: 환자 x 층마다 표본 창 수(부족하면 전부)
SENS_KINDS = ("remove", "add", "shift")
REPRO_N = 30            # Y12: 병렬 결과를 직렬로 다시 계산해 비교할 창 수
INPUT_FILES = ["physiocgm/windows.csv.gz", "d1namo/windows.csv.gz", "physiocgm/features_F0.csv.gz", "d1namo/features_F0.csv.gz",
               "peaks_nk.npz", "manifest.json"]   # 읽는 파일 전부(라벨 파일은 열지도 해시하지도 않음)
# 라벨·CGM 열 판정: 열 이름을 "_"로 나눈 토큰 기준(why_ 의 "y_", physiocgm 의 "cgm" 같은 부분 문자열 오탐 방지)
LABEL_TOKENS = {"y", "label", "labels", "event", "events", "onset", "state", "horizon", "rec", "cgm", "glucose", "mgdl", "n0", "d2"}


def label_like(col):
    """라벨·CGM 유래 열 이름인지(토큰 기준). 키 열과 why_<특징> 열의 특징 이름 토큰은 F1 특징 이름과 겹치지 않게 확인."""
    toks = set(col.lower().split("_"))
    return bool(toks & LABEL_TOKENS)


# ============================================================ 창 하나: M0 RR -> NK 입력 -> 연속성 진단
def m0_rr(pk, ctx_n):
    """M0 규칙 RR. 입력: 피크(창 시작 기준 맥락 포함 샘플 위치), 맥락 샘플 수. 출력: (rr ms 창 안 전체, 끝 피크 위치, keep bool)."""
    rr, end = H.rr_parts(np.asarray(pk, "int64"), ctx_n)
    keep = (rr >= RR_MIN) & (rr <= RR_MAX)
    return rr, end, keep


def nk_input(rr, end, keep):
    """NK 입력 dict(RRI ms, RRI_Time 초). 시간 단위 휴리스틱 개입을 막기 위해 초 단위임을 확인한다(ms 넘기면 오류)."""
    idx = np.nonzero(keep)[0]
    rrk, tk = rr[idx].astype(float), end[idx].astype(float) / FS
    if len(tk) > 1 and not (np.all(np.diff(tk) > 0) and np.median(np.diff(tk)) < 3.0):
        raise ValueError("RRI_Time은 초 단위 증가 배열이어야 한다(ms 의심)")
    return rrk, tk, idx


def check_seconds(tk):
    """selftest용: RRI_Time이 ms로 들어오면 오류."""
    if len(tk) > 1 and np.median(np.diff(tk)) >= 3.0:
        raise ValueError("RRI_Time ms 의심")
    return True


def continuity(rr, keep, rrk, tk, idx):
    """Y5 연속성 분류. 출력: dict(창 열) + 기대 NK 연속 마스크.
    제외 RR을 창 앞 경계·끝 경계·내부로 나누고, 남은 RR의 이웃 사이 내부 단절마다 사이 제외 RR 합을 구한다.
    M0 쌍 = 원래 RR 인덱스가 이어진 이웃. 기대 NK 연속 = M0 쌍 또는 사이 제외 RR 합 <= 10 ms(NK 시간 차 허용, v63 사례)."""
    n_rr, n_nn = len(rr), len(idx)
    n_excl = n_rr - n_nn
    if n_nn:
        e_start, e_end = int(idx[0]), int(n_rr - 1 - idx[-1])
    else:
        e_start, e_end = n_excl, 0
    gaps = np.diff(idx) if n_nn > 1 else np.zeros(0, "int64")
    m0_pair = gaps == 1
    excl_sum = np.array([rr[idx[j] + 1: idx[j + 1]].sum() for j in range(len(gaps))]) if len(gaps) else np.zeros(0)
    brk = ~m0_pair
    le10 = brk & (excl_sum <= NK_TOL_MS + 1e-6)
    exp_mask = m0_pair | le10
    # NK 내부 판정(진단용 비공개 함수): 시간 단위 변환 개입 여부, 연속 마스크, 결측 판정
    if n_nn >= 2:
        rr_o, t_o, miss = _intervals_sanitize(rrk.copy(), intervals_time=tk.copy())
        t_changed = bool(len(t_o) != len(tk) or not np.allclose(t_o, tk, rtol=0, atol=1e-9))
        nk_mask = np.asarray(_intervals_successive(rr_o, intervals_time=t_o), bool)
    else:
        miss, t_changed, nk_mask = False, False, np.zeros(0, bool)
    uniform = bool(n_nn > 1 and len(np.unique(np.round(np.diff(tk), 3))) == 1)
    exp_missing = bool(len(exp_mask) and (not exp_mask.all()) and exp_mask.any() and not uniform)
    same = len(nk_mask) == len(exp_mask)
    row = dict(n_rr=n_rr, n_nn=n_nn, n_excl=n_excl, n_excl_edge_start=e_start, n_excl_edge_end=e_end, n_excl_internal=n_excl - e_start - e_end,
               n_internal_breaks=int(brk.sum()), n_breaks_le10ms=int(le10.sum()), m0_n_pairs=int(m0_pair.sum()), nk_n_successive=int(nk_mask.sum()),
               n_pair_nk_only=int((nk_mask & ~m0_pair).sum()) if same else -1, n_pair_m0_only=int((m0_pair & ~nk_mask).sum()) if same else -1,
               nk_mask_eq_expected=bool(same and np.array_equal(nk_mask, exp_mask)), nk_missing_flag=bool(miss), nk_missing_expected=exp_missing,
               nk_no_successive=bool(n_nn >= 2 and not exp_mask.any()), nk_time_unit_changed=t_changed)
    return row, exp_mask, m0_pair


def nk_def_values(rrk, mask):
    """Y6 기대값: NK 0.2.13 정의(연속 마스크 mask, pNN50 분모 = 연속 차이 수 + 1, 분산 ddof 1)로 겹치는 6개를 NumPy로 계산."""
    out = dict(MeanNN=np.nanmean(rrk) if len(rrk) else np.nan, SDNN=np.nanstd(rrk, ddof=1) if len(rrk) > 1 else np.nan)
    if len(rrk) > 1 and mask.any():
        d = np.diff(rrk)[mask]
        rn, rp = rrk[:-1][mask], rrk[1:][mask]
        out["RMSSD"] = float(np.sqrt(np.mean(d ** 2)))
        out["pNN50"] = float(np.sum(np.abs(d) > 50) / (len(d) + 1) * 100)
        out["SD1"] = float(np.std((rn - rp) / np.sqrt(2), ddof=1)) if len(d) > 1 else np.nan
        out["SD2"] = float(np.std((rn + rp) / np.sqrt(2), ddof=1)) if len(d) > 1 else np.nan
    else:
        out.update(RMSSD=np.nan, pNN50=np.nan, SD1=np.nan, SD2=np.nan)
    return out


def sdann_nwin(rrk, tk, window_min):
    """NK _sdann의 창 개수 규칙(0.2.13): round(((tk-tk0)*1000 + rr0)[-1] / (window_min*60000))."""
    if not len(rrk):
        return 0
    c = (tk - tk[0]) * 1000 + rrk[0]
    return int(np.round(c[-1] / (window_min * 60 * 1000)))


def sdann_nwin_kept(rrk, window_min):
    """NK _sdann가 실제로 쓰는 구간 수(0.2.13, hrv_time은 rri_time 없이 호출): 남은 RR 누적합 길이 기준.
    제외 RR 시간은 길이에서 빠지므로 실제 시각 길이(sdann_nwin)보다 작거나 같다."""
    if not len(rrk):
        return 0
    return int(np.round(np.sum(rrk) / (window_min * 60 * 1000)))


class NKColumnMismatch(Exception):
    """설치 NK 출력 열이 기록된 95개와 다르면 중단."""


def nk_call(rrk, tk):
    """NK hrv_time·hrv_nonlinear 호출(경고 포착). 출력: (값 dict 85, 오류 dict, 경고 메시지 목록, NK가 내지 않은 특징 집합).
    NK 0.2.13은 RR < 12이면 MFDFA 16개 열을 내지 않는다(selftest 확인) -> 빠진 열은 NaN + 사유. 기록에 없는 열이 생기면 중단."""
    d = {"RRI": rrk, "RRI_Time": tk}
    vals, err, msgs, absent = {}, {}, [], set()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        np.random.seed(0)   # NK 내부 무작위 사용에 대비해 고정(재현성)
        for name, fn, feats in (("time", nk.hrv_time, TIME_FEATS), ("nonlinear", nk.hrv_nonlinear, NONLIN_FEATS)):
            try:
                o = fn(d)
                cols = [c[4:] for c in o.columns]
                extra = [c for c in cols if c not in feats]
                if extra or [c for c in feats if c in cols] != cols:
                    raise NKColumnMismatch(f"NK 출력 열이 기록과 다름: {name} 추가 {extra[:5]}")
                for f in feats:
                    if f in cols:
                        vals[f] = float(o[f"HRV_{f}"].iloc[0])
                    else:
                        vals[f] = np.nan
                        absent.add(f)
            except NKColumnMismatch:
                raise
            except Exception as e:
                err[name] = f"{type(e).__name__}: {str(e)[:100]}"
                for f in feats:
                    vals[f] = np.nan
    msgs = [str(w.message)[:100] for w in wl]
    return vals, err, msgs, absent


def reasons_for(vals, err, rrk, tk, absent=frozenset()):
    """특징별 결측 사유(Y7). inf는 NaN으로 바꾸고 nonfinite로 기록. 출력: (값 dict, 사유 dict)."""
    v, r = {}, {}
    nwin = {w: sdann_nwin(rrk, tk, w) for w in (1, 2, 5)}
    nkept = {w: sdann_nwin_kept(rrk, w) for w in (1, 2, 5)}
    for f in F1_FEATS:
        x = vals[f]
        grp = "time" if f in TIME_FEATS else "nonlinear"
        if grp in err:
            v[f], r[f] = np.nan, f"nk_error_{grp}"
        elif np.isfinite(x):
            v[f], r[f] = x, "ok"
        elif np.isinf(x):
            v[f], r[f] = np.nan, "nonfinite"
        elif f in SDANN_FEATS and nwin[int(f[-1])] < 3:
            # 창 실제 시각 길이로도 구간이 3개 미만(구조적: 5분 창의 5분 구간, 300초 미만 본체의 2분 구간)
            v[f], r[f] = np.nan, "sdann_windows_lt3"
        elif f in SDANN_FEATS and nkept[int(f[-1])] < 3:
            # 실제 시각으로는 3개 이상이지만 NK가 남은 RR 누적합으로 길이를 재므로 제외 RR 시간만큼 줄어 3개 미만
            v[f], r[f] = np.nan, "sdann_kept_rr_span_lt3"
        elif f in DFA_FEATS and len(rrk) < 12:
            v[f], r[f] = np.nan, "dfa_rr_lt12"
        elif f in absent:
            v[f], r[f] = np.nan, "nk_not_returned"
        else:
            v[f], r[f] = np.nan, "nk_nan"
    return v, r


def window_f1(pk, ctx_n):
    """창 하나의 F1. 출력: dict(values, reasons, cont, nkdef, warn_missing, n_warn_other, msgs)."""
    rr, end, keep = m0_rr(pk, ctx_n)
    rrk, tk, idx = nk_input(rr, end, keep)
    cont, exp_mask, _ = continuity(rr, keep, rrk, tk, idx)
    if len(rrk) < 3:
        v = {f: np.nan for f in F1_FEATS}
        r = {f: "no_rr_lt3" for f in F1_FEATS}
        msgs = []
    else:
        vals, err, msgs, absent = nk_call(rrk, tk)
        v, r = reasons_for(vals, err, rrk, tk, absent)
    wm = sum("Missing interbeat" in m for m in msgs)
    return dict(values=v, reasons=r, cont=cont, nkdef=nk_def_values(rrk, exp_mask), warn_missing=bool(wm), n_warn_other=len(msgs) - wm,
                msgs=sorted(set(msgs)))


# ============================================================ Y6 F0 대조
def close(a, b):
    return bool(np.isfinite(a) and np.isfinite(b) and (abs(a - b) < TOL_ABS or abs(a - b) / max(abs(b), 1e-300) < TOL_REL))


def classify_f0(f, nk_v, f0_v, nkdef_v, n_breaks_le10ms):
    """Y6 분류. match / def_diff_denominator(pNN50, 연속 쌍 같음) / def_diff_continuity_10ms(10 ms 허용으로 NK 연속 쌍이 M0보다 많음) /
    not_comparable_f0_gated(F0 NaN = M0 게이트) / not_comparable_nk_nan / unexplained(NK 정의 기대값으로도 설명 안 됨 = 오류)."""
    if not np.isfinite(f0_v):
        return "not_comparable_f0_gated"
    if not np.isfinite(nk_v):
        return "not_comparable_nk_nan"
    if close(nk_v, f0_v):
        return "match"
    if close(nk_v, nkdef_v):
        if n_breaks_le10ms > 0 and f in ("RMSSD", "pNN50", "SD1", "SD2"):
            return "def_diff_continuity_10ms"
        if f == "pNN50":
            return "def_diff_denominator"
    return "unexplained"


# ============================================================ Y11 박동 변화
def perturb(pk, ctx_n, kind, rng):
    """박동 변화(사전 규칙). 본체 피크(>= ctx_n) 중 첫·마지막을 뺀 위치에서 rng로 하나 고른다.
    remove = 그 피크 삭제, add = 그 피크와 다음 피크의 중간(정수 반올림)에 피크 추가(간격 >= 2샘플), shift = 그 피크 +1샘플(4 ms, 다음 피크와 겹치면 건너뜀).
    출력: (새 피크 배열 또는 None, 고른 피크 인덱스)."""
    pk = np.asarray(pk, "int64")
    body = np.nonzero(pk >= ctx_n)[0]
    cand = body[1:-1] if len(body) >= 3 else np.zeros(0, "int64")
    if not len(cand):
        return None, -1
    j = int(cand[rng.integers(len(cand))])
    if kind == "remove":
        return np.delete(pk, j), j
    if kind == "add":
        a, b = pk[j], pk[j + 1]
        if b - a < 2:
            return None, j
        return np.insert(pk, j + 1, int(np.round((a + b) / 2))), j
    if kind == "shift":
        if pk[j] + 1 >= pk[j + 1]:
            return None, j
        q = pk.copy()
        q[j] += 1
        return q, j
    raise ValueError(kind)


def change_rows(key, kind, pos, base, new):
    """특징별 변화량: 절대 = new - base, 상대 = 절대 / |base|(|base| <= 1e-12이면 NaN). 전이 = both_ok / ok_to_nan / nan_to_ok / both_nan."""
    rows = []
    for f in F1_FEATS:
        b, n = base[f], new[f]
        fb, fn = np.isfinite(b), np.isfinite(n)
        tr = "both_ok" if fb and fn else ("ok_to_nan" if fb else ("nan_to_ok" if fn else "both_nan"))
        a = n - b if fb and fn else np.nan
        rel = a / abs(b) if fb and fn and abs(b) > 1e-12 else np.nan
        rows.append(dict(**key, kind=kind, pos=pos, feature=f, base=b, new=n, abs_change=a, rel_change=rel, transition=tr))
    return rows


def sens_sample(W, n=SENS_N):
    """Y11 표본: (dataset, patient, tier)마다 키 순서로 정렬한 창에서 rng([SEED, crc32(그룹)])로 n개 비복원 추출(부족하면 전부). 라벨 미사용."""
    out = []
    for g, d in W.sort_values(KEY, kind="stable").groupby(["dataset", "patient", "tier"], sort=True):
        rng = np.random.default_rng([SEED, zlib.crc32("|".join(g).encode())])
        k = min(n, len(d))
        out.append(d.iloc[np.sort(rng.choice(len(d), size=k, replace=False))])
    return pd.concat(out, ignore_index=True) if out else W.iloc[:0]


def win_rng(key):
    return np.random.default_rng([SEED, zlib.crc32("|".join(str(key[k]) for k in KEY).encode())])


# ============================================================ 환자 단위 작업(병렬)
def perturb_record(key, kind, pos, pk, q, ctx, res_base, res_new):
    """변형 유효성·M0 적용 결과 한 행. valid_structure = 피크 수 변화(remove -1, add +1, shift 0·한 위치 +1샘플)가 규칙대로인지,
    pos_interior = 고른 위치가 본체 첫·마지막 피크 사이인지."""
    pk = np.asarray(pk)
    body = np.nonzero(pk >= ctx)[0]
    row = dict(**key, kind=kind, pos=pos, skipped=q is None, n_peaks_base=len(pk), n_peaks_new=len(q) if q is not None else -1,
               n_rr_base=res_base["cont"]["n_rr"], n_nn_base=res_base["cont"]["n_nn"], n_excl_base=res_base["cont"]["n_excl"])
    if q is None:
        row.update(valid_structure=True, pos_interior=bool(pos < 0 or body[0] < pos < body[-1]), n_rr_new=-1, n_nn_new=-1, n_excl_new=-1,
                   n_breaks_new=-1)
        return row
    if kind == "remove":
        vs = len(q) == len(pk) - 1 and np.array_equal(np.delete(pk, pos), q)
    elif kind == "add":
        vs = len(q) == len(pk) + 1 and pk[pos] < q[pos + 1] < pk[pos + 1] and np.array_equal(np.delete(q, pos + 1), pk)
    else:
        dif = np.nonzero(q != pk)[0]
        vs = len(q) == len(pk) and len(dif) == 1 and dif[0] == pos and q[pos] == pk[pos] + 1
    row.update(valid_structure=bool(vs), pos_interior=bool(body[0] < pos < body[-1]), n_rr_new=res_new["cont"]["n_rr"],
               n_nn_new=res_new["cont"]["n_nn"], n_excl_new=res_new["cont"]["n_excl"], n_breaks_new=res_new["cont"]["n_internal_breaks"])
    return row


def patient_task(args):
    """환자 하나의 창들(피크 배열 포함)을 계산한다. 입력: (keys 목록, 피크 목록, ctx_n 목록, 민감도 대상 여부 목록).
    출력: [(키, 결과, 민감도 변화 행, 변형 기록 행)]."""
    keys, peaks, ctxs, sens = args
    out = []
    for key, pk, ctx, s in zip(keys, peaks, ctxs, sens):
        res = window_f1(pk, ctx)
        srows, prows = [], []
        if s:
            rng = win_rng(key)
            for kind in SENS_KINDS:
                q, pos = perturb(pk, ctx, kind, rng)
                if q is None:
                    srows.append(dict(**key, kind=kind, pos=pos, feature="", base=np.nan, new=np.nan, abs_change=np.nan, rel_change=np.nan,
                                      transition="skipped"))
                    prows.append(perturb_record(key, kind, pos, pk, None, ctx, res, None))
                    continue
                rn = window_f1(q, ctx)
                srows += change_rows(key, kind, pos, res["values"], rn["values"])
                prows.append(perturb_record(key, kind, pos, pk, q, ctx, res, rn))
        out.append((key, res, srows, prows))
    return out


# ============================================================ 표 만들기·검사
def frames(results, W):
    """결과 -> 특징·사유·연속성·F0 대조 표(키 정렬)."""
    feat, rsn, cont, nkd, sens, prs, msgs = [], [], [], [], [], [], {}
    for key, res, srows, prows in results:
        prs += prows
        feat.append({**key, **{PFX + f: res["values"][f] for f in F1_FEATS}})
        rsn.append({**key, **{"why_" + f: res["reasons"][f] for f in F1_FEATS}})
        cont.append({**key, **res["cont"], "nk_warn_missing": res["warn_missing"], "nk_n_warn_other": res["n_warn_other"]})
        nkd.append({**key, **{"nkdef_" + f: res["nkdef"][f] for f in OVERLAP}})
        sens += srows
        for m in res["msgs"]:
            msgs[m] = msgs.get(m, 0) + 1
    base = W[KEY + ["t_start", "tier"]]
    srt = lambda d: d.sort_values(KEY, kind="stable").reset_index(drop=True)  # noqa: E731
    Fe = srt(base.merge(pd.DataFrame(feat), on=KEY, how="left"))
    Rs = srt(base.merge(pd.DataFrame(rsn), on=KEY, how="left"))
    Ct = srt(base.merge(pd.DataFrame(cont), on=KEY, how="left"))
    Nd = srt(pd.DataFrame(nkd))
    S = pd.DataFrame(sens)
    return Fe, Rs, Ct, Nd, S, pd.DataFrame(sorted(msgs.items()), columns=["message", "n_windows"]), pd.DataFrame(prs)


CONT_KEYS = ["n_rr", "n_nn", "n_excl", "n_excl_edge_start", "n_excl_edge_end", "n_excl_internal", "n_internal_breaks", "n_breaks_le10ms",
             "m0_n_pairs", "nk_n_successive", "n_pair_nk_only", "n_pair_m0_only", "nk_mask_eq_expected", "nk_missing_flag", "nk_missing_expected",
             "nk_no_successive", "nk_time_unit_changed"]
WIN_READ_COLS = KEY + ["t_start", "tier", "context_s_now", "n_peaks_nk", "peaks_row"]


def expected_schemas():
    """Y3 허용 출력 스키마(열 이름·순서)."""
    base = KEY + ["t_start", "tier"]
    return {"features_F1": base + [PFX + f for f in F1_FEATS], "reasons_F1": base + ["why_" + f for f in F1_FEATS],
            "continuity_F1": base + CONT_KEYS + ["nk_warn_missing", "nk_n_warn_other"]}


def schema_mismatch(name, df):
    """Y3: 출력 표 열이 허용 스키마와 정확히 같은지. 출력: 차이 설명 문자열(같으면 '')."""
    exp = expected_schemas()[name]
    got = list(df.columns)
    if got == exp:
        return ""
    return f"추가 {[c for c in got if c not in exp][:5]} 누락 {[c for c in exp if c not in got][:5]} 순서 {'다름' if set(got) == set(exp) else '-'}"


def f0_compare(Fe, Ct, Nd, F0):
    """Y6: 창 x 겹치는 6개 특징의 F0·NK·NK 정의 기대값, 절대·상대 오차, 분류."""
    m = Fe[KEY + ["tier"] + [PFX + f for f in OVERLAP]].merge(F0[KEY + [f"M0_{f}" for f in OVERLAP] + [f"M0_why_{f}" for f in OVERLAP]],
                                                             on=KEY, how="left").merge(Nd, on=KEY).merge(Ct[KEY + ["n_breaks_le10ms"]], on=KEY)
    rows = []
    for r in m.itertuples(index=False):
        rd = r._asdict()
        for f in OVERLAP:
            nk_v, f0_v, nd_v = rd[PFX + f], rd[f"M0_{f}"], rd[f"nkdef_{f}"]
            a = abs(nk_v - f0_v) if np.isfinite(nk_v) and np.isfinite(f0_v) else np.nan
            rows.append(dict(**{k: rd[k] for k in KEY}, tier=rd["tier"], feature=f, f0=f0_v, f0_why=rd[f"M0_why_{f}"], nk=nk_v, nk_def=nd_v,
                             abs_diff=a, rel_diff=a / max(abs(f0_v), 1e-300) if np.isfinite(a) else np.nan,
                             cls=classify_f0(f, nk_v, f0_v, nd_v, rd["n_breaks_le10ms"])))
    return pd.DataFrame(rows)


RANGE_01 = ["PIP", "IALS", "PSS", "PAS", "C1d", "C1a", "C2d", "C2a", "Cd", "Ca"] + [f"Symbolic_EqualProb4_{x}" for x in ("0V", "1V", "2LV", "2UV")]
RANGE_PCT = ["pNN50", "pNN20", "GI", "PI"]
NONNEG = ["SDNN", "SDANN1", "SDNNI1", "SDANN2", "SDNNI2", "SDANN5", "SDNNI5", "RMSSD", "SDSD", "CVNN", "CVSD", "MadNN", "MCVNN", "IQRNN",
          "SDRMSSD", "HTI", "TINN", "SD1", "SD2", "SD1SD2", "S", "SD1d", "SD1a", "SD2d", "SD2a", "SDNNd", "SDNNa", "ApEn", "SampEn", "ShanEn",
          "FuzzyEn", "LZC"]


def range_violations(Fe):
    """Y8 정의 범위 검사(보고). 출력: DataFrame[dataset, rule, n_checked, n_violation]."""
    rows = []
    for ds, D in Fe.groupby("dataset"):
        g = lambda f: D[PFX + f]  # noqa: E731
        rules = [(f"[0,1] {f}", g(f), (g(f) < -1e-12) | (g(f) > 1 + 1e-12)) for f in RANGE_01] + \
                [(f"[0,100] {f}", g(f), (g(f) < -1e-9) | (g(f) > 100 + 1e-9)) for f in RANGE_PCT] + \
                [(f">=0 {f}", g(f), g(f) < -1e-12) for f in NONNEG]
        o = [("MinNN<=Prc20NN", "MinNN", "Prc20NN"), ("Prc20NN<=MedianNN", "Prc20NN", "MedianNN"), ("MedianNN<=Prc80NN", "MedianNN", "Prc80NN"),
             ("Prc80NN<=MaxNN", "Prc80NN", "MaxNN"), ("MinNN<=MeanNN", "MinNN", "MeanNN"), ("MeanNN<=MaxNN", "MeanNN", "MaxNN")]
        rules += [(n, g(a) + g(b), g(a) > g(b) + 1e-9) for n, a, b in o]
        rules += [("MinNN>=300", g("MinNN"), g("MinNN") < RR_MIN - 1e-9), ("MaxNN<=2000", g("MaxNN"), g("MaxNN") > RR_MAX + 1e-9)]
        for a, b in (("C1d", "C1a"), ("C2d", "C2a"), ("Cd", "Ca")):
            s = g(a) + g(b)
            rules.append((f"{a}+{b}=1", s, (s - 1).abs() > 1e-6))
        s = sum(g(f"Symbolic_EqualProb4_{x}") for x in ("0V", "1V", "2LV", "2UV"))
        rules.append(("Symbolic sum=1", s, (s - 1).abs() > 1e-6))
        for name, val, bad in rules:
            fin = np.isfinite(val)
            rows.append(dict(dataset=ds, rule=name, n_checked=int(fin.sum()), n_violation=int((bad & fin).sum())))
    return pd.DataFrame(rows)


def constant_features(Fe):
    """Y9: 데이터셋 x 층별로 유한값이 없거나(전부 NaN) 유한값 종류가 1개인 특징(보고만)."""
    rows = []
    for (ds, t), D in Fe.groupby(["dataset", "tier"]):
        for f in F1_FEATS:
            x = D[PFX + f].to_numpy(float)
            fin = x[np.isfinite(x)]
            nu = len(np.unique(fin))
            if nu <= 1:
                rows.append(dict(dataset=ds, tier=t, feature=f, n_windows=len(x), n_finite=len(fin), n_unique=nu,
                                 kind="all_nan" if not len(fin) else "single_value", value=float(fin[0]) if len(fin) else np.nan))
    return pd.DataFrame(rows, columns=["dataset", "tier", "feature", "n_windows", "n_finite", "n_unique", "kind", "value"])


def nn_bin(n):
    return pd.cut(n, [-1, 2, 199, 299, 399, 10**9], labels=["<3", "3-199", "200-299", "300-399", ">=400"]).astype(str)


def excl_bin(fr):
    return pd.cut(fr, [-1, 0, 0.01, 0.05, 1.01], labels=["0", "(0,1%]", "(1,5%]", ">5%"]).astype(str)


def success_strata(Fe, Ct):
    """Y10: 특징별 계산 가능률(데이터셋 x 층 x 환자, RR 수 구간, 제외 RR 비율 구간). 보고만."""
    D = Fe.merge(Ct[KEY + ["n_rr", "n_nn"]], on=KEY)
    D["nn_bin"] = nn_bin(D["n_nn"])
    D["excl_bin"] = excl_bin(np.where(D["n_rr"] > 0, 1 - D["n_nn"] / D["n_rr"].clip(lower=1), 0))
    rows = []
    for by in (["dataset", "tier"], ["dataset", "tier", "patient"], ["dataset", "tier", "nn_bin"], ["dataset", "tier", "excl_bin"]):
        for g, d in D.groupby(by):
            g = g if isinstance(g, tuple) else (g,)
            base = dict(zip(by, g))
            for f in F1_FEATS:
                rows.append(dict(stratum="x".join(by), **{k: base.get(k, "") for k in ("dataset", "tier", "patient", "nn_bin", "excl_bin")},
                                 feature=f, n_windows=len(d), n_ok=int(np.isfinite(d[PFX + f]).sum()),
                                 rate=round(float(np.isfinite(d[PFX + f]).mean()), 6)))
    return pd.DataFrame(rows)


def sens_summary(S, Ct):
    """Y11 요약: 특징 x 변형 x 데이터셋 x 층 x RR 수 구간별 전이 수와 |상대 변화| 분위수(50·90·99·최대). 보고만."""
    if not len(S):
        return pd.DataFrame()
    S = S[S.transition != "skipped"].merge(Ct[KEY + ["tier", "n_nn"]], on=KEY, how="left")
    S["nn_bin"] = nn_bin(S["n_nn"])
    rows = []
    for g, d in S.groupby(["feature", "kind", "dataset", "tier", "nn_bin"]):
        ar = d["rel_change"].abs().dropna()
        rows.append(dict(zip(["feature", "kind", "dataset", "tier", "nn_bin"], g), n=len(d), n_both_ok=int((d.transition == "both_ok").sum()),
                         n_ok_to_nan=int((d.transition == "ok_to_nan").sum()), n_nan_to_ok=int((d.transition == "nan_to_ok").sum()),
                         abs_rel_p50=ar.quantile(0.5) if len(ar) else np.nan, abs_rel_p90=ar.quantile(0.9) if len(ar) else np.nan,
                         abs_rel_p99=ar.quantile(0.99) if len(ar) else np.nan, abs_rel_max=ar.max() if len(ar) else np.nan))
    return pd.DataFrame(rows)


def reason_counts(Rs):
    """Y7 특징별 결측 사유 수(데이터셋 x 층 x 특징 x 사유)."""
    L = Rs.melt(id_vars=["dataset", "tier"], value_vars=["why_" + f for f in F1_FEATS], var_name="feature", value_name="reason")
    L["feature"] = L["feature"].str[4:]
    return L.groupby(["dataset", "tier", "feature", "reason"]).size().rename("n").reset_index()


def y7_consistency(Fe, Rs):
    """Y7: NaN <=> 사유 != ok(특징별), 사유가 정한 목록 안. 출력: (불일치 셀 수, 목록 밖 사유 수)."""
    bad, unk = 0, 0
    for f in F1_FEATS:
        isnan = ~np.isfinite(Fe[PFX + f].to_numpy(float))
        why = Rs["why_" + f].to_numpy(str)
        bad += int(np.sum(isnan != (why != "ok")))
        unk += int(np.sum(~np.isin(why, REASONS)))
    return bad, unk


# ============================================================ 실행
def load(frozen, patients):
    """동결본에서 창(층 A·B 전부)·F0·피크를 읽는다(읽기만). 라벨 파일은 열지 않는다."""
    W, F0 = [], []
    for ds in DATASETS:
        w = pd.read_csv(frozen / ds / "windows.csv.gz", usecols=WIN_READ_COLS,
                        dtype={"patient": str, "session": str, "record": str}, float_precision="round_trip")
        f = pd.read_csv(frozen / ds / "features_F0.csv.gz", dtype={"patient": str, "session": str, "record": str}, float_precision="round_trip")
        W.append(w)
        F0.append(f)
    W, F0 = pd.concat(W, ignore_index=True), pd.concat(F0, ignore_index=True)
    if patients:
        keep = W[["dataset", "patient"]].apply(tuple, axis=1).isin(patients)
        W = W[keep].reset_index(drop=True)
    z = np.load(frozen / "peaks_nk.npz", allow_pickle=False)
    return W, F0, z["offsets"], z["peaks"]


def tasks_for(W, off, pk, sens_keys):
    out = []
    for (ds, p), d in W.sort_values(KEY, kind="stable").groupby(["dataset", "patient"], sort=True):
        keys = [dict(zip(KEY, k)) for k in d[KEY].itertuples(index=False, name=None)]
        peaks = [pk[off[r]:off[r + 1]].astype("int64") for r in d["peaks_row"]]
        ctxs = [int(round(c * FS)) for c in d["context_s_now"]]
        sens = [tuple(k.values()) in sens_keys for k in keys]
        out.append((keys, peaks, ctxs, sens))
    return out


def run(args):
    """실행 중 Python 경고(NK 창별 경고는 nk_call 안에서 따로 기록)를 기록해 출처별로 저장한다."""
    with warnings.catch_warnings(record=True) as run_w:
        warnings.simplefilter("default")
        return _run(args, run_w)


def _run(args, run_w):
    frozen = Path(args.frozen)
    out_p, out_r = Path(args.out_proc) / f"features_F1_{args.tag}", Path(args.out_res) / f"hrv_f1_{args.tag}"
    for o in (out_p, out_r):
        if o.exists():
            sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {o}")
    if args.patients:
        patients = [tuple(x.split("/")) for x in args.patients.split(",")]
    elif args.allow_full:
        patients = None
    else:
        sys.exit("[중단] --patients를 주거나 전체면 --allow-full을 붙인다")
    t0 = time.time()
    inputs = [frozen / f for f in INPUT_FILES]
    in_hash0 = {p.relative_to(frozen).as_posix(): DF.sha256_file(p) for p in inputs}
    W, F0, off, pk = load(frozen, patients)
    S0 = sens_sample(W, args.sens_n)
    sens_keys = set(S0[KEY].itertuples(index=False, name=None))
    tasks = tasks_for(W, off, pk, sens_keys)
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            parts = list(ex.map(patient_task, tasks))
    else:
        parts = [patient_task(t) for t in tasks]
    results = [x for part in parts for x in part]
    Fe, Rs, Ct, Nd, S, Msg, Pr = frames(results, W)
    # Y12: 시드 고정 무작위 REPRO_N창을 이 프로세스에서 다시 계산해 행 문자열 비교
    rng = np.random.default_rng(SEED)
    sub = W.sort_values(KEY, kind="stable").reset_index(drop=True)
    sub = sub.iloc[np.sort(rng.choice(len(sub), size=min(args.repro_n, len(sub)), replace=False))]
    rep = [x for t in tasks_for(sub, off, pk, set()) for x in patient_task(t)]
    Fe2 = frames(rep, sub)[0]  # 변형 기록 등 나머지 반환값은 쓰지 않음
    a = DF.csv_bytes(Fe.merge(Fe2[KEY], on=KEY))
    b = DF.csv_bytes(Fe2)
    ck = []

    def add(ds, name, exp, got, kind="stop"):
        ck.append(dict(dataset=ds, check=name, expected=exp, got=got, kind=kind, ok=(str(exp) == str(got)) if kind == "stop" else True))
    add("all", "Y12_repro_subset_rows_equal", True, a == b)
    F0s = pd.read_csv(frozen / "physiocgm" / "features_F0.csv.gz", nrows=0).columns
    man = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    files = {}
    for ds in DATASETS:
        if ds not in set(W.dataset):
            continue
        Wd, Fd, Rd, Cd = (X[X.dataset == ds].reset_index(drop=True) for X in (W.sort_values(KEY, kind="stable"), Fe, Rs, Ct))
        F0d = F0[F0.dataset == ds]
        add(ds, "Y2_rows_eq_windows", len(Wd), len(Fd))
        add(ds, "Y2_keys_eq_windows_order", True, bool((Fd[KEY].astype(str).to_numpy() == Wd[KEY].astype(str).to_numpy()).all()))
        add(ds, "Y2_tier_counts", str(Wd.tier.value_counts().sort_index().to_dict()), str(Fd.tier.value_counts().sort_index().to_dict()))
        add(ds, "Y3_no_label_cgm_cols", "[]", str([c for c in list(Fd.columns) + list(Rd.columns) + list(Cd.columns)
                                                   if label_like(c) and c not in KEY]))
        add(ds, "Y3_no_F0_cols_in_F1", "[]", str([c for c in Fd.columns if c.startswith("M0_")]))
        for nm, X in (("features_F1", Fd), ("reasons_F1", Rd), ("continuity_F1", Cd)):
            add(ds, f"Y3_schema_{nm}", "", schema_mismatch(nm, X))
        j = Cd.merge(F0d[KEY + ["M0_n_rr", "M0_n_nn"]], on=KEY, how="left")
        add(ds, "Y4_n_rr_eq_F0(mismatch)", 0, int((j.n_rr != j.M0_n_rr).sum()))
        add(ds, "Y4_n_nn_eq_F0(mismatch)", 0, int((j.n_nn != j.M0_n_nn).sum()))
        add(ds, "Y5_nk_mask_eq_expected(mismatch)", 0, int((~Cd.nk_mask_eq_expected).sum()))
        add(ds, "Y5_nk_missing_eq_expected(mismatch)", 0, int((Cd.nk_missing_flag != Cd.nk_missing_expected).sum()))
        add(ds, "Y5_nk_time_unit_changed", 0, int(Cd.nk_time_unit_changed.sum()))
        add(ds, "Y5_edge_internal_sum_eq_excl(mismatch)", 0, int((Cd.n_excl_edge_start + Cd.n_excl_edge_end + Cd.n_excl_internal != Cd.n_excl).sum()))
        for c in ("n_excl", "n_excl_internal", "n_internal_breaks", "n_breaks_le10ms", "nk_no_successive", "nk_missing_flag", "nk_warn_missing"):
            add(ds, f"Y5_report_windows_with_{c}", "report", int((Cd[c] > 0).sum()), kind="report")
        add(ds, "Y5_report_pairs_nk_only", "report", int(Cd.n_pair_nk_only.clip(lower=0).sum()), kind="report")
        bad, unk = y7_consistency(Fd, Rd)
        add(ds, "Y7_nan_eq_reason_not_ok(mismatch cells)", 0, bad)
        add(ds, "Y7_reason_in_allowed_set(unknown cells)", 0, unk)
        add(ds, "Y7_sdann_nk_nan(unexplained cells)", 0, int(sum((Rd["why_" + f] == "nk_nan").sum() for f in sorted(SDANN_FEATS))))
        n_inf = int(sum(np.isinf(Fd[PFX + f].to_numpy(float)).sum() for f in F1_FEATS))
        add(ds, "Y8_inf_stored", 0, n_inf)
        add(ds, "Y13_F0_hash_eq_frozen_manifest", man["outputs"][f"{ds}/features_F0.csv.gz"]["sha256"],
            DF.sha256_file(frozen / ds / "features_F0.csv.gz"))
        files[f"{ds}/features_F1.csv.gz"] = DF.gzip_bytes(DF.csv_bytes(Fd))
        files[f"{ds}/reasons_F1.csv.gz"] = DF.gzip_bytes(DF.csv_bytes(Rd))
        files[f"{ds}/continuity_F1.csv.gz"] = DF.gzip_bytes(DF.csv_bytes(Cd))
    add("all", "Y13_F0_columns_unchanged", "M0_MeanNN,M0_SDNN,M0_RMSSD,M0_pNN50,M0_SD2 present",
        "M0_MeanNN,M0_SDNN,M0_RMSSD,M0_pNN50,M0_SD2 present" if all(f"M0_{f}" in F0s for f in ("MeanNN", "SDNN", "RMSSD", "pNN50", "SD2")) else "missing")
    add("all", "Y3_inputs_eq_allowed_list", str(sorted(INPUT_FILES)), str(sorted(in_hash0)))
    add("all", "Y3_windows_read_cols_allowed", str(WIN_READ_COLS), str(list(W.columns)))
    add("all", "Y3_inputs_exclude_labels", "[]", str([k for k in in_hash0 if any(s in Path(k).name.lower() for s in ("label", "event", "cgm_obs"))]))
    C6 = f0_compare(Fe, Ct, Nd, F0)
    c6s = C6.groupby(["dataset", "feature", "cls"]).agg(n=("cls", "size"), max_abs=("abs_diff", "max"), max_rel=("rel_diff", "max")).reset_index()
    for ds in sorted(set(C6.dataset)):
        add(ds, "Y6_unexplained", 0, int((C6[C6.dataset == ds].cls == "unexplained").sum()))
    RV = range_violations(Fe)
    add("all", "Y8_report_range_violations", "report", int(RV.n_violation.sum()), kind="report")
    CF = constant_features(Fe)
    add("all", "Y9_report_constant_features", "report", len(CF), kind="report")
    SS = success_strata(Fe, Ct)
    SM = sens_summary(S, Ct)
    if len(Pr):
        add("all", "Y11_perturb_valid_structure(invalid)", 0, int((~Pr.valid_structure.astype(bool)).sum()))
        add("all", "Y11_perturb_pos_interior(invalid)", 0, int((~Pr.pos_interior.astype(bool)).sum()))
        nsk = Pr[~Pr.skipped.astype(bool)]
        exp_rr = {"remove": -1, "add": 1, "shift": 0}
        add("all", "Y11_report_rr_count_change_eq_peak_change", "report",
            f"{int(sum((r.n_rr_new - r.n_rr_base) == exp_rr[r.kind] for r in nsk.itertuples()))}/{len(nsk)}", kind="report")
        add("all", "Y11_report_perturb_skipped", "report", int(Pr.skipped.astype(bool).sum()), kind="report")
    add("all", "Y11_report_sens_windows", "report", int(S0.shape[0]), kind="report")
    add("all", "Y11_report_sens_skipped", "report", int((S.transition == "skipped").sum()) if len(S) else 0, kind="report")
    out_p.mkdir(parents=True)
    for ds in DATASETS:
        if any(k.startswith(ds + "/") for k in files):
            (out_p / ds).mkdir()
    out_hash = {rel: DF.write_bytes(out_p / rel, b_) for rel, b_ in files.items()}
    in_hash1 = {p.relative_to(frozen).as_posix(): DF.sha256_file(p) for p in inputs}
    for k in in_hash0:
        add("all", f"Y1_input_unchanged:{k}", in_hash0[k], in_hash1[k])
    manifest = dict(tag=args.tag, frozen=str(frozen.relative_to(REPO_ROOT)) if frozen.is_relative_to(REPO_ROOT) else str(frozen),
                    frozen_hashes=in_hash0, outputs={k: dict(sha256=v) for k, v in sorted(out_hash.items())}, nk_version=nk.__version__,
                    features=dict(time=TIME_FEATS, nonlinear=NONLIN_FEATS, f2_candidates_not_computed=FREQ_FEATS), prefix=PFX,
                    rr_rule=f"M0: 본체 피크, 창 안에서 끝나는 RR, {RR_MIN}~{RR_MAX} ms 밖 제외; NK 입력 RRI ms + RRI_Time 초",
                    nk_calls="hrv_time({'RRI','RRI_Time'}), hrv_nonlinear(같은 입력), 기본 파라미터", reasons=REASONS, seed=SEED,
                    sens=dict(n_per_patient_tier=args.sens_n, kinds=SENS_KINDS), code=DF.code_state(["scripts/features/hrv_f1.py", "scripts/features/hrv_features.py",
                                                                                                         "scripts/preprocessing/ecg_quality_pilot.py", "scripts/preprocessing/data_freeze.py"]),
                    versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, neurokit2=nk.__version__))
    (out_p / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True, default=str), encoding="utf-8")
    out_r.mkdir(parents=True)
    ckd = pd.DataFrame(ck)
    ckd.to_csv(out_r / "checks.csv", index=False, encoding="utf-8")
    (out_r / "f0_compare.csv.gz").write_bytes(DF.gzip_bytes(DF.csv_bytes(C6)))
    c6s.to_csv(out_r / "f0_compare_summary.csv", index=False, encoding="utf-8")
    reason_counts(Rs).to_csv(out_r / "reason_counts.csv", index=False, encoding="utf-8")
    RV.to_csv(out_r / "range_violations.csv", index=False, encoding="utf-8")
    CF.to_csv(out_r / "constant_features.csv", index=False, encoding="utf-8")
    SS.to_csv(out_r / "success_strata.csv", index=False, encoding="utf-8")
    (out_r / "sensitivity_long.csv.gz").write_bytes(DF.gzip_bytes(DF.csv_bytes(S)))
    Pr.to_csv(out_r / "sensitivity_perturb.csv", index=False, encoding="utf-8")
    pw = pd.DataFrame([dict(phase="import", file=f, line=ln, category=c, message=m, source=warn_source(f)) for f, ln, c, m in IMPORT_WARNINGS] +
                      [dict(phase="run", file=w_.filename, line=w_.lineno, category=w_.category.__name__, message=str(w_.message)[:120],
                            source=warn_source(w_.filename)) for w_ in run_w],
                      columns=["phase", "file", "line", "category", "message", "source"])
    pw = pw.groupby(["phase", "source", "category", "file", "line", "message"]).size().rename("n").reset_index()
    pw.to_csv(out_r / "py_warnings.csv", index=False, encoding="utf-8")
    SM.to_csv(out_r / "sensitivity_summary.csv", index=False, encoding="utf-8")
    Msg.to_csv(out_r / "nk_warnings.csv", index=False, encoding="utf-8")
    stop = ckd[ckd.kind == "stop"]
    info = dict(tag=args.tag, seconds=round(time.time() - t0, 1), n_windows=len(W), workers=args.workers, n_sens_windows=int(S0.shape[0]),
                py_warnings_by_source=pw.groupby("source").n.sum().to_dict() if len(pw) else {}, checks_stop_pass=int(stop.ok.sum()),
                checks_stop_total=len(stop), created_utc=pd.Timestamp.now(tz="UTC").isoformat())
    (out_r / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_r / "report.md").write_text(f"# F1 HRV 특징({args.tag})\n\n- 중단 검사 {info['checks_stop_pass']}/{info['checks_stop_total']}, "
                                     f"{info['seconds']}초, 창 {len(W)}\n\n" + DF.md_table(ckd) + "\n", encoding="utf-8")
    print(f"완료: 창 {len(W)}, 중단 검사 {info['checks_stop_pass']}/{info['checks_stop_total']}, {info['seconds']}초 -> {out_p}")
    if (~stop.ok).any():
        print(stop[~stop.ok].to_string())
        return 1
    return 0


# ============================================================ selftest(합성, 임시 폴더만)
def synth_peaks(n_body_s=300, ctx_s=20, rr_ms=800, seed=1, amp=40):
    """합성 피크: 맥락 ctx_s초 + 본체 n_body_s초, RR = rr_ms + 사인(0.25 Hz 성분) + 잡음. 4 ms 격자."""
    rng = np.random.default_rng(seed)
    t, out, k = 0, [], 0
    while t < (n_body_s + ctx_s) * FS:
        out.append(t)
        rr = rr_ms + amp * np.sin(2 * np.pi * 0.25 * k * rr_ms / 1000) + rng.normal(0, 15)
        t += int(round(rr / 1000 * FS))
        k += 1
    return np.array(out, "int64"), ctx_s * FS


def selftest():
    fails, n = [], [0]

    def ok(name, cond):
        n[0] += 1
        print(("[OK] " if cond else "[실패] ") + name)
        if not cond:
            fails.append(name)
    warnings.simplefilter("ignore", category=RuntimeWarning)
    pk, ctx = synth_peaks()
    # (1) NK 실제 출력 열
    rr, end, keep = m0_rr(pk, ctx)
    rrk, tk, idx = nk_input(rr, end, keep)
    ht, hn, hf = nk.hrv_time({"RRI": rrk, "RRI_Time": tk}), nk.hrv_nonlinear({"RRI": rrk, "RRI_Time": tk}), nk.hrv_frequency({"RRI": rrk, "RRI_Time": tk})
    ok("NK 0.2.13 실제 출력 = 시간 25·비선형 60·주파수 10(열 이름·순서)", nk.__version__ == NK_VERSION and [c[4:] for c in ht.columns] == TIME_FEATS
       and [c[4:] for c in hn.columns] == NONLIN_FEATS and [c[4:] for c in hf.columns] == FREQ_FEATS)
    # (2) M0 RR = 기존 keep_masks M0
    rq, kq, _ = Q.keep_masks(pk, ctx)["M0_range"]
    ok("M0 RR·keep = ecg_quality_pilot.keep_masks M0", np.allclose(rq, rr) and np.array_equal(kq, keep))
    # (3) 손계산 대조(제외 없음): MeanNN·SDNN·RMSSD·SDSD·pNN50(NK 분모)·SD1·SD2
    res = window_f1(pk, ctx)
    d = np.diff(rrk)
    hand = dict(MeanNN=rrk.mean(), SDNN=rrk.std(ddof=1), RMSSD=np.sqrt(np.mean(d ** 2)), SDSD=d.std(ddof=1),
                pNN50=np.sum(np.abs(d) > 50) / (len(d) + 1) * 100, SD1=np.std((rrk[:-1] - rrk[1:]) / np.sqrt(2), ddof=1),
                SD2=np.std((rrk[:-1] + rrk[1:]) / np.sqrt(2), ddof=1), MinNN=rrk.min(), MaxNN=rrk.max(), MedianNN=np.median(rrk))
    ok("손계산 = NK(MeanNN·SDNN·RMSSD·SDSD·pNN50·SD1·SD2·Min·Max·Median, 분산 ddof 1)", all(close(res["values"][f], v) for f, v in hand.items()))
    ok("제외 없음: 연속성 M0 쌍 = NK 연속 = 기대, NK 결측 False", res["cont"]["n_excl"] == 0 and res["cont"]["nk_mask_eq_expected"]
       and not res["cont"]["nk_missing_flag"] and res["cont"]["m0_n_pairs"] == res["cont"]["nk_n_successive"] == len(rrk) - 1)
    nw = {w: sdann_nwin(rrk, tk, w) for w in (1, 2, 5)}
    ok("SDANN·SDNNI 사유 = NK 창 개수 규칙(round(길이/구간) >= 3): 300.2초 창 -> 1·2분 계산, 5분 NaN", nw == {1: 5, 2: 3, 5: 1}
       and all(res["reasons"][f"{a}{w}"] == ("ok" if nw[w] >= 3 else "sdann_windows_lt3") for a in ("SDANN", "SDNNI") for w in (1, 2, 5)))
    p300 = pk[pk <= ctx + 300 * FS - 300]
    rr3, _, _ = m0_rr(p300, ctx)
    r300 = window_f1(p300, ctx)
    ok("경계 사례: 본체 300초 미만 창 -> 2분 구간 round(<2.5) = 2 -> SDANN2 NaN(sdann_windows_lt3)",
       r300["reasons"]["SDANN2"] == "sdann_windows_lt3" and np.isnan(r300["values"]["SDANN2"]))
    mid = int(np.searchsorted(pk, ctx + 150 * FS))
    pg = np.delete(pk, [mid, mid + 1, mid + 2])          # 본체 중간 피크 3개 삭제 -> 약 3200 ms RR 1개 제외
    rg = window_f1(pg, ctx)
    rrg, eg, kg = m0_rr(pg, ctx)
    rkg, tkg, _ = nk_input(rrg, eg, kg)
    ok("SDANN2 남은 RR 누적합 사례: 실제 시각 구간 3·누적합 구간 2 -> sdann_kept_rr_span_lt3, NK 값 NaN",
       sdann_nwin(rkg, tkg, 2) == 3 and sdann_nwin_kept(rkg, 2) == 2 and rg["reasons"]["SDANN2"] == "sdann_kept_rr_span_lt3"
       and rg["reasons"]["SDNNI2"] == "sdann_kept_rr_span_lt3" and np.isnan(rg["values"]["SDANN2"]) and rg["cont"]["n_excl_internal"] == 1)

    # (4) 결측 구간 주입: 내부 긴 RR(피크 하나 삭제 -> 약 1600 ms, 범위 안이므로 연속을 깨려면 2개 삭제 -> 약 2400 ms > 2000)
    body = np.nonzero(pk >= ctx)[0]
    j = body[150]
    p_long = np.delete(pk, [j, j + 1])
    r_long = window_f1(p_long, ctx)
    c = r_long["cont"]
    ok("내부 긴 제외 RR: 내부 1·단절 1·10 ms 이하 0, NK 연속 = M0 쌍 = 기대, NK 결측 True", c["n_excl_internal"] == 1 and c["n_internal_breaks"] == 1
       and c["n_breaks_le10ms"] == 0 and c["nk_mask_eq_expected"] and c["n_pair_nk_only"] == 0 and c["nk_missing_flag"] and c["nk_missing_expected"])
    # 짧은 제외 RR(4 ms, 중복 피크) -> M0 단절, NK는 10 ms 허용으로 연결
    p_dup = np.sort(np.append(pk, pk[j] + 1))
    r_dup = window_f1(p_dup, ctx)
    c = r_dup["cont"]
    ok("짧은 제외 RR 4 ms: 내부 단절 1·10 ms 이하 1, NK만 연속 쌍 1, 기대 마스크 일치, NK 결측 False", c["n_internal_breaks"] == 1
       and c["n_breaks_le10ms"] == 1 and c["n_pair_nk_only"] == 1 and c["nk_mask_eq_expected"] and not c["nk_missing_flag"] and not c["nk_missing_expected"])
    # 12 ms 제외(3샘플) -> 허용 밖, NK도 단절
    p_12 = np.sort(np.append(pk, pk[j] + 3))
    c = window_f1(p_12, ctx)["cont"]
    ok("짧은 제외 RR 12 ms: 10 ms 허용 밖 -> NK도 단절(기대 마스크 일치)", c["n_breaks_le10ms"] == 0 and c["n_pair_nk_only"] == 0 and c["nk_mask_eq_expected"])
    # 창 앞 경계 제외: 마지막 맥락 피크 2개 삭제 -> 첫 RR(맥락->본체) > 2000 ms / 끝 경계 제외: 마지막 피크 뒤 1샘플 피크 -> 마지막 RR 4 ms
    p_edge = edge_peaks(pk, ctx)
    c = window_f1(p_edge, ctx)["cont"]
    ok("창 앞·끝 경계 제외: 경계 1·1, 내부 0, 단절 0, NK 결측 False", c["n_excl_edge_start"] == 1 and c["n_excl_edge_end"] == 1
       and c["n_excl_internal"] == 0 and c["n_internal_breaks"] == 0 and not c["nk_missing_flag"] and c["nk_mask_eq_expected"])
    # 내부 연속 제외 2개(4+4 = 8 ms <= 10) -> NK 연결 / 3개(12 ms) -> NK도 단절
    p2 = np.sort(np.concatenate([pk, [pk[body[200]] + 1, pk[body[200]] + 2]]))
    c = window_f1(p2, ctx)["cont"]
    ok("내부 연속 제외 2개(합 8 ms): 내부 2·단절 1·10 ms 이하 1, NK만 연속 1, 기대 일치", c["n_excl_internal"] == 2 and c["n_internal_breaks"] == 1
       and c["n_breaks_le10ms"] == 1 and c["n_pair_nk_only"] == 1 and c["nk_mask_eq_expected"])
    p3 = np.sort(np.concatenate([pk, [pk[body[200]] + 1, pk[body[200]] + 2, pk[body[200]] + 3]]))
    c = window_f1(p3, ctx)["cont"]
    ok("내부 연속 제외 3개(합 12 ms): 내부 3·단절 1·10 ms 이하 0, NK도 단절, 기대 일치", c["n_excl_internal"] == 3 and c["n_internal_breaks"] == 1
       and c["n_breaks_le10ms"] == 0 and c["n_pair_nk_only"] == 0 and c["nk_mask_eq_expected"] and c["nk_missing_flag"])
    # 연속 쌍이 하나도 없는 창: NK _intervals_missing은 False(np.any 조건) -> 기대 공식도 False, nk_no_successive로 따로 표시
    alt = np.cumsum(np.tile([200, 5], 40)).astype("int64")   # 제외 RR 20 ms(10 ms 허용 밖)
    c = window_f1(alt, 0)["cont"]
    ok("연속 쌍 0개 창: nk_no_successive True, NK 결측 판정 = 기대(False)", c["nk_no_successive"] and c["nk_missing_flag"] == c["nk_missing_expected"]
       and c["nk_mask_eq_expected"])
    # (5) Y6 분류: 긴 제외 -> RMSSD match, pNN50 def_diff_denominator / 4 ms -> def_diff_continuity_10ms
    def f0_of(p):
        m = Q.keep_masks(p, ctx)["M0_range"]
        rr_, end_ = H.rr_parts(p, ctx)
        h = Q.hrv3(m[0], m[1])
        val, rsn, _, _ = H.gated_features(rr_, end_, m[1], h, True)
        return val
    f0l, f0d = f0_of(p_long), f0_of(p_dup)
    cls_l = {f: classify_f0(f, r_long["values"][f], f0l[f], r_long["nkdef"][f], r_long["cont"]["n_breaks_le10ms"]) for f in OVERLAP}
    cls_d = {f: classify_f0(f, r_dup["values"][f], f0d[f], r_dup["nkdef"][f], r_dup["cont"]["n_breaks_le10ms"]) for f in OVERLAP}
    ok("Y6 긴 제외: MeanNN·SDNN·RMSSD·SD1·SD2 match, pNN50 def_diff_denominator", cls_l == dict(MeanNN="match", SDNN="match", RMSSD="match",
       pNN50="def_diff_denominator", SD1="match", SD2="match"))
    ok("Y6 4 ms 제외: MeanNN·SDNN match, RMSSD·pNN50·SD1·SD2 def_diff_continuity_10ms(B-2 v63 정의 차이)",
       cls_d["MeanNN"] == cls_d["SDNN"] == "match" and all(cls_d[f] == "def_diff_continuity_10ms" for f in ("RMSSD", "pNN50", "SD1", "SD2")))
    ok("Y6 고장 주입: F0 값 변조 -> unexplained", classify_f0("RMSSD", r_long["values"]["RMSSD"], f0l["RMSSD"] * 1.01, r_long["nkdef"]["RMSSD"], 0)
       == "unexplained")
    ok("Y6 게이트: F0 NaN -> not_comparable_f0_gated", classify_f0("SD2", 1.0, np.nan, 1.0, 0) == "not_comparable_f0_gated")
    # (6) 이어 붙이는 특징: DFA·SampEn = 남은 RR만(RRI_Time 없이) 넣은 값 / 연속 특징 RMSSD는 시간 유무로 달라짐
    rr2, end2, keep2 = m0_rr(p_long, ctx)
    rk2, tk2, _ = nk_input(rr2, end2, keep2)
    plain = nk.hrv_nonlinear({"RRI": rk2})
    plain_t = nk.hrv_time({"RRI": rk2})
    ok("이어 붙임: DFA_alpha1·SampEn·HFD(시간 포함) = RRI만 넣은 값(결측 무시 확인)", all(close(r_long["values"][f], float(plain[f"HRV_{f}"].iloc[0]))
                                                                for f in ("DFA_alpha1", "SampEn", "HFD")))
    ok("연속 특징: RMSSD는 시간 포함 값 != RRI만 넣은 값(단절 반영)", not close(r_long["values"]["RMSSD"], float(plain_t["HRV_RMSSD"].iloc[0])))
    # 조각화: 연속 아닌 차이를 뺀 뒤 이어서 셈(PIP 손계산)
    dd = np.diff(rk2)[_intervals_successive(rk2, intervals_time=tk2)]
    zc = len(nk.signal_zerocrossings(dd))
    ok("조각화 PIP = (연속 차이만 이어 붙인 배열의 영교차 수)/(차이 수 + 1)", close(r_long["values"]["PIP"], zc / (len(dd) + 1)))
    # (7) 시간 단위 함정
    ok("Y3 라벨 열 판정: y·y_N0·event_onset·rec_excl·state·horizon 검출, why_RMSSD·NK_SampEn·n_excl_internal 비검출",
       all(label_like(c) for c in ("y", "y_N0", "event_onset", "rec_excl", "state", "horizon", "labels"))
       and not any(label_like(c) for c in ["why_" + f for f in F1_FEATS] + [PFX + f for f in F1_FEATS] + ["n_excl_internal", "physiocgm"]))
    ok("RRI_Time ms 입력 차단", _raises(lambda: check_seconds(tk * 1000)) and check_seconds(tk))
    # (8) 사유: 짧은 창(RR < 3), DFA RR < 12, inf -> nonfinite
    r_short = window_f1(pk[:3] + 0, 0)
    ok("RR < 3: 모든 특징 no_rr_lt3·NaN", all(r_short["reasons"][f] == "no_rr_lt3" for f in F1_FEATS) and all(np.isnan(v) for v in r_short["values"].values()))
    p10 = pk[body[0] - 1: body[0] + 10]
    r10 = window_f1(p10 - p10[0] + 100, 101)
    ok("RR < 12: NK가 MFDFA 열을 내지 않음 -> DFA·MFDFA 18개 = dfa_rr_lt12·NaN", r10["cont"]["n_nn"] < 12 and all(r10["reasons"][f] == "dfa_rr_lt12" for f in DFA_FEATS)
       and len(DFA_FEATS) == 18)
    vv, rr_ = reasons_for({**{f: 1.0 for f in F1_FEATS}, "SampEn": np.inf}, {}, rrk, tk)
    ok("inf -> NaN 저장·nonfinite 사유", np.isnan(vv["SampEn"]) and rr_["SampEn"] == "nonfinite")
    vv, rr_ = reasons_for({**{f: 1.0 for f in F1_FEATS}, "LZC": np.nan}, {}, rrk, tk, {"LZC"})
    ok("NK가 내지 않은 열(DFA 외) -> nk_not_returned", rr_["LZC"] == "nk_not_returned" and np.isnan(vv["LZC"]))
    vv, rr_ = reasons_for({f: 1.0 for f in F1_FEATS}, {"nonlinear": "X"}, rrk, tk)
    ok("NK 오류 -> 해당 함수 특징 전부 nk_error_nonlinear, 시간 특징 ok", all(rr_[f] == "nk_error_nonlinear" for f in NONLIN_FEATS)
       and all(rr_[f] == "ok" for f in TIME_FEATS))
    # 상수 RR(분산 0): 저장값에 inf 없음
    pc = np.arange(0, 320 * FS, 200, dtype="int64")
    rc = window_f1(pc, 20 * FS)
    ok("상수 RR: inf 저장 0, NaN이면 사유 != ok", all(not np.isinf(v) for v in rc["values"].values())
       and all((np.isnan(rc["values"][f])) == (rc["reasons"][f] != "ok") for f in F1_FEATS))
    # (9) Y11 변형 규칙
    rng = np.random.default_rng([SEED, 1])
    q, pos = perturb(pk, ctx, "remove", rng)
    ok("변형 remove: 피크 1개 감소, 본체 첫·마지막 아님", len(q) == len(pk) - 1 and body[0] < pos < body[-1])
    q, pos = perturb(pk, ctx, "add", rng)
    ok("변형 add: 피크 1개 증가, 중간 위치", len(q) == len(pk) + 1 and q[pos + 1] == int(np.round((pk[pos] + pk[pos + 1]) / 2)))
    q, pos = perturb(pk, ctx, "shift", rng)
    ok("변형 shift: 같은 수, 한 피크 +1샘플", len(q) == len(pk) and int(np.sum(q != pk)) == 1 and q[pos] == pk[pos] + 1)
    k0 = dict(dataset="d", patient="p", session="s", record="r", win=0)
    a1 = [perturb(pk, ctx, k, win_rng(k0))[1] for k in SENS_KINDS]
    a2 = [perturb(pk, ctx, k, win_rng(k0))[1] for k in SENS_KINDS]
    ok("변형 위치 결정적(같은 키 = 같은 위치)", a1 == a2)
    cr = change_rows(k0, "remove", 1, {**{f: 2.0 for f in F1_FEATS}, "SD1": np.nan, "SD2": 0.0}, {**{f: 3.0 for f in F1_FEATS}, "SDNN": np.nan})
    cr = pd.DataFrame(cr).set_index("feature")
    ok("변화량: 절대 1·상대 0.5, ok_to_nan·nan_to_ok, |base|=0 -> 상대 NaN", cr.loc["MeanNN", "abs_change"] == 1 and cr.loc["MeanNN", "rel_change"] == 0.5
       and cr.loc["SDNN", "transition"] == "ok_to_nan" and cr.loc["SD1", "transition"] == "nan_to_ok" and np.isnan(cr.loc["SD2", "rel_change"]))
    Wt = pd.DataFrame(dict(dataset="x", patient=["a"] * 30 + ["b"] * 5, session="s", record="r", win=range(35), tier="A"))
    s1, s2 = sens_sample(Wt, 20), sens_sample(Wt, 20)
    ok("표본: 그룹별 min(20, n), 결정적", len(s1) == 25 and s1.equals(s2))
    # (10) 전체 실행 경로(합성 동결본, 임시 폴더): 검사 통과·바이트 재현·workers 1 = 2·고장 주입
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fz = make_synth_frozen(td / "frozen")
        common = dict(frozen=str(fz), patients="", allow_full=True, sens_n=2, repro_n=3, out_proc=str(td / "p"), out_res=str(td / "r"))
        rc1 = run(argparse.Namespace(tag="a", workers=1, **common))
        rc2 = run(argparse.Namespace(tag="b", workers=2, **common))
        ck = pd.read_csv(td / "r" / "hrv_f1_a" / "checks.csv")
        ok("합성 동결본 실행: 중단 검사 모두 통과(Y1~Y8·Y12·Y13)", rc1 == 0 and rc2 == 0 and ck[ck.kind == "stop"].ok.all())
        same = all((td / "p" / "features_F1_a" / f).read_bytes() == (td / "p" / "features_F1_b" / f).read_bytes()
                   for f in ("physiocgm/features_F1.csv.gz", "physiocgm/reasons_F1.csv.gz", "physiocgm/continuity_F1.csv.gz",
                             "d1namo/features_F1.csv.gz"))
        ok("workers 1 vs 2 산출 바이트 같음(Y12)", same)
        y6 = pd.read_csv(td / "r" / "hrv_f1_a" / "f0_compare_summary.csv")
        ok("합성 실데이터 경로 Y6: 분류에 4 ms 정의 차이 포함·unexplained 0", "def_diff_continuity_10ms" in set(y6.cls) and "unexplained" not in set(y6.cls))
        ok("Y9 상수 특징 표에 SDANN5(전부 NaN) 포함", "SDANN5" in set(pd.read_csv(td / "r" / "hrv_f1_a" / "constant_features.csv").feature))
        S = pd.read_csv(td / "r" / "hrv_f1_a" / "sensitivity_summary.csv")
        ok("Y11 요약 생성(변형 3종)", set(S.kind) == set(SENS_KINDS))
        ok("덮어쓰기 거부(같은 태그)", _raises(lambda: run(argparse.Namespace(tag="a", workers=1, **common))))
        # 고장 주입: Y7(NaN인데 사유 ok), Y8 범위, Y5 마스크
        Fe = pd.read_csv(td / "p" / "features_F1_a" / "physiocgm" / "features_F1.csv.gz", dtype={"patient": str, "session": str, "record": str})
        Rs = pd.read_csv(td / "p" / "features_F1_a" / "physiocgm" / "reasons_F1.csv.gz", dtype=str, keep_default_na=False)
        Fe.loc[0, PFX + "RMSSD"] = np.nan
        ok("Y7 고장 주입 검출(NaN인데 사유 ok)", y7_consistency(Fe, Rs)[0] == 1)
        Rs.loc[0, "why_SDNN"] = "mystery"
        ok("Y7 고장 주입 검출(목록 밖 사유)", y7_consistency(Fe, Rs)[1] == 1)
        Fe.loc[1, PFX + "PIP"] = 1.5
        ok("Y8 고장 주입 검출(PIP > 1)", int(range_violations(Fe).set_index(["dataset", "rule"]).loc[("physiocgm", "[0,1] PIP"), "n_violation"]) == 1)
        Fe.loc[2, PFX + "MinNN"] = 250
        ok("Y8 고장 주입 검출(MinNN < 300 = M0 범위 위반)", int(range_violations(Fe).set_index(["dataset", "rule"]).loc[("physiocgm", "MinNN>=300"),
                                                                                                         "n_violation"]) == 1)
        Fe3 = pd.read_csv(td / "p" / "features_F1_a" / "physiocgm" / "features_F1.csv.gz", dtype={"patient": str, "session": str, "record": str})
        ok("Y3 스키마: 정상 산출 = 허용 스키마(features·reasons·continuity)", schema_mismatch("features_F1", Fe3) == ""
           and schema_mismatch("reasons_F1", pd.read_csv(td / "p" / "features_F1_a" / "physiocgm" / "reasons_F1.csv.gz", nrows=0)) == ""
           and schema_mismatch("continuity_F1", pd.read_csv(td / "p" / "features_F1_a" / "physiocgm" / "continuity_F1.csv.gz", nrows=0)) == "")
        ok("Y3 고장 주입 검출(라벨 열 y 추가 -> 스키마 불일치·라벨 열 판정)", schema_mismatch("features_F1", Fe3.assign(y=1)) != ""
           and label_like("y"))
        ok("Y3 고장 주입 검출(열 순서 바뀜)", "다름" in schema_mismatch("features_F1", Fe3[Fe3.columns[::-1]]))
        Pr = pd.read_csv(td / "r" / "hrv_f1_a" / "sensitivity_perturb.csv")
        ok("Y11 변형 기록: 구조·위치 유효, remove/add/shift RR 수 변화 -1/+1/0", Pr.valid_structure.all() and Pr.pos_interior.all()
           and all((r.n_rr_new - r.n_rr_base) == {"remove": -1, "add": 1, "shift": 0}[r.kind] for r in Pr[~Pr.skipped].itertuples()))
        pw = pd.read_csv(td / "r" / "hrv_f1_a" / "py_warnings.csv")
        ok("경고 출처 분류 파일 생성", set(pw.columns) >= {"phase", "source", "n"})
        ok("경고 출처 분류 규칙", warn_source("D:/project/scripts/analysis/e1_hr.py") == "v1" and warn_source("D:/project/scripts/features/hrv_f1.py") == "v2_F1"
           and warn_source("D:\\x\\site-packages\\pandas\\a.py") == "library" and warn_source("D:\\project\\scripts\\analysis\\e1_hr.py") == "v1")
        Fe2 = Fe.copy()
        Fe2[PFX + "LZC"] = 0.7
        ok("Y9 고장 주입 검출(상수 열)", "LZC" in set(constant_features(Fe2).feature))
    print(f"selftest {'통과' if not fails else '실패'}: {n[0] - len(fails)}/{n[0]}")
    return 1 if fails else 0


def make_synth_frozen(root):
    """selftest용 합성 동결본: PhysioCGM 2명·D1NAMO 1명, 창 7개(층 A·B), 4 ms 중복 피크·긴 제외 RR 창 포함.
    F0는 실제 F0 계산 경로(hrv_features.gated_features)로 만든다. manifest에 F0 해시 기록."""
    specs = [("physiocgm", "z1s01", "A", "plain", 1), ("physiocgm", "z1s01", "B", "dup4", 2), ("physiocgm", "z1s01", "A", "long", 3),
             ("physiocgm", "z2s01", "A", "plain", 4), ("physiocgm", "z2s01", "B", "edge", 5), ("d1namo", "902", "A", "plain", 6),
             ("d1namo", "902", "B", "dup4", 7)]
    rows, peaks = [], []
    for i, (ds, p, tier, kind, seed) in enumerate(specs):
        pk, ctx = synth_peaks(seed=seed, n_body_s=300)
        body = np.nonzero(pk >= ctx)[0]
        if kind == "dup4":
            pk = np.sort(np.append(pk, pk[body[100]] + 1))
        elif kind == "long":
            pk = np.delete(pk, [body[100], body[101]])
        elif kind == "edge":
            pk = edge_peaks(pk, ctx)
        rr_, end_ = H.rr_parts(pk, ctx)
        m = Q.keep_masks(pk, ctx)["M0_range"]
        h = Q.hrv3(m[0], m[1])
        val, rsn, nw, _ = H.gated_features(rr_, end_, m[1], h, True)
        rows.append(dict(dataset=ds, patient=p, session="s1", record="r1", win=i, t_start=f"2022-01-01 00:{i:02d}:00", tier=tier,
                         context_s_now=ctx / FS, n_peaks_nk=int((pk >= ctx).sum()), peaks_row=i, M0_n_rr=h["n_rr"], M0_n_nn=h["n_nn"],
                         **{f"M0_{f}": val[f] for f in ("MeanNN", "SDNN", "RMSSD", "pNN50", "SD2", "SD1")},
                         **{f"M0_why_{f}": rsn[f] for f in ("MeanNN", "SDNN", "RMSSD", "pNN50", "SD2", "SD1")}))
        peaks.append(pk.astype("int32"))
    D = pd.DataFrame(rows)
    man = dict(outputs={})
    for ds in DATASETS:
        (root / ds).mkdir(parents=True)
        d = D[D.dataset == ds]
        (root / ds / "windows.csv.gz").write_bytes(DF.gzip_bytes(DF.csv_bytes(d[KEY + ["t_start", "tier", "context_s_now", "n_peaks_nk", "peaks_row"]])))
        fb = DF.gzip_bytes(DF.csv_bytes(d[KEY + ["t_start", "tier"] + [c for c in d.columns if c.startswith("M0_")]]))
        (root / ds / "features_F0.csv.gz").write_bytes(fb)
        man["outputs"][f"{ds}/features_F0.csv.gz"] = dict(sha256=hashlib.sha256(fb).hexdigest())
    lens = [len(x) for x in peaks]
    np.savez_compressed(root / "peaks_nk.npz", row=np.arange(len(peaks)), offsets=np.concatenate([[0], np.cumsum(lens)]).astype("int64"),
                        peaks=np.concatenate(peaks))
    (root / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return root


def edge_peaks(pk, ctx):
    """창 앞·끝 경계 제외 사례: 마지막 맥락 피크 2개 삭제(첫 RR > 2000 ms) + 마지막 피크 뒤 1샘플 피크(마지막 RR 4 ms)."""
    body = np.nonzero(pk >= ctx)[0]
    q = np.delete(pk, [body[0] - 1, body[0] - 2])
    return np.append(q, q[-1] + 1)


def _raises(fn):
    try:
        fn()
    except BaseException:
        return True
    return False


def main():
    ap = argparse.ArgumentParser(description="v2 F1 HRV 특징(NeuroKit2 시간·비선형, 동결본 입력, 라벨 미사용)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--patients", default="", help="예: physiocgm/<환자ID>,d1namo/<환자ID>")
    r.add_argument("--allow-full", action="store_true")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--sens-n", type=int, default=SENS_N)
    r.add_argument("--repro-n", type=int, default=REPRO_N)
    r.add_argument("--frozen", default=str(FROZEN))
    r.add_argument("--out-proc", default=str(PROC))
    r.add_argument("--out-res", default=str(RES))
    a = ap.parse_args()
    sys.exit(selftest() if a.cmd == "selftest" else run(a))


if __name__ == "__main__":
    main()
