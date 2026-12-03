# v2 F2 HRV 주파수 특징(2026-11-26 CJ 승인 범위 = 코드·합성 selftest·합성 설정 비교). 결정 기록: v2/design-notes.md 2026-11-26 "F2 설계 승인".
#
# 무엇을 하나: D2 공식 동결본(frozen_20261125_c)의 창(층 A·B 전부)·저장 NK 피크로 NeuroKit2 0.2.13 `hrv_frequency` 10개(F2)를 계산한다.
#   - RR = F1과 같은 M0 규칙(hrv_f1.m0_rr·nk_input 재사용). NK 입력 = {"RRI": 남은 RR ms, "RRI_Time": 끝 피크 시각 초}.
#   - 설정: psd_method="welch", normalize=False(CJ 결정, NK 기본 True와 다름), NK 기본 창 길이·min_frequency·평균 제거(추세 제거 없음),
#     보간 = NK 기본 quadratic, 보간 주파수 = 100 Hz 기본 후보(4 Hz·선형 추세 제거는 합성 비교 `synthcompare`로만 비교, 최종 설정은 CJ 결정).
#   - F0·F1·동결본은 읽기만 한다(F1은 Y5 연속성·Y11 변형 위치 대조용). 라벨·CGM은 읽지 않는다. 창을 버리지 않는다.
#   - 결측값 대체·정규화·특징 선택은 하지 않는다(모델 단계에서 학습 폴드 안에서만).
# 5분 창에서 각 특징의 의미(NK 0.2.13 소스 확인):
#   - ULF(0~0.0033 Hz): PSD는 min_frequency(= 4/T, T = 첫~마지막 남은 RR 끝 시각 길이) 이상만 남아 ULF 대역 칸이 없다 -> 항상 NaN(band_bins_lt2).
#   - VLF(0.0033~0.04 Hz): min_frequency(5분이면 약 0.0133 Hz) 이상 부분만 적분한 부분 VLF. 하한은 창마다 T에 따라 조금씩 다르다(spectral_F2에 기록).
#   - TP: NK 정의 = ULF·VLF·LF·HF·VHF 대역 파워의 nansum. 5분 창에서는 부분 VLF + LF + HF + VHF(약 0.0133~0.5 Hz)로 제한된 대역 합이며
#     보간 신호 전체 분산(전체 PSD 적분)과 같지 않다. LFn = LF/TP, HFn = HF/TP의 분모도 이 제한된 TP다.
# 검증(F1의 Y 틀을 F2에 맞춤):
#   Y1 입력 불변 / Y2 행 보존 / Y3 라벨·CGM 미사용·스키마 / Y4 RR 수 = F0 / Y5 연속성·공백 = F1 continuity /
#   Y6 독립 재계산(SciPy interp1d·welch·사다리꼴, 상대·절대 오차와 NaN 구분) / Y7 결측 사유 / Y8 항등식(중단)·범위(보고) /
#   Y9 상수 특징 / Y10 계산 가능률 / Y11 박동 변화(F1과 같은 표본·같은 변형 위치, F1 기록과 대조) / Y12 재현성(무작위 30창 + compare) /
#   Y13 F0·F1 보존 / Y14 selftest(이론값: 보간·창 함수·대역 적분 오차 예산) / Parseval(전체 PSD vs 제한 대역 TP 구분, 보고)
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\features\hrv_f2.py selftest
#   .venv\Scripts\python.exe -B scripts\features\hrv_f2.py synthcompare --tag 20261126_a          (합성 설정 비교: 100 vs 4 Hz, 추세 제거 없음 vs 선형)
#   .venv\Scripts\python.exe -B scripts\features\hrv_f2.py run --tag test_<환자ID>_d1n<환자ID>_<날짜>_a --patients physiocgm/<환자ID>,d1namo/<환자ID> --workers 2   (파일럿, 별도 승인)
#   .venv\Scripts\python.exe -B scripts\features\hrv_f2.py run --tag <날짜>_a --allow-full --workers 5                                              (전체, 별도 승인)
#   .venv\Scripts\python.exe -B scripts\features\hrv_f2.py compare --a <태그1> --b <태그2>        (Y12 전체 재현성: 두 산출 바이트 비교, 별도 승인)
#   출력: data/processed/v2/features_F2_<tag>/<dataset>/(features_F2.csv.gz, reasons_F2.csv.gz, spectral_F2.csv.gz), manifest.json
#         results/v2/hrv_f2_<tag>/(checks.csv, indep_compare_summary.csv, reason_counts.csv, range_report.csv, constant_features.csv,
#         success_strata.csv, parseval_summary.csv, welch_usage_below.csv, sensitivity_long.csv.gz, sensitivity_perturb.csv, sensitivity_summary.csv, nk_warnings.csv,
#         py_warnings.csv, report.md, run_info.json)
#         synthcompare: results/v2/hrv_f2_synthcmp_<tag>/(synth_runs.csv, synth_summary.csv, nk_detrend_kwarg.txt, report.md)
#   출력 폴더가 있으면 중단(덮어쓰기 없음).

import argparse
import json
import platform
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
with warnings.catch_warnings(record=True) as _import_w:
    warnings.simplefilter("always")
    import hrv_f1 as F1  # noqa: E402  (M0 RR·NK 입력·연속성·변형 규칙·표본 규칙·합성 동결본 재사용, 수정 없음)
    import data_freeze as DF  # noqa: E402
    import neurokit2 as nk  # noqa: E402
    import scipy  # noqa: E402
    import scipy.interpolate  # noqa: E402
    import scipy.signal  # noqa: E402
IMPORT_WARNINGS = [(w.filename, w.lineno, w.category.__name__, str(w.message)[:120]) for w in _import_w] + list(F1.IMPORT_WARNINGS)

FS = F1.FS
PROC, RES, FROZEN = F1.PROC, F1.RES, F1.FROZEN
F1_PROC = PROC / "features_F1_20261126_a"       # F1 공식 기준(Y5 대조)
F1_RES = RES / "hrv_f1_20261126_a"              # F1 검증 결과(Y11 변형 위치 대조)
KEY, DATASETS, PFX = F1.KEY, F1.DATASETS, F1.PFX
SEED = 20261126
NK_VERSION = "0.2.13"
F2_FEATS = list(F1.FREQ_FEATS)                  # ULF, VLF, LF, HF, VHF, TP, LFHF, LFn, HFn, LnHF(NK 출력 순서)
BAND_NAMES = ["ULF", "VLF", "LF", "HF", "VHF"]
BANDS = dict(ULF=(0, 0.0033), VLF=(0.0033, 0.04), LF=(0.04, 0.15), HF=(0.15, 0.4), VHF=(0.4, 0.5))   # NK 0.2.13 기본값(그대로 사용)
MAX_FREQ = max(b[1] for b in BANDS.values())    # NK가 signal_psd에 넘기는 max_frequency
INTERP_DEFAULT = 100                            # NK 기본 보간 주파수(기본 후보)
NK_KW = dict(psd_method="welch", normalize=False, silent=True)
TOL_REL, TOL_ABS = 1e-9, 1e-12                  # Y6·Y8 일치: 같은 연산 경로라 부동소수 오차 수준만 허용
HANN_ENBW_BINS = 1.5                            # Hann 창 등가 잡음 대역폭(칸 단위) -> 유효 분해능 기록용
USED_FRAC_REPORT = 0.9999                       # Welch 사용률 보고 기준(CJ 2026-11-26, 제외 기준 아님)
REASONS = ("ok", "no_rr_lt3", "nk_error_frequency", "nonfinite", "band_bins_lt2", "band_power_zero", "derived_input_nan", "nk_nan")
Y6_CLASSES = ("match", "both_nan", "nan_mismatch", "value_mismatch")
SENS_N, SENS_KINDS, REPRO_N = F1.SENS_N, F1.SENS_KINDS, F1.REPRO_N
# Y14 이론값 오차 예산(실행 전 고정, 근거 = 아래 theory_budget docstring)
THEORY_REL_TOL = 0.05
SPEC_KEYS = ["n_rr", "n_nn", "n_excl", "n_internal_breaks", "span_s", "edge_excl_start_s", "edge_excl_end_s", "max_gap_s", "total_gap_s",
             "gap_frac", "max_knot_dt_s", "interp_rate_hz", "interp_n", "min_frequency_hz", "nperseg", "noverlap", "nfft", "n_segments",
             "segment_s", "welch_used_s", "welch_used_frac", "welch_unused_samples", "noverlap_default", "n_segments_default",
             "welch_used_frac_default", "overlap_rule", "default_cmp", "grid_df_hz", "res_rayleigh_hz", "res_hann_enbw_hz", "vlf_lo_eff_hz"] + [f"n_bins_{b}" for b in BAND_NAMES] + \
            ["full_psd_power", "interp_var", "parseval_full_ratio", "tp_over_full", "nk_n_warn"]
INT_SPEC = {"n_rr", "n_nn", "n_excl", "n_internal_breaks", "interp_n", "nperseg", "noverlap", "nfft", "n_segments", "nk_n_warn",
            "welch_unused_samples", "noverlap_default", "n_segments_default"} | \
           {f"n_bins_{b}" for b in BAND_NAMES}


V1_SCRIPT_NAMES = ("constants.py", "e1_hr.py", "e1_stats_patient_mean.py", "e2_hrv_stats.py", "web_v2_check.py")   # 원래 v1(scripts/ 바로 아래)이던 파일


def warn_source(filename):
    f = str(filename).replace("\\", "/")
    if "/scripts/" in f:
        if f.rsplit("/", 1)[-1] in V1_SCRIPT_NAMES:
            return "v1"
        return "v2_F2" if f.endswith("hrv_f2.py") else "v2_other"
    return "library"


# ============================================================ 독립 재계산(NK 0.2.13 hrv_frequency 경로를 SciPy로 그대로 따라감)
def welch_default(n, rate):
    """NK signal_psd(welch) 기본 규칙(0.2.13 소스)을 같은 부동소수 연산 순서로 재현. 입력: 보간 표본 수 n, 보간 주파수.
    출력: (min_frequency, nperseg, noverlap = SciPy 기본 nperseg//2)."""
    min_f = (2 * rate) / (n / 2)
    if min_f == 0:
        min_f = 0.001
    nperseg = int((2 / min_f) * rate)
    if nperseg > n / 2:
        nperseg = int(n / 2)
    return min_f, nperseg, nperseg // 2


def seg_count(n, nperseg, noverlap):
    """SciPy welch 구간 수와 실제 사용 표본 수(마지막 구간 끝까지). 출력: (구간 수, 사용 표본 수)."""
    step = nperseg - noverlap
    nseg = (n - noverlap) // step if step > 0 else 0
    return int(nseg), int((nseg - 1) * step + nperseg) if nseg > 0 else 0


def welch_config(n, rate):
    """F2 Welch 설정(CJ 승인 B 방안 조건부 규칙, 2026-11-26). 구간 길이(nperseg)·min_frequency·nfft = NK 기본 그대로.
    겹침: NK 기본(noverlap = nperseg//2)이 이미 구간 3개면 그대로 쓴다(기존 정상 창 결과 동일). 기본이 구간 2개일 때만
    noverlap = nperseg - (n - nperseg)//2(구간 간격 = (n - nperseg)//2 -> 구간 3개, 빠지는 끝 표본 <= 1)로 조정한다.
    기본 2구간은 nperseg가 홀수일 때 겹침 내림으로 구간 간격이 1표본 길어져 생기며 창 끝 약 25%가 빠진다.
    기본 3구간 창의 빠지는 끝 표본은 최대 2개(nperseg = N/2 - 1 짝수 사례). 출력: dict(설정·사용률·overlap_rule + NK 기본 비교값 *_default)."""
    min_f, nperseg, nov_def = welch_default(n, rate)
    nseg_d, used_d = seg_count(n, nperseg, nov_def)
    step = (n - nperseg) // 2
    if nseg_d == 3:
        noverlap, rule = nov_def, "nk_default"
    elif step >= 1:
        noverlap, rule = nperseg - step, "adjusted"
    else:
        noverlap, rule = nov_def, "nk_default_tiny"   # 표본이 극히 적어 조정 불가(구간 3개 불가, 검사에서 드러남)
    nseg, used = seg_count(n, nperseg, noverlap)
    nfft = int(nperseg * 2)
    return dict(min_frequency_hz=min_f, nperseg=nperseg, noverlap=noverlap, nfft=nfft, n_segments=nseg, segment_s=nperseg / rate,
                welch_used_s=used / rate, welch_used_frac=used / n if n else np.nan, welch_unused_samples=int(n - used),
                noverlap_default=nov_def, n_segments_default=nseg_d, welch_used_frac_default=used_d / n if n else np.nan, overlap_rule=rule,
                grid_df_hz=rate / nfft, res_rayleigh_hz=rate / nperseg, res_hann_enbw_hz=HANN_ENBW_BINS * rate / nperseg)


def interp_rr(rrk, tk, rate):
    """NK intervals_process(interpolate=True) + signal_interpolate(quadratic) 재현: 격자 = arange(t0, t_end + 1/rate, 1/rate),
    interp1d(kind='quadratic', 범위 밖 = 첫·마지막 값). 출력: (격자, 보간 RR ms)."""
    x_new = np.arange(start=tk[0], stop=tk[-1] + 1 / rate, step=1 / rate)
    f = scipy.interpolate.interp1d(tk, rrk, kind="quadratic", bounds_error=False, fill_value=([rrk[0]], [rrk[-1]]))
    return x_new, f(x_new)


def band_power(freq, psd, lo, hi):
    """NK _signal_power_instant_compute 재현: [lo, hi) 칸만 사다리꼴 적분, 0이면 NaN. 출력: (파워, 칸 수, 원 적분값)."""
    w = (freq >= lo) & (freq < hi)
    p = float(np.trapezoid(y=psd[w], x=freq[w]))
    return (np.nan if p == 0.0 else p), int(w.sum()), p


def indep_spectrum(rrk, tk, rate, detrend=None, normalize=False, overlap="cover3"):
    """독립 재계산(Y6)과 설정 비교용. detrend=None은 NK 기본(평균 제거만), 'linear'는 보간 신호 전체에 선형 추세 제거(비교 전용, NK 경로 아님).
    overlap = 'cover3'(F2 주 설정 = 조건부 규칙 welch_config, NK 경로와 같은 규칙) / 'nk_default'(NK hrv_frequency 기본 겹침, 대조용).
    출력: (값 dict 10개, 대역별 원 적분값 dict, 메타 dict(Welch 설정·칸 수·Parseval), (freq, psd 전체))."""
    _, y = interp_rr(rrk, tk, rate)
    if detrend == "linear":
        y = scipy.signal.detrend(y, type="linear")
    elif detrend is not None:
        raise ValueError(detrend)
    sig = y - np.mean(y)
    n = len(sig)
    cfg = welch_config(n, rate)
    nov = {"cover3": cfg["noverlap"], "nk_default": cfg["noverlap_default"]}[overlap]
    freq, psd = scipy.signal.welch(sig, fs=rate, scaling="density", detrend=False, nfft=cfg["nfft"], average="mean",
                                   nperseg=cfg["nperseg"], noverlap=nov, window="hann")
    full = float(np.trapezoid(psd, freq))      # 전체 PSD 적분(0 ~ 나이퀴스트), Parseval 비교용
    if normalize:
        psd = psd / np.max(psd)
    keep = (freq >= cfg["min_frequency_hz"]) & (freq <= MAX_FREQ)
    fk, pk_ = freq[keep], psd[keep]
    vals, raw, nb = {}, {}, {}
    for b in BAND_NAMES:
        vals[b], nb[b], raw[b] = band_power(fk, pk_, *BANDS[b])
    with np.errstate(divide="ignore", invalid="ignore"):
        tp = np.nansum([vals[b] for b in BAND_NAMES])
        vals.update(TP=float(tp), LFHF=np.float64(vals["LF"]) / np.float64(vals["HF"]), LFn=np.float64(vals["LF"]) / np.float64(tp),
                    HFn=np.float64(vals["HF"]) / np.float64(tp), LnHF=float(np.log(np.float64(vals["HF"]))))
    vals = {k: float(v) for k, v in vals.items()}
    var = float(np.var(sig))
    vlf_bins = fk[(fk >= BANDS["VLF"][0]) & (fk < BANDS["VLF"][1])]
    meta = dict(interp_rate_hz=float(rate), interp_n=n, **cfg, vlf_lo_eff_hz=float(vlf_bins[0]) if len(vlf_bins) else np.nan,
                **{f"n_bins_{b}": nb[b] for b in BAND_NAMES}, full_psd_power=full, interp_var=var,
                parseval_full_ratio=full / var if var > 0 else np.nan, tp_over_full=vals["TP"] / full if full > 0 else np.nan)
    return vals, raw, meta, (freq, psd)


# ============================================================ 창 하나
def nk_freq_default(rrk, tk, rate, **extra):
    """NK hrv_frequency 기본 호출(대조용: 기본 3구간 창의 동일성 검사, detrend 인자 확인). 출력: (값 dict 10, 오류, 경고 목록)."""
    vals, err = {}, ""
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try:
            o = nk.hrv_frequency({"RRI": rrk, "RRI_Time": tk}, interpolation_rate=rate, **NK_KW, **extra)
            cols = [c[4:] for c in o.columns]
            if cols != F2_FEATS:
                raise F1.NKColumnMismatch(f"NK 주파수 출력 열이 기록과 다름: {cols}")
            vals = {f: float(o[f"HRV_{f}"].iloc[0]) for f in F2_FEATS}
        except F1.NKColumnMismatch:
            raise
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:100]}"
            vals = {f: np.nan for f in F2_FEATS}
    return vals, err, [str(w.message)[:100] for w in wl]


def nk_freq(rrk, tk, rate):
    """F2 주 계산(CJ 승인 B 방안): NK 공개 함수 intervals_process(quadratic 보간, NK 기본) + signal_power(welch, normalize False,
    window = NK 기본 nperseg(초), noverlap = 조건부 규칙(welch_config), 그 밖은 NK 기본). hrv_frequency는 Welch 인자를 보간 함수로 넘겨 TypeError가 나므로
    (2026-11-26 확인) 같은 단계를 공개 함수로 나눠 부르고, TP·LFHF·LFn·HFn·LnHF는 hrv_frequency 0.2.13 소스와 같은 식으로 만든다.
    window는 signal_psd 안에서 int(window x fs)가 되므로 (nperseg + 0.5)/fs로 넘겨 부동소수 내림을 막는다. 출력: (값 dict 10, 오류, 경고 목록)."""
    vals, err = {}, ""
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try:
            y, _, fs = nk.intervals_process(rrk, intervals_time=tk, interpolate=True, interpolation_rate=rate)
            cfg = welch_config(len(y), fs)
            power = nk.signal_power(y, frequency_band=[BANDS[b] for b in BAND_NAMES], sampling_rate=fs, method="welch",
                                    window=(cfg["nperseg"] + 0.5) / fs, noverlap=cfg["noverlap"], normalize=False, max_frequency=MAX_FREQ,
                                    show=False)
            power.columns = BAND_NAMES
            out = power.to_dict(orient="index")[0]
            total_power = np.nansum(power.values)
            out["TP"] = total_power
            out["LFHF"] = out["LF"] / out["HF"]
            out["LFn"] = out["LF"] / total_power
            out["HFn"] = out["HF"] / total_power
            out["LnHF"] = np.log(out["HF"])
            vals = {f: float(out[f]) for f in F2_FEATS}
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:100]}"
            vals = {f: np.nan for f in F2_FEATS}
    return vals, err, [str(w.message)[:100] for w in wl]


def reasons_f2(vals, err, raw, nbins):
    """특징별 결측 사유(Y7). 대역: 칸 < 2(사다리꼴 0 -> NaN, 5분 ULF는 구조적) / 칸은 있으나 파워 0 / 설명 안 됨(nk_nan).
    파생(TP·LFHF·LFn·HFn·LnHF): 입력 대역이 NaN이거나 TP = 0이면 derived_input_nan. inf는 NaN으로 바꾸고 nonfinite."""
    v, r = {}, {}
    for f in F2_FEATS:
        x = vals[f]
        if err:
            v[f], r[f] = np.nan, "nk_error_frequency"
        elif np.isfinite(x):
            v[f], r[f] = x, "ok"
        elif np.isinf(x):
            v[f], r[f] = np.nan, "nonfinite"
        elif f in BANDS:
            v[f] = np.nan
            r[f] = "band_bins_lt2" if nbins[f] < 2 else ("band_power_zero" if raw[f] == 0.0 else "nk_nan")
        else:
            need = {"TP": [], "LFHF": ["LF", "HF"], "LFn": ["LF"], "HFn": ["HF"], "LnHF": ["HF"]}[f]
            bad = any(not np.isfinite(vals[b]) for b in need) or (f in ("LFn", "HFn") and vals["TP"] == 0)
            v[f], r[f] = np.nan, ("derived_input_nan" if bad else "nk_nan")
    return v, r


def gap_info(rr, idx):
    """공백 정보(초). 남은 RR 사이의 내부 공백 = 사이 제외 RR 합, 창 앞·끝 경계 제외 시간, 보간 매듭 간격 최대."""
    if not len(idx):
        return dict(edge_excl_start_s=float(rr.sum() / 1000), edge_excl_end_s=0.0, max_gap_s=0.0, total_gap_s=0.0, gap_frac=np.nan,
                    span_s=np.nan, max_knot_dt_s=np.nan)
    gaps = np.array([rr[idx[j] + 1: idx[j + 1]].sum() / 1000 for j in range(len(idx) - 1) if idx[j + 1] - idx[j] > 1])
    rk = rr[idx]
    # 매듭 = 남은 RR 끝 시각. 이웃 매듭 간격 = 다음 RR 길이 + 사이 공백
    knot_dt = np.array([(rr[idx[j] + 1: idx[j + 1] + 1].sum()) / 1000 for j in range(len(idx) - 1)])
    span = float(knot_dt.sum()) if len(knot_dt) else 0.0
    tot = float(gaps.sum()) if len(gaps) else 0.0
    return dict(edge_excl_start_s=float(rr[:idx[0]].sum() / 1000), edge_excl_end_s=float(rr[idx[-1] + 1:].sum() / 1000),
                max_gap_s=float(gaps.max()) if len(gaps) else 0.0, total_gap_s=tot, gap_frac=tot / span if span > 0 else np.nan, span_s=span,
                max_knot_dt_s=float(knot_dt.max()) if len(knot_dt) else np.nan, _n_kept=len(rk))


def window_f2(pk, ctx_n, rate=INTERP_DEFAULT):
    """창 하나의 F2. 출력: dict(values, reasons, indep, spec(메타), msgs, err)."""
    rr, end, keep = F1.m0_rr(pk, ctx_n)
    rrk, tk, idx = F1.nk_input(rr, end, keep)
    cont, _, _ = F1.continuity(rr, keep, rrk, tk, idx)
    g = gap_info(rr, idx)
    g.pop("_n_kept", None)
    spec = {k: (-1 if k in INT_SPEC else np.nan) for k in SPEC_KEYS}
    spec["default_cmp"] = "na"
    spec["overlap_rule"] = "na"
    spec.update(n_rr=cont["n_rr"], n_nn=cont["n_nn"], n_excl=cont["n_excl"], n_internal_breaks=cont["n_internal_breaks"], **g)
    if len(rrk) < 3:
        return dict(values={f: np.nan for f in F2_FEATS}, reasons={f: "no_rr_lt3" for f in F2_FEATS}, indep={f: np.nan for f in F2_FEATS},
                    spec=spec, msgs=[], err="")
    vals, err, msgs = nk_freq(rrk, tk, rate)
    iv, raw, meta, _ = indep_spectrum(rrk, tk, rate)
    v, r = reasons_f2(vals, err, raw, {b: meta[f"n_bins_{b}"] for b in BAND_NAMES})
    # 기본 hrv_frequency 대조: 기본이 구간 3개인 창은 결과가 같아야 하고(same, 아니면 differs = 중단 검사), 구간 2개 창은 B가 고친 창(default_2seg)
    dv, derr, _ = nk_freq_default(rrk, tk, rate)
    if meta["overlap_rule"] == "nk_default" and meta["n_segments_default"] == 3:
        same = not err and not derr and all(classify_indep(vals[f], dv[f]) in ("match", "both_nan") for f in F2_FEATS)
        cmp_ = "same" if same else "differs"
    else:
        cmp_ = f"default_{meta['n_segments_default']}seg"
    spec.update(meta, nk_n_warn=len(msgs), default_cmp=cmp_)
    return dict(values=v, reasons=r, indep=iv, spec=spec, msgs=sorted(set(msgs)), err=err)


# ============================================================ Y6·Y8
def close(a, b):
    return bool(np.isfinite(a) and np.isfinite(b) and (abs(a - b) < TOL_ABS or abs(a - b) / max(abs(b), 1e-300) < TOL_REL))


def classify_indep(nk_v, ind_v):
    """Y6 분류: match(둘 다 유한·오차 허용 안) / both_nan / nan_mismatch(한쪽만 NaN) / value_mismatch(둘 다 유한·허용 밖)."""
    fa, fb = np.isfinite(nk_v), np.isfinite(ind_v)
    if fa and fb:
        return "match" if close(nk_v, ind_v) else "value_mismatch"
    if not fa and not fb:
        return "both_nan"
    return "nan_mismatch"


def indep_compare(Fe, Iv):
    """Y6: 창 x 특징 NK 값과 독립 재계산의 절대·상대 오차와 분류. 출력: 긴 표."""
    m = Fe[KEY + ["tier"] + [PFX + f for f in F2_FEATS]].merge(Iv, on=KEY)
    rows = []
    for f in F2_FEATS:
        a, b = m[PFX + f].to_numpy(float), m["ind_" + f].to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            ad = np.abs(a - b)
            rd = ad / np.maximum(np.abs(b), 1e-300)
        cls = [classify_indep(x, y) for x, y in zip(a, b)]
        rows.append(pd.DataFrame({**{k: m[k] for k in KEY}, "tier": m["tier"], "feature": f, "nk": a, "indep": b, "abs_diff": ad,
                                  "rel_diff": rd, "cls": cls}))
    return pd.concat(rows, ignore_index=True)


def identity_violations(Fe):
    """Y8 항등식(중단 검사): TP = 대역 nansum, LFHF = LF/HF, LFn = LF/TP, HFn = HF/TP, LnHF = ln(HF). 유한한 행만 검사."""
    rows = []
    for ds, D in Fe.groupby("dataset"):
        g = lambda f: D[PFX + f].to_numpy(float)  # noqa: E731
        with np.errstate(invalid="ignore", divide="ignore"):
            bands = np.vstack([g(b) for b in BAND_NAMES])
            pairs = [("TP=nansum(bands)", g("TP"), np.where(np.isfinite(bands).any(0), np.nansum(bands, 0), np.nan)),
                     ("LFHF=LF/HF", g("LFHF"), g("LF") / g("HF")), ("LFn=LF/TP", g("LFn"), g("LF") / g("TP")),
                     ("HFn=HF/TP", g("HFn"), g("HF") / g("TP")), ("LnHF=ln(HF)", g("LnHF"), np.log(g("HF")))]
        for name, a, b in pairs:
            fin = np.isfinite(a) & np.isfinite(b)
            bad = fin & ~np.array([close(x, y) for x, y in zip(a, b)], bool)
            rows.append(dict(dataset=ds, rule=name, n_checked=int(fin.sum()), n_violation=int(bad.sum())))
    return pd.DataFrame(rows)


def range_report(Fe, Sp):
    """Y8 범위(보고): 대역 > 0, 0 <= LFn·HFn <= 1, LFn + HFn <= 1, TP / 전체 PSD <= 1, ULF 계산 창 수."""
    D = Fe.merge(Sp[KEY + ["tp_over_full"]], on=KEY)
    rows = []
    for ds, X in D.groupby("dataset"):
        g = lambda f: X[f if f == "tp_over_full" else PFX + f]  # noqa: E731
        rules = [(f">0 {b}", g(b), g(b) <= 0) for b in BAND_NAMES] + [("[0,1] LFn", g("LFn"), (g("LFn") < 0) | (g("LFn") > 1 + 1e-12)),
                                                                     ("[0,1] HFn", g("HFn"), (g("HFn") < 0) | (g("HFn") > 1 + 1e-12)),
                                                                     ("LFn+HFn<=1", g("LFn") + g("HFn"), g("LFn") + g("HFn") > 1 + 1e-12),
                                                                     ("TP/full<=1", g("tp_over_full"), g("tp_over_full") > 1 + 1e-9),
                                                                     ("TP>0", g("TP"), g("TP") <= 0)]
        for name, val, bad in rules:
            fin = np.isfinite(val)
            rows.append(dict(dataset=ds, rule=name, n_checked=int(fin.sum()), n_violation=int((bad & fin).sum())))
    return pd.DataFrame(rows)


def y7_consistency(Fe, Rs):
    bad, unk = 0, 0
    for f in F2_FEATS:
        isnan = ~np.isfinite(Fe[PFX + f].to_numpy(float))
        why = Rs["why_" + f].to_numpy(str)
        bad += int(np.sum(isnan != (why != "ok")))
        unk += int(np.sum(~np.isin(why, REASONS)))
    return bad, unk


def constant_features(Fe):
    rows = []
    for (ds, t), D in Fe.groupby(["dataset", "tier"]):
        for f in F2_FEATS:
            x = D[PFX + f].to_numpy(float)
            fin = x[np.isfinite(x)]
            nu = len(np.unique(fin))
            if nu <= 1:
                rows.append(dict(dataset=ds, tier=t, feature=f, n_windows=len(x), n_finite=len(fin), n_unique=nu,
                                 kind="all_nan" if not len(fin) else "single_value", value=float(fin[0]) if len(fin) else np.nan))
    return pd.DataFrame(rows, columns=["dataset", "tier", "feature", "n_windows", "n_finite", "n_unique", "kind", "value"])


def gap_bin(s):
    return pd.cut(s, [-1, 0, 2, 5, 10, 30, 1e9], labels=["0", "(0,2]", "(2,5]", "(5,10]", "(10,30]", ">30"]).astype(str)


def success_strata(Fe, Sp):
    """Y10: 특징별 계산 가능률(데이터셋 x 층 x 환자, RR 수 구간, 최대 공백 구간). 보고만."""
    D = Fe.merge(Sp[KEY + ["n_nn", "max_gap_s"]], on=KEY)
    D["nn_bin"] = F1.nn_bin(D["n_nn"])
    D["gap_bin"] = gap_bin(D["max_gap_s"])
    rows = []
    for by in (["dataset", "tier"], ["dataset", "tier", "patient"], ["dataset", "tier", "nn_bin"], ["dataset", "tier", "gap_bin"]):
        for g, d in D.groupby(by):
            g = g if isinstance(g, tuple) else (g,)
            base = dict(zip(by, g))
            for f in F2_FEATS:
                rows.append(dict(stratum="x".join(by), **{k: base.get(k, "") for k in ("dataset", "tier", "patient", "nn_bin", "gap_bin")},
                                 feature=f, n_windows=len(d), n_ok=int(np.isfinite(d[PFX + f]).sum()), rate=round(float(np.isfinite(d[PFX + f]).mean()), 6)))
    return pd.DataFrame(rows)


def usage_below(Sp):
    """Welch 사용률 < 99.99%(보고 기준, 제외 기준 아님) 창의 실제 N과 원인 집계.
    원인: unused_k_short_span = 구간 3개이고 빠진 끝 표본 k(1~2)개가 N에 비해 큼(N < k/0.0001, 남은 RR 관측 범위가 짧음),
    그 밖(구간 수 이상 등)은 other. 범위 길이가 짧아진 이유 확인용으로 남은 RR 수·경계 제외 시간·총 공백을 함께 집계."""
    D = Sp[(Sp.n_segments >= 0) & (Sp.welch_used_frac < USED_FRAC_REPORT)].copy()
    cols = ["dataset", "tier", "cause", "n_windows", "N_min", "N_median", "N_max", "span_s_min", "span_s_median", "n_nn_median",
            "edge_excl_s_median", "total_gap_s_median", "used_frac_min"]
    if not len(D):
        return pd.DataFrame(columns=cols)
    short = (D.n_segments == 3) & (D.welch_unused_samples.between(1, 2)) & (D.interp_n < D.welch_unused_samples / (1 - USED_FRAC_REPORT))
    D["cause"] = np.where(short, "unused_" + D.welch_unused_samples.astype(str) + "_short_span", "other")
    D["edge_excl_s"] = D.edge_excl_start_s + D.edge_excl_end_s
    g = D.groupby(["dataset", "tier", "cause"])
    out = g.agg(n_windows=("interp_n", "size"), N_min=("interp_n", "min"), N_median=("interp_n", "median"), N_max=("interp_n", "max"),
                span_s_min=("span_s", "min"), span_s_median=("span_s", "median"), n_nn_median=("n_nn", "median"),
                edge_excl_s_median=("edge_excl_s", "median"), total_gap_s_median=("total_gap_s", "median"),
                used_frac_min=("welch_used_frac", "min")).reset_index()
    return out[cols]


def parseval_summary(Sp):
    """Parseval(보고): 전체 PSD 적분 / 보간 신호 분산(Welch 추정 일관성), 제한 대역 TP / 전체 PSD 적분(대역 밖 비율). 구분해서 분위수."""
    rows = []
    for (ds, t), D in Sp.groupby(["dataset", "tier"]):
        for col in ("parseval_full_ratio", "tp_over_full", "min_frequency_hz", "nperseg", "n_segments", "welch_used_frac", "welch_used_frac_default", "grid_df_hz", "res_hann_enbw_hz",
                    "vlf_lo_eff_hz", "max_gap_s", "gap_frac"):
            x = D[col].to_numpy(float)
            x = x[np.isfinite(x) & (x >= 0)] if col in ("nperseg", "n_segments") else x[np.isfinite(x)]
            q = np.quantile(x, [0, 0.01, 0.5, 0.99, 1]) if len(x) else [np.nan] * 5
            rows.append(dict(dataset=ds, tier=t, metric=col, n=len(x), min=q[0], p01=q[1], p50=q[2], p99=q[3], max=q[4]))
    return pd.DataFrame(rows)


def change_rows(key, kind, pos, base, new):
    rows = []
    for f in F2_FEATS:
        b, n = base[f], new[f]
        fb, fn = np.isfinite(b), np.isfinite(n)
        tr = "both_ok" if fb and fn else ("ok_to_nan" if fb else ("nan_to_ok" if fn else "both_nan"))
        a = n - b if fb and fn else np.nan
        rows.append(dict(**key, kind=kind, pos=pos, feature=f, base=b, new=n, abs_change=a, rel_change=a / abs(b) if fb and fn and abs(b) > 1e-12 else np.nan,
                         transition=tr))
    return rows


def sens_summary(S, Sp):
    if not len(S):
        return pd.DataFrame()
    S = S[S.transition != "skipped"].merge(Sp[KEY + ["tier", "n_nn"]], on=KEY, how="left")
    S["nn_bin"] = F1.nn_bin(S["n_nn"])
    rows = []
    for g, d in S.groupby(["feature", "kind", "dataset", "tier", "nn_bin"]):
        ar = d["rel_change"].abs().dropna()
        rows.append(dict(zip(["feature", "kind", "dataset", "tier", "nn_bin"], g), n=len(d), n_both_ok=int((d.transition == "both_ok").sum()),
                         n_ok_to_nan=int((d.transition == "ok_to_nan").sum()), n_nan_to_ok=int((d.transition == "nan_to_ok").sum()),
                         abs_rel_p50=ar.quantile(0.5) if len(ar) else np.nan, abs_rel_p90=ar.quantile(0.9) if len(ar) else np.nan,
                         abs_rel_p99=ar.quantile(0.99) if len(ar) else np.nan, abs_rel_max=ar.max() if len(ar) else np.nan))
    return pd.DataFrame(rows)


def reason_counts(Rs):
    L = Rs.melt(id_vars=["dataset", "tier"], value_vars=["why_" + f for f in F2_FEATS], var_name="feature", value_name="reason")
    L["feature"] = L["feature"].str[4:]
    return L.groupby(["dataset", "tier", "feature", "reason"]).size().rename("n").reset_index()


# ============================================================ 환자 단위 작업
def patient_task(args):
    """환자 하나의 창들. 입력: (keys, 피크, ctx, 민감도 여부, 보간 주파수). 변형 = F1과 같은 함수·같은 rng 순서(remove -> add -> shift)."""
    keys, peaks, ctxs, sens, rate = args
    out = []
    for key, pk, ctx, s in zip(keys, peaks, ctxs, sens):
        res = window_f2(pk, ctx, rate)
        srows, prows = [], []
        if s:
            rng = F1.win_rng(key)
            for kind in SENS_KINDS:
                q, pos = F1.perturb(pk, ctx, kind, rng)
                if q is None:
                    srows.append(dict(**key, kind=kind, pos=pos, feature="", base=np.nan, new=np.nan, abs_change=np.nan, rel_change=np.nan,
                                      transition="skipped"))
                    prows.append(dict(**key, kind=kind, pos=pos, skipped=True))
                    continue
                rn = window_f2(q, ctx, rate)
                srows += change_rows(key, kind, pos, res["values"], rn["values"])
                prows.append(dict(**key, kind=kind, pos=pos, skipped=False))
        out.append((key, res, srows, prows))
    return out


def tasks_for(W, off, pk, sens_keys, rate):
    return [(k, p, c, s, rate) for k, p, c, s in F1.tasks_for(W, off, pk, sens_keys)]


def expected_schemas():
    base = KEY + ["t_start", "tier"]
    return {"features_F2": base + [PFX + f for f in F2_FEATS], "reasons_F2": base + ["why_" + f for f in F2_FEATS], "spectral_F2": base + SPEC_KEYS}


def schema_mismatch(name, df):
    exp, got = expected_schemas()[name], list(df.columns)
    if got == exp:
        return ""
    return f"추가 {[c for c in got if c not in exp][:5]} 누락 {[c for c in exp if c not in got][:5]} 순서 {'다름' if set(got) == set(exp) else '-'}"


def frames(results, W):
    feat, rsn, spec, ind, sens, prs, msgs = [], [], [], [], [], [], {}
    for key, res, srows, prows in results:
        feat.append({**key, **{PFX + f: res["values"][f] for f in F2_FEATS}})
        rsn.append({**key, **{"why_" + f: res["reasons"][f] for f in F2_FEATS}})
        spec.append({**key, **res["spec"]})
        ind.append({**key, **{"ind_" + f: res["indep"][f] for f in F2_FEATS}})
        sens += srows
        prs += prows
        for m in res["msgs"]:
            msgs[m] = msgs.get(m, 0) + 1
    base = W[KEY + ["t_start", "tier"]]
    srt = lambda d: d.sort_values(KEY, kind="stable").reset_index(drop=True)  # noqa: E731
    Fe = srt(base.merge(pd.DataFrame(feat), on=KEY, how="left"))
    Rs = srt(base.merge(pd.DataFrame(rsn), on=KEY, how="left"))
    Sp = srt(base.merge(pd.DataFrame(spec), on=KEY, how="left"))
    for c in INT_SPEC:
        Sp[c] = Sp[c].astype("int64")
    return (Fe, Rs, Sp, srt(pd.DataFrame(ind)), pd.DataFrame(sens), pd.DataFrame(prs),
            pd.DataFrame(sorted(msgs.items()), columns=["message", "n_windows"]))


# ============================================================ 실행
def run(args):
    with warnings.catch_warnings(record=True) as run_w:
        warnings.simplefilter("default")
        return _run(args, run_w)


def _run(args, run_w):
    frozen, f1p, f1r = Path(args.frozen), Path(args.f1_proc), Path(args.f1_res)
    out_p, out_r = Path(args.out_proc) / f"features_F2_{args.tag}", Path(args.out_res) / f"hrv_f2_{args.tag}"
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
    inputs = {f"frozen/{f}": frozen / f for f in F1.INPUT_FILES}
    inputs.update({f"F1/{ds}/continuity_F1.csv.gz": f1p / ds / "continuity_F1.csv.gz" for ds in DATASETS})
    inputs.update({"F1/manifest.json": f1p / "manifest.json", "F1res/sensitivity_perturb.csv": f1r / "sensitivity_perturb.csv"})
    h0 = {k: DF.sha256_file(p) for k, p in inputs.items()}
    W, F0, off, pk = F1.load(frozen, patients)
    S0 = F1.sens_sample(W, args.sens_n)
    sens_keys = set(S0[KEY].itertuples(index=False, name=None))
    tasks = tasks_for(W, off, pk, sens_keys, args.interp_rate)
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            parts = list(ex.map(patient_task, tasks))
    else:
        parts = [patient_task(t) for t in tasks]
    Fe, Rs, Sp, Iv, S, Pr, Msg = frames([x for p in parts for x in p], W)
    # Y12 부분: 시드 고정 무작위 REPRO_N창 직렬 재계산 행 비교
    rng = np.random.default_rng(SEED)
    sub = W.sort_values(KEY, kind="stable").reset_index(drop=True)
    sub = sub.iloc[np.sort(rng.choice(len(sub), size=min(args.repro_n, len(sub)), replace=False))]
    Fe2 = frames([x for t in tasks_for(sub, off, pk, set(), args.interp_rate) for x in patient_task(t)], sub)[0]
    ck = []

    def add(ds, name, exp, got, kind="stop"):
        ck.append(dict(dataset=ds, check=name, expected=exp, got=got, kind=kind, ok=(str(exp) == str(got)) if kind == "stop" else True))
    add("all", "Y12_repro_subset_rows_equal", True, DF.csv_bytes(Fe.merge(Fe2[KEY], on=KEY)) == DF.csv_bytes(Fe2))
    man0 = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    man1 = json.loads((f1p / "manifest.json").read_text(encoding="utf-8"))
    files = {}
    for ds in DATASETS:
        if ds not in set(W.dataset):
            continue
        Wd = W[W.dataset == ds].sort_values(KEY, kind="stable").reset_index(drop=True)
        Fd, Rd, Sd = (X[X.dataset == ds].reset_index(drop=True) for X in (Fe, Rs, Sp))
        add(ds, "Y2_rows_eq_windows", len(Wd), len(Fd))
        add(ds, "Y2_keys_eq_windows_order", True, bool((Fd[KEY].astype(str).to_numpy() == Wd[KEY].astype(str).to_numpy()).all()))
        add(ds, "Y2_tier_counts", str(Wd.tier.value_counts().sort_index().to_dict()), str(Fd.tier.value_counts().sort_index().to_dict()))
        add(ds, "Y3_no_label_cgm_cols", "[]", str([c for c in list(Fd.columns) + list(Rd.columns) + list(Sd.columns) if F1.label_like(c) and c not in KEY]))
        add(ds, "Y3_no_F0_F1_cols_in_F2", "[]", str([c for c in Fd.columns if c.startswith("M0_") or (c.startswith(PFX) and c[len(PFX):] in F1.F1_FEATS)]))
        for nm, X in (("features_F2", Fd), ("reasons_F2", Rd), ("spectral_F2", Sd)):
            add(ds, f"Y3_schema_{nm}", "", schema_mismatch(nm, X))
        j = Sd.merge(F0[F0.dataset == ds][KEY + ["M0_n_rr", "M0_n_nn"]], on=KEY, how="left")
        add(ds, "Y4_n_rr_eq_F0(mismatch)", 0, int((j.n_rr != j.M0_n_rr).sum()))
        add(ds, "Y4_n_nn_eq_F0(mismatch)", 0, int((j.n_nn != j.M0_n_nn).sum()))
        C1 = pd.read_csv(f1p / ds / "continuity_F1.csv.gz", dtype={"patient": str, "session": str, "record": str},
                         usecols=KEY + ["n_rr", "n_nn", "n_excl", "n_internal_breaks"])
        jc = Sd[KEY + ["n_rr", "n_nn", "n_excl", "n_internal_breaks"]].merge(C1, on=KEY, how="left", suffixes=("", "_f1"))
        add(ds, "Y5_keys_found_in_F1(missing)", 0, int(jc.n_rr_f1.isna().sum()))
        for c in ("n_rr", "n_nn", "n_excl", "n_internal_breaks"):
            add(ds, f"Y5_{c}_eq_F1(mismatch)", 0, int((jc[c] != jc[f"{c}_f1"]).sum()))
        add(ds, "Y5_gap_zero_iff_no_breaks(mismatch)", 0, int(((Sd.n_internal_breaks > 0) != (Sd.total_gap_s > 0)).sum()))
        for c in ("n_internal_breaks", "max_gap_s"):
            add(ds, f"Y5_report_windows_with_{c}", "report", int((Sd[c] > 0).sum()), kind="report")
        comp = Sd[Sd.n_segments >= 0]
        add(ds, "Wb_n_segments_eq3(mismatch)", 0, int((comp.n_segments != 3).sum()))
        add(ds, "Wb_unused_samples_le2(mismatch)", 0, int((comp.welch_unused_samples > 2).sum()))
        add(ds, "Wb_rule_nk_default_iff_default3seg(mismatch)", 0, int(((comp.overlap_rule == "nk_default") != (comp.n_segments_default == 3)).sum()))
        add(ds, "Wb_default3seg_eq_hrv_frequency(differs)", 0, int((Sd.default_cmp == "differs").sum()))
        add(ds, "Wb_report_default_cmp", "report", str(Sd.default_cmp.value_counts().sort_index().to_dict()), kind="report")
        add(ds, "Wb_report_overlap_rule", "report", str(comp.overlap_rule.value_counts().sort_index().to_dict()), kind="report")
        add(ds, "Wb_report_used_frac_lt0.9999(windows)", "report", int((comp.welch_used_frac < USED_FRAC_REPORT).sum()), kind="report")
        add(ds, "Wb_report_min_used_frac", "report", float(comp.welch_used_frac.min()) if len(comp) else np.nan, kind="report")
        bad, unk = y7_consistency(Fd, Rd)
        add(ds, "Y7_nan_eq_reason_not_ok(mismatch cells)", 0, bad)
        add(ds, "Y7_reason_in_allowed_set(unknown cells)", 0, unk)
        add(ds, "Y7_nk_nan(unexplained cells)", 0, int(sum((Rd["why_" + f] == "nk_nan").sum() for f in F2_FEATS)))
        add(ds, "Y7_nk_error(cells)", 0, int(sum((Rd["why_" + f] == "nk_error_frequency").sum() for f in F2_FEATS)))
        add(ds, "Y8_inf_stored", 0, int(sum(np.isinf(Fd[PFX + f].to_numpy(float)).sum() for f in F2_FEATS)))
        add(ds, "Y13_F0_hash_eq_frozen_manifest", man0["outputs"][f"{ds}/features_F0.csv.gz"]["sha256"], DF.sha256_file(frozen / ds / "features_F0.csv.gz"))
        add(ds, "Y13_F1_continuity_hash_eq_F1_manifest", man1["outputs"][f"{ds}/continuity_F1.csv.gz"]["sha256"],
            DF.sha256_file(f1p / ds / "continuity_F1.csv.gz"))
        files[f"{ds}/features_F2.csv.gz"] = DF.gzip_bytes(DF.csv_bytes(Fd))
        files[f"{ds}/reasons_F2.csv.gz"] = DF.gzip_bytes(DF.csv_bytes(Rd))
        files[f"{ds}/spectral_F2.csv.gz"] = DF.gzip_bytes(DF.csv_bytes(Sd))
    C6 = indep_compare(Fe, Iv)
    c6s = C6.groupby(["dataset", "feature", "cls"]).agg(n=("cls", "size"), max_abs=("abs_diff", "max"), max_rel=("rel_diff", "max")).reset_index()
    for ds in sorted(set(C6.dataset)):
        d6 = C6[C6.dataset == ds]
        add(ds, "Y6_nan_mismatch", 0, int((d6.cls == "nan_mismatch").sum()))
        add(ds, "Y6_value_mismatch", 0, int((d6.cls == "value_mismatch").sum()))
    IV = identity_violations(Fe)
    add("all", "Y8_identity_violations", 0, int(IV.n_violation.sum()))
    RV = range_report(Fe, Sp)
    add("all", "Y8_report_range_violations", "report", int(RV.n_violation.sum()), kind="report")
    CF = constant_features(Fe)
    add("all", "Y9_report_constant_features", "report", len(CF), kind="report")
    # Y11: 표본 키·변형 위치·건너뜀 = F1 기록(같은 환자 범위)
    P1 = pd.read_csv(f1r / "sensitivity_perturb.csv", dtype={"patient": str, "session": str, "record": str}, usecols=KEY + ["kind", "pos", "skipped"])
    P1 = P1.merge(W[KEY], on=KEY)
    srt = lambda d: d.sort_values(KEY + ["kind"], kind="stable").reset_index(drop=True)[KEY + ["kind", "pos", "skipped"]].astype(str)  # noqa: E731
    same11 = len(Pr) == len(P1) and (len(Pr) == 0 or bool((srt(Pr).to_numpy() == srt(P1).to_numpy()).all()))
    add("all", "Y11_perturb_eq_F1(same keys·kind·pos·skipped)", True, same11)
    add("all", "Y11_report_sens_windows", "report", int(S0.shape[0]), kind="report")
    out_p.mkdir(parents=True)
    for ds in DATASETS:
        if any(k.startswith(ds + "/") for k in files):
            (out_p / ds).mkdir()
    out_hash = {rel: DF.write_bytes(out_p / rel, b_) for rel, b_ in files.items()}
    h1 = {k: DF.sha256_file(p) for k, p in inputs.items()}
    for k in h0:
        add("all", f"Y1_input_unchanged:{k}", h0[k], h1[k])
    manifest = dict(tag=args.tag, frozen=str(frozen), f1_proc=str(f1p), f1_res=str(f1r), input_hashes=h0,
                    outputs={k: dict(sha256=v) for k, v in sorted(out_hash.items())}, features=F2_FEATS, prefix=PFX, bands=BANDS,
                    nk_call=dict(fn="hrv_frequency({'RRI','RRI_Time'})", interpolation_rate=args.interp_rate, **NK_KW,
                                 path="nk.intervals_process + nk.signal_power(공개 함수, hrv_frequency와 같은 단계·같은 파생 식)",
                                 other="NK 기본(ulf~vhf 대역, welch hann, nperseg·min_frequency 기본 규칙, nfft = 2 x nperseg, 평균 제거만, "
                                       "quadratic 보간), 겹침만 조정(noverlap = nperseg - (N - nperseg)//2, 항상 3구간, CJ 승인 B 방안)"),
                    meanings=dict(ULF="5분 창에서 PSD 칸 없음 -> 항상 NaN", VLF="min_frequency(약 4/T) 이상만 적분한 부분 VLF",
                                  TP="대역 nansum = 부분 VLF + LF + HF + VHF(제한 대역), 전체 분산 아님", LFn_HFn="분모 = 제한 대역 TP"),
                    rr_rule="F1과 같은 M0", reasons=REASONS, seed=SEED, sens=dict(n=args.sens_n, kinds=SENS_KINDS, rule="F1과 같은 표본·변형"),
                    code=DF.code_state(["scripts/features/hrv_f2.py", "scripts/features/hrv_f1.py", "scripts/features/hrv_features.py", "scripts/preprocessing/ecg_quality_pilot.py",
                                        "scripts/preprocessing/data_freeze.py"]),
                    versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, neurokit2=nk.__version__))
    (out_p / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True, default=str), encoding="utf-8")
    out_r.mkdir(parents=True)
    ckd = pd.DataFrame(ck)
    ckd.to_csv(out_r / "checks.csv", index=False, encoding="utf-8")
    c6s.to_csv(out_r / "indep_compare_summary.csv", index=False, encoding="utf-8")
    reason_counts(Rs).to_csv(out_r / "reason_counts.csv", index=False, encoding="utf-8")
    pd.concat([IV.assign(kind="identity_stop"), RV.assign(kind="range_report")]).to_csv(out_r / "range_report.csv", index=False, encoding="utf-8")
    CF.to_csv(out_r / "constant_features.csv", index=False, encoding="utf-8")
    success_strata(Fe, Sp).to_csv(out_r / "success_strata.csv", index=False, encoding="utf-8")
    parseval_summary(Sp).to_csv(out_r / "parseval_summary.csv", index=False, encoding="utf-8")
    usage_below(Sp).to_csv(out_r / "welch_usage_below.csv", index=False, encoding="utf-8")
    (out_r / "sensitivity_long.csv.gz").write_bytes(DF.gzip_bytes(DF.csv_bytes(S)))
    Pr.to_csv(out_r / "sensitivity_perturb.csv", index=False, encoding="utf-8")
    sens_summary(S, Sp).to_csv(out_r / "sensitivity_summary.csv", index=False, encoding="utf-8")
    Msg.to_csv(out_r / "nk_warnings.csv", index=False, encoding="utf-8")
    pw = pd.DataFrame([dict(phase="import", file=f, line=ln, category=c, message=m, source=warn_source(f)) for f, ln, c, m in IMPORT_WARNINGS] +
                      [dict(phase="run", file=w_.filename, line=w_.lineno, category=w_.category.__name__, message=str(w_.message)[:120],
                            source=warn_source(w_.filename)) for w_ in run_w], columns=["phase", "file", "line", "category", "message", "source"])
    pw = pw.groupby(["phase", "source", "category", "file", "line", "message"]).size().rename("n").reset_index()
    pw.to_csv(out_r / "py_warnings.csv", index=False, encoding="utf-8")
    stop = ckd[ckd.kind == "stop"]
    info = dict(tag=args.tag, seconds=round(time.time() - t0, 1), n_windows=len(W), workers=args.workers, interp_rate=args.interp_rate,
                n_sens_windows=int(S0.shape[0]), checks_stop_pass=int(stop.ok.sum()), checks_stop_total=len(stop),
                created_utc=pd.Timestamp.now(tz="UTC").isoformat())
    (out_r / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_r / "report.md").write_text(f"# F2 HRV 주파수 특징({args.tag})\n\n- 중단 검사 {info['checks_stop_pass']}/{info['checks_stop_total']}, "
                                     f"{info['seconds']}초, 창 {len(W)}, 보간 {args.interp_rate} Hz\n\n" + DF.md_table(ckd) + "\n", encoding="utf-8")
    print(f"완료: 창 {len(W)}, 중단 검사 {info['checks_stop_pass']}/{info['checks_stop_total']}, {info['seconds']}초 -> {out_p}")
    if (~stop.ok).any():
        print(stop[~stop.ok].to_string())
        return 1
    return 0


def compare(args):
    """Y12 전체 재현성: 두 태그 산출 파일 바이트 비교(manifest 제외). 출력: 다른 파일 수(0이면 통과)."""
    a, b = Path(args.out_proc) / f"features_F2_{args.a}", Path(args.out_proc) / f"features_F2_{args.b}"
    names = sorted({p.relative_to(a).as_posix() for p in a.rglob("*.csv.gz")} | {p.relative_to(b).as_posix() for p in b.rglob("*.csv.gz")})
    diff = [n for n in names if not ((a / n).exists() and (b / n).exists() and (a / n).read_bytes() == (b / n).read_bytes())]
    for n in names:
        print(("[같음] " if n not in diff else "[다름] ") + n)
    print(f"재현성 비교: {len(names) - len(diff)}/{len(names)} 파일 바이트 같음")
    return 1 if diff or not names else 0


# ============================================================ 합성 신호(selftest·설정 비교 공용)
def synth_rr(fun, dur_s=300.0, t0=0.0):
    """연속 RR 함수 fun(t)[ms]를 박동 끝 시각에서 표본화한 합성 RR. t_i = t_{i-1} + fun(t_i)/1000(고정점 4회).
    출력: (rr ms, 끝 시각 초) = NK 입력 형식. 양자화 없음(보간·Welch·적분 오차만 보려는 목적)."""
    rr, tk, t = [], [], t0
    while t < t0 + dur_s:
        x = t + fun(t) / 1000
        for _ in range(4):
            x = t + fun(x) / 1000
        rr.append(fun(x))
        tk.append(x)
        t = x
    return np.array(rr, float), np.array(tk, float)


def sines(m=800.0, comps=(), trend=0.0, dur_s=300.0):
    """RR(t) = m + sum A sin(2 pi f t + ph) + trend x (t/dur - 0.5). comps = [(A ms, f Hz, ph)]."""
    return lambda t: m + sum(A * np.sin(2 * np.pi * f * t + ph) for A, f, ph in comps) + trend * (t / dur_s - 0.5)


def to_peaks(rrk, tk, ctx_s=20):
    """합성 RR 끝 시각 -> 4 ms 격자 피크(맥락 ctx_s초 앞에 800 ms 간격 피크 추가). 실데이터 경로(M0·양자화) 확인용."""
    body = np.round((tk + ctx_s) * FS).astype("int64")
    # 첫 RR 시작 피크를 맥락 끝(ctx) 1샘플 앞에 둬서 맥락 쪽 RR이 창 RR(끝 >= ctx)에 들어가지 않게 한다(첫 RR 4 ms 길어짐)
    first = int(round((tk[0] - rrk[0] / 1000 + ctx_s) * FS)) - 1
    pre = np.arange(first, -1, -200)[::-1]
    return np.concatenate([pre, body]), ctx_s * FS


def drop_span(rrk, tk, t_lo, gap_s):
    """[t_lo, t_lo + gap_s] 안에서 끝나는 RR을 빼서 내부 공백을 만든다(제외 RR 모사). 출력: (rr, t)."""
    keep = ~((tk > t_lo) & (tk <= t_lo + gap_s))
    return rrk[keep], tk[keep]


def theory_budget():
    """Y14 이론값 오차 예산(실행 전 고정). 사인 RR 성분 A ms의 단측 PSD 적분 = A^2/2.
    오차원: (1) 2차 보간(박동 간격 약 0.8초로 표본화한 0.25 Hz 성분의 보간 진폭 오차), (2) Hann 창 누설(주엽 반폭 2/구간길이 = 약 0.013 Hz,
    성분이 대역 경계에서 주엽 반폭 이상 떨어져 있으면 대역 밖 누설은 측엽 수준), (3) nfft = 2 x nperseg 격자(약 0.0033 Hz)의 사다리꼴 적분과
    [하한, 상한) 경계 칸 처리. 합쳐서 상대 오차 5% 이내, 주파수 최대 칸 위치는 성분 주파수 ±1 격자 칸으로 둔다."""
    return THEORY_REL_TOL


# ============================================================ 합성 설정 비교(100 vs 4 Hz, 추세 제거 없음 vs 선형)
SYN_SCEN = {
    "lf_hf": dict(comps=[(30, 0.1), (20, 0.25)], trend=0.0, gap=0.0, quant=False, theory=dict(LF=450.0, HF=200.0)),
    "lf_hf_q4ms": dict(comps=[(30, 0.1), (20, 0.25)], trend=0.0, gap=0.0, quant=True, theory=dict(LF=450.0, HF=200.0)),
    "lf_hf_trend60": dict(comps=[(30, 0.1), (20, 0.25)], trend=60.0, gap=0.0, quant=False, theory=dict(LF=450.0, HF=200.0)),
    "lf_hf_gap10": dict(comps=[(30, 0.1), (20, 0.25)], trend=0.0, gap=10.0, quant=False, theory=dict(LF=450.0, HF=200.0)),
    "lf_hf_gap30": dict(comps=[(30, 0.1), (20, 0.25)], trend=0.0, gap=30.0, quant=False, theory=dict(LF=450.0, HF=200.0)),
    "vlf_0p02": dict(comps=[(30, 0.02), (20, 0.25)], trend=0.0, gap=0.0, quant=False, theory=dict(VLF=450.0, HF=200.0)),
}
SYN_VARIANTS = [(100, None), (4, None), (100, "linear"), (4, "linear")]
SYN_SEEDS = 10


def synth_case(scen, seed):
    """시나리오·시드 -> (rr, t). 시드는 성분 위상만 바꾼다."""
    s = SYN_SCEN[scen]
    rng = np.random.default_rng([SEED, seed])
    comps = [(A, f, float(rng.uniform(0, 2 * np.pi))) for A, f in s["comps"]]
    rrk, tk = synth_rr(sines(comps=comps, trend=s["trend"]))
    if s["gap"]:
        rrk, tk = drop_span(rrk, tk, 150.0, s["gap"])
    if s["quant"]:
        pk, ctx = to_peaks(rrk, tk)
        rr, end, keep = F1.m0_rr(pk, ctx)
        rrk, tk, _ = F1.nk_input(rr, end, keep)
    return rrk, tk


def synthcompare(args):
    """합성 시나리오 x 설정 4종 x 시드 10. 추세 제거 없음은 NK와 독립 재계산을 둘 다 계산(일치 확인), 선형은 독립 재계산만(NK 기본 경로 아님).
    출력 폴더: results/v2/hrv_f2_synthcmp_<tag>/."""
    out = Path(args.out_res) / f"hrv_f2_synthcmp_{args.tag}"
    if out.exists():
        sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {out}")
    warnings.simplefilter("ignore", category=RuntimeWarning)
    rows = []
    for scen in SYN_SCEN:
        for seed in range(SYN_SEEDS):
            rrk, tk = synth_case(scen, seed)
            for rate, det in SYN_VARIANTS:
                t1 = time.perf_counter()
                iv, _, meta, _ = indep_spectrum(rrk, tk, rate, detrend=det)
                dt_ind = time.perf_counter() - t1
                nkv, dt_nk, nk_diff = {}, np.nan, np.nan
                if det is None:
                    t1 = time.perf_counter()
                    nkv, err, _ = nk_freq(rrk, tk, rate)
                    dt_nk = time.perf_counter() - t1
                    nk_diff = max((abs(nkv[f] - iv[f]) / max(abs(iv[f]), 1e-300) for f in F2_FEATS if np.isfinite(iv[f]) and np.isfinite(nkv[f])), default=np.nan)
                r = dict(scenario=scen, seed=seed, interp_rate=rate, detrend=det or "none", n_rr=len(rrk), sec_indep=dt_ind, sec_nk=dt_nk,
                         nk_vs_indep_max_rel=nk_diff, **{f: iv[f] for f in F2_FEATS},
                         **{k: meta[k] for k in ("min_frequency_hz", "nperseg", "n_segments", "grid_df_hz", "res_rayleigh_hz", "res_hann_enbw_hz",
                                                  "vlf_lo_eff_hz", "parseval_full_ratio", "tp_over_full")})
                for b, th in SYN_SCEN[scen]["theory"].items():
                    r[f"theory_{b}"] = th
                    r[f"relerr_{b}"] = (iv[b] - th) / th
                rows.append(r)
    R = pd.DataFrame(rows)
    # 같은 시드·설정의 기준 시나리오(lf_hf) 대비 차이: 양자화·추세·공백 영향
    base = R[R.scenario == "lf_hf"].set_index(["seed", "interp_rate", "detrend"])
    recs = R.to_dict("records")
    for f in ("LF", "HF", "LFHF", "VLF"):
        R[f"rel_vs_clean_{f}"] = [(r[f] - base.loc[(r["seed"], r["interp_rate"], r["detrend"]), f]) / base.loc[(r["seed"], r["interp_rate"], r["detrend"]), f]
                                  if r["scenario"].startswith("lf_hf") else np.nan for r in recs]
    # 같은 시나리오·시드에서 4 Hz vs 100 Hz 차이(추세 제거 같을 때)
    key = R.set_index(["scenario", "seed", "detrend", "interp_rate"])
    for f in ("LF", "HF", "LFHF", "VLF", "TP"):
        R[f"rel_4_vs_100_{f}"] = [(r[f] - key.loc[(r["scenario"], r["seed"], r["detrend"], 100), f]) / key.loc[(r["scenario"], r["seed"], r["detrend"], 100), f]
                                  if r["interp_rate"] == 4 else np.nan for r in recs]
    agg = {c: ["median", lambda x: np.nanmax(np.abs(x))] for c in R.columns if c.startswith(("relerr_", "rel_vs_clean_", "rel_4_vs_100_"))}
    agg.update(sec_indep=["median"], sec_nk=["median"], nk_vs_indep_max_rel=["max"], parseval_full_ratio=["min", "max"], tp_over_full=["min", "max"],
               min_frequency_hz=["median"], nperseg=["median"], n_segments=["min", "max"], grid_df_hz=["median"], res_hann_enbw_hz=["median"],
               vlf_lo_eff_hz=["median"])
    Sm = R.groupby(["scenario", "interp_rate", "detrend"]).agg(agg)
    Sm.columns = [f"{a}_{'absmax' if b.startswith('<lambda') else b}" for a, b in Sm.columns]
    Sm = Sm.reset_index()
    # NK에 detrend 인자를 넘길 수 있는지(소스상 signal_power -> scipy welch로도 전달될 수 있어 직접 확인, 결과만 기록)
    rrk, tk = synth_case("lf_hf", 0)
    _, err, _ = nk_freq_default(rrk, tk, 100, detrend="linear")
    out.mkdir(parents=True)
    R.to_csv(out / "synth_runs.csv", index=False, encoding="utf-8")
    Sm.to_csv(out / "synth_summary.csv", index=False, encoding="utf-8")
    (out / "nk_detrend_kwarg.txt").write_text(f"nk.hrv_frequency(..., detrend='linear') -> {err or '오류 없음'}\n", encoding="utf-8")
    (out / "report.md").write_text("# F2 합성 설정 비교\n\n" + DF.md_table(Sm.round(6)) + f"\n\n- NK detrend 인자: {err or '오류 없음'}\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    print(Sm.round(5).to_string())
    print(f"NK detrend 인자: {err or '오류 없음'}")
    print(f"저장: {out}")
    return 0


# ============================================================ selftest(합성, 임시 폴더만)
def selftest():
    fails, n = [], [0]

    def ok(name, cond):
        n[0] += 1
        print(("[OK] " if cond else "[실패] ") + name)
        if not cond:
            fails.append(name)
    warnings.simplefilter("ignore", category=RuntimeWarning)
    tol = theory_budget()
    clean = sines(comps=[(30, 0.1, 0.3), (20, 0.25, 1.1)])
    rrk, tk = synth_rr(clean)
    # (1) NK 출력 열·버전
    o = nk.hrv_frequency({"RRI": rrk, "RRI_Time": tk}, **NK_KW)
    ok("NK 0.2.13 hrv_frequency 출력 10개(열 이름·순서)", nk.__version__ == NK_VERSION and [c[4:] for c in o.columns] == F2_FEATS)
    # (2) 독립 재계산 = NK(100·4 Hz, normalize False·True)
    for rate in (100, 4):
        nkv, err, _ = nk_freq(rrk, tk, rate)
        iv, _, meta, _ = indep_spectrum(rrk, tk, rate)
        ok(f"독립 재계산 = NK({rate} Hz, normalize False): 10개 classify = match/both_nan", not err and
           all(classify_indep(nkv[f], iv[f]) in ("match", "both_nan") for f in F2_FEATS))
        o2 = nk.hrv_frequency({"RRI": rrk, "RRI_Time": tk}, psd_method="welch", normalize=True, interpolation_rate=rate)
        iv2d, _, _, _ = indep_spectrum(rrk, tk, rate, normalize=True, overlap="nk_default")
        ok(f"독립 재계산(NK 기본 겹침) = NK hrv_frequency({rate} Hz, normalize True)",
           all(classify_indep(float(o2[f"HRV_{f}"].iloc[0]), iv2d[f]) in ("match", "both_nan") for f in F2_FEATS))
        iv2, _, _, _ = indep_spectrum(rrk, tk, rate, normalize=True)
        ok(f"정규화 불변: LFHF·LFn·HFn 같음, 대역 파워 비 = PSD 최댓값({rate} Hz)",
           all(close(iv[f], iv2[f]) for f in ("LFHF", "LFn", "HFn")) and close(iv["LF"] / iv2["LF"], iv["HF"] / iv2["HF"]))
    # (3) Welch 설정·격자·분해능(300초 창)
    iv, raw, meta, (fq, ps) = indep_spectrum(rrk, tk, 100)
    T = tk[-1] - tk[0]
    ok("Welch 설정: min_f = 4/T(±1e-4), nperseg = 약 N/2(±1), 구간 3개, nfft = 2 x nperseg, 기본 겹침 = nperseg//2, 규칙 기록",
       abs(meta["min_frequency_hz"] - 4 / T) < 1e-4 and abs(meta["nperseg"] - meta["interp_n"] / 2) <= 1 and meta["n_segments"] == 3
       and meta["nfft"] == 2 * meta["nperseg"] and meta["noverlap_default"] == meta["nperseg"] // 2
       and meta["overlap_rule"] in ("nk_default", "adjusted"))
    # 조건부 규칙 검증(T를 바꿔 가며 40가지 x 100·4 Hz): 구간 수 = SciPy 실제 구간 수(적용·기본 둘 다), 항상 3구간·빠지는 표본 <= 2,
    # 기본 3구간 창 = NK 기본 겹침 그대로·결과 = hrv_frequency(10개), 기본 2구간 창(약 75% 사용) = 조정·NK 공개 함수 = 독립 재계산
    sx_ok, b3, unused_ok, frac_ok, same3, fix2, n2, n3 = True, True, True, True, True, True, 0, 0
    unused_seen = set()
    for cut in range(0, 40):
        rr_c, tk_c = rrk[: len(rrk) - cut], tk[: len(tk) - cut]
        for rate in (100, 4):
            _, y = interp_rr(rr_c, tk_c, rate)
            c = welch_config(len(y), rate)
            for nov, nseg in ((c["noverlap"], c["n_segments"]), (c["noverlap_default"], c["n_segments_default"])):
                sx = scipy.signal.spectrogram(y - y.mean(), fs=rate, window="hann", nperseg=c["nperseg"], noverlap=nov, nfft=c["nfft"],
                                              detrend=False, scaling="density", mode="psd")[2]
                sx_ok &= sx.shape[1] == nseg
            b3 &= c["n_segments"] == 3
            unused_ok &= 0 <= c["welch_unused_samples"] <= 2
            unused_seen.add(c["welch_unused_samples"])
            if rate == 100:
                frac_ok &= c["welch_used_frac"] >= USED_FRAC_REPORT
            pv, perr, _ = nk_freq(rr_c, tk_c, rate)
            if c["n_segments_default"] == 3:
                n3 += 1
                dv, derr, _ = nk_freq_default(rr_c, tk_c, rate)
                same3 &= c["overlap_rule"] == "nk_default" and c["noverlap"] == c["noverlap_default"] and not perr and not derr and \
                    all(classify_indep(pv[f], dv[f]) in ("match", "both_nan") for f in F2_FEATS)
            else:
                n2 += 1
                ivc = indep_spectrum(rr_c, tk_c, rate)[0]
                fix2 &= c["n_segments_default"] == 2 and c["overlap_rule"] == "adjusted" and abs(c["welch_used_frac_default"] - 0.75) < 0.01 and \
                    all(classify_indep(pv[f], ivc[f]) in ("match", "both_nan") for f in F2_FEATS)
    ok(f"Welch 구간 수 = SciPy 실제 구간 수(B·NK 기본, 80사례)", sx_ok)
    ok(f"조건부: 80사례 모두 3구간, 빠지는 표본 <= 2(관측 {sorted(unused_seen)}), 100 Hz(N 약 2.7만~3만) 사용률 >= 99.99%",
       b3 and unused_ok and frac_ok and 2 in unused_seen)
    ok(f"조건부: 기본 3구간 {n3}사례(빠지는 표본 2개 사례 포함) NK 기본 겹침 유지, 결과 = hrv_frequency(10개)", n3 > 0 and same3)
    ok(f"조건부: 기본 2구간(사용 약 75%) {n2}사례만 겹침 조정해 3구간, NK 공개 함수 = 독립 재계산", n2 > 0 and fix2)
    # 사용률 보고 집계: 짧은 관측 범위 창(N 작음)은 빠진 표본 1~2개만으로 99.99% 미달 -> 원인 unused_k_short_span, 제외 없음
    rr_s, tk_s = synth_rr(clean, dur_s=60)
    shorts = []
    for cut in range(0, 6):
        _, y = interp_rr(rr_s[: len(rr_s) - cut], tk_s[: len(tk_s) - cut], 100)
        c = welch_config(len(y), 100)
        shorts.append(dict(dataset="x", tier="A", interp_n=len(y), span_s=60.0, n_nn=70, edge_excl_start_s=0.0, edge_excl_end_s=0.0,
                           total_gap_s=0.0, **{k: c[k] for k in ("n_segments", "welch_used_frac", "welch_unused_samples")}))
    UB = usage_below(pd.DataFrame(shorts))
    n_below = sum(r["welch_used_frac"] < USED_FRAC_REPORT for r in shorts)
    ok(f"사용률 미달 집계: 60초 범위 {n_below}창이 원인 unused_k_short_span으로 집계, 실제 N 기록", n_below > 0
       and int(UB.n_windows.sum()) == n_below and set(UB.cause) <= {"unused_1_short_span", "unused_2_short_span"} and UB.N_max.max() < 20000)
    # 마지막 75초 HF 진폭 증가(20 -> 40 ms): 기본 2구간 창은 변화를 놓치고 B는 이웃 창과 이어지는지
    last75 = lambda t: 800 + 30 * np.sin(2 * np.pi * 0.1 * t) + (20 + 20 * (t > 225)) * np.sin(2 * np.pi * 0.25 * t + 1.0)  # noqa: E731
    rr7, tk7 = synth_rr(last75)
    hf_b, hf_d, segs = [], [], []
    for cut in range(0, 16):
        rr_c, tk_c = rr7[: len(rr7) - cut], tk7[: len(tk7) - cut]
        hf_b.append(nk_freq(rr_c, tk_c, 100)[0]["HF"])
        hf_d.append(nk_freq_default(rr_c, tk_c, 100)[0]["HF"])
        _, y = interp_rr(rr_c, tk_c, 100)
        segs.append(welch_config(len(y), 100)["n_segments_default"])
    i2 = [i for i in range(1, 16) if segs[i] == 2 and segs[i - 1] == 3]
    ok(f"마지막 75초 변화: 기본 2구간 창 HF {hf_d[i2[0]]:.1f}(이웃 3구간 {hf_d[i2[0] - 1]:.1f}), B {hf_b[i2[0]]:.1f} -> B는 이웃과 3% 안, 기본은 20% 넘게 낮음"
       if i2 else "마지막 75초 변화: 기본 2구간 사례 없음", bool(i2) and abs(hf_b[i2[0]] / hf_b[i2[0] - 1] - 1) < 0.03
       and hf_d[i2[0]] < 0.8 * hf_d[i2[0] - 1])
    # [정보] Hann 끝부분 가중치(B, 300초 100 Hz): 시각별 유효 가중 = 덮는 구간의 Hann^2 합, 마지막 75초·마지막 10초 비중
    c = welch_config(30000, 100)
    w2 = scipy.signal.get_window("hann", c["nperseg"]) ** 2
    wt = np.zeros(30000)
    for k in range(c["n_segments"]):
        st = k * (c["nperseg"] - c["noverlap"])
        wt[st: st + c["nperseg"]] += w2
    tot = wt.sum()
    print(f"[정보] Hann 유효 가중 비중(B, 300초): 마지막 75초 {wt[-7500:].sum() / tot:.3f}(시간 비중 0.250), 마지막 30초 {wt[-3000:].sum() / tot:.3f}"
          f"(0.100), 마지막 10초 {wt[-1000:].sum() / tot:.4f}(0.033), 처음 75초 {wt[:7500].sum() / tot:.3f}")
    ok("Hann 끝부분 가중치: 마지막 75초 유효 가중 비중 < 시간 비중 0.25(한계 기록용)", wt[-7500:].sum() / tot < 0.25)
    ok("격자 간격 = SciPy 출력 주파수 간격, 분해능 = fs/nperseg·Hann 1.5칸", close(meta["grid_df_hz"], fq[1] - fq[0])
       and close(meta["res_rayleigh_hz"], 100 / meta["nperseg"]) and close(meta["res_hann_enbw_hz"], 1.5 * 100 / meta["nperseg"]))
    ok("보간 주파수와 무관: 4 Hz와 100 Hz의 min_f·격자 간격 거의 같음(±2%)",
       all(abs(indep_spectrum(rrk, tk, 4)[2][k] / meta[k] - 1) < 0.02 for k in ("min_frequency_hz", "grid_df_hz")))
    # (4) ULF·부분 VLF·제한 TP
    nkv, err, _ = nk_freq(rrk, tk, 100)
    v, r = reasons_f2(nkv, err, raw, {b: meta[f"n_bins_{b}"] for b in BAND_NAMES})
    ok("5분 창 ULF: 칸 0 -> NaN, 사유 band_bins_lt2", meta["n_bins_ULF"] == 0 and np.isnan(v["ULF"]) and r["ULF"] == "band_bins_lt2")
    ok("부분 VLF: 실제 하한(첫 칸) >= min_f > 0.0033 Hz", meta["vlf_lo_eff_hz"] >= meta["min_frequency_hz"] > BANDS["VLF"][0])
    ok("TP = 부분 VLF + LF + HF + VHF(ULF NaN 제외 nansum)", close(v["TP"], v["VLF"] + v["LF"] + v["HF"] + v["VHF"]))
    # (5) Parseval: 전체 PSD 적분 = 약 보간 신호 분산, 제한 TP <= 전체
    ok(f"Parseval 전체: 전체 PSD 적분/분산 = {meta['parseval_full_ratio']:.4f}(0.95~1.05)", 0.95 <= meta["parseval_full_ratio"] <= 1.05)
    ok(f"Parseval 제한 대역: TP/전체 = {meta['tp_over_full']:.4f} <= 1", meta["tp_over_full"] <= 1 + 1e-9)
    # (6) Y14 이론값(양자화 없음): LF = 30^2/2, HF = 20^2/2, 최대 칸 위치
    for rate in (100, 4):
        iv, _, meta, (fq, ps) = indep_spectrum(rrk, tk, rate)
        e_lf, e_hf = iv["LF"] / 450 - 1, iv["HF"] / 200 - 1
        lfm = fq[(fq >= 0.04) & (fq < 0.15)][np.argmax(ps[(fq >= 0.04) & (fq < 0.15)])]
        hfm = fq[(fq >= 0.15) & (fq < 0.4)][np.argmax(ps[(fq >= 0.15) & (fq < 0.4)])]
        ok(f"Y14 이론값({rate} Hz): LF 오차 {e_lf:+.4f}·HF {e_hf:+.4f}(|오차| <= {tol}), 최대 칸 0.1·0.25 Hz ±1칸",
           abs(e_lf) <= tol and abs(e_hf) <= tol and abs(lfm - 0.1) <= meta["grid_df_hz"] + 1e-12 and abs(hfm - 0.25) <= meta["grid_df_hz"] + 1e-12)
    rr_h, tk_h = synth_rr(sines(comps=[(20, 0.25, 0.7)]))
    iv_h = indep_spectrum(rr_h, tk_h, 100)[0]
    ok(f"Y14 HF 단독: LF/HF 파워 비 {iv_h['LF'] / iv_h['HF']:.4f} < 0.02(대역 밖 누설 작음)", iv_h["LF"] / iv_h["HF"] < 0.02)
    # (7) 선형 추세 제거(비교 전용): 순수 직선은 제거 후 파워 거의 0, 추세 있는 신호에서 LF 이론값에 더 가까워짐
    rr_l, tk_l = synth_rr(sines(trend=60.0))
    _, _, ml, _ = indep_spectrum(rr_l, tk_l, 100, detrend="linear")
    ok(f"선형 추세 제거: 순수 직선 분산 {ml['interp_var']:.2e} < 1e-6", ml["interp_var"] < 1e-6)
    rr_t, tk_t = synth_rr(sines(comps=[(30, 0.1, 0.3), (20, 0.25, 1.1)], trend=60.0))
    e0 = abs(indep_spectrum(rr_t, tk_t, 100)[0]["VLF"])
    e1 = abs(indep_spectrum(rr_t, tk_t, 100, detrend="linear")[0]["VLF"])
    ok("추세 60 ms: 선형 추세 제거 후 VLF 감소(추세가 저주파로 새는 것 확인)", e1 < e0)
    # (8) 공백: 정보 기록, 창 버리지 않음
    rr_g, tk_g = drop_span(rrk, tk, 150.0, 10.0)
    pk_g, ctx = to_peaks(rr_g, tk_g)
    res = window_f2(pk_g, ctx)
    sp = res["spec"]
    # 피크 경로에서는 빠진 박동 자리가 긴 RR 하나(> 2000 ms, M0 제외)가 되므로 기대 공백 = 공백 앞뒤 남은 끝 시각 차(4 ms 격자 오차 허용)
    exp_gap = float(np.max(np.diff(tk_g)))
    ok(f"공백 10초: 내부 단절 1, 최대 공백 {sp['max_gap_s']:.3f}초 = 기대 {exp_gap:.3f}초(±0.01), 특징 유한(제외 없음)", sp["n_internal_breaks"] == 1
       and abs(sp["max_gap_s"] - exp_gap) <= 0.01 and all(np.isfinite(res["values"][f]) for f in ("LF", "HF", "LFHF", "TP")))
    ok("공백: gap_frac = 총 공백/길이, 매듭 간격 최대 >= 공백", close(sp["gap_frac"], sp["total_gap_s"] / sp["span_s"]) and sp["max_knot_dt_s"] >= sp["max_gap_s"])
    pk0, ctx0 = to_peaks(rrk, tk)
    r0 = window_f2(pk0, ctx0)
    ok("공백 없음: 단절 0·공백 0, 경계 제외 0", r0["spec"]["n_internal_breaks"] == 0 and r0["spec"]["total_gap_s"] == 0 and r0["spec"]["edge_excl_start_s"] == 0)
    ok("span_s = 첫~마지막 남은 RR 끝 시각 길이(피크 경로)", abs(r0["spec"]["span_s"] - (tk[-1] - tk[0])) < 0.01)
    ok(f"창 기록: default_cmp = {r0['spec']['default_cmp']}(same 또는 default_2seg), 3구간·빠지는 표본 <= 1",
       r0["spec"]["default_cmp"] in ("same", "default_2seg") and r0["spec"]["n_segments"] == 3 and r0["spec"]["welch_unused_samples"] <= 2)
    # (9) 사유: RR < 3, 짧은 창(대역 칸 부족 -> 파생 NaN), 상수 RR
    rs = window_f2(pk0[:3], 0)
    ok("RR < 3: 10개 no_rr_lt3·NaN", all(rs["reasons"][f] == "no_rr_lt3" for f in F2_FEATS) and all(np.isnan(x) for x in rs["values"].values()))
    rr30, tk30 = synth_rr(clean, dur_s=30)
    pk30, c30 = to_peaks(rr30, tk30)
    r30 = window_f2(pk30, c30)
    ok("30초 창: LF 칸 < 2 -> band_bins_lt2, LFHF·LFn = derived_input_nan, NK = 독립(Y6)", r30["reasons"]["LF"] == "band_bins_lt2"
       and r30["reasons"]["LFHF"] == r30["reasons"]["LFn"] == "derived_input_nan" and
       all(classify_indep(r30["values"][f], r30["indep"][f]) in ("match", "both_nan") for f in F2_FEATS))
    pc = np.arange(0, 320 * FS, 200, dtype="int64")
    rc = window_f2(pc, 20 * FS)
    # 상수 RR은 보간·평균 제거 뒤 부동소수 잔차(약 1e-27 ms^2)가 남아 NK도 NaN이 아닌 아주 작은 값을 낸다(정확히 0일 때만 band_power_zero)
    ok("상수 RR: 대역 파워 < 1e-20(부동소수 잔차), NK = 독립, inf 저장 0, NaN <=> 사유 != ok",
       all(rc["values"][b] < 1e-20 for b in ("VLF", "LF", "HF", "VHF")) and all(classify_indep(rc["values"][f], rc["indep"][f]) in ("match", "both_nan")
                                                                               for f in F2_FEATS)
       and all(not np.isinf(x) for x in rc["values"].values()) and all(np.isnan(rc["values"][f]) == (rc["reasons"][f] != "ok") for f in F2_FEATS))
    vv, rr_ = reasons_f2({**{f: 1.0 for f in F2_FEATS}, "LF": np.nan, "LFHF": np.nan, "LFn": np.nan}, "", {**{b: 1.0 for b in BAND_NAMES}, "LF": 0.0},
                         {b: 5 for b in BAND_NAMES})
    ok("칸이 있고 원 적분 정확히 0 -> band_power_zero, 파생 derived_input_nan", rr_["LF"] == "band_power_zero" and rr_["LFHF"] == "derived_input_nan")
    vv, rr_ = reasons_f2({**{f: 1.0 for f in F2_FEATS}, "LFHF": np.inf}, "", {b: 1.0 for b in BAND_NAMES}, {b: 5 for b in BAND_NAMES})
    ok("inf -> NaN·nonfinite", np.isnan(vv["LFHF"]) and rr_["LFHF"] == "nonfinite")
    vv, rr_ = reasons_f2({f: np.nan for f in F2_FEATS}, "X", {}, {})
    ok("NK 오류 -> 10개 nk_error_frequency", all(rr_[f] == "nk_error_frequency" for f in F2_FEATS))
    vv, rr_ = reasons_f2({**{f: 1.0 for f in F2_FEATS}, "HF": np.nan}, "", {**{b: 1.0 for b in BAND_NAMES}, "HF": 0.3}, {b: 5 for b in BAND_NAMES})
    ok("칸이 있고 파워 0도 아닌데 NaN -> nk_nan(설명 안 됨 = 중단 대상)", rr_["HF"] == "nk_nan")
    # (10) Y6 분류·Y8 항등식 고장 주입
    ok("Y6 분류: match·both_nan·nan_mismatch·value_mismatch", classify_indep(1.0, 1.0 + 1e-12) == "match" and classify_indep(np.nan, np.nan) == "both_nan"
       and classify_indep(1.0, np.nan) == "nan_mismatch" and classify_indep(1.0, 1.001) == "value_mismatch")
    Fe = pd.DataFrame([{**dict(dataset="x", patient="p", session="s", record="r", win=0), **{PFX + f: r0["values"][f] for f in F2_FEATS}}])
    ok("Y8 항등식: 정상 0건", int(identity_violations(Fe).n_violation.sum()) == 0)
    ok("Y8 항등식 고장 주입(LFHF 변조) 검출", int(identity_violations(Fe.assign(**{PFX + "LFHF": Fe[PFX + "LFHF"] * 1.01})).n_violation.sum()) == 1)
    # (11) Y11: F1과 같은 표본·같은 변형 위치
    k0 = dict(dataset="d", patient="p", session="s", record="r", win=0)
    pos2 = [p["pos"] for p in patient_task(([k0], [pk0], [ctx0], [True], 100))[0][3]]
    rng = F1.win_rng(k0)
    pos1 = [F1.perturb(pk0, ctx0, k, rng)[1] for k in SENS_KINDS]
    ok("Y11 변형 위치 = F1 규칙(같은 키·같은 rng 순서)", pos1 == pos2)
    # (12) 전체 실행 경로(합성 동결본 + 합성 F1 산출, 임시 폴더)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fz = F1.make_synth_frozen(td / "frozen")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            F1.run(argparse.Namespace(tag="s", workers=1, frozen=str(fz), patients="", allow_full=True, sens_n=2, repro_n=3,
                                      out_proc=str(td / "p"), out_res=str(td / "r")))
        common = dict(frozen=str(fz), patients="", allow_full=True, sens_n=2, repro_n=3, interp_rate=100, out_proc=str(td / "p"),
                      out_res=str(td / "r"), f1_proc=str(td / "p" / "features_F1_s"), f1_res=str(td / "r" / "hrv_f1_s"))
        rc1 = run(argparse.Namespace(tag="a", workers=1, **common))
        rc2 = run(argparse.Namespace(tag="b", workers=2, **common))
        ck = pd.read_csv(td / "r" / "hrv_f2_a" / "checks.csv")
        ok(f"합성 동결본 실행: 중단 검사 모두 통과({int(ck[ck.kind == 'stop'].ok.sum())}/{int((ck.kind == 'stop').sum())})",
           rc1 == 0 and rc2 == 0 and ck[ck.kind == "stop"].ok.all())
        ok("Y12 compare: workers 1 vs 2 산출 바이트 같음", compare(argparse.Namespace(a="a", b="b", out_proc=str(td / "p"))) == 0)
        ok("덮어쓰기 거부(같은 태그)", F1._raises(lambda: run(argparse.Namespace(tag="a", workers=1, **common))))
        Fe3 = pd.read_csv(td / "p" / "features_F2_a" / "physiocgm" / "features_F2.csv.gz", dtype={"patient": str, "session": str, "record": str})
        Rs3 = pd.read_csv(td / "p" / "features_F2_a" / "physiocgm" / "reasons_F2.csv.gz", dtype=str, keep_default_na=False)
        Sp3 = pd.read_csv(td / "p" / "features_F2_a" / "physiocgm" / "spectral_F2.csv.gz", nrows=0)
        ok("Y3 스키마: features·reasons·spectral = 허용 스키마", schema_mismatch("features_F2", Fe3) == "" and schema_mismatch("reasons_F2", Rs3) == ""
           and schema_mismatch("spectral_F2", Sp3) == "")
        ok("Y3 고장 주입(라벨 열 y 추가) 검출", schema_mismatch("features_F2", Fe3.assign(y=1)) != "" and F1.label_like("y"))
        ok("Y9: ULF 전부 NaN이 상수 특징 표에 기록", "ULF" in set(pd.read_csv(td / "r" / "hrv_f2_a" / "constant_features.csv").feature))
        Fe3.loc[0, PFX + "LF"] = np.nan
        ok("Y7 고장 주입(NaN인데 사유 ok) 검출", y7_consistency(Fe3, Rs3)[0] == 1)
        ok("사용률 미달 집계 파일 생성(열 구성)", list(pd.read_csv(td / "r" / "hrv_f2_a" / "welch_usage_below.csv").columns)[:4]
           == ["dataset", "tier", "cause", "n_windows"])
        ok("Parseval 요약 생성(전체 비율·제한 TP 비율 구분)", {"parseval_full_ratio", "tp_over_full"} <= set(pd.read_csv(td / "r" / "hrv_f2_a" / "parseval_summary.csv").metric))
        # Y11 고장 주입: F1 변형 기록의 위치 하나를 바꾸면 중단
        p1 = td / "r" / "hrv_f1_s" / "sensitivity_perturb.csv"
        P = pd.read_csv(p1)
        P.loc[P.index[0], "pos"] = P.loc[P.index[0], "pos"] + 1
        bad = td / "r_bad"
        (bad / "hrv_f1_s").mkdir(parents=True)
        P.to_csv(bad / "hrv_f1_s" / "sensitivity_perturb.csv", index=False)
        rc3 = run(argparse.Namespace(tag="c", workers=1, **{**common, "f1_res": str(bad / "hrv_f1_s")}))
        ck3 = pd.read_csv(td / "r" / "hrv_f2_c" / "checks.csv").set_index("check")
        ok("Y11 고장 주입(F1 변형 위치 다름) -> 중단 검사 실패", rc3 == 1 and not bool(ck3.loc["Y11_perturb_eq_F1(same keys·kind·pos·skipped)", "ok"]))
    print(f"selftest {'통과' if not fails else '실패'}: {n[0] - len(fails)}/{n[0]}")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description="v2 F2 HRV 주파수 특징(NeuroKit2 Welch, 동결본 입력, 라벨 미사용)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    s = sub.add_parser("synthcompare")
    s.add_argument("--tag", required=True)
    s.add_argument("--out-res", default=str(RES))
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--patients", default="")
    r.add_argument("--allow-full", action="store_true")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--interp-rate", type=float, default=INTERP_DEFAULT)
    r.add_argument("--sens-n", type=int, default=SENS_N)
    r.add_argument("--repro-n", type=int, default=REPRO_N)
    r.add_argument("--frozen", default=str(FROZEN))
    r.add_argument("--f1-proc", default=str(F1_PROC))
    r.add_argument("--f1-res", default=str(F1_RES))
    r.add_argument("--out-proc", default=str(PROC))
    r.add_argument("--out-res", default=str(RES))
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--out-proc", default=str(PROC))
    a = ap.parse_args()
    if a.cmd == "run" and a.interp_rate == int(a.interp_rate):
        a.interp_rate = int(a.interp_rate)
    sys.exit({"selftest": selftest, "synthcompare": synthcompare, "run": run, "compare": compare}[a.cmd](*([] if a.cmd == "selftest" else [a])))


if __name__ == "__main__":
    main()
