# E2(HRV) 통계(탐색적): 5분 창 HRV 12특징 -> 에피소드 - 대조 차이 -> 환자별 평균 -> PhysioCGM t CI + BH FDR
#
# 기준: docs/design-notes.md 결정 기록 2026-11-16 "E2(HRV) 통계 사전 등록"(효과값 확인 전, (1)~(13)).
#   대상·대조는 E1 주 조건 최종 대상(results/e1/hr_counts_20261115_a)을 그대로 쓴다. 재매칭 없음.
#   RR은 E1과 같은 C안(같은 조각 안 인접 후보 R피크 + 같은 5분 블록 안 연결 경계, 재연결 없음)으로 다시 만든다.
#
# 계산 순서:
#   1) 창 RR: E1 범위(84~375샘플) 밖 제외 -> 연속 구간(끝점 피크 공유) 안에서 직전에 남긴 RR보다 20% 넘게 다른 RR 제외
#   2) E2 유효 창 = E1 유효 창(pos = '1') + 정제 뒤 유효 RR 시간 >= 240초. 최소 관측은 E1 정의를 이 유효 창에 적용
#   3) 특징 12개(시간 4·주파수 4·비선형 4), 계산 불가는 그 특징만 NaN + 사유
#   4) 에피소드·대조 특징 = 계산 가능 창 동일 가중 평균, d = 에피소드 - 대조 평균, 환자별 평균, t CI, 양측 1표본 t검정, BH(q = 0.05)
#   5) 주 분석 = PhysioCGM 전체, 민감도 = <환자ID>·<환자ID> 제외, D1NAMO는 기술 보고만
#
# 사용법(레포 최상위, 가상환경):
#   python -B scripts/analysis/e2_hrv_stats.py selftest
#   python -B scripts/analysis/e2_hrv_stats.py check-patient --patient <환자ID> --out-results results/e2/check_<환자ID>_<날짜>_a
#       환자 1명의 창 특징만 계산(차이·통계 없음), 점검 범위 비교와 전체 실행 시간 추정
#   python -B scripts/analysis/e2_hrv_stats.py run --out-processed data/processed/e2/hrv_<날짜>_a --out-results results/e2/stats_<날짜>_a
#       무결성 검사(대상 수·키 중복·창 연결·E1 RR 개수 재현)에 문제가 하나라도 있으면 효과를 계산하지 않고 종료 코드 1.
#       --rel-ref prev 를 주면 정제 민감도 (나)(원래 순서의 바로 앞 RR 기준, 결정 기록 (14)). 기본 kept = (가) 주 분석
#   python -B scripts/analysis/e2_hrv_stats.py plot --out-results results/e2/stats_<날짜>_a --name <새 파일>.png
#       저장된 추정·환자 평균 표로 그림만 다시 그린다(같은 이름 파일이 있으면 중단)
#   출력 폴더가 이미 있으면 중단(덮어쓰기 없음).
# 입력(읽기만): results/e1/hr_counts_20261115_a/{funnel,episodes,controls_hr_stage}.csv,
#   data/processed/e1/hr_20261115_a/hr_blocks.csv, S1 run s1full_20261115_a의 segments.csv·rpeaks_candidate.csv(필요 열만)
# 읽지 않음: 원본 ECG·CGM·Accel·라벨 표·보호 자료
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
from e1_hr import FS, RR_LO, RR_HI, SEG_COLS, comparison_windows, as_bool  # noqa: E402  E1 창·RR 정의 그대로
from e1_stats_patient_mean import (EXPECT, MAIN, MAIN_DS, HR_RUN, load_targets, min_obs_ok,  # noqa: E402
                                   require_unique_keys, t_ci)

# ---------------------------------------------------------------------------
# E2 설정(결정 기록 2026-11-16 E2 사전 등록). 바꾸려면 결정 기록을 먼저 갱신한다
# ---------------------------------------------------------------------------
REL_DIFF_MAX = 0.20           # 직전에 남긴 RR 대비 상대 차이 상한(문헌 원문 미확인 운영 기준)
REL_REF_CHOICES = ("kept", "prev")   # (가) 주 분석 = kept, (나) 정제 민감도 = prev(결정 기록 (14))
MIN_RR_S = 240.0              # 정제 뒤 유효 RR 시간 합 하한(초)
FDR_Q = 0.05
def _pid(token):
    """공개 코드의 환자 ID 별칭(예: P01)을 비공개 설정(pid_aliases)의 실제 ID로 바꾼다. 설정이 없으면 별칭을 그대로 돌려준다(해당 환자 자료는 찾지 못한다)."""
    import sys as _sys
    from pathlib import Path as _Path
    for _b in _Path(__file__).resolve().parents:
        if (_b / "scripts" / "common" / "constants_v2.py").exists():
            if str(_b / "scripts" / "common") not in _sys.path:
                _sys.path.insert(0, str(_b / "scripts" / "common"))
            break
    import constants_v2 as _cv
    return _cv.pid(token)


SENS_EXCLUDE = (_pid("P01"), _pid("P02"))
LF_BAND, HF_BAND = (0.04, 0.15), (0.15, 0.4)   # neurokit2 기본값
SAMPEN_M, SAMPEN_R = 2, 0.2
DFA_SCALES = np.linspace(4, 11, 8).astype(int)
DFA_MIN_N = 12
NN50_MS = 50.0
S1_RUN = "s1full_20261115_a"
S1_DATA = REPO_ROOT / "data" / "processed" / "ecg_quality_s1" / S1_RUN
S1_REPORT = REPO_ROOT / "results" / "ecg_quality" / "s1" / S1_RUN
FEATURES = ["MeanNN", "SDNN", "RMSSD", "pNN50", "LF", "HF", "LFHF", "HFn", "SD1", "SD2", "SampEn", "DFA_alpha1"]
GROUP = dict(MeanNN="time", SDNN="time", RMSSD="time", pNN50="time", LF="frequency", HF="frequency", LFHF="frequency",
             HFn="frequency", SD1="nonlinear", SD2="nonlinear", SampEn="nonlinear", DFA_alpha1="nonlinear")
UNIT = dict(MeanNN="ms", SDNN="ms", RMSSD="ms", pNN50="%", LF="Lomb psd 단위", HF="Lomb psd 단위", LFHF="비", HFn="비",
            SD1="ms", SD2="ms", SampEn="", DFA_alpha1="")
# 환자 1명 시험 점검 범위(결정 기록 (13), 문헌 근거 없는 운영 점검값, 멈춤 판단용으로만 씀. 범위 밖 창을 빼지 않음)
CHECK_RANGE = dict(MeanNN=(333, 1500), SDNN=(5, 250), RMSSD=(3, 250), SD1=(2, 180), SD2=(5, 350), pNN50=(0, 100),
                   HFn=(0, 1), LFHF=(0.05, 20), SampEn=(0.1, 3), DFA_alpha1=(0.3, 1.8))
CHECK_OUT_FRAC = 0.05


def rd(p, **kw):
    return pd.read_csv(p, encoding="utf-8-sig", low_memory=False, **kw)


# ---------------------------------------------------------------------------
# 1. 세션 RR 목록(E1 C안과 같은 규칙, RR 하나하나를 남김)
# ---------------------------------------------------------------------------
def session_rr_table(seg, rp):
    """세션 하나의 RR 목록을 만든다(E1 session_block_rr과 같은 RR 집합).

    입력: seg — DataFrame[seg_idx, seg_start, rr_candidate_within_main, rr_candidate_link_prev_main]
          rp — DataFrame[seg_idx, peak_row]
    출력: DataFrame[block, start_row, end_row, rr(샘플)] — 같은 조각 안 인접 피크 RR(후보 조각만) +
          같은 5분 블록 안 연결 경계 RR. 범위 적용 전 목록이다
    """
    seg = seg.sort_values("seg_idx").reset_index(drop=True)
    n = len(seg)
    if not (seg["seg_idx"].to_numpy() == np.arange(n)).all():
        raise ValueError("seg_idx가 0..n-1 연속이 아님")
    rp = rp.sort_values("peak_row", kind="stable")
    k_of = rp["seg_idx"].to_numpy(np.int64)
    row = rp["peak_row"].to_numpy(np.int64)
    blk = pd.to_datetime(seg["seg_start"]).dt.floor("5min").to_numpy()
    within = as_bool(seg["rr_candidate_within_main"])
    link = as_bool(seg["rr_candidate_link_prev_main"])
    # 같은 조각 안 연속 피크(E1과 같은 정렬·판정)
    same = k_of[1:] == k_of[:-1]
    i0 = np.nonzero(same)[0]
    kk = k_of[i0 + 1]
    m = within[kk]
    a, b, kk = row[i0][m], row[i0 + 1][m], kk[m]
    first = np.full(n, -1, np.int64)
    last = np.full(n, -1, np.int64)
    if len(row):
        i_f = np.r_[0, np.nonzero(~same)[0] + 1]
        i_l = np.r_[np.nonzero(~same)[0], len(row) - 1]
        first[k_of[i_f]] = row[i_f]
        last[k_of[i_l]] = row[i_l]
    # 경계 RR(C안): 앞 조각과 연결 + 양쪽 피크 있음 + 같은 5분 블록 안만(E1과 같게 within 조건은 두지 않음)
    same_blk = np.zeros(n, bool)
    same_blk[1:] = blk[1:] == blk[:-1]
    b_has = np.zeros(n, bool)
    b_has[1:] = link[1:] & (first[1:] >= 0) & (last[:-1] >= 0)
    kb = np.nonzero(b_has & same_blk)[0]
    T = pd.DataFrame(dict(block=np.r_[blk[kk], blk[kb]], start_row=np.r_[a, last[kb - 1]], end_row=np.r_[b, first[kb]]))
    T["rr"] = T["end_row"] - T["start_row"]
    return T.sort_values(["block", "start_row", "end_row"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. 창 정제(E1 범위 -> 연속 구간 안 20% 연쇄)
# ---------------------------------------------------------------------------
def clean_window(start_row, end_row, rel_ref="kept"):
    """창 하나의 RR을 정제한다.

    입력: start_row·end_row — 창 RR의 시작·끝 피크 행 번호(같은 길이, 범위 적용 전 전체)
          rel_ref — 20% 비교 기준. "kept" = (가) 직전에 남긴 RR(주 분석), "prev" = (나) 원래 순서의 바로 앞 RR
                    (E1 범위 통과, 그 RR이 20%로 빠졌어도 기준, 결정 기록 (14) 민감도 분석)
    출력: dict(rr_ms(남긴 RR, ms), t_s(남긴 RR 끝 피크 시각, 초), pair(남긴 RR 연속 쌍이 바로 이웃인지 bool, 길이 n-1),
              n_all, n_range_excl, n_rel_excl, kept_s, streaks(20% 연속 제외 길이 목록), n_runs)
    규칙: 범위 밖 RR 제외 -> 범위 통과 RR이 끝점 피크를 공유하며 이어지는 최대 구간 = 연속 구간.
          구간 첫 RR은 비교 없이 남기고, 이후 RR은 구간 안에서 직전에 남긴 RR과 비교해 |RR - 기준| / 기준 > 0.20이면 제외.
          남긴 RR 두 개가 끝점 피크를 공유할 때만 이웃 쌍(가운데가 빠지면 쌍 아님). 보정·보간 없음
    """
    if rel_ref not in REL_REF_CHOICES:
        raise ValueError(f"rel_ref 값 오류: {rel_ref!r}")
    s = np.asarray(start_row, np.int64)
    e = np.asarray(end_row, np.int64)
    o = np.lexsort((e, s))
    s, e = s[o], e[o]
    rr = e - s
    inr = (rr >= RR_LO) & (rr <= RR_HI)
    s1, e1, r1 = s[inr], e[inr], rr[inr]
    keep = np.zeros(len(r1), bool)
    streaks, cur, n_runs = [], 0, 0
    ref = None
    for i in range(len(r1)):
        new_run = i == 0 or s1[i] != e1[i - 1]
        if new_run:
            if cur:
                streaks.append(cur)
            cur, n_runs = 0, n_runs + 1
            keep[i], ref = True, r1[i]
            continue
        # (나)는 남김 여부와 무관하게 같은 구간의 바로 앞 RR을 기준으로 써서 연쇄 제외가 이어지지 않게 한다
        if rel_ref == "prev":
            ref = r1[i - 1]
        if abs(r1[i] - ref) / ref > REL_DIFF_MAX:
            cur += 1
        else:
            if cur:
                streaks.append(cur)
            cur = 0
            keep[i], ref = True, r1[i]
    if cur:
        streaks.append(cur)
    sk, ek, rk = s1[keep], e1[keep], r1[keep]
    pair = ek[:-1] == sk[1:] if len(rk) > 1 else np.zeros(0, bool)
    return dict(rr_ms=rk * 1000.0 / FS, t_s=ek / FS, pair=pair, n_all=len(rr), n_range_excl=int((~inr).sum()),
                n_range_ok=int(inr.sum()), range_ok_s=float(r1.sum() / FS), n_rel_excl=int((~keep).sum()),
                n_kept=int(keep.sum()), kept_s=float(rk.sum() / FS), streaks=streaks, n_runs=n_runs,
                n_pairs=int(pair.sum()), n_gaps=int(len(pair) - pair.sum()))


def e2_valid(e1_valid, kept_s):
    """E2 유효 창 = E1 유효 창 + 정제 뒤 유효 RR 시간 >= 240초."""
    return bool(e1_valid) and kept_s >= MIN_RR_S


# ---------------------------------------------------------------------------
# 3. 특징 12개(특징별 계산 불가 = NaN + 사유)
# ---------------------------------------------------------------------------
def _nk():
    import neurokit2 as nk
    return nk


def check_time_unit(rr_ms, t_s):
    """neurokit2 입력 정리(_intervals_sanitize)가 RRI_Time 단위를 바꾸지 않는지 확인. 바뀌면 ValueError."""
    from neurokit2.hrv.intervals_utils import _intervals_sanitize
    _, t2, _ = _intervals_sanitize(np.asarray(rr_ms, float), intervals_time=np.asarray(t_s, float))
    if len(t2) != len(t_s) or not np.allclose(t2, t_s, rtol=0, atol=1e-9):
        raise ValueError("neurokit2가 RRI_Time 단위·값을 바꿈")


def window_features(rr_ms, t_s, pair):
    """창 하나의 특징 12개. 출력: (값 dict, 사유 dict(계산 가능이면 'ok'), 경고 수)."""
    nk = _nk()
    v = {f: np.nan for f in FEATURES}
    why = {f: "ok" for f in FEATURES}
    rr = np.asarray(rr_ms, float)
    n = len(rr)
    x, y = rr[:-1][pair], rr[1:][pair]
    d = y - x
    n_warn = 0
    # 시간 영역
    if n >= 1:
        v["MeanNN"] = float(rr.mean())
    else:
        why["MeanNN"] = "no_rr"
    if n >= 2:
        v["SDNN"] = float(rr.std(ddof=1))
    else:
        why["SDNN"] = "rr_lt_2"
    if len(d) >= 1:
        v["RMSSD"] = float(np.sqrt(np.mean(d ** 2)))
        v["pNN50"] = float(np.sum(np.abs(d) > NN50_MS) / len(d) * 100)
    else:
        why["RMSSD"] = why["pNN50"] = "no_adjacent_pair"
    # Poincaré(이웃 쌍만)
    if len(d) >= 2:
        v["SD1"] = float(np.std((x - y) / np.sqrt(2), ddof=1))
        v["SD2"] = float(np.std((x + y) / np.sqrt(2), ddof=1))
    else:
        why["SD1"] = why["SD2"] = "adjacent_pair_lt_2"
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        # 주파수: 실제 RR 시각 기준 Lomb-Scargle, 보간 없음, 절대 파워
        if n >= 3:
            check_time_unit(rr, t_s)
            fr = nk.hrv_frequency({"RRI": rr, "RRI_Time": np.asarray(t_s, float)}, psd_method="lomb",
                                  interpolation_rate=None, normalize=False, silent=True, lf=LF_BAND, hf=HF_BAND)
            lf, hf = float(fr["HRV_LF"].iloc[0]), float(fr["HRV_HF"].iloc[0])
            v["LF"] = lf if np.isfinite(lf) else np.nan
            v["HF"] = hf if np.isfinite(hf) else np.nan
            if not np.isfinite(lf):
                why["LF"] = "band_power_0_or_nan"
            if not np.isfinite(hf):
                why["HF"] = "band_power_0_or_nan"
            if np.isfinite(lf) and np.isfinite(hf) and hf > 0:
                v["LFHF"] = lf / hf
            else:
                why["LFHF"] = "lf_or_hf_missing"
            if np.isfinite(lf) and np.isfinite(hf) and (lf + hf) > 0:
                v["HFn"] = hf / (lf + hf)
            else:
                why["HFn"] = "lf_or_hf_missing"
        else:
            for f in ("LF", "HF", "LFHF", "HFn"):
                why[f] = "rr_lt_3"
        # 비선형: 유효 RR 이어붙임(빈틈 무시, 사전 등록 a안)
        if n >= SAMPEN_M + 2:
            tol = SAMPEN_R * float(rr.std(ddof=1))
            se, _ = nk.entropy_sample(rr, delay=1, dimension=SAMPEN_M, tolerance=tol)
            if np.isfinite(se):
                v["SampEn"] = float(se)
            else:
                why["SampEn"] = "sampen_undefined"
        else:
            why["SampEn"] = "rr_lt_m_plus_2"
        if n >= DFA_MIN_N:
            a1, _ = nk.fractal_dfa(rr, scale=DFA_SCALES, overlap=True, integrate=True, order=1, multifractal=False)
            if np.isfinite(a1):
                v["DFA_alpha1"] = float(a1)
            else:
                why["DFA_alpha1"] = "dfa_nonfinite"
        else:
            why["DFA_alpha1"] = "rr_lt_12"
        n_warn = len(wl)
    return v, why, n_warn


# ---------------------------------------------------------------------------
# 4. 집계·통계(순수 함수)
# ---------------------------------------------------------------------------
def unit_value(vals):
    """창 값 목록 -> 계산 가능 창 동일 가중 평균. 계산 가능 창 0개면 NaN."""
    a = np.asarray(vals, float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else np.nan


def episode_feature(ep_vals, ctrl_vals_list):
    """에피소드 창 값과 대조별 창 값 목록 -> (에피소드 값, 대조 평균, 사용 대조 수, d, 사유)."""
    ep = unit_value(ep_vals)
    cs = [unit_value(c) for c in ctrl_vals_list]
    cs = [c for c in cs if np.isfinite(c)]
    if not np.isfinite(ep):
        return ep, np.nan, len(cs), np.nan, "episode_no_feature_window"
    if not cs:
        return ep, np.nan, 0, np.nan, "no_control_with_feature"
    ct = float(np.mean(cs))
    return ep, ct, len(cs), ep - ct, "ok"


def t_test_p(x):
    """환자 평균의 양측 1표본 t검정 p와 t. n < 2 또는 SD 0이면 NaN과 사유."""
    x = np.asarray(x, float)
    ci = t_ci(x)
    if ci["reason"] != "ok":
        return np.nan, np.nan, ci["reason"]
    if ci["se"] == 0:
        return np.nan, np.nan, "sd_0"
    t = ci["mean"] / ci["se"]
    return float(2 * stats.t.sf(abs(t), ci["df"])), float(t), "ok"


def bh_adjust(p):
    """Benjamini-Hochberg 보정 p. NaN은 NaN으로 두고 유한한 p 개수를 m으로 쓴다."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    o = np.argsort(pv, kind="stable")
    adj = pv[o] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(m)
    res[o] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


# ---------------------------------------------------------------------------
# 5. 합성 시험
# ---------------------------------------------------------------------------
def selftest():
    res = []

    def chk(name, cond):
        res.append(bool(cond))
        print(f"  [{'OK' if cond else '!!'}] {name}")

    # 5-1. 세션 RR 목록이 E1 session_block_rr 개수와 같은지(E1 합성 자료)
    from e1_hr import session_block_rr
    t0 = pd.Timestamp("2022-01-01 10:04:30")
    seg = pd.DataFrame(dict(seg_idx=[0, 1, 2, 3], seg_start=[str(t0 + pd.Timedelta(seconds=10 * k)) for k in range(4)],
                            rr_candidate_within_main=[True, True, False, True],
                            rr_candidate_link_prev_main=[False, True, False, True]))
    rp = pd.DataFrame(dict(seg_idx=[0, 0, 0, 1, 1, 1, 2, 2, 3, 3], peak_row=[0, 200, 400, 2600, 2680, 2900, 5000, 5200, 7600, 7800]))
    T = session_rr_table(seg, rp)
    g = session_block_rr(seg, rp).set_index("block")
    okc = True
    for b, G in T.groupby("block"):
        cw = clean_window(G["start_row"], G["end_row"])
        okc &= cw["n_all"] == g.at[b, "rr_all"] and cw["n_range_ok"] == g.at[b, "rr_ok"] and abs(cw["range_ok_s"] - g.at[b, "rr_ok_s"]) < 1e-9
    chk("세션 RR 목록 -> 블록별 rr_all·rr_ok·rr_ok_s가 E1 session_block_rr과 같음", okc and set(T["block"]) <= set(g.index))

    # 5-2. 20% 연쇄 정제(샘플 단위, 1샘플 = 4 ms)
    rr_s = [200, 250, 205, 260, 262, 210, 212, 80, 300, 302]
    st = np.r_[0, np.cumsum(rr_s)[:-1]]
    en = st + np.array(rr_s)
    cw = clean_window(st, en)
    # 250(+25%) 제외, 205(+2.5% vs 200) 남김, 260·262(vs 205 +26.8%·+27.8%) 제외, 210·212 남김,
    # 80 범위 밖 -> 새 구간, 300은 구간 첫 RR이라 비교 없이 남김, 302 남김
    chk("20% 연쇄: 남긴 RR = 200·205·210·212·300·302 샘플", list(np.round(cw["rr_ms"] / 4).astype(int)) == [200, 205, 210, 212, 300, 302])
    chk("20% 연쇄: 범위 밖 1·20% 제외 3·연속 제외 길이 [1, 2]·연속 구간 2",
        cw["n_range_excl"] == 1 and cw["n_rel_excl"] == 3 and cw["streaks"] == [1, 2] and cw["n_runs"] == 2)
    chk("이웃 쌍: 가운데가 빠진 쌍·범위 밖으로 끊긴 쌍은 아님 -> (210,212)·(300,302)만",
        list(cw["pair"]) == [False, False, True, False, True] and cw["n_pairs"] == 2 and cw["n_gaps"] == 3)
    chk("RRI_Time = 끝 피크 행 / 250", np.allclose(cw["t_s"], en[[0, 2, 5, 6, 8, 9]] / FS))
    chk("직전에 남긴 RR 기준: 연속 제외 뒤 돌아온 값(210 vs 205)은 남김", 210 * 4.0 in list(cw["rr_ms"]))
    # (나) 바로 앞 RR 기준, 같은 자료: 250 vs 200 +25% 제외, 205 vs 250 -18% 남김, 260 vs 205 +26.8% 제외,
    # 262 vs 260 +0.8% 남김, 210 vs 262 -19.8% 남김, 212 vs 210 남김, 80 범위 밖 -> 새 구간, 300 첫 RR 남김, 302 남김
    cp = clean_window(st, en, "prev")
    chk("(나) 바로 앞 RR: 남긴 RR = 200·205·262·210·212·300·302 샘플",
        list(np.round(cp["rr_ms"] / 4).astype(int)) == [200, 205, 262, 210, 212, 300, 302])
    chk("(나) 범위 밖 1·20% 제외 2·연속 제외 길이 [1, 1]·연속 구간 2",
        cp["n_range_excl"] == 1 and cp["n_rel_excl"] == 2 and cp["streaks"] == [1, 1] and cp["n_runs"] == 2)
    chk("(나) 이웃 쌍 = (262,210)·(210,212)·(300,302)", list(cp["pair"]) == [False, False, True, True, False, True] and cp["n_pairs"] == 3)
    chk("기본값 = (가)와 같음", list(clean_window(st, en)["rr_ms"]) == list(cw["rr_ms"]))
    try:
        clean_window(st, en, "other")
        chk("rel_ref 잘못된 값 -> ValueError", False)
    except ValueError:
        chk("rel_ref 잘못된 값 -> ValueError", True)

    # 5-3. 240초 규칙
    chk("240초 규칙: 239.9 무효, 240.0 유효, E1 무효면 무효",
        not e2_valid(True, 239.9) and e2_valid(True, 240.0) and not e2_valid(False, 300.0))

    # 5-4. 시간 영역·Poincaré 손계산(rr 800·810·790·850 ms, 모두 이웃)
    rr = np.array([800.0, 810.0, 790.0, 850.0])
    t = np.cumsum(rr) / 1000
    v, why, _ = window_features(rr, t, np.array([True, True, True]))
    # MeanNN 812.5, SDNN sqrt(2075/3) = 26.2996, 차이 10·-20·60 -> RMSSD sqrt(4100/3) = 36.9685, pNN50 1/3 = 33.333
    # SD1: (x-y)/√2 = (-10, 20, -60)/√2 -> SD(ddof=1) = 40.4145/√2 = 28.5774, SD2: (1610, 1600, 1640)/√2 -> 20.8167/√2 = 14.7196
    chk("MeanNN 812.5·SDNN 26.2996", abs(v["MeanNN"] - 812.5) < 1e-9 and abs(v["SDNN"] - 26.2996) < 1e-4)
    chk("RMSSD 36.9685·pNN50 33.333(분모 = 유효 쌍 3, neurokit 분모 4와 다름)",
        abs(v["RMSSD"] - 36.9685) < 1e-4 and abs(v["pNN50"] - 100 / 3) < 1e-9)
    chk("SD1 28.5774·SD2 14.7196", abs(v["SD1"] - 28.5774) < 1e-4 and abs(v["SD2"] - 14.7196) < 1e-4)
    v2, _, _ = window_features(rr, t, np.array([True, False, True]))
    # 가운데 쌍 제외: 차이 10·60 -> RMSSD sqrt(3700/2) = 43.0116, pNN50 1/2 = 50
    chk("빈틈 있는 쌍 제외: RMSSD 43.0116·pNN50 50", abs(v2["RMSSD"] - 43.0116) < 1e-4 and v2["pNN50"] == 50.0)
    chk("RR 4개: SampEn·DFA는 계산 불가 사유(DFA rr_lt_12)", why["DFA_alpha1"] == "rr_lt_12" and np.isnan(v["DFA_alpha1"]))

    # 5-5. RRI_Time 단위 불변(빈틈 없음·있음)
    rng = np.random.default_rng(42)
    rr_l = 800 + 40 * np.sin(2 * np.pi * 0.25 * np.cumsum(np.full(360, 0.8))) + rng.normal(0, 5, 360)
    t_l = np.cumsum(rr_l) / 1000
    keep = np.ones(360, bool)
    keep[100:110] = False
    okt = True
    for kp in (np.ones(360, bool), keep):
        try:
            check_time_unit(rr_l[kp], t_l[kp])
        except ValueError:
            okt = False
    chk("neurokit 입력 정리 뒤 RRI_Time 불변(빈틈 없음·10개 빈틈)", okt)
    try:
        check_time_unit(rr_l, t_l * 1000)
        chk("ms로 준 시각 -> 단위 변경 감지해 ValueError", False)
    except ValueError:
        chk("ms로 준 시각 -> 단위 변경 감지해 ValueError", True)

    # 5-6. Lomb-Scargle: 시각 기준 0.25 Hz 변동 -> HF 우세, HFn = HF/(LF+HF), LF/HF = LF/HF
    # 남긴 RR의 원래 위치가 1 차이일 때만 이웃 쌍
    vk, wk, _ = window_features(rr_l[keep], t_l[keep], (np.diff(np.flatnonzero(keep)) == 1))
    chk("0.25 Hz 변동 -> HF > LF·HFn > 0.5", vk["HF"] > vk["LF"] and vk["HFn"] > 0.5)
    chk("HFn·LF/HF 정의", abs(vk["HFn"] - vk["HF"] / (vk["LF"] + vk["HF"])) < 1e-12 and abs(vk["LFHF"] - vk["LF"] / vk["HF"]) < 1e-12)
    chk("긴 창: 12특징 모두 계산 가능", all(w == "ok" for w in wk.values()) and all(np.isfinite(list(vk.values()))))

    # 5-7. 계산 불가 처리
    from unittest.mock import patch
    fake = pd.DataFrame(dict(HRV_LF=[5.0], HRV_HF=[np.nan]))
    with patch("neurokit2.hrv_frequency", return_value=fake):
        vf, wf, _ = window_features(rr_l, t_l, np.ones(359, bool))
    chk("HF 대역 파워 0(NaN) -> HF·LF/HF·HFn만 NaN·사유, LF·다른 특징 유지",
        wf["HF"] == "band_power_0_or_nan" and wf["LFHF"] == "lf_or_hf_missing" and wf["HFn"] == "lf_or_hf_missing"
        and vf["LF"] == 5.0 and np.isfinite(vf["RMSSD"]) and np.isfinite(vf["SampEn"]))
    with patch("neurokit2.entropy_sample", return_value=(np.inf, {})):
        vs, ws_, _ = window_features(rr_l, t_l, np.ones(359, bool))
    chk("SampEn 정의 불가(inf) -> SampEn만 NaN·사유", ws_["SampEn"] == "sampen_undefined" and np.isnan(vs["SampEn"]) and np.isfinite(vs["DFA_alpha1"]))
    v1, w1, _ = window_features(np.array([800.0]), np.array([0.8]), np.zeros(0, bool))
    chk("RR 1개 -> MeanNN만 계산, 나머지 사유",
        np.isfinite(v1["MeanNN"]) and w1["SDNN"] == "rr_lt_2" and w1["RMSSD"] == "no_adjacent_pair" and w1["LF"] == "rr_lt_3")

    # 5-8. 에피소드·대조 집계
    chk("창 [1, NaN, 3] -> 2(계산 가능 창 동일 가중)", unit_value([1.0, np.nan, 3.0]) == 2.0)
    ep, ct, nc, d, r = episode_feature([10.0, 12.0], [[8.0, np.nan], [np.nan, np.nan], [4.0]])
    chk("계산 가능 창 0인 대조는 빠짐: 대조 (8, 4) -> 6, d = 11 - 6 = 5", ct == 6.0 and nc == 2 and d == 5.0 and r == "ok")
    chk("대조 모두 빠짐 -> 에피소드 제외 사유", episode_feature([1.0], [[np.nan]])[4] == "no_control_with_feature")
    chk("에피소드 계산 가능 창 0 -> 제외 사유", episode_feature([np.nan], [[1.0]])[4] == "episode_no_feature_window")
    chk("E2 최소 관측: '11101' 통과·'11100' 탈락(E1 정의)", min_obs_ok("11101", 30) and not min_obs_ok("11100", 30))

    # 5-9. t검정·BH 손계산
    p, tt, rs = t_test_p(np.arange(1, 10))
    # x = 1..9: 평균 5, SE 0.912871 -> t = 5.477226, df 8. scipy ttest_1samp와 독립 대조
    ref = stats.ttest_1samp(np.arange(1, 10), 0.0)
    chk("t = 5.477226, p = scipy ttest_1samp와 같음", abs(tt - 5.477226) < 1e-6 and abs(p - ref.pvalue) < 1e-12 and rs == "ok")
    chk("상수 환자 평균 -> p 없음(sd_0)", t_test_p([2.0, 2.0, 2.0])[2] == "sd_0")
    adj = bh_adjust([0.01, 0.04, 0.03, 0.20])
    # 정렬 0.01·0.03·0.04·0.20 -> x m/k = 0.04·0.06·0.0533·0.20 -> 뒤에서 누적 최소 -> 0.04·0.0533·0.0533·0.20
    chk("BH 손계산: 0.04·0.05333·0.05333·0.20", np.allclose(adj, [0.04, 0.16 / 3, 0.16 / 3, 0.20]))
    adj2 = bh_adjust([0.01, np.nan, 0.03])
    chk("BH: NaN 제외 m = 2 -> 0.02·NaN·0.03", np.isclose(adj2[0], 0.02) and np.isnan(adj2[1]) and np.isclose(adj2[2], 0.03))
    print(f"selftest {sum(res)}/{len(res)}")
    print(f"실패 {len(res) - sum(res)}개")
    return all(res)


# ---------------------------------------------------------------------------
# 6. 실제 데이터: 대상 창·대표 세션·창 특징
# ---------------------------------------------------------------------------
def target_windows(E, CT):
    """E1 대상 에피소드·대조의 비교 창 목록. 출력: (DataFrame[role, dataset, patient, episode, c, win, e1_valid], 문제 목록)."""
    rows, prob = [], []
    for r in E.itertuples():
        ws = comparison_windows(pd.Timestamp(r.onset), MAIN["minutes"])
        if len(ws) != len(r.pos_hr):
            prob.append(f"에피소드 pos 길이 {r.dataset}/{r.patient}/{r.episode}")
            continue
        for w, v in zip(ws, r.pos_hr):
            rows.append(dict(role="episode", dataset=r.dataset, patient=r.patient, episode=r.episode, c=pd.NaT, win=w, e1_valid=v == "1"))
    for r in CT.itertuples():
        c = pd.Timestamp(r.c)
        ws = comparison_windows(c, MAIN["minutes"])
        if len(ws) != len(r.pos_ctrl):
            prob.append(f"대조 pos 길이 {r.dataset}/{r.patient}/{r.episode}/{r.c}")
            continue
        for w, v in zip(ws, r.pos_ctrl):
            rows.append(dict(role="control", dataset=r.dataset, patient=r.patient, episode=r.episode, c=c, win=w, e1_valid=v == "1"))
    return pd.DataFrame(rows), prob


def load_rep_blocks():
    """hr_blocks 대표 통과 블록. 출력: {(dataset, patient, block ns): (session_id, rr_all, rr_ok, rr_ok_s)}"""
    HB = rd(HR_RUN / "hr_blocks.csv", usecols=["dataset", "patient", "session_id", "block", "rr_all", "rr_ok", "rr_ok_s", "is_rep_pass"],
            dtype={"patient": str})
    require_unique_keys(HB, ["dataset", "patient", "session_id", "block"], "hr_blocks 전체")
    HB = HB[HB["is_rep_pass"].astype(str).str.lower() == "true"]
    require_unique_keys(HB, ["dataset", "patient", "block"], "hr_blocks 대표")
    return {(r.dataset, r.patient, pd.Timestamp(r.block).value): (r.session_id, int(r.rr_all), int(r.rr_ok), float(r.rr_ok_s))
            for r in HB.itertuples()}


def load_tries():
    agg = sorted(S1_REPORT.glob("aggregate_*"))
    if not agg:
        raise SystemExit(f"[!] 집계 폴더 없음: {S1_REPORT}")
    ss = rd(agg[-1] / "session_status.csv")
    return {r.session_id: S1_DATA / "sessions" / r.session_id / r.try_name for r in ss.itertuples() if isinstance(r.try_name, str)}


def compute_windows(W, rep, tries, log=print, rel_ref="kept"):
    """E1 유효 창(고유)의 RR 정제·특징. 출력: (창 표, 연속 제외 길이 표, 문제 목록, 실패 목록, 경고 수)."""
    need = W[W["e1_valid"]][["dataset", "patient", "win"]].drop_duplicates()
    prob, fails = [], []
    need["key"] = [(r.dataset, r.patient, r.win.value) for r in need.itertuples()]
    need["session_id"] = [rep[k][0] if k in rep else None for k in need["key"]]
    for k in need.loc[need["session_id"].isna(), "key"]:
        prob.append(f"유효 표시 창의 대표 세션 블록 없음: {k[0]}/{k[1]}/{pd.Timestamp(k[2])}")
    rows, streak_rows, n_warn = [], [], 0
    sids = sorted(need["session_id"].dropna().unique())
    T0 = time.perf_counter()
    for i, sid in enumerate(sids, 1):
        G = need[need["session_id"] == sid]
        try:
            tdir = tries[sid]
            seg = rd(tdir / "segments.csv", usecols=SEG_COLS)
            rp = rd(tdir / "rpeaks_candidate.csv", usecols=["seg_idx", "peak_row"])
            T = session_rr_table(seg, rp)
        except Exception as e:
            fails.append(dict(stage="session_rr", target=sid, error=f"{type(e).__name__}: {e}"))
            prob.append(f"세션 RR 구성 실패: {sid}")
            continue
        byb = {b: g for b, g in T.groupby("block")}
        for r in G.itertuples():
            ds, p, w = r.dataset, r.patient, r.win
            g = byb.get(pd.Timestamp(w))
            if g is None:
                g = T.iloc[0:0]
            cw = clean_window(g["start_row"], g["end_row"], rel_ref)
            _, ra, ro, ros = rep[r.key]
            if cw["n_all"] != ra or cw["n_range_ok"] != ro or abs(cw["range_ok_s"] - ros) > 1e-6:
                prob.append(f"E1 RR 개수 재현 불일치 {ds}/{p}/{w}: ({cw['n_all']},{cw['n_range_ok']},{cw['range_ok_s']:.3f}) vs ({ra},{ro},{ros:.3f})")
            try:
                v, why, nw = window_features(cw["rr_ms"], cw["t_s"], cw["pair"])
            except ValueError as e:
                prob.append(f"특징 계산 중단 {ds}/{p}/{w}: {e}")
                continue
            n_warn += nw
            row = dict(dataset=ds, patient=p, session_id=sid, win=w, n_rr_all=cw["n_all"], n_range_excl=cw["n_range_excl"],
                       n_rel_excl=cw["n_rel_excl"], n_kept=cw["n_kept"], kept_s=cw["kept_s"], n_runs=cw["n_runs"],
                       n_pairs=cw["n_pairs"], n_gaps=cw["n_gaps"], e2_valid=e2_valid(True, cw["kept_s"]))
            row.update(v)
            row.update({f"why_{f}": why[f] for f in FEATURES})
            rows.append(row)
            streak_rows += [dict(dataset=ds, patient=p, win=w, streak_len=s) for s in cw["streaks"]]
        if i % 10 == 0 or i == len(sids):
            log(f"  세션 {i}/{len(sids)}, 창 {len(rows)}, {time.perf_counter() - T0:.0f}s")
    WF = pd.DataFrame(rows)
    if len(WF):
        require_unique_keys(WF, ["dataset", "patient", "win"], "창 특징")
    return WF, pd.DataFrame(streak_rows, columns=["dataset", "patient", "win", "streak_len"]), prob, fails, n_warn


def range_check(WF):
    """점검 범위 비교(멈춤 판단용, 창을 빼지 않음). 출력: DataFrame[feature, n, median, lo, hi, n_out, frac_out, stop]."""
    V = WF[WF["e2_valid"]]
    out = []
    for f, (lo, hi) in CHECK_RANGE.items():
        x = V[f].to_numpy(float)
        x = x[np.isfinite(x)]
        n_out = int(((x < lo) | (x > hi)).sum())
        med = float(np.median(x)) if len(x) else np.nan
        frac = n_out / len(x) if len(x) else np.nan
        out.append(dict(feature=f, n=len(x), median=med, lo=lo, hi=hi, n_out=n_out, frac_out=frac,
                        stop=bool(len(x) and (not lo <= med <= hi or frac > CHECK_OUT_FRAC))))
    R = pd.DataFrame(out)
    ok = V[np.isfinite(V["SD1"]) & np.isfinite(V["RMSSD"]) & (V["RMSSD"] > 0)]
    ratio = ok["SD1"] / (ok["RMSSD"] / np.sqrt(2))
    rel = f"SD1 / (RMSSD/√2) 중앙 {ratio.median():.4f}, 최소 {ratio.min():.4f}, 최대 {ratio.max():.4f} (창 {len(ok)})" if len(ok) else "SD1 관계 확인 창 없음"
    return R, rel


# ---------------------------------------------------------------------------
# 7. E2 유효 창 -> 에피소드·대조 상태, 특징별 d
# ---------------------------------------------------------------------------
def e2_status(W, WF):
    """에피소드·대조별 E2 pos와 최소 관측. 출력: (에피소드 상태 표, 대조 상태 표)."""
    val = {(r.dataset, r.patient, r.win.value): bool(r.e2_valid) for r in WF.itertuples()}
    W = W.copy()
    W["e2_valid"] = [bool(r.e1_valid) and val.get((r.dataset, r.patient, r.win.value), False) for r in W.itertuples()]
    key_e = ["dataset", "patient", "episode"]
    ep = W[W["role"] == "episode"].groupby(key_e, sort=False).agg(
        pos_e1=("e1_valid", lambda s: "".join("1" if v else "0" for v in s)),
        pos_e2=("e2_valid", lambda s: "".join("1" if v else "0" for v in s))).reset_index()
    ct = W[W["role"] == "control"].groupby(key_e + ["c"], sort=False).agg(
        pos_e1=("e1_valid", lambda s: "".join("1" if v else "0" for v in s)),
        pos_e2=("e2_valid", lambda s: "".join("1" if v else "0" for v in s))).reset_index()
    ep["minobs_e2"] = [min_obs_ok(p, MAIN["minutes"]) for p in ep["pos_e2"]]
    ct["minobs_e2"] = [min_obs_ok(p, MAIN["minutes"]) for p in ct["pos_e2"]]
    nct = ct[ct["minobs_e2"]].groupby(key_e).size().rename("n_ctrl_e2").reset_index()
    ep = ep.merge(nct, on=key_e, how="left")
    ep["n_ctrl_e2"] = ep["n_ctrl_e2"].fillna(0).astype(int)
    ep["n_ctrl_e1"] = ep.merge(ct.groupby(key_e).size().rename("n").reset_index(), on=key_e, how="left")["n"].fillna(0).astype(int).to_numpy()
    ep["status"] = np.where(~ep["minobs_e2"], "e2_episode_min_obs", np.where(ep["n_ctrl_e2"] == 0, "e2_no_controls", "ok"))
    return ep, ct, W


def feature_diffs(EPS, CTS, W, WF):
    """특징별 에피소드 d. 출력: DataFrame[dataset, patient, episode, feature, ep_value, ctrl_mean, n_ep_windows, n_controls, d, reason]."""
    fv = WF.set_index(["dataset", "patient", "win"])
    rows = []
    Wv = W[W["e2_valid"]]
    for e in EPS.itertuples():
        base = dict(dataset=e.dataset, patient=e.patient, episode=e.episode)
        if e.status != "ok":
            rows += [dict(base, feature=f, ep_value=np.nan, ctrl_mean=np.nan, n_ep_windows=0, n_controls=0, d=np.nan, reason=e.status) for f in FEATURES]
            continue
        ew = Wv[(Wv["role"] == "episode") & (Wv["dataset"] == e.dataset) & (Wv["patient"] == e.patient) & (Wv["episode"] == e.episode)]
        cs = CTS[(CTS["dataset"] == e.dataset) & (CTS["patient"] == e.patient) & (CTS["episode"] == e.episode) & CTS["minobs_e2"]]
        cw = [Wv[(Wv["role"] == "control") & (Wv["dataset"] == e.dataset) & (Wv["patient"] == e.patient)
                 & (Wv["episode"] == e.episode) & (Wv["c"] == c.c)] for c in cs.itertuples()]
        for f in FEATURES:
            ev = [fv.at[(e.dataset, e.patient, w), f] for w in ew["win"]]
            cv = [[fv.at[(e.dataset, e.patient, w), f] for w in g["win"]] for g in cw]
            epv, ct, nc, d, reason = episode_feature(ev, cv)
            rows.append(dict(base, feature=f, ep_value=epv, ctrl_mean=ct, n_ep_windows=int(np.isfinite(np.asarray(ev, float)).sum()),
                             n_controls=nc, d=d, reason=reason))
    return pd.DataFrame(rows)


def estimate(D, label):
    """PhysioCGM 특징별 환자 평균·t CI·p·BH. 출력: (추정 표, 환자 평균 표)."""
    est, pm_rows = [], []
    for f in FEATURES:
        X = D[(D["feature"] == f) & np.isfinite(D["d"])]
        P = X.groupby("patient").agg(n_episodes=("d", "size"), patient_mean=("d", "mean")).reset_index()
        P["feature"] = f
        pm_rows.append(P)
        ci = t_ci(P["patient_mean"].to_numpy(float))
        p, t, pr = t_test_p(P["patient_mean"].to_numpy(float))
        est.append(dict(analysis=label, feature=f, group=GROUP[f], unit=UNIT[f], n_patients=len(P), n_episodes=len(X),
                        mean=ci["mean"], lo=ci["lo"], hi=ci["hi"], sd=ci["sd"], se=ci["se"], df=ci["df"], t=t, p=p, p_reason=pr,
                        median_patient=float(P["patient_mean"].median()) if len(P) else np.nan,
                        n_pos_patients=int((P["patient_mean"] > 0).sum())))
    ES = pd.DataFrame(est)
    ES["m_bh"] = int(np.isfinite(ES["p"]).sum())
    ES["p_bh"] = bh_adjust(ES["p"].to_numpy(float))
    ES["fdr_pass"] = ES["p_bh"] <= FDR_Q
    return ES, pd.concat(pm_rows, ignore_index=True)


def feature_n_table(D, label):
    """특징별 분석 에피소드·환자 수와 빠진 사유."""
    out = []
    for f in FEATURES:
        X = D[D["feature"] == f]
        ok = np.isfinite(X["d"])
        out.append(dict(analysis=label, feature=f, n_episodes=int(ok.sum()), n_patients=int(X.loc[ok, "patient"].nunique()),
                        n_excluded=int((~ok).sum()), reasons=str(X.loc[~ok, "reason"].value_counts().to_dict())))
    return pd.DataFrame(out)


def plot_main(PM, ES, path):
    """주 분석 12특징 small multiples: 회색 = 환자 평균 차이, 파랑 = 평균과 t 95% CI, 점선 = 0."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(3, 4, figsize=(13, 9.5), facecolor="#fcfcfb")
    rng = np.random.default_rng(42)
    for ax, f in zip(axes.ravel(), FEATURES):
        ax.set_facecolor("#fcfcfb")
        P = PM[PM["feature"] == f]
        e = ES[ES["feature"] == f].iloc[0]
        jit = rng.uniform(-0.08, 0.08, len(P))
        ax.axhline(0, color="#8a8984", lw=1, ls=(0, (3, 3)), zorder=1)
        ax.scatter(jit, P["patient_mean"], s=28, color="#a3a29d", edgecolor="#fcfcfb", lw=1, zorder=2)
        if np.isfinite(e["lo"]):
            ax.plot([0.35, 0.35], [e["lo"], e["hi"]], color="#2a78d6", lw=2, solid_capstyle="round", zorder=3)
        ax.scatter([0.35], [e["mean"]], s=46, color="#2a78d6", edgecolor="#fcfcfb", lw=1.5, zorder=4)
        ax.set_xlim(-0.3, 0.6)
        ax.set_xticks([])
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#c3c2b7")
        ax.tick_params(axis="y", colors="#52514e", labelsize=8)
        pb = f"{e['p_bh']:.2f}" if np.isfinite(e["p_bh"]) else "NA"
        name = f"{f} ({UNIT[f]})" if UNIT[f] else f
        # 제목과 n·BH p를 한 제목 안 두 줄로 둬서 겹치지 않게 한다
        ax.set_title(f"{name}\nn = {int(e['n_patients'])}명, BH p = {pb}", fontsize=9.5, color="#0b0b0b", loc="left", linespacing=1.4)
    fig.suptitle("E2 HRV 주 분석(PhysioCGM): 에피소드 - 대조 차이의 환자별 평균(회색)과 평균·t 95% CI(파랑), 탐색적",
                 fontsize=11, color="#0b0b0b", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. 실행
# ---------------------------------------------------------------------------
def describe_cleaning(WF, SR, scope):
    """데이터셋별 정제 요약과 연속 제외 길이 분포."""
    rows, dist = [], []
    for ds, G in WF.groupby("dataset"):
        n_all, n_r, n_rel = int(G["n_rr_all"].sum()), int(G["n_range_excl"].sum()), int(G["n_rel_excl"].sum())
        S = SR[SR["dataset"] == ds]["streak_len"]
        rows.append(dict(scope=scope, dataset=ds, n_windows=len(G), n_rr_all=n_all, n_range_excl=n_r, frac_range_excl=n_r / n_all if n_all else np.nan,
                         n_rel_excl=n_rel, frac_rel_excl_of_range_ok=n_rel / (n_all - n_r) if n_all - n_r else np.nan,
                         win_rel_excl_frac_median=float((G["n_rel_excl"] / (G["n_rr_all"] - G["n_range_excl"])).median()),
                         win_rel_excl_frac_max=float((G["n_rel_excl"] / (G["n_rr_all"] - G["n_range_excl"])).max()),
                         n_streaks=len(S), streak_max=int(S.max()) if len(S) else 0, streak_median=float(S.median()) if len(S) else np.nan,
                         kept_s_min=float(G["kept_s"].min()), kept_s_median=float(G["kept_s"].median()),
                         n_windows_lt_240=int((~G["e2_valid"]).sum()), n_gaps_median=float(G["n_gaps"].median()), n_gaps_max=int(G["n_gaps"].max())))
        for L, n in S.value_counts().sort_index().items():
            dist.append(dict(scope=scope, dataset=ds, streak_len=int(L), n=int(n)))
    return pd.DataFrame(rows), pd.DataFrame(dist, columns=["scope", "dataset", "streak_len", "n"])


def check_patient(patient, out):
    if out.exists():
        raise SystemExit(f"[!] 출력 폴더가 이미 있음: {out}")
    T0 = time.perf_counter()
    inc, E, CT = load_targets()
    W, prob = target_windows(E, CT)
    rep = load_rep_blocks()
    tries = load_tries()
    Wp = W[W["patient"] == patient]
    if Wp.empty:
        raise SystemExit(f"[!] 대상 환자 없음: {patient}")
    WF, SR, prob2, fails, n_warn = compute_windows(Wp, rep, tries)
    prob += prob2
    el = time.perf_counter() - T0
    R, rel = range_check(WF)
    need_all = W[W["e1_valid"]][["dataset", "patient", "win"]].drop_duplicates()
    n_sess_all = len({rep[(r.dataset, r.patient, r.win.value)][0] for r in need_all.itertuples() if (r.dataset, r.patient, r.win.value) in rep})
    n_sess_p = WF["session_id"].nunique()
    out.mkdir(parents=True)
    WF.to_csv(out / "window_features.csv", index=False, encoding="utf-8-sig")
    R.to_csv(out / "range_check.csv", index=False, encoding="utf-8-sig")
    CS, DIST = describe_cleaning(WF, SR, f"check_{patient}")
    CS.to_csv(out / "cleaning_summary.csv", index=False, encoding="utf-8-sig")
    DIST.to_csv(out / "excl_streak_dist.csv", index=False, encoding="utf-8-sig")
    L = [f"E2 환자 1명 시험 {patient}(창 특징만, 차이·통계 없음), 소요 {el:.1f}s",
         f"문제 {len(prob)}: {prob[:20]}", f"실패 {len(fails)}: {fails[:5]}", f"neurokit 경고 {n_warn}",
         f"E1 유효 창(고유) {len(WF)}, E2 유효(>= 240초) {int(WF['e2_valid'].sum())}, 세션 {n_sess_p}",
         f"전체 실행 대표 세션 {n_sess_all}, 추정 소요 {el / max(n_sess_p, 1) * n_sess_all / 60:.1f}분(세션 수 비례)",
         "", "점검 범위(문헌 근거 없는 운영 점검값, 멈춤 판단용, 창을 빼지 않음):", R.to_string(index=False), rel,
         "", "특징 계산 불가 사유(E2 유효 창):"]
    V = WF[WF["e2_valid"]]
    for f in FEATURES:
        L.append(f"  {f}: {V['why_' + f].value_counts().to_dict()}")
    L += ["", "정제:", CS.to_string(index=False), f"연속 제외 길이 분포: {DIST[['streak_len', 'n']].to_dict('records')}"]
    (out / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    stop = bool(R["stop"].any()) or bool(prob) or bool(fails)
    print(f"멈춤 조건 해당: {stop}")
    return 1 if stop else 0


def run(out_proc, out_res, rel_ref="kept"):
    if rel_ref not in REL_REF_CHOICES:
        raise ValueError(f"rel_ref 값 오류: {rel_ref!r}")
    for o in (out_proc, out_res):
        if o.exists():
            raise SystemExit(f"[!] 출력 폴더가 이미 있음: {o}")
    T0 = time.perf_counter()
    inc, E, CT = load_targets()
    prob = []
    for ds, ex in EXPECT.items():
        e, c = E[E["dataset"] == ds], CT[CT["dataset"] == ds]
        got = dict(episodes=len(e), patients=e["patient"].nunique(), controls=len(c))
        if got != ex:
            prob.append(f"{ds} 대상 수 {got} != 기대 {ex}")
    for r in E.itertuples():
        if not min_obs_ok(r.pos_hr, MAIN["minutes"]):
            prob.append(f"E1 에피소드 최소 관측 불일치 {r.dataset}/{r.patient}/{r.episode}")
    for r in CT.itertuples():
        if not min_obs_ok(r.pos_ctrl, MAIN["minutes"]):
            prob.append(f"E1 대조 최소 관측 불일치 {r.dataset}/{r.patient}/{r.episode}/{r.c}")
    W, p1 = target_windows(E, CT)
    prob += p1
    rep = load_rep_blocks()
    tries = load_tries()
    WF, SR, p2, fails, n_warn = compute_windows(W, rep, tries, rel_ref=rel_ref)
    prob += p2
    L = ["E2(HRV) 통계(탐색적). 주 조건 30분·main·0.05·HR 단계 E1 대상. 결정 기록 2026-11-16 E2 사전 등록"]
    # 기본값(가)의 요약 문구는 기존 출력과 같게 두고, (나)일 때만 기준 줄을 넣는다
    if rel_ref == "prev":
        L.append("[정제 민감도 (나)] 20% 비교 기준 = 원래 순서의 바로 앞 RR(결정 기록 (14), 주 분석을 대체하지 않음)")
    L += [f"무결성 검사: 문제 {len(prob)}, 실패 {len(fails)}"] + [f"  - {x}" for x in prob[:50]]
    if prob or fails:
        out_res.mkdir(parents=True)
        L.append("[!] 무결성 검사 실패 -> 효과 계산하지 않음")
        (out_res / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        pd.DataFrame(fails, columns=["stage", "target", "error"]).to_csv(out_res / "failures.csv", index=False, encoding="utf-8-sig")
        print("\n".join(L))
        return 1
    EPS, CTS, W2 = e2_status(W, WF)
    D = feature_diffs(EPS, CTS, W2, WF)
    D_ph = D[D["dataset"] == MAIN_DS]
    ES_m, PM_m = estimate(D_ph, "main")
    ES_s, PM_s = estimate(D_ph[~D_ph["patient"].isin(SENS_EXCLUDE)], "sensitivity_excl_P01_P02")
    # BH 독립 대조(statsmodels)
    from statsmodels.stats.multitest import multipletests
    bh_ok = True
    for ES in (ES_m, ES_s):
        ok = np.isfinite(ES["p"])
        if ok.any():
            bh_ok &= bool(np.allclose(multipletests(ES.loc[ok, "p"], alpha=FDR_Q, method="fdr_bh")[1], ES.loc[ok, "p_bh"]))
    FN = pd.concat([feature_n_table(D_ph, "main"), feature_n_table(D_ph[~D_ph["patient"].isin(SENS_EXCLUDE)], "sensitivity_excl_P01_P02"),
                    feature_n_table(D[D["dataset"] == "d1namo"], "d1namo_describe")], ignore_index=True)
    CS, DIST = describe_cleaning(WF, SR, "all_target_windows")
    R, rel = range_check(WF)
    # 탈락표(E1 대비)
    drop = []
    for ds in ("physiocgm", "d1namo"):
        We = W2[(W2["dataset"] == ds)]
        ep, ct = EPS[EPS["dataset"] == ds], CTS[CTS["dataset"] == ds]
        drop.append(dict(dataset=ds, e1_valid_windows_episode=int(We[We["role"] == "episode"]["e1_valid"].sum()),
                         e2_valid_windows_episode=int(We[We["role"] == "episode"]["e2_valid"].sum()),
                         e1_valid_windows_control=int(We[We["role"] == "control"]["e1_valid"].sum()),
                         e2_valid_windows_control=int(We[We["role"] == "control"]["e2_valid"].sum()),
                         e1_episodes=len(ep), e1_patients=ep["patient"].nunique(), e1_controls=len(ct),
                         e2_controls_minobs=int(ct["minobs_e2"].sum()), e2_episodes_minobs=int(ep["minobs_e2"].sum()),
                         e2_episodes_ok=int((ep["status"] == "ok").sum()), e2_patients_ok=int(ep.loc[ep["status"] == "ok", "patient"].nunique()),
                         e2_controls_used=int(ep.loc[ep["status"] == "ok", "n_ctrl_e2"].sum()),
                         status=str(ep["status"].value_counts().to_dict())))
    DROP = pd.DataFrame(drop)
    # 출력
    out_proc.mkdir(parents=True)
    WF.to_csv(out_proc / "window_features.csv", index=False, encoding="utf-8-sig")
    SR.to_csv(out_proc / "excl_streaks.csv", index=False, encoding="utf-8-sig")
    out_res.mkdir(parents=True)
    pd.concat([ES_m, ES_s], ignore_index=True).to_csv(out_res / "estimate_physiocgm.csv", index=False, encoding="utf-8-sig")
    pd.concat([PM_m.assign(analysis="main"), PM_s.assign(analysis="sensitivity_excl_P01_P02")], ignore_index=True).to_csv(
        out_res / "patient_mean_physiocgm.csv", index=False, encoding="utf-8-sig")
    D.to_csv(out_res / "episode_feature_diff.csv", index=False, encoding="utf-8-sig")
    EPS.to_csv(out_res / "episode_status.csv", index=False, encoding="utf-8-sig")
    CTS.to_csv(out_res / "control_status.csv", index=False, encoding="utf-8-sig")
    FN.to_csv(out_res / "feature_n.csv", index=False, encoding="utf-8-sig")
    CS.to_csv(out_res / "cleaning_summary.csv", index=False, encoding="utf-8-sig")
    DIST.to_csv(out_res / "excl_streak_dist.csv", index=False, encoding="utf-8-sig")
    R.to_csv(out_res / "range_check.csv", index=False, encoding="utf-8-sig")
    DROP.to_csv(out_res / "dropout_vs_e1.csv", index=False, encoding="utf-8-sig")
    D[D["dataset"] == "d1namo"].to_csv(out_res / "d1namo_describe.csv", index=False, encoding="utf-8-sig")
    plot_main(PM_m, ES_m, out_res / "patient_mean_main.png")
    cols = ["feature", "n_patients", "n_episodes", "mean", "lo", "hi", "p", "p_bh", "fdr_pass", "n_pos_patients"]
    L += ["", f"소요 {time.perf_counter() - T0:.0f}s, neurokit 경고 {n_warn}, BH statsmodels 대조 일치 {bh_ok}",
          "", "탈락(E1 대비):", DROP.to_string(index=False),
          "", "정제(대상 창 전체, 고유 창):", CS.to_string(index=False), f"연속 제외 길이 분포: {DIST[['dataset', 'streak_len', 'n']].to_dict('records')}",
          "", "점검 범위(문헌 근거 없는 운영 점검값, 창을 빼지 않음):", R.to_string(index=False), rel,
          "", f"주 분석(PhysioCGM, BH m = {int(ES_m['m_bh'].iloc[0])}, q = {FDR_Q}):", ES_m[cols].to_string(index=False),
          "", f"민감도(<환자ID>·<환자ID> 제외, BH m = {int(ES_s['m_bh'].iloc[0])}):", ES_s[cols].to_string(index=False),
          "", "특징별 분석 n·빠진 사유:", FN.to_string(index=False)]
    (out_res / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


def main():
    ap = argparse.ArgumentParser(description="E2(HRV) 통계(탐색적)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    a = sub.add_parser("check-patient")
    a.add_argument("--patient", required=True)
    a.add_argument("--out-results", required=True, type=Path)
    b = sub.add_parser("run")
    b.add_argument("--out-processed", required=True, type=Path)
    b.add_argument("--out-results", required=True, type=Path)
    b.add_argument("--rel-ref", choices=REL_REF_CHOICES, default="kept",
                   help="20%% 비교 기준: kept = (가) 주 분석(기본), prev = (나) 정제 민감도")
    c = sub.add_parser("plot")
    c.add_argument("--out-results", required=True, type=Path)
    c.add_argument("--name", required=True)
    args = ap.parse_args()
    if args.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    if args.cmd == "plot":
        # 저장된 표에서 그림만 다시 그린다(계산 없음). 같은 이름 파일이 있으면 중단
        d = (REPO_ROOT / args.out_results).resolve()
        p = d / args.name
        if p.exists():
            raise SystemExit(f"[!] 파일이 이미 있음: {p}")
        ES = rd(d / "estimate_physiocgm.csv")
        PM = rd(d / "patient_mean_physiocgm.csv", dtype={"patient": str})
        plot_main(PM[PM["analysis"] == "main"], ES[ES["analysis"] == "main"], p)
        print(f"그림 저장: {p}")
        sys.exit(0)
    try:
        if args.cmd == "check-patient":
            sys.exit(check_patient(args.patient, (REPO_ROOT / args.out_results).resolve()))
        sys.exit(run((REPO_ROOT / args.out_processed).resolve(), (REPO_ROOT / args.out_results).resolve(), args.rel_ref))
    except ValueError as error:
        print(f"[!] 중단: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
