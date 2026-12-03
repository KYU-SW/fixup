# E1 HR 산출: 에피소드 비교 구간·매칭 대조의 5분 HR과 최종 건수(효과값·HR 차이·검정 없음)
#
# 운영 기준: docs/design-notes.md 결정 기록 2026-11-15 "E1 관측·매칭·HR 산출 운영 기준"(HR 산출 전 고정).
#   기준 값은 아래 "E1 전용 설정"에 모은다(constants.py는 수정하지 않음, 값 변경은 제안만).
#
# 사용법(레포 최상위 기준, 가상환경):
#   python -B scripts/analysis/e1_hr.py selftest
#       합성 자료로 RR(C안·84~375샘플·재연결 없음)·HR 결측·창 목록·최소 관측·대조 선택·재선택을 확인한다. 실패하면 종료 코드 1
#   python -B scripts/analysis/e1_hr.py check-session --run-id <RUN_ID> --session-id <SID> --blocks-csv <blocks.csv>
#       실제 1세션의 블록 RR·HR을 기존 점검 결과(blocks.csv, scenario main)와 대조한다. 다르면 종료 코드 1
#   python -B scripts/analysis/e1_hr.py run --run-id <RUN_ID> --out-processed <data/processed/e1/새 폴더> --out-results <results/e1/새 폴더>
#       산출. 출력 폴더가 이미 있으면 중단(덮어쓰기 없음)
#
# 입력(읽기만): results/episodes/episodes_minutes15_L1.csv 필요 열, CGM 시각·값(행 종류 열 포함),
#   S1 segments(seg_idx·seg_start·rr_candidate_within_main·rr_candidate_link_prev_main), 대표 세션의 rpeaks_candidate(seg_idx·peak_row),
#   Summary Time·Activity, 계획 메타데이터(s1_full_run.build_plan)·session_status.csv
# 읽지 않음: 원본 ECG·Accel·라벨 표·보호 자료
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import constants as C  # noqa: E402

# ---------------------------------------------------------------------------
# E1 전용 설정(결정 기록 2026-11-15). 바꾸려면 결정 기록을 먼저 갱신한다
# ---------------------------------------------------------------------------
FS = 250                      # ECG 표본 주파수(Hz)
SEG_SLOTS = 30                # 5분 구간 분모(10초 조각 30개)
PASS_MIN = 24                 # 5분 구간 품질: rr_candidate_within_main 조각 >= 24/30
RR_LO, RR_HI = 84, 375        # RR 허용(샘플, 양 끝 포함) = 1/3~1.5초
MINOBS = {30: 3, 40: 4}       # 비교 구간 분 -> 최소 유효 창 수
NEAR_N = 2                    # 마지막 두 온전한 창 중 >= 1개 유효
DELTAS_MIN = tuple(range(-20, 21, 5))
EUGLY = {"main": {"physiocgm": (90.0, 180.0), "d1namo": (5.0, 10.0)},      # 양 끝 포함
         "sens": {"physiocgm": (70.0, 180.0), "d1namo": (3.9, 10.0)}}
HYPO_L1 = {"physiocgm": C.HYPO_L1_MGDL, "d1namo": C.HYPO_L1_MMOL}
EUGLY_SPAN = (-60, 15)        # 정상 혈당 확인 구간 [c-60, c+15)
HYPO_SPAN = (-120, 60)        # 저혈당 배제 구간 [c-120, c+60)
CGM_GAP_MIN = C.CGM_GAP_BREAK_MIN
RECOVERY_MIN = C.RECOVERY_EXCLUDE_MIN
CALIPERS = {"0.05": 0.05, "none": None}
MAX_CTRL = 3
NONOVERLAP_MIN = 40           # 같은 에피소드 대조끼리 [c-40, c) 겹침 금지
DAY_START_HOUR = C.EPISODE_DAY_START_HOUR

EPI_FILE = REPO_ROOT / "results" / "episodes" / "episodes_minutes15_L1.csv"
EPI_COLS = ["dataset", "patient", "episode", "start_time", "end_time", "last_observed_time", "passes_main_filters"]
PH_ROOT = REPO_ROOT / "data" / "PhysioCGM" / "raw"
D1_GLU_ROOT = REPO_ROOT / "data" / "D1NAMO" / "diabetes_subset_pictures-glucose-food-insulin"
PH_COLS = ["Event Type", "Timestamp (YYYY-MM-DDThh:mm:ss)", "Glucose Value (mg/dL)"]
D1_COLS = ["date", "time", "glucose", "type"]
SEG_COLS = ["seg_idx", "seg_start", "rr_candidate_within_main", "rr_candidate_link_prev_main"]
PHYS_RE = re.compile(r"^\s*(Record \d+|log)_(.+?)_(ECG|SummaryEnhanced)\.csv$")
M5 = pd.Timedelta(minutes=5)


def rd(p, **kw):
    return pd.read_csv(p, encoding="utf-8-sig", low_memory=False, **kw)


def as_bool(s):
    """'True'/'False' 문자열·bool 열을 bool 배열로."""
    return s.astype(str).str.lower().eq("true").to_numpy()


# ---------------------------------------------------------------------------
# 1. 세션 블록 RR·HR (C안, 84~375샘플, 재연결 없음)
# ---------------------------------------------------------------------------
def session_block_rr(seg, rp):
    """세션 하나의 시계 5분 블록별 후보 조각 수와 유효 RR·HR을 만든다.

    입력: seg — DataFrame[seg_idx, seg_start, rr_candidate_within_main, rr_candidate_link_prev_main] (seg_idx = 0..n-1)
          rp — DataFrame[seg_idx, peak_row] (후보 R피크, 파일 행 번호)
    출력: DataFrame[block, n_seg, n_cand, rr_all, rr_ok, rr_ok_s, hr]
          rr_all = 범위 적용 전 RR 수(조각 안 + 같은 블록 경계), rr_ok·rr_ok_s = 84~375샘플 RR 수·시간 합(초),
          hr = 60 x rr_ok / rr_ok_s (rr_ok = 0이면 NaN)
    """
    seg = seg.sort_values("seg_idx").reset_index(drop=True)
    n = len(seg)
    if not (seg["seg_idx"].to_numpy() == np.arange(n)).all():
        raise ValueError("seg_idx가 0..n-1 연속이 아님")
    rp = rp.sort_values("peak_row", kind="stable")
    k_of = rp["seg_idx"].to_numpy(np.int64)
    row = rp["peak_row"].to_numpy(np.int64)
    # 같은 조각 안 연속 피크로 RR을 만든다(인접 후보 -> RR, 범위 밖 RR을 빼도 양옆을 다시 잇지 않음)
    same = k_of[1:] == k_of[:-1]
    dr, kk = (row[1:] - row[:-1])[same], k_of[1:][same]
    first = np.full(n, -1, np.int64)
    last = np.full(n, -1, np.int64)
    if len(row):
        i_f = np.r_[0, np.nonzero(~same)[0] + 1]
        i_l = np.r_[np.nonzero(~same)[0], len(row) - 1]
        first[k_of[i_f]] = row[i_f]
        last[k_of[i_l]] = row[i_l]
    blk = pd.to_datetime(seg["seg_start"]).dt.floor("5min").to_numpy()
    same_blk = np.zeros(n, bool)
    same_blk[1:] = blk[1:] == blk[:-1]
    within = as_bool(seg["rr_candidate_within_main"])
    link = as_bool(seg["rr_candidate_link_prev_main"])
    inr = (dr >= RR_LO) & (dr <= RR_HI)
    m = within[kk]
    int_all = np.bincount(kk[m], minlength=n)
    int_ok = np.bincount(kk[m & inr], minlength=n)
    int_ok_s = np.bincount(kk[m & inr], weights=dr[m & inr], minlength=n) / FS
    # 경계 RR(C안): 앞 조각과 연결(link_prev) + 양쪽 피크 있음 + 같은 5분 블록 안만
    b_has = np.zeros(n, bool)
    b_has[1:] = link[1:] & (first[1:] >= 0) & (last[:-1] >= 0)
    b_rows = np.zeros(n, np.int64)
    b_rows[1:] = first[1:] - last[:-1]
    b_c = b_has & same_blk
    b_ok = b_c & (b_rows >= RR_LO) & (b_rows <= RR_HI)
    df = pd.DataFrame(dict(block=blk, cand=within, rr_all=int_all + b_c, rr_ok=int_ok + b_ok,
                           rr_ok_s=int_ok_s + np.where(b_ok, b_rows / FS, 0.0)))
    g = df.groupby("block").agg(n_seg=("cand", "size"), n_cand=("cand", "sum"), rr_all=("rr_all", "sum"),
                                rr_ok=("rr_ok", "sum"), rr_ok_s=("rr_ok_s", "sum")).reset_index()
    g["hr"] = np.where(g["rr_ok"] > 0, 60 * g["rr_ok"] / g["rr_ok_s"].where(g["rr_ok_s"] > 0), np.nan)
    return g


# ---------------------------------------------------------------------------
# 2. 창·최소 관측·대조 선택(순수 함수)
# ---------------------------------------------------------------------------
def comparison_windows(onset, minutes):
    """[onset - minutes, onset) 안에 온전히 들어가는 시계 정각 5분 창 시작 목록."""
    s = (onset - pd.Timedelta(minutes=minutes)).ceil("5min")
    out = []
    while s + M5 <= onset:
        out.append(s)
        s += M5
    return out


def window_obs(win_starts, lookup):
    """창 목록의 유효 여부·Activity 평균.

    입력: win_starts — 창 시작 목록, lookup — 함수(창 시작 -> Activity 값 또는 None; None = 유효 아님)
          낮 규칙(창 시작 06:00 이후)은 여기서 적용한다
    출력: dict(n_possible, valid(list bool), n_valid, near_ok, act(유효 창 Activity의 동일 가중 평균, 없으면 NaN))
    """
    valid, acts = [], []
    for w in win_starts:
        v = lookup(w) if w.hour >= DAY_START_HOUR else None
        valid.append(v is not None)
        if v is not None:
            acts.append(v)
    a = np.array(acts, float)
    return dict(n_possible=len(win_starts), valid=valid, n_valid=int(sum(valid)), near_ok=bool(any(valid[-NEAR_N:])),
                act=float(np.nanmean(a)) if np.isfinite(a).any() else np.nan)


def passes_min_obs(ob, minutes):
    return ob["n_valid"] >= MINOBS[minutes] and ob["near_ok"]


def select_controls(ep_act, cands, caliper):
    """대조 선택. cands = [(정렬 키 정보 dict(c, d, delta), 관측 dict)] (최소 관측 통과 후보만).

    활동량 결측 대조는 빼고, 차이 <= caliper(None이면 제한 없음), |dAct| -> |δ| -> |d| -> c 순으로
    같은 에피소드 대조끼리 [c-40, c)가 겹치지 않게 최대 MAX_CTRL개. 출력: (선택 목록[(ci, ob, dact)], 활동량 결측 수, 활동량 통과 수)
    """
    q = [(ci, ob, abs(ob["act"] - ep_act)) for ci, ob in cands if not np.isnan(ob["act"])]
    n_missing = len(cands) - len(q)
    if caliper is not None:
        q = [x for x in q if x[2] <= caliper + 1e-9]
    q.sort(key=lambda x: (x[2], abs(x[0]["delta"]), abs(x[0]["d"]), x[0]["c"]))
    sel = []
    for ci, ob, da in q:
        if len(sel) == MAX_CTRL:
            break
        if all(abs((ci["c"] - s[0]["c"]) / pd.Timedelta(minutes=1)) >= NONOVERLAP_MIN for s in sel):
            sel.append((ci, ob, da))
    return sel, n_missing, len(q)


def cover_ok(tn, a, b):
    """[a, b) 안 CGM 관측 인덱스와 간격 조건(양 끝·관측 사이 모두 < 15분)."""
    i, j = np.searchsorted(tn, a, "left"), np.searchsorted(tn, b, "left")
    if j <= i:
        return False, i, j
    pts = np.r_[a, tn[i:j], b]
    return bool((np.diff(pts) < np.timedelta64(CGM_GAP_MIN, "m")).all()), i, j


def glucose_checks(ds, c, tn, val, txt, ep_spans):
    """대조 후보 c의 정상 혈당(주·민감도)·저혈당 배제 판정. 출력: dict(eug_main, eug_sens, hypo) 각 'ok' 또는 사유."""
    out = {}
    a, b = (c + pd.Timedelta(minutes=EUGLY_SPAN[0])).to_datetime64(), (c + pd.Timedelta(minutes=EUGLY_SPAN[1])).to_datetime64()
    okc, i, j = cover_ok(tn, a, b)
    for eu, rng in EUGLY.items():
        lo, hi = rng[ds]
        if not okc:
            out[f"eug_{eu}"] = "eugly_insufficient_obs"
        elif (txt[i:j] == "conflict").any():
            out[f"eug_{eu}"] = "eugly_uninterpretable"
        elif (txt[i:j] != "").any() or not ((val[i:j] >= lo) & (val[i:j] <= hi)).all():
            out[f"eug_{eu}"] = "eugly_out_of_range"
        else:
            out[f"eug_{eu}"] = "ok"
    a, b = (c + pd.Timedelta(minutes=HYPO_SPAN[0])).to_datetime64(), (c + pd.Timedelta(minutes=HYPO_SPAN[1])).to_datetime64()
    okc, i, j = cover_ok(tn, a, b)
    if not okc:
        out["hypo"] = "hypo_insufficient_obs"
    elif (txt[i:j] == "conflict").any():
        out["hypo"] = "hypo_uninterpretable"
    elif (txt[i:j] == C.CGM_LOW_TEXT).any() or ((txt[i:j] == "") & (val[i:j] < HYPO_L1[ds])).any():
        out["hypo"] = "hypo_value"
    elif len(ep_spans) and ((ep_spans[:, 0] < b) & (ep_spans[:, 1] > a)).any():
        out["hypo"] = "near_episode"
    else:
        out["hypo"] = "ok"
    return out


# ---------------------------------------------------------------------------
# 3. 합성 시험
# ---------------------------------------------------------------------------
def selftest():
    """합성 자료로 핵심 규칙을 확인한다. 출력: 실패 메시지 목록(빈 목록 = 통과)"""
    bad = []

    def chk(name, cond):
        print(f"  [{'OK' if cond else '!!'}] {name}")
        if not cond:
            bad.append(name)

    t0 = pd.Timestamp("2022-01-01 10:04:30")
    # 조각 0~2는 10:00 블록(10:04:30, 10:04:40, 10:04:50), 조각 3은 10:05 블록(블록 넘는 경계)
    seg = pd.DataFrame(dict(seg_idx=[0, 1, 2, 3],
                            seg_start=[str(t0 + pd.Timedelta(seconds=10 * k)) for k in range(4)],
                            rr_candidate_within_main=[True, True, False, True],
                            rr_candidate_link_prev_main=[False, True, False, True]))
    # 조각 0: 0,200,400 (RR 200,200), 조각 1: 2600(경계 2200 범위 밖), 2680(80 범위 밖), 2900(220) -> 재연결 없음
    # 조각 2: 후보 아님(5000,5200), 조각 3: 7600, 7800 (경계 link True지만 블록 다름 -> 제외, 조각 안 200)
    rp = pd.DataFrame(dict(seg_idx=[0, 0, 0, 1, 1, 1, 2, 2, 3, 3], peak_row=[0, 200, 400, 2600, 2680, 2900, 5000, 5200, 7600, 7800]))
    g = session_block_rr(seg, rp).set_index("block")
    b0, b1 = pd.Timestamp("2022-01-01 10:00"), pd.Timestamp("2022-01-01 10:05")
    chk("블록 10:00 n_cand 2 / n_seg 3", g.at[b0, "n_cand"] == 2 and g.at[b0, "n_seg"] == 3)
    chk("블록 10:00 rr_all 5(조각 안 4 + 같은 블록 경계 1)", g.at[b0, "rr_all"] == 5)
    chk("블록 10:00 rr_ok 3(200,200,220, 80·2200 제외·재연결 없음)", g.at[b0, "rr_ok"] == 3)
    chk("블록 10:00 HR = 60 x 3 / (620/250)", abs(g.at[b0, "hr"] - 60 * 3 / (620 / 250)) < 1e-9)
    chk("블록 10:05 rr_all 1(블록 넘는 경계 제외, C안)", g.at[b1, "rr_all"] == 1 and g.at[b1, "rr_ok"] == 1)
    # RR 0 -> HR NaN
    seg2 = seg.copy()
    rp2 = pd.DataFrame(dict(seg_idx=[0, 3], peak_row=[0, 7600]))
    g2 = session_block_rr(seg2, rp2).set_index("block")
    chk("유효 RR 0 블록 HR 결측", np.isnan(g2.at[b0, "hr"]) and g2.at[b0, "rr_ok"] == 0)
    # 범위 양 끝 포함
    rp3 = pd.DataFrame(dict(seg_idx=[0, 0, 0], peak_row=[0, 84, 459]))
    g3 = session_block_rr(seg, rp3).set_index("block")
    chk("84·375샘플 양 끝 포함", g3.at[b0, "rr_ok"] == 2)
    # 창 목록
    chk("시작이 격자 밖이면 30분 창 5개", len(comparison_windows(pd.Timestamp("2022-01-01 12:03"), 30)) == 5)
    chk("시작이 격자 위면 30분 창 6개", len(comparison_windows(pd.Timestamp("2022-01-01 12:00"), 30)) == 6)
    chk("40분 창 7개(격자 밖)", len(comparison_windows(pd.Timestamp("2022-01-01 12:03"), 40)) == 7)
    # 낮 규칙·최소 관측
    ws = comparison_windows(pd.Timestamp("2022-01-01 06:12"), 30)
    ob = window_obs(ws, lambda w: 0.1)
    chk("06:00 이전 창은 유효 아님(06:12 시작 -> 05:45~06:10 중 06:00 이후 2개)", ob["n_valid"] == 2)
    ws = comparison_windows(pd.Timestamp("2022-01-01 12:03"), 30)
    valid_set = set(ws[:3])
    ob = window_obs(ws, lambda w: 0.1 if w in valid_set else None)
    chk("유효 3개지만 마지막 두 창 무효 -> 최소 관측 탈락", ob["n_valid"] == 3 and not passes_min_obs(ob, 30))
    valid_set = set(ws[2:])
    ob = window_obs(ws, lambda w: 0.1 if w in valid_set else None)
    chk("마지막 3개 유효 -> 통과", passes_min_obs(ob, 30))
    # HR 결측으로 사용 창이 바뀌면 Activity 평균 재계산
    act = {w: (0.1 if i < 4 else 0.5) for i, w in enumerate(ws)}
    ob_q = window_obs(ws, lambda w: act[w])
    ob_h = window_obs(ws, lambda w: act[w] if w != ws[4] else None)
    chk("HR 결측 창 제외 시 Activity 평균 다시 계산", abs(ob_q["act"] - 0.18) < 1e-9 and abs(ob_h["act"] - 0.1) < 1e-9)
    # 대조 선택·비중첩·재선택
    base = pd.Timestamp("2022-01-02 12:00")

    def cand(dmin, d, delta, a):
        return (dict(c=base + pd.Timedelta(minutes=dmin), d=d, delta=delta), dict(act=a))
    cs = [cand(0, 1, 0, 0.10), cand(5, 1, 5, 0.10), cand(60, 2, 0, 0.11), cand(120, 3, 0, 0.12), cand(200, 4, 0, 0.30), cand(300, 5, 0, np.nan)]
    sel, nm, na = select_controls(0.10, cs, 0.05)
    chk("비중첩(0·5분 겹침 -> 하나만) + 최대 3개 + 0.05 제한 + 결측 제외",
        [s[0]["c"] for s in sel] == [base, base + pd.Timedelta(minutes=60), base + pd.Timedelta(minutes=120)] and nm == 1 and na == 4)
    cs2 = [x for x in cs if x[0]["c"] != base]          # 첫 대조가 HR 계산 불가가 되면
    sel2, _, _ = select_controls(0.10, cs2, 0.05)
    chk("재선택: 다음 후보(5분 뒤)로 채움", [s[0]["c"] for s in sel2] == [base + pd.Timedelta(minutes=5), base + pd.Timedelta(minutes=60), base + pd.Timedelta(minutes=120)])
    sel3, _, _ = select_controls(0.10, cs, None)
    chk("제한 없음이어도 최대 3개", len(sel3) == 3)
    # CGM 판정
    tn = (pd.date_range("2022-01-02 09:00", "2022-01-02 15:00", freq="5min")).to_numpy("datetime64[ns]")
    val = np.full(len(tn), 120.0)
    txt = np.array([""] * len(tn), dtype=object)
    r = glucose_checks("physiocgm", pd.Timestamp("2022-01-02 12:00"), tn, val, txt, np.empty((0, 2), "datetime64[ns]"))
    chk("정상 혈당·저혈당 배제 통과", r == dict(eug_main="ok", eug_sens="ok", hypo="ok"))
    val2 = val.copy(); val2[np.searchsorted(tn, np.datetime64("2022-01-02T11:30"))] = 85.0
    r = glucose_checks("physiocgm", pd.Timestamp("2022-01-02 12:00"), tn, val2, txt, np.empty((0, 2), "datetime64[ns]"))
    chk("85 mg/dL: 주 범위 밖, 민감도 통과", r["eug_main"] == "eugly_out_of_range" and r["eug_sens"] == "ok")
    val3 = val.copy(); val3[np.searchsorted(tn, np.datetime64("2022-01-02T10:30"))] = 65.0
    r = glucose_checks("physiocgm", pd.Timestamp("2022-01-02 12:00"), tn, val3, txt, np.empty((0, 2), "datetime64[ns]"))
    chk("c-90분 65 mg/dL -> hypo_value", r["hypo"] == "hypo_value")
    keep = np.ones(len(tn), bool); keep[(tn >= np.datetime64("2022-01-02T12:30")) & (tn < np.datetime64("2022-01-02T12:50"))] = False
    r = glucose_checks("physiocgm", pd.Timestamp("2022-01-02 12:00"), tn[keep], val[keep], txt[keep], np.empty((0, 2), "datetime64[ns]"))
    chk("[c-120, c+60) 안 25분 간격(12:25->12:50) -> hypo_insufficient_obs(정상 혈당 구간은 통과)", r["hypo"] == "hypo_insufficient_obs" and r["eug_main"] == "ok")
    txt4 = txt.copy(); txt4[np.searchsorted(tn, np.datetime64("2022-01-02T11:50"))] = "conflict"
    r = glucose_checks("physiocgm", pd.Timestamp("2022-01-02 12:00"), tn, val, txt4, np.empty((0, 2), "datetime64[ns]"))
    chk("conflict -> 해석 불가 사유", r["eug_main"] == "eugly_uninterpretable" and r["hypo"] == "hypo_uninterpretable")
    sp = np.array([[np.datetime64("2022-01-02T12:30"), np.datetime64("2022-01-02T14:00")]], "datetime64[ns]")
    r = glucose_checks("physiocgm", pd.Timestamp("2022-01-02 12:00"), tn, val, txt, sp)
    chk("에피소드 구간과 겹침 -> near_episode", r["hypo"] == "near_episode")
    chk("D1NAMO 5.0·10.0 양 끝 포함", glucose_checks("d1namo", pd.Timestamp("2022-01-02 12:00"), tn,
                                                      np.where(np.arange(len(tn)) % 2, 5.0, 10.0), txt, np.empty((0, 2), "datetime64[ns]"))["eug_main"] == "ok")
    return bad


# ---------------------------------------------------------------------------
# 4. 실제 데이터 읽기
# ---------------------------------------------------------------------------
def load_run_meta(run_id):
    """계획 메타데이터(planned)·세션 try 폴더. 출력: (planned DataFrame, {session_id: try 폴더 Path})"""
    import s1_full_run as R
    run = R.DATA_ROOT / run_id
    agg = sorted((R.REPORT_ROOT / run_id).glob("aggregate_*"))
    if not agg:
        raise SystemExit(f"[!] 집계 폴더 없음: {R.REPORT_ROOT / run_id}")
    plan, _ = R.build_plan()
    planned = plan[plan["plan_status"] == "planned"].reset_index(drop=True)
    planned["patient"] = planned["patient"].astype(str)
    ss = rd(agg[-1] / "session_status.csv")
    # try_name이 빈 행(완료 결과 없음)은 연결하지 않는다. 계획 세션이 빠지면 읽기 단계에서 실패로 기록된다
    tries = {r.session_id: run / "sessions" / r.session_id / r.try_name for r in ss.itertuples() if isinstance(r.try_name, str)}
    return planned, tries


def read_segments(tdir):
    return rd(tdir / "segments.csv", usecols=SEG_COLS)


def read_rpeaks(tdir):
    return rd(tdir / "rpeaks_candidate.csv", usecols=["seg_idx", "peak_row"])


def find_summary(r):
    """계획 행의 ECG 경로와 같은 세션 Summary 파일(앞 공백 없는 이름 우선)."""
    ecg = Path(r.ecg_path)
    if r.dataset == "d1namo":
        p = REPO_ROOT / "data" / "D1NAMO" / "diabetes_subset_sensor_data" / str(r.patient) / "sensor_data" / r.session / f"{r.session}_Summary.csv"
        return p if p.exists() else None
    m = PHYS_RE.match(ecg.name)
    if not m:
        return None
    c = [f for f in ecg.parent.iterdir() if (mm := PHYS_RE.match(f.name)) and mm.group(3) == "SummaryEnhanced" and mm.group(1) == m.group(1)]
    c.sort(key=lambda f: (f.name.strip() != f.name, f.name))
    return c[0] if c else None


def block_activity(blocks, summary_path):
    """블록 [s, s+5분)의 Activity 평균(배정 A: 행 시각 t in [s, s+5분)). 출력: (평균 배열, 행 수 배열)"""
    sm = pd.read_csv(summary_path, usecols=["Time", "Activity"], dtype=str)
    ts = pd.to_datetime(sm["Time"], format=C.ZEPHYR_TIME_FORMAT, errors="coerce")
    a = pd.to_numeric(sm["Activity"], errors="coerce").to_numpy(float)
    ok = ts.notna().to_numpy()
    tn = ts[ok].to_numpy("datetime64[ns]")
    a = a[ok]
    o = np.argsort(tn, kind="stable")
    tn, a = tn[o], a[o]
    cs = np.r_[0.0, np.cumsum(np.nan_to_num(a))]
    cn = np.r_[0, np.cumsum(~np.isnan(a))]
    s0 = np.asarray(blocks, "datetime64[ns]")
    lo, hi = np.searchsorted(tn, s0, "left"), np.searchsorted(tn, s0 + np.timedelta64(300, "s"), "left")
    n = cn[hi] - cn[lo]
    return np.where(n > 0, (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan), n


def load_cgm(ds, p):
    """CGM 시각·값만 읽어 count_hypo_episodes.clean_cgm 규칙으로 정리. 출력: (시각 ns, 값, 문자 표시)"""
    import count_hypo_episodes as EP
    if ds == "physiocgm":
        d = pd.read_csv(PH_ROOT / p / "cgm.csv", usecols=PH_COLS, dtype=str)
        d = d[d["Event Type"] == "EGV"]
        t = pd.to_datetime(d[PH_COLS[1]].str.replace("T", " "), format="%Y-%m-%d %H:%M:%S")
        raw = d[PH_COLS[2]]
    else:
        d = pd.read_csv(D1_GLU_ROOT / p / "glucose.csv", usecols=D1_COLS, dtype=str)
        d = d[d["type"] == "cgm"]
        t = pd.to_datetime(d["date"] + " " + d["time"], format="%Y-%m-%d %H:%M:%S")
        raw = d["glucose"]
    cg = pd.DataFrame(dict(time=t.values, raw_value=raw.values, value=pd.to_numeric(raw, errors="coerce").values))
    clean, _ = EP.clean_cgm(cg)
    return clean["time"].to_numpy("datetime64[ns]"), clean["value"].to_numpy(float), clean["text"].to_numpy()


# ---------------------------------------------------------------------------
# 5. 실제 1세션 대조
# ---------------------------------------------------------------------------
def check_session(run_id, sid, blocks_csv):
    """세션 하나의 session_block_rr 결과를 기존 blocks.csv(scenario main)와 비교. 출력: 불일치 수"""
    planned, tries = load_run_meta(run_id)
    t = tries[sid]
    g = session_block_rr(read_segments(t), read_rpeaks(t))
    ref = rd(blocks_csv)
    ref = ref[(ref["session_id"] == sid) & (ref["scenario"] == "main")].copy()
    ref["block"] = pd.to_datetime(ref["block"])
    m = g.merge(ref[["block", "n_seg", "n_cand", "rr_all", "rr_ok", "rr_ok_s", "hr_mean_rr"]], on="block", how="outer",
                suffixes=("", "_ref"), indicator=True)
    n_bad = int((m["_merge"] != "both").sum())
    for c in ("n_seg", "n_cand", "rr_all", "rr_ok"):
        n_bad += int((m[c] != m[f"{c}_ref"]).sum())
    n_bad += int((~np.isclose(m["rr_ok_s"], m["rr_ok_s_ref"], atol=1e-9)).sum())
    n_bad += int((~np.isclose(m["hr"], m["hr_mean_rr"], atol=1e-9, equal_nan=True)).sum())
    print(f"  세션 {sid}: 블록 {len(g)}, 기준 {len(ref)}, 불일치 {n_bad}, HR 결측 {int(g['hr'].isna().sum())}")
    return n_bad


# ---------------------------------------------------------------------------
# 6. 산출
# ---------------------------------------------------------------------------
def run(run_id, out_proc, out_res):
    T0 = time.perf_counter()
    for o in (out_proc, out_res):
        if o.exists():
            raise SystemExit(f"[!] 출력 폴더가 이미 있음: {o}")
    planned, tries = load_run_meta(run_id)
    fails = []
    # 6-0. 필수 파일·열
    miss = []
    hdr = list(rd(EPI_FILE, nrows=0).columns)
    if not set(EPI_COLS) <= set(hdr):
        miss.append(f"{EPI_FILE}: {set(EPI_COLS) - set(hdr)}")
    E_all = rd(EPI_FILE, usecols=EPI_COLS, dtype={"patient": str})
    for c in ("start_time", "end_time", "last_observed_time"):
        E_all[c] = pd.to_datetime(E_all[c])
    E = E_all[as_bool(E_all["passes_main_filters"])].copy()
    for ds, p in E[["dataset", "patient"]].drop_duplicates().itertuples(index=False):
        f, cols = (PH_ROOT / p / "cgm.csv", PH_COLS) if ds == "physiocgm" else (D1_GLU_ROOT / p / "glucose.csv", D1_COLS)
        if not f.exists() or not set(cols) <= set(rd(f, nrows=0).columns):
            miss.append(f"{f}: 파일 또는 열 없음")
    for ds in ("physiocgm", "d1namo"):
        ep_p = set(E.loc[E["dataset"] == ds, "patient"])
        if ep_p and not ep_p & set(planned.loc[planned["dataset"] == ds, "patient"]):
            miss.append(f"{ds}: 에피소드 환자가 계획 메타데이터와 연결 안 됨")
    if miss:
        raise SystemExit("[!] 필수 항목 확인 불가 -> 중단\n" + "\n".join(miss))
    pats = set(map(tuple, E[["dataset", "patient"]].values))
    rows_by_sid = {r.session_id: r for r in planned.itertuples()}

    # 6-1. 품질 통과 블록·대표 세션(세션 조각 합치지 않음)
    segs, qb = {}, []
    for r in planned.itertuples():
        if (r.dataset, r.patient) not in pats:
            continue
        try:
            s = read_segments(tries[r.session_id])
        except Exception as e:
            fails.append(dict(stage="segments", target=r.session_id, error=f"{type(e).__name__}: {e}"))
            continue
        if not len(s):
            continue
        segs[r.session_id] = s
        b = pd.DataFrame(dict(block=pd.to_datetime(s["seg_start"]).dt.floor("5min"), cand=as_bool(s["rr_candidate_within_main"])))
        g = b.groupby("block")["cand"].sum().reset_index(name="n_cand")
        g["dataset"], g["patient"], g["session_id"] = r.dataset, r.patient, r.session_id
        qb.append(g[g["n_cand"] >= PASS_MIN])
    Q = pd.concat(qb, ignore_index=True).sort_values(["dataset", "patient", "block", "n_cand", "session_id"],
                                                      ascending=[True, True, True, False, True])
    n_multi = int(Q.duplicated(["dataset", "patient", "block"], keep=False).sum())
    Q = Q.drop_duplicates(["dataset", "patient", "block"])
    REP = {(r.dataset, r.patient, r.block.value): r.session_id for r in Q.itertuples()}
    print(f"  품질 통과 대표 블록 {len(Q)}, 같은 구간 통과 세션 2개 이상 행 {n_multi}, {time.perf_counter() - T0:.0f}s", flush=True)

    # 6-2. 에피소드·후보(CGM 단계)와 필요한 창
    cand_by_ep, need = {}, set()
    for (ds, p), Ep in E.groupby(["dataset", "patient"]):
        try:
            tn, val, txt = load_cgm(ds, p)
        except Exception as e:
            fails.append(dict(stage="cgm", target=f"{ds}/{p}", error=f"{type(e).__name__}: {e}"))
            continue
        ex = E_all[(E_all["dataset"] == ds) & (E_all["patient"] == p)]
        ex_end = ex["end_time"].fillna(ex["last_observed_time"]) + pd.Timedelta(minutes=RECOVERY_MIN)
        spans = np.c_[ex["start_time"].to_numpy("datetime64[ns]"), ex_end.to_numpy("datetime64[ns]")]
        lo_lim, hi_lim = tn[0], tn[-1]
        n_days = int((hi_lim - lo_lim) / np.timedelta64(1, "D")) + 2
        for e in Ep.itertuples():
            o = e.start_time
            for mins in MINOBS:
                for w in comparison_windows(o, mins):
                    need.add((ds, p, w.value))
            cl = []
            for d in range(-n_days, n_days + 1):
                if d == 0:
                    continue
                for dl in DELTAS_MIN:
                    c = o + pd.Timedelta(days=d) + pd.Timedelta(minutes=dl)
                    if c.date() == o.date():
                        continue
                    if (c + pd.Timedelta(minutes=HYPO_SPAN[0])).to_datetime64() < lo_lim or (c + pd.Timedelta(minutes=HYPO_SPAN[1])).to_datetime64() > hi_lim:
                        continue
                    ci = dict(d=d, delta=dl, c=c, day=c.hour >= DAY_START_HOUR)
                    if ci["day"]:
                        ci.update(glucose_checks(ds, c, tn, val, txt, spans))
                        if ci["hypo"] == "ok" and (ci["eug_main"] == "ok" or ci["eug_sens"] == "ok"):
                            for mins in MINOBS:
                                for w in comparison_windows(c, mins):
                                    need.add((ds, p, w.value))
                    cl.append(ci)
            cand_by_ep[(ds, p, e.episode)] = cl
    print(f"  CGM 단계 완료, 필요한 창 {len(need)}, {time.perf_counter() - T0:.0f}s", flush=True)

    # 6-3. 대표 세션만 후보 R피크·Summary 읽어 블록 RR·HR·Activity
    sids = sorted({REP[k] for k in need if k in REP})
    hb = []
    for i, sid in enumerate(sids, 1):
        r = rows_by_sid[sid]
        try:
            g = session_block_rr(segs[sid], read_rpeaks(tries[sid]))
            sp = find_summary(r)
            if sp is None:
                g["actA"], g["nrowA"] = np.nan, 0
                fails.append(dict(stage="summary", target=sid, error="Summary 파일 없음"))
            else:
                g["actA"], g["nrowA"] = block_activity(g["block"], sp)
            g["dataset"], g["patient"], g["session_id"] = r.dataset, r.patient, sid
            hb.append(g)
        except Exception as e:
            fails.append(dict(stage="rpeaks_or_summary", target=sid, error=f"{type(e).__name__}: {e}"))
        if i % 25 == 0:
            print(f"  대표 세션 {i}/{len(sids)}, {time.perf_counter() - T0:.0f}s", flush=True)
    H = pd.concat(hb, ignore_index=True)
    H["is_rep_pass"] = [REP.get((r.dataset, r.patient, r.block.value)) == r.session_id for r in H.itertuples()]
    Hr = H[H["is_rep_pass"]]
    ACT_Q = {(r.dataset, r.patient, r.block.value): r.actA for r in Hr.itertuples()}           # 품질 통과(HR 무관)
    ACT_H = {(r.dataset, r.patient, r.block.value): r.actA for r in Hr.itertuples() if np.isfinite(r.hr)}   # + HR 계산 가능
    # 대표 세션을 읽지 못한 품질 통과 창은 HR 확인 불가 -> 유효 아님(건수 보고)
    n_rep_unread = sum(1 for k in need if k in REP and k not in ACT_Q)
    print(f"  대표 세션 {len(sids)}, 품질 통과 창 {len(ACT_Q)}, HR 계산 가능 {len(ACT_H)}, 읽기 실패로 확인 불가 창 {n_rep_unread}, {time.perf_counter() - T0:.0f}s", flush=True)

    # 6-4. 매칭(단계 1 = 품질만, 단계 2 = 품질 + HR 계산 가능). 대조 선택에는 HR 값을 쓰지 않음
    ep_rows, f_rows, c_rows = [], [], []
    for (ds, p), Ep in E.groupby(["dataset", "patient"]):
        lookQ = lambda w, ds=ds, p=p: ACT_Q.get((ds, p, w.value))
        lookH = lambda w, ds=ds, p=p: ACT_H.get((ds, p, w.value))
        for e in Ep.itertuples():
            cl = cand_by_ep.get((ds, p, e.episode))
            if cl is None:
                continue
            o = e.start_time
            for mins in MINOBS:
                ws = comparison_windows(o, mins)
                eq, eh = window_obs(ws, lookQ), window_obs(ws, lookH)
                ep_rows.append(dict(dataset=ds, patient=p, episode=e.episode, onset=o, minutes=mins, n_possible=len(ws),
                                    n_valid_quality=eq["n_valid"], n_valid_hr=eh["n_valid"], near_ok_hr=eh["near_ok"],
                                    pos_hr="".join("1" if v else "0" for v in eh["valid"]),
                                    minobs_quality=passes_min_obs(eq, mins), minobs_hr=passes_min_obs(eh, mins), act_hr=eh["act"]))
                cobs = {}
                for eu in EUGLY:
                    base = [ci for ci in cl if ci["day"]]
                    st_e = [ci for ci in base if ci[f"eug_{eu}"] == "ok"]
                    st_h = [ci for ci in st_e if ci["hypo"] == "ok"]
                    for stage, look, eo in (("quality", lookQ, eq), ("hr", lookH, eh)):
                        qd = []
                        for j, ci in enumerate(st_h):
                            key = (id(ci), stage)
                            if key not in cobs:
                                cobs[key] = window_obs(comparison_windows(ci["c"], mins), look)
                            if passes_min_obs(cobs[key], mins):
                                qd.append((ci, cobs[key]))
                        for cal_name, cal in CALIPERS.items():
                            f = dict(dataset=ds, patient=p, episode=e.episode, minutes=mins, eugly=eu, caliper=cal_name, stage=stage,
                                     n_time=len(cl), n_day=len(base), n_eugly=len(st_e), n_hypo_clear=len(st_h), n_obs=len(qd))
                            for k in ("eugly_insufficient_obs", "eugly_uninterpretable", "eugly_out_of_range"):
                                f[f"x_{k}"] = sum(ci[f"eug_{eu}"] == k for ci in base)
                            for k in ("hypo_insufficient_obs", "hypo_uninterpretable", "hypo_value", "near_episode"):
                                f[f"x_{k}"] = sum(ci["hypo"] == k for ci in st_e)
                            if not passes_min_obs(eo, mins):
                                sel, nm, na, reason = [], 0, 0, f"episode_insufficient_obs_{stage}"
                            elif np.isnan(eo["act"]):
                                sel, nm, na, reason = [], 0, 0, "episode_activity_missing"
                            else:
                                sel, nm, na = select_controls(eo["act"], qd, cal)
                                reason = "ok"
                                if not sel:
                                    for s_ in ("n_time", "n_day", "n_eugly", "n_hypo_clear", "n_obs"):
                                        if f[s_] == 0:
                                            reason = "no_ctrl_" + s_[2:]
                                            break
                                    else:
                                        reason = "no_ctrl_activity"
                            f.update(x_ctrl_activity_missing=nm, n_activity=na, n_selected=len(sel), reason=reason)
                            f_rows.append(f)
                            for ci, ob, da in sel:
                                both = sum(a and b for a, b in zip(eh["valid"], ob["valid"])) if stage == "hr" else np.nan
                                c_rows.append(dict(dataset=ds, patient=p, episode=e.episode, minutes=mins, eugly=eu, caliper=cal_name,
                                                   stage=stage, c=ci["c"], d=ci["d"], delta=ci["delta"], ep_act=eo["act"], ctrl_act=ob["act"],
                                                   d_act=eo["act"] - ob["act"], ctrl_n_valid=ob["n_valid"],
                                                   pos_ctrl="".join("1" if v else "0" for v in ob["valid"]), n_pos_both=both))
        print(f"  매칭 {ds}/{p} 에피소드 {len(Ep)}, {time.perf_counter() - T0:.0f}s", flush=True)

    EPR, F, CT = pd.DataFrame(ep_rows), pd.DataFrame(f_rows), pd.DataFrame(c_rows)
    key = ["dataset", "patient", "episode", "minutes", "eugly", "caliper"]
    # 재선택 비교(단계 1 대비 단계 2)
    cq = CT[CT["stage"] == "quality"].assign(in_q=True)[key + ["c", "in_q"]]
    ch = CT[CT["stage"] == "hr"].assign(in_h=True)[key + ["c", "in_h"]]
    RS = cq.merge(ch, on=key + ["c"], how="outer")
    RS["in_q"] = RS["in_q"].fillna(False).astype(bool)
    RS["in_h"] = RS["in_h"].fillna(False).astype(bool)
    # 같은 조건 안 다른 에피소드 대조와의 재사용·40분 안 중첩
    CH = CT[CT["stage"] == "hr"].copy()
    CH["reuse_same_c"] = CH.duplicated(["minutes", "eugly", "caliper", "dataset", "patient", "c"], keep=False)
    CH["overlap_other_episode"] = False
    for _, G in CH.groupby(["minutes", "eugly", "caliper", "dataset", "patient"]):
        cc = G["c"].to_numpy("datetime64[ns]")
        en = G["episode"].to_numpy()
        for i, idx in enumerate(G.index):
            CH.at[idx, "overlap_other_episode"] = bool(((np.abs(cc - cc[i]) < np.timedelta64(NONOVERLAP_MIN, "m")) & (en != en[i])).any())

    out_proc.mkdir(parents=True)
    H.to_csv(out_proc / "hr_blocks.csv", index=False, encoding="utf-8-sig")
    out_res.mkdir(parents=True)
    EPR.to_csv(out_res / "episodes.csv", index=False, encoding="utf-8-sig")
    F.to_csv(out_res / "funnel.csv", index=False, encoding="utf-8-sig")
    CH.to_csv(out_res / "controls_hr_stage.csv", index=False, encoding="utf-8-sig")
    RS.to_csv(out_res / "reselection.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fails, columns=["stage", "target", "error"]).to_csv(out_res / "failures.csv", index=False, encoding="utf-8-sig")

    # 6-5. 요약(효과값·HR 차이 없음)
    L = [f"E1 HR 산출 최종 건수, run {run_id}, 소요 {time.perf_counter() - T0:.0f}s",
         f"실패 {len(fails)}: {[(x['stage'], x['target']) for x in fails]}",
         f"대상 에피소드(passes_main_filters) {len(E)}, 대표 세션 읽음 {len(sids)}, 같은 구간 통과 세션 2개 이상 행 {n_multi}, 대표 세션 미확인 창 {n_rep_unread}", ""]
    for mins in MINOBS:
        R_ = EPR[EPR["minutes"] == mins]
        for ds, G in R_.groupby("dataset"):
            L.append(f"[-{mins}, 0) {ds}: 최소 관측 품질만 {int(G['minobs_quality'].sum())} -> HR 계산 가능 창 기준 {int(G['minobs_hr'].sum())}"
                     f"(환자 {G.loc[G['minobs_hr'], 'patient'].nunique()}), HR 결측 때문에 탈락 {int((G['minobs_quality'] & ~G['minobs_hr']).sum())}")
    L.append("")
    for k, G in F[F["stage"] == "hr"].groupby(["minutes", "eugly", "caliper"]):
        for ds, D in G.groupby("dataset"):
            ok = D["n_selected"] > 0
            L.append(f"{k} {ds}: 최종 에피소드 {int(ok.sum())}(환자 {D.loc[ok, 'patient'].nunique()}), 대조 합 {int(D['n_selected'].sum())}, "
                     f"대조 3/2/1 = {int((D['n_selected'] == 3).sum())}/{int((D['n_selected'] == 2).sum())}/{int((D['n_selected'] == 1).sum())}, "
                     f"사유 {D.loc[~ok, 'reason'].value_counts().to_dict()}")
            Qd = F[(F["stage"] == "quality") & (F["minutes"] == k[0]) & (F["eugly"] == k[1]) & (F["caliper"] == k[2]) & (F["dataset"] == ds)]
            L.append(f"    (품질만 단계: 에피소드 {int((Qd['n_selected'] > 0).sum())}, 대조 합 {int(Qd['n_selected'].sum())})")
    L.append("")
    m = (RS["minutes"] == 30) & (RS["eugly"] == "main") & (RS["caliper"] == "0.05")
    L.append(f"재선택(30분·5~10·0.05): 품질 단계 대조 {int(RS.loc[m, 'in_q'].sum())}, HR 단계 대조 {int(RS.loc[m, 'in_h'].sum())}, "
             f"HR 단계에서 빠짐 {int((RS.loc[m, 'in_q'] & ~RS.loc[m, 'in_h']).sum())}, 새로 들어옴 {int((~RS.loc[m, 'in_q'] & RS.loc[m, 'in_h']).sum())}")
    for k, G in CH.groupby(["minutes", "eugly", "caliper"]):
        L.append(f"HR 단계 대조 {k}: {len(G)}, |dAct| 중앙 {G['d_act'].abs().median():.4f}·최대 {G['d_act'].abs().max():.4f}, "
                 f"같은 c 재사용 {int(G['reuse_same_c'].sum())}, 다른 에피소드 대조와 40분 안 중첩 {int(G['overlap_other_episode'].sum())}, "
                 f"창 위치 공통 수 분포 {G['n_pos_both'].value_counts().sort_index().to_dict()}")
    # 환자당 하루 첫 에피소드(대상 에피소드 중 같은 환자·날짜 첫 시작). 중첩 제거를 보장하지 않음
    first = E.sort_values("start_time").assign(day=lambda x: x["start_time"].dt.date).drop_duplicates(["dataset", "patient", "day"])
    fk = set(map(tuple, first[["dataset", "patient", "episode"]].values))
    Fm = F[(F["stage"] == "hr") & (F["minutes"] == 30) & (F["eugly"] == "main") & (F["caliper"] == "0.05")]
    Fm = Fm[[t in fk for t in map(tuple, Fm[["dataset", "patient", "episode"]].values)]]
    L.append(f"환자당 하루 첫 에피소드만(30분·5~10·0.05): 최종 에피소드 {Fm.groupby('dataset').apply(lambda d: int((d['n_selected'] > 0).sum())).to_dict()}, "
             f"환자 {Fm[Fm['n_selected'] > 0].groupby('dataset')['patient'].nunique().to_dict()}")
    L.append("")
    # HR 전체 범위·관측량(사용 창 전체, 에피소드·대조 구분 없음)
    used = set()
    for r in EPR[EPR["minobs_hr"]].itertuples():
        for w, v in zip(comparison_windows(r.onset, r.minutes), r.pos_hr):
            if v == "1":
                used.add((r.dataset, r.patient, w.value))
    for r in CH.itertuples():
        for w, v in zip(comparison_windows(r.c, r.minutes), r.pos_ctrl):
            if v == "1":
                used.add((r.dataset, r.patient, w.value))
    U = Hr[[(r.dataset, r.patient, r.block.value) in used for r in Hr.itertuples()]]
    L.append(f"사용 창(모든 조건 합집합, 에피소드·대조 구분 없음) {len(U)}: HR 최소 {U['hr'].min():.1f}·최대 {U['hr'].max():.1f} bpm, "
             f"유효 RR 수 최소/중앙/최대 {U['rr_ok'].min()}/{U['rr_ok'].median():.0f}/{U['rr_ok'].max()}, "
             f"유효 RR 시간 합(초) 최소/중앙 {U['rr_ok_s'].min():.1f}/{U['rr_ok_s'].median():.1f}, 제외 RR 비율 중앙 {(1 - U['rr_ok'] / U['rr_all']).median():.4f}")
    L.append(f"품질 통과 대표 창 중 HR 결측(유효 RR 0) {int(Hr['hr'].isna().sum())}/{len(Hr)}")
    (out_res / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return fails


def main():
    ap = argparse.ArgumentParser(description="E1 HR 산출")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    a = sub.add_parser("check-session")
    a.add_argument("--run-id", required=True)
    a.add_argument("--session-id", required=True)
    a.add_argument("--blocks-csv", required=True, type=Path)
    b = sub.add_parser("run")
    b.add_argument("--run-id", required=True)
    b.add_argument("--out-processed", required=True, type=Path)
    b.add_argument("--out-results", required=True, type=Path)
    args = ap.parse_args()
    if args.cmd == "selftest":
        bad = selftest()
        print(f"selftest 실패 {len(bad)}: {bad}")
        sys.exit(1 if bad else 0)
    if args.cmd == "check-session":
        sys.exit(1 if check_session(args.run_id, args.session_id, args.blocks_csv) else 0)
    run(args.run_id, args.out_processed.resolve(), args.out_results.resolve())


if __name__ == "__main__":
    main()
