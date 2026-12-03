# v2 단위 4: CGM 저혈당 후보 이벤트와 예측 시점별 ECG 시간 확보량 조사(사전 분석, 모델·HRV·R피크·최종 라벨 없음)
#
# 기준: v2/design-notes.md(단위 4 조건부 승인 2026-11-17), 값은 scripts/common/constants_v2.py.
#   비교 축(최종 기준 아님): Low·High 처리 A/B, CGM 끊김 7.5분 초과/15분 이상, 지속 0·5·10·15분, 최근 CGM 5·10분.
#   ECG는 v1 세션 표(시작·끝 시각)로 "시간상 확보"만 본다. 신호 품질이 아니다.
#   v1 block_valid(S1 품질)는 참고 열로만 붙인다(최종 품질 판정 아님, D1NAMO D01·D02는 S1 미검증).
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\preprocessing\unit4_availability.py selftest
#       합성 자료로 정리·끊김·이벤트·지속·예측 시점 분류·ECG 창·대조 조건을 확인. 실패하면 종료 코드 1
#   .venv\Scripts\python.exe -B scripts\preprocessing\unit4_availability.py run --tag test_20261117_a --patients physiocgm/<환자ID>,d1namo/<환자ID>
#       지정 환자만 시험. 출력 results/v2/unit4_<tag>/, data/processed/v2/unit4_<tag>/
#   .venv\Scripts\python.exe -B scripts\preprocessing\unit4_availability.py run --tag <tag>
#       전체 19명(CJ 별도 승인 후에만). 출력 폴더가 이미 있으면 중단(덮어쓰기 없음)
#   출력: CSV(환자별 요약·기준별 집계·v1 비교), report.md, figures/(환자별 이벤트 vs ECG 연결 막대, 환자별 타임라인)
#   .venv\Scripts\python.exe -B scripts\preprocessing\unit4_availability.py report --src results/v2/<기존 폴더> --out results/v2/<새 폴더>
#       기존 CSV로 report.md만 새 폴더에 다시 만든다(분석·그림 없음, 원래 폴더는 읽기만)
#   v1 비교(비교 전용): < 70 재현 -> <= 70 -> 같은 시각 평균 안 함 -> v2 종료 규칙 단계별 이벤트 수. v2 기준 <= 70은 바꾸지 않는다
#
# 읽기(읽기만): data/PhysioCGM/raw/<id>/cgm.csv, data/D1NAMO/diabetes_subset_pictures-glucose-food-insulin/<id>/glucose.csv,
#   results/ecg_quality/<dataset>_sessions.csv, data/processed/improve_feasibility_20261116_a/block_valid.csv,
#   results/episodes/episodes_minutes15_L1.csv(v1 비교 건수만)
# 읽지 않음: ECG 본문, 후보 R피크, v1 라벨 표, 보호 자료
# 저장하지 않음: 예측 시점별 양성·음성 상태 표(학습 라벨이 될 수 있어 집계 수만 남김), 송신기 ID 값, 개인 정보 행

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

P_RAW = REPO_ROOT / "data" / "PhysioCGM" / "raw"
D_GLU = REPO_ROOT / "data" / "D1NAMO" / "diabetes_subset_pictures-glucose-food-insulin"
SESSIONS_DIR = REPO_ROOT / "results" / "ecg_quality"
BLOCK_VALID = REPO_ROOT / "data" / "processed" / "improve_feasibility_20261116_a" / "block_valid.csv"
V1_EPISODES = REPO_ROOT / "results" / "episodes" / "episodes_minutes15_L1.csv"
OUT_RESULTS = REPO_ROOT / "results" / "v2"
OUT_PROCESSED = REPO_ROOT / "data" / "processed" / "v2"

PHYSIO_TIME_COL = "Timestamp (YYYY-MM-DDThh:mm:ss)"
PHYSIO_VALUE_COL = "Glucose Value (mg/dL)"
ALL_PATIENTS = [("physiocgm", f"c{c}s0{s}") for c in (1, 2) for s in range(1, 6)] + [("d1namo", f"00{i}") for i in range(1, 10)]
MIN_NS = 60 * 10**9
S_NS = 10**9
# CGM 간격 분포 구간(분): v1 check_cgm_files.py와 같은 경계
INTERVAL_BINS = [0, 0.001, 4.5, 5.5, 7.5, 10, 15, 60, 24 * 60, np.inf]
INTERVAL_LABELS = ["0", "0-4.5", "4.5-5.5", "5.5-7.5", "7.5-10", "10-15", "15-60", "60-1440", ">=1440"]


# ============================================================ CGM 읽기·정리
def load_physiocgm(patient):
    """PhysioCGM cgm.csv의 EGV 행을 읽는다.
    출력: (obs DataFrame[time, raw_value, kind, value_raw, value_mgdl], meta dict, 송신기 ID 집합(저장 금지))"""
    d = pd.read_csv(P_RAW / patient / "cgm.csv", dtype=str, encoding="utf-8-sig")
    e = d[d["Event Type"] == "EGV"]
    raw = e[PHYSIO_VALUE_COL].fillna("")
    t = pd.to_datetime(e[PHYSIO_TIME_COL].str.replace("T", " "), format="%Y-%m-%d %H:%M:%S")
    value = pd.to_numeric(raw, errors="coerce")
    kind = np.where(value.notna(), "num", np.where(raw == C.CGM_LOW_TEXT, "Low", np.where(raw == C.CGM_HIGH_TEXT, "High", "other")))
    obs = pd.DataFrame({"time": t.to_numpy(), "raw_value": raw.to_numpy(), "kind": kind,
                        "value_raw": value.to_numpy(), "value_mgdl": value.to_numpy()})
    meta = dict(unit_raw="mg/dL", unit_source="cgm.csv 헤더 'Glucose Value (mg/dL)'", n_file_rows=len(d), n_cgm_rows=len(e),
                n_other_event_rows=int((d["Event Type"] != "EGV").sum()), n_manual=0)
    tx = set(e["Transmitter ID"].dropna().unique()) if "Transmitter ID" in e.columns else set()
    return obs, meta, tx


def load_d1namo(patient):
    """D1NAMO glucose.csv의 cgm 행을 읽고 mg/dL로 환산한다(원래 값 보존, 반올림 없음).
    출력: (obs DataFrame, meta dict, 빈 집합)"""
    d = pd.read_csv(D_GLU / patient / "glucose.csv", dtype=str, encoding="utf-8-sig")
    c = d[d["type"] == "cgm"]
    raw = c["glucose"].fillna("")
    t = pd.to_datetime(c["date"] + " " + c["time"], format="%Y-%m-%d %H:%M:%S")
    value = pd.to_numeric(raw, errors="coerce")
    kind = np.where(value.notna(), "num", "other")
    dec = raw.str.split(".").str[1].fillna("").str.len()
    obs = pd.DataFrame({"time": t.to_numpy(), "raw_value": raw.to_numpy(), "kind": kind,
                        "value_raw": value.to_numpy(), "value_mgdl": (value * C.MGDL_PER_MMOL).to_numpy()})
    meta = dict(unit_raw="mmol/L", unit_source="헤더 표기 없음. 값 범위·D1NAMO 논문 그림 축 [mmol/l]([문헌-미확인])",
                n_file_rows=len(d), n_cgm_rows=len(c), n_other_event_rows=int((d["type"] != "cgm").sum()),
                n_manual=int((d["type"] == "manual").sum()),
                raw_decimals=";".join(f"{k}:{v}" for k, v in dec.value_counts().sort_index().items()),
                raw_min=float(value.min()), raw_max=float(value.max()),
                n_raw_eq_min=int((value == value.min()).sum()), n_raw_eq_max=int((value == value.max()).sum()))
    return obs, meta, set()


def clean_observations(obs, dataset, patient):
    """완전 중복(같은 시각·같은 원래 값)을 한 번만 남기고, 같은 시각 다른 값은 지우지 않고 표시한다.
    출력: (정리된 obs[+conflict, align_uncertain], 건수 dict)"""
    obs = obs.sort_values("time", kind="stable").reset_index(drop=True)
    dup = obs.duplicated(["time", "raw_value"], keep="first")
    kept = obs[~dup].copy()
    size = kept.groupby("time")["raw_value"].transform("size")
    kept["conflict"] = size > 1
    kept["align_uncertain"] = align_mask(kept["time"].to_numpy("datetime64[ns]"), dataset, patient)
    counts = dict(n_exact_dup_removed=int(dup.sum()), n_conflict_rows=int(kept["conflict"].sum()),
                  n_conflict_times=int(kept.loc[kept["conflict"], "time"].nunique()),
                  n_low=int((kept["kind"] == "Low").sum()), n_high=int((kept["kind"] == "High").sum()),
                  n_other_text=int((kept["kind"] == "other").sum()), n_align_uncertain_obs=int(kept["align_uncertain"].sum()))
    return kept.reset_index(drop=True), counts


def align_mask(times_ns, dataset, patient, pad_before_ns=0, pad_after_ns=0):
    """시간 정렬 불확실 구간에 걸치는 시각 표시. 입력: datetime64 배열(또는 구간 시작), 앞뒤 여유. 출력: bool 배열."""
    m = np.zeros(len(times_ns), dtype=bool)
    for ds, p, a, b in C.ALIGN_UNCERTAIN:
        if ds == dataset and p == patient:
            a, b = np.datetime64(pd.Timestamp(a)), np.datetime64(pd.Timestamp(b))
            m |= (times_ns + np.timedelta64(pad_after_ns, "ns") >= a) & (times_ns - np.timedelta64(pad_before_ns, "ns") < b)
    return m


def build_points(obs, mode):
    """측정 시각 단위 상태를 만든다(같은 시각 값은 평균 내지 않음).
    상태: hypo(<= 70) / normal / pending(판정 보류: A의 Low·High, 숫자 아닌 값, 70을 사이에 둔 충돌).
    출력: DataFrame[time(ns int), status, conflict, conflict_split, in180, has_low]"""
    is_a = mode == "A_pending"
    k, v = obs["kind"].to_numpy(), obs["value_mgdl"].to_numpy()
    st = np.where(k == "num", np.where(v <= C.HYPO_MGDL, "hypo", "normal"),
                  np.where(k == "Low", "pending" if is_a else "hypo",
                           np.where(k == "High", "pending" if is_a else "normal", "pending")))
    df = pd.DataFrame({"time": obs["time"].to_numpy("datetime64[ns]").astype("int64"), "status": st,
                       "in180": (k == "num") & (v <= C.CONTROL_RANGE_HIGH_MGDL), "is_low": k == "Low"})
    g = df.groupby("time", sort=True)
    pts = g.agg(n_obs=("status", "size"), n_status=("status", "nunique"), status=("status", "first"),
                in180=("in180", "all"), has_low=("is_low", "any")).reset_index()
    pts["conflict"] = pts["n_obs"] > 1
    pts["conflict_split"] = pts["n_status"] > 1
    pts.loc[pts["conflict_split"], "status"] = "pending"
    return pts


def segment_ids(t_ns, gap_variant):
    """CGM 연속 구간 번호. 인접 간격이 끊김 기준을 넘으면 새 구간. 출력: int 배열."""
    op, lim = C.GAP_VARIANTS[gap_variant]
    d = np.diff(t_ns) / MIN_NS
    brk = d > lim if op == ">" else d >= lim
    return np.concatenate([[0], np.cumsum(brk)]).astype(int)


def find_runs(t_ns, status, seg, conflict, has_low):
    """연속된 hypo 측정 묶음(저혈당 후보)을 찾는다. 판정 보류 측정과 끊김은 묶음을 자른다(결측을 저혈당으로 가정하지 않음).
    출력: DataFrame[onset, last_hypo, n_obs, span_min, start_uncertain, prev_time, prev_gap_min, end_time, end_status, ...]"""
    n = len(t_ns)
    is_h = status == "hypo"
    rows = []
    i = 0
    while i < n:
        if not is_h[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and is_h[j + 1] and seg[j + 1] == seg[i]:
            j += 1
        if i == 0:
            su, pt = "record_start", np.nan
        elif seg[i - 1] != seg[i]:
            su, pt = "after_gap", t_ns[i - 1]
        elif status[i - 1] == "pending":
            su, pt = "after_pending", t_ns[i - 1]
        else:
            su, pt = "", t_ns[i - 1]
        if j == n - 1:
            es, et = "record_end", t_ns[j]
        elif seg[j + 1] != seg[j]:
            es, et = "gap", t_ns[j]
        elif status[j + 1] == "pending":
            es, et = "pending", t_ns[j + 1]
        else:
            es, et = "recovered", t_ns[j + 1]
        rows.append(dict(onset=t_ns[i], last_hypo=t_ns[j], n_obs=j - i + 1, span_min=(t_ns[j] - t_ns[i]) / MIN_NS,
                         start_uncertain=su, prev_time=pt, prev_gap_min=(t_ns[i] - pt) / MIN_NS if su != "record_start" else np.nan,
                         end_time=et, end_status=es, any_conflict=bool(conflict[i:j + 1].any()),
                         any_low=bool(has_low[i:j + 1].any())))
        i = j + 1
    cols = ["onset", "last_hypo", "n_obs", "span_min", "start_uncertain", "prev_time", "prev_gap_min", "end_time", "end_status",
            "any_conflict", "any_low"]
    return pd.DataFrame(rows, columns=cols)


def qualify(runs, persist_min, by="time"):
    """지속 조건 판정. by = time(실제 시각 차) 또는 count(측정 수 = N/5 + 1).
    출력: yes / no(회복으로 끝났는데 미달) / unknown(끊김·보류·기록 끝이라 판정 불가) 배열."""
    if by == "time":
        ok = runs["span_min"].to_numpy() >= persist_min
    else:
        ok = runs["n_obs"].to_numpy() >= persist_min / C.CGM_NOMINAL_STEP_MIN + 1
    rec = runs["end_status"].to_numpy() == "recovered"
    return np.where(ok, "yes", np.where(rec, "no", "unknown"))


# ============================================================ v1 재현 비교(비교 전용, v2 기준 <= 70은 바꾸지 않음)
def v1_style_points(obs_all, dataset, threshold, average):
    """v1 규칙에 가까운 측정 시각 상태를 만든다(비교 전용).
    threshold: "v1_lt"(PhysioCGM < 70 mg/dL, D1NAMO 원래 값 < 3.9 mmol/L) 또는 "v2_le"(환산값 <= 70 mg/dL).
    average: True면 v1 규칙 2(같은 시각 값 평균, Low·High가 섞이면 그 표시 우선)를 완전 중복 제거 전 원래 행에 적용.
    Low = 저혈당 쪽, High = 비저혈당 쪽(v1 규칙 1). 출력: DataFrame[time(ns int), status]"""
    k = obs_all["kind"].to_numpy()
    if threshold == "v1_lt":
        v = obs_all["value_raw"].to_numpy() if dataset == "d1namo" else obs_all["value_mgdl"].to_numpy()
        lim = 3.9 if dataset == "d1namo" else 70.0

        def is_h(x):
            return x < lim
    else:
        v = obs_all["value_mgdl"].to_numpy()

        def is_h(x):
            return x <= C.HYPO_MGDL
    df = pd.DataFrame({"time": obs_all["time"].to_numpy("datetime64[ns]").astype("int64"), "v": v,
                       "low": k == "Low", "high": k == "High", "other": k == "other"})
    if not average:
        df = df.drop_duplicates()
    g = df.groupby("time", sort=True)
    a = g.agg(v=("v", "mean"), low=("low", "any"), high=("high", "any"), n=("v", "size")).reset_index()
    if not average:
        # 평균하지 않으면 같은 시각 값이 70 기준 양쪽에 있을 때 판정 보류(v2 방식)
        side = df.assign(h=np.where(df["low"], True, np.where(df["high"], False, is_h(df["v"].to_numpy()))))
        split = side.groupby("time")["h"].nunique().to_numpy() > 1
    else:
        split = np.zeros(len(a), dtype=bool)
    st = np.where(a["low"], "hypo", np.where(a["high"], "normal",
                  np.where(a["v"].isna(), "pending", np.where(is_h(a["v"].to_numpy()), "hypo", "normal"))))
    st = np.where(split, "pending", st)
    return pd.DataFrame({"time": a["time"].to_numpy("int64"), "status": st})


def v1_end_episodes(t_ns, status, seg, min_span=15.0):
    """v1 종료 규칙으로 에피소드를 센다: 저혈당 묶음 첫~끝 >= 15분이면 시작, 비저혈당 묶음 첫~끝 >= 15분이면 종료,
    CGM 끊김에서 종료. 판정 보류 측정은 어느 묶음에도 속하지 않는 구분자. 출력: 에피소드 수."""
    n, count, in_ep, i = len(t_ns), 0, False, 0
    while i < n:
        j = i
        while j + 1 < n and seg[j + 1] == seg[i] and status[j + 1] == status[i]:
            j += 1
        span = (t_ns[j] - t_ns[i]) / MIN_NS
        if status[i] == "hypo" and not in_ep and span >= min_span:
            count += 1
            in_ep = True
        elif status[i] == "normal" and in_ep and span >= min_span:
            in_ep = False
        if j == n - 1 or seg[j + 1] != seg[i]:
            in_ep = False
        i = j + 1
    return count


def v1_decomposition(obs_all, obs, dataset):
    """v1 -> v2 단계별 이벤트 수(비교 전용, 끊김 >= 15분, 지속 15분).
    s1 v1 재현(< 70, 같은 시각 평균, v1 종료 규칙) / s2 경계만 <= 70 / s3 같은 시각 평균 안 함(70 사이 충돌 보류) /
    s4 v2 종료(첫 > 70, 합치기 없음)는 events_summary(B·v1_15·15분)에서 가져온다. 출력: dict."""
    out = {}
    for name, thr, avg in (("s1_v1_replica", "v1_lt", True), ("s2_le70", "v2_le", True), ("s3_le70_no_average", "v2_le", False)):
        p = v1_style_points(obs_all, dataset, thr, avg)
        t, s = p["time"].to_numpy("int64"), p["status"].to_numpy()
        out[name] = v1_end_episodes(t, s, segment_ids(t, "v1_15"))
    return out


# ============================================================ ECG 시간 구간
def ecg_union(dataset, patient, sessions):
    """ECG 세션 시작~끝을 합친 구간(간격 <= 1초면 연결). 출력: (starts ns, ends ns, 요약 dict)."""
    s = sessions[(sessions["dataset"] == dataset) & (sessions["patient"] == patient) & sessions["ecg_first"].notna()]
    a = pd.to_datetime(s["ecg_first"]).to_numpy("datetime64[ns]").astype("int64")
    b = pd.to_datetime(s["ecg_last"]).to_numpy("datetime64[ns]").astype("int64")
    o = np.argsort(a)
    a, b = a[o], b[o]
    us, ue = [], []
    for x, y in zip(a, b):
        if us and x - ue[-1] <= C.ECG_JOIN_GAP_S * S_NS:
            ue[-1] = max(ue[-1], y)
        else:
            us.append(x)
            ue.append(y)
    us, ue = np.array(us, dtype="int64"), np.array(ue, dtype="int64")
    raw_h = float((b - a).sum() / S_NS / 3600)
    uni_h = float((ue - us).sum() / S_NS / 3600) if len(us) else 0.0
    return us, ue, dict(n_sessions=len(a), ecg_raw_h=raw_h, ecg_union_h=uni_h, ecg_overlap_h=raw_h - uni_h, n_union_intervals=len(us))


def ecg_window_status(us, ue, w0, w1):
    """창 [w0, w1)의 ECG 시간 확보 상태. full / partial_edge(한 구간에 일부) / partial_break(구간 2개 이상 = 기록 단절) / none.
    마지막 샘플 시각이 구간 끝이라 4ms(1샘플) 부족은 full로 본다. 출력: (상태 배열, 덮인 초 배열)."""
    if len(us) == 0:
        return np.full(len(w0), "none", dtype=object), np.zeros(len(w0))
    lo = np.maximum(us[:, None], w0[None, :])
    hi = np.minimum(ue[:, None], w1[None, :])
    ov = np.clip(hi - lo, 0, None)
    cov = ov.sum(axis=0) / S_NS
    nint = (ov > 0).sum(axis=0)
    need = (w1 - w0) / S_NS - 0.004 - 1e-6
    st = np.where(nint == 0, "none", np.where(nint >= 2, "partial_break", np.where(cov >= need, "full", "partial_edge")))
    return st.astype(object), cov


def ecg_hours_in_segments(us, ue, t_ns, seg):
    """CGM 연속 구간(첫~마지막 측정) 안에 들어간 ECG 시간(h). ECG·CGM 동시 기록 시간."""
    tot = 0.0
    for sid in np.unique(seg):
        m = seg == sid
        a, b = t_ns[m].min(), t_ns[m].max()
        tot += np.clip(np.minimum(ue, b) - np.maximum(us, a), 0, None).sum()
    return float(tot / S_NS / 3600)


# ============================================================ 예측 시점 분류
def grid_times(t_ns):
    """CGM 첫~마지막 측정 사이 시계 정각 5분 격자(잠정). 출력: int64 ns 배열."""
    step = C.GRID_STEP_MIN * MIN_NS
    a = -(-t_ns.min() // step) * step
    b = t_ns.max() // step * step
    return np.arange(a, b + 1, step, dtype="int64")


def count_in(sorted_x, lo, hi):
    """정렬된 배열에서 (lo, hi] 안 원소 수(벡터)."""
    return np.searchsorted(sorted_x, hi, "right") - np.searchsorted(sorted_x, lo, "right")


def classify_times(T, pts_t, status, seg, runs, qual, recent_min, horizon_min):
    """예측 시점 T마다 상태를 정한다(학습 라벨 아님, 확보량 조사용).
    현재 상태: no_recent(최근 측정 없음) / recent_pending / recent_hypo / in_event / ok
    ok인 시점의 지평 결과: positive / positive_start_uncertain / undecidable_persist / undecidable_pending /
                           undecidable_gap / ambiguous_short / negative
    출력: 결과 문자열 배열."""
    out = np.full(len(T), "", dtype=object)
    idx = np.searchsorted(pts_t, T, "right") - 1
    has = idx >= 0
    ii = np.where(has, idx, 0)
    age = np.where(has, (T - pts_t[ii]) / MIN_NS, np.inf)
    rs = np.where(has, status[ii], "")
    out[(~has) | (age > recent_min)] = "no_recent"
    m = out == ""
    out[m & (rs == "pending")] = "recent_pending"
    out[m & (rs == "hypo")] = "recent_hypo"
    m = out == ""
    on = runs["onset"].to_numpy("int64")
    en = runs["end_time"].to_numpy("int64")
    yes = qual == "yes"
    oy, ey = on[yes], en[yes]
    if len(oy):
        j = np.searchsorted(oy, T, "right") - 1
        ine = (j >= 0) & (T < ey[np.where(j >= 0, j, 0)])
        out[m & ine] = "in_event"
    m = out == ""
    H = horizon_min * MIN_NS
    certain = runs["start_uncertain"].to_numpy() == ""
    n_yes = count_in(oy, T, T + H)
    n_yes_c = count_in(on[yes & certain], T, T + H)
    n_unk = count_in(on[qual == "unknown"], T, T + H)
    n_no = count_in(on[qual == "no"], T, T + H)
    n_pend = count_in(pts_t[status == "pending"], T, T + H)
    seg_last = pd.Series(pts_t).groupby(seg).max().to_numpy()
    reach = seg_last[seg[ii]] >= T + H
    res = np.where(n_yes_c > 0, "positive", np.where(n_yes > 0, "positive_start_uncertain",
                   np.where(n_unk > 0, "undecidable_persist", np.where(n_pend > 0, "undecidable_pending",
                            np.where(~reach, "undecidable_gap", np.where(n_no > 0, "ambiguous_short", "negative"))))))
    out[m] = res[m]
    return out


def since_last_end(T, runs, qual):
    """T 직전에 회복으로 끝난 지속 조건 충족 이벤트의 끝에서 T까지 분(없으면 inf). 회복 중 표시용."""
    ok = (qual == "yes") & (runs["end_status"].to_numpy() == "recovered")
    e = np.sort(runs["end_time"].to_numpy("int64")[ok])
    if len(e) == 0:
        return np.full(len(T), np.inf)
    j = np.searchsorted(e, T, "right") - 1
    return np.where(j >= 0, (T - e[np.where(j >= 0, j, 0)]) / MIN_NS, np.inf)


def control_mask(T, pts, seg, runs, range180):
    """정상 대조 후보 시점(잠정 조사 기준, 최종 선정 아님): [T-60, T+60]을 끊김 없이 덮고 그 안의 모든 측정이 normal
    (range180이면 70 < 값 <= 180), 어떤 저혈당 후보(단발 포함)의 [시작-120, 끝+60]과도 겹치지 않음. 출력: bool 배열."""
    t = pts["time"].to_numpy("int64")
    hw = C.CONTROL_HALF_WINDOW_MIN * MIN_NS
    i0 = np.searchsorted(t, T - hw, "right") - 1          # T-60 이하 마지막 측정
    i1 = np.searchsorted(t, T + hw, "left")               # T+60 이상 첫 측정
    ok = (i0 >= 0) & (i1 < len(t))
    a, b = np.where(ok, i0, 0), np.where(ok, i1, 0)
    ok &= seg[a] == seg[b]
    good = (pts["status"].to_numpy() == "normal")
    if range180:
        good &= pts["in180"].to_numpy()
    bad_cum = np.concatenate([[0], np.cumsum(~good)])
    ok &= (bad_cum[b + 1] - bad_cum[a]) == 0
    for o, e in zip(runs["onset"].to_numpy("int64"), runs["end_time"].to_numpy("int64")):
        lo, hi = o - C.CONTROL_EVENT_PRE_MIN * MIN_NS, e + C.CONTROL_EVENT_POST_MIN * MIN_NS
        ok &= ~((T >= lo) & (T <= hi))
    return ok


# ============================================================ 환자 1명 처리
def process_patient(dataset, patient, sessions, blocks):
    """환자 1명의 CGM 정리·이벤트 후보·예측 시점 집계·대조 후보·ECG 확보 요약을 만든다. 출력: dict(표 이름 -> DataFrame 또는 dict)."""
    loader = load_physiocgm if dataset == "physiocgm" else load_d1namo
    obs0, meta, tx = loader(patient)
    obs, cc = clean_observations(obs0, dataset, patient)
    key = dict(dataset=dataset, patient=patient)
    tn = obs["time"].to_numpy("datetime64[ns]").astype("int64")
    ut = np.unique(tn)
    d = np.diff(ut) / MIN_NS
    ib = pd.cut(pd.Series(d), INTERVAL_BINS, labels=INTERVAL_LABELS, right=False).value_counts().reindex(INTERVAL_LABELS).fillna(0)
    vm = obs.loc[obs["kind"] == "num", "value_mgdl"]
    us, ue, es = ecg_union(dataset, patient, sessions)
    cgm_row = dict(**key, **meta, n_obs_after_dedup=len(obs), **cc, n_unique_times=len(ut),
                   first=pd.Timestamp(ut.min()), last=pd.Timestamp(ut.max()), span_days=(ut.max() - ut.min()) / MIN_NS / 1440,
                   interval_median_min=float(np.median(d)) if len(d) else np.nan,
                   n_numeric=len(vm), mean_mgdl=vm.mean(), sd_mgdl=vm.std(), median_mgdl=vm.median(), min_mgdl=vm.min(), max_mgdl=vm.max(),
                   n_le70_numeric=int((vm <= C.HYPO_MGDL).sum()), pct_le70_numeric=float((vm <= C.HYPO_MGDL).mean() * 100),
                   n_transmitter_ids=len(tx), **{f"iv_{k}": int(v) for k, v in ib.items()})
    ecg_row = dict(**key, **es)
    T = grid_times(ut)
    w_status, w_cov = ecg_window_status(us, ue, T - C.ECG_INPUT_MIN * MIN_NS, T)
    day = (pd.to_datetime(T).hour >= C.DAY_START_HOUR)
    bk = blocks[(blocks["dataset"] == dataset) & (blocks["patient"] == patient)]
    if len(bk):
        bmap = dict(zip(pd.to_datetime(bk["block"]).to_numpy("datetime64[ns]").astype("int64"), bk["hr_ok"].astype(bool)))
        ref = np.array([bmap.get(x, None) for x in (T - C.ECG_INPUT_MIN * MIN_NS)], dtype=object)
        v1ref = np.where(pd.isna(ref), "no_block", np.where(ref == True, "hr_ok", "not_hr_ok"))  # noqa: E712
    else:
        v1ref = np.full(len(T), "s1_unverified", dtype=object)
    ecg_row.update(n_grid_t=len(T), **{f"t_ecg_{k}": int((w_status == k).sum()) for k in ("full", "partial_edge", "partial_break", "none")})
    run_tables, ev_rows, evecg_rows, tcount_rows, ctrl_rows = [], [], [], [], []
    for mode in C.LOW_HIGH_MODES:
        pts = build_points(obs, mode)
        pt, ps = pts["time"].to_numpy("int64"), pts["status"].to_numpy()
        for gv in C.GAP_VARIANTS:
            seg = segment_ids(pt, gv)
            runs = find_runs(pt, ps, seg, pts["conflict"].to_numpy(), pts["has_low"].to_numpy())
            if gv == "strict7.5" and mode == C.LOW_HIGH_MODES[0]:
                ecg_row["ecg_cgm_corecord_h_strict"] = ecg_hours_in_segments(us, ue, pt, seg)
            if gv == "v1_15" and mode == C.LOW_HIGH_MODES[0]:
                ecg_row["ecg_cgm_corecord_h_v1"] = ecg_hours_in_segments(us, ue, pt, seg)
            ctx = dict(**key, mode=mode, gap=gv)
            rt = runs.copy()
            for N in C.PERSIST_MIN:
                rt[f"qual_time_{N}"] = qualify(runs, N, "time")
                rt[f"qual_count_{N}"] = qualify(runs, N, "count")
            rt["align_uncertain"] = align_mask(runs["onset"].to_numpy("datetime64[ns]"), dataset, patient) if len(runs) else []
            run_tables.append(rt.assign(**ctx))
            for N in C.PERSIST_MIN:
                q, qc = rt[f"qual_time_{N}"].to_numpy(), rt[f"qual_count_{N}"].to_numpy()
                ev = runs[q == "yes"]
                ev_on = ev["onset"].to_numpy("int64")
                prev_end = np.concatenate([[np.nan], ev["end_time"].to_numpy("int64")[:-1]]) if len(ev) else np.array([])
                gap_prev = (ev_on - prev_end) / MIN_NS if len(ev) else np.array([])
                evday = pd.to_datetime(ev_on).hour >= C.DAY_START_HOUR if len(ev) else np.array([], dtype=bool)
                ev_rows.append(dict(**ctx, persist_min=N, n_runs_all=len(runs), n_events=len(ev),
                                    n_events_count_rule=int((qc == "yes").sum()),
                                    n_time_yes_count_no=int(((q == "yes") & (qc != "yes")).sum()),
                                    n_count_yes_time_no=int(((qc == "yes") & (q != "yes")).sum()),
                                    n_qual_no=int((q == "no").sum()), n_qual_unknown=int((q == "unknown").sum()),
                                    n_start_uncertain=int((ev["start_uncertain"] != "").sum()),
                                    n_start_after_gap=int((ev["start_uncertain"] == "after_gap").sum()),
                                    n_start_after_pending=int((ev["start_uncertain"] == "after_pending").sum()),
                                    n_start_record_start=int((ev["start_uncertain"] == "record_start").sum()),
                                    n_end_unknown=int((ev["end_status"] != "recovered").sum()),
                                    n_with_conflict=int(ev["any_conflict"].sum()), n_with_low=int(ev["any_low"].sum()),
                                    n_align_uncertain=int(rt.loc[q == "yes", "align_uncertain"].sum()) if len(ev) else 0,
                                    n_day=int(evday.sum()), n_night=int((~evday).sum()),
                                    gap_prev_median_min=float(np.nanmedian(gap_prev)) if np.isfinite(gap_prev).any() else np.nan,
                                    n_relapse_le30=int((gap_prev <= C.RELAPSE_MARK_MIN[0]).sum()),
                                    n_relapse_le60=int((gap_prev <= C.RELAPSE_MARK_MIN[1]).sum()),
                                    duration_median_min=float(((ev["end_time"] - ev["onset"]) / MIN_NS).median()) if len(ev) else np.nan))
                for H in C.HORIZONS_MIN:
                    w1 = ev_on - H * MIN_NS
                    st, _ = ecg_window_status(us, ue, w1 - C.ECG_INPUT_MIN * MIN_NS, w1)
                    pre, _ = ecg_window_status(us, ue, ev_on - 65 * MIN_NS, ev_on)
                    cert = (ev["start_uncertain"] == "").to_numpy()
                    evecg_rows.append(dict(**ctx, persist_min=N, horizon_min=H, n_events=len(ev),
                                           n_ecg_full=int((st == "full").sum()), n_ecg_full_certain_start=int(((st == "full") & cert).sum()),
                                           n_ecg_partial_edge=int((st == "partial_edge").sum()), n_ecg_partial_break=int((st == "partial_break").sum()),
                                           n_ecg_none=int((st == "none").sum()), n_any_ecg_in_pre65=int((pre != "none").sum())))
                rec = since_last_end(T, runs, q)
                for R in C.RECENT_CGM_MIN:
                    for H in C.HORIZONS_MIN:
                        res = classify_times(T, pt, ps, seg, runs, q, R, H)
                        g = pd.DataFrame({"outcome": res, "ecg": w_status, "day": day, "v1_ref": v1ref,
                                          "recovery_le30": rec <= C.RECOVERY_MARK_MIN[0], "recovery_le60": rec <= C.RECOVERY_MARK_MIN[1],
                                          "align_uncertain": align_mask(T.astype("datetime64[ns]"), dataset, patient, C.ECG_INPUT_MIN * MIN_NS, H * MIN_NS)})
                        cnt = g.value_counts().rename("n").reset_index()
                        tcount_rows.append(cnt.assign(**ctx, persist_min=N, recent_min=R, horizon_min=H))
            for rng in (False, True):
                cm = control_mask(T, pts, seg, runs, rng)
                ctrl_rows.append(dict(**ctx, range="70-180" if rng else ">70", n_cgm_control_t=int(cm.sum()),
                                      n_control_t_ecg_full=int((cm & (w_status == "full")).sum()),
                                      n_control_t_ecg_full_day=int((cm & (w_status == "full") & day).sum()),
                                      n_control_t_ecg_full_night=int((cm & (w_status == "full") & ~day).sum())))
    v1d = v1_decomposition(obs0, obs, dataset)
    return dict(cgm=cgm_row, ecg=ecg_row, runs=pd.concat(run_tables, ignore_index=True), events=pd.DataFrame(ev_rows),
                event_ecg=pd.DataFrame(evecg_rows), t_counts=pd.concat(tcount_rows, ignore_index=True), controls=pd.DataFrame(ctrl_rows),
                obs=obs.assign(**key), tx=tx, v1d=v1d, ecg_intervals=(us, ue))


# ============================================================ 실행
def load_inputs():
    """세션 표 두 개와 block_valid(참고 열)를 읽는다."""
    s = []
    for ds in ("d1namo", "physiocgm"):
        x = pd.read_csv(SESSIONS_DIR / f"{ds}_sessions.csv", dtype={"patient": str})
        s.append(x[["patient", "session", "record", "ecg_first", "ecg_last", "n_gaps"]].assign(dataset=ds))
    b = pd.read_csv(BLOCK_VALID, dtype={"patient": str}, usecols=["dataset", "patient", "block", "rep_pass", "hr_ok"])
    return pd.concat(s, ignore_index=True), b


def v1_compare(res, events):
    """v1 에피소드 수(minutes15·L1 전체, 필터 전)와 v2(B·v1_15·15분)를 나란히 놓고 단계별 차이로 원인을 나눈다(R5).
    단계: v1 파일 -> s1 v1 재현 -> s2 경계 <= 70 -> s3 같은 시각 평균 안 함 -> s4 v2 종료 규칙."""
    v1 = pd.read_csv(V1_EPISODES, dtype={"patient": str}, usecols=["dataset", "patient", "episode", "start_after_gap", "start_at_record_begin", "is_day"])
    rows = []
    for (ds, p), r in res.items():
        a = v1[(v1["dataset"] == ds) & (v1["patient"] == p)]
        e = events[(events["dataset"] == ds) & (events["patient"] == p) & (events["mode"] == "B_meaning") &
                   (events["gap"] == "v1_15") & (events["persist_min"] == 15)]
        d = r["v1d"]
        s4 = int(e["n_events"].sum())
        rows.append(dict(dataset=ds, patient=p, v1_episodes=len(a), v1_day=int(a["is_day"].astype(str).eq("True").sum()),
                         s1_v1_replica=d["s1_v1_replica"], s2_le70=d["s2_le70"], s3_le70_no_average=d["s3_le70_no_average"],
                         v2_events_B_v1gap_15min=s4, v2_day=int(e["n_day"].sum()),
                         diff=s4 - len(a), d_replica_error=d["s1_v1_replica"] - len(a), d_threshold_le70=d["s2_le70"] - d["s1_v1_replica"],
                         d_same_time=d["s3_le70_no_average"] - d["s2_le70"], d_end_rule=s4 - d["s3_le70_no_average"],
                         v1_criteria="< 70 mg/dL·< 3.9 mmol/L, 15분 지속, 종료 = 비저혈당 15분 지속, 같은 시각 평균, Low = 저혈당 쪽",
                         v2_criteria="<= 70 mg/dL(18.016 환산), 15분 지속(시각 차), 종료 = 첫 > 70 측정, 같은 시각 충돌 = 보류, Low = 저혈당 쪽(B)"))
    return pd.DataFrame(rows)


# 보고·그림의 주 조건(잠정 조사 기준, 최종 기준 아님)
MAIN = dict(mode="A_pending", gap="strict7.5", persist_min=15, recent_min=5)
COLOR_EVENTS, COLOR_LINKED = "#2a78d6", "#eb6834"   # 기본 팔레트 범주 1·2(dataviz references/palette.md)
COLOR_TEXT2, COLOR_ECG_BAND = "#52514e", "#cde2fb"


def patient_table(t):
    """환자별 핵심 수치(주 조건). 입력: 결과 표 dict. 출력: DataFrame(데이터셋은 합산하지 않음)."""
    ev, ee, tc, ct, cg, eg = (t[k] for k in ("events_summary", "event_ecg", "t_counts", "controls", "cgm_summary", "ecg_summary"))
    sel = lambda d: d[(d["mode"] == MAIN["mode"]) & (d["gap"] == MAIN["gap"])]  # noqa: E731
    rows = []
    for r in cg.itertuples():
        k = (r.dataset, r.patient)
        e = sel(ev[(ev.dataset == k[0]) & (ev.patient == k[1])]).set_index("persist_min")
        x = sel(ee[(ee.dataset == k[0]) & (ee.patient == k[1]) & (ee.persist_min == MAIN["persist_min"])]).set_index("horizon_min")
        tt = sel(tc[(tc.dataset == k[0]) & (tc.patient == k[1]) & (tc.persist_min == MAIN["persist_min"]) & (tc.recent_min == MAIN["recent_min"])])
        full = tt[tt.ecg == "full"]
        c = sel(ct[(ct.dataset == k[0]) & (ct.patient == k[1])]).set_index("range")
        g = eg[(eg.dataset == k[0]) & (eg.patient == k[1])].iloc[0]
        row = dict(dataset=k[0], patient=k[1], cgm_days=round(r.span_days, 1), n_cgm=r.n_cgm_rows, pct_le70=round(r.pct_le70_numeric, 1),
                   n_low=r.n_low, ecg_h=round(g.ecg_union_h, 1), ecg_cgm_h=round(g.ecg_cgm_corecord_h_strict, 1),
                   **{f"ev_{n}": int(e.loc[n, "n_events"]) for n in C.PERSIST_MIN},
                   ev15_night=int(e.loc[15, "n_night"]), ev15_start_unc=int(e.loc[15, "n_start_uncertain"]),
                   ev15_relapse60=int(e.loc[15, "n_relapse_le60"]),
                   **{f"link_{h}": int(x.loc[h, "n_ecg_full"]) for h in C.HORIZONS_MIN},
                   **{f"pos_{h}": int(full[(full.horizon_min == h) & (full.outcome == "positive")].n.sum()) for h in C.HORIZONS_MIN},
                   **{f"neg_{h}": int(full[(full.horizon_min == h) & (full.outcome == "negative")].n.sum()) for h in C.HORIZONS_MIN},
                   pos30_hr_ok=int(full[(full.horizon_min == 30) & (full.outcome == "positive") & (full.v1_ref == "hr_ok")].n.sum()),
                   neg30_hr_ok=int(full[(full.horizon_min == 30) & (full.outcome == "negative") & (full.v1_ref == "hr_ok")].n.sum()),
                   ctrl=int(c.loc[">70", "n_control_t_ecg_full"]), ctrl_180=int(c.loc["70-180", "n_control_t_ecg_full"]),
                   s1="미검증" if (full.v1_ref == "s1_unverified").any() else "")
        rows.append(row)
    return pd.DataFrame(rows)


def md_table(df):
    """DataFrame을 Markdown 표 문자열로."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |")
    return "\n".join(lines)


def v1_to_main_steps(v1c, ev):
    """v1 비교 조건(s4: B·끊김 >= 15분)에서 v2 주 조건(s6)까지 환자별 단계 수를 붙인다(집계만, 판정 로직 없음).
    s5 = Low·High만 B -> A(끊김 >= 15분), s6 = 끊김만 > 7.5분(= 주 조건). 출력: v1c에 열을 더한 DataFrame."""
    e = ev[ev["persist_min"] == MAIN["persist_min"]]
    g = e.pivot_table(index=["dataset", "patient"], columns=["mode", "gap"], values="n_events", aggfunc="sum")
    v = v1c.copy()
    key = list(zip(v["dataset"], v["patient"]))
    v["s5_A_v1gap"] = [int(g.loc[k, (MAIN["mode"], "v1_15")]) for k in key]
    v["s6_A_strict_main"] = [int(g.loc[k, (MAIN["mode"], MAIN["gap"])]) for k in key]
    v["d_low_B_to_A"] = v["s5_A_v1gap"] - v["v2_events_B_v1gap_15min"]
    v["d_gap_to_strict"] = v["s6_A_strict_main"] - v["s5_A_v1gap"]
    v["diff_main"] = v["s6_A_strict_main"] - v["v1_episodes"]
    return v


def v1_to_main_section(v1c, ev):
    """report.md 5-1절: +(s4 - v1) = v1 비교 조건 변화, +(s6 - v1) = v2 주 조건 최종 변화를 구분하는 단계표와 환자별 표.
    출력: Markdown 줄 목록."""
    v = v1_to_main_steps(v1c, ev)
    s = v.groupby("dataset")[["v1_episodes", "s1_v1_replica", "s2_le70", "s3_le70_no_average", "v2_events_B_v1gap_15min",
                              "s5_A_v1gap", "s6_A_strict_main"]].sum()
    names = {"physiocgm": "PhysioCGM", "d1namo": "D1NAMO"}
    dss = [d for d in ("physiocgm", "d1namo") if d in s.index]

    def ch(x):
        """변화 표기: 0은 0, 나머지는 부호와 천 단위 쉼표"""
        return "0" if x == 0 else f"{int(x):+,d}"

    def tot(x):
        """합계 변화 표기: 0이 아니면 굵게"""
        return ch(x) if x == 0 else f"**{ch(x)}**"

    steps = [("v1 파일", "`episodes_minutes15_L1.csv`", "v1_episodes"),
             ("s1 v1 재현", "< 70, 같은 시각 평균, v1 종료, B, 끊김 >= 15분", "s1_v1_replica"),
             ("s2", "경계만 <= 70", "s2_le70"),
             ("s3", "같은 시각 평균 안 함", "s3_le70_no_average"),
             ("s4", "v2 종료(첫 > 70, 합치기 없음), B, 끊김 >= 15분", "v2_events_B_v1gap_15min"),
             ("s5", "Low·High B -> A", "s5_A_v1gap"),
             ("s6", "끊김 > 7.5분 = 주 조건", "s6_A_strict_main")]
    L = ["### 5-1. v1 비교 조건에서 v2 주 조건까지 (CSV 집계로 자동 생성)", ""]
    for d in dss:
        r = s.loc[d]
        L.append(f"- {names[d]}: v1 {int(r.v1_episodes):,} -> v1 비교 조건 {int(r.v2_events_B_v1gap_15min):,}"
                 f"({tot(r.v2_events_B_v1gap_15min - r.v1_episodes)}) -> v2 주 조건 {int(r.s6_A_strict_main):,}({tot(r.s6_A_strict_main - r.v1_episodes)})")
    L += ["- **v1 비교 조건 변화 = s4 - v1**: Low·High B, 끊김 >= 15분에서의 변화. 위 표의 `diff`.",
          "- **최종 변화 = s6 - v1**: v2 주 조건(Low·High A, 끊김 > 7.5분)까지 적용한 변화. 아래 표의 `diff_main`.",
          "- s5 = s4에서 Low·High만 B -> A(판정 보류). s6 = s5에서 끊김만 >= 15분 -> > 7.5분 = 주 조건(`patient_main.csv`의 `ev_15`).",
          "- 출처: s1~s4 `v1_compare.csv`, s5·s6 `events_summary.csv`(지속 15분, mode·gap별 `n_events`). 지속 조건은 모든 단계에서 15분(실제 측정 시각 차).",
          "", "데이터셋별 단계(합계는 데이터셋 안에서만):", ""]
    hdr = ["단계", "조건"] + [c for d in dss for c in (names[d], "변화")]
    L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for i, (nm, cond, col) in enumerate(steps):
        cells = [nm, cond]
        for d in dss:
            cells += [f"{int(s.loc[d, col]):,}", "-" if i == 0 else ch(s.loc[d, col] - s.loc[d, steps[i - 1][2]])]
        L.append("| " + " | ".join(cells) + " |")
    for nm, col in (("v1 비교 조건 변화(s4 - v1)", "v2_events_B_v1gap_15min"), ("최종 변화(s6 - v1)", "s6_A_strict_main")):
        cells = [nm, ""]
        for d in dss:
            cells += ["", tot(s.loc[d, col] - s.loc[d, "v1_episodes"])]
        L.append("| " + " | ".join(cells) + " |")
    cols = ["dataset", "patient", "v1_episodes", "v2_events_B_v1gap_15min", "s5_A_v1gap", "s6_A_strict_main", "diff",
            "d_low_B_to_A", "d_gap_to_strict", "diff_main"]
    L += ["", "환자별 s5·s6(`diff` = s4 - v1, `diff_main` = s6 - v1 = 모든 단계 변화의 합):", "", md_table(v[cols]), "",
          "- `d_low_B_to_A`는 환자마다 부호가 다를 수 있다: A에서 Low가 묶음을 잘라 15분 미달·판정 불가로 빠지면 감소, "
          "잘린 조각이 각각 15분을 채우면 증가.", ""]
    return L


def write_report(out_r, t, info):
    """report.md: 환자별 핵심 수치, 기준별 민감도, v1 비교, 문제 목록. 수치는 모두 같은 폴더 CSV에서 다시 만들 수 있다."""
    pt = patient_table(t)
    pt.to_csv(out_r / "patient_main.csv", index=False, encoding="utf-8")
    ev, tc, v1c, tx = t["events_summary"], t["t_counts"], t["v1_compare"], t["transmitter_overlap"]
    L = [f"# v2 단위 4 결과 ({info['tag']})", "",
         "> 사전 확보량 조사. 모델·HRV·R파 품질검증·최종 학습 라벨 없음. 예측 시점 상태는 학습 라벨이 아니다.",
         "> ECG = v1 세션 표 시각 기반 **시간상 확보**(신호 품질 아님). `hr_ok` = v1 S1 품질 참고 열(최종 품질 아님, D1NAMO D01·D02는 S1 미검증).",
         f"> 주 조건(잠정): Low·High {MAIN['mode']}, 끊김 {MAIN['gap']}, 지속 {MAIN['persist_min']}분(실제 측정 시각 차), 최근 CGM {MAIN['recent_min']}분. "
         f"Low·High 의미: {C.LOW_HIGH_SOURCE_NOTE}.",
         "> 두 데이터셋 수는 합산하지 않는다. PhysioCGM 데이터 ID는 독립 환자로 검증되지 않았다.",
         f"> 실행: {info['seconds']}초, 환자 {len(info['patients'])}명, 실패 {info['n_failed']}건.", ""]
    L += ["## 1. 환자별 핵심 수치(주 조건)", "",
          "- ev_N: 지속 N분 저혈당 후보 이벤트 수 / link_H: 시작 H분 전 직전 5분 ECG가 다 있는 이벤트 수(ECG 연결 가능 이벤트)",
          "- pos_H·neg_H: 지평 H의 양성·음성 ECG 입력 후보 샘플(t) 수(직전 5분 ECG 다 있음). 한 이벤트에서 여러 t가 나오므로 독립 수가 아니다",
          "- pos30_hr_ok·neg30_hr_ok: 그중 v1 S1 `hr_ok` 블록(참고) / ctrl: 정상 대조 후보 t(5분 ECG 있음), ctrl_180: 70~180 변형", ""]
    for ds in ("physiocgm", "d1namo"):
        d = pt[pt.dataset == ds].drop(columns=["dataset"])
        tot = d.drop(columns=["patient", "s1", "cgm_days", "pct_le70"]).sum(numeric_only=True)
        L += [f"### {ds} ({len(d)}명)", "", md_table(d), "", "합계(이 데이터셋만): " + ", ".join(f"{k} {int(v)}" for k, v in tot.items()), ""]
    L += ["## 2. 기준별 이벤트 수(데이터셋별 합)", ""]
    s = ev.groupby(["dataset", "mode", "gap", "persist_min"])[["n_events", "n_events_count_rule", "n_time_yes_count_no", "n_count_yes_time_no",
                                                               "n_qual_unknown", "n_start_uncertain", "n_end_unknown", "n_night", "n_relapse_le30", "n_relapse_le60"]].sum().reset_index()
    L += [md_table(s), "", "- n_events = 실제 측정 시각 차 기준(주). n_events_count_rule = 측정 수(N/5 + 1) 기준(비교). "
          "n_count_yes_time_no = 개수로는 충족하지만 시각 차로 미달한 묶음 수", ""]
    L += ["## 3. 예측 시점 결과(데이터셋별 합, 지속 15분, 직전 5분 ECG 다 있음)", ""]
    m = tc[(tc.persist_min == 15) & (tc.ecg == "full")]
    p = m.pivot_table(index=["dataset", "mode", "gap", "recent_min", "horizon_min"], columns="outcome", values="n", aggfunc="sum", fill_value=0).reset_index()
    L += [md_table(p), ""]
    L += ["## 4. ECG 확보 상태별 예측 시점(주 조건, 결과 무관, 지평 15분 행 기준)", ""]
    q = tc[(tc["mode"] == MAIN["mode"]) & (tc.gap == MAIN["gap"]) & (tc.persist_min == 15) & (tc.recent_min == 5) & (tc.horizon_min == 15)]
    L += [md_table(q.pivot_table(index=["dataset", "patient"], columns="ecg", values="n", aggfunc="sum", fill_value=0).reset_index()), ""]
    L += ["## 5. v1 대비 이벤트 수(R5, 비교 전용: Low = 저혈당 쪽, 끊김 >= 15분, 지속 15분)", "",
          "- 단계: v1 파일 -> s1 v1 재현(< 70, 같은 시각 평균, v1 종료 = 비저혈당 15분 지속) -> s2 경계만 <= 70 -> s3 같은 시각 평균 안 함 -> v2(종료 = 첫 > 70, 합치기 없음)",
          "- d_replica_error = s1 - v1 파일(0이 아니면 재현 미완, 원인 미확인)", "",
          md_table(v1c.drop(columns=["v1_criteria", "v2_criteria"])), ""]
    L += v1_to_main_section(v1c, ev)
    L += ["## 6. 환자 식별", "", f"- PhysioCGM 송신기 ID를 공유하는 대상자 쌍: {int((tx.n_shared_transmitter_ids > 0).sum())}쌍"
          + (" -> " + ", ".join(f"{a}-{b}({n})" for a, b, n in tx[tx.n_shared_transmitter_ids > 0].itertuples(index=False)) if (tx.n_shared_transmitter_ids > 0).any() else "")
          + " (ID 값은 저장하지 않음)", "- E4 기기 공유 4쌍(단위 2): <환자ID>-<환자ID>, <환자ID>-<환자ID>, <환자ID>-<환자ID>, <환자ID>-<환자ID>", ""]
    L += ["## 7. 실패", "", f"- {info['n_failed']}건 " + str([(f['dataset'], f['patient'], f['error']) for f in info["failures"]]), "",
          "## 그림", "", "- `figures/events_ecg_<dataset>.png`: 환자별 저혈당 후보 이벤트 vs ECG 연결 가능 이벤트(주 조건)",
          "- `figures/timeline_<dataset>_<patient>.png`: CGM, ECG 기록 구간, 이벤트 시작(주 조건)", ""]
    (out_r / "report.md").write_text("\n".join(L), encoding="utf-8")
    return pt


def make_figures(out_r, pt, res):
    """그림: 데이터셋별 환자 막대(이벤트 vs ECG 연결 가능), 환자별 타임라인. 같은 이름 파일이 있으면 만들지 않는다(새 폴더라 없음)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": COLOR_TEXT2,
                         "xtick.color": COLOR_TEXT2, "ytick.color": COLOR_TEXT2, "axes.labelcolor": COLOR_TEXT2})
    fd = out_r / "figures"
    fd.mkdir()
    made = []
    for ds in ("physiocgm", "d1namo"):
        d = pt[pt.dataset == ds].reset_index(drop=True)
        if d.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(d) + 1.6))
        y = np.arange(len(d))
        h = 0.38
        ax.barh(y - h / 2 - 0.01, d["ev_15"], height=h, color=COLOR_EVENTS, label="저혈당 후보 이벤트(15분 지속)")
        ax.barh(y + h / 2 + 0.01, d["link_30"], height=h, color=COLOR_LINKED, label="ECG 연결 가능 이벤트(30분 전 5분 ECG)")
        for i, r in d.iterrows():
            ax.text(r.ev_15, i - h / 2, f" {r.ev_15}", va="center", fontsize=8, color="#0b0b0b")
            ax.text(r.link_30, i + h / 2, f" {r.link_30}", va="center", fontsize=8, color="#0b0b0b")
        ax.set_yticks(y, d["patient"])
        ax.invert_yaxis()
        ax.set_xlabel("이벤트 수")
        ax.grid(axis="x", color="#e6e5e1", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", frameon=False, fontsize=8)
        ax.set_title(f"{ds}: 환자별 저혈당 후보 이벤트와 ECG 연결 가능 이벤트\n(주 조건: Low·High 보류, 끊김 > 7.5분, 지속 15분; ECG = 시간상 확보, 품질 아님)",
                     fontsize=9, loc="left", color="#0b0b0b")
        fig.tight_layout()
        p = fd / f"events_ecg_{ds}.png"
        fig.savefig(p, dpi=130, facecolor="#fcfcfb")
        plt.close(fig)
        made.append(p.name)
    for (ds, pid), r in res.items():
        o = r["obs"]
        num = o[o.kind == "num"]
        us, ue = r["ecg_intervals"]
        rt = r["runs"]
        ev = rt[(rt["mode"] == MAIN["mode"]) & (rt.gap == MAIN["gap"]) & (rt[f"qual_time_{MAIN['persist_min']}"] == "yes")]
        fig, ax = plt.subplots(figsize=(14, 3.2))
        for a, b in zip(us, ue):
            ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=COLOR_ECG_BAND, lw=0)
        ax.plot(num["time"], num["value_mgdl"], color=COLOR_TEXT2, lw=0.6, label="CGM(mg/dL)")
        ax.axhline(C.HYPO_MGDL, color="#0b0b0b", lw=0.8, ls="--")
        lows = o[o.kind == "Low"]
        if len(lows):
            ax.plot(lows["time"], np.full(len(lows), 30.0), "|", color=COLOR_TEXT2, ms=8, label="Low(값 없음, 위치만)")
        ax.plot(pd.to_datetime(ev["onset"]), np.full(len(ev), 25.0 if len(lows) else 30.0), "^", color=COLOR_LINKED, ms=6,
                label=f"이벤트 시작(15분 지속) {len(ev)}개")
        ax.plot([], [], color=COLOR_ECG_BAND, lw=8, label="ECG 기록 구간(세션 표)")
        ax.set_ylabel("mg/dL")
        ax.set_ylim(15, max(410, float(num["value_mgdl"].max()) + 10) if len(num) else 410)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), frameon=False, fontsize=7, ncol=4)  # 데이터를 가리지 않게 축 아래
        ax.set_title(f"{ds} {pid}: CGM·ECG 기록 구간·저혈당 후보 시작(주 조건, 점선 70 mg/dL)", fontsize=9, loc="left", color="#0b0b0b")
        fig.tight_layout()
        p = fd / f"timeline_{ds}_{pid}.png"
        fig.savefig(p, dpi=110, facecolor="#fcfcfb")
        plt.close(fig)
        made.append(p.name)
    return made


def report_only(args):
    """기존 결과 폴더의 CSV·run_info.json만 읽어 report.md(+patient_main.csv)를 새 폴더에 다시 만든다.
    분석·그림·CGM 재처리 없음. 원래 폴더는 읽기만 한다. 출력: 종료 코드."""
    src, out = (REPO_ROOT / args.src).resolve(), (REPO_ROOT / args.out).resolve()
    if OUT_RESULTS.resolve() not in out.parents:
        sys.exit(f"[중단] 출력은 results/v2/ 아래여야 한다: {out}")
    if out.exists():
        sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {out}")
    names = ["cgm_summary", "ecg_summary", "events_summary", "event_ecg", "t_counts", "controls", "v1_compare", "transmitter_overlap"]
    t = {n: pd.read_csv(src / f"{n}.csv", dtype={"patient": str}) for n in names}
    info = json.loads((src / "run_info.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True)
    write_report(out, t, info)
    print(f"보고서 재생성: {out.relative_to(REPO_ROOT)} (원본 {src.relative_to(REPO_ROOT)}는 읽기만)")
    return 0


def run(args):
    """지정 환자(또는 전체)를 처리하고 결과·중간 결과를 새 폴더에 저장한다. 실패는 건수와 대상을 출력하고 계속한다."""
    out_r, out_p = OUT_RESULTS / f"unit4_{args.tag}", OUT_PROCESSED / f"unit4_{args.tag}"
    for o in (out_r, out_p):
        if o.exists():
            sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {o}")
    patients = ALL_PATIENTS if not args.patients else [tuple(x.split("/")) for x in args.patients.split(",")]
    bad = [p for p in patients if p not in ALL_PATIENTS]
    if bad:
        sys.exit(f"[중단] 모르는 환자: {bad}")
    sessions, blocks = load_inputs()
    t0 = time.time()
    res, fails, timing = {}, [], {}
    for ds, p in patients:
        t1 = time.time()
        try:
            res[(ds, p)] = process_patient(ds, p, sessions, blocks)
        except Exception as e:  # 한 환자 실패해도 계속하되 숨기지 않는다
            fails.append(dict(dataset=ds, patient=p, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()))
        timing[f"{ds}/{p}"] = round(time.time() - t1, 2)
        print(f"{ds}/{p}: {timing[f'{ds}/{p}']}초{' 실패' if (ds, p) in [(f['dataset'], f['patient']) for f in fails] else ''}")
    out_r.mkdir(parents=True)
    out_p.mkdir(parents=True)
    R = list(res.values())
    tables = dict(cgm_summary=pd.DataFrame([r["cgm"] for r in R]), ecg_summary=pd.DataFrame([r["ecg"] for r in R]),
                  events_summary=pd.concat([r["events"] for r in R], ignore_index=True),
                  event_ecg=pd.concat([r["event_ecg"] for r in R], ignore_index=True),
                  t_counts=pd.concat([r["t_counts"] for r in R], ignore_index=True),
                  controls=pd.concat([r["controls"] for r in R], ignore_index=True))
    tables["v1_compare"] = v1_compare(res, tables["events_summary"])
    # 송신기 ID 겹침: 값은 저장하지 않고 겹치는 대상자 쌍과 개수만
    txs = {k[1]: r["tx"] for k, r in res.items() if k[0] == "physiocgm"}
    keys = sorted(txs)
    ov = [dict(patient_a=a, patient_b=b, n_shared_transmitter_ids=len(txs[a] & txs[b])) for i, a in enumerate(keys) for b in keys[i + 1:]]
    tables["transmitter_overlap"] = pd.DataFrame(ov, columns=["patient_a", "patient_b", "n_shared_transmitter_ids"])
    for name, df in tables.items():
        df.to_csv(out_r / f"{name}.csv", index=False, encoding="utf-8")
    pd.concat([r["obs"] for r in R], ignore_index=True).to_csv(out_p / "cgm_observations.csv", index=False, encoding="utf-8")
    runs = pd.concat([r["runs"] for r in R], ignore_index=True)
    for c in ("onset", "last_hypo", "end_time", "prev_time"):
        runs[c] = pd.to_datetime(runs[c])
    runs.to_csv(out_p / "hypo_runs.csv", index=False, encoding="utf-8")
    info = dict(tag=args.tag, patients=[f"{a}/{b}" for a, b in patients], n_failed=len(fails), failures=fails, seconds=round(time.time() - t0, 1),
                per_patient_seconds=timing, python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
                inputs=[str(x.relative_to(REPO_ROOT)) for x in (SESSIONS_DIR, BLOCK_VALID, V1_EPISODES)],
                note="ECG = 세션 표 시각 기반 시간상 확보(신호 품질 아님). v1_ref = S1 품질 참고 열(최종 품질 아님). 예측 시점 상태는 학습 라벨 아님. "
                     f"Low·High 의미: {C.LOW_HIGH_SOURCE_NOTE}")
    try:
        import matplotlib
        info["matplotlib"] = matplotlib.__version__
    except ImportError:
        info["matplotlib"] = "없음"
    pt = write_report(out_r, tables, info) if res else None
    info["figures"] = make_figures(out_r, pt, res) if res else []
    (out_r / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"완료: {len(res)}명 성공, 실패 {len(fails)}건 {[(f['dataset'], f['patient']) for f in fails]}, {info['seconds']}초")
    print(f"결과 {out_r.relative_to(REPO_ROOT)}, 중간 결과 {out_p.relative_to(REPO_ROOT)}")
    return 1 if fails else 0


# ============================================================ 합성 시험
def selftest():
    """합성 자료로 규칙을 확인한다. 실패 항목을 출력하고 실패가 있으면 1을 돌려준다."""
    fails = []

    def chk(name, cond):
        print(("[OK] " if cond else "[실패] ") + name)
        if not cond:
            fails.append(name)

    base = pd.Timestamp("2022-01-01 10:00:00").value

    def ts(m):
        """시험 기준 시각 + m분(ns 정수)"""
        return int(base + round(m * MIN_NS))

    def mk(spec):
        """spec: [(분, 원래 값 문자열)] -> PhysioCGM 형식 obs"""
        raw = pd.Series([v for _, v in spec])
        val = pd.to_numeric(raw, errors="coerce")
        kind = np.where(val.notna(), "num", np.where(raw == "Low", "Low", np.where(raw == "High", "High", "other")))
        return pd.DataFrame({"time": pd.to_datetime([ts(m) for m, _ in spec]), "raw_value": raw, "kind": kind,
                             "value_raw": val, "value_mgdl": val})

    def runs_of(obs, mode="A_pending", gv="strict7.5"):
        o, _ = clean_observations(obs, "x", "y")
        p = build_points(o, mode)
        t, s = p["time"].to_numpy("int64"), p["status"].to_numpy()
        sg = segment_ids(t, gv)
        return p, t, s, sg, find_runs(t, s, sg, p["conflict"].to_numpy(), p["has_low"].to_numpy())

    # 1) 15분 지속: 4개 측정, 첫~끝 15분, 회복으로 끝남
    spec = [(m, "100") for m in range(0, 30, 5)] + [(30, "68"), (35, "65"), (40, "70"), (45, "69"), (50, "80")] + [(m, "100") for m in range(55, 90, 5)]
    _, t, s, sg, r = runs_of(mk(spec))
    chk("<= 70 경계: 70은 저혈당", len(r) == 1 and r["n_obs"].iloc[0] == 4)
    chk("시작 = 첫 <= 70 측정 시각, 직전 정상 25분", r["onset"].iloc[0] == ts(30) and r["prev_gap_min"].iloc[0] == 5)
    chk("끝 = 첫 > 70 측정, recovered", r["end_status"].iloc[0] == "recovered" and r["end_time"].iloc[0] == ts(50))
    chk("15분 지속 time = yes, count = yes", qualify(r, 15, "time")[0] == "yes" and qualify(r, 15, "count")[0] == "yes")
    chk("20분 지속은 no(회복으로 끝남)", qualify(r, 20, "time")[0] == "no")
    # 2) 시각 차와 개수 판정이 갈리는 경우(4개지만 14.7분)
    spec2 = [(0, "100"), (5, "68"), (9.9, "68"), (14.8, "68"), (19.7, "68"), (25, "90")]
    _, _, _, _, r2 = runs_of(mk(spec2))
    chk("시각 차 14.7분: time 15 = no, count 15 = yes", qualify(r2, 15, "time")[0] == "no" and qualify(r2, 15, "count")[0] == "yes")
    # 3) 끊김: 10분 간격은 strict에서 끊기고 v1에서 이어짐
    spec3 = [(0, "100"), (5, "68"), (15, "68"), (20, "100")]
    _, _, _, _, r3s = runs_of(mk(spec3), gv="strict7.5")
    _, _, _, _, r3v = runs_of(mk(spec3), gv="v1_15")
    chk("strict: 10분 간격에서 묶음 2개", len(r3s) == 2 and r3s["end_status"].iloc[0] == "gap" and r3s["start_uncertain"].iloc[1] == "after_gap")
    chk("v1_15: 10분 간격 이어짐, 묶음 1개 span 10", len(r3v) == 1 and r3v["span_min"].iloc[0] == 10)
    chk("끊김으로 끝난 짧은 묶음 = unknown", qualify(r3s, 5, "time")[0] == "unknown")
    # 4) Low: A = 보류(묶음을 자름), B = 저혈당
    spec4 = [(0, "100"), (5, "68"), (10, "Low"), (15, "60"), (20, "100")]
    _, _, _, _, r4a = runs_of(mk(spec4), "A_pending")
    _, _, _, _, r4b = runs_of(mk(spec4), "B_meaning")
    chk("A: Low가 묶음을 자름(2개, 뒤 묶음 after_pending)", len(r4a) == 2 and r4a["start_uncertain"].iloc[1] == "after_pending")
    chk("B: Low 포함 묶음 1개 span 10, any_low", len(r4b) == 1 and r4b["span_min"].iloc[0] == 10 and bool(r4b["any_low"].iloc[0]))
    # 5) 같은 시각: 완전 중복 1회만, 70 사이 충돌 = 보류, 같은 쪽 충돌 = 상태 유지
    o5 = mk([(0, "100"), (5, "68"), (5, "68"), (10, "68"), (10, "75"), (15, "66"), (15, "65"), (20, "100")])
    c5, cnt5 = clean_observations(o5, "x", "y")
    p5 = build_points(c5, "A_pending")
    chk("완전 중복 1건 제거, 충돌 시각 2개", cnt5["n_exact_dup_removed"] == 1 and cnt5["n_conflict_times"] == 2)
    st5 = dict(zip(p5["time"], p5["status"]))
    chk("68/75 충돌 = pending, 66/65 충돌 = hypo", st5[ts(10)] == "pending"
        and st5[ts(15)] == "hypo")
    # 6) 예측 시점 분류
    spec6 = [(m, "100") for m in range(0, 60, 5)] + [(60, "68"), (65, "66"), (70, "65"), (75, "64"), (80, "90")] + [(m, "100") for m in range(85, 200, 5)]
    p6, t6, s6, sg6, r6 = runs_of(mk(spec6))
    q6 = qualify(r6, 15, "time")
    T = np.array([ts(m) for m in (40, 30, 65, 150, 190)], dtype="int64")
    o15 = classify_times(T, t6, s6, sg6, r6, q6, 5, 15)
    o30 = classify_times(T, t6, s6, sg6, r6, q6, 5, 30)
    chk("t=40: H15 = negative(시작 60분은 (40,55] 밖), H30 = positive", o15[0] == "negative" and o30[0] == "positive")
    chk("t=30: H30 = positive((30,60]에 60 포함)", o30[1] == "positive")
    chk("t=65: 현재 <= 70 = recent_hypo", o15[2] == "recent_hypo")
    chk("t=190: 미래 CGM 부족 = undecidable_gap", o15[4] == "undecidable_gap")
    chk("t=150: H15 = negative", o15[3] == "negative")
    # 짧은 묶음(지속 미달, 회복)은 ambiguous_short
    spec7 = [(m, "100") for m in range(0, 30, 5)] + [(30, "69"), (35, "100")] + [(m, "100") for m in range(40, 100, 5)]
    p7, t7, s7, sg7, r7 = runs_of(mk(spec7))
    o7 = classify_times(np.array([ts(20)]), t7, s7, sg7, r7, qualify(r7, 15, "time"), 5, 15)
    chk("단발 <= 70(15분 기준 미달) = ambiguous_short", o7[0] == "ambiguous_short")
    o7b = classify_times(np.array([ts(20)]), t7, s7, sg7, r7, qualify(r7, 0, "time"), 5, 15)
    chk("단발 기준(0분)에서는 positive", o7b[0] == "positive")
    o7c = classify_times(np.array([ts(22)]), t7, s7, sg7, r7, qualify(r7, 0, "time"), 5, 15)
    chk("최근 측정 2분 전 정상 = 진행(최근 5분 조건 통과)", o7c[0] == "positive")
    spec8 = [(m, "100") for m in (0, 5, 10, 15, 20)] + [(m, "100") for m in range(27, 100, 5)]
    p8, t8, s8, sg8, r8 = runs_of(mk(spec8))
    T8 = np.array([ts(26)], dtype="int64")
    o8a = classify_times(T8, t8, s8, sg8, r8, qualify(r8, 0, "time"), 5, 15)
    o8b = classify_times(T8, t8, s8, sg8, r8, qualify(r8, 0, "time"), 10, 15)
    chk("최근 측정 6분 전: 5분 조건 no_recent, 10분 조건 negative", o8a[0] == "no_recent" and o8b[0] == "negative")
    # 7) ECG 창 상태: 1초 이하 간격 연결, 단절, 일부
    us = np.array([0, 300 * S_NS + S_NS // 2, 1000 * S_NS], dtype="int64")
    ue = np.array([300 * S_NS, 600 * S_NS, 1200 * S_NS], dtype="int64")
    sess = pd.DataFrame({"dataset": "x", "patient": "y", "ecg_first": pd.to_datetime(us), "ecg_last": pd.to_datetime(ue)})
    a, b, info = ecg_union("x", "y", sess)
    chk("ECG 0.5초 간격 연결 -> 구간 2개", len(a) == 2 and info["n_union_intervals"] == 2)
    st2, _ = ecg_window_status(a, b, np.array([0, 100 * S_NS, 900 * S_NS, 1300 * S_NS, 500 * S_NS], dtype="int64"),
                               np.array([300 * S_NS, 400 * S_NS, 1100 * S_NS, 1500 * S_NS, 1100 * S_NS], dtype="int64"))
    chk("ECG 창: full / full / partial_edge / none / partial_break", list(st2) == ["full", "full", "partial_edge", "none", "partial_break"])
    st3, _ = ecg_window_status(a, b, np.array([4 * 10**6], dtype="int64"), np.array([300 * S_NS + 4 * 10**6], dtype="int64"))
    chk("마지막 샘플까지 4ms 부족은 full", st3[0] == "full")
    # 8) D1NAMO 환산: 3.8 -> 68.46(저혈당), 3.9 -> 70.26(아님), 반올림 없음
    chk("18.016 환산 3.8 <= 70, 3.9 > 70", 3.8 * C.MGDL_PER_MMOL <= C.HYPO_MGDL < 3.9 * C.MGDL_PER_MMOL)
    # 9) 대조: 저혈당 후보 [시작-120, 끝+60]과 겹치면 제외, [T-60, T+60] 모두 정상·끊김 없음
    spec9 = [(m, "100") for m in range(0, 600, 5)]
    spec9 = [(m, ("60" if m == 300 else v)) for m, v in spec9]
    p9, t9, s9, sg9, r9 = runs_of(mk(spec9))
    T9 = np.array([ts(m) for m in (60, 170, 185, 365, 375, 520, 560)], dtype="int64")
    cm = control_mask(T9, p9, sg9, r9, False)
    chk("대조: 60 o, 170 o(180 전), 185 x(300-120 이후), 365 x(끝 305+60 이내), 375 o, 520 o, 560 x(마지막 측정 595 < 620)",
        list(cm) == [True, True, False, False, True, True, False])
    # 10) v1 재현 비교: v1 종료 규칙은 15분 회복 전 재하강을 합친다, < 70과 <= 70, 같은 시각 평균
    spec10 = ([(m, "100") for m in range(0, 30, 5)] + [(m, "65") for m in range(30, 50, 5)] + [(50, "90"), (55, "90")]
              + [(m, "65") for m in range(60, 80, 5)] + [(m, "100") for m in range(80, 130, 5)])
    o10 = mk(spec10)
    p10 = v1_style_points(o10, "physiocgm", "v1_lt", True)
    t10, s10 = p10["time"].to_numpy("int64"), p10["status"].to_numpy()
    _, _, _, _, r10 = runs_of(o10, "B_meaning", "v1_15")
    chk("v1 종료 규칙: 회복 10분 뒤 재하강 = 1개, v2 = 2개", v1_end_episodes(t10, s10, segment_ids(t10, "v1_15")) == 1
        and int((qualify(r10, 15, "time") == "yes").sum()) == 2)
    o11 = mk([(m, "100") for m in range(0, 30, 5)] + [(m, "70") for m in range(30, 50, 5)] + [(m, "100") for m in range(50, 100, 5)])
    a11 = v1_style_points(o11, "physiocgm", "v1_lt", True)
    b11 = v1_style_points(o11, "physiocgm", "v2_le", True)
    f = lambda p: v1_end_episodes(p["time"].to_numpy("int64"), p["status"].to_numpy(), segment_ids(p["time"].to_numpy("int64"), "v1_15"))  # noqa: E731
    chk("70만 이어지면 < 70은 0개, <= 70은 1개", f(a11) == 0 and f(b11) == 1)
    o12 = mk([(0, "100"), (5, "66"), (5, "76"), (10, "100")])
    a12 = v1_style_points(o12, "physiocgm", "v2_le", True)
    b12 = v1_style_points(o12, "physiocgm", "v2_le", False)
    chk("같은 시각 66·76: 평균(71) = normal, 평균 안 함 = pending", a12["status"].iloc[1] == "normal" and b12["status"].iloc[1] == "pending")
    # 11) 미결정 값은 쓰면 오류
    try:
        C.require(C.FINAL_PERSIST_MIN, "FINAL_PERSIST_MIN")
        chk("미결정 값 사용 시 오류", False)
    except ValueError:
        chk("미결정 값 사용 시 오류", True)
    print(f"selftest: 실패 {len(fails)}건 {fails}")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description="v2 단위 4 CGM 저혈당 후보·ECG 시간 확보량 조사")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True, help="출력 폴더 이름 끝(예: test_20261117_a)")
    r.add_argument("--patients", default="", help="dataset/patient 쉼표 목록. 비우면 전체(별도 승인 필요)")
    rp = sub.add_parser("report")
    rp.add_argument("--src", required=True, help="기존 결과 폴더(레포 기준, 예: results/v2/unit4_full_20261117_a)")
    rp.add_argument("--out", required=True, help="새 폴더(results/v2/ 아래, 이미 있으면 중단)")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔 기본 인코딩(cp949)에서 한글이 깨지지 않게
    a = ap.parse_args()
    sys.exit(selftest() if a.cmd == "selftest" else run(a) if a.cmd == "run" else report_only(a))


if __name__ == "__main__":
    main()
