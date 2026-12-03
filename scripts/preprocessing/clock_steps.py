# v2 2단계 보조: PhysioCGM CGM 표시 시각 계단 탐지(읽기 전용 원본 -> 계단 구간 표, 시각 보정 없음)
#
# 기준: v2/design-notes.md(2026-11-18 CJ 승인, 계단 처리 계획 1~2단계), 값은 scripts/common/constants_v2.py.
#   계단 = 같은 송신기 안에서 송신기 시각(Transmitter Time) 순서로 이웃한 두 EGV 행의
#     오프셋(표시 시각 Timestamp - 송신기 시각) 변화가 CLOCK_STEP_MIN_JUMP_MIN(30분)을 넘는 곳.
#   송신기 시각은 송신기마다 따로 세는 상대 시계(정수 초)다. 계단 탐지와 측정 순서 확인에만 쓰고,
#     ECG와 맞는 절대 시각으로 보지 않는다. 표시 시각을 고치거나 관측을 지우지 않는다.
#   표시 구간(모두 표시 시각 기준):
#     overlap  = 뒤로 간 계단. [직후 표시 시각, 직전 표시 시각] 안의 관측은 두 시간대가 섞여 있다(양 끝 포함)
#     fake_gap = 앞으로 간 계단. (직전 표시 시각, 직후 표시 시각) 사이는 관측이 없지만 실제 결측이 아닐 수 있다(양 끝 제외)
#   D1NAMO는 송신기 시각 열이 없어 계단을 확인할 수 없다(대상 아님).
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\preprocessing\clock_steps.py selftest
#       합성 자료로 뒤로·앞으로 계단, 드리프트, 송신기 교체, 실제 결측 + 계단, 기준 경계, 파일 순서, 구간, 기대값 대조를 확인.
#       실패하면 종료 코드 1
#   .venv\Scripts\python.exe -B scripts\preprocessing\clock_steps.py run --tag 20261118_a
#       PhysioCGM 10명(또는 --patients <환자ID>,<환자ID>). 출력 results/v2/clock_steps_<tag>/, data/processed/v2/clock_steps_<tag>/
#       출력 폴더가 이미 있으면 중단(덮어쓰기 없음). 전체 10명일 때만 기존 22개 기대값과 대조한다
#
# 읽기(읽기만): data/PhysioCGM/raw/<id>/cgm.csv(EGV 행의 Index·Timestamp·Glucose Value·Transmitter Time·Transmitter ID 열만)
# 저장하지 않음: 송신기 ID 값(환자 안 번호 tx_no로만 구분), 송신기 시각 원래 값(간격만 저장), 혈당 값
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
OUT_RESULTS = REPO_ROOT / "results" / "v2"
OUT_PROCESSED = REPO_ROOT / "data" / "processed" / "v2"
COL_TIME = "Timestamp (YYYY-MM-DDThh:mm:ss)"
COL_TT = "Transmitter Time (Long Integer)"
COL_TX = "Transmitter ID"
COL_VALUE = "Glucose Value (mg/dL)"
PATIENTS = [f"c{c}s0{s}" for c in (1, 2) for s in range(1, 6)]
S_NS = 10**9

# 기존 결과(2026-11-18 읽기 전용 재검증, 대화 보고): 22개 계단의 (환자, 직전 표시 시각, 직후 표시 시각, 오프셋 변화 시간)
# 변화 시간은 당시 소수 셋째 자리로 반올림한 값이라 대조 허용 오차를 0.001시간(3.6초)으로 둔다
EXPECTED_STEPS = tuple(tuple(r) for r in C.load_private("clock_steps_expected_steps", []))   # 실제 값은 비공개 설정
EXPECTED_JUMP_TOL_H = 0.001
# 기존 결과의 합계(같은 재검증): 겹침 = 뒤로 간 계단의 (직전 - 직후 표시 시각) 합, 가짜 결측 = 앞으로 간 오프셋 변화 합
EXPECTED_TOTALS = dict(C.load_private("clock_steps_expected_totals", {}))   # 실제 값은 비공개 설정
EXPECTED_TOTAL_TOL_H = 0.01


# ============================================================ 원본 읽기
def load_clock_rows(patient):
    """원본 cgm.csv의 EGV 행에서 시각 관련 열만 읽는다(읽기만).
    입력: 환자 id. 출력: DataFrame[file_index, disp(datetime64), tt(int64 초), tx_no(환자 안 송신기 번호), raw_value(검사용, 저장 안 함)]."""
    d = pd.read_csv(P_RAW / patient / "cgm.csv", dtype=str, encoding="utf-8-sig",
                    usecols=["Index", "Event Type", COL_TIME, COL_VALUE, COL_TT, COL_TX])
    e = d[d["Event Type"] == "EGV"]
    # 단위 4 load_physiocgm과 같은 파싱: 'T' 없는 행·한 자리 시가 섞인 환자(<환자ID>)가 있어 'T'를 공백으로 바꿔 읽는다
    disp = pd.to_datetime(e[COL_TIME].str.replace("T", " "), format="%Y-%m-%d %H:%M:%S")
    tt = pd.to_numeric(e[COL_TT], errors="raise").astype("int64")
    return pd.DataFrame({"file_index": pd.to_numeric(e["Index"]).astype("int64").to_numpy(), "disp": disp.to_numpy(),
                         "tt": tt.to_numpy(), "tx_no": pd.factorize(e[COL_TX])[0], "raw_value": e[COL_VALUE].fillna("").to_numpy()})


# ============================================================ 탐지
def detect_steps(rows, min_jump_min=C.CLOCK_STEP_MIN_JUMP_MIN):
    """송신기별로 송신기 시각 순서로 정렬해 오프셋 변화가 min_jump_min분을 넘는 이웃 쌍을 계단으로 찾는다.
    입력: load_clock_rows 형식 DataFrame. 출력: (steps DataFrame, 진단 dict).
    steps 열: tx_no, prev_file_index, next_file_index, prev_disp, next_disp, jump_min(오프셋 변화, + 앞으로), tt_gap_s, direction."""
    lim_s = min_jump_min * 60
    steps, nonstep_max, n_nonstep_ge30s = [], 0.0, 0
    n_tt_dup = n_tt_lt290 = n_tt_gt310 = 0
    for k, g in rows.groupby("tx_no", sort=True):
        g = g.sort_values(["tt", "file_index"], kind="stable")
        tt = g["tt"].to_numpy()
        disp_s = g["disp"].to_numpy("datetime64[ns]").astype("int64") / S_NS
        off = disp_s - tt
        do, dtt = np.diff(off), np.diff(tt)
        n_tt_dup += int((dtt == 0).sum())
        n_tt_lt290 += int(((dtt > 0) & (dtt < 290)).sum())
        n_tt_gt310 += int((dtt > 310).sum())
        is_step = np.abs(do) > lim_s
        ns = np.abs(do[~is_step])
        if len(ns):
            nonstep_max = max(nonstep_max, float(ns.max()))
            n_nonstep_ge30s += int((ns >= 30).sum())
        fi, dp = g["file_index"].to_numpy(), g["disp"].to_numpy("datetime64[ns]")
        for i in np.nonzero(is_step)[0]:
            steps.append(dict(tx_no=int(k), prev_file_index=int(fi[i]), next_file_index=int(fi[i + 1]),
                              prev_disp=pd.Timestamp(dp[i]), next_disp=pd.Timestamp(dp[i + 1]),
                              jump_min=float(do[i] / 60), tt_gap_s=int(dtt[i]), direction="back" if do[i] < 0 else "forward"))
    cols = ["tx_no", "prev_file_index", "next_file_index", "prev_disp", "next_disp", "jump_min", "tt_gap_s", "direction"]
    diag = dict(nonstep_max_offset_change_s=nonstep_max, n_nonstep_offset_change_ge30s=n_nonstep_ge30s,
                n_tt_dup=n_tt_dup, n_tt_interval_lt290s=n_tt_lt290, n_tt_interval_gt310s=n_tt_gt310)
    out = pd.DataFrame(steps, columns=cols)
    # 계단이 없는 환자도 같은 열 형식이 되도록 시각 열을 datetime으로 고정(빈 표의 .dt 오류 방지)
    for c in ("prev_disp", "next_disp"):
        out[c] = pd.to_datetime(out[c])
    return out.sort_values(["prev_disp", "tx_no"], kind="stable").reset_index(drop=True), diag


def step_windows(steps):
    """계단을 표시 시각 구간으로 바꾼다. 출력: DataFrame[step_no, kind, start, end, start_inclusive, end_inclusive, window_h, ...].
    overlap: [next_disp, prev_disp](양 끝 포함), window_h = 두 시간대가 겹친 표시 시각 길이.
    fake_gap: (prev_disp, next_disp)(양 끝 제외), window_h = 오프셋 변화 크기(표시 간격 - 송신기 간격 = 실제로 없는 시간)."""
    w = steps.copy()
    back = w["direction"] == "back"
    w["kind"] = np.where(back, "overlap", "fake_gap")
    w["start"] = np.where(back, w["next_disp"], w["prev_disp"])
    w["end"] = np.where(back, w["prev_disp"], w["next_disp"])
    w["start"], w["end"] = pd.to_datetime(w["start"]), pd.to_datetime(w["end"])
    w["start_inclusive"] = back
    w["end_inclusive"] = back
    w["window_h"] = np.where(back, (w["prev_disp"] - w["next_disp"]).dt.total_seconds() / 3600, w["jump_min"] / 60)
    w.insert(0, "step_no", np.arange(1, len(w) + 1))
    return w


def in_windows(times, windows, kind):
    """표시 시각 배열이 kind 구간 안인지(양 끝 포함 여부 반영). 입력: datetime64 배열, 구간 표, kind. 출력: bool 배열."""
    t = np.asarray(times, dtype="datetime64[ns]")
    m = np.zeros(len(t), bool)
    for _, w in windows[windows["kind"] == kind].iterrows():
        a, b = np.datetime64(w["start"], "ns"), np.datetime64(w["end"], "ns")
        lo = t >= a if w["start_inclusive"] else t > a
        hi = t <= b if w["end_inclusive"] else t < b
        m |= lo & hi
    return m


def same_time_check(rows, windows):
    """같은 표시 시각에 여러 행이 있는 경우를 세고 겹침 구간 안인지 본다(값은 비교에만 쓰고 저장 안 함).
    출력: dict(n_same_time_groups, n_same_time_diff_value, n_same_time_full_dup, n_same_time_in_overlap)."""
    g = rows.groupby("disp")["raw_value"].agg(["size", "nunique"])
    multi = g[g["size"] > 1]
    diff = multi[multi["nunique"] > 1]
    inside = in_windows(diff.index.to_numpy("datetime64[ns]"), windows, "overlap")
    return dict(n_same_time_groups=len(multi), n_same_time_diff_value=len(diff),
                n_same_time_full_dup=int((multi["nunique"] < multi["size"]).sum()), n_same_time_in_overlap=int(inside.sum()))


def file_order_check(rows):
    """원본 행 순서와 Index·표시 시각·송신기 시각 순서를 비교한다. 출력: dict."""
    fi = rows["file_index"].to_numpy()
    disp = rows["disp"].to_numpy("datetime64[ns]")
    tt_back = sum(int((np.diff(g["tt"].to_numpy()) < 0).sum()) for _, g in rows.groupby("tx_no"))
    return dict(index_increasing_in_file=bool((np.diff(fi) > 0).all()),
                n_disp_backward_in_file=int((np.diff(disp) < np.timedelta64(0, "ns")).sum()),
                n_tt_backward_in_file=tt_back)


# ============================================================ 기대값 대조
def validate_expected(windows_all, summary, align_uncertain=C.ALIGN_UNCERTAIN):
    """탐지 결과를 기존 22개 계단·합계·<환자ID> ALIGN_UNCERTAIN과 대조한다.
    입력: 전체 환자 구간 표(patient 열 포함), 환자 요약 표. 출력: DataFrame[check, target, expected, actual, ok, note]."""
    rows = []

    def chk(check, target, expected, actual, ok, note=""):
        rows.append(dict(check=check, target=target, expected=expected, actual=actual, ok=bool(ok), note=note))

    det = windows_all.copy()
    det["key"] = det["patient"] + " " + det["prev_disp"].astype(str) + " -> " + det["next_disp"].astype(str)
    exp_keys = set()
    for p, a, b, jh in EXPECTED_STEPS:
        key = f"{p} {pd.Timestamp(a)} -> {pd.Timestamp(b)}"
        exp_keys.add(key)
        hit = det[det["key"] == key]
        if len(hit) != 1:
            chk("step_position", key, "1개", f"{len(hit)}개", False, "위치 불일치")
            continue
        got = float(hit["jump_min"].iloc[0]) / 60
        chk("step_size_h", key, jh, round(got, 4), abs(got - jh) <= EXPECTED_JUMP_TOL_H + 1e-9)
    extra = sorted(set(det["key"]) - exp_keys)
    chk("no_extra_steps", "전체", 0, len(extra), len(extra) == 0, "; ".join(extra))
    tot = dict(n_patients_with_steps=int((summary["n_steps"] > 0).sum()), n_back=int(summary["n_back"].sum()),
               n_forward=int(summary["n_forward"].sum()), overlap_h=float(summary["overlap_h"].sum()),
               fake_gap_h=float(summary["fake_gap_h"].sum()), n_same_time_diff_value=int(summary["n_same_time_diff_value"].sum()),
               n_same_time_in_overlap=int(summary["n_same_time_in_overlap"].sum()),
               max_nonstep_offset_change_s=float(summary["nonstep_max_offset_change_s"].max()))
    for k, ev in EXPECTED_TOTALS.items():
        av = tot[k]
        if k.endswith("_h"):
            ok = abs(av - ev) <= EXPECTED_TOTAL_TOL_H
        elif k == "max_nonstep_offset_change_s":
            ok = abs(av - ev) < 1.0
        else:
            ok = av == ev
        chk("total_" + k, "PhysioCGM 10명", ev, round(av, 4) if isinstance(av, float) else av, ok)
    chk("same_time_all_in_overlap", "PhysioCGM 10명", tot["n_same_time_diff_value"], tot["n_same_time_in_overlap"],
        tot["n_same_time_diff_value"] == tot["n_same_time_in_overlap"])
    chk("tt_dup_zero", "PhysioCGM 10명", 0, int(summary["n_tt_dup"].sum()), int(summary["n_tt_dup"].sum()) == 0)
    for ds, p, a, b in align_uncertain:
        w = det[(det["patient"] == p) & (det["kind"] == "overlap")]
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        inside = w[(w["start"] >= a) & (w["end"] <= b)]
        chk("align_uncertain_contains_overlap", f"{ds}/{p} {a}~{b}", ">= 1개", len(inside), len(inside) >= 1,
            "; ".join(f"{s}~{e}" for s, e in zip(inside["start"], inside["end"])))
    return pd.DataFrame(rows)


# ============================================================ 실행
def process_patient(patient):
    """환자 1명: 원본 읽기 -> 계단 탐지 -> 구간 -> 점검. 출력: (구간 표, 요약 dict)."""
    rows = load_clock_rows(patient)
    steps, diag = detect_steps(rows)
    w = step_windows(steps)
    w.insert(0, "patient", patient)
    w.insert(0, "dataset", "physiocgm")
    disp = rows["disp"].to_numpy("datetime64[ns]")
    summ = dict(dataset="physiocgm", patient=patient, n_egv=len(rows), n_tx=int(rows["tx_no"].nunique()),
                first=pd.Timestamp(disp.min()), last=pd.Timestamp(disp.max()),
                tt_min_days_by_tx=";".join(f"{k}:{v / 86400:.1f}" for k, v in rows.groupby("tx_no")["tt"].min().items()),
                n_steps=len(w), n_back=int((w["kind"] == "overlap").sum()), n_forward=int((w["kind"] == "fake_gap").sum()),
                overlap_h=float(w.loc[w["kind"] == "overlap", "window_h"].sum()), fake_gap_h=float(w.loc[w["kind"] == "fake_gap", "window_h"].sum()),
                n_rows_in_overlap=int(in_windows(disp, w, "overlap").sum()),
                step_tt_gap_s=";".join(str(x) for x in sorted(set(w["tt_gap_s"]))),
                **diag, **file_order_check(rows), **same_time_check(rows, w))
    return w, summ


def write_report(out_r, windows, summary, val, info):
    """report.md: 계단 목록·환자 요약·대조 결과."""
    L = ["# CGM 표시 시각 계단 탐지", "",
         f"- 태그 {info['tag']}, 환자 {len(summary)}명, 실패 {info['n_failed']}건, {info['seconds']}초",
         f"- 기준: 같은 송신기 안 송신기 시각 순서 이웃 쌍의 오프셋(표시 - 송신기) 변화 > {C.CLOCK_STEP_MIN_JUMP_MIN}분",
         "- 송신기 시각은 탐지·순서 확인에만 썼다. ECG와 맞는 절대 시각으로 보지 않았고 시각을 고치지 않았다.",
         "- overlap 구간 안 관측은 두 시간대가 섞여 있다. fake_gap 구간은 관측이 없지만 실제 결측이 아닐 수 있다.",
         "- D1NAMO는 송신기 시각 열이 없어 계단을 확인할 수 없다(대상 아님).", "",
         "## 환자 요약", "",
         "| 환자 | EGV | 송신기 | 계단(뒤/앞) | 겹침 h | 가짜 결측 h | 겹침 안 행 | 같은 시각 다른 값(겹침 안) | 계단 아닌 오프셋 변화 최대 s |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        L.append(f"| {r['patient']} | {r['n_egv']:,} | {r['n_tx']} | {r['n_back']}/{r['n_forward']} | {r['overlap_h']:.2f} | {r['fake_gap_h']:.2f} | "
                 f"{r['n_rows_in_overlap']} | {r['n_same_time_diff_value']} ({r['n_same_time_in_overlap']}) | {r['nonstep_max_offset_change_s']:.0f} |")
    L += ["", "## 계단 목록", "", "| 환자 | 송신기 | 종류 | 직전 표시 | 직후 표시 | 오프셋 변화 h | 송신기 간격 s | 구간 h |", "|---|---|---|---|---|---|---|---|"]
    for _, r in windows.iterrows():
        L.append(f"| {r['patient']} | {r['tx_no']} | {r['kind']} | {r['prev_disp']} | {r['next_disp']} | {r['jump_min'] / 60:+.3f} | {r['tt_gap_s']} | {r['window_h']:.2f} |")
    if val is not None:
        L += ["", "## 기존 결과(22개) 대조", "", f"- 통과 {int(val['ok'].sum())}/{len(val)}", ""]
        bad = val[~val["ok"]]
        L += ["- 불일치 없음"] if bad.empty else [f"- [!] {r['check']} {r['target']}: 기대 {r['expected']}, 실제 {r['actual']} {r['note']}" for _, r in bad.iterrows()]
    else:
        L += ["", "- 기존 결과 대조는 10명 전체 실행에서만 한다."]
    (out_r / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def run(args):
    """지정 환자(기본 10명)를 처리해 새 폴더에 저장한다. 실패는 건수와 대상을 출력하고 계속한다."""
    out_r, out_p = OUT_RESULTS / f"clock_steps_{args.tag}", OUT_PROCESSED / f"clock_steps_{args.tag}"
    for o in (out_r, out_p):
        if o.exists():
            sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {o}")
    patients = PATIENTS if not args.patients else args.patients.split(",")
    bad = [p for p in patients if p not in PATIENTS]
    if bad:
        sys.exit(f"[중단] 모르는 환자: {bad}")
    t0 = time.time()
    wins, summ, fails, timing = [], [], [], {}
    for p in patients:
        t1 = time.time()
        try:
            w, s = process_patient(p)
            wins.append(w)
            summ.append(s)
        except Exception as e:  # 한 환자 실패해도 계속하되 숨기지 않는다
            fails.append(dict(patient=p, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()))
        timing[p] = round(time.time() - t1, 2)
        print(f"physiocgm/{p}: {timing[p]}초{' 실패' if fails and fails[-1]['patient'] == p else ''}")
    windows = pd.concat(wins, ignore_index=True) if wins else pd.DataFrame()
    summary = pd.DataFrame(summ)
    full = not fails and sorted(patients) == sorted(PATIENTS)
    val = validate_expected(windows, summary) if full else None
    out_r.mkdir(parents=True)
    out_p.mkdir(parents=True)
    windows.to_csv(out_p / "clock_windows.csv", index=False, encoding="utf-8")
    summary.to_csv(out_r / "patient_summary.csv", index=False, encoding="utf-8")
    if val is not None:
        val.to_csv(out_r / "validation.csv", index=False, encoding="utf-8")
    info = dict(tag=args.tag, patients=patients, n_failed=len(fails), failures=fails, seconds=round(time.time() - t0, 1),
                per_patient_seconds=timing, min_jump_min=C.CLOCK_STEP_MIN_JUMP_MIN, validated_against_expected=val is not None,
                n_validation_ok=int(val["ok"].sum()) if val is not None else None, n_validation=len(val) if val is not None else None,
                python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
                note="송신기 시각은 탐지·순서 확인에만 사용(절대 시각 아님). 원본 수정·시각 보정 없음. 송신기 ID 값 저장 안 함. D1NAMO 대상 아님.")
    write_report(out_r, windows, summary, val, info)
    (out_r / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"완료: {len(summ)}명 성공, 실패 {len(fails)}건 {[f['patient'] for f in fails]}, 계단 {len(windows)}개, {info['seconds']}초")
    if val is not None:
        print(f"기존 결과 대조: {int(val['ok'].sum())}/{len(val)} 통과")
        for _, r in val[~val["ok"]].iterrows():
            print(f"  [불일치] {r['check']} {r['target']}: 기대 {r['expected']}, 실제 {r['actual']} {r['note']}")
    print(f"결과 {out_r.relative_to(REPO_ROOT)}, 중간 결과 {out_p.relative_to(REPO_ROOT)}")
    return 1 if fails or (val is not None and not val["ok"].all()) else 0


# ============================================================ 합성 시험
def _rows(segments, tx_no=0, start_index=1, value="100"):
    """합성 행. segments = [(n행, 송신기 간격 s, 오프셋 s)]: 송신기 시각은 이어지고, 구간마다 오프셋(표시 - 송신기)이 다르다.
    출력: 파일 순서 = 표시 시각 순서로 정렬한 DataFrame(실제 원본처럼)."""
    tt, off = [], []
    t = 100000
    first = True
    for n, step, o in segments:
        for _ in range(n):
            if not first:
                t += step
            first = False
            tt.append(t)
            off.append(o)
        step = 300
    tt, off = np.array(tt, dtype="int64"), np.array(off, dtype="int64")
    disp = pd.Timestamp("2022-01-01") + pd.to_timedelta(tt + off, unit="s")
    d = pd.DataFrame({"disp": disp.to_numpy(), "tt": tt, "tx_no": tx_no, "raw_value": value})
    d = d.sort_values(["disp", "tt"], kind="stable").reset_index(drop=True)
    d.insert(0, "file_index", np.arange(start_index, start_index + len(d)))
    return d


def _seg_gap(n1, gap_s, off1, n2, off2):
    """첫 구간 n1행 뒤 송신기 간격 gap_s를 두고 오프셋이 바뀌는 두 구간."""
    tt1 = 100000 + 300 * np.arange(n1)
    tt2 = tt1[-1] + gap_s + 300 * np.arange(n2)
    tt = np.concatenate([tt1, tt2]).astype("int64")
    off = np.concatenate([np.full(n1, off1), np.full(n2, off2)]).astype("int64")
    disp = pd.Timestamp("2022-01-01") + pd.to_timedelta(tt + off, unit="s")
    d = pd.DataFrame({"disp": disp.to_numpy(), "tt": tt, "tx_no": 0, "raw_value": "100"}).sort_values(["disp", "tt"], kind="stable").reset_index(drop=True)
    d.insert(0, "file_index", np.arange(1, len(d) + 1))
    return d



# 자체 시험용 합성 기대값(실제 환자·시각과 무관). 이름은 공개 가명 ID 형식만 따른다.
def _make_synth_steps():
    """합성 계단 22개: (환자, 직전 표시 시각, 직후 표시 시각, 오프셋 변화 시간). 짝수 번째는 뒤로 간 계단(겹침), 홀수 번째는 앞으로 간 계단.
    표준 라이브러리 날짜만 쓴다(가져올 때 계산하지 않고 자체 시험에서 호출)."""
    import datetime as dt
    rows = []
    for i in range(22):
        base = dt.datetime(2030, 1, 1, 6, 0, 0) + dt.timedelta(days=i)
        if i % 2 == 0:
            rows.append((PATIENTS[i % len(PATIENTS)], str(base + dt.timedelta(hours=2)), str(base + dt.timedelta(hours=1)), -1.0 - 0.25 * (i % 3)))
        else:
            rows.append((PATIENTS[i % len(PATIENTS)], str(base), str(base + dt.timedelta(hours=1.5)), 1.5 + 0.25 * (i % 3)))
    return tuple(rows)


_SYNTH_ALIGN = (("physiocgm", PATIENTS[8], "2029-12-31 00:00:00", "2031-01-01 00:00:00"),)


def selftest():
    """합성 자료로 탐지·구간·대조 규칙을 확인한다. 실패 항목을 출력하고 실패가 있으면 1을 돌려준다."""
    fails = []

    def chk(name, cond):
        print(("[OK] " if cond else "[실패] ") + name)
        if not cond:
            fails.append(name)

    # 1 계단 없음
    s, dg = detect_steps(_rows([(50, 300, 0)]))
    chk("계단 없음: 0개", len(s) == 0 and dg["nonstep_max_offset_change_s"] == 0)
    w0 = step_windows(s)
    chk("계단 없음: 빈 구간 표가 오류 없이 만들어지고 구간 안 행 0", len(w0) == 0 and int(in_windows(_rows([(5, 300, 0)])["disp"].to_numpy(), w0, "overlap").sum()) == 0)
    # 2 뒤로 2시간(겹침)
    r = _rows([(40, 300, 0), (40, 300, -7200)])
    s, dg = detect_steps(r)
    w = step_windows(s)
    chk("뒤로 2시간: 1개, -120분, 송신기 간격 300초", len(s) == 1 and abs(s["jump_min"].iloc[0] + 120) < 1e-9 and s["tt_gap_s"].iloc[0] == 300)
    chk("뒤로: overlap, 구간 = [직후, 직전], 길이 2시간 - 5분", w["kind"].iloc[0] == "overlap" and w["start"].iloc[0] == s["next_disp"].iloc[0]
        and w["end"].iloc[0] == s["prev_disp"].iloc[0] and abs(w["window_h"].iloc[0] - (115 / 60)) < 1e-9)
    n_in = int(in_windows(r["disp"].to_numpy(), w, "overlap").sum())
    chk("뒤로: 겹침 구간 안 행 = 앞 구간 끝 24행 + 뒤 구간 처음 24행(양 끝 포함)", n_in == 48)
    # 표시 순서에서는 겹친 두 시간대 행이 번갈아 나와 송신기 시각이 매번 되돌아간다(뒤 구간 행 -> 앞 구간 다음 행 23번)
    chk("뒤로: 파일(표시) 순서에서 송신기 시각 역행 23번(번갈아 섞임)", file_order_check(r)["n_tt_backward_in_file"] == 23)
    # 3 앞으로 6시간(가짜 결측)
    s, _ = detect_steps(_rows([(30, 300, 0), (30, 300, 21600)]))
    w = step_windows(s)
    chk("앞으로 6시간: fake_gap, 길이 6시간, 양 끝 제외", len(s) == 1 and w["kind"].iloc[0] == "fake_gap" and abs(w["window_h"].iloc[0] - 6) < 1e-9
        and not w["start_inclusive"].iloc[0] and not w["end_inclusive"].iloc[0])
    chk("앞으로: 직전·직후 표시 시각은 구간 밖", int(in_windows(np.array([w["start"].iloc[0], w["end"].iloc[0]]), w, "fake_gap").sum()) == 0)
    # 4 드리프트 94초(계단 아님)
    s, dg = detect_steps(_rows([(30, 300, 0), (30, 300, 94)]))
    chk("드리프트 94초: 계단 0, 진단 최대 94초, 30초 이상 1번", len(s) == 0 and dg["nonstep_max_offset_change_s"] == 94 and dg["n_nonstep_offset_change_ge30s"] == 1)
    # 5 송신기 교체(송신기 시각이 처음부터 다시 셈): 송신기끼리는 비교하지 않음
    a = _rows([(30, 300, 0)], tx_no=0)
    b = _rows([(30, 300, 0)], tx_no=1, start_index=31)
    b["tt"] = b["tt"] - 99000
    b["disp"] = pd.to_datetime(b["disp"]) + pd.Timedelta(hours=3)
    s, _ = detect_steps(pd.concat([a, b], ignore_index=True))
    chk("송신기 교체: 계단 0", len(s) == 0)
    # 6 실제 결측(송신기 간격 1시간) + 뒤로 2시간
    s, dg = detect_steps(_seg_gap(20, 3600, 0, 20, -7200))
    chk("실제 결측 + 계단: 1개, 송신기 간격 3600초, -120분", len(s) == 1 and s["tt_gap_s"].iloc[0] == 3600 and abs(s["jump_min"].iloc[0] + 120) < 1e-9
        and dg["n_tt_interval_gt310s"] == 1)
    chk("실제 결측 + 계단: 겹침 길이 = 2시간 - 1시간", abs(step_windows(s)["window_h"].iloc[0] - 1.0) < 1e-9)
    # 7 실제 결측만(오프셋 변화 없음): 계단 아님
    s, dg = detect_steps(_seg_gap(20, 7200, 0, 20, 0))
    chk("실제 결측만: 계단 0, 결측 1", len(s) == 0 and dg["n_tt_interval_gt310s"] == 1)
    # 8 기준 경계: 정확히 30분은 계단 아님(> 30분), 30분 1초는 계단
    s0, _ = detect_steps(_rows([(10, 300, 0), (10, 300, 1800)]))
    s1, _ = detect_steps(_rows([(10, 300, 0), (10, 300, 1801)]))
    chk("경계: 정확히 30분 계단 아님, 30분 1초 계단", len(s0) == 0 and len(s1) == 1)
    # 9 같은 시각 다른 값이 겹침 구간 안에서 생김
    r = _rows([(40, 300, 0), (40, 300, -7200)])
    r.loc[r.index[r["tt"] >= r["tt"].min() + 40 * 300], "raw_value"] = "55"
    st = same_time_check(r, step_windows(detect_steps(r)[0]))
    chk("같은 시각 다른 값: 정수 시간 오프셋이라 같은 시각 쌍 24개, 모두 겹침 구간 안",
        st["n_same_time_diff_value"] == 24 and st["n_same_time_in_overlap"] == 24)
    # 10 여러 계단: 뒤로 -> 앞으로 -> 뒤로
    s, _ = detect_steps(_rows([(20, 300, 0), (20, 300, -3600), (20, 300, 3600), (20, 300, 0)]))
    chk("계단 3개: 오프셋 변화 -60, +120, -60분(back 2, forward 1)",
        sorted(s["jump_min"].round(6).tolist()) == [-60.0, -60.0, 120.0] and int((s["direction"] == "back").sum()) == 2)
    # 11 기대값 대조 함수: 일치·위치 불일치·여분 계단을 잡는지
    # 자체 시험은 합성 기대값을 쓴다(실제 기대값은 비공개 설정에서만 읽는다)
    globals()["EXPECTED_STEPS"] = _make_synth_steps()
    globals()["EXPECTED_TOTALS"] = {}
    exp_w = pd.DataFrame([dict(patient=p, prev_disp=pd.Timestamp(a), next_disp=pd.Timestamp(b), jump_min=jh * 60,
                               kind="overlap" if jh < 0 else "fake_gap", start=min(pd.Timestamp(a), pd.Timestamp(b)),
                               end=max(pd.Timestamp(a), pd.Timestamp(b))) for p, a, b, jh in EXPECTED_STEPS])
    sm = pd.DataFrame([dict(patient=p, n_steps=1, n_back=0, n_forward=0, overlap_h=0.0, fake_gap_h=0.0, n_same_time_diff_value=0,
                            n_same_time_in_overlap=0, nonstep_max_offset_change_s=0.0, n_tt_dup=0) for p in PATIENTS])
    v = validate_expected(exp_w,sm, _SYNTH_ALIGN)
    chk("대조: 기대 목록 그대로면 위치·크기 22개 통과, 여분 0", int(v[v["check"].isin(["step_size_h", "no_extra_steps"])]["ok"].sum()) == 23)
    chk("대조: 합성 ALIGN_UNCERTAIN 안 겹침 구간 확인", bool(v[v["check"] == "align_uncertain_contains_overlap"]["ok"].all()))
    v2 = validate_expected(exp_w.iloc[1:].assign(),sm, _SYNTH_ALIGN)
    chk("대조: 계단 하나 빠지면 위치 불일치 1건", int((v2["check"] == "step_position").sum()) == 1)
    e3 = exp_w.copy()
    e3.loc[0, "jump_min"] = 7.01 * 60
    v3 = validate_expected(e3,sm, _SYNTH_ALIGN)
    chk("대조: 크기 0.01시간 다르면 불일치", not bool(v3[v3["check"] == "step_size_h"]["ok"].iloc[0]))
    print(f"selftest: {'통과' if not fails else '실패 ' + str(len(fails)) + '건'}")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description="PhysioCGM CGM 표시 시각 계단 탐지(읽기 전용, 시각 보정 없음)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--patients", default="", help="쉼표 구분 PhysioCGM id(기본 10명 전체)")
    a = ap.parse_args()
    sys.exit(selftest() if a.cmd == "selftest" else run(a))


if __name__ == "__main__":
    main()
