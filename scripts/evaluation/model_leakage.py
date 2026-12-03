# v2 모델링 누출 검사 E1~E8(2026-11-26 CJ 승인 범위 = 코드 작성·합성 selftest). 결정 기록: v2/design-notes.md v92·v93.
#
# 검사(모두 '정상 경로 통과'와 '고장 주입 검출'을 함께 확인한다):
#   E1 창 끝 = 예측 시점: windows t_end == t_label, 모델 행 t_ns == t_end_ns.
#   E2 저장 피크 < t: peaks_nk 위치가 [0, 맥락 + 5분 샘플) 안, 맥락 <= 20초, 창 안 피크 수 = n_peaks_nk.
#   E3 원본 ECG 처리 경로: (a) 정적 = 검출·품질 코드의 자르기 끝이 창 끝(w1 = t)이고 slice_time이 오른쪽 열림 구간,
#      (b) 재검출 = 원본에서 같은 함수로 다시 검출한 피크 = 동결 peaks_nk, (c) 미래 교란 = t 이후 샘플만 0·잡음·상수로 바꿔도
#      피크·품질 지표·F0·F1·F2가 동일, (d) 고장 주입 = 자르기 끝을 t + 10초로 늘리면 (c)가 차이를 잡는다.
#   E4 특징 입력 범위: 특징 함수는 받은 피크를 창 끝에서 자르지 않는다(사실). 그래서 '피크를 t에서 잘라도 특징 동일'(= E2와 함께
#      t 이후 피크 없음)과 '동결 피크로 다시 계산한 특징 = 저장 특징'을 본다. 고장 주입 = t 이후 피크 추가 -> 차이 검출.
#   E5 창 간 정보 없음: 특징 함수 입력 = (피크, 맥락 샘플 수)뿐, 특징 파일 열 = 정해진 이름 목록(정규화·이동평균 열 없음),
#      같은 창을 다른 창 계산 전후에 계산해도 동일.
#   E6 입력 열 = 승인 목록, 금지 이름(라벨·CGM·사건·시각·환자·층 등) 없음.
#   E7 예측 독립성: 평가 환자 라벨(사건 키·시작 포함)을 섞어도 평가 점수·임계값 동일, 평가 환자의 뒤쪽 창 특징을 바꿔도 앞쪽 점수 동일.
#      고장 주입 = 학습에 평가 행 포함, 임계값을 평가 음성으로 계산.
#   E8 분할 무결성: 평가 환자 ∉ 학습·내부 환자, 내부 환자 = 외부 학습 환자, 전처리 적합 행 = 외부 학습 행, 임계값 출처 행 = 학습 음성,
#      ext에서 D1NAMO 환자 ∉ 학습. 고장 주입 = 전처리를 평가 행까지 적합, 내부 LOSO에 평가 환자 포함.
# 판정: 하나라도 실패하면 학습을 시작하지 않는다(run 결과 checks.csv의 all_ok).
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\evaluation\model_leakage.py selftest            (합성 자료만)
#   .venv\Scripts\python.exe -B scripts\evaluation\model_leakage.py run --tag 20261127_a [--per-patient 2]   (실제 자료, 별도 승인 후)
#   출력: results/v2/model_leakage_<tag>/(checks.csv, e3_windows.csv, e4_windows.csv, run_info.json). 폴더가 있으면 중단.
#   원본 ECG는 읽기만 하고 교란은 메모리 사본에서만 한다. 창별 라벨은 저장하지 않는다.

import argparse
import inspect
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import model_nested as MN  # noqa: E402

FS = 250
WIN_N = 5 * 60 * FS
CTX_MAX_S = 20
FUTURE_KINDS = ("zero", "noise", "const")
FAULT_END_OFFSET_NS = 10 * 10**9
SRC_HF = Path(__file__).resolve().parents[1] / "features" / "hrv_features.py"
SRC_Q = Path(__file__).resolve().parents[1] / "preprocessing" / "ecg_quality_pilot.py"
# 정적 검사 패턴(실제 처리 경로의 자르기 끝 = 창 끝 w1 = t, 오른쪽 열림)
STATIC_PATTERNS = {
    "hrv_features": [r"w1 = w0 \+ pd\.Timedelta\(seconds=Q\.FULL_WIN_S\)",
                     r"ctx0 = max\(w0 - pd\.Timedelta\(seconds=Q\.CONTEXT_S\), sess\[\"first\"\]\)",
                     r"tt, vv = Q\.slice_time\(t, v, ctx0\.value, w1\.value, mono\)",
                     r"row, pk, chk = window_row\(tt, vv, ctx_n\)"],
    "ecg_quality_pilot": [r"w0, w1 = pd\.Timestamp\(int\(w0n\)\), pd\.Timestamp\(int\(w0n\) \+ FULL_WIN_S \* 10\*\*9\)",
                          r"tt, vv = slice_time\(t, v, ctx0\.value, w1\.value, mono\)",
                          r"i0, i1 = np\.searchsorted\(t, a_ns, \"left\"\), np\.searchsorted\(t, b_ns, \"left\"\)",
                          r"m = \(t >= a_ns\) & \(t < b_ns\)",
                          r"c = nk\.ecg_clean\(v_full, sampling_rate=FS, method=method\)"],
}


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


def _mods():
    """특징·검출 모듈(무거운 import를 필요할 때만)."""
    import ecg_quality_pilot as Q
    import hrv_features as HF
    import hrv_f1 as F1
    import hrv_f2 as F2
    return Q, HF, F1, F2


def check(rows, name, ok, detail=""):
    rows.append(dict(check=name, ok=bool(ok), detail=str(detail)[:500]))
    print(("[OK] " if ok else "[!] FAIL ") + name + (f" | {detail}" if detail != "" else ""))
    return bool(ok)


# ============================================================ E1·E2
def e1_window_end(W, D=None):
    """E1. 입력: windows 표(t_end·t_label), 모델 행(t_ns·t_end_ns, 선택). 출력: dict(ok, 불일치 수)."""
    n1 = int((W["t_end"].astype(str) != W["t_label"].astype(str)).sum())
    n2 = int((D["t_ns"] != D["t_end_ns"]).sum()) if D is not None else 0
    return dict(ok=n1 == 0 and n2 == 0, n_window_mismatch=n1, n_row_mismatch=n2)


def e2_peaks(W, peaks, offsets):
    """E2. 입력: windows 표(context_s_now·n_peaks_nk·peaks_row), 피크 배열·오프셋. 출력: dict(ok, 위반 수)."""
    bad_future = bad_neg = bad_ctx = bad_n = 0
    for r, c, npk in zip(W["peaks_row"].to_numpy(int), W["context_s_now"].to_numpy(float), W["n_peaks_nk"].to_numpy(int)):
        pk = peaks[offsets[r]:offsets[r + 1]].astype("int64")
        ctx_n = int(round(c * FS))
        bad_ctx += int(c > CTX_MAX_S + 1e-9)
        if len(pk):
            bad_future += int(pk.max() >= ctx_n + WIN_N)
            bad_neg += int(pk.min() < 0)
        bad_n += int((pk >= ctx_n).sum() != npk)
    return dict(ok=bad_future == bad_neg == bad_ctx == bad_n == 0, n_windows=len(W), n_peak_after_t=bad_future, n_peak_negative=bad_neg,
                n_ctx_gt_20s=bad_ctx, n_count_mismatch=bad_n)


# ============================================================ E3
def e3_static(src_texts=None):
    """E3(a). 실제 코드에서 자르기 끝·구간 정의 패턴을 찾는다. 출력: (ok, 행 목록)."""
    if src_texts is None:
        src_texts = {"hrv_features": SRC_HF.read_text(encoding="utf-8"), "ecg_quality_pilot": SRC_Q.read_text(encoding="utf-8")}
    rows = []
    for k, pats in STATIC_PATTERNS.items():
        lines = src_texts[k].splitlines()
        for p in pats:
            hit = [i + 1 for i, ln in enumerate(lines) if re.search(p, ln)]
            rows.append(dict(source=k, pattern=p, found=bool(hit), lines=",".join(map(str, hit))))
    return all(r["found"] for r in rows), rows


def features_from_peaks(pk, ctx_n):
    """저장 경로와 같은 함수로 F0(M0)·F1·F2 특징. 입력: 맥락 포함 피크 위치, 맥락 샘플 수. 출력: dict(열 이름 -> 값)."""
    Q, HF, F1, F2 = _mods()
    pk = np.asarray(pk, "int64")
    out = {}
    if len(pk) >= 2:
        rr, keep, _ = Q.keep_masks(pk, ctx_n)["M0_range"]
        rr2, end = HF.rr_parts(pk, ctx_n)
        h = Q.hrv3(rr, keep)
        l2 = bool(h["n_rr"] and h["excl_frac"] <= Q.PILOT_EXCL_MAX)
        val, _, _, _ = HF.gated_features(rr, end, keep, h, l2) if len(rr2) == len(rr) else ({f: np.nan for f in HF.FEATS}, 0, 0, 0)
    else:
        val = {f: np.nan for f in HF.FEATS}
    out.update({f"M0_{f}": float(val[f]) for f in HF.FEATS})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out.update({f"NK_{f}": float(v) for f, v in F1.window_f1(pk, ctx_n)["values"].items()})
        out.update({f"NK_{f}": float(v) for f, v in F2.window_f2(pk, ctx_n)["values"].items()})
    return out


def window_pipeline(t, v, w0_ns, t_end_ns, sess_first_ns, end_offset_ns=0, quality=True):
    """원본 신호 -> 자르기 [max(w0 - 20초, 세션 처음), t + end_offset) -> 정제·검출 -> 품질 -> 특징.
    end_offset_ns는 고장 주입 전용(정상 = 0). 출력: dict(peaks, ctx_n, quality, features)."""
    Q, _, _, _ = _mods()
    ctx0 = max(int(w0_ns) - CTX_MAX_S * 10**9, int(sess_first_ns))
    mono = bool((np.diff(t) >= 0).all())
    tt, vv = Q.slice_time(t, v, ctx0, int(t_end_ns) + int(end_offset_ns), mono)
    ctx_n = int((tt < w0_ns).sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pk = Q.detect(vv, "neurokit")
        qd = Q.fullscan_window(tt, vv, int(w0_ns), ctx_n)[0] if quality else {}
    return dict(peaks=np.asarray(pk, "int64"), ctx_n=ctx_n, quality=qd, features=features_from_peaks(pk, ctx_n))


def _same_value(a, b):
    """값 동일(NaN끼리 같음, 실수는 바이트 동일). 출력: bool."""
    if isinstance(a, float) or isinstance(b, float) or isinstance(a, np.floating) or isinstance(b, np.floating):
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            return a == b
        return (np.isnan(fa) and np.isnan(fb)) or fa == fb
    return a == b


def compare_outputs(o1, o2):
    """window_pipeline 출력 두 개 비교. 출력: dict(peaks_same, n_quality_diff, n_feature_diff, 예시)."""
    ps = bool(np.array_equal(o1["peaks"], o2["peaks"])) and o1["ctx_n"] == o2["ctx_n"]
    qd = [k for k in set(o1["quality"]) | set(o2["quality"]) if not _same_value(o1["quality"].get(k), o2["quality"].get(k))]
    fd = [k for k in o1["features"] if not _same_value(o1["features"][k], o2["features"][k])]
    return dict(peaks_same=ps, n_quality_diff=len(qd), n_feature_diff=len(fd), diff_examples=",".join(sorted(qd + fd)[:6]))


def e3_future(t, v, w0_ns, t_end_ns, sess_first_ns, end_offset_ns=0, kinds=FUTURE_KINDS, seed=0):
    """E3(c)(d). t 이후 샘플만 바꾼 사본으로 같은 경로를 다시 계산해 비교한다. 출력: (ok = 모든 종류 동일, 행 목록)."""
    base = window_pipeline(t, v, w0_ns, t_end_ns, sess_first_ns, end_offset_ns)
    rng = np.random.default_rng(seed)
    fut = t >= t_end_ns
    rows = []
    for k in kinds:
        v2 = np.array(v, float, copy=True)
        if k == "zero":
            v2[fut] = 0.0
        elif k == "noise":
            v2[fut] = rng.normal(0, np.nanstd(v) * 3 + 1, int(fut.sum()))
        else:
            v2[fut] = float(np.nanmax(v)) * 2
        o = window_pipeline(t, v2, w0_ns, t_end_ns, sess_first_ns, end_offset_ns)
        c = compare_outputs(base, o)
        rows.append(dict(kind=k, n_future_samples=int(fut.sum()), **c,
                         same=c["peaks_same"] and c["n_quality_diff"] == 0 and c["n_feature_diff"] == 0))
    return all(r["same"] for r in rows), rows, base


# ============================================================ E4·E5·E6
def e4_truncation(pk, ctx_n):
    """E4. 피크를 창 끝 t(맥락 + 5분)에서 잘라도 특징이 같은지. 출력: dict(ok, 잘린 피크 수, 차이 수)."""
    pk = np.asarray(pk, "int64")
    cut = pk[pk < ctx_n + WIN_N]
    f1, f2 = features_from_peaks(pk, ctx_n), features_from_peaks(cut, ctx_n)
    nd = [k for k in f1 if not _same_value(f1[k], f2[k])]
    return dict(ok=not nd and len(cut) == len(pk), n_cut=len(pk) - len(cut), n_feature_diff=len(nd))


def e4_recompute(pk, ctx_n, stored, rtol=1e-12):
    """E4. 동결 피크로 다시 계산한 특징 = 저장 특징(CSV 왕복 허용 rtol). 출력: dict(ok, 차이 열 수, 최대 상대 차이)."""
    f = features_from_peaks(pk, ctx_n)
    bad, mx = [], 0.0
    for k, sv in stored.items():
        a, b = f.get(k, np.nan), float(sv)
        if np.isnan(a) and np.isnan(b):
            continue
        if np.isnan(a) != np.isnan(b):
            bad.append(k)
            continue
        rel = abs(a - b) / max(abs(b), 1e-300)
        mx = max(mx, rel)
        if rel > rtol and abs(a - b) > 1e-300:
            bad.append(k)
    return dict(ok=not bad, n_diff=len(bad), max_rel=mx, diff_cols=",".join(bad[:6]))


def e5_signatures():
    """E5. 특징 함수 입력이 (피크, 맥락 샘플 수[, 보간률])뿐인지. 출력: (ok, dict)."""
    _, HF, F1, F2 = _mods()
    sig = {"window_f1": list(inspect.signature(F1.window_f1).parameters), "window_f2": list(inspect.signature(F2.window_f2).parameters),
           "rr_parts": list(inspect.signature(HF.rr_parts).parameters)}
    ok = sig["window_f1"] == ["pk", "ctx_n"] and sig["window_f2"] == ["pk", "ctx_n", "rate"] and sig["rr_parts"] == ["pk", "ctx_n"]
    return ok, sig


def e5_schema(cols_f0, cols_f1, cols_f2):
    """E5. 특징 파일 열 = 키·메타 + 정해진 특징 이름뿐(창 간 통계 열 없음). 입력: 각 파일 열 이름. 출력: (ok, 추가 열 목록)."""
    _, HF, F1, F2 = _mods()
    meta = set(MN.KEY) | {"t_start", "tier"}
    exp0 = {f"M0_{f}" for f in HF.FEATS} | {f"M0_why_{f}" for f in HF.FEATS} | {"M0_n_rr", "M0_n_nn", "M0_excl_frac", "M0_nn_time_s",
                                                                              "M0_pair_time_s", "M0_l2_ok", "M0_n_warn"}
    exp1 = {f"NK_{f}" for f in F1.F1_FEATS}
    exp2 = {f"NK_{f}" for f in F2.F2_FEATS}
    extra = sorted((set(cols_f0) - meta - exp0) | (set(cols_f1) - meta - exp1) | (set(cols_f2) - meta - exp2))
    return not extra, extra


def e6_columns(x_cols, approved):
    """E6. 모델 입력 열 = 승인 목록(순서 포함), 금지 이름 없음. 출력: dict(ok, 금지 열, 목록 일치)."""
    forb = [c for c in x_cols if any(c.lower().startswith(f) or f"_{f}" in c.lower() for f in MN.FORBIDDEN_X)
            and not (c.startswith("M0_") or c.startswith("NK_"))]
    forb += [c for c in x_cols if c.lower() in ("y", "y_n0", "event", "cgm", "glucose")]
    return dict(ok=list(x_cols) == list(approved) and not forb, same_as_approved=list(x_cols) == list(approved), forbidden=",".join(forb))


# ============================================================ E7·E8
def _shuffle_test_labels(D, analysis, fold, seed=1):
    """평가 환자 주 평가 행의 (y, 사건 키, 사건 시작)을 함께 섞은 사본."""
    _, te, _ = MN.fold_masks(D, analysis, fold)
    D2 = D.copy()
    idx = np.flatnonzero(te)
    perm = np.random.default_rng(seed).permutation(idx)
    for c in ("y", "ev_key", "onset_ns"):
        D2.loc[D2.index[idx], c] = D.loc[D.index[perm], c].to_numpy()
    return D2


def _perturb_test_later(D, analysis, fold, cols):
    """평가 환자 주 평가 행 중 시각이 중앙값보다 늦은 창의 특징을 바꾼 사본. 출력: (사본, 앞쪽 행 위치)."""
    _, te, _ = MN.fold_masks(D, analysis, fold)
    t = D.t_ns.to_numpy()
    tmid = np.median(t[te])
    late = te & (t > tmid)
    D2 = D.copy()
    D2.loc[late, list(cols)] = D.loc[late, list(cols)].to_numpy() * 1.7 + 3.0
    early_pos = np.flatnonzero(te & (t <= tmid))
    return D2, early_pos


def e7_independence(D, cols, analysis, model, fold, n_trials=MN.N_TRIALS, leak=None):
    """E7. 출력: dict(ok, 라벨 섞기 점수 동일, 임계값 동일, 뒤쪽 교란 시 앞쪽 점수 동일)."""
    r1 = MN.run_fold(D, cols, analysis, model, fold, n_trials=n_trials, leak=leak)
    r2 = MN.run_fold(_shuffle_test_labels(D, analysis, fold), cols, analysis, model, fold, n_trials=n_trials, leak=leak)
    D3, early = _perturb_test_later(D, analysis, fold, cols)
    r3 = MN.run_fold(D3, cols, analysis, model, fold, n_trials=n_trials, leak=leak)
    same_s = bool(np.array_equal(r1["s_te"], r2["s_te"]))
    same_thr = r1["info"]["thr"] == r2["info"]["thr"]
    pos1 = {int(i): k for k, i in enumerate(r1["idx_te"])}
    k_early = [pos1[int(i)] for i in early]
    same_early = bool(np.array_equal(r1["s_te"][k_early], r3["s_te"][k_early])) and r1["info"]["thr"] == r3["info"]["thr"]
    return dict(ok=same_s and same_thr and same_early, scores_same_label_shuffle=same_s, thr_same_label_shuffle=same_thr,
                early_same_late_perturb=same_early, n_early=len(k_early))


def e8_integrity(info, analysis):
    """E8. run_fold 정보 하나. 출력: dict(ok, 항목별 bool)."""
    trp = set(filter(None, info["train_patients"].split(",")))
    tep = set(filter(None, info["test_patients"].split(",")))
    inp = set(filter(None, info["inner_patients"].split(",")))
    r = dict(test_not_in_train=not (tep & trp), test_not_in_inner=not (tep & inp), inner_eq_train=inp == trp,
             prep_fit_eq_train=bool(info["prep_fit_index_eq_train"]) and info["prep_fit_rows"] == info["n_train"],
             thr_src_eq_train_neg=info["thr_src_rows"] == info["n_train_neg"] and info["thr_src"] == "inner_oof_train_neg")
    if analysis == "ext":
        r["ext_no_d1namo_in_train"] = not any(p in tep for p in trp | inp)
    r["ok"] = all(r.values())
    return r


# ============================================================ 실제 자료 실행(별도 승인 후)
def sample_windows(W, per_patient, seed):
    """환자마다 층 A·B를 섞어 per_patient개 창 표본(시드 고정). 출력: DataFrame."""
    rng = np.random.default_rng(seed)
    out = []
    for (ds, p), g in W.groupby(["dataset", "patient"], sort=True):
        picks = []
        for tier in ("A", "B"):
            gt = g[g.tier == tier]
            if len(gt):
                picks.append(gt.iloc[int(rng.integers(len(gt)))])
        rest = g.drop([x.name for x in picks])
        while len(picks) < per_patient and len(rest):
            x = rest.iloc[int(rng.integers(len(rest)))]
            picks.append(x)
            rest = rest.drop(x.name)
        out += picks[:max(per_patient, 1)]
    return pd.DataFrame(out)


def run(args):
    """실제 자료 E1~E8. 원본 ECG는 세션 단위로 읽기만 한다. 출력 폴더가 있으면 중단."""
    Q, HF, F1, F2 = _mods()
    out = MN.RES / f"model_leakage_{args.tag}"
    if out.exists():
        raise SystemExit(f"[!] 출력 폴더가 이미 있음: {out}")
    t0 = time.perf_counter()
    rows = []
    z = np.load(MN.FROZEN / "peaks_nk.npz")
    peaks, offsets = z["peaks"], z["offsets"]
    sets = MN.load_feature_sets()
    Ws = []
    for ds in ("physiocgm", "d1namo"):
        W = pd.read_csv(MN.FROZEN / ds / "windows.csv.gz", dtype={"session": str, "record": str})
        Ws.append(W)
        check(rows, f"E1 창 끝 = 예측 시점({ds})", **{"ok": e1_window_end(W)["ok"]}, detail=e1_window_end(W))
        r2 = e2_peaks(W, peaks, offsets)
        check(rows, f"E2 저장 피크 < t({ds})", r2["ok"], r2)
    W = pd.concat(Ws, ignore_index=True)
    ok3a, st = e3_static()
    check(rows, "E3(a) 정적: 자르기 끝 = 창 끝·오른쪽 열림·정제는 조각에만", ok3a, [(r["source"], r["lines"]) for r in st])
    src = {"hrv_features": SRC_HF.read_text(encoding="utf-8"), "ecg_quality_pilot": SRC_Q.read_text(encoding="utf-8")}
    bad_src = {k: v.replace("w1.value, mono)", "w1.value + 10**10, mono)") for k, v in src.items()}
    check(rows, "E3(a) 고장 주입(자르기 끝 + 10초) 검출", not e3_static(bad_src)[0])
    S = sample_windows(W, args.per_patient, MN.SEED)
    F0 = {ds: pd.read_csv(MN.FROZEN / ds / "features_F0.csv.gz", dtype={"session": str, "record": str}) for ds in ("physiocgm", "d1namo")}
    F1t = {ds: pd.read_csv(MN.F1_DIR / ds / "features_F1.csv.gz", dtype={"session": str, "record": str}) for ds in ("physiocgm", "d1namo")}
    F2t = {ds: pd.read_csv(MN.F2_DIR / ds / "features_F2.csv.gz", dtype={"session": str, "record": str}) for ds in ("physiocgm", "d1namo")}
    e3rows, e4rows = [], []
    for (ds, p, ses), g in S.groupby(["dataset", "patient", "session"], sort=True):
        sessions = Q.load_sessions(p, ds)
        sess = sessions[sessions["session"] == ses].iloc[0]
        t, v = Q.read_session_full(sess["path"], [])
        for _, w in g.iterrows():
            w0 = pd.Timestamp(w.t_start).value
            te = pd.Timestamp(w.t_end).value
            pk_f = peaks[offsets[int(w.peaks_row)]:offsets[int(w.peaks_row) + 1]].astype("int64")
            ok_c, rr, base = e3_future(t, v, w0, te, sess["first"].value)
            ok_d, rd, _ = e3_future(t, v, w0, te, sess["first"].value, end_offset_ns=FAULT_END_OFFSET_NS, kinds=("noise",))
            e3rows.append(dict(dataset=ds, patient=p, session=ses, win=int(w.win), tier=w.tier, redetect_same=bool(np.array_equal(base["peaks"], pk_f)),
                               future_same=ok_c, fault_detected=not ok_d, kinds=json.dumps(rr, default=str)))
            key = (F0[ds].patient == p) & (F0[ds].session == ses) & (F0[ds].win == w.win)
            ctx_n = int(round(w.context_s_now * FS))
            stored = {}
            for T in (F0[ds], F1t[ds], F2t[ds]):
                k2 = (T.patient == p) & (T.session == ses) & (T.win == w.win)
                rec = T.loc[k2].iloc[0]
                stored.update({c: rec[c] for c in T.columns if (c.startswith("M0_") and not c.startswith("M0_why") and c in [f"M0_{f}" for f in HF.FEATS]) or c.startswith("NK_")})
            rt = e4_truncation(pk_f, ctx_n)
            rc = e4_recompute(pk_f, ctx_n, stored)
            pk_bad = np.append(pk_f, pk_f.max() + 200)
            rf = e4_truncation(pk_bad, ctx_n)
            e4rows.append(dict(dataset=ds, patient=p, session=ses, win=int(w.win), tier=w.tier, trunc_same=rt["ok"], recompute_same=rc["ok"],
                               recompute_max_rel=rc["max_rel"], recompute_diff=rc["diff_cols"], fault_detected=not rf["ok"]))
            _ = key
    E3 = pd.DataFrame(e3rows)
    E4 = pd.DataFrame(e4rows)
    check(rows, "E3(b) 원본 재검출 피크 = 동결 peaks_nk", E3.redetect_same.all(), f"{int(E3.redetect_same.sum())}/{len(E3)}")
    check(rows, "E3(c) t 이후 교란(0·잡음·상수) -> 피크·품질·특징 동일", E3.future_same.all(), f"{int(E3.future_same.sum())}/{len(E3)}")
    check(rows, "E3(d) 고장 주입(자르기 끝 + 10초) 검출", E3.fault_detected.all(), f"{int(E3.fault_detected.sum())}/{len(E3)}")
    check(rows, "E4 피크를 t에서 잘라도 특징 동일", E4.trunc_same.all(), f"{int(E4.trunc_same.sum())}/{len(E4)}")
    check(rows, "E4 동결 피크 재계산 = 저장 특징", E4.recompute_same.all(), f"{int(E4.recompute_same.sum())}/{len(E4)}, 최대 상대 {E4.recompute_max_rel.max():.2e}")
    check(rows, "E4 고장 주입(t 이후 피크 추가) 검출", E4.fault_detected.all())
    ok5, sig = e5_signatures()
    check(rows, "E5 특징 함수 입력 = (피크, 맥락 샘플 수)", ok5, sig)
    for ds in ("physiocgm", "d1namo"):
        ok5s, extra = e5_schema(F0[ds].columns, F1t[ds].columns, F2t[ds].columns)
        check(rows, f"E5 특징 파일 열 = 정해진 이름({ds})", ok5s, extra)
    for k, c in sets.items():
        r6 = e6_columns(c, c)
        check(rows, f"E6 입력 열 = 승인 목록·금지 이름 없음({k})", r6["ok"], r6)
    D, _ = MN.build_analysis("A", 30, sets["C84"])
    check(rows, "E1 모델 행 t = 창 끝(A H30)", e1_window_end(W, D)["ok"])
    for model, nt in (("lr_fixed", MN.N_TRIALS), ("lgbm", 2)):
        r7 = e7_independence(D, sets["M1"], "A", model, _pid("P03"), n_trials=nt)
        check(rows, f"E7 예측 독립성(A H30 M1 {model} <환자ID>, trial {nt})", r7["ok"], r7)
    for fold in MN.outer_folds(D, "A"):
        r8 = e8_integrity(MN.run_fold(D, sets["M0"], "A", "lr_fixed", fold)["info"], "A")
        check(rows, f"E8 분할 무결성(A H30 M0 lr_fixed {fold})", r8["ok"], r8)
    De, _ = MN.build_analysis("ext", 30, sets["M0"])
    r8e = e8_integrity(MN.run_fold(De, sets["M0"], "ext", "lr_fixed", "ext")["info"], "ext")
    check(rows, "E8 분할 무결성(ext H30 M0 lr_fixed)", r8e["ok"], r8e)
    out.mkdir(parents=True)
    C = pd.DataFrame(rows)
    C.to_csv(out / "checks.csv", index=False)
    E3.to_csv(out / "e3_windows.csv", index=False)
    E4.to_csv(out / "e4_windows.csv", index=False)
    (out / "run_info.json").write_text(json.dumps(dict(all_ok=bool(C.ok.all()), n_checks=len(C), n_ok=int(C.ok.sum()), per_patient=args.per_patient,
                                                       wall_s=time.perf_counter() - t0, versions=MN.versions()), indent=1, default=str),
                                       encoding="utf-8")
    print(f"누출 검사 {int(C.ok.sum())}/{len(C)} -> {out}")


# ============================================================ selftest(합성 자료만)
def synth_session(duration_s=420, seed=1, hr=72):
    """합성 ECG 세션(250 Hz, 시각 ns). 출력: (t, v, 세션 시작 ns)."""
    import neurokit2 as nk
    v = nk.ecg_simulate(duration=duration_s, sampling_rate=FS, heart_rate=hr, noise=0.02, random_state=seed)
    t0 = pd.Timestamp("2022-01-01 00:00:00").value
    t = t0 + np.arange(len(v), dtype="int64") * 4_000_000
    return t, np.asarray(v, float), t0


def selftest():
    rows = []
    # E1
    W = pd.DataFrame(dict(t_end=["2022-01-01 00:05:00", "2022-01-01 00:10:00"], t_label=["2022-01-01 00:05:00", "2022-01-01 00:10:00"]))
    check(rows, "E1 정상 통과", e1_window_end(W)["ok"])
    Wb = W.assign(t_label=["2022-01-01 00:05:00", "2022-01-01 00:15:00"])
    check(rows, "E1 고장 주입(라벨 시각 5분 뒤) 검출", not e1_window_end(Wb)["ok"])
    Dt = pd.DataFrame(dict(t_ns=[1, 2], t_end_ns=[1, 3]))
    check(rows, "E1 모델 행 t != 창 끝 검출", not e1_window_end(W, Dt)["ok"])
    # E2
    ctx = 20 * FS
    pk_ok = np.arange(100, ctx + WIN_N, 200)
    pk_bad = np.append(pk_ok, ctx + WIN_N + 10)
    peaks = np.concatenate([pk_ok, pk_bad]).astype("int32")
    offs = np.array([0, len(pk_ok), len(pk_ok) + len(pk_bad)])
    W2 = pd.DataFrame(dict(peaks_row=[0], context_s_now=[20.0], n_peaks_nk=[int((pk_ok >= ctx).sum())]))
    check(rows, "E2 정상 통과", e2_peaks(W2, peaks, offs)["ok"])
    W2b = pd.DataFrame(dict(peaks_row=[1], context_s_now=[20.0], n_peaks_nk=[int((pk_bad >= ctx).sum())]))
    r = e2_peaks(W2b, peaks, offs)
    check(rows, "E2 고장 주입(t 이후 피크) 검출", not r["ok"] and r["n_peak_after_t"] == 1)
    check(rows, "E2 고장 주입(맥락 25초) 검출", not e2_peaks(W2.assign(context_s_now=25.0), peaks, offs)["ok"])
    # E3(a) 실제 코드 정적 검사
    ok3a, st = e3_static()
    check(rows, "E3(a) 실제 코드 패턴 9개 모두 발견", ok3a and len(st) == 9, [r["lines"] for r in st])
    src = {"hrv_features": SRC_HF.read_text(encoding="utf-8"), "ecg_quality_pilot": SRC_Q.read_text(encoding="utf-8")}
    for name, fn in (("자르기 끝 + 10초", lambda s: s.replace("w1.value, mono)", "w1.value + 10**10, mono)")),
                     ("오른쪽 닫힘(<=)", lambda s: s.replace("(t < b_ns)", "(t <= b_ns)")),
                     ("창 길이 변경", lambda s: s.replace("seconds=Q.FULL_WIN_S)", "seconds=Q.FULL_WIN_S + 10)"))):
        check(rows, f"E3(a) 고장 주입({name}) 검출", not e3_static({k: fn(v) for k, v in src.items()})[0])
    # E3(c)(d) 합성 ECG
    t, v, ts = synth_session()
    w0 = ts + 60 * 10**9
    te = w0 + 300 * 10**9
    ok_c, rr, base = e3_future(t, v, w0, te, ts)
    check(rows, "E3(c) 합성 ECG: t 이후 0·잡음·상수 교란 -> 피크·품질·특징 동일", ok_c, [(r["kind"], r["same"]) for r in rr])
    check(rows, "E3 합성 ECG 피크 수·특징 계산됨(생리 범위)", 300 < len(base["peaks"]) < 500 and 700 < base["features"]["M0_MeanNN"] < 1000
          and np.isfinite(base["features"]["NK_LF"]), f"피크 {len(base['peaks'])}, MeanNN {base['features']['M0_MeanNN']:.0f}")
    check(rows, "E3 합성: 피크 모두 < t(자르기 끝)", base["peaks"].max() < base["ctx_n"] + WIN_N)
    ok_d, rd, _ = e3_future(t, v, w0, te, ts, end_offset_ns=FAULT_END_OFFSET_NS, kinds=("noise", "zero"))
    check(rows, "E3(d) 고장 주입(자르기 끝 + 10초): 미래 교란이 결과를 바꿔 검출", not ok_d, [(r["kind"], r["diff_examples"]) for r in rd])
    again = window_pipeline(t, v, w0, te, ts)
    check(rows, "E3(b) 같은 신호 재검출 = 같은 피크(결정적)", np.array_equal(again["peaks"], base["peaks"]))
    # E4
    pk = base["peaks"]
    check(rows, "E4 정상: t에서 잘라도 특징 동일", e4_truncation(pk, base["ctx_n"])["ok"])
    r4 = e4_truncation(np.append(pk, pk.max() + 200), base["ctx_n"])
    check(rows, "E4 고장 주입(t 이후 피크 1개 추가) 검출(특징 함수는 스스로 자르지 않음)", not r4["ok"] and r4["n_feature_diff"] > 0, r4)
    stored = dict(base["features"])
    check(rows, "E4 재계산 = 저장 특징", e4_recompute(pk, base["ctx_n"], stored)["ok"])
    stored_bad = dict(stored, NK_LF=stored["NK_LF"] * (1 + 1e-6))
    check(rows, "E4 고장 주입(저장 특징 변조) 검출", not e4_recompute(pk, base["ctx_n"], stored_bad)["ok"])
    # E5
    ok5, sig = e5_signatures()
    check(rows, "E5 특징 함수 입력 = (pk, ctx_n[, rate])", ok5, sig)
    hdr = {}
    for k, pth in (("f0", MN.FROZEN / "physiocgm" / "features_F0.csv.gz"), ("f1", MN.F1_DIR / "physiocgm" / "features_F1.csv.gz"),
                   ("f2", MN.F2_DIR / "physiocgm" / "features_F2.csv.gz")):
        hdr[k] = list(pd.read_csv(pth, nrows=0).columns)   # 열 이름만(자료 값 읽지 않음)
    ok5s, extra = e5_schema(hdr["f0"], hdr["f1"], hdr["f2"])
    check(rows, "E5 실제 특징 파일 열 이름 = 정해진 이름(열 이름만 읽음)", ok5s, extra)
    check(rows, "E5 고장 주입(환자 정규화 열 추가) 검출", not e5_schema(hdr["f0"], hdr["f1"] + ["NK_RMSSD_patz"], hdr["f2"])[0])
    t2, v2, ts2 = synth_session(seed=2, hr=60)
    o_a1 = window_pipeline(t, v, w0, te, ts, quality=False)
    window_pipeline(t2, v2, ts2 + 60 * 10**9, ts2 + 360 * 10**9, ts2, quality=False)
    o_a2 = window_pipeline(t, v, w0, te, ts, quality=False)
    check(rows, "E5 다른 창 계산 전후 같은 창 특징 동일(상태 없음)", compare_outputs(o_a1, o_a2)["n_feature_diff"] == 0)
    # E6
    sets = MN.load_feature_sets()
    check(rows, "E6 승인 목록 통과(M0·M1·M2·C84)", all(e6_columns(c, c)["ok"] for c in sets.values()))
    check(rows, "E6 고장 주입(y 열) 검출", not e6_columns(sets["M1"] + ["y"], sets["M1"] + ["y"])["ok"])
    check(rows, "E6 고장 주입(cgm 열) 검출", not e6_columns(sets["M0"] + ["cgm_value"], sets["M0"] + ["cgm_value"])["ok"])
    check(rows, "E6 고장 주입(승인 목록과 다른 열) 검출", not e6_columns(sets["M1"][:-1] + ["NK_SD1"], sets["M1"])["ok"])
    # E7·E8(합성 모델 행)
    D, cs = MN.synth_D(n_pat=5, n_win=60, seed=21, tierB=True)
    for model, nt in (("lr_fixed", 3), ("lgbm", 3), ("rf", 2)):
        r7 = e7_independence(D, cs, "A", model, "p01", n_trials=nt)
        check(rows, f"E7 정상 통과({model})", r7["ok"], r7)
    for leak in ("train_includes_test", "threshold_from_test"):
        r7 = e7_independence(D, cs, "A", "lr_fixed", "p01", n_trials=3, leak=leak)
        check(rows, f"E7 고장 주입({leak}) 검출", not r7["ok"], r7)
    i_ok = MN.run_fold(D, cs, "A", "lgbm", "p02", n_trials=3)["info"]
    check(rows, "E8 정상 통과", e8_integrity(i_ok, "A")["ok"])
    for leak, key in (("prep_fit_all", "prep_fit_eq_train"), ("test_in_inner", "test_not_in_inner"), ("train_includes_test", "test_not_in_train")):
        r8 = e8_integrity(MN.run_fold(D, cs, "A", "lr_fixed", "p02", n_trials=3, leak=leak)["info"], "A")
        check(rows, f"E8 고장 주입({leak}) 검출", not r8["ok"] and not r8[key], r8)
    De, _ = MN.synth_D(n_pat=4, n_win=40, seed=22, cols=cs, ext=True)
    ie = MN.run_fold(De, cs, "ext", "lr_fixed", "ext", n_trials=2)["info"]
    check(rows, "E8 ext 정상(D1NAMO 학습 없음)", e8_integrity(ie, "ext")["ok"])
    check(rows, "E8 ext 고장 주입(D1NAMO 환자가 학습에) 검출",
          not e8_integrity(dict(ie, train_patients=ie["train_patients"] + ",d01", inner_patients=ie["inner_patients"] + ",d01"), "ext")["ok"])
    n_ok = sum(r["ok"] for r in rows)
    print(f"selftest {'통과' if n_ok == len(rows) else '실패'}: {n_ok}/{len(rows)}")
    return n_ok == len(rows)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    r = sp.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--per-patient", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    run(a)


if __name__ == "__main__":
    main()
