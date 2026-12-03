# 웹앱 v2 경로 B: 원본 ECG 직접 추론(2026-11-28 CJ 승인 W2).
# 원본 ECG 5분 창 1개를 읽고 연구 품질 판정 -> NeuroKit2 R피크 -> HRV(F0·F1·F2) -> 저장 모델 추론까지 한다.
#
# 경로 A(동결 특징, infer_data)와의 차이: 경로 A는 동결·특징 파일의 저장 값을 읽는다. 경로 B는 같은 값을 원본 ECG에서 다시 계산한다.
# 연구 함수만 import해서 쓴다(새 계산식·기준 없음, 연구 코드 수정 없음):
#   - 읽기·맥락·격자 = ecg_quality_pilot(fullscan_session과 같은 창 시작, 앞 맥락 CONTEXT_S 20초, 세션 시작 앞으로는 넘지 않음)
#   - 품질 = ecg_quality_pilot.l0_metrics + fullscan_window(L1·L2·L3, 재시도 K1·K3, 세 쌍 조각 일치)
#   - 층 = hrv_features.load_targets 규칙(층 A = hrv_candidate, 층 B = pass(M0)이지만 후보 아님, 다른 세션 중복 창 제외)
#   - R피크·F0 = hrv_features.window_row(NK 기본 정리·검출, M0 규칙 RR, v1 window_features)
#   - F1 = hrv_f1.window_f1, F2 = hrv_f2.window_f2(보간 100 Hz = features_F2_20261126_a 실행 설정)
#   - 입력 열 순서 = model_nested.load_feature_sets, 점수 = 저장 모델 묶음(models.Bundle)
# 미래 신호 미사용: 읽은 블록에서 [창 시작 - 20초, 창 끝) 행만 잘라 계산에 넘긴다(창 끝 이후 행은 계산 함수에 들어가지 않음).
# ECG 외 정보 의존(기록): v1 세션 표(세션 시작·끝 시각, record, 파일 이름)로 맥락 시작 한계·다른 세션 겹침(L0 overlap, dup_other_session)을 정한다.
#   이 표는 ECG 파일 시각에서 만든 표이며, Zephyr 요약·RR·가속도 등 다른 기기 파일은 읽지 않는다. 라벨·CGM은 읽지 않는다.
# 필요한 구간만 읽기: 세션이 시각 역행 없음·4 ms 간격 위반 0(fullscan 세션 기록)이면 행 번호로 블록만 읽고, 블록 양끝 시각으로 구간이
#   다 들어왔는지 확인한다. 조건이 안 맞으면 세션 전체를 읽는다(read_session_full, 연구와 같은 방식, 결과에 표시).
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_d) for _d in (REPO / "scripts").iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import ecg_quality_pilot as Q  # noqa: E402
    import hrv_features as H  # noqa: E402
    import hrv_f1 as F1  # noqa: E402
    import hrv_f2 as F2  # noqa: E402

PARTS = REPO / "results" / "v2" / "ecg_quality_full_20261120_a" / "parts"
F2_RATE = 100
MARGIN_ROWS = 2_500          # 블록 앞뒤 여유 행(10초). 블록 양끝 시각 확인으로 충분한지 검사한다
WIN_NS = Q.FULL_WIN_S * 10**9


def session_info(patient, session):
    """fullscan 세션 기록(DONE.json): 시각 역행 여부·4 ms 간격 위반 수·파일 행 수."""
    p = PARTS / f"physiocgm__{patient}__{session}__DONE.json"
    return json.loads(p.read_text(encoding="utf-8"))


def read_window_rows(sess, info, a_ns, b_ns):
    """시각 [a, b) 행(맥락 포함). 출력: (시각 ns, 값, 읽기 메모).
    블록 읽기 값은 read_session_full + slice_time과 같은 행이 되도록 같은 파서(시각 형식·값 변환)를 쓴다."""
    first = sess["first"].value
    if info.get("monotonic") and info.get("n_step_ne_4ms_session") == 0 and not info.get("n_bad_time_dropped"):
        r0 = max(int((a_ns - first) // Q.DT_NS) - MARGIN_ROWS, 0)
        n = int((b_ns - a_ns) // Q.DT_NS) + 2 * MARGIN_ROWS
        df = pd.read_csv(sess["path"], header=None, skiprows=r0 + 1, nrows=n, names=["Time", "EcgWaveform"], dtype={"Time": str}, encoding="utf-8")
        tt = pd.to_datetime(df["Time"], format="%d/%m/%Y %H:%M:%S.%f", errors="coerce")
        if tt.isna().any():
            raise ValueError("블록 안 시각 형식 오류(세션 기록과 다름)")
        t = tt.to_numpy("datetime64[ns]").astype("int64")
        v = pd.to_numeric(df["EcgWaveform"], errors="coerce").to_numpy(float)
        covered_lo = r0 == 0 or t[0] < a_ns
        covered_hi = len(df) < n or t[-1] >= b_ns
        if not (covered_lo and covered_hi):
            raise ValueError("블록이 구간을 다 담지 못함")
        tw, vw = Q.slice_time(t, v, a_ns, b_ns, True)
        return tw, vw, dict(mode="block", row0=r0, n_read=len(df), file_rows=info.get("n_rows_file"))
    t, v = Q.read_session_full(sess["path"], [])
    tw, vw = Q.slice_time(t, v, a_ns, b_ns, bool((np.diff(t) >= 0).all()))
    return tw, vw, dict(mode="full_session", n_read=len(t), file_rows=info.get("n_rows_file"))


class RawPatient:
    """시연 환자의 원본 ECG 접근(세션 표·fullscan 세션 기록만, 라벨·CGM 없음)."""

    def __init__(self, patient):
        self.patient = patient
        self.sessions = Q.load_sessions(patient, "physiocgm")

    def session(self, session):
        s = self.sessions[self.sessions["session"] == session]
        if len(s) != 1:
            raise KeyError(f"세션 없음: {session}")
        return s.iloc[0]

    def window_start(self, session, win):
        """fullscan 격자 창 시작(full_window_starts의 win번째)."""
        sess = self.session(session)
        st = Q.full_window_starts(sess["first"].value, sess["last"].value)
        return int(st[win])

    def signal(self, session, win, extra_after_s=0):
        """창 신호(맥락 포함) 읽기. extra_after_s > 0이면 창 끝 뒤 신호도 함께 읽어 돌려준다(미래 미사용 검사용, 계산에는 넘기지 않음)."""
        sess = self.session(session)
        w0 = pd.Timestamp(self.window_start(session, win))
        w1 = w0 + pd.Timedelta(seconds=Q.FULL_WIN_S)
        ctx0 = max(w0 - pd.Timedelta(seconds=Q.CONTEXT_S), sess["first"])
        b = w1.value + int(extra_after_s * 1e9)
        t, v, memo = read_window_rows(sess, session_info(self.patient, session), ctx0.value, b)
        return sess, w0, w1, t, v, memo


def analyze(rp, session, win, signal=None):
    """원본 ECG 창 1개: 품질 -> 층 -> R피크·F0 -> F1·F2. 출력: dict(quality, tier, peaks, ctx_n, t, v, features(열 이름 -> 값), 시간).
    signal을 주면(미래 미사용 검사) 그 신호에서 [맥락 시작, 창 끝) 행만 잘라 쓴다."""
    tm = {}
    t0 = time.perf_counter()
    if signal is None:
        sess, w0, w1, t, v, memo = rp.signal(session, win)
    else:
        sess, w0, w1, t, v, memo = signal
    a = max(w0 - pd.Timedelta(seconds=Q.CONTEXT_S), sess["first"]).value
    keep = (t >= a) & (t < w1.value)          # 창 끝 이후 행은 여기서 버린다
    t, v = t[keep], v[keep]
    tm["read_s"] = time.perf_counter() - t0
    warnings.filterwarnings("ignore")      # fullscan_session·session_job과 같은 경고 처리(값에는 영향 없음)
    row = dict(dataset="physiocgm", patient=rp.patient, session=session, record=sess["record"], win=int(win), t_start=str(w0), t_end=str(w1))
    pick, n_ov = Q.find_session(rp.sessions, w0, w1)
    row["dup_other_session"] = bool(pick is not None and pick["session"] != session)
    ctx_n = int((t < w0.value).sum())
    row["context_s"] = ctx_n / Q.FS
    row.update(Q.l0_metrics(t[ctx_n:], v[ctx_n:], w0, w1, n_ov, True))
    segs = None
    t1 = time.perf_counter()
    if row["l0_ok"]:
        o, segs = Q.fullscan_window(t, v, w0.value, ctx_n)
        row.update(o)
    else:
        row["fail_level"] = f"L0:{row['l0_reason']}"
    tm["quality_s"] = time.perf_counter() - t1
    pm0 = str(row["fail_level"]) == "pass(M0)"
    tier = "" if row["dup_other_session"] else ("A" if row.get("hrv_candidate") else ("B" if pm0 else ""))
    out = dict(quality=row, segments=segs, tier=tier, ctx_n=ctx_n, t=t, v=v, read=memo, peaks=None, features=None, f0_row=None, timing=tm)
    if tier:
        t2 = time.perf_counter()
        f0, pk, chk = H.window_row(t, v, ctx_n)
        tm["peaks_f0_s"] = time.perf_counter() - t2
        t3 = time.perf_counter()
        r1 = F1.window_f1(pk, ctx_n)
        tm["f1_s"] = time.perf_counter() - t3
        t4 = time.perf_counter()
        r2 = F2.window_f2(pk, ctx_n, F2_RATE)
        tm["f2_s"] = time.perf_counter() - t4
        feats = {k: v_ for k, v_ in f0.items() if k.startswith("M0_") and "_why_" not in k}
        feats.update({F1.PFX + f: r1["values"][f] for f in F1.F1_FEATS})
        feats.update({F2.PFX + f: r2["values"][f] for f in F2.F2_FEATS})
        out.update(peaks=np.asarray(pk, "int64"), features=feats, f0_row=f0, f0_checks=chk)
    tm["total_s"] = time.perf_counter() - t0
    return out


def set_vector(features, cols):
    """집합 열 순서의 입력 1행(DataFrame). 없는 열은 오류(값을 채우지 않음)."""
    miss = [c for c in cols if c not in features]
    if miss:
        raise KeyError(f"경로 B 특징에 없는 열 {len(miss)}개: {miss[:5]}")
    return pd.DataFrame([[features[c] for c in cols]], columns=cols, dtype=float)


def hrv_summary(f0_row, peaks, ctx_n):
    """화면용 RR 요약(M0 규칙 RR, 연구 함수 hrv_f1.m0_rr 그대로)."""
    rr, end, keep = F1.m0_rr(peaks, ctx_n)
    return dict(rr_ms=rr.tolist(), rr_end_s=(end / Q.FS).tolist(), keep=keep.tolist(), n_rr=int(len(rr)), n_excl=int((~keep).sum()),
                excl_frac=f0_row.get("M0_excl_frac"), nn_time_s=f0_row.get("M0_nn_time_s"), pair_time_s=f0_row.get("M0_pair_time_s"))


# ============================================================ 경로 A(동결)와 비교, 검증 사례
FULLSCAN = REPO / "results" / "v2" / "ecg_quality_full_20261120_a" / "windows_all.csv"
PEAKS = REPO / "data" / "processed" / "v2" / "frozen_20261125_c" / "peaks_nk.npz"
FEAT_TOL = 1e-9      # 기존 F1·F0 대조 허용 오차(hrv_features._eq, rtol = atol = 1e-9)
SCORE_TOL = 1e-12    # W3 저장 모델 점수 허용 오차


def fullscan_rows(patient, source="parts"):
    """연구 fullscan 창 표(전체 열, 문자열 그대로). 품질 판정 전체 열 대조와 검증 사례 선정에 쓴다.
    source = "parts"(기본): fullscan_session이 세션마다 처음 쓴 창 파일(1차 출력). "all": 이를 합쳐 다시 쓴 windows_all.csv.
    windows_all.csv는 합치며 다시 저장할 때 일부 실수의 마지막 자리가 바뀌어(상대 약 1e-15) 정확 대조 기준으로 1차 출력을 쓴다."""
    if source == "parts":
        fs = sorted(PARTS.glob(f"physiocgm__{patient}__*__windows.csv"))
        parts = [pd.read_csv(f, dtype=str, keep_default_na=False) for f in fs if f.stat().st_size > 2]   # 창 0개 세션은 빈 파일
        W = pd.concat(parts, ignore_index=True).fillna("")   # L0만 있는 세션은 뒤 열이 없다(빈 값 = windows_all과 같음)
    else:
        W = pd.read_csv(FULLSCAN, dtype=str, keep_default_na=False)
    W = W[(W.dataset == "physiocgm") & (W.patient == patient)].copy()
    W["win"] = W.win.astype(int)
    W["t_ns"] = pd.to_datetime(W.t_start).astype("int64")
    return W.sort_values(["t_ns", "session", "win"], kind="mergesort").reset_index(drop=True)


def _same(ref, mine):
    """저장 문자열(ref)과 다시 계산한 값(mine)이 같은가. 빈 값끼리 같음, 수치는 정확히 같음(허용 오차 없음), 그 밖은 문자열 같음."""
    if mine is None or (isinstance(mine, float) and np.isnan(mine)) or (isinstance(mine, str) and mine == ""):
        return ref in ("", "nan", "NaN")
    if isinstance(mine, (bool, np.bool_)):
        return ref == str(bool(mine))
    if isinstance(mine, (int, float, np.integer, np.floating)):
        try:
            return float(ref) == float(mine)
        except ValueError:
            return False
    return ref == str(mine)


def quality_compare(ref_row, quality):
    """품질 판정 전체 열 대조(fullscan 창 표 열 전부). 출력: (일치 여부, 불일치 열 목록, 대조 열 수)."""
    skip = {"t_ns"}
    cols = [c for c in ref_row.index if c not in skip]
    bad = [c for c in cols if not _same(str(ref_row[c]), quality.get(c, None))]
    return not bad, bad, len(cols)


def tier_of(ref_row):
    """연구 층 규칙(hrv_features.load_targets): 다른 세션 중복 창 제외, 층 A = hrv_candidate, 층 B = pass(M0)이지만 후보 아님."""
    if ref_row["dup_other_session"] == "True":
        return ""
    if ref_row["hrv_candidate"] == "True":
        return "A"
    return "B" if ref_row["fail_level"] == "pass(M0)" else ""


def frozen_peaks(peaks_row):
    """동결 NK 피크(peaks_nk.npz 행)."""
    z = np.load(PEAKS)
    o = z["offsets"]
    return z["peaks"][o[peaks_row]:o[peaks_row + 1]].astype("int64")


def feature_compare(frozen, mine, cols):
    """특징 대조(rtol = atol = 1e-9, 결측 위치 같아야 함). 출력: (일치, 불일치 열, 최대 절대 차, 행 목록)."""
    rows, bad, dmax = [], [], 0.0
    for c in cols:
        a, b = float(frozen[c]), float(mine[c])
        na, nb = np.isnan(a), np.isnan(b)
        ok = (na and nb) or (not na and not nb and bool(np.isclose(a, b, rtol=FEAT_TOL, atol=FEAT_TOL)))
        d = abs(a - b) if not (na or nb) else (0.0 if na and nb else np.inf)
        dmax = max(dmax, d)
        if not ok:
            bad.append(c)
        rows.append(dict(col=c, a=None if na else a, b=None if nb else b, diff=None if (na or nb) else d, ok=bool(ok)))
    return not bad, bad, dmax, rows


def pick_cases(W):
    """검증 사례(결과를 보기 전 정한 규칙, 시간순 첫 창). 입력: fullscan_rows. 출력: [(사례 이름, 세션, 창 번호)]."""
    W = W.assign(tier=[tier_of(r) for _, r in W.iterrows()], cat=quality_cat(W.fail_level))
    out = []

    def add(name, m, last=False):
        g = W[m]
        if len(g):
            r = g.iloc[-1] if last else g.iloc[0]
            if (r.session, r.win) not in [(s, w) for _, s, w in out]:
                out.append((name, r.session, int(r.win)))

    add("마지막 층 A 창(대시보드 기본)", W.tier == "A", last=True)
    add("첫 층 A 창", W.tier == "A")
    add("첫 층 B 창", W.tier == "B")
    for lv in ("L0", "L1", "L2", "L3"):
        add(f"첫 {lv} 품질 미통과 창", W.cat == lv)
    ctx = pd.to_numeric(W.context_s, errors="coerce")
    add("세션 시작 창(앞 맥락 20초 미만)", (ctx < Q.CONTEXT_S) & (W.l0_ok == "True"))
    add("재시도 창(검출기 오류 뒤 1초 자름)", ~W.retry.isin(["not_needed", ""]))
    add("재시도 뒤 층 A·B 창", W.retry.str.startswith("ok_trim") & W.tier.isin(["A", "B"]))
    add("재시도 뒤에도 검출기 오류 창", W.retry == "still_error")
    add("다른 세션 중복 창", W.dup_other_session == "True")
    last_win = W.groupby("session").win.transform("max") == W.win
    add("세션 끝 창(창 끝 = 세션 끝 근처)", last_win & (W.l0_ok == "True"))
    return out


def quality_cat(fail_level):
    s = pd.Series(fail_level, dtype=str).reset_index(drop=True)
    return np.select([s.eq("pass(M0)"), s.str.startswith("L0"), s.str.startswith("L1"), s.str.startswith("L2"), s.str.startswith("L3")],
                     ["pass", "L0", "L1", "L2", "L3"], "other")


def compare_all(res, ref_row, frozen_win, frozen_feat, bundles, sets):
    """경로 B 결과(analyze)와 연구 저장 값 대조.
    입력: res, ref_row(fullscan 창 행), frozen_win(동결 창 행 또는 None), frozen_feat(경로 A 특징 행 또는 None), bundles {(집합, 모델, 지평): Bundle}, sets.
    출력: dict(품질·층·피크·특징·점수 일치 여부와 값). 층이 없는 창은 피크·특징·점수가 없어야 한다(no_value_ok)."""
    q_ok, q_bad, n_q = quality_compare(ref_row, res["quality"])
    t_ref = tier_of(ref_row)
    out = dict(quality_ok=q_ok, quality_bad=q_bad, n_quality_cols=n_q, tier_ref=t_ref, tier=res["tier"],
               tier_ok=bool(t_ref == res["tier"] and (frozen_win is None) == (t_ref == "") and (frozen_win is None or frozen_win["tier"] == t_ref)),
               peaks_ok=None, n_peaks=None, features_ok=None, scores=[])
    if not res["tier"]:
        out["no_value_ok"] = res["peaks"] is None and res["features"] is None
        return out
    pk_ref = frozen_peaks(int(frozen_win["peaks_row"]))
    out.update(peaks_ok=bool(np.array_equal(pk_ref, res["peaks"])), n_peaks=int((res["peaks"] >= res["ctx_n"]).sum()), n_peaks_all=len(res["peaks"]),
               ctx_ok=bool(abs(res["ctx_n"] / Q.FS - float(frozen_win["context_s_now"])) < 1e-9))
    cols = list(dict.fromkeys(c for k in ("M0", "M1", "M2") for c in sets[k]))
    f_ok, f_bad, dmax, rows = feature_compare(frozen_feat, res["features"], cols)
    out.update(features_ok=f_ok, features_bad=f_bad, features_dmax=dmax, feature_rows=rows)
    for (st, m, H), B in sorted(bundles.items()):
        c = sets[st]
        a = float(B.predict(pd.DataFrame([[float(frozen_feat[x]) for x in c]], columns=c, dtype=float))[0])
        b = float(B.predict(set_vector(res["features"], c))[0])
        pa, pb = float(B.pct(np.array([a]))[0]), float(B.pct(np.array([b]))[0])
        out["scores"].append(dict(set=st, model=m, horizon=H, a=a, b=b, diff=abs(a - b), thr=B.thr, alarm_a=bool(a >= B.thr), alarm_b=bool(b >= B.thr),
                                  pct_a=pa, pct_b=pb, ok=bool(abs(a - b) <= SCORE_TOL and (a >= B.thr) == (b >= B.thr) and pa == pb)))
    return out
