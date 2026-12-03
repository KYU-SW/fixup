# v2 실제 자료 누출 검사 E1~E8 실행기(2026-11-27 CJ 승인 범위 = 작성·합성 selftest·<환자ID> 시험 실행). 결정 기록: v2/design-notes.md v95·v96.
#
# 왜 새 파일인가: 커밋·selftest(38/38)된 model_leakage.py를 고치지 않고 그 함수를 그대로 재사용하기 위해서다.
# 이 파일은 (1) 공식 산출물 실행 전후 해시, (2) 전 창 전수 검사(범위·키·스키마·환자 분할), (3) 원본 ECG 재처리 표본 S1~S6과
# 선정 근거, (4) E2·E3·E4 연결 판정, (5) 실제 자료 고장 주입, (6) E7·E8 모델 경로 검사를 더한다.
# E7·E8의 모델 적합은 누출 검증 목적이며 성능 결과로 쓰지 않는다(점수·AUROC를 저장하지 않는다).
#
# v96 수정(CJ 승인 2026-11-27):
#   - 라벨 키 검사: 라벨 키 ⊆ 창 키, '라벨 없는 창' 키 집합 = label_linked False 창 키 집합(개수가 아니라 키가 정확히 같아야 함).
#   - E4 고장 주입 위치 = max(마지막 피크 + 200, 창 끝 + 10샘플)로 항상 t 이후, 주입 위치가 t 이후인지도 판정에 넣는다.
#   - 단계마다 예외를 격리한다: 검사 상태 = pass / fail / error(예외) / not_run(앞 단계 자료 없음). 나머지 단계는 계속한다.
#     실행 후 해시 비교와 결과 저장은 finally에서 항상 한다(결과 폴더는 시작 때 만든다).
#   - I/O: 원본 ECG는 세션마다 1번만 읽고(읽은 횟수 기록·검사), v1 세션 표는 환자마다 1번만 읽는다. 특징 표는 1번 읽어 키 검사와 E4에 같이 쓴다.
# v98 추가(CJ 승인 2026-11-27): e4pair 명령 = E4 고장 주입 쌍 재검사. run의 단일 주입은 그대로 둔다(v97 결과 보존).
#   쌍 주입: d = 창 안 허용 범위(300~2000 ms) RR 중앙값, p1 = max(마지막 피크 + d, 창 끝 + 10샘플), p2 = p1 + d.
#   단일 주입은 마지막 피크가 t보다 2초 넘게 앞이면 새 RR이 범위 밖이라 특징에서 빠져 감지되지 않는다(v97 4/91).
#   E2(미래 피크 존재 검출)와 E4(특징 변화 검출)를 따로 판정한다. 원본 ECG는 읽지 않는다(동결 피크·v97 표본 목록만).
#   .venv\Scripts\python.exe -B scripts\evaluation\model_leakage_real.py e4pair --tag 20261127_a --source 20261127_a
#
# 표본 층(창마다 이유를 모두 기록, 겹치면 한 번만 계산):
#   S1 정상: 층 A 무작위 환자당 1 / S2 품질 낮음: 층 B 무작위 환자당 1 / S3 세션 시작 경계: 맥락 < 20초 창 전부(대상 환자 안)
#   S4 세션 끝 경계: 세션 마지막 창 환자당 1 / S5 창 번호 공백 직후: 같은 세션 안에서 win-1이 없고 세션 첫 창이 아닌 창 환자당 1
#      -> 원본을 읽은 뒤 직전 5분 원본 ECG 측정 공백(실제 공백)과 창 번호만 빈 경우를 구분해 기록
#   S6 피크 수 극단: 데이터셋별 n_peaks_nk 최소 2·최대 2(대상 환자 안)
#   환자별 무작위는 (SEED, crc32(환자)) 난수라 시험(<환자ID>)과 전체 실행의 <환자ID> S1·S2·S4·S5 표본이 같다. S3·S6은 대상 환자 범위에 따라 다르다.
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\evaluation\model_leakage_real.py selftest                       (합성 자료만)
#   .venv\Scripts\python.exe -B scripts\evaluation\model_leakage_real.py run --tag 20261127_t2 --patients <환자ID>   (시험, 승인 범위)
#   .venv\Scripts\python.exe -B scripts\evaluation\model_leakage_real.py run --tag 20261127_a                    (전체, 별도 승인 후)
#   출력: results/v2/model_leakage_<tag>/(checks.csv, sample_windows.csv, e3_windows.csv, e4_windows.csv, chain.csv,
#         hashes_before.csv, hashes_after.csv, raw_files.csv, timing.csv, full_plan.csv, run_info.json). 폴더가 있으면 중단.
#   원본 ECG·공식 산출물은 읽기만 한다. 창별 라벨·점수는 저장하지 않는다.

import argparse
import hashlib
import json
import sys
import tempfile
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import model_leakage as L  # noqa: E402
import model_nested as MN  # noqa: E402

FS = L.FS
WIN_N = L.WIN_N
DS_LIST = ("physiocgm", "d1namo")
STR_DT = {"patient": str, "session": str, "record": str}
FAULT_PEAK_GAP = 200     # 기존 model_leakage.run의 '마지막 피크 + 200샘플'
FAULT_PEAK_AFTER_T = 10  # 창 끝 뒤 최소 샘플(주입 피크가 반드시 t 이후가 되게)
# S5 원본 측정 공백 구분 기준(기술 분류용, 연구 기준 아님): 직전 5분 샘플 충족률 < 0.99 또는 샘플 간격 최대 > 1초면 '실제 측정 공백'
GAP_COVER_MIN = 0.99
GAP_STEP_MAX_S = 1.0
# 해시 대상(공식 산출물·참조 표·코드). 원본 ECG는 크기·수정 시각만(전체 sha256은 읽기 시간이 두 배가 되어서)
HASH_DIRS = [MN.FROZEN, MN.PROC / "labels_final_20261125_a", MN.F1_DIR, MN.F2_DIR, MN.FEATSET_CSV.parent, MN.BASELINE_DIR]
HASH_FILES = [REPO_ROOT / "results" / "ecg_quality" / "physiocgm_sessions.csv", REPO_ROOT / "results" / "ecg_quality" / "d1namo_sessions.csv"]
HASH_CODE_GLOB = (REPO_ROOT / "scripts", "*/*.py")   # 기능 폴더 전체의 .py
V1_SCRIPT_NAMES = ("constants.py", "e1_hr.py", "e1_stats_patient_mean.py", "e2_hrv_stats.py", "web_v2_check.py")   # 원래 scripts/v2 밖(v1)이던 파일은 해시 범위에서 제외(범위 유지)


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


# ============================================================ 검사 기록(상태 4종)
class NotRun(Exception):
    """앞 단계 자료가 없어 실행할 수 없음(실패와 구분)."""


class CheckLog:
    """검사 행 기록. status = pass / fail / error / not_run. ok는 pass일 때만 True."""

    def __init__(self):
        self.rows = []

    def _add(self, name, status, detail):
        self.rows.append(dict(check=name, status=status, ok=status == "pass", detail=str(detail)[:800]))
        tag = {"pass": "[OK] ", "fail": "[!] FAIL ", "error": "[!] ERROR ", "not_run": "[!] NOT_RUN "}[status]
        print(tag + name + (f" | {str(detail)[:300]}" if detail != "" else ""))

    def ck(self, name, ok, detail=""):
        self._add(name, "pass" if ok else "fail", detail)
        return bool(ok)

    def err(self, name, exc):
        self._add(name, "error", f"{type(exc).__name__}: {exc} | {traceback.format_exc()[-400:]}")

    def skip(self, name, reason):
        self._add(name, "not_run", reason)

    def counts(self):
        s = pd.Series([r["status"] for r in self.rows], dtype=object)
        return {k: int((s == k).sum()) for k in ("pass", "fail", "error", "not_run")}


def guarded(log, name, fn, *a, **kw):
    """fn 실행. NotRun이면 미실행, 그 밖 예외면 오류로 기록하고 None. 출력: fn 결과 또는 None."""
    try:
        return fn(*a, **kw)
    except NotRun as e:
        log.skip(name, str(e))
    except Exception as e:  # 단계 오류는 숨기지 않고 기록하고 다음 단계로
        log.err(name, e)
    return None


# ============================================================ 해시
def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def snapshot(dirs, files, code_glob=None):
    """대상 파일 sha256·크기 목록. 입력: 폴더 목록, 파일 목록, (폴더, 패턴). 출력: DataFrame(path, size, sha256)."""
    paths = []
    for d in dirs:
        paths += sorted(p for p in Path(d).rglob("*") if p.is_file())
    paths += [Path(f) for f in files]
    if code_glob is not None:
        paths += sorted(p for p in Path(code_glob[0]).glob(code_glob[1]) if p.name not in V1_SCRIPT_NAMES)
    rows = []
    for p in paths:
        try:
            rel = str(p.resolve().relative_to(REPO_ROOT)).replace("\\", "/")
        except ValueError:
            rel = str(p)
        if p.exists():
            rows.append(dict(path=rel, size=p.stat().st_size, sha256=sha256_file(p)))
        else:
            rows.append(dict(path=rel, size=-1, sha256="missing"))
    return pd.DataFrame(rows)


def compare_snapshots(a, b, ignore=()):
    """전후 비교. ignore = 변경이 허용된 경로(승인된 코드 수정 등, 기록만). 출력: dict(ok, 변경·추가·삭제 목록)."""
    m = a.merge(b, on="path", how="outer", suffixes=("_before", "_after"), indicator=True)
    added = m.loc[m["_merge"] == "right_only", "path"].tolist()
    removed = m.loc[m["_merge"] == "left_only", "path"].tolist()
    both = m[m["_merge"] == "both"]
    changed = both.loc[(both.sha256_before != both.sha256_after) | (both.size_before != both.size_after), "path"].tolist()
    bad = [x for x in changed + added + removed if x not in ignore]
    return dict(ok=not bad, n_files=len(a), changed=changed, added=added, removed=removed)


def raw_stat(p):
    s = Path(p).stat()
    return dict(size=s.st_size, mtime_ns=s.st_mtime_ns)


# ============================================================ 표 읽기(환자 ID 문자열 유지)
def read_windows():
    """두 데이터셋 windows(환자·세션·record 문자열). 출력: DataFrame."""
    return pd.concat([pd.read_csv(MN.FROZEN / ds / "windows.csv.gz", dtype=STR_DT) for ds in DS_LIST], ignore_index=True)


class SessionSource:
    """원본 세션 읽기 창구. v1 세션 표는 (데이터셋, 환자)마다 1번, 원본 ECG는 경로마다 읽은 횟수를 센다."""

    def __init__(self, load_sessions, read_full):
        self._ls, self._rf = load_sessions, read_full
        self.tables, self.reads = {}, {}

    def session(self, ds, p, ses):
        if (ds, p) not in self.tables:
            self.tables[(ds, p)] = self._ls(p, ds)
        hit = self.tables[(ds, p)]
        hit = hit[hit["session"] == ses]
        if hit.empty:
            raise LookupError(f"세션 표에 없음: {ds} {p} {ses}")
        return hit.iloc[0]

    def read(self, path, bad):
        self.reads[str(path)] = self.reads.get(str(path), 0) + 1
        return self._rf(path, bad)


# ============================================================ 표본 S1~S6
def _prng(patient, seed):
    return np.random.default_rng([seed, zlib.crc32(str(patient).encode())])


def strata_flags(W):
    """창마다 경계 표시. 출력: W 사본(is_first·is_last·win_gap_before 열 추가)."""
    W = W.copy()
    g = W.groupby(["dataset", "patient", "session"], sort=False).win
    W["is_first"] = W.win == g.transform("min")
    W["is_last"] = W.win == g.transform("max")
    keyset = set(zip(W.dataset, W.patient, W.session, W.win))
    W["win_gap_before"] = [(d, p, s, w - 1) not in keyset for d, p, s, w in zip(W.dataset, W.patient, W.session, W.win)]
    W["win_gap_before"] &= ~W.is_first
    return W


def select_sample(W, seed, patients=None, n_ext=2):
    """S1~S6 표본. 입력: windows(전체), 시드, 대상 환자(None = 전체). 출력: DataFrame(키, tier, reasons, ...)."""
    W = strata_flags(W)
    if patients:
        W = W[W.patient.isin(patients)]
    picks = {}

    def add(row, reason):
        k = (row.dataset, row.patient, row.session, row.record, int(row.win))
        picks.setdefault(k, dict(row=row, reasons=[]))["reasons"].append(reason)

    for (ds, p), g in W.groupby(["dataset", "patient"], sort=True):
        rng = _prng(p, seed)
        for name, sub in (("S1_tierA", g[g.tier == "A"]), ("S2_tierB", g[g.tier == "B"]), ("S4_session_last", g[g.is_last]),
                          ("S5_win_gap", g[g.win_gap_before])):
            if len(sub):
                add(sub.iloc[int(rng.integers(len(sub)))], name)
    for _, r in W[W.context_s_now < L.CTX_MAX_S - 1e-9].iterrows():
        add(r, "S3_ctx_lt20")
    for ds, g in W.groupby("dataset", sort=True):
        gs = g.sort_values(["n_peaks_nk", "patient", "session", "win"], kind="mergesort")
        for _, r in gs.head(n_ext).iterrows():
            add(r, "S6_peaks_min")
        for _, r in gs.tail(n_ext).iterrows():
            add(r, "S6_peaks_max")
    rows = []
    for k, v in picks.items():
        r = v["row"]
        rows.append(dict(dataset=k[0], patient=k[1], session=k[2], record=k[3], win=k[4], t_start=r.t_start, t_end=r.t_end, tier=r.tier,
                         context_s_now=float(r.context_s_now), n_peaks_nk=int(r.n_peaks_nk), peaks_row=int(r.peaks_row),
                         is_first=bool(r.is_first), is_last=bool(r.is_last), win_gap_before=bool(r.win_gap_before),
                         reasons=";".join(sorted(set(v["reasons"])))))
    return pd.DataFrame(rows).sort_values(["dataset", "patient", "session", "win"], kind="mergesort").reset_index(drop=True)


def raw_gap_info(t, w0_ns, sess_first_ns, t_end_ns):
    """창 앞뒤 원본 측정 상태. 출력: dict(직전 5분 충족률·최대 간격, 창+맥락 최대 간격, t 이후 샘플 수, 분류)."""
    a = w0_ns - 300 * 10**9
    i0, i1 = np.searchsorted(t, a, "left"), np.searchsorted(t, w0_ns, "left")
    seg = t[i0:i1]
    prev_cover = len(seg) / WIN_N
    prev_step = float(np.diff(np.concatenate([[max(a, sess_first_ns)], seg, [w0_ns]])).max() / 1e9) if len(seg) else 300.0
    j0, j1 = np.searchsorted(t, max(w0_ns - L.CTX_MAX_S * 10**9, sess_first_ns), "left"), np.searchsorted(t, t_end_ns, "left")
    ws = t[j0:j1]
    win_step = float(np.diff(ws).max() / 1e9) if len(ws) > 1 else np.nan
    n_future = int(len(t) - np.searchsorted(t, t_end_ns, "left"))
    if a < sess_first_ns:
        cls = "prev5_before_session_start"
    elif prev_cover < GAP_COVER_MIN or prev_step > GAP_STEP_MAX_S:
        cls = "raw_ecg_gap"
    else:
        cls = "window_number_gap_only"
    return dict(prev5_cover=prev_cover, prev5_max_step_s=prev_step, win_max_step_s=win_step, n_future_samples=n_future, prev5_class=cls)


# ============================================================ 전수 검사(범위·키·스키마·분할)
def _keyset(df):
    return set(map(tuple, df[MN.KEY].astype(str).to_numpy()))


def key_checks(W, ds, F0k, F1k, F2k, Lk):
    """창 키 고유, 특징 3종 키 = 창 키(1:1), 라벨 (키, 지평) 고유. 지평마다 라벨 키 ⊆ 창 키, t_label·층 일치,
    '라벨 없는 창' 키 집합 = label_linked False 창 키 집합(정확히). 출력: 행 목록(이름, ok, 상세)."""
    out = []
    Wd = W[W.dataset == ds]
    wk = Wd[MN.KEY]
    out.append((f"키 창 고유({ds})", not wk.duplicated().any(), f"n {len(wk)}, 중복 {int(wk.duplicated().sum())}"))
    wset = _keyset(Wd)
    for name, T in (("F0", F0k), ("F1", F1k), ("F2", F2k)):
        tk = T[MN.KEY]
        tset = _keyset(T)
        out.append((f"키 {name} = 창 1:1({ds})", (not tk.duplicated().any()) and tset == wset and len(tk) == len(wk),
                    f"n {len(tk)}, 중복 {int(tk.duplicated().sum())}, 창에 없음 {len(tset - wset)}, 빠짐 {len(wset - tset)}"))
    unlinked = _keyset(Wd[~Wd.label_linked.astype(str).str.lower().eq("true")])
    dup = Lk.duplicated(MN.KEY + ["horizon"]).sum()
    hs = sorted(Lk.horizon.unique().tolist())
    det = [f"지평 {hs}, (키,지평) 중복 {int(dup)}, label_linked False 창 {len(unlinked)}"]
    ok = dup == 0 and hs == list(MN.HORIZONS)
    for h in MN.HORIZONS:
        Lh = Lk[Lk.horizon == h]
        m = Lh.merge(Wd[MN.KEY + ["t_label", "tier"]], on=MN.KEY, how="outer", suffixes=("", "_w"), indicator=True)
        n_only_l = int((m._merge == "left_only").sum())
        w_only = _keyset(m[m._merge == "right_only"])
        b = m[m._merge == "both"]
        n_t, n_tier = int((b.t_label != b.t_label_w).sum()), int((b.tier != b.tier_w).sum())
        same_unl = w_only == unlinked
        ok &= n_only_l == 0 and same_unl and n_t == 0 and n_tier == 0
        det.append(f"H{h}: 라벨만 {n_only_l}, 창만 {len(w_only)}(= 미연결 키 {same_unl}, 미연결에만 {len(unlinked - w_only)}, "
                   f"창만에만 {len(w_only - unlinked)}), t_label 불일치 {n_t}, 층 불일치 {n_tier}")
    out.append((f"키 라벨 ⊆ 창, 라벨 없는 창 = label_linked False 키(지평 4개, t_label·층 일치)({ds})", ok, "; ".join(det)))
    return out


def peaks_index_check(W, offsets):
    """peaks_row 고유·범위·전체 덮음. 출력: (ok, 상세)."""
    r = W.peaks_row.to_numpy(int)
    n = len(offsets) - 1
    ok = len(np.unique(r)) == len(r) and r.min() == 0 and r.max() == n - 1 and len(r) == n and bool((np.diff(offsets) >= 0).all())
    return ok, f"창 {len(r)}, 피크 행 {n}, 고유 {len(np.unique(r))}"


def split_file_checks(W):
    """splits.csv·folds.csv = 창 환자. 출력: 행 목록."""
    out = []
    for ds in DS_LIST:
        S = pd.read_csv(MN.FROZEN / ds / "splits.csv", dtype={"patient": str})
        F = pd.read_csv(MN.FROZEN / ds / "folds.csv", dtype={"patient": str})
        wp = set(W.loc[W.dataset == ds, "patient"])
        ok = set(S.patient) == wp and not S.patient.duplicated().any()
        det = f"splits 환자 {len(S)}, 창 환자 {len(wp)}"
        if ds == "physiocgm":
            ok &= (S.role == "loso_main").all() and sorted(S.loso_fold) == list(range(1, len(S) + 1))
            fm = dict(zip(S.loso_fold, S.patient))
            bad = 0
            for f, g in F.groupby("fold"):
                ev = g.loc[g.part == "eval", "patient"].tolist()
                tr = set(g.loc[g.part == "train", "patient"])
                bad += int(ev != [fm.get(f)] or tr != wp - set(ev) or len(g) != len(wp))
            ok &= bad == 0 and F.fold.nunique() == len(S)
            det += f", folds {F.fold.nunique()}, 불일치 폴드 {bad}"
        else:
            # D1NAMO는 외부 탐색 평가 전용이라 LOSO 폴드 번호가 없어야 한다(folds.csv 행 수는 기록만)
            ok &= bool((S.role == "external_aux").all() and (S.loso_fold == -1).all())
            det += f", role {S.role.unique().tolist()}, folds 행 {len(F)}"
        out.append((f"분할 파일 = 창 환자({ds})", bool(ok), det))
    return out


def mask_split_checks(D, analysis, H):
    """적합 없이 모든 외부 폴드의 마스크 검사(평가 ∉ 학습, 학습 = 평가 아닌 적합 가능 행, ext는 D1NAMO ∉ 학습). 출력: (ok, 상세)."""
    bad = []
    P = D.patient.to_numpy(object)
    folds = MN.outer_folds(D, analysis)
    for f in folds:
        tr, te, tb = MN.fold_masks(D, analysis, f)
        trp, tep = set(P[tr]), set(P[te | tb])
        if analysis == "ext":
            exp_tr = D.fit_ok.to_numpy() & (D.dataset == "physiocgm").to_numpy()
            ok = not (trp & tep) and bool((D.dataset.to_numpy()[tr] == "physiocgm").all()) and bool(np.array_equal(tr, exp_tr))
        else:
            exp_tr = D.fit_ok.to_numpy() & (P != f)
            ok = tep == {f} and f not in trp and bool(np.array_equal(tr, exp_tr)) and not (tr & (te | tb)).any()
        if not ok:
            bad.append(f)
    ok_all = len(folds) == 10 if analysis != "ext" else folds == ["ext"]
    return ok_all and not bad, f"{analysis} H{H}: 폴드 {len(folds)}, 위반 {bad}"


# ============================================================ 연결 판정·E4 고장 주입
def chain_row(e2_ok, e3, e4):
    """E2·E3·E4 연결 판정. 저장 피크 < t(E2) & 원본 재검출 = 저장 피크(E3b) & 미래 ECG 교란 후 동일(E3c)
    & 저장 피크 재계산 = 저장 특징(E4) & t에서 잘라도 동일(E4). 출력: dict."""
    r = dict(e2_ok=bool(e2_ok), e3_redetect_same=bool(e3["redetect_same"]), e3_future_same=bool(e3["future_same"]),
             e4_recompute_same=bool(e4["recompute_same"]), e4_trunc_same=bool(e4["trunc_same"]))
    r["chain_ok"] = all(r.values())
    return r


def inject_future_peak(pk, ctx_n):
    """t 이후 피크 1개 추가(위치 = max(마지막 피크 + 200, 창 끝 + 10샘플)). 출력: (피크 배열, 주입 위치, t 이후 여부)."""
    pk = np.asarray(pk, "int64")
    t_idx = ctx_n + WIN_N
    pos = max(int(pk.max()) + FAULT_PEAK_GAP if len(pk) else 0, t_idx + FAULT_PEAK_AFTER_T)
    return np.append(pk, pos), pos, pos >= t_idx


def e4_fault(pk, ctx_n):
    """E4 고장 주입 판정: 주입 피크가 t 이후 & 자르기에서 1개 제거 & 특징 차이 > 0이면 검출. 출력: dict."""
    pk_bad, pos, after = inject_future_peak(pk, ctx_n)
    r = L.e4_truncation(pk_bad, ctx_n)
    return dict(inject_pos=pos, inject_after_t=bool(after), n_cut=r["n_cut"], n_feature_diff=r["n_feature_diff"],
                detected=bool(after and r["n_cut"] == 1 and r["n_feature_diff"] > 0))


def valid_rr_median(pk, ctx_n):
    """창 안에서 끝나는 RR 중 허용 범위(ecg_quality_pilot PILOT_RR_MIN·MAX_MS) 안 RR의 중앙값(샘플). 없으면 None."""
    Q = L._mods()[0]
    pk = np.asarray(pk, "int64")
    if len(pk) < 2:
        return None
    rr = np.diff(pk)
    ms = rr * 1000 / FS
    m = (pk[1:] >= ctx_n) & (ms >= Q.PILOT_RR_MIN_MS) & (ms <= Q.PILOT_RR_MAX_MS)
    return int(round(float(np.median(rr[m])))) if m.any() else None


def inject_future_pair(pk, ctx_n):
    """t 이후 피크 2개 추가(v98). 간격 d = 창 유효 RR 중앙값, p1 = max(마지막 피크 + d, 창 끝 + 10샘플), p2 = p1 + d.
    출력: dict(피크 배열, p1, p2, d, 두 피크 t 이후 여부, 주입 RR(p2 - p1)이 허용 범위인지). d가 없으면 None."""
    Q = L._mods()[0]
    pk = np.asarray(pk, "int64")
    d = valid_rr_median(pk, ctx_n)
    if d is None:
        return None
    t_idx = ctx_n + WIN_N
    p1 = max(int(pk.max()) + d, t_idx + FAULT_PEAK_AFTER_T)
    p2 = p1 + d
    rr_ms = d * 1000 / FS
    return dict(peaks=np.append(pk, [p1, p2]), p1=p1, p2=p2, d=d, rr_ms=rr_ms, both_after_t=bool(p1 >= t_idx and p2 >= t_idx),
                rr_in_range=bool(Q.PILOT_RR_MIN_MS <= rr_ms <= Q.PILOT_RR_MAX_MS))


def e2_future_detect(pk_bad, ctx_n, n_peaks_orig, context_s):
    """E2 경로로 미래 피크 존재 검출(특징 계산과 무관). 출력: dict(t 이후 피크 수, 검출)."""
    W1 = pd.DataFrame(dict(peaks_row=[0], context_s_now=[context_s], n_peaks_nk=[int(n_peaks_orig)]))
    r = L.e2_peaks(W1, np.asarray(pk_bad, "int64"), np.array([0, len(pk_bad)]))
    return dict(n_after_t=int((np.asarray(pk_bad) >= ctx_n + WIN_N).sum()), e2_flag_future=r["n_peak_after_t"] > 0, e2_ok=r["ok"])


def e4_pair_row(pk, ctx_n, n_peaks_orig, context_s):
    """창 하나의 단일·쌍 주입 비교. E2(미래 피크 존재)와 E4(특징 변화)를 따로 판정. 출력: dict."""
    one = e4_fault(pk, ctx_n)
    pk1, _, _ = inject_future_peak(pk, ctx_n)
    e2_1 = e2_future_detect(pk1, ctx_n, n_peaks_orig, context_s)
    pr = inject_future_pair(pk, ctx_n)
    r = dict(single_inject_pos=one["inject_pos"], single_e2_detected=e2_1["e2_flag_future"], single_e4_feature_diff=one["n_feature_diff"],
             single_e4_detected=one["detected"])
    if pr is None:
        return dict(r, pair_ok_setup=False, pair_e2_detected=False, pair_e4_detected=False, pair_note="유효 RR 없음")
    tr = L.e4_truncation(pr["peaks"], ctx_n)
    e2_2 = e2_future_detect(pr["peaks"], ctx_n, n_peaks_orig, context_s)
    setup = pr["both_after_t"] and pr["rr_in_range"]
    return dict(r, pair_p1=pr["p1"], pair_p2=pr["p2"], t_index=ctx_n + WIN_N, pair_d=pr["d"], pair_rr_ms=pr["rr_ms"],
                pair_both_after_t=pr["both_after_t"], pair_rr_in_range=pr["rr_in_range"], pair_ok_setup=setup,
                pair_e2_n_after_t=e2_2["n_after_t"], pair_e2_detected=e2_2["e2_flag_future"], pair_e4_n_cut=tr["n_cut"],
                pair_e4_feature_diff=tr["n_feature_diff"], pair_e4_detected=bool(setup and tr["n_cut"] == 2 and tr["n_feature_diff"] > 0),
                pair_note="")


def run_e4pair(args):
    """E4 쌍 주입 재검사(v98). v97 표본 목록(sample_windows.csv)과 동결 피크·windows만 읽는다(원본 ECG 재처리 없음).
    출력: results/v2/model_leakage_e4pair_<tag>/(checks.csv, e4pair_windows.csv, hashes_before/after.csv, run_info.json)."""
    out = MN.RES / f"model_leakage_e4pair_{args.tag}"
    src_dir = MN.RES / f"model_leakage_{args.source}"
    if out.exists():
        raise SystemExit(f"[!] 출력 폴더가 이미 있음: {out}")
    if not (src_dir / "sample_windows.csv").exists():
        raise SystemExit(f"[!] 표본 목록 없음: {src_dir}")
    out.mkdir(parents=True)
    T0 = time.perf_counter()
    log = CheckLog()
    dirs = HASH_DIRS + [src_dir]
    snap0 = guarded(log, "해시 실행 전", snapshot, dirs, HASH_FILES, HASH_CODE_GLOB)
    rows = []
    try:
        W = read_windows()
        z = np.load(MN.FROZEN / "peaks_nk.npz")
        peaks, offsets = z["peaks"], z["offsets"]
        S = pd.read_csv(src_dir / "sample_windows.csv", dtype=STR_DT)
        M = S[MN.KEY + ["reasons"]].merge(W[MN.KEY + ["peaks_row", "context_s_now", "n_peaks_nk"]], on=MN.KEY, how="left",
                                          validate="one_to_one", indicator=True)
        log.ck("표본 목록 = v97 표본 91창, 창 표와 1:1", len(M) == len(S) and (M._merge == "both").all(), f"{int((M._merge == 'both').sum())}/{len(S)}")
        for _, w in M[M._merge == "both"].iterrows():
            try:
                pk = peaks[offsets[int(w.peaks_row)]:offsets[int(w.peaks_row) + 1]].astype("int64")
                ctx_n = int(round(w.context_s_now * FS))
                rows.append(dict({k: w[k] for k in MN.KEY + ["reasons"]}, last_peak_gap_ms=(ctx_n + WIN_N - int(pk.max())) * 1000 / FS,
                                 **e4_pair_row(pk, ctx_n, w.n_peaks_nk, w.context_s_now)))
            except Exception as e:  # 창 하나 실패해도 계속
                log.err(f"E4 쌍 주입 창({w.dataset} {w.patient} {w.session} win {w.win})", e)
        R = pd.DataFrame(rows)
        n = len(R)
        if n:
            log.ck("쌍 주입 준비: 두 피크 모두 t 이후", R.pair_both_after_t.fillna(False).all(), f"{int(R.pair_both_after_t.fillna(False).sum())}/{n}")
            log.ck("쌍 주입 준비: 주입 RR(p2 - p1) 허용 범위 300~2000 ms", R.pair_rr_in_range.fillna(False).all(),
                   f"{int(R.pair_rr_in_range.fillna(False).sum())}/{n}, RR {R.pair_rr_ms.min():.0f}~{R.pair_rr_ms.max():.0f} ms")
            log.ck("E2 미래 피크 존재 검출(쌍 주입, 특징과 무관)", R.pair_e2_detected.all(), f"{int(R.pair_e2_detected.sum())}/{n}")
            log.ck("E4 특징 변화 검출(쌍 주입: 2개 잘림 & 특징 차이 > 0)", R.pair_e4_detected.all(),
                   f"{int(R.pair_e4_detected.sum())}/{n}, 특징 차이 열 최소 {int(R.pair_e4_feature_diff.min())}")
            log.ck("참고 재현: E2 미래 피크 존재 검출(단일 주입)", R.single_e2_detected.all(), f"{int(R.single_e2_detected.sum())}/{n}")
            log.ck("참고 재현: E4 특징 변화(단일 주입) = v97 결과와 같음",
                   True, f"{int(R.single_e4_detected.sum())}/{n}(v97 87/91, 판정 아님·기록)")
            v97 = pd.read_csv(src_dir / "e4_windows.csv", dtype=STR_DT)
            mm = R.merge(v97[["dataset", "patient", "session", "win", "fault_detected", "fault_n_feature_diff"]],
                         on=["dataset", "patient", "session", "win"], how="left")
            log.ck("단일 주입 재계산 = v97 e4_windows(검출·특징 차이 수)", (mm.single_e4_detected == mm.fault_detected).all()
                   and (mm.single_e4_feature_diff == mm.fault_n_feature_diff).all(), f"창 {len(mm)}")
            R.to_csv(out / "e4pair_windows.csv", index=False, encoding="utf-8")
    finally:
        snap1 = guarded(log, "해시 실행 후", snapshot, dirs, HASH_FILES, HASH_CODE_GLOB)
        if snap0 is not None and snap1 is not None:
            c = compare_snapshots(snap0, snap1)
            log.ck("해시 공식 산출물·v97 결과·참조 표·코드 실행 전후 동일", c["ok"], {k: v for k, v in c.items() if k != "ok"})
            snap0.to_csv(out / "hashes_before.csv", index=False, encoding="utf-8")
            snap1.to_csv(out / "hashes_after.csv", index=False, encoding="utf-8")
        C = pd.DataFrame(log.rows)
        C.to_csv(out / "checks.csv", index=False, encoding="utf-8")
        cnt = log.counts()
        info = dict(all_ok=bool(len(C) and C.ok.all()), counts=cnt, source=str(src_dir), wall_s=time.perf_counter() - T0,
                    rule="p1 = max(마지막 피크 + d, 창 끝 + 10샘플), p2 = p1 + d, d = 창 안 허용 범위 RR 중앙값",
                    script_sha256=sha256_file(Path(__file__)), versions=MN.versions())
        (out / "run_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"E4 쌍 주입 재검사 pass {cnt['pass']} / fail {cnt['fail']} / error {cnt['error']} / not_run {cnt['not_run']}, "
              f"{time.perf_counter() - T0:.0f}초 -> {out}")
    return info["all_ok"]


# ============================================================ 고장 주입(실제 자료 사본)
def fault_e1(W):
    Wb = W.head(50).copy()
    Wb.iloc[0, Wb.columns.get_loc("t_label")] = str(pd.Timestamp(Wb.iloc[0].t_label) + pd.Timedelta(minutes=5))
    return not L.e1_window_end(Wb)["ok"]


def fault_e2(W, peaks, offsets):
    """실제 창 1개의 피크에 t 이후 피크 1개 추가·맥락 25초 사본. 출력: (미래 피크 검출, 맥락 검출)."""
    w = W.iloc[0]
    pk = peaks[offsets[int(w.peaks_row)]:offsets[int(w.peaks_row) + 1]].astype("int64")
    ctx_n = int(round(w.context_s_now * FS))
    pk2 = np.append(pk, ctx_n + WIN_N + 10)
    W1 = pd.DataFrame(dict(peaks_row=[0], context_s_now=[w.context_s_now], n_peaks_nk=[int((pk2 >= ctx_n).sum())]))
    r = L.e2_peaks(W1, pk2, np.array([0, len(pk2)]))
    W0 = pd.DataFrame(dict(peaks_row=[0], context_s_now=[25.0], n_peaks_nk=[int(w.n_peaks_nk)]))
    r2 = L.e2_peaks(W0, pk, np.array([0, len(pk)]))
    return (not r["ok"] and r["n_peak_after_t"] == 1), not r2["ok"]


def fault_keys(T, H):
    """F1 행 중복·F2 행 누락 사본으로 결합하면 오류가 나는지. 출력: (중복 검출, 누락 검출)."""
    def raises(Tb):
        try:
            MN.assemble(Tb, H, ("A", "B"))
        except Exception:
            return True
        return False
    Td = dict(T, F1=pd.concat([T["F1"], T["F1"].head(1)], ignore_index=True))
    Tm = dict(T, F2=T["F2"].iloc[1:].reset_index(drop=True))
    return raises(Td), raises(Tm)


# ============================================================ 실제 자료 실행
class Timer:
    def __init__(self):
        self.rows, self.t = [], time.perf_counter()

    def lap(self, name, **kw):
        now = time.perf_counter()
        self.rows.append(dict(step=name, seconds=round(now - self.t, 2), **kw))
        print(f"  [시간] {name}: {now - self.t:.1f}초")
        self.t = now


def need(st, *keys):
    miss = [k for k in keys if st.get(k) is None]
    if miss:
        raise NotRun(f"앞 단계 자료 없음: {miss}")
    return [st[k] for k in keys]


def step_load(st, log):
    st["mods"] = L._mods()
    st["W"] = read_windows()
    z = np.load(MN.FROZEN / "peaks_nk.npz")
    st["peaks"], st["offsets"] = z["peaks"], z["offsets"]
    st["sets"] = MN.load_feature_sets()


def step_e1e2(st, log):
    W, peaks, offsets = need(st, "W", "peaks", "offsets")
    ok_pi, det_pi = peaks_index_check(W, offsets)
    log.ck("키 peaks_row 고유·범위·전체 덮음(전 창)", ok_pi, det_pi)
    for ds in DS_LIST:
        Wd = W[W.dataset == ds]
        r1 = L.e1_window_end(Wd)
        log.ck(f"E1 창 끝 = 예측 시점(전 창 {ds})", r1["ok"], r1)
        r2 = L.e2_peaks(Wd, peaks, offsets)
        log.ck(f"E2 저장 피크 < t·맥락 <= 20초·피크 수(전 창 {ds})", r2["ok"], r2)
    log.ck("E1 고장 주입(실제 창 라벨 시각 +5분) 검출", fault_e1(W))
    f2a, f2b = fault_e2(W, peaks, offsets)
    log.ck("E2 고장 주입(실제 창에 t 이후 피크 1개) 검출", f2a)
    log.ck("E2 고장 주입(실제 창 맥락 25초) 검출", f2b)


def step_keys(st, log):
    W, sets = need(st, "W", "sets")
    st["Ftab"] = {}
    for ds in DS_LIST:
        # 특징 표는 여기서 1번만 읽고 E4 저장 특징 비교에도 쓴다(I/O 절약)
        F0 = pd.read_csv(MN.FROZEN / ds / "features_F0.csv.gz", dtype=STR_DT)
        F1 = pd.read_csv(MN.F1_DIR / ds / "features_F1.csv.gz", dtype=STR_DT)
        F2 = pd.read_csv(MN.F2_DIR / ds / "features_F2.csv.gz", dtype=STR_DT)
        st["Ftab"][ds] = (F0, F1, F2)
        Lk = pd.read_csv(MN.FROZEN / ds / "labels.csv.gz", usecols=MN.KEY + ["horizon", "t_label", "tier"], dtype=STR_DT)
        for name, ok, det in key_checks(W, ds, F0, F1, F2, Lk):
            log.ck(name, ok, det)
        ok5s, extra = L.e5_schema(F0.columns, F1.columns, F2.columns)
        log.ck(f"E5 특징 파일 열 = 정해진 이름({ds})", ok5s, extra)
        log.ck(f"E5 고장 주입(환자 정규화 열 추가) 검출({ds})", not L.e5_schema(F0.columns, list(F1.columns) + ["NK_RMSSD_patz"], F2.columns)[0])
    ok5, sig = L.e5_signatures()
    log.ck("E5 특징 함수 입력 = (피크, 맥락 샘플 수[, 보간률])", ok5, sig)
    for name, ok, det in split_file_checks(W):
        log.ck(name, ok, det)
    for k, c in sets.items():
        r6 = L.e6_columns(c, c)
        log.ck(f"E6 입력 열 = 승인 목록·금지 이름 없음({k})", r6["ok"], r6)
    log.ck("E6 고장 주입(y 열) 검출", not L.e6_columns(sets["M1"] + ["y"], sets["M1"] + ["y"])["ok"])
    log.ck("E6 고장 주입(cgm 열) 검출", not L.e6_columns(sets["M0"] + ["cgm_value"], sets["M0"] + ["cgm_value"])["ok"])
    log.ck("E6 고장 주입(승인 목록과 다른 열) 검출", not L.e6_columns(sets["M1"][:-1] + ["NK_SD1"], sets["M1"])["ok"])


def step_model_rows(st, log):
    W, sets = need(st, "W", "sets")
    cache, Ds = {}, {}
    for an in MN.ANALYSES:
        for h in MN.HORIZONS:
            try:
                D, info = MN.build_analysis(an, h, sets["C84"], cache=cache)
            except Exception as e:  # 결합 오류는 숨기지 않고 실패로 기록하고 다음 조합으로
                log.ck(f"키 결합 1:1·t_label·t_end 일치({an} H{h})", False, f"{type(e).__name__}: {e}")
                log.skip(f"E1 모델 행 t = 창 끝({an} H{h})", "결합 실패")
                log.skip(f"E8 분할 마스크(적합 없음, 전 폴드 {an} H{h})", "결합 실패")
                continue
            infos = list(info.values()) if an == "ext" else [info]
            ok_t = all(i["t_label_ne_window"] == 0 and i["t_end_ne_label"] == 0 for i in infos)
            ok_id = True
            if an == "ext":
                dp = set(D.loc[D.dataset == "d1namo", "patient"])
                # 모델 행의 D1NAMO 환자 ID가 창 표 ID(문자열 '<숫자 ID>' 등)의 부분집합이고 앞자리 0이 보존됐는지
                ok_id = dp <= set(W.loc[W.dataset == "d1namo", "patient"]) and all(isinstance(p, str) and len(p) == 3 and p.isdigit() for p in dp)
            log.ck(f"키 결합 1:1·t_label·t_end 일치({an} H{h})", ok_t and ok_id, dict(info=info, d1namo_ids_str=ok_id))
            log.ck(f"E1 모델 행 t = 창 끝({an} H{h})", L.e1_window_end(W.iloc[:0], D)["ok"], f"행 {len(D)}")
            okm, detm = mask_split_checks(D, an, h)
            log.ck(f"E8 분할 마스크(적합 없음, 전 폴드 {an} H{h})", okm, detm)
            Ds[(an, h)] = D
    st["Ds"], st["tables"] = Ds, cache
    if "physiocgm" in cache:
        fk1, fk2 = fault_keys(cache["physiocgm"], 30)
        log.ck("키 고장 주입(F1 행 중복) 결합 오류 검출", fk1)
        log.ck("키 고장 주입(F2 행 누락) 결합 오류 검출", fk2)
    else:
        log.skip("키 고장 주입(F1 중복·F2 누락)", "PhysioCGM 표 없음")


def step_e3_static(st, log):
    ok3a, s3 = L.e3_static()
    log.ck("E3(a) 정적: 자르기 끝 = 창 끝·오른쪽 열림·정제는 조각에만", ok3a, [(r["source"], r["lines"]) for r in s3])
    src = {"hrv_features": L.SRC_HF.read_text(encoding="utf-8"), "ecg_quality_pilot": L.SRC_Q.read_text(encoding="utf-8")}
    log.ck("E3(a) 고장 주입(자르기 끝 + 10초) 검출",
           not L.e3_static({k: v.replace("w1.value, mono)", "w1.value + 10**10, mono)") for k, v in src.items()})[0])


def one_window(t, v, sess, w, pk_f, stored):
    """표본 창 하나의 E3(b)(c)(d)·E4·연결·공백 정보. 출력: (e3, e4, chain, gap) dict."""
    w0, te = pd.Timestamp(w.t_start).value, pd.Timestamp(w.t_end).value
    ctx_n = int(round(w.context_s_now * FS))
    gi = raw_gap_info(t, w0, sess["first"].value, te)
    ok_c, rr, base = L.e3_future(t, v, w0, te, sess["first"].value)
    ok_d, _, _ = L.e3_future(t, v, w0, te, sess["first"].value, end_offset_ns=L.FAULT_END_OFFSET_NS, kinds=("noise",))
    key = dict(dataset=w.dataset, patient=w.patient, session=w.session, win=int(w.win))
    e3 = dict(key, tier=w.tier, reasons=w.reasons, redetect_same=bool(np.array_equal(base["peaks"], pk_f)),
              ctx_n_same=base["ctx_n"] == ctx_n, future_same=ok_c, fault_detected=not ok_d, n_future_samples=gi["n_future_samples"],
              kinds=json.dumps([{k: r[k] for k in ("kind", "same", "n_quality_diff", "n_feature_diff")} for r in rr], default=str))
    rt = L.e4_truncation(pk_f, ctx_n)
    rc = L.e4_recompute(pk_f, ctx_n, stored)
    fz = e4_fault(pk_f, ctx_n)
    e4 = dict(key, tier=w.tier, reasons=w.reasons, trunc_same=rt["ok"], recompute_same=rc["ok"], n_stored=len(stored),
              recompute_max_rel=rc["max_rel"], recompute_diff=rc["diff_cols"], fault_inject_pos=fz["inject_pos"], t_index=ctx_n + WIN_N,
              fault_inject_after_t=fz["inject_after_t"], fault_n_feature_diff=fz["n_feature_diff"], fault_detected=fz["detected"])
    e2w = L.e2_peaks(pd.DataFrame([dict(peaks_row=0, context_s_now=w.context_s_now, n_peaks_nk=w.n_peaks_nk)]), pk_f,
                     np.array([0, len(pk_f)]))["ok"]
    return e3, e4, dict(key, reasons=w.reasons, **chain_row(e2w, e3, e4)), dict(key, **gi)


def step_sample_ecg(st, log, pts):
    W, peaks, offsets, Ftab, mods = need(st, "W", "peaks", "offsets", "Ftab", "mods")
    Q, HF = mods[0], mods[1]
    st["full_plan"] = select_sample(W, MN.SEED, None)
    S = select_sample(W, MN.SEED, pts) if pts else st["full_plan"]
    st["S"] = S
    m0cols = {f"M0_{f}" for f in HF.FEATS}
    src = SessionSource(Q.load_sessions, Q.read_session_full)
    st["src"] = src
    out = st.setdefault("ecg", dict(e3=[], e4=[], chain=[], gaps=[], raws=[], times=[]))
    idx = {ds: [T.set_index(MN.KEY) for T in Ftab[ds]] for ds in DS_LIST}
    for (ds, p, ses), g in S.groupby(["dataset", "patient", "session"], sort=True):
        ts0 = time.perf_counter()
        try:
            sess = src.session(ds, p, ses)
            st0 = raw_stat(sess["path"])
            bad_t = []
            t, v = src.read(sess["path"], bad_t)
        except Exception as e:  # 세션 하나 실패해도 다음 세션 계속(실패 기록)
            log.err(f"E3 원본 세션 읽기({ds} {p} {ses})", e)
            continue
        t_read = time.perf_counter() - ts0
        for _, w in g.iterrows():
            try:
                pk_f = peaks[offsets[int(w.peaks_row)]:offsets[int(w.peaks_row) + 1]].astype("int64")
                stored = {}
                for T in idx[ds]:
                    rec = T.loc[(w.dataset, w.patient, w.session, w.record, int(w.win))]
                    stored.update({c: rec[c] for c in T.columns if c in m0cols or c.startswith("NK_")})
                e3, e4, ch, gi = one_window(t, v, sess, w, pk_f, stored)
                out["e3"].append(e3)
                out["e4"].append(e4)
                out["chain"].append(ch)
                out["gaps"].append(gi)
            except Exception as e:  # 창 하나 실패해도 다음 창 계속
                log.err(f"E3·E4 표본 창({ds} {p} {ses} win {w.win})", e)
        out["raws"].append(dict(dataset=ds, patient=p, session=ses, path=str(sess["path"]), n_samples=len(t), n_bad_time_rows=len(bad_t),
                                read_s=round(t_read, 2), **{f"{k}_before": x for k, x in st0.items()}))
        out["times"].append(dict(dataset=ds, patient=p, session=ses, n_win=len(g), read_s=t_read, total_s=time.perf_counter() - ts0,
                                 ecg_bytes=st0["size"]))
        print(f"  세션 {ds} {p} {ses}: 창 {len(g)}, 읽기 {t_read:.1f}초, 합계 {time.perf_counter() - ts0:.1f}초")
        del t, v
    E3, E4, CH = pd.DataFrame(out["e3"]), pd.DataFrame(out["e4"]), pd.DataFrame(out["chain"])
    n, n_plan = len(E3), len(S)
    log.ck("표본 창 처리 완료(계획 = 처리)", n == n_plan, f"{n}/{n_plan}")
    if n == 0:
        raise NotRun("처리된 표본 창 없음")
    log.ck("E3(b) 원본 재검출 피크 = 동결 peaks_nk(표본)", E3.redetect_same.all() and E3.ctx_n_same.all(), f"{int(E3.redetect_same.sum())}/{n}")
    log.ck("E3(c) t 이후 교란(0·잡음·상수) -> 피크·품질·특징 동일(표본)", E3.future_same.all(), f"{int(E3.future_same.sum())}/{n}")
    log.ck("E3(d) 고장 주입(자르기 끝 + 10초) 검출(표본)", E3.fault_detected.all(), f"{int(E3.fault_detected.sum())}/{n}")
    log.ck("E4 피크를 t에서 잘라도 특징 동일(표본)", E4.trunc_same.all(), f"{int(E4.trunc_same.sum())}/{n}")
    log.ck("E4 동결 피크 재계산 = 저장 특징(표본)", E4.recompute_same.all(),
           f"{int(E4.recompute_same.sum())}/{n}, 최대 상대 {E4.recompute_max_rel.max():.2e}, 비교 열 {int(E4.n_stored.min())}~{int(E4.n_stored.max())}")
    log.ck("E4 고장 주입 피크가 t 이후(표본)", E4.fault_inject_after_t.all(),
           f"{int(E4.fault_inject_after_t.sum())}/{n}, 위치 - t 최소 {int((E4.fault_inject_pos - E4.t_index).min())}샘플")
    log.ck("E4 고장 주입(t 이후 피크 추가) 검출(표본)", E4.fault_detected.all(),
           f"{int(E4.fault_detected.sum())}/{n}, 특징 차이 열 최소 {int(E4.fault_n_feature_diff.min())}")
    log.ck("E2·E3·E4 연결(E2·재검출·미래 교란 동일·재계산·자르기 모두 통과)(표본)", CH.chain_ok.all(), f"{int(CH.chain_ok.sum())}/{n}")
    nz = int((E3.n_future_samples == 0).sum())
    log.ck("E3(c) 표본 중 t 이후 샘플이 있는 창(교란이 실제로 일어남)", nz < n, f"t 이후 샘플 0인 창 {nz}/{n}")
    nr = pd.Series(src.reads)
    log.ck("I/O 원본 ECG 세션당 1번만 읽음", len(nr) > 0 and (nr == 1).all(), f"세션 {len(nr)}, 최대 읽기 {int(nr.max()) if len(nr) else 0}회, "
           f"세션 표 읽기 {len(src.tables)}회(환자당 1)")


def step_e7(st, log, pts):
    Ds, sets = need(st, "Ds", "sets")
    D30 = Ds.get(("A", 30))
    if D30 is None:
        raise NotRun("A H30 모델 행 없음")
    ft = st.setdefault("fold_times", [])
    for f in (pts or MN.outer_folds(D30, "A")):
        ta = time.perf_counter()
        r7 = guarded(log, f"E7 예측 독립성(A H30 M1 lr_fixed {f})", L.e7_independence, D30, sets["M1"], "A", "lr_fixed", f)
        if r7 is not None:
            ft.append(dict(kind="E7_lr_fixed", fold=f, seconds=time.perf_counter() - ta))
            log.ck(f"E7 예측 독립성(A H30 M1 lr_fixed {f})", r7["ok"], r7)
    ta = time.perf_counter()
    r7 = guarded(log, "E7 예측 독립성(A H30 M1 lgbm <환자ID>, trial 2)", L.e7_independence, D30, sets["M1"], "A", "lgbm", _pid("P03"), n_trials=2)
    if r7 is not None:
        ft.append(dict(kind="E7_lgbm_2trial", fold=_pid("P03"), seconds=time.perf_counter() - ta))
        log.ck("E7 예측 독립성(A H30 M1 lgbm <환자ID>, trial 2)", r7["ok"], r7)
    for leak in ("train_includes_test", "threshold_from_test"):
        ta = time.perf_counter()
        r7 = guarded(log, f"E7 고장 주입({leak}, 실제 자료 <환자ID>) 검출", L.e7_independence, D30, sets["M1"], "A", "lr_fixed", _pid("P03"), leak=leak)
        if r7 is not None:
            ft.append(dict(kind="E7_fault", fold=leak, seconds=time.perf_counter() - ta))
            log.ck(f"E7 고장 주입({leak}, 실제 자료 <환자ID>) 검출", not r7["ok"], r7)


def step_e8(st, log, pts):
    Ds, sets = need(st, "Ds", "sets")
    ft = st.setdefault("fold_times", [])
    for h in MN.HORIZONS:
        D = Ds.get(("A", h))
        if D is None:
            log.skip(f"E8 분할 무결성(A H{h} M0 lr_fixed)", "A 모델 행 없음")
            continue
        for f in (pts or MN.outer_folds(D, "A")):
            ta = time.perf_counter()
            res = guarded(log, f"E8 분할 무결성(A H{h} M0 lr_fixed {f})", MN.run_fold, D, sets["M0"], "A", "lr_fixed", f)
            if res is not None:
                ft.append(dict(kind="E8_lr_fixed", fold=f"{f}_H{h}", seconds=time.perf_counter() - ta))
                r8 = L.e8_integrity(res["info"], "A")
                log.ck(f"E8 분할 무결성(A H{h} M0 lr_fixed {f})", r8["ok"], r8)
    D30 = Ds.get(("A", 30))
    for leak, key in (("prep_fit_all", "prep_fit_eq_train"), ("test_in_inner", "test_not_in_inner"), ("train_includes_test", "test_not_in_train")):
        name = f"E8 고장 주입({leak}, 실제 자료 <환자ID>) 검출"
        if D30 is None:
            log.skip(name, "A H30 모델 행 없음")
            continue
        res = guarded(log, name, MN.run_fold, D30, sets["M0"], "A", "lr_fixed", _pid("P03"), leak=leak)
        if res is not None:
            r8 = L.e8_integrity(res["info"], "A")
            log.ck(name, not r8["ok"] and not r8[key], r8)
    ie = None
    for h in ((30,) if pts else MN.HORIZONS):
        name = f"E8 분할 무결성(ext H{h} M0 lr_fixed)"
        De = Ds.get(("ext", h))
        if De is None:
            log.skip(name, "ext 결합 실패로 모델 행 없음")
            continue
        ta = time.perf_counter()
        res = guarded(log, name, MN.run_fold, De, sets["M0"], "ext", "lr_fixed", "ext")
        if res is not None:
            ft.append(dict(kind="E8_ext", fold=f"ext_H{h}", seconds=time.perf_counter() - ta))
            ie = res["info"]
            r8 = L.e8_integrity(ie, "ext")
            log.ck(name, r8["ok"], dict(r8, test_patients=ie["test_patients"]))
    if ie is None:
        log.skip("E8 고장 주입(ext 학습에 D1NAMO 환자) 검출", "ext 적합 결과 없음")
    else:
        d1 = sorted(filter(None, ie["test_patients"].split(",")))[0]
        ie_bad = dict(ie, train_patients=ie["train_patients"] + "," + d1, inner_patients=ie["inner_patients"] + "," + d1)
        log.ck("E8 고장 주입(ext 학습에 D1NAMO 환자) 검출", not L.e8_integrity(ie_bad, "ext")["ok"], f"주입 환자 {d1}")


def estimate_full(st, tm):
    """시험 실측으로 전체 실행 시간 추정. 출력: dict(없으면 빈 dict)."""
    ecg, ft, fp, mods = st.get("ecg"), pd.DataFrame(st.get("fold_times", [])), st.get("full_plan"), st.get("mods")
    if not ecg or not ecg["times"] or fp is None or len(ft) == 0:
        return {}
    Q = mods[0]
    ST = pd.DataFrame(ecg["times"])
    sess_tab = pd.concat([pd.read_csv(Q.SESSIONS_CSV_BY_DS[ds], dtype={"patient": str}).assign(dataset=ds) for ds in DS_LIST])
    need_ = fp.groupby(["dataset", "patient", "session"]).size().rename("n_win").reset_index()
    need_ = need_.merge(sess_tab[["dataset", "patient", "session", "ecg_gb"]], on=["dataset", "patient", "session"], how="left")
    s_per_gb = ST.read_s.sum() / max(ST.ecg_bytes.sum() / 1e9, 1e-9)
    s_per_win = (ST.total_s - ST.read_s).sum() / max(ST.n_win.sum(), 1)

    def mean(kind):
        x = ft.loc[ft.kind == kind, "seconds"]
        return float(x.mean()) if len(x) else np.nan
    fixed = sum(r["seconds"] for r in tm.rows if r["step"] not in ("sample_ecg", "E7", "E8"))
    est = dict(full_sessions=len(need_), full_windows=int(need_.n_win.sum()), full_ecg_gb=float(need_.ecg_gb.sum()), read_s_per_gb=s_per_gb,
               proc_s_per_window=s_per_win, est_ecg_s=float(need_.ecg_gb.sum() * s_per_gb + need_.n_win.sum() * s_per_win),
               est_e7_s=float(mean("E7_lr_fixed") * 10 + mean("E7_lgbm_2trial") + 2 * mean("E7_fault")),
               est_e8_s=float(mean("E8_lr_fixed") * 40 + mean("E8_ext") * 4 + 3 * mean("E8_lr_fixed")), fixed_s=fixed)
    est["est_total_min"] = (est["est_ecg_s"] + est["est_e7_s"] + est["est_e8_s"] + est["fixed_s"]) / 60
    return est


def run(args):
    out = MN.RES / f"model_leakage_{args.tag}"
    if out.exists():
        raise SystemExit(f"[!] 출력 폴더가 이미 있음: {out}")
    out.mkdir(parents=True)   # 시작 때 만들어 중단·예외 때도 결과를 남긴다
    pts = args.patients.split(",") if args.patients else None
    T0 = time.perf_counter()
    tm, log, st = Timer(), CheckLog(), {}
    snap0 = guarded(log, "해시 실행 전", snapshot, HASH_DIRS, HASH_FILES, HASH_CODE_GLOB)
    if snap0 is not None:
        snap0.to_csv(out / "hashes_before.csv", index=False, encoding="utf-8")
    tm.lap("hash_before")
    try:
        for name, fn, extra in (("load", step_load, ()), ("E1_E2_full", step_e1e2, ()), ("keys_schema_full", step_keys, ()),
                                ("model_rows_full", step_model_rows, ()), ("E3_static", step_e3_static, ()),
                                ("sample_ecg", step_sample_ecg, (pts,)), ("E7", step_e7, (pts,)), ("E8", step_e8, (pts,))):
            guarded(log, f"단계 {name}", fn, st, log, *extra)
            tm.lap(name)
    finally:
        # 예외가 나도 실행 후 해시 비교·원본 파일 비교·저장은 항상 한다
        snap1 = guarded(log, "해시 실행 후", snapshot, HASH_DIRS, HASH_FILES, HASH_CODE_GLOB)
        if snap0 is not None and snap1 is not None:
            c = compare_snapshots(snap0, snap1)
            log.ck("해시 공식 산출물·참조 표·코드 실행 전후 동일", c["ok"], {k: v for k, v in c.items() if k != "ok"})
            snap1.to_csv(out / "hashes_after.csv", index=False, encoding="utf-8")
        else:
            log.skip("해시 공식 산출물·참조 표·코드 실행 전후 동일", "전 또는 후 해시 없음")
        ecg = st.get("ecg", dict(e3=[], e4=[], chain=[], gaps=[], raws=[], times=[]))
        RW = pd.DataFrame(ecg["raws"])
        if len(RW):
            aft = [raw_stat(pth) for pth in RW.path]
            RW["size_after"] = [a["size"] for a in aft]
            RW["mtime_ns_after"] = [a["mtime_ns"] for a in aft]
            RW["n_reads"] = [st["src"].reads.get(pth, 0) for pth in RW.path]
            log.ck("원본 ECG 읽은 파일 크기·수정 시각 전후 동일", bool(((RW.size_before == RW.size_after) & (RW.mtime_ns_before == RW.mtime_ns_after)).all()),
                   f"파일 {len(RW)}")
        else:
            log.skip("원본 ECG 읽은 파일 크기·수정 시각 전후 동일", "읽은 원본 없음")
        tm.lap("hash_after")
        est = guarded(log, "전체 실행 예상 계산", estimate_full, st, tm) or {}
        S = st.get("S")
        GP = pd.DataFrame(ecg["gaps"])
        if S is not None and len(GP):
            S = S.merge(GP, on=["dataset", "patient", "session", "win"], how="left")
        C = pd.DataFrame(log.rows)
        C.to_csv(out / "checks.csv", index=False, encoding="utf-8")
        for nm, df in (("sample_windows", S), ("e3_windows", pd.DataFrame(ecg["e3"])), ("e4_windows", pd.DataFrame(ecg["e4"])),
                       ("chain", pd.DataFrame(ecg["chain"])), ("raw_files", RW)):
            if df is not None:
                df.to_csv(out / f"{nm}.csv", index=False, encoding="utf-8")
        if st.get("full_plan") is not None:
            st["full_plan"].drop(columns=["t_start", "t_end"]).to_csv(out / "full_plan.csv", index=False, encoding="utf-8")
        FT = pd.DataFrame(st.get("fold_times", []))
        pd.concat([pd.DataFrame(tm.rows), FT.assign(step="fold_" + FT.kind) if len(FT) else FT], ignore_index=True).to_csv(
            out / "timing.csv", index=False, encoding="utf-8")
        cnt = log.counts()
        info = dict(all_ok=bool(len(C) and C.ok.all()), n_checks=len(C), counts=cnt, trial=bool(pts), patients=pts, seed=MN.SEED,
                    gap_rule=dict(cover_min=GAP_COVER_MIN, step_max_s=GAP_STEP_MAX_S),
                    e4_fault_rule=f"max(마지막 피크 + {FAULT_PEAK_GAP}, 창 끝 + {FAULT_PEAK_AFTER_T})", wall_s=time.perf_counter() - T0,
                    estimate_full=est, model_fits_purpose="누출 검증 전용(성능 결과로 사용하지 않음, 점수 저장 안 함)",
                    script_sha256=sha256_file(Path(__file__)), model_nested_sha256=sha256_file(Path(MN.__file__)),
                    model_leakage_sha256=sha256_file(Path(L.__file__)), versions=MN.versions())
        (out / "run_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        if est:
            print(f"  전체 실행 예상: {est['est_total_min']:.1f}분(세션 {est['full_sessions']}, 창 {est['full_windows']}, {est['full_ecg_gb']:.1f} GB)")
        print(f"누출 검사 pass {cnt['pass']} / fail {cnt['fail']} / error {cnt['error']} / not_run {cnt['not_run']}, "
              f"{time.perf_counter() - T0:.0f}초 -> {out}")
    return info["all_ok"]


# ============================================================ selftest(합성 자료만)
def synth_W():
    """합성 windows 표(2 데이터셋, 경계·공백·층·라벨 미연결 포함). 출력: DataFrame."""
    rows = []
    r = 0
    for ds, pats in (("physiocgm", ["z1s01", "z1s02"]), ("d1namo", ["901"])):
        for p in pats:
            for ses, wins in (("s1", [0, 1, 2, 3, 5, 6]), ("s2", [10, 11, 13])):
                for k, w in enumerate(wins):
                    t0 = pd.Timestamp("2022-01-01") + pd.Timedelta(minutes=5 * w)
                    rows.append(dict(dataset=ds, patient=p, session=ses + p, record="na", win=w, t_start=str(t0),
                                     t_end=str(t0 + pd.Timedelta(minutes=5)), t_label=str(t0 + pd.Timedelta(minutes=5)),
                                     tier="A" if w % 2 == 0 else "B", context_s_now=5.0 if k == 0 else 20.0,
                                     n_peaks_nk=300 + 7 * r % 50, peaks_row=r, label_linked=not (ds == "d1namo" and w in (1, 11))))
                    r += 1
    return pd.DataFrame(rows)


def _labels_from(W):
    """label_linked 창만 라벨이 있는 합성 라벨 표(지평 4개)."""
    Wl = W[W.label_linked]
    return pd.concat([Wl[MN.KEY + ["t_label", "tier"]].assign(horizon=h) for h in MN.HORIZONS], ignore_index=True)


def selftest():
    log = CheckLog()
    ck = log.ck
    # 표본
    W = synth_W()
    S = select_sample(W, 1)
    reasons = ";".join(S.reasons)
    ck("표본 S1~S6 층 모두 존재", all(s in reasons for s in ("S1_tierA", "S2_tierB", "S3_ctx_lt20", "S4_session_last", "S5_win_gap",
                                                             "S6_peaks_min", "S6_peaks_max")), reasons[:200])
    ck("표본 키 중복 없음(겹친 층은 이유 합침)", not S.duplicated(["dataset", "patient", "session", "win"]).any())
    ck("표본 결정적(같은 시드 = 같은 표본)", S.equals(select_sample(W, 1)))
    s5 = S[S.reasons.str.contains("S5")]
    ck("S5 = 세션 안 창 번호 공백 직후(세션 첫 창 아님)", len(s5) > 0 and s5.win_gap_before.all() and not s5.is_first.any()
       and set(s5.win) <= {5, 13}, s5.win.tolist())
    ck("S4 = 세션 마지막 창", S[S.reasons.str.contains("S4")].is_last.all())
    ck("S3 = 맥락 < 20초 창 전부", (S[S.reasons.str.contains("S3")].context_s_now < 20).all()
       and S.reasons.str.contains("S3").sum() == (W.context_s_now < 20).sum())
    one = select_sample(W, 1, ["z1s01"])
    keep = ("S1_tierA", "S2_tierB", "S4_session_last", "S5_win_gap")

    def sub(df, p):
        d = df[df.patient == p].copy()
        d["r"] = [";".join(x for x in s.split(";") if x in keep) for s in d.reasons]
        return d[d.r != ""][["session", "win", "r"]].reset_index(drop=True)
    ck("환자 부분 실행의 S1·S2·S4·S5 = 전체 실행의 같은 환자 표본", sub(one, "z1s01").equals(sub(S, "z1s01")))
    ck("환자 부분 실행은 그 환자만", set(one.patient) == {"z1s01"})
    # 원본 공백 분류
    fs_ns = 4_000_000
    t = np.arange(0, 1200 * FS, dtype="int64") * fs_ns
    t_gap = t[(t < 400 * 10**9) | (t >= 520 * 10**9)]
    g1 = raw_gap_info(t, 600 * 10**9, 0, 900 * 10**9)
    g2 = raw_gap_info(t_gap, 600 * 10**9, 0, 900 * 10**9)
    g3 = raw_gap_info(t, 200 * 10**9, 0, 500 * 10**9)
    ck("공백 분류: 연속 신호 = 창 번호만 공백", g1["prev5_class"] == "window_number_gap_only" and abs(g1["prev5_cover"] - 1) < 1e-9, g1)
    ck("공백 분류: 직전 5분 120초 빠짐 = 실제 측정 공백", g2["prev5_class"] == "raw_ecg_gap" and g2["prev5_max_step_s"] > 100, g2)
    ck("공백 분류: 직전 5분이 세션 시작 이전", g3["prev5_class"] == "prev5_before_session_start", g3)
    ck("t 이후 샘플 수", g1["n_future_samples"] == 300 * FS, g1["n_future_samples"])
    # 해시
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "a.csv").write_text("x\n1\n", encoding="utf-8")
        (d / "b.csv").write_text("y\n2\n", encoding="utf-8")
        s0 = snapshot([d], [])
        ck("해시 변경 없음 통과", compare_snapshots(s0, snapshot([d], []))["ok"])
        (d / "a.csv").write_text("x\n9\n", encoding="utf-8")
        c = compare_snapshots(s0, snapshot([d], []))
        ck("해시 고장 주입(내용 변경) 검출", not c["ok"] and len(c["changed"]) == 1, c)
        (d / "c.csv").write_text("z\n", encoding="utf-8")
        (d / "b.csv").unlink()
        c = compare_snapshots(s0, snapshot([d], []))
        ck("해시 고장 주입(추가·삭제) 검출", not c["ok"] and c["added"] and c["removed"], c)
    # 키(라벨 미연결 창 포함)
    for ds in DS_LIST:
        Wk = W[W.dataset == ds].reset_index(drop=True)   # key_checks는 데이터셋 하나씩 비교
        F, Lk = Wk[MN.KEY], _labels_from(Wk)
        ck(f"키 검사 정상 통과({ds}, 미연결 창 {int((~Wk.label_linked).sum())})", all(ok for _, ok, _ in key_checks(Wk, ds, F, F, F, Lk)))
    Wd = W[W.dataset == "d1namo"].reset_index(drop=True)
    F, Lk = Wd[MN.KEY], _labels_from(Wd)
    kc = lambda Wx, Lx: all(ok for _, ok, _ in key_checks(Wx, "d1namo", Wx[MN.KEY], Wx[MN.KEY], Wx[MN.KEY], Lx))  # noqa: E731
    sw = Wd.copy()   # 미연결 개수는 같고 키만 다름(win 1 -> win 2)
    sw["label_linked"] = ~sw.win.isin([2, 11])
    ck("키 고장 주입(미연결 개수 같고 키 다름) 검출", (~sw.label_linked).sum() == (~Wd.label_linked).sum() and not kc(sw, Lk))
    ck("키 고장 주입(미연결 창에 라벨 생김) 검출", not kc(Wd, _labels_from(Wd.assign(label_linked=True))))
    ck("키 고장 주입(창에 없는 라벨 키) 검출", not kc(Wd, pd.concat([Lk, Lk.head(1).assign(win=999)], ignore_index=True)))
    Wp = W[W.dataset == "physiocgm"].reset_index(drop=True)
    F, Lk = Wp[MN.KEY], _labels_from(Wp)
    ck("키 고장 주입(F1 중복) 검출", not all(ok for _, ok, _ in key_checks(Wp, "physiocgm", F, pd.concat([F, F.head(1)]), F, Lk)))
    ck("키 고장 주입(F2 누락) 검출", not all(ok for _, ok, _ in key_checks(Wp, "physiocgm", F, F, F.iloc[1:], Lk)))
    Lb = Lk.copy()
    Lb.loc[0, "t_label"] = "2099-01-01 00:00:00"
    ck("키 고장 주입(라벨 t_label 불일치) 검출", not all(ok for _, ok, _ in key_checks(Wp, "physiocgm", F, F, F, Lb)))
    ck("키 고장 주입(지평 하나 빠짐) 검출", not all(ok for _, ok, _ in key_checks(Wp, "physiocgm", F, F, F, Lk[Lk.horizon != 60])))
    offs = np.arange(len(W) + 1) * 3
    ck("peaks_row 검사 정상", peaks_index_check(W, offs)[0])
    ck("peaks_row 고장 주입(중복) 검출", not peaks_index_check(W.assign(peaks_row=W.peaks_row.where(W.index != 1, 0)), offs)[0])
    # 분할 마스크(적합 없음)
    D, cs = MN.synth_D(n_pat=10, n_win=30, seed=5, tierB=True)
    okm, detm = mask_split_checks(D, "A", 30)
    ck("분할 마스크 정상(10폴드)", okm, detm)
    orig = MN.fold_masks
    try:
        MN.fold_masks = lambda D_, a, f, leak=None: orig(D_, a, f, leak="train_includes_test")
        ck("분할 마스크 고장 주입(학습에 평가 행) 검출", not mask_split_checks(D, "A", 30)[0])
    finally:
        MN.fold_masks = orig
    De, _ = MN.synth_D(n_pat=4, n_win=20, seed=6, cols=cs, ext=True, ext_ids=("901", "902", "903"))
    ck("분할 마스크 ext 정상(D1NAMO ID '901')", mask_split_checks(De, "ext", 30)[0], mask_split_checks(De, "ext", 30)[1])
    # 연결 판정
    e3 = dict(redetect_same=True, future_same=True)
    e4 = dict(recompute_same=True, trunc_same=True)
    ck("연결 판정 정상", chain_row(True, e3, e4)["chain_ok"])
    ck("연결 판정: 미래 교란 차이 -> 실패(필수 조건)", not chain_row(True, dict(e3, future_same=False), e4)["chain_ok"])
    ck("연결 판정: 재검출 불일치 -> 실패", not chain_row(True, dict(e3, redetect_same=False), e4)["chain_ok"])
    ck("연결 판정: E2 위반 -> 실패", not chain_row(False, e3, e4)["chain_ok"])
    ck("연결 판정: 재계산 불일치 -> 실패", not chain_row(True, e3, dict(e4, recompute_same=False))["chain_ok"])
    # E4 고장 주입 위치(v95 미검출 사례 재현: 마지막 피크가 창 끝 248샘플 앞)
    ctx = 20 * FS
    pk_near = np.append(np.arange(ctx, ctx + WIN_N - 248, 200), ctx + WIN_N - 248)
    _, pos, after = inject_future_peak(pk_near, ctx)
    ck("E4 주입 위치: 마지막 피크가 창 끝 가까이여도 t 이후", after and pos == ctx + WIN_N + FAULT_PEAK_AFTER_T and pos > pk_near.max() + 200 - 1,
       f"pos {pos}, t {ctx + WIN_N}")
    _, pos2, after2 = inject_future_peak(np.array([ctx, ctx + WIN_N + 500]), ctx)
    ck("E4 주입 위치: 이미 t 이후 피크가 있으면 마지막 + 200", after2 and pos2 == ctx + WIN_N + 700)
    pk_old = np.append(pk_near, pk_near.max() + 200)
    ck("E4 기존 방식(마지막 + 200)은 이 경우 창 안에 들어감(v95 원인 재현)", pk_old.max() < ctx + WIN_N)
    # E4 쌍 주입(v98): 창 끝 직전 박동 공백 > 2초(v97 미검출 사례) 재현
    pk_reg = np.arange(ctx - 2000, ctx + WIN_N - 1250, 200)        # 마지막 피크가 t 전 1,250샘플(5초)
    one = e4_fault(pk_reg, ctx)
    ck("단일 주입: 긴 공백 창에서 특징 변화 없음(v97 한계 재현)", one["inject_after_t"] and one["n_feature_diff"] == 0, one)
    pr = inject_future_pair(pk_reg, ctx)
    ck("쌍 주입: 두 피크 t 이후·간격 = 유효 RR 중앙값(200샘플 = 800 ms)·허용 범위", pr["both_after_t"] and pr["d"] == 200 and pr["rr_in_range"]
       and pr["p1"] == ctx + WIN_N + FAULT_PEAK_AFTER_T and pr["p2"] == pr["p1"] + 200, {k: pr[k] for k in ("p1", "p2", "d", "rr_ms")})
    rw = e4_pair_row(pk_reg, ctx, int((pk_reg >= ctx).sum()), 20.0)
    ck("쌍 주입: E4 특징 변화 검출·E2 미래 피크 검출(따로 판정)", rw["pair_e4_detected"] and rw["pair_e2_detected"] and rw["single_e2_detected"]
       and not rw["single_e4_detected"], {k: rw[k] for k in ("pair_e4_feature_diff", "pair_e2_n_after_t", "single_e4_feature_diff")})
    pk_end = np.arange(ctx + WIN_N - 50 - 200 * 390, ctx + WIN_N - 49, 200)   # 마지막 피크가 t보다 50샘플 앞(마지막 + d > t + 10)
    pe = inject_future_pair(pk_end, ctx)
    ck("쌍 주입: 마지막 + d가 t 이후면 p1 = 마지막 + d(앞 RR도 유효)", pe["p1"] == int(pk_end.max()) + 200 and pe["both_after_t"]
       and e4_pair_row(pk_end, ctx, int((pk_end >= ctx).sum()), 20.0)["pair_e4_detected"])
    ck("쌍 주입: 유효 RR 없음 -> 준비 실패로 표시(숨기지 않음)", inject_future_pair(np.array([ctx, ctx + 5000]), ctx) is None
       and not e4_pair_row(np.array([ctx, ctx + 5000]), ctx, 2, 20.0)["pair_ok_setup"])
    # 예외 격리·상태 구분
    lg = CheckLog()
    r_err = guarded(lg, "x 오류", lambda: 1 / 0)
    r_nr = guarded(lg, "x 미실행", lambda: need({}, "Ds"))
    lg.ck("x 계속 진행", True)
    cnt = lg.counts()
    ck("예외 격리: 오류·미실행 기록 후 다음 검사 계속", r_err is None and r_nr is None and cnt == dict(**{"pass": 1, "fail": 0, "error": 1, "not_run": 1}), cnt)
    ck("상태 구분: error·not_run은 ok가 아님", [r["ok"] for r in lg.rows] == [False, False, True])
    # 세션 읽기 1회
    calls = dict(ls=0, rf=0)

    def fake_ls(p, ds):
        calls["ls"] += 1
        return pd.DataFrame(dict(session=["a", "b"], path=["pa", "pb"], first=[pd.Timestamp(0)] * 2))

    def fake_rf(path, bad):
        calls["rf"] += 1
        return np.arange(3), np.zeros(3)
    src = SessionSource(fake_ls, fake_rf)
    for ses in ("a", "b"):
        src.read(src.session("d", "p", ses)["path"], [])
    ck("I/O: 세션 표는 환자당 1번, 원본은 세션당 1번 읽고 횟수 기록", calls == dict(ls=1, rf=2) and src.reads == {"pa": 1, "pb": 1}, calls)
    try:
        src.session("d", "p", "zz")
        ck("세션 없음 -> 오류(숨기지 않음)", False)
    except LookupError:
        ck("세션 없음 -> 오류(숨기지 않음)", True)
    # 실제 자료 고장 주입 함수(합성 입력)
    ck("E1 고장 주입 함수 검출(합성)", fault_e1(W))
    pk = np.arange(100, ctx + WIN_N, 200)
    Wq = pd.DataFrame(dict(peaks_row=[0], context_s_now=[20.0], n_peaks_nk=[int((pk >= ctx).sum())]))
    a, b = fault_e2(Wq, pk, np.array([0, len(pk)]))
    ck("E2 고장 주입 함수 검출(합성: 미래 피크·맥락 25초)", a and b)
    n_ok = sum(r["ok"] for r in log.rows)
    print(f"selftest {'통과' if n_ok == len(log.rows) else '실패'}: {n_ok}/{len(log.rows)}")
    return n_ok == len(log.rows)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    r = sp.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--patients", default="", help="시험 실행 환자(쉼표). 비우면 전체")
    e = sp.add_parser("e4pair")
    e.add_argument("--tag", required=True)
    e.add_argument("--source", required=True, help="표본 목록을 읽을 기존 결과 태그(예: 20261127_a)")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    if a.cmd == "e4pair":
        sys.exit(0 if run_e4pair(a) else 1)
    sys.exit(0 if run(a) else 1)


if __name__ == "__main__":
    main()
