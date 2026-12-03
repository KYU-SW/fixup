# GLUVI 웹앱 v2 서버(연구용 프로토타입, 로컬 전용). 결정 기록: v2/design-notes.md 2026-11-27 "웹앱 v2 W0~W5 개발 승인".
#
# 시연 환자 1명(config.json demo_patient, 실행 옵션으로 변경)만 화면에 보인다. 연구 코호트·LOSO 평가 대상은 10명 그대로다.
# 추론용 자료(infer_data: ECG 유래)와 사후 검증용 자료(eval_data: 라벨·CGM)는 모듈·API 경로(/api/infer, /api/eval)를 나눈다.
# 무엇을 하나(W0): 연구 자료 준비(model_nested.prepare, 읽기만)와 모델 조합 등록부(registry)를 띄우고, 화면 뼈대를 제공한다.
#   - 계산식은 연구 코드(scripts/training/model_nested.py 등)를 import해서만 쓴다. 해시 대상 연구 코드·동결 자료·기존 결과는 수정하지 않는다.
#   - CGM은 모델 입력에 쓰지 않는다(이후 단계에서 표시·사후 검증 API에서만 읽음).
#   - host 127.0.0.1 고정, 외부 CDN 없음(plotly.js는 설치된 Python plotly 패키지 내장본을 로컬로 제공).
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B web\server.py [--port 8770] [--demo-patient <환자ID>]
#   자료 준비에 약 10초가 걸린다. 그동안 화면은 '분석 준비 중' 상태를 표시한다.
import argparse
import json
import sys
import threading
import time
import traceback
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

WEB2 = Path(__file__).resolve().parent
REPO = WEB2.parent
sys.path[:0] = [str(_d) for _d in (REPO / "scripts").iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
sys.path.insert(0, str(WEB2))
HOST = "127.0.0.1"
SETS_UI = ("M0", "M1", "M2")


CONFIG = json.loads((WEB2 / "config.json").read_text(encoding="utf-8"))
# Demo Mode: 가상 시연 자료 생성기(scripts/demo/make_demo_data.py)가 남긴 표지가 있으면 켠다. 표지가 있으면 자료·모델·성능은 모두 가상이다.
DEMO_MARK = REPO / "data" / "processed" / "v2" / "DEMO_SYNTHETIC.json"
DEMO = json.loads(DEMO_MARK.read_text(encoding="utf-8")) if DEMO_MARK.exists() else None
DEMO_NOTE = "Demo Mode: 모든 자료·모델·성능은 가상(synthetic)이며 실제 환자·연구 결과가 아닙니다."


def demo_unsupported(what):
    """Demo Mode에서 가상 자료로 만들 수 없는 기능: 임의 결과를 만들지 않고 시연 미지원으로 응답한다(HTTP 501)."""
    if DEMO:
        raise HTTPException(status_code=501, detail=f"[시연 미지원] {what}은(는) Demo Mode의 가상 자료로 제공하지 않습니다.")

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


class State:
    """서버 상태(자료 준비는 별도 스레드, 준비 전에는 API가 loading을 돌려준다)."""
    phase = "loading"   # loading -> ready | error
    error = ""
    t_start = time.time()
    t_ready = None
    D_by = info_by = sets = fp_by = None
    reg = None
    MN = None
    demo = _pid(CONFIG["demo_patient"])
    ecg = None      # 추론용(infer_data.PatientECG): ECG 유래 정보만
    ev = None       # 사후 검증용(eval_data.PatientEval): 라벨·CGM
    events = None   # 사후 검증 사건 표(verify.read_events, 처음 요청 때 읽음)
    bundles = {}    # (집합, 모델, 지평) -> models.Bundle(검증 통과 후 저장된 묶음만)
    scores = {}     # (집합, 모델, 지평) -> 시연 환자 층 A·B 창 추론 결과(한 번 계산 후 재사용)
    raw = None      # 경로 B(raw_path.RawPatient): 원본 ECG 직접 추론, 처음 요청 때 준비
    raw_rows = None  # 연구 fullscan 창 표(세션별 1차 출력, 대조·사례 선정용)
    raw_cache = {}  # (세션, 창) -> 경로 B 결과(한 번 계산 후 재사용)
    raw_lock = threading.Lock()
    perf = None          # W5 성능 집계(perf_data.Perf), 처음 요청 때 준비
    perf_out = None      # 마지막 집계 결과
    perf_phase = "idle"  # idle -> computing -> ready | error
    perf_error = ""
    perf_lock = threading.Lock()
    perf_cache = None    # 성능 집계 캐시 폴더(None = perf_data.CACHE), 검사는 따로 지정
    perf_checked = 0.0   # 마지막 새 checkpoint 확인 시각(time.time)
    perf_pending = 0     # 마지막 집계 뒤 새로 생긴 checkpoint 수
    curves = None        # U3 곡선 캐시(perf_curves.Curves), 첫 요청 때 준비
    curve_lock = threading.Lock()


S = State()


def load():
    """연구 자료·기대 해시·등록부·시연 환자 자료 준비(읽기만)."""
    try:
        import model_nested as MN
        import registry as RG
        import infer_data as ID
        import eval_data as ED
        D_by, info_by, sets, fp_by = MN.prepare(["A"], list(MN.HORIZONS), list(SETS_UI))
        _, _, hashes = MN.make_tasks(D_by, sets, fp_by, ["A"], list(MN.HORIZONS), list(MN.MODELS), None, REPO / "results" / "v2")
        folds = MN.outer_folds(D_by[("A", 30)], "A")
        if S.demo not in folds:
            raise ValueError(f"시연 환자 {S.demo}가 PhysioCGM 10명 목록에 없음: {folds}")
        S.MN, S.D_by, S.info_by, S.sets, S.fp_by = MN, D_by, info_by, sets, fp_by
        S.reg = RG.Registry(hashes, folds, SETS_UI, MN.MODELS, MN.HORIZONS)
        S.ecg = ID.PatientECG(S.demo)
        S.ev = ED.PatientEval(S.demo)
        load_bundles()
        S.phase, S.t_ready = "ready", time.time()
    except Exception as e:  # noqa: BLE001  준비 실패는 화면에 원인과 함께 표시(숨기지 않음)
        S.phase, S.error = "error", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1200:]}"


def load_bundles():
    """시연 환자 폴드의 저장 묶음 불러오기(파일 해시 확인). 서버는 재적합하지 않는다(묶음 만들기는 models.py build 명령)."""
    import models as WM
    S.bundles = {}
    for st in SETS_UI:
        for m in S.MN.MODELS:
            for H in S.MN.HORIZONS:
                tid = WM.available(st, m, H, S.demo)
                if tid:
                    S.bundles[(st, m, H)] = WM.Bundle(tid)


def infer(st, m, H):
    """경로 A: 추론용 동결 특징(infer_data) -> 저장 LOSO 모델 실제 추론. 출력: dict(키·점수·백분위·경보). 라벨·CGM 읽지 않음."""
    k = (st, m, H)
    if k not in S.scores:
        B = S.bundles[k]
        K, X = S.ecg.set_matrix(st)
        s = B.predict(X)
        S.scores[k] = dict(keys=K, score=s, pct=B.pct(s), alarm=s >= B.thr, thr=B.thr)
    return S.scores[k]


app = FastAPI(title="GLUVI 웹앱 v2(연구용 프로토타입)", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=WEB2 / "static"), name="static")


def need_ready():
    if S.phase != "ready":
        raise HTTPException(status_code=503, detail=dict(phase=S.phase, error=S.error))


@app.get("/api/status")
def api_status():
    out = dict(phase=S.phase, error=S.error, elapsed_s=round(time.time() - S.t_start, 1),
               load_s=round(S.t_ready - S.t_start, 1) if S.t_ready else None)
    out.update(demo_mode=bool(DEMO), demo_note=DEMO_NOTE if DEMO else "")
    if S.phase == "ready":
        out.update(demo_patient=S.demo, code_version=S.MN.CODE_VERSION, code_sha=S.MN.CODE_SHA[:12], fingerprints={str(k[1]): v for k, v in S.fp_by.items()},
                   sets={k: len(v) for k, v in S.sets.items()}, set_cols={k: S.sets[k] for k in SETS_UI}, registry=S.reg.summary())
    return out


def records(df):
    """DataFrame -> JSON 행(NaN -> None, numpy 값 -> 파이썬 값). 값 변환 외 계산 없음."""
    out = df.astype(object).where(df.notna(), None).to_dict("records")
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for r in out]


@app.get("/api/config")
def api_config():
    return dict(demo_patient=S.demo, note=DEMO_NOTE if DEMO else CONFIG.get("demo_patient_note", ""), demo_mode=bool(DEMO))


# ------------------------------------------------------------ 추론용(ECG 유래 정보만)
@app.get("/api/infer/overview")
def api_infer_overview():
    """시연 환자의 세션·ECG 기록·분석 창·품질 요약."""
    need_ready()
    E = S.ecg
    return dict(patient=S.demo, sessions=E.overview(), n_grid=len(E.quality), n_pass=int((E.quality.category == "pass").sum()),
                n_tierA=int((E.windows.tier == "A").sum()), n_tierB=int((E.windows.tier == "B").sum()),
                quality_counts=E.quality.category.value_counts().to_dict(), n_ecg_files=len(E.ecg_files),
                ecg_mb=round(float(E.ecg_files["size"].astype(float).sum()) / 1e6, 1))


@app.get("/api/infer/quality")
def api_infer_quality():
    """시계 정각 5분 격자 창별 품질 판정(fullscan 결과 그대로)."""
    need_ready()
    Q = S.ecg.quality
    return records(Q[["session", "record", "win", "t_start_ns", "category", "fail_level", "tier", "l2_hr_bpm", "dup_other_session"]])


@app.get("/api/infer/features")
def api_infer_features(set: str = "M0"):
    """집합 열(정의 순서)의 동결 특징 값. 층 A·B 창(품질 통과)만 특징이 있다."""
    need_ready()
    if set not in SETS_UI:
        raise HTTPException(404, f"집합 없음: {set}")
    K, X = S.ecg.set_matrix(set)
    return dict(set=set, columns=list(X.columns), keys=records(K), values=records(X))


@app.get("/api/infer/predict")
def api_infer_predict(set: str = "M0"):
    """시연 환자 창별 실제 추론(집합 하나, 모델 5 x 지평 4). 묶음이 없는 조합은 상태만(값 없음)."""
    need_ready()
    if set not in SETS_UI:
        raise HTTPException(404, f"집합 없음: {set}")
    K, _ = S.ecg.set_matrix(set)
    out = dict(set=set, patient=S.demo, keys=records(K[["session", "record", "win", "t_ns", "tier"]]), combos=[])
    for m in S.MN.MODELS:
        for H in S.MN.HORIZONS:
            st = S.reg.combo_status(set, m, H)
            row = dict(model=m, horizon=H, status=st, has_fold=S.reg.checkpoint_path(set, m, H, S.demo) is not None, bundle=(set, m, H) in S.bundles)
            if row["bundle"]:
                r = infer(set, m, H)
                b = S.bundles[(set, m, H)].meta
                row.update(score=r["score"].tolist(), pct=r["pct"].tolist(), alarm=r["alarm"].tolist(), thr=r["thr"],
                           n_basis=b["checks"]["n_basis"], train_patients=b["train_patients"], task_hash=b["task_hash"], tune_status=b["tune_status"])
            out["combos"].append(row)
    return out


# ------------------------------------------------------------ 경로 B: 원본 ECG 직접 추론(W2). 라벨·CGM 읽지 않음
def raw_ready():
    import raw_path as RP
    if S.raw is None:
        S.raw, S.raw_rows = RP.RawPatient(S.demo), RP.fullscan_rows(S.demo)
    return RP


@app.get("/api/infer/raw/cases")
def api_infer_raw_cases():
    """검증 사례 창(사전 규칙, raw_path.pick_cases)과 격자 창 목록(세션·창 번호·시작·품질 분류)."""
    demo_unsupported("원본 ECG 직접 추론(경로 B)")
    need_ready()
    with S.raw_lock:
        RP = raw_ready()
    W = S.raw_rows
    cats = RP.quality_cat(W.fail_level)
    grid = [dict(session=r.session, win=int(r.win), t_start_ns=int(r.t_ns), category=str(c), tier=RP.tier_of(r)) for (_, r), c in zip(W.iterrows(), cats)]
    return dict(cases=[dict(name=n, session=s, win=w) for n, s, w in RP.pick_cases(W)], grid=grid)


def raw_result(session, win):
    """경로 B 창 1개 계산(한 번 계산 후 S.raw_cache 재사용). 출력: (raw_path 모듈, analyze 결과, 대조 결과)."""
    with S.raw_lock:
        RP = raw_ready()
        k = (session, int(win))
        if k not in S.raw_cache:
            ref = S.raw_rows[(S.raw_rows.session == session) & (S.raw_rows.win == int(win))]
            if len(ref) != 1:
                raise HTTPException(404, f"격자 창 없음: {session} {win}")
            res = RP.analyze(S.raw, session, int(win))
            W, F = S.ecg.windows, S.ecg.features
            fw = W[(W.session == session) & (W.win == int(win))]
            ff = F[(F.session == session) & (F.win == int(win))]
            cmp_ = RP.compare_all(res, ref.iloc[0], fw.iloc[0] if len(fw) else None, ff.iloc[0] if len(ff) else None, S.bundles, S.sets)
            S.raw_cache[k] = (res, cmp_)
        res, cmp_ = S.raw_cache[k]
    return RP, res, cmp_


@app.get("/api/infer/raw")
def api_infer_raw(session: str, win: int):
    demo_unsupported("원본 ECG 직접 추론(경로 B)")
    """원본 ECG 창 1개: 읽기 -> 품질 -> R피크 -> HRV -> 저장 모델 추론(경로 B)과 경로 A(동결 특징) 대조. 처음 계산은 수 초 걸린다."""
    need_ready()
    import neurokit2 as nk
    RP, res, cmp_ = raw_result(session, win)
    q, t, v, ctx_n = res["quality"], res["t"], res["v"], res["ctx_n"]
    w0 = int(pd_ts(q["t_start"]))
    clean = nk.ecg_clean(v, sampling_rate=RP.Q.FS) if len(v) else v     # 화면 표시용 전처리(analyze_window의 c_nk와 같은 호출)
    seg = res["segments"]
    out = dict(session=session, win=int(win), record=q["record"], t_start_ns=w0, t_end_ns=w0 + RP.WIN_NS, fs=RP.Q.FS, ctx_n=ctx_n,
               context_s=q["context_s"], read=res["read"], timing={k_: round(x, 2) for k_, x in res["timing"].items()},
               quality={c: q.get(c) for c in ("fail_level", "l0_ok", "l0_reason", "l1_ok", "l1_reason", "l1_n_seg_good", "l2_ok_M0_range", "l2_hr_bpm",
                                             "excl_M0_range", "nn_time_s_M0", "pair_time_s_M0", "retry", "retry_K1", "retry_K3", "retry_K1K3",
                                             "retry_trim_s", "detector_error", "hrv_candidate", "dup_other_session")},
               tier=res["tier"], segments=records(seg) if seg is not None else [],
               signal=dict(t_s=((t - w0) / 1e9).round(3).tolist(), raw=v.tolist(), clean=[round(float(x), 3) for x in clean]),
               compare={k_: x for k_, x in cmp_.items() if k_ != "feature_rows"}, features=cmp_.get("feature_rows", []))
    if res["peaks"] is not None:
        out["peaks"] = res["peaks"].tolist()
        out["rr"] = RP.hrv_summary(res["f0_row"], res["peaks"], ctx_n)
    return plain(out)


@app.get("/api/infer/aux")
def api_infer_aux(session: str, win: int):
    """ECG·HRV 보조 그림(2026-11-30): 같은 창 경로 B 결과로 PSD(hrv_f2.indep_spectrum, F2 주 설정)와 Poincaré(M0 이웃 쌍).
    대역 적분값 = 경로 B F2 특징, 쌍으로 다시 계산한 SD2 = 경로 B M0_SD2인지 함께 돌려준다. 라벨·CGM 읽지 않음."""
    need_ready()
    import extra_data as XD
    _, res, _ = raw_result(session, win)
    o = XD.psd_poincare(res, res.get("features"))
    return plain(dict(session=session, win=int(win), available=o is not None, **(o or {})))


def plain(x):
    """JSON용 값 정리(numpy 값 -> 파이썬 값, NaN·inf -> None). 값 변환 외 계산 없음."""
    import math
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def pd_ts(s):
    import pandas as pd
    return pd.Timestamp(s).value


# ------------------------------------------------------------ 사후 검증용(라벨·CGM, 모델 입력에 쓰지 않음)
@app.get("/api/eval/labels")
def api_eval_labels(h: int = 30):
    need_ready()
    if h not in S.MN.HORIZONS:
        raise HTTPException(404, f"지평 없음: {h}")
    L = S.ev.labels_h(h)
    return records(L[["session", "record", "win", "t_ns", "tier", "state", "rec_excl", "y", "event", "event_onset"]])


@app.get("/api/eval/verify")
def api_eval_verify(set: str = "M0", model: str = "lr_fixed", h: int = 30, r: int = 30):
    """사후 검증: 추론 점수(경로 A 결과) + 라벨·사건 표 -> 연구 사건 평가(event_eval.patient_eval) 재계산과 checkpoint 결과 대조.
    묶음이 없는 조합은 상태만 돌려준다(값 없음)."""
    need_ready()
    import verify as VF
    if set not in SETS_UI or model not in S.MN.MODELS or h not in S.MN.HORIZONS or r not in S.MN.REFRACT:
        raise HTTPException(404, "집합·모델·지평·불응기 값 없음")
    st = S.reg.combo_status(set, model, h)
    if (set, model, h) not in S.bundles:
        return dict(available=False, status=st, has_fold=S.reg.checkpoint_path(set, model, h, S.demo) is not None)
    res = infer(set, model, h)
    W = VF.window_table(S.ecg.quality, res["keys"], res["score"], S.ev.labels_h(h))
    summ, ev_rows, M = VF.evaluate(W, res["thr"], S.demo, r)
    if S.events is None:
        S.events = VF.read_events(S.demo)
    E, n_unc = S.events
    rows, n_out = VF.event_table(E, ev_rows, M, W, h, S.demo)
    ck = json.loads((REPO / S.bundles[(set, model, h)].meta["checkpoint"]).read_text(encoding="utf-8"))["events"].get(str(r), {})
    mine = dict(n_events=summ["n_events_eval"], n_detected=summ["n_detected"], n_fired=summ["n_fired"], n_true_alarm=summ["n_true_alarm"],
                n_false_alarm=summ["n_false_alarm"], neg_hours=summ["neg_hours"])
    ref = {k: v for k, v in ck.items() if k != "error"}
    W = W.merge(M[["session", "record", "win", "fired", "suppressed"]], on=["session", "record", "win"], how="left")
    ex = W[W.eval_cat == "cgm_excl"]
    excl = (ex.state.where(~ex.rec_excl.astype(bool), "rec_excl")).value_counts().to_dict()
    return dict(available=True, status=st, set=set, model=model, horizon=h, refract=r, thr=res["thr"], summary=summ, web=mine, research=ref,
                match=bool(mine == ref and ck.get("error", "") == ""), events=rows, n_events_outside=n_out, n_events_uncertain=n_unc,
                cat_counts=W.eval_cat.value_counts().to_dict(), cgm_excl_by_state={str(k): int(v) for k, v in excl.items()},
                ecg_fail_by_level=W[W.eval_cat == "ecg_fail"].category.value_counts().to_dict(), state_ko=VF.STATE_KO,
                windows=records(W[["t_ns", "eval_cat", "state", "y", "score", "fired", "suppressed"]]))


@app.get("/api/eval/cgm")
def api_eval_cgm():
    need_ready()
    C = S.ev.cgm
    return records(C[["t_ns", "value_mgdl", "kind", "raw_value", "align_uncertain"]])


# ------------------------------------------------------------ 모델 성능 분석(W5, 10명 LOSO 연구 집계, 읽기만)
PERF_CHECK_S = 60   # 새 checkpoint 확인 최소 간격(초)
PERF_EV = [f"ev_R{R}_{k}" for R in (15, 30, 60) for k in ("events", "detected", "det_rate", "false_alarm", "fa_per_h", "ppv")]


def perf_worker():
    """성능 집계 계산(별도 스레드, 약 1분). 실패는 원인과 함께 상태에 남긴다."""
    try:
        import perf_data as PF
        if S.perf is None:
            S.perf = PF.Perf(S.D_by, S.sets, S.fp_by, S.reg, cache_dir=S.perf_cache or PF.CACHE)
        S.perf_out = S.perf.compute()
        S.perf_pending, S.perf_checked = 0, time.time()
        S.perf_phase, S.perf_error = "ready", ""
    except Exception as e:  # noqa: BLE001
        S.perf_phase, S.perf_error = "error", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1200:]}"


def perf_start():
    with S.perf_lock:
        if S.perf_phase == "computing":
            return
        S.perf_phase = "computing"
    threading.Thread(target=perf_worker, daemon=True).start()


def perf_payload(o):
    """연구 집계 결과 -> 화면 자료(값 변환만). 미완료 조합은 등록부 상태만."""
    Sm, PT, PR, L = o["S"], o["PT"], o["PR"], o["L"]
    import perf_data as PF
    grid = []
    for st in SETS_UI:
        for r in S.reg.matrix(st):
            m, H = r["model"], r["horizon"]
            row = dict(set=st, model=m, model_label=r["model_label"], horizon=H, status=r["status"], status_label=r["status_label"],
                       n_done=o["folds_done"].get(f"{H}|{st}|{m}", 0), n_folds=r["n_folds"], complete=False, values={})
            for ev_set in ("main", "applyB"):
                g = Sm[(Sm.horizon == H) & (Sm.set == st) & (Sm.model == m) & (Sm.get("eval_set") == ev_set) & (Sm.complete == True)] if len(Sm) else Sm  # noqa: E712
                if len(g):
                    row["complete"] = True
                    vals = {c: g.iloc[0][c] for c in PF.SUM_COLS + PERF_EV if c in g.columns}
                    if ev_set == "main":
                        lt = L[(L.horizon == H) & (L.set == st) & (L.model == m)]
                        vals["lead"] = records(lt[["refract", "n_detected", "events_match", "lead_median", "lead_q1", "lead_q3", "lead_min", "lead_max"]])
                    row["values"][ev_set] = vals
            if row["complete"]:
                row["sources"] = o["sources"].get(f"A_H{H}_{st}_{m}", [])
            grid.append(row)
    pt = records(PT[["horizon", "set", "model", "eval_set", "patient", "n_pos", "n_neg", "n_events", "status", "reason", "auroc", "auprc", "prevalence", "lift"]]) if len(PT) else []
    pr = records(PR) if len(PR) else []
    return plain(dict(phase="ready", time=o["time"], base_time=o["base_time"], compute_s=o["compute_s"], n_results=o["results_n"],
                      n_expected=len(S.reg.expected), n_combos=len(SETS_UI) * len(S.MN.MODELS) * len(S.MN.HORIZONS),
                      n_complete=len(o["complete"]), primary_def=S.MN.PRIMARY, refract_main=S.MN.R_MAIN, n_boot=S.MN.N_BOOT,
                      integrity={k: v for k, v in o["integrity"].items() if k not in ("new_ckpt_files",)}, grid=grid, patients=pt, paired=pr,
                      n_main_ckpt=o["n_main_ckpt"], partial=len(o["complete"]) < len(SETS_UI) * len(S.MN.MODELS) * len(S.MN.HORIZONS),
                      cache=o["cache"], pending=S.perf_pending))


@app.get("/api/eval/perf")
def api_eval_perf():
    """10명 LOSO 성능 집계(model_nested.aggregate). 첫 요청은 계산을 시작하고 computing을 돌려준다."""
    need_ready()
    if S.perf_out is None:
        if S.perf_phase != "error":
            perf_start()
        return dict(phase=S.perf_phase, error=S.perf_error)
    # 새 checkpoint 확인: 화면을 볼 때만, 1분에 한 번, 목록만 비교(내용을 읽지 않아 본실험 부담 없음).
    # 새 것이 있으면 갱신을 시작한다(새로 완료된 조합이 있는 가족만 다시 계산, 나머지는 캐시).
    if S.perf_phase != "computing" and time.time() - S.perf_checked >= PERF_CHECK_S:
        S.perf_checked = time.time()
        S.perf_pending = S.perf.pending()
        if S.perf_pending:
            perf_start()
    out = perf_payload(S.perf_out)
    out["recomputing"] = S.perf_phase == "computing"
    return out


@app.get("/api/eval/curves")
def api_eval_curves(set: str = "M1", h: int = 30, ev: str = "main"):
    """U3(v115): 같은 비교 조건(특징 집합·지평·평가 대상)의 모델별 통합 ROC·PR 곡선과 폴드별 기존 임계값 혼동 행렬.
    10개 폴드가 모두 끝난 조합만 값, 나머지는 상태만. 조합별 캐시(perf_curves)로 새로 완료된 조합만 계산한다."""
    need_ready()
    if set not in SETS_UI or h not in S.MN.HORIZONS or ev not in ("main", "applyB"):
        raise HTTPException(400, "set·h·ev 값이 올바르지 않습니다")
    if S.perf_out is None:
        return dict(phase=S.perf_phase)
    import perf_curves as PCV
    with S.curve_lock:
        if S.curves is None or S.curves.perf is not S.perf:
            S.curves = PCV.Curves(S.perf, S.perf_cache or S.perf.cache_dir)
        complete = {tuple(c) for c in S.perf_out["complete"]}
        rows = []
        for m in S.MN.MODELS:
            c = ("A", h, set, m)
            g = next((r for r in S.reg.matrix(set) if r["model"] == m and r["horizon"] == h), {})
            row = dict(model=m, model_label=g.get("model_label", m), complete=c in complete, status=g.get("status"), status_label=g.get("status_label"),
                       n_done=S.perf_out["folds_done"].get(f"{h}|{set}|{m}", 0), n_folds=len(S.perf.by_combo[c]))
            if row["complete"]:
                if S.perf_phase == "computing" and c not in S.curves.mem:
                    row["refreshing"] = True   # 집계 갱신 중 등록부를 다시 읽는 동안은 새 계산을 미룸
                else:
                    o, how = S.curves.get(c)
                    row.update(o["ev"][ev] or {}, source=how, curve_time=o["time"])
            rows.append(row)
    return plain(dict(phase="ready", set=set, horizon=h, eval_set=ev, models=rows, stats=dict(S.curves.stats), perf_time=S.perf_out["time"]))


@app.get("/api/eval/extra/{kind}")
def api_eval_extra(kind: str):
    """본실험 뒤 추가 분석(탐색) 공식 폴더의 표를 그대로 돌려준다(extra_data.SOURCES 고정 폴더, 파일 sha256 포함, 다시 계산 없음)."""
    demo_unsupported("본실험 뒤 추가 분석")
    import extra_data as XD
    try:
        return XD.json_safe(XD.load(kind))
    except KeyError:
        raise HTTPException(404, f"추가 분석 없음: {kind}")


@app.get("/api/eval/external")
def api_eval_external():
    """외부 검증(D1NAMO) 공식 결과 상태. 공식 결과 폴더가 config에 없으면 '결과 준비 중'(파일럿은 공식으로 쓰지 않음)."""
    if DEMO:
        return dict(state="demo", label="시연 미지원", folder="", pilot_folders=[])
    import extra_data as XD
    return XD.external_status(json.loads((WEB2 / "config.json").read_text(encoding="utf-8")))


@app.post("/api/eval/perf/refresh")
def api_eval_perf_refresh():
    """새 checkpoint 반영(등록부 다시 읽기 -> 완료 조합이 바뀌면 다시 집계). 쓰기 없음."""
    need_ready()
    perf_start()
    return dict(phase=S.perf_phase)


# ------------------------------------------------------------ 연구 코호트(10명, 성능 분석·LOSO용)
@app.get("/api/patients")
def api_patients():
    """PhysioCGM 환자 10명(ID 순)과 세션별 창 수·기간(H30 분석 행 기준: 층 A 주 평가 + 층 B 적용)."""
    need_ready()
    D = S.D_by[("A", 30)]
    rows = []
    for p in sorted(D.loc[D.eval_set == "main", "patient"].unique()):
        Dp = D[D.patient == p]
        ses = []
        for s, g in Dp.groupby("session", sort=True):
            ses.append(dict(session=s, n_windows=len(g), n_tierA=int((g.tier == "A").sum()), n_tierB=int((g.tier == "B").sum()),
                            start_ns=int(g.t_ns.min()), end_ns=int(g.t_ns.max())))
        n_lab = int(Dp["y"].isin([0, 1]).sum()) if "y" in Dp.columns else None   # H30 분석 행 중 라벨(0·1)이 확정된 창 수(값은 보내지 않음)
        rows.append(dict(patient=p, n_windows=len(Dp), n_tierA=int((Dp.tier == "A").sum()), sessions=ses, start_ns=int(Dp.t_ns.min()), end_ns=int(Dp.t_ns.max()),
                         n_label_windows=n_lab, web_infer=p == S.demo))
    return rows


@app.get("/api/registry")
def api_registry(set: str = "M0"):
    need_ready()
    if set not in SETS_UI:
        raise HTTPException(404, f"집합 없음: {set}")
    return dict(set=set, rows=S.reg.matrix(set), summary=S.reg.summary())


@app.get("/api/registry/patient/{patient}")
def api_registry_patient(patient: str, set: str = "M0"):
    need_ready()
    if patient not in S.reg.folds or set not in SETS_UI:
        raise HTTPException(404, "환자 또는 집합 없음")
    return dict(patient=patient, set=set, rows=S.reg.for_patient(patient, set))


@app.post("/api/registry/refresh")
def api_registry_refresh():
    """본실험이 새 checkpoint를 만들면 다시 읽는다(해시 검사 포함, 쓰기 없음)."""
    need_ready()
    n = S.reg.scan()
    return dict(n_found=n, summary=S.reg.summary())


_PLOTLY = {}


@app.get("/vendor/plotly.min.js")
def plotly_js():
    """설치된 Python plotly 패키지 내장 plotly.js(로컬 제공, CDN 없음)."""
    if "js" not in _PLOTLY:
        import plotly.offline as po
        _PLOTLY["js"] = po.get_plotlyjs()
    return Response(_PLOTLY["js"], media_type="application/javascript", headers={"Cache-Control": "max-age=86400"})


@app.get("/")
def index():
    return FileResponse(WEB2 / "static" / "index.html")


def main():
    ap = argparse.ArgumentParser(description="GLUVI 웹앱 v2(로컬)")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--demo-patient", default=None, help="시연 환자(기본 = config.json의 demo_patient)")
    ap.add_argument("--perf-cache", default=None, help="성능 집계 캐시 폴더(기본 = results/v2/web_v2_perf_cache, 검사는 따로 지정)")
    a = ap.parse_args()
    if a.perf_cache:
        S.perf_cache = Path(a.perf_cache)
    if a.demo_patient:
        S.demo = a.demo_patient
    elif DEMO:
        S.demo = DEMO["demo_patient"]   # Demo Mode 기본 시연 환자(가상)
    threading.Thread(target=load, daemon=True).start()
    import uvicorn
    uvicorn.run(app, host=HOST, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
