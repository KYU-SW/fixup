# 웹앱 v2 검증(2026-11-27 CJ 승인 W0~W5 계획의 일치 검증). 단계별 검사를 누적한다. 검사 실패 시 기준을 완화하지 않고 실패로 기록한다.
#
# W1 검사(동결 특징·라벨·CGM 연동과 추론/사후 검증 분리)
#   W1-1 추론용 창 수 = 동결 windows 행 수(환자 10명 각각, 합 29,777)
#   W1-2 추론용 특징 값 = 동결 F0·특징 F1·F2 파일 값(독립 읽기, 92열, 결측 위치 포함 정확히 같음)
#   W1-3 추론용 특징 + 사후 라벨(지평 H, y 0/1) 결합 = 연구 모델 행(model_nested.prepare)과 키·시각·층·y·특징 정확히 같음(10명 x 4지평)
#   W1-4 분리: 추론 모듈이 연 파일에 라벨·CGM 없음, 추론 표에 라벨·CGM 열 없음, 추론 모듈 코드가 사후 모듈·라벨·CGM 파일을 참조하지 않음
#   W1-5 사후 검증 자료 = 동결 라벨·단위 4 CGM 관측 원래 행(시연 환자, 값 정확)
#   W1-6 품질 판정 창 = fullscan 행(환자 10명), 품질 통과 창 = 동결 창, 층 연결 1:1
#   W1-7 API(실제 서버 127.0.0.1) 값 = 모듈 값(특징·CGM·라벨·요약, 정확), 시연 환자 설정 변경 반영
#   W1-8 화면 캡처(Edge headless): 대시보드·환자 데이터
# W3 검사(저장 LOSO 모델 실제 추론, 시연 환자, 저장된 묶음 전부)
#   W3-1 저장 모델 점수(연구 모델 행) = checkpoint s_te·s_tb(1e-12), checkpoint 해시 = 기대 해시 = 묶음 기록
#   W3-2 웹 추론 경로(infer_data 동결 특징, 라벨 없음) 점수 = checkpoint 점수(1e-12)
#   W3-3 임계값 = checkpoint thr(정확) = threshold_q(백분위 기준)
#   W3-4 백분위 기준 = 같은 파라미터 내부 LOSO OOF의 학습 음성 점수(독립 재계산, 정확), 평가 환자 학습 제외
#   W3-5 백분위 = 100 x 기준 중 점수 이하 비율(독립 계산과 정확)
#   W3-6 모델 입력 열 = 집합 정의, 금지 열 없음
#   W3-7 추론 API 값 = 모듈 값, 묶음 없는 조합은 값 없이 상태만
#   W3-8 화면 캡처(대시보드·환자 데이터·좁은 화면 390px)
# W4 검사(사후 검증, 시연 환자, 저장된 묶음 전부)
#   W4-1 웹 사건 평가(추론 점수 + 라벨, event_eval.patient_eval) = 연구 checkpoint events(R15·R30·R60, 정확)
#   W4-2 웹 평가 행 = 연구 주 평가 행(키·시각·y·사건 키·사건 시작 정확), 점수 = checkpoint s_te(1e-12)
#   W4-3 평가 구분이 격자를 겹침 없이 나누고, ECG 품질 미통과·층 B·CGM 기반 제외 창은 평가 요약에 들어가지 않음
#   W4-4 사건 표 판정·첫 경보·선행 시간 = patient_eval 사건 행, 평가 제외 사건에는 성패·선행 시간 없음
#   W4-5 분리: 추론 API 응답에 라벨·CGM 필드 없음, 추론 모듈 코드가 사후 검증 모듈을 참조하지 않음
#   W4-6 사후 검증 API = 모듈 값 = 연구 결과, 미완료 조합은 값 없이 상태만
#   W4-7 화면 캡처(예측 결과 검증)
# W2 검사(경로 B = 원본 ECG 직접 추론, 시연 환자, 사전 규칙으로 고른 사례 창)
#   W2-1 품질 판정 = 연구 fullscan 세션별 1차 출력(창 표 전체 열, 수치 포함 정확). W2-1b windows_all.csv와는 끝자리 차이만(보고)
#   W2-2 층 = 동결 창 층, 품질 미통과 창은 R피크·특징·점수 없음
#   W2-3 R피크 위치 = 동결 NK 피크(정확), 맥락 길이 같음
#   W2-4 HRV 특징 = 동결 F0·F1·F2(rtol = atol = 1e-9, 결측 위치 같음)
#   W2-5 점수 경로 B = 경로 A = checkpoint(1e-12), 경보·백분위 같음
#   W2-6 미래 신호 미사용(창 끝 뒤 신호를 바꿔도 결과 같음)
#   W2-7 필요한 구간만 읽기 = 세션 전체 읽기 후 자르기(정확)
#   W2-8 분리: 경로 B가 연 자료 = 원본 ECG·v1 세션 표·fullscan 세션 기록뿐
#   W2-9 경로 B API = 모듈 값, W2-10 화면 캡처(신호 분석)
# W5 검사(모델 성능 분석, 10명 LOSO 연구 집계, 부분 결과)
#   W5-1 조합 값 = 독립 연구 집계(출처 폴더 직접 읽기 + model_nested.aggregate, 정확), 완료 조합·checkpoint 수 같음
#   W5-2 기존 연구 산출물(주 비교 보조·병렬 측정 summary, 11:42 부분 집계, 주 비교 primary.csv)과 같음
#   W5-3 짝 차이·환자별 지표 = 독립 집계, 주 비교 1행만 primary
#   W5-4 미완료 조합 = 값 없이 상태만
#   W5-5 선행 시간 = 독립 재계산, 다시 센 사건 수 = checkpoint events
#   W5-6 본실험 무결성(기존 파일 변경 0, 새 파일은 정상 checkpoint만)
#   W5-7 화면 글(부분 결과·선정 보류·구분 문구, 순위·최적 선정·확률 표현 없음), W5-8 캡처 1440·1920
# W6 검사(Phase 2 2026-11-30, 실제 서버 API의 60개 조합, 시연 환자)
#   W6-0 묶음 있음·해시 = checkpoint, W6-1 API 점수 = checkpoint(1e-12), W6-2 임계값 정확·경보 = 점수 >= 임계값
#   W6-3 백분위 = 저장 기준 독립 계산(정확), W6-4 층 A·B 창 구분
# W7 검사(Phase 2 2026-11-30, 외부 검증 탭 = config.json의 공식 결과 폴더 파일, 실제 서버 --port 8770)
#   W7-0 연결 상태, W7-1 조합 표 6개, W7-2 환자별 표 12개, W7-3 평균 비교 표, W7-4 CSV 6개, W7-5 6개 폭, W7-6 문구
# U2·U3 검사: 각 함수(u2, u3) 주석과 v2/design-notes.md v114·v115 참고
# U4 검사(v116 제품 완성도, 점검 페이지 static/audit.html로 정확한 폭 렌더링)
#   U4-1 반응형 6폭 x 5메뉴(넘침·가로 스크롤·스크립트 오류 0), U4-2 딥링크 복원, U4-3 빠른 연속 조작(늦은 응답 무시)
#   U4-4 오류·미완료·검증 불가 상태, U4-5 AUROC 히트맵 고정 색 범위, U4-6 CSV = API 값, U4-7 문구, U4-8 무결성
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\tests\web_v2_check.py {w1|w2|w3|w4|w5|w5c|w6|u2|u3|u4} --tag <태그> [--port 8771] [--no-screenshot]
#   w3·w4는 --models, --hs로 조합을 나눠 병렬 실행할 수 있다(W6 Phase 2, 판정 기준은 같음). w6은 이미 떠 있는 서버(--port 8770)를 읽는다.
#   출력: results/v2/web_v2_check_<태그>/(checks.csv, run_info.json, 캡처). 폴더가 있으면 중단.
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
sys.path.insert(0, str(REPO / "web"))
import model_nested as MN  # noqa: E402
import infer_data as ID  # noqa: E402
import eval_data as ED  # noqa: E402

PY = REPO / ".venv" / "Scripts" / "python.exe"
EDGE = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"), Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")]
# 캡처는 GPU 사용 headless로 한다. --disable-gpu(소프트웨어 렌더링) 캡처는 그래프 오른쪽에 이전 화면 조각이 든 회색 띠를 남겼다(U1 확인, 화면 배치 문제 아님).
LABEL_CGM_COLS = {"y", "state", "rec_excl", "event", "event_onset", "label_linked", "n_label_rows", "value_mgdl", "raw_value", "glucose",
                  "y_N0", "event_N0", "horizon"}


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


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, cid, name, ok, detail=""):
        self.rows.append(dict(check=cid, name=name, ok=bool(ok), detail=str(detail)))
        print(f"  [{'OK' if ok else '!!'}] {cid} {name} {detail}")


def same_frame(a, b, cols):
    """열별 정확 일치(결측 위치 포함). 출력: (일치 여부, 불일치 열 목록)."""
    bad = []
    for c in cols:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if x.dtype.kind in "fc" or y.dtype.kind in "fc":
            ok = np.array_equal(np.asarray(x, float), np.asarray(y, float), equal_nan=True)
        else:
            ok = np.array_equal(x.astype(str), y.astype(str))
        if not ok:
            bad.append(c)
    return not bad, bad


def get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def start_server(port, patient, extra=()):
    p = subprocess.Popen([str(PY), "-B", str(REPO / "web" / "server.py"), "--port", str(port), "--demo-patient", patient, *extra],
                         cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            s = get(port, "/api/status")
            if s["phase"] in ("ready", "error"):
                return p, s
        except OSError:
            pass
        time.sleep(1)
    return p, dict(phase="timeout")


def w1(args, out, C):
    sets = MN.load_feature_sets()
    cols92 = list(dict.fromkeys(c for k in ("M0", "M1", "M2") for c in sets[k]))
    folds = None
    # 독립 읽기(웹 모듈을 거치지 않음)
    Wf = pd.read_csv(MN.FROZEN / "physiocgm" / "windows.csv.gz", dtype={"patient": str, "session": str, "record": str})
    F0 = pd.read_csv(MN.FROZEN / "physiocgm" / "features_F0.csv.gz", dtype={"patient": str, "session": str, "record": str})
    F1 = pd.read_csv(MN.F1_DIR / "physiocgm" / "features_F1.csv.gz", dtype={"patient": str, "session": str, "record": str})
    F2 = pd.read_csv(MN.F2_DIR / "physiocgm" / "features_F2.csv.gz", dtype={"patient": str, "session": str, "record": str})
    FS = pd.read_csv(ID.FULLSCAN, usecols=["dataset", "patient", "fail_level"], dtype={"patient": str})
    FS = FS[FS.dataset == "physiocgm"]
    D_by, _, _, _ = MN.prepare(["A"], list(MN.HORIZONS), ["M0", "M1", "M2"])
    folds = MN.outer_folds(D_by[("A", 30)], "A")
    n_tot, f_bad, r_bad, q_bad = 0, [], [], []
    for p in folds:
        ID.READ_LOG.clear()
        E = ID.PatientECG(p)
        ED.READ_LOG.clear()
        V = ED.PatientEval(p)
        n_tot += len(E.windows)
        if len(E.windows) != int((Wf.patient == p).sum()):
            f_bad.append(f"{p}:창 수")
        # W1-2 특징 정확 일치
        ref = Wf[Wf.patient == p][MN.KEY]
        for T, cs in ((F0, [c for c in cols92 if c.startswith("M0_")]), (F1, [c for c in cols92 if c in F1.columns]),
                      (F2, [c for c in cols92 if c in F2.columns and c not in F1.columns])):
            R = ref.merge(T[MN.KEY + cs], on=MN.KEY, how="left")
            A = E.features.merge(R, on=MN.KEY, how="inner", suffixes=("", "_ref"))
            if len(A) != len(E.features):
                f_bad.append(f"{p}:키")
            for c in cs:
                if not np.array_equal(A[c].to_numpy(float), A[f"{c}_ref"].to_numpy(float), equal_nan=True):
                    f_bad.append(f"{p}:{c}")
        # W1-3 연구 모델 행 재현
        for H in MN.HORIZONS:
            L = V.labels_h(H)
            L = L[L.y.isin([0, 1])][MN.KEY + ["y"]]
            J = E.features.merge(L, on=MN.KEY, how="inner")
            Dp = D_by[("A", H)]
            Dp = Dp[Dp.patient == p]
            J = J.sort_values(["t_ns", "session", "win"], kind="mergesort").reset_index(drop=True)
            Dp = Dp.sort_values(["t_ns", "session", "win"], kind="mergesort").reset_index(drop=True)
            if len(J) != len(Dp):
                r_bad.append(f"{p}/H{H}:행 {len(J)} vs {len(Dp)}")
                continue
            ok, bad = same_frame(J, Dp, MN.KEY + ["t_ns", "tier", "y"] + cols92)
            if not ok:
                r_bad.append(f"{p}/H{H}:{bad[:3]}")
        # W1-6 품질
        if len(E.quality) != int((FS.patient == p).sum()) or int((E.quality.category == "pass").sum()) != len(E.windows) \
                or E.quality.loc[E.quality.category == "pass", "tier"].isna().any() or E.quality.loc[E.quality.category != "pass", "tier"].notna().any():
            q_bad.append(p)
        # W1-4 분리(환자마다)
        # 파일 이름·상위 폴더로 판정(경로 전체 문자열은 데이터셋 폴더 'physiocgm'에 'cgm'이 들어 있어 쓰지 않음, w1_20261127_a에서 오탐 확인)
        bad_files = [f for f in ID.READ_LOG if Path(f).name.lower().startswith("labels") or "cgm_observations" in Path(f).name.lower()
                     or "hypo_runs" in Path(f).name.lower() or "unit4" in Path(f).parent.name.lower()]
        bad_cols = [c for c in list(E.windows.columns) + list(E.features.columns) + list(E.quality.columns)
                    if c in LABEL_CGM_COLS or "cgm" in c.lower() or "glucose" in c.lower()]
        if bad_files or bad_cols:
            C.add("W1-4", f"분리 위반 {p}", False, f"logs={ID.READ_LOG} cols={bad_cols}")
    C.add("W1-1", "추론용 창 수 = 동결 창(10명)", not [b for b in f_bad if "창 수" in b] and n_tot == len(Wf), f"합 {n_tot} / 동결 {len(Wf)}")
    C.add("W1-2", "추론용 특징 92열 = 동결 F0·F1·F2(정확)", not [b for b in f_bad if "창 수" not in b], f"불일치 {f_bad[:5]}")
    C.add("W1-3", "추론 특징 + 사후 라벨 = 연구 모델 행(10명 x 4지평, 정확)", not r_bad, f"불일치 {r_bad[:5]}")
    C.add("W1-6", "품질 판정 창 = fullscan, 통과 창 = 동결 창, 층 연결", not q_bad, f"불일치 {q_bad}")
    # W1-4 정적 검사: 추론 모듈 코드(주석 제외)
    src = [ln.split("#", 1)[0] for ln in (REPO / "web" / "v2" / "infer_data.py").read_text(encoding="utf-8").splitlines()]
    hits = [ln.strip() for ln in src if any(k in ln for k in ("eval_data", "labels.csv", "cgm_observations", "unit4", "glucose"))]
    C.add("W1-4", "분리: 추론 모듈 읽기 파일·열·코드에 라벨·CGM 없음(10명)", not hits and not [r for r in C.rows if r["check"] == "W1-4" and not r["ok"]],
          f"코드 참조 {hits}")
    # W1-5 사후 검증 자료(시연 환자)
    p = args.patient
    V = ED.PatientEval(p)
    Lr = pd.read_csv(MN.FROZEN / "physiocgm" / "labels.csv.gz", dtype={"patient": str, "session": str, "record": str})
    Lr = Lr[Lr.patient == p].reset_index(drop=True)
    okL, badL = same_frame(V.labels.reset_index(drop=True), Lr, ED.LABEL_COLS)
    Cr = pd.read_csv(ED.CGM_OBS, dtype={"patient": str}, keep_default_na=False, na_values=[""])
    Cr = Cr[(Cr.dataset == "physiocgm") & (Cr.patient == p)]
    Cr = Cr.assign(t_ns=pd.to_datetime(Cr.time).astype("int64")).sort_values("t_ns", kind="mergesort").reset_index(drop=True)
    okC, badC = same_frame(V.cgm, Cr, ["t_ns", "raw_value", "kind", "value_mgdl"])
    C.add("W1-5", f"사후 라벨·CGM = 원래 행({p})", okL and okC and len(V.cgm) == len(Cr),
          f"라벨 {len(V.labels)}행 불일치 {badL}, CGM {len(V.cgm)}/{len(Cr)}행 불일치 {badC}")
    # W1-7 API
    proc, st = start_server(args.port, p)
    try:
        if st.get("phase") != "ready":
            C.add("W1-7", "API 서버 준비", False, st)
            return
        E = ID.PatientECG(p)
        bad = []
        for s in ("M0", "M1", "M2"):
            j = get(args.port, f"/api/infer/features?set={s}")
            K, X = E.set_matrix(s)
            Xa = pd.DataFrame([[np.nan if v is None else v for v in r.values()] for r in j["values"]], columns=j["columns"])
            if j["columns"] != sets[s] or not np.array_equal(Xa.to_numpy(float), X.to_numpy(float), equal_nan=True) \
                    or [r["t_ns"] for r in j["keys"]] != K.t_ns.tolist():
                bad.append(f"features {s}")
        cg = get(args.port, "/api/eval/cgm")
        if [r["t_ns"] for r in cg] != V.cgm.t_ns.tolist() or not np.array_equal(np.array([np.nan if r["value_mgdl"] is None else r["value_mgdl"] for r in cg], float),
                                                                                  V.cgm.value_mgdl.to_numpy(float), equal_nan=True):
            bad.append("cgm")
        lb = get(args.port, "/api/eval/labels?h=30")
        L30 = V.labels_h(30)
        if [r["y"] for r in lb] != L30.y.tolist() or [r["t_ns"] for r in lb] != L30.t_ns.tolist():
            bad.append("labels")
        ov = get(args.port, "/api/infer/overview")
        if ov["n_tierA"] != int((E.windows.tier == "A").sum()) or ov["n_grid"] != len(E.quality) or ov["patient"] != p:
            bad.append("overview")
        cf = get(args.port, "/api/config")
        C.add("W1-7", "API 값 = 모듈 값(특징 3집합·CGM·라벨·요약, 정확)", not bad and cf["demo_patient"] == p, f"불일치 {bad}, 시연 환자 {cf['demo_patient']}")
        if not args.no_screenshot:
            edge = next((e for e in EDGE if e.exists()), None)
            shots = []
            for pg in ("dashboard", "patients"):
                png = out / f"w1_{pg}.png"
                if edge:
                    subprocess.run([str(edge), "--headless=new", "--hide-scrollbars", f"--screenshot={png}", "--window-size=1440,1400",
                                    "--virtual-time-budget=20000", f"http://127.0.0.1:{args.port}/#{pg}"], capture_output=True, timeout=120)
                shots.append(png.exists() and png.stat().st_size > 20_000)
            C.add("W1-8", "화면 캡처(대시보드·환자 데이터)", edge is not None and all(shots), f"{[s for s in shots]}")
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    # 시연 환자 변경 반영(다른 환자로 서버를 띄워 설정만 확인)
    alt = args.alt_patient
    proc, st = start_server(args.port, alt)
    try:
        ok = st.get("phase") == "ready" and get(args.port, "/api/config")["demo_patient"] == alt and get(args.port, "/api/infer/overview")["patient"] == alt
        C.add("W1-7", f"시연 환자 설정 변경 반영(--demo-patient {alt})", ok, st.get("phase"))
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def sel(args, m, H):
    """W6 분할 실행(--models, --hs)에서 이번 실행이 맡은 조합인지. 옵션이 없으면 전부."""
    return (not args.models or m in args.models) and (not args.hs or H in args.hs)


def w3(args, out, C):
    """W3: 저장 LOSO 모델(고정 LR M0·M1, H30)의 실제 추론·임계값·백분위 기준 재현과 API·화면 상태."""
    import models as WM
    # 독립 재계산(W3-4)도 공식 본실험 작업 프로세스와 같은 조건(BLAS 스레드 1개)으로 한다. 스레드 수가 다르면 수렴이 까다로운 LR(M1·M2)의
    # 내부 OOF 점수가 달라져 정확 비교(array_equal)가 실패한다(2026-11-30 W3 p2_w3_lr 16건에서 확인). 비교 기준은 바꾸지 않는다.
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    p = args.patient
    sets = MN.load_feature_sets()
    D_by, _, _, fp_by = MN.prepare(["A"], list(MN.HORIZONS), ["M0", "M1", "M2"])
    E = ID.PatientECG(p)
    combos = [(s, m, H) for s in ("M0", "M1", "M2") for m in MN.MODELS for H in MN.HORIZONS if WM.available(s, m, H, p) and sel(args, m, H)]
    C.add("W3-0", "검증 대상 묶음", len(combos) > 0, [MN.task_id("A", H, s, m, p) for s, m, H in combos])
    api_ref = {}
    for s, m, H in combos:
        tid = MN.task_id("A", H, s, m, p)
        B = WM.Bundle(tid)   # 파일 해시 확인 포함
        ck = json.loads((REPO / B.meta["checkpoint"]).read_text(encoding="utf-8"))
        z = np.load((REPO / B.meta["checkpoint"]).with_suffix(".npz"))
        D = D_by[("A", H)]
        cols = sets[s]
        exp_hash = MN.task_hash("A", H, s, cols, m, p, MN.N_TRIALS, fp_by[("A", H)])
        # W3-1 연구 행 경로: 저장 모델 -> checkpoint 점수
        s_te = B.predict(D.iloc[z["idx_te"]])
        s_tb = B.predict(D.iloc[z["idx_tb"]])
        d1 = max(float(np.max(np.abs(s_te - z["s_te"]))), float(np.max(np.abs(s_tb - z["s_tb"]))) if len(s_tb) else 0.0)
        C.add("W3-1", f"{tid} 저장 모델 점수 = checkpoint(주 평가 {len(s_te)}, 층 B {len(s_tb)}, 1e-12)",
              d1 <= 1e-12 and ck["hash"] == exp_hash == B.meta["task_hash"], f"최대 차 {d1:.2e}, 해시 일치 {ck['hash'] == exp_hash == B.meta['task_hash']}")
        # W3-2 웹 추론 경로(infer_data 동결 특징, 라벨 없음) -> checkpoint 점수
        K, X = E.set_matrix(s)
        sw = B.predict(X)
        ref = D.iloc[np.r_[z["idx_te"], z["idx_tb"]]][MN.KEY].assign(_s=np.r_[z["s_te"], z["s_tb"]])
        J = K.assign(_w=sw).merge(ref, on=MN.KEY, how="inner")
        d2 = float(np.max(np.abs(J._w - J._s)))
        C.add("W3-2", f"{tid} 웹 추론 경로(추론용 특징) = checkpoint 점수(1e-12)", len(J) == len(ref) and d2 <= 1e-12,
              f"맞춘 창 {len(J)}/{len(ref)}, 최대 차 {d2:.2e}, 라벨 없는 창 추가 추론 {len(K) - len(J)}")
        # W3-3 임계값 정확
        thr_ck = float(ck["info"]["thr"])
        C.add("W3-3", f"{tid} 임계값 = checkpoint thr(정확)", B.thr == thr_ck == MN.threshold_q(B.basis), f"{B.thr!r} vs {thr_ck!r}")
        # W3-4 백분위 기준 독립 재계산(같은 파라미터, Optuna 없음): 외부 학습 음성 내부 OOF 점수
        tr, te, tb = MN.fold_masks(D, "A", p)
        Xtr, ytr = D[list(cols)][tr], D.y.to_numpy(int)[tr]
        evtr, Ptr = D.ev_key.to_numpy(object)[tr], D.patient.to_numpy(object)[tr]
        params = json.loads(ck["info"]["params"])
        r = MN.inner_cv(m, params, cols, Xtr, ytr, evtr, Ptr)
        oof = r["oof"]
        if r["skipped"]:
            r2 = MN.inner_cv(m, params, cols, Xtr, ytr, evtr, Ptr, only=set(r["skipped"]))
            oof[np.isnan(oof)] = r2["oof"][np.isnan(oof)]
        neg = np.sort(oof[ytr == 0])
        C.add("W3-4", f"{tid} 백분위 기준 = 학습 음성 내부 OOF 점수만(독립 재계산, 정확)",
              np.array_equal(neg, B.basis) and len(B.basis) == int(ck["info"]["thr_src_rows"]) == int((ytr == 0).sum()) and p not in set(Ptr)
              and np.isfinite(B.basis).all(),
              f"기준 {len(B.basis)}개, 학습 음성 {int((ytr == 0).sum())}, 평가 환자 학습 제외 {p not in set(Ptr)}")
        # W3-5 백분위 정의
        # 정수 개수를 독립 계산(비교 연산)과 정확히 비교하고, 같은 식(100 x 개수 / n)으로 백분위가 정확히 나오는지 본다.
        # w3_20261127_a에서 100 x mean()과 비교해 연산 순서 차이(최대 1.4e-14)로 실패했다. 개수는 모든 창에서 같았다.
        pw = B.pct(sw)
        cnt = np.array([int((B.basis <= v).sum()) for v in sw])
        C.add("W3-5", f"{tid} 백분위 = 100 x 기준 중 점수 이하 개수 / 기준 수(개수 독립 계산과 정확)",
              np.array_equal(np.searchsorted(B.basis, sw, side="right"), cnt) and np.array_equal(pw, 100.0 * cnt / len(B.basis)),
              f"창 {len(sw)}, 범위 {pw.min():.1f}~{pw.max():.1f}")
        # W3-6 입력 열
        bad = [c for c in B.meta["cols"] if any(c.lower().startswith(f) for f in MN.FORBIDDEN_X) or c in LABEL_CGM_COLS]
        C.add("W3-6", f"{tid} 모델 입력 열 = 집합 정의, 금지 열 없음", B.meta["cols"] == list(cols) and not bad, f"{len(cols)}열, 금지 {bad}")
        api_ref[(s, m, H)] = (sw, pw, sw >= B.thr)
    # W3-7 API = 모듈 값, 상태 처리
    proc, st = start_server(args.port, p)
    try:
        if st.get("phase") != "ready":
            C.add("W3-7", "API 서버 준비", False, st)
            return
        bad, state_bad = [], []
        for s in ("M0", "M1", "M2"):
            j = get(args.port, f"/api/infer/predict?set={s}")
            K, _ = E.set_matrix(s)
            if [k["t_ns"] for k in j["keys"]] != K.t_ns.tolist() or len(j["keys"]) != int((E.quality.category == "pass").sum()):
                bad.append(f"{s} 키")
            for c in j["combos"]:
                k = (s, c["model"], c["horizon"])
                if not sel(args, c["model"], c["horizon"]):
                    continue   # 이번 실행에서 나누어 맡지 않은 조합(다른 분할 실행이 검사)
                if k in api_ref:
                    sw, pw, al = api_ref[k]
                    if not (c["bundle"] and np.array_equal(np.array(c["score"]), sw) and np.array_equal(np.array(c["pct"]), pw)
                            and c["alarm"] == al.tolist()):
                        bad.append(str(k))
                elif c["bundle"] or "score" in c or "pct" in c:
                    state_bad.append(str(k))   # 묶음 없는 조합에 값이 있으면 실패(가상 수치 금지)
        C.add("W3-7", "추론 API 값 = 모듈 값(점수·백분위·경보 정확), 묶음 없는 조합은 값 없음", not bad and not state_bad, f"불일치 {bad}, 값 있는 미완료 {state_bad}")
        if not args.no_screenshot:
            edge = next((e for e in EDGE if e.exists()), None)
            shots = []
            for name, url, size in (("dashboard", "#dashboard", "1440,1500"), ("patients", "#patients", "1440,1400"), ("dashboard_narrow", "#dashboard", "390,2400")):
                png = out / f"w3_{name}.png"
                if edge:
                    subprocess.run([str(edge), "--headless=new", "--hide-scrollbars", f"--screenshot={png}", f"--window-size={size}",
                                    "--virtual-time-budget=20000", f"http://127.0.0.1:{args.port}/{url}"], capture_output=True, timeout=120)
                shots.append(png.exists() and png.stat().st_size > 20_000)
            C.add("W3-8", "화면 캡처(대시보드·환자 데이터·좁은 화면)", edge is not None and all(shots), f"{shots}")
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def w6(args, out, C):
    """W6(Phase 2, 2026-11-30): 이미 떠 있는 서버(--port, 기본 8770)의 실제 추론 API가 60개 조합 전부 연구 checkpoint와 같은지.
    서버를 새로 띄우지 않고 API 값만 읽는다. 기준은 W3-2와 같다(점수 1e-12, 임계값 정확, 백분위 정확, 경보 = 점수 >= 임계값).
      W6-0 60개 조합 모두 묶음 있음(가상 값 없음), 해시 = checkpoint 해시
      W6-1 API 점수 = checkpoint 점수(주 평가 층 A·보조 적용 층 B 창 모두 맞춤, 1e-12)
      W6-2 임계값 = checkpoint thr(정확), 경보 = 점수 >= 임계값
      W6-3 백분위 = 100 x 기준 중 점수 이하 개수 / 기준 수(저장 기준 파일 독립 읽기, 정확)
      W6-4 층: checkpoint 주 평가 창 = API 층 A, 층 B 적용 창 = API 층 B"""
    p = args.patient
    port = args.port
    D_by, _, _, _ = MN.prepare(["A"], list(MN.HORIZONS), ["M0", "M1", "M2"])
    sets = ("M0", "M1", "M2")
    api = {s_: get(port, f"/api/infer/predict?set={s_}") for s_ in sets}
    n_bundle = sum(1 for s_ in sets for c in api[s_]["combos"] if c["bundle"])
    C.add("W6-0a", "실제 서버 준비·조합 수", all(len(api[s_]["combos"]) == 20 for s_ in sets) and n_bundle == 60, f"포트 {port}, 묶음 있는 조합 {n_bundle}/60")
    for s_ in sets:
        K = pd.DataFrame(api[s_]["keys"])
        for c in api[s_]["combos"]:
            m, H = c["model"], c["horizon"]
            tid = MN.task_id("A", H, s_, m, p)
            if not c["bundle"]:
                C.add("W6-0", f"{tid} 묶음", False, "묶음 없음(미연동)")
                continue
            cj = REPO / "results" / "v2" / "model_nested_main_A_20261127" / "checkpoints" / f"{tid}.json"
            ck = json.loads(cj.read_text(encoding="utf-8"))
            z = np.load(cj.with_suffix(".npz"))
            D = D_by[("A", H)]
            C.add("W6-0", f"{tid} 묶음 해시 = checkpoint 해시", c["task_hash"] == ck["hash"], f"{c['task_hash'][:12]} / {ck['hash'][:12]}")
            sc = np.array(c["score"], float)
            ref = D.iloc[np.r_[z["idx_te"], z["idx_tb"]]][["session", "record", "win"]].assign(_s=np.r_[z["s_te"], z["s_tb"]],
                                                                                      _cat=["main"] * len(z["idx_te"]) + ["applyB"] * len(z["idx_tb"]))
            J = K.assign(_w=sc).merge(ref, on=["session", "record", "win"], how="inner")
            d = float(np.max(np.abs(J._w - J._s))) if len(J) else float("nan")
            C.add("W6-1", f"{tid} API 점수 = checkpoint(주 평가 {len(z['idx_te'])}, 층 B {len(z['idx_tb'])}, 1e-12)",
                  len(J) == len(ref) and d <= 1e-12, f"맞춘 창 {len(J)}/{len(ref)}, 최대 차 {d:.2e}")
            thr_ck = float(ck["info"]["thr"])
            al = np.array(c["alarm"], bool)
            C.add("W6-2", f"{tid} 임계값 = checkpoint(정확), 경보 = 점수 >= 임계값", c["thr"] == thr_ck and np.array_equal(al, sc >= thr_ck),
                  f"{c['thr']!r} vs {thr_ck!r}, 경보 {int(al.sum())}/{len(al)}")
            basis = np.load(task_basis_path(tid))["oof_train_neg_sorted"]
            cnt = np.array([int((basis <= v).sum()) for v in sc])
            C.add("W6-3", f"{tid} 백분위 = 100 x 기준 중 점수 이하 개수 / 기준 수(정확)", np.array_equal(np.array(c["pct"], float), 100.0 * cnt / len(basis))
                  and len(basis) == int(ck["info"]["thr_src_rows"]) == c["n_basis"], f"기준 {len(basis)}개, 범위 {min(c['pct']):.1f}~{max(c['pct']):.1f}")
            tier = J   # K(API 키)에 이미 tier 열이 있어 병합 결과 J가 그대로 층 정보를 가진다
            okt = bool(((tier._cat == "main") == (tier.tier == "A")).all())
            C.add("W6-4", f"{tid} 층: 주 평가 = 층 A, 보조 적용 = 층 B", okt, f"층 A {int((tier.tier == 'A').sum())}, 층 B {int((tier.tier == 'B').sum())}")


def task_basis_path(tid):
    return REPO / "data" / "processed" / "v2" / "web_models" / tid / "basis.npz"


def w7(args, out, C):
    """W7(Phase 2, 2026-11-30): 이미 떠 있는 서버(--port, 기본 8770)의 모델 성능 분석 '외부 검증' 탭이 config.json의 공식 결과 폴더 파일과 같은지.
    웹 코드·서버 API를 거치지 않고 공식 CSV를 직접 읽어 기대 화면 글을 만들고, 점검 모드(?audit=ext)가 기록한 화면 값과 비교한다.
      W7-0 공식 결과 연결 상태(ready)·폴더 자체 검사 전부 통과
      W7-1 조합 표 6개(집합 3 x 평가 대상 2) 화면 글 = 공식 ext_combo·int_vs_ext 값(결측은 '산출 안 됨')
      W7-2 환자별 표 12개(집합 3 x 지평 4), 평가 불가 사유 표시
      W7-3 내부·외부 평균 비교 표 = group_means
      W7-4 CSV 내보내기 6개 = 공식 값(1e-12, 결측은 빈 칸)
      W7-5 6개 폭 화면 넘침·가로 스크롤·스크립트 오류 0
      W7-6 금지 표현(최고·최적·1위 등) 없음, 확률 아님 안내 있음
    숫자 문자열은 JavaScript toFixed와 같은 규칙(정확히 동점이면 올림)으로 만든다."""
    import html as _html
    import math
    import re as _re
    from decimal import ROUND_HALF_UP, Decimal
    cfg = json.loads((REPO / "web" / "v2" / "config.json").read_text(encoding="utf-8"))
    fol = REPO / cfg.get("external_result", "__none__")
    j = get(args.port, "/api/eval/external")
    C.add("W7-0", "외부 검증 공식 결과 연결(ready)·폴더 자체 검사 전부 통과", j.get("state") == "ready" and j["checks"]["n_ok"] == j["checks"]["n"] and fol.exists(),
          f"{j.get('state')} {j.get('checks')} {cfg.get('external_result')}")
    if j.get("state") != "ready":
        return
    CB, IV = pd.read_csv(fol / "ext_combo.csv"), pd.read_csv(fol / "int_vs_ext.csv")
    PT, GM = pd.read_csv(fol / "ext_patient.csv", dtype={"patient": str}), pd.read_csv(fol / "group_means.csv")
    NA = "산출 안 됨"
    MODELS_ = [("lr_fixed", "고정 LR", "고정 Logistic Regression"), ("lr_tuned", "튜닝 LR", "튜닝 Logistic Regression"), ("rf", "Random Forest", "Random Forest"),
               ("xgb", "XGBoost", "XGBoost"), ("lgbm", "LightGBM", "LightGBM")]
    HS_ = [15, 30, 45, 60]
    isn = lambda v: v is None or (isinstance(v, float) and math.isnan(v))  # noqa: E731
    jsfix = lambda v, d: str(Decimal(float(v)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))  # noqa: E731
    f_ = lambda v, d=3: NA if isn(v) else jsfix(v, d)  # noqa: E731
    fi_ = lambda v: "–" if isn(v) else str(int(v))  # noqa: E731

    def ci_(v, lo, hi):
        return NA if isn(v) else jsfix(v, 3) + (f" [{jsfix(lo, 3)}, {jsfix(hi, 3)}]" if not isn(lo) and not isn(hi) else "")
    a = u4_audit(args.port, 1440, "performance?tab=external", "ext", 90000)
    T = a and a.get("extTest")
    if not T or T.get("err"):
        C.add("W7-1", "화면 기록(?audit=ext)", False, T and T.get("err") or "기록 없음")
        return
    bad1, bad2, bad3, bad4 = [], [], [], []
    for key, rows in T["tables"].items():
        s_, ev = key.split("|")
        exp = []
        for m, sh, _ in MODELS_:
            for H in HS_:
                r = CB[(CB.eval_set == ev) & (CB.set == s_) & (CB.model == m) & (CB.horizon == H)].iloc[0]
                i = IV[(IV.set == s_) & (IV.model == m) & (IV.horizon == H)]
                cells = [sh, f"{H}분", f"{fi_(r.n_pos)} / {fi_(r.n_rows)}", f"{fi_(r.n_pat_eval)} / {fi_(r.n_patients)}", ci_(r.macro_auroc, r.macro_lo, r.macro_hi),
                         ci_(r.auroc, r.auroc_lo, r.auroc_hi), f_(r.auprc), f_(r.lift, 2), f_(r.brier)]
                if ev == "main":
                    dv = NA if (len(i) == 0 or isn(i.iloc[0].diff_auroc)) else (("+" if i.iloc[0].diff_auroc >= 0 else "") + jsfix(i.iloc[0].diff_auroc, 3))
                    cells += [f_(r.R30_det_rate), f_(r.R30_fa_per_h, 2), f_(r.R30_ppv), f_(i.iloc[0].int_auroc) if len(i) else NA, dv]
                exp.append(cells)
        if rows != exp:
            bad1.append(f"{key}: 다른 행 {sum(1 for x, y in zip(rows, exp) if x != y)}, 행 수 {len(rows)}/{len(exp)}")
    C.add("W7-1", f"조합 표 {len(T['tables'])}개 화면 글 = 공식 ext_combo·int_vs_ext(결측 '산출 안 됨')", not bad1 and len(T["tables"]) == 6, bad1 or "120행 일치")
    pats = sorted(set(PT.patient))
    for key, rows in T["patients"].items():
        s_, h = key.split("|")
        exp = []
        for p_ in pats:
            q = PT[(PT.set == s_) & (PT.horizon == int(h)) & (PT.patient == p_) & (PT.eval_set == "main")]
            r0 = q.iloc[0]
            okp = r0.status == "정상"
            stt = "평가 가능" if okp else (f"{r0.status}({r0.reason})" if isinstance(r0.reason, str) and r0.reason else str(r0.status))
            cells = [p_, stt, fi_(r0.n_pos), fi_(r0.n_neg)]
            for m, _, _ in MODELS_:
                x = q[q.model == m].iloc[0]
                cells.append(NA if (isn(x.auroc) and okp) else ("평가 불가" if isn(x.auroc) else jsfix(x.auroc, 3)))
            exp.append(cells)
        if rows != exp:
            bad2.append(f"{key}: 다른 행 {sum(1 for x, y in zip(rows, exp) if x != y)}")
    C.add("W7-2", f"환자별 표 {len(T['patients'])}개 = 공식 ext_patient(평가 불가 사유 표시)", not bad2 and len(T["patients"]) == 12, bad2 or "일치")
    lab = {"model": "모델", "set": "특징 집합", "horizon": "예측 지평"}
    full = {m: fl for m, _, fl in MODELS_}
    exp = []
    for g in GM.itertuples():
        nm = "60개 조합 전체" if g.group == "all" else f"{lab[g.group]}: " + (full[g.value] if g.group == "model" else f"{g.value}분" if g.group == "horizon" else str(g.value))
        exp.append([nm, str(int(g.n)), f_(g.int_macro_auroc), f_(g.ext_macro_auroc), f_(g.int_auroc), f_(g.ext_auroc), f_(g.diff_auroc)])
    C.add("W7-3", "내부·외부 평균 비교 표 = 공식 group_means", T["groups"] == exp, f"{len(exp)}행")
    for key, tab in T["csv"].items():
        s_, ev = key.split("|")
        if not tab or len(tab) != 21 or len(tab[0]) != 25:
            bad4.append(f"{key}: 형식")
            continue
        k = 1
        for m, _, fl in MODELS_:
            for H in HS_:
                r = CB[(CB.eval_set == ev) & (CB.set == s_) & (CB.model == m) & (CB.horizon == H)].iloc[0]
                i = IV[(IV.set == s_) & (IV.model == m) & (IV.horizon == H)]
                vals = [r.n_rows, r.n_pos, r.n_events, r.n_patients, r.n_pat_eval, r.macro_auroc, r.macro_lo, r.macro_hi, r.auroc, r.auroc_lo, r.auroc_hi, r.auprc, r.prevalence,
                        r.lift, r.brier, r.R30_det_rate, r.R30_fa_per_h, r.R30_ppv, i.iloc[0].int_auroc if (ev == "main" and len(i)) else None,
                        i.iloc[0].diff_auroc if (ev == "main" and len(i)) else None]
                row = tab[k]
                k += 1
                if row[3] != fl or row[4] != H or any((isn(e) and g not in (None, "")) or (not isn(e) and (g is None or abs(float(g) - float(e)) > 1e-12)) for g, e in zip(row[5:], vals)):
                    bad4.append(f"{key} {fl} {H}")
    C.add("W7-4", "CSV 내보내기 6개 = 공식 값(1e-12, 결측은 빈 칸)", not bad4 and len(T["csv"]) == 6, bad4[:6] or "120행 일치")
    from concurrent.futures import ThreadPoolExecutor
    ws = (1920, 1440, 1280, 1024, 768, 390)
    with ThreadPoolExecutor(3) as ex_:
        R = list(zip(ws, ex_.map(lambda w_: u4_audit(args.port, w_, "performance?tab=external"), ws)))
    bad5 = [f"@{w_}: {'기록 없음' if not x else (x['n_over'], x.get('scrollX'), x['errors'][:2])}" for w_, x in R if not x or x["n_over"] or x.get("scrollX") or x["errors"]]
    C.add("W7-5", "외부 검증 탭 6개 폭: 화면 밖 넘침 0·가로 스크롤 0·스크립트 오류 0", not bad5, bad5 or "6개 폭 통과")
    edge = next((e for e in EDGE if e.exists()), None)
    txt = ""
    if edge:
        r = subprocess.run([str(edge), "--headless=new", "--dump-dom", "--window-size=1440,3000", "--virtual-time-budget=40000", f"http://127.0.0.1:{args.port}/#performance?tab=external"],
                           capture_output=True, timeout=240)
        dom = r.stdout.decode("utf-8", "ignore")
        m_ = _re.search(r'<div id="p-ext"[^>]*>(.*)', dom, _re.S)
        txt = _re.sub(r"\s+", " ", _re.sub(r"<[^>]+>", " ", _html.unescape(m_.group(1)))) if m_ else ""
    ban = ["최고 성능", "최적 모델", "최적 지평", "1위", "가장 좋은", "추천 모델", "우수한 모델", "최고 모델"]
    hit = [w_ for w_ in ban if w_ in txt]
    C.add("W7-6", "외부 검증 탭 글: 금지 표현 없음, '확률이 아닙니다' 안내·통계 검정 안 함·결측 구분('산출 안 됨'·'평가 불가') 있음",
          bool(txt) and not hit and "확률이 아닙니다" in txt and "통계 검정을 하지 않았" in txt and "평가 불가" in txt, f"글 {len(txt)}자, 금지어 {hit}")


def w4(args, out, C):
    """W4: 사후 검증(추론 점수 + 라벨·사건 표)의 사건 단위 평가가 연구 결과(checkpoint events)와 같은지, 평가 제외 구분, API·화면."""
    import models as WM
    import verify as VF
    p = args.patient
    sets = MN.load_feature_sets()
    D_by, _, _, _ = MN.prepare(["A"], list(MN.HORIZONS), ["M0", "M1", "M2"])
    E = ID.PatientECG(p)
    V = ED.PatientEval(p)
    Ev, n_unc = VF.read_events(p)
    combos = [(s, m, H) for s in ("M0", "M1", "M2") for m in MN.MODELS for H in MN.HORIZONS if WM.available(s, m, H, p) and sel(args, m, H)]
    C.add("W4-0", "검증 대상 묶음", len(combos) > 0, [MN.task_id("A", H, s, m, p) for s, m, H in combos])
    ref_api = {}
    for s, m, H in combos:
        tid = MN.task_id("A", H, s, m, p)
        B = WM.Bundle(tid)
        ck = json.loads((REPO / B.meta["checkpoint"]).read_text(encoding="utf-8"))
        K, X = E.set_matrix(s)
        W = VF.window_table(E.quality, K, B.predict(X), V.labels_h(H))
        D = D_by[("A", H)]
        Dm = D[(D.patient == p) & (D.eval_set == "main")].sort_values(["t_ns", "session", "win"], kind="mergesort").reset_index(drop=True)
        bad_r, cmp_rows = [], []
        for R in MN.REFRACT:
            summ, ev_rows, M = VF.evaluate(W, B.thr, p, R)
            mine = dict(n_events=summ["n_events_eval"], n_detected=summ["n_detected"], n_fired=summ["n_fired"], n_true_alarm=summ["n_true_alarm"],
                        n_false_alarm=summ["n_false_alarm"], neg_hours=summ["neg_hours"])
            ref = {k: v for k, v in ck["events"][str(R)].items() if k != "error"}
            cmp_rows.append(f"R{R} 사건 {mine['n_events']} 탐지 {mine['n_detected']} 경보 {mine['n_fired']} 오경보 {mine['n_false_alarm']}")
            if mine != ref or ck["events"][str(R)]["error"]:
                bad_r.append(f"R{R}: {mine} vs {ref}")
            ref_api[(s, m, H, R)] = mine
        C.add("W4-1", f"{tid} 웹 사건 평가 = 연구 checkpoint 사건 결과(R15·R30·R60, 정확)", not bad_r, "; ".join(bad_r) or " / ".join(cmp_rows))
        # W4-2 평가 입력 행 = 연구 주 평가 행(키·시각·y·사건 키·사건 시작), 점수 = checkpoint s_te
        summ, ev_rows, M = VF.evaluate(W, B.thr, p, 30)
        Mr = M.reset_index(drop=True)
        z = np.load((REPO / B.meta["checkpoint"]).with_suffix(".npz"))
        Sref = D.iloc[z["idx_te"]][MN.KEY].assign(_s=z["s_te"])
        J = Mr.merge(Sref, on=["session", "record", "win"], how="left")
        ok_rows = len(Mr) == len(Dm) and all(np.array_equal(Mr[c].to_numpy(), Dm[c].to_numpy()) for c in ("session", "win", "t_ns", "ev_key", "onset_ns")) \
            and np.array_equal(Mr.y.to_numpy(int), Dm.y.to_numpy(int))
        d = float(np.max(np.abs(J.score - J._s)))
        C.add("W4-2", f"{tid} 평가 행 = 연구 주 평가 행(키·시각·y·사건 키·시작 정확), 점수 = checkpoint(1e-12)", ok_rows and d <= 1e-12,
              f"행 {len(Mr)}/{len(Dm)}, 점수 최대 차 {d:.2e}")
        # W4-3 평가 구분: 격자 전체를 겹침 없이 나누고, 제외 창은 평가 요약에 들어가지 않음
        cc = W.eval_cat.value_counts().to_dict()
        q_fail = int((E.quality.category != "pass").sum())
        okc = sum(cc.values()) == len(E.quality) and cc.get("ecg_fail", 0) == q_fail and cc.get("tier_b", 0) == int((E.windows.tier == "B").sum()) \
            and cc.get("pos", 0) + cc.get("neg", 0) == len(Dm) == summ["n_windows"] \
            and cc.get("cgm_excl", 0) == int(((W.tier == "A") & (W.category == "pass") & (W.y == -1)).sum()) \
            and W.loc[W.eval_cat == "ecg_fail", "score"].isna().all() and W.loc[W.eval_cat != "ecg_fail", "score"].notna().all()
        C.add("W4-3", f"{tid} 평가 구분(ECG 품질 미통과·층 B·CGM 기반 제외·평가 음성·양성) 격자 분할, 제외 창은 평가 요약 밖", okc, cc)
        # W4-4 사건 표: 평가 사건 = patient_eval 사건, 첫 경보·선행 시간 일치, 평가 제외 사건에 성패 값 없음
        rows, n_out = VF.event_table(Ev, ev_rows, M, W, H, p)
        by = {r["event"]: r for r in ev_rows}
        bad_e = []
        for r in rows:
            k = f"{p}:{r['event']}"
            if r["evaluable"]:
                e = by[k]
                if (r["result"] == "예측 성공") != e["detected"] or (e["detected"] and r["lead_min"] != e["lead_min"]):
                    bad_e.append(r["event"])
                if e["detected"] and (r["onset_ns"] - r["first_alarm_ns"]) / VF.MIN_NS != e["lead_min"]:
                    bad_e.append(f"{r['event']} 첫 경보")
            elif r["lead_min"] is not None or r["first_alarm_ns"] is not None or r["result"] != "평가 제외":
                bad_e.append(f"{r['event']} 제외에 값")
        n_eval = sum(r["evaluable"] for r in rows)
        C.add("W4-4", f"{tid} 사건 표 = 연구 사건 판정(예측 성공·미탐지·선행 시간), 평가 제외 사건 값 없음",
              not bad_e and n_eval == summ["n_events_eval"], f"표 {len(rows)}행(평가 {n_eval}), 기록 기간 밖 {n_out}, 시작 불확실 {n_unc}, 불일치 {bad_e}")
    # W4-5 분리: 추론 API 응답에 라벨·CGM 필드 없음, 추론 모듈이 verify를 참조하지 않음
    src = [ln.split("#", 1)[0] for ln in (REPO / "web" / "v2" / "infer_data.py").read_text(encoding="utf-8").splitlines()]
    hits = [ln.strip() for ln in src if "verify" in ln or "eval_data" in ln]
    proc, st = start_server(args.port, p)
    try:
        if st.get("phase") != "ready":
            C.add("W4-6", "API 서버 준비", False, st)
            return
        leak = []
        for s in ("M0", "M1", "M2"):
            j = get(args.port, f"/api/infer/predict?set={s}")
            # 창별 키에는 예외 없이 검사한다. 조합 단위 'horizon'은 모델 식별값(학습 지평)이라, 값이 그 조합의 모델 지평과 같을 때만 허용한다
            # (w4_20261128_a에서 라벨 열 이름 목록과 겹쳐 실패, 창별 라벨 값이 아님을 값 대조로 확인하도록 바꿈)
            bad_h = [c for c in j["combos"] if c.get("horizon") not in MN.HORIZONS]
            names = set(j["keys"][0]) | {k for c in j["combos"] for k in c if k != "horizon"} | set(j)
            leak += sorted(n for n in names if n in LABEL_CGM_COLS or "cgm" in n.lower() or n in ("state", "event")) + [f"horizon 값 {c.get('horizon')}" for c in bad_h]
            if len({(c["model"], c["horizon"]) for c in j["combos"]}) != len(MN.MODELS) * len(MN.HORIZONS):
                leak.append("조합 수")
        C.add("W4-5", "분리: 추론 API 응답에 라벨·CGM 필드 없음, 추론 모듈 코드가 사후 검증 모듈을 참조하지 않음", not leak and not hits,
              f"필드 {sorted(set(leak))}, 코드 {hits}")
        # W4-6 사후 검증 API = 모듈 값, 미완료 조합은 값 없음
        bad, bad_state = [], []
        for s in ("M0", "M1", "M2"):
            for m in MN.MODELS:
                for H in MN.HORIZONS:
                    for R in MN.REFRACT:
                        if (s, m, H, R) in ref_api:
                            j = get(args.port, f"/api/eval/verify?set={s}&model={m}&h={H}&r={R}")
                            if not (j["available"] and j["match"] and j["web"] == ref_api[(s, m, H, R)] and j["web"] == j["research"]):
                                bad.append(f"{s}/{m}/H{H}/R{R}")
                        elif R == 30 and sel(args, m, H):   # 분할 실행에서 맡지 않은 조합(묶음 있음)은 다른 분할이 검사
                            j = get(args.port, f"/api/eval/verify?set={s}&model={m}&h={H}&r={R}")
                            if j["available"] or "summary" in j or "windows" in j:
                                bad_state.append(f"{s}/{m}/H{H}")
        C.add("W4-6", "사후 검증 API = 모듈 값 = 연구 결과(묶음 있는 조합 x 불응기 3), 미완료 조합은 값 없이 상태만", not bad and not bad_state,
              f"불일치 {bad}, 값 있는 미완료 {bad_state}")
        if not args.no_screenshot:
            edge = next((e for e in EDGE if e.exists()), None)
            png = out / "w4_verify.png"
            if edge:
                subprocess.run([str(edge), "--headless=new", "--hide-scrollbars", f"--screenshot={png}", "--window-size=1440,1800",
                                "--virtual-time-budget=25000", f"http://127.0.0.1:{args.port}/#verify"], capture_output=True, timeout=120)
            C.add("W4-7", "화면 캡처(예측 결과 검증)", edge is not None and png.exists() and png.stat().st_size > 20_000, str(png.name))
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def w2(args, out, C):
    """W2: 원본 ECG 직접 추론(경로 B) = 연구 품질 판정·R피크·HRV·저장 모델 점수(경로 A·checkpoint), 미래 미사용, 필요한 구간만 읽기, 분리, API·화면."""
    import models as WM
    p = args.patient
    opened, cap = [], [False]

    def hook(ev, a):   # 경로 B 계산 중 연 파일 기록(분리 검사)
        if cap[0] and ev == "open" and a and isinstance(a[0], (str, Path)):
            opened.append(str(a[0]))
    sys.addaudithook(hook)
    sets = MN.load_feature_sets()
    D_by, _, _, _ = MN.prepare(["A"], list(MN.HORIZONS), ["M0", "M1", "M2"])
    E = ID.PatientECG(p)
    cap[0] = True
    import raw_path as RP
    rp = RP.RawPatient(p)
    cap[0] = False
    FW = RP.fullscan_rows(p)
    bundles = {(s, m, H): WM.Bundle(WM.available(s, m, H, p)) for s in ("M0", "M1", "M2") for m in MN.MODELS for H in MN.HORIZONS
               if WM.available(s, m, H, p)}
    cases = RP.pick_cases(FW)
    names = [n for n, _, _ in cases]
    C.add("W2-0", "검증 사례(사전 규칙, 시간순 첫 창): 층 A·층 B·L0~L3·세션 시작·재시도·세션 끝", len(cases) >= 10 and all(
        any(k in n for n in names) for k in ("층 A", "층 B", "L0", "L1", "L2", "L3", "세션 시작", "재시도", "세션 끝")),
        "; ".join(f"{n} = {s}/{w}" for n, s, w in cases) + "; 다른 세션 중복 창은 이 환자에 없음" * (not any("중복" in n for n in names)))
    R = []
    for name, ses, win in cases:
        cap[0] = True
        res = RP.analyze(rp, ses, win)
        cap[0] = False
        ref = FW[(FW.session == ses) & (FW.win == win)].iloc[0]
        fw = E.windows[(E.windows.session == ses) & (E.windows.win == win)]
        ff = E.features[(E.features.session == ses) & (E.features.win == win)]
        R.append((name, ses, win, res, RP.compare_all(res, ref, fw.iloc[0] if len(fw) else None, ff.iloc[0] if len(ff) else None, bundles, sets)))
    pd.DataFrame([dict(case=n, session=s, win=w, fail_level=r["quality"]["fail_level"], read=r["read"]["mode"],
                       **{k: v for k, v in c.items() if k not in ("feature_rows", "scores")}, **{f"t_{k}": v for k, v in r["timing"].items()})
                  for n, s, w, r, c in R]).to_csv(out / "w2_cases.csv", index=False, encoding="utf-8")
    # W2-1 품질 판정 전체 열 정확(fullscan 세션별 1차 출력)
    bad = [f"{n}: {c['quality_bad'][:5]}" for n, _, _, _, c in R if not c["quality_ok"]]
    C.add("W2-1", "품질 판정 = 연구 fullscan(창 표 전체 열, 수치 포함 정확)", not bad,
          "; ".join(bad) or f"{len(R)}창 x {R[0][4]['n_quality_cols']}열, 판정 " + ", ".join(sorted({r['quality']['fail_level'] for _, _, _, r, _ in R})))
    # W2-1b 참고: windows_all.csv(합쳐 다시 쓴 파일)와의 끝자리 차이 수(정확 대조 기준이 아님, 보고만)
    FA = RP.fullscan_rows(p, source="all")
    nd, dmax = 0, 0.0
    for _, ses, win, r, _ in R:
        ra = FA[(FA.session == ses) & (FA.win == win)].iloc[0]
        for col in ra.index:
            if col != "t_ns" and not RP._same(str(ra[col]), r["quality"].get(col)):
                nd += 1
                try:
                    dmax = max(dmax, abs(float(ra[col]) - float(r["quality"][col])) / max(abs(float(ra[col])), 1e-300))
                except (TypeError, ValueError):
                    dmax = np.inf
    C.add("W2-1b", "참고: windows_all.csv(세션 파일을 합쳐 다시 쓴 표)와 차이는 실수 끝자리뿐(상대 1e-14 이하)", dmax <= 1e-14,
          f"다른 칸 {nd}개, 최대 상대 차 {dmax:.1e}")
    # W2-2 층·값 없음
    bad = [n for n, _, _, _, c in R if not c["tier_ok"] or (c["tier"] == "" and not c.get("no_value_ok"))]
    C.add("W2-2", "층 = 동결 창 층(층 없는 창은 동결 창에도 없음), 품질 미통과 창은 R피크·특징·점수 없음", not bad,
          "; ".join(f"{n} 층 '{c['tier']}'" for n, _, _, _, c in R) if not bad else bad)
    T = [x for x in R if x[4]["tier"]]
    # W2-3 R피크
    bad = [n for n, _, _, _, c in T if not (c["peaks_ok"] and c["ctx_ok"])]
    C.add("W2-3", "R피크 위치 = 동결 NK 피크(맥락 포함 전체, 정확), 맥락 길이 = 동결 context_s_now", not bad and len(T) >= 3,
          bad or "; ".join(f"{n} {c['n_peaks_all']}개(창 안 {c['n_peaks']})" for n, _, _, _, c in T))
    # W2-4 특징
    bad = [f"{n}: {c['features_bad'][:5]}" for n, _, _, _, c in T if not c["features_ok"]]
    C.add("W2-4", "HRV 특징 = 경로 A(동결 F0·F1·F2, M0∪M1∪M2 열, rtol = atol = 1e-9, 결측 위치 같음)", not bad,
          bad or "; ".join(f"{n} 최대 차 {c['features_dmax']:.1e}" for n, _, _, _, c in T))
    # W2-5 점수·경보·백분위: 경로 B = 경로 A = checkpoint(1e-12)
    bad, rows = [], []
    for n, ses, win, r, c in T:
        for sc in c["scores"]:
            B = bundles[(sc["set"], sc["model"], sc["horizon"])]
            z = np.load((REPO / B.meta["checkpoint"]).with_suffix(".npz"))
            D = D_by[("A", sc["horizon"])]
            pos = np.flatnonzero(((D.patient == p) & (D.session == ses) & (D.win == win)).to_numpy())
            ck = None
            if len(pos) == 1:
                for idx, sv in ((z["idx_te"], z["s_te"]), (z["idx_tb"], z["s_tb"])):
                    h = np.flatnonzero(idx == pos[0])
                    if len(h):
                        ck = float(sv[h[0]])
            dk = abs(sc["b"] - ck) if ck is not None else None
            if not sc["ok"] or (dk is not None and dk > RP.SCORE_TOL):
                bad.append(f"{n} {sc['set']}")
            rows.append(f"{n} {sc['set']}: B-A {sc['diff']:.1e}" + (f", B-ckpt {dk:.1e}" if dk is not None else ", ckpt 행 없음(라벨 제외 창)") +
                        f", 경보 {sc['alarm_b']}")
    C.add("W2-5", "점수 경로 B = 경로 A(1e-12) = checkpoint 점수(있는 창), 경보 판정(원점수 >= 임계값)·백분위 같음", not bad and len(rows) > 0,
          bad or "; ".join(rows))
    # W2-6 미래 미사용: 창 끝 뒤 120초를 함께 읽고 그 부분을 잡음으로 바꿔도 결과가 같음
    n0, s0, w0 = cases[0]
    base = R[0][3]
    sig = rp.signal(s0, w0, extra_after_s=120)
    sess, t_w0, t_w1, t, v, memo = sig
    after = t >= t_w1.value
    v2 = v.copy()
    v2[after] = np.random.default_rng(20261128).normal(2000, 300, int(after.sum())).round()
    r2 = RP.analyze(rp, s0, w0, signal=(sess, t_w0, t_w1, t, v2, memo))
    def eqv(a, b):
        fa, fb = isinstance(a, float), isinstance(b, float)
        return (fa and fb and np.isnan(a) and np.isnan(b)) or a == b
    same_q = set(base["quality"]) == set(r2["quality"]) and all(eqv(base["quality"][k], r2["quality"][k]) for k in base["quality"])
    same = same_q and np.array_equal(base["peaks"], r2["peaks"]) and all(
        (np.isnan(base["features"][k]) and np.isnan(r2["features"][k])) or base["features"][k] == r2["features"][k] for k in base["features"])
    C.add("W2-6", "미래 신호 미사용: 창 끝 뒤 120초를 읽어 잡음으로 바꿔도 품질·피크·특징 정확히 같음, 계산 입력 끝 < 창 끝",
          bool(after.sum() > 0 and same and int(base["t"].max()) < t_w1.value and int(r2["t"].max()) < t_w1.value),
          f"{n0}: 창 뒤 행 {int(after.sum())}개 변경, 계산 입력 마지막 시각 {pd.Timestamp(int(base['t'].max()))} < 창 끝 {t_w1}")
    # W2-7 필요한 구간만 읽기 = 세션 전체 읽기(연구 read_session_full + slice_time)와 같은 행
    sm = rp.sessions.assign(sz=[Path(x).stat().st_size for x in rp.sessions.path])
    sm = sm[sm.session.isin(FW.session.unique())].sort_values("sz")
    chk = [(sm.iloc[0].session, 0), (sm.iloc[0].session, int(FW[FW.session == sm.iloc[0].session].win.max())), (cases[0][1], cases[0][2])]
    bad, msg = [], []
    for ses, win in chk:
        sess, a0, a1, tb, vb, mb = rp.signal(ses, win)
        a = max(a0 - pd.Timedelta(seconds=RP.Q.CONTEXT_S), sess["first"]).value
        tf, vf = RP.Q.read_session_full(sess["path"], [])
        tf, vf = RP.Q.slice_time(tf, vf, a, a1.value, True)
        okr = mb["mode"] == "block" and np.array_equal(tb, tf) and np.array_equal(vb, vf, equal_nan=True)
        if not okr:
            bad.append(f"{ses}/{win}")
        msg.append(f"{ses}/{win}: 블록 {mb['n_read']}행 / 파일 {mb['file_rows']}행")
    C.add("W2-7", "필요한 구간만 읽기(행 번호 블록) = 세션 전체 읽기 후 자르기(연구 방식)와 시각·값 정확히 같음", not bad, bad or "; ".join(msg))
    # W2-8 분리: 경로 B 계산 중 연 파일 = 원본 ECG·v1 세션 표·fullscan 세션 기록뿐, 라벨·CGM·사건 없음. 코드도 사후 모듈을 참조하지 않음
    data_open = sorted({o for o in opened if not o.endswith((".py", ".pyc", ".pyd", ".dll", ".so", ".json.gz")) and "site-packages" not in o
                        and "Python312" not in o and "__pycache__" not in o})
    raw_ecg = [o for o in data_open if "PhysioCGM" in o and o.endswith("_ECG.csv")]
    # 레포 밖 파일(파이썬 표준 라이브러리 zip, matplotlib 글꼴 캐시 등)은 환경 파일로 따로 세어 보고한다. 레포 안 자료는 아래 허용 목록만 허용
    env = [o for o in data_open if o not in raw_ecg and not Path(o).resolve().is_relative_to(REPO.resolve())]
    other = [o for o in data_open if o not in raw_ecg and o not in env]
    allowed = [o for o in other if Path(o).name.endswith("__DONE.json") or Path(o).resolve() == Path(RP.Q.SESSIONS_CSV_BY_DS["physiocgm"]).resolve()]
    rest = [o for o in other if o not in allowed]
    leak = [o for o in data_open if any(k in o.lower() for k in ("label", "cgm_obs", "events", "unit4", "dexcom", "glucose"))]
    src = [ln.split("#", 1)[0] for ln in (REPO / "web" / "v2" / "raw_path.py").read_text(encoding="utf-8").splitlines()]
    hits = [ln.strip() for ln in src if "eval_data" in ln or "verify" in ln or "labels" in ln]
    C.add("W2-8", "분리: 경로 B가 연 자료 = 원본 ECG·v1 세션 표·fullscan 세션 기록뿐(라벨·CGM·사건·기기 다른 파일 없음), 코드가 사후 모듈 참조 없음",
          not rest and not leak and not hits and len(raw_ecg) > 0,
          f"원본 ECG {len(raw_ecg)}개, 세션 표·세션 기록 {len(allowed)}개, 레포 밖 환경 파일 {[Path(o).name for o in env]}, 그 밖 {rest[:5]}, "
          f"라벨·CGM {leak[:3]}, 코드 {hits}")
    # W2-9 API = 모듈 값
    proc, st = start_server(args.port, p)
    try:
        if st.get("phase") != "ready":
            C.add("W2-9", "API 서버 준비", False, st)
            return
        J = get(args.port, "/api/infer/raw/cases")
        bad = [] if [(c["name"], c["session"], c["win"]) for c in J["cases"]] == [(n, s, w) for n, s, w in cases] else ["사례 목록"]
        for n, ses, win, r, c in [R[0]] + [x for x in R if not x[4]["tier"]][:1]:
            j = get(args.port, f"/api/infer/raw?session={ses}&win={win}")
            vals = [None if np.isnan(x) else float(x) for x in r["v"]]
            if j["signal"]["raw"] != vals or len(j["signal"]["t_s"]) != len(r["t"]) or j["tier"] != r["tier"]:
                bad.append(f"{n} 신호·층")
            jc = j["compare"]
            if r["tier"]:
                fb = {f["col"]: f["b"] for f in j["features"]}
                if j["peaks"] != r["peaks"].tolist() or any((fb[k] is None) != bool(np.isnan(r["features"][k])) or (fb[k] is not None and fb[k] != r["features"][k])
                                                            for k in fb):
                    bad.append(f"{n} 피크·특징")
                if not (jc["quality_ok"] and jc["tier_ok"] and jc["peaks_ok"] and jc["features_ok"] and all(s["ok"] for s in jc["scores"])):
                    bad.append(f"{n} 일치 표시")
            elif "peaks" in j or "rr" in j or j["features"] or jc["scores"] or not jc["no_value_ok"]:
                bad.append(f"{n} 품질 미통과 창에 값")
        C.add("W2-9", "경로 B API 값 = 모듈 값(사례 목록, 원본 신호, 피크, 특징, 일치 표시), 품질 미통과 창은 값 없음", not bad, bad or "층 A 창·품질 미통과 창")
        if not args.no_screenshot:
            edge = next((e for e in EDGE if e.exists()), None)
            png = out / "w2_signal.png"
            if edge:
                subprocess.run([str(edge), "--headless=new", "--hide-scrollbars", f"--screenshot={png}", "--window-size=1440,1900",
                                "--virtual-time-budget=40000", f"http://127.0.0.1:{args.port}/#signal"], capture_output=True, timeout=180)
            # 품질 미통과 창 실제 화면(U1: 주소로 사례 지정). 사례 = 시간순 첫 L1 미통과 창(사전 규칙)
            import urllib.parse
            png2 = out / "w2_signal_L1fail.png"
            if edge:
                subprocess.run([str(edge), "--headless=new", "--hide-scrollbars", f"--screenshot={png2}", "--window-size=1440,1500", "--virtual-time-budget=40000",
                                f"http://127.0.0.1:{args.port}/#signal?case={urllib.parse.quote('첫 L1 품질 미통과 창')}"], capture_output=True, timeout=180)
            C.add("W2-10", "화면 캡처(신호 분석 층 A 기본 창, 품질 미통과 L1 창)", edge is not None and png.exists() and png.stat().st_size > 20_000
                  and png2.exists() and png2.stat().st_size > 20_000, f"{png.name}, {png2.name}")
    finally:
        proc.terminate()
        proc.wait(timeout=30)


# ---------------------------------------------------------------- W5(모델 성능 분석, 10명 LOSO 연구 집계)
W5_SOURCES = ("model_nested_main_A_20261127", "model_nested_primary_H30_lrfixed_20261127", "model_nested_par_20261127_rfm0_w6",
              "model_nested_pilot_20261127_w1")   # 등록부 출처 순서(독립 목록)
W5_MAIN = REPO / "results" / "v2" / W5_SOURCES[0]
W5_EV = [f"ev_R{R}_{k}" for R in (15, 30, 60) for k in ("events", "detected", "det_rate", "false_alarm", "fa_per_h", "ppv")]
W5_NUM = ["n_folds", "n_folds_done", "n_rows", "n_pos", "n_neg", "n_events", "n_patients", "n_patients_evaluable", "n_patients_unstable",
          "macro_auroc", "macro_auroc_lo", "macro_auroc_hi", "auroc", "auroc_lo", "auroc_hi", "auprc", "prevalence", "lift", "macro_auprc",
          "median_auprc", "macro_lift", "median_lift", "test_spec"] + W5_EV


def w5_files():
    """본실험 폴더 파일 sha256(감시 기록 resource 제외, 웹 모듈과 독립 구현). 출력: {상대 경로: sha256}."""
    import hashlib
    return {p.relative_to(W5_MAIN).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(W5_MAIN.rglob("*"))
            if p.is_file() and "resource" not in p.relative_to(W5_MAIN).parts}


def w5_eq(a, b):
    """API 값(JSON) = 연구 값(정확). NaN <-> None, 정수·실수·문자열·논리 정확 비교."""
    if b is None or (isinstance(b, float) and np.isnan(b)):
        return a is None
    if isinstance(b, (bool, np.bool_)):
        return a is bool(b)
    if isinstance(b, (int, float, np.integer, np.floating)):
        return a is not None and float(a) == float(b)
    return a == b


def w5(args, out, C):
    import re
    import event_eval as EE
    base = w5_files()
    t_base = time.strftime("%F %T")
    # 독립 집계: 출처 폴더를 순서대로 보며 기대 해시와 같은 checkpoint만(웹 등록부·perf_data를 거치지 않음)
    D_by, _, sets, fp_by = MN.prepare(["A"], list(MN.HORIZONS), ["M0", "M1", "M2"])
    _, by_combo, hashes = MN.make_tasks(D_by, sets, fp_by, ["A"], list(MN.HORIZONS), list(MN.MODELS), None, W5_MAIN)
    proc, s = start_server(args.port, args.patient, ("--perf-cache", str(out / "perf_cache")))
    try:
        if s.get("phase") != "ready":
            C.add("W5-0", "서버 준비", False, s)
            return
        get(args.port, "/api/eval/perf")
        for _ in range(480):   # 40분까지 기다린다(빈 캐시 첫 집계는 600초를 넘는다)
            J = get(args.port, "/api/eval/perf")
            if J.get("phase") in ("ready", "error") and not J.get("recomputing"):
                break
            time.sleep(5)
        if J.get("phase") != "ready":
            C.add("W5-0", "성능 집계 API 준비", False, J.get("error", J.get("phase")))
            return
        res, src = {}, {}
        for tid, h in hashes.items():
            for name in W5_SOURCES:
                c = MN.load_ckpt(REPO / "results" / "v2" / name, tid)
                if c is not None and c[0] == h:
                    res[tid], src[tid] = c[1], name
                    break
        Sx, PTx, PRx, _ = MN.aggregate(W5_MAIN, D_by, by_combo, res)
        complete = sorted((H, st, m) for (a, H, st, m), tids in by_combo.items() if all(t in res for t in tids))
        # W5-1 조합 값 = 독립 집계(정확), 완료 조합 구성 같음
        bad, n_cmp = [], 0
        api_complete = sorted((g["horizon"], g["set"], g["model"]) for g in J["grid"] if g["complete"])
        if api_complete != complete or J["n_complete"] != len(complete) or J["n_results"] != len(res):
            bad.append(f"완료 조합·checkpoint 수 API {len(api_complete)}/{J['n_results']} vs 독립 {len(complete)}/{len(res)}")
        for g in J["grid"]:
            for ev_set, v in g["values"].items():
                r = Sx[(Sx.horizon == g["horizon"]) & (Sx.set == g["set"]) & (Sx.model == g["model"]) & (Sx.eval_set == ev_set)]
                if len(r) != 1:
                    bad.append(f"{g['set']} {g['model']} H{g['horizon']} {ev_set}: 독립 행 {len(r)}")
                    continue
                r = r.iloc[0]
                for k in W5_NUM + ["tune_status", "boot_src"]:
                    if k in r.index:
                        n_cmp += 1
                        if not w5_eq(v.get(k), r[k]):
                            bad.append(f"{g['set']} {g['model']} H{g['horizon']} {ev_set} {k}: {v.get(k)} vs {r[k]}")
        C.add("W5-1", "조합별 성능 값 = 독립 연구 집계(model_nested.aggregate, 정확), 완료 조합·checkpoint 수 같음", not bad,
              bad[:8] or f"완료 {len(complete)}조합 x 평가 대상 2, 값 {n_cmp}개 정확, checkpoint {len(res)}/600")
        # W5-2 기존 연구 산출물과 같음(주 비교 보조·병렬 측정 실행 summary, 11:42 부분 집계 스냅숏)
        bad, n_cmp = [], 0
        refs = [REPO / "results" / "v2" / W5_SOURCES[1] / "summary.csv", REPO / "results" / "v2" / W5_SOURCES[2] / "summary.csv",
                REPO / "results" / "v2" / "model_nested_main_A_20261127_partial" / "20261128_1142" / "summary.csv"]
        for f in refs:
            # 연구 CSV는 실수를 끝자리까지 저장한다. pandas 기본 파서는 왕복 정확이 아니라(마지막 자리 차이) round_trip으로 읽는다(w5_20261128_a 원인)
            R0 = pd.read_csv(f, float_precision="round_trip")
            R0 = R0[R0.complete == True]  # noqa: E712
            for _, r in R0.iterrows():
                g = next((x for x in J["grid"] if x["horizon"] == r.horizon and x["set"] == r.set and x["model"] == r.model), None)
                v = g and g["values"].get(r.eval_set)
                if not v:
                    bad.append(f"{f.parent.name} {r.set} {r.model} H{r.horizon} {r.eval_set}: API 값 없음")
                    continue
                for k in W5_NUM:
                    if k in r.index:
                        n_cmp += 1
                        if not w5_eq(v.get(k), r[k]):
                            bad.append(f"{f.parent.name} {r.set} {r.model} H{r.horizon} {r.eval_set} {k}: {v.get(k)} vs {r[k]}")
        P0 = pd.read_csv(REPO / "results" / "v2" / W5_SOURCES[1] / "primary.csv", float_precision="round_trip").iloc[0]
        pa = [x for x in J["paired"] if x["primary"]]
        if len(pa) != 1 or any(not w5_eq(pa[0][k], P0[k]) for k in ("diff", "lo", "hi", "boot_ok")) or pa[0]["a"] != "M1" or pa[0]["b"] != "M0":
            bad.append(f"주 비교 {pa} vs {P0.to_dict()}")
        C.add("W5-2", "기존 연구 산출물과 같음(주 비교 보조·병렬 측정 summary, 11:42 부분 집계, 사전 지정 주 비교 primary.csv)", not bad,
              bad[:8] or f"값 {n_cmp}개 + 주 비교 차이 {pa[0]['diff']:+.6f} [{pa[0]['lo']:+.6f}, {pa[0]['hi']:+.6f}]")
        # W5-3 짝 차이·환자표 = 독립 집계, 주 비교와 탐색 비교 구분
        bad = []
        prx = PRx.to_dict("records")
        if len(prx) != len(J["paired"]):
            bad.append(f"짝 차이 행 {len(J['paired'])} vs {len(prx)}")
        for a_, b_ in zip(J["paired"], prx):
            if any(not w5_eq(a_[k], b_[k]) for k in ("horizon", "model", "eval_set", "a", "b", "metric", "diff", "lo", "hi", "boot_ok", "primary")):
                bad.append(f"짝 차이 {b_}")
        if sum(x["primary"] for x in J["paired"]) != (1 if len(PRx) and PRx.primary.any() else 0) or J["primary_def"] != MN.PRIMARY:
            bad.append("주 비교 표시")
        ptx = PTx.to_dict("records")
        if len(ptx) != len(J["patients"]):
            bad.append(f"환자표 {len(J['patients'])} vs {len(ptx)}")
        for a_, b_ in zip(J["patients"], ptx):
            if any(not w5_eq(a_[k], b_[k]) for k in ("horizon", "set", "model", "eval_set", "patient", "n_pos", "n_neg", "n_events", "status", "auroc", "auprc", "prevalence", "lift")):
                bad.append(f"환자 {b_['patient']} {b_['set']} {b_['model']} H{b_['horizon']}")
        C.add("W5-3", "짝 차이·환자별 지표 = 독립 집계, 사전 지정 주 비교 1행만 primary 표시", not bad, bad[:8] or f"짝 차이 {len(prx)}행, 환자 {len(ptx)}행")
        # W5-4 미완료 조합은 값 없이 상태만, 폴드 수 = 독립 계산
        bad = []
        for g in J["grid"]:
            tids = by_combo[("A", g["horizon"], g["set"], g["model"])]
            nd = sum(t in res for t in tids)
            if g["n_done"] != nd or g["complete"] != (nd == len(tids)):
                bad.append(f"{g['set']} {g['model']} H{g['horizon']} 폴드 {g['n_done']} vs {nd}")
            if not g["complete"] and (g["values"] or "sources" in g):
                bad.append(f"{g['set']} {g['model']} H{g['horizon']} 미완료인데 값")
        nst = {}
        for g in J["grid"]:
            nst[g["status"]] = nst.get(g["status"], 0) + 1
        C.add("W5-4", "미완료 조합 = 값 없이 상태만, 완료 폴드 수 = 독립 계산", not bad and len(J["grid"]) == 60, bad[:8] or f"60조합 상태 {nst}")
        # W5-5 선행 시간·사건 수: 독립 재계산(event_eval.patient_eval) = API, 다시 센 사건 수 = checkpoint events
        bad, n_l = [], 0
        for (H, st, m) in complete:
            D = D_by[("A", H)]
            g = next(x for x in J["grid"] if x["horizon"] == H and x["set"] == st and x["model"] == m)
            for R in MN.REFRACT:
                lead = []
                for t in by_combo[("A", H, st, m)]:
                    r = res[t]
                    Dte = D.iloc[r["idx_te"]].assign(_s=r["s_te"])
                    tot = dict(n_events=0, n_detected=0, n_fired=0, n_true_alarm=0, n_false_alarm=0)
                    for p, gp in Dte.groupby("patient", sort=True):
                        gp = gp.sort_values("t_ns", kind="mergesort")
                        sm, ev = EE.patient_eval(gp.t_ns.to_numpy("int64"), gp.y.to_numpy(int), gp.ev_key.to_numpy(object),
                                                 gp.onset_ns.to_numpy("int64"), gp._s.to_numpy(float), r["info"]["thr"], R)
                        tot["n_events"] += sm["n_events_eval"]
                        tot["n_detected"] += sm["n_detected"]
                        for k in ("n_fired", "n_true_alarm", "n_false_alarm"):
                            tot[k] += sm[k]
                        lead += [e["lead_min"] for e in ev if e["detected"]]
                    if any(tot[k] != r["events"][str(R)][k] for k in tot):
                        bad.append(f"{t} R{R} 사건 수 != checkpoint")
                L = next((x for x in g["values"]["main"]["lead"] if x["refract"] == R), None)
                v = np.asarray(lead, float)
                exp = dict(n_detected=len(v), lead_median=float(np.median(v)) if len(v) else None, lead_q1=float(np.percentile(v, 25)) if len(v) else None,
                           lead_q3=float(np.percentile(v, 75)) if len(v) else None)
                n_l += 1
                if L is None or not L["events_match"] or any(not w5_eq(L[k], exp[k]) for k in exp):
                    bad.append(f"{st} {m} H{H} R{R} 선행 {L} vs {exp}")
                if len(v) and not ((v > 0).all() and (v <= H).all()):
                    bad.append(f"{st} {m} H{H} R{R} 선행 시간 범위 밖({v.min()}~{v.max()})")
        C.add("W5-5", "선행 시간 = 독립 재계산(event_eval.patient_eval), 다시 센 사건·탐지·경보 수 = checkpoint events, 0 < 선행 <= 지평", not bad,
              bad[:8] or f"{len(complete)}조합 x 불응기 3 = {n_l}행")
        # W5-6 본실험 무결성: 기존 파일 변경·사라짐 0, 새 파일은 정상 checkpoint만(서버 API 보고와 검사 독립 해시 둘 다)
        now = w5_files()
        pat = re.compile(r"^checkpoints/(A_H\d+_M\d_[a-z_]+_[a-z0-9]+)\.(json|npz|tmp\.npz|json\.tmp)$")
        changed = [k for k in base if k in now and now[k] != base[k]]
        missing = [k for k in base if k not in now]
        new = [k for k in now if k not in base]
        other = [k for k in new if not (pat.match(k) and pat.match(k).group(1) in hashes)]
        I = J["integrity"]
        ok = not changed and not missing and not other and I["ok"] and I["n_changed"] == 0 and I["n_missing"] == 0 and I["n_new_other"] == 0
        C.add("W5-6", "본실험 무결성: 기존 파일 변경·사라짐 0, 새 파일은 정상 checkpoint만(검사 독립 해시 + 서버 보고)", ok,
              f"검사 {t_base}~{time.strftime('%T')}: 기준 {len(base)}개, 변경 {len(changed)}, 사라짐 {len(missing)}, 새 checkpoint {len(new) - len(other)}, 그 밖 {other[:5]}; "
              f"서버: 기준 {I['n_base']}개, 변경 {I['n_changed']}, 새 checkpoint {I['n_new_ckpt']}, 그 밖 {I['n_new_other']}")
        if not args.no_screenshot:
            edge = next((e for e in EDGE if e.exists()), None)
            # W5-7 화면 글(렌더링된 DOM): 부분 결과·선정 보류·주 비교/탐색 구분 문구 있음, 순위·최고·최적 선정 표현 없음
            txt = ""
            if edge:
                r = subprocess.run([str(edge), "--headless=new", "--dump-dom", "--window-size=1440,1800", "--virtual-time-budget=30000",
                                    f"http://127.0.0.1:{args.port}/#performance"], capture_output=True, timeout=180)
                dom = r.stdout.decode("utf-8", "ignore")
                i = dom.find('id="page-performance"')
                txt = re.sub(r"<[^>]+>", " ", dom[i:dom.find("</section>", i)]) if i >= 0 else ""
            # 2026-11-30 Phase 2: 본실험이 모두 끝나면(partial 아님) 화면이 쓰는 문구가 바뀐다. 목적(결과 상태·선정 보류를 화면이 밝힘)은 같고 상태별 문구를 본다.
            if J.get("partial"):
                need = ["부분 결과입니다", "본실험이 끝난 뒤 정합니다", "사전 지정 주 비교", "탐색 비교", "+0.065"]
            else:
                need = ["모두 10개 LOSO 폴드를 마쳤습니다", "연구 결정 전", "사전 지정 주 비교", "탐색 비교", "+0.065"]
            ban = ["최고 성능", "최적 모델", "최적 지평", "1위", "가장 좋은", "추천 모델", "확률"]
            miss = [w for w in need if w not in txt]
            hit = [w for w in ban if w in txt]
            C.add("W5-7", "화면 글: 결과 상태(부분 결과 또는 본실험 완료)·선정 보류·주 비교/탐색 구분 있음, 순위·최고·최적 선정·확률 표현 없음", edge is not None and txt and not miss and not hit,
                  f"빠진 문구 {miss}, 금지 표현 {hit}, 글 {len(txt)}자")
            shots = []
            for w, hgt in ((1440, 2100), (1920, 1900)):
                png = out / f"w5_performance_{w}.png"
                if edge:
                    subprocess.run([str(edge), "--headless=new", "--hide-scrollbars", f"--screenshot={png}", f"--window-size={w},{hgt}",
                                    "--virtual-time-budget=30000", f"http://127.0.0.1:{args.port}/#performance"], capture_output=True, timeout=180)
                shots.append(png.exists() and png.stat().st_size > 20_000)
            C.add("W5-8", "화면 캡처(모델 성능 분석 1440px·1920px)", edge is not None and all(shots), "w5_performance_1440.png, w5_performance_1920.png")
    finally:
        proc.terminate()
        proc.wait(timeout=30)


# ---------------------------------------------------------------- W5C(성능 집계 캐시·새 checkpoint 갱신, v113)
def w5c_frames_equal(a, b):
    """표 두 개가 정확히 같은지(열 순서·자료형·값, NaN 위치). 출력: (같음, 설명)."""
    import pandas.testing as pdt
    try:
        pdt.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)
        return True, ""
    except AssertionError as e:
        return False, str(e).splitlines()[0][:200]


def w5c(args, out, C):
    import shutil
    sys.path.insert(0, str(REPO / "web"))
    import perf_data as PF
    import registry as RG
    times = []
    D_by, _, sets, fp_by = MN.prepare(["A"], list(MN.HORIZONS), ["M0", "M1", "M2"])
    _, by_combo, hashes = MN.make_tasks(D_by, sets, fp_by, ["A"], list(MN.HORIZONS), list(MN.MODELS), None, W5_MAIN)
    # 등록부 = 서버와 같은 방식(server.load)
    _, _, hashes_all = MN.make_tasks(D_by, sets, fp_by, ["A"], list(MN.HORIZONS), list(MN.MODELS), None, REPO / "results" / "v2")
    reg = RG.Registry(hashes_all, MN.outer_folds(D_by[("A", 30)], "A"), ("M0", "M1", "M2"), MN.MODELS, MN.HORIZONS)
    # 기준: 연구 집계를 한 번에 전체로(가족 나눔 없음, 캐시 없음)
    t0 = time.perf_counter()
    reg.scan()
    res, _ = PF.load_results(reg)
    complete = sorted(k for k, t in by_combo.items() if all(x in res for x in t))
    Sx, PTx, PRx, PRIMx = MN.aggregate(W5_MAIN, D_by, by_combo, res)
    Lx = PF.lead_table(D_by, by_combo, res, complete)
    t_full = time.perf_counter() - t0
    times.append(dict(case="기준: 전체 한 번에 집계(개선 전 방식)", seconds=round(t_full, 1), n_complete=len(complete), n_results=len(res)))
    # W5C-1 빈 캐시(처음) = 전체 집계와 정확히 같음
    c1 = out / "cache_cold"
    t0 = time.perf_counter()
    P1 = PF.Perf(D_by, sets, fp_by, reg, cache_dir=c1)
    o1 = P1.compute()
    t_cold = time.perf_counter() - t0
    times.append(dict(case="개선 후: 빈 캐시(처음)", seconds=round(t_cold, 1), n_complete=len(o1["complete"]), n_results=o1["results_n"]))

    def same(o, tag):
        bad = []
        if o["results_n"] != len(res) or o["complete"] != complete:
            bad.append(f"{tag} checkpoint·완료 조합 {o['results_n']}/{len(o['complete'])} vs {len(res)}/{len(complete)}")
        for name, ref in (("S", Sx), ("PT", PTx), ("PR", PRx), ("PRIM", PRIMx), ("L", Lx)):
            ok, why = w5c_frames_equal(o[name], ref)
            if not ok:
                bad.append(f"{tag} {name}: {why}")
        return bad
    bad = same(o1, "빈 캐시")
    C.add("W5C-1", "가족 단위 집계(빈 캐시) = 전체 연구 집계 한 번(요약·환자표·짝 차이·주 비교·선행 시간, 열 순서·자료형·값 정확)", not bad,
          bad or f"완료 {len(complete)}조합, 가족 {o1['cache']['n_family']}개 새로 계산, 표 5개 정확 일치")
    # W5C-2 저장된 캐시로 새로 시작(서버 재시작 상황) = 같음, 새 계산 0
    t0 = time.perf_counter()
    P2 = PF.Perf(D_by, sets, fp_by, reg, cache_dir=c1)
    o2 = P2.compute()
    t_warm = time.perf_counter() - t0
    times.append(dict(case="개선 후: 저장된 캐시로 새로 시작(서버 재시작)", seconds=round(t_warm, 1), n_complete=len(o2["complete"]), n_results=o2["results_n"]))
    bad = same(o2, "디스크 캐시")
    if o2["cache"]["n_computed"] != 0 or set(v["source"] for v in o2["cache"]["families"].values()) != {"disk"}:
        bad.append(f"새 계산 {o2['cache']['n_computed']}")
    C.add("W5C-2", "저장된 캐시로 새로 시작 = 같은 값, 다시 계산한 가족 0", not bad, bad or f"가족 {o2['cache']['n_family']}개 모두 디스크, {t_warm:.1f}초")
    # W5C-3 가족 하나만 새로 완료된 상황: 그 가족 캐시를 뺀 복사본 -> 그 가족만 계산, 값 같음
    c3 = out / "cache_incr"
    shutil.copytree(c1, c3)
    fams = sorted(o1["cache"]["families"], key=lambda k: (o1["cache"]["families"][k]["compute_s"], k))
    drop = fams[-1] if fams else None
    if drop:
        for f in c3.glob(f"fam_{drop}_*.pkl"):
            f.unlink()   # 검사 폴더 안 복사본(이 검사가 방금 만든 파일)
    t0 = time.perf_counter()
    P3 = PF.Perf(D_by, sets, fp_by, reg, cache_dir=c3)
    o3 = P3.compute()
    t_incr = time.perf_counter() - t0
    times.append(dict(case=f"개선 후: 가족 1개만 새로 계산({drop})", seconds=round(t_incr, 1), n_complete=len(o3["complete"]), n_results=o3["results_n"]))
    bad = same(o3, "부분 갱신")
    comp = [k for k, v in o3["cache"]["families"].items() if v["source"] == "computed"]
    if comp != ([drop] if drop else []):
        bad.append(f"새로 계산한 가족 {comp} (기대 [{drop}])")
    C.add("W5C-3", "새로 완료된 가족만 다시 계산(나머지 캐시) = 같은 값", not bad, bad or f"{drop}만 계산 {t_incr:.1f}초, 나머지 {o3['cache']['n_reused']}개 재사용")
    # W5C-4 캐시 키: 연구 코드·이 파일·부트스트랩·자료 지문·checkpoint 내용이 바뀌면 키가 바뀜(오래된 값 재사용 방지)
    bad = []
    if fams:
        fam = next(iter(sorted({PF.family_of(c) for c in complete})))
        combos = [c for c in complete if PF.family_of(c) == fam]
        k0 = P1.family_key(fam, combos)
        for field in ("code_sha", "perf_sha", "boot_sha", "n_boot"):
            v0 = P1.version[field]
            P1.version[field] = "x"
            if P1.family_key(fam, combos) == k0:
                bad.append(field)
            P1.version[field] = v0
        sha0 = PF.file_sha
        PF.file_sha = lambda q: "changed" if str(q).endswith(".npz") else sha0(q)
        try:
            if P1.family_key(fam, combos) == k0:
                bad.append("checkpoint npz 내용")
        finally:
            PF.file_sha = sha0
        if P1.family_key(fam, combos) != k0:
            bad.append("되돌린 뒤 키 다름")
    C.add("W5C-4", "캐시 키가 연구 코드·웹 집계 코드·부트스트랩·표본 수·checkpoint 내용 변화에 반응", not bad and bool(fams), bad or "5가지 변화 모두 키 바뀜, 되돌리면 같은 키")
    # W5C-5 실제 새 checkpoint: 20:00 부분 집계 스냅숏(독립 해시 기록)을 장부로 -> 지금 폴더와 대조
    snap = REPO / "results" / "v2" / "model_nested_main_A_20261127_partial" / "20261128_2000" / "main_files_after.csv"
    M = json.loads((snap.parent / "manifest.json").read_text(encoding="utf-8"))
    B0 = pd.read_csv(snap, dtype=str)
    led = out / "ledger_real"
    led.mkdir()
    pd.DataFrame(dict(path=B0.path.str.replace("\\", "/", regex=False), size=B0["size"], sha256=B0.sha256, first_seen=M["time"])).to_csv(led / "ledger.csv", index=False)
    L5 = PF.Ledger(led / "ledger.csv")
    now = PF.main_files()
    indep = w5_files()   # 검사 독립 해시
    t_now = time.strftime("%F %T")
    it = L5.check(now, reg.expected, t_now)
    base = dict(zip(B0.path.str.replace("\\", "/", regex=False), B0.sha256))
    i_changed = sorted(k for k in base if k in indep and indep[k] != base[k])
    i_missing = sorted(k for k in base if k not in indep)
    i_new = sorted(k for k in indep if k not in base)
    i_new_tasks = sorted({k[len("checkpoints/"):-len(".json")] for k in i_new if k.startswith("checkpoints/") and k.endswith(".json")})
    pairs_ok = all(f"checkpoints/{t}.npz" in indep for t in i_new_tasks)
    ok = (it["ok"] and it["n_changed"] == 0 and it["n_missing"] == 0 and it["n_new_other"] == 0 and not i_changed and not i_missing
          and it["new_ckpt_tasks"] == i_new_tasks and len(i_new_tasks) > 0 and pairs_ok and all(t in reg.expected for t in i_new_tasks))
    it2 = PF.Ledger(led / "ledger.csv").check(PF.main_files(), reg.expected, t_now)
    ok = ok and it2["n_new"] <= sum(1 for k in PF.main_files() if k not in now)   # 장부에 더해져 두 번째 확인에서는 새 파일이 아님
    C.add("W5C-5", "실제 새 checkpoint 분류: 20:00 독립 스냅숏 대비 기존 파일 변경·사라짐 0, 새 파일은 기대 작업의 json·npz 짝, 장부에 추가",
          ok, f"스냅숏 {M['time']} {len(base)}개 -> 지금 {len(indep)}개, 변경 {len(i_changed)}, 사라짐 {len(i_missing)}, "
              f"새 checkpoint {len(i_new_tasks)}개 {i_new_tasks[:4]}..., 장부 {it['ledger_n_before']} -> {it['ledger_n_after']}, 두 번째 확인 새 파일 {it2['n_new']}")
    # W5C-6 장부 실패 경우(가짜 입력): 기존 변경·사라짐·기대 밖 파일 = 실패, 실패 시 장부 갱신 없음
    bad = []
    tid = next(iter(reg.expected))
    cases = [("기존 파일 변경", {**now, next(iter(now)): (1, "x")}, False),
             ("기존 파일 사라짐", {k: v for k, v in list(now.items())[1:]}, False),
             ("기대 밖 checkpoint", {**now, "checkpoints/A_H30_M0_rf_zz99.json": (1, "y")}, False),
             ("그 밖 새 파일", {**now, "summary.csv": (1, "z")}, False),
             ("쓰는 중 임시 파일", {**now, f"checkpoints/{tid}.tmp.npz": (1, "t")}, True)]
    for name, fake, want in cases:
        d6 = out / f"ledger_case_{len(bad)}_{abs(hash(name)) % 1000}"
        d6.mkdir()
        Lf = PF.Ledger(d6 / "ledger.csv")
        Lf.check(now, reg.expected, "t0")
        n_before = len(Lf.rows)
        r6 = Lf.check(fake, reg.expected, "t1")
        n_after = len(PF.Ledger(d6 / "ledger.csv").rows)
        if r6["ok"] != want or (not want and n_after != n_before) or (want and n_after != n_before):
            bad.append(f"{name}: ok {r6['ok']}, 장부 {n_before}->{n_after}")
    C.add("W5C-6", "장부 실패 경우(가짜 입력 5): 변경·사라짐·기대 밖·그 밖 = 실패 + 장부 그대로, 임시 파일 = 통과 + 장부에 안 넣음", not bad, bad or "5경우 기대대로")
    # W5C-7 서버: 저장된 캐시로 시작했을 때 첫 요청 -> 준비까지 시간, 화면 자료의 상태 표시 값
    c7 = out / "cache_server"
    shutil.copytree(c1, c7)
    proc, st = start_server(args.port, args.patient, ("--perf-cache", str(c7)))
    try:
        if st.get("phase") != "ready":
            C.add("W5C-7", "서버 준비", False, st)
            return
        t0 = time.perf_counter()
        J = get(args.port, "/api/eval/perf")
        while J.get("phase") != "ready" or J.get("recomputing"):
            if J.get("phase") == "error" or time.perf_counter() - t0 > 600:
                break
            time.sleep(0.5)
            J = get(args.port, "/api/eval/perf")
        t_srv = time.perf_counter() - t0
        times.append(dict(case="개선 후: 서버 첫 요청 -> 준비(저장된 캐시)", seconds=round(t_srv, 1), n_complete=J.get("n_complete"), n_results=J.get("n_results")))
        ws = []
        for _ in range(5):
            t1 = time.perf_counter()
            get(args.port, "/api/eval/perf")
            ws.append(time.perf_counter() - t1)
        times.append(dict(case="개선 후: 준비 뒤 다시 요청(5회 중앙값)", seconds=round(float(np.median(ws)), 3), n_complete=J.get("n_complete"), n_results=J.get("n_results")))
        need = dict(time=J.get("time"), partial=J.get("partial"), n_main_ckpt=J.get("n_main_ckpt"), cache=J.get("cache"), pending=J.get("pending"))
        ok = (J.get("phase") == "ready" and J["partial"] is (J["n_complete"] < J["n_combos"]) and J["cache"]["n_computed"] == 0
              and isinstance(J.get("pending"), int) and J["integrity"]["ok"] and J["time"])
        C.add("W5C-7", "서버(저장된 캐시): 첫 요청 준비 시간, 집계 기준 시각·부분 결과·캐시 사용·새 checkpoint 수 제공", ok,
              f"준비 {t_srv:.1f}초, 다시 요청 {np.median(ws) * 1000:.0f}ms, 기준 {need['time']}, 부분 {need['partial']}, 본실험 checkpoint {need['n_main_ckpt']}, "
              f"재사용 {J['cache']['n_reused']}·계산 {J['cache']['n_computed']}, 새 checkpoint {need['pending']}")
        if not args.no_screenshot:
            edge = next((e for e in EDGE if e.exists()), None)
            txt = ""
            if edge:
                import re
                r = subprocess.run([str(edge), "--headless=new", "--dump-dom", "--window-size=1440,1800", "--virtual-time-budget=20000",
                                    f"http://127.0.0.1:{args.port}/#performance"], capture_output=True, timeout=180)
                dom = r.stdout.decode("utf-8", "ignore")
                i = dom.find('id="page-performance"')
                txt = re.sub(r"<[^>]+>", " ", dom[i:dom.find("</section>", i)]) if i >= 0 else ""
                for w, hgt in ((1440, 2100), (1920, 1900)):
                    subprocess.run([str(edge), "--headless=new", "--hide-scrollbars", f"--screenshot={out / f'w5c_performance_{w}.png'}", f"--window-size={w},{hgt}",
                                    "--virtual-time-budget=20000", f"http://127.0.0.1:{args.port}/#performance"], capture_output=True, timeout=180)
            # 2026-11-30 Phase 2: 본실험이 모두 끝나면 화면 문구가 바뀐다(집계 기준 시각·결과 상태·집계 방법·무결성을 화면이 밝히는 목적은 같음)
            if J.get("partial"):
                need_t = ["집계 기준", J["time"], "부분 결과", "완료 조합", "저장된 집계", "새 정상 checkpoint", "본실험이 끝난 뒤 정합니다"]
            else:
                need_t = ["집계 기준", J["time"], "모두 10개 LOSO 폴드를 마쳤습니다", "집계 방법", "저장 집계", "무결성", "새 파일", "정상 checkpoint", "연구 결정 전"]
            miss = [w for w in need_t if w not in txt]
            shots = all((out / f"w5c_performance_{w}.png").exists() for w in (1440, 1920))
            C.add("W5C-8", "화면: 집계 기준 시각·부분 결과·집계 방법·무결성 표시, 캡처 1440·1920", edge is not None and not miss and shots, f"빠진 문구 {miss}")
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        T = pd.DataFrame(times)
        T.to_csv(out / "response_times.csv", index=False, encoding="utf-8")
        print(T.to_string(index=False))


# ---------------------------------------------------------------- U2(시나리오 정합: 시간 기준·문구·사후 검증 연결·시연 사례, v114)
U2_PROTECTED = ("_key.csv", "_draws.csv", "_rejudge_key.csv", "key_match_detail.csv", "visual_judgment", "rejudge_judgment.csv",
                "display_key.csv", "marks_events.csv", "marks_final.csv")   # 이름만 비교(열지 않음)


def u2_dom(url, w=1440, h=1800):
    """Edge headless로 렌더링한 DOM. 출력: 문자열."""
    edge = next((e for e in EDGE if e.exists()), None)
    r = subprocess.run([str(edge), "--headless=new", "--dump-dom", f"--window-size={w},{h}", "--virtual-time-budget=40000", url], capture_output=True, timeout=240)
    return r.stdout.decode("utf-8", "ignore")


def u2_text(dom, sec):
    """화면 하나(section)의 보이는 글. 출력: 문자열."""
    import re
    # 끝 = 다음 화면 section 시작(보조 글이 안쪽 section을 쓰므로 첫 </section>에서 자르면 안 됨, u2_20261128_a 원인)
    i = dom.find(f'id="page-{sec}"')
    j = dom.find('<section class="page"', i + 10)
    j = j if j > 0 else dom.find("<footer", i)
    body = re.sub(r"<script.*?</script>|<svg.*?</svg>", "", dom[i:j], flags=re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", body)).replace("&amp;", "&")


def u2_attr(dom, el_id, name):
    """요소 id의 data-* 값(html 이스케이프 풀기). 없으면 None."""
    import html
    import re
    m = re.search(rf'id="{el_id}"[^>]*?data-{name}="([^"]*)"', dom) or re.search(rf'data-{name}="([^"]*)"[^>]*?id="{el_id}"', dom)
    return html.unescape(m.group(1)) if m else None


def u2(args, out, C):
    import html
    import re
    iso = lambda ns: pd.Timestamp(int(ns)).strftime("%Y-%m-%d %H:%M:%S")   # noqa: E731
    before = Path(args.before)
    # U2-1 시간 기준: 연구 모델 행 t = 창 끝 = 라벨 시각, 웹 추론 키·품질 격자·검증 창이 같은 t
    D_by, _, sets, fp_by = MN.prepare(["A"], [30], ["M0"])
    D = D_by[("A", 30)]
    Dp = D[D.patient == args.patient]
    # 성능 화면 문구 검사 전 집계 준비: 운영 캐시를 검사 폴더로 복사(운영 장부·캐시는 건드리지 않음). 빈 캐시면 첫 계산 중 화면이 찍힌다(u2_20261128_b 원인)
    import shutil
    shutil.copytree(REPO / "results" / "v2" / "web_v2_perf_cache", out / "perf_cache")
    proc, st = start_server(args.port, args.patient, ("--perf-cache", str(out / "perf_cache")))
    try:
        if st.get("phase") != "ready":
            C.add("U2-0", "서버 준비", False, st)
            return
        P = get(args.port, "/api/infer/predict?set=M0")
        Q = get(args.port, "/api/infer/quality")
        V = get(args.port, "/api/eval/verify?set=M0&model=lr_fixed&h=30&r=30")
        L = get(args.port, "/api/eval/labels?horizon=30")
        K = pd.DataFrame(P["keys"])
        G = pd.DataFrame(Q)
        bad = []
        if int((D.t_ns != D.t_end_ns).sum()):
            bad.append(f"연구 모델 행 t != 창 끝 {int((D.t_ns != D.t_end_ns).sum())}")
        j = K.merge(Dp[["session", "record", "win", "t_ns"]], on=["session", "record", "win"], how="inner", suffixes=("", "_r"))
        if len(j) == 0 or (j.t_ns != j.t_ns_r).any():
            bad.append(f"웹 추론 키 t != 연구 t ({int((j.t_ns != j.t_ns_r).sum())}/{len(j)})")
        g = K.merge(G[["session", "record", "win", "t_start_ns"]], on=["session", "record", "win"], how="left")
        if g.t_start_ns.isna().any() or ((g.t_start_ns + 300e9).astype("int64") != g.t_ns).any():
            bad.append("품질 격자 창 시작 + 5분 != 추론 t")
        Wv = pd.DataFrame(V["windows"])
        Ll = pd.DataFrame(L)
        if not set(Wv.t_ns) <= set(Ll.t_ns) | set(g.t_ns) | set((G.t_start_ns + 300e9).astype("int64")):
            bad.append("검증 창 t가 라벨·격자 t에 없음")
        C.add("U2-1", "시간 기준: 연구 모델 행 t = 창 끝, 웹 추론 키 t = 연구 t, 품질 격자 창 시작 + 5분 = t, 검증 창 t = 라벨·격자 t", not bad,
              bad or f"연구 H30 {len(D)}행, <환자ID> 대조 {len(j)}창, 격자 {len(g)}창")
        # U2-2 원점수·백분위·임계값 판정·연구 평가 결과 변화 없음(수정 전 API 저장본과 정확 비교, 학습 상태 표시는 제외)
        bad, n = [], 0
        def strip(o):
            if isinstance(o, dict):
                return {k: strip(v) for k, v in o.items() if k not in ("status",)}
            if isinstance(o, list):
                return [strip(v) for v in o]
            return o
        for f in sorted(before.glob("*.json")):
            q = {"predict": "/api/infer/predict?set={}", "verify": "/api/eval/verify?set={}&model=lr_fixed&h=30&r={}",
                 "labels30": "/api/eval/labels?horizon=30", "quality": "/api/infer/quality"}
            parts = f.stem.split("_")
            if parts[0] == "predict":
                url = q["predict"].format(parts[1])
            elif parts[0] == "verify":
                url = q["verify"].format(parts[1], parts[2][1:])
            else:
                url = q[parts[0]]
            a, b = strip(json.loads(f.read_text(encoding="utf-8"))), strip(get(args.port, url))
            if parts[0] == "predict":   # 조합 목록의 학습 상태(본실험 진행에 따라 바뀜)는 빼고 값만
                for o in (a, b):
                    for c in o.get("combos", []):
                        for k in ("has_fold",):
                            c.pop(k, None)
            n += 1
            if a != b:
                bad.append(f.stem)
        C.add("U2-2", "수정 전후 API 값 정확히 같음(추론 원점수·백분위·임계값 판정, 사후 검증 사건 평가 M0·M1·M2 x 불응기 3, 라벨, 품질)", not bad and n >= 13,
              bad or f"저장본 {n}개 모두 같음({before.name})")
        # U2-3 같은 점수가 대시보드·사후 검증·신호 분석에서 같은 예측 시점에
        base = f"http://127.0.0.1:{args.port}/"
        dd = u2_dom(base + "#dashboard")
        selx, sels = u2_attr(dd, "ts-plot", "sel-x"), json.loads(u2_attr(dd, "ts-plot", "sel-score") or "{}")
        href = u2_attr(dd, "dash-link", "href")
        bad = []
        qs = dict(re.findall(r"([a-z]+)=([^&]+)", href or ""))
        t_sel = int(qs.get("t", 0))
        kk = K[K.t_ns == t_sel]
        c30 = next(c for c in P["combos"] if c["model"] == "lr_fixed" and c["horizon"] == 30)
        s_api = c30["score"][int(kk.index[0])] if len(kk) else None
        if selx != iso(t_sel) or sels.get("30") != s_api:
            bad.append(f"대시보드 세로선 {selx} 점수 {sels} vs 예측 시점 {iso(t_sel)} 점수 {s_api}")
        if qs.get("set") != "M0" or qs.get("model") != "lr_fixed" or qs.get("h") != "30":
            bad.append(f"연결 주소 {href}")
        dv = u2_dom(base + (href or "#verify"))
        vx, vs = u2_attr(dv, "v-plot", "sel-x"), u2_attr(dv, "v-plot", "sel-score")
        if vx != iso(t_sel) or vs is None or float(vs) != s_api:
            bad.append(f"검증 세로선 {vx} 점수 {vs}")
        tv = u2_text(dv, "verify")
        if f"선택한 예측 시점 {iso(t_sel)[5:16]}" not in tv or f"원점수 {s_api:.4f}" not in tv:
            bad.append("검증 선택 시점 상자")
        ds = u2_dom(base + "#signal", 1440, 1800)
        tsg = u2_text(ds, "signal")
        if f"원점수 {s_api:.6f}" not in tsg or f"예측 시점 {iso(t_sel)[11:16]}" not in tsg:
            bad.append("신호 분석 점수·예측 시점")
        C.add("U2-3", "같은 창의 점수가 대시보드·사후 검증·신호 분석에서 같은 예측 시점(창 끝)에 같은 값", not bad,
              bad or f"{iso(t_sel)} 원점수 {s_api:.6f}, 연결 {href}")
        # U2-4 시연 사례(시간순 첫 성공·오경보·미탐지)와 선택 시점 상자 = 검증 API에서 독립 계산
        E = pd.DataFrame(V["events"])
        ev = E[E.evaluable]
        ok_e = ev[ev.result == "예측 성공"].sort_values("onset_ns").iloc[0]
        fa_w = Wv[(Wv.fired == True) & (Wv.y == 0)].sort_values("t_ns").iloc[0]   # noqa: E712
        ms_e = ev[ev.result != "예측 성공"].sort_values("onset_ns").iloc[0]
        ms_t = int(Wv[(Wv.y == 1) & (Wv.t_ns < ms_e.onset_ns) & (ms_e.onset_ns - Wv.t_ns <= 30 * 60e9)].t_ns.max())
        want = {"성공": (int(ok_e.first_alarm_ns), int(ok_e.onset_ns)), "오경보": (int(fa_w.t_ns), int(fa_w.t_ns)), "미탐지": (ms_t, int(ms_e.onset_ns))}
        got = {k: (int(t), int(f_)) for k, t, f_ in re.findall(r'data-kind="([^"]+)" data-t="(\d+)" data-f="(\d+)"', dv)}
        bad = [] if got == want else [f"사례 {got} vs {want}"]
        expect_txt = {"성공": ["예측 성공 (사건에 귀속된 경보)", f"사건 {ok_e.event}"], "오경보": ["이 시점의 판정 오경보", "범위 안에 새 저혈당 시작 없음"],
                      "미탐지": ["이 시점에는 경보 없음", f"사건 {ms_e.event}"]}
        for k, (t, _) in want.items():
            dk = u2_dom(base + f"#verify?t={t}&set=M0&model=lr_fixed&h=30")
            tk = u2_text(dk, "verify")
            sw = Wv[Wv.t_ns == t].iloc[0]
            if u2_attr(dk, "v-plot", "sel-x") != iso(t) or float(u2_attr(dk, "v-plot", "sel-score")) != sw.score:
                bad.append(f"{k} 세로선·점수")
            miss = [x for x in expect_txt[k] if x not in tk]
            if miss:
                bad.append(f"{k} 상자 문구 {miss}")
            if k == "성공" and ok_e.event != 106:
                bad.append(f"성공 사례 사건 {ok_e.event}")
        if "전체 성능을 대표하지 않습니다" not in tv:
            bad.append("대표성 문구")
        C.add("U2-4", "시연 사례 3종(시간순 첫 성공·오경보·미탐지) = 검증 API 독립 계산, 각 사례 선택 시점 상자·세로선·점수 정확, 사건 106 = 성공", not bad,
              bad or f"성공 사건 {ok_e.event}({iso(ok_e.first_alarm_ns)[5:16]} 경보), 오경보 {iso(fa_w.t_ns)[5:16]}, 미탐지 사건 {ms_e.event}")
        # U2-5 화면 문구: 필수·금지
        pages = {"dashboard": dd, "signal": ds, "verify": dv}
        for _ in range(240):   # 성능 집계 준비(캐시가 있으면 수 초, 새로 완료된 조합이 있으면 그 가족만 계산)
            J = get(args.port, "/api/eval/perf")
            if J.get("phase") in ("ready", "error") and not J.get("recomputing"):
                break
            time.sleep(2)
        for pg in ("patients", "performance"):
            pages[pg] = u2_dom(base + f"#{pg}")
        foot = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", dd[dd.find("<footer"):dd.find("</footer>")]))
        top = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", dd[dd.find("<header"):dd.find("</header>")]))
        need = {"dashboard": ["예측 시점", "ECG 입력", "30분 이내", "초과 ~", "식사, 인슐린, 운동", "확률이 아니며", "창 판정", "사후 검증에서"],
                "signal": ["HRV 특징에는 쓰지 않습니다", "예측 시점", "예측 범위"],
                "verify": ["저혈당 사건 정의", "선행 시간 = 사건 시작 시각", "사후에 잰 값", "선택한 예측 시점", "연구 사건 경보"],
                "patients": [], "performance": ["부분 결과"]}
        ban = ["분석 시점", "발생 위험이 높게", "향후 ", "발생 확률입니다", "% 확률", "실시간 모니터링", "식사를 입력", "인슐린 입력", "기준 창"]
        bad = []
        for pg, dom in pages.items():
            tx = u2_text(dom, pg)
            bad += [f"{pg} 없음: {w}" for w in need[pg] if w not in tx]
            bad += [f"{pg} 금지: {w}" for w in ban if w in tx]
        if "과거 환자 기록 재현·검증 화면입니다. 실시간 측정이나 의료 서비스가 아닙니다." not in top:
            bad.append("상단 재현 안내")
        if "CGM, 식사, 인슐린, 운동 정보는 모델 입력에 쓰지 않으며" not in foot:
            bad.append("하단 입력 안내")
        C.add("U2-5", "화면 문구: 재현·비실시간 안내, 입력 범위(CGM·식사·인슐린·운동 미사용), 시점 3구분, 창 판정/연구 경보 구분, 사건·선행 시간 정의 있음, 오해 표현 없음", not bad,
              bad or "5화면 필수 문구 있음, 금지 표현 0")
        for pg, dom in pages.items():
            (out / f"u2_{pg}_text.txt").write_text(u2_text(dom, pg), encoding="utf-8")
        # U2-6 캡처
        edge = next((e for e in EDGE if e.exists()), None)
        shots = [("dashboard", "#dashboard"), ("patients", "#patients"), ("signal", "#signal"), ("verify_link", href),
                 ("performance", "#performance")] + [(f"verify_case_{k}", f"#verify?t={t}&set=M0&model=lr_fixed&h=30") for k, (t, _) in want.items()]
        okc = []
        for name, frag in shots:
            for w_, h_ in ((1440, 2200), (1920, 2000)):
                if name.startswith("verify_case") and w_ == 1920:
                    continue
                png = out / f"u2_{name}_{w_}.png"
                subprocess.run([str(edge), "--headless=new", "--hide-scrollbars", f"--screenshot={png}", f"--window-size={w_},{h_}", "--virtual-time-budget=40000",
                                base + frag], capture_output=True, timeout=240)
                okc.append(png.exists() and png.stat().st_size > 20_000)
        C.add("U2-6", "화면 캡처(5메뉴 1440·1920, 대시보드 연결 검증 화면, 시연 사례 3종)", all(okc), f"{sum(okc)}/{len(okc)}장")
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    # U2-7 무결성: 본실험 실행 전 해시 107개(연구 코드·동결 자료·참조 표) 그대로, 보호 대상 이름의 파일은 열지 않고 수정 시각만
    import hashlib
    H0 = pd.read_csv(W5_MAIN / "resource" / "hashes_before.csv")
    prot_in = [x for x in H0.path if any(k in x for k in U2_PROTECTED)]
    diff = [r.path for r in H0.itertuples() if not (REPO / r.path).exists() or hashlib.sha256((REPO / r.path).read_bytes()).hexdigest() != r.sha256]
    led = pd.read_csv(REPO / "results" / "v2" / "web_v2_perf_cache" / "ledger.csv", dtype=str, keep_default_na=False)
    now = w5_files()
    lch = [r.path for r in led.itertuples() if now.get(r.path) != r.sha256]
    new = [k for k in now if k not in set(led.path)]
    new_bad = [k for k in new if not re.match(r"^checkpoints/A_H(15|30|45|60)_M[012]_(lr_fixed|lr_tuned|rf|xgb|lgbm)_[a-z0-9]+\.(json|npz)$", k)]
    cut = pd.Timestamp("2026-11-28 20:00").timestamp()
    prot = [f for root in (REPO / "results", REPO / "data") for f in root.rglob("*") if f.is_file() and any(k in f.name for k in U2_PROTECTED)]
    prot_new = [f.name for f in prot if f.stat().st_mtime >= cut]
    ok = not diff and not prot_in and not lch and not new_bad and not prot_new
    C.add("U2-7", "무결성: 실행 전 해시 107개(연구 코드 4개·동결 자료·참조 표) 같음, 본실험 기존 checkpoint 변경 0·새 파일은 정상 checkpoint만, 보호 대상 이름 파일 수정 없음(열지 않고 수정 시각만)",
          ok, f"107개 중 다름 {diff[:3]}, 장부 {len(led)}개 중 변경 {lch[:3]}, 새 파일 {len(new)}(비정상 {new_bad[:3]}), 보호 이름 파일 {len(prot)}개 중 20:00 뒤 수정 {prot_new[:3]}")


# ---------------------------------------------------------------- U3(성능 시각화 확장: ROC·PR·혼동 행렬·분류 지표·히트맵·지평/집합 비교, v115)
def u3_integrity(C, code, t_cut):
    """U2-7과 같은 무결성 확인(실행 전 해시 107개, 운영 장부 대비 본실험 파일, 보호 대상 이름 파일 수정 시각만)."""
    import hashlib
    import re
    H0 = pd.read_csv(W5_MAIN / "resource" / "hashes_before.csv")
    prot_in = [x for x in H0.path if any(k in x for k in U2_PROTECTED)]
    diff = [r.path for r in H0.itertuples() if not (REPO / r.path).exists() or hashlib.sha256((REPO / r.path).read_bytes()).hexdigest() != r.sha256]
    led = pd.read_csv(REPO / "results" / "v2" / "web_v2_perf_cache" / "ledger.csv", dtype=str, keep_default_na=False)
    now = w5_files()
    lch = [r.path for r in led.itertuples() if now.get(r.path) != r.sha256]
    new = [k for k in now if k not in set(led.path)]
    new_bad = [k for k in new if not re.match(r"^checkpoints/A_H(15|30|45|60)_M[012]_(lr_fixed|lr_tuned|rf|xgb|lgbm)_[a-z0-9]+\.(json|npz)$", k)]
    prot = [f for root in (REPO / "results", REPO / "data") for f in root.rglob("*") if f.is_file() and any(k in f.name for k in U2_PROTECTED)]
    prot_new = [f.name for f in prot if f.stat().st_mtime >= t_cut]
    ok = not diff and not prot_in and not lch and not new_bad and not prot_new
    C.add(code, "무결성: 실행 전 해시 107개(연구 코드 4개·동결 자료·참조 표) 같음, 운영 장부의 기존 본실험 파일 변경 0, 장부 뒤 새 파일은 정상 checkpoint만(본실험 정상 진행으로 따로 셈), 보호 대상 이름 파일 수정 없음(열지 않고 수정 시각만)",
          ok, f"107개 중 다름 {diff[:3]}, 장부 {len(led)}개 중 변경 {lch[:3]}, 장부 뒤 새 정상 checkpoint 파일 {len(new) - len(new_bad)}개(비정상 {new_bad[:3]}), 보호 이름 파일 {len(prot)}개 중 작업 시작 뒤 수정 {prot_new[:3]}")


def u3(args, out, C):
    import re
    import shutil
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
    sys.path.insert(0, str(REPO / "web"))
    sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
    import perf_data as PF
    import perf_curves as PCV
    import registry as RG
    import model_baseline as MB
    t_cut = pd.Timestamp("2026-11-28 21:50").timestamp()   # U3 작업 시작(보호 대상 수정 시각 비교 기준)
    # 연구 쪽 독립 준비(서버와 같은 등록부 규칙)
    D_by, _, sets, fp_by = MN.prepare(["A"], list(MN.HORIZONS), ["M0", "M1", "M2"])
    _, by_combo, _ = MN.make_tasks(D_by, sets, fp_by, ["A"], list(MN.HORIZONS), list(MN.MODELS), None, W5_MAIN)
    _, _, hashes_all = MN.make_tasks(D_by, sets, fp_by, ["A"], list(MN.HORIZONS), list(MN.MODELS), None, REPO / "results" / "v2")
    reg = RG.Registry(hashes_all, MN.outer_folds(D_by[("A", 30)], "A"), ("M0", "M1", "M2"), MN.MODELS, MN.HORIZONS)
    reg.scan()
    res, _ = PF.load_results(reg)
    complete = sorted(k for k, t in by_combo.items() if all(x in res for x in t))
    # 서버(검사 전용 캐시 = 운영 캐시 복사본, 운영 캐시는 건드리지 않음)
    shutil.copytree(REPO / "results" / "v2" / "web_v2_perf_cache", out / "perf_cache")
    if (out / "perf_cache" / "curves").exists():
        shutil.rmtree(out / "perf_cache" / "curves")   # 검사 폴더 안 복사본: 곡선 캐시는 빈 상태에서 시작
    proc, st = start_server(args.port, args.patient, ("--perf-cache", str(out / "perf_cache")))
    base = f"http://127.0.0.1:{args.port}/"
    try:
        if st.get("phase") != "ready":
            C.add("U3-0", "서버 준비", False, st)
            return
        for _ in range(240):
            J = get(args.port, "/api/eval/perf")
            if J.get("phase") in ("ready", "error") and not J.get("recomputing"):
                break
            time.sleep(2)
        G = J["grid"]
        cpl_api = sorted((g["set"], g["model"], g["horizon"]) for g in G if g["complete"])
        cpl_res = sorted((c[2], c[3], c[1]) for c in complete)
        cond = sorted({(st_, H) for (st_, _, H) in cpl_api})
        A = {}
        t0 = time.perf_counter()
        for (st_, H) in [(x, H) for x in ("M0", "M1", "M2") for H in MN.HORIZONS]:
            for ev in ("main", "applyB"):
                A[(st_, H, ev)] = get(args.port, f"/api/eval/curves?set={st_}&h={H}&ev={ev}")
        t_first = time.perf_counter() - t0
        stats1 = A[("M2", 60, "applyB")]["stats"]
        # U3-1 연구 집계 값과 정확 일치
        bad, n = [], 0
        for g in G:
            if not g["complete"]:
                continue
            for ev in ("main", "applyB"):
                v = g["values"].get(ev)
                m = next(x for x in A[(g["set"], g["horizon"], ev)]["models"] if x["model"] == g["model"])
                if v is None:
                    continue
                n += 1
                for k_api, k_res in (("auroc", "auroc"), ("auprc", "auprc"), ("prevalence", "prevalence"), ("n_pos", "n_pos"), ("n_neg", "n_neg")):
                    if m.get(k_api) != v.get(k_res):
                        bad.append(f"{g['set']} {g['model']} {g['horizon']} {ev} {k_api} {m.get(k_api)} vs {v.get(k_res)}")
                if m.get("specificity") is None or abs(m["specificity"] - v["test_spec"]) > 1e-12:
                    bad.append(f"{g['set']} {g['model']} {g['horizon']} {ev} 특이도 {m.get('specificity')} vs test_spec {v['test_spec']}")
        if cpl_api != cpl_res:
            bad.append(f"완료 조합 API {len(cpl_api)} vs 연구 {len(cpl_res)}")
        C.add("U3-1", "곡선 API의 통합 AUROC·AUPRC·양성 비율·양성·음성 창 수 = 연구 집계(aggregate) 값 정확히 같음, 특이도 = 연구 test_spec, 완료 조합 목록 = 연구 기준(10폴드 모두)", not bad,
              bad or f"완료 {len(cpl_api)}조합 x 평가 대상 = {n}건 일치")
        # U3-2 checkpoint에서 독립 재계산(곡선·혼동 행렬·지표 공식·임계값 재최적화 없음)
        bad, n = [], 0
        for c in complete:
            a_, H, st_, mdl = c
            D = D_by[(a_, H)]
            for ev in ("main", "applyB"):
                ix, ss, th = [], [], []
                for t in by_combo[c]:
                    r = res[t]
                    i_, s_ = (r["idx_te"], r["s_te"]) if ev == "main" else (r["idx_tb"], r["s_tb"])
                    ix.append(i_); ss.append(s_); th.append(np.full(len(i_), r["info"]["thr"]))
                ix, s_all, thr = np.concatenate(ix), np.concatenate(ss).astype(float), np.concatenate(th)
                y = D.y.to_numpy()[ix].astype(int)
                m = next(x for x in A[(st_, H, ev)]["models"] if x["model"] == mdl)
                n += 1
                pm = MB.pooled_metrics(y, s_all)
                if m["auroc"] != pm["auroc"] or m["auprc"] != pm["auprc"] or m["auroc"] != roc_auc_score(y, s_all) or m["auprc"] != average_precision_score(y, s_all):
                    bad.append(f"{c} {ev} AUROC·AUPRC")
                tp = int(((s_all >= thr) & (y == 1)).sum()); fp = int(((s_all >= thr) & (y == 0)).sum())
                tn = int(((s_all < thr) & (y == 0)).sum()); fn = int(((s_all < thr) & (y == 1)).sum())
                if m["confusion"] != dict(tp=tp, fp=fp, tn=tn, fn=fn) or tp + fn != y.sum() or tp + fp + tn + fn != len(y):
                    bad.append(f"{c} {ev} 혼동 행렬 {m['confusion']}")
                if m["thr_folds"] != [float(res[t]["info"]["thr"]) for t in by_combo[c]]:
                    bad.append(f"{c} {ev} 임계값")
                P_, R_ = tp / (tp + fp) if tp + fp else None, tp / (tp + fn) if tp + fn else None
                want = dict(accuracy=(tp + tn) / len(y), precision=P_, recall=R_, specificity=tn / (tn + fp),
                            f1=None if P_ is None or R_ is None or P_ + R_ == 0 else 2 * P_ * R_ / (P_ + R_))
                for k, w in want.items():
                    if (m[k] is None) != (w is None) or (w is not None and abs(m[k] - w) > 1e-12):
                        bad.append(f"{c} {ev} {k} {m[k]} vs {w}")
                rx, ry = np.array(m["roc"]["x"]), np.array(m["roc"]["y"])
                if rx[0] != 0 or ry[0] != 0 or rx[-1] != 1 or ry[-1] != 1 or (np.diff(rx) < 0).any() or (np.diff(ry) < 0).any() or len(rx) > PCV.N_DRAW + 1:
                    bad.append(f"{c} {ev} ROC 점")
                if abs(np.trapezoid(ry, rx) - m["auroc"]) > 0.01:
                    bad.append(f"{c} {ev} 그린 ROC 면적 {np.trapezoid(ry, rx):.4f} vs {m['auroc']:.4f}")
                pp, rr, _ = precision_recall_curve(y, s_all)
                if abs(-np.sum(np.diff(rr) * pp[:-1]) - m["auprc"]) > 1e-12:
                    bad.append(f"{c} {ev} PR 계단 면적 != AP")
                px = np.array(m["pr"]["x"])
                if (np.diff(px) < 0).any() or px[0] != 0 or px[-1] != 1:
                    bad.append(f"{c} {ev} PR 점")
        C.add("U3-2", "checkpoint에서 독립 재계산: 통합 AUROC·AUPRC(연구 pooled_metrics·sklearn) 같음, 혼동 행렬 = 폴드별 기존 임계값(checkpoint info.thr 그대로, 재최적화 없음), Accuracy·Precision·Recall·Specificity·F1 공식 일치, ROC 끝점(0,0)·(1,1)·단조·그린 면적 오차 0.01 이하, PR 계단 면적 = AP",
              not bad, bad or f"{n}건 모두 일치")
        # U3-3 미완료 = 상태만(가상 값 없음)
        bad, n_inc = [], 0
        for k, Jc in A.items():
            for m in Jc["models"]:
                if not m["complete"]:
                    n_inc += 1
                    leak = [x for x in ("auroc", "auprc", "roc", "pr", "confusion", "accuracy", "f1") if x in m]
                    if leak or not m.get("status_label"):
                        bad.append(f"{k} {m['model']} {leak}")
        C.add("U3-3", "미완료 조합은 곡선·지표 값 없이 상태만(학습 미완료·학습 중·단일 폴드 파일럿)", not bad, bad or f"미완료 {n_inc}건(지평 4 x 집합 3 x 평가 대상 2 x 모델 5 중) 모두 상태만")
        # U3-4 화면 선택: 주소 쿼리로 조건을 바꿔 곡선 모델·혼동 행렬·표·히트맵·지평/집합 그림이 API와 같은지
        cases = [("M1", "lr_fixed", 30, "main"), ("M0", "rf", 30, "main"), ("M2", "rf", 45, "main"), ("M1", "lr_fixed", 15, "main"), ("M0", "lr_fixed", 30, "applyB")]
        bad, doms = [], {}
        for (st_, mdl, H, ev) in cases:
            from concurrent.futures import ThreadPoolExecutor
            tabs = ("overview", "model", "horizon", "set") + (("event",) if (st_, mdl, H, ev) == cases[0] else ())
            with ThreadPoolExecutor(len(tabs)) as ex_:
                parts = list(ex_.map(lambda t_: u2_dom(base + f"#performance?tab={t_}&set={st_}&model={mdl}&h={H}&ev={ev}", 1440, 3400), tabs))
            dm = "".join(parts)   # 속성(id의 data-*)·히트맵 칸 검색용
            doms[(st_, mdl, H, ev)] = parts
            Jc = A[(st_, H, ev)]
            done = [x for x in Jc["models"] if x["complete"]]
            roc_m = json.loads(u2_attr(dm, "p-roc", "models") or "[]")
            if [r_[0] for r_ in roc_m] != [x["model"] for x in done] or [r_[1] for r_ in roc_m] != [x["auroc"] for x in done]:
                bad.append(f"{st_} {H} {ev} ROC 모델 {roc_m}")
            prc_m = json.loads(u2_attr(dm, "p-prc", "models") or "[]")
            if [r_[2] for r_ in prc_m] != [x["prevalence"] for x in done]:
                bad.append(f"{st_} {H} {ev} PR 양성 비율 기준선")
            sel = next(x for x in Jc["models"] if x["model"] == mdl)
            cm = u2_attr(dm, "p-cm", "cm")
            if sel["complete"] and (cm is None or json.loads(cm) != sel["confusion"]):
                bad.append(f"{st_} {mdl} {H} {ev} 혼동 행렬 {cm}")
            if not sel["complete"] and cm is not None:
                bad.append(f"{st_} {mdl} {H} {ev} 미완료인데 혼동 행렬")
            tx = " ".join(u2_text(d_, "performance") for d_ in parts)
            if f"같은 조건의 모델 비교: {st_}, {H}분 지평" not in tx:
                bad.append(f"{st_} {H} 제목")
            for x in Jc["models"]:
                if not x["complete"] and x["status_label"] not in tx:
                    bad.append(f"{st_} {H} {x['model']} 상태 표시")
            # 히트맵: 미완료 칸에 색 없음, 완료 칸 중 AUROC > 0.5만 색
            cells = re.findall(r'<td class="cell pc[^"]*"( style="[^"]*")? tabindex="0" data-s="(M\d)" data-m="([a-z_]+)" data-h="(\d+)"', dm)
            for sty, cs, cmdl, ch in cells:
                g = next(g for g in G if g["set"] == cs and g["model"] == cmdl and g["horizon"] == int(ch))
                v = g["values"].get(ev) if g["complete"] else None
                want = v is not None and v.get("macro_auroc") is not None and v["macro_auroc"] > 0.5
                if bool(sty) != want:
                    bad.append(f"히트맵 {cs} {cmdl} {ch} {ev} 색 {bool(sty)} vs {want}")
            if len(cells) != 60:
                bad.append(f"히트맵 칸 {len(cells)}")
            nh = sum(1 for g in G if g["set"] == st_ and g["complete"] and g["values"].get(ev) and g["values"][ev].get("macro_auroc") is not None)
            ns = sum(1 for g in G if g["horizon"] == H and g["complete"] and g["values"].get(ev) and g["values"][ev].get("macro_auroc") is not None)
            if int(u2_attr(dm, "p-byh", "n") or -1) != nh or int(u2_attr(dm, "p-bys", "n") or -1) != ns:
                bad.append(f"{st_} {H} {ev} 지평·집합 그림 점 {u2_attr(dm, 'p-byh', 'n')}/{nh}, {u2_attr(dm, 'p-bys', 'n')}/{ns}")
            g = next(g for g in G if g["set"] == st_ and g["model"] == mdl and g["horizon"] == H)
            mac = u2_attr(dm, "p-pts", "macro")
            if g["complete"] and ev in g["values"]:
                v = g["values"][ev]
                if mac is None or json.loads(mac) != [v["macro_auroc"], v["macro_auroc_lo"], v["macro_auroc_hi"]]:
                    bad.append(f"{st_} {mdl} {H} {ev} 환자 평균 95% 구간 {mac}")
        C.add("U3-4", "화면 선택(주소 쿼리 5조건: 기본·다른 집합·다른 지평·미완료 모델·층 B): 곡선 모델·AUROC·양성 비율 기준선, 혼동 행렬, 미완료 상태, 히트맵 60칸 색 규칙, 지평별·집합별 점 수, 환자 평균 95% 구간 = API",
              not bad, bad or f"{len(cases)}조건 모두 일치")
        # U3-5 화면 문구(정의·구분 설명 있음, 순위·최종 판단 표현 없음)
        tx = " ".join(u2_text(d_, "performance") for d_ in doms[cases[0]])
        need = ["5분 창 단위", "통합(Pooled)", "환자 평균(Macro)", "양성 비율 기준선", "Average Precision", "기존 임계값", "다시 맞추지 않습니다",
                "Accuracy만으로 판단하지 말고", "사건 단위 평가", "Precision = TP / (TP + FP)", "최종 모델·지평 선정 근거가 아닙니다", "95% 구간"]
        ban = ["최고 모델", "최적 모델", "가장 좋은", "1위", "우수한 모델", "확률"]
        bad = [f"없음: {w}" for w in need if w not in tx] + [f"금지: {w}" for w in ban if w in tx]
        C.add("U3-5", "성능 화면 문구: 창 단위/사건 단위, 통합/환자 평균, PR 기준선, AP, 기존 임계값(재최적화 없음), Accuracy 불균형 설명, 지표 정의 있음, 순위·최종 판단·확률 표현 없음", not bad, bad or "필수 12개 있음, 금지 0")
        (out / "u3_performance_text.txt").write_text(tx, encoding="utf-8")
        # U3-6 캐시: 두 번째 요청 = 메모리, 서버 재시작 = 디스크, 곡선 1개 지운 복사본 = 그 조합만 계산
        t0 = time.perf_counter()
        A2 = {k: get(args.port, f"/api/eval/curves?set={k[0]}&h={k[1]}&ev={k[2]}") for k in A}
        t_second = time.perf_counter() - t0
        stats2 = A2[("M2", 60, "applyB")]["stats"]
        same = all(A2[k]["models"] == A[k]["models"] or [{kk: vv for kk, vv in m.items() if kk not in ("source",)} for m in A2[k]["models"]]
                   == [{kk: vv for kk, vv in m.items() if kk not in ("source",)} for m in A[k]["models"]] for k in A)
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    files = sorted((out / "perf_cache" / "curves").glob("curve_*.pkl"))
    proc, st = start_server(args.port, args.patient, ("--perf-cache", str(out / "perf_cache")))
    try:
        for _ in range(240):
            J = get(args.port, "/api/eval/perf")
            if J.get("phase") in ("ready", "error") and not J.get("recomputing"):
                break
            time.sleep(2)
        t0 = time.perf_counter()
        A3 = {k: get(args.port, f"/api/eval/curves?set={k[0]}&h={k[1]}&ev={k[2]}") for k in A}
        t_disk = time.perf_counter() - t0
        stats3 = A3[("M2", 60, "applyB")]["stats"]
        same3 = all([{kk: vv for kk, vv in m.items() if kk not in ("source",)} for m in A3[k]["models"]]
                    == [{kk: vv for kk, vv in m.items() if kk not in ("source",)} for m in A[k]["models"]] for k in A)
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    # 새로 완료된 조합 상황: 곡선 캐시 1개를 지운 복사본(검사 폴더 안) -> 그 조합만 계산
    c4 = out / "perf_cache_incr"
    shutil.copytree(out / "perf_cache", c4)
    drop = sorted(c4.glob("curves/curve_A_H30_M0_rf_*.pkl"))
    for f in drop:
        f.unlink()   # 검사 폴더 안 복사본(이 검사가 방금 만든 파일)
    P = PF.Perf(D_by, sets, fp_by, reg, cache_dir=c4)
    P.compute()
    CV = PCV.Curves(P, c4)
    srcs = {c: CV.get(c)[1] for c in P.out["complete"]}
    comp = [c for c, v in srcs.items() if v == "computed"]
    # 키 민감도: checkpoint 내용 sha가 바뀌면 키가 바뀌는지(파일은 건드리지 않고 함수만 바꿔 확인)
    c0 = ("A", 30, "M0", "rf")
    k0 = CV.key(c0)
    orig = PF.file_sha
    PF.file_sha = lambda p_: "0" * 64 if str(p_).endswith(".npz") else orig(p_)
    try:
        k1 = CV.key(c0)
    finally:
        PF.file_sha = orig
    ok = (stats1["computed"] == len(complete) and stats2["computed"] == stats1["computed"] and stats2["memory"] >= len(complete) and same
          and stats3["computed"] == 0 and stats3["disk"] == len(complete) and same3 and len(files) == len(complete)
          and comp == [c0] and len(drop) == 1 and k0 != k1)
    pd.DataFrame([dict(case="곡선 처음(빈 곡선 캐시, 24조건 x 요청)", seconds=round(t_first, 2), computed=stats1["computed"]),
                  dict(case="두 번째 요청(메모리)", seconds=round(t_second, 2), computed=stats2["computed"] - stats1["computed"]),
                  dict(case="서버 재시작(디스크)", seconds=round(t_disk, 2), computed=stats3["computed"])]).to_csv(out / "curve_times.csv", index=False, encoding="utf-8-sig")
    C.add("U3-6", "곡선 캐시: 처음 = 완료 조합 수만큼 계산, 두 번째 = 메모리(계산 0), 서버 재시작 = 디스크(계산 0), 곡선 1개만 없는 복사본 = 그 조합만 계산, checkpoint 내용 sha가 바뀌면 키가 바뀜, 값 모두 같음",
          ok, f"처음 {stats1['computed']}개 계산 {t_first:.2f}초, 두 번째 계산 {stats2['computed'] - stats1['computed']}개 {t_second:.2f}초, 재시작 디스크 {stats3['disk']}·계산 {stats3['computed']} {t_disk:.2f}초, "
          f"부분 갱신 계산 {[f'{c[2]}_{c[3]}_H{c[1]}' for c in comp]}, 키 변화 {k0 != k1}")
    # U3-7 캡처
    edge = next((e for e in EDGE if e.exists()), None)
    proc, st = start_server(args.port, args.patient, ("--perf-cache", str(out / "perf_cache")))
    okc = []
    try:
        for _ in range(240):
            J = get(args.port, "/api/eval/perf")
            if J.get("phase") in ("ready", "error") and not J.get("recomputing"):
                break
            time.sleep(2)
        shots = [("default", "#performance"), ("M0_rf_30", "#performance?set=M0&model=rf&h=30"), ("M2_rf_45", "#performance?set=M2&model=rf&h=45"),
                 ("M0_lr_30_applyB", "#performance?set=M0&model=lr_fixed&h=30&ev=applyB")]
        for name, frag in shots:
            for w_, h_ in ((1440, 3400), (1920, 3000)):
                if name != "default" and w_ == 1920:
                    continue
                png = out / f"u3_{name}_{w_}.png"
                subprocess.run([str(edge), "--headless=new", "--hide-scrollbars", f"--screenshot={png}", f"--window-size={w_},{h_}", "--virtual-time-budget=40000",
                                base + frag], capture_output=True, timeout=240)
                okc.append(png.exists() and png.stat().st_size > 20_000)
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    C.add("U3-7", "화면 캡처(성능 화면 1440·1920, 조건 3개 추가)", all(okc), f"{sum(okc)}/{len(okc)}장")
    u3_integrity(C, "U3-8", t_cut)


U4_LABELS = {"고정 Logistic Regression": "lr_fixed", "튜닝 Logistic Regression": "lr_tuned", "Random Forest": "rf", "XGBoost": "xgb", "LightGBM": "lgbm"}   # 화면 표시 이름 -> 모델 키(app.js MODELS)


def u4_audit(port, w, frag, mode="1", budget=60000):
    """점검 페이지(static/audit.html, 정확한 폭 iframe)로 화면 하나를 그리고 앱의 점검 기록(#audit JSON)을 받는다. 없으면 None."""
    import html
    import re
    from urllib.parse import quote
    edge = next((e for e in EDGE if e.exists()), None)
    H = 7000 if w < 800 else 3600
    url = f"http://127.0.0.1:{port}/static/audit.html?w={w}&h={H}&audit={mode}&page={quote(frag, safe='')}"
    r = subprocess.run([str(edge), "--headless=new", "--dump-dom", f"--window-size={max(w, 520)},{H}", f"--virtual-time-budget={budget}", url], capture_output=True, timeout=300)
    m = re.search(r'<pre id="audit" hidden="">(.*?)</pre>', r.stdout.decode("utf-8", "ignore"), re.S)
    return json.loads(html.unescape(m.group(1))) if m else None


def u4_hash_query(h):
    """주소 해시의 쿼리를 사전으로. 출력: {키: 값}."""
    from urllib.parse import parse_qsl
    return dict(parse_qsl(h.split("?", 1)[1])) if h and "?" in h else {}


def u4(args, out, C):
    import re
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    t_cut = pd.Timestamp("2026-11-28 22:30").timestamp()   # U4 작업 시작(보호 대상 수정 시각 비교 기준)
    shutil.copytree(REPO / "results" / "v2" / "web_v2_perf_cache", out / "perf_cache")   # 운영 캐시는 건드리지 않음
    proc, st = start_server(args.port, args.patient, ("--perf-cache", str(out / "perf_cache")))
    rows = []
    try:
        if st.get("phase") != "ready":
            C.add("U4-0", "서버 준비", False, st)
            return
        for _ in range(240):
            J = get(args.port, "/api/eval/perf")
            if J.get("phase") in ("ready", "error") and not J.get("recomputing"):
                break
            time.sleep(2)
        G = {(g["set"], g["model"], g["horizon"]): g for g in J["grid"]}
        # U4-1 반응형
        pages = ["dashboard", "patients", "signal", "verify", "performance"]
        jobs = [(w, p) for w in (1920, 1440, 1280, 1024, 768, 390) for p in pages]
        with ThreadPoolExecutor(3) as ex:
            R = dict(zip(jobs, ex.map(lambda j: u4_audit(args.port, j[0], j[1]), jobs)))
        bad = []
        for (w, p), a in R.items():
            rows.append(dict(check="responsive", width=w, page=p, n_over=a and a["n_over"], scroll_x=a and a.get("scrollX"), errors=a and len(a["errors"]),
                             over=json.dumps(a and a["over"][:3], ensure_ascii=False)))
            if not a or a["n_over"] or a.get("scrollX") or a["errors"]:
                bad.append(f"{p}@{w}: {'기록 없음' if not a else (a['n_over'], a.get('scrollX'), a['errors'][:2])}")
        C.add("U4-1", "반응형: 6개 폭(1920·1440·1280·1024·768·390) x 5메뉴, 화면 밖 넘침 0·화면 전체 가로 스크롤 0·스크립트 오류 0(복잡한 표의 안쪽 가로 스크롤은 허용)",
              not bad, bad or f"{len(R)}화면 모두 통과")
        a0, ap = R[(1440, "dashboard")], R[(1440, "performance")]
        if not a0 or not ap:
            C.add("U4-2", "기준 화면 기록", False, "1440 대시보드·성능 기록 없음")
            return
        t_mid = a0["tsample"][1]
        # U4-2 딥링크
        links = [("dashboard", f"dashboard?set=M1&model=lr_fixed&t={t_mid}", "page-dashboard", f"M1|lr_fixed|{t_mid}"),
                 ("verify", "verify?set=M0&model=lr_fixed&h=45&r=15", "page-verify", "M0|lr_fixed|45|15"),
                 ("performance", "performance?tab=model&set=M2&model=rf&h=45&ev=applyB&metric=auroc&r=60", "page-performance", "M2|45|applyB"),
                 ("ecg", "ecg?set=M0&model=lr_fixed&case=첫 L1 품질 미통과 창", "page-ecg", "첫 L1 품질 미통과 창|")]
        with ThreadPoolExecutor(3) as ex:
            D = list(zip(links, ex.map(lambda l: u4_audit(args.port, 1440, l[1]), links)))
        bad = []
        for (name, frag, el, want), a in D:
            got = a and a["rendered"].get(el)
            q_want = u4_hash_query("#" + frag)
            h = u4_hash_query(a and a["hash"])
            ok_q = all(h.get(k) == v for k, v in q_want.items())
            ok_r = bool(got) and (got.startswith(want) if want.endswith("|") else (got == want or got.startswith(want + "|")))   # 대시보드는 뒤에 |run 또는 |idle
            rows.append(dict(check="deeplink", page=name, want=want, rendered=got, hash=a and a["hash"], errors=a and len(a["errors"])))
            if not (ok_q and ok_r and not a["errors"]):
                bad.append(f"{name}: 그림 {got} 주소 {h}")
        C.add("U4-2", "딥링크·새로고침: 주소의 집합·모델·예측 시점·지평·불응기·평가 대상·지표·사례로 화면을 열면 그 조건으로 그려지고 주소가 같은 조건을 유지함(대시보드·검증·성능·신호 품질 미통과 사례)",
              not bad, bad or "4개 주소 모두 복원")
        # U4-3 빠른 연속 조작(앞 요청을 일부러 2.5초 늦춤)
        race = [("dashboard", "page-dashboard", lambda g: g.startswith("M2|lr_fixed|"), "set=M2"),
                ("verify", "page-verify", lambda g: g == "M0|lr_fixed|30|30", "h=30"),
                ("performance", "page-performance", lambda g: g == "M2|45|main", "model=rf")]
        with ThreadPoolExecutor(3) as ex:
            RR = list(zip(race, ex.map(lambda r_: u4_audit(args.port, 1440, r_[0], "race", 90000), race)))
        bad = []
        for (name, el, f, hq), a in RR:
            got = a and a["rendered"].get(el)
            rows.append(dict(check="race", page=name, rendered=got, hash=a and a["hash"]))
            if not (got and f(got) and hq in a["hash"] and not a["errors"]):
                bad.append(f"{name}: {got} {a and a['hash']}")
        C.add("U4-3", "빠른 연속 조작: 이전 선택의 요청을 2.5초 늦춰도 마지막 선택(대시보드 M0->M1->M2, 검증 집합·지평 왕복, 성능 표 칸 두 번 누름)으로 그려지고 주소도 마지막 선택",
              not bad, bad or "3화면 모두 마지막 선택")
        # U4-4 상태
        a_err = u4_audit(args.port, 1440, "dashboard", "error")
        a_err_v = u4_audit(args.port, 1440, "verify", "error")   # 검증 화면은 열 때만 그려지므로 따로 연다
        if a_err and a_err_v:
            a_err = dict(a_err, retry=sorted(set(a_err["retry"]) | set(a_err_v["retry"])), errors=a_err["errors"] + a_err_v["errors"])
        a_un = u4_audit(args.port, 1440, "verify?set=M0&model=lr_tuned&h=30&r=30")
        heat = ap["heat"]
        inc_bad = [x for x in heat if not G[(x[0], x[1], x[2])]["complete"] and (x[3] is not None or x[4])]
        ok = (a_err is not None and {"page-dashboard", "page-verify"} <= set(a_err["retry"]) and not a_err["errors"]
              and a_un is not None and a_un["rendered"].get("page-verify") == "M0|lr_tuned|30|30" and not a_un["errors"] and not inc_bad and len(heat) == 60)
        C.add("U4-4", "상태: 서버 오류면 대시보드·검증에 '다시 시도' 버튼, 미완료 조합은 값·색 없이 상태만(60칸), 검증 불가 조합도 오류 없이 그려짐",
              bool(ok), f"다시 시도 {a_err and a_err['retry']}, 미완료 칸 값·색 있음 {inc_bad[:3]}, 칸 {len(heat)}, 검증 불가 그림 {a_un and a_un['rendered'].get('page-verify')}")
        # U4-5 히트맵 고정 색 범위
        bad, n = [], 0
        for s_, m_, h_, txt, bg in heat:
            g = G[(s_, m_, h_)]
            if not g["complete"] or not g["values"].get("main"):
                continue
            v = g["values"]["main"]["macro_auroc"]
            n += 1
            if txt != f"{v:.3f}":
                bad.append(f"{s_} {m_} {h_} 표시 {txt} vs {v}")
            if v <= 0.5:
                if bg:
                    bad.append(f"{s_} {m_} {h_} {v} 색 {bg}")
                continue
            want = 0.08 + 0.34 * min(1, (v - 0.5) / 0.25)
            mm = re.search(r"rgba\(13, 135, 128, ([0-9.]+)\)", bg)
            if not mm or abs(float(mm.group(1)) - want) > 0.002:
                bad.append(f"{s_} {m_} {h_} {v} 색 {bg} 기대 {want:.3f}")
        a_pr = u4_audit(args.port, 1440, "performance?set=M1&model=lr_fixed&h=30&ev=main&metric=macro_auprc&r=30")
        col_pr = [x for x in (a_pr["heat"] if a_pr else []) if x[4]]
        if a_pr and u4_hash_query(a_pr["hash"]).get("metric") != "macro_auprc":
            bad.append(f"AUPRC 지표 주소 미반영 {a_pr['hash']}")
        C.add("U4-5", "히트맵: 환자 평균 AUROC 색 = 고정 범위(0.50 이하 무색, 0.50~0.75 선형, 0.75 이상 최대), 칸 숫자 = 연구 값(소수 셋째 자리), AUROC 아닌 지표는 색 없음",
              not bad and a_pr is not None and not col_pr, bad[:4] or f"완료 칸 {n}개 색·숫자 일치, AUPRC 지표 색 칸 {len(col_pr)}")
        # U4-5b(보조, 2026-11-30): U4-5와 같은 식·같은 허용(0.002)으로 앱이 쓴 원본 style 속성의 알파를 본다.
        # U4-5가 읽는 backgroundColor는 브라우저가 알파를 8비트(1/255)로 줄여 돌려줘 기대와 최대 약 0.003 어긋난다(2026-11-30 확인: 실패 8칸이 8비트 읽기 예측과 같은 칸).
        bad_b, n_b = [], 0
        for (s_, m_, h_, txt, bg), raw in zip(heat, ap.get("heatRaw", [])):
            g = G[(s_, m_, h_)]
            if not g["complete"] or not g["values"].get("main"):
                continue
            v = g["values"]["main"]["macro_auroc"]
            n_b += 1
            if v <= 0.5:
                if raw:
                    bad_b.append(f"{s_} {m_} {h_} {v} 색 {raw}")
                continue
            want = 0.08 + 0.34 * min(1, (v - 0.5) / 0.25)
            mm = re.search(r"rgba\(13, ?135, ?128, ?([0-9.]+)\)", raw)
            if not mm or abs(float(mm.group(1)) - want) > 0.002:
                bad_b.append(f"{s_} {m_} {h_} {v} 원본 {raw} 기대 {want:.3f}")
        C.add("U4-5b", "히트맵 보조: 앱이 쓴 원본 색 값(style 속성)이 U4-5와 같은 고정 범위 식에 허용 0.002 안(U4-5의 8비트 읽기 한계를 피한 같은 기준)", not bad_b and n_b == 60 and len(ap.get("heatRaw", [])) == len(heat),
              bad_b[:4] or f"완료 칸 {n_b}개 원본 색 일치")
        # U4-6 CSV = API 값
        a_csv = u4_audit(args.port, 1440, "performance?tab=model", "csv")
        bad = []
        csv = a_csv["csv"] if a_csv else {}
        kg = next((k for k in csv if k.startswith("gluvi_performance_60combos_layerA_R30_")), None)
        kc = next((k for k in csv if k.startswith("gluvi_model_compare_M1_H30_layerA_")), None)
        n_cls = 0
        if not kg or not kc:
            bad.append(f"CSV 없음 {list(csv)}")
        else:
            hd, *body = csv[kg]
            ix = {c: i for i, c in enumerate(hd)}
            if len(body) != 60:
                bad.append(f"행 {len(body)}")
            for r_ in body:
                g = G[(r_[ix["특징 집합"]], U4_LABELS[r_[ix["모델"]]], r_[ix["예측 지평(분)"]])]
                if r_[0] != J["time"] or r_[ix["상태"]] != g["status_label"]:
                    bad.append(f"시점·상태 {r_[:8]}")
                v = g["values"].get("main") if g["complete"] else None
                if v is None:
                    if len(r_) != 8:
                        bad.append(f"미완료 행에 값 {r_[:8]}")
                    continue
                for col, k in (("환자 평균 AUROC", "macro_auroc"), ("통합 AUROC", "auroc"), ("통합 AUPRC(AP)", "auprc"), ("특이도(폴드별 임계값)", "test_spec"),
                               ("양성 창", "n_pos"), ("음성 창", "n_neg"), ("사건 탐지율", "ev_R30_det_rate"), ("시간당 오경보", "ev_R30_fa_per_h")):
                    if r_[ix[col]] != v.get(k):
                        bad.append(f"{r_[4]} {r_[3]} {r_[5]} {col} {r_[ix[col]]} vs {v.get(k)}")
            cv = get(args.port, "/api/eval/curves?set=M1&h=30&ev=main")
            hd, *body = csv[kc]
            ix = {c: i for i, c in enumerate(hd)}
            n_cls = len(body)
            if [U4_LABELS[r_[ix["모델"]]] for r_ in body] != [m["model"] for m in cv["models"]]:
                bad.append("분류표 모델 순서")
            for r_, m in zip(body, cv["models"]):
                if not m["complete"]:
                    if len(r_) != 8:
                        bad.append(f"분류 미완료 행에 값 {r_}")
                    continue
                for col, k in (("통합 AUROC", "auroc"), ("통합 AUPRC(AP)", "auprc"), ("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
                               ("Specificity", "specificity"), ("F1", "f1")):
                    if r_[ix[col]] != m[k]:
                        bad.append(f"분류 {m['model']} {col}")
                if [r_[ix[c]] for c in ("TP", "FP", "FN", "TN")] != [m["confusion"][c] for c in ("tp", "fp", "fn", "tn")]:
                    bad.append(f"분류 {m['model']} 혼동 행렬")
        C.add("U4-6", "CSV 내보내기 = API 값 정확히 같음(60조합 표: 집계 시점·상태·지표, 미완료는 상태만 / 모델 비교표: AUROC·AUPRC·Accuracy·Precision·Recall·Specificity·F1·TP·FP·FN·TN), 원본·checkpoint 내보내기 없음",
              not bad, bad[:5] or f"60조합 60행·모델 비교 {n_cls}행 일치")
        # U4-7 문구
        tx, tp = a0["texts"], dict(ap["texts"])
        a_mdl = u4_audit(args.port, 1440, "performance?tab=model")   # 곡선 안내 문구는 모델별 비교 탭
        tp.update({k: v for k, v in (a_mdl or {}).get("texts", {}).items() if v})
        ok = "독립 예측" in (tx.get("ts-hint") or "") and "폴드별 임계값 적용 운영점" in (tp.get("p-cv-note") or "") and "고정 색 범위" in (tp.get("p-heat-key") or "")
        C.add("U4-7", "문구: 시간축 점 = 창별 독립 예측, 빈 원 = 폴드별 임계값 적용 운영점, 히트맵 = 고정 색 범위", ok,
              f"{(tx.get('ts-hint') or '')[:50]} / {(tp.get('p-cv-note') or '')[30:70]} / {(tp.get('p-heat-key') or '')[:20]}")
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        pd.DataFrame(rows).to_csv(out / "u4_detail.csv", index=False, encoding="utf-8-sig")
    u3_integrity(C, "U4-8", t_cut)


def main():
    ap = argparse.ArgumentParser(description="웹앱 v2 검증")
    ap.add_argument("stage", choices=["w1", "w2", "w3", "w4", "w5", "w5c", "w6", "w7", "u2", "u3", "u4"])
    ap.add_argument("--before", default="", help="u2: 수정 전 API 저장본 폴더")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--patient", default=json.loads((REPO / "web" / "v2" / "config.json").read_text(encoding="utf-8"))["demo_patient"])
    ap.add_argument("--alt-patient", default=_pid("P02"))
    ap.add_argument("--no-screenshot", action="store_true")
    ap.add_argument("--models", nargs="*", default=None, help="w3·w4: 맡을 모델만(W6 분할 실행). 기본 전부")
    ap.add_argument("--hs", nargs="*", type=int, default=None, help="w3·w4: 맡을 지평만(W6 분할 실행). 기본 전부")
    a = ap.parse_args()
    out = REPO / "results" / "v2" / f"web_v2_check_{a.tag}"
    if out.exists():
        raise SystemExit(f"[!] 출력 폴더가 이미 있음: {out}")
    out.mkdir(parents=True)
    t0 = time.time()
    C = Checks()
    try:
        {"w1": w1, "w2": w2, "w3": w3, "w4": w4, "w5": w5, "w5c": w5c, "w6": w6, "w7": w7, "u2": u2, "u3": u3, "u4": u4}[a.stage](a, out, C)
    except Exception as e:  # noqa: BLE001  예외도 실패로 기록
        import traceback
        C.add("error", "예외", False, f"{type(e).__name__}: {e} {traceback.format_exc()[-800:]}")
    R = pd.DataFrame(C.rows)
    R.to_csv(out / "checks.csv", index=False, encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps(dict(stage=a.stage, patient=a.patient, n_ok=int(R.ok.sum()), n=len(R), wall_s=time.time() - t0,
                                                       code_sha=MN.CODE_SHA[:12]), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"검사 {int(R.ok.sum())}/{len(R)} 통과, {time.time() - t0:.0f}초 -> {out}")
    sys.exit(0 if R.ok.all() else 1)


if __name__ == "__main__":
    main()
