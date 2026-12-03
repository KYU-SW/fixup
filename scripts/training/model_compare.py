# v2 2차 모델 비교: 중첩 LOSO 학습·평가(2026-11-21 CJ 승인: 코드 구현·제한 시험까지, 전체 학습 실행은 별도 승인).
#
# 구성: 탐색 후보(고정), 모델 생성, 내부 GroupKFold 선택, 외부 폴드 중첩 학습(내부 선택 -> 외부 학습 전체 재적합 -> 평가 환자 예측),
#   전체 비교(run: 분할 x 지평 x 표현 x 모델, 환자별·환자 평균·통합 지표, 환자 단위 부트스트랩, 기존 고정 LR 대비 짝 차이, 보고서),
#   H30 시험(pilot, v27).
# 데이터·특징: model_baseline.prepare_data()(라벨 메모리) + model_features(개인 기준선, 표현 A·B·C). 둘 다 수정하지 않고 import.
# 시간 구조(v28 확인): ECG 창 = 5분 [w0, w0+5분), 예측 시점 t = 창 종료 시각(w0 + 5분), 라벨 = (t, t+H] 신규 사건 시작.
#   개인 기준선 이력 창은 모두 t - 5분 이전에 끝난다. 모델 입력은 ECG 특징만(CGM·라벨 미사용).
# 모델(전체 비교):
#   lr_fixed: 기존 고정 LR(StandardScaler + LogisticRegression C=1.0, balanced, lbfgs) - 내부 선택 없음. 표현 A = 기준 결과 재현.
#   lr_tuned: 같은 Pipeline, class_weight="balanced" 유지(기존 결정과 같음), C [0.01, 0.1, 1, 10]만 내부 선택 -> 4개
#   rf: n_estimators=200, max_depth [5, 10], min_samples_leaf [5, 20], class_weight [None, "balanced"] -> 8개, n_jobs=4
#   lgbm: learning_rate=0.05, n_estimators [100, 200], num_leaves [7, 15], class_weight [None, "balanced"] -> 8개, n_jobs=1
#   그 밖의 인자는 라이브러리 기본값(run_info.json에 기록). random_state = 20261121. 외부 폴드는 순차 실행.
#   트리 모델은 표준화하지 않는다(분할이 단조 변환에 무관). 후보는 시험 결과로 바꾸지 않는다(CJ 2026-11-21).
# 내부 선택 지표: 내부 검증 폴드마다 평가 가능한 검증 환자(양성·음성 모두 있음)별 AUROC를 구하고, 3겹 전체의 환자 AUROC 산술평균.
#   동점이면 후보 목록 순서가 앞선 설정. 외부 평가 환자 정보는 선택에 쓰지 않는다.
# 평가(주 지표 = 환자 평균 AUROC): 환자별 AUROC·AUPRC·lift(기존 model_baseline.patient_table, 상태 = 정상/불안정/평가 불가),
#   환자 평균 = 평가 가능 환자(평가 불가 제외, 불안정 포함) AUROC 산술평균, AUPRC·lift는 평균과 중앙값.
#   통합(pooled) AUROC·AUPRC·lift는 보조. 부트스트랩 = 기준 결과 bootstrap_samples.csv의 환자 표본 재사용(환자 복원 추출,
#   고정 예측 재사용, 재학습 변동 미반영). 짝 차이 = 같은 반복의 (모델 - 기존 고정 LR 표현 A) 값의 2.5·97.5 백분위.
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\training\model_compare.py selftest
#   .venv\Scripts\python.exe -B scripts\training\model_compare.py run --tag trial_20261121_a --horizons 30 --test-patients <환자ID>,<환자ID>
#   .venv\Scripts\python.exe -B scripts\training\model_compare.py run --tag <tag> --allow-full    (전체: 별도 승인 후에만)
#   .venv\Scripts\python.exe -B scripts\training\model_compare.py pilot --tag pilot_20261121_a
#   run 출력: results/v2/model_compare_<tag>/(summary.csv, patient.csv, selection.csv, inner_scores.csv, fold_info.csv,
#         bootstrap_replicates.csv, timing.csv, repro_lr.csv, checks.csv, run_info.json, report.md, figures/)
#   폴더가 있으면 중단(덮어쓰기 없음). 창별 예측·라벨은 저장하지 않는다.

import argparse
import ctypes
import itertools
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import model_baseline as MB  # noqa: E402
import model_features as MF  # noqa: E402
import model_report as MR  # noqa: E402

RES = REPO_ROOT / "results" / "v2"
SEED = 20261121
# 병렬: RF만 4 스레드(CJ 2026-11-21), 나머지 1. v27 시험(pilot a·b)은 모두 1로 측정했다(결과는 random_state로 같음)
N_JOBS = {"rf": 4, "lgbm": 1, "lr_fixed": 1, "lr_tuned": 1}
N_INNER = MF.N_INNER
GRIDS = {
    "lr_tuned": [dict(C=c) for c in (0.01, 0.1, 1.0, 10.0)],
    "rf": [dict(n_estimators=200, max_depth=d, min_samples_leaf=l, class_weight=w)
           for d, l, w in itertools.product([5, 10], [5, 20], [None, "balanced"])],
    "lgbm": [dict(learning_rate=0.05, n_estimators=n, num_leaves=k, class_weight=w)
             for n, k, w in itertools.product([100, 200], [7, 15], [None, "balanced"])],
}
LR_TUNED_GRID_ASSUMED = GRIDS["lr_tuned"]   # pilot 추정 함수 호환(v27에서는 가정, v28에서 C 4개로 고정)
MODEL_ORDER = ("lr_fixed", "lr_tuned", "rf", "lgbm")
REF_MODEL, REF_REP = "lr_fixed", "A"
# 사전 지정 주 비교(CJ 2026-11-21, v30, 전체 학습 전 결정): H30 고정 LR 표현 C vs 고정 LR 표현 A(개인 기준선 변화량 추가 효과).
# 나머지 비교는 탐색적(다중 비교 보정 없음)
PRIMARY = dict(scheme="id10", horizon=30, model="lr_fixed", rep="C", ref_model=REF_MODEL, ref_rep=REF_REP)
BASELINE_DIR = MF.BASELINE_DIR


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


# ============================================================ 모델
def make_model(name, params, n_jobs=None):
    """모델 이름과 후보 설정으로 학습 전 모델 객체를 만든다. n_jobs가 없으면 N_JOBS. 출력: 추정기."""
    n_jobs = N_JOBS.get(name, 1) if n_jobs is None else n_jobs
    if name == "lr_fixed":
        return make_pipeline(StandardScaler(), LogisticRegression(**MB.LR_PARAMS))
    if name == "lr_tuned":
        return make_pipeline(StandardScaler(), LogisticRegression(**{**MB.LR_PARAMS, **params}))
    if name == "rf":
        return RandomForestClassifier(random_state=SEED, n_jobs=n_jobs, **params)
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(random_state=SEED, n_jobs=n_jobs, verbose=-1, **params)
    raise ValueError(name)


def represent_c(D, hist, pmed, train_patients, rep):
    """model_features.represent 결과를 C 연속 배열로. 값은 같아도 메모리 배치가 다르면 LR(BLAS) 덧셈 순서가 달라
    1e-13 수준 차이가 났다(v28 시험 a, 기존 입력 경로와 대조). 출력: (X, 열 이름)."""
    X, cols = MF.represent(D, hist, pmed, train_patients, rep)
    if np.isnan(X).any():
        # RF·LightGBM은 NaN을 자체 처리하고 LR은 오류라 모델마다 결측 처리가 달라진다 -> 조용히 넘기지 않고 폴드 실패로 기록(v29)
        raise ValueError(f"입력 결측 {int(np.isnan(X).sum())}칸(표현 {rep}): 결측 처리 규칙 미정")
    return np.ascontiguousarray(X), cols


def predict(mdl, X):
    """양성 확률. RF는 예측만 1 스레드로 바꾼다(여러 스레드가 트리 확률을 더하는 순서가 달라 마지막 자리가 흔들림, v28 selftest에서 확인).
    학습 결과에는 영향 없음. 출력: 1차원 배열."""
    if isinstance(mdl, RandomForestClassifier) and mdl.n_jobs != 1:
        mdl.set_params(n_jobs=1)
    return mdl.predict_proba(X)[:, 1]


def patient_mean_auroc(y, s, patients):
    """평가 가능한 환자(양성·음성 모두)별 AUROC 목록. 출력: (환자 AUROC 목록, 평가 가능 환자 이름 목록)."""
    vals, names = [], []
    for p in sorted(set(patients)):
        m = patients == p
        if 0 < y[m].sum() < m.sum():
            vals.append(float(roc_auc_score(y[m], s[m])))
            names.append(p)
    return vals, names


# ============================================================ 중첩 학습(외부 폴드 하나)
def inner_select(name, grid, Dtr, groups_tr, hist, pmed, rep, log=None):
    """외부 학습 행 Dtr 안에서 내부 GroupKFold로 후보를 비교한다. 모집단 중앙값은 내부 학습 환자만.
    출력: (선택 후보 번호, 후보별 내부 점수 DataFrame)."""
    P_ = Dtr["patient"].to_numpy()
    y = Dtr["y"].to_numpy(int)
    per = {i: [] for i in range(len(grid))}
    for f, (a, b) in enumerate(MF.inner_splits(groups_tr)):
        itr_p = sorted(set(P_[a]))
        Xa, _ = represent_c(Dtr.iloc[a], hist, pmed, itr_p, rep)
        Xb, _ = represent_c(Dtr.iloc[b], hist, pmed, itr_p, rep)
        for i, params in enumerate(grid):
            t0 = time.perf_counter()
            mdl = make_model(name, params).fit(Xa, y[a])
            t1 = time.perf_counter()
            s = predict(mdl, Xb)
            t2 = time.perf_counter()
            vals, _ = patient_mean_auroc(y[b], s, P_[b])
            per[i] += vals
            if log is not None:
                log.append(dict(model=name, rep=rep, stage="inner", inner_fold=f, cand=i, n_train=len(a), n_pred=len(b),
                                n_feat=Xa.shape[1], fit_s=t1 - t0, pred_s=t2 - t1,
                                inner_train_patients=",".join(itr_p), inner_val_patients=",".join(sorted(set(P_[b])))))
    sc = pd.DataFrame([dict(cand=i, n_patient_auroc=len(v), inner_score=float(np.mean(v)) if v else np.nan) for i, v in per.items()])
    best, _ = select_best(sc["inner_score"].to_numpy(float))
    return best, sc


def select_best(scores):
    """내부 점수 배열에서 후보를 고른다. 최댓값(동점이면 목록 앞쪽). 모든 점수가 NaN(평가 가능한 내부 검증 환자 없음)이면
    첫 후보를 쓰고 근거 없음으로 표시한다(값 대체 없음, 폴드 정보에 기록). 출력: (후보 번호, 근거 있음 여부)."""
    v = np.asarray(scores, float)
    if np.isnan(v).all():
        return 0, False
    return int(np.where(np.isnan(v), -np.inf, v).argmax()), True


def outer_fold(name, grid, D, groups, test_group, hist, pmed, rep, log=None):
    """외부 폴드 하나: 내부 선택 -> 외부 학습 전체 재적합(모집단 중앙값 = 외부 학습 환자) -> 평가 환자 예측.
    출력: dict(점수, 선택 후보, 내부 점수, 재적합 정보)."""
    te = groups == test_group
    tr = ~te
    Dtr, Dte = D[tr], D[te]
    tr_p = sorted(set(Dtr["patient"]))
    best, sc = inner_select(name, grid, Dtr, groups[tr], hist, pmed, rep, log)
    Xtr, cols = represent_c(Dtr, hist, pmed, tr_p, rep)
    Xte, _ = represent_c(Dte, hist, pmed, tr_p, rep)
    t0 = time.perf_counter()
    mdl = make_model(name, grid[best]).fit(Xtr, Dtr["y"].to_numpy(int))
    t1 = time.perf_counter()
    s = predict(mdl, Xte)
    t2 = time.perf_counter()
    if log is not None:
        log.append(dict(model=name, rep=rep, stage="refit", inner_fold=-1, cand=best, n_train=len(Dtr), n_pred=len(Dte),
                        n_feat=Xtr.shape[1], fit_s=t1 - t0, pred_s=t2 - t1, inner_train_patients=",".join(tr_p),
                        inner_val_patients=",".join(sorted(set(Dte["patient"])))))
    return dict(scores=s, best=best, inner=sc, model=mdl, n_train=len(Dtr), train_patients=tr_p,
                test_patients=sorted(set(Dte["patient"])), Xtr=Xtr, Xte=Xte, cols=cols)


# ============================================================ 전체 비교: 조합 하나(분할 x 지평 x 표현 x 모델)
def core_params(mdl):
    """Pipeline이면 마지막 단계, 아니면 모델 자신의 설정. 출력: dict."""
    return mdl.steps[-1][1].get_params() if hasattr(mdl, "steps") else mdl.get_params()


def run_combo(D, groups, name, rep, hist, pmed, grids=GRIDS, test_groups=None):
    """외부 폴드를 순차로 돌려 평가 창 점수를 만든다. lr_fixed는 내부 선택 없이 외부 학습 전체에 적합.
    test_groups가 있으면 그 외부 폴드만(시험용). 실패한 폴드는 점수 NaN + 실패 기록(대체 없음).
    출력: dict(scores, selection, inner, folds, fit_s, n_fits, fails)."""
    s = np.full(len(D), np.nan)
    sel, inner, folds, fails = [], [], [], []
    fit_s, n_fits = 0.0, 0
    P_ = D["patient"].to_numpy()
    ev = D["event"].to_numpy()
    y = D["y"].to_numpy(int)
    gs = sorted(np.unique(groups)) if test_groups is None else list(test_groups)
    for g in gs:
        te, tr = groups == g, groups != g
        tr_p, te_p = sorted(set(P_[tr])), sorted(set(P_[te]))
        log = []
        try:
            if name == "lr_fixed":
                Xtr, _ = represent_c(D[tr], hist, pmed, tr_p, rep)
                Xte, _ = represent_c(D[te], hist, pmed, tr_p, rep)
                t0 = time.perf_counter()
                mdl = make_model(name, {}).fit(Xtr, y[tr])
                fit_s += time.perf_counter() - t0
                n_fits += 1
                s[te] = predict(mdl, Xte)
                best, best_score, n_tr = -1, np.nan, int(tr.sum())
                refit_ok, basis = True, "고정 설정(내부 선택 없음)"
            else:
                r = outer_fold(name, grids[name], D, groups, g, hist, pmed, rep, log)
                s[te] = r["scores"]
                Xtr, Xte = r["Xtr"], r["Xte"]
                best, n_tr = r["best"], r["n_train"]
                best_score = float(r["inner"]["inner_score"].iloc[best])
                fit_s += sum(x["fit_s"] for x in log)
                n_fits += len(log)
                exp_best, has_basis = select_best(r["inner"]["inner_score"].to_numpy(float))
                basis = "내부 점수 최고" if has_basis else "근거 없음(평가 가능 내부 검증 환자 0 -> 첫 후보)"
                cp = core_params(r["model"])
                refit_ok = bool(best == exp_best and n_tr == int(tr.sum()) and all(cp[k] == v for k, v in grids[name][best].items()))
                for _, row in r["inner"].iterrows():
                    inner.append(dict(test_group=g, cand=int(row.cand), params=json.dumps(grids[name][int(row.cand)], ensure_ascii=False),
                                      n_patient_auroc=int(row.n_patient_auroc), inner_score=row.inner_score))
        except Exception as e:  # noqa: BLE001 - 실패 폴드는 기록하고 다음 폴드로(점수는 NaN으로 남김)
            fails.append(dict(test_group=g, error=f"{type(e).__name__}: {e}"))
            continue
        # 누출 검사: 평가 환자 중앙값을 바꿔도 같은 입력(모집단 중앙값 = 학습 환자), 내부 폴드에 평가 환자 없음
        pm_alt = pmed.copy()
        pm_alt.loc[te_p] = pm_alt.loc[te_p] * 1000 + 1e6
        pop_ok = bool(np.array_equal(represent_c(D[te], hist, pm_alt, tr_p, rep)[0], Xte)
                      and np.array_equal(represent_c(D[tr], hist, pm_alt, tr_p, rep)[0], Xtr))
        il = [x for x in log if x["stage"] == "inner"]
        folds.append(dict(test_group=g, test_patients=",".join(te_p), n_train=int(tr.sum()), n_test=int(te.sum()),
                          patient_overlap=len(set(tr_p) & set(te_p)),
                          event_overlap=len(set(ev[tr & (ev != "")]) & set(ev[te & (ev != "")])),
                          inner_overlap=sum(len(set(x["inner_train_patients"].split(",")) & set(x["inner_val_patients"].split(","))) for x in il),
                          inner_has_test=sum(len(set((x["inner_train_patients"] + "," + x["inner_val_patients"]).split(",")) & set(te_p)) for x in il),
                          pop_train_only=pop_ok, refit_ok=refit_ok, selected_cand=best, inner_score_selected=best_score,
                          selection_basis=basis,
                          inner_min_patients=int(r["inner"]["n_patient_auroc"].min()) if name != "lr_fixed" else -1,
                          selected_params=json.dumps(grids[name][best], ensure_ascii=False) if best >= 0 else "고정"))
        sel.append(dict(test_group=g, selected_cand=best, params=folds[-1]["selected_params"], inner_score=best_score, selection_basis=basis))
    return dict(scores=s, selection=sel, inner=inner, folds=folds, fit_s=fit_s, n_fits=n_fits, fails=fails)


def macro_stats(PT):
    """환자 표에서 평가 가능 환자(평가 불가 제외) 기준 환자 평균·중앙값. 출력: dict."""
    ev = [r for r in PT if r["status"] != MR.STATUS_NOT_EVAL and not np.isnan(r["auroc"])]
    v = {k: np.array([r[k] for r in ev], float) for k in ("auroc", "auprc", "lift")}
    f = lambda a, fn: float(fn(a)) if len(a) else np.nan  # noqa: E731
    return dict(macro_auroc=f(v["auroc"], np.mean), median_auroc=f(v["auroc"], np.median),
                sd_auroc=float(np.std(v["auroc"], ddof=1)) if len(v["auroc"]) > 1 else np.nan,
                min_auroc=f(v["auroc"], np.min), max_auroc=f(v["auroc"], np.max),
                macro_auprc=f(v["auprc"], np.mean), median_auprc=f(v["auprc"], np.median),
                macro_lift=f(v["lift"], np.mean), median_lift=f(v["lift"], np.median), n_patients_evaluable=len(ev),
                n_patients_unstable=sum(r["status"] == MR.STATUS_UNSTABLE for r in PT),
                n_patients_not_eval=sum(r["status"] == MR.STATUS_NOT_EVAL for r in PT))


BOOT_METRICS = ("macro_auroc", "macro_auprc", "macro_lift", "auroc", "auprc", "lift")


def boot_reps(D, s, PT, boot_idx, pats):
    """환자 단위 부트스트랩(고정 예측 재사용). 반복마다 뽑힌 환자(중복 포함)의 창을 모아 통합 지표,
    뽑힌 환자 중 평가 가능 환자의 환자 지표 평균. 점수가 없는 환자는 빼고 센다. 출력: DataFrame(반복 x 지표, n_rows)."""
    by = {p: (D.loc[g.index, "y"].to_numpy(), s[g.index]) for p, g in D.groupby("patient")}
    pm = {r["patient"]: r for r in PT if r["status"] != MR.STATUS_NOT_EVAL and not np.isnan(r["auroc"])}
    rows = []
    for b, idx in enumerate(boot_idx):
        sel = [pats[i] for i in idx if pats[i] in by]
        yy = np.concatenate([by[p][0] for p in sel]) if sel else np.array([])
        ss = np.concatenate([by[p][1] for p in sel]) if sel else np.array([])
        m = MB.pooled_metrics(yy, ss) if len(yy) else dict(auroc=np.nan, auprc=np.nan, lift=np.nan)
        ev = [pm[p] for p in sel if p in pm]
        r = dict(boot_rep=b, n_rows=len(yy), auroc=m["auroc"], auprc=m["auprc"], lift=m["lift"])
        for k in ("auroc", "auprc", "lift"):
            r[f"macro_{k}"] = float(np.mean([e[k] for e in ev])) if ev else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def ci_of(v):
    """백분위 95% 구간. 출력: (하한, 상한, 유효 반복 수)."""
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), len(v)) if len(v) else (np.nan, np.nan, 0)


def compare_core(data, hist, pmed, horizons, schemes, models, reps, boot_idx, pats, grids=GRIDS, test_patients=None,
                 cs=MF.MAIN_CS, verbose=True):
    """분할 x 지평 x 표현 x 모델을 돌려 요약·환자·선택·부트스트랩·짝 차이를 만든다.
    data = {지평: 평가 창 표}. test_patients가 있으면 그 환자가 든 외부 폴드만(시험). 출력: dict(표 이름 -> DataFrame)."""
    S, PTa, SEL, INN, FI, BR, TM, FAIL, CK = [], [], [], [], [], [], [], [], []
    t_all = time.time()
    for scheme in schemes:
        for H in horizons:
            D = data[H].copy()
            G = MB.groups_for(D["patient"].to_numpy(), scheme)
            D["group"] = G
            tg = None if test_patients is None else sorted({g for g, p in zip(G, D["patient"]) if p in set(test_patients)})
            boots, masks, pts = {}, {}, {}
            for rep in reps:
                for name in models:
                    t0 = time.time()
                    r = run_combo(D, G, name, rep, hist, pmed, grids, tg)
                    wall = time.time() - t0
                    s = r["scores"]
                    mask = ~np.isnan(s)
                    masks[(name, rep)] = mask
                    De = D[mask]
                    key = dict(cond_set=cs, group_scheme=scheme, horizon=H, model=name, rep=rep)
                    PT = MB.patient_table(De, s, name, cs, scheme, H) if mask.any() else []
                    for x in PT:
                        x["rep"] = rep
                    pts[(name, rep)] = {x["patient"]: x for x in PT}
                    y = De["y"].to_numpy(int)
                    pool = MB.pooled_metrics(y, s[mask]) if mask.any() else dict(auroc=np.nan, auprc=np.nan, prevalence=np.nan, lift=np.nan)
                    t1 = time.time()
                    R = boot_reps(De, s, PT, boot_idx, pats) if mask.any() else pd.DataFrame(columns=["boot_rep", *BOOT_METRICS])
                    boot_s = time.time() - t1
                    boots[(name, rep)] = R
                    row = dict(**key, n_rows=int(mask.sum()), n_pos=int(y.sum()), n_neg=int((y == 0).sum()),
                               n_events=int(De.loc[De.y == 1, "event"].nunique()), n_patients=int(De["patient"].nunique()),
                               n_outer_folds=len(r["folds"]), n_fold_fail=len(r["fails"]), **pool, **macro_stats(PT))
                    for k in BOOT_METRICS:
                        lo, hi, n = ci_of(R[k]) if len(R) else (np.nan, np.nan, 0)
                        row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
                    row["boot_n_ok"] = int(R["macro_auroc"].notna().sum()) if len(R) else 0
                    S.append(row)
                    PTa += PT
                    for x in r["selection"]:
                        SEL.append(dict(**key, **x))
                    for x in r["inner"]:
                        INN.append(dict(**key, **x))
                    for x in r["folds"]:
                        FI.append(dict(**key, **x))
                    for x in r["fails"]:
                        FAIL.append(dict(**key, **x))
                    if len(R):
                        BR.append(R.assign(**key))
                    TM.append(dict(**key, n_fits=r["n_fits"], fit_s=round(r["fit_s"], 3), wall_s=round(wall, 3), boot_s=round(boot_s, 3)))
                    if verbose:
                        print(f"  {scheme} H{H} {rep} {name}: 폴드 {len(r['folds'])}, 적합 {r['n_fits']}, {wall:.1f}초 (누적 {time.time() - t_all:.0f}초)", flush=True)
            # 같은 평가 창·라벨: 모든 조합의 예측 창이 같아야 짝 비교가 성립
            ms = list(masks.values())
            CK.append(dict(check="same_eval_windows", target=f"{scheme} H{H} 모든 모델·표현 예측 창 동일", expected=True,
                           got=bool(all(np.array_equal(ms[0], m) for m in ms)), ok=bool(all(np.array_equal(ms[0], m) for m in ms))))
            # 기존 고정 LR(표현 A) 대비 짝 차이
            if (REF_MODEL, REF_REP) in boots:
                Rr = boots[(REF_MODEL, REF_REP)].set_index("boot_rep")
                ref = next(x for x in S if x["group_scheme"] == scheme and x["horizon"] == H and x["model"] == REF_MODEL and x["rep"] == REF_REP)
                for x in S:
                    if x["group_scheme"] != scheme or x["horizon"] != H:
                        continue
                    Rc = boots[(x["model"], x["rep"])].set_index("boot_rep")
                    for k in BOOT_METRICS:
                        x[f"d_{k}"] = x[k] - ref[k] if not (np.isnan(x[k]) or np.isnan(ref[k])) else np.nan
                        lo, hi, n = ci_of((Rc[k] - Rr[k]).to_numpy(float))
                        x[f"d_{k}_lo"], x[f"d_{k}_hi"] = lo, hi
                    x["d_boot_n_ok"] = int((Rc["macro_auroc"] - Rr["macro_auroc"]).notna().sum())
                    pr, pc = pts[(REF_MODEL, REF_REP)], pts[(x["model"], x["rep"])]
                    both = [p for p in pc if p in pr and pc[p]["status"] != MR.STATUS_NOT_EVAL and pr[p]["status"] != MR.STATUS_NOT_EVAL]
                    dv = np.array([pc[p]["auroc"] - pr[p]["auroc"] for p in both], float)
                    x["paired_patients"] = len(both)
                    x["patients_higher"] = int((dv > 0).sum())
                    x["patients_lower"] = int((dv < 0).sum())
    out = dict(summary=pd.DataFrame(S), patient=pd.DataFrame(PTa), selection=pd.DataFrame(SEL), inner_scores=pd.DataFrame(INN),
               fold_info=pd.DataFrame(FI), bootstrap_replicates=pd.concat(BR, ignore_index=True) if BR else pd.DataFrame(),
               timing=pd.DataFrame(TM), failures=pd.DataFrame(FAIL), checks=pd.DataFrame(CK))
    return out


def repro_lr(data, horizons, schemes, hist, pmed, pats, test_patients=None):
    """기존 고정 LR(표현 A)을 모든 외부 폴드로 다시 돌려 기준 결과와 대조(학습 비용 작음).
    출력: DataFrame(분할, 지평, 값, 기준, 새 값, 절대 차이)과 점수 경로 동일 여부 목록."""
    base_S = pd.read_csv(BASELINE_DIR / "summary_model_horizon.csv")
    base_P = pd.read_csv(BASELINE_DIR / "patient_loso.csv")
    rows, same = [], []
    for scheme in schemes:
        for H in horizons:
            D = data[H].copy()
            G = MB.groups_for(D["patient"].to_numpy(), scheme)
            D["group"] = G
            r = run_combo(D, G, "lr_fixed", "A", hist, pmed)
            s = r["scores"]
            s_mb, _ = MB.loso(D[MF.FEATS].to_numpy(float), D["y"].to_numpy(int), G, "lr")
            same.append(dict(group_scheme=scheme, horizon=H, identical=bool(np.array_equal(s, s_mb))))
            y = D["y"].to_numpy(int)
            m = MB.pooled_metrics(y, s)
            PT = MB.patient_table(D, s, "lr", MF.MAIN_CS, scheme, H)
            ms = macro_stats(PT)
            b = base_S[(base_S.cond_set == MF.MAIN_CS) & (base_S.group_scheme == scheme) & (base_S.model == "lr") & (base_S.horizon == H)]
            if b.empty:
                continue
            b = b.iloc[0]
            for k, v in (("n_pos", int(y.sum())), ("n_neg", int((y == 0).sum())), ("auroc", m["auroc"]), ("auprc", m["auprc"]),
                         ("lift", m["lift"]), ("macro_auroc", ms["macro_auroc"]), ("n_patients_evaluable", ms["n_patients_evaluable"])):
                rows.append(dict(group_scheme=scheme, horizon=H, metric=k, baseline=b[k], new=v, abs_diff=abs(float(b[k]) - float(v))))
            bp = base_P[(base_P.cond_set == MF.MAIN_CS) & (base_P.group_scheme == scheme) & (base_P.model == "lr") & (base_P.horizon == H)].set_index("patient")
            dmax = max(abs(float(bp.at[x["patient"], "auroc"]) - float(x["auroc"])) if not np.isnan(x["auroc"]) else 0.0 for x in PT)
            rows.append(dict(group_scheme=scheme, horizon=H, metric="patient_auroc_max", baseline=0.0, new=dmax, abs_diff=dmax))
    return pd.DataFrame(rows), same


def run(args):
    out = RES / f"model_compare_{args.tag}"
    if out.exists():
        sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {out}")
    test_patients = [p for p in args.test_patients.split(",") if p] or None
    if test_patients is None and not args.allow_full:
        sys.exit("[중단] 외부 폴드를 제한하지 않은 전체 학습은 --allow-full이 필요하다(CJ 별도 승인 후에만).")
    horizons = tuple(int(h) for h in args.horizons.split(","))
    schemes = tuple(args.schemes.split(","))
    models = tuple(m for m in MODEL_ORDER if m in args.models.split(","))
    reps = tuple(r for r in MF.REPS if r in args.reps.split(","))
    t_all = time.time()
    data, FA, F, _ = MF.load_data(horizons)
    data = {H: data[(MF.MAIN_CS, H)] for H in horizons}
    hist = MF.personal_history(FA)
    pmed = MF.patient_medians(FA)
    pats = sorted(next(iter(data.values()))["patient"].unique())
    boot_idx = MF.load_boot_idx(pats)[: args.n_boot]
    ck = []

    def add(name, target, exp, got, tol=None):
        ok = (abs(float(got) - float(exp)) <= tol) if tol is not None else bool(exp == got)
        ck.append(dict(check=name, target=target, expected=exp, got=got, ok=bool(ok)))

    # 입력 = ECG 특징만: 표현 열 이름, 라벨을 섞어도 입력 불변
    D0 = data[horizons[0]]
    for rep in reps:
        X, cols = represent_c(D0, hist, pmed, pats[1:], rep)
        Dp = D0.assign(y=np.random.default_rng(SEED).permutation(D0["y"].to_numpy()))
        add("input_ecg_only", f"표현 {rep} 입력 열 = HRV 특징·변화량만", True, bool(all(c.startswith(("M0_", "d_")) for c in cols)))
        add("input_label_independent", f"표현 {rep} 라벨을 섞어도 입력 동일", True, bool(np.array_equal(X, represent_c(Dp, hist, pmed, pats[1:], rep)[0])))
    # 시간 구조: 평가 창 시작 + 5분 = 예측 시점, 이력 마지막 창 종료 <= 현재 창 시작
    nbad = 0
    for H in horizons:
        D = data[H]
        w0 = F.loc[D["row"].to_numpy(), "w0"].to_numpy()
        nbad += int((w0 + MF.MD.C.ECG_INPUT_MIN * 60 * 10**9 != D["t"].to_numpy()).sum())
    add("window_end_is_prediction_time", "평가 창 종료 시각 != 예측 시점 수", 0, nbad)
    # 기존 고정 LR 재현(모든 외부 폴드)
    RP, same = repro_lr(data, horizons, schemes, hist, pmed, pats)
    add("repro_lr_scores", "고정 LR 표현 A 점수 = 기존 입력 경로(분할 x 지평)", True, bool(all(x["identical"] for x in same)))
    if len(RP):
        add("repro_lr_baseline", f"기준 결과 대비 {len(RP)}값 최대 절대 차이(허용 1e-9)", 0.0, float(RP["abs_diff"].max()), tol=1e-9)
    # 비교
    O = compare_core(data, hist, pmed, horizons, schemes, models, reps, boot_idx, pats, GRIDS, test_patients)
    FIo = O["fold_info"]
    add("fold_patient_overlap", "외부 학습·평가 환자 겹침 합", 0, int(FIo["patient_overlap"].sum()))
    add("fold_event_overlap", "외부 학습·평가 사건 겹침 합", 0, int(FIo["event_overlap"].sum()))
    add("inner_overlap", "내부 학습·검증 환자 겹침 합", 0, int(FIo["inner_overlap"].sum()))
    add("inner_has_test", "내부 폴드의 외부 평가 환자 합", 0, int(FIo["inner_has_test"].sum()))
    add("pop_train_only", "평가 환자 중앙값을 바꿔도 입력 동일(폴드 수)", len(FIo), int(FIo["pop_train_only"].sum()))
    add("refit_structure", "선택 = 내부 최고·재적합 = 외부 학습 전체·설정 일치(폴드 수)", len(FIo), int(FIo["refit_ok"].sum()))
    add("fold_failures", "폴드 실패 수", 0, len(O["failures"]))
    add("inner_selection_basis", "내부 선택 근거 없음(평가 가능 내부 검증 환자 0) 폴드 수", 0,
        int((FIo["selection_basis"].str.startswith("근거 없음")).sum()))
    CKo = O["checks"]
    add("same_eval_windows_all", "분할 x 지평마다 모든 조합 예측 창 동일", len(CKo), int(CKo["ok"].sum()))
    # 재실행 동일(첫 지평·첫 분할·튜닝 LR 또는 첫 모델, 첫 외부 폴드)
    D = data[horizons[0]]
    G = MB.groups_for(D["patient"].to_numpy(), schemes[0])
    g0 = sorted(set(O["fold_info"]["test_group"]))[0]
    mname = "lr_tuned" if "lr_tuned" in models else models[0]
    a1 = run_combo(D, G, mname, reps[0], hist, pmed, GRIDS, [g0])["scores"]
    a2 = run_combo(D, G, mname, reps[0], hist, pmed, GRIDS, [g0])["scores"]
    add("rerun_identical", f"{mname} {reps[0]} 외부 폴드 {g0} 재실행 점수 동일", True, bool(np.allclose(a1, a2, equal_nan=True) and np.array_equal(np.isnan(a1), np.isnan(a2))))
    # 부트스트랩: 기준 결과의 환자 표본, 반복의 창 수 = 뽑힌 환자 창 수 합
    BRo = O["bootstrap_replicates"]
    if len(BRo):
        r0 = BRo.iloc[0]
        Dh = data[int(r0["horizon"])]
        cnt = Dh.groupby("patient").size()
        pred_p = set(FIo[(FIo.horizon == r0["horizon"]) & (FIo.model == r0["model"]) & (FIo.rep == r0["rep"])
                         & (FIo.group_scheme == r0["group_scheme"])]["test_patients"].str.split(",").sum())
        exp_n = int(sum(cnt[pats[i]] for i in boot_idx[int(r0["boot_rep"])] if pats[i] in pred_p))
        add("boot_patient_resample", "부트스트랩 첫 반복 창 수 = 뽑힌 환자 창 수 합", exp_n, int(r0["n_rows"]))
    add("boot_samples_from_baseline", "부트스트랩 환자 표본 = 기준 결과 bootstrap_samples.csv", f"{len(boot_idx)}x{len(pats)}", f"{boot_idx.shape[0]}x{boot_idx.shape[1]}")

    out.mkdir(parents=True)
    (out / "figures").mkdir()
    for k, df in O.items():
        if k in ("checks", "failures") and df.empty:
            continue
        df.to_csv(out / f"{k}.csv", index=False, encoding="utf-8")
    RP.to_csv(out / "repro_lr.csv", index=False, encoding="utf-8")
    CK = pd.concat([pd.DataFrame(ck), CKo], ignore_index=True)
    CK.to_csv(out / "checks.csv", index=False, encoding="utf-8")
    import lightgbm
    import hashlib
    code_sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).resolve().parents[1].rglob("model_*.py"))}
    info = dict(tag=args.tag, trial=test_patients is not None, test_patients=test_patients, horizons=list(horizons), schemes=list(schemes),
                primary=PRIMARY, code_sha256=code_sha,
                models=list(models), reps=list(reps), grids=GRIDS, n_jobs=N_JOBS, n_inner=N_INNER, seed=SEED, n_boot=int(len(boot_idx)),
                reference=f"{REF_MODEL} 표현 {REF_REP}", cond_set=MF.MAIN_CS, shrink_k=MF.SHRINK_K, patients=pats,
                model_params_full={m: core_params(make_model(m, GRIDS[m][0] if m in GRIDS else {})) for m in models},
                inner_metric="내부 검증 환자별 AUROC(평가 가능 환자) 산술평균, 동점은 앞선 후보",
                checks_pass=int(CK.ok.sum()), checks_total=len(CK), seconds=round(time.time() - t_all, 1),
                versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, lightgbm=lightgbm.__version__,
                              numpy=np.__version__, pandas=pd.__version__))
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    MR.write_compare_report(out, O["summary"], O["patient"], O["selection"], O["timing"], CK, RP, info)
    print(f"완료: 검사 {info['checks_pass']}/{info['checks_total']}, {info['seconds']}초 -> {out}")
    if info["checks_pass"] != info["checks_total"]:
        sys.exit(1)


# ============================================================ 메모리(Windows 작업 집합, psutil 미설치)
class _PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def memory_mb():
    """현재 프로세스 작업 집합과 최고치(MB). Windows가 아니거나 실패하면 (NaN, NaN)과 사유를 돌려준다."""
    try:
        c = _PMC()
        c.cb = ctypes.sizeof(_PMC)
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        # 64비트에서 핸들을 int로 받으면 잘려 호출이 실패한다(시험 a에서 확인) -> 포인터형으로 지정
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        h = k32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
            return np.nan, np.nan, "GetProcessMemoryInfo 실패"
        return c.WorkingSetSize / 2**20, c.PeakWorkingSetSize / 2**20, ""
    except Exception as e:  # noqa: BLE001 - 측정 실패를 결과에 표시하고 계속
        return np.nan, np.nan, f"{type(e).__name__}: {e}"


# ============================================================ H30 시험
def pilot(args):
    out = RES / f"model_compare_{args.tag}"
    if out.exists():
        sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {out}")
    t_all = time.time()
    ck, log, mem, fails, inner_rows, sel_rows, stage_s = [], [], [], [], [], [], {}

    def add(name, target, exp, got):
        ck.append(dict(check=name, target=target, expected=exp, got=got, ok=bool(exp == got)))

    def snap(label):
        cur, peak, why = memory_mb()
        mem.append(dict(stage=label, working_set_mb=round(cur, 1), peak_working_set_mb=round(peak, 1), note=why, t_s=round(time.time() - t_all, 1)))

    snap("start")
    t0 = time.time()
    data, FA, F, _ = MF.load_data((30,))
    D = data[(MF.MAIN_CS, 30)]
    stage_s["load_data_s"] = time.time() - t0
    t0 = time.time()
    hist = MF.personal_history(FA)
    pmed = MF.patient_medians(FA)
    stage_s["history_s"] = time.time() - t0
    snap("after_data")
    pats = sorted(D["patient"].unique())
    groups = MB.groups_for(D["patient"].to_numpy(), "id10")
    test_g = args.test_patient
    reps_cands = {"rf": [0, len(GRIDS["rf"]) - 1], "lgbm": [0, len(GRIDS["lgbm"]) - 1]}   # 대표 후보: 목록 처음·끝

    # ---- 1) 경로 검사: 모델 2 x 표현 3, 외부 폴드 1개(평가 환자 test_g), 대표 후보 2개로 내부 선택 -> 재적합 -> 예측
    for name in ("rf", "lgbm"):
        sub = [GRIDS[name][i] for i in reps_cands[name]]
        for rep in MF.REPS:
            try:
                r = outer_fold(name, sub, D, groups, test_g, hist, pmed, rep, log)
            except Exception as e:  # noqa: BLE001 - 실패를 기록하고 다음 조합으로
                fails.append(dict(model=name, rep=rep, error=f"{type(e).__name__}: {e}"))
                print(f"  [실패] {name} {rep}: {e}", flush=True)
                continue
            s = r["scores"]
            tr_p, te_p = r["train_patients"], r["test_patients"]
            ncol = {"A": 5, "B": 5, "C": 10}[rep]
            add("input_shape", f"{name} {rep} 학습·평가 입력 열 수", f"{ncol},{ncol}", f"{r['Xtr'].shape[1]},{r['Xte'].shape[1]}")
            add("input_nan", f"{name} {rep} 입력 결측", 0, int(np.isnan(r["Xtr"]).sum() + np.isnan(r["Xte"]).sum()))
            add("pred_valid", f"{name} {rep} 평가 창 예측 수·범위[0,1]", f"{int((groups == test_g).sum())},True",
                f"{len(s)},{bool(np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1)}")
            add("outer_overlap", f"{name} {rep} 외부 학습·평가 환자 겹침", 0, len(set(tr_p) & set(te_p)))
            ilog = [x for x in log if x["model"] == name and x["rep"] == rep and x["stage"] == "inner"]
            n_ov = sum(len(set(x["inner_train_patients"].split(",")) & set(x["inner_val_patients"].split(","))) for x in ilog)
            n_te = sum(len(set(x["inner_train_patients"].split(",") + x["inner_val_patients"].split(",")) & set(te_p)) for x in ilog)
            add("inner_overlap", f"{name} {rep} 내부 학습·검증 환자 겹침(3겹 x 후보)", 0, n_ov)
            add("inner_excludes_test", f"{name} {rep} 내부 폴드에 외부 평가 환자 포함", 0, n_te)
            add("inner_covers_train", f"{name} {rep} 내부 검증 환자 합 = 외부 학습 환자", ",".join(tr_p),
                ",".join(sorted({p for x in ilog if x["cand"] == 0 for p in x["inner_val_patients"].split(",")})))
            # 모집단 중앙값 = 외부 학습 환자만: 평가 환자 중앙값을 바꿔 다시 만든 입력이 같아야 한다
            pm_alt = pmed.copy()
            pm_alt.loc[te_p] = pm_alt.loc[te_p] * 1000 + 1e6
            Xte2, _ = represent_c(D[groups == test_g], hist, pm_alt, tr_p, rep)
            Xtr2, _ = represent_c(D[groups != test_g], hist, pm_alt, tr_p, rep)
            add("pop_train_only", f"{name} {rep} 평가 환자 중앙값을 바꿔도 학습·평가 입력 동일", True,
                bool(np.array_equal(Xte2, r["Xte"]) and np.array_equal(Xtr2, r["Xtr"])))
            # 재적합 구조: 선택 후보 = 내부 점수 최댓값(첫 위치), 재적합 행 = 외부 학습 전체, 재적합 설정 = 선택 후보
            sc = r["inner"]
            exp_best = int(sc["inner_score"].fillna(-np.inf).to_numpy().argmax())
            fitted = r["model"].get_params()
            same = all(fitted[k] == v for k, v in sub[r["best"]].items())
            add("refit_structure", f"{name} {rep} 선택 = 내부 최고, 재적합 행 = 외부 학습 전체, 설정 일치", f"{exp_best},{int((groups != test_g).sum())},True",
                f"{r['best']},{r['n_train']},{same}")
            for _, row in sc.iterrows():
                inner_rows.append(dict(model=name, rep=rep, test_patient=test_g, cand=reps_cands[name][int(row.cand)],
                                       params=json.dumps(sub[int(row.cand)], ensure_ascii=False), n_patient_auroc=int(row.n_patient_auroc),
                                       inner_score=row.inner_score))
            sel_rows.append(dict(model=name, rep=rep, test_patient=test_g, selected_cand=reps_cands[name][r["best"]],
                                 params=json.dumps(sub[r["best"]], ensure_ascii=False)))
            print(f"  경로 {name} {rep}: 선택 후보 {reps_cands[name][r['best']]}, {time.time() - t_all:.0f}초", flush=True)
        snap(f"after_path_{name}")

    # ---- 2) 시간: 후보 8개 전부를 내부 학습 크기(외부 학습의 첫 내부 폴드)와 외부 학습 전체 크기에서 1회씩(표현 C = 열 최대)
    tr = groups != test_g
    Dtr = D[tr]
    tr_p = sorted(set(Dtr["patient"]))
    a, b = MF.inner_splits(groups[tr])[0]
    itr_p = sorted(set(Dtr["patient"].to_numpy()[a]))
    Xa, _ = represent_c(Dtr.iloc[a], hist, pmed, itr_p, "C")
    Xb, _ = represent_c(Dtr.iloc[b], hist, pmed, itr_p, "C")
    Xfull, _ = represent_c(Dtr, hist, pmed, tr_p, "C")
    Xte, _ = represent_c(D[~tr], hist, pmed, tr_p, "C")
    ya, yfull = Dtr["y"].to_numpy(int)[a], Dtr["y"].to_numpy(int)
    for name in ("rf", "lgbm"):
        for i, params in enumerate(GRIDS[name]):
            for size, (Xf, yf, Xp) in (("inner", (Xa, ya, Xb)), ("full", (Xfull, yfull, Xte))):
                try:
                    t0 = time.perf_counter()
                    mdl = make_model(name, params).fit(Xf, yf)
                    t1 = time.perf_counter()
                    mdl.predict_proba(Xp)
                    t2 = time.perf_counter()
                    log.append(dict(model=name, rep="C", stage=f"timing_{size}", inner_fold=0 if size == "inner" else -1, cand=i,
                                    n_train=len(yf), n_pred=len(Xp), n_feat=Xf.shape[1], fit_s=t1 - t0, pred_s=t2 - t1,
                                    inner_train_patients="", inner_val_patients=""))
                except Exception as e:  # noqa: BLE001
                    fails.append(dict(model=name, rep="C", error=f"timing cand {i} {size}: {type(e).__name__}: {e}"))
        snap(f"after_timing_{name}")
        # 재현: 같은 설정 두 번 적합 -> 같은 예측
        p = GRIDS[name][-1]
        s1 = predict(make_model(name, p).fit(Xa, ya), Xb)
        s2 = predict(make_model(name, p).fit(Xa, ya), Xb)
        add("refit_reproducible", f"{name} 같은 설정·같은 입력 두 번 적합 예측 동일", True, bool(np.array_equal(s1, s2)))
        # 참고: 병렬 4 스레드 1회(가장 무거운 후보, 외부 학습 전체)
        t0 = time.perf_counter()
        make_model(name, p, n_jobs=4).fit(Xfull, yfull)
        stage_s[f"{name}_full_last_cand_njobs4_s"] = time.perf_counter() - t0
    snap("end_fits")

    # ---- 3) 고정 LR·튜닝 LR 적합 시간(전체 비용 추정용, LR은 기존 설정만 학습: 기존 고정 LR 1회)
    t0 = time.perf_counter()
    MB.fit_predict("lr", Xfull[:, :5], yfull, Xte[:, :5])
    stage_s["lr_fixed_full_fit_predict_s"] = time.perf_counter() - t0

    # ---- 4) 저장·추정
    LG = pd.DataFrame(log)
    add("no_failures", "학습·예측 실패 수", 0, len(fails))
    add("all_models_reps_path", "경로 검사 조합 수(모델 2 x 표현 3)", 6, len(sel_rows))
    EST = estimate(LG, stage_s, len(pats))
    out.mkdir(parents=True)
    CK = pd.DataFrame(ck)
    CK.to_csv(out / "checks.csv", index=False, encoding="utf-8")
    LG.to_csv(out / "fit_timing.csv", index=False, encoding="utf-8")
    pd.DataFrame(inner_rows).to_csv(out / "inner_scores.csv", index=False, encoding="utf-8")
    pd.DataFrame(sel_rows).to_csv(out / "selection.csv", index=False, encoding="utf-8")
    pd.DataFrame(mem).to_csv(out / "memory.csv", index=False, encoding="utf-8")
    EST.to_csv(out / "estimate.csv", index=False, encoding="utf-8")
    if fails:
        pd.DataFrame(fails).to_csv(out / "failures.csv", index=False, encoding="utf-8")
    import lightgbm
    defaults = dict(rf={k: v for k, v in make_model("rf", GRIDS["rf"][0]).get_params().items()},
                    lgbm={k: v for k, v in make_model("lgbm", GRIDS["lgbm"][0]).get_params().items()})
    info = dict(tag=args.tag, horizon=30, cond_set=MF.MAIN_CS, scheme="id10", test_patient=test_g, n_inner=N_INNER, seed=SEED, n_jobs=N_JOBS,
                grids=GRIDS, path_candidates=reps_cands, lr_tuned_grid_assumed=LR_TUNED_GRID_ASSUMED, model_params_full=defaults,
                inner_metric="내부 검증 환자별 AUROC(평가 가능 환자) 산술평균, 3겹 전체 환자 값을 모아 평균, 동점은 앞선 후보",
                outer_metrics_computed=False, stage_s={k: round(v, 3) for k, v in stage_s.items()},
                checks_pass=int(CK.ok.sum()), checks_total=len(CK), n_fits=len(LG), n_failures=len(fails), seconds=round(time.time() - t_all, 1),
                versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, lightgbm=lightgbm.__version__,
                              numpy=np.__version__, pandas=pd.__version__))
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    write_pilot_report(out, CK, LG, pd.DataFrame(mem), EST, pd.DataFrame(sel_rows), info)
    print(f"완료: 검사 {info['checks_pass']}/{info['checks_total']}, 적합 {len(LG)}회, 실패 {len(fails)}, {info['seconds']}초 -> {out}")
    if info["checks_pass"] != info["checks_total"]:
        sys.exit(1)


def estimate(LG, stage_s, n_pat):
    """측정한 적합 시간으로 전체 비교 적합 횟수와 시간을 계산한다. 출력: DataFrame(행 = 모델 x 분할)."""
    rows = []
    n_rep, n_h = len(MF.REPS), 4
    for scheme, n_out in (("id10", n_pat), ("grp6", 6)):
        for model, G in (("lr_fixed", 0), ("lr_tuned", len(LR_TUNED_GRID_ASSUMED)), ("rf", len(GRIDS["rf"])), ("lgbm", len(GRIDS["lgbm"]))):
            inner_fits = n_out * N_INNER * G * n_rep * n_h
            refits = n_out * n_rep * n_h
            if model in ("rf", "lgbm"):
                ti = LG[(LG.model == model) & (LG.stage == "timing_inner")]
                tf = LG[(LG.model == model) & (LG.stage == "timing_full")]
                # 내부: 후보마다 측정 시간 x (외부 폴드 x 3겹 x 표현 x 지평), 재적합: 후보 평균·최댓값으로 범위
                inner_s = float((ti["fit_s"] + ti["pred_s"]).sum()) * n_out * N_INNER * n_rep * n_h
                refit_mean = float((tf["fit_s"] + tf["pred_s"]).mean()) * refits
                refit_max = float((tf["fit_s"] + tf["pred_s"]).max()) * refits
                basis = "측정(H30 <환자ID> 폴드, 표현 C, n_jobs=1) x 횟수"
            else:
                t_lr = stage_s["lr_fixed_full_fit_predict_s"]
                inner_s = t_lr * inner_fits
                refit_mean = refit_max = t_lr * refits
                basis = "추정(고정 LR 외부 학습 전체 1회 시간을 모든 적합에 적용" + ("; 튜닝 LR 후보 4개는 가정)" if G else ")")
            rows.append(dict(scheme=scheme, model=model, n_cand=G, outer_folds=n_out, inner_fits=inner_fits, refits=refits,
                             total_fits=inner_fits + refits, est_fit_s_low=inner_s + refit_mean, est_fit_s_high=inner_s + refit_max, basis=basis))
    return pd.DataFrame(rows)


def write_pilot_report(out, CK, LG, MEM, EST, SEL, info):
    """H30 시험 보고서. 출력: 없음(report.md)."""
    L = [f"# 2차 모델 비교 H30 시험 ({info['tag']})", "",
         f"검사 {info['checks_pass']}/{info['checks_total']}, 적합 {info['n_fits']}회, 실패 {info['n_failures']}회, {info['seconds']}초. "
         f"외부 폴드 1개(평가 환자 {info['test_patient']}), 10 ID 구조, 내부 GroupKFold {info['n_inner']}겹. 외부 평가 성능은 계산하지 않음.", "",
         "## 1. 적합 시간(초, 표현 C, n_jobs=1)", ""]
    T = LG[LG.stage.str.startswith("timing")].copy()
    T["params"] = [json.dumps(GRIDS[m][c], ensure_ascii=False) for m, c in zip(T.model, T.cand)]
    piv = T.pivot_table(index=["model", "cand", "params"], columns="stage", values="fit_s").reset_index()
    L += MR.md_table(["모델", "후보", "설정", "내부 크기 적합", "외부 학습 전체 적합"],
                     [[r.model, r.cand, r.params, f"{r.timing_inner:.2f}", f"{r.timing_full:.2f}"] for r in piv.itertuples()])
    L += ["", "## 2. 경로 검사 선택 결과(대표 후보 2개, 선택 근거 = 내부 점수, 참고용)", ""]
    L += MR.md_table(["모델", "표현", "선택 후보"], [[r.model, r.rep, r.selected_cand] for r in SEL.itertuples()])
    L += ["", "## 3. 메모리(프로세스 작업 집합, MB)", ""]
    L += MR.md_table(["단계", "현재", "최고", "시각(초)"], [[r.stage, r.working_set_mb, r.peak_working_set_mb, r.t_s] for r in MEM.itertuples()])
    L += ["", "## 4. 전체 비교 적합 횟수·시간 추정(4지평 x 표현 3)", ""]
    L += MR.md_table(["분할", "모델", "후보", "외부 폴드", "내부 적합", "재적합", "합계", "적합 시간(분)", "근거"],
                     [[r.scheme, r.model, r.n_cand, r.outer_folds, MR.fmt_int(r.inner_fits), r.refits, MR.fmt_int(r.total_fits),
                       f"{r.est_fit_s_low / 60:.1f}~{r.est_fit_s_high / 60:.1f}", r.basis] for r in EST.itertuples()])
    L += ["", "## 5. 검사", ""]
    L += MR.md_table(["검사", "대상", "기대", "결과", "통과"], [[r.check, r.target, r.expected, r.got, "OK" if r.ok else "실패"] for r in CK.itertuples()])
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ============================================================ 합성 시험
def selftest():
    """합성 자료로 후보 수·내부 선택·재적합 구조·환자 평균 AUROC를 확인한다. 실패가 있으면 1."""
    fails = []

    def ok(name, cond):
        print(("[OK] " if cond else "[실패] ") + name)
        if not cond:
            fails.append(name)
    ok("RF 후보 8개, LightGBM 후보 8개", len(GRIDS["rf"]) == 8 and len(GRIDS["lgbm"]) == 8)
    ok("RF n_estimators 200 고정, LightGBM learning_rate 0.05 고정",
       {g["n_estimators"] for g in GRIDS["rf"]} == {200} and {g["learning_rate"] for g in GRIDS["lgbm"]} == {0.05})
    y = np.array([0, 1, 0, 1, 0, 0, 1, 1, 0, 0])
    s = np.array([.1, .9, .2, .8, .3, .4, .2, .1, .5, .6])
    P_ = np.array(["a"] * 4 + ["b"] * 4 + ["c"] * 2)
    vals, names = patient_mean_auroc(y, s, P_)
    ok("환자 AUROC: 양성 없는 환자 c 제외, a = 1.0, b = 0.0", names == ["a", "b"] and vals == [1.0, 0.0])
    # 작은 합성 표로 중첩 경로
    rng = np.random.default_rng(1)
    rows = []
    for p in ["p1", "p2", "p3", "p4", "p5"]:
        for k in range(60):
            rows.append(dict(dataset="x", patient=p, w0=k * 5 * 60 * 10**9, M0_MeanNN=rng.normal(800, 50), M0_SDNN=rng.normal(50, 5),
                             M0_RMSSD=rng.normal(30, 5), M0_pNN50=rng.normal(5, 1), M0_SD2=rng.normal(70, 5), y=int(k % 10 == 0)))
    F = pd.DataFrame(rows)
    D = F.assign(row=F.index)
    hist = MF.personal_history(F)
    pmed = MF.patient_medians(F)
    G = D["patient"].to_numpy()
    grid = [dict(n_estimators=10, max_depth=2, min_samples_leaf=5, class_weight=None),
            dict(n_estimators=10, max_depth=3, min_samples_leaf=5, class_weight="balanced")]
    log = []
    r = outer_fold("rf", grid, D, G, "p5", hist, pmed, "C", log)
    ok("중첩: 평가 환자 예측 수 = 60, 재적합 행 = 240", len(r["scores"]) == 60 and r["n_train"] == 240)
    ok("중첩: 내부 3겹 x 후보 2 = 6 적합 + 재적합 1", sum(x["stage"] == "inner" for x in log) == 6 and sum(x["stage"] == "refit" for x in log) == 1)
    ok("중첩: 내부 폴드에 평가 환자 없음", all("p5" not in x["inner_train_patients"] + x["inner_val_patients"] for x in log if x["stage"] == "inner"))
    ok("중첩: 선택 = 내부 점수 최댓값", r["best"] == int(r["inner"]["inner_score"].fillna(-np.inf).to_numpy().argmax()))
    ok("선택 규칙: 최댓값, 동점 = 앞 후보, NaN 무시", select_best([0.5, 0.7, 0.7]) == (1, True) and select_best([np.nan, 0.6, 0.4]) == (1, True))
    ok("선택 규칙: 모든 후보 NaN -> 첫 후보 + 근거 없음 표시(값 대체 없음)", select_best([np.nan, np.nan]) == (0, False))
    Dn = pd.DataFrame(dict(dataset="x", patient=["a", "a"], w0=[0, 300 * 10**9], row=[0, 1], M0_MeanNN=[800.0, np.nan],
                           M0_SDNN=[50.0, 50.0], M0_RMSSD=[30.0, 30.0], M0_pNN50=[5.0, 5.0], M0_SD2=[70.0, 70.0]))
    try:
        represent_c(Dn, MF.personal_history(Dn), MF.patient_medians(Dn), ["a"], "A")
        ok("결측 입력은 오류(모델마다 결측 처리 달라지는 것 방지)", False)
    except ValueError:
        ok("결측 입력은 오류(모델마다 결측 처리 달라지는 것 방지)", True)
    r2 = outer_fold("rf", grid, D, G, "p5", hist, pmed, "C")
    ok("중첩: 재실행 예측 동일", np.array_equal(r["scores"], r2["scores"]))
    lg = []
    r3 = outer_fold("lgbm", [dict(learning_rate=0.05, n_estimators=10, num_leaves=3, class_weight=None)], D, G, "p1", hist, pmed, "B", lg)
    ok("LightGBM 경로: 예측 수 60, 범위 [0,1]", len(r3["scores"]) == 60 and r3["scores"].min() >= 0 and r3["scores"].max() <= 1)
    cur, peak, why = memory_mb()
    ok("메모리 측정 값 있음(Windows)", (not np.isnan(cur)) and peak >= cur > 0)
    fails += selftest_compare(ok)
    print(f"selftest: {len(fails)}건 실패" if fails else "selftest: 모두 통과")
    return 1 if fails else 0


def selftest_compare(ok):
    """합성 자료로 전체 비교 경로(compare_core·보고서)를 끝까지 돌린다. 출력: 실패 이름 목록(ok가 기록한 것과 별개로 빈 목록)."""
    import tempfile
    rng = np.random.default_rng(7)
    rows = []
    pats = [f"q{i}" for i in range(6)]
    M5 = 5 * 60 * 10**9
    for p in pats:
        shift = rng.normal(0, 30)
        for k in range(80):
            yv = int(k % 12 == 5) if p != "q5" else 0          # q5 = 양성 없음(평가 불가)
            rows.append(dict(dataset="x", patient=p, w0=k * M5, t=(k + 1) * M5, y=yv, event=f"{p}:{k // 12}" if yv else "",
                             M0_MeanNN=800 + shift - 40 * yv + rng.normal(0, 20), M0_SDNN=50 + rng.normal(0, 5), M0_RMSSD=30 + rng.normal(0, 5),
                             M0_pNN50=5 + rng.normal(0, 1), M0_SD2=70 + rng.normal(0, 5)))
    F = pd.DataFrame(rows)
    D = F.assign(row=F.index)
    hist = MF.personal_history(F)
    pmed = MF.patient_medians(F)
    grids = {"lr_tuned": [dict(C=0.1), dict(C=1.0)],
             "rf": [dict(n_estimators=10, max_depth=2, min_samples_leaf=5, class_weight=None),
                    dict(n_estimators=10, max_depth=3, min_samples_leaf=5, class_weight="balanced")],
             "lgbm": [dict(learning_rate=0.05, n_estimators=10, num_leaves=3, class_weight=None)]}
    boot_idx = np.random.default_rng(1).integers(0, len(pats), size=(30, len(pats)))
    O = compare_core({30: D}, hist, pmed, (30,), ("id10",), MODEL_ORDER, MF.REPS, boot_idx, pats, grids, verbose=False)
    S, PT, FI = O["summary"], O["patient"], O["fold_info"]
    ok("비교: 모델 4 x 표현 3 = 12조합 요약", len(S) == 12)
    ok("비교: 모든 조합 모든 창 예측(폴드 실패 0)", bool((S.n_rows == len(D)).all()) and O["failures"].empty)
    ok("비교: A·B·C 평가 창·양성·사건·환자 수 동일", S.groupby("rep")[["n_rows", "n_pos", "n_events", "n_patients"]].nunique().max().max() == 1
       and S[["n_rows", "n_pos", "n_events"]].drop_duplicates().shape[0] == 1)
    ok("비교: 외부 환자 겹침·사건 겹침·내부 겹침·내부에 평가 환자 0", int(FI[["patient_overlap", "event_overlap", "inner_overlap", "inner_has_test"]].sum().sum()) == 0)
    ok("비교: 모집단 중앙값 학습 환자만·재적합 구조(모든 폴드)", bool(FI.pop_train_only.all() and FI.refit_ok.all()))
    q5 = PT[PT.patient == "q5"]
    ok("평가 불가 환자: 12조합 모두 표시, AUROC 없음, 환자 평균에서 빠짐", len(q5) == 12 and (q5.status == MR.STATUS_NOT_EVAL).all()
       and q5.auroc.isna().all() and bool((S.n_patients_evaluable == 5).all() and (S.n_patients_not_eval == 1).all()))
    ref = S[(S.model == REF_MODEL) & (S.rep == REF_REP)].iloc[0]
    ok("짝 차이: 기준 자신과의 차이 = 0, 구간 [0, 0]", ref.d_macro_auroc == 0 and ref.d_macro_auroc_lo == 0 and ref.d_macro_auroc_hi == 0)
    BR = O["bootstrap_replicates"]
    b0 = BR[(BR.model == "rf") & (BR.rep == "B")].sort_values("boot_rep").iloc[3]
    ok("부트스트랩: 반복 창 수 = 뽑힌 환자(중복 포함) 창 수 합", int(b0.n_rows) == 80 * len(boot_idx[3]))
    exp_mac = np.mean([PT[(PT.model == "rf") & (PT.rep == "B") & (PT.patient == pats[i])].auroc.iloc[0] for i in boot_idx[3] if pats[i] != "q5"])
    ok("부트스트랩: 환자 평균 = 뽑힌 평가 가능 환자 AUROC 평균", np.isclose(b0.macro_auroc, exp_mac))
    O2 = compare_core({30: D}, hist, pmed, (30,), ("id10",), ("rf",), ("B",), boot_idx, pats, grids, verbose=False)
    ok("재현: 같은 입력 재실행 요약 동일", np.allclose(O2["summary"].macro_auroc, S[(S.model == "rf") & (S.rep == "B")].macro_auroc))
    Ot = compare_core({30: D}, hist, pmed, (30,), ("id10",), ("lr_fixed", "rf"), ("A",), boot_idx, pats, grids, test_patients=["q0"], verbose=False)
    ok("시험 제한: 지정 환자 폴드만 예측(80창), 폴드 1개", bool((Ot["summary"].n_rows == 80).all() and (Ot["summary"].n_outer_folds == 1).all()))
    # 미래 ECG·CGM: 뒤 시점 창 값과 라벨을 바꿔도 앞 시점 입력 불변
    F2 = F.copy()
    late = F2.w0 >= 60 * M5
    F2.loc[late, "M0_MeanNN"] += 500
    F2.loc[late, "y"] = 1 - F2.loc[late, "y"]
    h2 = MF.personal_history(F2)
    early = D.w0 < 60 * M5
    Xa = represent_c(D[early], hist, pmed, pats[1:], "C")[0]
    Xb = represent_c(D[early].assign(y=F2.loc[early, "y"]), h2, pmed, pats[1:], "C")[0]
    ok("미래 ECG·라벨 변경 후 앞 시점 입력 동일(모집단 중앙값 고정)", np.array_equal(Xa, Xb))
    with tempfile.TemporaryDirectory() as td:
        info = dict(tag="selftest", trial=False, test_patients=None, horizons=[30], schemes=["id10"], models=list(MODEL_ORDER), reps=list(MF.REPS),
                    grids=grids, n_jobs=N_JOBS, n_inner=N_INNER, seed=SEED, n_boot=len(boot_idx), reference="lr_fixed 표현 A",
                    cond_set="synthetic", shrink_k=MF.SHRINK_K, patients=pats, checks_pass=1, checks_total=1, seconds=0, primary=PRIMARY)
        od = Path(td)
        (od / "figures").mkdir()
        MR.write_compare_report(od, S, PT, O["selection"], O["timing"], pd.DataFrame([dict(check="x", target="x", expected=1, got=1, ok=True)]),
                                pd.DataFrame(), info)
        txt = (od / "report.md").read_text(encoding="utf-8")
        ok("보고서: report.md와 그림 생성, 주요 절 포함", all(k in txt for k in ("환자 평균 AUROC", "고정 LR(표현 A) 대비", "평가 불가", "ECG–CGM"))
           and len(list((od / "figures").glob("*.png"))) >= 3)
        pc = S[(S.model == PRIMARY["model"]) & (S.rep == PRIMARY["rep"])].iloc[0]
        ok("보고서: 사전 지정 주 비교 절과 차이 값(H30 고정 LR C vs A)",
           "주 비교(사전 지정" in txt and MR.fmt_ci(pc.d_macro_auroc, pc.d_macro_auroc_lo, pc.d_macro_auroc_hi, 3) in txt)
    return []


def main():
    ap = argparse.ArgumentParser(description="v2 2차 모델 비교(중첩 LOSO, 전체 실행은 --allow-full)와 H30 시험")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    p = sub.add_parser("pilot")
    p.add_argument("--tag", required=True)
    p.add_argument("--test-patient", default=_pid("P03"))
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--horizons", default="15,30,45,60")
    r.add_argument("--schemes", default="id10")
    r.add_argument("--models", default=",".join(MODEL_ORDER))
    r.add_argument("--reps", default=",".join(MF.REPS))
    r.add_argument("--test-patients", default="", help="시험: 이 환자가 든 외부 폴드만(쉼표). 비우면 전체(--allow-full 필요)")
    r.add_argument("--n-boot", type=int, default=1000)
    r.add_argument("--allow-full", action="store_true")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    if a.cmd == "run":
        run(a)
        return
    pilot(a)


if __name__ == "__main__":
    main()
