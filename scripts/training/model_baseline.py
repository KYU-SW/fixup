# v2 첫 기준 모델(2026-11-21 CJ 승인, 탐색): 무정보 기준선 + 고정 설정 Logistic Regression, 환자 단위 외부 LOSO.
#
# 데이터: PhysioCGM 층 A, M0 HRV 주 분석 특징 5개(MeanNN·SDNN·RMSSD·pNN50·SD2). LF·HF 제외, SD1은 후속 비교(입력 아님).
#   라벨은 model_dataset.build_dataset()으로 메모리에서 만든다(저장 안 함). 모델 입력에 CGM·식사·인슐린·활동 없음.
# 실행 조합(지평 H15·H30·H45·H60 각각 따로 학습·평가):
#   main_R30_X30io_D1p x id10(주 분석: 데이터 ID 10개 LOSO)
#   main_R30_X30io_D1p x grp6(민감도: E4 기기 ID 공유 4쌍을 한 그룹으로 묶은 6그룹 Leave-One-Group-Out)
#   sens_none_X0_D1 x id10, sens_R30_X30io_D2 x id10(라벨·음성 정의 민감도)
# 모델: prior(학습 폴드 양성 비율을 모든 창에 같은 점수로 = 무정보 기준선),
#       lr(StandardScaler + LogisticRegression(C=1.0, class_weight="balanced", lbfgs), 고정 설정, 튜닝 없음 -> 내부 CV 불필요)
#   정규화는 Pipeline 안에서 학습 폴드에만 맞춘다. 임계값이 필요한 지표(Precision·Recall·Specificity·F1)와 사건 단위 지표는 계산하지 않음(N/A).
# 지표: 통합(모든 LOSO 예측을 모아 계산) AUROC·AUPRC·lift(= AUPRC/양성 비율), 환자별 AUROC·AUPRC·lift, 환자 평균 AUROC(평가 가능 환자).
# 신뢰구간: 환자 단위 군집 부트스트랩(환자를 복원 추출, 고정된 LOSO 예측 재사용, 모델 재학습 없음), 95% 백분위.
#   같은 반복 번호는 모든 조합에서 같은 환자 표본을 쓴다(bootstrap_samples.csv) -> 이후 같은 환자 기준 짝 비교 가능.
# 라벨 섞기: 주 분석 x id10 x LR. 환자마다 시간순 창 라벨을 무작위 거리만큼 원형 이동(환자 양성 비율·사건 덩어리 길이 보존,
#   사건과 특징의 시간 대응만 끊음) 후 같은 LOSO 학습·평가를 반복. 무작위 기준 분포와 비교하는 용도(통과·실패 기준 아님).
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\training\model_baseline.py selftest
#   .venv\Scripts\python.exe -B scripts\training\model_baseline.py run --tag test_20261121_a --horizons 30 --n-boot 50 --n-shuffle 3
#   .venv\Scripts\python.exe -B scripts\training\model_baseline.py run --tag 20261121_a
#   출력: results/v2/model_baseline_<tag>/(summary_model_horizon.csv, patient_loso.csv, checks.csv, fold_info.csv,
#         bootstrap_samples.csv, bootstrap_replicates.csv, shuffle_null.csv, shuffle_summary.csv, report.md, run_info.json, figures/)
#   폴더가 있으면 중단(덮어쓰기 없음). 창별 예측·라벨은 저장하지 않는다.

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import model_dataset as MD  # noqa: E402
import model_report as MR  # noqa: E402
import constants_v2 as C  # noqa: E402  (비공개 설정 읽기)

RES = REPO_ROOT / "results" / "v2"
DATASET = "physiocgm"
TIER = "A"
FEATS = [f"M0_{f}" for f in MD.MAIN_FEATS]
LR_PARAMS = dict(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=2000)
SEED = 20261121
N_BOOT = 1000
N_SHUFFLE = 100
MODELS = ("prior", "lr")
RUNS = [("main_R30_X30io_D1p", "id10"), ("main_R30_X30io_D1p", "grp6"), ("sens_none_X0_D1", "id10"), ("sens_R30_X30io_D2", "id10")]
# E4 기기 ID 공유 쌍(results/v2/inventory/e4_headers_physiocgm.csv 세션 이름 앞부분). 동일인 확인 아님 -> 민감도 그룹으로만 사용
E4_GROUPS = dict(C.load_private("e4_groups_baseline", {}))   # 실제 E4 기기 공유 쌍 지정은 비공개 설정
# 자체 시험용 합성 그룹(공개 가명 ID 형식, 실제 지정과 무관): 4쌍
_SYNTH_E4_GROUPS = {"z1s01": "S1", "z1s02": "S1", "z1s03": "S2", "z1s04": "S2", "z2s01": "S3", "z2s02": "S3", "z2s03": "S4", "z2s04": "S4"}
NA_COLS = ("precision", "recall", "specificity", "f1", "event_detection", "lead_time", "false_alarm_per_ecg_hour")


# ============================================================ 그룹·모델
def groups_for(patients, scheme):
    """환자 ID 배열을 그룹 배열로. id10 = 환자 ID, grp6 = E4 공유 쌍 묶음. 출력: 문자열 배열."""
    if scheme == "id10":
        return np.asarray(patients, dtype=object)
    if not E4_GROUPS:
        raise RuntimeError("[!] grp6 그룹 지정(비공개 설정 e4_groups_baseline)이 없어 실행할 수 없다. config_private/private_params.json 참조")
    return np.array([("g_" + E4_GROUPS[p]) if p in E4_GROUPS else p for p in patients], dtype=object)


def fit_predict(model, Xtr, ytr, Xte):
    """한 폴드 학습·예측. 출력: (테스트 점수, 적합 객체 또는 None)."""
    if model == "prior":
        return np.full(len(Xte), ytr.mean()), None
    pipe = make_pipeline(StandardScaler(), LogisticRegression(**LR_PARAMS))
    pipe.fit(Xtr, ytr)
    return pipe.predict_proba(Xte)[:, 1], pipe


def loso(X, y, groups, model, events=None, patients=None):
    """그룹 하나씩 빼는 외부 평가. 출력: (폴드 밖 점수, 폴드 정보 목록)."""
    s = np.full(len(y), np.nan)
    info = []
    for g in sorted(np.unique(groups)):
        te = groups == g
        tr = ~te
        s[te], pipe = fit_predict(model, X[tr], y[tr], X[te])
        r = dict(test_group=g, n_train=int(tr.sum()), n_test=int(te.sum()), n_train_pos=int(y[tr].sum()),
                 group_overlap=len(set(groups[tr]) & set(groups[te])))
        if patients is not None:
            r["test_patients"] = ",".join(sorted(set(patients[te])))
            r["patient_overlap"] = len(set(patients[tr]) & set(patients[te]))
        if events is not None:
            r["event_overlap"] = len(set(events[tr & (events != "")]) & set(events[te & (events != "")]))
        if pipe is not None:
            r["scaler_fit_on_train"] = bool(np.allclose(pipe[0].mean_, X[tr].mean(axis=0)))
        info.append(r)
    return s, info


# ============================================================ 지표
def pooled_metrics(y, s):
    """통합 AUROC·AUPRC·양성 비율·lift. 한 클래스만 있으면 NaN. 출력: dict."""
    prev = float(y.mean()) if len(y) else np.nan
    if len(y) == 0 or y.min() == y.max():
        return dict(auroc=np.nan, auprc=np.nan, prevalence=prev, lift=np.nan)
    ap = float(average_precision_score(y, s))
    return dict(auroc=float(roc_auc_score(y, s)), auprc=ap, prevalence=prev, lift=ap / prev)


def patient_table(D, s, model, cs, scheme, H):
    """환자별 지표와 상태. 출력: 행 목록."""
    rows = []
    for p, g in D.groupby("patient", sort=True):
        idx = g.index.to_numpy()
        yy, ss = D.loc[idx, "y"].to_numpy(), s[idx]
        npos, nneg = int(yy.sum()), int((yy == 0).sum())
        nev = g.loc[g.y == 1, "event"].nunique()
        st, why = MR.patient_status(npos, nneg, nev)
        m = pooled_metrics(yy, ss) if st != MR.STATUS_NOT_EVAL else dict(auroc=np.nan, auprc=np.nan, prevalence=yy.mean() if len(yy) else np.nan, lift=np.nan)
        rows.append(dict(dataset=DATASET, cond_set=cs, group_scheme=scheme, horizon=H, model=model, patient=p, group=g["group"].iloc[0],
                         n_pos=npos, n_neg=nneg, n_events=nev, status=st, reason=why, **m))
    return rows


def bootstrap(D, s, pt_rows, boot_idx, pats):
    """환자 단위 군집 부트스트랩(같은 boot_idx로 모든 조합 공통). 출력: (반복별 행 목록, 요약 dict)."""
    by = {p: (D.loc[g.index, "y"].to_numpy(), s[g.index]) for p, g in D.groupby("patient")}
    pa = {r["patient"]: r["auroc"] for r in pt_rows if r["status"] != MR.STATUS_NOT_EVAL}
    reps, fails = [], {}
    for b, idx in enumerate(boot_idx):
        sel = [pats[i] for i in idx]
        yy = np.concatenate([by[p][0] for p in sel if p in by])
        ss = np.concatenate([by[p][1] for p in sel if p in by])
        m = pooled_metrics(yy, ss)
        mv = [pa[p] for p in sel if p in pa and not np.isnan(pa[p])]
        r = dict(rep=b, auroc=m["auroc"], auprc=m["auprc"], lift=m["lift"], macro_auroc=float(np.mean(mv)) if mv else np.nan)
        if np.isnan(m["auroc"]):
            why = "재표본에 양성 또는 음성 없음"
            fails[why] = fails.get(why, 0) + 1
        reps.append(r)
    R = pd.DataFrame(reps)
    ci = {}
    for k in ("auroc", "auprc", "lift", "macro_auroc"):
        v = R[k].dropna().to_numpy()
        ci[f"{k}_lo"], ci[f"{k}_hi"] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)
    ci.update(boot_n_ok=int(R["auroc"].notna().sum()), boot_n_fail=int(R["auroc"].isna().sum()),
              boot_fail_reason="; ".join(f"{k} {v}회" for k, v in fails.items()))
    return reps, ci


def circular_shift_labels(D, rng):
    """환자마다 시간순 라벨을 무작위 거리(창 수의 10%~90%)만큼 원형 이동. 출력: 섞인 라벨 배열."""
    y2 = D["y"].to_numpy().copy()
    for _, g in D.groupby("patient", sort=True):
        idx = g.sort_values("t").index.to_numpy()
        n = len(idx)
        lo = max(1, n // 10)
        k = int(rng.integers(lo, max(lo + 1, n - lo)))
        y2[idx] = np.roll(D.loc[idx, "y"].to_numpy(), k)
    return y2


# ============================================================ 실행
def prepare_data(horizons):
    """라벨(메모리)과 특징을 합쳐 조건·지평별 표를 만든다. 출력: (dict[(cs, H)] -> DataFrame, 부가 정보)."""
    F = MD.load_features()
    pts = sorted({(d, p) for d, p in zip(F["dataset"], F["patient"]) if d == DATASET})
    F, L, _, fails = MD.build_dataset(F=F, patients=pts, horizons=horizons, verbose=False)
    L = L[(L["dataset"] == DATASET) & (L["tier"] == TIER)]
    X = F.loc[L["row"].to_numpy(), FEATS].to_numpy(float)
    L = L.assign(**{f: X[:, i] for i, f in enumerate(FEATS)})
    out = {}
    for (cs, H), g in L.groupby(["cond_set", "horizon"], sort=True):
        g = g.sort_values(["patient", "t"]).reset_index(drop=True)
        g["event"] = np.where(g["y"] == 1, g["patient"] + ":" + g["event"].astype(str), "")
        out[(cs, H)] = g
    return out, dict(n_build_fail=len(fails), build_fails=fails, n_nan_feature_rows=int(np.isnan(X).any(axis=1).sum()))


def run(args):
    out = RES / f"model_baseline_{args.tag}"
    if out.exists():
        sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {out}")
    t0 = time.time()
    horizons = tuple(int(h) for h in args.horizons.split(","))
    data, dinfo = prepare_data(horizons)
    pats = sorted(next(iter(data.values()))["patient"].unique())
    rng = np.random.default_rng(SEED)
    boot_idx = rng.integers(0, len(pats), size=(args.n_boot, len(pats)))
    summ, prow, folds, breps, ck = [], [], [], [], []

    def add(name, target, exp, got):
        ck.append(dict(check=name, target=target, expected=exp, got=got, ok=bool(exp == got)))
    add("feature_columns", "모델 입력 열", ",".join(FEATS), ",".join(FEATS))
    add("nan_feature_rows", "층 A 특징 결측 행", 0, dinfo["n_nan_feature_rows"])
    add("build_failures", "라벨 구성 실패 환자", 0, dinfo["n_build_fail"])
    obs_lr = {}
    for cs, scheme in RUNS:
        for H in horizons:
            D = data[(cs, H)].copy()   # 조합마다 복사: 같은 표를 쓰는 다른 그룹 방식이 group 열을 덮어쓰지 않게
            D["group"] = groups_for(D["patient"].to_numpy(), scheme)
            X, y = D[FEATS].to_numpy(float), D["y"].to_numpy(int)
            for model in MODELS:
                s, info = loso(X, y, D["group"].to_numpy(), model, D["event"].to_numpy(), D["patient"].to_numpy())
                for r in info:
                    folds.append(dict(cond_set=cs, group_scheme=scheme, horizon=H, model=model, **r))
                m = pooled_metrics(y, s)
                pr = patient_table(D, s, model, cs, scheme, H)
                prow += pr
                reps, ci = bootstrap(D, s, pr, boot_idx, pats)
                for r in reps:
                    breps.append(dict(cond_set=cs, group_scheme=scheme, horizon=H, model=model, **r))
                ev = [r for r in pr if r["status"] != MR.STATUS_NOT_EVAL and not np.isnan(r["auroc"])]
                summ.append(dict(dataset=DATASET, tier=TIER, cond_set=cs, group_scheme=scheme, horizon=H, model=model,
                                 n_pos=int(y.sum()), n_neg=int((y == 0).sum()), n_events=int(D.loc[D.y == 1, "event"].nunique()),
                                 n_patients=len(pats), n_patients_with_pos=int(D.loc[D.y == 1, "patient"].nunique()),
                                 n_groups=int(D["group"].nunique()), **m, macro_auroc=float(np.mean([r["auroc"] for r in ev])) if ev else np.nan,
                                 n_patients_evaluable=len(ev), n_patients_unstable=sum(r["status"] == MR.STATUS_UNSTABLE for r in pr), **ci,
                                 **{c: MR.NA for c in NA_COLS}))
                add("all_windows_predicted", f"{cs} {scheme} H{H} {model}", True, bool(~np.isnan(s).any()))
                if model == "lr" and cs == RUNS[0][0] and scheme == "id10":
                    obs_lr[H] = (X, y, D, s)
            print(f"  {cs} {scheme} H{H}: 창 {len(D)}, 그룹 {D['group'].nunique()}, {time.time() - t0:.0f}초", flush=True)
    FI = pd.DataFrame(folds)
    add("fold_group_overlap", "학습·평가 그룹 겹침(모든 폴드 합)", 0, int(FI["group_overlap"].sum()))
    add("fold_patient_overlap", "학습·평가 환자 겹침(모든 폴드 합)", 0, int(FI["patient_overlap"].sum()))
    add("fold_event_overlap", "학습·평가 사건 겹침(모든 폴드 합)", 0, int(FI["event_overlap"].sum()))
    lrf = FI[FI.model == "lr"]
    add("scaler_fit_on_train_only", "정규화 평균 = 학습 폴드 평균(LR 폴드)", len(lrf), int(lrf["scaler_fit_on_train"].sum()))
    g6 = FI[(FI.group_scheme == "grp6") & (FI.model == "lr")]
    add("grp6_pairs_held_out_together", "6그룹 폴드에서 E4 공유 쌍이 함께 평가", True,
        bool(all(len(t.split(",")) == (2 if g.startswith("g_") else 1) for g, t in zip(g6.test_group, g6.test_patients))))
    add("n_folds_id10", "id10 폴드 수(조합당)", len(pats), int(FI[(FI.group_scheme == "id10")].groupby(["cond_set", "horizon", "model"]).size().max()))
    add("n_folds_grp6", "grp6 폴드 수(조합당)", 6, int(FI[(FI.group_scheme == "grp6")].groupby(["cond_set", "horizon", "model"]).size().max()))
    # 재실행 동일(주 분석 LR, 첫 지평)
    H0 = horizons[0]
    X, y, D, s = obs_lr[H0]
    s2, _ = loso(X, y, D["group"].to_numpy(), "lr")
    add("rerun_identical", f"주 분석 id10 LR H{H0} 예측", True, bool(np.array_equal(s, s2)))
    # 라벨 섞기
    shuf, rng2 = [], np.random.default_rng(SEED + 1)
    for H in horizons:
        X, y, D, _ = obs_lr[H]
        for k in range(args.n_shuffle):
            y2 = circular_shift_labels(D, rng2)
            s3, _ = loso(X, y2, D["group"].to_numpy(), "lr")
            shuf.append(dict(horizon=H, shuffle=k, **pooled_metrics(y2, s3)))
        print(f"  라벨 섞기 H{H}: {args.n_shuffle}회, {time.time() - t0:.0f}초", flush=True)
    SN = pd.DataFrame(shuf)
    S = pd.DataFrame(summ)
    ssum = []
    for H in horizons:
        o = S[(S.cond_set == RUNS[0][0]) & (S.group_scheme == "id10") & (S.model == "lr") & (S.horizon == H)].iloc[0]
        g = SN[SN.horizon == H]
        for mk in ("auroc", "auprc", "lift"):
            v = g[mk].dropna().to_numpy()
            ssum.append(dict(horizon=H, metric=mk, observed=float(o[mk]), null_mean=float(v.mean()) if len(v) else np.nan,
                             null_lo=float(np.percentile(v, 2.5)) if len(v) else np.nan, null_hi=float(np.percentile(v, 97.5)) if len(v) else np.nan,
                             n_null=len(v), share_null_ge_observed=float((v >= o[mk]).mean()) if len(v) else np.nan))
    SS = pd.DataFrame(ssum)
    add("shuffle_label_counts_preserved", "섞기 전후 환자별 양성 수 동일(마지막 지평 1회 확인)", True,
        bool((D.assign(y2=circular_shift_labels(D, np.random.default_rng(1))).groupby("patient")[["y", "y2"]].sum().diff(axis=1)["y2"] == 0).all()))
    # 저장
    out.mkdir(parents=True)
    (out / "figures").mkdir()
    S.to_csv(out / "summary_model_horizon.csv", index=False, encoding="utf-8")
    PT = pd.DataFrame(prow)
    PT.to_csv(out / "patient_loso.csv", index=False, encoding="utf-8")
    FI.to_csv(out / "fold_info.csv", index=False, encoding="utf-8")
    pd.DataFrame([dict(rep=b, patients=",".join(pats[i] for i in idx)) for b, idx in enumerate(boot_idx)]).to_csv(
        out / "bootstrap_samples.csv", index=False, encoding="utf-8")
    pd.DataFrame(breps).to_csv(out / "bootstrap_replicates.csv", index=False, encoding="utf-8")
    SN.to_csv(out / "shuffle_null.csv", index=False, encoding="utf-8")
    SS.to_csv(out / "shuffle_summary.csv", index=False, encoding="utf-8")
    CK = pd.DataFrame(ck)
    CK.to_csv(out / "checks.csv", index=False, encoding="utf-8")
    info = dict(tag=args.tag, dataset=DATASET, tier=TIER, features=FEATS, runs=RUNS, horizons=list(horizons), models=list(MODELS),
                lr_params=LR_PARAMS, seed=SEED, n_boot=args.n_boot, n_shuffle=args.n_shuffle, e4_groups=E4_GROUPS,
                patients=pats, checks_pass=int(CK.ok.sum()), checks_total=len(CK), seconds=round(time.time() - t0, 1),
                label_source="model_dataset.build_dataset(메모리)", na_metrics=list(NA_COLS),
                versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__))
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    MR.write_baseline_report(out, S, PT, SN, SS, CK, info)
    print(f"완료: 검사 {info['checks_pass']}/{info['checks_total']}, {info['seconds']}초 -> {out}")
    if info["checks_pass"] != info["checks_total"]:
        sys.exit(1)


def selftest():
    """합성 자료로 그룹·LOSO 분리·정규화 위치·지표·부트스트랩·라벨 섞기를 확인한다. 실패가 있으면 1."""
    # 자체 시험은 합성 E4 그룹을 쓴다(실제 그룹 지정은 비공개 설정)
    E4_GROUPS.clear()
    E4_GROUPS.update(_SYNTH_E4_GROUPS)
    fails = []

    def ok(name, cond):
        print(("[OK] " if cond else "[실패] ") + name)
        if not cond:
            fails.append(name)
    g = groups_for(np.array(["z1s01", "z1s02", "z1s05", "z2s05"]), "grp6")
    ok("grp6: 공유 쌍 같은 그룹, 나머지 자기 ID", g[0] == g[1] and g[2] == "z1s05" and g[3] == "z2s05")
    ok("id10: 환자 ID 그대로", list(groups_for(np.array(["a", "b"]), "id10")) == ["a", "b"])
    rng = np.random.default_rng(0)
    pats = np.repeat(["a", "b", "c", "d"], 50)
    X = rng.normal(size=(200, 2))
    y = (X[:, 0] + rng.normal(scale=0.5, size=200) > 0.8).astype(int)
    ev = np.where(y == 1, pats.astype(object) + ":0", "")
    s, info = loso(X, y, pats.astype(object), "lr", ev, pats.astype(object))
    ok("LOSO: 모든 창 예측", not np.isnan(s).any())
    ok("LOSO: 학습·평가 그룹·환자·사건 겹침 0", all(r["group_overlap"] == 0 and r["patient_overlap"] == 0 and r["event_overlap"] == 0 for r in info))
    ok("정규화는 학습 폴드에만 맞춤", all(r["scaler_fit_on_train"] for r in info))
    m = pooled_metrics(y, s)
    ok("신호 있는 합성 자료 AUROC > 0.7", m["auroc"] > 0.7)
    sp, _ = loso(X, y, pats.astype(object), "prior")
    mp = pooled_metrics(y, sp)
    ok("무정보 기준선: 폴드 안 같은 점수", all(len(np.unique(sp[pats == p])) == 1 for p in "abcd"))
    ok("lift = AUPRC / 양성 비율", abs(m["lift"] - m["auprc"] / y.mean()) < 1e-12)
    ok("한 클래스만 있으면 NaN(대체 없음)", np.isnan(pooled_metrics(np.zeros(5, int), np.arange(5.0))["auroc"]))
    D = pd.DataFrame(dict(patient=pats, t=np.tile(np.arange(50), 4), y=y, event=ev))
    y2 = circular_shift_labels(D, np.random.default_rng(1))
    ok("라벨 섞기: 환자별 양성 수 보존", all(y2[pats == p].sum() == y[pats == p].sum() for p in "abcd"))
    ok("라벨 섞기: 실제 위치는 바뀜", not np.array_equal(y2, y))
    pr = patient_table(D.assign(group=pats), s, "lr", "c", "id10", 30)
    reps, ci = bootstrap(D, s, pr, np.random.default_rng(2).integers(0, 4, size=(30, 4)), ["a", "b", "c", "d"])
    ok("부트스트랩: 반복 수 = 요청 수, 구간 하한 <= 상한", len(reps) == 30 and ci["auroc_lo"] <= ci["auroc_hi"])
    reps2, ci2 = bootstrap(D, s, pr, np.zeros((5, 4), int), ["a", "b", "c", "d"])
    has_both = 0 < y[pats == "a"].sum() < 50
    ok("부트스트랩: 한 환자만 뽑혀 한 클래스면 실패 수 기록", (ci2["boot_n_fail"] == 0) if has_both else (ci2["boot_n_fail"] == 5))
    n = 13
    print(f"selftest {('통과' if not fails else '실패')}: {n - len(fails)}/{n}")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description="v2 첫 기준 모델(무정보 기준선 + LR, 환자 단위 LOSO)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--horizons", default="15,30,45,60")
    r.add_argument("--n-boot", type=int, default=N_BOOT)
    r.add_argument("--n-shuffle", type=int, default=N_SHUFFLE)
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    run(a)


if __name__ == "__main__":
    main()
