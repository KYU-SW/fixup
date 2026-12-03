# v2 2차 모델 비교 1단계(2026-11-21 CJ 승인): 개인 기준선 HRV 특징(표현 A·B·C) 생성과 누출 검사, 기존 고정 LR 재현 검사.
#
# 결정 근거: v2/design-notes.md v25 결정 기록 "2차 모델 비교 계획"과 이번 승인 요구사항.
# 특징: PhysioCGM 층 A, M0 5개(MeanNN·SDNN·RMSSD·pNN50·SD2). 라벨·평가 창은 model_baseline.prepare_data()와 같음(메모리, 저장 안 함).
# 개인 기준선(창 j, 특징 f):
#   이력 = 같은 환자의 층 A 창 중 창 시작 시각 w0 < w0_j 인 창(현재 창·같은 시각 창·미래 창 제외, 세션 경계 무시, 공백 무시 = 누적).
#   n_f = 이력 중 특징 f가 결측이 아닌 창 수, personal_median_f = 그 값들의 중앙값(np.median, 짝수 개면 가운데 두 값 평균).
#   population_median_f = 학습 환자마다 층 A 전체 창의 특징 f 중앙값(결측 제외)을 구한 뒤 그 환자 중앙값들의 중앙값.
#     외부 폴드는 외부 학습 환자만, 내부 폴드는 내부 학습 환자만 쓴다. 라벨·CGM은 쓰지 않는다.
#   baseline_f = (n_f x personal_median_f + K x population_median_f) / (n_f + K), K = 12. n_f = 0이면 population_median_f.
#   현재 창 특징이 결측이면 변화량도 결측(대체 없음, 건수 보고).
# 표현: A = 절댓값 5개, B = 현재 값 - 기준선 5개, C = A + B 10개. log(1+n)은 넣지 않음. 기준선 이력 부족으로 창·환자를 빼지 않음.
# 표준화는 이 모듈에서 하지 않는다(이후 모델 Pipeline 안에서 학습 폴드에만 적합).
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\features\model_features.py selftest
#   .venv\Scripts\python.exe -B scripts\features\model_features.py run --tag 20261121_a
#   출력: results/v2/model_features_<tag>/(checks.csv, feature_summary.csv, history_coverage.csv, lr_repro_summary.csv,
#         lr_repro_patient.csv, lr_repro_bootstrap.csv, timing.json, run_info.json, report.md)
#   폴더가 있으면 중단(덮어쓰기 없음). 창별 특징·라벨·예측은 저장하지 않는다.
#   기준 결과 results/v2/model_baseline_20261121_a/ 는 읽기만 한다.

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import model_baseline as MB  # noqa: E402
import model_dataset as MD  # noqa: E402
import model_report as MR  # noqa: E402

RES = REPO_ROOT / "results" / "v2"
BASELINE_DIR = RES / "model_baseline_20261121_a"
FEATS = list(MB.FEATS)
DELTA_FEATS = [f.replace("M0_", "d_") for f in FEATS]
SHRINK_K = 12
REPS = ("A", "B", "C")
N_INNER = 3
MAIN_CS = MB.RUNS[0][0]
HORIZONS = (15, 30, 45, 60)
REPRO_COLS = ["n_pos", "n_neg", "n_events", "n_patients", "n_patients_with_pos", "auroc", "auprc", "prevalence", "lift",
              "macro_auroc", "n_patients_evaluable", "n_patients_unstable", "auroc_lo", "auroc_hi", "auprc_lo", "auprc_hi",
              "lift_lo", "lift_hi", "macro_auroc_lo", "macro_auroc_hi", "boot_n_ok"]


# ============================================================ 개인 이력(폴드와 무관, 인과적)
def prefix_medians(v):
    """v(결측 없는 1차원, 시간순)의 앞부분 중앙값. 출력: 길이 len(v)+1, [k] = median(v[:k]), [0] = NaN."""
    out = np.full(len(v) + 1, np.nan)
    for k in range(1, len(v) + 1):
        out[k] = np.median(v[:k])
    return out


def past_history(w0, V):
    """환자 한 명의 창 시작 시각 w0(n,)과 특징 V(n, f)로 창마다 '앞선 창'의 중앙값과 유효 수를 구한다.
    앞선 창 = w0가 현재 창보다 엄격히 작은 창(같은 시각 창은 서로 이력에 넣지 않음). 결측은 특징별로 뺀다.
    출력: (personal_median (n, f) NaN = 이력 없음, n_valid (n, f) int). 입력 순서대로 돌려준다."""
    w0 = np.asarray(w0, dtype="int64")
    V = np.asarray(V, dtype=float)
    order = np.argsort(w0, kind="stable")
    ws = w0[order]
    n_before = np.searchsorted(ws, ws, "left")       # 정렬 위치마다 엄격히 앞선 창 수(같은 시각 제외)
    pm = np.full(V.shape, np.nan)
    nn = np.zeros(V.shape, dtype=int)
    for j in range(V.shape[1]):
        v = V[order, j]
        valid = ~np.isnan(v)
        cum = np.concatenate([[0], np.cumsum(valid)])
        k = cum[n_before]                              # 앞선 창 중 유효 값 수
        meds = prefix_medians(v[valid])
        pm[order, j] = meds[k]
        nn[order, j] = k
    return pm, nn


def personal_history(F, feats=FEATS):
    """층 A 창 표 F(dataset·patient·w0·특징, 인덱스 = 창 행 번호)에서 환자별로 이력을 계산한다. 환자끼리 섞지 않는다.
    출력: DataFrame(인덱스 = F 인덱스, 열 pm_<f>, n_<f>)."""
    parts = []
    for (_, _), g in F.groupby(["dataset", "patient"], sort=True):
        pm, nn = past_history(g["w0"].to_numpy(), g[feats].to_numpy(float))
        parts.append(pd.DataFrame({**{f"pm_{f}": pm[:, i] for i, f in enumerate(feats)},
                                   **{f"n_{f}": nn[:, i] for i, f in enumerate(feats)}}, index=g.index))
    return pd.concat(parts).sort_index()


def patient_medians(F, feats=FEATS):
    """환자별 층 A 전체 창의 특징 중앙값(결측 제외). 출력: DataFrame(인덱스 = patient, 열 = 특징)."""
    return F.groupby("patient", sort=True)[feats].median()


def population_median(pmed, train_patients):
    """학습 환자 중앙값들의 중앙값. train_patients에 없는 환자는 쓰지 않는다. 출력: Series(특징)."""
    tp = sorted(set(train_patients))
    missing = [p for p in tp if p not in pmed.index]
    if missing:
        raise KeyError(f"환자 중앙값이 없는 학습 환자: {missing}")
    return pmed.loc[tp].median()


# ============================================================ 표현
def baseline_values(pm, nn, pop, k=SHRINK_K):
    """축소 기준선. pm·nn (n, f), pop (f,). n = 0이면 pop. 출력: (n, f)."""
    pop = np.asarray(pop, dtype=float)[None, :]
    with np.errstate(invalid="ignore"):
        b = (nn * np.nan_to_num(pm) + k * pop) / (nn + k)
    return np.where(nn > 0, b, np.broadcast_to(pop, b.shape))


def represent(D, hist, pmed, train_patients, rep, feats=FEATS, k=SHRINK_K):
    """평가 창 표 D(열 row·특징)에 대해 표현 rep의 입력 행렬을 만든다. 모집단 중앙값은 train_patients만 쓴다.
    출력: (X (n, 5 또는 10), 열 이름 목록)."""
    if rep == "A":
        return D[feats].to_numpy(float), list(feats)
    h = hist.loc[D["row"].to_numpy()]
    pm = h[[f"pm_{f}" for f in feats]].to_numpy(float)
    nn = h[[f"n_{f}" for f in feats]].to_numpy(int)
    b = baseline_values(pm, nn, population_median(pmed, train_patients).to_numpy(float), k)
    d = D[feats].to_numpy(float) - b
    dn = [f.replace("M0_", "d_") for f in feats]
    if rep == "B":
        return d, dn
    if rep == "C":
        return np.hstack([D[feats].to_numpy(float), d]), list(feats) + dn
    raise ValueError(rep)


def inner_splits(train_groups, n_splits=N_INNER):
    """외부 학습 행의 그룹 배열로 내부 GroupKFold(섞지 않음, 결정적). 출력: [(내부 학습 행 위치, 내부 검증 행 위치)]."""
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(np.zeros(len(train_groups)), groups=train_groups))


# ============================================================ 실데이터 실행
def load_data(horizons):
    """기준 모델과 같은 평가 창(prepare_data)과 층 A 창 표를 읽는다. 출력: (data dict, F 층 A physiocgm, 부가 정보)."""
    data, dinfo = MB.prepare_data(horizons)
    F = MD.load_features()
    FA = F[(F["dataset"] == MB.DATASET) & (F["tier"] == MB.TIER)]
    return data, FA, F, dinfo


def brute_history_check(FA, hist, rng, n_per_patient=40):
    """무작위 창에서 이력을 정의대로 직접 다시 계산해 대조. 출력: (확인 창 수, 최대 절대 차이, n 불일치 수)."""
    n_chk, maxd, nbad = 0, 0.0, 0
    for p, g in FA.groupby("patient"):
        idx = rng.choice(g.index.to_numpy(), size=min(n_per_patient, len(g)), replace=False)
        for i in idx:
            past = g[g["w0"] < g.at[i, "w0"]]
            for f in FEATS:
                v = past[f].dropna().to_numpy()
                exp = np.median(v) if len(v) else np.nan
                got = hist.at[i, f"pm_{f}"]
                nbad += int(len(v) != hist.at[i, f"n_{f}"])
                if np.isnan(exp) != np.isnan(got):
                    nbad += 1
                elif not np.isnan(exp):
                    maxd = max(maxd, abs(exp - got))
            n_chk += 1
    return n_chk, maxd, nbad


def truncation_check(FA, hist):
    """환자마다 가운데 시각 이후 창을 지우고 다시 계산해 그 앞 창의 이력이 같은지. 출력: (확인 창 수, 다른 값 수)."""
    n_chk, ndiff = 0, 0
    for p, g in FA.groupby("patient"):
        cut = np.sort(g["w0"].to_numpy())[len(g) // 2]
        gt = g[g["w0"] < cut]
        h2 = personal_history(gt)
        a = hist.loc[gt.index].to_numpy(float)
        b = h2.loc[gt.index, hist.columns].to_numpy(float)
        ndiff += int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())
        n_chk += len(gt)
    return n_chk, ndiff


def load_boot_idx(pats):
    """기준 결과의 bootstrap_samples.csv를 환자 위치 배열로. 출력: (n_boot, n_pat) int."""
    B = pd.read_csv(BASELINE_DIR / "bootstrap_samples.csv")
    pos = {p: i for i, p in enumerate(pats)}
    return np.array([[pos[p] for p in s.split(",")] for s in B.sort_values("rep")["patients"]], dtype=int)


def lr_repro(D, XA, y, pats, boot_idx, H):
    """표현 A + 기존 고정 LR(10 ID LOSO)을 다시 계산한다. 출력: (summary dict, 환자 행, 부트스트랩 행, 점수, 폴드 정보)."""
    D = D.copy()
    D["group"] = MB.groups_for(D["patient"].to_numpy(), "id10")
    s, info = MB.loso(XA, y, D["group"].to_numpy(), "lr", D["event"].to_numpy(), D["patient"].to_numpy())
    m = MB.pooled_metrics(y, s)
    pr = MB.patient_table(D, s, "lr", MAIN_CS, "id10", H)
    reps, ci = MB.bootstrap(D, s, pr, boot_idx, pats)
    ev = [r for r in pr if r["status"] != MR.STATUS_NOT_EVAL and not np.isnan(r["auroc"])]
    summ = dict(n_pos=int(y.sum()), n_neg=int((y == 0).sum()), n_events=int(D.loc[D.y == 1, "event"].nunique()),
                n_patients=len(pats), n_patients_with_pos=int(D.loc[D.y == 1, "patient"].nunique()), **m,
                macro_auroc=float(np.mean([r["auroc"] for r in ev])) if ev else np.nan, n_patients_evaluable=len(ev),
                n_patients_unstable=sum(r["status"] == MR.STATUS_UNSTABLE for r in pr), **ci)
    return summ, pr, reps, s, info


def _diff(a, b):
    """두 값의 차이(수 = 절대 차이, 그 밖 = 같으면 0 다르면 1). 둘 다 NaN이면 0."""
    try:
        fa, fb = float(a), float(b)
        if np.isnan(fa) and np.isnan(fb):
            return 0.0
        return abs(fa - fb)
    except (TypeError, ValueError):
        return 0.0 if str(a) == str(b) else 1.0


def run(args):
    out = RES / f"model_features_{args.tag}"
    if out.exists():
        sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {out}")
    horizons = tuple(int(h) for h in args.horizons.split(","))
    t_all = time.time()
    ck, timing = [], {}

    def add(name, target, exp, got, tol=None):
        ok = (abs(float(got) - float(exp)) <= tol) if tol is not None else bool(exp == got)
        ck.append(dict(check=name, target=target, expected=exp, got=got, ok=bool(ok)))

    t0 = time.time()
    data, FA, F, dinfo = load_data(horizons)
    timing["load_labels_features_s"] = round(time.time() - t0, 2)
    pats = sorted(next(iter(data.values()))["patient"].unique())
    pmed = patient_medians(FA)
    add("feature_nan_tierA", "층 A 이력 창 특징 결측 수(5개 합)", 0, int(FA[FEATS].isna().sum().sum()))
    add("tierA_patients", "층 A 이력 환자 수", len(pats), int(FA["patient"].nunique()))

    # ---- 개인 이력(폴드 무관) + 인과성 대조
    t0 = time.time()
    hist = personal_history(FA)
    timing["history_all_patients_s"] = round(time.time() - t0, 2)
    hist2 = personal_history(FA)
    add("history_rerun_identical", "같은 입력 재계산 동일", True, bool(hist.equals(hist2)))
    n_chk, maxd, nbad = brute_history_check(FA, hist, np.random.default_rng(MB.SEED))
    add("history_brute_max_absdiff", f"무작위 {n_chk}창 정의대로 재계산과 중앙값 차이", 0.0, maxd, tol=1e-9)
    add("history_brute_n_mismatch", f"무작위 {n_chk}창 유효 수·결측 여부 불일치", 0, nbad)
    n_tr, ndiff = truncation_check(FA, hist)
    add("history_future_truncation", f"환자별 뒷부분 창 삭제 후 앞 {n_tr}창 이력 변화 수", 0, ndiff)
    first = FA.sort_values("w0").groupby("patient").head(1).index
    add("history_first_window_n0", "환자별 첫 창 n = 0", len(pats), int((hist.loc[first, [f'n_{f}' for f in FEATS]] == 0).all(axis=1).sum()))
    nmat = hist[[f"n_{f}" for f in FEATS]].to_numpy()
    add("history_n_equal_across_features", "결측 없음 -> 특징별 n 동일", True, bool((nmat == nmat[:, :1]).all()))

    # ---- 지평별: 평가 창·폴드별 표현 생성, 누출 검사, 데이터 유지
    fsum, cov, lr_s, lr_p, lr_b = [], [], [], [], []
    base_S = pd.read_csv(BASELINE_DIR / "summary_model_horizon.csv")
    base_P = pd.read_csv(BASELINE_DIR / "patient_loso.csv")
    base_B = pd.read_csv(BASELINE_DIR / "bootstrap_replicates.csv")
    boot_idx = load_boot_idx(pats)
    for H in horizons:
        D = data[(MAIN_CS, H)]
        y = D["y"].to_numpy(int)
        Fx = F.loc[D["row"].to_numpy(), FEATS].to_numpy(float)
        add("eval_rows_match_features", f"H{H} 평가 창 특징 = 특징 표 행(row 대응)", True, bool(np.array_equal(Fx, D[FEATS].to_numpy(float))))
        add("eval_rows_tierA", f"H{H} 평가 창이 모두 층 A 이력 표에 있음", True, bool(np.isin(D["row"].to_numpy(), hist.index.to_numpy()).all()))
        h = hist.loc[D["row"].to_numpy()]
        n0 = h[f"n_{FEATS[0]}"].to_numpy()
        for p in pats:
            m = D["patient"].to_numpy() == p
            cov.append(dict(horizon=H, patient=p, n_eval=int(m.sum()), n_pos=int(y[m].sum()), n_hist0=int((n0[m] == 0).sum()),
                            n_hist_lt12=int((n0[m] < SHRINK_K).sum()), n_hist_lt36=int((n0[m] < 36).sum()),
                            pos_hist_lt12=int(((n0[m] < SHRINK_K) & (y[m] == 1)).sum()), median_hist=float(np.median(n0[m]))))
        t_feat = time.time()
        n_leak_outer = n_leak_inner = n_inner_nopos = 0
        shapes = {r: set() for r in REPS}
        nan_rows = {r: 0 for r in REPS}
        for scheme in ("id10", "grp6"):
            G = MB.groups_for(D["patient"].to_numpy(), scheme)
            P_ = D["patient"].to_numpy()
            for g in sorted(np.unique(G)):
                te, tr = G == g, G != g
                tr_p, te_p = sorted(set(P_[tr])), sorted(set(P_[te]))
                n_leak_outer += len(set(tr_p) & set(te_p))
                # 모집단 중앙값에 평가 환자가 영향을 주지 않는지: 평가 환자 중앙값을 바꿔도 같은 값
                pm_alt = pmed.copy()
                pm_alt.loc[te_p] = pm_alt.loc[te_p] * 1000 + 1e6
                n_leak_outer += int(not np.array_equal(population_median(pmed, tr_p).to_numpy(), population_median(pm_alt, tr_p).to_numpy()))
                for rep in REPS:
                    X, _ = represent(D, hist, pmed, tr_p, rep)
                    shapes[rep].add((X.shape[0], X.shape[1]))
                    nan_rows[rep] += int(np.isnan(X[te]).any(axis=1).sum())
                # 내부 GroupKFold 3겹
                Dtr = D[tr]
                for a, b in inner_splits(G[tr]):
                    itr_p, iva_p = sorted(set(Dtr["patient"].to_numpy()[a])), sorted(set(Dtr["patient"].to_numpy()[b]))
                    n_leak_inner += len(set(itr_p) & set(iva_p)) + len(set(itr_p) & set(te_p))
                    pm_alt = pmed.copy()
                    pm_alt.loc[iva_p + te_p] = pm_alt.loc[iva_p + te_p] * 1000 + 1e6
                    n_leak_inner += int(not np.array_equal(population_median(pmed, itr_p).to_numpy(), population_median(pm_alt, itr_p).to_numpy()))
                    n_inner_nopos += int(Dtr["y"].to_numpy()[b].sum() == 0)
                    if scheme == "id10":
                        for rep in REPS:
                            represent(Dtr.iloc[b], hist, pmed, itr_p, rep)
                            represent(Dtr.iloc[a], hist, pmed, itr_p, rep)
        if H == 30:
            timing["features_ABC_outer_inner_H30_s"] = round(time.time() - t_feat, 2)
        add("outer_pop_excludes_test", f"H{H} 외부 폴드 모집단 중앙값에 평가 환자 영향(id10+grp6)", 0, n_leak_outer)
        add("inner_pop_excludes_val_test", f"H{H} 내부 폴드 모집단 중앙값에 내부 검증·외부 평가 환자 영향", 0, n_leak_inner)
        add("inner_val_has_pos", f"H{H} 내부 검증 폴드 양성 없음 수", 0, n_inner_nopos)
        for rep, ncol in zip(REPS, (5, 5, 10)):
            add("rep_shape", f"H{H} 표현 {rep} 행·열(모든 폴드 같은 크기)", f"{len(D)}x{ncol}", ";".join(f"{a}x{b}" for a, b in sorted(shapes[rep])))
            add("rep_nan_rows", f"H{H} 표현 {rep} 평가 창 결측 행(모든 폴드 합)", 0, nan_rows[rep])
            fsum.append(dict(horizon=H, rep=rep, n_cols=ncol, n_rows=len(D), n_pos=int(y.sum()), n_neg=int((y == 0).sum()),
                             n_events=int(D.loc[D.y == 1, "event"].nunique()), n_patients=int(D["patient"].nunique()),
                             n_nan_rows_test=nan_rows[rep]))

        # ---- 기존 고정 LR 재현(표현 A, 10 ID)
        XA, _ = represent(D, hist, pmed, pats, "A")
        t0 = time.time()
        summ, pr, reps, s, info = lr_repro(D, XA, y, pats, boot_idx, H)
        if H == 30:
            timing["lr_repro_H30_s"] = round(time.time() - t0, 2)
            t1 = time.time()
            MB.loso(XA, y, MB.groups_for(D["patient"].to_numpy(), "id10"), "lr")
            timing["lr_loso_only_H30_s"] = round(time.time() - t1, 2)
            timing["lr_fit_mean_H30_s"] = round((time.time() - t1) / len(pats), 3)
        s_mb, _ = MB.loso(D[FEATS].to_numpy(float), y, MB.groups_for(D["patient"].to_numpy(), "id10"), "lr")
        add("lr_scores_identical_path", f"H{H} 표현 A 경로 점수 = 기존 입력 경로 점수(창별)", True, bool(np.array_equal(s, s_mb)))
        add("lr_fold_leak", f"H{H} 재현 LOSO 폴드 환자·사건 겹침", 0, int(sum(r["patient_overlap"] + r["event_overlap"] for r in info)))
        b = base_S[(base_S.cond_set == MAIN_CS) & (base_S.group_scheme == "id10") & (base_S.model == "lr") & (base_S.horizon == H)].iloc[0]
        for c in REPRO_COLS:
            lr_s.append(dict(horizon=H, metric=c, baseline=b[c], new=summ[c], abs_diff=_diff(b[c], summ[c])))
        bp = base_P[(base_P.cond_set == MAIN_CS) & (base_P.group_scheme == "id10") & (base_P.model == "lr") & (base_P.horizon == H)].set_index("patient")
        for r in pr:
            for c in ("n_pos", "n_neg", "n_events", "status", "auroc", "auprc", "prevalence", "lift"):
                lr_p.append(dict(horizon=H, patient=r["patient"], metric=c, baseline=bp.at[r["patient"], c], new=r[c],
                                 abs_diff=_diff(bp.at[r["patient"], c], r[c])))
        bb = base_B[(base_B.cond_set == MAIN_CS) & (base_B.group_scheme == "id10") & (base_B.model == "lr") & (base_B.horizon == H)].sort_values("rep")
        R = pd.DataFrame(reps).sort_values("rep")
        for c in ("auroc", "auprc", "lift", "macro_auroc"):
            dv = np.abs(bb[c].to_numpy(float) - R[c].to_numpy(float))
            lr_b.append(dict(horizon=H, metric=c, n_rep=len(R), n_rep_baseline=len(bb), max_abs_diff=float(np.nanmax(dv))))
        print(f"  H{H}: 평가 창 {len(D):,}, 재현 AUROC {summ['auroc']:.6f} (기준 {b['auroc']:.6f}), {time.time() - t_all:.0f}초", flush=True)

    LS, LP, LB = pd.DataFrame(lr_s), pd.DataFrame(lr_p), pd.DataFrame(lr_b)
    TOL = 1e-9
    add("lr_repro_summary", f"요약 {len(LS)}값 최대 절대 차이(허용 {TOL})", 0.0, float(LS.abs_diff.max()), tol=TOL)
    add("lr_repro_patient", f"환자별 {len(LP)}값 최대 절대 차이(허용 {TOL})", 0.0, float(LP.abs_diff.max()), tol=TOL)
    add("lr_repro_bootstrap", f"부트스트랩 반복별 지표 최대 절대 차이(허용 {TOL})", 0.0, float(LB.max_abs_diff.max()), tol=TOL)
    add("lr_repro_bootstrap_reps", "부트스트랩 반복 수 = 기준", True, bool((LB.n_rep == LB.n_rep_baseline).all()))

    # ---- 계산량 추정(측정값 기반 LR만, RF·LightGBM은 미측정)
    n_out = {"id10": len(pats), "grp6": 6}
    est = dict(note="적합 횟수 = 외부 폴드 x (내부 3겹 x 탐색 조합 수 + 최종 재적합 1). 탐색 조합 수 G는 미결정이라 가정값으로 표시",
               fits_per_model_rep_h=dict(id10_G4=n_out["id10"] * (N_INNER * 4 + 1), id10_G8=n_out["id10"] * (N_INNER * 8 + 1),
                                         grp6_G4=n_out["grp6"] * (N_INNER * 4 + 1), grp6_G8=n_out["grp6"] * (N_INNER * 8 + 1)))
    timing["estimate"] = est
    timing["total_s"] = round(time.time() - t_all, 1)

    out.mkdir(parents=True)
    CK = pd.DataFrame(ck)
    CK.to_csv(out / "checks.csv", index=False, encoding="utf-8")
    pd.DataFrame(fsum).to_csv(out / "feature_summary.csv", index=False, encoding="utf-8")
    COV = pd.DataFrame(cov)
    COV.to_csv(out / "history_coverage.csv", index=False, encoding="utf-8")
    LS.to_csv(out / "lr_repro_summary.csv", index=False, encoding="utf-8")
    LP.to_csv(out / "lr_repro_patient.csv", index=False, encoding="utf-8")
    LB.to_csv(out / "lr_repro_bootstrap.csv", index=False, encoding="utf-8")
    (out / "timing.json").write_text(json.dumps(timing, ensure_ascii=False, indent=1), encoding="utf-8")
    info = dict(tag=args.tag, horizons=list(horizons), feats=FEATS, delta_feats=DELTA_FEATS, shrink_k=SHRINK_K, reps=list(REPS),
                n_inner=N_INNER, cond_set=MAIN_CS, baseline_dir=str(BASELINE_DIR.relative_to(REPO_ROOT)), patients=pats,
                checks_pass=int(CK.ok.sum()), checks_total=len(CK), seconds=timing["total_s"],
                versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__))
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    write_report(out, CK, pd.DataFrame(fsum), COV, LS, LB, timing, info)
    print(f"완료: 검사 {info['checks_pass']}/{info['checks_total']}, {info['seconds']}초 -> {out}")
    if info["checks_pass"] != info["checks_total"]:
        sys.exit(1)


def write_report(out, CK, FS, COV, LS, LB, timing, info):
    """검사·데이터 유지·재현·시간을 Markdown으로. 출력: 없음(report.md 저장)."""
    L = [f"# 개인 기준선 특징(A·B·C)과 기존 LR 재현 검사 ({info['tag']})", "",
         f"검사 {info['checks_pass']}/{info['checks_total']} 통과, 실행 {info['seconds']}초. 기준 결과 `{info['baseline_dir']}`(읽기만).", "",
         "## 1. 기준선 규칙", "",
         f"- 이력 = 같은 환자 층 A 창 중 창 시작 시각이 현재 창보다 엄격히 이른 창(현재·같은 시각·미래 창 제외, 누적). 라벨·CGM 미사용.",
         f"- baseline = (n x 개인 중앙값 + {info['shrink_k']} x 모집단 중앙값) / (n + {info['shrink_k']}), n = 0이면 모집단 중앙값.",
         "- 모집단 중앙값 = 학습 환자별 층 A 전체 창 중앙값들의 중앙값(외부·내부 폴드마다 그 폴드 학습 환자만).",
         "- 표현 A = 절댓값 5개, B = 현재 - 기준선 5개, C = A + B 10개.", "",
         "## 2. 표현별 데이터(모든 폴드 같은 평가 창)", ""]
    L += MR.md_table(["지평", "표현", "열", "창", "양성", "사건", "환자", "결측 행"],
                     [[f"H{r.horizon}", r.rep, r.n_cols, MR.fmt_int(r.n_rows), MR.fmt_int(r.n_pos), r.n_events, r.n_patients, r.n_nan_rows_test]
                      for r in FS.itertuples()])
    L += ["", "## 3. 기준선 이력 수(평가 창 기준, 특징 n)", ""]
    agg = COV.groupby("horizon")[["n_eval", "n_pos", "n_hist0", "n_hist_lt12", "n_hist_lt36", "pos_hist_lt12"]].sum().reset_index()
    L += MR.md_table(["지평", "평가 창", "양성", "n = 0", "n < 12", "n < 36", "n < 12 양성"],
                     [[f"H{r.horizon}", MR.fmt_int(r.n_eval), r.n_pos, r.n_hist0, r.n_hist_lt12, r.n_hist_lt36, r.pos_hist_lt12] for r in agg.itertuples()])
    L += ["", "## 4. 기존 고정 LR 재현(표현 A, 주 분석 10 ID)", ""]
    piv = LS.pivot(index="metric", columns="horizon", values="abs_diff").reindex(REPRO_COLS)
    L += MR.md_table(["값"] + [f"H{h} 절대 차이" for h in piv.columns], [[m] + [f"{v:.1e}" for v in piv.loc[m]] for m in piv.index])
    L += ["", "부트스트랩 반복별 최대 절대 차이:", ""]
    L += MR.md_table(["지평", "지표", "반복", "최대 절대 차이"], [[f"H{r.horizon}", r.metric, r.n_rep, f"{r.max_abs_diff:.1e}"] for r in LB.itertuples()])
    L += ["", "## 5. 실행 시간", ""]
    L += [f"- {k}: {v}" for k, v in timing.items() if k != "estimate"]
    L += [f"- 적합 횟수(모델·표현·지평 하나당): {timing['estimate']['fits_per_model_rep_h']} ({timing['estimate']['note']})"]
    L += ["", "## 6. 검사", ""]
    L += MR.md_table(["검사", "대상", "기대", "결과", "통과"], [[r.check, r.target, r.expected, r.got, "OK" if r.ok else "실패"] for r in CK.itertuples()])
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ============================================================ 합성 시험
def selftest():
    """합성 자료로 이력 인과성·환자 분리·모집단 중앙값 분리·n = 0·공백·결측·같은 시각·재현을 확인한다. 실패가 있으면 1."""
    fails = []

    def ok(name, cond):
        print(("[OK] " if cond else "[실패] ") + name)
        if not cond:
            fails.append(name)

    M = 60 * 10**9
    rng = np.random.default_rng(0)
    # 환자 p1: 시간순 6창(공백 포함), 특징 2개
    w1 = np.array([0, 5, 10, 15, 15 + 200 * 60, 20 + 200 * 60]) * M
    V1 = np.array([[1, 10], [2, 20], [3, 30], [100, 40], [5, 50], [6, 60]], float)
    pm, nn = past_history(w1, V1)
    ok("1 현재 창 제외: 넷째 창 이력 = median(1,2,3) = 2, n = 3", pm[3, 0] == 2.0 and nn[3, 0] == 3)
    ok("6 n = 0: 첫 창 이력 없음(NaN, n = 0)", np.isnan(pm[0, 0]) and nn[0, 0] == 0)
    ok("6 공백 뒤(200시간) 창 = 앞선 모든 창의 누적 중앙값", pm[4, 0] == np.median([1, 2, 3, 100]) and nn[4, 0] == 4)
    # 입력 순서가 섞여 있어도 시간 기준
    perm = rng.permutation(len(w1))
    pm_p, nn_p = past_history(w1[perm], V1[perm])
    ok("시간순 정렬: 입력 순서를 섞어도 같은 결과", np.allclose(pm_p, pm[perm], equal_nan=True) and np.array_equal(nn_p, nn[perm]))
    # 2 미래 창 추가·수정
    w_f = np.concatenate([w1, [30 + 200 * 60, 35 + 200 * 60]]) * 1
    w_f[-2:] *= M
    V_f = np.vstack([V1, [[999, 999], [-5, -5]]])
    V_f[5] = [7777, 7777]                                  # 마지막 기존 창 수정(그 창보다 앞선 창의 이력은 그대로여야 함)
    pm_f, nn_f = past_history(w_f, V_f)
    ok("2 미래 창 추가·뒤 창 수정 후 앞 창 이력 불변", np.allclose(pm_f[:6], pm[:6], equal_nan=True) and np.array_equal(nn_f[:6], nn[:6]))
    # 같은 시각 창
    pm_t, nn_t = past_history(np.array([0, 5, 5, 10]) * M, np.array([[1.], [2.], [3.], [4.]]))
    ok("같은 시각 창은 서로 이력에 넣지 않음", nn_t[1, 0] == 1 and nn_t[2, 0] == 1 and nn_t[3, 0] == 3)
    # 결측
    V_n = V1.copy()
    V_n[1, 0] = np.nan
    pm_n, nn_n = past_history(w1, V_n)
    ok("결측: 특징별 유효 수만 셈(넷째 창 특징1 n = 2, median(1,3))", nn_n[3, 0] == 2 and pm_n[3, 0] == 2.0 and nn_n[3, 1] == 3)
    # prefix_medians 대조
    v = rng.normal(size=57)
    pmv = prefix_medians(v)
    ok("앞부분 중앙값 = 직접 계산", all(np.isclose(pmv[k], np.median(v[:k])) for k in range(1, 58)) and np.isnan(pmv[0]))
    # 3 환자 분리
    F = pd.DataFrame(dict(dataset="x", patient=["p1"] * 6 + ["p2"] * 4, w0=np.concatenate([w1, np.array([1, 2, 3, 4]) * M]),
                          f1=np.concatenate([V1[:, 0], [1000, 2000, 3000, 4000]]), f2=np.concatenate([V1[:, 1], [0, 0, 0, 0]])))
    h_all = personal_history(F, ["f1", "f2"])
    h_p1 = personal_history(F[F.patient == "p1"], ["f1", "f2"])
    ok("3 환자 분리: p2가 있어도 p1 이력 동일", h_all.loc[h_p1.index].equals(h_p1))
    ok("3 환자 분리: p1 이력 최댓값 < p2 값", np.nanmax(h_all.loc[F.patient == "p1", "pm_f1"]) < 1000)
    # 4·5 모집단 중앙값
    pmed = pd.DataFrame({"f1": [1., 2., 3., 4., 5.], "f2": [1., 1., 1., 1., 1.]}, index=["a", "b", "c", "d", "e"])
    pop = population_median(pmed, ["a", "b", "c"])
    pm2 = pmed.copy()
    pm2.loc[["d", "e"]] = 1e9
    ok("4 모집단 중앙값 = 학습 환자 중앙값들의 중앙값(b = 2)", pop["f1"] == 2.0)
    ok("4 평가 환자 값을 바꿔도 모집단 중앙값 불변", population_median(pm2, ["a", "b", "c"]).equals(pop))
    G = np.array(list("aabbccddee"))
    sp = inner_splits(G[G != "e"])
    gtr = G[G != "e"]
    ok("5 내부 GroupKFold: 내부 학습·검증 환자 겹침 없음, 3겹", len(sp) == 3 and all(not (set(gtr[a]) & set(gtr[b])) for a, b in sp))
    a, b = sp[0]
    pm3 = pmed.copy()
    pm3.loc[sorted(set(gtr[b]))] = -1e9
    ok("5 내부 검증 환자 값을 바꿔도 내부 모집단 중앙값 불변",
       population_median(pm3, sorted(set(gtr[a]))).equals(population_median(pmed, sorted(set(gtr[a])))))
    try:
        population_median(pmed, ["a", "zz"])
        ok("모집단 중앙값: 없는 환자 지정 시 오류", False)
    except KeyError:
        ok("모집단 중앙값: 없는 환자 지정 시 오류", True)
    # 기준선 식
    bv = baseline_values(np.array([[2.0], [np.nan]]), np.array([[3], [0]]), np.array([10.0]))
    ok("기준선 식: (3x2 + 12x10)/15 = 8.4, n = 0 -> 10", np.isclose(bv[0, 0], 8.4) and bv[1, 0] == 10.0)
    # 7 표현 크기·라벨 동일 / 8 재현
    D = F.assign(row=F.index, y=[0, 1] * 5).rename(columns={})
    hh = personal_history(F, ["f1", "f2"])
    pmd = F.groupby("patient")[["f1", "f2"]].median()
    Xs = {r: represent(D, hh, pmd, ["p2"], r, feats=["f1", "f2"]) for r in REPS}
    ok("7 표현 A·B·C 행 수 동일, 열 2·2·4", [Xs[r][0].shape for r in REPS] == [(10, 2), (10, 2), (10, 4)])
    ok("7 표현 C = [A, B]", np.allclose(Xs["C"][0], np.hstack([Xs["A"][0], Xs["B"][0]])))
    ok("7 표현 B: n = 0 창 = 현재 값 - 모집단 중앙값", np.isclose(Xs["B"][0][0, 0], F.f1[0] - pmd.loc["p2", "f1"]))
    ok("8 같은 입력 재계산 동일", personal_history(F, ["f1", "f2"]).equals(hh)
       and np.array_equal(represent(D, hh, pmd, ["p2"], "C", feats=["f1", "f2"])[0], Xs["C"][0]))
    print(f"selftest: {len(fails)}건 실패" if fails else "selftest: 모두 통과")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description="v2 개인 기준선 특징(A·B·C)·누출 검사·기존 LR 재현")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--horizons", default=",".join(str(h) for h in HORIZONS))
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    run(a)


if __name__ == "__main__":
    main()
