# v2 성능 원인 진단 후속 2번(2026-11-21 CJ 승인): 환자 내 라벨 원형 이동 null 분포(H30, 재학습 없음).
#
# 목적: H30 고정 LR A·C의 환자별 AUROC와 특징 방향 불일치가, 사건이 적고 창이 시간적으로 연관된 조건에서
#       우연히 생길 수 있는 수준인지 본다.
# 고정 예측 재사용(재학습 없음): 창 단위 점수는 저장되지 않았으므로, 저장된 폴드 계수(model_diag_20261121_a/fold_coef.csv)와
#   학습 폴드 표준편차(StandardScaler와 같은 ddof=0, 학습 환자 창으로 계산)로 환자 내 점수 순위를 복원한다.
#   로지스틱 확률은 선형 점수 sum(b_j (x_j - m_j)/s_j)의 단조 함수라 환자 내 AUROC는 sum(b_j x_j / s_j)의 순위로 정해진다.
#   복원 AUROC를 주 분석 patient.csv와 대조한다(허용 1e-9).
# 이동 단위(타당성 점검 결과, 보고서 1절): 층 A 평가 창은 5분 간격이지만 149~424개 연속 구간(중앙값 2~6창)으로 끊겨 있어
#   실제 시각 이동은 라벨이 공백에 떨어진다 -> 환자별 평가 창 시간순 인덱스에서 원형 이동. 허용 이동 = 기존 v23 규칙과 같은
#   [n//10, n - n//10](양성 연속 최대 13창, MeanNN 자기상관이 이 거리에서 |0.18| 이하). 환자별 null은 허용 이동 전부를 나열(정확 분포).
# 집단 통계 null: 환자마다 허용 이동 하나를 독립 무작위로 고른 조합 N_DRAW회(시드 고정).
# 이 null은 고정 예측(또는 고정 특징)과 라벨의 관계에 대한 검정이다. 모델 재학습 불확실성, 실제 ECG–CGM 시간 오차는 검증하지 않는다.
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\evaluation\model_null.py selftest
#   .venv\Scripts\python.exe -B scripts\evaluation\model_null.py run --tag 20261121_a [--n-draw 2000]
#   출력: results/v2/model_null_<tag>/ (CSV, report.md, figures/, run_info.json). 폴더가 있으면 중단(덮어쓰기 없음)

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import model_baseline as MB  # noqa: E402
import model_compare as MC  # noqa: E402
import model_features as MF  # noqa: E402
import model_report as MR  # noqa: E402

RES = REPO_ROOT / "results" / "v2"
MAIN_DIR = RES / "model_compare_main_20261121_a"
DIAG_DIR = RES / "model_diag_20261121_a"
H = 30
REPS = ("A", "C")
FEATS = MB.FEATS
SHORT = [f.replace("M0_", "") for f in FEATS]
SEED = 20261121
MIN_NS = 60 * 10**9


# ============================================================ 계산 도구
def allowed_shifts(n):
    """허용 이동 거리(v23 규칙: 창 수의 10%~90%). 출력: 정수 배열."""
    lo = max(1, n // 10)
    return np.arange(lo, n - lo + 1)


def shifted_pos(pos, shifts, n):
    """양성 인덱스를 이동 거리마다 원형 이동. 출력: (이동 수, 양성 수) 인덱스."""
    return (pos[None, :] + shifts[:, None]) % n


def auroc_from_ranks(r, idx, n_pos, n_neg):
    """순위 r(평균 순위)에서 양성 위치 idx(..., n_pos)의 AUROC. 출력: 배열."""
    return (r[idx].sum(axis=-1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def effect_from_sums(s_pos, total, n_pos, n_neg, sd):
    """양성 합·전체 합으로 (양성 평균 - 음성 평균)/sd. 출력: 배열(마지막 축 = 열)."""
    return (s_pos / n_pos - (total - s_pos) / n_neg) / sd


def cos_rows(a, b):
    """마지막 축 기준 코사인 유사도. 출력: 배열."""
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def two_sided_p(null, obs):
    """|null - 0.5| >= |obs - 0.5| 비율((1 + 수)/(1 + 전체)). 출력: float."""
    return float((1 + np.sum(np.abs(null - 0.5) >= abs(obs - 0.5) - 1e-12)) / (1 + len(null)))


def null_p(null, obs, center):
    """집단 통계 양측 p: |null - center| >= |obs - center| 비율. 출력: float."""
    null = null[~np.isnan(null)]
    return float((1 + np.sum(np.abs(null - center) >= abs(obs - center) - 1e-12)) / (1 + len(null)))


# ============================================================ 타당성 점검
def validity_table(D):
    """환자별 연속 구간·사건 구조·자기상관(원형 이동 타당성 근거). 출력: DataFrame."""
    def acf(x, lag):
        x = x - x.mean()
        return float((x[:-lag] * x[lag:]).sum() / (x * x).sum()) if lag < len(x) else np.nan

    rows = []
    for p, g in D.groupby("patient", sort=True):
        t, y = g["t"].to_numpy(), g["y"].to_numpy()
        n = len(g)
        dt = np.diff(t) / MIN_NS
        seg = np.concatenate([[0], np.cumsum(dt > 5)])
        runs, c = [], 0
        for v in y:
            if v:
                c += 1
            elif c:
                runs.append(c)
                c = 0
        if c:
            runs.append(c)
        lo = max(1, n // 10)
        pe = g[g.y == 1]
        ev_seg = pe.assign(seg=seg[(g.y == 1).to_numpy()]).groupby("event")["seg"].nunique()
        rows.append(dict(patient=p, n_windows=n, span_days=round((t[-1] - t[0]) / MIN_NS / 1440, 1), step_med_min=float(np.median(dt)),
                         n_segments=int(seg.max() + 1), seg_len_median=float(pd.Series(seg).value_counts().median()),
                         gap_med_min=float(np.median(dt[dt > 5])) if (dt > 5).any() else np.nan,
                         n_events=int(pe["event"].nunique()), n_pos=int(y.sum()), pos_run_max=max(runs), n_pos_runs=len(runs),
                         events_split_by_gap=int((ev_seg > 1).sum()), min_shift=lo, n_shifts=len(allowed_shifts(n)),
                         y_acf_lag6=acf(y.astype(float), 6), MeanNN_acf_lag12=acf(g[FEATS[0]].to_numpy(float), 12),
                         MeanNN_acf_lag72=acf(g[FEATS[0]].to_numpy(float), 72),
                         max_abs_feat_acf_at_min_shift=max(abs(acf(g[f].to_numpy(float), lo)) for f in FEATS)))
    return pd.DataFrame(rows)


# ============================================================ 고정 예측 복원
def reconstruct(D, hist, pmed, CO):
    """저장된 폴드 계수 + 학습 폴드 표준편차로 환자 내 점수(순위 보존)를 복원. 재학습 없음.
    출력: dict[rep][patient] = dict(score, Xte, cols, beta, sd_tr)."""
    P_ = D["patient"].to_numpy()
    out = {}
    for rep in REPS:
        out[rep] = {}
        for p in sorted(set(P_)):
            te, tr = P_ == p, P_ != p
            tr_p = sorted(set(P_[tr]))
            Xtr, cols = MC.represent_c(D[tr], hist, pmed, tr_p, rep)
            Xte, _ = MC.represent_c(D[te], hist, pmed, tr_p, rep)
            c = CO[(CO.rep == rep) & (CO.patient == p)].set_index("col")
            if list(c.index) != list(cols):
                raise ValueError(f"계수 열 순서 불일치 {rep} {p}")
            beta = c.loc[cols, "coef"].to_numpy(float)
            sd = Xtr.std(axis=0)                       # StandardScaler와 같은 ddof=0
            sd = np.where(sd == 0, 1.0, sd)
            out[rep][p] = dict(score=Xte @ (beta / sd), Xte=Xte, Xtr=Xtr, cols=cols, beta=beta, sd_tr=sd)
    return out


# ============================================================ 환자별 null(정확 나열)
def patient_null(D, REC):
    """환자마다 허용 이동 전부에서 고정 예측 A·C와 특징 하나의 AUROC. 출력: (요약 DataFrame, 분포 dict, 이동별 양성 합 dict)."""
    rows, dist, sums = [], {}, {}
    for p, g in D.groupby("patient", sort=True):
        y = g["y"].to_numpy()
        n, pos = len(y), np.flatnonzero(y == 1)
        npos, nneg = len(pos), n - len(pos)
        K = allowed_shifts(n)
        idx = shifted_pos(pos, K, n)
        nev = int(g.loc[g.y == 1, "event"].nunique())
        st, _ = MR.patient_status(npos, nneg, nev)
        targets = {f"fixed_{rep}": REC[rep][p]["score"] for rep in REPS}
        targets.update({f"feat_{s}": g[f].to_numpy(float) for f, s in zip(FEATS, SHORT)})
        for name, sc in targets.items():
            r = rankdata(sc)
            nul = auroc_from_ranks(r, idx, npos, nneg)
            obs = float(auroc_from_ranks(r, pos[None, :], npos, nneg)[0])
            dist[(p, name)] = nul
            rows.append(dict(patient=p, target=name, n_events=nev, n_pos=npos, n_neg=nneg, status=st, n_shifts=len(K), observed=obs,
                             null_mean=float(nul.mean()), null_sd=float(nul.std(ddof=1)), null_q025=float(np.quantile(nul, 0.025)),
                             null_q975=float(np.quantile(nul, 0.975)), pct_rank=float((nul < obs).mean()), p_two_sided=two_sided_p(nul, obs)))
        # 집단 통계용: 이동별 양성 합(특징 원값, 표현 A·C 평가 입력)
        Xa = g[FEATS].to_numpy(float)
        sums[p] = dict(K=K, idx=idx, npos=npos, nneg=nneg, Xa=Xa, sa=Xa[idx].sum(axis=1), ta=Xa.sum(axis=0), sda=Xa.std(axis=0, ddof=1),
                       sc={rep: REC[rep][p]["Xte"][idx].sum(axis=1) for rep in REPS},
                       tc={rep: REC[rep][p]["Xte"].sum(axis=0) for rep in REPS},
                       sdc={rep: REC[rep][p]["Xte"].std(axis=0, ddof=1) for rep in REPS},
                       auc={rep: dist[(p, f"fixed_{rep}")] for rep in REPS},
                       pos=pos)
    return pd.DataFrame(rows), dist, sums


# ============================================================ 집단 통계(관찰 + null)
def cohort_stats(pats, choice, S, REC, with_proj=True):
    """환자별 이동 선택(choice[p] = 허용 이동 인덱스 또는 None = 실제 라벨)에서 집단 통계를 계산.
    출력: dict(통계 이름 -> 값)."""
    eA, eTr, aucF, cosB, proj = {}, {}, {rep: {} for rep in REPS}, {rep: {} for rep in REPS}, {}
    spos, tot, npos, nneg = {}, {}, {}, {}
    for p in pats:
        s = S[p]
        j = choice[p]
        spos[p] = s["Xa"][s["pos"]].sum(axis=0) if j is None else s["sa"][j]
        tot[p], npos[p], nneg[p] = s["ta"], s["npos"], s["nneg"]
        eA[p] = effect_from_sums(spos[p], tot[p], npos[p], nneg[p], s["sda"])
        for rep in REPS:
            if j is None:
                r = rankdata(REC[rep][p]["score"])
                aucF[rep][p] = float(auroc_from_ranks(r, s["pos"][None, :], npos[p], nneg[p])[0])
                sc = REC[rep][p]["Xte"][s["pos"]].sum(axis=0)
            else:
                aucF[rep][p] = float(s["auc"][rep][j])
                sc = s["sc"][rep][j]
            e_te = effect_from_sums(sc, s["tc"][rep], npos[p], nneg[p], s["sdc"][rep])
            cosB[rep][p] = float(cos_rows(REC[rep][p]["beta"], e_te))
    for p in pats:
        o = [q for q in pats if q != p]
        sp, tt, np_, nn_ = sum(spos[q] for q in o), sum(tot[q] for q in o), sum(npos[q] for q in o), sum(nneg[q] for q in o)
        sd_tr = S[p]["sd_tr_A"]
        eTr[p] = effect_from_sums(sp, tt, np_, nn_, sd_tr)
        if with_proj:
            sc = S[p]["Xa"] @ (eTr[p] / S[p]["sd_tr_A0"])
            r = rankdata(sc)
            j = choice[p]
            posj = S[p]["pos"] if j is None else S[p]["idx"][j]
            proj[p] = float(auroc_from_ranks(r, posj[None, :], npos[p], nneg[p])[0])
    cosT = np.array([float(cos_rows(eTr[p], eA[p])) for p in pats])
    out = dict(macro_A=np.mean([aucF["A"][p] for p in pats]), macro_C=np.mean([aucF["C"][p] for p in pats]))
    out["diff_C_A"] = out["macro_C"] - out["macro_A"]
    out["n_cos_train_test_neg"] = int((cosT < 0).sum())
    out["mean_cos_train_test"] = float(cosT.mean())
    fa = np.array([aucF["A"][p] for p in pats])
    out["rho_cosTrain_fixedA"] = float(spearmanr(cosT, fa)[0])
    for rep in REPS:
        out[f"rho_cosCoef_fixed{rep}"] = float(spearmanr([cosB[rep][p] for p in pats], [aucF[rep][p] for p in pats])[0])
    if with_proj:
        out["rho_cosTrain_proj"] = float(spearmanr(cosT, [proj[p] for p in pats])[0])
        out["macro_proj"] = float(np.mean([proj[p] for p in pats]))
    # 특징 방향의 환자 간 흩어짐: 특징 하나 AUROC의 환자 간 SD는 별도(patient_null)에서
    out["mean_abs_effect"] = float(np.mean([np.abs(eA[p]).mean() for p in pats]))
    return out


def feature_spread(pats, choice, S):
    """특징 하나 AUROC의 환자 간 SD(특징별 평균)와 평균 |AUROC - 0.5|. 출력: (spread, mean_abs_dev)."""
    A = []
    for p in pats:
        s = S[p]
        posj = s["pos"] if choice[p] is None else s["idx"][choice[p]]
        A.append([float(auroc_from_ranks(s["ranks"][k], posj[None, :], s["npos"], s["nneg"])[0]) for k in range(len(FEATS))])
    A = np.array(A)
    return float(A.std(axis=0, ddof=1).mean()), float(np.abs(A - 0.5).mean())


# ============================================================ 그림
def figures(out, PN, CN, OBS):
    """그림 2개: 환자별 null 범위와 관찰값, 집단 통계 null 분포. 출력: [(경로, 설명)]."""
    plt = MR._setup_mpl()
    figs = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True, sharey=True)
    for ax, rep, col in zip(axes, REPS, MR.COLORS["series"]):
        t = PN[PN.target == f"fixed_{rep}"].sort_values("n_events").reset_index(drop=True)
        for i, r in t.iterrows():
            ax.plot([i, i], [r.null_q025, r.null_q975], color=MR.COLORS["axis"], lw=6, solid_capstyle="round")
            ax.plot(i, r.null_mean, "_", color=MR.COLORS["text2"], ms=10)
            ax.plot(i, r.observed, "o", color=col, ms=8, markeredgecolor=MR.COLORS["surface"], mew=1.5)
        ax.axhline(0.5, color=MR.COLORS["baseline"], ls=":", lw=1)
        ax.set_xticks(range(len(t)), [f"{p}\n사건 {e}" for p, e in zip(t.patient, t.n_events)], fontsize=7)
        ax.set_title(f"고정 LR 표현 {rep}: 관찰 AUROC(점)와 원형 이동 null 95% 범위(막대)", fontsize=10)
    axes[0].set_ylabel("환자 내 AUROC")
    p = out / "fig1_patient_null_fixed_lr.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    figs.append((p, "환자별 고정 LR AUROC 관찰값과 null 95% 범위(사건 수 순)"))
    keys = [("macro_A", "환자 평균 AUROC 고정 LR A"), ("macro_C", "환자 평균 AUROC 고정 LR C"), ("diff_C_A", "주 비교 차이 C - A"),
            ("n_cos_train_test_neg", "학습·평가 방향 코사인 음수 환자 수"), ("rho_cosTrain_proj", "Spearman(코사인, 방향 점수 AUROC)"),
            ("rho_cosCoef_fixedA", "Spearman(계수 코사인, 고정 A AUROC)")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), constrained_layout=True)
    for ax, (k, ttl) in zip(axes.ravel(), keys):
        v = CN[k].dropna().to_numpy()
        ax.hist(v, bins=40 if k != "n_cos_train_test_neg" else np.arange(-0.5, 11), color=MR.COLORS["series"][0], alpha=0.75,
                edgecolor=MR.COLORS["surface"], linewidth=0.5)
        ax.axvline(OBS[k], color=MR.COLORS["series"][1], lw=2)
        ax.set_title(f"{ttl}\n관찰 {OBS[k]:+.3f}" if k != "n_cos_train_test_neg" else f"{ttl}\n관찰 {OBS[k]}", fontsize=9)
    fig.suptitle("집단 통계: 원형 이동 null 분포(막대)와 관찰값(세로선)", fontsize=11)
    p = out / "fig2_cohort_null.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    figs.append((p, "집단 통계 null 분포와 관찰값"))
    return figs


# ============================================================ 보고서
def write_report(out, info, VT, PN, CN, OBS, RC, figs):
    """보고서(report.md). 출력: 없음."""
    f3 = lambda x: MR.fmt_num(x, 3) or MR.NA  # noqa: E731
    L = [f"# 환자 내 라벨 원형 이동 null (H{H}, {info['tag']})", "",
         f"검사 {info['checks_pass']}/{info['checks_total']}, {info['seconds']}초. 재학습 없음(저장된 폴드 계수로 고정 예측 순위 복원).",
         "", "> 이 null은 고정된 예측(또는 고정된 HRV 특징)과 라벨의 관계에 대한 검정이다. 모델 재학습·내부 선택 불확실성과 실제 ECG–CGM 시간 오차는 검증하지 않는다. "
         "원형 이동은 시간대(하루 주기) 결합도 함께 끊으므로 '특징-라벨 연관 없음' 전체를 null로 둔다.", "",
         "## 1. 원형 이동 타당성 점검", "",
         "- 이동 단위 = 환자별 평가 창 시간순 인덱스. 실제 시각 이동은 평가 창이 잘게 끊겨(아래 연속 구간 수) 라벨이 공백에 떨어져 쓰지 않음.",
         "- 허용 이동 = [n//10, n - n//10](v23 라벨 섞기와 같은 규칙). 양성 연속 길이·사건 구조는 인덱스 이동에서 보존(감싸는 지점 1곳만 끊길 수 있음).",
         "- 끊긴 구간 사이도 이웃으로 취급하는 점, 시간대 결합이 끊기는 점이 한계.", ""]
    L += MR.md_table(["환자", "창", "기간(일)", "연속 구간", "구간 길이 중앙값", "공백 중앙값(분)", "사건", "양성", "양성 연속 최대", "공백에 걸친 사건",
                      "최소 이동", "이동 수", "라벨 ACF6", "MeanNN ACF12", "MeanNN ACF72", "최소 이동에서 특징 |ACF| 최대"],
                     [[r.patient, r.n_windows, r.span_days, r.n_segments, r.seg_len_median, r.gap_med_min, r.n_events, r.n_pos, r.pos_run_max,
                       r.events_split_by_gap, r.min_shift, r.n_shifts, f"{r.y_acf_lag6:+.2f}", f"{r.MeanNN_acf_lag12:+.2f}",
                       f"{r.MeanNN_acf_lag72:+.2f}", f"{r.max_abs_feat_acf_at_min_shift:.2f}"] for r in VT.itertuples()]) + [""]
    L += ["## 2. 고정 예측 복원 대조(주 분석 patient.csv)", ""]
    L += MR.md_table(["표현", "최대 절대 차이"], [[r, f"{RC[r]:.1e}"] for r in REPS]) + [""]
    L += ["## 3. 환자별 null(허용 이동 전부, 정확 분포)", "",
          "- 양측 p = |null - 0.5| >= |관찰 - 0.5| 비율. 백분위 = null 중 관찰보다 작은 비율. 사건 3개 미만 = 불안정(기존 규칙).", ""]
    for tg in [f"fixed_{r}" for r in REPS] + [f"feat_{s}" for s in SHORT]:
        t = PN[PN.target == tg].sort_values("n_events")
        L += [f"대상 {tg}:", ""]
        L += MR.md_table(["환자", "사건", "상태", "관찰", "null 평균", "null SD", "null 95% 범위", "백분위", "양측 p"],
                         [[r.patient, r.n_events, r.status, f3(r.observed), f3(r.null_mean), f3(r.null_sd), f"{f3(r.null_q025)}~{f3(r.null_q975)}",
                           f"{r.pct_rank:.2f}", f"{r.p_two_sided:.3f}"] for r in t.itertuples()]) + [""]
    sd = PN[PN.target == "fixed_A"][["patient", "n_events", "null_sd"]]
    L += [f"- 사건 수와 null SD(고정 A) Spearman {spearmanr(sd.n_events, sd.null_sd)[0]:+.2f}. null 95% 범위 폭: "
          + ", ".join(f"{r.patient}(사건 {r.n_events}) {r.null_q975 - r.null_q025:.2f}" for r in PN[PN.target == 'fixed_A'].sort_values('n_events').itertuples()), ""]
    L += ["## 4. 집단 통계 null(환자마다 허용 이동 하나를 독립 무작위, "
          f"{info['n_draw']}회, 시드 {SEED})", "",
          "- 고정 예측 기반: 환자 평균 AUROC, 주 비교 차이, Spearman(계수-평가 방향 코사인, 고정 AUROC). 계수는 실제 라벨로 학습된 고정값.",
          "- 특징 방향 기반(모델 없음): 학습 9명 합친 방향과 평가 환자 방향의 코사인, 그 방향으로 만든 점수(표준화 특징 x 학습 방향)의 AUROC. "
          "null에서는 모든 환자의 라벨을 이동한 뒤 방향을 다시 계산한다.", ""]
    rows = []
    for k, d in (("macro_A", "환자 평균 AUROC 고정 A"), ("macro_C", "환자 평균 AUROC 고정 C"), ("diff_C_A", "주 비교 C - A"),
                 ("rho_cosCoef_fixedA", "Spearman(계수 코사인, 고정 A AUROC)"), ("rho_cosCoef_fixedC", "Spearman(계수 코사인, 고정 C AUROC)"),
                 ("rho_cosTrain_fixedA", "Spearman(학습 방향 코사인, 고정 A AUROC)*"),
                 ("n_cos_train_test_neg", "학습·평가 방향 코사인 음수 환자 수"), ("mean_cos_train_test", "학습·평가 방향 코사인 평균"),
                 ("rho_cosTrain_proj", "Spearman(학습 방향 코사인, 방향 점수 AUROC)"), ("macro_proj", "방향 점수 환자 평균 AUROC"),
                 ("mean_abs_effect", "환자 내 |표준화 차이| 평균"), ("feat_spread", "특징 하나 AUROC 환자 간 SD"), ("feat_absdev", "특징 하나 평균 |AUROC - 0.5|")):
        v = CN[k].dropna().to_numpy()
        ctr = info["centers"][k]
        rows.append([d, f"{OBS[k]:+.3f}" if not isinstance(OBS[k], (int, np.integer)) else OBS[k], f"{np.mean(v):+.3f}",
                     f"{np.quantile(v, 0.025):+.3f}~{np.quantile(v, 0.975):+.3f}", f"{(v < OBS[k]).mean():.2f}",
                     f"{null_p(v, OBS[k], ctr):.3f}" if ctr is not None else "-"])
    L += MR.md_table(["통계", "관찰", "null 평균", "null 95% 범위", "백분위", "양측 p(중심)"], rows)
    L += ["", "- 양측 p 중심: AUROC = 0.5, 차이·상관·코사인 = 0, 음수 환자 수 = null 평균, |효과|·흩어짐 = 한쪽(큰 쪽) 비교는 백분위로 본다.",
          "- * 학습 방향은 null에서 이동한 라벨로 다시 계산하지만 고정 A 점수는 실제 라벨로 학습된 계수라 두 값의 기준이 섞인다(참고용).", ""]
    L += ["## 5. 그림", ""] + [f"- `figures/{p.name}`: {d}" for p, d in figs]
    L += ["", "## 6. 검사", ""] + MR.md_table(["검사", "기대", "결과", "통과"], [[c["check"], c["expected"], c["got"], "OK" if c["ok"] else "실패"] for c in info["checks"]])
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ============================================================ 실행
def run(args):
    out = RES / f"model_null_{args.tag}"
    if out.exists():
        sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {out}")
    t0 = time.time()
    data, FA, _, _ = MF.load_data((H,))
    D = data[(MF.MAIN_CS, H)].sort_values(["patient", "t"]).reset_index(drop=True)
    hist, pmed = MF.personal_history(FA), MF.patient_medians(FA)
    CO = pd.read_csv(DIAG_DIR / "fold_coef.csv", dtype={"patient": str})
    FD = pd.read_csv(DIAG_DIR / "fold_direction.csv", dtype={"patient": str})
    PTm = pd.read_csv(MAIN_DIR / "patient.csv", dtype={"patient": str})
    PTm = PTm[(PTm.group_scheme == "id10") & (PTm.horizon == H) & (PTm.model == "lr_fixed")]
    pats = sorted(D["patient"].unique())
    checks = []

    def add(name, exp, got, ok):
        checks.append(dict(check=name, expected=exp, got=got, ok=bool(ok)))

    VT = validity_table(D)
    REC = reconstruct(D, hist, pmed, CO)
    RC = {}
    for rep in REPS:
        ref = PTm[PTm.rep == rep].set_index("patient")["auroc"]
        diffs = [abs(roc_auc_score(D.loc[D.patient == p, "y"], REC[rep][p]["score"]) - ref[p]) for p in pats]
        RC[rep] = float(max(diffs))
        add(f"복원: 고정 LR {rep} 환자별 AUROC = 주 분석(허용 1e-9)", "<= 1e-9", f"{RC[rep]:.1e}", RC[rep] <= 1e-9)
    PN, dist, S = patient_null(D, REC)
    # 집단 통계 준비: 학습 폴드 표준편차(특징 원값, ddof 1·0), 특징 순위
    Xall = {p: S[p]["Xa"] for p in pats}
    for p in pats:
        Xo = np.vstack([Xall[q] for q in pats if q != p])
        S[p]["sd_tr_A"] = Xo.std(axis=0, ddof=1)
        S[p]["sd_tr_A0"] = Xo.std(axis=0)
        S[p]["ranks"] = [rankdata(S[p]["Xa"][:, k]) for k in range(len(FEATS))]
    # 검사: 이동 0 = 관찰, 이동마다 양성 수 보존
    ok0 = all(abs(float(auroc_from_ranks(rankdata(REC["A"][p]["score"]), S[p]["pos"][None, :], S[p]["npos"], S[p]["nneg"])[0])
                  - float(PN[(PN.patient == p) & (PN.target == "fixed_A")].observed.iloc[0])) < 1e-12 for p in pats)
    add("환자별: 관찰 = 실제 라벨 AUROC", True, ok0, ok0)
    keep = all(len(np.unique(S[p]["idx"], axis=None)) >= 1 and S[p]["idx"].shape[1] == S[p]["npos"] for p in pats)
    add("이동마다 양성 수 보존", True, keep, keep)
    add("허용 이동 하한 >= 양성 연속 최대", True, bool((VT.min_shift > VT.pos_run_max).all()), (VT.min_shift > VT.pos_run_max).all())
    OBS = cohort_stats(pats, {p: None for p in pats}, S, REC)
    OBS["feat_spread"], OBS["feat_absdev"] = feature_spread(pats, {p: None for p in pats}, S)
    fdA = FD[FD.rep == "A"].set_index("patient")
    myc = []
    for p in pats:
        o = [q for q in pats if q != p]
        e_tr = effect_from_sums(sum(S[q]["Xa"][S[q]["pos"]].sum(0) for q in o), sum(S[q]["ta"] for q in o), sum(S[q]["npos"] for q in o),
                                sum(S[q]["nneg"] for q in o), S[p]["sd_tr_A"])
        e_te = effect_from_sums(S[p]["Xa"][S[p]["pos"]].sum(0), S[p]["ta"], S[p]["npos"], S[p]["nneg"], S[p]["sda"])
        myc.append(abs(float(cos_rows(e_tr, e_te)) - fdA.loc[p, "cos_train_vs_test"]))
    add("관찰 학습·평가 방향 코사인 = model_diag(허용 1e-9)", "<= 1e-9", f"{max(myc):.1e}", max(myc) <= 1e-9)
    mA = float(PTm[PTm.rep == "A"].auroc.mean())
    add("관찰 환자 평균 AUROC A = 주 분석(허용 1e-9)", f"{mA:.6f}", f"{OBS['macro_A']:.6f}", abs(OBS["macro_A"] - mA) <= 1e-9)
    rng = np.random.default_rng(SEED)
    CN = []
    for b in range(args.n_draw):
        ch = {p: int(rng.integers(len(S[p]["K"]))) for p in pats}
        r = cohort_stats(pats, ch, S, REC)
        r["feat_spread"], r["feat_absdev"] = feature_spread(pats, ch, S)
        r["draw"] = b
        CN.append(r)
        if (b + 1) % 500 == 0:
            print(f"  집단 null {b + 1}/{args.n_draw} ({time.time() - t0:.0f}초)", flush=True)
    CN = pd.DataFrame(CN)
    centers = dict(macro_A=0.5, macro_C=0.5, diff_C_A=0.0, rho_cosCoef_fixedA=0.0, rho_cosCoef_fixedC=0.0, rho_cosTrain_fixedA=0.0,
                   n_cos_train_test_neg=float(CN.n_cos_train_test_neg.mean()), mean_cos_train_test=0.0, rho_cosTrain_proj=0.0,
                   macro_proj=0.5, mean_abs_effect=None, feat_spread=None, feat_absdev=None)
    out.mkdir(parents=True)
    (out / "figures").mkdir()
    VT.to_csv(out / "validity.csv", index=False, encoding="utf-8")
    PN.to_csv(out / "patient_null_summary.csv", index=False, encoding="utf-8")
    pd.DataFrame([dict(patient=p, target=t, shift=int(S[p]["K"][i]), auroc=float(v[i])) for (p, t), v in dist.items() for i in range(len(v))]) \
        .to_csv(out / "patient_null_dist.csv.gz", index=False, encoding="utf-8")
    CN.to_csv(out / "cohort_null.csv", index=False, encoding="utf-8")
    pd.DataFrame([OBS]).to_csv(out / "cohort_observed.csv", index=False, encoding="utf-8")
    pd.DataFrame(checks).to_csv(out / "checks.csv", index=False, encoding="utf-8")
    figs = figures(out / "figures", PN, CN, OBS)
    code_sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).resolve().parents[1].rglob("model_*.py"))}
    info = dict(tag=args.tag, horizon=H, n_draw=args.n_draw, seed=SEED, shift_rule="[n//10, n - n//10] 인덱스 원형 이동", centers=centers,
                inputs=dict(coef=str((DIAG_DIR / "fold_coef.csv").relative_to(REPO_ROOT)), main=str((MAIN_DIR / "patient.csv").relative_to(REPO_ROOT))),
                checks=checks, checks_pass=sum(c["ok"] for c in checks), checks_total=len(checks), seconds=round(time.time() - t0, 1), code_sha256=code_sha)
    write_report(out, info, VT, PN, CN, OBS, RC, figs)
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"완료: 검사 {info['checks_pass']}/{info['checks_total']}, {info['seconds']}초 -> {out}")


# ============================================================ selftest
def selftest():
    """합성 자료로 계산 도구 확인. 출력: 없음(실패 시 종료 코드 1)."""
    res = []

    def ok(name, cond):
        res.append(bool(cond))
        print(("[OK] " if cond else "[실패] ") + name)

    rng = np.random.default_rng(1)
    n = 200
    y = np.zeros(n, int)
    y[[20, 21, 22, 90, 91, 150]] = 1
    s = rng.normal(size=n)
    s[[50, 51]] = s[52]                                  # 동점 포함
    pos = np.flatnonzero(y)
    K = allowed_shifts(n)
    ok("allowed_shifts: [20, 180]", K[0] == 20 and K[-1] == 180)
    idx = shifted_pos(pos, K, n)
    a = auroc_from_ranks(rankdata(s), idx, len(pos), n - len(pos))
    ref = [roc_auc_score(np.roll(y, k), s) for k in K]
    ok("순위 AUROC = sklearn(원형 이동, 동점 포함)", np.allclose(a, ref, atol=1e-12))
    ok("이동마다 양성 수 보존", all(np.roll(y, k).sum() == len(pos) for k in K))
    X = rng.normal(size=(n, 3))
    sp = X[idx[5]].sum(0)
    e = effect_from_sums(sp, X.sum(0), len(pos), n - len(pos), X.std(0, ddof=1))
    yk = np.roll(y, K[5])
    e2 = (X[yk == 1].mean(0) - X[yk == 0].mean(0)) / X.std(0, ddof=1)
    ok("합으로 만든 효과 = 직접 계산", np.allclose(e, e2))
    ok("two_sided_p: 관찰이 극단이면 작음", two_sided_p(np.full(99, 0.5), 0.9) == 0.01)
    # 계수 복원: 순위 = LR 확률 순위
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Xtr, ytr = rng.normal(size=(300, 3)), rng.integers(0, 2, 300)
    m = make_pipeline(StandardScaler(), LogisticRegression()).fit(Xtr, ytr)
    sc = X @ (m[-1].coef_[0] / Xtr.std(0))
    ok("계수/학습 SD 점수 순위 = LR 확률 순위", np.array_equal(np.argsort(sc), np.argsort(m.predict_proba(X)[:, 1])))
    if not all(res):
        sys.exit(1)
    print("selftest: 모두 통과")


def main():
    ap = argparse.ArgumentParser(description="v2 환자 내 라벨 원형 이동 null(H30, 재학습 없음)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--n-draw", type=int, default=2000)
    a = ap.parse_args()
    selftest() if a.cmd == "selftest" else run(a)


if __name__ == "__main__":
    main()
