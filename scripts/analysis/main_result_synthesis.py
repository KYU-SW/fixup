# 본실험(층 A, 60조합 x 외부 LOSO 10폴드) 결과 검증·종합 분석(2026-11-29 CJ 요청, v118). 읽기 전용.
#
# 원칙
# - 입력 = 공식 정식 집계(results/v2/model_nested_main_A_20261127/, 17:52)와 v117 읽기 전용 재집계(main_result_analysis_20261129_a:
#   창 단위 혼동 행렬·선행 시간, 정식 집계와 일치 검사 7/7). 새 학습·임계값·지표 정의 없음.
# - 순위·가중치를 만들지 않는다. 사전 지정 주 비교(H30 고정 LR M1 - M0)와 탐색 비교를 나눈다.
#   구간이 있는 비교는 공식 산출물에 있는 것만(환자 부트스트랩 95%, M1-M0·M2-M1 짝 차이). 그 밖 차이는 점추정 기술값으로만 쓴다.
# - 환자 10명 상관(Spearman)은 기술 통계이며 검정하지 않는다.
# - 기존 결과로 답할 수 없는 항목은 '산출 불가'로 따로 적는다.
# 사용법: .venv\Scripts\python.exe -B scripts/analysis/main_result_synthesis.py [--tag 20261129_a]
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
MAIN = REPO / "results" / "v2" / "model_nested_main_A_20261127"
V117 = REPO / "results" / "v2" / "main_result_analysis_20261129_a"
MODELS = ["lr_fixed", "lr_tuned", "rf", "xgb", "lgbm"]
ML = dict(lr_fixed="고정 LR", lr_tuned="튜닝 LR", rf="RF", xgb="XGBoost", lgbm="LightGBM")
SETS = ["M0", "M1", "M2"]
NF = dict(M0=5, M1=71, M2=82)
HS = [15, 30, 45, 60]
NOT_EVAL = "평가 불가"


def sha_folder(root):
    """폴더 안 모든 파일 sha256. 출력: dict."""
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


def spearman(x, y):
    """순위 상관(동순위 평균 순위). 출력: float(값이 부족하면 NaN)."""
    x, y = pd.Series(x, dtype=float), pd.Series(y, dtype=float)
    ok = x.notna() & y.notna()
    if ok.sum() < 3 or x[ok].nunique() < 2 or y[ok].nunique() < 2:
        return np.nan
    return float(np.corrcoef(x[ok].rank(), y[ok].rank())[0, 1])


def load():
    """공식 집계와 v117 재집계 읽기. 출력: dict."""
    d = dict(S=pd.read_csv(MAIN / "summary.csv"), PT=pd.read_csv(MAIN / "patient.csv"), PR=pd.read_csv(MAIN / "paired.csv"),
             PRIM=pd.read_csv(MAIN / "primary.csv"), F=pd.read_csv(MAIN / "folds.csv"),
             W=pd.read_csv(V117 / "window_metrics.csv"), L=pd.read_csv(V117 / "lead_time.csv"))
    return d


def verify(d):
    """공식 결과 재확인과 v117 보고 수치 대조. 출력: DataFrame(검사, 기대, 실제, ok)."""
    S, F, PR, PT = d["S"], d["F"], d["PR"], d["PT"]
    rows = []

    def add(name, expect, actual, ok):
        rows.append(dict(check=name, expect=str(expect), actual=str(actual), ok=bool(ok)))
    n_fold = len(F)
    combos = F.groupby(["model"]).size()
    add("folds.csv 외부 폴드 행 수", 600, n_fold, n_fold == 600)
    add("폴드 행 모델별 120개", "5 x 120", combos.to_dict(), (combos == 120).all() and len(combos) == 5)
    add("폴드 평가 환자 10명 x 60조합", "각 환자 60", F.fold.value_counts().to_dict(), (F.fold.value_counts() == 60).all() and F.fold.nunique() == 10)
    add("summary 행 = 60조합 x 평가 대상 2", 120, len(S), len(S) == 120)
    add("모든 조합 완료(n_folds_done = 10)", "120/120", int((S.n_folds_done == 10).sum()), (S.n_folds_done == 10).all() and S.complete.all())
    add("tune_status: lr_fixed = fixed, 나머지 = tuned", "fixed/tuned",
        S.groupby("model").tune_status.unique().apply(list).to_dict(),
        all(set(v) == ({"fixed"} if m == "lr_fixed" else {"tuned"}) for m, v in S.groupby("model").tune_status.unique().items()))
    add("부트스트랩 유효 반복(환자 평균) 전부 1000", 1000, sorted(S.macro_auroc_boot_ok.unique().tolist()), (S.macro_auroc_boot_ok == 1000).all())
    add("환자표 1,200행 = 60조합 x 2 x 10명", 1200, len(PT), len(PT) == 1200)
    m = S[S.eval_set == "main"]
    add("주 평가 사건 수(지평별, 조합 사이 같음)", "15:79 30:95 45:103 60:105",
        m.groupby("horizon").ev_R30_events.unique().apply(list).to_dict(),
        m.groupby("horizon").ev_R30_events.nunique().eq(1).all() and m.groupby("horizon").ev_R30_events.first().astype(int).to_dict() == {15: 79, 30: 95, 45: 103, 60: 105})
    # 짝 차이 개수(v117 채팅 보고 '15개' 정정 대상)
    q = PR[(PR.eval_set == "main") & (PR.metric == "macro_auroc")]
    a = q[(q.a == "M1") & (q.b == "M0")]
    b = q[(q.a == "M2") & (q.b == "M1")]
    add("M1 - M0 점추정 > 0 개수(정정: 채팅 '15개' -> 18개)", 18, int((a["diff"] > 0).sum()), int((a["diff"] > 0).sum()) == 18)
    add("M1 - M0 점추정 < 0 = RF H15·H60", "rf 15, rf 60", a[a["diff"] < 0][["model", "horizon"]].values.tolist(),
        a[a["diff"] < 0][["model", "horizon"]].values.tolist() == [["rf", 15], ["rf", 60]] or sorted(map(tuple, a[a["diff"] < 0][["model", "horizon"]].values.tolist())) == [("rf", 15), ("rf", 60)])
    add("M1 - M0 하한 > 0 = 5개(report 4-3)", 5, int((a.lo > 0).sum()), int((a.lo > 0).sum()) == 5)
    add("M2 - M1 하한 > 0 = 0, 상한 < 0 = 2(report 4-3)", "0, 2", f"{int((b.lo > 0).sum())}, {int((b.hi < 0).sum())}", (b.lo > 0).sum() == 0 and (b.hi < 0).sum() == 2)
    p = d["PRIM"].iloc[0]
    add("주 비교 +0.065 [-0.005, 0.139]", "+0.065 [-0.005, 0.139]", f"{p['diff']:+.3f} [{p.lo:.3f}, {p.hi:.3f}]",
        round(p["diff"], 3) == 0.065 and round(p.lo, 3) == -0.005 and round(p.hi, 3) == 0.139)
    add("환자 평균 AUROC 범위 0.432~0.560", "0.432~0.560", f"{m.macro_auroc.min():.3f}~{m.macro_auroc.max():.3f}",
        f"{m.macro_auroc.min():.3f}" == "0.432" and f"{m.macro_auroc.max():.3f}" == "0.560")
    lo5 = m[m.macro_auroc_lo > 0.5][["horizon", "set", "model"]].values.tolist()
    add("하한 > 0.5 조합 3개", "H15 M1 xgb, H60 M1 lgbm, H60 M2 lgbm", lo5,
        sorted(map(tuple, lo5)) == sorted([(15, "M1", "xgb"), (60, "M1", "lgbm"), (60, "M2", "lgbm")]))
    hi5 = m[m.macro_auroc_hi < 0.5][["horizon", "set", "model"]].values.tolist()
    add("상한 < 0.5 조합 3개", "H45 M2 lr_tuned, H60 M0 lr_fixed, H60 M0 lr_tuned", hi5, len(hi5) == 3)
    add("사건 탐지율 범위 0.101~0.429", "0.101~0.429", f"{m.ev_R30_det_rate.min():.3f}~{m.ev_R30_det_rate.max():.3f}",
        f"{m.ev_R30_det_rate.min():.3f}" == "0.101" and f"{m.ev_R30_det_rate.max():.3f}" == "0.429")
    add("시간당 오경보 범위 0.45~0.84", "0.45~0.84", f"{m.ev_R30_fa_per_h.min():.2f}~{m.ev_R30_fa_per_h.max():.2f}",
        f"{m.ev_R30_fa_per_h.min():.2f}" == "0.45" and f"{m.ev_R30_fa_per_h.max():.2f}" == "0.84")
    add("경보 PPV 범위 0.007~0.041", "0.007~0.041", f"{m.ev_R30_ppv.min():.3f}~{m.ev_R30_ppv.max():.3f}",
        f"{m.ev_R30_ppv.min():.3f}" == "0.007" and f"{m.ev_R30_ppv.max():.3f}" == "0.041")
    W = d["W"][d["W"].eval_set == "main"]
    add("창 재현율 범위 0.033~0.159", "0.033~0.159", f"{W.recall.min():.3f}~{W.recall.max():.3f}",
        f"{W.recall.min():.3f}" == "0.033" and f"{W.recall.max():.3f}" == "0.159")
    add("1 - 특이도 범위 0.07~0.13", "0.07~0.13", f"{1 - m.test_spec.max():.3f}~{1 - m.test_spec.min():.3f}",
        round(1 - m.test_spec.max(), 2) == 0.07 and round(1 - m.test_spec.min(), 2) == 0.13)
    mm = m.groupby("model").macro_auroc.mean().round(3).to_dict()
    add("모델 평균(report 4-5)", "lr_fixed .486 lr_tuned .479 rf .514 xgb .530 lgbm .528", mm,
        mm == {"lgbm": 0.528, "lr_fixed": 0.486, "lr_tuned": 0.479, "rf": 0.514, "xgb": 0.53})
    sm = m.groupby("set").macro_auroc.mean().round(3).to_dict()
    add("집합 평균 M0 .484 M1 .522 M2 .517", "0.484 0.522 0.517", sm, sm == {"M0": 0.484, "M1": 0.522, "M2": 0.517})
    hm = m.groupby("horizon").macro_auroc.mean().round(3).to_dict()
    add("지평 평균 .518 .508 .501 .503", "0.518 0.508 0.501 0.503", hm, hm == {15: 0.518, 30: 0.508, 45: 0.501, 60: 0.503})
    x = m.pivot_table(index=["horizon", "set"], columns="model", values="macro_auroc")
    dd = (x.lr_tuned - x.lr_fixed)
    add("튜닝 LR - 고정 LR 중앙값 -0.002(범위 -0.035~+0.003)", "-0.002, -0.035~+0.003",
        f"{dd.median():+.4f}, {dd.min():+.3f}~{dd.max():+.3f}", round(dd.median(), 3) in (-0.002, -0.003) and round(dd.min(), 3) == -0.035 and round(dd.max(), 3) == 0.003)
    return pd.DataFrame(rows)


def long_table(d):
    """60조합 x 평가 대상 2 지표 표(공식 + 재집계 결합). 출력: DataFrame."""
    S, W, L = d["S"], d["W"], d["L"]
    T = S.merge(W[["horizon", "set", "model", "eval_set", "tp", "fp", "tn", "fn", "accuracy", "precision", "recall", "specificity", "f1"]],
                on=["horizon", "set", "model", "eval_set"])
    L30 = L[L.refract == 30][["horizon", "set", "model", "lead_median", "lead_q1", "lead_q3"]]
    T = T.merge(L30, on=["horizon", "set", "model"], how="left")
    T.loc[T.eval_set != "main", ["lead_median", "lead_q1", "lead_q3"]] = np.nan
    T["alarm_rate_neg"] = 1 - T.test_spec
    T["pos_per_event"] = T.n_pos / T.n_events
    T["det_over_recall"] = T.ev_R30_det_rate / T.recall
    T["ppv_over_prev"] = T.ev_R30_ppv / T.prevalence
    return T


def patient_matrix(PT, ev="main"):
    """환자 x 조합 AUROC 행렬(평가 불가 NaN). 출력: (행렬, 상태 행렬, 사건 수 행렬)."""
    g = PT[PT.eval_set == ev].copy()
    g["combo"] = "H" + g.horizon.astype(str) + "_" + g["set"] + "_" + g.model
    g.loc[g.status == NOT_EVAL, "auroc"] = np.nan
    A = g.pivot(index="patient", columns="combo", values="auroc")
    St = g.pivot(index="patient", columns="combo", values="status")
    E = g.pivot(index="patient", columns="combo", values="n_events")
    order = [f"H{H}_{st}_{m}" for H in HS for st in SETS for m in MODELS]
    return A[order], St[order], E[order]


def figures(out, T, d, A):
    """그림 7개. 출력: 파일 이름 목록."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    COL = dict(lr_fixed="#4C6A92", lr_tuned="#8FA9C8", rf="#6B8E23", xgb="#C0392B", lgbm="#E08E2B")
    MK = dict(lr_fixed="o", lr_tuned="s", rf="^", xgb="D", lgbm="v")
    names = []
    m = T[T.eval_set == "main"]
    b = T[T.eval_set == "applyB"]

    # 1 지평별 환자 평균 AUROC(집합별 패널, 모델별 선, 95% 구간)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True, constrained_layout=True)
    for ax, st in zip(axs, SETS):
        for k, md in enumerate(MODELS):
            g = m[(m.set == st) & (m.model == md)].sort_values("horizon")
            x = np.array(HS) + (k - 2) * 1.0
            ax.errorbar(x, g.macro_auroc, yerr=[g.macro_auroc - g.macro_auroc_lo, g.macro_auroc_hi - g.macro_auroc], fmt=MK[md] + "-",
                        color=COL[md], capsize=2, lw=1.2, ms=5, label=ML[md])
        ax.axhline(0.5, color="#888", ls="--", lw=1)
        ax.set_xticks(HS, [f"H{h}" for h in HS])
        ax.set_title(f"{st}({NF[st]}개): 환자 평균 AUROC [95%]")
    axs[0].set_ylabel("환자 평균 AUROC")
    axs[2].legend(fontsize=8, loc="upper right")
    fig.savefig(out / "fig1_macro_by_horizon.png", dpi=130)
    plt.close(fig)
    names.append("fig1_macro_by_horizon.png")

    # 2 층 A vs 층 B 히트맵(환자 평균 AUROC, 고정 색 범위)
    fig, axs = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for r, (ev, lab) in enumerate((("main", "층 A(주 평가)"), ("applyB", "층 B 적용(보조)"))):
        for c, st in enumerate(SETS):
            g = T[(T.eval_set == ev) & (T.set == st)]
            Z = np.array([[float(g[(g.model == md) & (g.horizon == H)].macro_auroc.iloc[0]) for H in HS] for md in MODELS])
            ax = axs[r, c]
            im = ax.imshow(Z, cmap="RdBu_r", vmin=0.35, vmax=0.65)
            for i in range(5):
                for j in range(4):
                    ax.text(j, i, f"{Z[i, j]:.3f}", ha="center", va="center", fontsize=8)
            ax.set_xticks(range(4), [f"H{h}" for h in HS])
            ax.set_yticks(range(5), [ML[x] for x in MODELS])
            ax.set_title(f"{lab} {st}")
    fig.colorbar(im, ax=axs, shrink=0.6, label="환자 평균 AUROC (0.5 = 무작위, 고정 범위 0.35~0.65)")
    fig.savefig(out / "fig2_heatmap_tierA_tierB.png", dpi=130)
    plt.close(fig)
    names.append("fig2_heatmap_tierA_tierB.png")

    # 3 짝 차이 숲 그림(M1-M0, M2-M1)
    PR = d["PR"]
    q = PR[(PR.eval_set == "main") & (PR.metric == "macro_auroc")]
    fig, axs = plt.subplots(1, 2, figsize=(13, 6), sharey=True, constrained_layout=True)
    for ax, (a_, b_) in zip(axs, (("M1", "M0"), ("M2", "M1"))):
        labels = []
        for i, (H, md) in enumerate([(H, md) for H in HS for md in MODELS]):
            r = q[(q.a == a_) & (q.b == b_) & (q.horizon == H) & (q.model == md)].iloc[0]
            c = "#0A736D" if r.lo > 0 else ("#B03A2E" if r.hi < 0 else "#555")
            ax.errorbar(r["diff"], i, xerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt="o", color=c, capsize=2, ms=4)
            labels.append(f"H{H} {ML[md]}" + (" (주 비교)" if (a_, b_, H, md) == ("M1", "M0", 30, "lr_fixed") else ""))
        ax.axvline(0, color="#888", ls="--", lw=1)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"{a_} - {b_} 환자 평균 AUROC 차이 [짝 부트스트랩 95%]")
    fig.savefig(out / "fig3_feature_expansion_forest.png", dpi=130)
    plt.close(fig)
    names.append("fig3_feature_expansion_forest.png")

    # 4 환자 x 조합 AUROC
    fig, ax = plt.subplots(figsize=(16, 4.8), constrained_layout=True)
    im = ax.imshow(A.to_numpy(float), cmap="RdBu_r", vmin=0.2, vmax=0.8, aspect="auto")
    ax.set_yticks(range(len(A.index)), A.index)
    ax.set_xticks(range(len(A.columns)), [c.replace("_", " ") for c in A.columns], rotation=90, fontsize=6)
    for k in range(1, 4):
        ax.axvline(k * 15 - 0.5, color="black", lw=1.2)
    ax.set_title("환자별 AUROC(층 A, 60조합; 회색 = 평가 불가, 지평 경계 = 굵은 선)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="환자 AUROC")
    fig.savefig(out / "fig4_patient_by_combo.png", dpi=130)
    plt.close(fig)
    names.append("fig4_patient_by_combo.png")

    # 5 환자 사건 수 vs 환자 AUROC(지평별, 60조합 평균)
    PT = d["PT"]
    g = PT[(PT.eval_set == "main") & (PT.status != NOT_EVAL)]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4), sharey=True, constrained_layout=True)
    for ax, H in zip(axs, HS):
        h = g[g.horizon == H].groupby("patient").agg(ev=("n_events", "first"), au=("auroc", "mean"), lo=("auroc", "min"), hi=("auroc", "max"))
        ax.errorbar(h.ev, h.au, yerr=[h.au - h.lo, h.hi - h.au], fmt="o", color="#0A736D", capsize=2)
        for p, r in h.iterrows():
            ax.text(r.ev + 0.3, r.au, p, fontsize=7)
        ax.axhline(0.5, color="#888", ls="--", lw=1)
        ax.set_xlabel("환자 사건 수")
        ax.set_title(f"H{H}: 15조합 평균(막대 = 최소~최대)")
    axs[0].set_ylabel("환자 AUROC")
    fig.savefig(out / "fig5_events_vs_patient_auroc.png", dpi=130)
    plt.close(fig)
    names.append("fig5_events_vs_patient_auroc.png")

    # 6 사건 단위 지표 vs 지평(60조합)
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), constrained_layout=True)
    for md in MODELS:
        for st, ls in zip(SETS, ("-", "--", ":")):
            g = m[(m.model == md) & (m.set == st)].sort_values("horizon")
            axs[0].plot(g.horizon, g.ev_R30_det_rate, ls, marker=MK[md], color=COL[md], ms=4, lw=1)
            axs[1].plot(g.horizon, g.recall, ls, marker=MK[md], color=COL[md], ms=4, lw=1)
            axs[2].plot(g.horizon, g.ev_R30_ppv, ls, marker=MK[md], color=COL[md], ms=4, lw=1)
            axs[3].plot(g.horizon, g.lead_median, ls, marker=MK[md], color=COL[md], ms=4, lw=1)
    prev = m.groupby("horizon").prevalence.first()
    axs[2].plot(prev.index, prev.values, "k-", lw=2.5, label="양성 창 비율")
    axs[2].legend(fontsize=8)
    axs[3].plot(HS, [h / 2 for h in HS], "k--", lw=1.5, label="지평의 절반")
    axs[3].legend(fontsize=8)
    for ax, t in zip(axs, ("사건 탐지율(불응기 30분)", "창 재현율(Recall)", "경보 PPV", "선행 시간 중앙값(분)")):
        ax.set_xticks(HS, [f"H{h}" for h in HS])
        ax.set_title(t)
    for md in MODELS:
        axs[0].plot([], [], marker=MK[md], color=COL[md], label=ML[md])
    for st, ls in zip(SETS, ("-", "--", ":")):
        axs[0].plot([], [], ls, color="#555", label=st)
    axs[0].legend(fontsize=7, ncol=2)
    fig.savefig(out / "fig6_event_metrics_by_horizon.png", dpi=130)
    plt.close(fig)
    names.append("fig6_event_metrics_by_horizon.png")

    # 7 층 A vs 층 B 산점도
    fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
    mb = m.merge(b, on=["horizon", "set", "model"], suffixes=("_a", "_b"))
    for md in MODELS:
        g = mb[mb.model == md]
        ax.scatter(g.macro_auroc_a, g.macro_auroc_b, marker=MK[md], color=COL[md], label=ML[md], s=40)
    ax.plot([0.35, 0.62], [0.35, 0.62], color="#888", ls="--", lw=1)
    ax.axhline(0.5, color="#ccc", lw=1)
    ax.axvline(0.5, color="#ccc", lw=1)
    ax.set_xlabel("층 A 환자 평균 AUROC")
    ax.set_ylabel("층 B 적용 환자 평균 AUROC")
    ax.set_title("층 A vs 층 B(60조합, 같은 모델)")
    ax.legend(fontsize=8)
    fig.savefig(out / "fig7_tierA_vs_tierB.png", dpi=130)
    plt.close(fig)
    names.append("fig7_tierA_vs_tierB.png")
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="20261129_a")
    args = ap.parse_args()
    out = REPO / "results" / "v2" / f"main_result_synthesis_{args.tag}"
    if out.exists():
        sys.exit(f"[!] 출력 폴더가 이미 있음(덮어쓰지 않음): {out}")
    out.mkdir(parents=True)
    t0 = time.perf_counter()
    h_before = sha_folder(MAIN)
    d = load()
    V = verify(d)
    V.to_csv(out / "verify_checks.csv", index=False)
    T = long_table(d)
    T.to_csv(out / "all_metrics_60x2.csv", index=False)
    A, St, E = patient_matrix(d["PT"], "main")
    A.to_csv(out / "patient_auroc_matrix_tierA.csv")
    AB, _, _ = patient_matrix(d["PT"], "applyB")
    AB.to_csv(out / "patient_auroc_matrix_tierB.csv")
    figs = figures(out, T, d, A)
    h_after = sha_folder(MAIN)
    (out / "run_meta.json").write_text(json.dumps(dict(time=time.strftime("%F %T"), seconds=round(time.perf_counter() - t0, 1),
                                                       verify_ok=int(V.ok.sum()), verify_total=len(V), figures=figs,
                                                       main_files=len(h_before), main_unchanged=h_before == h_after), ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print(V.to_string(index=False))
    print(f"검증 {int(V.ok.sum())}/{len(V)}, 본실험 폴더 {len(h_before)}개 전후 동일 {h_before == h_after}, {round(time.perf_counter() - t0, 1)}초 -> {out}")


if __name__ == "__main__":
    main()
