# 추가 검증 1단계(2026-11-29 CJ 승인 방향, v119 설계): 모델 간·지평 간·M2 - M0 직접 비교. 읽기 전용, 추가 학습 없음.
#
# 방법(design-notes v119에 실행 전 기록)
# - 층 A 주 평가 60조합의 폴드 밖 점수(checkpoint)로 공식 aggregate와 같은 환자 부트스트랩 반복(1,000회, bootstrap_samples.csv)을 만든다.
#   환자 평균 AUROC 반복 = 평가 가능 환자 AUROC의 재표본 평균(summarize_combo와 같은 식), 통합 AUROC 반복 = 재표본 환자 창을 이은 roc_auc_score.
# - 같은 반복 번호끼리 차이 -> 95% 백분위 구간(model_nested.paired_ci), 양측 부트스트랩 p, 묶음 안 Holm·BH.
# - 검증: 점추정 = 공식 summary, 공식 M1-M0·M2-M1 짝 구간 재현(절대 허용 1e-12, rtol 0; v121), 부트스트랩 출처·환자 순서 동일, 본실험 폴더 해시 전후 동일.
# 사용법: .venv\Scripts\python.exe -B scripts/analysis/main_result_compare.py [--tag 20261129_a]
import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import model_nested as MN  # noqa: E402

MAIN = REPO / "results" / "v2" / "model_nested_main_A_20261127"
MODELS = ["lr_fixed", "lr_tuned", "rf", "xgb", "lgbm"]
ML = dict(lr_fixed="고정 LR", lr_tuned="튜닝 LR", rf="RF", xgb="XGBoost", lgbm="LightGBM")
SETS = ["M0", "M1", "M2"]
HS = [15, 30, 45, 60]
METRICS = ("macro_auroc", "auroc")


def sha_folder(root):
    """폴더 안 모든 파일 sha256. 출력: dict."""
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


def combo_reps(D, results, tids):
    """조합 하나(주 평가)의 점추정과 부트스트랩 반복. 출력: dict(점추정, 반복, 환자 순서, 출처)."""
    ix = np.concatenate([np.asarray(results[t]["idx_te"]) for t in tids])
    s = np.concatenate([np.asarray(results[t]["s_te"], float) for t in tids])
    Dv = D.iloc[ix].reset_index(drop=True)
    PT = MN.patient_rows(Dv, s)
    pats = list(PT.patient)
    boot, src = MN.boot_index(pats, "A")
    y = Dv.y.to_numpy(int)
    P = Dv.patient.to_numpy()
    ev_ok = PT[PT.status != MN.MR.STATUS_NOT_EVAL]
    point = dict(macro_auroc=float(ev_ok.auroc.mean()), auroc=float(roc_auc_score(y, s)))
    pa = dict(zip(PT.patient, np.where(PT.status != MN.MR.STATUS_NOT_EVAL, PT.auroc, np.nan)))
    by = {p: (y[P == p], s[P == p]) for p in pats}
    mac, poo = np.full(len(boot), np.nan), np.full(len(boot), np.nan)
    for b, idx in enumerate(boot):
        sel = [pats[i] for i in idx]
        mv = [pa[p] for p in sel if np.isfinite(pa[p])]
        mac[b] = np.mean(mv) if mv else np.nan
        yy = np.concatenate([by[p][0] for p in sel])
        ss = np.concatenate([by[p][1] for p in sel])
        poo[b] = roc_auc_score(yy, ss) if yy.min() != yy.max() else np.nan
    return dict(point=point, reps=dict(macro_auroc=mac, auroc=poo), pats=pats, src=src)


def boot_p(d):
    """양측 부트스트랩 p(+1 보정). 출력: float."""
    d = np.asarray(d)[np.isfinite(d)]
    n = len(d)
    lo, hi = (np.sum(d <= 0) + 1) / (n + 1), (np.sum(d >= 0) + 1) / (n + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def holm(p):
    """Holm 조정 p. 출력: 배열."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    k = len(p)
    adj = np.empty(k)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (k - r) * p[i]))
        adj[i] = run
    return adj


def bh(p):
    """Benjamini-Hochberg 조정 p. 출력: 배열."""
    p = np.asarray(p, float)
    k = len(p)
    o = np.argsort(p)
    adj = np.empty(k)
    run = 1.0
    for r in range(k - 1, -1, -1):
        i = o[r]
        run = min(run, p[i] * k / (r + 1))
        adj[i] = run
    return adj


def pair_row(fam, label, a_key, b_key, R, metric):
    """비교 한 행. a_key·b_key = 조합 키. 출력: dict."""
    ra, rb = R[a_key], R[b_key]
    d = ra["reps"][metric] - rb["reps"][metric]
    lo, hi, n = MN.paired_ci(ra["reps"][metric], rb["reps"][metric])
    return dict(family=fam, label=label, metric=metric, a=a_key, b=b_key, diff=ra["point"][metric] - rb["point"][metric], lo=lo, hi=hi, boot_ok=n, p=boot_p(d))


def mean_rows(fam, groups, R, metric):
    """칸 평균 대비(반복마다 칸 평균 -> 차이). groups = {이름: [조합 키]}. 출력: 행 목록."""
    rows = []
    for ga, gb in itertools.combinations(list(groups), 2):
        pa = np.mean([R[k]["point"][metric] for k in groups[ga]])
        pb = np.mean([R[k]["point"][metric] for k in groups[gb]])
        ra = np.nanmean(np.vstack([R[k]["reps"][metric] for k in groups[ga]]), axis=0)
        rb = np.nanmean(np.vstack([R[k]["reps"][metric] for k in groups[gb]]), axis=0)
        lo, hi, n = MN.paired_ci(ra, rb)
        rows.append(dict(family=fam, label=f"{ga} - {gb}", metric=metric, a=ga, b=gb, diff=pa - pb, lo=lo, hi=hi, boot_ok=n, p=boot_p(ra - rb)))
    return rows


def classify(r):
    """사전 고정 해석 규칙. 출력: 문자열."""
    if r.holm < 0.05:
        return "다중 비교 후에도 0을 벗어남"
    if r.lo > 0 or r.hi < 0:
        return "탐색적 신호(원 95% 구간만 0 밖)"
    return "차이 확인 안 됨"


def figures(out, C):
    """그림 2개. 출력: 파일 이름 목록."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    names = []
    fa = C[(C.family == "FA")]
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True, constrained_layout=True)
    for ax, mt in zip(axs, METRICS):
        g = fa[fa.metric == mt].reset_index(drop=True)
        for i, r in g.iterrows():
            c = "#0A736D" if r.holm < 0.05 else ("#B5651D" if (r.lo > 0 or r.hi < 0) else "#555")
            ax.errorbar(r["diff"], i, xerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt="o", color=c, capsize=3)
        ax.axvline(0, color="#888", ls="--", lw=1)
        ax.set_yticks(range(len(g)), g.label)
        ax.invert_yaxis()
        ax.set_title(f"칸 평균 대비 [95% 짝 부트스트랩] - {'환자 평균' if mt == 'macro_auroc' else '통합'} AUROC")
    axs[0].text(0.01, -0.08, "청록 = Holm 통과, 주황 = 원 구간만 0 밖, 회색 = 차이 확인 안 됨", transform=axs[0].transAxes, fontsize=8)
    fig.savefig(out / "fig_aggregate_contrasts.png", dpi=130)
    plt.close(fig)
    names.append("fig_aggregate_contrasts.png")
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    for ax, fam, title in zip(axs, ("FM", "FH", "FS"), ("모델 간(같은 지평·집합)", "지평 간(같은 모델·집합)", "집합 간(같은 모델·지평)")):
        g = C[(C.family == fam) & (C.metric == "macro_auroc")].sort_values("diff").reset_index(drop=True)
        col = ["#0A736D" if r.holm < 0.05 else ("#B5651D" if (r.lo > 0 or r.hi < 0) else "#9aa3ad") for r in g.itertuples()]
        ax.vlines(range(len(g)), g.lo, g.hi, color=col, lw=1)
        ax.scatter(range(len(g)), g["diff"], color=col, s=8)
        ax.axhline(0, color="#333", lw=0.8)
        ax.set_title(f"{title}: {len(g)}개, 원 구간 0 밖 {int(((g.lo > 0) | (g.hi < 0)).sum())}, Holm {int((g.holm < 0.05).sum())}")
        ax.set_xlabel("비교(차이 순 정렬)")
    axs[0].set_ylabel("환자 평균 AUROC 차이 [95%]")
    fig.savefig(out / "fig_pair_families.png", dpi=130)
    plt.close(fig)
    names.append("fig_pair_families.png")
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="20261129_a")
    args = ap.parse_args()
    out = REPO / "results" / "v2" / f"main_result_compare_{args.tag}"
    if out.exists():
        sys.exit(f"[!] 출력 폴더가 이미 있음(덮어쓰지 않음): {out}")
    out.mkdir(parents=True)
    t0 = time.perf_counter()
    h_before = sha_folder(MAIN)
    info = json.loads((MAIN / "run_info.json").read_text(encoding="utf-8"))
    a = argparse.Namespace(**info["args"])
    D_by, _, sets, fp_by = MN.prepare(a.analysis, a.horizons, a.sets)
    _, by_combo, hashes = MN.make_tasks(D_by, sets, fp_by, a.analysis, a.horizons, a.models, a.folds, MAIN, info["n_trials"])
    results = MN.collect_done(MAIN, hashes)
    R = {}
    for (an, H, st, md), tids in sorted(by_combo.items()):
        R[(H, st, md)] = combo_reps(D_by[(an, H)], results, tids)
    print(f"반복 계산 {len(R)}조합, {time.perf_counter() - t0:.0f}초")
    S = pd.read_csv(MAIN / "summary.csv")
    S = S[S.eval_set == "main"]
    PRo = pd.read_csv(MAIN / "paired.csv")
    PRo = PRo[PRo.eval_set == "main"]
    checks = []
    bad = []
    for (H, st, md), r in R.items():
        s = S[(S.horizon == H) & (S.set == st) & (S.model == md)].iloc[0]
        for mt in METRICS:
            if abs(r["point"][mt] - s[mt]) > 1e-12:
                bad.append((H, st, md, mt))
    checks.append(("점추정 = 공식 summary(60조합 x 2지표, 차이 <= 1e-12)", not bad, str(bad[:3])))
    srcs = {r["src"] for r in R.values()}
    patsets = {tuple(r["pats"]) for r in R.values()}
    checks.append(("부트스트랩 출처 = baseline 표본, 환자 순서 60조합 같음", srcs == {"baseline_bootstrap_samples"} and len(patsets) == 1, f"{srcs}, 순서 {len(patsets)}종"))
    # 묶음별 비교
    rows = []
    for mt in METRICS:
        for H in HS:
            for st in SETS:
                for ma, mb in itertools.combinations(MODELS, 2):
                    rows.append(pair_row("FM", f"H{H} {st}: {ML[ma]} - {ML[mb]}", (H, st, ma), (H, st, mb), R, mt))
        for md in MODELS:
            for st in SETS:
                for ha, hb in itertools.combinations(HS, 2):
                    rows.append(pair_row("FH", f"{ML[md]} {st}: H{ha} - H{hb}", (ha, st, md), (hb, st, md), R, mt))
        for md in MODELS:
            for H in HS:
                for sa, sb in (("M1", "M0"), ("M2", "M1"), ("M2", "M0")):
                    rows.append(pair_row("FS", f"{ML[md]} H{H}: {sa} - {sb}", (H, sa, md), (H, sb, md), R, mt))
        rows += mean_rows("FA", {f"{ML[md]} 평균": [(H, st, md) for H in HS for st in SETS] for md in MODELS}, R, mt)
        rows += mean_rows("FA", {f"H{H} 평균": [(H, st, md) for st in SETS for md in MODELS] for H in HS}, R, mt)
        g = {f"{st} 평균": [(H, st, md) for H in HS for md in MODELS] for st in SETS}
        rows += [r for r in mean_rows("FA", g, R, mt)]
    C = pd.DataFrame(rows)
    C["a"], C["b"] = C.a.astype(str), C.b.astype(str)
    C["holm"], C["bh"] = np.nan, np.nan
    for (fam, mt), idx in C.groupby(["family", "metric"]).groups.items():
        C.loc[idx, "holm"] = holm(C.loc[idx, "p"].to_numpy())
        C.loc[idx, "bh"] = bh(C.loc[idx, "p"].to_numpy())
    C["verdict"] = [classify(r) for r in C.itertuples()]
    # 공식 짝 구간 재현(M1-M0, M2-M1). v121(CJ 승인): 수치는 절대 허용 1e-12(rtol=0)로 비교한다.
    # 이유: pandas 기본 CSV 파서는 정확 왕복이 아니라 공식 paired.csv 값이 최대 약 1e-16 다르게 읽힌다(_b 실패 원인, 2026-11-29 확인).
    # 키·행 수·결측은 정확히 따로 확인하고, 기본 파서와 round_trip 파서 각각의 최대 절대 차이를 기록한다.
    PRr = pd.read_csv(MAIN / "paired.csv", float_precision="round_trip")
    PRr = PRr[PRr.eval_set == "main"].reset_index(drop=True)
    PRo = PRo.reset_index(drop=True)
    ATOL = 1e-12
    badp, nmatch, nnan, mx_def, mx_rt = [], 0, 0, 0.0, 0.0
    for i, r in PRo.iterrows():
        # 키 문자열은 파이썬 int로 맞춘다(numpy 정수면 'np.int64(15)'로 바뀌어 행을 못 찾음, _a 실행에서 확인)
        H_ = int(r.horizon)
        g = C[(C.family == "FS") & (C.metric == r.metric) & (C.a == str((H_, r.a, r.model))) & (C.b == str((H_, r.b, r.model)))]
        if len(g) != 1:
            badp.append(("키", H_, r.model, r.a, r.b, r.metric, len(g)))
            continue
        nmatch += 1
        rr = PRr.loc[i]
        vals = [(g[k].iloc[0], r[k], rr[k]) for k in ("diff", "lo", "hi")]
        if any(not np.isfinite(x) for v in vals for x in v) or int(g.boot_ok.iloc[0]) != int(r.boot_ok):
            nnan += 1
            badp.append(("결측/boot_ok", H_, r.model, r.a, r.b, r.metric))
            continue
        d_def = max(abs(a - b) for a, b, _ in vals)
        d_rt = max(abs(a - c) for a, _, c in vals)
        mx_def, mx_rt = max(mx_def, d_def), max(mx_rt, d_rt)
        if d_def > ATOL:
            badp.append(("값", H_, r.model, r.a, r.b, r.metric, d_def))
    keys_same = (PRo[["horizon", "model", "a", "b", "metric"]].astype(str).values == PRr[["horizon", "model", "a", "b", "metric"]].astype(str).values).all()
    ok = not badp and len(PRo) == 80 and nmatch == 80 and nnan == 0 and keys_same
    checks.append((f"공식 짝 구간 재현(M1-M0·M2-M1 x 2지표 = {len(PRo)}행, 키 일치 {nmatch}, 결측 {nnan}, 절대 허용 {ATOL:g}·rtol 0)", ok,
                   f"최대 절대 차이: 기본 파서 {mx_def:.3g}, round_trip 파서 {mx_rt:.3g}; 실패 {badp[:3]}"))
    C.to_csv(out / "compare_pairs.csv", index=False)
    figs = figures(out, C)
    h_after = sha_folder(MAIN)
    checks.append((f"본실험 폴더 {len(h_before)}개 전후 sha256 동일", h_before == h_after, ""))
    K = pd.DataFrame(checks, columns=["check", "ok", "detail"])
    K.to_csv(out / "checks.csv", index=False)
    summ = C.groupby(["family", "metric"]).agg(n=("p", "size"), raw_out=("verdict", lambda v: int((v != "차이 확인 안 됨").sum())),
                                                 holm=("holm", lambda v: int((v < 0.05).sum())), bh=("bh", lambda v: int((v < 0.05).sum())),
                                                 min_p=("p", "min")).reset_index()
    summ.to_csv(out / "family_summary.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps(dict(time=time.strftime("%F %T"), seconds=round(time.perf_counter() - t0, 1), n_boot=MN.N_BOOT,
                                                       figures=figs, checks_ok=int(K.ok.sum()), checks_total=len(K)), ensure_ascii=False, indent=1), encoding="utf-8")
    print(K.to_string(index=False))
    print(summ.to_string(index=False))
    print(f"검사 {int(K.ok.sum())}/{len(K)}, {time.perf_counter() - t0:.0f}초 -> {out}")


if __name__ == "__main__":
    main()
