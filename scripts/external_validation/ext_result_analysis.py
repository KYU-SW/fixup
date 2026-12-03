# D1NAMO 외부 검증 결과 분석(2026-11-30, v128 설계). 학습 없음: 외부 검증 실행 폴더와 본실험(내부 Nested LOSO) 결과를 읽기만 한다.
#
# 내용:
#   - 60조합 외부 성능(D1NAMO 층 A 주, 층 B 보조): 환자 평균·통합 AUROC(코드 부트스트랩 구간, 환자 평균 구간은 해석 제한 표시),
#     AUPRC·양성 비율·Lift·Brier·창 민감도·특이도, 평가 가능 환자 수, 사건 탐지율·시간당 오경보·PPV·선행 시간(R15·30·60).
#   - 환자별 AUROC(평가 가능 환자만), 모델·지평·집합별 평균.
#   - 내부(본실험) vs 외부: 조합별 차이와 조합 순위 상관(Spearman). 통계 검정 없음(v128 보고 규칙).
#   - 선행 시간은 checkpoint 점수로 event_eval.patient_eval을 다시 돌려 탐지 사건별 값을 모은다(합계는 checkpoint와 대조).
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\external_validation\ext_result_analysis.py --ext model_nested_ext_20261130_a --tag 20261130_a
#   출력: results/v2/ext_result_analysis_<tag>/(ext_combo.csv, ext_patient.csv, int_vs_ext.csv, group_means.csv, lead_events.csv,
#         checks.csv, fig_*.png). 폴더가 있으면 중단(덮어쓰기 없음).

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import event_eval as EE  # noqa: E402
import model_nested as MN  # noqa: E402

RES = REPO / "results" / "v2"
MAIN = RES / "model_nested_main_A_20261127"
MODELS = list(MN.MODELS)
SETS = ["M0", "M1", "M2"]
HS = list(MN.HORIZONS)
ML = dict(lr_fixed="고정 LR", lr_tuned="튜닝 LR", rf="RF", xgb="XGBoost", lgbm="LightGBM")
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def lead_rows(D, idx, s, thr, tag):
    """평가 행(idx)·점수(s)·임계값으로 환자별 사건 평가를 다시 돌려 사건 단위 행과 합계를 만든다. 출력: (사건 행 목록, R -> 합)."""
    Dv = D.iloc[idx].assign(_s=s)
    rows, tot = [], {}
    for R in MN.REFRACT:
        t = dict(n_events=0, n_detected=0, n_fired=0, n_false_alarm=0)
        for p, g in Dv.groupby("patient", sort=True):
            g = g.sort_values("t_ns", kind="mergesort")
            sm, E = EE.patient_eval(g.t_ns.to_numpy("int64"), g.y.to_numpy(int), g.ev_key.to_numpy(object),
                                    g.onset_ns.to_numpy("int64"), g._s.to_numpy(float), thr, R)
            t["n_events"] += sm["n_events_eval"]
            t["n_detected"] += sm["n_detected"]
            t["n_fired"] += sm["n_fired"]
            t["n_false_alarm"] += sm["n_false_alarm"]
            for e in E:
                rows.append(dict(tag, R=R, patient=p, detected=bool(e["detected"]),
                                 lead_min=float(e["lead_min"]) if e["detected"] else np.nan))
        tot[str(R)] = t
    return rows, tot


def ev_cols(r, R):
    """summary 행의 사건 열(R) -> dict."""
    return dict(events=r[f"ev_R{R}_events"], detected=r[f"ev_R{R}_detected"], det_rate=r[f"ev_R{R}_det_rate"],
                fa_per_h=r[f"ev_R{R}_fa_per_h"], ppv=r[f"ev_R{R}_ppv"])


def run(args):
    t0 = time.perf_counter()
    EXT = RES / args.ext
    out = RES / f"ext_result_analysis_{args.tag}"
    if out.exists():
        raise SystemExit(f"[!] 출력 폴더가 이미 있음(덮어쓰기 금지): {out}")
    out.mkdir(parents=True)
    SE = pd.read_csv(EXT / "summary.csv")
    PE = pd.read_csv(EXT / "patient.csv", dtype={"patient": str})
    SI = pd.read_csv(MAIN / "summary.csv")
    PI = pd.read_csv(MAIN / "patient.csv", dtype={"patient": str})
    C = []

    def add(name, ok, detail=""):
        C.append(dict(check=name, ok=bool(ok), detail=str(detail)[:1500]))
        print(f"  [{'OK' if ok else '!'}] {name} {'' if ok else detail}")
    se = SE[SE.eval_set == "main"]
    add("외부 main 60조합 완료", len(se) == 60 and se.complete.all(), len(se))
    # ---------- 선행 시간(외부·내부), 합계 대조
    D_ext, _, _, _ = MN.prepare(["ext"], HS, SETS)
    D_int, _, _, _ = MN.prepare(["A"], HS, SETS)
    LE, bad_sum = [], []
    for H in HS:
        for st in SETS:
            for m in MODELS:
                tid = MN.task_id("ext", H, st, m, "ext")
                _, r = MN.load_ckpt(EXT, tid)
                rows, tot = lead_rows(D_ext[("ext", H)], r["idx_te"], r["s_te"], r["info"]["thr"],
                                      dict(src="외부", H=H, set=st, model=m))
                LE += rows
                for R in tot:
                    if any(tot[R][k] != r["events"][R][k] for k in tot[R]):
                        bad_sum.append(tid)
                for f in sorted(MAIN.glob(f"checkpoints/A_H{H}_{st}_{m}_*.json")):
                    _, ri = MN.load_ckpt(MAIN, f.stem)
                    rows, tot = lead_rows(D_int[("A", H)], ri["idx_te"], ri["s_te"], ri["info"]["thr"],
                                          dict(src="내부", H=H, set=st, model=m))
                    LE += rows
                    for R in tot:
                        if any(tot[R][k] != ri["events"][R][k] for k in tot[R]):
                            bad_sum.append(f.stem)
    LE = pd.DataFrame(LE)
    LE.to_csv(out / "lead_events.csv", index=False, encoding="utf-8")
    add("사건 재계산 합 = checkpoint(외부 60·내부 600, R15·30·60)", not bad_sum, bad_sum[:10])
    lead = LE[LE.detected].groupby(["src", "H", "set", "model", "R"]).lead_min.agg(
        lead_median="median", lead_q1=lambda v: v.quantile(.25), lead_q3=lambda v: v.quantile(.75), n_det="size").reset_index()
    # ---------- 조합 표(외부 main·applyB)
    E = []
    for es in ("main", "applyB"):
        for r in SE[SE.eval_set == es].itertuples():
            r = r._asdict()
            row = dict(eval_set=es, horizon=r["horizon"], set=r["set"], model=r["model"], n_rows=r["n_rows"], n_pos=r["n_pos"],
                       n_neg=r["n_neg"], n_events=r["n_events"], n_patients=r["n_patients"], n_pat_eval=r["n_patients_evaluable"],
                       n_pat_unstable=r["n_patients_unstable"], macro_auroc=r["macro_auroc"], macro_lo=r["macro_auroc_lo"],
                       macro_hi=r["macro_auroc_hi"], auroc=r["auroc"], auroc_lo=r["auroc_lo"], auroc_hi=r["auroc_hi"],
                       auprc=r["auprc"], prevalence=r["prevalence"], lift=r["lift"], brier=r["brier"], test_spec=r["test_spec"],
                       train_spec_oof=r["train_spec_oof_mean"], tune_status=r["tune_status"])
            if es == "main":
                for R in MN.REFRACT:
                    for k, v in ev_cols(r, R).items():
                        row[f"R{R}_{k}"] = v
                    lg = lead[(lead.src == "외부") & (lead.H == r["horizon"]) & (lead.set == r["set"]) & (lead.model == r["model"])
                              & (lead.R == R)]
                    row[f"R{R}_lead_median"] = lg.lead_median.iloc[0] if len(lg) else np.nan
                    row[f"R{R}_lead_q1"] = lg.lead_q1.iloc[0] if len(lg) else np.nan
                    row[f"R{R}_lead_q3"] = lg.lead_q3.iloc[0] if len(lg) else np.nan
            E.append(row)
    E = pd.DataFrame(E)
    # 창 민감도(공식 임계값): 폴드 정보 test_sens_win
    F = pd.read_csv(EXT / "folds.csv")
    E.to_csv(out / "ext_combo.csv", index=False, encoding="utf-8")
    # ---------- 환자별
    pe = PE[PE.eval_set == "main"].copy()
    pe.to_csv(out / "ext_patient.csv", index=False, encoding="utf-8")
    # ---------- 내부 vs 외부
    si = SI[SI.eval_set == "main"]
    IV = []
    for r in E[E.eval_set == "main"].itertuples():
        i = si[(si.horizon == r.horizon) & (si.set == r.set) & (si.model == r.model)].iloc[0]
        row = dict(horizon=r.horizon, set=r.set, model=r.model)
        for k, ki in (("macro_auroc", "macro_auroc"), ("auroc", "auroc"), ("auprc", "auprc"), ("prevalence", "prevalence"),
                      ("lift", "lift"), ("brier", "brier"), ("test_spec", "test_spec")):
            row[f"int_{k}"], row[f"ext_{k}"] = i[ki], getattr(r, k)
            row[f"diff_{k}"] = getattr(r, k) - i[ki]
        row["int_macro_lo"], row["int_macro_hi"] = i.macro_auroc_lo, i.macro_auroc_hi
        row["int_n_pat_eval"], row["ext_n_pat_eval"] = i.n_patients_evaluable, r.n_pat_eval
        for R in MN.REFRACT:
            for k in ("det_rate", "fa_per_h", "ppv", "events"):
                key = {"events": f"ev_R{R}_events"}.get(k, f"ev_R{R}_{k}")
                row[f"int_R{R}_{k}"], row[f"ext_R{R}_{k}"] = i[key], getattr(r, f"R{R}_{k}")
            li = lead[(lead.src == "내부") & (lead.H == r.horizon) & (lead.set == r.set) & (lead.model == r.model) & (lead.R == R)]
            row[f"int_R{R}_lead_median"] = li.lead_median.iloc[0] if len(li) else np.nan
            row[f"ext_R{R}_lead_median"] = getattr(r, f"R{R}_lead_median")
        IV.append(row)
    IV = pd.DataFrame(IV)
    IV.to_csv(out / "int_vs_ext.csv", index=False, encoding="utf-8")
    add("내부 vs 외부 60조합 대응", len(IV) == 60 and IV[["int_auroc", "ext_auroc"]].notna().all().all())
    # ---------- 묶음 평균
    G = []
    for key, order in (("model", MODELS), ("set", SETS), ("horizon", HS)):
        for v in order:
            g = IV[IV[key] == v]
            G.append(dict(group=key, value=v, n=len(g), **{c: g[c].mean() for c in IV.columns if c.startswith(("int_", "ext_", "diff_"))}))
    G.append(dict(group="all", value="all", n=len(IV), **{c: IV[c].mean() for c in IV.columns if c.startswith(("int_", "ext_", "diff_"))}))
    G = pd.DataFrame(G)
    G.to_csv(out / "group_means.csv", index=False, encoding="utf-8")
    rho = dict(macro=spearmanr(IV.int_macro_auroc, IV.ext_macro_auroc)[0], pooled=spearmanr(IV.int_auroc, IV.ext_auroc)[0])
    # ---------- 그림
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.6), constrained_layout=True)
    for ax, (k, lab) in zip(axs, (("macro_auroc", "환자 평균 AUROC"), ("auroc", "통합 AUROC"))):
        for md, mk in zip(MODELS, "osv^D"):
            g = IV[IV.model == md]
            ax.scatter(g[f"int_{k}"], g[f"ext_{k}"], marker=mk, label=ML[md])
        ax.plot([0.3, 0.75], [0.3, 0.75], color="#888", ls="--", lw=1)
        ax.axhline(0.5, color="#ccc", lw=.8)
        ax.axvline(0.5, color="#ccc", lw=.8)
        ax.set_xlabel(f"내부(PhysioCGM Nested LOSO) {lab}")
        ax.set_ylabel(f"외부(D1NAMO) {lab}")
        ax.set_title(f"60조합 {lab}: 내부 vs 외부" + (" (외부 = 평가 가능 2~3명 평균)" if k == "macro_auroc" else ""))
    axs[0].legend(fontsize=8)
    fig.savefig(out / "fig_int_vs_ext_auroc.png", dpi=130)
    plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for ax, st in zip(axs, SETS):
        for md, mk in zip(MODELS, "osv^D"):
            g = IV[(IV.set == st) & (IV.model == md)].sort_values("horizon")
            ax.plot(g.horizon, g.ext_auroc, marker=mk, label=ML[md])
            ax.plot(g.horizon, g.int_auroc, marker=mk, ls=":", alpha=.45, color=ax.lines[-1].get_color())
        ax.axhline(0.5, color="#888", lw=.8)
        ax.set_xticks(HS)
        ax.set_xlabel("예측 지평(분)")
        ax.set_title(f"{st}: 통합 AUROC(실선 외부, 점선 내부)")
    axs[0].set_ylabel("통합 AUROC")
    axs[0].legend(fontsize=8)
    fig.savefig(out / "fig_ext_auroc_by_horizon.png", dpi=130)
    plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    for ax, (k, lab) in zip(axs, (("det_rate", "사건 탐지율"), ("fa_per_h", "시간당 오경보"), ("ppv", "사건 단위 PPV"))):
        for md, mk in zip(MODELS, "osv^D"):
            g = IV[IV.model == md]
            ax.scatter(g[f"int_R30_{k}"], g[f"ext_R30_{k}"], marker=mk, label=ML[md])
        lim = [0, max(IV[f"int_R30_{k}"].max(), IV[f"ext_R30_{k}"].max()) * 1.05]
        ax.plot(lim, lim, color="#888", ls="--", lw=1)
        ax.set_xlabel(f"내부 {lab}")
        ax.set_ylabel(f"외부 {lab}")
        ax.set_title(f"{lab}(불응기 30분)")
    axs[0].legend(fontsize=8)
    fig.savefig(out / "fig_int_vs_ext_events.png", dpi=130)
    plt.close(fig)
    meta = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.perf_counter() - t0, 1), ext=str(EXT.relative_to(REPO)),
                spearman=rho, n_lead_events=len(LE), folds_ext=len(F))
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame(C).to_csv(out / "checks.csv", index=False, encoding="utf-8")
    k = pd.DataFrame(C)
    print(f"검사 {int(k.ok.sum())}/{len(k)}, {meta['seconds']}초 -> {out}")
    return bool(k.ok.all())


def main():
    ap = argparse.ArgumentParser(description="D1NAMO 외부 검증 결과 분석")
    ap.add_argument("--ext", required=True, help="results/v2 아래 외부 검증 실행 폴더 이름")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    sys.exit(0 if run(a) else 1)


if __name__ == "__main__":
    main()
