# 본실험(층 A, 60조합 x 외부 LOSO 10폴드) 결과 분석(2026-11-29 CJ 승인, v117). 읽기 전용 재집계만 한다.
#
# 원칙
# - 공식 연구 결과 = results/v2/model_nested_main_A_20261127/의 정식 집계(summary·patient·paired·primary, 17:52).
#   20:01 예약 집계(_partial)는 쓰지 않는다.
# - 새 학습·새 지표 정의·임계값 재설정 없음. 창 단위 혼동 행렬은 폴드별 기존 임계값(info.thr)으로 나누고(웹 U3와 같은 함수),
#   선행 시간은 event_eval.patient_eval 재실행 결과를 checkpoint 'events'와 대조해 같을 때만 쓴다(웹 v113과 같은 함수).
# - 검산: 정식 집계를 메모리에서 다시 계산(model_nested.aggregate)해 summary·patient·paired·primary와 비교한다(파일은 쓰지 않음).
# - 본실험 폴더 무결성: 실행 전후 모든 파일 sha256이 같아야 한다.
# - 최종 모델·특징 집합·지평은 고르지 않는다. 순위는 탐색 결과로만 쓴다.
# 사용법: .venv\Scripts\python.exe -B scripts/analysis/main_result_analysis.py [--tag 20261129_a] [--no-recheck]
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
sys.path.insert(0, str(REPO / "web"))
import model_nested as MN  # noqa: E402
import perf_curves as PC  # noqa: E402
import perf_data as PF  # noqa: E402

MAIN = REPO / "results" / "v2" / "model_nested_main_A_20261127"
AUX = REPO / "results" / "v2" / "model_nested_primary_H30_lrfixed_20261127"
MODELS = ["lr_fixed", "lr_tuned", "rf", "xgb", "lgbm"]
SETS = ["M0", "M1", "M2"]
HS = [15, 30, 45, 60]
NOT_EVAL = "평가 불가"


def sha_folder(root):
    """폴더 안 모든 파일의 sha256. 출력: dict(상대 경로 -> sha)."""
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def load_official():
    """정식 집계 표 읽기. 출력: dict(S, PT, PR, PRIM)."""
    return dict(S=pd.read_csv(MAIN / "summary.csv"), PT=pd.read_csv(MAIN / "patient.csv"),
                PR=pd.read_csv(MAIN / "paired.csv"), PRIM=pd.read_csv(MAIN / "primary.csv"))


def frame_diff(a, b, keys):
    """두 표의 같은 키 행에서 숫자 열 최대 절대 차이와 문자 열 불일치 수. 출력: dict."""
    a = a.sort_values(keys).reset_index(drop=True)
    b = b.sort_values(keys).reset_index(drop=True)
    if len(a) != len(b) or list(a[keys].astype(str).values.tolist()) != list(b[keys].astype(str).values.tolist()):
        return dict(rows_a=len(a), rows_b=len(b), key_match=False, max_abs=np.nan, text_mismatch=np.nan)
    mx, tm = 0.0, 0
    for c in a.columns:
        if c not in b.columns:
            tm += 1
            continue
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            both_nan = np.isnan(xv) & np.isnan(yv)
            d = np.abs(xv - yv)
            d[both_nan] = 0
            if np.any(np.isnan(d)):
                tm += int(np.isnan(d).sum())
            else:
                mx = max(mx, float(d.max()) if len(d) else 0.0)
        else:
            tm += int((x.fillna("").astype(str) != y.fillna("").astype(str)).sum())
    return dict(rows_a=len(a), rows_b=len(b), key_match=True, max_abs=mx, text_mismatch=tm)


def recheck(D_by, by_combo, results, off):
    """정식 집계를 메모리에서 다시 계산해 비교. 출력: DataFrame(표별 차이)."""
    S, PT, PR, PRIM = MN.aggregate(MAIN, D_by, by_combo, results)
    import io
    rows = []
    for name, new, ref, keys in (("summary", S, off["S"], ["horizon", "set", "model", "eval_set"]),
                                 ("patient", PT, off["PT"], ["horizon", "set", "model", "eval_set", "patient"]),
                                 ("paired", PR, off["PR"], ["horizon", "model", "eval_set", "a", "b", "metric"]),
                                 ("primary", PRIM, off["PRIM"], ["horizon", "model", "eval_set", "a", "b", "metric"])):
        # CSV 왕복으로 공식 파일과 같은 형으로 맞춘 뒤 비교
        new2 = pd.read_csv(io.StringIO(new.to_csv(index=False)))
        rows.append(dict(table=name, **frame_diff(new2, ref, keys)))
    return pd.DataFrame(rows)


def window_metrics(D_by, by_combo, results, S):
    """조합별 창 단위 통합 지표(폴드별 기존 임계값). 공식 AUROC·AUPRC·특이도와 대조. 출력: DataFrame."""
    rows = []
    for (a, H, st, m), tids in sorted(by_combo.items()):
        for ev in ("main", "applyB"):
            o = PC.combo_curves(D_by[(a, H)], results, tids, ev)
            s = S[(S.horizon == H) & (S.set == st) & (S.model == m) & (S.eval_set == ev)].iloc[0]
            c = o["confusion"]
            rows.append(dict(horizon=H, set=st, model=m, eval_set=ev, n=o["n"], n_pos=o["n_pos"], n_neg=o["n_neg"], **c,
                             accuracy=o["accuracy"], precision=o["precision"], recall=o["recall"], specificity=o["specificity"],
                             f1=o["f1"], auroc_re=o["auroc"], auprc_re=o["auprc"],
                             d_auroc=abs(o["auroc"] - s.auroc), d_auprc=abs(o["auprc"] - s.auprc),
                             d_spec=abs(o["specificity"] - s.test_spec) if ev == "main" else np.nan))
    return pd.DataFrame(rows)


def patient_spread(PT):
    """조합별 환자 AUROC 분포(평가 가능 환자만). 출력: DataFrame."""
    rows = []
    for (H, st, m, ev), g in PT.groupby(["horizon", "set", "model", "eval_set"]):
        e = g[g.status != NOT_EVAL]
        v = e.auroc.to_numpy(float)
        ok = e[e.status == "정상"].auroc.to_numpy(float)
        rows.append(dict(horizon=H, set=st, model=m, eval_set=ev, n_eval=len(v), n_unstable=int((e.status == "불안정").sum()),
                         mean=v.mean(), sd=v.std(ddof=1), min=v.min(), max=v.max(), n_above_05=int((v > 0.5).sum()),
                         mean_stable_only=ok.mean() if len(ok) else np.nan, n_stable=len(ok)))
    return pd.DataFrame(rows)


def primary_detail(PT):
    """주 비교(H30 고정 LR M1 - M0, 주 평가) 환자별 변화. 출력: DataFrame."""
    g = PT[(PT.horizon == 30) & (PT.model == "lr_fixed") & (PT.eval_set == "main")]
    a = g[g.set == "M0"].set_index("patient")
    b = g[g.set == "M1"].set_index("patient")
    d = pd.DataFrame(dict(status=a.status, n_events=a.n_events, n_pos=a.n_pos, auroc_M0=a.auroc, auroc_M1=b.auroc))
    d["diff"] = d.auroc_M1 - d.auroc_M0
    return d.reset_index()


def aux_check(off):
    """주 비교 보조 실행(v102)과 정식 집계 비교. 출력: dict."""
    out = {}
    pa = pd.read_csv(AUX / "primary.csv")
    p = off["PRIM"]
    out["primary_same"] = bool(np.allclose(pa[["diff", "lo", "hi"]].to_numpy(float), p[["diff", "lo", "hi"]].to_numpy(float), rtol=0, atol=0))
    sa = pd.read_csv(AUX / "summary.csv")
    rows = []
    for _, r in sa.iterrows():
        s = off["S"][(off["S"].horizon == r.horizon) & (off["S"].set == r.set) & (off["S"].model == r.model) & (off["S"].eval_set == r.eval_set)]
        rows.append(dict(set=r.set, eval_set=r.eval_set, aux=r.macro_auroc, main=float(s.macro_auroc.iloc[0]),
                         same=bool(r.macro_auroc == float(s.macro_auroc.iloc[0]))))
    out["summary_rows"] = rows
    return out


def figures(out, S, PTd, W, L):
    """그림 3개(히트맵, 주 비교 환자별, 사건 탐지 vs 오경보). 출력: 파일 이름 목록."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    names = []
    m = S[S.eval_set == "main"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    for ax, st in zip(axs, SETS):
        g = m[m.set == st]
        Z = np.array([[float(g[(g.model == md) & (g.horizon == H)].macro_auroc.iloc[0]) for H in HS] for md in MODELS])
        lo = np.array([[float(g[(g.model == md) & (g.horizon == H)].macro_auroc_lo.iloc[0]) for H in HS] for md in MODELS])
        hi = np.array([[float(g[(g.model == md) & (g.horizon == H)].macro_auroc_hi.iloc[0]) for H in HS] for md in MODELS])
        im = ax.imshow(Z, cmap="RdBu_r", vmin=0.35, vmax=0.65)
        for i in range(len(MODELS)):
            for j in range(len(HS)):
                ax.text(j, i, f"{Z[i, j]:.3f}\n[{lo[i, j]:.2f}, {hi[i, j]:.2f}]", ha="center", va="center", fontsize=8,
                        fontweight="bold" if lo[i, j] > 0.5 else "normal")
        ax.set_xticks(range(len(HS)), [f"H{h}" for h in HS])
        ax.set_yticks(range(len(MODELS)), MODELS)
        ax.set_title(f"{st}: 환자 평균 AUROC [95% 구간]")
    fig.colorbar(im, ax=axs, shrink=0.8, label="환자 평균 AUROC (0.5 = 무작위, 고정 색 범위 0.35~0.65)")
    fig.savefig(out / "fig_heatmap_macro_auroc.png", dpi=130)
    plt.close(fig)
    names.append("fig_heatmap_macro_auroc.png")

    fig, ax = plt.subplots(figsize=(7, 4.6), constrained_layout=True)
    d = PTd.sort_values("diff")
    for i, r in enumerate(d.itertuples()):
        mk = "o" if r.status == "정상" else "s"
        ax.plot([0, 1], [r.auroc_M0, r.auroc_M1], color="#6b7785", lw=1)
        ax.plot([0, 1], [r.auroc_M0, r.auroc_M1], mk, color="#0A736D", mfc="white" if r.status != "정상" else "#0A736D")
        ax.text(1.04, r.auroc_M1, f"{r.patient} ({r.diff:+.3f})", va="center", fontsize=8)
    ax.axhline(0.5, color="#999", ls="--", lw=1)
    ax.set_xticks([0, 1], ["M0 (5개)", "M1 (71개)"])
    ax.set_xlim(-0.2, 1.5)
    ax.set_ylabel("환자 AUROC")
    ax.set_title("사전 지정 주 비교: H30 고정 LR, 환자별 변화\n(채운 원 = 사건 3개 이상, 빈 네모 = 사건 1~2개 불안정)")
    fig.savefig(out / "fig_primary_patients.png", dpi=130)
    plt.close(fig)
    names.append("fig_primary_patients.png")

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    mk = {"lr_fixed": "o", "lr_tuned": "s", "rf": "^", "xgb": "D", "lgbm": "v"}
    col = {15: "#1f4e79", 30: "#0A736D", 45: "#b5651d", 60: "#7a3b69"}
    for _, r in m.iterrows():
        axs[0].scatter(r.ev_R30_fa_per_h, r.ev_R30_det_rate, marker=mk[r.model], color=col[r.horizon], s=36, alpha=0.85)
    axs[0].set_xlabel("시간당 오경보(불응기 30분)")
    axs[0].set_ylabel("사건 탐지율(불응기 30분)")
    axs[0].set_title("60조합 사건 단위: 탐지율 vs 오경보")
    Lm = L[(L.refract == 30)].merge(m[["horizon", "set", "model", "ev_R30_det_rate"]], on=["horizon", "set", "model"])
    for _, r in Lm.iterrows():
        axs[1].scatter(r.lead_median, r.ev_R30_det_rate, marker=mk[r.model], color=col[r.horizon], s=36, alpha=0.85)
    axs[1].set_xlabel("탐지 사건 선행 시간 중앙값(분, 불응기 30분)")
    axs[1].set_ylabel("사건 탐지율")
    axs[1].set_title("선행 시간 vs 탐지율")
    for h, c in col.items():
        axs[1].scatter([], [], color=c, label=f"H{h}")
    for md, k in mk.items():
        axs[1].scatter([], [], marker=k, color="#555", label=md)
    axs[1].legend(fontsize=8, ncol=2, loc="best")
    fig.savefig(out / "fig_event_tradeoff.png", dpi=130)
    plt.close(fig)
    names.append("fig_event_tradeoff.png")
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="20261129_a")
    ap.add_argument("--no-recheck", action="store_true", help="정식 집계 재계산 비교 생략")
    args = ap.parse_args()
    out = REPO / "results" / "v2" / f"main_result_analysis_{args.tag}"
    if out.exists():
        sys.exit(f"[!] 출력 폴더가 이미 있음(덮어쓰지 않음): {out}")
    out.mkdir(parents=True)
    t0 = time.perf_counter()
    h_before = sha_folder(MAIN)
    info = json.loads((MAIN / "run_info.json").read_text(encoding="utf-8"))
    a = argparse.Namespace(**info["args"])
    D_by, _, sets, fp_by = MN.prepare(a.analysis, a.horizons, a.sets)
    _, by_combo, hashes = MN.make_tasks(D_by, sets, fp_by, a.analysis, a.horizons, a.models, a.folds, MAIN, info["n_trials"])
    results = MN.collect_done(MAIN, hashes)   # 해시가 다르면 여기서 멈춤
    print(f"checkpoint {len(results)}/{len(hashes)} (해시 일치)")
    off = load_official()
    checks = []
    if not args.no_recheck:
        RC = recheck(D_by, by_combo, results, off)
        RC.to_csv(out / "recheck_official.csv", index=False)
        print(RC.to_string(index=False))
        checks.append(("정식 집계 재계산 일치(4표, 최대 차이 0·문자 불일치 0)",
                       bool((RC.key_match & (RC.max_abs == 0) & (RC.text_mismatch == 0)).all())))
    W = window_metrics(D_by, by_combo, results, off["S"])
    W.to_csv(out / "window_metrics.csv", index=False)
    checks.append(("창 단위 재집계 AUROC·AUPRC = 정식 집계(차이 <= 1e-12)", bool((W.d_auroc.max() <= 1e-12) and (W.d_auprc.max() <= 1e-12))))
    checks.append(("창 단위 특이도 = 정식 test_spec(main, 차이 <= 1e-12)", bool(W.d_spec.dropna().max() <= 1e-12)))
    L = PF.lead_table(D_by, by_combo, results, sorted(by_combo))
    L.to_csv(out / "lead_time.csv", index=False)
    checks.append(("선행 시간 재계산 사건·경보 수 = checkpoint events(180행)", bool(L.events_match.all()) and len(L) == 180))
    SP = patient_spread(off["PT"])
    SP.to_csv(out / "patient_spread.csv", index=False)
    PTd = primary_detail(off["PT"])
    PTd.to_csv(out / "primary_patients.csv", index=False)
    AX = aux_check(off)
    (out / "aux_check.json").write_text(json.dumps(AX, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    checks.append(("주 비교 = 보조 실행(v102) primary 정확 일치", AX["primary_same"]))
    checks.append(("보조 실행 summary 환자 평균 AUROC 정확 일치", all(r["same"] for r in AX["summary_rows"])))
    figs = figures(out, off["S"], PTd, W, L)
    h_after = sha_folder(MAIN)
    checks.append((f"본실험 폴더 파일 {len(h_before)}개 실행 전후 sha256 동일", h_before == h_after))
    C = pd.DataFrame(checks, columns=["check", "ok"])
    C.to_csv(out / "checks.csv", index=False)
    meta = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.perf_counter() - t0, 1), source=str(MAIN),
                n_ckpt=len(results), n_main_files=len(h_before), code_sha=MN.CODE_SHA, figures=figs,
                checks_ok=int(C.ok.sum()), checks_total=len(C))
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(C.to_string(index=False))
    print(f"검사 {int(C.ok.sum())}/{len(C)} 통과, {meta['seconds']}초 -> {out}")


if __name__ == "__main__":
    main()
