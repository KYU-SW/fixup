# 추가 검증 2단계(2026-11-29 CJ 승인, v122 설계): 사건 단위 무작위 경보 기준(환자 내 점수 원형 이동 null). 읽기 전용, 추가 학습 없음.
#
# 방법(design-notes v122에 실행 전 기록)
# - 공식 본실험 층 A 주 평가 60조합의 폴드 밖 점수(checkpoint)를 환자 안 시간순 인덱스에서 k칸 원형 이동(np.roll)한다.
#   시각·라벨·사건 키·사건 시작·폴드 임계값은 그대로 두고 점수만 옮긴다 -> 점수와 실제 저혈당 사건의 시간 정렬만 끊긴다.
# - 허용 이동 k = [n//10, n - n//10](v23·v32와 같은 규칙, model_null.allowed_shifts). 반복마다 환자별로 독립 무작위 k.
#   같은 지평의 15조합은 같은 이동표를 쓴다(공통 난수, 조합 간 비교가 같은 이동에서 이뤄지게). 시드 = SEED + 지평.
# - 사건 평가는 공식과 같은 event_eval.patient_eval(불응기 15·30·60분, 30분 주)을 그대로 호출한다.
# - 지표: 사건 탐지율(합계 탐지/합계 사건), 시간당 오경보(합계 오경보/합계 음성 시간), 사건 단위 PPV(합계 참 경보/합계 발령).
# - 비교: 무작위 분포 평균·2.5/97.5 백분위, 실제 값 중간 순위 백분위, 한쪽 p(나은 방향: 탐지·PPV 높음, 오경보 낮음, +1 보정),
#   양측 p(참고), 60조합 안 Holm·BH(지표·불응기별).
# - 보존 점검: 환자별 점수 집합·임계 이상 창 수(정확 보존 기대), 임계 이상 연속 구간 수(인덱스 기준, 감싸는 지점만 바뀜),
#   불응기 적용 뒤 발령 수(시각 간격이 달라 바뀔 수 있음 -> 실제 대비 비율로 보고).
# 사용법: .venv\Scripts\python.exe -B scripts/analysis/main_result_shift_null.py [--tag 20261130_a] [--n-rep 200] [--only "30,M1,lr_fixed"]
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
import event_eval as EE  # noqa: E402
import model_nested as MN  # noqa: E402

MAIN = REPO / "results" / "v2" / "model_nested_main_A_20261127"
SEED = 20261130
REFRACT = (15, 30, 60)
METRICS = ("det_rate", "fa_per_h", "ppv")
BETTER = dict(det_rate=+1, fa_per_h=-1, ppv=+1)


def sha_folder(root):
    """폴더 안 모든 파일 sha256. 출력: dict."""
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


def allowed_shifts(n):
    """허용 이동 [n//10, n - n//10](v32 규칙과 같음). 출력: 정수 배열."""
    return np.arange(n // 10, n - n // 10 + 1)


def run_count(above):
    """임계 이상 창의 연속 구간 수(인덱스 기준, 원형 아님). 출력: int."""
    a = np.asarray(above, int)
    return int(a[0] + np.sum(np.diff(a) == 1)) if len(a) else 0


def combo_patients(D, results, tids):
    """조합의 환자별 평가 배열(시간순). 폴드 하나 = 평가 환자 한 명 확인. 출력: dict(환자 -> dict)."""
    out = {}
    for t in tids:
        r = results[t]
        ix = np.asarray(r["idx_te"])
        g = D.iloc[ix].assign(_s=np.asarray(r["s_te"], float))
        pats = g.patient.unique()
        if len(pats) != 1:
            raise RuntimeError(f"폴드 {t} 평가 환자 {len(pats)}명(LOSO 아님)")
        g = g.sort_values("t_ns", kind="mergesort")
        out[pats[0]] = dict(t=g.t_ns.to_numpy("int64"), y=g.y.to_numpy(int), ev=g.ev_key.to_numpy(object),
                            on=g.onset_ns.to_numpy("int64"), s=g._s.to_numpy(float), thr=float(r["info"]["thr"]))
    return out


def eval_scores(P, scores):
    """환자별 점수로 공식 사건 평가 합계. scores = {환자: 점수 배열}. 출력: dict(R -> 합계 + 보존 점검 값)."""
    out = {}
    for R in REFRACT:
        tot = dict(n_events=0, n_detected=0, n_fired=0, n_true_alarm=0, n_false_alarm=0, neg_hours=0.0, n_above=0, n_above_neg=0, n_runs=0)
        for p, a in P.items():
            sm, _ = EE.patient_eval(a["t"], a["y"], a["ev"], a["on"], scores[p], a["thr"], R)
            tot["n_events"] += sm["n_events_eval"]
            tot["n_detected"] += sm["n_detected"]
            for k in ("n_fired", "n_true_alarm", "n_false_alarm"):
                tot[k] += sm[k]
            tot["neg_hours"] += sm["neg_hours"]
            ab = scores[p] >= a["thr"]
            tot["n_above"] += int(ab.sum())
            tot["n_above_neg"] += int((ab & (a["y"] == 0)).sum())
            tot["n_runs"] += run_count(ab)
        ne, nf, nh = tot["n_events"], tot["n_fired"], tot["neg_hours"]
        tot.update(det_rate=tot["n_detected"] / ne if ne else np.nan, fa_per_h=tot["n_false_alarm"] / nh if nh else np.nan,
                   ppv=tot["n_true_alarm"] / nf if nf else np.nan)
        out[R] = tot
    return out


def shift_table(P_any, H, n_rep):
    """지평 하나의 이동표(반복 x 환자). 시드 = SEED + H. 출력: dict(환자 -> 이동 배열)."""
    rng = np.random.default_rng(SEED + H)
    tab = {}
    for p in sorted(P_any):
        K = allowed_shifts(len(P_any[p]["t"]))
        tab[p] = K[rng.integers(0, len(K), size=n_rep)]
    return tab


def compare_row(obs, null, metric):
    """실제 값과 무작위 분포 비교. 출력: dict."""
    v = np.asarray(null, float)
    v = v[np.isfinite(v)]
    n = len(v)
    pct = (np.sum(v < obs) + 0.5 * np.sum(v == obs)) / n
    ge, le = np.sum(v >= obs), np.sum(v <= obs)
    p_better = (1 + (ge if BETTER[metric] > 0 else le)) / (n + 1)
    p_two = min(1.0, 2 * min((1 + ge) / (n + 1), (1 + le) / (n + 1)))
    return dict(observed=obs, null_mean=float(v.mean()), null_lo=float(np.quantile(v, 0.025)), null_hi=float(np.quantile(v, 0.975)),
                null_sd=float(v.std(ddof=1)), excess=obs - float(v.mean()), percentile=pct, p_better=p_better, p_two=p_two, n_null=n)


def holm(p):
    """Holm 조정 p. 출력: 배열."""
    p = np.asarray(p, float)
    o, k, adj, run = np.argsort(p), len(p), np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (k - r) * p[i]))
        adj[i] = run
    return adj


def bh(p):
    """Benjamini-Hochberg 조정 p. 출력: 배열."""
    p = np.asarray(p, float)
    k, o, adj, run = len(p), np.argsort(p), np.empty(len(p)), 1.0
    for r in range(k - 1, -1, -1):
        run = min(run, p[o[r]] * k / (r + 1))
        adj[o[r]] = run
    return adj


def figures(out, T):
    """그림 2개. 출력: 파일 이름 목록."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    MODELS = ["lr_fixed", "lr_tuned", "rf", "xgb", "lgbm"]
    ML = dict(lr_fixed="고정 LR", lr_tuned="튜닝 LR", rf="RF", xgb="XGBoost", lgbm="LightGBM")
    names = []
    g = T[T.R == 30].copy()
    fig, axs = plt.subplots(1, 3, figsize=(17, 6), constrained_layout=True)
    for ax, mt, lab in zip(axs, METRICS, ("사건 탐지율", "시간당 오경보", "사건 단위 PPV")):
        gg = g[g.metric == mt].sort_values(["horizon", "set", "model"]).reset_index(drop=True)
        x = np.arange(len(gg))
        ax.vlines(x, gg.null_lo, gg.null_hi, color="#B8C2CC", lw=4, label="무작위 95% 범위")
        ax.scatter(x, gg.null_mean, color="#6B7785", s=10, label="무작위 평균", zorder=3)
        col = ["#0A736D" if r.p_better < 0.05 else "#1F3A5F" for r in gg.itertuples()]
        ax.scatter(x, gg.observed, color=col, s=22, marker="D", label="실제(청록 = 한쪽 p < 0.05, 보정 전)", zorder=4)
        for H in (30, 45, 60):
            ax.axvline(gg.index[gg.horizon == H][0] - 0.5, color="#333", lw=0.8)
        ax.set_xticks([gg.index[gg.horizon == H].to_numpy().mean() for H in (15, 30, 45, 60)], ["H15", "H30", "H45", "H60"])
        ax.set_title(f"{lab}(불응기 30분, 60조합)")
    axs[0].legend(fontsize=8, loc="upper left")
    fig.savefig(out / "fig_null_vs_observed_R30.png", dpi=130)
    plt.close(fig)
    names.append("fig_null_vs_observed_R30.png")
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    d = g[g.metric == "det_rate"]
    for md, mk in zip(MODELS, "osv^D"):
        dd = d[d.model == md].groupby("horizon")[["observed", "null_mean"]].mean()
        axs[0].plot(dd.index, dd.observed, marker=mk, label=f"{ML[md]} 실제")
        axs[0].plot(dd.index, dd.null_mean, marker=mk, ls=":", color=axs[0].lines[-1].get_color())
    axs[0].set_title("사건 탐지율: 실제(실선) vs 무작위 평균(점선), 3집합 평균")
    axs[0].set_xticks([15, 30, 45, 60])
    axs[0].legend(fontsize=8)
    for md, mk in zip(MODELS, "osv^D"):
        dd = d[d.model == md]
        axs[1].scatter(dd.horizon + {"lr_fixed": -3, "lr_tuned": -1.5, "rf": 0, "xgb": 1.5, "lgbm": 3}[md], dd.excess, marker=mk, label=ML[md])
    axs[1].axhline(0, color="#333", lw=0.8)
    axs[1].set_xticks([15, 30, 45, 60])
    axs[1].set_title("탐지율 초과분(실제 - 무작위 평균), 조합별")
    fig.savefig(out / "fig_detection_excess_by_horizon.png", dpi=130)
    plt.close(fig)
    names.append("fig_detection_excess_by_horizon.png")
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="20261130_a")
    ap.add_argument("--n-rep", type=int, default=200)
    ap.add_argument("--only", default="", help="조합 하나만(시간 측정용) 'H,집합,모델'")
    args = ap.parse_args()
    out = REPO / "results" / "v2" / f"main_result_shift_null_{args.tag}"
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
    S = pd.read_csv(MAIN / "summary.csv", float_precision="round_trip")
    S = S[S.eval_set == "main"]
    combos = sorted(by_combo)
    if args.only:
        H_, st_, md_ = args.only.split(",")
        combos = [c for c in combos if c[1] == int(H_) and c[2] == st_ and c[3] == md_]
    t_load = time.perf_counter() - t0
    rows, pres, bad_obs, err = [], [], [], []
    shifts, nlen = {}, {}
    for ci, (an, H, st, md) in enumerate(combos):
        tc = time.perf_counter()
        P = combo_patients(D_by[(an, H)], results, by_combo[(an, H, st, md)])
        if H not in shifts:
            shifts[H] = shift_table(P, H, args.n_rep)
            nlen[H] = {p: len(v["t"]) for p, v in P.items()}
        tab = shifts[H]
        if set(tab) != set(P) or any(len(P[p]["t"]) // 10 > tab[p].min() for p in P):
            raise RuntimeError(f"이동표 환자·길이 불일치 H{H}")
        obs = eval_scores(P, {p: v["s"] for p, v in P.items()})
        s_ = S[(S.horizon == H) & (S.set == st) & (S.model == md)].iloc[0]
        for R in REFRACT:
            o = obs[R]
            ok = (o["n_events"] == s_[f"ev_R{R}_events"] and o["n_detected"] == s_[f"ev_R{R}_detected"] and o["n_false_alarm"] == s_[f"ev_R{R}_false_alarm"]
                  and abs(o["fa_per_h"] - s_[f"ev_R{R}_fa_per_h"]) <= 1e-12 and abs(o["ppv"] - s_[f"ev_R{R}_ppv"]) <= 1e-12)
            if not ok:
                bad_obs.append((H, st, md, R))
        null = {R: [] for R in REFRACT}
        for b in range(args.n_rep):
            sc = {p: np.roll(v["s"], int(tab[p][b])) for p, v in P.items()}
            try:
                e = eval_scores(P, sc)
            except ValueError as ex:
                err.append((H, st, md, b, str(ex)))
                continue
            for R in REFRACT:
                null[R].append(e[R])
        for R in REFRACT:
            N = pd.DataFrame(null[R])
            o = obs[R]
            # 보존 점검: 점수 집합이 같으니 임계 이상 창 수는 정확히 같아야 한다. 발령 수·연속 구간 수는 바뀔 수 있어 비율로 기록.
            pres.append(dict(horizon=H, set=st, model=md, R=R, n_rep=len(N), above_equal_all=bool((N.n_above == o["n_above"]).all()),
                             obs_above=o["n_above"], obs_above_neg=o["n_above_neg"], null_above_neg_mean=N.n_above_neg.mean(),
                             obs_runs=o["n_runs"], null_runs_mean=N.n_runs.mean(), null_runs_min=N.n_runs.min(), null_runs_max=N.n_runs.max(),
                             obs_fired=o["n_fired"], null_fired_mean=N.n_fired.mean(), null_fired_lo=N.n_fired.quantile(0.025),
                             null_fired_hi=N.n_fired.quantile(0.975), fired_ratio=N.n_fired.mean() / o["n_fired"] if o["n_fired"] else np.nan,
                             obs_events=o["n_events"], null_events_equal=bool((N.n_events == o["n_events"]).all())))
            for mt in METRICS:
                rows.append(dict(horizon=H, set=st, model=md, R=R, metric=mt, **compare_row(o[mt], N[mt].to_numpy(float), mt)))
        print(f"[{ci + 1}/{len(combos)}] H{H} {st} {md}: {time.perf_counter() - tc:.1f}초", flush=True)
    T = pd.DataFrame(rows)
    T["holm"], T["bh"] = np.nan, np.nan
    for (R, mt), idx in T.groupby(["R", "metric"]).groups.items():
        T.loc[idx, "holm"] = holm(T.loc[idx, "p_better"].to_numpy())
        T.loc[idx, "bh"] = bh(T.loc[idx, "p_better"].to_numpy())
    PRS = pd.DataFrame(pres)
    T.to_csv(out / "null_compare.csv", index=False)
    PRS.to_csv(out / "preservation.csv", index=False)
    pd.DataFrame([dict(horizon=H, patient=p, n_rows=nlen[H][p], allowed_lo=nlen[H][p] // 10, allowed_hi=nlen[H][p] - nlen[H][p] // 10, n_draw=len(v), shift_min=int(v.min()), shift_max=int(v.max()), n_unique=len(np.unique(v)))
                  for H in shifts for p, v in shifts[H].items()]).to_csv(out / "shift_summary.csv", index=False)
    figs = figures(out, T) if len(combos) == 60 else []
    h_after = sha_folder(MAIN)
    checks = [("실제 값 = 공식 summary(사건·탐지·오경보 정수 일치, 오경보/h·PPV 1e-12, 불응기 3개)", not bad_obs, str(bad_obs[:3])),
              ("무작위 반복 오류 0(사건 평가 예외)", not err, str(err[:2])),
              (f"반복 수 = {args.n_rep}(전 조합·불응기)", bool((PRS.n_rep == args.n_rep).all()), str(PRS.n_rep.unique())),
              ("임계 이상 창 수 정확 보존(전 반복)", bool(PRS.above_equal_all.all()), ""),
              ("평가 사건 수 보존(전 반복)", bool(PRS.null_events_equal.all()), ""),
              (f"본실험 폴더 {len(h_before)}개 전후 sha256 동일", h_before == h_after, "")]
    K = pd.DataFrame(checks, columns=["check", "ok", "detail"])
    K.to_csv(out / "checks.csv", index=False)
    meta = dict(time=time.strftime("%F %T"), seconds=round(time.perf_counter() - t0, 1), load_seconds=round(t_load, 1), n_combos=len(combos),
                n_rep=args.n_rep, seed=SEED, seed_rule="np.random.default_rng(SEED + H), 지평마다 환자 정렬 순서로 이동 추출, 15조합 공통",
                shift_rule="환자 내 시간순 인덱스 np.roll(점수, k), k ~ 균등 [n//10, n - n//10]", refract=REFRACT, figures=figs,
                checks_ok=int(K.ok.sum()), checks_total=len(K))
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(K.to_string(index=False))
    print(f"검사 {int(K.ok.sum())}/{len(K)}, {time.perf_counter() - t0:.0f}초(적재 {t_load:.0f}초) -> {out}")


if __name__ == "__main__":
    main()
