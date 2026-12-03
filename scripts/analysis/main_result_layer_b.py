# 추가 검증 3-B(2026-11-30 CJ 승인, v126 설계): 층 B 상세 평가와 층 A+B 통합 사건 평가. 읽기 전용, 추가 학습 없음.
#
# 방법(design-notes v126에 실행 전 기록)
# - 공식 checkpoint의 층 A 점수(s_te)·층 B 점수(s_tb, 층 A 학습 모델 적용)·폴드 임계값을 그대로 쓴다.
# - 창 단위: 층 A·층 B·A+B 지표, A vs B 같은 환자 대비(공식 부트스트랩), 층 B 안 품질 구간(3-A와 같은 정의·경계).
# - 사건 단위: A 단독(공식) vs A+B 통합(환자별 실제 시각순, 공식 patient_eval, 불응기 15·30·60분).
#   전체 범위 비교와 공통 사건(A 단독 평가 가능 사건) 비교를 나누고, 층별 원형 이동 null(층 A = 2단계와 같은 이동,
#   층 B = 시드 + 1000)로 '범위 확대 구조 효과'를 빼 초과 변화를 본다.
# 사용법: .venv\Scripts\python.exe -B scripts/analysis/main_result_layer_b.py [--tag 20261130_a] [--n-rep 200] [--only "30,M1,lr_fixed"]
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import event_eval as EE  # noqa: E402
import main_result_quality as MQ  # noqa: E402
import main_result_shift_null as MS  # noqa: E402
import model_dataset as MD  # noqa: E402
import model_nested as MN  # noqa: E402

MAIN = REPO / "results" / "v2" / "model_nested_main_A_20261127"
NULL2 = REPO / "results" / "v2" / "main_result_shift_null_20261130_a" / "null_compare.csv"
REFRACT = (15, 30, 60)
SEED_B_OFFSET = 1000
EV_METRICS = ("det_rate", "fa_per_h", "ppv", "common_det_rate")
BETTER = dict(det_rate=+1, fa_per_h=-1, ppv=+1, common_det_rate=+1)


def load_quality_tier(tier):
    """층 하나의 기존 품질 값(3-A와 같은 출처·연결). 출력: DataFrame(KEY + F1_150·M0_excl_frac·l1_ksqi_med)."""
    F = pd.read_csv(MD.FEATURES, usecols=["dataset", "patient", "session", "record", "win", "tier", "M0_excl_frac"], dtype={"patient": str})
    F = MQ.norm_keys(F[(F.dataset == "physiocgm") & (F.tier == tier)])
    W = pd.read_csv(MQ.WIN_ALL, usecols=["dataset", "patient", "session", "record", "win", "dup_other_session", "l1_ksqi_med"], dtype={"patient": str})
    W = MQ.norm_keys(W[(W.dataset == "physiocgm") & (~W.dup_other_session.astype(bool))])
    V = pd.read_csv(MQ.DEV_WIN, usecols=["patient", "session", "win", "tier", "F1_150"], dtype={"patient": str})
    V = MQ.norm_keys(V[V.tier == tier]).drop(columns="tier")
    Q = F.merge(W[MQ.KEY + ["l1_ksqi_med"]], on=MQ.KEY, how="left", validate="one_to_one")
    Q = Q.merge(V, on=["patient", "session", "win"], how="left", validate="one_to_one")
    return Q.drop(columns=["dataset", "tier"])


def patient_arrays(D, results, tids):
    """조합의 환자별 A·B·A+B 배열(시각순). 출력: dict(환자 -> dict)."""
    out = {}
    for t in tids:
        r = results[t]
        ia, ib = np.asarray(r["idx_te"]), np.asarray(r["idx_tb"])
        pp = set(D.iloc[ia].patient) | set(D.iloc[ib].patient)
        if len(pp) != 1:
            raise RuntimeError(f"폴드 {t} 평가 환자 {len(pp)}명")
        p = pp.pop()
        ga = D.iloc[ia].assign(_s=np.asarray(r["s_te"], float), _tier="A").sort_values("t_ns", kind="mergesort")
        gb = D.iloc[ib].assign(_s=np.asarray(r["s_tb"], float), _tier="B").sort_values("t_ns", kind="mergesort")
        g = pd.concat([ga, gb]).sort_values("t_ns", kind="mergesort")
        isA = (g._tier == "A").to_numpy()
        out[p] = dict(thr=float(r["info"]["thr"]),
                      A=dict(t=ga.t_ns.to_numpy("int64"), y=ga.y.to_numpy(int), ev=ga.ev_key.to_numpy(object), on=ga.onset_ns.to_numpy("int64"), s=ga._s.to_numpy(float)),
                      B=dict(n=len(gb), s=gb._s.to_numpy(float)),
                      AB=dict(t=g.t_ns.to_numpy("int64"), y=g.y.to_numpy(int), ev=g.ev_key.to_numpy(object), on=g.onset_ns.to_numpy("int64"), isA=isA))
    return out


def eval_A(P, sa):
    """층 A 단독 사건 평가(공식과 같은 호출). 출력: dict(R -> 합계)."""
    out = {}
    for R in REFRACT:
        tot = dict(n_events=0, n_detected=0, n_fired=0, n_true=0, n_false=0, neg_hours=0.0, eval_hours=0.0, n_above=0)
        for p, a in P.items():
            sm, _ = EE.patient_eval(a["A"]["t"], a["A"]["y"], a["A"]["ev"], a["A"]["on"], sa[p], a["thr"], R)
            for k, k2 in (("n_events", "n_events_eval"), ("n_detected", "n_detected"), ("n_fired", "n_fired"), ("n_true", "n_true_alarm"),
                          ("n_false", "n_false_alarm"), ("neg_hours", "neg_hours"), ("eval_hours", "eval_hours")):
                tot[k] += sm[k2]
            tot["n_above"] += int((sa[p] >= a["thr"]).sum())
        tot.update(common_events=tot["n_events"], common_detected=tot["n_detected"])
        out[R] = finish(tot)
    return out


def eval_AB(P, sa, sb, with_source=False):
    """층 A+B 통합 사건 평가. A 단독 평가 가능 사건(공통)·B에만 있는 사건을 나눠 센다. 출력: dict(R -> 합계)."""
    out = {}
    for R in REFRACT:
        tot = dict(n_events=0, n_detected=0, n_fired=0, n_true=0, n_false=0, neg_hours=0.0, eval_hours=0.0, n_above=0,
                   common_events=0, common_detected=0, bonly_events=0, bonly_detected=0, fired_A=0, fired_B=0)
        for p, a in P.items():
            ab = a["AB"]
            s = np.empty(len(ab["t"]))
            s[ab["isA"]], s[~ab["isA"]] = sa[p], sb[p]
            sm, evr = EE.patient_eval(ab["t"], ab["y"], ab["ev"], ab["on"], s, a["thr"], R)
            for k, k2 in (("n_events", "n_events_eval"), ("n_detected", "n_detected"), ("n_fired", "n_fired"), ("n_true", "n_true_alarm"),
                          ("n_false", "n_false_alarm"), ("neg_hours", "neg_hours"), ("eval_hours", "eval_hours")):
                tot[k] += sm[k2]
            tot["n_above"] += int((s >= a["thr"]).sum())
            evA = set(a["A"]["ev"][a["A"]["y"] == 1])
            for e in evr:
                if e["event"] in evA:
                    tot["common_events"] += 1
                    tot["common_detected"] += int(e["detected"])
                else:
                    tot["bonly_events"] += 1
                    tot["bonly_detected"] += int(e["detected"])
            if with_source:
                fired, _ = EE.fire_alarms(ab["t"], s, a["thr"], R)
                tot["fired_A"] += int((fired & ab["isA"]).sum())
                tot["fired_B"] += int((fired & ~ab["isA"]).sum())
        out[R] = finish(tot)
    return out


def finish(tot):
    """비율 지표를 붙인다. 출력: dict."""
    ne, nf, nh, nc = tot["n_events"], tot["n_fired"], tot["neg_hours"], tot["common_events"]
    tot.update(det_rate=tot["n_detected"] / ne if ne else np.nan, fa_per_h=tot["n_false"] / nh if nh else np.nan,
               ppv=tot["n_true"] / nf if nf else np.nan, common_det_rate=tot["common_detected"] / nc if nc else np.nan)
    return tot


def shift_table_B(P, H, n_rep):
    """층 B 이동표(시드 = SEED + H + 1000, 환자 이름순). 층 B 창이 없는 환자는 이동 없음. 출력: dict(환자 -> 배열)."""
    rng = np.random.default_rng(MS.SEED + H + SEED_B_OFFSET)
    tab = {}
    for p in sorted(P):
        n = P[p]["B"]["n"]
        K = MS.allowed_shifts(n) if n else np.array([0])
        if not len(K):
            K = np.array([0])
        tab[p] = K[rng.integers(0, len(K), size=n_rep)]
    return tab


def win_row(Dv, s, thr_by_p, m=None):
    """창 단위 지표(3-A stratum_metrics의 창 부분 재사용). 출력: (dict, 환자표)."""
    m = np.ones(len(Dv), bool) if m is None else m
    r, PT = MQ.stratum_metrics(Dv, s, thr_by_p, m)
    keep = ("n_rows", "n_pos", "n_neg", "n_events", "n_patients", "prevalence", "auroc", "auprc", "lift", "n_pat_eval", "n_pat_unstable",
            "macro_auroc", "sens_win", "spec_win")
    return {k: r[k] for k in keep}, PT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="20261130_a")
    ap.add_argument("--n-rep", type=int, default=200)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out = REPO / "results" / "v2" / f"main_result_layer_b_{args.tag}"
    if out.exists():
        sys.exit(f"[!] 출력 폴더가 이미 있음(덮어쓰지 않음): {out}")
    out.mkdir(parents=True)
    t0 = time.perf_counter()
    h_before = MS.sha_folder(MAIN)
    _, qinfoA = MQ.load_quality()
    QB = load_quality_tier("B")
    info = json.loads((MAIN / "run_info.json").read_text(encoding="utf-8"))
    a = argparse.Namespace(**info["args"])
    D_by, _, sets, fp_by = MN.prepare(a.analysis, a.horizons, a.sets)
    _, by_combo, hashes = MN.make_tasks(D_by, sets, fp_by, a.analysis, a.horizons, a.models, a.folds, MAIN, info["n_trials"])
    results = MN.collect_done(MAIN, hashes)
    S = pd.read_csv(MAIN / "summary.csv", float_precision="round_trip")
    N2 = pd.read_csv(NULL2, float_precision="round_trip")
    combos = sorted(by_combo)
    if args.only:
        H_, st_, md_ = args.only.split(",")
        combos = [c for c in combos if c[1] == int(H_) and c[2] == st_ and c[3] == md_]
    WR, QR, CR, ER, NR, bad = [], [], [], [], [], []
    shA, shB, linkB = {}, {}, {}
    for ci, (an, H, st, md) in enumerate(combos):
        tc = time.perf_counter()
        D = D_by[(an, H)]
        tids = by_combo[(an, H, st, md)]
        thr_by_p = {}
        ixa, sa_, ixb, sb_ = [], [], [], []
        for t in tids:
            r = results[t]
            pp = D.iloc[np.asarray(r["idx_te"])].patient.unique()
            thr_by_p[pp[0]] = float(r["info"]["thr"])
            ixa.append(np.asarray(r["idx_te"]))
            sa_.append(np.asarray(r["s_te"], float))
            ixb.append(np.asarray(r["idx_tb"]))
            sb_.append(np.asarray(r["s_tb"], float))
        ixa, sa_, ixb, sb_ = map(np.concatenate, (ixa, sa_, ixb, sb_))
        DA = MQ.norm_keys(D.iloc[ixa].reset_index(drop=True))
        DB = MQ.norm_keys(D.iloc[ixb].reset_index(drop=True))
        DAB = pd.concat([DA, DB], ignore_index=True)
        sAB = np.concatenate([sa_, sb_])
        # ---------- 창 단위
        rows = {}
        PTs = {}
        for lay, Dv, s in (("A", DA, sa_), ("B", DB, sb_), ("A+B", DAB, sAB)):
            rr, PT = win_row(Dv, s, thr_by_p)
            rows[lay] = rr
            PTs[lay] = PT
            WR.append(dict(horizon=H, set=st, model=md, layer=lay, **rr))
        for lay, es in (("A", "main"), ("B", "applyB")):
            so = S[(S.horizon == H) & (S.set == st) & (S.model == md) & (S.eval_set == es)].iloc[0]
            if not all(abs(rows[lay][k] - so[k]) <= 1e-12 for k in ("macro_auroc", "auroc", "auprc")) or rows[lay]["n_pos"] != so.n_pos:
                bad.append(("창 단위 != 공식", H, st, md, lay))
        pats_all = sorted(DA.patient.unique())
        boot, bsrc = MN.boot_index(pats_all, "A")
        if bsrc != "baseline_bootstrap_samples":
            bad.append(("부트스트랩 출처", bsrc))
        CR.append(dict(kind="B-A", horizon=H, set=st, model=md, **MQ.contrast(PTs, "B", "A", pats_all, boot)))
        # ---------- 층 B 안 품질 구간
        q = DB[MQ.KEY].merge(QB, on=MQ.KEY, how="left", validate="many_to_one", indicator=True)
        linkB[H] = dict(n=len(DB), matched=int((q["_merge"] == "both").sum()), f1_nan=int(q.F1_150.isna().sum()), ksqi_nan=int(q.l1_ksqi_med.isna().sum()))
        M = MQ.strata_masks(q, qinfoA)
        PTq = {}
        for name, m in M.items():
            rr, PT = win_row(DB, sb_, thr_by_p, m)
            QR.append(dict(horizon=H, set=st, model=md, stratum=name, **rr))
            PTq[name] = PT
        for ax, hi, lo in MQ.CONTRASTS:
            CR.append(dict(kind=f"B품질 {ax}", horizon=H, set=st, model=md, **MQ.contrast(PTq, hi, lo, pats_all, boot)))
        # ---------- 사건 단위
        P = patient_arrays(D, results, tids)
        sa = {p: v["A"]["s"] for p, v in P.items()}
        sb = {p: v["B"]["s"] for p, v in P.items()}
        oA = eval_A(P, sa)
        oAB = eval_AB(P, sa, sb, with_source=True)
        for R in REFRACT:
            so = S[(S.horizon == H) & (S.set == st) & (S.model == md) & (S.eval_set == "main")].iloc[0]
            if not (oA[R]["n_events"] == so[f"ev_R{R}_events"] and oA[R]["n_detected"] == so[f"ev_R{R}_detected"] and oA[R]["n_false"] == so[f"ev_R{R}_false_alarm"]):
                bad.append(("A 단독 사건 != 공식", H, st, md, R))
            evu = len(set(np.concatenate([v["AB"]["ev"][v["AB"]["y"] == 1] for v in P.values()])))
            if oAB[R]["n_events"] != evu or oAB[R]["common_events"] != oA[R]["n_events"]:
                bad.append(("A+B 사건 수", H, st, md, R, oAB[R]["n_events"], evu))
            for lay, o in (("A", oA[R]), ("A+B", oAB[R])):
                ER.append(dict(horizon=H, set=st, model=md, R=R, layer=lay, **o))
        # ---------- 층별 원형 이동 null
        if H not in shA:
            PA = {p: dict(t=v["A"]["t"]) for p, v in P.items()}
            shA[H] = MS.shift_table(PA, H, args.n_rep)
            shB[H] = shift_table_B(P, H, args.n_rep)
        nA, nAB = {R: [] for R in REFRACT}, {R: [] for R in REFRACT}
        for b in range(args.n_rep):
            ra = {p: np.roll(sa[p], int(shA[H][p][b])) for p in P}
            rb = {p: np.roll(sb[p], int(shB[H][p][b])) if len(sb[p]) else sb[p] for p in P}
            eA, eAB = eval_A(P, ra), eval_AB(P, ra, rb)
            for R in REFRACT:
                nA[R].append(eA[R])
                nAB[R].append(eAB[R])
        for R in REFRACT:
            NA, NAB = pd.DataFrame(nA[R]), pd.DataFrame(nAB[R])
            if not ((NA.n_above == oA[R]["n_above"]).all() and (NAB.n_above == oAB[R]["n_above"]).all()):
                bad.append(("임계 이상 창 수 보존", H, st, md, R))
            for mt in ("det_rate", "fa_per_h", "ppv"):
                n2 = N2[(N2.horizon == H) & (N2.set == st) & (N2.model == md) & (N2.R == R) & (N2.metric == mt)]
                if len(n2) != 1 or abs(NA[mt].mean() - n2.null_mean.iloc[0]) > 1e-12:
                    bad.append(("A null != 2단계", H, st, md, R, mt))
            for mt in EV_METRICS:
                obs_d = oAB[R][mt] - oA[R][mt]
                nd = (NAB[mt] - NA[mt]).to_numpy(float)
                nd = nd[np.isfinite(nd)]
                good = np.sum(nd >= obs_d) if BETTER[mt] > 0 else np.sum(nd <= obs_d)
                NR.append(dict(horizon=H, set=st, model=md, R=R, metric=mt, obs_A=oA[R][mt], obs_AB=oAB[R][mt], obs_change=obs_d,
                               null_A_mean=float(NA[mt].mean()), null_AB_mean=float(NAB[mt].mean()), struct_change=float(nd.mean()),
                               struct_lo=float(np.quantile(nd, 0.025)), struct_hi=float(np.quantile(nd, 0.975)), excess=obs_d - float(nd.mean()),
                               p_better=(1 + good) / (len(nd) + 1), n_null=len(nd)))
        print(f"[{ci + 1}/{len(combos)}] H{H} {st} {md}: {time.perf_counter() - tc:.1f}초", flush=True)
    W, QRd, C, E, NRd = map(pd.DataFrame, (WR, QR, CR, ER, NR))
    for df, keys in ((C, ["kind"]), (NRd, ["R", "metric"])):
        df["holm"], df["bh"] = np.nan, np.nan
        pc = "p" if "p" in df else "p_better"
        for _, idx in df.groupby(keys).groups.items():
            df.loc[idx, "holm"] = MS.holm(df.loc[idx, pc].to_numpy())
            df.loc[idx, "bh"] = MS.bh(df.loc[idx, pc].to_numpy())
    W.to_csv(out / "window_layers.csv", index=False)
    QRd.to_csv(out / "layer_b_quality.csv", index=False)
    C.to_csv(out / "contrasts.csv", index=False)
    E.to_csv(out / "events_A_vs_AB.csv", index=False)
    NRd.to_csv(out / "events_struct_null.csv", index=False)
    h_after = MS.sha_folder(MAIN)
    kinds = lambda k: [b for b in bad if b[0] == k]  # noqa: E731
    checks = [("층 A·층 B 창 단위 = 공식 summary(main·applyB, 환자 평균·통합 AUROC·AUPRC 1e-12, 양성 수)", not kinds("창 단위 != 공식"), str(kinds("창 단위 != 공식")[:3])),
              ("A 단독 사건(R15·30·60 사건·탐지·오경보) = 공식", not kinds("A 단독 사건 != 공식"), str(kinds("A 단독 사건 != 공식")[:3])),
              ("A+B 사건 수 = 사건 키 합집합, 공통 사건 수 = A 단독 사건 수(중복 집계 0)", not kinds("A+B 사건 수"), str(kinds("A+B 사건 수")[:3])),
              ("층 B 품질 연결 전부", all(v["n"] == v["matched"] for v in linkB.values()), json.dumps(linkB)),
              ("A 단독 null 평균 = 2단계 null_compare(같은 이동, 1e-12)", not kinds("A null != 2단계"), str(kinds("A null != 2단계")[:3])),
              ("임계 이상 창 수 보존(A·A+B 전 반복)", not kinds("임계 이상 창 수 보존"), ""),
              ("부트스트랩 출처 = 공식 baseline 표본", not kinds("부트스트랩 출처"), ""),
              (f"본실험 폴더 {len(h_before)}개 전후 sha256 동일", h_before == h_after, "")]
    K = pd.DataFrame(checks, columns=["check", "ok", "detail"])
    K.to_csv(out / "checks.csv", index=False)
    meta = dict(time=time.strftime("%F %T"), seconds=round(time.perf_counter() - t0, 1), n_combos=len(combos), n_rep=args.n_rep,
                seed_A="20261130 + H(2단계와 같음)", seed_B=f"20261130 + H + {SEED_B_OFFSET}", ksqi_cuts=[qinfoA["ksqi_cut_lo"], qinfoA["ksqi_cut_hi"]],
                link_B=linkB, checks_ok=int(K.ok.sum()), checks_total=len(K))
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(K.to_string(index=False))
    print(f"검사 {int(K.ok.sum())}/{len(K)}, {time.perf_counter() - t0:.0f}초 -> {out}")


if __name__ == "__main__":
    main()
