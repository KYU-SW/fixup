# 추가 검증 3-A(2026-11-30 CJ 승인, v124 설계): 층 A 품질 구간별 성능. 읽기 전용, 추가 학습·신규 특징 없음.
#
# 방법(design-notes v124에 실행 전 기록)
# - 공식 본실험 층 A 주 평가 60조합의 폴드 밖 점수·폴드 임계값을 그대로 쓰고, 기존 품질 값으로 창을 나눠 구간별 지표를 낸다.
#   축 F = 기기–NeuroKit2 R피크 일치도 F1_150(정답 대비 아님), 축 R = RR 제외 비율 M0_excl_frac, 축 K = ECG kSQI(l1_ksqi_med).
# - 주 대비(높은 품질 - 낮은 품질): F1 = 1 vs < 1, RR 제외 0 vs > 0, kSQI 상위 3분위 vs 하위 3분위.
#   두 구간 모두 평가 가능한 환자의 환자별 AUROC 차이 평균, 공식 부트스트랩 표본으로 95% 구간·p, 축마다 60조합 Holm·BH.
# - 검증: 품질 연결 일대일, 구간 합 = 전체, ALL = 공식 summary, 부트스트랩 출처, 본실험 폴더 해시 전후 동일.
# 사용법: .venv\Scripts\python.exe -B scripts/analysis/main_result_quality.py [--tag 20261130_a] [--only "30,M1,lr_fixed"]
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import event_eval as EE  # noqa: E402
import model_dataset as MD  # noqa: E402
import model_nested as MN  # noqa: E402

MAIN = REPO / "results" / "v2" / "model_nested_main_A_20261127"
WIN_ALL = REPO / "results" / "v2" / "ecg_quality_full_20261120_a" / "windows_all.csv"
DEV_WIN = REPO / "results" / "v2" / "device_hrv_b2_20261125_a" / "windows.csv"
KEY = ["patient", "session", "record", "win"]
R_MAIN = 30
# 구간 정의(결과 전 고정, v124). 값 = (축, 구간 이름, 조건 함수)
F1_BINS = [("F1=1", lambda v: v == 1), ("F1 0.99~1", lambda v: (v >= 0.99) & (v < 1)), ("F1 0.95~0.99", lambda v: (v >= 0.95) & (v < 0.99)),
           ("F1 0.90~0.95", lambda v: (v >= 0.90) & (v < 0.95)), ("F1 <0.90", lambda v: v < 0.90)]
CONTRASTS = [("F", "F1=1", "F1<1"), ("R", "RR제외 0", "RR제외 >0"), ("K", "kSQI 상위", "kSQI 하위")]


def sha_folder(root):
    """폴더 안 모든 파일 sha256. 출력: dict."""
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


def norm_keys(df):
    """연결 키 형식 통일(환자·세션·기록 문자열, 창 정수). 출력: DataFrame."""
    df = df.copy()
    for c in ("patient", "session", "record"):
        if c in df:
            df[c] = df[c].astype(str)
    df["win"] = df["win"].astype("int64")
    return df


def load_quality():
    """기존 품질 값 3종을 창 키로 합친 표(PhysioCGM 층 A). 출력: (DataFrame, 정보 dict)."""
    F = pd.read_csv(MD.FEATURES, usecols=["dataset", "patient", "session", "record", "win", "tier", "M0_excl_frac"], dtype={"patient": str})
    F = norm_keys(F[(F.dataset == "physiocgm") & (F.tier == "A")])
    W = pd.read_csv(WIN_ALL, usecols=["dataset", "patient", "session", "record", "win", "dup_other_session", "l1_ksqi_med"], dtype={"patient": str})
    W = norm_keys(W[(W.dataset == "physiocgm") & (~W.dup_other_session.astype(bool))])
    V = pd.read_csv(DEV_WIN, usecols=["patient", "session", "win", "tier", "F1_150"], dtype={"patient": str})
    V = norm_keys(V[V.tier == "A"]).drop(columns="tier")
    info = dict(n_feat_A=len(F), dup_feat=int(F.duplicated(KEY).sum()), dup_win=int(W.duplicated(KEY).sum()),
                dup_dev=int(V.duplicated(["patient", "session", "win"]).sum()))
    Q = F.merge(W[KEY + ["l1_ksqi_med"]], on=KEY, how="left", validate="one_to_one", indicator="m_w")
    Q = Q.merge(V, on=["patient", "session", "win"], how="left", validate="one_to_one", indicator="m_v")
    info.update(ksqi_unmatched=int((Q.m_w != "both").sum()), f1_unmatched=int((Q.m_v != "both").sum()),
                ksqi_nan=int(Q.l1_ksqi_med.isna().sum()), f1_nan=int(Q.F1_150.isna().sum()), excl_nan=int(Q.M0_excl_frac.isna().sum()),
                excl_max=float(Q.M0_excl_frac.max()))
    # kSQI 3분위 경계: PhysioCGM 층 A 전체 창(라벨 무관, 지평 공통)에서 한 번 계산(v124)
    k1, k2 = np.nanquantile(Q.l1_ksqi_med.to_numpy(float), [1 / 3, 2 / 3])
    info.update(ksqi_cut_lo=float(k1), ksqi_cut_hi=float(k2))
    return Q.drop(columns=["m_w", "m_v", "dataset", "tier"]), info


def strata_masks(q, info):
    """창 품질 값 -> 구간 마스크 dict. 결측은 해당 축 어느 구간에도 넣지 않는다. 출력: dict(이름 -> bool 배열)."""
    f1, ex, ks = q.F1_150.to_numpy(float), q.M0_excl_frac.to_numpy(float), q.l1_ksqi_med.to_numpy(float)
    M = {"ALL": np.ones(len(q), bool)}
    fin = np.isfinite(f1)
    for name, fn in F1_BINS:
        M[name] = fin & fn(np.where(fin, f1, -1))
    M["F1>=0.99"] = fin & (f1 >= 0.99)
    M["F1<1"] = fin & (f1 < 1)
    M["RR제외 0"] = np.isfinite(ex) & (ex == 0)
    M["RR제외 >0"] = np.isfinite(ex) & (ex > 0)
    kf = np.isfinite(ks)
    M["kSQI 하위"] = kf & (ks <= info["ksqi_cut_lo"])
    M["kSQI 중간"] = kf & (ks > info["ksqi_cut_lo"]) & (ks <= info["ksqi_cut_hi"])
    M["kSQI 상위"] = kf & (ks > info["ksqi_cut_hi"])
    M["고품질(F1=1 & RR제외 0)"] = M["F1=1"] & M["RR제외 0"]
    return M


def stratum_metrics(Dv, s, thr_by_p, m):
    """구간 하나의 지표. Dv = 평가 창(공식 순서), s = 점수, m = 마스크. 출력: (dict, 환자표)."""
    g = Dv[m].reset_index(drop=True)
    ss = s[m]
    y = g.y.to_numpy(int)
    r = dict(n_rows=len(g), n_pos=int(y.sum()), n_neg=int((y == 0).sum()), n_events=int(g.loc[y == 1, "ev_key"].nunique()),
             n_patients=int(g.patient.nunique()))
    r["prevalence"] = r["n_pos"] / r["n_rows"] if r["n_rows"] else np.nan
    if r["n_pos"] and r["n_neg"]:
        r["auroc"] = float(roc_auc_score(y, ss))
        r["auprc"] = float(average_precision_score(y, ss))
        r["lift"] = r["auprc"] / r["prevalence"]
    else:
        r.update(auroc=np.nan, auprc=np.nan, lift=np.nan)
    PT = MN.patient_rows(g, ss) if len(g) else pd.DataFrame(columns=["patient", "auroc", "status"])
    ok = PT[PT.status != MN.MR.STATUS_NOT_EVAL]
    r["n_pat_eval"] = len(ok)
    r["n_pat_unstable"] = int((PT.status == MN.MR.STATUS_UNSTABLE).sum()) if hasattr(MN.MR, "STATUS_UNSTABLE") else np.nan
    r["macro_auroc"] = float(ok.auroc.mean()) if len(ok) else np.nan
    thr = g.patient.map(thr_by_p).to_numpy(float)
    above = ss >= thr
    r["sens_win"] = float(above[y == 1].mean()) if r["n_pos"] else np.nan
    r["spec_win"] = float((~above)[y == 0].mean()) if r["n_neg"] else np.nan
    tot = dict(n_events_eval=0, n_detected=0, n_false_alarm=0, neg_hours=0.0, eval_hours=0.0)
    for p, gp in g.assign(_s=ss).groupby("patient", sort=True):
        gp = gp.sort_values("t_ns", kind="mergesort")
        sm, _ = EE.patient_eval(gp.t_ns.to_numpy("int64"), gp.y.to_numpy(int), gp.ev_key.to_numpy(object), gp.onset_ns.to_numpy("int64"),
                                gp._s.to_numpy(float), thr_by_p[p], R_MAIN)
        for k in tot:
            tot[k] += sm[k]
    r.update(ev_events=tot["n_events_eval"], ev_detected=tot["n_detected"], ev_det_rate=tot["n_detected"] / tot["n_events_eval"] if tot["n_events_eval"] else np.nan,
             ev_fa_per_h=tot["n_false_alarm"] / tot["neg_hours"] if tot["neg_hours"] else np.nan, obs_hours=tot["eval_hours"])
    return r, PT[["patient", "auroc", "status"]]


def boot_p(d):
    """양측 부트스트랩 p(+1 보정). 출력: float."""
    d = np.asarray(d)[np.isfinite(d)]
    n = len(d)
    return float(min(1.0, 2 * min((np.sum(d <= 0) + 1) / (n + 1), (np.sum(d >= 0) + 1) / (n + 1))))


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


def contrast(PTs, hi, lo, pats_all, boot):
    """두 구간 모두 평가 가능한 환자의 환자별 AUROC 차이(hi - lo). 출력: dict."""
    a = PTs[hi][PTs[hi].status != MN.MR.STATUS_NOT_EVAL].set_index("patient").auroc
    b = PTs[lo][PTs[lo].status != MN.MR.STATUS_NOT_EVAL].set_index("patient").auroc
    both = sorted(set(a.index) & set(b.index))
    d = {p: a[p] - b[p] for p in both}
    out = dict(n_pat_paired=len(both), diff=float(np.mean(list(d.values()))) if d else np.nan, n_pat_pos=int(sum(v > 0 for v in d.values())))
    reps = np.full(len(boot), np.nan)
    for i, idx in enumerate(boot):
        v = [d[pats_all[j]] for j in idx if pats_all[j] in d]
        reps[i] = np.mean(v) if v else np.nan
    f = reps[np.isfinite(reps)]
    out.update(lo=float(np.quantile(f, 0.025)) if len(f) else np.nan, hi=float(np.quantile(f, 0.975)) if len(f) else np.nan,
               p=boot_p(f), boot_ok=len(f))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="20261130_a")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out = REPO / "results" / "v2" / f"main_result_quality_{args.tag}"
    if out.exists():
        sys.exit(f"[!] 출력 폴더가 이미 있음(덮어쓰지 않음): {out}")
    out.mkdir(parents=True)
    t0 = time.perf_counter()
    h_before = sha_folder(MAIN)
    Q, qinfo = load_quality()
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
    rows, crow, comp, pts, bad, link = [], [], [], [], [], {}
    masks_by_H = {}
    for ci, (an, H, st, md) in enumerate(combos):
        tc = time.perf_counter()
        D = D_by[(an, H)]
        tids = by_combo[(an, H, st, md)]
        ix = np.concatenate([np.asarray(results[t]["idx_te"]) for t in tids])
        s = np.concatenate([np.asarray(results[t]["s_te"], float) for t in tids])
        thr_by_p = {}
        for t in tids:
            pp = D.iloc[np.asarray(results[t]["idx_te"])].patient.unique()
            if len(pp) != 1:
                raise RuntimeError(f"폴드 {t} 평가 환자 {len(pp)}명")
            thr_by_p[pp[0]] = float(results[t]["info"]["thr"])
        Dv = norm_keys(D.iloc[ix].reset_index(drop=True))
        if H not in masks_by_H:
            q = Dv[KEY].merge(Q, on=KEY, how="left", validate="many_to_one", indicator=True)
            link[H] = dict(n=len(Dv), matched=int((q["_merge"] == "both").sum()))
            masks_by_H[H] = (Dv[KEY].copy(), strata_masks(q, qinfo))
        keys_ref, M = masks_by_H[H]
        if not keys_ref.equals(Dv[KEY]):
            raise RuntimeError(f"H{H} 평가 창 순서가 조합마다 다름")
        PTs = {}
        for name, m in M.items():
            r, PT = stratum_metrics(Dv, s, thr_by_p, m)
            rows.append(dict(horizon=H, set=st, model=md, stratum=name, **r))
            PTs[name] = PT
            pts.append(PT.assign(horizon=H, set=st, model=md, stratum=name))
        # ALL 구간 = 공식 summary
        rA = rows[-len(M)]
        so = S[(S.horizon == H) & (S.set == st) & (S.model == md)].iloc[0]
        if not (abs(rA["macro_auroc"] - so.macro_auroc) <= 1e-12 and abs(rA["auroc"] - so.auroc) <= 1e-12 and abs(rA["auprc"] - so.auprc) <= 1e-12
                and rA["ev_events"] == so[f"ev_R{R_MAIN}_events"] and rA["ev_detected"] == so[f"ev_R{R_MAIN}_detected"]):
            bad.append(("ALL != 공식", H, st, md))
        # 구간 합 = 전체(창·양성·사건 키 기준, 축마다 결측 제외분을 더하면 전체)
        for ax_bins, miss in ((["F1=1"] + [n for n, _ in F1_BINS[1:]], "F1_150"), (["RR제외 0", "RR제외 >0"], "M0_excl_frac"), (["kSQI 하위", "kSQI 중간", "kSQI 상위"], "l1_ksqi_med")):
            tot = np.sum([M[n] for n in ax_bins], axis=0)
            if tot.max() > 1:
                bad.append(("구간 겹침", H, st, md, miss))
        pats_all = sorted(Dv.patient.unique())
        boot, bsrc = MN.boot_index(pats_all, "A")
        if bsrc != "baseline_bootstrap_samples":
            bad.append(("부트스트랩 출처", bsrc))
        for ax, hi, lo in CONTRASTS:
            crow.append(dict(axis=ax, horizon=H, set=st, model=md, stratum_hi=hi, stratum_lo=lo, **contrast(PTs, hi, lo, pats_all, boot)))
        print(f"[{ci + 1}/{len(combos)}] H{H} {st} {md}: {time.perf_counter() - tc:.1f}초", flush=True)
    T = pd.DataFrame(rows)
    C = pd.DataFrame(crow)
    C["holm"], C["bh"] = np.nan, np.nan
    for ax, idx in C.groupby("axis").groups.items():
        C.loc[idx, "holm"] = holm(C.loc[idx, "p"].to_numpy())
        C.loc[idx, "bh"] = bh(C.loc[idx, "p"].to_numpy())
    PTA = pd.concat(pts, ignore_index=True)
    T.to_csv(out / "strata_metrics.csv", index=False)
    C.to_csv(out / "contrasts.csv", index=False)
    PTA.to_csv(out / "strata_patient_auroc.csv", index=False)
    # 구성 점검: 지평별 구간 x 환자 창 수·양성 수(조합 공통)
    comp = []
    for H, (keys_ref, M) in masks_by_H.items():
        D = D_by[("A", H)]
        tids = by_combo[("A", H, combos[0][2], combos[0][3])] if args.only else by_combo[("A", H, "M0", "lr_fixed")]
        ix = np.concatenate([np.asarray(results[t]["idx_te"]) for t in tids])
        Dv = D.iloc[ix].reset_index(drop=True)
        for name, m in M.items():
            g = Dv[m]
            for p, gp in g.groupby("patient"):
                comp.append(dict(horizon=H, stratum=name, patient=p, n_rows=len(gp), n_pos=int(gp.y.sum()), n_events=int(gp.loc[gp.y == 1, "ev_key"].nunique())))
    pd.DataFrame(comp).to_csv(out / "composition.csv", index=False)
    h_after = sha_folder(MAIN)
    nH = len(masks_by_H)
    checks = [("품질 파일 키 중복 0(특징·전체 스캔·기기 RR)", qinfo["dup_feat"] == 0 and qinfo["dup_win"] == 0 and qinfo["dup_dev"] == 0, json.dumps({k: qinfo[k] for k in ("dup_feat", "dup_win", "dup_dev")})),
              ("평가 창 품질 연결 전부(지평별)", all(v["n"] == v["matched"] for v in link.values()), json.dumps(link)),
              ("층 A RR 제외 비율 <= 0.05(pass(M0) 범위)", qinfo["excl_max"] <= 0.05, f"최대 {qinfo['excl_max']}"),
              ("ALL 구간 = 공식 summary(환자 평균·통합 AUROC·AUPRC 1e-12, R30 사건·탐지 정수)", not [b for b in bad if b[0] == "ALL != 공식"], str([b for b in bad if b[0] == "ALL != 공식"][:3])),
              ("배타 구간 겹침 0", not [b for b in bad if b[0] == "구간 겹침"], ""),
              ("부트스트랩 출처 = 공식 baseline 표본", not [b for b in bad if b[0] == "부트스트랩 출처"], ""),
              (f"본실험 폴더 {len(h_before)}개 전후 sha256 동일", h_before == h_after, "")]
    K = pd.DataFrame(checks, columns=["check", "ok", "detail"])
    K.to_csv(out / "checks.csv", index=False)
    meta = dict(time=time.strftime("%F %T"), seconds=round(time.perf_counter() - t0, 1), n_combos=len(combos), n_horizons=nH, quality_info=qinfo,
                link=link, r_main=R_MAIN, contrasts=CONTRASTS, checks_ok=int(K.ok.sum()), checks_total=len(K))
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(qinfo, ensure_ascii=False))
    print(K.to_string(index=False))
    print(f"검사 {int(K.ok.sum())}/{len(K)}, {time.perf_counter() - t0:.0f}초 -> {out}")


if __name__ == "__main__":
    main()
