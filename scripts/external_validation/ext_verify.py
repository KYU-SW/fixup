# D1NAMO 외부 검증(model_nested ext) 검증 도구(2026-11-30, v128 설계). 연구 코드 4개는 import만 하고 수정하지 않는다.
#
# 검사(v128 사전 기준):
#   P1 계산 코드 sha = 본실험 run_info code_sha
#   P2 학습 환자 = PhysioCGM 층 A 10명, 평가 환자 ⊆ D1NAMO, 전처리 적합 행 = PhysioCGM 층 A 학습 행
#   P3 모델 입력 열 = 입력 구성 표 순서, 금지 열 없음, 적합 모델 입력 차원 = 열 수 + 결측 표시 열 수
#   P4 저장 설정으로 PhysioCGM 학습 행에 다시 적합한 D1NAMO 점수(층 A·B) = checkpoint(1e-12)
#      (고정 LR은 sklearn으로 따로 짠 전처리·모델로도 재계산해 차이를 보고, 참고)
#   P5 선택 설정의 내부 LOSO 폴드 밖 점수 재계산 -> 학습 음성 90% 분위수 = checkpoint 임계값(1e-12)  (--p5, 파일럿만)
#   P6 D1NAMO 차단: D1NAMO 행을 빼거나 D1NAMO 특징을 섞어 다시 돌려도 설정·임계값·내부 점수·trial 같음(H30 M0 고정·튜닝 LR, --p6)
#   P7 지표 독립 재계산(통합·환자 평균 AUROC, AUPRC, Lift, Brier, 창 특이도) = summary(1e-12), 사건 재계산 = checkpoint
#   P8 실행 전후 해시(본실험 폴더·동결 자료·특징·입력 구성·라벨·연구 코드) 동일
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\external_validation\ext_verify.py hash --out results\v2\ext_verify_20261130_pilot\hash_before.json
#   .venv\Scripts\python.exe -B scripts\external_validation\ext_verify.py check --run model_nested_ext_pilot_20261130 --tag 20261130_pilot
#       --hash-before results\v2\ext_verify_20261130_pilot\hash_before.json --p5 --p6
#   출력: results/v2/ext_verify_<tag>/(checks.csv, task_checks.csv, hash_after.json). 폴더의 같은 이름 파일은 이 도구의 출력만이다.

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import event_eval as EE  # noqa: E402
import model_nested as MN  # noqa: E402
import model_report as MR  # noqa: E402

RES = REPO / "results" / "v2"
MAIN = RES / "model_nested_main_A_20261127"
TOL = 1e-12
# 해시 대상: 본실험 결과, 동결 자료·라벨·특징, 입력 구성, 연구 코드 4개
HASH_DIRS = [MAIN, MN.FROZEN, MN.F1_DIR, MN.F2_DIR, MN.PROC / "labels_final_20261125_a"]
HASH_FILES = [MN.FEATSET_CSV] + [next((REPO / "scripts").rglob(f)) for f in MN.CODE_FILES]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hash_all():
    """보호 대상 파일 sha256. 출력: dict(상대 경로 -> sha256)."""
    out = {}
    for d in HASH_DIRS:
        for p in sorted(d.rglob("*")):
            if p.is_file():
                out[str(p.relative_to(REPO))] = sha_file(p)
    for p in HASH_FILES:
        out[str(p.relative_to(REPO))] = sha_file(p)
    return out


def parse_tid(tid):
    """작업 id -> (지평, 집합, 모델)."""
    p = tid.split("_")
    return int(p[1][1:]), p[2], "_".join(p[3:-1])


def lr_independent(Xtr, ytr, Xev_list, cols):
    """고정 LR을 sklearn으로 따로 재구성(로그 화이트리스트 -> 학습 중앙값 대체 + 결측 표시 -> 표준화 -> LR C 1 balanced).
    출력: 점수 배열 목록."""
    logc = [c for c in cols if c in MN.LOG_FEATS]

    def tf(X):
        A = X[cols].to_numpy(float, copy=True)
        for c in logc:
            j = cols.index(c)
            v = A[:, j]
            bad = ~np.isfinite(v) | (v <= 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                A[:, j] = np.where(bad, np.nan, np.log(np.where(bad, 1.0, v)))
        return A
    A = tf(Xtr)
    med = np.nanmedian(A, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    ind = np.flatnonzero(np.isnan(A).any(axis=0))

    def fin(B):
        nan = np.isnan(B)
        Z = np.where(nan, med, B)
        return Z, nan[:, ind].astype(float)
    Z, I = fin(A)
    sc = StandardScaler().fit(Z)
    m = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=2000).fit(np.hstack([sc.transform(Z), I]), ytr)
    out = []
    for X in Xev_list:
        Zb, Ib = fin(tf(X))
        out.append(m.predict_proba(np.hstack([sc.transform(Zb), Ib]))[:, 1] if len(X) else np.zeros(0))
    return out


def macro_auroc(y, s, pats, ev):
    """평가 가능(평가 불가 아님) 환자 AUROC 평균. 출력: (값, 평가 가능 환자 수)."""
    st = MN.patient_status_arrays(y, ev, pats)
    a = [roc_auc_score(y[pats == p], s[pats == p]) for p, v in st.items() if v[3] != MR.STATUS_NOT_EVAL]
    return (float(np.mean(a)) if a else np.nan), len(a)


def events_recalc(Dte, s, thr):
    """사건 지표 재계산(환자별 시간순 patient_eval 합). 출력: dict(R -> 합)."""
    out = {}
    for R in MN.REFRACT:
        tot = dict(n_events=0, n_detected=0, n_fired=0, n_true_alarm=0, n_false_alarm=0, neg_hours=0.0)
        for p, g in Dte.assign(_s=s).groupby("patient", sort=True):
            g = g.sort_values("t_ns", kind="mergesort")
            sm, _ = EE.patient_eval(g.t_ns.to_numpy("int64"), g.y.to_numpy(int), g.ev_key.to_numpy(object),
                                    g.onset_ns.to_numpy("int64"), g._s.to_numpy(float), thr, R)
            tot["n_events"] += sm["n_events_eval"]
            tot["n_detected"] += sm["n_detected"]
            for k in ("n_fired", "n_true_alarm", "n_false_alarm"):
                tot[k] += sm[k]
            tot["neg_hours"] += sm["neg_hours"]
        out[str(R)] = tot
    return out


def check(args):
    run_dir = RES / args.run
    out = RES / f"ext_verify_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    C, T = [], []

    def add(name, ok, detail=""):
        C.append(dict(check=name, ok=bool(ok), detail=str(detail)[:2000]))
        print(f"  [{'OK' if ok else '!'}] {name} {'' if ok else str(detail)[:300]}")
    main_sha = json.loads((MAIN / "run_info.json").read_text(encoding="utf-8"))["code_sha"]
    add("P1 계산 코드 sha = 본실험", MN.CODE_SHA == main_sha, f"{MN.CODE_SHA[:12]} vs {main_sha[:12]}")
    ck = sorted((run_dir / "checkpoints").glob("ext_H*.json"))
    tids = [p.stem for p in ck]
    Hs = sorted({parse_tid(t)[0] for t in tids})
    D_by, info_by, sets, fp_by = MN.prepare(["ext"], Hs, ["M0", "M1", "M2"])
    fs_order = MN.load_feature_sets()
    S = pd.read_csv(run_dir / "summary.csv") if (run_dir / "summary.csv").exists() else pd.DataFrame()
    phys10 = sorted(D_by[("ext", Hs[0])].query("dataset == 'physiocgm'").patient.unique())
    bad = {k: [] for k in ("P2", "P3", "P4", "P4b", "P5", "P7w", "P7e")}
    for tid in tids:
        H, st, m = parse_tid(tid)
        D = D_by[("ext", H)]
        cols = sets[st]
        h, r = MN.load_ckpt(run_dir, tid)
        fi = r["info"]
        tr, te, tb = MN.fold_masks(D, "ext", "ext")
        row = dict(task=tid, H=H, set=st, model=m)
        # P2
        trp = sorted(fi["train_patients"].split(","))
        tep = set(fi["test_patients"].split(","))
        d1 = set(D.loc[D.dataset == "d1namo", "patient"])
        p2 = (trp == phys10 and len(trp) == 10 and tep <= d1 and not (set(trp) & d1) and fi["prep_fit_rows"] == int(tr.sum())
              and bool(fi["prep_fit_index_eq_train"]) and fi["n_train"] == int(tr.sum())
              and set(D.loc[tr, "dataset"]) == {"physiocgm"} and set(D.loc[tr, "tier"]) == {"A"}
              and np.array_equal(r["idx_te"], np.flatnonzero(te)) and np.array_equal(r["idx_tb"], np.flatnonzero(tb)))
        row["P2"] = p2
        if not p2:
            bad["P2"].append(tid)
        # P3 + P4
        X = D[list(cols)]
        y = D.y.to_numpy(int)
        params = json.loads(fi["params"])
        pipe, (s_te, s_tb) = MN.fit_score(m, params, cols, X[tr], y[tr], [X[te], X[tb]])
        prep = pipe.named_steps["prep"]
        est = pipe.named_steps["model"]
        nin = getattr(est, "n_features_in_", None)
        # 모델 입력은 HRV 특징 열(M0_·NK_)만. 라벨·CGM·시각·환자·층 열이 섞이면 실패
        forb = [c for c in cols if not c.startswith(("M0_", "NK_")) or c in MN.FORBIDDEN_X]
        p3 = (list(cols) == fs_order[st] and list(prep.columns) == list(cols) and not forb
              and nin == len(cols) + len(prep.ind_idx_) and list(X.columns) == list(cols))
        row["P3"] = p3
        if not p3:
            bad["P3"].append(tid)
        d4 = max(float(np.max(np.abs(s_te - r["s_te"]))) if len(s_te) else 0.0,
                 float(np.max(np.abs(s_tb - r["s_tb"]))) if len(s_tb) else 0.0)
        row["P4_maxdiff"] = d4
        if not d4 <= TOL:
            bad["P4"].append(tid)
        if m == "lr_fixed":
            a_te, a_tb = lr_independent(X[tr], y[tr], [X[te], X[tb]], list(cols))
            d4b = max(float(np.max(np.abs(a_te - r["s_te"]))), float(np.max(np.abs(a_tb - r["s_tb"]))))
            row["P4b_indep_lr_maxdiff"] = d4b
            if not d4b <= 1e-9:
                bad["P4b"].append(tid)
        # P5
        if args.p5:
            ev = D.ev_key.to_numpy(object)
            P = D.patient.to_numpy(object)
            Xtr, ytr, evtr, Ptr = X[tr], y[tr], ev[tr], P[tr]
            b = MN.inner_cv(m, params, cols, Xtr, ytr, evtr, Ptr)
            if b["skipped"]:
                r2 = MN.inner_cv(m, params, cols, Xtr, ytr, evtr, Ptr, only=set(b["skipped"]))
                mm = np.isnan(b["oof"])
                b["oof"][mm] = r2["oof"][mm]
            thr5 = MN.threshold_q(b["oof"][ytr == 0])
            row["P5_thr_diff"] = abs(thr5 - fi["thr"])
            row["P5_inner_score_diff"] = abs(b["score"] - fi["inner_score"]) if np.isfinite(fi["inner_score"]) else np.nan
            if not (row["P5_thr_diff"] <= TOL and (not np.isfinite(row["P5_inner_score_diff"]) or row["P5_inner_score_diff"] <= TOL)):
                bad["P5"].append(tid)
        # P7 창 단위
        Dv = D.iloc[r["idx_te"]].reset_index(drop=True)
        s = r["s_te"]
        yv = Dv.y.to_numpy(int)
        mac, nev = macro_auroc(yv, s, Dv.patient.to_numpy(object), Dv.ev_key.to_numpy(object))
        ap = average_precision_score(yv, s)
        mine = dict(auroc=roc_auc_score(yv, s), auprc=ap, lift=ap / yv.mean(), brier=float(np.mean((s - yv) ** 2)), macro_auroc=mac,
                    test_spec=float(np.mean(s[yv == 0] < fi["thr"])), n_patients_evaluable=nev)
        row.update({f"my_{k}": v for k, v in mine.items()})
        if len(S):
            sr = S[(S.horizon == H) & (S.set == st) & (S.model == m) & (S.eval_set == "main")]
            if len(sr) != 1:
                bad["P7w"].append(f"{tid}: summary 행 {len(sr)}")
            else:
                sr = sr.iloc[0]
                dd = {k: abs(mine[k] - sr[k]) for k in ("auroc", "auprc", "lift", "brier", "macro_auroc", "test_spec")}
                row["P7_maxdiff"] = max(dd.values())
                if not (row["P7_maxdiff"] <= TOL and int(sr.n_patients_evaluable) == nev):
                    bad["P7w"].append(f"{tid}: {dd}")
        # P7 사건
        er = events_recalc(Dv, s, fi["thr"])
        evk = ("n_events", "n_detected", "n_fired", "n_true_alarm", "n_false_alarm")
        ok_e = all(er[R][k] == r["events"][R][k] for R in er for k in evk) and \
            all(abs(er[R]["neg_hours"] - r["events"][R]["neg_hours"]) <= 1e-9 for R in er)
        row["P7_events_ok"] = ok_e
        if not ok_e:
            bad["P7e"].append(tid)
        T.append(row)
        print(f"  {tid}: P2 {p2} P3 {p3} P4 {d4:.1e} " + (f"P5 thr {row.get('P5_thr_diff', np.nan):.1e} " if args.p5 else "")
              + f"P7 {row.get('P7_maxdiff', np.nan):.1e} ev {ok_e}")
    n = len(tids)
    add(f"P2 학습 = PhysioCGM 층 A 10명, 평가 ⊆ D1NAMO, 전처리 적합 = 학습 행({n}작업)", not bad["P2"], bad["P2"])
    add(f"P3 입력 열 = 입력 구성 순서, 금지 열 없음, 모델 입력 차원 일치({n}작업)", not bad["P3"], bad["P3"])
    add(f"P4 저장 설정 재적합 D1NAMO 점수(층 A·B) = checkpoint(1e-12, {n}작업)", not bad["P4"], bad["P4"])
    if any("P4b_indep_lr_maxdiff" in r for r in T):
        add("P4b(참고) 고정 LR 독립 재구성 점수 = checkpoint(1e-9)", not bad["P4b"],
            {r["task"]: r["P4b_indep_lr_maxdiff"] for r in T if "P4b_indep_lr_maxdiff" in r})
    if args.p5:
        add(f"P5 내부 폴드 밖 점수 재계산 임계값·내부 점수 = checkpoint(1e-12, {n}작업)", not bad["P5"], bad["P5"])
    if args.p6:
        p6 = p6_block(D_by, sets, Hs)
        add("P6 D1NAMO 차단(D1NAMO 제거·특징 섞기: 설정·임계값·내부 점수·trial 같음)", p6[0], p6[1])
    add(f"P7 지표 독립 재계산 = summary(1e-12, {n}작업)", not bad["P7w"] and len(S) > 0, bad["P7w"] or ("summary 없음" if not len(S) else ""))
    add(f"P7 사건 재계산(R15·30·60) = checkpoint({n}작업)", not bad["P7e"], bad["P7e"])
    if args.expect:
        add(f"작업 수 = {args.expect}, errors.csv 0행", n == args.expect and len(pd.read_csv(run_dir / "errors.csv")) == 0,
            f"작업 {n}, errors {len(pd.read_csv(run_dir / 'errors.csv'))}")
    if args.hash_before:
        hb = json.loads(Path(args.hash_before).read_text(encoding="utf-8"))
        ha = hash_all()
        (out / "hash_after.json").write_text(json.dumps(ha, indent=0), encoding="utf-8")
        diff = [k for k in set(hb) | set(ha) if hb.get(k) != ha.get(k)]
        add(f"P8 해시 전후 동일({len(ha)}개 파일)", not diff, diff[:20])
    pd.DataFrame(C).to_csv(out / "checks.csv", index=False, encoding="utf-8")
    pd.DataFrame(T).to_csv(out / "task_checks.csv", index=False, encoding="utf-8")
    sec = time.perf_counter() - t0
    k = pd.DataFrame(C)
    print(f"검사 {int(k.ok.sum())}/{len(k)}, {sec:.0f}초 -> {out}")
    return bool(k.ok.all())


def p6_block(D_by, sets, Hs):
    """P6: D1NAMO 행 제거·D1NAMO 특징 행 섞기 뒤 run_fold 결과(설정·임계값·내부 점수·trial)가 원래와 같은지.
    대상 = H30(없으면 첫 지평) M0 고정·튜닝 LR. 출력: (통과, 세부)."""
    H = 30 if 30 in Hs else Hs[0]
    D = D_by[("ext", H)]
    cols = sets["M0"]
    det, ok = {}, True
    rng = np.random.default_rng(MN.SEED)
    Dn = D[D.dataset == "physiocgm"].reset_index(drop=True)
    Ds = D.copy()
    q = np.flatnonzero((Ds.dataset == "d1namo").to_numpy())
    Ds.loc[Ds.index[q], cols] = Ds.loc[Ds.index[q], cols].to_numpy()[rng.permutation(len(q))]
    for m in ("lr_fixed", "lr_tuned"):
        base = MN.run_fold(D, cols, "ext", m, "ext")
        for lab, D2 in (("D1NAMO 제거", Dn), ("D1NAMO 특징 섞기", Ds)):
            r2 = MN.run_fold(D2, cols, "ext", m, "ext")
            same = (base["info"]["params"] == r2["info"]["params"] and base["info"]["thr"] == r2["info"]["thr"]
                    and (base["info"]["inner_score"] == r2["info"]["inner_score"]
                         or (np.isnan(base["info"]["inner_score"]) and np.isnan(r2["info"]["inner_score"])))
                    and json.dumps(base["trials"], default=str) == json.dumps(r2["trials"], default=str))
            det[f"{m} {lab}"] = same
            ok &= same
        # 섞은 쪽은 D1NAMO 점수만 달라지고(행 순서 섞임) PhysioCGM 쪽 정보는 같아야 한다
    return ok, det


def main():
    ap = argparse.ArgumentParser(description="D1NAMO 외부 검증 검증 도구")
    sp = ap.add_subparsers(dest="cmd", required=True)
    h = sp.add_parser("hash")
    h.add_argument("--out", required=True)
    c = sp.add_parser("check")
    c.add_argument("--run", required=True, help="results/v2 아래 실행 폴더 이름")
    c.add_argument("--tag", required=True)
    c.add_argument("--hash-before", default=None)
    c.add_argument("--p5", action="store_true")
    c.add_argument("--p6", action="store_true")
    c.add_argument("--expect", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "hash":
        p = Path(a.out)
        if not p.is_absolute():
            p = REPO / p
        if p.exists():
            raise SystemExit(f"[!] 이미 있음(덮어쓰기 금지): {p}")
        p.parent.mkdir(parents=True, exist_ok=True)
        hs = hash_all()
        p.write_text(json.dumps(hs, indent=0), encoding="utf-8")
        print(f"해시 {len(hs)}개 -> {p}")
    else:
        sys.exit(0 if check(a) else 1)


if __name__ == "__main__":
    main()
