# v2 첫 AI 모델 학습 데이터 구성(2026-11-21 CJ 승인): HRV 특징 창(층 A·B, M0)에 지평별 라벨을 메모리에서 붙이고
# 기존 집계(label_yield_20261120_a, hrv_features_20261120_a)와 수가 같은지 검증한다.
#
# 라벨 조건(기존 정의 그대로, 새 기준 없음):
#   main_R30_X30io_D1p : 사건 P3 G1 R30, 회복기 제외 X30 입력 겹침(input_overlap), 음성 D1'(주 분석)
#   sens_none_X0_D1    : 병합 없음, X0(회복기 제외 없음), 음성 D1(민감도)
#   sens_R30_X30io_D2  : 주 분석과 같고 음성만 D2(D1에서 사건 [시작-120분, 끝+60분] 근처 제외, 민감도)
#   고정: <= 70 mg/dL, N15, A_pending, strict7.5, B_flag, 최근 CGM 5분, 입력 [t-5분, t), 시각 이동 없음.
#   예측 지평 H15·H30·H45·H60 각각(지평 = (t, t+H] 안 신규 사건 시작, unit4_availability.classify_times 그대로).
# 사건 번호: 양성 시점 t가 가리키는 다음 사건(시작 확실한 사건 시작 시각 정렬 순서, 환자 안 번호). label_yield와 같은 방식.
# 기존 함수만 import(pilot_event_def, unit4_availability, ecg_cgm_availability, label_yield_compare). 기존 파일 수정 없음.
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\features\model_dataset.py selftest
#   .venv\Scripts\python.exe -B scripts\features\model_dataset.py run --tag 20261121_a [--patients physiocgm/<환자ID>]
#   출력: results/v2/model_dataset_<tag>/(counts_by_condition.csv, counts_by_patient.csv, checks.csv, report.md, run_info.json)
#   폴더가 있으면 중단(덮어쓰기 없음). 다른 스크립트는 build_dataset()을 import해 메모리에서 쓴다.
# 저장하지 않음: 예측 시점별 라벨(학습 라벨이 될 수 있어 집계 수만), ECG 본문, 보호 자료

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import constants_v2 as C  # noqa: E402
import unit4_availability as U  # noqa: E402
import pilot_event_def as P  # noqa: E402
import ecg_cgm_availability as A  # noqa: E402
import label_yield_compare as LY  # noqa: E402

RES = REPO_ROOT / "results" / "v2"
FEATURES = REPO_ROOT / "data" / "processed" / "v2" / "hrv_features_20261120_a" / "features.csv.gz"
LY_RUN = RES / "label_yield_20261120_a"
HRV_RUN = RES / "hrv_features_20261120_a"
MIN_NS = U.MIN_NS
HORIZONS = tuple(C.HORIZONS_MIN)
MAIN_FEATS = ("MeanNN", "SDNN", "RMSSD", "pNN50", "SD2")   # hrv_features.MAIN_FEATS와 같은 주 분석 5개
EXTRA_FEATS = ("SD1",)                                     # 후속 비교용(이번 단계 모델 입력 아님)
COND_SETS = {
    "main_R30_X30io_D1p": dict(cond="P3_R30", X=30, xmode="input_overlap", neg="D1p"),
    "sens_none_X0_D1": dict(cond="none", X=0, xmode="input_overlap", neg="D1p"),
    "sens_R30_X30io_D2": dict(cond="P3_R30", X=30, xmode="input_overlap", neg="D2"),
}


# ============================================================ 특징
def load_features(path=FEATURES):
    """HRV 특징 표에서 필요한 열만 읽고 창 시작 w0(ns)를 붙인다. 출력: DataFrame(행 = 창)."""
    cols = ["dataset", "patient", "session", "t_start", "tier"] + [f"M0_{f}" for f in MAIN_FEATS + EXTRA_FEATS]
    F = pd.read_csv(path, usecols=cols, dtype={"patient": str})
    F["w0"] = pd.to_datetime(F["t_start"]).to_numpy("datetime64[ns]").astype("int64")
    dup = F.duplicated(["dataset", "patient", "w0"]).sum()
    if dup:
        raise ValueError(f"같은 환자·창 시작 중복 {dup}건(대응이 모호해 중단)")
    return F.reset_index(drop=True)


# ============================================================ 라벨 조립(합성 시험과 공용)
def assemble_labels(res, ex, near, neg_rule):
    """시점 결과(res)와 회복기 제외(ex), 사건 근처(near)로 라벨을 정한다.
    1 = 양성(회복기 제외 아님), 0 = 음성(D1': 회복기 제외 아님, D2: 추가로 사건 근처 아님), -1 = 학습·평가 대상 아님.
    입력: 같은 길이의 배열들, neg_rule "D1p" 또는 "D2". 출력: int8 배열."""
    y = np.full(len(res), -1, dtype=np.int8)
    y[(res == "positive") & ~ex] = 1
    negm = (res == "negative") & ~ex
    if neg_rule == "D2":
        negm &= ~near
    y[negm] = 0
    return y


# ============================================================ 환자 1명
def patient_labels(ds, p, Fp, obs, wp, horizons=HORIZONS):
    """환자 1명의 창(Fp)에 조건·지평별 라벨을 붙인다(메모리). 출력: (라벨 행 DataFrame, 대조용 부가 정보 dict)."""
    cg = P.prepare(obs, LY.MODE, LY.GAP, LY.CLOCK, wp)
    T = U.grid_times(np.unique(obs["time"].to_numpy("datetime64[ns]").astype("int64")))
    fmap = pd.Series(np.arange(len(Fp)), index=Fp["w0"].to_numpy("int64"))
    j = fmap.reindex(T - C.ECG_INPUT_MIN * MIN_NS).to_numpy()
    has = ~np.isnan(j)
    ji = np.where(has, j, 0).astype(int)
    out, extra = [], {}
    cache = {}
    for cs, spec in COND_SETS.items():
        if spec["cond"] not in cache:
            d = P.units_df(P.build_variant(cg, LY.N_PERSIST, LY.CONDS[spec["cond"]], {}))
            q = d["qual"].to_numpy()
            yes, rec = q == "yes", d["end_status"].to_numpy() == "recovered"
            oy = np.sort(d["onset"].to_numpy("int64")[yes & (d["start_uncertain"].to_numpy() == "")])
            ends = np.sort(d["end_time"].to_numpy("int64")[yes & rec])
            cache[spec["cond"]] = dict(d=d, q=q, oy=oy, ends=ends, near=A.near_event(T, d, yes))
        c = cache[spec["cond"]]
        ex = LY.recovery_mask(T, c["ends"], spec["X"], spec["xmode"])
        evid = np.searchsorted(c["oy"], T, "right")
        for H in horizons:
            res = U.classify_times(T, cg["pt"], cg["ps"], cg["seg"], c["d"], c["q"], LY.RECENT, H)
            y = assemble_labels(res, ex, c["near"], spec["neg"])
            m = has & (y >= 0)
            k = ji[m]
            ev = np.where(y[m] == 1, evid[m], -1)
            onset = np.full(len(ev), -1, dtype="int64")
            okv = (ev >= 0) & (ev < len(c["oy"]))
            onset[okv] = c["oy"][ev[okv]]
            out.append(pd.DataFrame(dict(dataset=ds, patient=p, cond_set=cs, horizon=H, row=Fp.index.to_numpy()[k],
                                         t=T[m], tier=Fp["tier"].to_numpy()[k], y=y[m], event=ev, event_onset=onset)))
            if spec["neg"] == "D2":
                # D2 근처 범위가 회복기 제외 범위를 포함하는지(포함하면 X0 D2 수 = X30 D2 수)
                neg0 = (res == "negative") & has & ~c["near"]
                extra[(cs, H)] = dict(d2_x0=neg0, d2_x30=neg0 & ~ex, tier=np.where(has, Fp["tier"].to_numpy()[ji], ""))
    return pd.concat(out, ignore_index=True), extra


def build_dataset(F=None, patients=None, horizons=HORIZONS, verbose=True):
    """모든(또는 지정) 환자의 라벨 행을 만든다(메모리, 저장 안 함).
    입력: F(load_features 결과, 없으면 읽음), patients([(dataset, patient)] 또는 None). 출력: (F, 라벨 DataFrame, 부가 정보, 실패 목록)."""
    if F is None:
        F = load_features()
    obs_all, _ = P.load_unit4()
    win, _ = P.load_clock_windows(LY.CLOCK_TAG)
    parts, extra, fails = [], {}, []
    for (ds, p), Fp in F.groupby(["dataset", "patient"], sort=True):
        if patients and (ds, p) not in patients:
            continue
        try:
            obs = obs_all[(obs_all["dataset"] == ds) & (obs_all["patient"] == p)].drop(columns=["dataset", "patient"]).reset_index(drop=True)
            wp = win[(win["dataset"] == ds) & (win["patient"] == p)].reset_index(drop=True)
            L, ex = patient_labels(ds, p, Fp, obs, wp, horizons)
            parts.append(L)
            extra.update({(ds, p) + k: v for k, v in ex.items()})
            if verbose:
                print(f"  {ds}/{p}: 라벨 행 {len(L)}", flush=True)
        except Exception as e:  # 다음 환자로 진행하되 실패는 기록·출력
            fails.append(dict(dataset=ds, patient=p, error=f"{type(e).__name__}: {e}"))
            print(f"  [실패] {ds}/{p}: {type(e).__name__}: {e}", flush=True)
    L = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return F, L, extra, fails


# ============================================================ 집계
def count_rows(L, by):
    """라벨 행을 by로 묶어 양성 창·독립 사건·음성 창·양성 환자 수를 센다. 출력: DataFrame."""
    W = L.assign(is_pos=(L["y"] == 1).astype(int), is_neg=(L["y"] == 0).astype(int),
                 ev_key=np.where(L["y"] == 1, L["dataset"].astype(str) + "/" + L["patient"].astype(str) + ":" + L["event"].astype(str), None),
                 pos_pat=np.where(L["y"] == 1, L["dataset"].astype(str) + "/" + L["patient"].astype(str), None))
    g = W.groupby(by, sort=True)
    return pd.DataFrame(dict(n_pos=g["is_pos"].sum(), n_events=g["ev_key"].nunique(), n_neg=g["is_neg"].sum(),
                             n_patients_with_pos=g["pos_pat"].nunique())).reset_index()


# ============================================================ 대조
def reproduce_checks(L, extra):
    """기존 집계와 같은지 대조한다. 출력: 검사 행 목록(check, target, expected, got, ok)."""
    ck = []

    def add(name, target, exp, got):
        ck.append(dict(check=name, target=target, expected=exp, got=got, ok=bool(exp == got)))
    yb = pd.read_csv(LY_RUN / "yield_by_condition.csv")
    pyy = pd.read_csv(LY_RUN / "patient_yield.csv", dtype={"patient": str})
    A_ = L[L["tier"] == "A"]
    cd = count_rows(A_, ["dataset", "cond_set", "horizon"]).set_index(["dataset", "cond_set", "horizon"])
    cp = count_rows(A_, ["dataset", "patient", "cond_set", "horizon"]).set_index(["dataset", "patient", "cond_set", "horizon"])
    for cs in ("main_R30_X30io_D1p", "sens_none_X0_D1"):
        s = COND_SETS[cs]
        for ds in ("physiocgm", "d1namo"):
            for H in HORIZONS:
                r = yb[(yb.dataset == ds) & (yb.cond == s["cond"]) & (yb.horizon_min == H) & (yb.ecg == "hrv") & (yb.X == s["X"]) & (yb.xmode == s["xmode"])]
                if len(r) != 1 or (ds, cs, H) not in cd.index:
                    add(f"label_yield_{cs}", f"{ds} H{H}", "1행", f"{len(r)}행"); continue
                r, g = r.iloc[0], cd.loc[(ds, cs, H)]
                add(f"label_yield_{cs}", f"{ds} H{H}",
                    (int(r.n_pos_t), int(r.n_events), int(r.n_neg_d1prime), int(r.n_patients_with_pos)),
                    (int(g.n_pos), int(g.n_events), int(g.n_neg), int(g.n_patients_with_pos)))
        # 환자별(양성 창·사건·음성)
        sub = pyy[(pyy.cond == s["cond"]) & (pyy.ecg == "hrv") & (pyy.X == s["X"]) & (pyy.xmode == s["xmode"])]
        nd = 0
        for _, r in sub.iterrows():
            k = (r.dataset, r.patient, cs, r.horizon_min)
            got = tuple(int(x) for x in cp.loc[k, ["n_pos", "n_events", "n_neg"]]) if k in cp.index else (0, 0, 0)
            nd += got != (int(r.n_pos_t), int(r.n_events), int(r.n_neg_d1prime))
        add(f"label_yield_patient_{cs}", "환자 x 지평(불일치 행 수)", 0, int(nd))
    # D2: 음성 수 = label_yield n_neg_d2(X0 기준), 그리고 X30 회복기 제외가 D2 범위 안에 포함되는지
    for ds in ("physiocgm", "d1namo"):
        for H in HORIZONS:
            r = yb[(yb.dataset == ds) & (yb.cond == "P3_R30") & (yb.horizon_min == H) & (yb.ecg == "hrv") & (yb.X == 0) & (yb.xmode == "t_only")]
            g = cd.loc[(ds, "sens_R30_X30io_D2", H)] if (ds, "sens_R30_X30io_D2", H) in cd.index else None
            add("label_yield_D2_neg", f"{ds} H{H}", int(r.iloc[0].n_neg_d2) if len(r) else None, int(g.n_neg) if g is not None else None)
            gm = cd.loc[(ds, "main_R30_X30io_D1p", H)] if (ds, "main_R30_X30io_D1p", H) in cd.index else None
            add("D2_pos_eq_main_pos", f"{ds} H{H}", int(gm.n_pos) if gm is not None else None, int(g.n_pos) if g is not None else None)
    n_bad = 0
    for k, v in extra.items():
        ta = v["tier"] == "A"
        n_bad += int((v["d2_x0"] & ta).sum() != (v["d2_x30"] & ta).sum())
    add("D2_contains_X30_recovery", "환자 x 지평(D2 X0 != D2 X30인 경우 수)", 0, n_bad)
    # 층 A·B H30: hrv_features label_link_h30.csv
    lk = pd.read_csv(HRV_RUN / "label_link_h30.csv", dtype={"patient": str})
    cmap = {"none_X0": "sens_none_X0_D1", "R30_X30io": "main_R30_X30io_D1p"}
    L30 = L[L["horizon"] == 30]
    nd = 0
    for _, r in lk.iterrows():
        cs = cmap[r.cond]
        g = L30[(L30.dataset == r.dataset) & (L30.patient == r.patient) & (L30.cond_set == cs) & (L30.tier == r.tier)]
        yv = 1 if r.outcome == "positive" else 0
        gg = g[g.y == yv]
        nw = len(gg)
        ne = len(gg["event"].unique()) if yv == 1 else None
        exp_e = int(r.n_events) if yv == 1 else None
        nd += (nw != int(r.n_windows)) or (yv == 1 and ne != exp_e)
    add("hrv_label_link_h30_tierAB", "환자 x 조건 x 결과 x 층(불일치 행 수)", 0, int(nd))
    add("label_values", "y in {0,1}", True, bool(L["y"].isin([0, 1]).all()))
    add("positive_has_event", "양성 행 사건 번호 >= 0", True, bool((L.loc[L.y == 1, "event"] >= 0).all()))
    return ck


# ============================================================ 보고
def write_report(out, cnt, ck, info):
    """집계와 검사 결과를 report.md로 쓴다."""
    lines = [f"# 모델 학습 데이터 구성 ({info['tag']})", "",
             "> 라벨은 메모리에서만 만들고 시점별 라벨은 저장하지 않았다. 기존 사건 정의·품질 기준 변경 없음. ECG–CGM 분 단위 동기화 미검증.",
             f"> 검사 {info['checks_pass']}/{info['checks_total']} 일치, 실패 환자 {info['n_failed']}건, {info['seconds']}초.", "",
             "## 1. 조건·지평·층별 데이터량", "",
             "| dataset | cond_set | horizon | tier | n_pos | n_events | n_patients_with_pos | n_neg | pos_rate(%) |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in cnt.iterrows():
        rate = 100 * r.n_pos / (r.n_pos + r.n_neg) if (r.n_pos + r.n_neg) else float("nan")
        lines.append(f"| {r.dataset} | {r.cond_set} | H{r.horizon} | {r.tier} | {r.n_pos:,} | {r.n_events:,} | {r.n_patients_with_pos} | {r.n_neg:,} | {rate:.2f} |")
    lines += ["", "## 2. 검사", "", "| check | target | expected | got | ok |", "|---|---|---|---|---|"]
    for r in ck:
        lines.append(f"| {r['check']} | {r['target']} | {r['expected']} | {r['got']} | {r['ok']} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    """전체(또는 지정) 환자 라벨을 만들고 대조·집계만 새 폴더에 저장한다."""
    out = RES / f"model_dataset_{args.tag}"
    if out.exists():
        sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {out}")
    t0 = time.time()
    pts = [tuple(x.split("/")) for x in args.patients.split(",")] if args.patients else None
    F, L, extra, fails = build_dataset(patients=pts)
    ck = reproduce_checks(L, extra) if not pts else []
    cnt = count_rows(L, ["dataset", "cond_set", "horizon", "tier"])
    cpat = count_rows(L, ["dataset", "patient", "cond_set", "horizon", "tier"])
    out.mkdir(parents=True)
    cnt.to_csv(out / "counts_by_condition.csv", index=False, encoding="utf-8")
    cpat.to_csv(out / "counts_by_patient.csv", index=False, encoding="utf-8")
    pd.DataFrame(ck).to_csv(out / "checks.csv", index=False, encoding="utf-8")
    info = dict(tag=args.tag, patients=args.patients or "all", n_label_rows=len(L), n_failed=len(fails), failures=fails,
                checks_pass=sum(r["ok"] for r in ck), checks_total=len(ck), seconds=round(time.time() - t0, 1),
                cond_sets=COND_SETS, horizons=list(HORIZONS), main_feats=list(MAIN_FEATS), inputs=[str(FEATURES.relative_to(REPO_ROOT)),
                str(LY_RUN.relative_to(REPO_ROOT)), str(HRV_RUN.relative_to(REPO_ROOT))],
                python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__)
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    write_report(out, cnt, ck, info)
    print(f"완료: 라벨 행 {len(L)}, 실패 환자 {len(fails)}, 검사 {info['checks_pass']}/{info['checks_total']}, {info['seconds']}초 -> {out}")
    if fails or info["checks_pass"] != info["checks_total"]:
        sys.exit(1)


def selftest():
    """합성 자료로 라벨 조립 규칙(양성·음성·회복기 제외·D2·대상 아님)과 사건 번호 방식을 확인한다. 실패가 있으면 1."""
    fails = []

    def ok(name, cond):
        print(("[OK] " if cond else "[실패] ") + name)
        if not cond:
            fails.append(name)
    res = np.array(["positive", "positive", "negative", "negative", "negative", "in_event", "positive_start_uncertain", "undecidable_gap"], dtype=object)
    ex = np.array([False, True, False, True, False, False, False, False])
    near = np.array([False, False, True, False, False, False, False, False])
    y1 = assemble_labels(res, ex, near, "D1p")
    ok("D1': 양성 1, 회복기 제외 양성 -1, 음성 0, 회복기 제외 음성 -1", list(y1[:5]) == [1, -1, 0, -1, 0])
    ok("in_event·시작 불확실·판정 불가는 대상 아님(-1)", list(y1[5:]) == [-1, -1, -1])
    y2 = assemble_labels(res, ex, near, "D2")
    ok("D2: 사건 근처 음성만 추가 제외", list(y2[:5]) == [1, -1, -1, -1, 0])
    ok("D2: 양성은 D1'와 같음", bool(((y1 == 1) == (y2 == 1)).all()))
    oy = np.array([100, 200, 300])
    T = np.array([50, 100, 150, 250, 400])
    ok("사건 번호 = 다음 사건(searchsorted right)", list(np.searchsorted(oy, T, "right")) == [0, 1, 1, 2, 3])
    L = pd.DataFrame(dict(dataset="d", patient=["a", "a", "a", "b"], cond_set="c", horizon=30, y=[1, 1, 0, 1], event=[0, 0, -1, 0]))
    c = count_rows(L, ["dataset", "cond_set", "horizon"]).iloc[0]
    ok("집계: 사건은 환자 안 번호로 구분(a:0, b:0 = 2개)", (c.n_pos, c.n_events, c.n_neg, c.n_patients_with_pos) == (3, 2, 1, 2))
    ok("조건 세트 3개·지평 4개", len(COND_SETS) == 3 and HORIZONS == (15, 30, 45, 60))
    n = 7
    print(f"selftest {('통과' if not fails else '실패')}: {n - len(fails)}/{n}")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description="v2 모델 학습 데이터 구성(라벨 메모리, 집계·대조만 저장)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--patients", default="")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    run(a)


if __name__ == "__main__":
    main()
