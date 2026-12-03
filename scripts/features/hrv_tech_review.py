# v2 F1·F2 HRV 특징 기술적 신뢰성 종합 평가(2026-11-26 CJ 승인 범위 = 종합 평가·모델 입력 후보 설계안, 특징 제거 확정·모델 학습 없음).
#
# 무엇을 하나: 공식 산출물(F0 = frozen_20261125_c, F1 = features_F1_20261126_a, F2 = features_F2_20261126_a)과 검증 결과(민감도)를 읽기만 해서
#   특징별(F1 85개 + F2 10개 = 95개, 참고로 F0 M0 5개) 기술 특성을 한 표로 모은다.
#   - 계산 가능률·결측 사유(데이터셋 x 층), 상수·거의 상수
#   - 중복성: 환자 안 Spearman 상관(PhysioCGM 층 A, 환자별 계산 후 중앙값). 환자 간 수준 차이로 상관이 부풀지 않게 환자 안에서 잰다.
#   - 박동 변형 민감도: 절대 변화, 상대 변화, 표준화 변화(= |절대 변화| / 같은 환자 x 층의 특징 IQR) 셋을 따로 둔다.
#     상대 변화는 기저값이 크면 작아지므로(층 B) 신뢰성 지표로 쓰지 않고, 창 간 퍼짐 대비 크기인 표준화 변화를 주 비교값으로 쓴다.
#   - 신호 품질(층 B vs A)·내부 공백(공백 창 vs 공백 없는 창) 연관: 환자 안 중앙값 차이 / 층 A(또는 공백 없는 창) IQR. 연관이며 인과 아님.
# 라벨·CGM 파일은 열지 않는다. 입력 파일은 실행 전후 sha256으로 불변을 확인한다. 출력 폴더가 있으면 중단(덮어쓰기 없음).
# 후보 분류 규칙과 임계값은 제안값이며(CJ 결정 전), 특징을 제거하지 않는다. 모든 값을 표에 남겨 다른 임계값으로 다시 나눌 수 있게 한다.
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\features\hrv_tech_review.py --tag 20261126_a
#   출력: results/v2/hrv_tech_review_<tag>/(feature_review.csv, availability.csv, redundancy_pairs.csv, redundancy_groups.csv,
#         sensitivity_std.csv, quality_gap_shift.csv, input_hashes.json, report.md)

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import hrv_f1 as F1  # noqa: E402

PROC, RES = ROOT / "data" / "processed" / "v2", ROOT / "results" / "v2"
FROZEN = PROC / "frozen_20261125_c"
F1P, F2P = PROC / "features_F1_20261126_a", PROC / "features_F2_20261126_a"
F1R, F2R = RES / "hrv_f1_20261126_a", RES / "hrv_f2_20261126_a"
DATASETS = ["physiocgm", "d1namo"]
KEY = F1.KEY
F0_FEATS = ["MeanNN", "SDNN", "RMSSD", "pNN50", "SD2"]          # 기준 모델 5개(M0, 변경 없음)
F1_FEATS, F2_FEATS = list(F1.F1_FEATS), list(F1.FREQ_FEATS)
# 제안 임계값(CJ 결정 전, 표의 값으로 다시 나눌 수 있음)
DUP_RHO = 0.999        # 환자 안 |Spearman| 중앙값 >= 이 값이면 정의상 같거나 단조 변환(중복)
HIGH_RHO = 0.95        # 강한 중복(보고)
STD_SENS = 0.5         # 박동 1개 삭제·추가 중 큰 쪽의 표준화 변화 중앙값 >= 0.5 IQR이면 박동 민감(PhysioCGM 층 A 기준)
SHIFT_STD = 1.0        # 층 B - A 또는 공백 - 무공백 중앙값 차이 >= 1 IQR이면 품질·공백 연관 큼(정보)
MIN_GAP_WIN = 10       # 공백 비교에 쓰는 환자 x 층의 최소 공백 창 수

DEF = {  # 특징 정의(NK 0.2.13, 5분 창 기준 짧은 설명)
    "MeanNN": "NN 평균", "SDNN": "NN 표준편차", "SDANN1": "1분 구간 평균의 SD", "SDNNI1": "1분 구간 SD의 평균",
    "SDANN2": "2분 구간 평균의 SD", "SDNNI2": "2분 구간 SD의 평균", "SDANN5": "5분 구간 평균의 SD", "SDNNI5": "5분 구간 SD의 평균",
    "RMSSD": "연속 차이 제곱평균제곱근", "SDSD": "연속 차이 SD", "CVNN": "SDNN/MeanNN", "CVSD": "RMSSD/MeanNN",
    "MedianNN": "NN 중앙값", "MadNN": "NN 중앙절대편차", "MCVNN": "MadNN/MedianNN", "IQRNN": "NN 사분위범위",
    "SDRMSSD": "SDNN/RMSSD", "Prc20NN": "NN 20% 분위수", "Prc80NN": "NN 80% 분위수", "pNN50": "연속 차이 > 50 ms 비율",
    "pNN20": "연속 차이 > 20 ms 비율", "MinNN": "NN 최솟값", "MaxNN": "NN 최댓값", "HTI": "HRV 삼각 지수(히스토그램)",
    "TINN": "NN 히스토그램 삼각 보간 밑변", "SD1": "Poincaré 단축 SD", "SD2": "Poincaré 장축 SD", "SD1SD2": "SD1/SD2",
    "S": "Poincaré 타원 면적", "CSI": "SD2/SD1", "CVI": "log10(SD1 x SD2 x 16)", "CSI_Modified": "SD2^2/SD1",
    "PIP": "변곡점 비율(조각화)", "IALS": "가속·감속 구간 평균 길이 역수(조각화)", "PSS": "짧은 구간 비율(조각화)", "PAS": "교대 구간 비율(조각화)",
    "GI": "Guzik 비대칭 지수", "SI": "Slope 비대칭 지수", "AI": "Area 비대칭 지수", "PI": "Porta 비대칭 지수",
    "C1d": "SD1 감속 기여", "C1a": "SD1 가속 기여", "SD1d": "SD1 감속 성분", "SD1a": "SD1 가속 성분", "C2d": "SD2 감속 기여",
    "C2a": "SD2 가속 기여", "SD2d": "SD2 감속 성분", "SD2a": "SD2 가속 성분", "Cd": "전체 감속 기여", "Ca": "전체 가속 기여",
    "SDNNd": "SDNN 감속 성분", "SDNNa": "SDNN 가속 성분", "DFA_alpha1": "DFA 단기 기울기", "DFA_alpha2": "DFA 장기 기울기",
    "ApEn": "근사 엔트로피", "SampEn": "표본 엔트로피", "ShanEn": "Shannon 엔트로피", "FuzzyEn": "퍼지 엔트로피",
    "MSEn": "다중 척도 엔트로피", "CMSEn": "복합 다중 척도 엔트로피", "RCMSEn": "정제 복합 다중 척도 엔트로피",
    "CD": "상관 차원", "HFD": "Higuchi 프랙털 차원", "KFD": "Katz 프랙털 차원", "LZC": "Lempel-Ziv 복잡도",
    "Symbolic_EqualProb4_0V": "기호 패턴 0V 비율", "Symbolic_EqualProb4_1V": "기호 패턴 1V 비율",
    "Symbolic_EqualProb4_2LV": "기호 패턴 2LV 비율", "Symbolic_EqualProb4_2UV": "기호 패턴 2UV 비율",
    "ULF": "0~0.0033 Hz 파워(5분 창 계산 불가)", "VLF": "부분 VLF(min_f~0.04 Hz) 파워", "LF": "0.04~0.15 Hz 파워",
    "HF": "0.15~0.4 Hz 파워", "VHF": "0.4~0.5 Hz 파워", "TP": "제한 대역 합(부분 VLF~VHF)", "LFHF": "LF/HF",
    "LFn": "LF/TP", "HFn": "HF/TP", "LnHF": "ln(HF)"}
for a in ("1", "2"):
    for m, d in (("Width", "폭"), ("Peak", "정점"), ("Mean", "평균"), ("Max", "최대"), ("Delta", "델타"), ("Asymmetry", "비대칭"),
                 ("Fluctuation", "요동"), ("Increment", "증분")):
        DEF[f"MFDFA_alpha{a}_{m}"] = f"MFDFA alpha{a} 다중 프랙털 스펙트럼 {d}"


def family(f):
    """특징 계열(설명·보고용)."""
    if f in F2_FEATS:
        return "frequency"
    if f.startswith(("SDANN", "SDNNI")):
        return "time_segment"
    if f in F1.TIME_FEATS:
        return "time"
    if f in ("SD1", "SD2", "SD1SD2", "S", "CSI", "CVI", "CSI_Modified"):
        return "poincare"
    if f in ("PIP", "IALS", "PSS", "PAS"):
        return "fragmentation"
    if f in ("GI", "SI", "AI", "PI") or f[:2] in ("C1", "C2", "SD", "Cd", "Ca") and f.endswith(("d", "a")):
        return "asymmetry"
    if "DFA" in f:
        return "dfa_mfdfa"
    if "Symbolic" in f:
        return "symbolic"
    if f in ("CD", "HFD", "KFD", "LZC"):
        return "fractal_complexity"
    return "entropy"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(p, cols=None):
    return pd.read_csv(p, usecols=cols, dtype={"patient": str, "session": str, "record": str}, float_precision="round_trip")


def load_all():
    """F0·F1·F2 특징·사유와 공백 정보를 키로 합친 넓은 표(창 1행). 열 = F0_<f>, F1·F2 특징 이름, why_<f>, 공백 열."""
    out = []
    for ds in DATASETS:
        f0 = read(FROZEN / ds / "features_F0.csv.gz", KEY + ["tier"] + [f"M0_{f}" for f in F0_FEATS] + ["M0_excl_frac"])
        f1 = read(F1P / ds / "features_F1.csv.gz")
        r1 = read(F1P / ds / "reasons_F1.csv.gz")
        f2 = read(F2P / ds / "features_F2.csv.gz")
        r2 = read(F2P / ds / "reasons_F2.csv.gz")
        sp = read(F2P / ds / "spectral_F2.csv.gz", KEY + ["n_internal_breaks", "total_gap_s", "max_gap_s"])
        d = f0.rename(columns={f"M0_{f}": f"F0_{f}" for f in F0_FEATS})
        d = d.merge(f1.drop(columns=["t_start", "tier"]).rename(columns=lambda c: c[3:] if c.startswith("NK_") else c), on=KEY, validate="1:1")
        d = d.merge(r1.drop(columns=["t_start", "tier"]), on=KEY, validate="1:1")
        d = d.merge(f2.drop(columns=["t_start", "tier"]).rename(columns=lambda c: c[3:] if c.startswith("NK_") else c), on=KEY, validate="1:1")
        d = d.merge(r2.drop(columns=["t_start", "tier"]), on=KEY, validate="1:1")
        d = d.merge(sp, on=KEY, validate="1:1")
        out.append(d)
    return pd.concat(out, ignore_index=True)


def availability(D, feats):
    """데이터셋 x 층 계산 가능률·결측 사유(ok 제외 상위 2개)·상수 여부·최빈값 비율."""
    rows = []
    for (ds, t), d in D.groupby(["dataset", "tier"]):
        for f in feats:
            v = d[f]
            fin = v[np.isfinite(v)]
            why = d[f"why_{f}"].value_counts() if f"why_{f}" in d else pd.Series(dtype=int)
            why = why[why.index != "ok"]
            rows.append(dict(dataset=ds, tier=t, feature=f, n=len(d), rate=len(fin) / len(d), n_unique=int(fin.nunique()),
                             mode_frac=float(fin.value_counts(normalize=True).iloc[0]) if len(fin) else np.nan,
                             reasons="; ".join(f"{k}:{int(n)}" for k, n in why.head(2).items())))
    return pd.DataFrame(rows)


def within_patient_corr(D, feats):
    """PhysioCGM 층 A 환자별 Spearman -> 환자 중앙값(|rho|). 계산 가능 창이 100 미만이거나 상수인 특징은 그 환자에서 NaN."""
    mats = []
    for _, d in D[(D.dataset == "physiocgm") & (D.tier == "A")].groupby("patient"):
        x = d[feats].astype(float)
        x = x.loc[:, (x.notna().sum() >= 100) & (x.nunique() > 1)]
        mats.append(x.rank().corr().reindex(index=feats, columns=feats))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # 전부 NaN 특징(SDANN5·SDNNI5·ULF)의 빈 중앙값 경고만 숨김(값은 NaN으로 남음)
        return pd.DataFrame(np.nanmedian(np.stack([m.to_numpy() for m in mats]), axis=0), index=feats, columns=feats)


def redundancy(C, order):
    """중복 쌍(|rho| >= HIGH_RHO)과 정의상 중복 묶음(|rho| >= DUP_RHO, 합집합). 묶음 대표 = order에서 가장 앞(F0 -> F1 -> F2 순)."""
    A = C.abs()
    pairs = [dict(a=a, b=b, rho=float(C.loc[a, b])) for i, a in enumerate(order) for b in order[i + 1:]
             if np.isfinite(A.loc[a, b]) and A.loc[a, b] >= HIGH_RHO]
    parent = {f: f for f in order}

    def root(f):
        while parent[f] != f:
            f = parent[f]
        return f
    for p in pairs:
        if abs(p["rho"]) >= DUP_RHO:
            ra, rb = root(p["a"]), root(p["b"])
            if ra != rb:
                keep, drop = sorted((ra, rb), key=order.index)
                parent[drop] = keep
    groups = {}
    for f in order:
        groups.setdefault(root(f), []).append(f)
    return pd.DataFrame(pairs), {f: root(f) for f in order}, {k: v for k, v in groups.items() if len(v) > 1}


def iqr_table(D, feats):
    """데이터셋 x 환자 x 층별 특징 IQR(표준화 분모)."""
    g = D.groupby(["dataset", "patient", "tier"])[feats]
    return (g.quantile(0.75) - g.quantile(0.25)).reset_index().melt(id_vars=["dataset", "patient", "tier"], var_name="feature", value_name="iqr")


def sensitivity(D, feats):
    """F1·F2 민감도 기록(같은 688창·같은 변형 위치)을 합쳐 절대·상대·표준화 변화를 데이터셋 x 층 x 변형 x 특징으로 요약."""
    L = pd.concat([read(F1R / "sensitivity_long.csv.gz"), read(F2R / "sensitivity_long.csv.gz")], ignore_index=True)
    L = L[L.feature.isin(feats)].merge(D[KEY + ["tier"]], on=KEY, how="left", validate="m:1")
    L = L.merge(iqr_table(D, feats), on=["dataset", "patient", "tier", "feature"], how="left")
    L["abs_abs"] = L.abs_change.abs()
    L["abs_rel"] = L.rel_change.abs()
    L["std"] = np.where(L.iqr > 0, L.abs_abs / L.iqr, np.nan)
    ok = L[L.transition == "both_ok"]
    S = ok.groupby(["dataset", "tier", "kind", "feature"]).agg(n=("std", "size"), abs_p50=("abs_abs", "median"), abs_p90=("abs_abs", lambda s: s.quantile(.9)),
                                                            rel_p50=("abs_rel", "median"), std_p50=("std", "median"), std_p90=("std", lambda s: s.quantile(.9)),
                                                            n_iqr0=("std", lambda s: int(s.isna().sum()))).reset_index()
    tr = L[L.transition.isin(["ok_to_nan", "nan_to_ok"])].groupby(["dataset", "tier", "kind", "feature"]).size().rename("n_transition").reset_index()
    return S.merge(tr, on=["dataset", "tier", "kind", "feature"], how="left").fillna({"n_transition": 0})


def shift_std(D, feats):
    """환자 안 중앙값 차이 / 기준 IQR: (1) 층 B - 층 A(기준 A), (2) 같은 층에서 공백 창 - 공백 없는 창(기준 공백 없는 창, 공백 창 >= MIN_GAP_WIN).
    환자별 값의 중앙값을 데이터셋(x 층)별로 낸다. 연관 지표이며 인과 아님."""
    rows = []
    for (ds, p), d in D.groupby(["dataset", "patient"]):
        a, b = d[d.tier == "A"], d[d.tier == "B"]
        for f in feats:
            iqr = a[f].quantile(.75) - a[f].quantile(.25)
            if len(a) >= 20 and len(b) >= 20 and iqr > 0:
                rows.append(dict(dataset=ds, patient=p, tier="B-A", feature=f, value=(b[f].median() - a[f].median()) / iqr))
        for t, d2 in d.groupby("tier"):
            g, n = d2[d2.n_internal_breaks > 0], d2[d2.n_internal_breaks == 0]
            if len(g) < MIN_GAP_WIN or len(n) < 20:
                continue
            for f in feats:
                iqr = n[f].quantile(.75) - n[f].quantile(.25)
                if iqr > 0:
                    rows.append(dict(dataset=ds, patient=p, tier=f"gap-nogap_{t}", feature=f, value=(g[f].median() - n[f].median()) / iqr))
    R = pd.DataFrame(rows)
    return R.groupby(["dataset", "tier", "feature"]).value.agg(n_patients="size", median="median", min="min", max="max").reset_index()


def classify(r):
    """제안 분류(CJ 결정 전, 특징 제거 아님). 우선순위: 구조적 불가 > 조건부 결측 > F0 기준 > 중복 > 박동 민감 > 핵심 후보."""
    if not (r.rate_physio_A > 0):
        return "X_structural_nan"
    if r.rate_physio_A < 0.99:
        return "C_conditional_missing"
    if r.f0_equiv:
        return "B_f0_equivalent"
    if r.dup_of != r.feature:
        return "D_duplicate"
    if r.std_max_A >= STD_SENS:            # 삭제·추가 중 큰 쪽(MinNN·TINN은 추가에만 크게 반응)
        return "S_beat_sensitive"
    return "K_core_candidate"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = RES / f"hrv_tech_review_{args.tag}"
    if out.exists():
        sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {out}")
    t0 = time.time()
    inputs = [FROZEN / ds / "features_F0.csv.gz" for ds in DATASETS]
    for P in (F1P, F2P):
        inputs += [p for ds in DATASETS for p in sorted((P / ds).glob("*.csv.gz"))]
    inputs += [F1R / "sensitivity_long.csv.gz", F2R / "sensitivity_long.csv.gz"]
    h0 = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    D = load_all()
    if any(F1.label_like(c) for c in D.columns if c not in KEY):
        sys.exit("[중단] 라벨·CGM 유래 열이 섞였다")
    feats = F1_FEATS + F2_FEATS
    f0c = [f"F0_{f}" for f in F0_FEATS]
    AV = availability(D, feats + f0c)
    order = f0c + feats
    C = within_patient_corr(D, order)
    PR, dup_of, groups = redundancy(C, order)
    S = sensitivity(D, feats)
    Q = shift_std(D, feats)

    def pick(df, **kw):
        m = np.ones(len(df), bool)
        for k, v in kw.items():
            m &= (df[k] == v).to_numpy()
        return df[m].set_index("feature")

    av = {(ds, t): pick(AV, dataset=ds, tier=t) for ds in DATASETS for t in ("A", "B")}
    sA, sB = pick(S, dataset="physiocgm", tier="A", kind="remove"), pick(S, dataset="physiocgm", tier="B", kind="remove")
    aA = pick(S, dataset="physiocgm", tier="A", kind="add")
    qB, qG = pick(Q, dataset="physiocgm", tier="B-A"), pick(Q, dataset="physiocgm", tier="gap-nogap_B")
    Aabs = C.abs()
    rows = []
    for f in feats:
        others = Aabs.loc[f].drop(f).dropna()
        best = others.idxmax() if len(others) else ""
        rows.append(dict(
            feature=f, source="F1" if f in F1_FEATS else "F2", family=family(f), definition=DEF.get(f, ""),
            rate_physio_A=av[("physiocgm", "A")].rate.get(f), rate_physio_B=av[("physiocgm", "B")].rate.get(f),
            rate_d1n_A=av[("d1namo", "A")].rate.get(f), rate_d1n_B=av[("d1namo", "B")].rate.get(f),
            missing_reasons_physio_A=av[("physiocgm", "A")].reasons.get(f), mode_frac_physio_A=av[("physiocgm", "A")].mode_frac.get(f),
            n_unique_physio_A=av[("physiocgm", "A")].n_unique.get(f),
            max_abs_rho=float(others.max()) if len(others) else np.nan, max_rho_with=best.replace("F0_", "F0:") if best else "",
            n_rho_ge095=int((others >= HIGH_RHO).sum()),
            f0_equiv=bool(dup_of[f].startswith("F0_")), dup_of=dup_of[f].replace("F0_", "F0:") if dup_of[f].startswith("F0_") else dup_of[f],
            abs_remove_A=sA.abs_p50.get(f), rel_remove_A=sA.rel_p50.get(f), std_remove_A=sA.std_p50.get(f), std_remove_A_p90=sA.std_p90.get(f),
            std_add_A=aA.std_p50.get(f), abs_remove_B=sB.abs_p50.get(f), rel_remove_B=sB.rel_p50.get(f), std_remove_B=sB.std_p50.get(f),
            n_transition_A=int(pick(S, dataset="physiocgm", tier="A").query("feature == @f").n_transition.sum()),
            tierB_shift_std=qB["median"].get(f), gap_shift_std_B=qG["median"].get(f)))
    R = pd.DataFrame(rows)
    R["std_max_A"] = R[["std_remove_A", "std_add_A"]].max(axis=1)
    R["category"] = [classify(r) for r in R.itertuples()]
    R["flag_quality_shift"] = R.tierB_shift_std.abs() >= SHIFT_STD
    R["flag_gap_shift"] = R.gap_shift_std_B.abs() >= SHIFT_STD
    R["flag_near_constant"] = R.mode_frac_physio_A >= 0.5
    out.mkdir(parents=True)
    R.to_csv(out / "feature_review.csv", index=False, encoding="utf-8")
    AV.to_csv(out / "availability.csv", index=False, encoding="utf-8")
    PR.to_csv(out / "redundancy_pairs.csv", index=False, encoding="utf-8")
    pd.DataFrame([dict(representative=k, members="; ".join(v)) for k, v in groups.items()]).to_csv(out / "redundancy_groups.csv", index=False, encoding="utf-8")
    S.to_csv(out / "sensitivity_std.csv", index=False, encoding="utf-8")
    Q.to_csv(out / "quality_gap_shift.csv", index=False, encoding="utf-8")
    C.to_csv(out / "within_patient_spearman_physio_A.csv", encoding="utf-8")
    h1 = {k: sha(ROOT / k) for k in h0}
    unchanged = h0 == h1
    (out / "input_hashes.json").write_text(json.dumps(dict(before=h0, unchanged=unchanged, thresholds=dict(DUP_RHO=DUP_RHO, HIGH_RHO=HIGH_RHO,
                                           STD_SENS=STD_SENS, SHIFT_STD=SHIFT_STD, MIN_GAP_WIN=MIN_GAP_WIN)), ensure_ascii=False, indent=1), encoding="utf-8")
    cnt = R.category.value_counts().sort_index()
    lines = [f"# F1·F2 기술적 신뢰성 종합(태그 {args.tag})", "", f"- 창 {len(D):,}, 특징 {len(feats)}(F1 {len(F1_FEATS)} + F2 {len(F2_FEATS)}), 입력 불변 {unchanged}",
             f"- 제안 임계값: 중복 |rho| >= {DUP_RHO}, 박동 민감 표준화 변화 >= {STD_SENS} IQR, 품질·공백 차이 >= {SHIFT_STD} IQR(정보)", "",
             "## 제안 분류(특징 제거 아님)", ""] + [f"- {k}: {v}" for k, v in cnt.items()] + ["", "## 정의상 중복 묶음(대표: 구성원)", ""] + \
        [f"- {k}: {', '.join(v)}" for k, v in groups.items()]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"완료 {time.time() - t0:.1f}초, 입력 불변 {unchanged} -> {out}")
    print(cnt.to_string())
    if not unchanged:
        sys.exit(1)


if __name__ == "__main__":
    main()
