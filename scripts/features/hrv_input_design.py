# v2 모델 입력 후보 설계 보완(2026-11-26 CJ 승인 범위 = 입력 후보 설계·모델링 설계안, 모델 학습·특징 선택 실행 없음).
#
# 무엇을 하나: 공식 F0·F1·F2 산출물을 읽기만 해서
#   (1) 중복 관계를 정의로 구분하고 수치로 확인한다.
#       - identical: 같은 값(NK 사본 vs F0 M0)
#       - transform_exact: 정확한 수학 관계(배수·역수·로그·합 = 1, NK 0.2.13 소스 식)
#       - transform_approx: 식으로 거의 같은 양(ddof·이웃 차이 평균·분모 정의만 다름)
#       - empirical: 정의 관계 없이 데이터에서 상관이 높음(제거하지 않음, 폴드 안에서 다룸)
#   (2) 대표 특징 선정 규칙(정의 기반, 데이터 성능 미사용)으로 M0·M1·M2·민감도 집합의 최종 목록을 만든다.
# 라벨·CGM 파일은 열지 않는다. 입력 sha256을 실행 전후 비교한다. 출력 폴더가 있으면 중단.
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\features\hrv_input_design.py --tag 20261126_a
#   출력: results/v2/hrv_input_design_<tag>/(relation_checks.csv, dup_classes.csv, feature_sets.csv, set_counts.csv, input_hashes.json, report.md)

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import hrv_f1 as F1  # noqa: E402
import hrv_tech_review as TR  # noqa: E402

REVIEW = ROOT / "results" / "v2" / "hrv_tech_review_20261126_b" / "feature_review.csv"   # 기술 평가 기준(v89)
CORR = REVIEW.parent / "within_patient_spearman_physio_A.csv"                            # 환자 안 Spearman(PhysioCGM 층 A 중앙)
KEY = F1.KEY

# 중복 관계(정의 기반). (구성원, 관계 유형, 식, 대표, 대표 선정 근거)
GROUPS = [
    (["F0:MeanNN", "MeanNN"], "identical", "NK MeanNN = M0 MeanNN", "F0:MeanNN", "F0 기준 모델 값 유지"),
    (["F0:SDNN", "SDNN"], "identical", "NK SDNN = M0 SDNN", "F0:SDNN", "F0 기준 모델 값 유지"),
    (["F0:RMSSD", "RMSSD"], "identical", "NK RMSSD = M0 RMSSD", "F0:RMSSD", "F0 기준 모델 값 유지"),
    (["F0:SD2", "SD2"], "identical", "NK SD2 = M0 SD2", "F0:SD2", "F0 기준 모델 값 유지"),
    (["F0:pNN50", "pNN50"], "transform_approx", "NK = NN50/(이웃 차이 수 + 1), M0 = NN50/이웃 차이 수 -> NK = M0 x n/(n+1)", "F0:pNN50",
     "F0 기준 모델 값 유지(분모 정의만 다름)"),
    (["F0:RMSSD", "SDSD"], "transform_approx", "SDSD^2 = n/(n-1) x (RMSSD^2 - mean(diff)^2)", "F0:RMSSD",
     "F0 기준 모델 값 유지(ddof·이웃 차이 평균만 다름)"),
    (["SDSD", "SD1"], "transform_exact", "SD1 = SDSD/sqrt(2)(같은 이웃 차이 집합, NK 0.2.13 소스)", "F0:RMSSD",
     "SDSD가 RMSSD로 대표되므로 함께 F0 RMSSD로 대표"),
    (["SD1SD2", "CSI"], "transform_exact", "CSI = SD2/SD1 = 1/SD1SD2", "CSI", "Toichi 지수 쌍(CSI·CVI)으로 통일"),
    (["S", "CVI"], "transform_exact", "CVI = log10(16 x SD1 x SD2) = log10(16 x S/pi)", "CVI", "Toichi 지수 쌍, 로그 척도"),
    (["C1d", "C1a"], "transform_exact", "C1d + C1a = 1", "C1d", "감속 기여(d)로 통일"),
    (["C2d", "C2a"], "transform_exact", "C2d + C2a = 1", "C2d", "감속 기여(d)로 통일"),
    (["Cd", "Ca"], "transform_exact", "Cd + Ca = 1", "Cd", "감속 기여(d)로 통일"),
    (["HF", "LnHF"], "transform_exact", "LnHF = ln(HF)", "LnHF", "로그 척도(파워 치우침 완화, 순위 기반 모델에는 같음)"),
]
STRUCT_NAN = ["SDANN5", "SDNNI5", "ULF"]
COND_MISS = ["SDANN2", "SDNNI2"]


def load():
    """F0 M0 5개·SD1, F1·F2 특징, F1 연속성(이웃 쌍 수)을 키로 합친 창 표."""
    out = []
    for ds in TR.DATASETS:
        f0 = TR.read(TR.FROZEN / ds / "features_F0.csv.gz", KEY + ["tier"] + [f"M0_{f}" for f in TR.F0_FEATS])
        f1 = TR.read(TR.F1P / ds / "features_F1.csv.gz").drop(columns=["t_start", "tier"])
        f2 = TR.read(TR.F2P / ds / "features_F2.csv.gz").drop(columns=["t_start", "tier"])
        c1 = TR.read(TR.F1P / ds / "continuity_F1.csv.gz", KEY + ["m0_n_pairs", "nk_n_successive"])
        d = f0.merge(f1, on=KEY, validate="1:1").merge(f2, on=KEY, validate="1:1").merge(c1, on=KEY, validate="1:1")
        out.append(d)
    return pd.concat(out, ignore_index=True)


def rel_stats(name, kind, a, b, note=""):
    """a와 b(같은 양이어야 하는 두 계산) 차이 요약. 둘 다 유한인 창만."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a[m] - b[m])
    r = d / np.maximum(np.abs(b[m]), 1e-12)
    return dict(relation=name, kind=kind, n=int(m.sum()), n_nan_mismatch=int((np.isfinite(a) != np.isfinite(b)).sum()),
                max_abs=float(d.max()) if m.any() else np.nan, p99_rel=float(np.quantile(r, .99)) if m.any() else np.nan,
                max_rel=float(r.max()) if m.any() else np.nan, n_exact=int((d == 0).sum()), note=note)


def relation_checks(D):
    """정의 관계 수치 확인(전체 32,402창)."""
    R = []
    for f in ("MeanNN", "SDNN", "RMSSD", "SD2"):
        R.append(rel_stats(f"NK {f} = M0 {f}", "identical", D[f"NK_{f}"], D[f"M0_{f}"]))
    R.append(rel_stats("NK pNN50 = M0 pNN50(변환 전)", "transform_approx", D.NK_pNN50, D.M0_pNN50, "분모 정의 차이 그대로"))
    n = D.nk_n_successive.astype(float)
    R.append(rel_stats("NK pNN50 = M0 pNN50 x n/(n+1)", "transform_approx", D.NK_pNN50, D.M0_pNN50 * n / (n + 1),
                       "n = NK 연속 이웃 차이 수(F1 continuity)"))
    R.append(rel_stats("M0 이웃 쌍 수 = NK 연속 이웃 차이 수", "identical", D.m0_n_pairs, D.nk_n_successive))
    R.append(rel_stats("SD1 = SDSD/sqrt(2)", "transform_exact", D.NK_SD1, D.NK_SDSD / np.sqrt(2)))
    R.append(rel_stats("SDSD vs RMSSD(같은 양 근사)", "transform_approx", D.NK_SDSD, D.NK_RMSSD, "차이 = ddof와 이웃 차이 평균"))
    R.append(rel_stats("CSI = 1/SD1SD2", "transform_exact", D.NK_CSI, 1 / D.NK_SD1SD2))
    R.append(rel_stats("S = pi x SD1 x SD2", "transform_exact", D.NK_S, np.pi * D.NK_SD1 * D.NK_SD2))
    R.append(rel_stats("CVI = log10(16 x S/pi)", "transform_exact", D.NK_CVI, np.log10(16 * D.NK_S / np.pi)))
    for a, b in (("C1d", "C1a"), ("C2d", "C2a"), ("Cd", "Ca")):
        R.append(rel_stats(f"{a} + {b} = 1", "transform_exact", D[f"NK_{a}"] + D[f"NK_{b}"], np.ones(len(D))))
    R.append(rel_stats("LnHF = ln(HF)", "transform_exact", D.NK_LnHF, np.log(D.NK_HF)))
    # 경험적(정의 관계 아님) 대조: SDRMSSD는 SDNN^2 = (SD1^2 + SD2^2)/2와 RMSSD = sqrt(2) x SD1이 근사로만 성립 -> 0.5 x sqrt(1 + CSI^2)
    R.append(rel_stats("SDRMSSD vs 0.5 x sqrt(1 + CSI^2)", "empirical_check", D.NK_SDRMSSD, 0.5 * np.sqrt(1 + D.NK_CSI ** 2),
                       "근사 유도식, 결측 쌍·ddof로 어긋남"))
    return pd.DataFrame(R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out = TR.RES / f"hrv_input_design_{args.tag}"
    if out.exists():
        sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {out}")
    t0 = time.time()
    inputs = [CORR] + [p for ds in TR.DATASETS for p in (TR.FROZEN / ds / "features_F0.csv.gz", TR.F1P / ds / "features_F1.csv.gz",
                                                 TR.F2P / ds / "features_F2.csv.gz", TR.F1P / ds / "continuity_F1.csv.gz")] + [REVIEW]
    h0 = {str(p.relative_to(ROOT)): TR.sha(p) for p in inputs}
    D = load()
    if any(F1.label_like(c) for c in D.columns if c not in KEY):
        sys.exit("[중단] 라벨·CGM 유래 열이 섞였다")
    RC = relation_checks(D)
    RV = pd.read_csv(REVIEW).set_index("feature")
    # 중복 분류 표
    DC = pd.DataFrame([dict(members="; ".join(m), relation=k, formula=f, representative=r, reason=w) for m, k, f, r, w in GROUPS])
    excluded_dup = {}
    for m, k, _, r, _ in GROUPS:
        for x in m:
            if x != r and not x.startswith("F0:"):
                excluded_dup[x] = f"{k} -> {r}"
    # 경험적 고상관(정의 관계 없음)은 제거하지 않음: 기술 평가의 |rho| >= 0.95 상대를 기록만
    rows = []
    for f in TR.F0_FEATS:
        rows.append(dict(feature=f"F0:{f}", source="F0", family="time" if f != "SD2" else "poincare", M0=1, M1=1, M2=1, C_sens=0,
                         status="F0_baseline", reason="F0 기준 모델 5개(M0, 변경 없음)", beat_std_max_A=np.nan, max_rho_with=""))
    for f in TR.F1_FEATS + TR.F2_FEATS:
        r = RV.loc[f]
        sens = bool(r.std_max_A >= TR.STD_SENS)
        if f in STRUCT_NAN:
            st, why, m = "excluded_structural_nan", "5분 창 구조적 전부 NaN", (0, 0, 0, 0)
        elif f in COND_MISS:
            st, why, m = "sens_conditional_missing", "품질 의존 결측(층 A 0.40~0.44) -> 별도 민감도 분석", (0, 0, 0, 1)
        elif f in excluded_dup:
            st, why, m = "excluded_definitional_dup", excluded_dup[f], (0, 0, 0, 0)
        elif sens:
            st, why, m = "M2_beat_sensitive", f"박동 변형 표준화 변화 {r.std_max_A:.2f} >= {TR.STD_SENS}(탐색적 분류, 불필요 판정 아님)", (0, 0, 1, 0)
        else:
            st, why, m = "M1_core", "주 확장 후보", (0, 1, 1, 0)
        emp = r.max_rho_with if (r.max_abs_rho >= TR.HIGH_RHO and f not in excluded_dup and f not in STRUCT_NAN) else ""
        rows.append(dict(feature=f, source="F1" if f in TR.F1_FEATS else "F2", family=r.family, M0=m[0], M1=m[1], M2=m[2], C_sens=m[3],
                         status=st, reason=why, beat_std_max_A=r.std_max_A, max_rho_with=emp))
    FS = pd.DataFrame(rows)
    FS.loc[FS.feature.str.startswith("F0:"), ["M0"]] = 1
    # 경험적 고상관 = 남은 특징(F0 + M1 + M2)끼리의 환자 안 |rho| 최댓값 >= HIGH_RHO. 빠진 정의상 중복 상대는 비교에서 뺀다(수학 관계를 경험적으로 세지 않음)
    C = pd.read_csv(CORR, index_col=0)
    name = {f"F0:{f}": f"F0_{f}" for f in TR.F0_FEATS}
    kept = [f for f in FS.feature[FS.M2.eq(1)]]
    cols = [name.get(f, f) for f in kept]
    A = C.loc[cols, cols].abs()
    np.fill_diagonal(A.values, np.nan)
    FS["max_rho_kept"] = FS.feature.map(dict(zip(kept, A.max(axis=1))))
    FS["max_rho_kept_with"] = FS.feature.map(dict(zip(kept, A.idxmax(axis=1).str.replace("F0_", "F0:"))))
    FS = FS.drop(columns=["max_rho_with"])
    FS["empirical_high_corr"] = FS.max_rho_kept.ge(TR.HIGH_RHO)
    cnt = pd.DataFrame([dict(set=s, n=int(FS[s].sum())) for s in ("M0", "M1", "M2")] +
                       [dict(set="C_sens(M2 + 조건부 결측 2개)", n=int(FS.M2.sum() + FS.C_sens.sum()))] +
                       [dict(set=f"status:{k}", n=int(v)) for k, v in FS.status.value_counts().sort_index().items()] +
                       [dict(set="M1 중 경험적 고상관(남은 특징끼리 |rho|>=0.95, 유지)", n=int((FS.M1.eq(1) & FS.empirical_high_corr).sum())),
                        dict(set="M2 중 경험적 고상관(남은 특징끼리 |rho|>=0.95, 유지)", n=int((FS.M2.eq(1) & FS.empirical_high_corr).sum()))])
    out.mkdir(parents=True)
    RC.to_csv(out / "relation_checks.csv", index=False, encoding="utf-8")
    DC.to_csv(out / "dup_classes.csv", index=False, encoding="utf-8")
    FS.to_csv(out / "feature_sets.csv", index=False, encoding="utf-8")
    cnt.to_csv(out / "set_counts.csv", index=False, encoding="utf-8")
    h1 = {k: TR.sha(ROOT / k) for k in h0}
    (out / "input_hashes.json").write_text(json.dumps(dict(before=h0, unchanged=h0 == h1), ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"# 모델 입력 후보 설계(태그 {args.tag})", "", f"- 창 {len(D):,}, 입력 불변 {h0 == h1}", "", "## 집합 크기", ""] + \
        [f"- {r.set}: {r.n}" for r in cnt.itertuples()] + ["", "## 관계 확인", ""] + \
        [f"- {r.relation} [{r.kind}]: n {r.n}, 최대 절대 {r.max_abs:.3g}, 최대 상대 {r.max_rel:.3g}, 같은 값 {r.n_exact}" for r in RC.itertuples()]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"완료 {time.time() - t0:.1f}초, 입력 불변 {h0 == h1} -> {out}")
    print(RC.to_string())
    print(cnt.to_string())
    if h0 != h1:
        sys.exit(1)


if __name__ == "__main__":
    main()
