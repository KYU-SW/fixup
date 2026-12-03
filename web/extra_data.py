# 웹앱 v2 추가 자료(2026-11-30 웹앱 최종 개선 Phase 1, CJ 승인).
#
# 무엇을 하나(읽기만, 새 계산식 없음):
#   1) 본실험 공식 결과 뒤 승인·검증된 추가 분석 폴더의 표를 읽어 화면용으로 돌려준다(모델 성능 분석 메뉴 탭 3~5).
#      - 폴더는 아래 SOURCES에 고정한다(design-notes에 기록된 최종 실행 태그). 파일 sha256을 함께 돌려줘 화면에서 출처를 밝힌다.
#      - 값을 다시 계산하지 않는다. 행 고르기·열 이름 그대로 전달만 한다.
#   2) ECG·HRV 분석 보조 그림(PSD, Poincaré)을 연구 함수로 만든다.
#      - PSD = hrv_f2.indep_spectrum(F2 주 설정 cover3, 보간 100 Hz). F2 연구 검증 Y6에서 NK 경로와 대조한 독립 재계산 함수 그대로다.
#        화면에서는 같은 스펙트럼의 대역 적분값이 경로 B F2 특징(LF·HF 등)과 같은지 hrv_f2.classify_indep로 확인해 함께 돌려준다.
#      - Poincaré = M0 규칙 RR(hrv_f1.m0_rr)의 이웃 쌍(원래 RR 번호가 이어진 쌍, hrv_features.gated_features의 pair 규칙).
#        같은 쌍으로 v1 식(e2_hrv_stats.window_features: SD2 = std((x+y)/sqrt2, ddof 1))을 다시 계산해 저장 M0_SD2와 대조한다.
#   3) 외부 검증(D1NAMO) 공식 결과 상태: config.json external_result가 비어 있으면 '결과 준비 중'만 돌려준다(파일럿 결과는 공식으로 쓰지 않음).
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results" / "v2"

# 공식 추가 분석(모두 탐색, design-notes 2026-11-29~30 기록의 최종 실행 태그)
SOURCES = {
    "synthesis": ("main_result_synthesis_20261129_a", ["all_metrics_60x2.csv", "patient_auroc_matrix_tierA.csv"]),
    "analysis": ("main_result_analysis_20261129_a", ["window_metrics.csv", "lead_time.csv"]),
    "compare": ("main_result_compare_20261129_c", ["compare_pairs.csv", "family_summary.csv"]),
    "shift_null": ("main_result_shift_null_20261130_a", ["null_compare.csv"]),
    "quality": ("main_result_quality_20261130_a", ["contrasts.csv", "strata_metrics.csv"]),
    "layer_b": ("main_result_layer_b_20261130_a", ["contrasts.csv", "events_A_vs_AB.csv"]),
}
_cache = {}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _records(df):
    """DataFrame -> JSON 행(NaN -> None). 값 변환 외 계산 없음."""
    out = df.astype(object).where(df.notna(), None).to_dict("records")
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for r in out]


def load(kind):
    """추가 분석 한 묶음(kind = SOURCES 키). 출력: dict(folder, files{이름: sha256}, tables{이름: 행 목록}). 한 번 읽고 재사용."""
    if kind not in SOURCES:
        raise KeyError(kind)
    if kind not in _cache:
        folder, names = SOURCES[kind]
        d = RES / folder
        files, tables = {}, {}
        for n in names:
            p = d / n
            files[n] = sha256(p)
            tables[n.rsplit(".", 1)[0]] = _records(pd.read_csv(p))
        _cache[kind] = dict(folder=f"results/v2/{folder}", files=files, tables=tables)
    return _cache[kind]


# ------------------------------------------------------------ ECG·HRV 보조 그림(연구 함수 호출만)
def psd_poincare(res, features):
    """경로 B 결과(raw_path.analyze 출력)와 그 창의 경로 B 특징 dict -> PSD·Poincaré 화면 자료.
    품질 미통과(피크 없음)면 None."""
    import hrv_f1 as F1
    import hrv_f2 as F2
    import e2_hrv_stats as E2
    import raw_path as RP
    pk = res.get("peaks")
    if pk is None:
        return None
    ctx_n = res["ctx_n"]
    rr, end, keep = F1.m0_rr(pk, ctx_n)
    rrk, tk, idx = F1.nk_input(rr, end, keep)
    out = dict(n_rr=int(len(rr)), n_nn=int(len(idx)))
    # Poincaré: M0 이웃 쌍
    pair = np.diff(idx) == 1 if len(idx) > 1 else np.zeros(0, bool)
    x, y = rrk[:-1][pair], rrk[1:][pair]
    raw, _, _ = E2.window_features(rrk, tk, pair) if len(idx) else ({}, {}, 0)
    sd1, sd2 = raw.get("SD1", np.nan), raw.get("SD2", np.nan)
    stored = features.get("M0_SD2") if features else None
    out["poincare"] = dict(x=x.tolist(), y=y.tolist(), n_pairs=int(pair.sum()), n_breaks=int((~pair).sum()), sd1=sd1, sd2=sd2,
                           mean_nn=float(np.mean(rrk)) if len(rrk) else None, sd2_stored=stored,
                           sd2_match=bool(stored is not None and np.isfinite(sd2) and np.isfinite(stored) and abs(sd2 - stored) <= 1e-9 * max(1.0, abs(stored))))
    # PSD: F2 주 설정과 같은 독립 재계산
    if len(rrk) < 3:
        out["psd"] = dict(available=False, reason="남은 RR 3개 미만(F2 no_rr_lt3)")
        return out
    vals, _, meta, (freq, psd) = F2.indep_spectrum(rrk, tk, RP.F2_RATE)
    keepf = (freq >= meta["min_frequency_hz"]) & (freq <= F2.MAX_FREQ)
    cmp_ = {}
    for f in F2.F2_FEATS:
        b = features.get(F2.PFX + f) if features else None
        b = np.nan if b is None else float(b)
        cmp_[f] = dict(indep=vals[f], feature=None if not np.isfinite(b) else b, cls=F2.classify_indep(b, vals[f]))
    out["psd"] = dict(available=True, freq=freq[keepf].tolist(), psd=psd[keepf].tolist(), bands={k: list(v) for k, v in F2.BANDS.items()},
                      min_frequency_hz=meta["min_frequency_hz"], nperseg=meta["nperseg"], noverlap=meta["noverlap"], interp_rate_hz=meta["interp_rate_hz"],
                      compare=cmp_, all_match=all(c["cls"] in ("match", "both_nan") for c in cmp_.values()))
    return out


# ------------------------------------------------------------ 외부 검증 상태
EXT_FILES = ("ext_combo.csv", "int_vs_ext.csv", "ext_patient.csv", "group_means.csv", "checks.csv")
# 화면이 읽는 열(공식 결과 파일의 실제 머리글과 대조). 열 이름이 바뀌면 값이 없는 것처럼 보이지 않게 'incomplete'로 알린다
EXT_COLS = {
    "ext_combo": ["eval_set", "horizon", "set", "model", "n_rows", "n_pos", "n_events", "n_patients", "n_pat_eval", "macro_auroc", "macro_lo", "macro_hi",
                  "auroc", "auroc_lo", "auroc_hi", "auprc", "prevalence", "lift", "brier", "R30_det_rate", "R30_fa_per_h", "R30_ppv"],
    "int_vs_ext": ["horizon", "set", "model", "int_auroc", "diff_auroc"],
    "ext_patient": ["patient", "n_pos", "n_neg", "status", "reason", "auroc", "horizon", "set", "model", "eval_set"],
    "group_means": ["group", "value", "n", "int_macro_auroc", "ext_macro_auroc", "int_auroc", "ext_auroc", "diff_auroc"],
    "checks": ["check", "ok"],
}


def external_status(config):
    """외부 검증(D1NAMO) 공식 결과(Phase 2, 2026-11-30).
    config.json external_result = 공식 결과 폴더(외부 검증 세션의 ext_result_analysis_<태그>, 레포 기준 상대 경로). 비어 있으면 '결과 준비 중'.
    읽기만 한다(새 계산 없음): 표 5개를 행 그대로 돌려주고 파일 sha256을 붙인다. 결과 폴더의 checks.csv가 모두 통과가 아니면
    값을 보이지 않고 'checks_failed'로 돌려준다. 파일럿 폴더는 공식으로 쓰지 않는다.
    출력: dict(state pending|missing|incomplete|checks_failed|ready, label, ...)."""
    rel = config.get("external_result")
    pilots = sorted(p.name for p in RES.glob("model_nested_ext_*")) + sorted(p.name for p in RES.glob("ext_verify_*"))
    if not rel:
        return dict(state="pending", label="결과 준비 중", note="외부 검증(D1NAMO)이 별도 작업으로 진행 중입니다. 공식 결과가 확정되면 이 화면에 반영합니다.",
                    pilot_folders=pilots)
    p = REPO / rel
    if not p.exists():
        return dict(state="missing", label="공식 결과 폴더 없음", folder=rel, pilot_folders=pilots)
    miss = [f for f in EXT_FILES if not (p / f).exists()]
    if miss:
        return dict(state="incomplete", label="공식 결과 파일 부족", folder=rel, missing=miss, files=sorted(x.name for x in p.glob("*")))
    tabs = {f[:-4]: pd.read_csv(p / f, dtype={"patient": str}) for f in EXT_FILES}   # 앞자리 0이 있는 환자 ID가 정수로 바뀌지 않게 문자열
    lack = {k: [c for c in cols if c not in tabs[k].columns] for k, cols in EXT_COLS.items()}
    lack = {k: v for k, v in lack.items() if v}
    if lack:
        return dict(state="incomplete", label="공식 결과 열 부족", folder=rel, missing=[f"{k}: {', '.join(v)}" for k, v in lack.items()])
    ck = tabs["checks"]
    sha = {f: hashlib.sha256((p / f).read_bytes()).hexdigest() for f in EXT_FILES}
    base = dict(folder=rel, run=config.get("external_run"), note=config.get("external_note"), sha256=sha,
                checks=dict(n=int(len(ck)), n_ok=int(ck.ok.astype(bool).sum()), failed=ck[~ck.ok.astype(bool)].check.astype(str).tolist()))
    if base["checks"]["n_ok"] != base["checks"]["n"]:
        return dict(base, state="checks_failed", label="공식 결과 자체 검사 실패")
    out = {k: json_safe(t.astype(object).where(t.notna(), None).to_dict("records")) for k, t in tabs.items() if k != "checks"}
    return dict(base, state="ready", label="공식 결과", tables=out, figures=sorted(x.name for x in p.glob("fig_*.png")))


def json_safe(x):
    """JSON용(NaN·inf -> None)."""
    import math
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


if __name__ == "__main__":
    # 간단 확인: 각 묶음 읽기와 행 수
    for k in SOURCES:
        o = load(k)
        print(k, o["folder"], {n: len(t) for n, t in o["tables"].items()})
    print(json.dumps(external_status({}), ensure_ascii=False))
