# v2 D2 데이터 동결(2026-11-25 CJ 승인, 1단계 = 작성·selftest). 정의·조건은 v2/design-notes.md 결정 기록 2026-11-25 "D2 데이터 동결 설계 승인".
#
# 무엇을 하나: 이후 특징(F1·F2)·모델 단계가 같은 고정 입력을 쓰도록 기존 산출물을 연결·고정한다. 신호·특징을 새로 계산하지 않는다.
#   - 창: HRV 특징 표(층 A·B 전부) + fullscan 품질 열 + NK 피크 위치(peaks_nk.npz 행 번호) + 라벨 연결 여부(라벨 제외·미연결 창도 보존)
#   - F0: 기존 저장 M0 특징(MeanNN·SDNN·RMSSD·pNN50·SD2, SD1은 저장값이 있을 때만)과 계산 사유·RR 요약 열. LF·HF는 넣지 않는다.
#   - 라벨: D1 최종 라벨(labels_final)을 창 키로 연결(t = 창 시작 + 5분 정확히 같을 때만), 지평별 긴 형식
#   - 분할: PhysioCGM 10명 LOSO(주) + E4 공유 6그룹(선택적 민감도 표시), D1NAMO = 독립 보조 평가 집합(학습 폴드 밖)
#   - manifest: 원본 파일 목록·크기·수정 시각(내용 무결성 미검증), 가공 입력 SHA-256, 산출물 SHA-256, Git 커밋·관련 코드 해시·변경 상태
#   - data_card.md: 표에서 자동 생성(수치 수기 입력 없음)
# 재현성: 행 순서(키 정렬)·열 순서·자료형 고정, gzip 헤더 생성 시각 0·파일 이름 없음, 줄바꿈 "\n". 무작위 없음.
# 검증 Z1~Z9: 입력 해시, D1 수 재현, 키·연결, 금지 열, 분할(폴드 안 학습·평가 중복 0, 환자별 평가 1회), 재실행 바이트 동일, 피크 구조, 데이터 카드 수치,
#   F0 저장값·결측 = 원본 저장 문자열(키별 전수, v77).
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\preprocessing\data_freeze.py selftest
#   .venv\Scripts\python.exe -B scripts\preprocessing\data_freeze.py run --tag test_<환자ID>_20261126_a --patients physiocgm/<환자ID>,d1namo/<환자ID>   (파일럿, 별도 승인)
#   .venv\Scripts\python.exe -B scripts\preprocessing\data_freeze.py run --tag 20261126_a --allow-full                                       (전체, 별도 승인)
#   출력: data/processed/v2/frozen_<tag>/(<dataset>/windows.csv.gz·features_F0.csv.gz·labels.csv.gz·splits.csv, peaks_nk.npz,
#         raw_manifest.csv.gz, manifest.json, data_card.md), results/v2/data_freeze_<tag>/(checks.csv, report.md, run_info.json)
#   출력 폴더가 있으면 중단(덮어쓰기 없음).

import argparse
import gzip
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import constants_v2 as C  # noqa: E402

RES = REPO_ROOT / "results" / "v2"
PROC = REPO_ROOT / "data" / "processed" / "v2"
MIN_NS = 60 * 10**9
DATASETS = ("physiocgm", "d1namo")
LABEL_TAG = "20261125_a"
INPUTS = {   # 가공 입력(SHA-256 대상, 읽기만)
    "features": PROC / "hrv_features_20261120_a" / "features.csv.gz",
    "peaks": PROC / "hrv_features_20261120_a" / "peaks_nk.npz",
    "windows_all": RES / "ecg_quality_full_20261120_a" / "windows_all.csv",
    "cgm_observations": PROC / "unit4_full_20261117_a" / "cgm_observations.csv",
    "clock_windows": PROC / "clock_steps_20261118_b" / "clock_windows.csv",
    "sessions_physiocgm": REPO_ROOT / "results" / "ecg_quality" / "physiocgm_sessions.csv",
    "sessions_d1namo": REPO_ROOT / "results" / "ecg_quality" / "d1namo_sessions.csv",
    "labels_physiocgm": PROC / f"labels_final_{LABEL_TAG}" / "physiocgm" / "labels.csv.gz",
    "labels_d1namo": PROC / f"labels_final_{LABEL_TAG}" / "d1namo" / "labels.csv.gz",
    "events_physiocgm": PROC / f"labels_final_{LABEL_TAG}" / "physiocgm" / "events.csv",
    "events_d1namo": PROC / f"labels_final_{LABEL_TAG}" / "d1namo" / "events.csv",
    "label_summary_physiocgm": RES / f"label_final_{LABEL_TAG}" / "physiocgm" / "summary_by_patient.csv",
    "label_summary_d1namo": RES / f"label_final_{LABEL_TAG}" / "d1namo" / "summary_by_patient.csv",
}
RAW_ROOTS = {"physiocgm": REPO_ROOT / "data" / "PhysioCGM", "d1namo": REPO_ROOT / "data" / "D1NAMO"}
CODE_FILES = ["scripts/preprocessing/data_freeze.py", "scripts/labeling/label_final.py", "scripts/features/hrv_features.py", "scripts/preprocessing/ecg_quality_pilot.py",
              "scripts/preprocessing/unit4_availability.py", "scripts/labeling/pilot_event_def.py", "scripts/labeling/label_yield_compare.py",
              "scripts/features/model_dataset.py", "scripts/preprocessing/ecg_cgm_availability.py", "scripts/common/constants_v2.py", "scripts/common/constants.py"]
KEY = ["dataset", "patient", "session", "record", "win"]
QUALITY_COLS = ["t_end", "dup_other_session", "context_s", "l0_ok", "l1_ok", "l2_ok_M0_range", "retry", "retry_K1K3", "fail_level", "hrv_candidate"]
F0_FEATS = ("MeanNN", "SDNN", "RMSSD", "pNN50", "SD2", "SD1")   # SD1은 저장 열이 있을 때만
F0_EXTRA = ("M0_n_rr", "M0_n_nn", "M0_excl_frac", "M0_nn_time_s", "M0_pair_time_s", "M0_l2_ok", "M0_n_warn")
LABEL_COLS = ["horizon", "state", "rec_excl", "y", "event", "event_onset", "day", "t_obs_coincident", "reach_horizon", "pos_gap_to_onset",
              "pos_pending_to_onset", "pos_short_to_onset", "near_event_d2", "pos_event_ru", "t_ru_impact", "y_N0", "event_N0"]
# 자료형 고정(파일별). 문자열은 str, 정수 int64, 실수 float64, 참거짓 bool. 결측 허용 정수는 Int64
WIN_SCHEMA = {"dataset": str, "patient": str, "session": str, "record": str, "win": "int64", "t_start": str, "t_label": str, "tier": str,
              "context_s_now": "float64", "n_peaks_nk": "int64", "peaks_row": "int64", "label_linked": bool, "n_label_rows": "int64",
              "align_uncertain": bool, "t_end": str, "dup_other_session": bool, "context_s": "float64", "l0_ok": bool, "l1_ok": bool,
              "l2_ok_M0_range": bool, "retry": bool, "retry_K1K3": bool, "fail_level": str, "hrv_candidate": bool}
LAB_SCHEMA = {"dataset": str, "patient": str, "session": str, "record": str, "win": "int64", "t_label": str, "tier": str, "horizon": "int64",
              "state": str, "rec_excl": bool, "y": "int64", "event": "int64", "event_onset": str, "day": bool, "t_obs_coincident": bool,
              "reach_horizon": bool, "pos_gap_to_onset": bool, "pos_pending_to_onset": bool, "pos_short_to_onset": bool, "near_event_d2": bool,
              "pos_event_ru": "Int64", "t_ru_impact": "Int64", "y_N0": "int64", "event_N0": "int64"}
# E4 기기 공유 4쌍(동일인 아님, 선택적 민감도 6그룹, v2 기록 2026-11-21·2026-11-25 환자 식별 확정)
E4_GROUPS = dict(C.load_private("e4_groups_freeze", {}))   # 실제 환자별 그룹 지정은 비공개 설정
# 자체 시험용 합성 그룹(공개 가명 ID 형식, 실제 지정과 무관): 10명을 6그룹(쌍 4개 + 단독 2개)으로 묶는다
_SYNTH_E4_GROUPS = {"z1s01": "g1", "z1s02": "g1", "z1s03": "g2", "z1s04": "g2", "z2s01": "g3", "z2s02": "g3",
                    "z2s03": "g4", "z2s04": "g4", "z1s05": "g5", "z2s05": "g6"}


def _e4_groups_for(patients):
    """환자 ID 배열의 E4 그룹. 비공개 설정이 없으면 조용히 빈 값으로 대체하지 않고 중단한다."""
    if not E4_GROUPS:
        raise RuntimeError("[!] E4 그룹 지정(비공개 설정 e4_groups_freeze)이 없어 분할 표를 만들 수 없다. config_private/private_params.json 참조")
    return [E4_GROUPS.get(p, "") for p in patients]
LABEL_ONLY_COLS = {"horizon", "state", "rec_excl", "y", "event", "event_onset", "y_N0", "event_N0", "near_event_d2", "reach_horizon",
                   "pos_gap_to_onset", "pos_pending_to_onset", "pos_short_to_onset", "pos_event_ru", "t_ru_impact", "t_obs_coincident"}
CGM_PARTS = ("value", "mgdl", "glucose", "cgm", "meal", "insulin", "activity")
FEATURE_PARTS = ("m0_", "meannn", "sdnn", "rmssd", "pnn50", "sd1", "sd2")
LICENSES = {
    "physiocgm": "CC0 (figshare 10.6084/m9.figshare.28136294, figshare 페이지 확인 2026-10-28, docs/project-plan.md 0.4 10-28)",
    "d1namo": "CC BY-SA 4.0 (Zenodo 10.5281/zenodo.5651217, Version 1.2.0, 2018-10-19 공개, Zenodo 공식 레코드 페이지에서 확인 2026-11-25)",
}
FOLD_RULES = [
    "결측값 대체(imputation)·정규화(scaling)·특징 선택(feature selection)·하이퍼파라미터 최적화(tuning)·임계값(threshold) 결정은 외부 폴드의 학습 환자 데이터만으로 한다. 평가 환자의 값·분포·라벨은 쓰지 않는다.",
    "내부 검증(튜닝)이 필요하면 학습 환자 안에서 다시 환자 단위로 나눈다(GroupKFold 등). 창 단위 무작위 분할은 금지한다.",
    "개인 기준선은 같은 환자의 현재 창보다 앞선 창만 쓰고, 축소에 쓰는 모집단 값은 학습 환자에서만 계산한다(절대 규칙 4).",
    "모델 입력은 features 파일의 허용 열만 쓴다. labels 파일의 열(라벨·표시·민감도)과 CGM 유래 값, 기기 RR은 입력에 쓰지 않는다(절대 규칙 1).",
    "D1NAMO는 통합 학습을 별도로 결정하기 전까지 PhysioCGM 학습 폴드에 넣지 않고 독립 보조 평가에만 쓴다.",
    "평가 결과를 보고 설정·특징·임계값을 바꾸지 않는다(절대 규칙 3).",
]


# ============================================================ 재현 가능한 쓰기·해시
def sha256_file(path, chunk=1 << 20):
    """파일 SHA-256(16진수)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def csv_bytes(df):
    """표를 고정 형식 CSV 바이트로(UTF-8, 줄바꿈 \\n, 인덱스 없음)."""
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


def gzip_bytes(raw):
    """gzip 바이트(헤더 생성 시각 0, 파일 이름 없음, 압축 수준 고정) -> 같은 내용이면 같은 바이트."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=6) as g:
        g.write(raw)
    return buf.getvalue()


def write_bytes(path, b):
    """바이트를 파일로 쓰고 SHA-256을 돌려준다(덮어쓰기 금지)."""
    if path.exists():
        raise FileExistsError(path)
    path.write_bytes(b)
    return hashlib.sha256(b).hexdigest()


def apply_schema(df, schema):
    """열 순서·자료형을 고정한다. 스키마에 없는 열이 있으면 오류(열 추가를 조용히 허용하지 않음)."""
    extra = [c for c in df.columns if c not in schema]
    missing = [c for c in schema if c not in df.columns]
    if extra or missing:
        raise ValueError(f"스키마 불일치: 추가 {extra}, 누락 {missing}")
    out = df[list(schema)].copy()
    for c, t in schema.items():
        if t is str:
            out[c] = out[c].astype(object).where(out[c].notna(), "").astype(str)
        elif t is bool:
            out[c] = out[c].map(lambda v: str(v).strip().lower() in ("true", "1")).astype(bool)
        else:
            out[c] = out[c].astype(t)
    return out


# ============================================================ 원본 목록·코드 상태
def raw_manifest(roots):
    """원본 폴더의 파일 목록·크기·수정 시각(UTC). 내용 해시는 계산하지 않는다(무결성 미검증). 출력: DataFrame."""
    rows = []
    for ds, root in roots.items():
        if not root.exists():
            rows.append(dict(dataset=ds, path="", size=-1, mtime_utc="", note=f"폴더 없음: {root}"))
            continue
        for dp, dn, fn in os.walk(root):
            dn.sort()
            for f in sorted(fn):
                p = Path(dp) / f
                st = p.stat()
                rows.append(dict(dataset=ds, path=p.relative_to(REPO_ROOT).as_posix(), size=int(st.st_size),
                                 mtime_utc=pd.Timestamp(st.st_mtime_ns, unit="ns", tz="UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ"), note=""))
    return pd.DataFrame(rows, columns=["dataset", "path", "size", "mtime_utc", "note"]).sort_values(["dataset", "path"], kind="stable").reset_index(drop=True)


def git(*args):
    """읽기 전용 git 명령 결과(실패하면 오류 문자열)."""
    try:
        r = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", timeout=60)
        return r.stdout.strip() if r.returncode == 0 else f"ERROR({r.returncode}): {r.stderr.strip()}"
    except Exception as e:  # git이 없거나 실패해도 기록은 남긴다
        return f"ERROR: {type(e).__name__}: {e}"


def code_state(files):
    """Git HEAD와 관련 코드 파일별 SHA-256·변경 상태(git status --porcelain: ''=커밋과 같음, 'M'=수정, '??'=미추적)."""
    out = dict(git_head=git("rev-parse", "HEAD"), files=[])
    for f in files:
        p = REPO_ROOT / f
        st = git("status", "--porcelain", "--", f)
        out["files"].append(dict(path=f, exists=p.exists(), sha256=sha256_file(p) if p.exists() else "",
                                 git_status=st[:2].strip() if st and not st.startswith("ERROR") else ("" if not st else st),
                                 committed_blob=git("rev-parse", f"HEAD:{f}") if p.exists() else ""))
    return out


# ============================================================ 동결 표 만들기(합성 시험과 공용)
def t_label_of(t_start):
    """창 시작 문자열 -> 라벨 시점 t = 창 시작 + 5분 문자열(입력 [t-5, t))."""
    ns = pd.to_datetime(pd.Series(t_start)).to_numpy("datetime64[ns]").astype("int64") + C.ECG_INPUT_MIN * MIN_NS
    return pd.to_datetime(ns).strftime("%Y-%m-%d %H:%M:%S").to_numpy(dtype=object)


def align_uncertain_of(ds, p, t_start):
    """constants_v2.ALIGN_UNCERTAIN 구간과 입력 창 [w0, w0+5분)이 겹치는지(표시만)."""
    w0 = pd.to_datetime(pd.Series(t_start)).to_numpy("datetime64[ns]").astype("int64")
    m = np.zeros(len(w0), bool)
    for d, pp, a, b in C.ALIGN_UNCERTAIN:
        if d == ds and pp == p:
            a_, b_ = pd.Timestamp(a).value, pd.Timestamp(b).value
            m |= (w0 < b_) & (w0 + C.ECG_INPUT_MIN * MIN_NS > a_)
    return m


def build_freeze(F, Q, Lab):
    """동결 표를 만든다(메모리).
    입력: F(HRV 특징 표, 행 번호 = peaks_nk 행), Q(fullscan 창 품질 표), Lab(dict dataset -> 라벨 표).
    출력: dict(dataset -> dict(windows, features, labels, splits)), 미연결 정보 dict."""
    F = F.reset_index(drop=False).rename(columns={"index": "peaks_row"})
    F["t_label"] = t_label_of(F["t_start"])
    q = Q[KEY + QUALITY_COLS].copy()
    W = F.merge(q, on=KEY, how="left", validate="one_to_one", indicator=True)
    if (W["_merge"] != "both").any():
        raise ValueError(f"품질 표와 연결 안 되는 창 {int((W['_merge'] != 'both').sum())}개")
    W = W.drop(columns="_merge")
    out, info = {}, {}
    for ds in DATASETS:
        Wd = W[W["dataset"] == ds].copy()
        if not len(Wd):
            continue
        Ld = Lab.get(ds, pd.DataFrame(columns=["patient", "t"] + LABEL_COLS + ["tier"]))
        Ld = Ld[Ld["patient"].isin(Wd["patient"].unique())]
        nlab = Ld.groupby(["patient", "t"]).size().rename("n_label_rows").reset_index().rename(columns={"t": "t_label"})
        Wd = Wd.merge(nlab, on=["patient", "t_label"], how="left")
        Wd["n_label_rows"] = Wd["n_label_rows"].fillna(0).astype("int64")
        Wd["label_linked"] = Wd["n_label_rows"] > 0
        Wd["align_uncertain"] = False
        for p, g in Wd.groupby("patient"):
            Wd.loc[g.index, "align_uncertain"] = align_uncertain_of(ds, p, g["t_start"])
        win_cols = [c for c in WIN_SCHEMA]
        Wf = apply_schema(Wd[win_cols], WIN_SCHEMA).sort_values(KEY, kind="stable").reset_index(drop=True)
        feats = [f for f in F0_FEATS if f"M0_{f}" in Wd.columns]
        fcols = KEY + ["t_start", "tier"] + [f"M0_{f}" for f in feats] + [f"M0_why_{f}" for f in feats if f"M0_why_{f}" in Wd.columns] + \
            [c for c in F0_EXTRA if c in Wd.columns]
        # F0 자료형은 원본 저장 자료형을 그대로 따른다(정수 열을 실수로 바꾸면 "123" -> "123.0"으로 저장값이 달라짐)
        fs = {c: (str if c in KEY[:4] or c in ("t_start", "tier") or c.startswith("M0_why_") else ("int64" if c == "win" else
              src_dtype(Wd[c]))) for c in fcols}
        Ff = apply_schema(Wd[fcols], fs).sort_values(KEY, kind="stable").reset_index(drop=True)
        Lj = Wd[KEY + ["t_label", "tier"]].merge(Ld.rename(columns={"t": "t_label", "tier": "label_tier"}), on=["patient", "t_label"],
                                                 how="inner", suffixes=("", "_lab"))
        if "dataset_lab" in Lj.columns:
            Lj = Lj.drop(columns="dataset_lab")
        info[ds] = dict(tier_mismatch=int((Lj["tier"] != Lj["label_tier"]).sum()) if len(Lj) else 0,
                        n_windows=len(Wf), n_unlinked=int((~Wf["label_linked"]).sum()), feats=feats)
        Lj = Lj.drop(columns="label_tier")
        Lf = apply_schema(Lj, LAB_SCHEMA).sort_values(KEY + ["horizon"], kind="stable").reset_index(drop=True)
        out[ds] = dict(windows=Wf, features=Ff, labels=Lf, splits=make_splits(ds, sorted(Wf["patient"].unique())))
    return out, info


def src_dtype(col):
    """원본 열 자료형 -> 스키마 자료형(bool·int64·float64). 원본 저장값 보존용."""
    if pd.api.types.is_bool_dtype(col):
        return bool
    if pd.api.types.is_integer_dtype(col):
        return "int64"
    return "float64"


def make_splits(ds, patients):
    """분할 표. PhysioCGM = 환자마다 LOSO 폴드 1개(평가 1회) + E4 공유 6그룹(선택적 민감도). D1NAMO = 독립 보조 평가(폴드 없음)."""
    if ds == "physiocgm":
        return pd.DataFrame(dict(dataset=ds, patient=patients, role="loso_main", loso_fold=np.arange(1, len(patients) + 1, dtype="int64"),
                                 e4_group=_e4_groups_for(patients)))
    return pd.DataFrame(dict(dataset=ds, patient=patients, role="external_aux", loso_fold=np.full(len(patients), -1, dtype="int64"),
                             e4_group=""))


def fold_table(splits):
    """LOSO 폴드별 학습·평가 환자 목록(긴 형식). 출력: DataFrame[fold, patient, part(train/eval)]."""
    s = splits[splits["role"] == "loso_main"]
    rows = []
    for f in s["loso_fold"]:
        ev = s.loc[s["loso_fold"] == f, "patient"].tolist()
        tr = s.loc[s["loso_fold"] != f, "patient"].tolist()
        rows += [dict(fold=int(f), patient=p, part="eval") for p in ev] + [dict(fold=int(f), patient=p, part="train") for p in tr]
    return pd.DataFrame(rows, columns=["fold", "patient", "part"])


# ============================================================ 검사 Z1~Z8
def z5_split_checks(splits, ds):
    """Z5: 폴드 안 학습·평가 환자 중복 0, 환자별 평가 정확히 1회, D1NAMO는 PhysioCGM 폴드 밖. 출력: 검사 행 목록."""
    ck = []
    if ds == "physiocgm":
        ft = fold_table(splits)
        ov = sum(len(set(g[g.part == "train"].patient) & set(g[g.part == "eval"].patient)) for _, g in ft.groupby("fold"))
        ev = ft[ft.part == "eval"].patient.value_counts()
        pts = set(splits.patient)
        ck.append(("Z5_train_eval_overlap_in_fold", 0, int(ov)))
        ck.append(("Z5_each_patient_eval_once", True, bool(set(ev.index) == pts and (ev == 1).all())))
        ck.append(("Z5_e4_group_assigned", True, bool(splits.e4_group.ne("").all())))
    else:
        ck.append(("Z5_d1namo_not_in_loso", True, bool((splits.role == "external_aux").all() and (splits.loso_fold == -1).all())))
    return ck


def forbidden(cols, parts):
    return [c for c in cols if any(s in c.lower() for s in parts)]


def table_checks(ds, T, info, F_src, peaks):
    """Z3·Z4·Z7 검사. 출력: 검사 행 목록 [(이름, 기대, 결과)]."""
    W, Fe, L = T["windows"], T["features"], T["labels"]
    ck = []
    ck.append(("Z3_window_key_unique", 0, int(W.duplicated(KEY).sum())))
    ck.append(("Z3_t_label_eq_w0_plus_5min", True, bool((t_label_of(W["t_start"]) == W["t_label"].to_numpy()).all())))
    ck.append(("Z3_label_key_horizon_unique", 0, int(L.duplicated(KEY + ["horizon"]).sum())))
    ck.append(("Z3_label_rows_eq_n_label_rows", int(W["n_label_rows"].sum()), len(L)))
    ck.append(("Z3_label_tier_eq_window_tier", 0, info["tier_mismatch"]))
    ck.append(("Z3_features_rows_eq_windows", len(W), len(Fe)))
    ck.append(("Z3_windows_preserved_incl_unlinked", int((F_src["dataset"] == ds).sum()), len(W)))
    ck.append(("Z4_windows_no_label_or_cgm_cols", "[]", str(sorted(set(W.columns) & LABEL_ONLY_COLS) + forbidden(W.columns, CGM_PARTS))))
    ck.append(("Z4_features_no_label_or_cgm_cols", "[]", str(sorted(set(Fe.columns) & LABEL_ONLY_COLS) + forbidden(Fe.columns, CGM_PARTS))))
    ck.append(("Z4_labels_no_feature_or_cgm_cols", "[]", str(forbidden(L.columns, FEATURE_PARTS + CGM_PARTS))))
    ck.append(("Z4_features_no_LF_HF", "[]", str([c for c in Fe.columns if any(s in c for s in ("_LF", "_HF"))])))
    # Z7: 피크 구조(행 맞춤·오프셋·본체 피크 수)
    off, pk = peaks["offsets"], peaks["peaks"]
    r = W["peaks_row"].to_numpy()
    ok_struct = bool(len(off) == len(peaks["row"]) + 1 and off[0] == 0 and off[-1] == len(pk) and (np.diff(off) >= 0).all())
    ck.append(("Z7_peaks_offsets_structure", True, ok_struct))
    same = bool((peaks["dataset"][r] == W["dataset"].to_numpy()).all() and (peaks["patient"][r] == W["patient"].to_numpy()).all()
                and (peaks["session"][r] == W["session"].to_numpy()).all() and (peaks["t_start"][r] == W["t_start"].to_numpy()).all())
    ck.append(("Z7_peaks_row_matches_window", True, same))
    nb = 0
    if ok_struct:
        ctx_n = np.round(W["context_s_now"].to_numpy() * 250).astype("int64")
        for i, rr in enumerate(r):
            seg = pk[off[rr]:off[rr + 1]]
            nb += int((seg >= ctx_n[i]).sum() != W["n_peaks_nk"].iat[i])
    ck.append(("Z7_body_peaks_eq_n_peaks_nk", 0, nb if ok_struct else -1))
    return ck


def z2_checks(ds, L, W, ref):
    """Z2: D1 최종 라벨 집계(환자 x 지평 x 층 양성·사건·음성)와 동결 라벨 수가 같은지. ref = label_final summary_by_patient."""
    ck = []
    Lc = L[L.tier.isin(["A", "B"])]
    g = Lc.assign(pos=(Lc.y == 1).astype(int), neg=(Lc.y == 0).astype(int),
                  ev=np.where(Lc.y == 1, Lc.patient + ":" + Lc.event.astype(str), None)).groupby(["patient", "horizon", "tier"])
    mine = pd.DataFrame(dict(n_pos=g.pos.sum(), n_events=g.ev.nunique(), n_neg=g.neg.sum()))
    r = ref[(ref.dataset == ds) & ref.tier.isin(["A", "B"]) & ref.patient.isin(W.patient.unique())].set_index(["patient", "horizon", "tier"])
    nd = 0
    for k, row in r.iterrows():
        got = tuple(int(x) for x in mine.loc[k, ["n_pos", "n_events", "n_neg"]]) if k in mine.index else (0, 0, 0)
        nd += got != (int(row.n_pos), int(row.n_events), int(row.n_neg))
    ck.append(("Z2_label_counts_eq_D1_summary(mismatch rows)", 0, int(nd)))
    ck.append(("Z2_reference_rows", True, len(r) > 0))
    return ck


# ============================================================ 데이터 카드
def z9_f0_checks(f0_bytes, src_str):
    """Z9: 동결 F0 파일(gzip 바이트)의 키별 저장값·결측이 원본 features 저장 문자열과 전수 같은지.
    입력: f0_bytes(동결 features_F0.csv.gz 바이트), src_str(원본 features를 dtype=str·keep_default_na=False로 읽은 표).
    출력: 검사 행 목록 [(이름, 기대, 결과)]."""
    G = pd.read_csv(io.BytesIO(gzip.decompress(f0_bytes)), dtype=str, keep_default_na=False)
    cols = [c for c in G.columns if c not in KEY]
    m = G.merge(src_str[KEY + cols], on=KEY, how="left", suffixes=("", "__src"), indicator=True)
    n_missing_key = int((m["_merge"] != "both").sum())
    n_val, n_na = 0, 0
    for c in cols:
        a, b = m[c], m[c + "__src"].fillna("<키 없음>")
        n_val += int((a != b).sum())
        n_na += int(((a == "") != (b == "")).sum())
    return [("Z9_f0_keys_found_in_source", 0, n_missing_key), ("Z9_f0_cells_compared", True, len(G) * len(cols) > 0),
            ("Z9_f0_value_string_mismatch", 0, n_val), ("Z9_f0_missing_pattern_mismatch", 0, n_na)]


def counts_table(T):
    """지평 x 층: 창 수·라벨 연결 창·양성·사건·음성. 데이터 카드와 Z8에 같은 표를 쓴다."""
    W, L = T["windows"], T["labels"]
    rows = []
    for H in sorted(L.horizon.unique()):
        for tier in ("A", "B"):
            l = L[(L.horizon == H) & (L.tier == tier)]
            rows.append(dict(horizon=int(H), tier=tier, n_windows=int((W.tier == tier).sum()), n_linked=int(((W.tier == tier) & W.label_linked).sum()),
                             n_pos=int((l.y == 1).sum()), n_events=int(l.loc[l.y == 1, ["patient", "event"]].drop_duplicates().shape[0]),
                             n_neg=int((l.y == 0).sum())))
    return pd.DataFrame(rows)


def md_table(df):
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def data_card(tag, frozen, info, manifest_summary):
    """표에서 자동 생성한 데이터 카드(Markdown 문자열)와 카드에 쓴 수치 표 dict."""
    used = {}
    L = [f"# Gluvi v2 동결 데이터 카드 ({tag})", "",
         "용도: 연구용(ECG 기반 저혈당 예측 탐색). 진단·치료 등 임상 판단에 쓰지 않는다. 결과는 '가능성'·'경향'으로 해석한다.", "",
         "## 1. 출처·라이선스"]
    for ds in frozen:
        L.append(f"- {ds}: {LICENSES[ds]}")
    L += ["- 원본 무결성: 원본 파일은 목록·크기·수정 시각만 기록했다(`raw_manifest.csv.gz`). 내용 해시는 계산하지 않아 원본 내용의 무결성은 검증되지 않았다.",
          "- 가공 입력과 동결 산출물은 SHA-256으로 기록했다(`manifest.json`).", "",
          "## 2. 기기·신호",
          "- ECG: Zephyr BioHarness 3, 250 Hz(두 데이터셋). CGM: PhysioCGM Dexcom G6(5분, Quamer 2025 p2), D1NAMO mmol/L 값을 x18.016로 mg/dL 환산.",
          "- R피크: NeuroKit2 기본 검출(저장 피크 `peaks_nk.npz`). 검출 정확도는 확정되지 않았다(사람 정답 없음).", "",
          "## 3. 라벨(D1 최종, `labels_final_20261125_a`)",
          "- <= 70 mg/dL, N15(첫~마지막 <= 70 측정 시각 차 >= 15분), 사건 P3·R30·G1, 첫 > 70에서 종료, 회복기 [e, e+35) 제외, Low·High 판정 보류, "
          "strict7.5 끊김, 최근 CGM 5분, 음성 D1', t = 시계 5분 격자, 입력 [t-5, t), 지평 15·30·45·60분(H30 주), 종일.", "",
          "## 4. 품질 층",
          "- 층 A(주 분석) = 재시도 K1&K3 통과 AND M0 통과. 층 B(탐색) = M0 통과이나 K1&K3 미통과. 기준 변경 없음.",
          f"- F0 특징(기존 M0 저장값): {', '.join(next(iter(info.values()))['feats']) if info else ''}. LF·HF는 포함하지 않는다.", "",
          "## 5. 수(지평 x 층)"]
    for ds, T in frozen.items():
        ct = counts_table(T)
        used[ds] = ct
        L += [f"### {ds} (환자 {T['windows'].patient.nunique()}명, 창 {len(T['windows'])}, 라벨 미연결 창 {info[ds]['n_unlinked']})", "", md_table(ct), ""]
    L += ["## 6. 분할", "- PhysioCGM: 10 ID LOSO(주, 환자마다 평가 1회), E4 기기 공유 6그룹은 선택적 민감도(동일인 아님).",
          "- D1NAMO: 독립 보조 평가 집합(PhysioCGM 학습 폴드에 넣지 않음, 통합 학습은 별도 결정).", "",
          "## 7. 누출 방지(폴드 안 수행 원칙)"] + [f"- {x}" for x in FOLD_RULES] + ["",
          "## 8. 알려진 한계",
          "- ECG–CGM 분 단위 시각 정렬은 독립 검증할 수 없다. 시각 이동은 하지 않았다.",
          "- 라벨 정의는 Battelino 2023 정의와 다르다(< 70 vs <= 70, 15분 해석, 종료·병합 규칙).",
          "- 양성·음성 CGM 충분성 비대칭이 정의상 남는다(층 A 영향은 PhysioCGM H60 1건).",
          "- Low·High 내보내기 의미 미확인, D1NAMO 회복 불확실·계단 확인 불가(NA), D1NAMO 양성 사건은 2명에 몰려 있다.",
          "- 데이터셋별 표본이 작다(PhysioCGM 10명, D1NAMO 9명).", "",
          "## 9. 파일", manifest_summary]
    return "\n".join(L) + "\n", used


def z8_card_check(card, used):
    """Z8: 카드 안 수치 표가 동결 표에서 다시 계산한 수와 같은지(카드 Markdown을 다시 읽어 비교)."""
    nd = 0
    for ds, ct in used.items():
        head = "| " + " | ".join(ct.columns) + " |"
        seg = card.split(f"### {ds} ", 1)[1].split(head, 1)[1].split("\n\n", 1)[0].strip().splitlines()[1:]
        got = [[x.strip() for x in r.strip("|").split("|")] for r in seg]
        exp = [[str(v) for v in r] for r in ct.itertuples(index=False)]
        nd += int(got != exp)
    return [("Z8_card_numbers_eq_tables", 0, nd)]


# ============================================================ 실행
def load_inputs(patients):
    """가공 입력을 읽는다(읽기만). 출력: (F, Q, Lab, ref, peaks)."""
    # 실수는 왕복 정확 파서(round_trip)로 읽는다: 기본 파서는 마지막 자리가 바뀌어 다시 쓸 때 저장 문자열이 달라짐(v76)
    RT = "round_trip"
    F = pd.read_csv(INPUTS["features"], dtype={"patient": str, "session": str, "record": str}, float_precision=RT)
    Q = pd.read_csv(INPUTS["windows_all"], usecols=KEY + QUALITY_COLS, dtype={"patient": str, "session": str, "record": str}, float_precision=RT)
    Lab = {ds: pd.read_csv(INPUTS[f"labels_{ds}"], dtype={"patient": str, "t": str, "event_onset": str, "state": str, "tier": str},
                           keep_default_na=False, na_values={"pos_event_ru": [""], "t_ru_impact": [""]}, float_precision=RT) for ds in DATASETS}
    ref = pd.concat([pd.read_csv(INPUTS[f"label_summary_{ds}"], dtype={"patient": str}) for ds in DATASETS], ignore_index=True)
    z = np.load(INPUTS["peaks"], allow_pickle=False)
    peaks = {k: z[k] for k in z.files}
    if patients:
        keep = F[["dataset", "patient"]].apply(tuple, axis=1).isin(patients)
        F = F[keep]   # 행 번호(= peaks_nk 행)는 그대로 둔다
        Lab = {ds: L[L.patient.isin([p for d, p in patients if d == ds])] for ds, L in Lab.items()}
    return F, Q, Lab, ref, peaks


def run(args):
    out_p, out_r = PROC / f"frozen_{args.tag}", RES / f"data_freeze_{args.tag}"
    for o in (out_p, out_r):
        if o.exists():
            sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {o}")
    if args.patients:
        patients = [tuple(x.split("/")) for x in args.patients.split(",")]
    elif args.allow_full:
        patients = None
    else:
        sys.exit("[중단] --patients를 주거나 전체 동결이면 --allow-full을 붙인다")
    t0 = time.time()
    in_hash0 = {k: sha256_file(v) for k, v in INPUTS.items()}
    F, Q, Lab, ref, peaks = load_inputs(patients)
    frozen, info = build_freeze(F, Q, Lab)
    frozen2, _ = build_freeze(F, Q, Lab)   # Z6: 같은 입력으로 두 번 만들어 바이트 비교
    src_str = pd.read_csv(INPUTS["features"], dtype=str, keep_default_na=False)   # Z9 기준: 원본 저장 문자열 그대로
    t_raw = time.time()
    rawm = raw_manifest(RAW_ROOTS)
    raw_sec = round(time.time() - t_raw, 1)   # 원본 목록 생성 시간(전체 실행 예상 시간 판단용)
    ck = []
    files = {}   # 상대 경로 -> 바이트
    for ds, T in frozen.items():
        for name, df in (("windows", T["windows"]), ("features_F0", T["features"]), ("labels", T["labels"])):
            files[f"{ds}/{name}.csv.gz"] = gzip_bytes(csv_bytes(df))
            b2 = gzip_bytes(csv_bytes(frozen2[ds][{"features_F0": "features"}.get(name, name)]))
            ck.append(dict(dataset=ds, check=f"Z6_rebuild_bytes_equal_{name}", expected=True, got=files[f"{ds}/{name}.csv.gz"] == b2))
        for n, e, g in z9_f0_checks(files[f"{ds}/features_F0.csv.gz"], src_str):
            ck.append(dict(dataset=ds, check=n, expected=e, got=g))
        files[f"{ds}/splits.csv"] = csv_bytes(T["splits"])
        files[f"{ds}/folds.csv"] = csv_bytes(fold_table(T["splits"]))
        for n, e, g in table_checks(ds, T, info[ds], F, peaks) + z2_checks(ds, T["labels"], T["windows"], ref) + z5_split_checks(T["splits"], ds):
            ck.append(dict(dataset=ds, check=n, expected=e, got=g))
    files["raw_manifest.csv.gz"] = gzip_bytes(csv_bytes(rawm))
    cs = code_state(CODE_FILES)
    out_p.mkdir(parents=True)
    for ds in frozen:
        (out_p / ds).mkdir()
    out_hash = {rel: write_bytes(out_p / rel, b) for rel, b in files.items()}
    shutil.copyfile(INPUTS["peaks"], out_p / "peaks_nk.npz")
    out_hash["peaks_nk.npz"] = sha256_file(out_p / "peaks_nk.npz")
    ck.append(dict(dataset="all", check="Z7_peaks_copy_hash_eq_source", expected=in_hash0["peaks"], got=out_hash["peaks_nk.npz"]))
    for rel, h in out_hash.items():
        if rel != "peaks_nk.npz":
            ck.append(dict(dataset="all", check=f"Z6_written_hash_eq_memory:{rel}", expected=hashlib.sha256(files[rel]).hexdigest(), got=sha256_file(out_p / rel)))
    in_hash1 = {k: sha256_file(v) for k, v in INPUTS.items()}
    for k in INPUTS:
        ck.append(dict(dataset="all", check=f"Z1_input_unchanged:{k}", expected=in_hash0[k], got=in_hash1[k]))
    manifest = dict(tag=args.tag, definition_doc="v2/design-notes.md v74 이후 결정 기록 2026-11-25(D1 최종 라벨, D2 동결 설계)",
                    patients="all" if patients is None else [f"{a}/{b}" for a, b in patients],
                    raw_integrity="원본은 목록·크기·수정 시각만 기록(raw_manifest.csv.gz). 내용 해시 없음 = 원본 무결성 미검증",
                    raw_files=int((rawm["size"] >= 0).sum()), raw_bytes=int(rawm["size"].clip(lower=0).sum()),
                    inputs={k: dict(path=v.relative_to(REPO_ROOT).as_posix(), sha256=in_hash0[k]) for k, v in INPUTS.items()},
                    outputs={rel: dict(sha256=h) for rel, h in sorted(out_hash.items())},
                    schemas=dict(windows={k: str(v.__name__ if isinstance(v, type) else v) for k, v in WIN_SCHEMA.items()},
                                 labels={k: str(v.__name__ if isinstance(v, type) else v) for k, v in LAB_SCHEMA.items()}),
                    row_order=dict(windows=KEY, features_F0=KEY, labels=KEY + ["horizon"]), gzip=dict(mtime=0, filename="", compresslevel=6),
                    licenses=LICENSES, fold_rules=FOLD_RULES, code=cs,
                    versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__))
    msum = "\n".join(f"- `{rel}` sha256 {h[:16]}..." for rel, h in sorted(out_hash.items()))
    card, used = data_card(args.tag, frozen, info, msum)
    for n, e, g in z8_card_check(card, used):
        ck.append(dict(dataset="all", check=n, expected=e, got=g))
    (out_p / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True, default=str), encoding="utf-8")
    (out_p / "data_card.md").write_text(card, encoding="utf-8")
    ck = pd.DataFrame(ck)
    ck["ok"] = [str(e) == str(g) for e, g in zip(ck.expected, ck.got)]
    out_r.mkdir(parents=True)
    ck.to_csv(out_r / "checks.csv", index=False, encoding="utf-8")
    run_info = dict(tag=args.tag, seconds=round(time.time() - t0, 1), raw_manifest_seconds=raw_sec, raw_files=int((rawm["size"] >= 0).sum()),
                    raw_bytes=int(rawm["size"].clip(lower=0).sum()), checks_pass=int(ck.ok.sum()), checks_total=len(ck), info=info,
                    created_utc=pd.Timestamp.now(tz="UTC").isoformat(), outputs=str(out_p.relative_to(REPO_ROOT)))
    (out_r / "run_info.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (out_r / "report.md").write_text(f"# D2 데이터 동결 ({args.tag})\n\n- 검사 {run_info['checks_pass']}/{run_info['checks_total']}, {run_info['seconds']}초\n\n"
                                     + md_table(ck[["dataset", "check", "expected", "got", "ok"]]) + "\n", encoding="utf-8")
    print(f"완료: 검사 {run_info['checks_pass']}/{run_info['checks_total']}, {run_info['seconds']}초 -> {out_p.relative_to(REPO_ROOT)}")
    if (~ck.ok).any():
        print(ck[~ck.ok].to_string())
    return 0 if ck.ok.all() else 1


# ============================================================ selftest(합성, 임시 폴더만 사용)
def synth():
    """합성 입력: PhysioCGM 2명(<환자ID>·<환자ID>) + D1NAMO 1명, 창 7개(층 A·B, 라벨 미연결 1개, 다른 세션 1개)."""
    rows = [("physiocgm", "z1s01", "s1", "r1", 0, "2046-12-21 10:00:00", "A"), ("physiocgm", "z1s01", "s1", "r1", 1, "2046-12-21 10:05:00", "B"),
            ("physiocgm", "z1s01", "s2", "r1", 0, "2046-12-22 09:00:00", "A"), ("physiocgm", "z2s01", "s1", "r1", 0, "2047-03-23 12:00:00", "A"),
            ("physiocgm", "z2s01", "s1", "r1", 1, "2047-03-23 12:05:00", "A"), ("d1namo", "902", "s1", "na", 0, "2039-05-23 10:00:00", "A"),
            ("d1namo", "902", "s1", "na", 3, "2039-05-23 10:15:00", "B")]
    F = pd.DataFrame(rows, columns=KEY + ["t_start", "tier"])
    F["context_s_now"] = 20.0
    rng_n = [5, 6, 4, 7, 5, 6, 3]
    F["n_peaks_nk"] = rng_n
    for f in ("MeanNN", "SDNN", "RMSSD", "pNN50", "SD2", "SD1", "LF"):
        F[f"M0_{f}"] = np.linspace(1, 2, len(F)) + len(f)
        F[f"M0_why_{f}"] = "ok"
    for c in F0_EXTRA:
        F[c] = 1 if c != "M0_l2_ok" else True
    # 피크: 맥락(20초 = 5000샘플) 앞에 2개 + 본체 n개
    lens, allp = [], []
    for n in rng_n:
        p = np.concatenate([[100, 2000], 5000 + np.arange(n) * 200]).astype("int32")
        allp.append(p)
        lens.append(len(p))
    peaks = dict(row=np.arange(len(F), dtype="int64"), offsets=np.concatenate([[0], np.cumsum(lens)]).astype("int64"), peaks=np.concatenate(allp),
                 t_start=F.t_start.to_numpy(str), dataset=F.dataset.to_numpy(str), patient=F.patient.to_numpy(str), session=F.session.to_numpy(str))
    Q = F[KEY].copy()
    for c in QUALITY_COLS:
        Q[c] = {"t_end": "x", "fail_level": "", "context_s": 20.0}.get(c, True)
    lab = []
    for (ds, p, s, r, w, t, tier) in rows:
        if (p, w, s) == ("z1s01", 0, "s2"):
            continue   # 라벨 미연결 창
        tl = str(t_label_of([t])[0])
        for H in (15, 30, 45, 60):
            y = 1 if (p == "z2s01" and w == 1 and H >= 30) else 0
            lab.append(dict(dataset=ds, patient=p, t=tl, horizon=H, state="positive" if y else "negative", rec_excl=False, y=y, event=0 if y else -1,
                            event_onset="2047-03-23 12:30:00" if y else "", tier=tier, day=True, t_obs_coincident=False, reach_horizon=True,
                            pos_gap_to_onset=False, pos_pending_to_onset=False, pos_short_to_onset=False, near_event_d2=False,
                            pos_event_ru=0 if ds == "physiocgm" and y else pd.NA, t_ru_impact=0 if ds == "physiocgm" else pd.NA,
                            y_N0=y, event_N0=0 if y else -1))
    Lab = {ds: g.reset_index(drop=True) for ds, g in pd.DataFrame(lab).groupby("dataset")}
    return F, Q, Lab, peaks


def selftest():
    """합성 입력으로 동결 규칙·재현성·검사 검출력을 확인한다(임시 폴더만 쓰고 저장소에는 쓰지 않음). 실패가 있으면 1."""
    # 자체 시험은 합성 E4 그룹을 쓴다(실제 그룹 지정은 비공개 설정)
    E4_GROUPS.clear()
    E4_GROUPS.update(_SYNTH_E4_GROUPS)
    fails, n = [], [0]

    def ok(name, cond):
        n[0] += 1
        print(("[OK] " if cond else "[실패] ") + name)
        if not cond:
            fails.append(name)
    F, Q, Lab, peaks = synth()
    fr, info = build_freeze(F, Q, Lab)
    P_, D_ = fr["physiocgm"], fr["d1namo"]
    ok("창 전부 보존(라벨 미연결 포함): PhysioCGM 5·D1NAMO 2", len(P_["windows"]) == 5 and len(D_["windows"]) == 2)
    ok("라벨 미연결 창 1개 표시, 라벨 행 = 연결 창 x 4지평", info["physiocgm"]["n_unlinked"] == 1 and len(P_["labels"]) == 4 * 4)
    ok("t_label = 창 시작 + 5분", P_["windows"].loc[0, "t_label"] == "2046-12-21 10:05:00")
    ok("F0: SD1 저장값 있으면 포함, LF 제외", "M0_SD1" in P_["features"].columns and not any("LF" in c for c in P_["features"].columns))
    F2 = F.drop(columns=["M0_SD1", "M0_why_SD1"])
    ok("F0: SD1 저장 열이 없으면 넣지 않음(새 계산 없음)", "M0_SD1" not in build_freeze(F2, Q, Lab)[0]["physiocgm"]["features"].columns)
    ok("자료형 고정: win int64, y int64, pos_event_ru Int64, label_linked bool",
       str(P_["windows"].win.dtype) == "int64" and str(P_["labels"].y.dtype) == "int64" and str(P_["labels"].pos_event_ru.dtype) == "Int64"
       and P_["windows"].label_linked.dtype == bool)
    ok("열 순서 = 스키마 순서", list(P_["windows"].columns) == list(WIN_SCHEMA) and list(P_["labels"].columns) == list(LAB_SCHEMA))
    # 행 순서 무관: 입력을 뒤섞어도 같은 바이트
    perm = np.random.default_rng(20261126).permutation(len(F))
    Fs = F.iloc[perm]
    fr_s, _ = build_freeze(Fs, Q.iloc[::-1], {k: v.iloc[::-1] for k, v in Lab.items()})
    ok("입력 행 순서를 바꿔도 출력 바이트 같음(windows·labels·features)",
       all(gzip_bytes(csv_bytes(fr[d][k])) == gzip_bytes(csv_bytes(fr_s[d][k])) for d in fr for k in ("windows", "labels", "features")))
    b1, b2 = gzip_bytes(b"abc\n"), gzip_bytes(b"abc\n")
    ok("gzip 재현: 같은 내용 = 같은 바이트, 헤더 생성 시각 0", b1 == b2 and b1[4:8] == b"\x00\x00\x00\x00")
    ok("gzip 왕복 내용 같음", gzip.decompress(gzip_bytes(csv_bytes(P_["labels"]))) == csv_bytes(P_["labels"]))
    # 검사
    ck = dict((n_, (e, g)) for n_, e, g in table_checks("physiocgm", P_, info["physiocgm"], F, peaks))
    ok("Z3·Z4·Z7 합성 통과", all(str(e) == str(g) for e, g in ck.values()))
    bad = dict(peaks)
    bad["peaks"] = bad["peaks"].copy()
    bad["peaks"][bad["offsets"][0]:bad["offsets"][1]] = 0   # 첫 창 본체 피크를 맥락 쪽으로 옮김
    ck_b = dict((n_, (e, g)) for n_, e, g in table_checks("physiocgm", P_, info["physiocgm"], F, bad))
    ok("Z7 고장 주입 검출(본체 피크 수 불일치)", str(ck_b["Z7_body_peaks_eq_n_peaks_nk"][0]) != str(ck_b["Z7_body_peaks_eq_n_peaks_nk"][1]))
    Pw = dict(P_)
    Pw["windows"] = P_["windows"].assign(y=0)
    ck_c = dict((n_, (e, g)) for n_, e, g in table_checks("physiocgm", Pw, info["physiocgm"], F, peaks))
    ok("Z4 고장 주입 검출(windows에 라벨 열 y)", ck_c["Z4_windows_no_label_or_cgm_cols"][1] != "[]")
    sp = make_splits("physiocgm", sorted(_SYNTH_E4_GROUPS))   # 합성 ID 10개(합성 그룹 지정과 같은 집합)
    z5 = dict((n_, (e, g)) for n_, e, g in z5_split_checks(sp, "physiocgm"))
    ok("Z5 10명 LOSO: 폴드 안 중복 0, 환자별 평가 1회, 6그룹 지정", all(str(e) == str(g) for e, g in z5.values())
       and sp.e4_group.nunique() == 6)
    sp_bad = sp.copy()
    sp_bad.loc[1, "loso_fold"] = 1   # 두 환자가 같은 폴드에서 평가
    z5b = dict((n_, (e, g)) for n_, e, g in z5_split_checks(sp_bad, "physiocgm"))
    ok("Z5 고장 주입 검출(한 폴드에 평가 환자 2명 -> 다른 환자 평가 0회)", str(z5b["Z5_each_patient_eval_once"][0]) != str(z5b["Z5_each_patient_eval_once"][1]))
    ft = fold_table(sp)
    ok("폴드 표: 10폴드 x (평가 1 + 학습 9)", ft.groupby("fold").part.value_counts().unstack().eq([1, 9]).all().all() and ft.fold.nunique() == 10)
    ok("Z5 D1NAMO = 독립 보조(폴드 밖)", all(str(e) == str(g) for _, e, g in z5_split_checks(D_["splits"], "d1namo")))
    ref = pd.DataFrame([dict(dataset="physiocgm", patient="z2s01", horizon=H, tier="A", n_pos=int(H >= 30), n_events=int(H >= 30), n_neg=2 - int(H >= 30))
                        for H in (15, 30, 45, 60)] + [dict(dataset="physiocgm", patient="z1s01", horizon=H, tier=t, n_pos=0, n_events=0, n_neg=1)
                                                    for H in (15, 30, 45, 60) for t in ("A", "B")])
    z2 = z2_checks("physiocgm", P_["labels"], P_["windows"], ref)
    ok("Z2 합성 기준 수와 일치", z2[0][2] == 0)
    ref_bad = ref.copy()
    ref_bad.loc[0, "n_neg"] = 99
    ok("Z2 고장 주입 검출", z2_checks("physiocgm", P_["labels"], P_["windows"], ref_bad)[0][2] == 1)
    card, used = data_card("synth", fr, info, "- (synth)")
    ok("Z8 데이터 카드 수치 = 표", z8_card_check(card, used)[0][2] == 0)
    # 실제 카드 행 하나의 음성 수를 바꿔 넣는다(주입 문자열이 카드에 실제로 있는지도 확인)
    r0 = used["physiocgm"].iloc[1]
    row_s = "| " + " | ".join(str(v) for v in r0) + " |"
    row_bad = "| " + " | ".join(str(v) for v in list(r0)[:-1] + [int(r0.iloc[-1]) + 7]) + " |"
    ok("Z8 고장 주입 검출(카드 숫자 변경)", row_s in card and z8_card_check(card.replace(row_s, row_bad, 1), used)[0][2] >= 1)
    # Z9: 원본을 저장 문자열로 만든 뒤(실수 긴 자리·정수·결측 포함) 동결 F0와 전수 비교, 고장 주입 2종
    F9 = F.copy()
    F9.loc[0, "M0_SDNN"] = 234.91575406427359   # 17자리 실수(기본 파서에서 끝자리가 바뀌던 값)
    F9["M0_SD2"] = F9["M0_SD2"].astype(float)
    F9.loc[1, "M0_SD2"] = np.nan                # 결측
    F9["M0_n_rr"] = np.arange(len(F9), dtype="int64") + 100
    src_csv = csv_bytes(F9)
    F9r = pd.read_csv(io.BytesIO(src_csv), dtype={"patient": str, "session": str, "record": str}, float_precision="round_trip")
    F9s = pd.read_csv(io.BytesIO(src_csv), dtype=str, keep_default_na=False)
    fr9, _ = build_freeze(F9r, Q, Lab)
    fb = gzip_bytes(csv_bytes(fr9["physiocgm"]["features"]))
    z9 = dict((n_, (e, g)) for n_, e, g in z9_f0_checks(fb, F9s))
    ok("Z9 합성 통과(17자리 실수·정수·결측 원본 문자열 동일)", all(str(e) == str(g) for e, g in z9.values()))
    F9d = pd.read_csv(io.BytesIO(src_csv), dtype={"patient": str, "session": str, "record": str})   # 기본 파서 = v76 실패 재현
    fbd = gzip_bytes(csv_bytes(build_freeze(F9d.assign(M0_n_rr=F9d.M0_n_rr.astype(float)), Q, Lab)[0]["physiocgm"]["features"]))
    ok("Z9 고장 주입 검출(기본 파서·정수 -> 실수 = v76 실패 재현)", z9_f0_checks(fbd, F9s)[2][2] >= 1)
    Gx = pd.read_csv(io.BytesIO(gzip.decompress(fb)), dtype=str, keep_default_na=False)
    Gx.loc[2, "M0_RMSSD"] = ""                  # 값 -> 결측
    z9x = z9_f0_checks(gzip_bytes(csv_bytes(Gx)), F9s)
    ok("Z9 고장 주입 검출(값을 결측으로 바꿈 -> 값·결측 불일치)", z9x[2][2] >= 1 and z9x[3][2] >= 1)
    Gy = pd.read_csv(io.BytesIO(gzip.decompress(fb)), dtype=str, keep_default_na=False)
    Gy.loc[0, "win"] = "999"                    # 원본에 없는 키
    ok("Z9 고장 주입 검출(원본에 없는 키)", z9_f0_checks(gzip_bytes(csv_bytes(Gy)), F9s)[0][2] >= 1)
    ok("데이터 카드에 라이선스·원본 무결성 미검증·폴드 안 원칙 포함",
       "CC BY-SA 4.0" in card and "CC0" in card and "무결성은 검증되지 않았다" in card and "결측값 대체" in card)
    # 원본 목록·코드 상태(임시 폴더, 실제 git 읽기)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "raw"
        (d / "b").mkdir(parents=True)
        (d / "a.txt").write_bytes(b"12345")
        (d / "b" / "c.bin").write_bytes(b"1")
        global REPO_ROOT
        keep = REPO_ROOT
        REPO_ROOT = Path(td)
        try:
            rm = raw_manifest({"x": d, "y": Path(td) / "none"})
        finally:
            REPO_ROOT = keep
        ok("원본 목록: 파일 2개 경로·크기 정렬, 없는 폴더는 표시", list(rm.path[rm.dataset == "x"]) == ["raw/a.txt", "raw/b/c.bin"]
           and list(rm["size"][rm.dataset == "x"]) == [5, 1] and rm.note[rm.dataset == "y"].iloc[0].startswith("폴더 없음"))
        p1 = Path(td) / "f.gz"
        h = write_bytes(p1, b"xyz")
        ok("쓰기 해시 = 파일 SHA-256, 덮어쓰기 거부", h == sha256_file(p1) and _raises(lambda: write_bytes(p1, b"q")))
    cs = code_state(["scripts/preprocessing/data_freeze.py", "scripts/labeling/label_final.py"])
    ok("코드 상태: Git HEAD 40자, 파일 해시 64자, 상태 기록", len(cs["git_head"]) == 40 and all(len(f["sha256"]) == 64 for f in cs["files"]))
    print("  코드 상태(참고): " + ", ".join(f"{f['path']}={f['git_status'] or 'clean'}" for f in cs["files"]))
    ok("스키마 불일치 시 오류(열 추가를 조용히 허용 안 함)", _raises(lambda: apply_schema(P_["windows"].assign(extra=1), WIN_SCHEMA)))
    print(f"selftest {'통과' if not fails else '실패'}: {n[0] - len(fails)}/{n[0]}")
    return 1 if fails else 0


def _raises(fn):
    try:
        fn()
    except Exception:
        return True
    return False


def main():
    ap = argparse.ArgumentParser(description="v2 D2 데이터 동결(기존 산출물 연결·고정, 새 계산 없음)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--patients", default="", help="예: physiocgm/<환자ID>,d1namo/<환자ID>")
    r.add_argument("--allow-full", action="store_true")
    a = ap.parse_args()
    sys.exit(selftest() if a.cmd == "selftest" else run(a))


if __name__ == "__main__":
    main()
