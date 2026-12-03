# v2 모델링: Nested LOSO + Optuna 5개 모델 비교(2026-11-26 CJ 승인 범위 = 코드 작성·합성 selftest). 결정 기록: v2/design-notes.md v91·v92·v93.
#
# 입력(읽기만): 동결 D2 `frozen_20261125_c`(windows·labels·features_F0), F1 `features_F1_20261126_a`, F2 `features_F2_20261126_a`,
#   입력 구성 `results/v2/hrv_input_design_20261126_b/feature_sets.csv`(M0 5·M1 71·M2 82·C84 84). 라벨 = 최종 y(1/0, 그 밖 제외).
#   모델 입력에 CGM·식사·인슐린·활동·라벨·시각·환자 열은 없다(E6 검사).
# 분석(analysis):
#   A   = PhysioCGM 층 A 학습·평가, 10 ID 외부 LOSO(주 분석). 같은 폴드 모델로 평가 환자의 층 B 창도 점수화(층 B(a), 추가 학습 없음).
#   AB  = PhysioCGM 층 A+B 학습·평가(층 B(b), 별도 승인 후 실행).
#   ext = PhysioCGM 층 A 10명 전체 학습(내부 LOSO 10겹) -> D1NAMO 층 A 평가(+층 B 적용), D1NAMO는 어떤 적합에도 쓰지 않음.
# 모델: lr_fixed(C 1, balanced, lbfgs, max_iter 2000, 조정 없음), lr_tuned·rf·xgb·lgbm(Optuna).
# 전처리(FoldPrep, 학습 폴드에만 적합): LR만 화이트리스트 자연로그(VLF·LF·TP·VHF, x <= 0·비유한 -> NaN 후 대체, log1p 없음),
#   결측 = 학습 폴드 중앙값 + 결측 표시 열(학습 폴드에 결측이 있던 열만), LR만 표준화. 이미 로그인 LnHF·CVI에 로그를 쓰면 오류.
# Optuna: TPESampler(seed 20261121), MedianPruner(5, 3, 1), 30 trial, n_jobs 1, 메모리 저장소. 목적값 = 평가 가능한 내부 검증 환자
#   AUROC 산술평균(환자 ID 순 고정). 평가 불가 내부 검증 환자는 적합하지 않고 건수만 기록. 선택 = 완료 trial 최댓값(동점 앞 번호).
#   평가 가능 내부 환자 0명 = 기본 설정(default_no_evaluable), 완료 trial 0개 = 기본 설정(default_opt_failed).
# 경보 임계값(v93 CJ 승인): 선택 설정의 내부 LOSO 폴드 밖 점수 중 외부 학습 음성 창의 90% 분위수(inverted_cdf). 평가 환자 행은 관여하지
#   않는다. 고정 LR은 v34 정의(재적합 모델의 학습 음성 창 자체 점수 90% 분위수)도 비교용으로 함께 계산한다.
#   보고: 학습 쪽 특이도(폴드 밖, 정의상 약 0.90)와 평가 창 실제 특이도를 나누고, 사건 단위(event_eval.patient_eval, 불응기 15·30·60분)
#   탐지·오경보·시간당 오경보를 따로 계산한다.
# 지표: 환자 평균 AUROC(주), 통합 AUROC·AUPRC·lift(average_precision_score / 양성 비율), 환자별 AUPRC·lift 평균·중앙값, Brier,
#   환자 부트스트랩(PhysioCGM = 기준 결과 bootstrap_samples.csv 재사용, D1NAMO = 시드 고정 새 표본) 95% 구간, 같은 모델 집합 간 짝 차이.
# 장시간 실행: 작업 = (분석, 지평, 집합, 모델, 외부 폴드). 폴드마다 checkpoint(json + npz, 임시 파일 후 교체)를 남기고 --resume이면
#   설정 해시가 같은 완료 폴드를 건너뛴다(해시가 다르면 중단). 실패 폴드는 errors.csv에 기록하고 다른 작업은 계속한다.
#   작업 프로세스는 시작 시 import 점검(최대 3회 시도, 기록)과 스레드 1개 제한을 한다.
#   checkpoint에는 평가 창 점수와 행 번호만 저장한다(라벨·특징 값 없음).
# 수정 2026-11-27(v96, CJ 승인): 표 읽기(_read)에서 patient를 문자열로 지정(D1NAMO '<숫자 ID>' 앞자리 0 보존, ext 결합 오류 해결), 회귀 selftest 3개 추가.
# 수정 2026-11-27(v97, CJ 승인): CODE_VERSION v2, 재개 설정 해시·run_info에 계산 코드 4개 파일 내용 sha256(CODE_SHA) 반영, selftest 2개 추가.
# 수정 2026-11-27(v99, CJ 승인): repro 비교 확장(사건·환자별·폴드별·창별(기존 기준 코드 메모리 재계산)·실행 전후 해시), 계산 경로는 그대로.
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\training\model_nested.py selftest
#   .venv\Scripts\python.exe -B scripts\training\model_nested.py run --tag pilot_20261127_a --analysis A --horizons 30 --folds <환자ID> --workers 5
#   .venv\Scripts\python.exe -B scripts\training\model_nested.py run --tag 20261127_a --analysis A --workers 10 [--resume]
#   .venv\Scripts\python.exe -B scripts\training\model_nested.py repro --tag repro_20261127_a     (H30 고정 LR M0 기존 결과 재현)
#   .venv\Scripts\python.exe -B scripts\training\model_nested.py aggregate --tag 20261127_a      (checkpoint에서 요약만 다시 계산)
#   출력: results/v2/model_nested_<tag>/(checkpoints/, summary.csv, patient.csv, paired.csv, primary.csv, folds.csv, trials.csv,
#         errors.csv, worker_imports.csv, eval_table.md, run_info.json). 폴더가 있으면 --resume 없이는 중단(덮어쓰기 없음).

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import model_baseline as MB  # noqa: E402  (pooled_metrics, LR_PARAMS)
import model_report as MR  # noqa: E402  (patient_status, md_table)

CODE_VERSION = "model_nested_v2"   # v2(2026-11-27 v97): 환자 ID 문자열 읽기(v96) + 재개 해시에 실제 코드 sha256 반영
# 재개 해시에 넣는 실제 코드 파일(이 파일과 계산에 쓰는 모듈). 버전 문자열만으로는 코드 수정을 놓칠 수 있어 파일 내용 해시를 함께 쓴다.
CODE_FILES = ("model_nested.py", "model_baseline.py", "model_report.py", "event_eval.py")


def code_sha(files=CODE_FILES):
    """계산 코드 파일 내용의 sha256(파일 순서대로 이름·내용을 이어 해시). 출력: 16진 문자열."""
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode())
        h.update(next(Path(__file__).resolve().parents[1].rglob(f)).read_bytes())   # 폴더가 나뉘어도 같은 파일 내용을 해시한다
    return h.hexdigest()


CODE_SHA = code_sha()
RES = REPO_ROOT / "results" / "v2"
PROC = REPO_ROOT / "data" / "processed" / "v2"
FROZEN = PROC / "frozen_20261125_c"
F1_DIR = PROC / "features_F1_20261126_a"
F2_DIR = PROC / "features_F2_20261126_a"
FEATSET_CSV = RES / "hrv_input_design_20261126_b" / "feature_sets.csv"
BASELINE_DIR = RES / "model_baseline_20261121_a"
KEY = ["dataset", "patient", "session", "record", "win"]

SEED = 20261121
HORIZONS = (15, 30, 45, 60)
MODELS = ("lr_fixed", "lr_tuned", "rf", "xgb", "lgbm")
TUNED = ("lr_tuned", "rf", "xgb", "lgbm")
LR_MODELS = ("lr_fixed", "lr_tuned")
SETS = ("M0", "M1", "M2", "C84")
SET_N = dict(M0=5, M1=71, M2=82, C84=84)
ANALYSES = ("A", "AB", "ext")
N_TRIALS = 30
PRUNER = dict(n_startup_trials=5, n_warmup_steps=3, interval_steps=1)
Q_ALARM = 0.90
Q_METHOD = "inverted_cdf"
REFRACT = (15, 30, 60)
R_MAIN = 30
WIN_MIN = 5
MIN_NS = 60 * 10**9
N_BOOT = 1000
LOG_FEATS = ("NK_VLF", "NK_LF", "NK_TP", "NK_VHF")     # LR 로그 화이트리스트(v90 승인)
LOG_DEFINED = ("NK_LnHF", "NK_CVI")                     # 정의상 이미 로그인 특징(다시 로그 금지)
LR_FIXED = dict(MB.LR_PARAMS)                           # C 1, balanced, lbfgs, max_iter 2000
# 평가 가능한 내부 검증 환자 0명 또는 완료 trial 0개일 때 쓰는 사전 지정 기본 설정(v92 제안, 탐색 범위 안의 값)
DEFAULTS = {
    "lr_tuned": dict(C=1.0),
    "rf": dict(n_estimators=300, max_depth=None, min_samples_leaf=20, max_features="sqrt", class_weight="balanced"),
    "xgb": dict(n_estimators=300, learning_rate=0.05, max_depth=4, min_child_weight=1.0, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=1.0),
    "lgbm": dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                 reg_lambda=1.0),
}
# 탐색 범위(v91 사전 지정). 해시에 들어가도록 문자열로도 둔다
SPACE_DOC = {
    "lr_tuned": "C loguniform[1e-3,1e2]; class_weight balanced; max_iter 5000",
    "rf": "n_estimators 100-500 step100; max_depth {4,6,8,12,16,None}; min_samples_leaf logint[5,200]; max_features {sqrt,0.3,0.5}; "
          "class_weight {balanced,balanced_subsample}",
    "xgb": "hist; n_estimators 100-600; learning_rate log[0.01,0.3]; max_depth 2-6; min_child_weight log[1,50]; subsample 0.6-1; "
           "colsample_bytree 0.4-1; reg_lambda log[1e-2,10]; scale_pos_weight = train neg/pos",
    "lgbm": "n_estimators 100-600; learning_rate log[0.01,0.3]; num_leaves 4-63; min_child_samples logint[10,300]; subsample 0.6-1 "
            "(freq 1); colsample_bytree 0.4-1; reg_lambda log[1e-2,10]; scale_pos_weight = train neg/pos; deterministic",
}
FORBIDDEN_X = ("y", "label", "cgm", "glucose", "event", "onset", "t_", "time", "patient", "session", "record", "tier", "win",
               "dataset", "state", "rec_excl", "horizon")
_FIT_FAIL_HOOK = None   # selftest 전용: (모델 이름, 설정) -> 예외를 일으켜 최적화 실패를 흉내 낸다


class FitError(RuntimeError):
    """적합 불가(학습 행 한 클래스 등)."""


class DoubleLogError(ValueError):
    """이미 로그인 특징에 로그를 쓰거나 같은 열에 로그를 두 번 쓰려 할 때."""


# ============================================================ 입력 구성
def load_feature_sets(path=FEATSET_CSV):
    """승인된 입력 구성 표를 열 이름 목록으로 바꾼다(F0:X -> M0_X, 나머지 X -> NK_X, 표 순서 유지).
    출력: dict(집합 이름 -> 열 이름 목록). 개수가 승인 값(5·71·82·84)과 다르면 오류."""
    fs = pd.read_csv(path)
    col = [("M0_" + f.split(":", 1)[1]) if s == "F0" else ("NK_" + f) for f, s in zip(fs["feature"], fs["source"])]
    fs = fs.assign(col=col)
    sets = {"M0": fs.loc[fs.M0 == 1, "col"].tolist(), "M1": fs.loc[fs.M1 == 1, "col"].tolist(),
            "M2": fs.loc[fs.M2 == 1, "col"].tolist(), "C84": fs.loc[(fs.M2 == 1) | (fs.C_sens == 1), "col"].tolist()}
    for k, n in SET_N.items():
        if len(sets[k]) != n or len(set(sets[k])) != n:
            raise ValueError(f"입력 구성 {k} 개수 {len(sets[k])} != 승인 {n}")
    return sets


def log_cols_for(cols, model):
    """모델·집합에 쓸 로그 열. LR만 화이트리스트와 집합의 교집합, 트리는 없음. 출력: 목록(열 순서)."""
    if model not in LR_MODELS:
        return []
    return [c for c in cols if c in LOG_FEATS]


# ============================================================ 전처리
class FoldPrep(BaseEstimator, TransformerMixin):
    """학습 폴드에만 적합하는 전처리: 로그(지정 열) -> 중앙값 대체 + 결측 표시 -> 표준화(선택).
    입력: 열 이름이 있는 DataFrame(열 이름 = columns). 출력: C 연속 float64 배열(대체·표준화 값 + 결측 표시 열).
    같은 Pipeline 안에서 두 번 쓰면 두 번째 입력이 배열이라 오류가 나고, 로그 정의 특징·'log(' 열에는 로그를 쓰지 않는다."""

    def __init__(self, columns, log_cols=(), scale=False):
        self.columns = columns
        self.log_cols = log_cols
        self.scale = scale

    def _check(self, X):
        if not isinstance(X, pd.DataFrame):
            raise DoubleLogError("FoldPrep 입력은 열 이름이 있는 DataFrame이어야 한다(이미 변환된 배열 = 전처리 중복 적용 의심)")
        if list(X.columns) != list(self.columns):
            raise ValueError("FoldPrep 입력 열이 지정 열과 다름")
        bad = [c for c in self.log_cols if c in LOG_DEFINED or str(c).startswith("log(")]
        if bad:
            raise DoubleLogError(f"이미 로그인 특징에 로그 적용 시도: {bad}")
        miss = [c for c in self.log_cols if c not in self.columns]
        if miss:
            raise ValueError(f"로그 열이 입력에 없음: {miss}")
        if len(set(self.log_cols)) != len(self.log_cols):
            raise DoubleLogError("같은 열에 로그 두 번 지정")
        return X.to_numpy(dtype=float, copy=True)

    def _log(self, A):
        """지정 열 자연로그. x <= 0 또는 +-inf -> NaN(건수 반환, 원래 결측 NaN은 세지 않음). 출력: (배열, 건수)."""
        n_bad = 0
        for c in self.log_cols:
            j = self.columns.index(c)
            v = A[:, j]
            bad = ~np.isfinite(v) | (v <= 0)
            n_bad += int((bad & ~np.isnan(v)).sum())
            with np.errstate(divide="ignore", invalid="ignore"):
                A[:, j] = np.where(bad, np.nan, np.log(np.where(bad, 1.0, v)))
        return A, n_bad

    def fit(self, X, y=None):
        A = self._check(X)
        A, self.n_log_bad_fit_ = self._log(A)
        nan = np.isnan(A)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(A, axis=0)
        # 학습 폴드 전체가 결측인 열: 대체값이 없으므로 0으로 두고 표시(조용히 넘기지 않음)
        self.all_nan_cols_ = [self.columns[j] for j in np.flatnonzero(np.isnan(med))]
        self.median_ = np.where(np.isnan(med), 0.0, med)
        self.ind_idx_ = np.flatnonzero(nan.any(axis=0))
        self.n_nan_fit_ = int(nan.sum())
        self.n_fit_rows_ = len(A)
        self.fit_index_ = np.asarray(X.index)
        Z = np.where(nan, self.median_, A)
        self.scaler_ = StandardScaler().fit(Z) if self.scale else None
        self.n_features_out_ = A.shape[1] + len(self.ind_idx_)
        return self

    def transform(self, X):
        A = self._check(X)
        A, nb = self._log(A)
        nan = np.isnan(A)
        self.n_log_bad_last_ = nb
        self.n_nan_last_ = int(nan.sum())
        Z = np.where(nan, self.median_, A)
        if self.scaler_ is not None:
            Z = self.scaler_.transform(Z)
        if len(self.ind_idx_):
            Z = np.hstack([Z, nan[:, self.ind_idx_].astype(float)])
        return np.ascontiguousarray(Z, dtype=float)


# ============================================================ 모델
def make_estimator(name, params, n_pos, n_neg):
    """학습 전 추정기. scale_pos_weight는 학습 행의 음성/양성. 출력: 추정기."""
    if _FIT_FAIL_HOOK is not None:
        _FIT_FAIL_HOOK(name, params)
    spw = float(n_neg) / float(n_pos)
    if name == "lr_fixed":
        return LogisticRegression(**LR_FIXED)
    if name == "lr_tuned":
        return LogisticRegression(C=float(params["C"]), class_weight="balanced", solver="lbfgs", max_iter=5000)
    if name == "rf":
        return RandomForestClassifier(random_state=SEED, n_jobs=1, **params)
    if name == "xgb":
        import xgboost as xgb
        return xgb.XGBClassifier(tree_method="hist", n_jobs=1, random_state=SEED, eval_metric="logloss", scale_pos_weight=spw,
                                 **params)
    if name == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(subsample_freq=1, deterministic=True, force_row_wise=True, n_jobs=1, random_state=SEED,
                                  verbose=-1, scale_pos_weight=spw, **params)
    raise ValueError(name)


def suggest(trial, name):
    """Optuna 탐색 범위(v91, SPACE_DOC와 같음). 출력: 추정기 설정 dict."""
    if name == "lr_tuned":
        return dict(C=trial.suggest_float("C", 1e-3, 1e2, log=True))
    if name == "rf":
        return dict(n_estimators=trial.suggest_int("n_estimators", 100, 500, step=100),
                    max_depth=trial.suggest_categorical("max_depth", [4, 6, 8, 12, 16, None]),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 200, log=True),
                    max_features=trial.suggest_categorical("max_features", ["sqrt", 0.3, 0.5]),
                    class_weight=trial.suggest_categorical("class_weight", ["balanced", "balanced_subsample"]))
    if name == "xgb":
        return dict(n_estimators=trial.suggest_int("n_estimators", 100, 600),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    max_depth=trial.suggest_int("max_depth", 2, 6),
                    min_child_weight=trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
                    subsample=trial.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                    reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True))
    if name == "lgbm":
        return dict(n_estimators=trial.suggest_int("n_estimators", 100, 600),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    num_leaves=trial.suggest_int("num_leaves", 4, 63),
                    min_child_samples=trial.suggest_int("min_child_samples", 10, 300, log=True),
                    subsample=trial.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                    reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True))
    raise ValueError(name)


def make_pipe(name, params, cols, y_train):
    """전처리 + 추정기 Pipeline. 한 클래스뿐인 학습 행이면 FitError. 출력: Pipeline."""
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    if n_pos == 0 or n_neg == 0:
        raise FitError(f"학습 행 한 클래스(양성 {n_pos}, 음성 {n_neg})")
    prep = FoldPrep(list(cols), log_cols=tuple(log_cols_for(cols, name)), scale=name in LR_MODELS)
    return Pipeline([("prep", prep), ("model", make_estimator(name, params, n_pos, n_neg))])


def fit_score(name, params, cols, Xtr, ytr, Xte_list):
    """적합 후 각 평가 DataFrame의 양성 점수. 출력: (적합 Pipeline, 점수 배열 목록)."""
    pipe = make_pipe(name, params, cols, ytr)
    pipe.fit(Xtr, ytr)
    return pipe, [pipe.predict_proba(X)[:, 1] if len(X) else np.zeros(0) for X in Xte_list]


# ============================================================ 데이터
def _read(path, cols=None):
    # 환자 ID는 읽는 시점부터 문자열(D1NAMO '<숫자 ID>'의 앞자리 0 보존). 정수로 읽히면 사건 키 결합(patient + ":")이 실패한다(v95 시험에서 확인).
    return pd.read_csv(path, usecols=cols, dtype={"patient": str, "session": str, "record": str})


def load_tables(ds, all_cols):
    """데이터셋 하나의 창·라벨(전 지평)·특징 결합 전 표. 출력: dict."""
    W = _read(FROZEN / ds / "windows.csv.gz", KEY + ["t_label", "t_end", "tier", "context_s_now", "n_peaks_nk", "peaks_row"])
    L = _read(FROZEN / ds / "labels.csv.gz", KEY + ["t_label", "tier", "horizon", "y", "event", "event_onset"])
    c0 = [c for c in all_cols if c.startswith("M0_")]
    F0 = _read(FROZEN / ds / "features_F0.csv.gz", KEY + c0)
    f1h = pd.read_csv(F1_DIR / ds / "features_F1.csv.gz", nrows=0).columns
    f2h = pd.read_csv(F2_DIR / ds / "features_F2.csv.gz", nrows=0).columns
    c1 = [c for c in all_cols if c in f1h]
    c2 = [c for c in all_cols if c in f2h and c not in c1]
    miss = [c for c in all_cols if c not in c0 + c1 + c2]
    if miss:
        raise ValueError(f"특징 열을 찾지 못함: {miss}")
    F1 = _read(F1_DIR / ds / "features_F1.csv.gz", KEY + c1)
    F2 = _read(F2_DIR / ds / "features_F2.csv.gz", KEY + c2)
    return dict(W=W, L=L, F0=F0, F1=F1, F2=F2)


def assemble(T, H, tiers):
    """표 결합 -> 지평 H·층 tiers·y in {0,1} 모델 행. 결합은 키 1:1(누락·중복이면 오류).
    출력: (D, 정보 dict). D 열: 키, tier, y, t_ns, t_end_ns, ev_key, onset_ns, 특징."""
    L = T["L"][T["L"].horizon == H].drop(columns="horizon")
    n_lab = len(L)
    D = L.merge(T["W"].drop(columns=["tier"]), on=KEY, how="left", validate="one_to_one", suffixes=("", "_w"), indicator="_mw")
    if (D["_mw"] != "both").any():
        raise ValueError(f"라벨 행 중 창 없음 {int((D['_mw'] != 'both').sum())}")
    D = D.drop(columns="_mw")
    for k in ("F0", "F1", "F2"):
        D = D.merge(T[k], on=KEY, how="left", validate="one_to_one", indicator="_m")
        if (D["_m"] != "both").any():
            raise ValueError(f"라벨 행 중 {k} 특징 없음 {int((D['_m'] != 'both').sum())}")
        D = D.drop(columns="_m")
    if len(D) != n_lab:
        raise ValueError("결합 후 행 수 변화")
    info = dict(n_label_rows=n_lab, t_label_ne_window=int((D["t_label"] != D["t_label_w"]).sum()),
                t_end_ne_label=int((D["t_end"] != D["t_label"]).sum()))
    D = D.drop(columns="t_label_w")
    D = D[D.tier.isin(tiers) & D.y.isin([0, 1])].copy()
    D["t_ns"] = pd.to_datetime(D["t_label"]).astype("int64")
    D["t_end_ns"] = pd.to_datetime(D["t_end"]).astype("int64")
    pos = D.y == 1
    D["ev_key"] = np.where(pos, D.patient + ":" + D.event.astype(str), "")
    D["onset_ns"] = np.where(pos, pd.to_datetime(D["event_onset"].where(pos)).astype("int64"), -1)
    D = D.sort_values(["dataset", "patient", "t_ns", "session", "win"], kind="mergesort").reset_index(drop=True)
    info.update(n_rows=len(D), n_pos=int(pos.sum()), n_neg=int((~pos).sum()))
    return D, info


def build_analysis(analysis, H, all_cols, cache=None):
    """분석 하나의 모델 행. fit_ok = 학습 가능 행, eval_set = 'main'(주 평가)·'applyB'(층 B 적용)·''(평가 안 함).
    출력: (D, 정보 dict)."""
    cache = {} if cache is None else cache

    def tab(ds):
        if ds not in cache:
            cache[ds] = load_tables(ds, all_cols)
        return cache[ds]
    if analysis == "A":
        D, info = assemble(tab("physiocgm"), H, ("A", "B"))
        D["fit_ok"] = D.tier == "A"
        D["eval_set"] = np.where(D.tier == "A", "main", "applyB")
    elif analysis == "AB":
        D, info = assemble(tab("physiocgm"), H, ("A", "B"))
        D["fit_ok"] = True
        D["eval_set"] = "main"
    elif analysis == "ext":
        P, ip = assemble(tab("physiocgm"), H, ("A",))
        Q, iq = assemble(tab("d1namo"), H, ("A", "B"))
        P["fit_ok"], P["eval_set"] = True, ""
        Q["fit_ok"] = False
        Q["eval_set"] = np.where(Q.tier == "A", "main", "applyB")
        D = pd.concat([P, Q], ignore_index=True)
        info = dict(physiocgm=ip, d1namo=iq)
    else:
        raise ValueError(analysis)
    D["fit_ok"] = D["fit_ok"].astype(bool)
    return D, info


def outer_folds(D, analysis):
    """외부 폴드 이름 목록. ext = 'ext' 하나, 그 밖 = 평가 환자 ID(정렬)."""
    if analysis == "ext":
        return ["ext"]
    return sorted(D.loc[D.eval_set == "main", "patient"].unique())


def fold_masks(D, analysis, fold, leak=None):
    """외부 폴드의 학습·평가 행 마스크. leak은 누출 검사(E7·E8) 고장 주입 전용. 출력: (학습, 주 평가, 층 B 적용)."""
    if analysis == "ext":
        tr = D.fit_ok.to_numpy() & (D.dataset == "physiocgm").to_numpy()
        te_any = (D.dataset == "d1namo").to_numpy()
    else:
        tr = D.fit_ok.to_numpy() & (D.patient != fold).to_numpy()
        te_any = (D.patient == fold).to_numpy()
    te = te_any & (D.eval_set == "main").to_numpy()
    tb = te_any & (D.eval_set == "applyB").to_numpy()
    if leak == "train_includes_test":
        tr = tr | te
    return tr, te, tb


def fingerprint(D, cols):
    """모델 행·라벨·특징 지문(재개 시 같은 자료인지 확인). 출력: 16진 문자열."""
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(D[KEY + ["y", "tier", "fit_ok", "eval_set"] + list(cols)], index=True).to_numpy().tobytes())
    return h.hexdigest()[:32]


# ============================================================ 환자 상태·지표
def patient_status_arrays(y, ev, patients):
    """환자별 (양성, 음성, 사건 수, 상태). 출력: dict(환자 -> (n_pos, n_neg, n_ev, status, reason))."""
    out = {}
    for p in sorted(set(patients)):
        m = patients == p
        yy = y[m]
        npos, nneg = int((yy == 1).sum()), int((yy == 0).sum())
        nev = len(set(ev[m & (y == 1)]))
        st, why = MR.patient_status(npos, nneg, nev)
        out[p] = (npos, nneg, nev, st, why)
    return out


# ============================================================ 내부 LOSO와 Optuna
def inner_cv(name, params, cols, X, y, ev, pats, trial=None, only=None):
    """내부 LOSO(외부 학습 행 안, 환자 ID 순). 평가 불가 검증 환자는 적합하지 않는다(only로 강제 지정 가능).
    출력: dict(score = 평가 가능 AUROC 평균, aucs, oof(점수, 적합 안 한 행 NaN), skipped, n_fit)."""
    import optuna
    st = patient_status_arrays(y, ev, pats)
    oof = np.full(len(y), np.nan)
    aucs, skipped, n_fit, step = [], [], 0, 0
    for v in sorted(st):
        evaluable = st[v][3] != MR.STATUS_NOT_EVAL
        if only is not None:
            if v not in only:
                continue
        elif not evaluable:
            skipped.append(v)
            continue
        va = pats == v
        _, (s,) = fit_score(name, params, cols, X[~va], y[~va], [X[va]])
        n_fit += 1
        oof[va] = s
        if only is not None:
            continue
        aucs.append(float(roc_auc_score(y[va], s)))
        if trial is not None:
            trial.report(float(np.mean(aucs)), step)
            step += 1
            if trial.should_prune():
                raise optuna.TrialPruned()
    score = float(np.mean(aucs)) if aucs else np.nan
    return dict(score=score, aucs=aucs, oof=oof, skipped=skipped, n_fit=n_fit)


def tune(name, cols, X, y, ev, pats, n_trials=N_TRIALS):
    """내부 LOSO로 설정을 고르고 선택 설정의 폴드 밖 점수를 모든 외부 학습 환자에 대해 채운다.
    출력: dict(params, status, oof, trials 행 목록, 내부 정보)."""
    import optuna
    st = patient_status_arrays(y, ev, pats)
    n_eval = sum(v[3] != MR.STATUS_NOT_EVAL for v in st.values())
    trials, status, best, optuna_best_match = [], "", None, None
    if name == "lr_fixed":
        params, status = {}, "fixed"
        best = inner_cv(name, params, cols, X, y, ev, pats)
    elif n_eval == 0:
        params, status = dict(DEFAULTS[name]), "default_no_evaluable"
        best = inner_cv(name, params, cols, X, y, ev, pats)
    else:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        keep = {}
        errors = {}

        def objective(trial):
            p = suggest(trial, name)
            try:
                r = inner_cv(name, p, cols, X, y, ev, pats, trial=trial)
            except optuna.TrialPruned:
                raise
            except Exception as e:  # noqa: BLE001  (실패 trial은 기록하고 Optuna가 FAIL로 표시)
                errors[trial.number] = f"{type(e).__name__}: {e}"
                raise
            if not np.isfinite(r["score"]):
                errors[trial.number] = "목적값 NaN"
                raise FitError("목적값 NaN")
            if "best" not in keep or r["score"] > keep["best"][1]["score"]:
                keep["best"] = (trial.number, r, p)
            return r["score"]
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED),
                                    pruner=optuna.pruners.MedianPruner(**PRUNER))
        study.optimize(objective, n_trials=n_trials, n_jobs=1, catch=(Exception,), gc_after_trial=False)
        for t in study.trials:
            trials.append(dict(number=t.number, state=t.state.name, value=t.value,
                               n_steps=len(t.intermediate_values), params=json.dumps(t.params, default=str),
                               error=errors.get(t.number, "")))
        comp = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
        if not comp:
            params, status = dict(DEFAULTS[name]), "default_opt_failed"
            best = inner_cv(name, params, cols, X, y, ev, pats)
        else:
            bt = max(comp, key=lambda t: (t.value, -t.number))
            if bt.number != keep["best"][0]:
                raise RuntimeError("선택 trial 불일치(직접 계산 vs 보관)")
            params, best, status = keep["best"][2], keep["best"][1], "tuned"
            # Optuna best_trial은 동점 처리 규칙이 문서화돼 있지 않아 기록만 한다(선택은 직접 계산 규칙)
            optuna_best_match = bool(study.best_trial.number == bt.number)
    # 적합하지 않은 내부 환자(평가 불가)의 폴드 밖 점수 채우기(임계값용)
    fill = list(best["skipped"])
    if fill:
        r2 = inner_cv(name, params, cols, X, y, ev, pats, only=set(fill))
        m = np.isnan(best["oof"])
        best["oof"][m] = r2["oof"][m]
    info = dict(n_inner_patients=len(st), n_inner_evaluable=n_eval, inner_skipped=",".join(best["skipped"]),
                inner_score=best["score"], n_trials_complete=sum(t["state"] == "COMPLETE" for t in trials),
                n_trials_pruned=sum(t["state"] == "PRUNED" for t in trials), n_trials_fail=sum(t["state"] == "FAIL" for t in trials),
                inner_patients=",".join(sorted(st)), optuna_best_match=optuna_best_match)
    return dict(params=params, status=status, oof=best["oof"], trials=trials, info=info)


def threshold_q(scores, q=Q_ALARM):
    """순서통계량 분위수(v34와 같은 inverted_cdf). 빈 배열이면 NaN."""
    v = np.asarray(scores, float)
    v = v[np.isfinite(v)]
    return float(np.quantile(v, q, method=Q_METHOD)) if len(v) else np.nan


def event_metrics(Dte, s, thr):
    """평가 행(한 데이터셋, 환자별 시간순)의 사건 단위 지표(event_eval.patient_eval). 출력: dict(R -> 합계 dict)."""
    import event_eval as EE
    out = {}
    for R in REFRACT:
        tot = dict(n_events=0, n_detected=0, n_fired=0, n_true_alarm=0, n_false_alarm=0, neg_hours=0.0, error="")
        for p, g in Dte.assign(_s=s).groupby("patient", sort=True):
            g = g.sort_values("t_ns", kind="mergesort")
            try:
                sm, _ = EE.patient_eval(g.t_ns.to_numpy("int64"), g.y.to_numpy(int), g.ev_key.to_numpy(object),
                                        g.onset_ns.to_numpy("int64"), g._s.to_numpy(float), thr, R)
            except ValueError as e:
                tot["error"] += f"{p}: {e}; "
                continue
            tot["n_events"] += sm["n_events_eval"]
            tot["n_detected"] += sm["n_detected"]
            for k in ("n_fired", "n_true_alarm", "n_false_alarm"):
                tot[k] += sm[k]
            tot["neg_hours"] += sm["neg_hours"]
        out[R] = tot
    return out


def run_fold(D, cols, analysis, model, fold, n_trials=N_TRIALS, leak=None):
    """외부 폴드 하나: 튜닝(내부 LOSO) -> 외부 학습 전체 재적합 -> 평가 점수·임계값·사건 지표.
    leak는 누출 검사 고장 주입 전용(train_includes_test·prep_fit_all·test_in_inner·threshold_from_test).
    출력: dict(점수 배열·행 번호·임계값·정보·trial 행)."""
    t0 = time.perf_counter()
    tr, te, tb = fold_masks(D, analysis, fold, leak)
    if leak == "test_in_inner":
        tr = tr | te
    X = D[list(cols)]
    y = D.y.to_numpy(int)
    ev = D.ev_key.to_numpy(object)
    P = D.patient.to_numpy(object)
    Xtr, ytr, evtr, Ptr = X[tr], y[tr], ev[tr], P[tr]
    tu = tune(model, cols, Xtr, ytr, evtr, Ptr, n_trials=n_trials)
    t1 = time.perf_counter()
    tr_fit = tr
    if leak == "test_in_inner":
        tr_fit = tr & ~te
    evals = [X[te], X[tb]] + ([X[tr_fit]] if model == "lr_fixed" else [])
    pipe, sc = fit_score(model, tu["params"], cols, X[tr_fit], y[tr_fit], evals)
    s_te, s_tb = sc[0], sc[1]
    s_trin = sc[2] if model == "lr_fixed" else None
    if leak == "prep_fit_all":
        pipe.named_steps["prep"].fit(X[tr_fit | te])
    t2 = time.perf_counter()
    oof = tu["oof"]
    neg_tr = ytr == 0
    if leak == "test_in_inner":
        keep = ~te[tr]
        oof, neg_tr = oof[keep], neg_tr[keep]
    thr = threshold_q(oof[neg_tr])
    thr_src_rows = int(np.isfinite(oof[neg_tr]).sum())
    if leak == "threshold_from_test":
        thr = threshold_q(s_te[y[te] == 0])
    thr_v34 = threshold_q(s_trin[y[tr_fit] == 0]) if model == "lr_fixed" else np.nan
    prep = pipe.named_steps["prep"]
    yte = y[te]
    info = dict(analysis=analysis, model=model, fold=fold, params=json.dumps(tu["params"], default=str), tune_status=tu["status"],
                n_train=int(tr_fit.sum()), n_train_pos=int(y[tr_fit].sum()), n_test=int(te.sum()), n_applyB=int(tb.sum()),
                train_patients=",".join(sorted(set(P[tr_fit]))), test_patients=",".join(sorted(set(P[te]))),
                prep_fit_rows=int(prep.n_fit_rows_), prep_fit_index_eq_train=bool(np.array_equal(prep.fit_index_, D.index[tr_fit])),
                prep_n_ind=len(prep.ind_idx_), prep_all_nan_cols=",".join(prep.all_nan_cols_), prep_log_cols=",".join(prep.log_cols),
                prep_n_log_bad_fit=int(prep.n_log_bad_fit_), prep_n_nan_fit=int(prep.n_nan_fit_),
                thr=thr, thr_src="inner_oof_train_neg", thr_src_rows=thr_src_rows, n_train_neg=int(neg_tr.sum()),
                train_spec_oof=float(np.mean(oof[neg_tr][np.isfinite(oof[neg_tr])] < thr)) if thr_src_rows else np.nan,
                test_spec=float(np.mean(s_te[yte == 0] < thr)) if (yte == 0).any() else np.nan,
                test_sens_win=float(np.mean(s_te[yte == 1] >= thr)) if (yte == 1).any() else np.nan,
                thr_v34=thr_v34,
                test_spec_v34=float(np.mean(s_te[yte == 0] < thr_v34)) if model == "lr_fixed" and (yte == 0).any() else np.nan,
                tune_s=t1 - t0, refit_s=t2 - t1, **tu["info"])
    ev_m = event_metrics(D[te], s_te, thr) if te.any() else {}
    ev_v34 = event_metrics(D[te], s_te, thr_v34) if model == "lr_fixed" and te.any() else {}
    return dict(info=info, idx_te=np.flatnonzero(te), s_te=s_te, idx_tb=np.flatnonzero(tb), s_tb=s_tb, trials=tu["trials"],
                events={str(k): v for k, v in ev_m.items()}, events_v34={str(k): v for k, v in ev_v34.items()})


# ============================================================ 작업·checkpoint·병렬
def task_id(analysis, H, set_name, model, fold):
    return f"{analysis}_H{H}_{set_name}_{model}_{fold}"


def task_hash(analysis, H, set_name, cols, model, fold, n_trials, data_fp):
    """작업 설정 해시(코드 판·설정·탐색 범위·기본값·자료 지문). 출력: 16진 문자열."""
    d = dict(code=CODE_VERSION, code_sha=CODE_SHA, analysis=analysis, H=H, set=set_name, cols=list(cols), model=model, fold=fold, n_trials=n_trials,
             pruner=PRUNER, space=SPACE_DOC.get(model, ""), defaults=DEFAULTS.get(model, {}), lr_fixed=LR_FIXED, seed=SEED,
             q=Q_ALARM, q_method=Q_METHOD, refract=REFRACT, log=LOG_FEATS, data=data_fp)
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:32]


def ckpt_paths(out, tid):
    c = out / "checkpoints"
    return c / f"{tid}.json", c / f"{tid}.npz"


def save_ckpt(out, tid, h, res):
    """폴드 결과를 임시 파일에 쓴 뒤 교체(중간에 끊겨도 반쯤 쓴 파일이 완료로 보이지 않게). npz 먼저, json(완료 표시) 나중."""
    pj, pn = ckpt_paths(out, tid)
    pj.parent.mkdir(parents=True, exist_ok=True)
    tmpn = pn.with_name(pn.stem + ".tmp.npz")
    np.savez(tmpn, idx_te=res["idx_te"], s_te=res["s_te"], idx_tb=res["idx_tb"], s_tb=res["s_tb"])
    os.replace(tmpn, pn)
    tmpj = pj.with_suffix(".json.tmp")
    tmpj.write_text(json.dumps(dict(hash=h, info=res["info"], trials=res["trials"], events=res["events"],
                                    events_v34=res["events_v34"]), ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmpj, pj)


def load_ckpt(out, tid):
    """완료 checkpoint(json + npz). 없으면 None. 출력: (해시, 결과 dict)."""
    pj, pn = ckpt_paths(out, tid)
    if not (pj.exists() and pn.exists()):
        return None
    j = json.loads(pj.read_text(encoding="utf-8"))
    z = np.load(pn)
    res = dict(info=j["info"], trials=j["trials"], events=j["events"], events_v34=j["events_v34"],
               idx_te=z["idx_te"], s_te=z["s_te"], idx_tb=z["idx_tb"], s_tb=z["s_tb"])
    return j["hash"], res


IMPORT_MODULES = ("sklearn.ensemble", "sklearn.linear_model", "xgboost", "lightgbm", "optuna")
_W = {}


def import_check(max_tries=3):
    """필요 모듈 import(Windows 응용 프로그램 제어 DLL 차단 대비 최대 max_tries회). 출력: dict(모듈 -> (시도 수, 오류 목록))."""
    import importlib
    rep = {}
    for m in IMPORT_MODULES:
        errs = []
        for k in range(max_tries):
            try:
                importlib.import_module(m)
                break
            except Exception as e:  # noqa: BLE001
                errs.append(f"{type(e).__name__}: {e}")
                sys.modules.pop(m, None)
        else:
            raise ImportError(f"{m} import {max_tries}회 실패: {errs[-1]}")
        rep[m] = (len(errs) + 1, errs)
    return rep


def _init_worker(data, log_path):
    """작업 프로세스 시작: 스레드 1개 제한, import 점검 기록, 자료 보관."""
    from threadpoolctl import threadpool_limits
    _W["limit"] = threadpool_limits(limits=1)
    rep = import_check()
    with open(log_path, "a", encoding="utf-8") as f:
        for m, (n, errs) in rep.items():
            f.write(f"{os.getpid()},{m},{n},\"{' | '.join(errs)}\"\n")
    _W["data"] = data


def _do_task(task):
    """작업 하나 실행(작업 프로세스 또는 본 프로세스). 출력: (작업 id, 해시, 결과 또는 None, 오류 문자열)."""
    analysis, H, set_name, model, fold, cols, n_trials, h, out = task
    tid = task_id(analysis, H, set_name, model, fold)
    try:
        D = _W["data"][(analysis, H)]
        res = run_fold(D, cols, analysis, model, fold, n_trials=n_trials)
        save_ckpt(Path(out), tid, h, res)
        return tid, h, res, ""
    except Exception as e:  # noqa: BLE001  (실패는 기록하고 다른 작업은 계속)
        return tid, h, None, f"{type(e).__name__}: {e}\n" + "".join(traceback.format_exc().splitlines(True)[-6:])


def run_tasks(tasks, data, out, workers):
    """작업 목록 실행(workers 1 = 본 프로세스, 그 밖 = 프로세스 풀). 출력: (결과 dict, 오류 행 목록)."""
    log_path = out / "worker_imports.csv"
    if not log_path.exists():
        log_path.write_text("pid,module,tries,errors\n", encoding="utf-8")
    results, errors = {}, []

    def handle(tid, h, res, err):
        if err:
            errors.append(dict(task=tid, error=err.strip()))
            print(f"  [!] 실패 {tid}: {err.splitlines()[0]}")
        else:
            results[tid] = res
            print(f"  [OK] {tid} ({res['info']['tune_s'] + res['info']['refit_s']:.1f}s)")
    if workers <= 1:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            _W["data"] = data
            for t in tasks:
                handle(*_do_task(t))
        return results, errors
    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(data, str(log_path))) as ex:
            futs = {ex.submit(_do_task, t): t for t in tasks}
            for f in as_completed(futs):
                try:
                    handle(*f.result())
                except Exception as e:  # noqa: BLE001  (작업 프로세스 import 실패·비정상 종료)
                    t = futs[f]
                    handle(task_id(*t[:5]), t[7], None, f"{type(e).__name__}: {e}")
    except Exception as e:  # noqa: BLE001
        errors.append(dict(task="pool", error=f"{type(e).__name__}: {e}"))
    return results, errors


# ============================================================ 집계
def boot_index(pats, analysis, n_boot=N_BOOT):
    """환자 부트스트랩 표본. PhysioCGM 10명 = 기준 결과 bootstrap_samples.csv(같은 환자 집합일 때), 그 밖 = 시드 고정 새 표본.
    출력: (n_boot, n_pat) 위치 배열, 출처 문자열."""
    pats = list(pats)
    f = BASELINE_DIR / "bootstrap_samples.csv"
    if analysis in ("A", "AB") and f.exists():
        B = pd.read_csv(f).sort_values("rep")
        rows = [s.split(",") for s in B["patients"]]
        if set(rows[0]) <= set(pats) and len(pats) == len(rows[0]) and set().union(*map(set, rows)) <= set(pats):
            pos = {p: i for i, p in enumerate(pats)}
            return np.array([[pos[p] for p in r] for r in rows[:n_boot]], int), "baseline_bootstrap_samples"
    rng = np.random.default_rng(SEED)
    return rng.integers(0, len(pats), size=(n_boot, len(pats))), f"seed{SEED}"


def patient_rows(Dv, s):
    """환자별 지표(상태·AUROC·AUPRC·lift). 출력: DataFrame."""
    rows = []
    y, ev, P = Dv.y.to_numpy(int), Dv.ev_key.to_numpy(object), Dv.patient.to_numpy(object)
    for p, (npos, nneg, nev, st, why) in patient_status_arrays(y, ev, P).items():
        m = P == p
        mm = MB.pooled_metrics(y[m], s[m]) if st != MR.STATUS_NOT_EVAL else dict(auroc=np.nan, auprc=np.nan,
                                                                                 prevalence=float(y[m].mean()), lift=np.nan)
        rows.append(dict(patient=p, n_pos=npos, n_neg=nneg, n_events=nev, status=st, reason=why, **mm))
    return pd.DataFrame(rows)


def summarize_combo(Dv, s, PT, boot, pats, fold_infos, evs, evs_v34):
    """조합 하나 요약 + 부트스트랩 반복(환자 평균 AUROC·통합 AUROC). 출력: (요약 dict, 반복 배열 dict)."""
    y = Dv.y.to_numpy(int)
    pm = MB.pooled_metrics(y, s)
    ev_ok = PT[PT.status != MR.STATUS_NOT_EVAL]
    r = dict(n_rows=len(y), n_pos=int(y.sum()), n_neg=int((y == 0).sum()), n_events=int(PT.n_events.sum()),
             n_patients=len(PT), n_patients_evaluable=len(ev_ok), n_patients_unstable=int((PT.status == MR.STATUS_UNSTABLE).sum()),
             macro_auroc=float(ev_ok.auroc.mean()) if len(ev_ok) else np.nan, auroc=pm["auroc"], auprc=pm["auprc"],
             prevalence=pm["prevalence"], lift=pm["lift"],
             macro_auprc=float(ev_ok.auprc.mean()) if len(ev_ok) else np.nan, median_auprc=float(ev_ok.auprc.median()) if len(ev_ok) else np.nan,
             macro_lift=float(ev_ok.lift.mean()) if len(ev_ok) else np.nan, median_lift=float(ev_ok.lift.median()) if len(ev_ok) else np.nan,
             brier=float(np.mean((s - y) ** 2)) if len(y) else np.nan)
    neg = sum(fi["n_test_neg_spec"] for fi in fold_infos)
    r["test_spec"] = sum(fi["n_test_neg_below"] for fi in fold_infos) / neg if neg else np.nan
    r["train_spec_oof_mean"] = float(np.nanmean([fi["train_spec_oof"] for fi in fold_infos]))
    r["tune_status"] = ";".join(sorted({fi["tune_status"] for fi in fold_infos}))
    for tag, E in (("", evs), ("v34_", evs_v34)):
        for R in REFRACT:
            tot = [e[str(R)] for e in E if str(R) in e]
            if not tot:
                continue
            ne, nd = sum(t["n_events"] for t in tot), sum(t["n_detected"] for t in tot)
            nf, nfa, nh = sum(t["n_fired"] for t in tot), sum(t["n_false_alarm"] for t in tot), sum(t["neg_hours"] for t in tot)
            r.update({f"{tag}ev_R{R}_events": ne, f"{tag}ev_R{R}_detected": nd, f"{tag}ev_R{R}_det_rate": nd / ne if ne else np.nan,
                      f"{tag}ev_R{R}_false_alarm": nfa, f"{tag}ev_R{R}_fa_per_h": nfa / nh if nh else np.nan,
                      f"{tag}ev_R{R}_ppv": (nf - nfa) / nf if nf else np.nan,
                      f"{tag}ev_R{R}_error": "".join(t["error"] for t in tot)})
    # 부트스트랩(모델 재학습 없음, 고정 폴드 밖 점수 재사용)
    by = {p: (y[Dv.patient.to_numpy() == p], s[Dv.patient.to_numpy() == p]) for p in pats}
    pa = dict(zip(PT.patient, np.where(PT.status != MR.STATUS_NOT_EVAL, PT.auroc, np.nan)))
    mac, poo = np.full(len(boot), np.nan), np.full(len(boot), np.nan)
    for b, idx in enumerate(boot):
        sel = [pats[i] for i in idx]
        mv = [pa[p] for p in sel if p in pa and np.isfinite(pa[p])]
        mac[b] = np.mean(mv) if mv else np.nan
        yy = np.concatenate([by[p][0] for p in sel])
        ss = np.concatenate([by[p][1] for p in sel])
        poo[b] = MB.pooled_metrics(yy, ss)["auroc"] if len(yy) else np.nan
    for k, v in (("macro_auroc", mac), ("auroc", poo)):
        f = v[np.isfinite(v)]
        r[f"{k}_lo"], r[f"{k}_hi"] = (float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))) if len(f) else (np.nan, np.nan)
        r[f"{k}_boot_ok"] = len(f)
    return r, dict(macro_auroc=mac, auroc=poo)


def paired_ci(a, b):
    """같은 부트스트랩 반복의 짝 차이(a - b) 95% 구간. 출력: (하한, 상한, 유효 반복 수)."""
    d = np.asarray(a) - np.asarray(b)
    d = d[np.isfinite(d)]
    return (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), len(d)) if len(d) else (np.nan, np.nan, 0)


PAIRS = (("M1", "M0"), ("M2", "M1"), ("C84", "M2"))
PRIMARY = dict(analysis="A", H=30, model="lr_fixed", a="M1", b="M0", metric="macro_auroc")


def aggregate(out, D_by, tasks_by_combo, results):
    """완료 폴드로 조합별 요약·환자표·짝 차이·주 비교를 만든다. 폴드가 하나라도 없으면 그 조합은 '미완료'.
    출력: (요약, 환자표, 짝 차이, 주 비교) DataFrame."""
    S, PTs, reps = [], [], {}
    for (analysis, H, set_name, model), tids in sorted(tasks_by_combo.items()):
        D = D_by[(analysis, H)]
        base = dict(analysis=analysis, horizon=H, set=set_name, model=model, n_folds=len(tids),
                    n_folds_done=sum(t in results for t in tids))
        if base["n_folds_done"] < len(tids):
            S.append(dict(base, complete=False))
            continue
        for ev_set in ("main", "applyB"):
            ix, ss, infos, evs, evs34 = [], [], [], [], []
            for t in tids:
                r = results[t]
                i_, s_ = (r["idx_te"], r["s_te"]) if ev_set == "main" else (r["idx_tb"], r["s_tb"])
                ix.append(i_)
                ss.append(s_)
                fi = dict(r["info"])
                yv = D.y.to_numpy()[i_]
                fi["n_test_neg_spec"] = int((yv == 0).sum())
                fi["n_test_neg_below"] = int(((yv == 0) & (s_ < fi["thr"])).sum())
                infos.append(fi)
                if ev_set == "main":
                    evs.append(r["events"])
                    evs34.append(r["events_v34"])
            ix = np.concatenate(ix) if ix else np.zeros(0, int)
            if not len(ix):
                continue
            s = np.concatenate(ss)
            if len(np.unique(ix)) != len(ix):
                raise RuntimeError(f"평가 행 중복({analysis} H{H} {set_name} {model})")
            Dv = D.iloc[ix].reset_index(drop=True)
            PT = patient_rows(Dv, s)
            pats = list(PT.patient)
            boot, bsrc = boot_index(pats, analysis)
            r, rp = summarize_combo(Dv, s, PT, boot, pats, infos, evs, evs34)
            S.append(dict(base, eval_set=ev_set, complete=True, boot_src=bsrc, **r))
            PTs.append(PT.assign(analysis=analysis, horizon=H, set=set_name, model=model, eval_set=ev_set))
            reps[(analysis, H, set_name, model, ev_set)] = rp
    S = pd.DataFrame(S)
    PT = pd.concat(PTs, ignore_index=True) if PTs else pd.DataFrame()
    PR = []
    for (analysis, H, set_name, model, ev_set), rp in reps.items():
        for a, b in PAIRS:
            if set_name != a or (analysis, H, b, model, ev_set) not in reps:
                continue
            rb = reps[(analysis, H, b, model, ev_set)]
            for mk in ("macro_auroc", "auroc"):
                sa = S[(S.analysis == analysis) & (S.horizon == H) & (S.set == a) & (S.model == model) & (S.eval_set == ev_set)].iloc[0]
                sb = S[(S.analysis == analysis) & (S.horizon == H) & (S.set == b) & (S.model == model) & (S.eval_set == ev_set)].iloc[0]
                lo, hi, n = paired_ci(rp[mk], rb[mk])
                PR.append(dict(analysis=analysis, horizon=H, model=model, eval_set=ev_set, a=a, b=b, metric=mk, diff=sa[mk] - sb[mk],
                               lo=lo, hi=hi, boot_ok=n,
                               primary=bool(analysis == PRIMARY["analysis"] and H == PRIMARY["H"] and model == PRIMARY["model"]
                                            and a == PRIMARY["a"] and b == PRIMARY["b"] and mk == PRIMARY["metric"] and ev_set == "main")))
    PR = pd.DataFrame(PR)
    PRIM = PR[PR.primary] if len(PR) else PR
    return S, PT, PR, PRIM


def eval_table_md(S, analysis, ev_set="main", metric="macro_auroc"):
    """평가표: 행 = 모델 x 집합, 열 = 지평, 칸 = 값 [95%]. 출력: 마크다운 줄 목록."""
    s = S[(S.analysis == analysis) & (S.get("eval_set") == ev_set) & (S.complete)] if len(S) else S
    if not len(s):
        return [f"(분석 {analysis} {ev_set}: 완료 조합 없음)"]
    hz = sorted(s.horizon.unique())
    rows = []
    for m in MODELS:
        for st in SETS:
            g = s[(s.model == m) & (s.set == st)]
            if not len(g):
                continue
            cells = []
            for h in hz:
                r = g[g.horizon == h]
                cells.append(MR.fmt_ci(r[metric].iloc[0], r[f"{metric}_lo"].iloc[0], r[f"{metric}_hi"].iloc[0], 3) if len(r) else "N/A")
            rows.append([m, st] + cells)
    return MR.md_table(["모델", "집합"] + [f"H{h}" for h in hz], rows)


# ============================================================ 실행
def prepare(analyses, horizons, sets_sel):
    """분석·지평별 모델 행과 자료 지문. 출력: (D_by, info_by, sets, fp_by)."""
    sets = load_feature_sets()
    all_cols = list(dict.fromkeys(c for k in sets for c in sets[k]))
    cache, D_by, info_by, fp_by = {}, {}, {}, {}
    for a in analyses:
        for H in horizons:
            D, info = build_analysis(a, H, all_cols, cache)
            keep = KEY + ["tier", "y", "t_ns", "t_end_ns", "ev_key", "onset_ns", "fit_ok", "eval_set"] + all_cols
            D_by[(a, H)] = D[keep].copy()
            info_by[(a, H)] = info
            fp_by[(a, H)] = fingerprint(D_by[(a, H)], all_cols)
    return D_by, info_by, {k: sets[k] for k in sets_sel}, fp_by


def make_tasks(D_by, sets, fp_by, analyses, horizons, models, folds_sel, out, n_trials=N_TRIALS):
    """작업 목록(RF·큰 집합 먼저 = 부하 분산). 출력: (작업 목록, 조합 -> 작업 id 목록, 작업 id -> 해시)."""
    tasks, by_combo, hashes = [], {}, {}
    cost = dict(rf=4, lgbm=2, xgb=2, lr_tuned=1, lr_fixed=0)
    for a in analyses:
        for H in horizons:
            D = D_by[(a, H)]
            folds = [f for f in outer_folds(D, a) if not folds_sel or f in folds_sel]
            for st, cols in sets.items():
                for m in models:
                    tids = []
                    for f in folds:
                        h = task_hash(a, H, st, cols, m, f, n_trials, fp_by[(a, H)])
                        tid = task_id(a, H, st, m, f)
                        tasks.append((a, H, st, m, f, list(cols), n_trials, h, str(out)))
                        hashes[tid] = h
                        tids.append(tid)
                    by_combo[(a, H, st, m)] = tids
    tasks.sort(key=lambda t: (-cost[t[3]], -len(t[5])))
    return tasks, by_combo, hashes


def collect_done(out, hashes):
    """완료 checkpoint 읽기. 해시가 다르면 중단(다른 설정의 결과를 섞지 않음). 출력: 결과 dict."""
    done = {}
    for tid, h in hashes.items():
        c = load_ckpt(out, tid)
        if c is None:
            continue
        if c[0] != h:
            raise RuntimeError(f"checkpoint 설정 해시 불일치({tid}): 다른 설정의 결과. 새 태그로 실행할 것")
        done[tid] = c[1]
    return done


def write_outputs(out, S, PT, PR, PRIM, results, errors, info):
    """요약 파일 쓰기(덮어쓰기는 같은 실행 폴더 안의 집계 파일만)."""
    S.to_csv(out / "summary.csv", index=False)
    PT.to_csv(out / "patient.csv", index=False)
    PR.to_csv(out / "paired.csv", index=False)
    PRIM.to_csv(out / "primary.csv", index=False)
    pd.DataFrame([r["info"] for r in results.values()]).to_csv(out / "folds.csv", index=False)
    pd.DataFrame([dict(task=t, **x) for t, r in results.items() for x in r["trials"]]).to_csv(out / "trials.csv", index=False)
    pd.DataFrame(errors, columns=["task", "error"]).to_csv(out / "errors.csv", index=False)
    L = ["# Nested LOSO 평가표", "", "- 칸 = 환자 평균 AUROC [환자 부트스트랩 95%]. 주 비교 = H30 고정 LR M1 - M0(primary.csv).", ""]
    for a in sorted(S.analysis.unique()) if len(S) else []:
        for es in ("main", "applyB"):
            L += [f"## 분석 {a} / 평가 {es}", ""] + eval_table_md(S, a, es) + [""]
    (out / "eval_table.md").write_text("\n".join(L), encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def versions():
    """라이브러리 버전. 출력: dict."""
    from importlib import metadata
    v = dict(python=platform.python_version())
    for p in ("numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "optuna", "scipy"):
        try:
            v[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            v[p] = None
    return v


def run(args, out_root=RES, n_trials=N_TRIALS, prepared=None):
    """run 명령: 작업 실행 -> checkpoint -> 집계. prepared는 selftest용(합성 D_by 등). 출력: 실행 폴더 경로."""
    out = Path(out_root) / f"model_nested_{args.tag}"
    if out.exists() and not args.resume:
        raise SystemExit(f"[!] 출력 폴더가 이미 있음(덮어쓰기 금지, --resume으로 재개): {out}")
    out.mkdir(parents=True, exist_ok=True)
    pre = import_check()
    t0 = time.perf_counter()
    if prepared is None:
        D_by, info_by, sets, fp_by = prepare(args.analysis, args.horizons, args.sets)
    else:
        D_by, info_by, sets, fp_by = prepared
        sets = {k: sets[k] for k in args.sets}
    tasks, by_combo, hashes = make_tasks(D_by, sets, fp_by, args.analysis, args.horizons, args.models, args.folds, out, n_trials)
    done = collect_done(out, hashes)
    todo = [t for t in tasks if task_id(*t[:5]) not in done]
    print(f"작업 {len(tasks)}개, 완료 checkpoint {len(done)}개, 실행 {len(todo)}개, workers {args.workers}")
    res, errors = run_tasks(todo, D_by, out, args.workers)
    prev = out / "errors.csv"
    old = pd.read_csv(prev).to_dict("records") if prev.exists() and prev.stat().st_size > 0 else []
    errors = [e for e in old if e["task"] not in res] + errors
    results = {**done, **res}
    S, PT, PR, PRIM = aggregate(out, D_by, by_combo, results)
    info = dict(code=CODE_VERSION, code_sha=CODE_SHA, code_files=list(CODE_FILES), args=vars(args), n_trials=n_trials, pruner=PRUNER, space=SPACE_DOC, defaults=DEFAULTS, seed=SEED,
                q_alarm=Q_ALARM, refract=REFRACT, versions=versions(), preflight_import=pre, n_tasks=len(tasks), n_done_before=len(done),
                n_run=len(todo), n_fail=len(errors), wall_s=time.perf_counter() - t0, data_info={str(k): v for k, v in info_by.items()},
                fingerprints={str(k): v for k, v in fp_by.items()}, inputs=dict(frozen=str(FROZEN), f1=str(F1_DIR), f2=str(F2_DIR),
                                                                             featset=str(FEATSET_CSV)))
    write_outputs(out, S, PT, PR, PRIM, results, errors, info)
    print(f"완료: 성공 {len(results)}/{len(tasks)}, 실패 {len(errors)}, {info['wall_s']:.1f}s -> {out}")
    return out


REPRO_TOL = 1e-12          # 확정 재현 허용 오차(v91·v93): AUROC·점수 절대 차이
REPRO_COND = dict(cond_set="main_R30_X30io_D1p", group_scheme="id10", horizon=30, model="lr")


def _ref_rows(name):
    """기준 결과 표에서 재현 대상 조건 행만. 출력: DataFrame."""
    T = pd.read_csv(BASELINE_DIR / name, dtype={"patient": str, "test_group": str, "test_patients": str})
    for k, v in REPRO_COND.items():
        T = T[T[k] == v]
    return T.reset_index(drop=True)


def repro_baseline_scores():
    """기존 기준 코드(model_baseline.prepare_data + loso, 메모리만)로 같은 조건의 창별 점수를 다시 만든다.
    기준 결과 폴더에는 창별 점수가 저장돼 있지 않아서 이 방법으로 비교 대상을 얻는다. 출력: (DataFrame[patient, t, y, event, M0 5, s_ref], 정보)."""
    data, dinfo = MB.prepare_data((30,))
    Db = data[(REPRO_COND["cond_set"], 30)].copy()
    groups = MB.groups_for(Db["patient"].to_numpy(), "id10")
    sb, finfo = MB.loso(Db[MB.FEATS].to_numpy(float), Db["y"].to_numpy(int), groups, "lr", Db["event"].to_numpy(), Db["patient"].to_numpy())
    Db["s_ref"] = sb
    return Db, dict(dinfo, folds=finfo)


def repro(args):
    """기존 결과 재현: PhysioCGM 층 A H30 고정 LR M0 외부 LOSO(튜닝 없음).
    비교(허용 1e-12, 개수·상태는 정확 일치): 통합·환자 평균 AUROC, 양성·음성·사건 수, 환자별(수·상태·AUROC·AUPRC), 폴드별(학습·평가 수·환자),
    창별(기존 기준 코드 메모리 재계산과 키(환자, t) 1:1, y·사건 키·M0 특징·점수). 실행 전후 공식 산출물 해시 비교.
    창별 점수·라벨은 저장하지 않는다(요약만). 출력: results/v2/model_nested_<tag>/."""
    import model_leakage_real as LRL   # 해시 함수 재사용(지연 import: 순환 방지)
    out = RES / f"model_nested_{args.tag}"
    if out.exists():
        raise SystemExit(f"[!] 출력 폴더가 이미 있음: {out}")
    out.mkdir(parents=True)
    t0 = time.perf_counter()
    times = {}
    snap0 = LRL.snapshot(LRL.HASH_DIRS, LRL.HASH_FILES, LRL.HASH_CODE_GLOB)
    rows, prow, frow, wsum = [], [], [], {}

    def add(group, metric, got, ref, exact=False):
        try:
            d = float(got) - float(ref)
            ok = (got == ref) if exact else bool(abs(d) <= REPRO_TOL)
        except (TypeError, ValueError):
            d, ok = np.nan, got == ref
        rows.append(dict(group=group, metric=metric, got=got, ref=ref, diff=d, tol="exact" if exact else REPRO_TOL, ok=bool(ok)))
    try:
        sets = load_feature_sets()
        D, info = build_analysis("A", 30, sets["M0"])
        s = np.full(len(D), np.nan)
        m = (D.eval_set == "main").to_numpy()
        P = D.patient.to_numpy(object)
        for f in outer_folds(D, "A"):
            tr, te, _ = fold_masks(D, "A", f)
            pipe, (st,) = fit_score("lr_fixed", {}, sets["M0"], D.loc[tr, sets["M0"]], D.y.to_numpy(int)[tr], [D.loc[te, sets["M0"]]])
            s[te] = st
            prep = pipe.named_steps["prep"]
            frow.append(dict(test_group=f, n_train=int(tr.sum()), n_test=int(te.sum()), n_train_pos=int(D.y.to_numpy(int)[tr].sum()),
                             test_patients=",".join(sorted(set(P[te]))), patient_overlap=len(set(P[tr]) & set(P[te])),
                             prep_n_nan_fit=int(prep.n_nan_fit_), prep_n_ind=len(prep.ind_idx_), prep_fit_rows=int(prep.n_fit_rows_)))
        times["fit_s"] = time.perf_counter() - t0
        Dv = D[m].reset_index(drop=True)
        sv = s[m]
        PT = patient_rows(Dv, sv)
        pm = MB.pooled_metrics(Dv.y.to_numpy(int), sv)
        ref = _ref_rows("summary_model_horizon.csv").iloc[0]
        ev_ok = PT[PT.status != MR.STATUS_NOT_EVAL]
        add("primary", "auroc", pm["auroc"], float(ref.auroc))
        add("primary", "macro_auroc", float(ev_ok.auroc.mean()), float(ref.macro_auroc))
        add("primary", "n_pos", int(Dv.y.sum()), int(ref.n_pos), exact=True)
        add("primary", "n_neg", int((Dv.y == 0).sum()), int(ref.n_neg), exact=True)
        add("count", "n_events", int(PT.n_events.sum()), int(ref.n_events), exact=True)
        add("count", "n_patients_evaluable", len(ev_ok), int(ref.n_patients_evaluable), exact=True)
        add("count", "n_patients_unstable", int((PT.status == MR.STATUS_UNSTABLE).sum()), int(ref.n_patients_unstable), exact=True)
        add("metric", "auprc", pm["auprc"], float(ref.auprc))
        # 환자별
        RP = _ref_rows("patient_loso.csv")
        mp = PT.merge(RP, on="patient", how="outer", suffixes=("", "_ref"), indicator=True)
        for _, r in mp.iterrows():
            okp = r["_merge"] == "both"
            d = dict(patient=r.patient, matched=okp)
            if okp:
                for k in ("n_pos", "n_neg", "n_events", "status"):
                    d[f"{k}_same"] = r[k] == r[f"{k}_ref"]
                for k in ("auroc", "auprc"):
                    a, b = float(r[k]), float(r[f"{k}_ref"])
                    d[f"{k}_diff"] = a - b if not (np.isnan(a) and np.isnan(b)) else 0.0
                d["ok"] = all(d[f"{k}_same"] for k in ("n_pos", "n_neg", "n_events", "status")) and all(
                    abs(d[f"{k}_diff"]) <= REPRO_TOL for k in ("auroc", "auprc"))
            else:
                d["ok"] = False
            prow.append(d)
        PR = pd.DataFrame(prow)
        add("patient", "환자 10명 수·상태 일치·AUROC·AUPRC 허용 안", int(PR.ok.sum()), len(RP), exact=True)
        add("patient", "환자별 AUROC 최대 절대 차이", float(PR.auroc_diff.abs().max()), 0.0)
        # 폴드별
        RF = _ref_rows("fold_info.csv")
        FR = pd.DataFrame(frow)
        mf = FR.merge(RF, on="test_group", how="outer", suffixes=("", "_ref"), indicator=True)
        f_ok = (mf["_merge"] == "both") & (mf.n_train == mf.n_train_ref) & (mf.n_test == mf.n_test_ref) & (mf.n_train_pos == mf.n_train_pos_ref) \
            & (mf.test_patients == mf.test_patients_ref) & (mf.patient_overlap == 0)
        FR = FR.merge(mf.loc[:, ["test_group"]].assign(ok=f_ok.to_numpy()), on="test_group", how="left")
        add("fold", "폴드 10개 학습·평가·학습 양성 수·평가 환자 일치, 환자 겹침 0", int(f_ok.sum()), len(RF), exact=True)
        add("fold", "전처리 적합 결측 수(층 A M0, 0이면 기존 StandardScaler + LR와 같은 경로)", int(FR.prep_n_nan_fit.sum()), 0, exact=True)
        # 창별(기존 기준 코드 메모리 재계산)
        tb = time.perf_counter()
        Db, binfo = repro_baseline_scores()
        times["baseline_recompute_s"] = time.perf_counter() - tb
        pmb = MB.pooled_metrics(Db.y.to_numpy(int), Db.s_ref.to_numpy())
        add("window", "기존 기준 코드 메모리 재계산 통합 AUROC = 저장 기준값", pmb["auroc"], float(ref.auroc))
        A = Dv[["patient", "t_ns", "y", "ev_key"] + sets["M0"]].assign(s=sv)
        Bm = Db.rename(columns={"t": "t_ns"})[["patient", "t_ns", "y", "event"] + MB.FEATS + ["s_ref"]]
        J = A.merge(Bm, on=["patient", "t_ns"], how="outer", suffixes=("", "_b"), indicator=True, validate="one_to_one")
        both = J[J._merge == "both"]
        fd = max(float(np.nanmax(np.abs(both[c].to_numpy(float) - both[f"{c}_b"].to_numpy(float)))) for c in sets["M0"])
        sd = np.abs(both.s.to_numpy(float) - both.s_ref.to_numpy(float))
        wsum = dict(n_repro=len(A), n_baseline=len(Bm), n_both=len(both), n_only_repro=int((J._merge == "left_only").sum()),
                    n_only_baseline=int((J._merge == "right_only").sum()), n_y_diff=int((both.y != both.y_b).sum()),
                    n_event_diff=int((both.ev_key.fillna("") != both.event.fillna("")).sum()), feat_max_abs_diff=fd,
                    score_max_abs_diff=float(sd.max()), n_score_gt_tol=int((sd > REPRO_TOL).sum()),
                    n_feat_nan_mismatch=int(sum((both[c].isna() != both[f"{c}_b"].isna()).sum() for c in sets["M0"])))
        add("window", "창 키(환자, t) 1:1(양쪽에만 있는 창 0)", wsum["n_only_repro"] + wsum["n_only_baseline"], 0, exact=True)
        add("window", "창별 y 일치(불일치 수)", wsum["n_y_diff"], 0, exact=True)
        add("window", "창별 사건 키 일치(불일치 수)", wsum["n_event_diff"], 0, exact=True)
        add("window", "창별 M0 특징 최대 절대 차이", fd, 0.0)
        add("window", "창별 점수 최대 절대 차이", wsum["score_max_abs_diff"], 0.0)
        add("window", "창별 점수 허용 초과 창 수", wsum["n_score_gt_tol"], 0, exact=True)
    except Exception as e:  # 재현 실패는 숨기지 않고 기록(설정·결과를 고치지 않음)
        rows.append(dict(group="error", metric="예외", got=f"{type(e).__name__}: {e}", ref="", diff=np.nan, tol="", ok=False,
                         trace=traceback.format_exc()[-1500:]))
    finally:
        snap1 = LRL.snapshot(LRL.HASH_DIRS, LRL.HASH_FILES, LRL.HASH_CODE_GLOB)
        c = LRL.compare_snapshots(snap0, snap1)
        rows.append(dict(group="hash", metric="공식 산출물·참조 표·코드 해시 실행 전후 동일", got=len(c["changed"]) + len(c["added"]) + len(c["removed"]),
                         ref=0, diff=np.nan, tol="exact", ok=c["ok"]))
        snap0.to_csv(out / "hashes_before.csv", index=False, encoding="utf-8")
        snap1.to_csv(out / "hashes_after.csv", index=False, encoding="utf-8")
        R = pd.DataFrame(rows)
        R.to_csv(out / "repro.csv", index=False, encoding="utf-8")
        if prow:
            pd.DataFrame(prow).to_csv(out / "repro_patients.csv", index=False, encoding="utf-8")
        if frow:
            pd.DataFrame(frow).to_csv(out / "repro_folds.csv", index=False, encoding="utf-8")
        times["wall_s"] = time.perf_counter() - t0
        (out / "run_info.json").write_text(json.dumps(dict(all_ok=bool(R.ok.all()), n_ok=int(R.ok.sum()), n=len(R), window_summary=wsum,
                                                           times=times, code=CODE_VERSION, code_sha=CODE_SHA, tol=REPRO_TOL,
                                                           cond=REPRO_COND, info=locals().get("info"), versions=versions(),
                                                           baseline_versions=json.loads((BASELINE_DIR / "run_info.json").read_text(
                                                               encoding="utf-8")).get("versions")), default=str, indent=1, ensure_ascii=False),
                                           encoding="utf-8")
        print(R.drop(columns=[c for c in ("trace",) if c in R.columns]).to_string(index=False))
        print(f"재현 {int(R.ok.sum())}/{len(R)}, {times['wall_s']:.1f}초 -> {out}")


def aggregate_cmd(args):
    """checkpoint에서 집계만 다시 한다(run_info의 인자 사용)."""
    out = RES / f"model_nested_{args.tag}"
    info = json.loads((out / "run_info.json").read_text(encoding="utf-8"))
    a = argparse.Namespace(**info["args"])
    D_by, info_by, sets, fp_by = prepare(a.analysis, a.horizons, a.sets)
    _, by_combo, hashes = make_tasks(D_by, sets, fp_by, a.analysis, a.horizons, a.models, a.folds, out, info["n_trials"])
    results = collect_done(out, hashes)
    S, PT, PR, PRIM = aggregate(out, D_by, by_combo, results)
    errors = pd.read_csv(out / "errors.csv").to_dict("records") if (out / "errors.csv").exists() else []
    write_outputs(out, S, PT, PR, PRIM, results, errors, info)
    print(f"집계 완료: checkpoint {len(results)}/{len(hashes)}")


# ============================================================ selftest(합성 자료만)
def synth_D(n_pat=5, n_win=60, seed=1, cols=None, single_class=(), all_pos=(), all_neg=(), tierB=False, ext=False,
            ext_ids=("d01", "d02", "d03")):
    """합성 모델 행. 환자마다 시간순 창, 양성 덩어리(사건) 2개, 특징 일부가 양성과 관련. 출력: (D, cols)."""
    rng = np.random.default_rng(seed)
    cols = cols or ["M0_MeanNN", "M0_RMSSD", "NK_VLF", "NK_LF", "NK_TP", "NK_LnHF", "NK_CVI", "NK_SampEn"]
    rows = []
    pats = [f"p{i:02d}" for i in range(n_pat)]

    def one(ds, p, tier, k0):
        y = np.zeros(n_win, int)
        ev = np.full(n_win, "", object)
        on = np.full(n_win, -1, "int64")
        t = (np.arange(n_win) * 5 + 10_000 * k0) * MIN_NS
        if p in all_pos:
            y[:] = 1
        elif p not in all_neg and p not in single_class:
            for e, a in enumerate((n_win // 6, (2 * n_win) // 3)):
                y[a:a + 4] = 1
                ev[a:a + 4] = f"{p}:{e}"
                on[a:a + 4] = t[a + 4] + 10 * MIN_NS
        if p in all_pos:
            ev[:] = f"{p}:0"
            on[:] = t[-1] + 10 * MIN_NS
        sh = rng.normal(0, 0.5)
        for i in range(n_win):
            r = dict(dataset=ds, patient=p, session="s1", record="r1", win=i + (1000 if tier == "B" else 0), tier=tier, y=int(y[i]),
                     t_ns=int(t[i] + (2 * MIN_NS if tier == "B" else 0)), ev_key=ev[i] if y[i] else "", onset_ns=int(on[i]) if y[i] else -1)
            r["t_end_ns"] = r["t_ns"]
            for j, c in enumerate(cols):
                base = rng.normal(0, 1) + sh + (0.9 if (y[i] and j % 2 == 0) else 0)
                if c in ("NK_VLF", "NK_LF", "NK_TP", "NK_VHF"):
                    base = float(np.exp(base + 3))
                if c == "NK_LnHF":
                    base = base - 1.0
                r[c] = base
            rows.append(r)
    for k, p in enumerate(pats):
        one("physiocgm", p, "A", k)
        if tierB:
            one("physiocgm", p, "B", k)
    if ext:
        for k, p in enumerate(ext_ids):
            one("d1namo", p, "A", 50 + k)
    D = pd.DataFrame(rows)
    D["fit_ok"] = (D.dataset == "physiocgm") & (D.tier == "A")
    D["eval_set"] = np.where(D.dataset == "d1namo", "main", np.where(D.tier == "A", "main", "applyB"))
    if ext:
        D.loc[D.dataset == "physiocgm", "eval_set"] = ""
    D = D.sort_values(["dataset", "patient", "t_ns"], kind="mergesort").reset_index(drop=True)
    return D, cols


def selftest():
    import tempfile
    import shutil
    import optuna
    results = []
    tmp = Path(tempfile.mkdtemp(prefix="model_nested_selftest_"))

    def ok(name, cond, detail=""):
        results.append((name, bool(cond)))
        print(("[OK] " if cond else "[!] FAIL ") + name + (f" | {detail}" if detail else ""))
    global _FIT_FAIL_HOOK, CODE_SHA
    try:
        # (1) 입력 구성(승인 표 읽기만)
        sets = load_feature_sets()
        ok("입력 구성 개수 M0 5·M1 71·M2 82·C84 84", all(len(sets[k]) == n for k, n in SET_N.items()))
        ok("M0 = F0 5개(M0_ 열)", sets["M0"] == ["M0_MeanNN", "M0_SDNN", "M0_RMSSD", "M0_pNN50", "M0_SD2"])
        ok("M1 ⊂ M2 ⊂ C84, M0 ⊂ M1", set(sets["M0"]) <= set(sets["M1"]) <= set(sets["M2"]) <= set(sets["C84"]))
        ok("LR 로그 열: M1 = VLF·LF·TP, M2 = + VHF, 트리 = 없음",
           log_cols_for(sets["M1"], "lr_fixed") == ["NK_VLF", "NK_LF", "NK_TP"] and set(log_cols_for(sets["M2"], "lr_tuned"))
           == set(LOG_FEATS) and log_cols_for(sets["M2"], "rf") == [])
        ok("로그 화이트리스트 ∩ 로그 정의 특징 = 0", not set(LOG_FEATS) & set(LOG_DEFINED))
        ok("LnHF·CVI는 집합에 있고 로그 대상 아님", "NK_LnHF" in sets["M1"] and "NK_CVI" in sets["M1"]
           and not {"NK_LnHF", "NK_CVI"} & set(log_cols_for(sets["C84"], "lr_fixed")))
        ok("집합 열에 금지 이름 없음(E6 이름 검사)", not [c for c in sets["C84"] if any(c.lower().startswith(f) for f in FORBIDDEN_X)])

        # (2) 전처리
        cols = ["NK_VLF", "NK_LF", "NK_LnHF", "M0_RMSSD"]
        Xa = pd.DataFrame({"NK_VLF": [10.0, 0.0, -1.0, np.inf, 20.0, 40.0], "NK_LF": [1.0, 2.0, 4.0, 8.0, np.nan, 16.0],
                           "NK_LnHF": [-1.5, 0.2, 1.0, 2.0, 3.0, 4.0], "M0_RMSSD": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]})
        pr = FoldPrep(cols, log_cols=("NK_VLF", "NK_LF"), scale=False).fit(Xa)
        Z = pr.transform(Xa)
        ok("로그: x <= 0·inf 3칸 -> NaN 기록(log1p 없음)", pr.n_log_bad_fit_ == 3, pr.n_log_bad_fit_)
        ok("로그 후 대체값 = 학습 폴드 로그 중앙값", abs(pr.median_[0] - np.median(np.log([10, 20, 40]))) < 1e-12
           and abs(Z[1, 0] - np.median(np.log([10, 20, 40]))) < 1e-12)
        ok("로그 값 = 자연로그", abs(Z[0, 0] - np.log(10)) < 1e-12 and abs(Z[0, 1] - np.log(1)) < 1e-12)
        ok("LnHF 음수 값 그대로(다시 로그 안 함)", Z[0, 2] == -1.5)
        ok("결측 표시 열 = 학습 결측 열 2개(VLF·LF)", list(pr.ind_idx_) == [0, 1] and Z.shape[1] == 6 and Z[1, 4] == 1.0 and Z[4, 5] == 1.0)
        raised = False
        try:
            FoldPrep(cols, log_cols=("NK_LnHF",)).fit(Xa)
        except DoubleLogError:
            raised = True
        ok("LnHF 로그 지정 -> DoubleLogError", raised)
        raised = False
        try:
            Pipeline([("a", FoldPrep(cols, log_cols=("NK_VLF",))), ("b", FoldPrep(cols, log_cols=("NK_VLF",)))]).fit(Xa)
        except DoubleLogError:
            raised = True
        ok("전처리 두 번 연결(로그 중복) -> DoubleLogError", raised)
        raised = False
        try:
            FoldPrep(cols, log_cols=("NK_VLF", "NK_VLF")).fit(Xa)
        except DoubleLogError:
            raised = True
        ok("같은 열 로그 두 번 지정 -> DoubleLogError", raised)
        Xb = Xa.copy()
        Xb.iloc[3:] = 1e6
        pr2 = FoldPrep(cols, log_cols=("NK_VLF",), scale=True).fit(Xa.iloc[:3])
        pr3 = FoldPrep(cols, log_cols=("NK_VLF",), scale=True).fit(Xb.iloc[:3])
        ok("적합 값은 학습 행만 사용(평가 행 변경 무영향)", np.array_equal(pr2.median_, pr3.median_)
           and np.array_equal(pr2.scaler_.mean_, pr3.scaler_.mean_) and pr2.n_fit_rows_ == 3)
        pr4 = FoldPrep(cols, scale=False).fit(Xa)
        ok("트리 전처리: 로그·표준화 없음", pr4.scaler_ is None and pr4.log_cols == () and pr4.transform(Xa)[0, 3] == 5.0)
        # 기존 기준 모델 경로와 같은 점수(결측 없음)
        D0, c0 = synth_D(n_pat=4, n_win=50, seed=3, cols=["M0_MeanNN", "M0_SDNN", "M0_RMSSD", "M0_pNN50", "M0_SD2"])
        tr = (D0.patient != "p00").to_numpy()
        yv = D0.y.to_numpy(int)
        _, (s_new,) = fit_score("lr_fixed", {}, c0, D0.loc[tr, c0], yv[tr], [D0.loc[~tr, c0]])
        from sklearn.pipeline import make_pipeline
        ref = make_pipeline(StandardScaler(), LogisticRegression(**MB.LR_PARAMS)).fit(D0.loc[tr, c0].to_numpy(), yv[tr])
        s_ref = ref.predict_proba(D0.loc[~tr, c0].to_numpy())[:, 1]
        ok("고정 LR(FoldPrep) = 기존 StandardScaler + LR 점수(결측 없음)", float(np.max(np.abs(s_new - s_ref))) <= 1e-12,
           f"{float(np.max(np.abs(s_new - s_ref))):.2e}")
        raised = False
        try:
            make_pipe("rf", DEFAULTS["rf"], c0, np.zeros(10, int))
        except FitError:
            raised = True
        ok("학습 행 한 클래스 -> FitError", raised)
        m_x = make_estimator("xgb", DEFAULTS["xgb"], 10, 90)
        m_l = make_estimator("lgbm", DEFAULTS["lgbm"], 10, 90)
        ok("XGBoost·LightGBM scale_pos_weight = 학습 음성/양성", m_x.get_params()["scale_pos_weight"] == 9.0
           and m_l.get_params()["scale_pos_weight"] == 9.0)

        # (3) 내부 LOSO·Optuna·선택·재현
        D, cs = synth_D(n_pat=5, n_win=60, seed=5)
        X, yy, ev, P = D[cs], D.y.to_numpy(int), D.ev_key.to_numpy(object), D.patient.to_numpy(object)
        tr = P != "p00"
        tu1 = tune("lgbm", cs, X[tr], yy[tr], ev[tr], P[tr], n_trials=8)
        tu2 = tune("lgbm", cs, X[tr], yy[tr], ev[tr], P[tr], n_trials=8)
        ok("Optuna 같은 시드 2회: trial·선택·폴드 밖 점수 동일", tu1["trials"] == tu2["trials"] and tu1["params"] == tu2["params"]
           and np.array_equal(tu1["oof"], tu2["oof"]))
        T = pd.DataFrame(tu1["trials"])
        comp = T[T.state == "COMPLETE"]
        bt = comp.sort_values(["value", "number"], ascending=[False, True]).iloc[0]
        ok("선택 = 완료 trial 최댓값(동점 앞 번호), 가지치기 trial 제외", json.loads(bt.params) == json.loads(json.dumps(tu1["params"]))
           and tu1["status"] == "tuned", f"완료 {len(comp)} 가지치기 {int((T.state == 'PRUNED').sum())}")
        ok("완료 trial은 내부 4겹 모두 보고", (comp.n_steps == 4).all())
        ok("폴드 밖 점수: 외부 학습 모든 행 채움", bool(np.isfinite(tu1["oof"]).all()))
        ok("N_TRIALS 30·가지치기 설정(5, 3, 1) 유지", N_TRIALS == 30 and PRUNER == dict(n_startup_trials=5, n_warmup_steps=3, interval_steps=1))
        # 가지치기 단계: 9겹 합성에서 가지치기는 단계 3 이후
        D9, _ = synth_D(n_pat=10, n_win=40, seed=9, cols=cs)
        tr9 = (D9.patient != "p00").to_numpy()
        tu9 = tune("lr_tuned", cs, D9.loc[tr9, cs], D9.y.to_numpy(int)[tr9], D9.ev_key.to_numpy(object)[tr9],
                   D9.patient.to_numpy(object)[tr9], n_trials=30)
        T9 = pd.DataFrame(tu9["trials"])
        pr9 = T9[T9.state == "PRUNED"]
        ok("내부 9겹·30 trial: 가지치기는 보고 4개(단계 3) 이후만, 완료 trial = 9겹", (pr9.n_steps >= 4).all()
           and (T9[T9.state == "COMPLETE"].n_steps == 9).all() and len(T9) == 30,
           f"완료 {int((T9.state == 'COMPLETE').sum())} 가지치기 {len(pr9)}")
        # 단일 클래스·평가 불가
        Ds, _ = synth_D(n_pat=5, n_win=60, seed=6, cols=cs, single_class=("p02",))
        trs = (Ds.patient != "p00").to_numpy()
        tus = tune("lr_tuned", cs, Ds.loc[trs, cs], Ds.y.to_numpy(int)[trs], Ds.ev_key.to_numpy(object)[trs],
                   Ds.patient.to_numpy(object)[trs], n_trials=4)
        ok("평가 불가 내부 검증 환자(양성 없음): 적합 안 함·건수 기록·학습에는 포함", tus["info"]["inner_skipped"] == "p02"
           and tus["info"]["n_inner_evaluable"] == 3 and bool(np.isfinite(tus["oof"]).all()))
        Dz, _ = synth_D(n_pat=5, n_win=40, seed=7, cols=cs, all_pos=("p01", "p02"), all_neg=("p03", "p04"))
        trz = (Dz.patient != "p00").to_numpy()
        tuz = tune("rf", cs, Dz.loc[trz, cs], Dz.y.to_numpy(int)[trz], Dz.ev_key.to_numpy(object)[trz],
                   Dz.patient.to_numpy(object)[trz], n_trials=4)
        ok("평가 가능 내부 환자 0명 -> 기본 설정(default_no_evaluable), 폴드 밖 점수 모두 채움",
           tuz["status"] == "default_no_evaluable" and tuz["params"] == DEFAULTS["rf"] and bool(np.isfinite(tuz["oof"]).all()))
        # 최적화 실패
        _FIT_FAIL_HOOK = lambda n, p: (_ for _ in ()).throw(FitError("주입 실패")) if p != DEFAULTS.get(n) and n != "lr_fixed" else None  # noqa: E731
        tuf = tune("xgb", cs, X[tr], yy[tr], ev[tr], P[tr], n_trials=4)
        ok("모든 trial 실패 -> 기본 설정(default_opt_failed), 실패 4건 기록", tuf["status"] == "default_opt_failed"
           and tuf["info"]["n_trials_fail"] == 4 and all("주입 실패" in t["error"] for t in tuf["trials"]))
        cnt = {"k": 0}

        def half(n, p):
            if n == "lr_tuned":
                cnt["k"] += 1
                if (cnt["k"] // 4) % 2 == 1:
                    raise FitError("부분 주입 실패")
        _FIT_FAIL_HOOK = half
        tuh = tune("lr_tuned", cs, X[tr], yy[tr], ev[tr], P[tr], n_trials=6)
        ok("일부 trial 실패 -> 완료 trial 중 선택, 실패 건수 기록", tuh["status"] == "tuned" and tuh["info"]["n_trials_fail"] >= 1
           and tuh["info"]["n_trials_complete"] >= 1, f"실패 {tuh['info']['n_trials_fail']}")
        _FIT_FAIL_HOOK = None

        # (4) 외부 폴드: 임계값·특이도·사건 지표
        Db, _ = synth_D(n_pat=5, n_win=60, seed=8, cols=cs, tierB=True, single_class=("p03",))
        r = run_fold(Db, cs, "A", "lr_fixed", "p01", n_trials=4)
        fi = r["info"]
        trm, tem, tbm = fold_masks(Db, "A", "p01")
        ok("외부 학습 = 층 A·평가 환자 제외, 평가 = p01 층 A, 층 B 적용 = p01 층 B",
           fi["n_train"] == int(trm.sum()) and set(fi["train_patients"].split(",")) == {"p00", "p02", "p03", "p04"}
           and fi["test_patients"] == "p01" and fi["n_applyB"] == 60 and (Db.tier[trm] == "A").all())
        ok("전처리 적합 행 = 외부 학습 행", fi["prep_fit_index_eq_train"] and fi["prep_fit_rows"] == fi["n_train"])
        ok("임계값 출처 = 내부 폴드 밖 학습 음성 점수(행 수 = 학습 음성 수)", fi["thr_src_rows"] == fi["n_train_neg"]
           and fi["thr_src"] == "inner_oof_train_neg")
        # 경보 = 점수 >= 임계값이므로 학습 쪽 특이도(점수 < 임계값 비율)는 [0.90 - 1/n, 0.90] 안(동점 없는 연속 점수)
        ok("학습 쪽 특이도(폴드 밖) = 0.90 - 1/n ~ 0.90(순서통계량 정의)",
           0.90 - 1 / fi["n_train_neg"] - 1e-12 <= fi["train_spec_oof"] <= 0.90 + 1e-12, f"{fi['train_spec_oof']:.4f}")
        ok("평가 창 실제 특이도는 따로 계산(평가 환자 음성 창)", np.isfinite(fi["test_spec"]), f"{fi['test_spec']:.3f}")
        ok("고정 LR v34 임계값(학습 자체 점수) 함께 계산", np.isfinite(fi["thr_v34"]) and fi["thr_v34"] != fi["thr"])
        ok("사건 단위 지표 불응기 15·30·60분, 사건 수 = 평가 환자 사건 2", set(r["events"]) == {"15", "30", "60"}
           and r["events"]["30"]["n_events"] == 2 and r["events"]["30"]["error"] == "")
        r2 = run_fold(Db, cs, "A", "rf", "p01", n_trials=3)
        ok("트리 모델은 v34 임계값 없음(NaN)", np.isnan(r2["info"]["thr_v34"]) and r2["info"]["prep_log_cols"] == "")
        rr = run_fold(Db, cs, "A", "lr_tuned", "p01", n_trials=3)
        ok("LR 로그 열 = VLF·LF·TP(LnHF 제외)", rr["info"]["prep_log_cols"] == "NK_VLF,NK_LF,NK_TP")
        # ext: D1NAMO는 학습에 없음
        De, _ = synth_D(n_pat=4, n_win=40, seed=10, cols=cs, ext=True)
        re_ = run_fold(De, cs, "ext", "lr_fixed", "ext", n_trials=3)
        ok("ext: 학습 = PhysioCGM만, 평가 = D1NAMO만", not any(p.startswith("d") for p in re_["info"]["train_patients"].split(","))
           and set(re_["info"]["test_patients"].split(",")) == {"d01", "d02", "d03"})
        # 회귀(v96): D1NAMO처럼 숫자 모양 환자 ID('0901')의 앞자리 0 보존과 ext 경로
        gz = tmp / "id_regress"
        gz.mkdir()
        wk = dict(dataset="d1namo", session="2014_10_01-10_09_39", record="na")
        rows_w = [dict(wk, patient=p, win=w, t_label=f"2014-10-01 10:{5 * w + 5:02d}:00", t_end=f"2014-10-01 10:{5 * w + 5:02d}:00",
                       tier="A", context_s_now=20.0, n_peaks_nk=300, peaks_row=i * 4 + w)
                  for i, p in enumerate(("0901", "0902")) for w in range(4)]
        Wt = pd.DataFrame(rows_w)
        Lt = Wt[KEY + ["t_label", "tier"]].assign(horizon=30, y=[0, 1, 0, 0, 0, 0, 1, 0], event=[-1, 3, -1, -1, -1, -1, 3, -1],
                                                event_onset=["", "2014-10-01 10:30:00", "", "", "", "", "2014-10-01 10:40:00", ""])
        Ft = Wt[KEY].assign(M0_MeanNN=800.0)
        for nm, T_ in (("w", Wt), ("l", Lt), ("f", Ft)):
            T_.to_csv(gz / f"{nm}.csv.gz", index=False)
        Wr = _read(gz / "w.csv.gz", KEY + ["t_label", "t_end", "tier", "context_s_now", "n_peaks_nk", "peaks_row"])
        ok("회귀: _read가 환자 ID '0901' 앞자리 0 보존(문자열)", Wr.patient.tolist()[:1] == ["0901"] and Wr.patient.dtype == object)
        Tt = dict(W=Wr, L=_read(gz / "l.csv.gz", KEY + ["t_label", "tier", "horizon", "y", "event", "event_onset"]),
                  F0=_read(gz / "f.csv.gz", KEY + ["M0_MeanNN"]), F1=_read(gz / "f.csv.gz", KEY), F2=_read(gz / "f.csv.gz", KEY))
        try:
            Da, _ = assemble(Tt, 30, ("A", "B"))
            ok("회귀: 숫자 모양 ID 결합·사건 키 = '0901:3'", set(Da.patient) == {"0901", "0902"} and "0901:3" in set(Da.ev_key)
               and "0902:3" in set(Da.ev_key))
        except Exception as e:  # 회귀 실패를 숨기지 않고 기록
            ok("회귀: 숫자 모양 ID 결합·사건 키 = '0901:3'", False, f"{type(e).__name__}: {e}")
        Dx, _ = synth_D(n_pat=4, n_win=40, seed=10, cols=cs, ext=True, ext_ids=("0901", "0902", "0903"))
        rx = run_fold(Dx, cs, "ext", "lr_fixed", "ext", n_trials=3)
        ok("회귀: ext 경로(D1NAMO ID '0901'·'0903') 평가 환자 ID 보존, 학습에 D1NAMO 없음",
           set(rx["info"]["test_patients"].split(",")) == {"0901", "0902", "0903"}
           and not ({"0901", "0902", "0903"} & set(rx["info"]["train_patients"].split(","))))

        # (5) 지표 정의
        yv = np.array([0, 0, 1, 1, 0, 1, 0, 0])
        sv = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.7, 0.9, 0.3])
        from sklearn.metrics import average_precision_score
        pm = MB.pooled_metrics(yv, sv)
        ok("AUPRC = average_precision_score, lift = AUPRC / 양성 비율", abs(pm["auprc"] - average_precision_score(yv, sv)) < 1e-15
           and abs(pm["lift"] - pm["auprc"] / yv.mean()) < 1e-15)
        ok("임계값 = inverted_cdf 순서통계량(실제 점수 값)", threshold_q(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 0.9) == 5.0
           and threshold_q(np.arange(1, 11, dtype=float), 0.9) == 9.0)
        PTx = patient_rows(Db[Db.tier == "A"].reset_index(drop=True), np.random.default_rng(0).random(int((Db.tier == "A").sum())))
        ok("환자 상태: 양성 없는 환자 = 평가 불가(지표 NaN), 사건 2개 환자 = 불안정(포함)",
           (PTx.set_index("patient").loc["p03", "status"] == MR.STATUS_NOT_EVAL)
           and np.isnan(PTx.set_index("patient").loc["p03", "auroc"]) and (PTx.status == MR.STATUS_UNSTABLE).sum() == 4
           and PTx[PTx.status == MR.STATUS_UNSTABLE].auroc.notna().all())
        a_ = np.array([0.6, 0.7, np.nan, 0.65])
        b_ = np.array([0.5, 0.6, 0.5, np.nan])
        lo, hi, n = paired_ci(a_, b_)
        ok("짝 차이 = 같은 반복끼리, NaN 반복 제외", n == 2 and abs(lo - 0.1) < 1e-12 and abs(hi - 0.1) < 1e-12)

        # (6) 실행·checkpoint·재개·오류 기록·병렬 동일성
        Dr, cr = synth_D(n_pat=4, n_win=40, seed=11, cols=cs, tierB=True)
        fp = fingerprint(Dr, cr)
        prep_ = ({("A", 30): Dr}, {("A", 30): {}}, {"M0": cr[:4], "M1": cr}, {("A", 30): fp})
        ns = lambda tag, w, resume=False: argparse.Namespace(tag=tag, analysis=["A"], horizons=[30], sets=["M0", "M1"],  # noqa: E731
                                                           models=["lr_fixed", "lgbm"], folds=None, workers=w, resume=resume)
        o1 = run(ns("st_w1", 1), out_root=tmp, n_trials=3, prepared=prep_)
        S1 = pd.read_csv(o1 / "summary.csv")
        ok("실행: 조합 4개 x 평가 2종 완료, 오류 0", int(S1.complete.sum()) == 8 and pd.read_csv(o1 / "errors.csv").empty)
        ok("주 비교 행 1개(A·H30·lr_fixed·M1 - M0·환자 평균)", len(pd.read_csv(o1 / "primary.csv")) == 1)
        ok("평가표 생성", "| 모델 | 집합 | H30 |" in (o1 / "eval_table.md").read_text(encoding="utf-8"))
        o2 = run(ns("st_w2", 2), out_root=tmp, n_trials=3, prepared=prep_)
        S2 = pd.read_csv(o2 / "summary.csv")
        num = [c for c in S1.columns if S1[c].dtype.kind == "f"]
        ok("workers 1 vs 2 요약 수치 동일", np.allclose(S1[num].to_numpy(float), S2[num].to_numpy(float), rtol=0, atol=0, equal_nan=True))
        imp = pd.read_csv(o2 / "worker_imports.csv")
        ok("작업 프로세스 import 점검 기록", len(imp) >= len(IMPORT_MODULES) and (imp.tries >= 1).all())
        # 재개: checkpoint 하나 지우고 재개 -> 그 작업만 다시 실행, 결과 동일
        tid = task_id("A", 30, "M1", "lgbm", "p02")
        for pth in ckpt_paths(o1, tid):
            pth.unlink()
        raised = False
        try:
            run(ns("st_w1", 1), out_root=tmp, n_trials=3, prepared=prep_)
        except SystemExit:
            raised = True
        ok("폴더 있음 + --resume 없음 -> 중단(덮어쓰기 금지)", raised)
        run(ns("st_w1", 1, True), out_root=tmp, n_trials=3, prepared=prep_)
        info3 = json.loads((o1 / "run_info.json").read_text(encoding="utf-8"))
        S3 = pd.read_csv(o1 / "summary.csv")
        ok("재개: 빠진 1개만 실행, 요약 동일", info3["n_run"] == 1 and info3["n_done_before"] == 15
           and np.allclose(S1[num].to_numpy(float), S3[num].to_numpy(float), rtol=0, atol=0, equal_nan=True))
        # 설정 해시 불일치 -> 중단
        raised = False
        try:
            run(ns("st_w1", 1, True), out_root=tmp, n_trials=4, prepared=prep_)
        except RuntimeError as e:
            raised = "해시 불일치" in str(e)
        ok("설정이 다른 checkpoint로 재개 -> 중단", raised)
        # 실제 코드 해시(v97): CODE_SHA = 파일 내용 해시, 코드 내용이 바뀌면 같은 설정이어도 재개 중단
        ok("코드 해시 = 실제 파일 내용 sha256(4개 파일)", CODE_SHA == code_sha() and len(CODE_SHA) == 64)
        saved_sha = CODE_SHA
        try:
            CODE_SHA = hashlib.sha256(b"changed code").hexdigest()
            raised = False
            try:
                run(ns("st_w1", 1, True), out_root=tmp, n_trials=3, prepared=prep_)
            except RuntimeError as e:
                raised = "해시 불일치" in str(e)
            ok("코드 내용이 다른 checkpoint로 재개(설정 같음) -> 중단", raised)
        finally:
            CODE_SHA = saved_sha
        # 폴드 오류 기록·계속
        _FIT_FAIL_HOOK = lambda n, p: (_ for _ in ()).throw(FitError("폴드 주입 실패")) if n == "lr_fixed" else None  # noqa: E731
        o4 = run(argparse.Namespace(tag="st_err", analysis=["A"], horizons=[30], sets=["M0"], models=["lr_fixed", "lr_tuned"], folds=None,
                                    workers=1, resume=False), out_root=tmp, n_trials=2, prepared=prep_)
        _FIT_FAIL_HOOK = None
        E4 = pd.read_csv(o4 / "errors.csv")
        S4 = pd.read_csv(o4 / "summary.csv")
        ok("폴드 실패 기록(4건)·다른 작업 계속·실패 조합 = 미완료", len(E4) == 4 and E4.error.str.contains("폴드 주입 실패").all()
           and not bool(S4[S4.model == "lr_fixed"].complete.any()) and bool(S4[S4.model == "lr_tuned"].complete.all()))
        o5 = run(argparse.Namespace(tag="st_err", analysis=["A"], horizons=[30], sets=["M0"], models=["lr_fixed", "lr_tuned"], folds=None,
                                    workers=1, resume=True), out_root=tmp, n_trials=2, prepared=prep_)
        ok("실패 후 재개 -> 실패 작업만 다시 실행, 오류 목록 비움", pd.read_csv(o5 / "errors.csv").empty
           and bool(pd.read_csv(o5 / "summary.csv").complete.all()))
        # 반쯤 쓴 checkpoint(json 없음)는 미완료로 본다
        tid = task_id("A", 30, "M0", "lr_tuned", "p00")
        pj, pn = ckpt_paths(o5, tid)
        pj.unlink()
        ok("npz만 있는 checkpoint = 미완료", load_ckpt(o5, tid) is None)
    finally:
        _FIT_FAIL_HOOK = None
        shutil.rmtree(tmp, ignore_errors=True)
    n_ok = sum(c for _, c in results)
    print(f"selftest {'통과' if n_ok == len(results) else '실패'}: {n_ok}/{len(results)}")
    return n_ok == len(results)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    r = sp.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--analysis", nargs="+", default=["A"], choices=ANALYSES)
    r.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    r.add_argument("--sets", nargs="+", default=["M0", "M1", "M2"], choices=SETS)
    r.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    r.add_argument("--folds", nargs="+", default=None, help="외부 폴드 일부만(시간 측정 파일럿)")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--resume", action="store_true")
    p = sp.add_parser("repro")
    p.add_argument("--tag", required=True)
    g = sp.add_parser("aggregate")
    g.add_argument("--tag", required=True)
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    if a.cmd == "run":
        run(a)
    elif a.cmd == "repro":
        repro(a)
    elif a.cmd == "aggregate":
        aggregate_cmd(a)


if __name__ == "__main__":
    main()
