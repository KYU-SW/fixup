# 웹앱 v2 추론용 자료 접근(2026-11-27 CJ 승인 W1). ECG에서 나온 정보만 읽는다: 동결 창(품질·층·피크 위치), 동결 F0, F1, F2 특징, 전체 품질 판정 창, 원본 ECG 파일 목록.
#
# 분리 원칙(CJ): 라벨·CGM·사건 파일은 이 모듈에서 열지 않는다. 사후 검증용 자료는 eval_data.py만 읽는다.
#   - 읽은 파일은 READ_LOG에 남기고, web_v2_check가 라벨·CGM 경로가 없는지 검사한다.
#   - 돌려주는 표에는 라벨·CGM 열(y·state·rec_excl·event·glucose 등)이 없다(검사 대상).
# 계산식 없음: 특징 값은 동결·특징 파일 값을 그대로 쓴다. 열 이름 규칙(M0_ 접두, NK_ 접두)과 집합 정의는 model_nested.load_feature_sets를 재사용한다.
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_d) for _d in (REPO / "scripts").iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import model_nested as MN  # noqa: E402  (경로·키·집합 정의·읽기 규칙 재사용, 수정 없음)

DS = "physiocgm"
FULLSCAN = REPO / "results" / "v2" / "ecg_quality_full_20261120_a" / "windows_all.csv"
RAW_MANIFEST = MN.FROZEN / "raw_manifest.csv.gz"
QUALITY_COLS = ["t_start", "t_end", "dup_other_session", "l0_ok", "l0_reason", "l1_ok", "l1_reason", "l1_n_seg_good", "l2_ok_M0_range",
                "l2_hr_bpm", "fail_level", "retry", "retry_K1K3", "hrv_candidate"]
READ_LOG = []   # 이 모듈이 연 파일(분리 검사용)


def _read(path, cols=None, **kw):
    READ_LOG.append(str(path))
    return pd.read_csv(path, usecols=cols, dtype={"patient": str, "session": str, "record": str}, **kw)


def _patient(df, patient):
    return df[(df["dataset"] == DS) & (df["patient"] == patient)].reset_index(drop=True)


def quality_category(fail_level):
    """fullscan fail_level -> 화면 분류(기존 판정 그대로 묶기만 함). pass(M0)는 동결 층 A·B로 다시 나뉜다."""
    s = pd.Series(fail_level, dtype=str)
    return np.select([s.eq("pass(M0)"), s.str.startswith("L0"), s.str.startswith("L1"), s.str.startswith("L2"), s.str.startswith("L3")],
                     ["pass", "L0", "L1", "L2", "L3"], "other")


class PatientECG:
    """시연 환자 1명의 추론용 자료(읽기만). 집합 열 = model_nested.load_feature_sets 순서."""

    def __init__(self, patient):
        self.patient = patient
        self.sets = MN.load_feature_sets()
        all_cols = list(dict.fromkeys(c for k in ("M0", "M1", "M2") for c in self.sets[k]))
        W = _patient(_read(MN.FROZEN / DS / "windows.csv.gz"), patient)
        drop = [c for c in ("label_linked", "n_label_rows") if c in W.columns]   # 라벨 연결 여부 열은 추론 표에 두지 않음
        self.windows = W.drop(columns=drop)
        self.windows["t_start_ns"] = pd.to_datetime(self.windows["t_start"]).astype("int64")
        self.windows["t_ns"] = pd.to_datetime(self.windows["t_label"]).astype("int64")      # 예측 시점 t = 창 끝(입력 [t-5, t))
        c0 = [c for c in all_cols if c.startswith("M0_")]
        f1h = pd.read_csv(MN.F1_DIR / DS / "features_F1.csv.gz", nrows=0).columns
        f2h = pd.read_csv(MN.F2_DIR / DS / "features_F2.csv.gz", nrows=0).columns
        c1 = [c for c in all_cols if c in f1h]
        c2 = [c for c in all_cols if c in f2h and c not in c1]
        F = self.windows[MN.KEY + ["t_start", "t_label", "t_start_ns", "t_ns", "tier"]]
        for path, cols in ((MN.FROZEN / DS / "features_F0.csv.gz", c0), (MN.F1_DIR / DS / "features_F1.csv.gz", c1),
                           (MN.F2_DIR / DS / "features_F2.csv.gz", c2)):
            T = _patient(_read(path, MN.KEY + cols), self.patient)
            F = F.merge(T, on=MN.KEY, how="left", validate="one_to_one", indicator="_m")
            if (F["_m"] != "both").any():
                raise ValueError(f"특징 없는 창 {int((F['_m'] != 'both').sum())}개: {path.name}")
            F = F.drop(columns="_m")
        self.features = F.sort_values(["t_ns", "session", "win"], kind="mergesort").reset_index(drop=True)
        Q = _read(FULLSCAN, ["dataset", "patient", "session", "record", "win"] + QUALITY_COLS)
        self.quality = _patient(Q, patient)
        self.quality["category"] = quality_category(self.quality["fail_level"])
        self.quality["t_start_ns"] = pd.to_datetime(self.quality["t_start"]).astype("int64")
        # 품질 통과(pass(M0)) 창의 층 A·B는 동결 창 표에서 가져온다(키 1:1). 품질 미통과 창은 층 없음
        self.quality = self.quality.merge(self.windows[["session", "record", "win", "tier"]], on=["session", "record", "win"], how="left",
                                          validate="one_to_one")
        R = _read(RAW_MANIFEST, ["dataset", "path", "size"])
        R = R[(R["dataset"] == DS) & R["path"].str.contains(f"/raw/{patient}/zephyr/", regex=False) & R["path"].str.endswith("_ECG.csv")]
        self.ecg_files = R.assign(session=R["path"].str.split("/").str[-2], file=R["path"].str.split("/").str[-1]).reset_index(drop=True)

    def set_matrix(self, set_name, tiers=("A", "B")):
        """집합 열만 담은 입력 표(열 순서 = 집합 정의). 출력: (키·시각 표, 입력 DataFrame)."""
        cols = self.sets[set_name]
        F = self.features[self.features["tier"].isin(tiers)]
        return F[MN.KEY + ["t_start_ns", "t_ns", "tier"]].reset_index(drop=True), F[cols].reset_index(drop=True)

    def overview(self):
        """세션·ECG 기록·분석 창·품질 요약(화면용)."""
        rows = []
        for s, g in self.quality.groupby("session", sort=True):
            w = self.windows[self.windows["session"] == s]
            f = self.ecg_files[self.ecg_files["session"] == s]
            cat = g["category"].value_counts().to_dict()
            rows.append(dict(session=s, records=sorted(g["record"].unique().tolist()), ecg_file=f["file"].iloc[0].strip() if len(f) else None,
                             ecg_mb=round(float(f["size"].astype(float).sum()) / 1e6, 1) if len(f) else None,
                             start_ns=int(g["t_start_ns"].min()), end_ns=int(g["t_start_ns"].max() + 5 * MN.MIN_NS),
                             n_grid=len(g), n_pass=int(cat.get("pass", 0)), n_tierA=int((w["tier"] == "A").sum()),
                             n_tierB=int((w["tier"] == "B").sum()), n_dup_other=int(g["dup_other_session"].astype(str).eq("True").sum()),
                             n_fail={k: int(v) for k, v in cat.items() if k != "pass"}))
        return rows
