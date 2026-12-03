# 웹앱 v2 사후 검증용 자료 접근(2026-11-27 CJ 승인 W1). 라벨(동결 D1)·CGM 관측(라벨 생성에 쓴 단위 4 정리본)을 읽는다.
#
# 분리 원칙(CJ): 이 모듈의 출력은 화면 표시와 사후 평가에만 쓰고 모델 입력에 넣지 않는다. 추론 모듈(infer_data·models)은 이 모듈을 import하지 않는다.
# CGM 출처: data/processed/v2/unit4_full_20261117_a/cgm_observations.csv(라벨 D1이 쓴 것과 같은 파일, pilot_event_def.load_unit4와 같은 읽기 규칙).
#   시각 = CGM 기록 시각 그대로(라벨 주 정의 B_flag는 시각을 옮기지 않고 불확실 표시만 함). ECG-CGM 시계 차이는 보정하지 않는다(한계로 표시).
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_d) for _d in (REPO / "scripts").iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import model_nested as MN  # noqa: E402  (경로·키 재사용)

DS = "physiocgm"
CGM_OBS = REPO / "data" / "processed" / "v2" / "unit4_full_20261117_a" / "cgm_observations.csv"
LABEL_COLS = MN.KEY + ["t_label", "tier", "horizon", "state", "rec_excl", "y", "event", "event_onset"]
READ_LOG = []


def _read(path, cols=None, **kw):
    READ_LOG.append(str(path))
    return pd.read_csv(path, usecols=cols, dtype={"patient": str, "session": str, "record": str}, **kw)


class PatientEval:
    """시연 환자 1명의 라벨·CGM(사후 검증 전용)."""

    def __init__(self, patient):
        self.patient = patient
        L = _read(MN.FROZEN / DS / "labels.csv.gz", LABEL_COLS)
        self.labels = L[(L["dataset"] == DS) & (L["patient"] == patient)].reset_index(drop=True)
        self.labels["t_ns"] = pd.to_datetime(self.labels["t_label"]).astype("int64")
        parts = []
        for ch in _read(CGM_OBS, ["time", "raw_value", "kind", "value_mgdl", "conflict", "align_uncertain", "dataset", "patient"],
                        keep_default_na=False, na_values=[""], chunksize=200_000):
            parts.append(ch[(ch["dataset"] == DS) & (ch["patient"] == patient)])
        C = pd.concat(parts, ignore_index=True)
        C["t_ns"] = pd.to_datetime(C["time"]).astype("int64")
        for c in ("conflict", "align_uncertain"):
            C[c] = C[c].astype(str).eq("True")
        self.cgm = C.sort_values("t_ns", kind="mergesort").reset_index(drop=True)

    def labels_h(self, H):
        """지평 H 라벨(모든 상태 포함: y 1·0은 평가 창, -1은 평가 제외와 사유 state·rec_excl)."""
        return self.labels[self.labels["horizon"] == H].sort_values(["t_ns", "session", "win"], kind="mergesort").reset_index(drop=True)
