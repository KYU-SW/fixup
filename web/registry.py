# 웹앱 v2 모델 조합 등록부(2026-11-27 CJ 승인 W0). 연구 checkpoint를 읽기만 해서 조합(집합 x 모델 x 지평)과 폴드(=평가 환자)별 사용 가능 여부를 만든다.
#
# 원칙
# - checkpoint 해시는 model_nested.make_tasks가 계산한 기대 해시(코드 판·CODE_SHA·설정·탐색 범위·자료 지문)와 정확히 같을 때만 인정한다.
#   다르면 '해시 불일치'로 표시하고 쓰지 않는다(다른 설정의 결과를 섞지 않음).
# - 본실험 폴더는 실행 중이다. json(완료 표시)은 npz 다음에 임시 파일 교체로 쓰이므로 json이 있는 작업만 완료로 본다.
# - 어떤 파일도 쓰지 않는다. 가상 수치를 만들지 않는다.
# 출처 우선순위(같은 작업이 여러 곳에 있으면 앞의 것을 쓴다. 해시가 같으면 결과도 같음, v101·v102 확인):
#   main(본실험) > primary(주 비교 보조) > par(병렬 측정 w6) > pilot(단일 폴드 파일럿 <환자ID>)
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results" / "v2"
SOURCES = (
    ("main", RES / "model_nested_main_A_20261127", "본실험"),
    ("primary", RES / "model_nested_primary_H30_lrfixed_20261127", "주 비교 보조 실행"),
    ("par", RES / "model_nested_par_20261127_rfm0_w6", "병렬 측정"),
    ("pilot", RES / "model_nested_pilot_20261127_w1", "단일 폴드 파일럿"),
)
MODEL_LABEL = {"lr_fixed": "고정 Logistic Regression", "lr_tuned": "튜닝 Logistic Regression", "rf": "Random Forest",
               "xgb": "XGBoost", "lgbm": "LightGBM"}


class Registry:
    """조합·폴드별 checkpoint 상태. expected = {작업 id: 기대 해시}(model_nested.make_tasks 결과)."""

    def __init__(self, expected, folds, sets, models, horizons):
        self.expected, self.folds, self.sets, self.models, self.horizons = expected, list(folds), list(sets), list(models), list(horizons)
        self.found = {}       # 작업 id -> (출처 키, json 경로)
        self.mismatch = []    # (출처 키, 작업 id)
        self.scan()

    @staticmethod
    def tid(set_name, model, H, fold):
        return f"A_H{H}_{set_name}_{model}_{fold}"

    def scan(self):
        """출처 폴더의 checkpoint json을 다시 읽는다(해시만 비교, 쓰기 없음). 출력: 인정 작업 수."""
        found, mism = {}, []
        for key, folder, _ in SOURCES:
            cdir = folder / "checkpoints"
            if not cdir.exists():
                continue
            for pj in cdir.glob("*.json"):
                t = pj.stem
                if t not in self.expected or t in found:
                    continue
                try:
                    h = json.loads(pj.read_text(encoding="utf-8"))["hash"]
                except (OSError, ValueError, KeyError):
                    continue  # 교체 직전 등 읽기 실패: 이번 scan에서는 완료로 보지 않음
                if h == self.expected[t]:
                    found[t] = (key, pj)
                else:
                    mism.append((key, t))
        self.found, self.mismatch = found, mism
        return len(found)

    def combo_status(self, set_name, model, H):
        """조합 하나의 상태. 출력: dict(status 코드·표시·완료 폴드·출처)."""
        done = {f: self.found[self.tid(set_name, model, H, f)][0] for f in self.folds if self.tid(set_name, model, H, f) in self.found}
        n = len(done)
        # 본실험 폴더의 <환자ID> 일부는 파일럿 checkpoint를 해시 확인 후 복사한 것(v102)이라, 파일럿 폴더에 같은 작업이 있으면 파일럿으로 표시한다
        pilot_only = n == 1 and all((SOURCES[3][1] / "checkpoints" / f"{self.tid(set_name, model, H, f)}.json").exists() for f in done)
        if n == len(self.folds):
            code, label = "complete", "10폴드 완료"
        elif pilot_only:
            code, label = "pilot", "단일 폴드 파일럿"
        elif n > 0:
            code, label = "partial", f"학습 중 ({n}/{len(self.folds)}폴드)"
        else:
            code, label = "pending", "학습 미완료"
        return dict(set=set_name, model=model, model_label=MODEL_LABEL[model], horizon=H, status=code, status_label=label,
                    n_done=n, n_folds=len(self.folds), folds_done=sorted(done), sources=sorted(set(done.values())))

    def matrix(self, set_name):
        """집합 하나의 모델 x 지평 상태표. 출력: 행 목록."""
        return [self.combo_status(set_name, m, H) for m in self.models for H in self.horizons]

    def for_patient(self, patient, set_name):
        """평가 환자(외부 폴드) 기준 사용 가능 여부. 조합이 10폴드 완료가 아니어도 그 환자 폴드가 있으면 모델은 있다(상태로 구분)."""
        rows = []
        for r in self.matrix(set_name):
            t = self.tid(set_name, r["model"], r["horizon"], patient)
            rows.append(dict(r, fold_available=t in self.found, fold_source=self.found[t][0] if t in self.found else None))
        return rows

    def checkpoint_path(self, set_name, model, H, fold):
        """인정된 checkpoint json 경로(없으면 None)."""
        v = self.found.get(self.tid(set_name, model, H, fold))
        return v[1] if v else None

    def summary(self):
        by_src = {}
        for k, _ in self.found.values():
            by_src[k] = by_src.get(k, 0) + 1
        return dict(n_expected=len(self.expected), n_found=len(self.found), by_source=by_src, n_mismatch=len(self.mismatch),
                    sources=[dict(key=k, label=lab, path=str(p.relative_to(RES.parents[1]))) for k, p, lab in SOURCES])
