# 웹앱 v2 LOSO 모델 묶음(2026-11-27 CJ 승인 W3). 평가 환자(외부 폴드) 1명을 뺀 9명으로 연구와 같은 경로로 다시 적합하고, 백분위 기준을 함께 저장한다.
#
# 연구 경로 재사용(새 계산식 없음, model_nested 수정 없음):
#   - 학습 행 = model_nested.fold_masks(D, "A", 평가 환자)의 학습 마스크(층 A, 평가 환자 제외)
#   - 파라미터 = 본실험·보조 실행 checkpoint의 params(Optuna 다시 하지 않음). 고정 LR은 고정값(LR_FIXED)
#   - 재적합 = model_nested.fit_score(전처리 FoldPrep + 모델, 열 순서 = 집합 정의)
#   - 내부 OOF = model_nested.inner_cv(같은 파라미터, 외부 학습 행의 내부 LOSO). 평가 불가로 건너뛴 내부 환자는 tune과 같이 only로 채운다
#   - 임계값 = model_nested.threshold_q(OOF[학습 음성]) -> checkpoint thr와 정확히 같아야 저장한다
# 백분위 기준 = 위 OOF의 학습 음성 점수(정렬 저장). 백분위(s) = 100 x (기준 점수 중 s 이하 비율). 확률이 아니다.
#   경보 판단은 백분위가 아니라 원점수 s >= checkpoint thr(연구 정의)로 한다.
# 저장: data/processed/v2/web_models/<작업 id>/ (model.joblib, basis.npz, meta.json). 이미 있으면 다시 만들지 않는다(덮어쓰기 없음).
# 사용법(레포 최상위, 가상환경): 서버는 저장된 묶음만 불러온다. 묶음 만들기는 명령으로만 한다(무거운 모델이 화면 조작으로 돌지 않게).
#   .venv\Scripts\python.exe -B web\models.py build --set M0 M1 --model lr_fixed --h 30 [--patient <환자ID>]
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_d) for _d in (REPO / "scripts").iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_nested as MN  # noqa: E402

STORE = REPO / "data" / "processed" / "v2" / "web_models"
TOL = 1e-12   # 확정 재현 허용 오차(점수)


def task_dir(tid):
    return STORE / tid


def percentile(basis, s):
    """학습 음성 OOF 점수 중 s 이하 비율 x 100(basis는 오름차순). 출력: float 배열."""
    s = np.asarray(s, float)
    return 100.0 * np.searchsorted(basis, s, side="right") / len(basis)


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(D, sets, fp, set_name, model, H, fold, ckpt_json, log=print):
    """묶음 하나 만들기(재적합 + 내부 OOF + 검증 + 저장). 출력: meta dict. 검증 실패면 저장하지 않고 예외."""
    tid = MN.task_id("A", H, set_name, model, fold)
    out = task_dir(tid)
    if (out / "meta.json").exists():
        return json.loads((out / "meta.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    ck = json.loads(Path(ckpt_json).read_text(encoding="utf-8"))
    z = np.load(Path(ckpt_json).with_suffix(".npz"))
    cols = sets[set_name]
    exp_hash = MN.task_hash("A", H, set_name, cols, model, fold, MN.N_TRIALS, fp)
    if ck["hash"] != exp_hash:
        raise RuntimeError(f"checkpoint 해시 불일치 {tid}")
    info = ck["info"]
    params = json.loads(info["params"])
    tr, te, tb = MN.fold_masks(D, "A", fold)
    X = D[list(cols)]
    y = D.y.to_numpy(int)
    ev, P = D.ev_key.to_numpy(object), D.patient.to_numpy(object)
    # 1) 재적합(연구 run_fold와 같은 호출)
    pipe, (s_te, s_tb) = MN.fit_score(model, params, cols, X[tr], y[tr], [X[te], X[tb]])
    t1 = time.perf_counter()
    # 2) 내부 OOF(같은 파라미터, Optuna 없음)
    r = MN.inner_cv(model, params, cols, X[tr], y[tr], ev[tr], P[tr])
    oof = r["oof"]
    if r["skipped"]:
        r2 = MN.inner_cv(model, params, cols, X[tr], y[tr], ev[tr], P[tr], only=set(r["skipped"]))
        m = np.isnan(oof)
        oof[m] = r2["oof"][m]
    neg = y[tr] == 0
    thr = MN.threshold_q(oof[neg])
    t2 = time.perf_counter()
    basis = np.sort(oof[neg][np.isfinite(oof[neg])])
    chk = dict(
        idx_te_same=bool(np.array_equal(np.flatnonzero(te), z["idx_te"])), idx_tb_same=bool(np.array_equal(np.flatnonzero(tb), z["idx_tb"])),
        score_te_maxdiff=float(np.max(np.abs(s_te - z["s_te"]))) if len(s_te) else 0.0,
        score_tb_maxdiff=float(np.max(np.abs(s_tb - z["s_tb"]))) if len(s_tb) else 0.0,
        thr_equal=bool(thr == float(info["thr"])), thr=thr, thr_ckpt=float(info["thr"]),
        n_basis=int(len(basis)), basis_rows_eq_ckpt=bool(len(basis) == int(info["thr_src_rows"])),
        train_patients_eq=bool(",".join(sorted(set(P[tr]))) == info["train_patients"]), n_train_eq=bool(int(tr.sum()) == int(info["n_train"])),
        fold_not_in_train=bool(fold not in set(P[tr])))
    ok = chk["idx_te_same"] and chk["idx_tb_same"] and chk["score_te_maxdiff"] <= TOL and chk["score_tb_maxdiff"] <= TOL and chk["thr_equal"] \
        and chk["basis_rows_eq_ckpt"] and chk["train_patients_eq"] and chk["n_train_eq"] and chk["fold_not_in_train"]
    if not ok:
        raise RuntimeError(f"재현 검증 실패 {tid}: {chk}")
    # 3) 저장 -> 다시 불러와 같은지 확인
    tmp = out.with_name(out.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=False)
    joblib.dump(pipe, tmp / "model.joblib")
    np.savez(tmp / "basis.npz", oof_train_neg_sorted=basis, thr=np.array([thr]))
    pipe2 = joblib.load(tmp / "model.joblib")
    s_re = pipe2.predict_proba(X[te])[:, 1]
    chk["reload_vs_before_maxdiff"] = float(np.max(np.abs(s_re - s_te))) if len(s_te) else 0.0
    chk["reload_vs_ckpt_maxdiff"] = float(np.max(np.abs(s_re - z["s_te"]))) if len(s_te) else 0.0
    if chk["reload_vs_before_maxdiff"] > TOL or chk["reload_vs_ckpt_maxdiff"] > TOL:
        raise RuntimeError(f"저장 전후 불일치 {tid}: {chk}")
    import sklearn
    meta = dict(task_id=tid, set=set_name, model=model, horizon=H, fold=fold, cols=list(cols), params=params, tune_status=info["tune_status"],
                task_hash=ck["hash"], code_version=MN.CODE_VERSION, code_sha=MN.CODE_SHA, data_fingerprint=fp, checkpoint=str(Path(ckpt_json).relative_to(REPO)),
                train_patients=info["train_patients"], n_train=int(tr.sum()), n_train_neg=int(neg.sum()), thr=thr,
                percentile_basis="외부 학습 9명 내부 LOSO OOF 점수 중 학습 음성(y 0) 창, 오름차순. 백분위 = 100 x (기준 점수 중 s 이하 비율). 확률 아님",
                alarm_rule="s >= thr(학습 음성 OOF 90% 분위수, inverted_cdf, v34)", checks=chk, sklearn=sklearn.__version__,
                refit_s=round(t1 - t0, 2), oof_s=round(t2 - t1, 2), n_inner_fit=r["n_fit"], created=time.strftime("%F %T"),
                files={k: file_sha(tmp / k) for k in ("model.joblib", "basis.npz")})
    (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.rename(out)
    log(f"  [OK] {tid}: 점수 차 {chk['score_te_maxdiff']:.1e}, 임계값 같음 {chk['thr_equal']}, 저장 전후 {chk['reload_vs_before_maxdiff']:.1e}, "
        f"{meta['refit_s'] + meta['oof_s']:.1f}초")
    return meta


class Bundle:
    """저장된 묶음 불러오기(검증된 것만). predict(X DataFrame) -> 원점수, pct(s) -> 백분위."""

    def __init__(self, tid):
        d = task_dir(tid)
        self.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        for k, h in self.meta["files"].items():
            if file_sha(d / k) != h:
                raise RuntimeError(f"묶음 파일 해시 불일치 {tid}/{k}")
        self.pipe = joblib.load(d / "model.joblib")
        b = np.load(d / "basis.npz")
        self.basis, self.thr = b["oof_train_neg_sorted"], float(b["thr"][0])

    def predict(self, X):
        return self.pipe.predict_proba(X[self.meta["cols"]])[:, 1]

    def pct(self, s):
        return percentile(self.basis, s)


def available(set_name, model, H, fold):
    tid = MN.task_id("A", H, set_name, model, fold)
    return tid if (task_dir(tid) / "meta.json").exists() else None


def main():
    import registry as RG
    ap = argparse.ArgumentParser(description="웹앱 LOSO 모델 묶음 만들기")
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--set", nargs="+", default=["M0"])
    b.add_argument("--model", nargs="+", default=["lr_fixed"])
    b.add_argument("--h", nargs="+", type=int, default=[30])
    b.add_argument("--patient", default=json.loads((Path(__file__).resolve().parent / "config.json").read_text(encoding="utf-8"))["demo_patient"])
    a = ap.parse_args()
    # 공식 본실험 작업 프로세스와 같은 조건(BLAS 스레드 1개, model_nested 681행 부근). 수렴이 까다로운 LR(M1·M2)은 스레드 수에 따라
    # 점수가 달라져(최대 0.05) 재현 검증(1e-12)을 통과하지 못한다(2026-11-30 W6 빌드에서 확인). 허용 오차는 바꾸지 않는다.
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    D_by, _, sets, fp_by = MN.prepare(["A"], a.h, ["M0", "M1", "M2"])
    _, _, hashes = MN.make_tasks(D_by, sets, fp_by, ["A"], a.h, list(MN.MODELS), None, REPO / "results" / "v2")
    reg = RG.Registry(hashes, MN.outer_folds(D_by[("A", a.h[0])], "A"), ["M0", "M1", "M2"], MN.MODELS, a.h)
    n_ok, fails = 0, []
    for H in a.h:
        for s in a.set:
            for m in a.model:
                cp = reg.checkpoint_path(s, m, H, a.patient)
                if cp is None:
                    print(f"  [-] {MN.task_id('A', H, s, m, a.patient)}: 인정된 checkpoint 없음(학습 미완료)")
                    continue
                try:
                    build(D_by[("A", H)], sets, fp_by[("A", H)], s, m, H, a.patient, cp)
                    n_ok += 1
                except Exception as e:  # noqa: BLE001  실패는 건수·대상 출력(숨기지 않음)
                    fails.append(f"{s}/{m}/H{H}: {e}")
                    print(f"  [!] {fails[-1]}")
    print(f"완료: 성공 {n_ok}, 실패 {len(fails)}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
