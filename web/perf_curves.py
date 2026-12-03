# 웹앱 v2 U3 성능 곡선·혼동 행렬 자료(2026-11-28 CJ 승인, v115). 본실험 checkpoint를 읽기만 한다.
#
# 원칙
# - 평가 행 = 연구 aggregate와 같다: 조합의 10개 외부 LOSO 폴드 평가 점수(idx_te·s_te, 층 B 적용은 idx_tb·s_tb)를 이어 붙인 통합(Pooled) 집단.
#   10개 폴드가 모두 있는 조합만 계산한다(미완료 조합은 값 없음).
# - 통합 AUROC = sklearn roc_auc_score, 통합 AUPRC = average_precision_score(연구 model_baseline.pooled_metrics와 같은 함수).
#   계산 뒤 연구 집계 값(S.auroc·S.auprc)과 같은지 검사 U3에서 대조한다. 곡선 점은 그리기용으로만 줄인다(값 계산에는 쓰지 않음).
# - 혼동 행렬 = 5분 창 단위. 폴드마다 그 폴드 학습 환자에서 정한 기존 임계값(info.thr)을 그대로 쓰고(재최적화 없음),
#   원점수 >= 임계값이면 '임계값 이상'(양성 판정)이다. 연구 특이도(test_spec: 음성 중 원점수 < 임계값 비율)와 같은 규칙이다.
# - 캐시 단위 = 조합(평가 대상별). 키 = 이 파일 해시 + 연구 코드 해시(CODE_SHA) + 자료 지문 + 조합 checkpoint(작업 해시, json·npz sha256).
#   새로 완료된 조합만 계산하고 나머지는 저장본을 다시 쓴다. 저장 위치 = 성능 집계 캐시 폴더의 curves/(연구 산출물 아님).
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

import perf_data as PF

MN = PF.MN
N_DRAW = 400   # 곡선 그리기 점 수 상한(화면용)


def thin(x, y, n=N_DRAW):
    """곡선 점을 n개 이하로 줄인다(처음·끝 점 유지, 그리기 전용). 출력: (x 목록, y 목록)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) > n:
        k = np.unique(np.r_[np.linspace(0, len(x) - 1, n).round().astype(int), len(x) - 1])
        x, y = x[k], y[k]
    return [round(float(v), 6) for v in x], [round(float(v), 6) for v in y]


def confusion(y, s, thr):
    """폴드별 임계값으로 나눈 5분 창 단위 혼동 행렬. y·s·thr = 같은 길이 배열. 출력: dict(TP, FP, TN, FN)."""
    pos = s >= thr
    return dict(tp=int((pos & (y == 1)).sum()), fp=int((pos & (y == 0)).sum()), tn=int((~pos & (y == 0)).sum()), fn=int((~pos & (y == 1)).sum()))


def rates(c):
    """혼동 행렬 -> Accuracy·Precision·Recall·Specificity·F1. 분모가 0이면 None. 출력: dict."""
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    div = lambda a, b: a / b if b else None   # noqa: E731
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    return dict(accuracy=div(tp + tn, tp + fp + tn + fn), precision=prec, recall=rec, specificity=div(tn, tn + fp),
                f1=div(2 * prec * rec, prec + rec) if prec is not None and rec is not None and (prec + rec) else None)


def combo_curves(D, results, tids, ev_set):
    """조합 하나·평가 대상 하나의 통합 곡선과 혼동 행렬. 출력: dict 또는 None(평가 행 없음)."""
    ix, ss, th = [], [], []
    for t in tids:
        r = results[t]
        i_, s_ = (r["idx_te"], r["s_te"]) if ev_set == "main" else (r["idx_tb"], r["s_tb"])
        ix.append(np.asarray(i_))
        ss.append(np.asarray(s_, float))
        th.append(np.full(len(i_), float(r["info"]["thr"])))
    ix = np.concatenate(ix)
    if not len(ix):
        return None
    s, thr = np.concatenate(ss), np.concatenate(th)
    y = D.y.to_numpy()[ix].astype(int)
    prev = float(y.mean())
    out = dict(n=int(len(y)), n_pos=int(y.sum()), n_neg=int((y == 0).sum()), prevalence=prev)
    if y.min() == y.max():
        out.update(auroc=None, auprc=None, roc=None, pr=None)
    else:
        fpr, tpr, _ = roc_curve(y, s)
        pr_p, pr_r, _ = precision_recall_curve(y, s)
        o = np.argsort(pr_r, kind="mergesort")   # 재현율 오름차순(그리기용)
        out.update(auroc=float(roc_auc_score(y, s)), auprc=float(average_precision_score(y, s)),
                   roc=dict(zip(("x", "y"), thin(fpr, tpr))), pr=dict(zip(("x", "y"), thin(pr_r[o], pr_p[o]))))
    c = confusion(y, s, thr)
    out.update(confusion=c, **rates(c), thr_folds=[float(results[t]["info"]["thr"]) for t in tids])
    return out


class Curves:
    """조합별 곡선 캐시(메모리 + 디스크). 성능 집계(Perf)의 등록부·작업 목록을 같이 쓴다."""

    def __init__(self, perf, cache_dir):
        self.perf = perf
        self.dir = Path(cache_dir) / "curves"
        self.version = dict(curve_sha=PF.file_sha(__file__), code_sha=MN.CODE_SHA, fp=perf.version["fp"])
        self.mem = {}
        self.stats = dict(memory=0, disk=0, computed=0, compute_s=0.0)

    def key(self, combo):
        """조합 캐시 키. 출력: 16진 문자열."""
        items = []
        for t in self.perf.by_combo[combo]:
            pj = self.perf.reg.found[t][1]
            items.append((t, self.perf.reg.expected[t], PF.file_sha(pj), PF.file_sha(pj.with_suffix(".npz"))))
        d = dict(v=self.version, combo=list(map(str, combo)), items=items)
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()

    def get(self, combo):
        """완료 조합 하나의 곡선(평가 대상 main·applyB). 출력: (dict, 출처 'memory'|'disk'|'computed')."""
        k = self.key(combo)
        if combo in self.mem and self.mem[combo][0] == k:
            self.stats["memory"] += 1
            return self.mem[combo][1], "memory"
        a, H, st, m = combo
        f = self.dir / f"curve_{a}_H{H}_{st}_{m}_{k[:16]}.pkl"
        if f.exists():
            o = pickle.loads(f.read_bytes())
            if o.get("key") == k:
                self.mem[combo] = (k, o)
                self.stats["disk"] += 1
                return o, "disk"
        t0 = time.perf_counter()
        tids = self.perf.by_combo[combo]
        res = {}
        for t in tids:
            c = MN.load_ckpt(self.perf.reg.found[t][1].parent.parent, t)
            if c is None or c[0] != self.perf.reg.expected[t]:
                raise RuntimeError(f"checkpoint 해시 불일치 또는 없음({t})")
            res[t] = c[1]
        D = self.perf.D_by[(a, H)]
        o = dict(key=k, combo=list(combo), time=time.strftime("%Y-%m-%d %H:%M:%S"),
                 ev={ev: combo_curves(D, res, tids, ev) for ev in ("main", "applyB")})
        o["compute_s"] = round(time.perf_counter() - t0, 2)
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".pkl.tmp")
        tmp.write_bytes(pickle.dumps(o))
        os.replace(tmp, f)
        self.mem[combo] = (k, o)
        self.stats["computed"] += 1
        self.stats["compute_s"] += o["compute_s"]
        return o, "computed"
