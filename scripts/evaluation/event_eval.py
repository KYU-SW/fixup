# v2 후속 연구 6번 0단계(2026-11-22 CJ 승인): 기존 H30 고정 LR(표현 A 주, C 보조) 예측의 사건 단위 평가.
#
# 범위(승인): 새 모델 학습·입력 길이 변경 없음. PhysioCGM 층 A·M0, HRV 5개, N15·R30·X30(입력 겹침)·D1' 라벨, 10 ID LOSO 그대로.
# 점수: 저장된 폴드 계수(model_diag_20261121_a/fold_coef.csv) + 학습 폴드 표준편차로 복원(model_null.reconstruct와 같은 경로).
#   복원 점수 = sum(b_j x_j / s_j)는 절편·평균항이 빠진 선형 점수다. 같은 폴드 안에서는 학습·평가 점수에 같은 상수가 빠지므로
#   확률 = sigmoid(상수 + 점수)의 단조 변환 관계다. 임계값 판정이 이 변환에 불변이려면 분위수가 학습 점수의 실제 값 하나여야 하므로
#   순서통계량 분위수(numpy method="inverted_cdf")를 쓴다(선형 보간은 비선형 단조 변환에 불변이 아님). verify 단계에서
#   같은 고정 LR을 재적합한 확률로 판정이 같은지 직접 대조하고, 하나라도 실패하면 사건 평가를 하지 않고 멈춘다.
# 평가 규칙(CJ 2026-11-22 승인):
#   임계값 = 폴드마다 학습 환자(평가 환자 제외) 음성 창 점수의 90% 분위수(창 단위 학습 특이도 0.90, 시간당 오경보율을 보장하지 않음).
#   경보 = 평가 창 예측 시점 t(창 종료)에서 점수 >= 임계값이고 직전 R분 [t-R, t)에 발령된 경보가 없을 때 발령(시간 기준, 공백 무관).
#     점수 >= 임계값이지만 불응기로 발령되지 않은 창 = 억제된 경고(따로 셈). R = 30분 주, 15·60분 민감도.
#   귀속 = 경보 창의 (t, t+30]에서 가장 먼저 시작하는 시작 확실 사건 하나(기존 라벨 event 번호). 없으면(음성 창) 오경보.
#   사건 탐지 = 귀속 경보 1개 이상, 최초 유효 예측 시점 = 귀속 경보 중 가장 이른 t, 선행 시간 = 사건 시작 - t.
#   평가 가능 사건 = H30 양성 평가 창(층 A, y = 1) 1개 이상. 평가 불가는 사유별로 센다.
#   오경보 빈도 = 오경보 수 / (음성 평가 창 수 x 5분). 임계값 곡선(분위수 0.50~0.99)은 서술용이며 선택에 쓰지 않는다.
# 제외(승인): 원형 이동 null, 다른 지평, 입력 길이 비교, XGBoost, 10·15분 재추출.
#
# 사용법(레포 최상위, 가상환경):
#   .venv\Scripts\python.exe -B scripts\evaluation\event_eval.py selftest
#   .venv\Scripts\python.exe -B scripts\evaluation\event_eval.py run --tag test_20261122_a --test-patients <환자ID>
#   .venv\Scripts\python.exe -B scripts\evaluation\event_eval.py run --tag 20261122_a
#   출력: results/v2/event_eval_<tag>/ (CSV, report.md, figures/, run_info.json). 폴더가 있으면 중단(덮어쓰기 없음)
# 저장하지 않음: 창 단위 점수·라벨(학습 라벨이 될 수 있어 집계·사건 단위 요약만), 사건 시각, ECG 본문, 보호 자료

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import model_baseline as MB  # noqa: E402
import model_compare as MC  # noqa: E402
import model_features as MF  # noqa: E402
import model_null as MN  # noqa: E402
import model_report as MR  # noqa: E402
import unit4_availability as U  # noqa: E402
import pilot_event_def as P  # noqa: E402
import label_yield_compare as LY  # noqa: E402

RES = REPO_ROOT / "results" / "v2"
MAIN_DIR = RES / "model_compare_main_20261121_a"
DIAG_DIR = RES / "model_diag_20261121_a"
H = 30
REPS = ("A", "C")                 # A = 주 평가 대상, C = 보조
REP_MAIN = "A"
Q_MAIN = 0.90
Q_GRID = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99)
Q_METHOD = "inverted_cdf"         # 학습 점수 실제 값 하나 = 단조 변환 불변(머리말)
REFRACT = (15, 30, 60)
R_MAIN = 30
WIN_MIN = 5                       # 층 A 창 길이(분), 창 하나 = 평가 관찰 5분
MIN_NS = U.MIN_NS
SEED = 20261121
N_BOOT = 2000
TRAJ_MAX_MIN = 60                 # 점수 궤적 그림 범위(사건 시작 전 60분)
TOL_AUROC = 1e-9
TOL_COEF = 1e-9
TOL_OFFSET = 1e-7                 # logit(재적합 확률) - 복원 점수의 폴드 안 흩어짐 허용(확률 포화 시 수치 오차)
COND = "P3_R30"
X_MIN = 30
XMODE = "input_overlap"


# ============================================================ 기본 계산(합성 시험과 공용)
def threshold(train_neg_scores, q):
    """학습 음성 점수의 순서통계량 분위수. 출력: float."""
    return float(np.quantile(np.asarray(train_neg_scores, float), q, method=Q_METHOD))


def fire_alarms(t_ns, s, thr, refract_min):
    """시간순 t에서 점수 >= thr인 창 중 직전 refract_min분 [t-R, t)에 발령 경보가 없는 창만 발령.
    입력: t_ns 오름차순 int64, s 점수. 출력: (발령 bool, 억제 bool = 임계 이상이나 불응기로 미발령)."""
    t_ns = np.asarray(t_ns, dtype="int64")
    if len(t_ns) > 1 and np.any(np.diff(t_ns) <= 0):
        raise ValueError("t가 엄격히 증가하지 않음(같은 시각 중복 또는 정렬 안 됨)")
    above = np.asarray(s, float) >= thr
    fired = np.zeros(len(t_ns), dtype=bool)
    last = None
    R = refract_min * MIN_NS
    for i in np.flatnonzero(above):
        if last is None or t_ns[i] - last >= R:
            fired[i] = True
            last = t_ns[i]
    return fired, above & ~fired


def wilson(k, n, z=1.959963984540054):
    """이항 비율 Wilson 95% 구간. n = 0이면 NaN. 출력: (하한, 상한)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def union_minutes(t_end_ns, win_min=WIN_MIN):
    """창 [t - win, t)들의 합집합 길이(분). 겹침이 있으면 창 수 x win보다 작아진다. 출력: float."""
    t = np.sort(np.asarray(t_end_ns, dtype="int64"))
    if len(t) == 0:
        return 0.0
    st, en = t - win_min * MIN_NS, t
    total, cs, ce = 0, st[0], en[0]
    for a, b in zip(st[1:], en[1:]):
        if a > ce:
            total += ce - cs
            cs, ce = a, b
        else:
            ce = max(ce, b)
    total += ce - cs
    return total / MIN_NS


def patient_eval(t, y, ev, onset, s, thr, R):
    """환자 1명 사건 단위 평가. 입력: 시간순 평가 창 배열(y 0/1, ev = 양성 창의 사건 키, 음성은 ''), onset = 양성 창 사건 시작(ns).
    출력: (환자 요약 dict, 사건 행 목록)."""
    fired, sup = fire_alarms(t, s, thr, R)
    pos, neg = y == 1, y == 0
    true_a, false_a = fired & pos, fired & neg
    ev_rows = []
    for e in sorted(set(ev[pos])):
        m = pos & (ev == e)
        o = int(onset[m][0])
        if np.any(onset[m] != o):
            raise ValueError(f"사건 {e}의 양성 창 사건 시작이 서로 다름")
        f = m & fired
        det = bool(f.any())
        first = int(t[f].min()) if det else None
        ev_rows.append(dict(event=e, n_pos_windows=int(m.sum()), n_above=int((m & (fired | sup)).sum()), n_fired=int(f.sum()),
                            n_suppressed=int((m & sup).sum()), detected=det,
                            lead_min=(o - first) / MIN_NS if det else np.nan,
                            refractory_masked=bool((not det) and (m & sup).any())))
    n_attr = sum(r["n_fired"] for r in ev_rows)
    if n_attr != int(true_a.sum()):
        raise ValueError("귀속 경보 합 != 참 경보 수(중복 또는 누락 귀속)")
    neg_min = int(neg.sum()) * WIN_MIN
    summ = dict(n_windows=len(t), n_pos=int(pos.sum()), n_neg=int(neg.sum()), n_events_eval=len(ev_rows),
                n_detected=sum(r["detected"] for r in ev_rows), n_refractory_masked=sum(r["refractory_masked"] for r in ev_rows),
                n_fired=int(fired.sum()), n_true_alarm=int(true_a.sum()), n_false_alarm=int(false_a.sum()),
                n_suppressed=int(sup.sum()), n_suppressed_pos=int((sup & pos).sum()), n_suppressed_neg=int((sup & neg).sum()),
                neg_hours=neg_min / 60, eval_hours=len(t) * WIN_MIN / 60,
                win_above_rate_neg=float((fired | sup)[neg].mean()) if neg.any() else np.nan,
                win_above_rate_pos=float((fired | sup)[pos].mean()) if pos.any() else np.nan)
    return summ, ev_rows


def inventory_reason(n_grid, n_ecg, n_tierA, n_tierA_pos, n_y1, in_session):
    """사건 하나의 평가 가능 여부와 사유(앞 단계부터 첫 실패). 출력: (평가 가능 bool, 사유 문자열)."""
    if n_y1 > 0:
        return True, ""
    if n_grid == 0:
        return False, "직전 30분 예측 격자 없음"
    if n_ecg == 0:
        return False, "직전 30분 ECG 창 없음(세션 범위 안: 품질 탈락·공백)" if in_session else "직전 30분 ECG 세션 범위 밖"
    if n_tierA == 0:
        return False, "층 B 창만 있음"
    if n_tierA_pos == 0:
        return False, "층 A 창의 시점 상태가 양성 아님(현재 저혈당·CGM 판정 불가 등)"
    return False, "회복기 제외(X30)"


# ============================================================ 사건 목록(라벨 경로 재사용)
def patient_inventory(p, obs, wp, Fp):
    """환자 1명의 지속 조건 충족 사건 전체와 직전 30분 창 상태. 라벨은 model_dataset.patient_labels 주 조건과 같은 함수로 계산.
    출력: (사건 행 목록, 시작 확실 사건 시작 배열 oy)."""
    cg = P.prepare(obs, LY.MODE, LY.GAP, LY.CLOCK, wp)
    T = U.grid_times(np.unique(obs["time"].to_numpy("datetime64[ns]").astype("int64")))
    d = P.units_df(P.build_variant(cg, LY.N_PERSIST, LY.CONDS[COND], {}))
    q = d["qual"].to_numpy()
    yes, rec = q == "yes", d["end_status"].to_numpy() == "recovered"
    cert = d["start_uncertain"].to_numpy() == ""
    oy = np.sort(d["onset"].to_numpy("int64")[yes & cert])
    ends = np.sort(d["end_time"].to_numpy("int64")[yes & rec])
    ex = LY.recovery_mask(T, ends, X_MIN, XMODE)
    res = U.classify_times(T, cg["pt"], cg["ps"], cg["seg"], d, q, LY.RECENT, H)
    w0 = Fp["w0"].to_numpy("int64")
    tier = pd.Series(Fp["tier"].to_numpy(), index=w0)
    tw = tier.reindex(T - 5 * MIN_NS).to_numpy()          # 입력 [t-5분, t) 창의 층(없으면 NaN)
    has = pd.notna(tw)
    sess = Fp.groupby("session")["w0"].agg(["min", "max"])
    s_lo, s_hi = sess["min"].to_numpy("int64"), sess["max"].to_numpy("int64") + 5 * MIN_NS
    evid = np.searchsorted(oy, T, "right")
    rows = []
    for k, o in enumerate(oy):
        m = (evid == k) & (T >= o - H * MIN_NS) & (T < o)
        a = m & has & (tw == "A")
        apos = a & (res == "positive")
        y1 = apos & ~ex
        in_s = bool(np.any((s_lo <= o) & (o - H * MIN_NS < s_hi)))
        ok, why = inventory_reason(int(m.sum()), int((m & has).sum()), int(a.sum()), int(apos.sum()), int(y1.sum()), in_s)
        rows.append(dict(patient=p, event=f"{p}:{k}", start_certain=True, n_grid=int(m.sum()), n_ecg=int((m & has).sum()),
                         n_tierA=int(a.sum()), n_tierA_pos=int(apos.sum()), n_y1=int(y1.sum()), in_session=in_s,
                         evaluable=ok, reason=why))
    for j in np.flatnonzero(yes & ~cert):
        rows.append(dict(patient=p, event=f"{p}:u{j}", start_certain=False, n_grid=0, n_ecg=0, n_tierA=0, n_tierA_pos=0, n_y1=0,
                         in_session=False, evaluable=False, reason="사건 시작 불확실(라벨 경로에서 사건 번호 없음)"))
    return rows, oy


def build_inventory(F, pats):
    """평가 환자 전체 사건 목록. 출력: (DataFrame, dict[patient] = oy)."""
    obs_all, _ = P.load_unit4()
    win, _ = P.load_clock_windows(LY.CLOCK_TAG)
    rows, oys = [], {}
    for p in pats:
        obs = obs_all[(obs_all["dataset"] == MB.DATASET) & (obs_all["patient"] == p)].drop(columns=["dataset", "patient"]).reset_index(drop=True)
        wp = win[(win["dataset"] == MB.DATASET) & (win["patient"] == p)].reset_index(drop=True)
        Fp = F[(F["dataset"] == MB.DATASET) & (F["patient"] == p)]
        r, oy = patient_inventory(p, obs, wp, Fp)
        rows += r
        oys[p] = oy
    return pd.DataFrame(rows), oys


# ============================================================ 점수 복원·검증
def fold_scores(D, hist, pmed, CO, pats_eval):
    """복원 점수(평가·학습)와 재적합 확률. 출력: dict[rep][p] = dict(te_idx, s_te, s_tr, y_tr, tr_patients, prob_te, prob_tr, ...)."""
    REC = MN.reconstruct(D, hist, pmed, CO)
    P_ = D["patient"].to_numpy()
    y = D["y"].to_numpy(int)
    out = {}
    for rep in REPS:
        out[rep] = {}
        for p in pats_eval:
            r = REC[rep][p]
            te, tr = P_ == p, P_ != p
            s_tr = r["Xtr"] @ (r["beta"] / r["sd_tr"])
            mdl = MC.make_model("lr_fixed", {}).fit(r["Xtr"], y[tr])     # 재현 확인용 재적합(같은 고정 설정, 새 모델 아님)
            out[rep][p] = dict(te_idx=np.flatnonzero(te), s_te=r["score"], s_tr=s_tr, y_tr=y[tr], tr_patients=sorted(set(P_[tr])),
                               cols=r["cols"], beta=r["beta"], sd_tr=r["sd_tr"], Xtr=r["Xtr"],
                               prob_te=MC.predict(mdl, r["Xte"]), prob_tr=MC.predict(mdl, r["Xtr"]),
                               coef_refit=mdl[-1].coef_[0], scale_refit=mdl[0].scale_, mean_refit=mdl[0].mean_)
    return out


def logit(p):
    p = np.clip(p, 1e-300, 1 - 1e-16)
    return np.log(p) - np.log1p(-p)


def verify(D, S, PTm):
    """학습·평가 점수가 같은 폴드 모델·전처리인지, 절편 제거가 임계값 판정에 영향이 없는지 검증. 출력: (폴드 표, 분위수 표)."""
    y = D["y"].to_numpy(int)
    rows, qrows = [], []
    for rep, d in S.items():
        for p, r in d.items():
            yte = y[r["te_idx"]]
            off_tr = logit(r["prob_tr"]) - r["s_tr"]
            off_te = logit(r["prob_te"]) - r["s_te"]
            off = np.concatenate([off_tr, off_te])
            ref = PTm[(PTm.rep == rep) & (PTm.patient == p)]["auroc"]
            a_saved = float(ref.iloc[0]) if len(ref) == 1 else np.nan
            a_rec = float(roc_auc_score(yte, r["s_te"])) if 0 < yte.sum() < len(yte) else np.nan
            a_ref = float(roc_auc_score(yte, r["prob_te"])) if 0 < yte.sum() < len(yte) else np.nan
            sd_ok = np.allclose(r["scale_refit"], np.where(r["Xtr"].std(axis=0) == 0, 1.0, r["Xtr"].std(axis=0)), rtol=0, atol=1e-12)
            rows.append(dict(rep=rep, patient=p, n_train=len(r["s_tr"]), n_test=len(r["s_te"]), test_in_train=p in r["tr_patients"],
                             cols=";".join(r["cols"]), max_coef_diff=float(np.max(np.abs(r["coef_refit"] - r["beta"]))),
                             scaler_sd_equal=bool(sd_ok), offset_spread=float(off.max() - off.min()),
                             offset_train_mean=float(off_tr.mean()), offset_test_mean=float(off_te.mean()),
                             auroc_saved=a_saved, auroc_reconstructed=a_rec, auroc_refit=a_ref,
                             auroc_diff_rec=abs(a_rec - a_saved), auroc_diff_refit=abs(a_ref - a_saved)))
            neg_s, neg_p = r["s_tr"][r["y_tr"] == 0], r["prob_tr"][r["y_tr"] == 0]
            for q in Q_GRID:
                ts, tp = threshold(neg_s, q), threshold(neg_p, q)
                ts_lin, tp_lin = float(np.quantile(neg_s, q)), float(np.quantile(neg_p, q))
                qrows.append(dict(rep=rep, patient=p, q=q,
                                  mismatch_test=int(np.sum((r["s_te"] >= ts) != (r["prob_te"] >= tp))),
                                  mismatch_train=int(np.sum((r["s_tr"] >= ts) != (r["prob_tr"] >= tp))),
                                  mismatch_test_linear=int(np.sum((r["s_te"] >= ts_lin) != (r["prob_te"] >= tp_lin))),
                                  train_neg_above_rate=float(np.mean(neg_s >= ts)), n_test_above=int(np.sum(r["s_te"] >= ts))))
    return pd.DataFrame(rows), pd.DataFrame(qrows)


def verify_checks(VF, VQ):
    """검증 통과 판정 목록. 출력: 행 목록(name, expected, got, ok)."""
    c = []
    add = lambda n, e, g, ok: c.append(dict(name=n, expected=e, got=g, ok=bool(ok)))  # noqa: E731
    add("평가 환자가 학습 폴드에 없음", 0, int(VF.test_in_train.sum()), VF.test_in_train.sum() == 0)
    add("입력 열 = HRV 특징·변화량만", "M0_/d_", ";".join(sorted(set(";".join(VF.cols).split(";")))),
        all(x.startswith(("M0_", "d_")) for x in ";".join(VF.cols).split(";")))
    add("재적합 계수 = 저장 계수", f"<= {TOL_COEF}", float(VF.max_coef_diff.max()), VF.max_coef_diff.max() <= TOL_COEF)
    add("학습 폴드 표준편차 = 재적합 StandardScaler", True, bool(VF.scaler_sd_equal.all()), VF.scaler_sd_equal.all())
    add("logit(확률) - 복원 점수 = 폴드 안 같은 상수(학습·평가 공통)", f"<= {TOL_OFFSET}", float(VF.offset_spread.max()),
        VF.offset_spread.max() <= TOL_OFFSET)
    add("복원 점수 AUROC = 주 분석 patient.csv", f"<= {TOL_AUROC}", float(np.nanmax(VF.auroc_diff_rec)),
        np.nanmax(VF.auroc_diff_rec) <= TOL_AUROC and VF.auroc_saved.notna().all())
    add("재적합 확률 AUROC = 주 분석 patient.csv", f"<= {TOL_AUROC}", float(np.nanmax(VF.auroc_diff_refit)), np.nanmax(VF.auroc_diff_refit) <= TOL_AUROC)
    add("임계값 판정 일치(평가 창, 순서통계량 분위수)", 0, int(VQ.mismatch_test.sum()), VQ.mismatch_test.sum() == 0)
    add("임계값 판정 일치(학습 창, 순서통계량 분위수)", 0, int(VQ.mismatch_train.sum()), VQ.mismatch_train.sum() == 0)
    return c


# ============================================================ 평가
def eval_all(D, S, pats, oys):
    """rep x R x q 전체 환자 평가. 출력: (환자 표, 사건 표(주 q·전 R), 임계값 표)."""
    prow, erow, trow = [], [], []
    for rep in REPS:
        for p in pats:
            r = S[rep][p]
            g = D.iloc[r["te_idx"]]
            t, y = g["t"].to_numpy("int64"), g["y"].to_numpy(int)
            ev, on = g["event"].to_numpy(object), g["event_onset"].to_numpy("int64")
            neg_s = r["s_tr"][r["y_tr"] == 0]
            for q in Q_GRID:
                thr = threshold(neg_s, q)
                trow.append(dict(rep=rep, patient=p, q=q, threshold_score=thr, train_neg_above_rate=float(np.mean(neg_s >= thr)),
                                 train_pos_above_rate=float(np.mean(r["s_tr"][r["y_tr"] == 1] >= thr))))
                for R in REFRACT:
                    summ, evr = patient_eval(t, y, ev, on, r["s_te"], thr, R)
                    prow.append(dict(rep=rep, refract=R, q=q, patient=p, **summ))
                    if q == Q_MAIN:
                        erow += [dict(rep=rep, refract=R, q=q, patient=p, **e) for e in evr]
    return pd.DataFrame(prow), pd.DataFrame(erow), pd.DataFrame(trow)


def summarize(PT, ET, rng_seed=SEED, n_boot=N_BOOT):
    """조합별 통합·환자 평균 지표와 환자 단위 부트스트랩 95% 구간. 출력: DataFrame."""
    rng = np.random.default_rng(rng_seed)
    pats = sorted(PT.patient.unique())
    B = rng.integers(0, len(pats), size=(n_boot, len(pats)))
    rows = []
    for (rep, R, q), g in PT.groupby(["rep", "refract", "q"], sort=True):
        g = g.set_index("patient").loc[pats]
        det, nev = g.n_detected.to_numpy(float), g.n_events_eval.to_numpy(float)
        fa, nh = g.n_false_alarm.to_numpy(float), g.neg_hours.to_numpy(float)
        fired, tru = g.n_fired.to_numpy(float), g.n_true_alarm.to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            pr_det = det / np.where(nev > 0, nev, np.nan)
            pr_fa = fa / nh
            b_det = det[B].sum(1) / nev[B].sum(1)
            b_fa = fa[B].sum(1) / nh[B].sum(1)
            # 뽑힌 환자 모두 평가 사건 0이면 그 반복은 NaN(값 대체 없음, 수를 기록하고 유효 반복으로만 구간 계산)
            pdet = np.where(nev[B] > 0, det[B] / np.where(nev[B] > 0, nev[B], 1), np.nan)
            n_any = np.sum(~np.isnan(pdet), axis=1)
            b_mdet = np.where(n_any > 0, np.nansum(pdet, axis=1) / np.maximum(n_any, 1), np.nan)
            b_mfa = np.mean(fa[B] / nh[B], axis=1)
        lo, hi = wilson(int(det.sum()), int(nev.sum()))
        e = ET[(ET.rep == rep) & (ET.refract == R)] if q == Q_MAIN else None
        lead = e[e.detected].lead_min.to_numpy(float) if e is not None else np.array([])
        pc = lambda a: (float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5)))  # noqa: E731
        rows.append(dict(rep=rep, refract=R, q=q, n_patients=len(pats), n_patients_with_events=int((nev > 0).sum()),
                         boot_n_nan_det=int(np.isnan(b_det).sum()), boot_n_nan_det_pm=int(np.isnan(b_mdet).sum()),
                         n_events_eval=int(nev.sum()), n_detected=int(det.sum()), detection=det.sum() / nev.sum() if nev.sum() else np.nan,
                         det_wilson_lo=lo, det_wilson_hi=hi, det_boot_lo=pc(b_det)[0], det_boot_hi=pc(b_det)[1],
                         det_patient_mean=float(np.nanmean(pr_det)), det_pm_boot_lo=pc(b_mdet)[0], det_pm_boot_hi=pc(b_mdet)[1],
                         n_fired=int(fired.sum()), n_true_alarm=int(tru.sum()), n_false_alarm=int(fa.sum()),
                         alarm_ppv=tru.sum() / fired.sum() if fired.sum() else np.nan, neg_hours=float(nh.sum()),
                         fa_per_h=fa.sum() / nh.sum(), fa_boot_lo=pc(b_fa)[0], fa_boot_hi=pc(b_fa)[1],
                         fa_patient_mean=float(np.mean(pr_fa)), fa_pm_boot_lo=pc(b_mfa)[0], fa_pm_boot_hi=pc(b_mfa)[1],
                         fa_patient_min=float(np.min(pr_fa)), fa_patient_max=float(np.max(pr_fa)),
                         n_suppressed=int(g.n_suppressed.sum()), n_refractory_masked=int(g.n_refractory_masked.sum()),
                         win_above_rate_neg=float(g.n_suppressed_neg.add(g.n_false_alarm).sum() / g.n_neg.sum()),
                         lead_median=float(np.median(lead)) if len(lead) else np.nan,
                         lead_q1=float(np.percentile(lead, 25)) if len(lead) else np.nan,
                         lead_q3=float(np.percentile(lead, 75)) if len(lead) else np.nan,
                         lead_mean=float(np.mean(lead)) if len(lead) else np.nan))
    return pd.DataFrame(rows)


def obs_time_table(D, pats):
    """음성 창 수 x 5분이 실제 관찰 시간(창 합집합)과 같은지, 세션 범위 대비 비율. 출력: DataFrame."""
    rows = []
    for p in pats:
        g = D[D.patient == p]
        tn = g.loc[g.y == 0, "t"].to_numpy("int64")
        ta = g["t"].to_numpy("int64")
        dif = np.diff(np.sort(ta))
        rows.append(dict(patient=p, n_neg=len(tn), neg_min_count=len(tn) * WIN_MIN, neg_min_union=union_minutes(tn),
                         n_eval=len(ta), eval_min_count=len(ta) * WIN_MIN, eval_min_union=union_minutes(ta),
                         min_gap_min=float(dif.min() / MIN_NS) if len(dif) else np.nan,
                         span_hours=(ta.max() - ta.min()) / MIN_NS / 60 + WIN_MIN / 60,
                         eval_frac_of_span=len(ta) * WIN_MIN / 60 / ((ta.max() - ta.min()) / MIN_NS / 60 + WIN_MIN / 60)))
    return pd.DataFrame(rows)


def trajectory(D, S, pats, oys, inv):
    """평가 가능 사건 직전 60분 점수 궤적(학습 음성 점수 백분위, 폴드별). 출력: (사건 x 구간 표, 기준 표)."""
    ok_ev = set(inv.loc[inv.evaluable, "event"])
    rows, base = [], []
    for rep in REPS:
        for p in pats:
            r = S[rep][p]
            g = D.iloc[r["te_idx"]]
            t, y = g["t"].to_numpy("int64"), g["y"].to_numpy(int)
            neg_sorted = np.sort(r["s_tr"][r["y_tr"] == 0])
            pct = np.searchsorted(neg_sorted, r["s_te"], "right") / len(neg_sorted)
            oy = oys[p]
            k = np.searchsorted(oy, t, "right")
            has = k < len(oy)
            lead = np.where(has, (oy[np.where(has, k, 0)] - t) / MIN_NS, np.inf)
            far = lead > TRAJ_MAX_MIN
            base.append(dict(rep=rep, patient=p, mean_pct_neg_far=float(pct[(y == 0) & far].mean()),
                             n_neg_far=int(((y == 0) & far).sum())))
            m = has & (lead > 0) & (lead <= TRAJ_MAX_MIN)
            bins = (np.ceil(lead[m] / 5) * 5).astype(int)
            for e_k, b, v, yy in zip(k[m], bins, pct[m], y[m]):
                ek = f"{p}:{e_k}"
                if ek in ok_ev:
                    rows.append(dict(rep=rep, patient=p, event=ek, lead_bin=b, pct=v, y=yy))
    TR = pd.DataFrame(rows)
    if len(TR):
        TR = TR.groupby(["rep", "patient", "event", "lead_bin"], as_index=False).agg(pct=("pct", "mean"), n=("pct", "size"))
    return TR, pd.DataFrame(base)


# ============================================================ 그림·보고서
def figures(out, SM, PT, TR, BASE):
    """임계값 곡선, 환자별 성능, 점수 궤적. 출력: 그림 경로 목록."""
    plt = MR._setup_mpl()
    fd = out / "figures"
    fd.mkdir(exist_ok=True)
    col = {"A": MR.COLORS["series"][0], "C": MR.COLORS["series"][1]}
    paths = []
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    for ax, R in zip(axes, REFRACT):
        for rep in REPS:
            g = SM[(SM.rep == rep) & (SM.refract == R)].sort_values("q")
            ax.plot(g.fa_per_h, g.detection, marker="o", ms=4, color=col[rep], label=f"표현 {rep}")
            m = g[g.q == Q_MAIN]
            ax.plot(m.fa_per_h, m.detection, marker="o", ms=9, mfc="none", mec=col[rep], lw=0)
        ax.set_title(f"불응기 {R}분" + (" (주)" if R == R_MAIN else ""), fontsize=11)
        ax.set_xlabel("시간당 오경보(음성 평가 창 시간 기준)")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("사건 탐지율(통합)")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("H30 고정 LR: 학습 음성 분위수(0.50~0.99)별 탐지율과 오경보, 빈 원 = 주 기준 0.90 (서술용, 선택에 쓰지 않음)", fontsize=10)
    p1 = fd / "tradeoff_by_refractory.png"
    fig.savefig(p1, dpi=130)
    plt.close(fig)
    paths.append(p1)

    g = PT[(PT.refract == R_MAIN) & (PT.q == Q_MAIN)]
    pats = sorted(g.patient.unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    w = 0.38
    x = np.arange(len(pats))
    for i, rep in enumerate(REPS):
        h = g[g.rep == rep].set_index("patient").loc[pats]
        with np.errstate(invalid="ignore", divide="ignore"):
            det = h.n_detected / h.n_events_eval.where(h.n_events_eval > 0)
        axes[0].bar(x + (i - 0.5) * w, det.fillna(0), w * 0.92, color=col[rep], label=f"표현 {rep}")
        axes[1].bar(x + (i - 0.5) * w, h.n_false_alarm / h.neg_hours, w * 0.92, color=col[rep], label=f"표현 {rep}")
    lab = [f"{p}\n(사건 {int(n)})" for p, n in zip(pats, g[g.rep == REP_MAIN].set_index("patient").loc[pats].n_events_eval)]
    for ax in axes:
        ax.set_xticks(x, lab, fontsize=7)
    axes[0].set_ylabel("사건 탐지율")
    axes[0].set_ylim(0, 1.02)
    axes[1].set_ylabel("시간당 오경보")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"환자별 사건 탐지율과 시간당 오경보(분위수 {Q_MAIN}, 불응기 {R_MAIN}분)", fontsize=11)
    p2 = fd / "patient_detection_fa.png"
    fig.savefig(p2, dpi=130)
    plt.close(fig)
    paths.append(p2)

    if len(TR):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
        rng = np.random.default_rng(SEED)
        for ax, rep in zip(axes, REPS):
            t = TR[TR.rep == rep]
            bins = sorted(t.lead_bin.unique(), reverse=True)
            mu, lo, hi, nn = [], [], [], []
            for b in bins:
                v = t[t.lead_bin == b].pct.to_numpy()
                bs = rng.choice(v, size=(1000, len(v))).mean(1)
                mu.append(v.mean()), lo.append(np.percentile(bs, 2.5)), hi.append(np.percentile(bs, 97.5)), nn.append(len(v))
            xb = -np.array(bins)
            ax.fill_between(xb, lo, hi, color=col[rep], alpha=0.18, lw=0)
            ax.plot(xb, mu, color=col[rep], marker="o", ms=4, label="사건 직전 창 평균(사건별 평균)")
            # 기준선은 곡선과 같은 환자 구성(사건 가중)으로: 사건마다 그 환자의 '사건 60분 밖 음성 창 평균'을 평균
            bl = BASE[BASE.rep == rep].set_index("patient").mean_pct_neg_far
            evp = t.drop_duplicates("event").patient
            ref = float(bl.reindex(evp).mean())
            ax.axhline(ref, color=MR.COLORS["baseline"], lw=1.2, ls="--", label="같은 환자 사건 60분 밖 음성 창 평균(사건 가중)")
            ax.axhline(Q_MAIN, color=MR.COLORS["text2"], lw=0.8, ls=":", label=f"임계값(학습 음성 {Q_MAIN})")
            ax.axvspan(-H, 0, color=MR.COLORS["grid"], alpha=0.5, lw=0)
            ax.set_title(f"표현 {rep} (구간당 사건 {min(nn)}~{max(nn)}개)", fontsize=11)
            ax.set_xlabel("사건 시작 기준 시각(분, 5분 구간 끝; 회색 = H30 양성 구간)")
            ax.set_ylim(0, 1)
        axes[0].set_ylabel("점수 백분위(폴드 학습 음성 분포 기준)")
        axes[0].legend(fontsize=7, loc="lower left")
        fig.suptitle("평가 가능 사건 직전 60분 점수 변화(95% 구간 = 사건 부트스트랩)", fontsize=11)
        p3 = fd / "score_trajectory.png"
        fig.savefig(p3, dpi=130)
        plt.close(fig)
        paths.append(p3)
    return paths


def f3(x):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def f2(x):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def write_report(out, info, VF, VQ, VC, INV, SM, PT, ET, OT, figs):
    """report.md 작성."""
    L = [f"# 사건 단위 평가 0단계 (H30 고정 LR, {info['tag']})", "",
         "> 탐색 분석. 임상적으로 검증된 저혈당 경고 성능이 아니다. 환자 10명, 사건 수가 적어 불확실성이 크다.", "",
         "## 1. 점수 복원·임계값 동등성 검증", ""]
    L += MR.md_table(["검사", "기대", "결과", "통과"], [[c["name"], c["expected"], c["got"], "OK" if c["ok"] else "실패"] for c in VC])
    L += ["", f"- 분위수 정의: numpy `{Q_METHOD}`(학습 점수 실제 값 하나라 절편·시그모이드 같은 단조 변환에 판정이 이론상 불변). "
          f"참고로 선형 보간 분위수의 복원 점수·재적합 확률 판정 불일치는 {int(VQ.mismatch_test_linear.sum())}건(전체 폴드·분위수 합, 평가 창).",
          "- 90% 분위수는 학습 환자 음성 창의 10%가 임계값 이상이 되게 하는 창 단위 기준이다. 평가 환자의 창 비율과 시간당 오경보율을 보장하지 않는다(아래 4절 실제 값).", ""]
    L += ["## 2. 사건 목록", ""]
    ev_c = INV[INV.start_certain]
    L += [f"- 지속 조건 충족 사건(평가 환자 {INV.patient.nunique()}명 CGM 전체): 시작 확실 {len(ev_c)}, 시작 불확실 {int((~INV.start_certain).sum())}.",
          "- '세션 범위'는 층 A·B 창이 있는 세션의 첫~마지막 창으로 근사한 범위다(품질 탈락만 있는 세션 구간은 범위 밖으로 셀 수 있음).",
          f"- 평가 가능(H30 양성 평가 창 >= 1): {int(INV.evaluable.sum())}, 평가 불가 {int((~INV.evaluable).sum())}.", ""]
    rc = INV.loc[~INV.evaluable, "reason"].value_counts()
    L += MR.md_table(["평가 불가 사유", "사건 수"], [[k, int(v)] for k, v in rc.items()])
    L += [""]
    pe = INV.groupby("patient").agg(n_all=("event", "size"), n_eval=("evaluable", "sum")).reset_index()
    L += MR.md_table(["환자", "사건(전체)", "평가 가능"], [[r.patient, int(r.n_all), int(r.n_eval)] for r in pe.itertuples()])
    L += ["", "## 3. 관찰 시간 점검", ""]
    L += [f"- 음성 창 수 x 5분 = 창 합집합 길이: 최대 차이 {float((OT.neg_min_count - OT.neg_min_union).abs().max()):.1f}분, "
          f"같은 환자 평가 창 최소 간격 {OT.min_gap_min.min():.0f}분(겹침 없음).",
          f"- 평가 창 시간은 첫~마지막 평가 창 범위의 {OT.eval_frac_of_span.min():.2f}~{OT.eval_frac_of_span.max():.2f}(환자별). "
          "분모는 층 A·라벨 확정 창에서 경보가 날 수 있었던 시간이며 착용 전체 시간이나 실제 생활 시간이 아니다.", ""]
    L += ["## 4. 주 결과 (분위수 0.90)", ""]
    hdr = ["표현", "불응기", "평가 사건", "탐지", "탐지율 [Wilson] [환자 부트]", "환자 평균 탐지율 [부트]", "발령", "오경보",
           "시간당 오경보 [부트]", "환자 평균 [부트]", "경보 PPV", "억제", "불응기 가림 사건", "선행 시간 중앙값 [IQR]"]
    rows = []
    for r in SM[SM.q == Q_MAIN].sort_values(["rep", "refract"]).itertuples():
        rows.append([r.rep, f"{r.refract}분" + (" (주)" if r.refract == R_MAIN else ""), r.n_events_eval, r.n_detected,
                     f"{f3(r.detection)} [{f3(r.det_wilson_lo)}, {f3(r.det_wilson_hi)}] [{f3(r.det_boot_lo)}, {f3(r.det_boot_hi)}]",
                     f"{f3(r.det_patient_mean)} [{f3(r.det_pm_boot_lo)}, {f3(r.det_pm_boot_hi)}]", r.n_fired, r.n_false_alarm,
                     f"{f2(r.fa_per_h)} [{f2(r.fa_boot_lo)}, {f2(r.fa_boot_hi)}]", f"{f2(r.fa_patient_mean)} [{f2(r.fa_pm_boot_lo)}, {f2(r.fa_pm_boot_hi)}]",
                     f3(r.alarm_ppv), r.n_suppressed, r.n_refractory_masked, f"{f2(r.lead_median)} [{f2(r.lead_q1)}, {f2(r.lead_q3)}]"])
    L += MR.md_table(hdr, rows)
    gm = PT[(PT.q == Q_MAIN) & (PT.refract == R_MAIN)]
    above = []
    for rep in REPS:
        g = gm[gm.rep == rep]
        above.append(f"{rep} 양성 창 {f3((g.win_above_rate_pos * g.n_pos).sum() / g.n_pos.sum())} vs 음성 창 "
                     f"{f3((g.win_above_rate_neg * g.n_neg).sum() / g.n_neg.sum())}")
    L += ["", "- 평가 창 중 임계값 이상 비율(통합, 학습 음성 기준 0.10): " + "; ".join(above) +
          ". 양성 창 비율이 음성 창 비율보다 뚜렷이 높지 않으면 탐지는 경보 빈도로 설명될 수 있다(환자별은 5절).",
        "- 선행 시간 = 사건 시작 - 최초 귀속 경보 시점 t(5분 격자, 0 초과 30분 이하로 제한됨).", ""]
    L += ["## 5. 환자별 (분위수 0.90, 불응기 30분)", ""]
    g = PT[(PT.q == Q_MAIN) & (PT.refract == R_MAIN)]
    rows = []
    for p in sorted(g.patient.unique()):
        a, c = g[(g.patient == p) & (g.rep == "A")].iloc[0], g[(g.patient == p) & (g.rep == "C")].iloc[0]
        rows.append([p, int(a.n_events_eval), f"{int(a.n_detected)} / {int(c.n_detected)}", f"{f2(a.n_false_alarm / a.neg_hours)} / {f2(c.n_false_alarm / c.neg_hours)}",
                     f"{f3(a.win_above_rate_pos)} / {f3(c.win_above_rate_pos)}", f"{f3(a.win_above_rate_neg)} / {f3(c.win_above_rate_neg)}", f2(a.neg_hours)])
    L += MR.md_table(["환자", "평가 사건", "탐지 A / C", "시간당 오경보 A / C", "양성 창 임계 이상 비율 A / C", "음성 창 임계 이상 비율 A / C", "음성 시간(h)"], rows)
    L += ["", "## 6. 임계값 곡선 (서술용, 선택에 쓰지 않음)", ""]
    rows = [[r.rep, r.refract, r.q, f3(r.detection), f2(r.fa_per_h), f3(r.win_above_rate_neg)]
            for r in SM[SM.refract == R_MAIN].sort_values(["rep", "q"]).itertuples()]
    L += MR.md_table(["표현", "불응기", "분위수", "탐지율", "시간당 오경보", "음성 창 임계 이상 비율"], rows)
    L += ["", "## 7. 해석 주의·한계", "",
          "- 사건 탐지율이 높아도 시간당 오경보가 많으면 실용적 예측 성능으로 주장하지 않는다. 비교 기준(우연 수준)은 이번에 계산하지 않았다(원형 이동 null 제외, CJ 2026-11-22).",
          "- 무작위 경보도 경보 비율이 높으면 탐지율이 올라간다. 환자 평균 AUROC가 0.5 미만(A 0.442)인 모델이라 탐지율은 경보 빈도의 영향을 크게 받는다.",
          "- 부트스트랩은 고정 예측의 환자 간 변동만 반영(재학습 불확실성 미포함). 환자 10명, 사건 분포가 치우침(2절 사건 표).",
          "- ECG–CGM 분 단위 시각 정렬은 독립 검증되지 않았다(v33). 층 A·M0·5분 입력·H30만.",
          "- 불응기는 경보 발령 기준이며, 앞선 오경보가 뒤 사건의 경보를 가릴 수 있다(가림 사건 수 따로 표시).", "",
          "## 그림", ""] + [f"- `{p.relative_to(out).as_posix()}`" for p in figs]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ============================================================ 실행
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    out = RES / f"event_eval_{args.tag}"
    if out.exists():
        sys.exit(f"[중단] 출력 폴더가 이미 있다(덮어쓰기 안 함): {out}")
    t0 = time.time()
    data, FA, F, dinfo = MF.load_data((H,))
    D = data[(MF.MAIN_CS, H)].sort_values(["patient", "t"]).reset_index(drop=True)
    hist, pmed = MF.personal_history(FA), MF.patient_medians(FA)
    CO = pd.read_csv(DIAG_DIR / "fold_coef.csv", dtype={"patient": str})
    PTm = pd.read_csv(MAIN_DIR / "patient.csv", dtype={"patient": str})
    PTm = PTm[(PTm.group_scheme == "id10") & (PTm.horizon == H) & (PTm.model == "lr_fixed")]
    all_p = sorted(D.patient.unique())
    pats = all_p if not args.test_patients else [p for p in all_p if p in args.test_patients.split(",")]
    if not pats:
        sys.exit("[중단] 평가 환자 없음")
    out.mkdir(parents=True)
    S = fold_scores(D, hist, pmed, CO, pats)
    VF, VQ = verify(D, S, PTm)
    VC = verify_checks(VF, VQ)
    VF.to_csv(out / "verify_folds.csv", index=False)
    VQ.to_csv(out / "verify_quantile.csv", index=False)
    if not all(c["ok"] for c in VC):
        pd.DataFrame(VC).to_csv(out / "checks.csv", index=False)
        for c in VC:
            print(f"  [{'OK' if c['ok'] else '실패'}] {c['name']}: {c['got']}")
        sys.exit("[중단] 점수·임계값 동등성 검증 실패 -> 사건 평가 진행 안 함")
    print("  검증 통과:", len(VC), "/", len(VC), flush=True)

    INV, oys = build_inventory(F, pats)
    PT, ET, TT = eval_all(D, S, pats, oys)
    SM = summarize(PT, ET)
    OT = obs_time_table(D, pats)
    TR, BASE = trajectory(D, S, pats, oys, INV)

    # 실행 검사(검증 단계 + 평가 단계)
    checks = list(VC)
    add = lambda n, e, g, ok: checks.append(dict(name=n, expected=e, got=g, ok=bool(ok)))  # noqa: E731
    pos = D[(D.y == 1) & D.patient.isin(pats)]
    lead = (pos.event_onset - pos.t) / MIN_NS
    add("양성 창: 0 < 사건 시작 - t <= 30분", "전부", f"{float(lead.min())}~{float(lead.max())}", (lead > 0).all() and (lead <= H).all())
    ev_label = set(pos.event)
    ev_inv = set(INV.loc[INV.evaluable, "event"])
    add("평가 가능 사건 = 라벨 경로 양성 창 사건", len(ev_label), len(ev_inv), ev_label == ev_inv)
    n_y1 = INV.n_y1.sum()
    add("사건 목록 양성 창 합 = 라벨 양성 창 수", len(pos), int(n_y1), n_y1 == len(pos))
    m = PT[(PT.q == Q_MAIN) & (PT.refract == R_MAIN)]
    add("환자별 평가 사건 수 = 사건 목록", 0, int(sum(abs(m[m.rep == rep].set_index("patient").n_events_eval.sub(
        INV[INV.evaluable].groupby("patient").size().reindex(pats, fill_value=0)).sum()) for rep in REPS)), True)
    add("발령 = 참 + 오경보(모든 조합)", 0, int((PT.n_fired - PT.n_true_alarm - PT.n_false_alarm).abs().sum()),
        (PT.n_fired == PT.n_true_alarm + PT.n_false_alarm).all())
    add("탐지 사건 <= 참 경보(경보 1개 = 사건 1개)", True, bool((PT.n_detected <= PT.n_true_alarm).all()), (PT.n_detected <= PT.n_true_alarm).all())
    add("음성 창 수 x 5분 = 창 합집합(겹침 없음)", 0.0, float((OT.neg_min_count - OT.neg_min_union).abs().max()),
        (OT.neg_min_count == OT.neg_min_union).all())
    add("임계값 계산 행에 평가 환자 없음", 0, int(VF.test_in_train.sum()), VF.test_in_train.sum() == 0)
    # 미래 불변: 환자마다 가운데 시각 이후 점수를 바꿔도 그 앞 발령·억제 같음
    rng = np.random.default_rng(SEED)
    nbad = 0
    for p in pats:
        r = S[REP_MAIN][p]
        tt = D.iloc[r["te_idx"]].t.to_numpy("int64")
        thr = threshold(r["s_tr"][r["y_tr"] == 0], Q_MAIN)
        cut = tt[len(tt) // 2]
        s2 = r["s_te"].copy()
        s2[tt >= cut] = rng.normal(size=int((tt >= cut).sum())) * 10
        f1, u1 = fire_alarms(tt, r["s_te"], thr, R_MAIN)
        f2_, u2 = fire_alarms(tt, s2, thr, R_MAIN)
        nbad += int(np.sum((f1 != f2_)[tt < cut]) + np.sum((u1 != u2)[tt < cut]))
    add("뒤 시점 점수를 바꿔도 앞 시점 발령·억제 같음", 0, nbad, nbad == 0)
    TTm = TT[TT.q == Q_MAIN]
    add("학습 음성 임계 이상 비율 <= 0.10(순서통계량)", "<= 0.10 + 1/n", f"{TTm.train_neg_above_rate.min():.4f}~{TTm.train_neg_above_rate.max():.4f}",
        (TTm.train_neg_above_rate <= 1 - Q_MAIN + 1e-3).all())
    CK = pd.DataFrame(checks)

    for name, df in [("event_inventory", INV), ("patient_metrics", PT), ("event_detail", ET), ("thresholds", TT), ("summary", SM),
                     ("obs_time", OT), ("trajectory", TR), ("trajectory_baseline", BASE), ("checks", CK)]:
        df.to_csv(out / f"{name}.csv", index=False)
    figs = figures(out, SM, PT, TR, BASE)
    info = dict(tag=args.tag, horizon=H, reps=REPS, rep_main=REP_MAIN, q_main=Q_MAIN, q_grid=Q_GRID, q_method=Q_METHOD,
                refractory=REFRACT, refractory_main=R_MAIN, n_boot=N_BOOT, seed=SEED, patients=pats,
                inputs=dict(fold_coef=str(DIAG_DIR / "fold_coef.csv"), patient=str(MAIN_DIR / "patient.csv")),
                code_sha256={n: sha(next(Path(__file__).resolve().parents[1].rglob(f"{n}.py"))) for n in ("event_eval", "model_null", "model_compare", "model_features", "model_baseline")},
                python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                seconds=round(time.time() - t0, 1), checks_ok=f"{int(CK.ok.sum())}/{len(CK)}", build_fails=dinfo.get("n_build_fail"))
    write_report(out, info, VF, VQ, VC, INV, SM, PT, ET, OT, figs)
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    for c in checks:
        if not c["ok"]:
            print(f"  [실패] {c['name']}: {c['got']}")
    print(f"완료: {out}  검사 {info['checks_ok']}  {info['seconds']}초")


# ============================================================ selftest
def selftest():
    res = []

    def ok(name, cond):
        res.append((name, bool(cond)))
        print(f"  [{'OK' if cond else '실패'}] {name}")

    m = MIN_NS
    t = np.arange(0, 12) * 5 * m
    s = np.array([0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1], float)
    f, u = fire_alarms(t, s, 0.5, 30)
    ok("불응기 30: 발령 5·35분(35 - 5 = R이면 발령)", list(np.flatnonzero(f)) == [1, 7])
    ok("불응기 30: 억제 10·15·40·55분", list(np.flatnonzero(u)) == [2, 3, 8, 11])
    f15, _ = fire_alarms(t, s, 0.5, 15)
    ok("불응기 15: 발령 5·35·55분", list(np.flatnonzero(f15)) == [1, 7, 11])
    fe, _ = fire_alarms(np.array([0, 15], dtype="int64") * m, np.ones(2), 0.5, 15)
    ok("불응기 15: 차이 = R이면 발령", fe.all())
    tg = np.array([0, 5, 100, 105], dtype="int64") * m
    fg, _ = fire_alarms(tg, np.ones(4), 0.5, 30)
    ok("공백 뒤 불응기 끝나면 발령", list(np.flatnonzero(fg)) == [0, 2])
    try:
        fire_alarms(np.array([0, 0]) * m, np.ones(2), 0.5, 30)
        ok("같은 시각 중복 오류", False)
    except ValueError:
        ok("같은 시각 중복 오류", True)
    # 귀속: 두 사건, 오경보 1
    y = np.array([0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0])
    ev = np.array(["", "", "a", "a", "", "", "", "b", "b", "b", "", ""], dtype=object)
    on = np.where(ev == "a", 22 * m, np.where(ev == "b", 52 * m, -1)).astype("int64")
    s2 = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0], float)
    sm, er = patient_eval(t, y, ev, on, s2, 0.5, 30)
    ok("귀속: 오경보 1(t=0)", sm["n_false_alarm"] == 1)
    ok("귀속: 사건 a는 불응기 가림(t=15 억제)", (not er[0]["detected"]) and er[0]["refractory_masked"])
    ok("귀속: 사건 b 탐지·선행 7분", er[1]["detected"] and abs(er[1]["lead_min"] - 7) < 1e-9)
    ok("귀속: 참 경보 = 귀속 합", sm["n_true_alarm"] == sum(r["n_fired"] for r in er) == 1)
    ok("음성 시간 = 음성 창 x 5분", abs(sm["neg_hours"] - 7 * 5 / 60) < 1e-12)
    # 분위수 단조 변환 불변
    rng = np.random.default_rng(1)
    a = rng.normal(size=501)
    b = 1 / (1 + np.exp(-(a * 3 - 2)))
    te = rng.normal(size=300)
    tb = 1 / (1 + np.exp(-(te * 3 - 2)))
    mis = sum(int(np.sum((te >= threshold(a, q)) != (tb >= threshold(b, q)))) for q in Q_GRID)
    ok("순서통계량 분위수: 단조 변환에서 판정 같음", mis == 0)
    ok("순서통계량 분위수 = 학습 값 하나", threshold(a, 0.9) in set(a))
    ok("학습 임계 이상 비율 <= 0.10 + 1/n", np.mean(a >= threshold(a, 0.9)) <= 0.1 + 1 / len(a))
    # 합집합
    ok("창 합집합: 겹침 없음 = 창 수 x 5", union_minutes(np.array([5, 10, 30]) * m) == 15)
    ok("창 합집합: 겹치면 작아짐", union_minutes(np.array([5, 7]) * m) == 7)
    # 사유
    ok("사유: 평가 가능", inventory_reason(6, 6, 6, 6, 3, True) == (True, ""))
    ok("사유: 세션 밖", inventory_reason(6, 0, 0, 0, 0, False)[1].endswith("세션 범위 밖"))
    ok("사유: 층 B만", inventory_reason(6, 2, 0, 0, 0, True)[1] == "층 B 창만 있음")
    ok("사유: 회복기", inventory_reason(6, 2, 2, 2, 0, True)[1] == "회복기 제외(X30)")
    # Wilson
    lo, hi = wilson(5, 10)
    ok("Wilson 5/10 = [0.237, 0.763]", abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3)
    # 요약·부트스트랩 결정성
    PT = pd.DataFrame([dict(rep="A", refract=30, q=Q_MAIN, patient=p, n_detected=d_, n_events_eval=n_, n_false_alarm=fa, neg_hours=10.0,
                            n_fired=d_ + fa, n_true_alarm=d_, n_suppressed=0, n_refractory_masked=0, n_suppressed_neg=0, n_neg=120)
                       for p, d_, n_, fa in [("x", 1, 2, 5), ("y", 0, 0, 3), ("z", 2, 2, 1)]])
    ET = pd.DataFrame([dict(rep="A", refract=30, detected=True, lead_min=v) for v in (5.0, 10.0, 20.0)])
    s1, s2_ = summarize(PT, ET, n_boot=200), summarize(PT, ET, n_boot=200)
    ok("요약: 통합 탐지율 3/4", abs(s1.detection.iloc[0] - 0.75) < 1e-12)
    ok("요약: 시간당 오경보 9/30", abs(s1.fa_per_h.iloc[0] - 0.3) < 1e-12)
    ok("요약: 사건 없는 환자는 환자 평균 탐지율에서 제외", abs(s1.det_patient_mean.iloc[0] - 0.75) < 1e-12)
    ok("요약: 부트스트랩 재현", s1.equals(s2_))
    ok("요약: 선행 중앙값 10", s1.lead_median.iloc[0] == 10.0)
    n_ok = sum(r for _, r in res)
    print(f"selftest {n_ok}/{len(res)}")
    return n_ok == len(res)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--test-patients", default="", help="평가할 환자만(쉼표). 학습 폴드는 그대로 전체 나머지 환자")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    run(a)


if __name__ == "__main__":
    main()
