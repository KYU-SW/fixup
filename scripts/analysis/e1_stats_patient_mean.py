# E1 통계(탐색적): PhysioCGM 환자별 평균 차이와 환자 단위 t 신뢰구간, D1NAMO 기술 보고
#
# 기준: docs/design-notes.md 결정 기록 2026-11-16 "E1 통계 분석 변경(환자별 평균 + t CI, 탐색적)".
#   원래 계획(REML + 환자 단위 CR2 + Satterthwaite)은 R 실행이 Windows 애플리케이션 제어 정책으로 차단돼 수행하지 못했다.
#   이 분석은 그 혼합모형의 간편 보정이 아니라 추정량·가중·가정이 다른 탐색적 분석이다.
#   대상·매칭·HR·결측 규칙은 기존(e1_hr.py 산출, 결정 기록 2026-11-15)을 그대로 쓴다. 재매칭·HR 재산출 없음.
#
# 계산(주 조건 30분·정상 범위 main·활동량 0.05·HR 단계):
#   1) 에피소드 구간 HR = 유효 5분 HR(pos_hr = '1')의 동일 가중 평균
#   2) 대조별 구간 HR = 유효 5분 HR(pos_ctrl = '1')의 동일 가중 평균 -> 선택 대조들의 동일 가중 평균
#   3) 에피소드 차이 d = 에피소드 HR - 대조 평균 HR (bpm)
#   4) 환자별 평균 = 그 환자 에피소드 d의 동일 가중 평균
#   5) PhysioCGM 환자 평균들의 평균 ± t(0.975, n-1) x SD(ddof=1) / sqrt(n)
#   D1NAMO는 에피소드별 값만 기술한다. 데이터셋 통합 분석은 하지 않는다.
#
# 사용법(레포 최상위, 가상환경):
#   python -B scripts/analysis/e1_stats_patient_mean.py selftest
#   python -B scripts/analysis/e1_stats_patient_mean.py run --out-results results/e1/stats_<날짜>_a
#   run은 대상 수(PhysioCGM 41에피소드·9명·대조 103, D1NAMO 2·2·2)와 창-HR 연결을 먼저 검사하고,
#   하나라도 다르면 효과를 계산하지 않고 종료 코드 1. 출력 폴더가 이미 있으면 중단(덮어쓰기 없음).
# 입력(읽기만): results/e1/hr_counts_20261115_a/{funnel,episodes,controls_hr_stage}.csv 필요 열, data/processed/e1/hr_20261115_a/hr_blocks.csv 필요 열
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in Path(__file__).resolve().parents[1].iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
from e1_hr import MINOBS, NEAR_N, comparison_windows  # noqa: E402  창 목록·최소 관측 정의를 그대로 쓴다

# ---------------------------------------------------------------------------
# 설정(결정 기록 2026-11-16)
# ---------------------------------------------------------------------------
MAIN = dict(minutes=30, eugly="main", caliper="0.05", stage="hr")
EXPECT = {"physiocgm": dict(episodes=41, patients=9, controls=103), "d1namo": dict(episodes=2, patients=2, controls=2)}
MAIN_DS = "physiocgm"      # 추론 대상. d1namo는 기술 보고만
CONF = 0.95
HR_RUN = REPO_ROOT / "data" / "processed" / "e1" / "hr_20261115_a"
CNT_RUN = REPO_ROOT / "results" / "e1" / "hr_counts_20261115_a"


def rd(p, cols, **kw):
    return pd.read_csv(p, encoding="utf-8-sig", usecols=cols, low_memory=False,
                       dtype={"patient": str, "caliper": str, "pos_hr": str, "pos_ctrl": str, "episode": str}, **kw)


# ---------------------------------------------------------------------------
# 1. 순수 함수
# ---------------------------------------------------------------------------
def window_hr(onset, minutes, pos, lookup):
    """비교 구간의 창 목록과 유효 표시(pos 문자열)를 HR로 바꾼다. 출력: 유효 창 HR 배열.

    pos 길이가 창 수와 다르거나, 유효('1') 창의 HR이 없거나 유한하지 않으면 ValueError(조용히 넘기지 않음).
    """
    wins = comparison_windows(pd.Timestamp(onset), minutes)
    if len(pos) != len(wins) or set(pos) - {"0", "1"}:
        raise ValueError(f"pos 형식 오류: {pos!r}, 창 {len(wins)}")
    out = []
    for w, v in zip(wins, pos):
        if v == "1":
            h = lookup.get(w.value)
            if h is None or not np.isfinite(h):
                raise ValueError(f"유효 표시 창의 HR 없음: {w}")
            out.append(float(h))
    return np.array(out)


def min_obs_ok(pos, minutes):
    """기존 최소 관측 규칙 재확인: 유효 창 >= MINOBS[minutes] 그리고 마지막 NEAR_N개 중 >= 1."""
    return pos.count("1") >= MINOBS[minutes] and "1" in pos[-NEAR_N:]


def episode_diff(ep_hr, ctrl_hrs):
    """d = mean(에피소드 창 HR) - mean_k(mean(대조 k 창 HR)). 대조는 창 수와 무관하게 동일 가중."""
    if len(ep_hr) == 0 or len(ctrl_hrs) == 0 or any(len(c) == 0 for c in ctrl_hrs):
        raise ValueError("빈 창 목록")
    ep = float(np.mean(ep_hr))
    ctrl = float(np.mean([np.mean(c) for c in ctrl_hrs]))
    return ep, ctrl, ep - ctrl


def patient_means(D):
    """에피소드 표(patient, d) -> 환자별 동일 가중 평균과 에피소드 수."""
    return D.groupby("patient").agg(n_episodes=("d", "size"), patient_mean=("d", "mean")).reset_index()


def t_ci(x, conf=CONF):
    """환자 평균 x의 평균과 t 신뢰구간(자유도 n-1, SD ddof=1). n < 2면 CI 없음(사유 반환)."""
    x = np.asarray(x, float)
    if not np.isfinite(x).all():
        raise ValueError("t_ci 입력에 비유한 값(NaN 또는 inf)이 있음")
    n = len(x)
    if n < 2:
        return dict(n=n, mean=float(x.mean()) if n else np.nan, sd=np.nan, se=np.nan, df=np.nan, tcrit=np.nan, lo=np.nan, hi=np.nan, reason="n<2")
    sd = float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    tc = float(stats.t.ppf(0.5 + conf / 2, n - 1))
    m = float(x.mean())
    lo, hi = m - tc * se, m + tc * se
    if not np.isfinite([sd, lo, hi]).all():
        raise ValueError(f"t_ci 결과가 비유한 값: sd={sd}, lo={lo}, hi={hi}")
    return dict(n=n, mean=m, sd=sd, se=se, df=n - 1, tcrit=tc, lo=lo, hi=hi, reason="ok")


# ---------------------------------------------------------------------------
# 2. 합성 시험(손계산 대조)
# ---------------------------------------------------------------------------
def selftest():
    res = []

    def chk(name, cond):
        res.append(bool(cond))
        print(f"  [{'OK' if cond else '!!'}] {name}")

    on = pd.Timestamp("2022-01-01 12:00")
    wins = comparison_windows(on, 30)
    chk("30분 비교 창 6개, 첫 창 11:30·마지막 창 11:55", len(wins) == 6 and wins[0] == pd.Timestamp("2022-01-01 11:30") and wins[-1] == pd.Timestamp("2022-01-01 11:55"))
    look = {w.value: 60.0 + 10 * i for i, w in enumerate(wins)}          # 60,70,...,110
    h = window_hr(on, 30, "101011", look)
    chk("창 연결: '101011' -> 60·80·100·110", list(h) == [60.0, 80.0, 100.0, 110.0])
    bad = dict(look)
    bad[wins[1].value] = np.nan
    try:
        window_hr(on, 30, "010000", bad)
        chk("유효 표시 창 HR 결측 -> 오류", False)
    except ValueError:
        chk("유효 표시 창 HR 결측 -> 오류", True)
    try:
        window_hr(on, 30, "10101", look)
        chk("pos 길이 불일치 -> 오류", False)
    except ValueError:
        chk("pos 길이 불일치 -> 오류", True)
    chk("최소 관측: '111000' 실패(마지막 2개 없음), '100011' 통과, '000011' 실패(3개 미만)",
        not min_obs_ok("111000", 30) and min_obs_ok("100011", 30) and not min_obs_ok("000011", 30))
    # 대조 창 수가 달라도 대조끼리 동일 가중: (70 x 5창, 90 x 1창) -> 80 (창 가중이면 73.33)
    ep, ct, d = episode_diff([80, 90], [[70] * 5, [90]])
    chk("대조 동일 가중: 대조 평균 80, 에피소드 85, d 5", ct == 80 and ep == 85 and d == 5)
    _, ct1, _ = episode_diff([80], [[70, 72, 74]])
    _, ct3, _ = episode_diff([80], [[70], [80], [90]])
    chk("대조 1개·3개 처리", ct1 == 72 and ct3 == 80)
    # 환자 동일 가중: A d = 1,2,3 -> 2, B d = 10 -> 10, 전체 6(에피소드 가중이면 4)
    D = pd.DataFrame(dict(patient=["A", "A", "A", "B"], d=[1.0, 2.0, 3.0, 10.0]))
    P = patient_means(D)
    chk("환자 동일 가중: A 2(3개)·B 10(1개), 평균 6", list(P["patient_mean"]) == [2.0, 10.0] and list(P["n_episodes"]) == [3, 1]
        and P["patient_mean"].mean() == 6.0)
    # t CI 손계산: x = 1..9, 평균 5, SD = sqrt(7.5) = 2.738613, SE = 0.912871, t(0.975, 8) = 2.306004(표값)
    ci = t_ci(np.arange(1, 10))
    # 손계산: t x SE = 2.306004135 x 0.912870929 = 2.105084 -> 2.894916 ~ 7.105084
    chk("t CI 손계산 1..9: 2.894916 ~ 7.105084", abs(ci["tcrit"] - 2.306004) < 1e-6 and abs(ci["se"] - 0.912870929) < 1e-8
        and abs(ci["lo"] - 2.894916) < 1e-5 and abs(ci["hi"] - 7.105084) < 1e-5 and ci["df"] == 8)
    chk("n = 1 -> CI 없음", t_ci([3.0])["reason"] == "n<2")
    from unittest.mock import Mock, patch

    def chk_value_error(name, action, expected):
        try:
            action()
        except ValueError as error:
            chk(name, all(text in str(error) for text in expected))
        else:
            chk(name, False)

    for label, values in [
        ("NaN", [1.0, np.nan]), ("+inf", [1.0, np.inf]),
        ("-inf", [1.0, -np.inf]), ("n=1 NaN", [np.nan]),
    ]:
        chk_value_error(f"t_ci {label} 입력 중단", lambda v=values: t_ci(v), ["입력", "비유한"])
    chk("n = 0 -> CI 없음", t_ci([])["reason"] == "n<2")
    chk("상수 입력 -> 유한 SD 0·동일 양끝", t_ci([3.0, 3.0])["sd"] == 0
        and t_ci([3.0, 3.0])["lo"] == t_ci([3.0, 3.0])["hi"] == 3.0)
    with np.errstate(over="ignore", invalid="ignore"):
        chk_value_error("유한 입력의 SD 넘침 -> 중단",
                        lambda: t_ci([1e308, -1e308]), ["결과", "sd="])
        chk_value_error("비유한 CI 결과 -> 중단",
                        lambda: t_ci([1.0, 2.0], conf=1.0), ["결과", "lo=", "hi="])

    funnel = pd.DataFrame([dict(dataset="test", patient="P", episode="1",
        minutes=30, eugly="main", caliper="0.05", stage="hr", n_selected=1)])
    episodes = pd.DataFrame([dict(dataset="test", patient="P", episode="1",
        minutes=30, onset=on, pos_hr="100011")])
    controls = pd.DataFrame([dict(dataset="test", patient="P", episode="1",
        minutes=30, eugly="main", caliper="0.05", stage="hr", c=on, pos_ctrl="100011")])
    for index, label in enumerate(["funnel 선택", "episodes 30분", "controls_hr_stage 주 조건"]):
        tables = [funnel.copy(), episodes.copy(), controls.copy()]
        tables[index] = pd.concat([tables[index], tables[index]], ignore_index=True)
        with patch(__name__ + ".rd", side_effect=tables):
            chk_value_error(f"{label} 중복 -> 효과 계산 전 중단", load_targets,
                            [label, "초과 행 1개", "중복 키 1개", "test", "P"])
    with patch(__name__ + ".rd", side_effect=[funnel, episodes, controls]):
        clean_targets = load_targets()
        chk("고유 입력 -> 기존 대상 유지", [len(table) for table in clean_targets] == [1, 1, 1])

    blocks = pd.DataFrame([dict(dataset="test", patient="P", session_id="S",
        block=on, rr_ok=10, hr=60.0, is_rep_pass=True)])
    no_output = Mock()
    no_output.exists.return_value = False
    for label, duplicate in [
        ("hr_blocks 전체", pd.concat([blocks, blocks], ignore_index=True)),
        ("hr_blocks 대표", pd.concat([blocks, blocks.assign(session_id="T")], ignore_index=True)),
    ]:
        with patch(__name__ + ".load_targets", return_value=clean_targets), \
                patch.object(pd, "read_csv", return_value=duplicate):
            chk_value_error(f"{label} 중복 -> 사전 생성 전 중단",
                            lambda: run(no_output), [label, "초과 행 1개", "중복 키 1개"])
    chk("중복 검출 시 출력 폴더 생성 없음", not no_output.mkdir.called)
    with patch.object(sys, "argv", ["e1_stats_patient_mean.py", "run", "--out-results", "unused"]), \
            patch(__name__ + ".run", side_effect=ValueError("합성 중복")), \
            patch("builtins.print"):
        try:
            main()
        except SystemExit as error:
            exit_code = error.code
        else:
            exit_code = None
    chk("중복 ValueError -> 명령행 종료 코드 1", exit_code == 1)
    print(f"selftest {sum(res)}/{len(res)}")
    print(f"실패 {len(res) - sum(res)}개")
    return all(res)


# ---------------------------------------------------------------------------
# 3. 실행
# ---------------------------------------------------------------------------
def require_unique_keys(table, keys, name):
    """입력 표와 키 열·표 이름을 받아 중복이면 건수와 키를 포함한 ValueError를 낸다."""
    duplicate_rows = table.duplicated(keys, keep=False)
    if duplicate_rows.any():
        duplicate_keys = table.loc[duplicate_rows, keys].drop_duplicates()
        excess_count = int(table.duplicated(keys).sum())
        raise ValueError(
            f"{name} 키 중복: 초과 행 {excess_count}개, 관련 행 {int(duplicate_rows.sum())}개, "
            f"중복 키 {len(duplicate_keys)}개\n{duplicate_keys.to_string(index=False)}"
        )


def load_targets():
    F = rd(CNT_RUN / "funnel.csv", ["dataset", "patient", "episode", "minutes", "eugly", "caliper", "stage", "n_selected"])
    F = F[(F["minutes"] == MAIN["minutes"]) & (F["eugly"] == MAIN["eugly"]) & (F["caliper"] == MAIN["caliper"]) & (F["stage"] == MAIN["stage"]) & (F["n_selected"] > 0)]
    require_unique_keys(F, ["dataset", "patient", "episode"], "funnel 선택")
    inc = F[["dataset", "patient", "episode", "n_selected"]]
    E = rd(CNT_RUN / "episodes.csv", ["dataset", "patient", "episode", "onset", "minutes", "pos_hr"])
    E = E[E["minutes"] == MAIN["minutes"]]
    # 병합이 중복을 증폭하거나 대상 밖 행을 감추기 전에 입력 키를 확인한다.
    require_unique_keys(E, ["dataset", "patient", "episode"], "episodes 30분")
    E = E.merge(inc, on=["dataset", "patient", "episode"], how="inner")
    CT = rd(CNT_RUN / "controls_hr_stage.csv", ["dataset", "patient", "episode", "minutes", "eugly", "caliper", "stage", "c", "pos_ctrl"])
    CT = CT[(CT["minutes"] == MAIN["minutes"]) & (CT["eugly"] == MAIN["eugly"]) & (CT["caliper"] == MAIN["caliper"]) & (CT["stage"] == MAIN["stage"])]
    require_unique_keys(CT, ["dataset", "patient", "episode", "c"], "controls_hr_stage 주 조건")
    return inc, E, CT


def integrity(inc, E, CT, hr):
    """효과 계산 전 검사. 출력: 문제 목록(비면 통과)."""
    prob = []
    for ds, ex in EXPECT.items():
        e, c = E[E["dataset"] == ds], CT[CT["dataset"] == ds]
        got = dict(episodes=len(e), patients=e["patient"].nunique(), controls=len(c))
        if got != ex:
            prob.append(f"{ds} 대상 수 {got} != 기대 {ex}")
    if len(E) != len(inc) or E.duplicated(["dataset", "patient", "episode"]).any():
        prob.append(f"에피소드 행 {len(E)} vs funnel 선택 {len(inc)}, 중복 {int(E.duplicated(['dataset', 'patient', 'episode']).sum())}")
    nc = CT.groupby(["dataset", "patient", "episode"]).size().rename("n_ctrl").reset_index()
    m = inc.merge(nc, on=["dataset", "patient", "episode"], how="outer")
    if m["n_ctrl"].isna().any() or m["n_selected"].isna().any() or (m["n_ctrl"] != m["n_selected"]).any() or (m["n_ctrl"] > 3).any():
        prob.append("에피소드별 대조 수가 funnel n_selected와 다르거나 1~3 밖")
    if CT.duplicated(["dataset", "patient", "episode", "c"]).any():
        prob.append("같은 에피소드에 같은 대조 시각 중복")
    for r in E.itertuples():
        if not min_obs_ok(r.pos_hr, MAIN["minutes"]):
            prob.append(f"에피소드 최소 관측 불일치 {r.dataset}/{r.patient}/{r.episode} {r.pos_hr}")
        try:
            window_hr(r.onset, MAIN["minutes"], r.pos_hr, hr.get((r.dataset, r.patient), {}))
        except ValueError as e:
            prob.append(f"에피소드 창 연결 {r.dataset}/{r.patient}/{r.episode}: {e}")
    for r in CT.itertuples():
        if not min_obs_ok(r.pos_ctrl, MAIN["minutes"]):
            prob.append(f"대조 최소 관측 불일치 {r.dataset}/{r.patient}/{r.episode}/{r.c} {r.pos_ctrl}")
        try:
            window_hr(r.c, MAIN["minutes"], r.pos_ctrl, hr.get((r.dataset, r.patient), {}))
        except ValueError as e:
            prob.append(f"대조 창 연결 {r.dataset}/{r.patient}/{r.episode}/{r.c}: {e}")
    return prob


def run(out):
    if out.exists():
        raise SystemExit(f"[!] 출력 폴더가 이미 있음: {out}")
    inc, E, CT = load_targets()
    HB = pd.read_csv(HR_RUN / "hr_blocks.csv", encoding="utf-8-sig", usecols=["dataset", "patient", "session_id", "block", "rr_ok", "hr", "is_rep_pass"], dtype={"patient": str})
    # 비대표 세션의 겹치는 창은 허용하되 동일 세션의 중복 행은 허용하지 않는다.
    require_unique_keys(HB, ["dataset", "patient", "session_id", "block"], "hr_blocks 전체")
    HB = HB[HB["is_rep_pass"].astype(str).str.lower() == "true"]
    # 서로 다른 대표 세션이 같은 창을 제공해도 사전에서 덮어써지기 전에 중단한다.
    require_unique_keys(HB, ["dataset", "patient", "block"], "hr_blocks 대표")
    hr = {}
    for (ds, p), G in HB.groupby(["dataset", "patient"]):
        hr[(ds, p)] = dict(zip(pd.to_datetime(G["block"]).astype("int64"), G["hr"].astype(float)))
    prob = integrity(inc, E, CT, hr)
    out.mkdir(parents=True)
    L = ["E1 통계(탐색적, 환자별 평균 + t CI). 주 조건 30분·main·0.05·HR 단계. 결정 기록 2026-11-16",
         f"무결성 검사: 문제 {len(prob)}"] + [f"  - {x}" for x in prob[:50]]
    if prob:
        L.append("[!] 무결성 검사 실패 -> 효과 계산하지 않음")
        (out / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L))
        return 1
    # 에피소드·대조 HR과 차이
    crow, erow = [], []
    for r in E.itertuples():
        look = hr[(r.dataset, r.patient)]
        eh = window_hr(r.onset, MAIN["minutes"], r.pos_hr, look)
        C = CT[(CT["dataset"] == r.dataset) & (CT["patient"] == r.patient) & (CT["episode"] == r.episode)].sort_values("c")
        chs = []
        for c in C.itertuples():
            ch = window_hr(c.c, MAIN["minutes"], c.pos_ctrl, look)
            chs.append(ch)
            crow.append(dict(dataset=r.dataset, patient=r.patient, episode=r.episode, c=c.c, n_windows=len(ch), ctrl_hr=float(ch.mean())))
        ep, ct, d = episode_diff(eh, chs)
        erow.append(dict(dataset=r.dataset, patient=r.patient, episode=r.episode, onset=r.onset, n_ep_windows=len(eh), n_controls=len(chs),
                         ep_hr=ep, ctrl_mean_hr=ct, d=d))
    ED = pd.DataFrame(erow)
    CD = pd.DataFrame(crow)
    PH = ED[ED["dataset"] == MAIN_DS]
    PM = patient_means(PH)
    ci = t_ci(PM["patient_mean"])
    # 보고 표
    ED.to_csv(out / "episode_diff.csv", index=False, encoding="utf-8-sig")
    CD.to_csv(out / "control_hr.csv", index=False, encoding="utf-8-sig")
    PM.to_csv(out / "patient_mean_physiocgm.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([ci]).to_csv(out / "estimate_physiocgm.csv", index=False, encoding="utf-8-sig")
    x = PM["patient_mean"]
    L += ["",
          f"PhysioCGM: 에피소드 {len(PH)}, 환자 {len(PM)}, 대조 {int(PH['n_controls'].sum())}",
          f"  환자 평균 차이(bpm)의 평균 {ci['mean']:.3f}, 95% CI {ci['lo']:.3f} ~ {ci['hi']:.3f} (t(0.975, {ci['df']}) = {ci['tcrit']:.6f}, SD {ci['sd']:.3f}, SE {ci['se']:.3f})",
          f"  환자 평균 중앙 {x.median():.3f}, 범위 {x.min():.3f} ~ {x.max():.3f}, 양수 환자 {int((x > 0).sum())}/{len(x)}",
          "  환자별(에피소드 수, 평균 차이): " + ", ".join(f"{r.patient} {r.n_episodes}개 {r.patient_mean:.2f}" for r in PM.itertuples()),
          f"  에피소드 d 분포(참고, 에피소드 가중 아님): 중앙 {PH['d'].median():.3f}, 범위 {PH['d'].min():.3f} ~ {PH['d'].max():.3f}, 양수 {int((PH['d'] > 0).sum())}/{len(PH)}",
          f"  에피소드 창 수 분포 {PH['n_ep_windows'].value_counts().sort_index().to_dict()}, 대조 수 분포 {PH['n_controls'].value_counts().sort_index().to_dict()}",
          "",
          "D1NAMO(기술 보고만, 추론 없음): " + "; ".join(f"{r.patient}/{r.episode} 창 {r.n_ep_windows}·대조 {r.n_controls}, 에피소드 HR {r.ep_hr:.2f}, 대조 평균 {r.ctrl_mean_hr:.2f}, d {r.d:.2f}"
                                                       for r in ED[ED["dataset"] == "d1namo"].itertuples())]
    (out / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    plot(PM, ci, out / "patient_mean_physiocgm.png")
    print("\n".join(L))
    return 0


def plot(PM, ci, path):
    """환자별 평균 차이(점, 크기 = 에피소드 수)와 전체 평균·95% CI."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    P = PM.sort_values("patient_mean").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.axhline(0, color="#999999", lw=0.8)
    ax.scatter(range(len(P)), P["patient_mean"], s=20 + 12 * P["n_episodes"], color="#2a6f97", zorder=3)
    for i, r in P.iterrows():
        ax.annotate(f"n={r.n_episodes}", (i, r.patient_mean), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7, color="#444444")
    xr = len(P) + 0.6
    ax.errorbar([xr], [ci["mean"]], yerr=[[ci["mean"] - ci["lo"]], [ci["hi"] - ci["mean"]]], fmt="D", color="#c26a00", capsize=4, zorder=3)
    ax.set_xticks(list(range(len(P))) + [xr], list(P["patient"]) + ["평균·95% CI"], rotation=45, fontsize=8)
    ax.set_ylabel("에피소드 HR - 대조 HR (bpm)")
    ax.set_title("PhysioCGM 환자별 평균 차이(탐색적, 동일 가중)", fontsize=10)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--out-results", required=True)
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    try:
        exit_code = run(REPO_ROOT / a.out_results)
    except ValueError as error:
        print(f"[!] 효과 계산 중단: {error}")
        exit_code = 1
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
