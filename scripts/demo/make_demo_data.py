# 가상(synthetic) 시연 데이터 생성기: 실제 환자·연구 자료와 무관한 독립 합성 자료로 웹 시연(Demo Mode)을 가능하게 한다.
#
# 무엇을 하나
#   1. 합성 자료(DEMO01~DEMO10, 가상 날짜)를 웹이 읽는 위치·형식 그대로 만든다(data/processed/v2, results/v2).
#   2. 연구 코드 그대로(model_nested.py run) 고정 Logistic Regression(lr_fixed)만 합성 자료로 학습해 checkpoint를 만든다.
#   3. 시연 환자 1명(DEMO01)의 웹 모델 묶음을 만든다(web/models.py build). 해시·registry 검증은 우회하지 않는다.
#   합성 모델의 성능은 가상 자료에서 나온 값이며 실제 연구 성능이 아니다.
#
# 안전 장치
#   - data/processed/v2 또는 results/v2가 이미 있으면(비어 있지 않으면) 아무것도 쓰지 않고 중단한다(덮어쓰기·혼합 금지).
#   - 비공개 설정 파일(config_private/private_params.json) 없이 동작한다. 실제 연구 데이터·모델은 읽지 않는다.
#   - 두 폴더에 DEMO_SYNTHETIC.json 표지를 남긴다. 웹 서버는 이 표지로 Demo Mode를 켠다.
#
# 사용법(레포 최상위에서)
#   python scripts/demo/make_demo_data.py [--workers 4] [--seed 20310101] [--no-train]
#   python web/server.py            # Demo Mode로 자동 시작(시연 환자 DEMO01)
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
PROC = REPO / "data" / "processed" / "v2"
RES = REPO / "results" / "v2"
DS = "physiocgm"                     # 웹·연구 코드가 쓰는 데이터셋 키(자료는 가상)
DEMO_PATIENT = "DEMO01"
PATIENTS = [f"DEMO{i:02d}" for i in range(1, 11)]
HORIZONS = (15, 30, 45, 60)
KEY = ["dataset", "patient", "session", "record", "win"]
TS = "%Y-%m-%d %H:%M:%S"
HYPO = 70.0                          # 저혈당 기준(mg/dL, 연구 정의와 같은 값 <= 70)
MARK = "DEMO_SYNTHETIC.json"

# 웹이 고정 이름으로 찾는 위치(연구 코드의 상수와 같다)
FROZEN = PROC / "frozen_20261125_c"
F1_DIR = PROC / "features_F1_20261126_a"
F2_DIR = PROC / "features_F2_20261126_a"
LABELS_FINAL = PROC / "labels_final_20261125_a"
CGM_DIR = PROC / "unit4_full_20261117_a"
FEATSET_DIR = RES / "hrv_input_design_20261126_b"
FULLSCAN_DIR = RES / "ecg_quality_full_20261120_a"
MAIN_TAG = "main_A_20261127"         # results/v2/model_nested_<태그> (웹 registry·성능 화면이 찾는 이름)

M0_NAMES = ["MeanNN", "SDNN", "RMSSD", "pNN50", "SD2"]
# 주파수 계열(F2 파일에 둘 열). 나머지 NK 특징은 F1 파일에 둔다.
F2_NAMES = ["VLF", "LF", "VHF", "TP", "LFHF", "LFn", "HFn", "LnHF", "HF", "ULF"]
EXTRA_SENS = ["HF", "ULF"]           # C84(= M2 + 민감도 2개)용 추가 열


def feature_layout():
    """웹 화면의 특징 정의(web/static/feature_info.json)에서 집합 구성을 읽어 feature_sets.csv 행을 만든다. 출력: DataFrame."""
    info = json.loads((REPO / "web" / "static" / "feature_info.json").read_text(encoding="utf-8"))
    m1, m2 = set(info["sets"]["M1"]), set(info["sets"]["M2"])
    rows = []
    for col in info["sets"]["M2"]:                      # 표 순서 = M2 순서(M0 5개가 앞)
        if col.startswith("M0_"):
            rows.append(dict(feature="F0:" + col[3:], source="F0"))
        else:
            name = col[3:]
            rows.append(dict(feature=name, source="F2" if name in F2_NAMES else "F1"))
        rows[-1].update(M0=int(col in info["sets"]["M0"]), M1=int(col in m1), M2=1, C_sens=0)
    for name in EXTRA_SENS:
        rows.append(dict(feature=name, source="F2", M0=0, M1=0, M2=0, C_sens=1))
    return pd.DataFrame(rows)


def refuse_if_exists():
    """기존 자료가 있으면 중단(덮어쓰기·혼합 금지)."""
    for d in (PROC, RES):
        if d.exists() and any(d.iterdir()):
            raise SystemExit(f"[!] 이미 자료가 있어 중단한다(덮어쓰기·혼합 금지, 아무것도 쓰지 않음): {d}")


def synth_glucose(rng, n_obs, n_hypo):
    """5분 간격 합성 혈당(mg/dL). 계획된 저혈당 구간 n_hypo개를 넣는다. 출력: 배열."""
    t = np.arange(n_obs)
    g = 110 + 14 * np.sin(2 * np.pi * t / 288 + rng.uniform(0, 6)) + np.zeros(n_obs)
    e = 0.0
    for i in range(n_obs):
        e = 0.85 * e + rng.normal(0, 3.5)
        g[i] += e
    starts = np.sort(rng.choice(np.arange(40, n_obs - 40), size=n_hypo, replace=False))
    for s in starts:
        depth = rng.uniform(52, 64)
        for k in range(-7, 14):                          # 약 35분 하강, 약 50분 유지·회복
            j = s + k
            if 0 <= j < n_obs:
                w = np.clip((k + 7) / 7, 0, 1) if k < 0 else np.clip(1 - (k - 5) / 8, 0, 1)
                g[j] = min(g[j], 108 - w * (108 - depth)) if w > 0 else g[j]
    return g


def find_events(times, g):
    """연속 관측 3개(15분) 이상 <= 70 인 구간을 사건으로 본다. 출력: [(시작 index, 끝 index)]."""
    low = g <= HYPO
    ev, i = [], 0
    while i < len(g):
        if low[i]:
            j = i
            while j + 1 < len(g) and low[j + 1]:
                j += 1
            if j - i + 1 >= 3:
                ev.append((i, j))
            i = j + 1
        else:
            i += 1
    return ev


def build_patient(rng, pi, feat_defs, feat_cols):
    """환자 1명의 창·라벨·특징·품질·CGM·사건 표. 출력: dict(표 이름 -> DataFrame)."""
    P = PATIENTS[pi]
    sessions = [("demo_s1", pd.Timestamp("2031-03-03 08:00:00"), 240), ("demo_s2", pd.Timestamp("2031-03-04 09:00:00"), 240)]
    cgm_rows, ev_rows, win_rows, qual_rows, lab_rows, F = [], [], [], [], [], []
    ev_idx = 0
    pat_eff = {c: rng.normal(0, 0.35) for c in feat_cols}
    for sname, t0, n_grid in sessions:
        grid_t = pd.date_range(t0, periods=n_grid, freq="5min")             # 창 시작
        n_obs = n_grid + 12
        obs_t = pd.date_range(t0, periods=n_obs, freq="5min")
        g = synth_glucose(rng, n_obs, n_hypo=int(rng.integers(3, 5)))
        have = np.ones(n_obs, bool)                                                # CGM 공백(가끔 30~50분)
        for _ in range(2):
            a = int(rng.integers(20, n_obs - 20))
            have[a:a + int(rng.integers(6, 10))] = False
        evs = [(a, b) for a, b in find_events(obs_t, g) if have[a:b + 1].all()]
        onsets = np.array([obs_t[a].value for a, _ in evs], dtype="int64")
        ends = np.array([obs_t[b].value for _, b in evs], dtype="int64")
        for k, (a, b) in enumerate(evs):
            ev_rows.append(dict(dataset=DS, patient=P, event=ev_idx + k, onset=obs_t[a].strftime(TS), end_time=obs_t[b].strftime(TS),
                                end_status="recovered"))
        for i in range(n_obs):
            if have[i]:
                cgm_rows.append(dict(time=obs_t[i].strftime(TS), raw_value=f"{g[i]:.0f}", kind="num", value_mgdl=float(round(g[i])),
                                     conflict=False, align_uncertain=False, dataset=DS, patient=P))
        # ---- 품질(짧은 실패 구간이 이어지게)
        ok = np.ones(n_grid, bool)
        i = 0
        while i < n_grid:
            if rng.random() < 0.05:
                ln = int(rng.integers(2, 12)); ok[i:i + ln] = False; i += ln
            i += 1
        tier_b = rng.random(n_grid) < 0.12
        t_lab = grid_t + pd.Timedelta(minutes=5)
        for w in range(n_grid):
            if ok[w]:
                lvl = "pass(M0)"
            else:
                lvl = ["L0(file_time)", "L1(noise)", "L2(rr_outlier)", "L3(hrv_range)"][int(rng.integers(0, 4))]
            qual_rows.append(dict(dataset=DS, patient=P, session=sname, record="Record 1", win=w, t_start=grid_t[w].strftime(TS),
                                  t_end=t_lab[w].strftime(TS), dup_other_session="False", l0_ok=lvl[:2] != "L0", l0_reason="" if lvl[:2] != "L0" else "synthetic",
                                  l1_ok=lvl[:2] not in ("L0", "L1"), l1_reason="" if lvl[:2] not in ("L0", "L1") else "synthetic",
                                  l1_n_seg_good=30 if ok[w] else 0, l2_ok_M0_range=bool(ok[w]), l2_hr_bpm=float(rng.normal(72, 6)) if ok[w] else np.nan,
                                  fail_level=lvl, retry=False, retry_K1K3=False, hrv_candidate=bool(ok[w])))
        # ---- 창·라벨·특징(품질 통과 창만)
        row_i = 0
        for w in np.flatnonzero(ok):
            tl = t_lab[w]
            tier = "B" if tier_b[w] else "A"
            win_rows.append(dict(dataset=DS, patient=P, session=sname, record="Record 1", win=int(w), t_start=grid_t[w].strftime(TS),
                                 t_end=tl.strftime(TS), t_label=tl.strftime(TS), tier=tier, context_s_now=float(rng.uniform(40, 200) if tier == "B" else rng.uniform(290, 300)),
                                 n_peaks_nk=int(rng.integers(280, 420)), peaks_row=len(win_rows), label_linked=True, n_label_rows=len(HORIZONS)))
            tn = tl.value
            nxt = onsets[onsets > tn]
            dt_min = (nxt.min() - tn) / 6e10 if len(nxt) else 1e9
            in_ev = bool(((onsets <= tn) & (ends >= tn)).any())
            sig = float(np.exp(-dt_min / 40.0)) if dt_min <= 90 else 0.0
            if in_ev:
                sig = 0.6
            F.append(dict(dataset=DS, patient=P, session=sname, record="Record 1", win=int(w),
                          **{c: float(feat_defs[c]["base"] * np.exp(pat_eff[c] + feat_defs[c]["load"] * sig + 0.40 * rng.normal())) for c in feat_cols}))
            # 마지막 CGM 관측(15분 안) 기준 상태
            idx = int(np.searchsorted(obs_t.values.astype("int64"), tn, side="right")) - 1
            fresh = idx >= 0 and have[idx] and (tn - obs_t[idx].value) <= 15 * 6e10
            recov = bool(((ends < tn) & (tn - ends <= 30 * 6e10)).any())
            for H in HORIZONS:
                hit = np.flatnonzero((onsets > tn) & (onsets <= tn + H * 6e10))
                if not fresh:
                    state, y, rex, ev, eo = "no_recent", -1, False, -1, ""
                elif in_ev or g[idx] <= HYPO:
                    state, y, rex, ev, eo = "recent_hypo", -1, False, -1, ""
                elif recov:
                    state, y, rex, ev, eo = "recent_pending", -1, True, -1, ""
                elif len(hit):
                    k = int(hit[0]); state, y, rex, ev, eo = "positive", 1, False, ev_idx + k, obs_t[evs[k][0]].strftime(TS)
                else:
                    state, y, rex, ev, eo = "negative", 0, False, -1, ""
                lab_rows.append(dict(dataset=DS, patient=P, session=sname, record="Record 1", win=int(w), t_label=tl.strftime(TS), tier=tier,
                                     horizon=H, state=state, rec_excl=rex, y=y, event=ev, event_onset=eo))
        ev_idx += len(evs)
    return dict(W=pd.DataFrame(win_rows), L=pd.DataFrame(lab_rows), Q=pd.DataFrame(qual_rows), CGM=pd.DataFrame(cgm_rows),
                E=pd.DataFrame(ev_rows), F=pd.DataFrame(F))


def make_files(seed):
    """합성 자료 전체를 웹이 읽는 위치에 쓴다."""
    fs = feature_layout()
    col_of = lambda r: ("M0_" + r.feature.split(":", 1)[1]) if r.source == "F0" else "NK_" + r.feature
    fs["col"] = [col_of(r) for r in fs.itertuples()]
    feat_cols = fs["col"].tolist()
    rng0 = np.random.default_rng(seed)
    feat_defs = {}
    base_m0 = dict(M0_MeanNN=850.0, M0_SDNN=55.0, M0_RMSSD=38.0, M0_pNN50=14.0, M0_SD2=70.0)
    for c in feat_cols:
        sign = 1.0 if c in ("M0_MeanNN",) else rng0.choice([-1.0, 1.0])
        load = float(sign * rng0.uniform(0.05, 0.20)) if rng0.random() < 0.45 else 0.0
        feat_defs[c] = dict(base=base_m0.get(c, float(np.exp(rng0.normal(1.0, 1.0)))), load=load)
    parts = {k: [] for k in ("W", "L", "Q", "CGM", "E", "F")}
    for pi in range(len(PATIENTS)):
        out = build_patient(np.random.default_rng(seed + 1 + pi), pi, feat_defs, feat_cols)
        for k in parts:
            parts[k].append(out[k])
    T = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
    f1c = [r.col for r in fs.itertuples() if r.source == "F1"]
    f2c = [r.col for r in fs.itertuples() if r.source == "F2"]
    f0c = [r.col for r in fs.itertuples() if r.source == "F0"]
    for d in (FROZEN / DS, F1_DIR / DS, F2_DIR / DS, LABELS_FINAL / DS, CGM_DIR, FEATSET_DIR, FULLSCAN_DIR):
        d.mkdir(parents=True, exist_ok=True)
    T["W"].to_csv(FROZEN / DS / "windows.csv.gz", index=False, compression="gzip")
    T["L"].to_csv(FROZEN / DS / "labels.csv.gz", index=False, compression="gzip")
    T["F"][KEY + f0c].to_csv(FROZEN / DS / "features_F0.csv.gz", index=False, compression="gzip")
    T["F"][KEY + f1c].to_csv(F1_DIR / DS / "features_F1.csv.gz", index=False, compression="gzip")
    T["F"][KEY + f2c].to_csv(F2_DIR / DS / "features_F2.csv.gz", index=False, compression="gzip")
    raw = pd.DataFrame([dict(dataset=DS, path=f"raw/{p}/zephyr/{s}/demo_synthetic_ECG.csv", size=0)
                        for p in PATIENTS for s in ("demo_s1", "demo_s2")])
    raw.to_csv(FROZEN / "raw_manifest.csv.gz", index=False, compression="gzip")
    T["E"].to_csv(LABELS_FINAL / DS / "events.csv", index=False)
    T["CGM"].to_csv(CGM_DIR / "cgm_observations.csv", index=False)
    fs[["feature", "source", "M0", "M1", "M2", "C_sens"]].to_csv(FEATSET_DIR / "feature_sets.csv", index=False)
    T["Q"].to_csv(FULLSCAN_DIR / "windows_all.csv", index=False)
    n_pos = (T["L"].y == 1).groupby([T["L"].patient, T["L"].horizon]).sum().unstack()
    print(f"[OK] 합성 자료: 환자 {len(PATIENTS)}명, 창 {len(T['W'])}개, 라벨 행 {len(T['L'])}개, 사건 {len(T['E'])}개, CGM 관측 {len(T['CGM'])}개")
    print("     지평별 양성 창 수(환자 최소·최대):", {int(h): (int(n_pos[h].min()), int(n_pos[h].max())) for h in n_pos.columns})


def run(cmd, label):
    """하위 명령 실행(실패하면 중단). 출력 마지막 줄만 보인다."""
    t = time.time()
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    print(f"[{'OK' if r.returncode == 0 else '!'}] {label} ({time.time() - t:.0f}s): {tail}")
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-1500:])
        raise SystemExit(f"[!] {label} 실패")


def main():
    ap = argparse.ArgumentParser(description="가상 시연 데이터 생성(실제 자료와 무관, 기존 자료가 있으면 중단)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20310101)
    ap.add_argument("--no-train", action="store_true", help="합성 자료만 만들고 학습·묶음은 만들지 않는다")
    a = ap.parse_args()
    refuse_if_exists()
    mark = dict(demo_mode=True, synthetic=True, demo_patient=DEMO_PATIENT, seed=a.seed,
                note="이 폴더의 모든 자료·모델·성능은 가상(synthetic)이며 실제 환자·연구 결과가 아니다.")
    for d in (PROC, RES):
        d.mkdir(parents=True, exist_ok=True)
        (d / MARK).write_text(json.dumps(mark, ensure_ascii=False, indent=1), encoding="utf-8")
    make_files(a.seed)
    if a.no_train:
        return
    py = sys.executable
    run([py, "-B", "scripts/training/model_nested.py", "run", "--tag", MAIN_TAG, "--analysis", "A", "--horizons", *map(str, HORIZONS),
         "--sets", "M0", "M1", "M2", "--models", "lr_fixed", "--workers", str(a.workers)], "경량 모델 학습(lr_fixed, 환자 단위 LOSO)")
    run([py, "-B", "web/models.py", "build", "--set", "M0", "M1", "M2", "--model", "lr_fixed", "--h", *map(str, HORIZONS),
         "--patient", DEMO_PATIENT], f"웹 모델 묶음({DEMO_PATIENT})")
    print("\n[OK] 완료. 시연 실행: python web/server.py")


if __name__ == "__main__":
    main()
