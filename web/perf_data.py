# 웹앱 v2 W5 모델 성능 분석 자료(2026-11-28 CJ 승인, v109). 본실험 checkpoint를 읽기만 해서 연구 집계 함수로 조합별 성능을 만든다.
#
# 원칙
# - 집계 = model_nested.aggregate 그대로(10폴드가 모두 있는 조합만 요약, 환자 부트스트랩 95% 구간, 짝 차이). 웹에서 지표를 새로 정의하지 않는다.
# - checkpoint 출처 = 등록부(registry) 규칙: 기대 해시와 같은 것만, 본실험 > 주 비교 보조 > 병렬 측정 > 파일럿 순. 해시가 같으면 결과도 같다(v101·v102).
# - 선행 시간 = 폴드 밖 점수·임계값으로 event_eval.patient_eval를 다시 돌린 결과(연구 event_metrics와 같은 묶음·정렬).
#   다시 계산한 사건·탐지·경보·오경보 수를 checkpoint 'events'와 대조해 같을 때만 쓴다(다르면 값 대신 불일치로 표시).
# - 본실험 폴더 무결성: 처음 읽은 시점의 파일 sha256을 기억하고, 다시 읽을 때 기존 파일 변경과 새 파일(정상 checkpoint 여부)을 나눠 보고한다.
# - 본실험 폴더·연구 결과에는 쓰지 않는다. 최종 모델·최적 지평 선정은 하지 않는다(본실험 종료 뒤, CJ 결정).
# 수정 2026-11-28(v113, CJ 지시): 집계 캐시와 새 checkpoint 갱신.
# - 단위 = '가족'(분석, 지평, 모델). 짝 차이(PAIRS)가 같은 가족 안에서만 생기므로 가족마다 따로 aggregate를 불러도
#   전체 aggregate와 값이 같다(검사 W5C에서 전체 재계산과 정확 일치 확인). 가족의 완료 조합·checkpoint 파일 내용이 그대로면
#   저장된 결과(results/v2/web_v2_perf_cache/)를 다시 쓰고, 새로 완료된 조합이 있는 가족만 다시 계산한다.
# - 캐시 키 = 연구 코드 해시(CODE_SHA) + 이 파일 해시 + 부트스트랩 표본 파일 해시 + 자료 지문 + 가족 checkpoint(작업 해시, json·npz sha256).
#   어느 하나라도 다르면 다시 계산한다(오래된 값 재사용 방지).
# - 무결성 장부(ledger.csv): 본실험 폴더 파일의 sha256과 처음 본 시각. 기존 파일 변경·사라짐 = 실패, 새 파일 = 정상 checkpoint 이름·기대 작업이면
#   장부에 추가(쓰는 중 임시 파일은 추가하지 않음), 그 밖 = 실패. 실패하면 장부를 갱신하지 않는다(증거 보존).
import hashlib
import json
import os
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_d) for _d in (REPO / "scripts").iterdir() if _d.is_dir() and not _d.name.startswith("_")]  # scripts 하위 기능 폴더 전체를 import 경로에 등록
import model_nested as MN  # noqa: E402
import event_eval as EE  # noqa: E402

MAIN = REPO / "results" / "v2" / "model_nested_main_A_20261127"
CACHE = REPO / "results" / "v2" / "web_v2_perf_cache"   # 웹 집계 캐시(새 폴더, 연구 산출물 아님)
# 정상 checkpoint 파일 이름(임시 파일 = 교체 직전 쓰는 중인 파일 포함, save_ckpt 규칙)
CKPT_RE = re.compile(r"^checkpoints/(A_H(?:15|30|45|60)_(?:M0|M1|M2)_(?:lr_fixed|lr_tuned|rf|xgb|lgbm)_[a-z0-9]+)\.(json|npz|tmp\.npz|json\.tmp)$")
# 연구 집계 파일(model_nested.py 머리 주석 '출력' 목록, 본실험 끝에 aggregate가 폴더 최상위에 씀). v117 (가): 이 파일을 '그 밖 새 파일'로 세어
# 웹이 '본실험 파일 변경 감지'를 잘못 띄웠다. 2026-11-30: 따로 분류해 건수를 보이고, 장부에 올린 뒤에는 바뀌면 변경으로 잡는다.
AGG_FILES = {"summary.csv", "patient.csv", "paired.csv", "primary.csv", "folds.csv", "trials.csv", "errors.csv", "worker_imports.csv",
             "eval_table.md", "run_info.json"}
SUM_COLS = ["horizon", "set", "model", "eval_set", "complete", "n_folds", "n_folds_done", "n_rows", "n_pos", "n_neg", "n_events",
            "n_patients", "n_patients_evaluable", "n_patients_unstable", "macro_auroc", "macro_auroc_lo", "macro_auroc_hi",
            "auroc", "auroc_lo", "auroc_hi", "auprc", "prevalence", "lift", "macro_auprc", "median_auprc", "macro_lift", "median_lift",
            "test_spec", "tune_status", "boot_src", "brier"]


def load_results(reg):
    """등록부가 인정한 checkpoint 읽기(해시 다시 확인). 출력: (작업 id -> 결과 dict, 작업 id -> 출처 키)."""
    res, src = {}, {}
    for tid, (key, pj) in sorted(reg.found.items()):
        c = MN.load_ckpt(pj.parent.parent, tid)
        if c is None:
            continue  # npz 교체 직전 등: 이번에는 완료로 보지 않음
        if c[0] != reg.expected[tid]:
            raise RuntimeError(f"checkpoint 해시 불일치({tid}): 등록부 확인 뒤 바뀜")
        res[tid], src[tid] = c[1], key
    return res, src


def event_rows(D, r, R):
    """폴드 하나의 사건 평가(연구 event_metrics와 같은 환자 묶음·시간순 정렬). 출력: (합계 dict, 탐지 사건 선행 분 목록)."""
    Dte = D.iloc[r["idx_te"]]
    thr = r["info"]["thr"]
    tot = dict(n_events=0, n_detected=0, n_fired=0, n_true_alarm=0, n_false_alarm=0)
    lead = []
    for p, g in Dte.assign(_s=r["s_te"]).groupby("patient", sort=True):
        g = g.sort_values("t_ns", kind="mergesort")
        sm, ev = EE.patient_eval(g.t_ns.to_numpy("int64"), g.y.to_numpy(int), g.ev_key.to_numpy(object),
                                 g.onset_ns.to_numpy("int64"), g._s.to_numpy(float), thr, R)
        tot["n_events"] += sm["n_events_eval"]
        tot["n_detected"] += sm["n_detected"]
        for k in ("n_fired", "n_true_alarm", "n_false_alarm"):
            tot[k] += sm[k]
        lead += [e["lead_min"] for e in ev if e["detected"]]
    return tot, lead


def lead_table(D_by, by_combo, results, complete):
    """완료 조합의 선행 시간(불응기별)과 저장 사건 수 대조. 출력: DataFrame(조합 x 불응기)."""
    rows = []
    for (a, H, st, m) in complete:
        D = D_by[(a, H)]
        for R in MN.REFRACT:
            lead, mism = [], []
            for t in by_combo[(a, H, st, m)]:
                tot, ld = event_rows(D, results[t], R)
                saved = results[t]["events"].get(str(R), {})
                diff = [k for k in tot if tot[k] != saved.get(k)]
                if diff:
                    mism.append(f"{t}:{','.join(diff)}")
                lead += ld
            ok = not mism
            v = np.asarray(lead, float)
            rows.append(dict(horizon=H, set=st, model=m, refract=R, n_detected=len(v), events_match=ok, mismatch=";".join(mism),
                             lead_median=float(np.median(v)) if ok and len(v) else np.nan,
                             lead_q1=float(np.percentile(v, 25)) if ok and len(v) else np.nan,
                             lead_q3=float(np.percentile(v, 75)) if ok and len(v) else np.nan,
                             lead_min=float(v.min()) if ok and len(v) else np.nan, lead_max=float(v.max()) if ok and len(v) else np.nan))
    return pd.DataFrame(rows)


def main_files():
    """본실험 폴더 파일 sha256(resource 감시 기록 제외: 실행 중 계속 추가되는 감시 파일). 출력: {상대 경로: (크기, sha256)}."""
    out = {}
    for p in sorted(MAIN.rglob("*")):
        if p.is_file() and "resource" not in p.relative_to(MAIN).parts:
            out[p.relative_to(MAIN).as_posix()] = (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
    return out


def integrity(base, now, expected):
    """본실험 폴더 무결성: 기존 파일 변경·사라짐과 새 파일(정상 checkpoint 여부)을 나눈다. 출력: dict."""
    changed = sorted(k for k in base if k in now and now[k] != base[k])
    missing = sorted(k for k in base if k not in now)
    new = sorted(k for k in now if k not in base)
    new_ok = [k for k in new if CKPT_RE.match(k) and CKPT_RE.match(k).group(1) in expected]
    new_agg = sorted(k for k in new if k in AGG_FILES)
    new_other = sorted(set(new) - set(new_ok) - set(new_agg))
    return dict(n_base=len(base), n_now=len(now), n_changed=len(changed), changed=changed, n_missing=len(missing), missing=missing,
                n_new=len(new), n_new_ckpt=len(new_ok), n_new_agg=len(new_agg), new_agg=new_agg, n_new_other=len(new_other), new_other=new_other,
                ok=not changed and not missing and not new_other)


def file_sha(p):
    """파일 sha256. 출력: 16진 문자열."""
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ckpt_listing():
    """본실험 checkpoint 폴더 목록(이름·크기·수정 시각, 내용은 읽지 않음). 새 checkpoint 감지용으로 싸게 쓴다. 출력: tuple."""
    c = MAIN / "checkpoints"
    if not c.exists():
        return ()
    return tuple(sorted((e.name, e.stat().st_size, e.stat().st_mtime_ns) for e in os.scandir(c) if e.is_file()))


def family_of(combo):
    """조합 (분석, 지평, 집합, 모델) -> 가족 (분석, 지평, 모델)."""
    a, H, _, m = combo
    return (a, H, m)


def split_by_combo(df, combos, col):
    """가족 표를 조합별로 나눈다(연구 aggregate의 행 순서 유지). col = 집합 열 이름(짝 차이는 'a'). 출력: {조합: DataFrame}."""
    out = {}
    for (a, H, st, m) in combos:
        out[(a, H, st, m)] = df[(df.horizon == H) & (df[col] == st) & (df.model == m)] if len(df) else df
    return out


class Ledger:
    """본실험 폴더 무결성 장부(경로 -> 크기, sha256, 처음 본 시각). 파일 = CACHE/ledger.csv."""

    def __init__(self, path):
        self.path = Path(path)
        self.rows, self.start = {}, None
        if self.path.exists():
            df = pd.read_csv(self.path, dtype=str, keep_default_na=False)
            self.rows = {r.path: (int(r.size), r.sha256, r.first_seen) for r in df.itertuples()}
            self.start = min(v[2] for v in self.rows.values()) if self.rows else None

    def check(self, now, expected, t_now):
        """지금 파일(main_files)과 장부 대조. 통과하면 새 정상 checkpoint를 장부에 더하고 저장한다. 출력: dict."""
        if not self.rows:  # 처음: 지금 상태를 기준으로 삼는다
            self.rows = {k: (v[0], v[1], t_now) for k, v in now.items()}
            self.start = t_now
            self.save()
        base = {k: v[:2] for k, v in self.rows.items()}
        it = integrity(base, now, expected)
        new_ckpt = sorted(k for k in now if k not in base and CKPT_RE.match(k) and CKPT_RE.match(k).group(1) in expected)
        it["new_ckpt_files"] = new_ckpt
        it["new_ckpt_tasks"] = sorted({CKPT_RE.match(k).group(1) for k in new_ckpt if k.endswith(".json")})
        it["ledger_start"], it["ledger_n_before"] = self.start, len(base)
        add = [k for k in new_ckpt if not k.endswith((".tmp.npz", ".json.tmp"))] + it["new_agg"]
        if it["ok"] and add:
            for k in add:
                self.rows[k] = (now[k][0], now[k][1], t_now)
            self.save()
        it["ledger_n_after"] = len(self.rows)
        return it

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".csv.tmp")
        pd.DataFrame([dict(path=k, size=v[0], sha256=v[1], first_seen=v[2]) for k, v in sorted(self.rows.items())]).to_csv(tmp, index=False)
        os.replace(tmp, self.path)


class Perf:
    """성능 분석 계산 결과. 가족 단위 캐시(메모리 + 디스크)를 쓰고, 새로 완료된 조합이 있는 가족만 다시 계산한다."""

    def __init__(self, D_by, sets, fp_by, reg, cache_dir=CACHE):
        self.D_by, self.reg = D_by, reg
        _, self.by_combo, _ = MN.make_tasks(D_by, sets, fp_by, ["A"], list(MN.HORIZONS), list(MN.MODELS), None, MAIN)
        self.cache_dir = Path(cache_dir)
        self.ledger = Ledger(self.cache_dir / "ledger.csv")
        boot = MN.BASELINE_DIR / "bootstrap_samples.csv"
        # 값에 영향을 주는 것 전부: 연구 코드, 이 파일, 부트스트랩 표본, 자료 지문
        self.version = dict(code_sha=MN.CODE_SHA, perf_sha=file_sha(__file__), boot_sha=file_sha(boot) if boot.exists() else "",
                            fp={str(k): v for k, v in sorted(fp_by.items(), key=lambda kv: str(kv[0]))}, n_boot=MN.N_BOOT)
        self.mem = {}      # 가족 -> (키, 결과)
        self.out = None
        self.listing = None

    def family_key(self, fam, combos):
        """가족 캐시 키: 판 정보 + 완료 조합의 checkpoint(작업 해시, json·npz 내용 sha256). 출력: 16진 문자열."""
        items = []
        for c in combos:
            for t in self.by_combo[c]:
                pj = self.reg.found[t][1]
                items.append((t, self.reg.expected[t], file_sha(pj), file_sha(pj.with_suffix(".npz"))))
        d = dict(v=self.version, fam=list(map(str, fam)), combos=[list(map(str, c)) for c in combos], items=items)
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()

    def family(self, fam, combos, results):
        """가족 하나의 집계(메모리 -> 디스크 -> 새 계산 순). 출력: (결과 dict, 출처 'memory'|'disk'|'computed', 계산 초)."""
        key = self.family_key(fam, combos)
        if fam in self.mem and self.mem[fam][0] == key:
            return self.mem[fam][1], "memory", 0.0
        f = self.cache_dir / f"fam_A_H{fam[1]}_{fam[2]}_{key[:16]}.pkl"
        if f.exists():
            o = pickle.loads(f.read_bytes())
            if o.get("key") == key:
                self.mem[fam] = (key, o)
                return o, "disk", 0.0
        t0 = time.perf_counter()
        by = {c: self.by_combo[c] for c in combos}
        S, PT, PR, _ = MN.aggregate(MAIN, self.D_by, by, results)
        L = lead_table(self.D_by, self.by_combo, results, list(combos))
        o = dict(key=key, fam=fam, combos=list(combos), S=S, PT=PT, PR=PR, L=L, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                 compute_s=time.perf_counter() - t0)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".pkl.tmp")
        tmp.write_bytes(pickle.dumps(o))
        os.replace(tmp, f)
        self.mem[fam] = (key, o)
        return o, "computed", o["compute_s"]

    def merge(self, fams, results, complete):
        """가족 결과 + 미완료 조합 상태 -> 연구 aggregate와 같은 순서의 표. 출력: (S, PT, PR, PRIM, L)."""
        incomplete = {c: t for c, t in self.by_combo.items() if c not in complete}
        Si = MN.aggregate(MAIN, self.D_by, incomplete, results)[0] if incomplete else pd.DataFrame()
        part = {}
        for o in fams.values():
            for name, col in (("S", "set"), ("PT", "set"), ("PR", "a"), ("L", "set")):
                for c, g in split_by_combo(o[name], o["combos"], col).items():
                    part[(name, c)] = g
        rows, PTs, PRs, Ls = [], [], [], []
        icols = list(Si.columns)
        for c in sorted(self.by_combo):
            if c in complete:
                rows += part[("S", c)].to_dict("records")
                PTs.append(part[("PT", c)])
                PRs.append(part[("PR", c)])
                Ls.append(part[("L", c)])
            else:
                g = Si[(Si.horizon == c[1]) & (Si.set == c[2]) & (Si.model == c[3])]
                rows += [{k: r[k] for k in icols} for r in g.to_dict("records")]
        S = pd.DataFrame(rows)
        PT = pd.concat(PTs, ignore_index=True) if PTs else pd.DataFrame()
        PRs = [g for g in PRs if len(g)]
        PR = pd.concat(PRs, ignore_index=True) if PRs else pd.DataFrame()
        PRIM = PR[PR.primary] if len(PR) else PR
        L = pd.concat(Ls, ignore_index=True) if Ls else pd.DataFrame()
        return S, PT, PR, PRIM, L

    def compute(self):
        """등록부 다시 읽기 -> checkpoint -> 가족 캐시(필요한 가족만 aggregate) -> 선행 시간 -> 무결성 장부. 출력: dict(표들)."""
        t0 = time.perf_counter()
        t_scan = time.strftime("%Y-%m-%d %H:%M:%S")
        listing = ckpt_listing()
        self.reg.scan()
        results, src = load_results(self.reg)
        complete = sorted(k for k, tids in self.by_combo.items() if all(t in results for t in tids))
        groups = {}
        for c in complete:
            groups.setdefault(family_of(c), []).append(c)
        fams, how = {}, {}
        for fam, combos in sorted(groups.items()):
            fams[fam], how_src, sec = self.family(fam, combos, results)
            how[f"A_H{fam[1]}_{fam[2]}"] = dict(source=how_src, sets=[c[2] for c in combos], compute_s=round(sec, 1))
        S, PT, PR, PRIM, L = self.merge(fams, results, set(complete))
        now = main_files()
        it = self.ledger.check(now, self.reg.expected, t_scan)
        self.listing = listing
        n_main = sum(1 for k in now if k.startswith("checkpoints/") and k.endswith(".json"))
        self.out = dict(S=S, PT=PT, PR=PR, PRIM=PRIM, L=L,
                        results_n=len(results), src={t: src[t] for t in sorted(src)}, complete=complete,
                        sources={f"{a}_H{H}_{st}_{m}": sorted({src[t] for t in self.by_combo[(a, H, st, m)]}) for (a, H, st, m) in complete},
                        folds_done={f"{H}|{st}|{m}": sum(t in results for t in tids) for (a, H, st, m), tids in self.by_combo.items()},
                        integrity=it, base_time=it["ledger_start"], time=t_scan, n_main_ckpt=n_main,
                        cache=dict(families=how, n_family=len(how), n_computed=sum(v["source"] == "computed" for v in how.values()),
                                   n_reused=sum(v["source"] != "computed" for v in how.values())),
                        compute_s=round(time.perf_counter() - t0, 1))
        return self.out

    def pending(self):
        """마지막 집계 뒤 새로 생긴 checkpoint 수(목록만 비교, 내용은 읽지 않음). 출력: int."""
        if self.listing is None:
            return 0
        old = {n for n, _, _ in self.listing if n.endswith(".json")}
        return sum(1 for n, _, _ in ckpt_listing() if n.endswith(".json") and n not in old)
