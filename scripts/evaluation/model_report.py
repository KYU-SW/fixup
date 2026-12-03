# v2 모델 성능 보고 모듈(2026-11-21 CJ 승인): 숫자 형식·평가 상태·Markdown 표·그래프·report.md 생성.
# 계산은 하지 않는다(지표 계산은 model_baseline.py 등). 이후 RF·LightGBM·특징 조합·사건 평가 단계에서도 재사용한다.
#
# 표시 규칙(CJ 2026-11-21):
#   AUROC·AUPRC 소수 셋째 자리, lift 소수 둘째 자리, 양성 비율 % 소수 둘째 자리, 창·사건 수 천 단위 쉼표,
#   신뢰구간 "0.612 [0.551, 0.668]". 계산 불가 값은 대체하지 않고 상태(평가 불가·N/A)로 표시.
#   환자 상태: 양성·음성 모두 있고 사건 >= 3 = 정상, 사건 1~2 = 불안정(제외 아님), 양성 또는 음성 없음 = 평가 불가(사유 기록),
#   이번 단계에서 계산하지 않는 지표 = N/A.
#   최고값 강조: 실제 학습 모델이 2개 이상일 때만, 같은 조건 안 최고 점 추정치를 굵게(통계적 우월 의미 아님).
# 그래프 색: dataviz 스킬 기본 팔레트(검증된 범주 순서 1~4)와 회색(무정보 기준선), 표면·글자·격자 색.
#
# 사용법: 다른 스크립트에서 import(직접 실행 시 selftest).
#   .venv\Scripts\python.exe -B scripts\evaluation\model_report.py selftest

import math
import sys

import numpy as np
import pandas as pd

STATUS_OK, STATUS_UNSTABLE, STATUS_NOT_EVAL, NA = "정상", "불안정", "평가 불가", "N/A"
MIN_EVENTS_STABLE = 3
COLORS = {"series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"], "baseline": "#898781", "surface": "#fcfcfb",
          "text": "#0b0b0b", "text2": "#52514e", "grid": "#e1e0d9", "axis": "#c3c2b7"}


# ============================================================ 숫자 형식
def _bad(x):
    return x is None or (isinstance(x, float) and math.isnan(x)) or (isinstance(x, str))


def fmt_num(x, nd):
    """소수 nd자리. 값이 없으면 빈 문자열(호출 쪽에서 상태로 표시). 출력: 문자열."""
    return "" if _bad(x) else f"{float(x):.{nd}f}"


def fmt_int(x):
    """천 단위 쉼표 정수. 출력: 문자열."""
    return "" if _bad(x) else f"{int(x):,}"


def fmt_pct(x):
    """비율(0~1)을 % 소수 둘째 자리로. 출력: 문자열."""
    return "" if _bad(x) else f"{100 * float(x):.2f}%"


def fmt_ci(p, lo, hi, nd):
    """점 추정 [하한, 상한]. 구간이 없으면 점 추정만. 출력: 문자열."""
    if _bad(p):
        return ""
    s = fmt_num(p, nd)
    return s if _bad(lo) or _bad(hi) else f"{s} [{fmt_num(lo, nd)}, {fmt_num(hi, nd)}]"


# ============================================================ 상태
def patient_status(n_pos, n_neg, n_events):
    """환자 평가 상태와 사유. 출력: (상태, 사유)."""
    if n_pos == 0 and n_neg == 0:
        return STATUS_NOT_EVAL, "양성·음성 창 없음"
    if n_pos == 0:
        return STATUS_NOT_EVAL, "양성 창 없음"
    if n_neg == 0:
        return STATUS_NOT_EVAL, "음성 창 없음"
    if n_events < MIN_EVENTS_STABLE:
        return STATUS_UNSTABLE, f"사건 {int(n_events)}개(< {MIN_EVENTS_STABLE})"
    return STATUS_OK, ""


def cell_with_status(text, status):
    """지표 칸: 평가 불가면 상태, 불안정이면 값 뒤에 표시. 출력: 문자열."""
    if status == STATUS_NOT_EVAL:
        return STATUS_NOT_EVAL
    if text == "":
        return NA
    return f"{text} (불안정)" if status == STATUS_UNSTABLE else text


def bold_best(cells, values, enabled):
    """enabled이면 values 중 최고 점 추정 칸만 굵게. 동점이면 모두. 출력: 문자열 목록."""
    if not enabled:
        return list(cells)
    v = np.array([np.nan if _bad(x) else float(x) for x in values])
    if np.all(np.isnan(v)):
        return list(cells)
    m = np.nanmax(v)
    return [f"**{c}**" if (not np.isnan(x) and x == m) else c for c, x in zip(cells, v)]


# ============================================================ Markdown
def md_table(header, rows):
    """header(문자열 목록)와 rows(문자열 목록의 목록)로 Markdown 표. 출력: 줄 목록."""
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


# ============================================================ 그래프
def _setup_mpl():
    """한글 글꼴과 공통 스타일. 출력: pyplot 모듈."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for fam in ("Malgun Gothic", "NanumGothic", "AppleGothic"):
        if fam in names:
            plt.rcParams["font.family"] = fam
            break
    plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": COLORS["surface"], "axes.facecolor": COLORS["surface"],
                         "axes.edgecolor": COLORS["axis"], "axes.labelcolor": COLORS["text2"], "xtick.color": COLORS["text2"],
                         "ytick.color": COLORS["text2"], "text.color": COLORS["text"], "axes.grid": True, "grid.color": COLORS["grid"],
                         "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                         "font.size": 10, "legend.frameon": False})
    return plt


def plot_metric_by_horizon(path, series, horizons, metrics, ref_lines=None, title="", legend_out=False):
    """지평별 지표 그래프(지표마다 패널, 계열마다 선 + 신뢰구간 막대).
    입력: series = [dict(name, color, dashed, points={metric: [(p, lo, hi) or None per horizon]})],
          ref_lines = {metric: (값 또는 지평별 값 목록, 이름)} 선택,
          legend_out = True면 범례를 그림 아래 바깥에 한 줄로(데이터를 가리지 않게, 2026-11-21 추가, 기본값은 기존 동작). 출력: 저장 경로."""
    plt = _setup_mpl()
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.6 + (0.5 if legend_out else 0)), constrained_layout=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(horizons))
    n = len(series)
    off = (np.arange(n) - (n - 1) / 2) * 0.09
    for ax, (mk, mlabel) in zip(axes, metrics):
        if ref_lines and mk in ref_lines:
            val, nm = ref_lines[mk]
            yv = val if isinstance(val, (list, tuple, np.ndarray)) else [val] * len(horizons)
            ax.plot(x, yv, color=COLORS["baseline"], linestyle=":", linewidth=1.5, label=nm)
        for k, s in enumerate(series):
            pts = s["points"].get(mk)
            if pts is None:
                continue
            p = np.array([np.nan if v is None else v[0] for v in pts], float)
            lo = np.array([np.nan if v is None or v[1] is None else v[1] for v in pts], float)
            hi = np.array([np.nan if v is None or v[2] is None else v[2] for v in pts], float)
            xs = x + off[k]
            ax.plot(xs, p, color=s["color"], linestyle="--" if s.get("dashed") else "-", marker="o", markersize=6,
                    markeredgecolor=COLORS["surface"], markeredgewidth=1.5, label=s["name"], zorder=3)
            okc = ~np.isnan(lo) & ~np.isnan(hi)
            if okc.any():
                ax.errorbar(xs[okc], p[okc], yerr=[p[okc] - lo[okc], hi[okc] - p[okc]], fmt="none", ecolor=s["color"],
                            elinewidth=1.2, capsize=3, zorder=2)
        ax.set_xticks(x, [f"H{h}" for h in horizons])
        ax.set_xlim(-0.5, len(horizons) - 0.5)
        ax.set_title(mlabel, color=COLORS["text"], fontsize=11)
        ax.set_xlabel("예측 지평(분)")
    if legend_out:
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="outside lower center", ncol=min(len(lab), 5), fontsize=8)
    else:
        axes[0].legend(loc="best", fontsize=8)
    if title:
        fig.suptitle(title, color=COLORS["text"], fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_patient_metric(path, df, horizons, metric="auroc", ref=0.5, title=""):
    """환자별 지표 점 그래프(지평별 열, 환자 = 점, 불안정 = 빈 점, 평가 불가 = 그리지 않고 수만 표기).
    입력: df(patient, horizon, status, metric 열). 출력: 저장 경로."""
    plt = _setup_mpl()
    fig, ax = plt.subplots(figsize=(7.5, 4.0), constrained_layout=True)
    c = COLORS["series"][0]
    pats = sorted(df["patient"].unique())
    jit = {p: (i - (len(pats) - 1) / 2) * 0.035 for i, p in enumerate(pats)}
    for i, h in enumerate(horizons):
        g = df[df["horizon"] == h]
        for _, r in g.iterrows():
            if r["status"] == STATUS_NOT_EVAL or _bad(r[metric]):
                continue
            filled = r["status"] == STATUS_OK
            ax.plot(i + jit[r["patient"]], r[metric], "o", markersize=8, color=c, markerfacecolor=c if filled else COLORS["surface"],
                    markeredgewidth=1.5, zorder=3)
        ne = int((g["status"] == STATUS_NOT_EVAL).sum())
        if ne:
            ax.annotate(f"평가 불가 {ne}명", (i, 0.02), xycoords=("data", "axes fraction"), ha="center", color=COLORS["text2"], fontsize=8)
    ax.axhline(ref, color=COLORS["baseline"], linestyle=":", linewidth=1.5)
    ax.set_xticks(range(len(horizons)), [f"H{h}" for h in horizons])
    ax.set_xlim(-0.5, len(horizons) - 0.5)
    ax.set_xlabel("예측 지평(분)")
    ax.set_ylabel(metric.upper())
    ax.plot([], [], "o", color=c, label=f"{STATUS_OK}(사건 >= {MIN_EVENTS_STABLE})")
    ax.plot([], [], "o", color=c, markerfacecolor=COLORS["surface"], markeredgewidth=1.5, label=f"{STATUS_UNSTABLE}(사건 1~2)")
    ax.plot([], [], ":", color=COLORS["baseline"], label=f"무작위 기준 {ref}")
    ax.legend(loc="best", fontsize=8)
    ax.set_title(title, color=COLORS["text"], fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_null_vs_observed(path, null_df, obs, horizons, metrics, title=""):
    """라벨 섞기 분포(상자 + 점) 대비 실제 값(마름모). 입력: null_df(horizon, metric 열), obs({(metric, h): 값}). 출력: 경로."""
    plt = _setup_mpl()
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.6), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (mk, mlabel) in zip(axes, metrics):
        data = [null_df.loc[null_df["horizon"] == h, mk].dropna().to_numpy() for h in horizons]
        bp = ax.boxplot(data, positions=range(len(horizons)), widths=0.45, patch_artist=True, showfliers=False)
        for b in bp["boxes"]:
            b.set(facecolor=COLORS["grid"], edgecolor=COLORS["baseline"])
        for part in ("whiskers", "caps", "medians"):
            for l_ in bp[part]:
                l_.set(color=COLORS["baseline"])
        ov = [obs.get((mk, h), np.nan) for h in horizons]
        ax.plot(range(len(horizons)), ov, "D", color=COLORS["series"][0], markersize=8, markeredgecolor=COLORS["surface"], label="실제 값", zorder=3)
        ax.set_xticks(range(len(horizons)), [f"H{h}" for h in horizons])
        ax.set_xlim(-0.5, len(horizons) - 0.5)
        ax.set_title(mlabel, color=COLORS["text"], fontsize=11)
        ax.set_xlabel("예측 지평(분)")
    axes[0].plot([], [], "s", color=COLORS["grid"], markeredgecolor=COLORS["baseline"], label="라벨 섞기 분포")
    axes[0].legend(loc="best", fontsize=8)
    if title:
        fig.suptitle(title, color=COLORS["text"], fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ============================================================ 기준 모델 보고서
RUN_LABELS = {("main_R30_X30io_D1p", "id10"): "주 분석(R30+X30, D1', 10 ID)",
              ("main_R30_X30io_D1p", "grp6"): "그룹 민감도(E4 공유 쌍 묶음 6그룹)",
              ("sens_none_X0_D1", "id10"): "라벨 민감도(병합 없음+X0, D1)",
              ("sens_R30_X30io_D2", "id10"): "음성 민감도(R30+X30, D2)"}
MODEL_LABELS = {"prior": "무정보 기준선", "lr": "Logistic Regression"}
METRIC_ND = {"auroc": 3, "auprc": 3, "lift": 2, "macro_auroc": 3}
METRIC_LABELS = {"auroc": "AUROC", "auprc": "AUPRC", "lift": "AUPRC lift", "macro_auroc": "환자 평균 AUROC"}


def _ci_cell(r, mk):
    return fmt_ci(r[mk], r.get(f"{mk}_lo"), r.get(f"{mk}_hi"), METRIC_ND[mk]) or NA


def _data_rows(S, horizons):
    """지평별 양성 비율·사건 수 행(AUPRC를 단독 비교하지 않도록 표마다 붙임). 출력: 문자열 행 2개."""
    g = {r.horizon: r for r in S.itertuples()}
    return [["양성 비율"] + [fmt_pct(g[h].prevalence) if h in g else NA for h in horizons],
            ["사건 수 / 양성 창"] + [f"{fmt_int(g[h].n_events)} / {fmt_int(g[h].n_pos)}" if h in g else NA for h in horizons]]


def write_baseline_report(out, S, PT, SN, SS, CK, info):
    """첫 기준 모델 report.md와 figures/를 만든다. 입력: 요약(S)·환자(PT)·라벨 섞기(SN, SS)·검사(CK) 표, run_info. 출력: 없음."""
    hz = info["horizons"]
    main_cs, main_sc = info["runs"][0]
    trained = [m for m in info["models"] if m != "prior"]
    bold_on = len(trained) >= 2   # 이번 단계(LR 하나)는 강조하지 않음
    L = [f"# 첫 기준 모델: 무정보 기준선 + Logistic Regression ({info['tag']})", "",
         "> 탐색 단계 결과다. 최종 예측 지평·모델을 정하지 않는다. H30도 탐색 조건이다.",
         f"> 데이터: PhysioCGM 층 A, M0 주 분석 특징 5개({', '.join(f[3:] for f in info['features'])}). LF·HF 제외, SD1은 후속 비교. "
         "모델 입력에 CGM·식사·인슐린·활동 없음.",
         f"> 검증: 환자 단위 외부 LOSO(주 분석 10 ID). LR은 고정 설정({info['lr_params']}), 튜닝 없음. 정규화는 학습 폴드 안에서만.",
         f"> 신뢰구간: 환자 단위 군집 부트스트랩 {info['n_boot']}회(95% 백분위, 고정된 LOSO 예측 재사용). 환자 {len(info['patients'])}명이라 구간이 넓고, "
         "구간 겹침 여부만으로 차이의 유의성을 판단하지 않는다.",
         "> 한계: ECG–CGM 분 단위 시간 동기화 미검증. 이웃 창은 같은 사건을 공유해 독립 표본이 아니다(실질 표본 = 사건·환자).",
         f"> 이번 단계에서 계산하지 않은 지표(N/A): {', '.join(info['na_metrics'])}.",
         f"> 검사 {info['checks_pass']}/{info['checks_total']} 일치, {info['seconds']}초.", ""]
    # 1. 데이터량
    Sm = S[(S.cond_set == main_cs) & (S.group_scheme == main_sc) & (S.model == "lr")].set_index("horizon")
    L += ["## 1. 지평별 데이터량(주 분석)", ""]
    L += md_table(["항목"] + [f"H{h}" for h in hz],
                  [["양성 창"] + [fmt_int(Sm.loc[h, "n_pos"]) for h in hz], ["음성 창"] + [fmt_int(Sm.loc[h, "n_neg"]) for h in hz],
                   ["독립 사건"] + [fmt_int(Sm.loc[h, "n_events"]) for h in hz],
                   ["양성 환자 / 전체"] + [f"{Sm.loc[h, 'n_patients_with_pos']} / {Sm.loc[h, 'n_patients']}" for h in hz],
                   ["양성 비율"] + [fmt_pct(Sm.loc[h, "prevalence"]) for h in hz],
                   ["불안정 환자(사건 1~2)"] + [str(Sm.loc[h, "n_patients_unstable"]) for h in hz]])
    # 2. 종합 성능
    L += ["", "## 2. 모델 x 지평 종합 성능(주 분석, 통합 LOSO 예측)", "",
          "- 칸 = 점 추정 [95% 부트스트랩 구간]. 통합 = 모든 LOSO 폴드의 예측을 모아 한 번에 계산, 환자 평균 = 환자별 값의 평균.",
          "- 무정보 기준선 = 각 폴드의 학습 환자 양성 비율을 평가 환자의 모든 창에 같은 점수로 준 것. 환자 안에서는 AUROC 0.5지만, "
          "폴드마다 점수 값이 달라 통합 계산에서는 0.5가 아닐 수 있다(양성 비율이 높은 환자가 빠진 폴드일수록 학습 양성 비율이 낮아짐). "
          "통합 지표는 이런 폴드 간 점수 차이의 영향을 받으므로 환자 평균과 함께 본다.",
          f"- 최고값 강조: {'적용(같은 지평 열 안 최고 점 추정치, 통계적 우월 의미 아님)' if bold_on else '적용하지 않음(실제 학습 모델이 LR 하나뿐)'}.", ""]
    Smm = S[(S.cond_set == main_cs) & (S.group_scheme == main_sc)]
    for mk in ("auroc", "auprc", "lift"):
        rows = _data_rows(Smm[Smm.model == "lr"], hz)
        cells = {}
        for m in info["models"]:
            g = Smm[Smm.model == m].set_index("horizon")
            cells[m] = [_ci_cell(g.loc[h], mk) if h in g.index else NA for h in hz]
        if bold_on:
            for j, h in enumerate(hz):
                vals = [Smm[(Smm.model == m) & (Smm.horizon == h)][mk].iloc[0] for m in trained]
                b = bold_best([cells[m][j] for m in trained], vals, True)
                for m, c in zip(trained, b):
                    cells[m][j] = c
        rows += [[MODEL_LABELS[m]] + cells[m] for m in info["models"]]
        if mk == "auroc":
            g = Smm[Smm.model == "lr"].set_index("horizon")
            rows.append([f"{MODEL_LABELS['lr']} 환자 평균"] + [f"{_ci_cell(g.loc[h], 'macro_auroc')} (n={g.loc[h, 'n_patients_evaluable']})" for h in hz])
        L += [f"### {METRIC_LABELS[mk]}", ""] + md_table(["모델"] + [f"H{h}" for h in hz], rows) + [""]
    # 3. 민감도
    L += ["## 3. 그룹·라벨·음성 정의 민감도(LR)", "",
          "- 같은 LR 설정, 지평마다 따로 학습. 조건마다 양성 비율이 달라 AUPRC는 양성 비율·lift와 함께 본다.", ""]
    for mk in ("auroc", "auprc", "lift"):
        rows = []
        for cs, sc in info["runs"]:
            g = S[(S.cond_set == cs) & (S.group_scheme == sc) & (S.model == "lr")].set_index("horizon")
            rows.append([RUN_LABELS.get((cs, sc), f"{cs} {sc}")] + [_ci_cell(g.loc[h], mk) if h in g.index else NA for h in hz])
        L += [f"### {METRIC_LABELS[mk]}", ""] + md_table(["조건"] + [f"H{h}" for h in hz], rows) + [""]
    rows = []
    for cs, sc in info["runs"]:
        g = S[(S.cond_set == cs) & (S.group_scheme == sc) & (S.model == "lr")].set_index("horizon")
        rows.append([RUN_LABELS.get((cs, sc), cs)] + [f"{fmt_pct(g.loc[h, 'prevalence'])}, 사건 {fmt_int(g.loc[h, 'n_events'])}, 음성 {fmt_int(g.loc[h, 'n_neg'])}" for h in hz])
    L += ["### 조건별 데이터량(양성 비율, 사건, 음성 창)", ""] + md_table(["조건"] + [f"H{h}" for h in hz], rows) + [""]
    # 4. 10 ID vs 6그룹
    a = S[(S.cond_set == main_cs) & (S.group_scheme == "id10") & (S.model == "lr")].set_index("horizon")
    b = S[(S.cond_set == main_cs) & (S.group_scheme == "grp6") & (S.model == "lr")].set_index("horizon")
    if len(b):
        rows = [[METRIC_LABELS[mk]] + [f"{fmt_num(a.loc[h, mk], METRIC_ND[mk])} -> {fmt_num(b.loc[h, mk], METRIC_ND[mk])} "
                                       f"({b.loc[h, mk] - a.loc[h, mk]:+.{METRIC_ND[mk]}f})" for h in hz] for mk in ("auroc", "auprc", "lift")]
        L += ["## 4. 10 ID LOSO vs 6그룹 Leave-One-Group-Out(LR, 주 분석 라벨)", "",
              "- 칸 = 10 ID -> 6그룹 (차이). 6그룹은 E4 기기 ID를 공유한 4쌍을 함께 평가에서 뺀 보수적 분할이며 동일인 확인이 아니다.", ""]
        L += md_table(["지표"] + [f"H{h}" for h in hz], rows) + [""]
    # 5. 환자별
    P0 = PT[(PT.cond_set == main_cs) & (PT.group_scheme == main_sc) & (PT.model == "lr")]
    L += ["## 5. 환자별 LOSO 성능(주 분석, LR)", "",
          f"- 상태: 정상 = 양성·음성 있고 사건 >= {MIN_EVENTS_STABLE}, 불안정 = 사건 1~2(학습·평가에서 제외하지 않음), 평가 불가 = 양성 또는 음성 없음.", ""]
    pats = sorted(P0.patient.unique())
    rows = [[p] + [(lambda r: f"{fmt_int(r.n_pos)} / {fmt_int(r.n_neg)} / {fmt_int(r.n_events)}")(P0[(P0.patient == p) & (P0.horizon == h)].iloc[0])
                   for h in hz] for p in pats]
    L += ["### 양성 창 / 음성 창 / 사건", ""] + md_table(["환자"] + [f"H{h}" for h in hz], rows) + [""]
    for mk in ("auroc", "auprc", "lift"):
        rows = []
        for p in pats:
            row = [p]
            for h in hz:
                r = P0[(P0.patient == p) & (P0.horizon == h)].iloc[0]
                row.append(cell_with_status(fmt_num(r[mk], METRIC_ND[mk]), r.status) + (f" ({r.reason})" if r.status == STATUS_NOT_EVAL else ""))
            rows.append(row)
        L += [f"### 환자별 {METRIC_LABELS[mk]}", ""] + md_table(["환자"] + [f"H{h}" for h in hz], rows) + [""]
    # 6. 라벨 섞기
    L += ["## 6. 라벨 섞기 대조(주 분석, 10 ID, LR)", "",
          "- 방식: 환자마다 시간순으로 정렬한 창 라벨을 무작위 거리(창 수의 10~90%)만큼 원형 이동한 뒤 같은 LOSO 학습·평가를 반복.",
          "- 보존: 환자별 양성 수, 사건 덩어리(연속 양성 창) 길이, 특징의 시간 구조. 끊는 것: 사건과 특징의 실제 시간 대응.",
          "- 한계: 원형 이동 경계에서 덩어리 하나가 둘로 나뉠 수 있고, 창 사이 시간 간격(ECG 공백)은 반영하지 않는다.",
          "- 용도: 무작위 기준 분포와 실제 값 비교. 개별 실행의 통과·실패 기준이 아니며, 이 대조만으로 데이터 누출이 없다고 단정하지 않는다.", ""]
    rows = [[f"H{r.horizon}", METRIC_LABELS[r.metric], fmt_num(r.observed, METRIC_ND[r.metric]), fmt_num(r.null_mean, METRIC_ND[r.metric]),
             f"[{fmt_num(r.null_lo, METRIC_ND[r.metric])}, {fmt_num(r.null_hi, METRIC_ND[r.metric])}]", fmt_num(r.share_null_ge_observed, 3), fmt_int(r.n_null)]
            for r in SS.itertuples()]
    L += md_table(["지평", "지표", "실제 값", "섞기 평균", "섞기 95% 범위", "섞기 >= 실제 비율", "섞기 횟수"], rows) + [""]
    # 7. 부트스트랩 실패
    bf = S[S.boot_n_fail > 0]
    L += ["## 7. 부트스트랩 계산 불가 반복", ""]
    L += (md_table(["조건", "지평", "모델", "실패 반복", "사유"], [[RUN_LABELS.get((r.cond_set, r.group_scheme), r.cond_set), f"H{r.horizon}",
                                                               MODEL_LABELS[r.model], fmt_int(r.boot_n_fail), r.boot_fail_reason] for r in bf.itertuples()])
          if len(bf) else [f"- 모든 조합에서 {info['n_boot']}회 모두 계산 가능(실패 0)."]) + [""]
    # 8. 검사
    L += ["## 8. 검사", ""] + md_table(["check", "target", "expected", "got", "ok"],
                                        [[r.check, r.target, r.expected, r.got, r.ok] for r in CK.itertuples()]) + [""]
    # 그림
    figs = _baseline_figures(out / "figures", S, P0, SN, SS, info)
    L += ["## 9. 그림", ""] + [f"- `figures/{f.name}`: {d}" for f, d in figs] + [""]
    L += ["## 10. 해석 주의", "",
          "- 수치는 탐색 결과이며 임상 성능이 아니다. 최종 지평·모델·특징은 이후 단계와 사전 기준으로 정한다.",
          "- 지평마다 양성 비율이 달라 AUPRC를 지평 간에 그대로 비교하지 않는다(lift·AUROC와 함께).",
          "- 환자별 값이 '불안정'인 환자는 사건 1~2개라 값의 변동이 크다."]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def _baseline_figures(fd, S, P0, SN, SS, info):
    """기준 모델 그림. 출력: [(경로, 설명)]."""
    hz = info["horizons"]
    main_cs, main_sc = info["runs"][0]
    metrics = [("auroc", "AUROC"), ("auprc", "AUPRC"), ("lift", "AUPRC lift")]

    def pts(cs, sc, model):
        g = S[(S.cond_set == cs) & (S.group_scheme == sc) & (S.model == model)].set_index("horizon")
        return {mk: [(g.loc[h, mk], g.loc[h, f"{mk}_lo"], g.loc[h, f"{mk}_hi"]) if h in g.index else None for h in hz] for mk, _ in metrics}
    prev = S[(S.cond_set == main_cs) & (S.group_scheme == main_sc) & (S.model == "lr")].set_index("horizon")
    ref = {"auroc": (0.5, "무작위 기준(0.5)"), "auprc": ([prev.loc[h, "prevalence"] for h in hz], "양성 비율(무정보)"), "lift": (1.0, "무작위 기준(1)")}
    out = []
    p1 = plot_metric_by_horizon(fd / "fig1_main_metrics_by_horizon.png",
                                [dict(name="LR(주 분석, 10 ID)", color=COLORS["series"][0], points=pts(main_cs, main_sc, "lr")),
                                 dict(name="무정보 기준선(폴드 양성 비율)", color=COLORS["baseline"], dashed=True, points=pts(main_cs, main_sc, "prior"))],
                                hz, metrics, ref, "지평별 성능(주 분석, 점 = 통합 추정, 막대 = 환자 부트스트랩 95% 구간)")
    out.append((p1, "지평별 AUROC·AUPRC·lift(주 분석 LR, 무정보 기준 점선)"))
    ser = [dict(name=RUN_LABELS.get(k, k[0]), color=COLORS["series"][i % 4], points=pts(k[0], k[1], "lr")) for i, k in enumerate(map(tuple, info["runs"]))]
    p2 = plot_metric_by_horizon(fd / "fig2_sensitivity_by_horizon.png", ser, hz, metrics, {"auroc": (0.5, "무작위 기준(0.5)"), "lift": (1.0, "무작위 기준(1)")},
                                "그룹·라벨·음성 정의 민감도(LR)")
    out.append((p2, "그룹·라벨·음성 정의별 LR 성능 비교(AUPRC는 조건마다 양성 비율이 다름)"))
    p3 = plot_patient_metric(fd / "fig3_patient_auroc.png", P0, hz, "auroc", 0.5, "환자별 AUROC(주 분석 LR, 빈 점 = 불안정)")
    out.append((p3, "환자별 AUROC"))
    p4 = plot_patient_metric(fd / "fig4_patient_lift.png", P0, hz, "lift", 1.0, "환자별 AUPRC lift(주 분석 LR, 빈 점 = 불안정)")
    out.append((p4, "환자별 AUPRC lift"))
    obs = {(r.metric, r.horizon): r.observed for r in SS.itertuples()}
    p5 = plot_null_vs_observed(fd / "fig5_shuffle_null.png", SN, obs, hz, metrics, "라벨 섞기 분포 대비 실제 값(주 분석 LR)")
    out.append((p5, "라벨 섞기 분포(상자)와 실제 값(마름모)"))
    return out


# ============================================================ 2차 모델 비교 보고서(2026-11-21 추가, 위 함수는 변경 없음)
COMPARE_MODEL_LABELS = {"lr_fixed": "고정 LR", "lr_tuned": "튜닝 LR", "rf": "Random Forest", "lgbm": "LightGBM"}
REP_LABELS = {"A": "A 절댓값", "B": "B 변화량", "C": "C 결합"}


def _combo_label(model, rep):
    return f"{COMPARE_MODEL_LABELS.get(model, model)} {rep}"


def write_compare_report(out, S, PT, SEL, TM, CK, RP, info):
    """2차 모델 비교 보고서(주 지표 = 환자 평균 AUROC, 통합 지표는 보조).
    입력: compare_core 결과 표들, 검사표 CK, 기존 LR 재현표 RP, 실행 정보 info. 출력: 없음(report.md, figures/ 저장)."""
    hz = info["horizons"]
    models = [m for m in info["models"]]
    reps = info["reps"]
    learned = [m for m in models if m != "lr_fixed"]
    bold = len(learned) >= 2
    L = [f"# 2차 모델 비교 ({info['tag']})", ""]
    if info.get("trial"):
        L += [f"> 시험 실행: 외부 폴드를 환자 {info.get('test_patients')}가 든 폴드로 제한. 성능 값은 전체 LOSO 결과가 아니며 해석·선택에 쓰지 않는다.", ""]
    L += [f"검사 {info['checks_pass']}/{info['checks_total']} 통과, 실행 {info['seconds']}초. 분할 {', '.join(info['schemes'])}, "
          f"지평 {', '.join(f'H{h}' for h in hz)}, 모델 {', '.join(COMPARE_MODEL_LABELS.get(m, m) for m in models)}, 표현 {', '.join(reps)}, "
          f"부트스트랩 {info['n_boot']}회(기준 결과 환자 표본 재사용). 비교 기준 = {info['reference']}.", "",
          "> 주 지표는 환자 평균 AUROC(평가 가능 환자, 불안정 포함·평가 불가 제외). 통합 AUROC·AUPRC·lift는 보조(LOSO에서 환자 간 점수 수준 차이가 섞임, v25).",
          "> 굵은 글씨는 같은 지평·표현 안 학습 모델 점 추정 최고값 표시일 뿐 통계적 우월을 뜻하지 않는다." if bold else "", "",
          "## 해석 주의(먼저 읽기)", "",
          f"- 이 보고서는 모델 {len(models)} x 표현 {len(reps)} x 지평 {len(hz)} = {len(models) * len(reps) * len(hz)}조합(분할마다)을 함께 비교한다. "
          "여러 조합 중 가장 높은 값 하나는 우연으로도 높게 나올 수 있으므로, 최고 조합 하나만으로 성능 개선을 주장하지 않는다. "
          "다중 비교 보정은 하지 않았고 95% 구간은 조합마다 따로 계산했다.",
          "- 부트스트랩 구간은 고정된 외부 평가 예측에서 환자를 다시 뽑아 얻은 환자 간 변동만 반영한다. 모델 재학습·내부 선택의 불확실성은 포함하지 않는다.",
          f"- 평가 환자는 {PT['patient'].nunique() if len(PT) else 0}명이고 환자별 사건 수가 "
          f"{int(PT['n_events'].min()) if len(PT) else 0}~{int(PT['n_events'].max()) if len(PT) else 0}개라 환자별 값의 흔들림이 크다"
          f"(5절, 사건 {MIN_EVENTS_STABLE}개 미만 = 불안정).",
          "- 결과는 예측 가능성의 경향을 보는 탐색 단계이며 임상 성능 주장이 아니다.", ""]
    pr = info.get("primary")
    if pr:
        # 사전 지정 주 비교(CJ 2026-11-21, v30): 결과를 보기 전에 정한 비교 하나만 주 결과로 해석
        L += ["## 주 비교(사전 지정, 학습 전 결정)", "",
              f"- 비교: H{pr['horizon']} {COMPARE_MODEL_LABELS.get(pr['model'], pr['model'])}(표현 {pr['rep']}) vs "
              f"{COMPARE_MODEL_LABELS.get(pr['ref_model'], pr['ref_model'])}(표현 {pr['ref_rep']}), 분할 {pr['scheme']}. "
              "목적 = 개인 기준선 HRV 변화량 추가 효과. 나머지 비교는 모두 탐색적이며 다중 비교 보정 없이 유의성·예측 성공을 확정하지 않는다.", ""]
        g = S[(S.group_scheme == pr["scheme"]) & (S.horizon == pr["horizon"])]
        a = g[(g.model == pr["model"]) & (g.rep == pr["rep"])]
        b = g[(g.model == pr["ref_model"]) & (g.rep == pr["ref_rep"])]
        if len(a) and len(b) and "d_macro_auroc" in a.columns:
            a, b = a.iloc[0], b.iloc[0]
            L += md_table(["값", "결과"], [
                ["환자 평균 AUROC(비교 대상)", fmt_ci(a.macro_auroc, a.macro_auroc_lo, a.macro_auroc_hi, 3) or NA],
                ["환자 평균 AUROC(기준)", fmt_ci(b.macro_auroc, b.macro_auroc_lo, b.macro_auroc_hi, 3) or NA],
                ["차이(비교 - 기준) [같은 환자 표본 짝 95% 구간]", fmt_ci(a.d_macro_auroc, a.d_macro_auroc_lo, a.d_macro_auroc_hi, 3) or NA],
                ["유효 부트스트랩 반복", fmt_int(a.d_boot_n_ok)],
                ["환자별 AUROC 높음 / 낮음 / 짝 환자", f"{int(a.patients_higher)} / {int(a.patients_lower)} / {int(a.paired_patients)}"],
                ["통합 AUROC 차이(보조)", fmt_ci(a.d_auroc, a.d_auroc_lo, a.d_auroc_hi, 3) or NA]]) + [""]
        else:
            L += ["주 비교 조합이 이 실행에 없다(N/A).", ""]
    L += ["## 1. 데이터량", ""]
    for sc in info["schemes"]:
        g = S[(S.group_scheme == sc) & (S.model == models[0]) & (S.rep == reps[0])].set_index("horizon")
        L += [f"분할 {sc}:", ""]
        L += md_table(["지평", "평가 창", "양성 창", "양성 비율", "사건", "환자", "평가 가능", "불안정", "평가 불가", "외부 폴드"],
                      [[f"H{h}", fmt_int(g.loc[h, "n_rows"]), fmt_int(g.loc[h, "n_pos"]), fmt_pct(g.loc[h, "n_pos"] / g.loc[h, "n_rows"]),
                        fmt_int(g.loc[h, "n_events"]), g.loc[h, "n_patients"], g.loc[h, "n_patients_evaluable"], g.loc[h, "n_patients_unstable"],
                        g.loc[h, "n_patients_not_eval"], g.loc[h, "n_outer_folds"]] for h in hz if h in g.index])
        L += [""]
    L += ["모든 모델·표현은 같은 평가 창을 쓴다(검사 `same_eval_windows`). 평가 창·양성 수는 기준 모델(v23)과 같다(8절 재현 표).", ""]

    def table(sc, metric, nd):
        rows = []
        for h in hz:
            for rep in reps:
                g = S[(S.group_scheme == sc) & (S.horizon == h) & (S.rep == rep)].set_index("model")
                cells, vals = [], []
                for m in models:
                    if m not in g.index:
                        cells.append(NA)
                        vals.append(np.nan)
                        continue
                    r = g.loc[m]
                    c = fmt_ci(r[metric], r.get(f"{metric}_lo"), r.get(f"{metric}_hi"), nd) or NA
                    cells.append(c)
                    vals.append(r[metric] if m != "lr_fixed" else np.nan)
                cells = bold_best(cells, vals, bold)
                rows.append([f"H{h}", REP_LABELS.get(rep, rep)] + cells)
        return md_table(["지평", "표현"] + [COMPARE_MODEL_LABELS.get(m, m) for m in models], rows)

    L += ["## 2. 주 지표: 환자 평균 AUROC [95% 부트스트랩 구간]", ""]
    for sc in info["schemes"]:
        L += [f"분할 {sc}:", ""] + table(sc, "macro_auroc", 3) + [""]
    L += [f"## 3. 기존 고정 LR(표현 A) 대비 환자 평균 AUROC 차이 [같은 환자 표본 짝 95% 구간] / 환자별 높음·낮음 수", ""]
    for sc in info["schemes"]:
        rows = []
        for h in hz:
            for rep in reps:
                g = S[(S.group_scheme == sc) & (S.horizon == h) & (S.rep == rep)].set_index("model")
                cells = []
                for m in models:
                    if m not in g.index or "d_macro_auroc" not in g.columns:
                        cells.append(NA)
                        continue
                    r = g.loc[m]
                    if m == "lr_fixed" and rep == "A":
                        cells.append("기준")
                        continue
                    c = fmt_ci(r["d_macro_auroc"], r["d_macro_auroc_lo"], r["d_macro_auroc_hi"], 3)
                    cells.append(f"{c} / {int(r['patients_higher'])}·{int(r['patients_lower'])}" if c else NA)
                rows.append([f"H{h}", REP_LABELS.get(rep, rep)] + cells)
        L += [f"분할 {sc}:", ""] + md_table(["지평", "표현"] + [COMPARE_MODEL_LABELS.get(m, m) for m in models], rows) + [""]
    L += ["## 4. 보조 지표", ""]
    for sc in info["schemes"]:
        rows = []
        for h in hz:
            for rep in reps:
                for m in models:
                    g = S[(S.group_scheme == sc) & (S.horizon == h) & (S.rep == rep) & (S.model == m)]
                    if g.empty:
                        continue
                    r = g.iloc[0]
                    rows.append([f"H{h}", rep, COMPARE_MODEL_LABELS.get(m, m), fmt_ci(r.auroc, r.auroc_lo, r.auroc_hi, 3) or NA,
                                 fmt_ci(r.auprc, r.auprc_lo, r.auprc_hi, 3) or NA, fmt_pct(r.prevalence), fmt_ci(r.lift, r.lift_lo, r.lift_hi, 2) or NA,
                                 f"{fmt_num(r.macro_auprc, 3) or NA} / {fmt_num(r.median_auprc, 3) or NA}",
                                 f"{fmt_num(r.macro_lift, 2) or NA} / {fmt_num(r.median_lift, 2) or NA}"])
        L += [f"분할 {sc}:", ""] + md_table(["지평", "표현", "모델", "통합 AUROC", "통합 AUPRC", "양성 비율", "통합 lift",
                                               "환자 AUPRC 평균/중앙값", "환자 lift 평균/중앙값"], rows) + [""]
    L += ["환자별 AUROC 분포(평가 가능 환자):", ""]
    for sc in info["schemes"]:
        rows = []
        for h in hz:
            for rep in reps:
                for m in models:
                    g = S[(S.group_scheme == sc) & (S.horizon == h) & (S.rep == rep) & (S.model == m)]
                    if g.empty or "median_auroc" not in g.columns:
                        continue
                    r = g.iloc[0]
                    rows.append([f"H{h}", rep, COMPARE_MODEL_LABELS.get(m, m), fmt_num(r.median_auroc, 3) or NA, fmt_num(r.sd_auroc, 3) or NA,
                                 f"{fmt_num(r.min_auroc, 3) or NA}~{fmt_num(r.max_auroc, 3) or NA}",
                                 f"{int(r.n_patients_evaluable)} / {int(r.n_patients_unstable)} / {int(r.n_patients_not_eval)}"])
        L += [f"분할 {sc}:", ""] + md_table(["지평", "표현", "모델", "중앙값", "표준편차", "최소~최대", "평가 가능/불안정/평가 불가"], rows) + [""]
    L += ["## 5. 환자별 창·사건 수와 AUROC(평가 불가 = 상태 표시, 불안정 = 값 뒤 표시)", ""]
    for sc in info["schemes"]:
        for h in hz:
            g = PT[(PT.group_scheme == sc) & (PT.horizon == h)]
            if g.empty:
                continue
            st0 = g[(g.model == models[0]) & (g.rep == reps[0])].sort_values("patient")
            L += [f"분할 {sc} H{h} 환자별 창·사건:", ""]
            L += md_table(["환자", "양성 창", "음성 창", "사건", "상태", "사유"],
                          [[r.patient, fmt_int(r.n_pos), fmt_int(r.n_neg), int(r.n_events), r.status, r.reason if isinstance(r.reason, str) else ""]
                           for r in st0.itertuples()]) + [""]
            cols = [(m, rep) for rep in reps for m in models]
            rows = []
            for p in sorted(g.patient.unique()):
                row = [p]
                for m, rep in cols:
                    x = g[(g.patient == p) & (g.model == m) & (g.rep == rep)]
                    row.append(cell_with_status(fmt_num(x.auroc.iloc[0], 3), x.status.iloc[0]) if len(x) else NA)
                rows.append(row)
            L += [f"분할 {sc} H{h} 환자별 AUROC:", ""]
            L += md_table(["환자"] + [_combo_label(m, rep) for m, rep in cols], rows) + [""]
    L += ["## 6. 내부 선택 설정(외부 폴드별 선택 후보 빈도)", "",
          "선택 규칙: 내부 GroupKFold 3겹의 평가 가능한 검증 환자별 AUROC 산술평균이 가장 높은 후보(동점 = 목록 앞쪽). "
          "평가 가능한 내부 검증 환자가 없으면 첫 후보 + '근거 없음' 표시(값 대체 없음).", ""]
    if len(SEL):
        bcol = "selection_basis" if "selection_basis" in SEL.columns else None
        keys = ["group_scheme", "horizon", "rep", "model", "params"] + ([bcol] if bcol else [])
        sel = SEL[SEL.model != "lr_fixed"].groupby(keys).size().reset_index(name="n_folds")
        L += md_table(["분할", "지평", "표현", "모델", "선택 설정", "근거", "폴드 수"],
                      [[r.group_scheme, f"H{r.horizon}", r.rep, COMPARE_MODEL_LABELS.get(r.model, r.model), r.params,
                        getattr(r, "selection_basis", ""), r.n_folds] for r in sel.itertuples()])
    L += ["", "## 7. 실행 시간(초)", ""]
    if len(TM):
        tm = TM.groupby("model")[["n_fits", "fit_s", "wall_s", "boot_s"]].sum().reindex([m for m in models if m in set(TM.model)]).reset_index()
        L += md_table(["모델", "적합 수", "적합 시간", "전체(내부 포함)", "부트스트랩"],
                      [[COMPARE_MODEL_LABELS.get(r.model, r.model), fmt_int(r.n_fits), f"{r.fit_s:.1f}", f"{r.wall_s:.1f}", f"{r.boot_s:.1f}"] for r in tm.itertuples()])
    L += ["", "## 8. 기존 고정 LR 재현(표현 A, 모든 외부 폴드)", ""]
    if len(RP):
        L += md_table(["분할", "지평", "값", "기준", "새 값", "절대 차이"],
                      [[r.group_scheme, f"H{r.horizon}", r.metric, r.baseline, r.new, f"{r.abs_diff:.1e}"] for r in RP.itertuples()])
    L += ["", "## 9. 검사", ""]
    L += md_table(["검사", "대상", "기대", "결과", "통과"], [[r.check, r.target, r.expected, r.got, "OK" if r.ok else "실패"] for r in CK.itertuples()])
    L += ["", "## 10. 누출 방지와 한계", "",
          "- 외부 평가 환자는 내부 선택·모집단 중앙값·표준화에 쓰지 않는다(폴드마다 검사). 내부 GroupKFold 3겹은 외부 학습 환자 안에서만 나눈다.",
          "- ECG 창 = 5분 [w0, w0+5분), 예측 시점 = 창 종료 시각, 라벨 = (t, t+H] 신규 사건 시작. 개인 기준선 이력은 t - 5분 이전에 끝난 층 A 창만(v28 확인).",
          "- 모델 입력은 HRV 특징·변화량만(CGM·라벨·식사·인슐린·활동 미사용).",
          "- 한계: ECG–CGM 분 단위 시간 동기화는 독립적으로 검증되지 않았다. 이웃 창은 같은 사건을 공유해 독립 표본이 아니다(실질 표본 = 사건·환자).",
          "- 부트스트랩 구간은 고정된 LOSO 예측의 환자 재표본이라 모델 재학습 변동을 반영하지 않는다. 환자 10명이라 구간이 넓다.",
          "- 통합 지표는 폴드·환자 간 점수 수준 차이가 섞인다(v25). 임계값 지표·사건 단위 지표는 계산하지 않았다(N/A).",
          "- 데이터: PhysioCGM 층 A·M0만, 환자 10명. 층 B·새 HRV 특징·24시간 이동 기준선은 이 비교에 포함하지 않았다.",
          "- 후속 평가 항목(이번 미구현): 사건 단위 경고 성능(사건 검출률·선행 시간), ECG 시간당 오경보 빈도, 임계값 규칙(학습 환자 안에서 결정).", ""]
    figs = _compare_figures(out / "figures", S, info)
    L += ["## 11. 그림", ""] + [f"- `figures/{p.name}`: {d}" for p, d in figs]
    (out / "report.md").write_text("\n".join(x for x in L) + "\n", encoding="utf-8")


def _compare_figures(fd, S, info):
    """표현별 그림: 환자 평균 AUROC와 기존 LR 대비 차이(지평별, 모델 = 계열). 출력: [(경로, 설명)]."""
    hz = info["horizons"]
    sc = info["schemes"][0]
    out = []
    for k, rep in enumerate(info["reps"]):
        series = []
        for j, m in enumerate(info["models"]):
            g = S[(S.group_scheme == sc) & (S.rep == rep) & (S.model == m)].set_index("horizon")
            if g.empty:
                continue
            pts = {"macro_auroc": [(g.loc[h, "macro_auroc"], g.loc[h, "macro_auroc_lo"], g.loc[h, "macro_auroc_hi"]) if h in g.index else None for h in hz]}
            if "d_macro_auroc" in g.columns:
                pts["d_macro_auroc"] = [(g.loc[h, "d_macro_auroc"], g.loc[h, "d_macro_auroc_lo"], g.loc[h, "d_macro_auroc_hi"]) if h in g.index else None for h in hz]
            series.append(dict(name=COMPARE_MODEL_LABELS.get(m, m), color=COLORS["series"][j % 4], dashed=(m == "lr_fixed"), points=pts))
        p = plot_metric_by_horizon(fd / f"fig{k + 1}_rep{rep}_macro_auroc.png", series, hz,
                                   [("macro_auroc", "환자 평균 AUROC"), ("d_macro_auroc", "고정 LR(A) 대비 차이")],
                                   ref_lines={"macro_auroc": (0.5, "무작위 기준(0.5)"), "d_macro_auroc": (0.0, "차이 0")},
                                   title=f"표현 {REP_LABELS.get(rep, rep)} ({sc}, 점 = 추정, 막대 = 환자 부트스트랩 95% 구간)", legend_out=True)
        out.append((p, f"표현 {rep}: 모델별 환자 평균 AUROC와 고정 LR(A) 대비 짝 차이"))
    return out


def selftest():
    """형식·상태·강조 규칙 확인. 실패가 있으면 1."""
    fails = []

    def ok(name, cond):
        print(("[OK] " if cond else "[실패] ") + name)
        if not cond:
            fails.append(name)
    ok("소수 셋째 자리", fmt_num(0.61249, 3) == "0.612")
    ok("신뢰구간 형식", fmt_ci(0.612, 0.5512, 0.6678, 3) == "0.612 [0.551, 0.668]")
    ok("구간 없음 -> 점 추정만", fmt_ci(0.612, None, float("nan"), 3) == "0.612")
    ok("천 단위 쉼표", fmt_int(20189) == "20,189")
    ok("양성 비율 %", fmt_pct(0.017897) == "1.79%")
    ok("결측 -> 빈 문자열(대체 없음)", fmt_num(float("nan"), 3) == "" and fmt_int(None) == "")
    ok("상태: 사건 3 = 정상", patient_status(10, 100, 3)[0] == STATUS_OK)
    ok("상태: 사건 2 = 불안정", patient_status(5, 100, 2)[0] == STATUS_UNSTABLE)
    ok("상태: 양성 없음 = 평가 불가 + 사유", patient_status(0, 100, 0) == (STATUS_NOT_EVAL, "양성 창 없음"))
    ok("상태: 음성 없음 = 평가 불가", patient_status(5, 0, 3)[0] == STATUS_NOT_EVAL)
    ok("칸: 불안정 표시, 빈 값 = N/A", cell_with_status("0.700", STATUS_UNSTABLE) == "0.700 (불안정)" and cell_with_status("", STATUS_OK) == NA)
    ok("강조 끔 -> 그대로", bold_best(["a", "b"], [0.6, 0.7], False) == ["a", "b"])
    ok("강조 켬 -> 최고만 굵게", bold_best(["a", "b"], [0.6, 0.7], True) == ["a", "**b**"])
    n = 13
    print(f"selftest {('통과' if not fails else '실패')}: {n - len(fails)}/{n}")
    return 1 if fails else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(selftest())
    print("사용법: model_report.py selftest (다른 스크립트에서 import해 사용)")
