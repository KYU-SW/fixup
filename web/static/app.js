// GLUVI 웹앱 v2 화면 스크립트. 가상 수치를 만들지 않는다: 추론 전에는 값 대신 상태만 보인다.
// 2026-11-30 최종 개선: 메뉴 4개(대시보드, ECG·HRV 분석, 예측 결과 검증, 모델 성능 분석). 환자 데이터는 대시보드(조건 막대·환자 기록 개요)와
// 모델 성능 분석(데이터셋 구성)으로 옮겼다. 예전 주소 #signal -> #ecg, #patients -> #dashboard(환자 기록 개요 펼침)로 이어 준다.
"use strict";
// U4: 화면 스크립트 오류 기록(자동 점검 출력에 포함, 화면에는 보이지 않음)
const PAGE_ERRORS = [];
window.addEventListener("error", (e) => PAGE_ERRORS.push(String(e.message || e)));
window.addEventListener("unhandledrejection", (e) => PAGE_ERRORS.push("promise: " + String((e.reason && e.reason.message) || e.reason)));
const HORIZONS = [15, 30, 45, 60];
const MODELS = [["lr_fixed", "고정 Logistic Regression"], ["lr_tuned", "튜닝 Logistic Regression"], ["rf", "Random Forest"],
  ["xgb", "XGBoost"], ["lgbm", "LightGBM"]];
const st = { status: null, patient: null, set: "M0", model: "lr_fixed", grid: null, wi: 0, pred: {} };   // 기본 = 사전 지정 H30 고정 LR, M0
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// U4: 응답이 없으면 90초 뒤 끊고, 사람이 읽을 수 있는 오류 문장으로 바꾼다(원문은 괄호에 남김)
const API_LOG = {};   // 점검용: 경로별 요청 수(쿼리 포함). 중복·반복 요청 확인에 쓴다
async function api(path, opt) {
  API_LOG[path] = (API_LOG[path] || 0) + 1;
  if (AUDIT === "race") await auditDelay(path);
  if (AUDIT === "error" && /\/api\/(eval\/verify|infer\/predict)/.test(path)) throw new Error("점검용 강제 오류(?audit=error)");
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), 90000);
  let r;
  try { r = await fetch(path, Object.assign({ signal: ctl.signal }, opt || {})); }
  catch (e) {
    throw new Error(e.name === "AbortError" ? "서버 응답이 90초 안에 오지 않았습니다. 잠시 뒤 다시 시도하세요."
      : "서버에 연결할 수 없습니다. 웹앱 서버가 켜져 있는지 확인한 뒤 다시 시도하세요.");
  } finally { clearTimeout(timer); }
  if (!r.ok) {
    const t = await r.text();
    if (r.status === 501) { let d = t; try { d = JSON.parse(t).detail; } catch (_) {} throw new Error(String(d)); }   // Demo Mode: 시연 미지원 사유를 그대로 보인다
    throw new Error(r.status === 503 ? `서버가 아직 자료를 준비하는 중입니다. 잠시 뒤 다시 시도하세요. (${r.status})` : `서버 오류 ${r.status}: ${t.slice(0, 200)}`);
  }
  return r.json();
}
// U4: 빠른 연속 조작에서 늦게 온 이전 응답이 최신 선택을 덮지 않게 화면마다 요청 번호를 매긴다
const seq = {};
const ticket = (k) => (seq[k] = (seq[k] || 0) + 1);
const isStale = (k, t) => seq[k] !== t;
// 로딩 표시: 화면(section)마다 진행 중 요청 수를 세어 150ms 넘게 걸릴 때만 옅게 만든다.
// 2026-11-30 수정(상단 막대가 계속 도는 문제): 전에는 요청마다 150ms 타이머가 막대 수(LOADS)를 +1 했는데,
// 줄이는 것은 그 화면의 마지막 요청이 끝날 때 한 번뿐이었다. 같은 화면에서 느린 요청이 2개 겹치면 +2 / -1로 LOADS가 1에 남아
// 막대가 영원히 켜져 있었다(?audit=loadbar로 재현: 끝난 뒤 LOADS 1). 반대로 빠른 요청은 +0 / -1로 다른 화면의 수를 깎았다.
// 이제 화면 하나는 '보이는 로딩 상태'를 한 번만 켜고(_lb 표시) 끌 때도 그 표시가 있을 때만 한 번 끈다.
async function busy(pageId, promise) {
  const el = $(pageId);
  el._busy = (el._busy || 0) + 1;
  if (!el._lb && !el._lbTimer) {
    el._lbTimer = setTimeout(() => {
      el._lbTimer = null;
      if (el._busy && !el._lb) { el._lb = true; el.setAttribute("aria-busy", "true"); loadbar(1); }
    }, 150);
  }
  try { return await promise; } finally {
    el._busy -= 1;
    if (!el._busy) {
      clearTimeout(el._lbTimer); el._lbTimer = null;
      el.removeAttribute("aria-busy");
      if (el._lb) { el._lb = false; loadbar(-1); }
    }
  }
}
// 상단 로딩 막대: 보이는 로딩 상태인 화면이 하나라도 있으면 보인다(화면당 최대 1)
let LOADS = 0;
function loadbar(d) {
  LOADS = Math.max(0, LOADS + (d > 0 ? 1 : -1));
  const b = $("loadbar"); if (b) b.classList.toggle("on", LOADS > 0);
}
function retryBox(msg, fnName) {
  return `<div class="err-box"><p class="v-line">${esc(msg)}</p><button type="button" class="btn-retry" data-retry="${fnName}">다시 시도</button></div>`;
}
document.addEventListener("click", (e) => {
  if (!(e.target instanceof Element)) return;   // 문서·글자 노드에서 온 클릭(그래프 끌기 끝 등)은 무시
  const b = e.target.closest("[data-retry]");
  if (!b) return;
  ({ all: () => renderAll(), verify: () => renderVerify().catch(verifyError), perf: () => initPerf().catch(perfError),
    patients: () => renderPatients().catch(patientsError), signal: () => sst.cur && loadSignal(sst.cur), ext: () => renderExternal() })[b.dataset.retry]();
});

// ---------------------------------------------------------------- 페이지 전환
// U4: 화면 선택 상태를 주소에 둔다. 상태가 바뀌면 지금 주소를 바꿔 쓰고(replaceState, 기록 추가 없음),
// 메뉴 이동은 새 기록이라 뒤로 가기는 이전 화면의 그 상태로 돌아간다. 새로고침·딥링크는 route()가 주소를 읽어 맞춘다.
const PAGES = ["dashboard", "ecg", "verify", "performance"];
const ALIAS = { signal: "ecg", patients: "dashboard" };   // 예전 메뉴 주소(딥링크 호환)
function pageNow() { let p = (location.hash || "#dashboard").slice(1).split("?")[0]; p = ALIAS[p] || p; return PAGES.includes(p) ? p : "dashboard"; }
function stateQuery(page) {
  const q = new URLSearchParams();
  if (page === "performance") {
    q.set("tab", pst.tab); q.set("set", pst.sel.set); q.set("model", pst.sel.model); q.set("h", pst.sel.horizon); q.set("ev", pst.ev); q.set("metric", pst.metric); q.set("r", pst.r);
    return q;
  }
  q.set("set", st.set); q.set("model", st.model);
  if (page === "dashboard" && st.grid) { q.set("t", String(tEnd(st.grid[st.wi]))); if (st.dash.sel) q.set("h", st.dash.sel.H); if (st.dash.run) q.set("run", "1"); }
  if (page === "verify") { q.set("vt", vst.tab); q.set("h", vst.h); q.set("r", vst.r); if (vst.sel) q.set("t", String(vst.sel)); }
  if (page === "ecg" && sst.cur) { q.set("case", sst.cur.name); if (sst.cur.dash) q.set("t", String(sst.cur.t)); }
  return q;
}
// 사이드 메뉴 이동 때 지금 조건을 함께 넘긴다(2026-11-30 3차). 전에는 '#ecg'·'#verify'만 열려,
// 대시보드에서 시각을 바꾼 뒤 메뉴를 누르면 ECG·검증 화면이 이전 시각을 그대로 보이는 경우가 있었다.
// 기준 = 대시보드의 집합·모델·예측 기준 시각(st.wi). 검증의 지평·불응기·탭과 성능 분석의 탭 조건은 각 화면 것을 유지한다.
function navQuery(page) {
  if (page === "performance" || !st.grid) return stateQuery(page);
  const q = new URLSearchParams();
  q.set("set", st.set); q.set("model", st.model);
  const t = String(tEnd(st.grid[st.wi]));
  if (page === "dashboard") return stateQuery("dashboard");
  if (page === "verify") { q.set("vt", vst.tab); q.set("h", vst.h); q.set("r", vst.r); q.set("t", t); }
  if (page === "ecg") { q.set("case", "대시보드에서 고른 창"); q.set("t", t); }
  return q;
}
document.addEventListener("click", (e) => {
  if (!(e.target instanceof Element)) return;   // 문서·글자 노드에서 온 클릭(그래프 끌기 끝 등)은 무시
  const a = e.target.closest(".side nav a[data-page]");
  if (!a || !st.ready || e.ctrlKey || e.metaKey || e.shiftKey || e.button !== 0) return;
  e.preventDefault();
  location.hash = `#${a.dataset.page}?${navQuery(a.dataset.page).toString()}`;
});
function syncHash() {
  if (!st.ready) return;
  const page = pageNow();
  const h = `#${page}?${stateQuery(page).toString()}`;
  if (location.hash !== h) history.replaceState(null, "", h);
}
// 집합·모델(상단 선택)을 주소에서 읽기. 바뀌었으면 true
function applyGlobalQuery(q) {
  let ch = false;
  const s = q.get("set"), m = q.get("model");
  if (SETS.includes(s) && s !== st.set) { st.set = s; $("sel-set").value = s; ch = true; }
  if (MODELS.some(([k]) => k === m) && m !== st.model) { st.model = m; $("sel-model").value = m; ch = true; }
  return ch;
}
function route() {
  const [page00, qs] = (location.hash || "#dashboard").slice(1).split("?");
  const page0 = ALIAS[page00] || page00;
  const page = PAGES.includes(page0) ? page0 : "dashboard";
  st.query = new URLSearchParams(qs || "");
  if (ALIAS[page00]) {   // 예전 주소: 새 주소로 바꿔 쓰고(기록 추가 없음) 같은 조건으로 연다
    if (page00 === "signal" && st.query.get("case") === null) st.query.set("case", "대시보드에서 고른 창");
    history.replaceState(null, "", `#${page}?${st.query.toString()}`);
    if (page00 === "patients") { const f = $("d-rec-fold"); if (f && !f.open) { f.open = true; } }
  }
  renderCtx(page);
  document.querySelectorAll(".page").forEach((s) => { s.hidden = s.id !== `page-${page}`; });
  document.querySelectorAll(".side nav a").forEach((a) => {
    if (a.dataset.page === page) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  // 숨겨진 화면에서 그린 그래프는 폭이 0이라, 화면이 보일 때 크기를 다시 맞춘다
  if (window.Plotly) document.querySelectorAll(`#page-${page} .js-plotly-plot`).forEach((el) => Plotly.Plots.resize(el));
  if (!st.ready) return;   // 자료 준비가 끝나면 boot()가 다시 부른다
  const q = st.query;
  if (page === "performance") { initPerf().catch(perfError); return; }
  const gch = applyGlobalQuery(q);
  if (page === "verify" || page === "ecg") {
    // 대시보드에서 고른 시각을 다른 메뉴에서도 같은 기준 시각으로 쓴다(주소에 t가 있으면 그 창)
    const t0 = Number(q.get("t")), i0 = t0 ? st.grid.findIndex((g) => tEnd(g) === t0) : -1;
    if (i0 >= 0 && i0 !== st.wi) { st.wi = i0; st.dash.run = false; }
  }
  if (page === "dashboard") {
    const t = Number(q.get("t"));
    const i = t ? st.grid.findIndex((g) => tEnd(g) === t) : -1;
    const wch = i >= 0 && i !== st.wi;
    if (wch) { st.wi = i; st.dash.run = false; }
    const H = Number(q.get("h"));
    if (HORIZONS.includes(H) && (!st.dash.sel || st.dash.sel.H !== H || st.dash.sel.m !== st.model)) st.dash.sel = { m: st.model, H };
    const stale = ($("page-dashboard").dataset.rendered || "").split("|")[2] !== String(tEnd(st.grid[st.wi]));
    if (q.get("run") === "1" && !st.dash.run) { if (gch) renderAll(); runPredict(); }
    else if (gch) renderAll(); else if (wch || stale) renderDashboard().catch(dashError); else syncHash();
  } else if (page === "verify") {
    const vch = applyVerifyQuery();
    if (gch) renderAll(); else if (vch || vst.dirty) { vst.dirty = false; renderVerify().catch(verifyError); } else syncHash();
  } else if (page === "ecg") {
    if (gch) renderAll();
    if (sst.cases) {   // 이미 연 뒤 대시보드에서 다른 시각을 넘기면 그 창으로 다시 계산
      const w = st.grid[st.wi], wantDash = q.get("case") === "대시보드에서 고른 창" || (q.get("case") === null && q.get("t"));
      if (wantDash && (!sst.cur || !sst.cur.dash || sst.cur.t !== tEnd(w))) { $("s-case").value = "dash"; loadSignal({ name: "대시보드에서 고른 창", session: w.session, win: w.win, dash: true, t: tEnd(w) }); }
    }
    initSignal().catch((e) => { $("s-verdict").innerHTML = retryBox(`ECG·HRV 분석을 시작하지 못했습니다. ${e.message}`, "signal"); });
    syncHash();
  } else {
    if (gch) renderAll();
    syncHash();
  }
}

// 상단 조건 표시: 화면마다 지금 쓰는 조건만 보인다(성능 분석은 10명 연구 집계라 시연 환자·시각·상단 선택을 쓰지 않음)
function renderCtx(page) {
  page = page || pageNow();
  const perf = page === "performance";
  ["ctx-time-wrap", "ctx-set-wrap", "ctx-model-wrap"].forEach((id) => { $(id).hidden = perf; });
  $("ctx-perf").hidden = !perf;
  if (st.grid) $("ctx-time").textContent = iso(tEnd(st.grid[st.wi])).slice(0, 16);
}

// ---------------------------------------------------------------- 알림 영역(오류·안내만. 예측 판정은 결과표가 보여 준다)
function setAlert(state, title, msg, meta) {
  const a = $("alert");
  a.querySelectorAll(".btn-retry").forEach((x) => x.remove());   // 이전 오류의 다시 시도 버튼
  a.hidden = state === "idle";
  a.dataset.state = state;
  $("alert-title").textContent = title || "";
  $("alert-msg").textContent = msg || "";
  $("alert-meta").innerHTML = (meta || []).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
}

function modelLabel(m) { return (MODELS.find((x) => x[0] === m) || [m, m])[1]; }

// ---------------------------------------------------------------- 대시보드(2026-11-30 재구성: 조건 선택 -> 예측 실행 -> 모델별 비교)
// 흐름: 환자·날짜·예측 기준 시간(5분 창 끝)을 고른다 -> '저혈당 예측 실행' -> 직전 5분 ECG(원본 파일)와 모델별 창 판정을 보여 준다.
// 값은 서버의 기존 추론(경로 A, 저장 LOSO 묶음)만 쓴다. 묶음이 없는 조합은 '추론 미연동'으로 두고 본실험 점수를 대신 보여 주지 않는다.
// 미래 CGM·라벨은 이 화면에서 읽지 않는다(예측 결과 검증 메뉴 전용).
const wkey = (r) => `${r.session}|${r.record}|${r.win}`;
const pct1 = (v) => (Math.floor(v * 10) / 10).toFixed(1);   // 내림: 반올림으로 100.0이 보이지 않게
const QTEXT = { L0: "L0 기록 이상", L1: "L1 신호 품질 미달", L2: "L2 R피크 판정 실패", L3: "L3 길이 부족" };
const SHORT = { lr_fixed: "고정 LR", lr_tuned: "튜닝 LR", rf: "Random Forest", xgb: "XGBoost", lgbm: "LightGBM" };
// 상태 6종(화면 문구는 이 표 한 곳에서만 정한다). 임계값과 같은 점수는 연구 코드 비교(score >= thr)대로 '임계값 초과'로 분류한다.
const DSTATE = {
  risk: ["임계값 초과", "원점수가 모델 경보 임계값 이상(같은 값 포함, 연구 코드 비교 기준)", "원점수 ≥ 임계값"],
  below: ["임계값 미만", "원점수가 임계값보다 낮음. 저혈당이 없다는 보장이 아님", "원점수 < 임계값"],
  quality: ["분석 불가", "이 5분 창이 ECG 품질 판정을 통과하지 못해 특징·점수를 계산하지 않음", "ECG 품질 미통과"],
  nobundle: ["추론 미연동", "웹앱용 모델을 아직 연결하지 않은 조합. ECG 품질과 무관", "웹 모델 미연결"],
  idle: ["미실행", "조건을 고른 뒤 '저혈당 예측 실행'을 누르면 계산", "실행 전"],
  busy: ["분석 중", "저장 모델로 추론하는 중", "계산 중"],
};
// 집합 설명(입력 구성 표 v90 기준. 정확한 목록은 feature_info.json = 승인 표의 화면용 사본)
const SETINFO = {
  M0: ["기본 HRV 특징 집합", "직전 5분 RR 간격에서 직접 계산한 기본 HRV 5개입니다."],
  M1: ["확장 HRV 특징 집합", "M0 5개에 NeuroKit2로 계산한 시간 영역, 주파수 영역(Welch), 비선형 분석 특징 66개를 더했습니다. 정의상 겹치는 특징 13개는 뺐습니다."],
  M2: ["추가 확장 HRV 특징 집합", "M1 71개에 R피크(박동) 검출이 조금만 달라도 값이 크게 바뀌는 특징 11개를 더했습니다(박동 변형 표준화 변화 0.5 이상, 탐색적 분류)."],
};
const M0INFO = {
  M0_MeanNN: "정상 박동 간격(NN)의 평균(ms). 심박이 빠를수록 작아집니다.",
  M0_SDNN: "NN 간격의 표준편차(ms). 5분 동안의 전체 변동 크기입니다.",
  M0_RMSSD: "이웃한 NN 간격 차이의 제곱평균제곱근(ms). 박동과 박동 사이의 짧은 변화입니다.",
  M0_pNN50: "이웃한 NN 간격 차이가 50 ms를 넘는 비율(%).",
  M0_SD2: "푸앵카레 그림(RR과 다음 RR)의 긴 축 방향 퍼짐(ms). 비교적 긴 변동을 봅니다.",
};
st.dash = { run: false, sel: null, raw: {}, fi: null, pending: 0 };

function loadPredict(set) {
  if (!st.pred[set]) {
    st.pred[set] = api(`/api/infer/predict?set=${set}`).then((P) => { P.row = new Map(P.keys.map((k, i) => [wkey(k), i])); return P; })
      .catch((e) => { delete st.pred[set]; throw e; });
  }
  return st.pred[set];
}
function loadRaw(w) {
  const k = `${w.session}|${w.win}`;
  if (!st.dash.raw[k]) {
    st.dash.raw[k] = api(`/api/infer/raw?session=${encodeURIComponent(w.session)}&win=${w.win}`).catch((e) => { delete st.dash.raw[k]; throw e; });
  }
  return st.dash.raw[k];
}
function loadFeatInfo() {
  if (!st.dash.fiP) st.dash.fiP = api("/static/feature_info.json").then((J) => (st.dash.fi = J)).catch((e) => { st.dash.fiP = null; throw e; });
  return st.dash.fiP;
}
function lastTierA() {
  for (let i = st.grid.length - 1; i >= 0; i--) if (st.grid[i].category === "pass" && st.grid[i].tier === "A") return i;
  return st.grid.length - 1;
}
const dayOf = (w) => iso(tEnd(w)).slice(0, 10);
const winTag = (w) => (w.category !== "pass" ? "품질 미통과" : w.tier === "A" ? "층 A" : "층 B");
// 조합 하나의 상태. P = 그 집합의 추론 결과(없으면 아직 받지 않음). 출력: {state, pct, score, thr, combo}
function readCell(P, m, H, w) {
  const c = P ? P.combos.find((x) => x.model === m && x.horizon === H) : null;
  const linked = P ? !!(c && c.bundle) : !!(st.dash.linked && st.dash.linked.has(`${st.set}|${m}|${H}`));
  if (!linked) return { state: "nobundle", combo: c };
  if (!st.dash.run) return { state: "idle", combo: c };
  if (!P) return { state: "busy", combo: c };
  if (w.category !== "pass") return { state: "quality", combo: c };
  const i = P.row.get(wkey(w));
  if (i === undefined) return { state: "quality", combo: c };
  return { state: c.alarm[i] ? "risk" : "below", pct: c.pct[i], score: c.score[i], thr: c.thr, combo: c };
}

// ① 조건 선택 막대
function fillDates() {
  const days = [...new Set(st.grid.map(dayOf))];
  const cur = dayOf(st.grid[st.wi]);
  $("c-date").innerHTML = days.map((d) => {
    const n = st.grid.filter((w) => dayOf(w) === d), a = n.filter((w) => w.category === "pass" && w.tier === "A").length;
    return `<option value="${d}"${d === cur ? " selected" : ""}>${d} (창 ${n.length}, 층 A ${a})</option>`;
  }).join("");
}
function fillTimes() {
  const d = dayOf(st.grid[st.wi]);
  $("c-time").innerHTML = st.grid.map((w, i) => [w, i]).filter(([w]) => dayOf(w) === d)
    .map(([w, i]) => `<option value="${i}"${i === st.wi ? " selected" : ""}>${hmOnly(tEnd(w))}  ${winTag(w)}</option>`).join("");
}
// 환자 기록 정보(기존 환자 데이터 메뉴에서 옮김): 데이터셋, 측정 기간, ECG, CGM 검증 자료, 웹 추론 지원 범위
function renderPatientInfo() {
  const p = (st.patients || []).find((x) => x.patient === st.patient);
  const ov = st.ov;
  const items = [["데이터셋", "PhysioCGM"]];
  if (p) items.push(["측정 기간", `${iso(p.start_ns).slice(0, 10)} ~ ${iso(p.end_ns).slice(0, 10)}`]);
  if (ov) items.push(["ECG", `있음, 세션 ${ov.sessions.length}개, 5분 창 ${ov.n_grid.toLocaleString()}개 (층 A ${ov.n_tierA.toLocaleString()})`]);
  if (p && p.n_label_windows != null) items.push(["CGM 검증 자료", p.n_label_windows > 0 ? `있음, 30분 지평 라벨 창 ${p.n_label_windows.toLocaleString()}개 (층 A+B, 사후 검증 전용)` : "없음"]);
  // 연결 조합 수는 고정 문구 대신 세 집합의 실제 추론 응답에서 센다(펼쳐보기가 열렸을 때만 세 집합을 받는다)
  const lk = st.dash.linkedAll;
  items.push(["웹 실제 추론", lk == null ? "지원 (연결 조합 수 확인 중)" : `지원 (연결 조합 ${lk}/60개)`]);
  $("c-info").innerHTML = items.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("");
  if (lk == null && $("d-rec-fold").open && !st.dash.linkedP) {
    st.dash.linkedP = Promise.all(SETS.map(loadPredict))
      .then((Ps) => { st.dash.linkedAll = Ps.reduce((a, P) => a + P.combos.filter((c) => c.bundle).length, 0); renderPatientInfo(); })
      .catch((e) => { st.dash.linkedP = null; PAGE_ERRORS.push("linked: " + e.message); });
  }
}
function renderCond() {
  const w = st.grid[st.wi], tp = tEnd(w);
  if ($("c-date").value !== dayOf(w)) fillDates();
  fillTimes();
  $("c-ecg").textContent = `${iso(w.t_start_ns).slice(0, 16)} ~ ${hmOnly(tp)}`;
  $("c-q").textContent = w.category === "pass" ? (w.tier === "A" ? "품질 통과, 층 A (주 분석 대상)" : "품질 통과, 층 B (보조 분석 대상)") : `품질 미통과: ${QTEXT[w.category] || w.fail_level}`;
  $("c-q").dataset.q = w.category === "pass" ? w.tier : "fail";
  $("win-prev").disabled = st.wi <= 0;
  $("win-next").disabled = st.wi >= st.grid.length - 1;
  const r = $("c-run");
  r.disabled = st.dash.pending > 0;   // 실행 중 반복 클릭 막기
  r.textContent = st.dash.pending > 0 ? "분석 중" : st.dash.run ? "다시 실행" : "저혈당 예측 실행";
  renderCtx();
}
// 조건이 바뀌면 이전 결과를 지우고 '미실행'으로 돌린다(run = true면 바로 실행)
function setWindow(i, run) {
  st.wi = Math.max(0, Math.min(st.grid.length - 1, i));
  st.dash.run = false;
  if (run) runPredict(); else renderDashboard().catch(dashError);
}
async function runPredict() {
  if (st.dash.pending > 0) return;   // 같은 실행이 진행 중이면 다시 시작하지 않음
  st.dash.run = true;
  const w = st.grid[st.wi];
  st.dash.pending++;
  renderCond();
  try {
    await Promise.all([renderDashboard(), renderEcg(w)]);
  } catch (e) { dashError(e); } finally {
    st.dash.pending--;
    renderCond();
  }
}

// ② ECG 입력과 분석 상태(원본 파일 경로 B 계산 결과를 그대로 그림. 화면에서 다시 판정하지 않음)
// 시각 문자열(밀리초까지). Plotly 날짜 축에는 숫자 대신 문자열을 넘겨 시간대 해석 차이를 없앤다(이전 화면은 15:15가 00:15로 보였음)
const isoMs = (ms) => new Date(ms).toISOString().slice(0, 23).replace("T", " ");
// 구간 표시용 시각: 10초보다 짧게 볼 때만 소수 첫째 자리까지
const hmsMs = (ms, span) => { const t = new Date(ms).toISOString(); return span < 10 ? t.slice(11, 21) : t.slice(11, 19); };
const LAYER = (t) => `<span class="layer ${t}"><b>${t}</b>${t === "A" ? "층 A, 주 분석 대상" : "층 B, 보조 분석 대상"}</span>`;
async function renderEcg(w) {
  const el = $("d-ecg"), tk = ticket("ecg");
  // 기본 화면은 핵심 상태만 가로 한 줄로. 자세한 계산 과정은 ECG·HRV 분석 메뉴에서 본다(2026-11-30 추가 개선)
  const facts = (rows) => {
    $("d-ecg-facts").innerHTML = rows.map(([k, v, s, sub]) => `<div${s ? ` data-s="${s}"` : ""}${sub ? ` title="${esc(sub)}"` : ""}><dt>${esc(k)}</dt><dd>${v}${sub ? `<small>${esc(sub)}</small>` : ""}</dd></div>`).join("");
  };
  $("d-ecg-more").href = `#ecg?set=${st.set}&model=${st.model}&case=${encodeURIComponent("대시보드에서 고른 창")}&t=${tEnd(w)}`;
  const lay = w.category === "pass" ? [["Layer", LAYER(w.tier), "done", w.tier === "A" ? "모델 학습·주 평가에 쓰는 창" : "같은 모델을 보조로 적용"]] : [];
  if (!st.dash.run) {
    Plotly.purge(el); el.innerHTML = `<div class="empty">미실행. 실행하면 ${hmOnly(w.t_start_ns)}~${hmOnly(tEnd(w))} ECG를 원본 파일에서 읽어 그립니다.</div>`;
    facts(lay.concat([["상태", "미실행", "idle", "'저혈당 예측 실행'을 누르면 계산"]]));
    delete $("page-dashboard").dataset.ecg;
    return;
  }
  Plotly.purge(el); el.innerHTML = `<div class="empty">원본 ECG를 읽고 품질·R-peak·HRV를 계산하는 중입니다. 처음 계산은 수 초 걸립니다.</div>`;
  facts(lay.concat([["상태", "분석 중", "busy", "원본 ECG 계산 중"]]));
  let D;
  try { D = await loadRaw(w); } catch (e) {
    if (isStale("ecg", tk)) return;
    el.innerHTML = `<div class="empty">ECG를 불러오지 못했습니다. ${esc(e.message)}</div>`;
    facts([["상태", "ECG 읽기 실패", "fail", "다시 실행으로 재시도할 수 있습니다"]]);
    return;
  }
  if (isStale("ecg", tk) || st.grid[st.wi] !== w || !st.dash.run) return;
  const x0 = D.t_start_ns / 1e6, ts = D.signal.t_s, y = D.signal.clean;
  // 앞 맥락(창 시작 전 20초)은 R-peak 검출용이라 입력 구간이 아니다: 그리지 않는다
  const k0 = Math.max(ts.findIndex((v) => v >= 0), 0);
  const xs = [], ys = [];
  for (let i = k0; i < ts.length; i++) { xs.push(isoMs(x0 + ts[i] * 1000)); ys.push(y[i]); }
  // SVG(scatter)로 그린다: WebGL(scattergl) 캔버스가 그래프 오른쪽에 회색 띠를 남기는 경우가 있어(v112·Phase 1 캡처) 대시보드 파형은 SVG로 바꿈. 표본은 그대로(줄이지 않음)
  // 5차: 확대해도 원래 250 Hz 표본을 모두 그린 상태라 세부가 사라지지 않는다. 보는 구간이 짧을수록 선·점만 굵게(ecgRestyle)
  const [v0, v1] = zClamp({ bounds: [0, 300], minSpan: 1 }, zv.dash[0], zv.dash[1]), tier = ecgTier(v1 - v0);
  const tr = [{ type: "scatter", mode: "lines", x: xs, y: ys, line: { color: C.ink, width: ECG_LW[tier] }, name: "전처리 ECG",
    hovertemplate: "%{x|%H:%M:%S.%L}<br>전처리 값 %{y:.1f}<extra>ECG</extra>" }];
  if (D.peaks) {
    // 마우스 정보의 '직전 R-peak와 간격' = 저장된 R-peak 시각의 차(앞 문맥의 피크 포함). 검출 결과는 바꾸지 않고 표시만
    const pk = D.peaks.filter((i) => ts[i] >= 0);
    const gap = pk.map((i) => { const j = D.peaks.indexOf(i); return j > 0 ? (ts[i] - ts[D.peaks[j - 1]]) * 1000 : null; });
    tr.push({ type: "scatter", mode: "markers", x: pk.map((i) => isoMs(x0 + ts[i] * 1000)), y: pk.map((i) => y[i]), customdata: gap, marker: { color: C.teal, size: ECG_MK[tier] },
      name: "R-peak", hovertemplate: "%{x|%H:%M:%S.%L}<br>직전 R-peak와 간격 %{customdata:.0f} ms<extra>R-peak</extra>" });
  }
  el.innerHTML = "";
  el._zTier = tier;
  Plotly.react(el, tr, plotLayout({ height: 240, margin: { l: 44, r: 12, t: 6, b: 28 }, dragmode: "pan",
    xaxis: { type: "date", range: [isoMs(x0 + v0 * 1000), isoMs(x0 + v1 * 1000)], minallowed: isoMs(x0), maxallowed: isoMs(x0 + 300000),
      tickformatstops: [{ dtickrange: [null, 1000], value: "%H:%M:%S.%L" }, { dtickrange: [1000, null], value: "%H:%M:%S" }],
      hoverformat: "%H:%M:%S.%L", gridcolor: "#EEF1F4", linecolor: C.line, nticks: window.innerWidth < 700 ? 4 : 8 },
    yaxis: { showticklabels: true, tickfont: { size: 10 }, gridcolor: "#EEF1F4", zeroline: false }, showlegend: false }), PLOT_CFG);
  zSetup(el, { bounds: [0, 300], def: [0, 300], minSpan: 1, yfit: true, mode: "pan", toX: (sec) => isoMs(x0 + sec * 1000), fromX: (v) => dateToSec(v, x0),
    label: (a, b) => `${hmsMs(x0 + a * 1000, b - a)}~${hmsMs(x0 + b * 1000, b - a)}`,
    onRange: (a, b) => { zv.dash = [a, b]; ecgRestyle(el, b - a); } });
  el._z.cur = [v0, v1]; zUi(el);
  if (v1 - v0 < 300) Plotly.relayout(el, zYUpdate(el, v0, v1));   // 이전 창에서 고른 구간 길이를 유지할 때 세로 범위도 그 구간에 맞춤
  refit(el);
  const q = D.quality, K = D.compare || {};
  const ok = !!D.tier;
  let bpm = "계산 안 함", bsub = "품질 미통과";
  if (ok && D.rr) {
    const c = D.ctx_n / D.fs, keep = D.rr.rr_ms.filter((v, i) => D.rr.keep[i] && D.rr.rr_end_s[i] - c >= 0);
    if (keep.length) { bpm = `${(60000 / (keep.reduce((a, b) => a + b, 0) / keep.length)).toFixed(1)} bpm`; bsub = `사용 RR ${keep.length}개 평균`; }
  }
  const cols = new Set((st.sets || {})[st.set] || []);
  const fr = (D.features || []).filter((f) => cols.has(f.col));
  const nOk = fr.filter((f) => f.b != null).length;
  const fl = String(q.fail_level || ""), fk = fl.slice(0, 2);
  facts([
    ["분석 가능 여부", ok ? "분석 가능" : "분석 불가", ok ? "done" : "fail", ok ? "모델 입력 특징을 만들 수 있음" : `사유: ${QTEXT[fk] || fl}. 위험이 없다는 뜻이 아님`],
    ["신호 품질", ok ? "통과" : "미통과", ok ? "done" : "fail", ok ? "L0~L3 판정 통과" : `${QTEXT[fk] || fl}`],
    ["Layer", ok ? LAYER(D.tier) : "해당 없음", ok ? "done" : "fail", ok ? (D.tier === "A" ? "학습·주 평가에 쓰는 창" : "K1·K3 미충족, 보조 적용") : "품질 미통과 창은 층을 나누지 않음"],
    ["평균 심박수", esc(bpm), ok ? "done" : "na", bsub],
    ["R-peak", ok ? `${K.n_peaks}개 검출` : "계산 안 함", ok ? "done" : "na", ok ? "NeuroKit2, 앞 20초 문맥 포함" : ""],
    ["HRV 특징", ok ? `${st.set} ${nOk}/${fr.length}개` : "계산 안 함", ok ? (nOk === fr.length ? "done" : "warn") : "na",
      ok ? (K.features_ok === true ? "저장 특징과 같음" : K.features_ok === false ? "저장 특징과 다름" : "") : ""],
  ]);
  const nsOf = (sx) => Math.round(Date.parse(sx.replace(" ", "T") + "Z") * 1e6);
  $("page-dashboard").dataset.ecg = `${D.session}|${D.win}|${D.t_start_ns}|${D.t_end_ns}|${xs.length ? nsOf(xs[0]) : ""}|${xs.length ? nsOf(xs[xs.length - 1]) : ""}`;
}

// ③ 특징 집합 탭·설명(설명은 결과표 아래 펼쳐보기로)
function renderSetInfo() {
  SETS.forEach((s) => { const b = $(`tab-${s}`); b.setAttribute("aria-selected", s === st.set ? "true" : "false"); b.tabIndex = s === st.set ? 0 : -1; });
  const fi = st.dash.fi, cols = (st.sets || {})[st.set] || [], [title, desc] = SETINFO[st.set];
  let body = `<summary>${st.set} ${esc(title)} ${cols.length}개 설명 보기</summary>` +
    `<p class="si-lead">${esc(desc)}</p>` +
    `<p class="si-warn">특징 수가 많다고 예측 성능이 반드시 좋아지지는 않습니다. 집합별 실제 성능은 모델 성능 분석의 특징 집합별 탭에서 봅니다.</p>`;
  if (st.set === "M0") {
    body += `<dl class="m0">${(st.sets.M0 || []).map((c) => `<div><dt>${esc(c.replace("M0_", ""))}</dt><dd>${esc(M0INFO[c] || "")}</dd></div>`).join("")}</dl>`;
  } else if (fi) {
    const prev = st.set === "M1" ? new Set(st.sets.M0) : new Set(st.sets.M1);
    const groups = {};
    cols.forEach((c) => { const f = fi.features[c]; (groups[f.family_ko] = groups[f.family_ko] || []).push([f.name, !prev.has(c)]); });
    body += `<p class="hint">굵게 = ${st.set === "M1" ? "M0" : "M1"}에 없던 특징</p><dl class="flist-dl">` +
      Object.entries(groups).map(([g, a]) => `<div><dt>${esc(g)} ${a.length}</dt><dd>${a.map(([n, nw]) => (nw ? `<b>${esc(n)}</b>` : esc(n))).join(", ")}</dd></div>`).join("") +
      `</dl><p class="hint">출처: 승인된 입력 구성 표(${esc(fi.source)}). 특징별 단위와 의미는 ECG·HRV 분석 메뉴의 모델 입력 특징 표에 있습니다.</p>`;
  } else {
    body += `<p class="hint">특징 목록을 불러오는 중입니다.</p>`;
  }
  const open = $("d-setinfo").open;
  $("d-setinfo").innerHTML = body;
  $("d-setinfo").open = open;
}

// ④ 결과표 5모델 x 4지평
function renderTable(P, w) {
  const tp = tEnd(w);
  const hd = HORIZONS.map((H) => `<th class="cell" scope="col"><span class="h">${H}분 이내</span><span class="rng">~ ${hmOnly(tp + H * 60e9)}</span></th>`).join("");
  $("cmp").innerHTML = `<thead><tr><th scope="col"><span class="h">모델</span><span class="rng">${st.set}, ${hmOnly(tp)} 기준</span></th>${hd}</tr></thead><tbody>` +
    MODELS.map(([m]) => `<tr><th scope="row">${esc(SHORT[m])}</th>${HORIZONS.map((H) => {
      const c = readCell(P, m, H, w);
      const on = st.dash.sel && st.dash.sel.m === m && st.dash.sel.H === H ? " on" : "";
      const v = c.pct !== undefined ? `<span class="val">${pct1(c.pct)}<small>백분위</small></span>` : "";
      return `<td class="cell${on}" data-m="${m}" data-h="${H}" data-state="${c.state}" tabindex="0" role="button" aria-pressed="${on ? "true" : "false"}" aria-label="${esc(SHORT[m])} ${H}분: ${DSTATE[c.state][0]}${c.pct !== undefined ? `, 백분위 ${pct1(c.pct)}` : ""}" title="${esc(DSTATE[c.state][1])}">` +
        `${v}<span class="chip ${c.state}">${DSTATE[c.state][0]}</span></td>`;
    }).join("")}</tr>`).join("") + "</tbody>";
  $("d-legend").innerHTML = Object.entries(DSTATE).map(([k, [a, b, c]]) => `<li title="${esc(b)}"><span class="chip ${k}">${a}</span><span>${esc(c)}</span></li>`).join("");
  const n = P ? P.combos.filter((c) => c.bundle).length : null;
  $("cmp-hint").textContent = `칸 하나 = 모델 하나의 5분 창 판정. 숫자는 학습 자료 기준 상대 백분위이며 저혈당 발생 확률이 아닙니다.` +
    (n !== null ? ` 실제 추론 연결 ${st.set} ${n}/20개(3개 탭 합계 60개 조합).` : "");
  renderSummary(P, w);
}

// ⑤ 선택 결과 상세: 판정, 원점수·임계값·백분위, 지평별 백분위만 기본으로. 조건 목록과 해설은 펼쳐보기
function renderDetail5(P, w) {
  const s = st.dash.sel;
  if (!s) { $("d-detail-h").textContent = "선택 결과 상세"; $("d-detail").innerHTML = `<p class="hint">결과표의 칸을 누르면 원점수, 임계값, 상대 백분위를 보여 줍니다.</p>`; return; }
  const c = readCell(P, s.m, s.H, w), tp = tEnd(w), cols = (st.sets || {})[st.set] || [];
  $("d-detail-h").textContent = `${SHORT[s.m]}, ${st.set}, ${s.H}분 이내`;
  const linked = c.combo && c.combo.bundle;
  const has = c.score !== undefined;
  const big = [
    ["모델 원점수", has ? c.score.toFixed(4) : "–", "보정 전 점수"],
    ["적용 임계값", linked ? c.combo.thr.toFixed(4) : "–", "학습 음성 OOF 90% 분위수"],
    ["상대 백분위", has ? pct1(c.pct) : "–", linked ? `학습 음성 ${c.combo.n_basis.toLocaleString()}개 기준` : "학습 음성 OOF 기준"],
  ];
  const cmp = has ? `원점수 ${c.score.toFixed(4)} ${c.state === "risk" ? "≥" : "<"} 임계값 ${c.combo.thr.toFixed(4)}` : "";
  const over = c.state === "risk" ? "예 (원점수 ≥ 임계값)" : c.state === "below" ? "아니오 (원점수 < 임계값)" : "판정 없음";
  const rows = [
    ["환자 ID", st.patient], ["모델", modelLabel(s.m)], ["특징 집합", `${st.set} (${cols.length}개)`],
    ["ECG 입력 구간", `${iso(w.t_start_ns).slice(0, 16)} ~ ${hmOnly(tp)}`], ["예측 기준 시각", iso(tp).slice(0, 16)],
    ["예측 지평", `${s.H}분 이내 (${hmOnly(tp)} 초과 ~ ${iso(tp + s.H * 60e9).slice(5, 16)})`],
    ["임계값 초과 여부", over], ["분석 상태", DSTATE[c.state][0]],
  ];
  if (linked) rows.push(["학습 환자", `이 환자를 뺀 ${c.combo.train_patients.split(",").length}명 (LOSO)`]);
  let note = "";
  if (c.state === "nobundle") note = "이 조합은 연구 checkpoint는 있지만 웹앱용 모델을 아직 연결하지 않아 이 시각의 점수를 계산하지 않습니다. 본실험 점수를 대신 보여 주지 않습니다. ECG 품질 문제가 아닙니다.";
  else if (c.state === "quality") note = "이 5분 창은 ECG 품질 판정을 통과하지 못해 연구와 같이 예측하지 않았습니다. 위험이 없다는 뜻이 아닙니다.";
  else if (c.state === "idle") note = "'저혈당 예측 실행'을 누르면 계산합니다.";
  const hz = HORIZONS.map((H) => { const x = readCell(P, s.m, H, w); return `<li data-state="${x.state}"${H === s.H ? ' class="cur"' : ""}><b>${H}분</b>${x.pct !== undefined ? `${pct1(x.pct)}` : `<small>${DSTATE[x.state][0]}</small>`}</li>`; }).join("");
  $("d-detail").innerHTML = `<p class="dsub">${esc(st.patient)}, ${iso(tp).slice(0, 16)} 기준</p>` +
    `<div class="dstate"><span class="chip ${c.state}">${DSTATE[c.state][0]}</span>${cmp ? `<span class="dcmp">${esc(cmp)}</span>` : ""}</div>` +
    `<dl class="big3">${big.map(([k, v, sub], i) => `<div${i === 0 && c.state === "risk" ? ' class="is-risk"' : ""}><dt>${k}</dt><dd>${v}<small>${esc(sub)}</small></dd></div>`).join("")}</dl>` +
    (note ? `<p class="d-note">${esc(note)}</p>` : "") +
    `<p class="hz-h">같은 모델의 지평별 상대 백분위</p><ol class="hz">${hz}</ol>` +
    `<details class="d-more"><summary>조건과 해석 기준 보기</summary>` +
    `<dl class="kv-d">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>` +
    `<p class="d-note">백분위는 학습 폴드 안 OOF 음성 점수 분포에서의 상대 위치이며 저혈당 발생 확률이 아닙니다. 모델마다 점수 척도가 달라 원점수로 모델의 우열을 비교하지 않습니다. 이 판정은 창 하나의 판정이며, 불응기를 적용한 사건 단위 경보와 다릅니다.</p></details>`;
}

// ⑥ 다른 메뉴로 같은 조건 넘기기
const GO_ICON = {
  ecg: '<path d="M2 12h4l2-5 3.5 11L15 8l1.6 4H22"/>',
  verify: '<path d="M4 12.5l4.5 4.5L20 6.5"/>',
  performance: '<path d="M5 20V11M10 20V5M15 20v-7M20 20V9"/>',
};
function renderLinks(w) {
  const tp = tEnd(w), H = st.dash.sel ? st.dash.sel.H : 30, m = st.dash.sel ? st.dash.sel.m : st.model;
  const items = [
    ["ecg", "ECG·HRV 분석", `#ecg?set=${st.set}&model=${m}&case=${encodeURIComponent("대시보드에서 고른 창")}&t=${tp}`, `${hmOnly(tp)} 창의 R-peak, RR, ${st.set} 입력 특징`],
    ["verify", "예측 결과 검증", `#verify?vt=one&set=${st.set}&model=${m}&h=${H}&r=30&t=${tp}`, `${hmOnly(tp)} 기준 ${H}분 이내 실제 CGM`],
    ["performance", "모델 성능 분석", `#performance?tab=overview&set=${st.set}&model=${m}&h=${H}&ev=main&metric=macro_auroc&r=30`, `${st.set}, ${SHORT[m]}, ${H}분의 10명 LOSO 성능`],
  ];
  $("d-links").innerHTML = items.map(([k, a, h, d]) => `<li><a href="${h}" data-go="${k}"><span class="gi"><svg viewBox="0 0 24 24" aria-hidden="true">${GO_ICON[k]}</svg></span>` +
    `<span class="gt">${esc(a)}</span><span class="gd">${esc(d)}</span><span class="ga" aria-hidden="true">&#8250;</span></a></li>`).join("");
}

// ② 예측 결과 경보(2026-11-30 4차): 예측을 실행하면 지금 고른 ECG 창·특징 집합의 실제 추론 결과(결과표 20칸과 같은 readCell)를
// 경보 형태 한 문장으로 알린다. 참고 = 커밋된 W0~W5 화면의 빨간 '저혈당 위험 신호' 경보 영역.
// 판정 = 각 모델 원점수 >= 그 모델 임계값(연구 코드 비교). 모델 사이 원점수·백분위로 우열을 가리지 않고, 모델·지평은 결과표 순서로만 나열한다.
// 상대 백분위는 학습 음성 창 점수 중 위치이며 확률이 아니다. 유효 판정이 늘어도(Phase 2, 60개 조합) 같은 코드로 동작한다(조합 수를 고정하지 않음).
function joinKo(a) { return a.length <= 1 ? a.join("") : `${a.slice(0, -1).join(", ")}, ${a[a.length - 1]}`; }
const SIG_MAX_LIST = 4;   // 초과 조합이 이보다 많으면 지평별 모델 수로 묶는다(전체는 결과표)
// cells: [{m, H, state, pct}] (5모델 x 4지평, 결과표 순서). 출력: {kind, title, msg, sub}
function summarizeCells(cells, set) {
  const by = (s) => cells.filter((c) => c.state === s);
  const valid = cells.filter((c) => c.state === "risk" || c.state === "below");
  const risk = by("risk");
  const nNob = by("nobundle").length, nQual = by("quality").length, nBusy = by("busy").length, nIdle = by("idle").length;
  const total = cells.length;
  const name = (m) => SHORT[m] || m;
  const hs = (arr) => [...new Set(arr.map((c) => c.H))].sort((a, b) => a - b);
  const scope = `판정한 조합 ${valid.length}/${total}개` + (nNob ? `(웹 추론 미연동 ${nNob}개 제외)` : "") + (nQual ? `(품질 미통과 ${nQual}개 제외)` : "") + ".";
  if (nBusy) return { kind: "busy", title: "분석 중", msg: "저장된 모델로 고른 시각 직전 5분 ECG를 추론하고 있습니다.", sub: "" };
  if (nIdle) return { kind: "idle", title: "예측 실행 전", msg: "'저혈당 예측 실행'을 누르면 고른 시각 직전 5분 ECG로 모델별·지평별 판정을 계산해 여기에 알립니다.", sub: "" };
  if (!valid.length) {
    if (nQual) return { kind: "quality", title: "분석 불가", msg: "이 5분 창은 ECG 품질 판정을 통과하지 못해 예측하지 않았습니다. 위험이 없다는 뜻이 아닙니다.", sub: nNob ? `웹 추론 미연동 ${nNob}개 조합은 원래 계산하지 않습니다.` : "" };
    return { kind: "nobundle", title: "추론 미연동", msg: `${set} 특징 집합에는 아직 웹 추론이 연결된 모델이 없어 예측하지 않았습니다. 다른 특징 집합 탭을 고르거나 모델 성능 분석에서 연구 결과를 보세요.`, sub: `웹 추론 미연동 ${nNob}/${total}개 조합.` };
  }
  // 5차 문구: '향후 N분 이내 저혈당 발생에 대한 (모델)의 예측 점수가 경보 임계값을 초과했습니다. (상대 백분위: x)'
  // 지평마다 한 문장. 같은 지평 안은 결과표 모델 순서(백분위 크기로 정렬·순위 매기지 않음). 초과 4개 이하 = 개별 표시, 5개 이상 = 지평별 요약(4차 기준 유지)
  const perH = (arr, verb) => hs(arr).map((H) => {
    const r = arr.filter((c) => c.H === H);
    return r.length === 1
      ? `향후 ${H}분 이내 저혈당 발생에 대한 ${name(r[0].m)} 모델의 예측 점수가 ${verb}${r[0].pct !== undefined && verb.includes("초과") ? ` (상대 백분위: ${pct1(r[0].pct)})` : ""}`
      : `향후 ${H}분 이내 저혈당 발생에 대한 ${r.map((c, i) => `${name(c.m)}(${i === 0 ? "상대 백분위 " : ""}${pct1(c.pct)})`).join("·")} 모델의 예측 점수가 ${verb.includes("초과") ? verb : "모두 " + verb}`;
  });
  if (risk.length) {
    let body;
    if (risk.length <= SIG_MAX_LIST) body = perH(risk, "경보 임계값을 초과했습니다.").join(" ");
    else {
      const lo = Math.min(...risk.map((c) => c.pct)), hi = Math.max(...risk.map((c) => c.pct));
      body = `${joinKo(hs(risk).map((H) => `향후 ${H}분 이내 ${risk.filter((c) => c.H === H).length}개 모델`))}의 저혈당 발생 예측 점수가 경보 임계값을 초과했습니다(상대 백분위 ${pct1(lo)}~${pct1(hi)}). 모델별 값은 아래 결과표에서 확인하세요.`;
    }
    const below = valid.length - risk.length;
    return { kind: "risk", title: "저혈당 위험 신호", msg: body,
      sub: `${scope}${below ? ` 나머지 ${below}개는 임계값 미만입니다.` : ""} 전체 결과는 아래 결과표에 있습니다.` };
  }
  const msg = valid.length <= 3 ? perH(valid, "경보 임계값보다 낮습니다.").join(" ")
    : `향후 ${hs(valid).join("·")}분 이내 저혈당 발생에 대한 예측 점수 ${valid.length}개가 모두 경보 임계값보다 낮습니다.`;
  return { kind: "below", title: "경보 임계값 미만", msg: `${msg} 저혈당이 없다는 뜻은 아닙니다.`, sub: `${scope} 전체 결과는 아래 결과표에 있습니다.` };
}
function renderSummary(P, w) {
  const cells = [];
  MODELS.forEach(([m]) => HORIZONS.forEach((H) => { const c = readCell(P, m, H, w); cells.push({ m, H, state: c.state, pct: c.pct }); }));
  const S = summarizeCells(cells, st.set);
  // 층 B 창: 같은 모델을 보조로 적용한 판정이라 연구 주 평가(층 A)와 구분해 알린다
  if ((S.kind === "risk" || S.kind === "below") && w.category === "pass" && w.tier === "B") S.sub = `이 창은 층 B(보조 적용)라 연구 주 평가 대상이 아닙니다. ${S.sub}`;
  if (S.kind === "quality") S.msg = S.msg.replace("통과하지 못해", `통과하지 못해(${QTEXT[w.category] || w.fail_level})`);
  const note = S.kind === "risk" || S.kind === "below"
    ? " 창 하나의 판정이며 상대 백분위는 저혈당 발생 확률이 아닙니다. 모델마다 점수 척도가 달라 원점수·백분위로 모델의 우열을 비교하지 않습니다." : "";
  const el = $("d-brief");
  el.dataset.state = S.kind;
  el.dataset.summary = `${st.set}|${tEnd(w)}|${S.kind}|${cells.filter((c) => c.state === "risk").length}`;
  $("sig-title").textContent = S.title;
  $("sig-msg").textContent = S.msg;
  $("sig-sub").textContent = (S.sub + note).trim();
  $("sig-meta").innerHTML = [["기준 시각", iso(tEnd(w)).slice(5, 16)], ["ECG 입력", `${hmOnly(w.t_start_ns)}~${hmOnly(tEnd(w))}`], ["특징 집합", `${st.set} (${((st.sets || {})[st.set] || []).length}개)`]]
    .map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("");
}
// 점검 전용(?audit=summary): 상태 조합별 경보 문장
function summarySelfTest() {
  const mk = (f) => { const a = []; MODELS.forEach(([m]) => HORIZONS.forEach((H) => { const [s, p] = f(m, H); a.push({ m, H, state: s, pct: p }); })); return a; };
  const t = (c, set) => { const S = summarizeCells(c, set); return `[${S.kind}] ${S.title} | ${S.msg} | ${S.sub}`; };
  return {
    example: t(mk((m, H) => (m === "xgb" && H === 15 ? ["risk", 97.5] : m === "lgbm" && H === 30 ? ["risk", 94.2] : m === "xgb" || m === "lgbm" ? ["below", 50] : ["nobundle"])), "M1"),
    one_risk: t(mk((m, H) => (m === "lr_fixed" && H === 30 ? ["risk", 99.9] : ["nobundle"])), "M0"),
    same_h: t(mk((m, H) => (H === 30 && (m === "lr_fixed" || m === "rf") ? ["risk", m === "rf" ? 92.3 : 96.1] : ["below", 40])), "M1"),
    many: t(mk((m, H) => (H <= 30 ? ["risk", 90 + HORIZONS.indexOf(H) + MODELS.findIndex(([k]) => k === m)] : ["below", 30])), "M2"),
    all_below: t(mk((m, H) => (m !== "rf" ? ["below", 40] : ["nobundle"])), "M1"),
    one_below: t(mk((m, H) => (m === "lr_fixed" && H === 30 ? ["below", 64.1] : ["nobundle"])), "M0"),
    quality: t(mk((m, H) => (m === "lr_fixed" && H === 30 ? ["quality"] : ["nobundle"])), "M0"),
    none: t(mk(() => ["nobundle"]), "M2"),
    busy: t(mk((m, H) => (H === 30 ? ["busy"] : ["nobundle"])), "M0"),
    idle: t(mk((m, H) => (H === 30 ? ["idle"] : ["nobundle"])), "M0"),
  };
}

async function renderDashboard() {
  if (!st.patient || !st.grid) return;
  const tk = ticket("dash"), w = st.grid[st.wi];
  renderCond();
  renderPatientInfo();
  renderSetInfo();
  renderLinks(w);
  if (!st.dash.run) renderEcg(w);
  renderTable(null, w);   // 결과가 오기 전: 연결 조합 = 처리 중(실행 전이면 예측 실행 전)
  // 실행 전에도 추론 결과를 받아 두지만 값은 쓰지 않고 '연결 여부'만 쓴다(readCell이 실행 전에는 값을 꺼내지 않음)
  const P = await busy("page-dashboard", loadPredict(st.set));
  if (isStale("dash", tk)) return;   // 그 사이 선택이 바뀜: 최신 요청만 그린다
  st.dash.linked = st.dash.linked || new Set();
  P.combos.forEach((c) => { if (c.bundle) st.dash.linked.add(`${st.set}|${c.model}|${c.horizon}`); });
  renderTable(P, w);
  renderDetail5(P, w);
  finishDash(P, w);
}
function finishDash(P, w) {
  $("page-dashboard").dataset.rendered = `${st.set}|${st.model}|${tEnd(w)}|${st.dash.run ? "run" : "idle"}`;
  if ($("d-ts-fold").open && P) renderTimeline(P, w);
  const b = P && P.combos.find((c) => c.bundle);
  $("aux").innerHTML = [
    ["모델 입력", "직전 5분 ECG에서 계산한 HRV 특징만 씁니다. CGM, 식사, 인슐린, 운동 정보는 모델 입력에 쓰지 않습니다. 미래 CGM과 실제 저혈당 여부는 예측 결과 검증 메뉴에서만 봅니다."],
    ["예측 지평", "15·30·45·60분 지평마다 따로 학습한 모델이 '기준 시점 이후 그 시간 안에 새 저혈당이 시작할지'를 각각 판단합니다. 예: 06:00 기준 30분 지평은 06:00 초과 ~ 06:30입니다."],
    ["백분위 기준", b ? `이 환자를 뺀 ${b.train_patients.split(",").length}명 학습 자료에서 내부 LOSO로 얻은 점수 중 음성 창(${b.n_basis.toLocaleString()}개)이 기준입니다. 저혈당 발생 확률이 아니며, 언제 시작하는지도 알려 주지 않습니다.` : "학습 환자 음성 창의 내부 LOSO 점수 분포가 기준입니다. 저혈당 발생 확률이 아닙니다."],
    ["창 판정과 연구 사건 경보", "결과표는 5분 창 하나의 원점수를 임계값(학습 음성 내부 점수의 90% 분위수)과 비교한 창 판정입니다. 점수가 임계값과 같으면 연구 코드(score >= 임계값)대로 '임계값 초과'로 분류합니다. 연구 사건 경보는 여기에 불응기와 평가 창 규칙을 더해 예측 결과 검증 화면에서 셉니다."],
    ["추론 연결 범위", "시연 환자에는 모델 5개 × 특징 집합 3개(M0·M1·M2) × 예측 지평 4개(15·30·45·60분)의 60개 조합이 연동되어 있습니다. 현재 서버의 연결 조합 수는 ‘환자 기록 개요’에서 확인할 수 있습니다. 다른 환자의 웹 추론은 지원하지 않습니다."],
    ["Layer A와 B", "층 A는 품질 판정을 모두 통과해 모델 학습과 주 평가에 쓰는 창입니다. 층 B는 M0 계산은 통과했지만 재시도 품질 기준(K1·K3)을 채우지 못한 창으로, 같은 모델을 보조로 적용합니다."],
    ["재현 화면", "저장된 과거 환자 기록을 다시 계산해 보여 주는 연구용 화면입니다. 실시간 측정이나 의료 서비스가 아닙니다."],
  ].map(([h, t]) => `<section><h3>${h}</h3><p>${esc(t)}</p></section>`).join("");
  syncHash();
}
function bindDash() {
  $("c-date").addEventListener("change", (e) => { const i = st.grid.findIndex((w) => dayOf(w) === e.target.value); if (i >= 0) setWindow(i, false); });
  $("c-time").addEventListener("change", (e) => setWindow(Number(e.target.value), false));
  $("win-prev").addEventListener("click", () => setWindow(st.wi - 1, false));
  $("win-next").addEventListener("click", () => setWindow(st.wi + 1, false));
  $("c-run").addEventListener("click", () => runPredict());
  $("c-patient").addEventListener("change", (e) => { if (e.target.value !== st.patient) e.target.value = st.patient; });
  document.querySelectorAll("#page-dashboard .tabs [role=tab]").forEach((b) => {
    b.addEventListener("click", () => { if (b.dataset.set !== st.set) { $("sel-set").value = b.dataset.set; $("sel-set").dispatchEvent(new Event("change")); } });
    b.addEventListener("keydown", (e) => {
      const i = SETS.indexOf(st.set), j = e.key === "ArrowRight" ? (i + 1) % 3 : e.key === "ArrowLeft" ? (i + 2) % 3 : -1;
      if (j >= 0) { e.preventDefault(); $(`tab-${SETS[j]}`).focus(); $(`tab-${SETS[j]}`).click(); }
    });
  });
  const pick = (td) => {
    st.dash.sel = { m: td.dataset.m, H: Number(td.dataset.h) };
    if (td.dataset.m !== st.model) { $("sel-model").value = td.dataset.m; $("sel-model").dispatchEvent(new Event("change")); }
    else renderDashboard().catch(dashError);
  };
  $("cmp").addEventListener("click", (e) => { const td = e.target.closest("td.cell"); if (td) pick(td); });
  $("cmp").addEventListener("keydown", (e) => { const td = e.target.closest("td.cell"); if (td && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); pick(td); } });
  // 환자 기록 개요: 열 때 처음 그리거나 크기를 맞춘다(닫힌 영역 안 그래프는 폭이 0)
  $("d-rec-fold").addEventListener("toggle", () => {
    if (!$("d-rec-fold").open) return;
    renderPatientInfo();
    if (!st.ptDone) renderPatients().catch(patientsError); else refit($("pt-quality"));
  });
  $("d-ts-fold").addEventListener("toggle", () => { if ($("d-ts-fold").open) loadPredict(st.set).then((P) => renderTimeline(P, st.grid[st.wi])).catch(dashError); });
  // 신호 분석은 첫 방문 뒤 주소의 창을 다시 읽지 않으므로, 이미 열린 적이 있으면 같은 창을 직접 불러 둔다(신호 분석 코드는 그대로)
  $("d-links").addEventListener("click", (e) => {
    const a = e.target.closest("a[data-go]");
    if (a && a.dataset.go === "ecg" && sst.cases) {
      const w = st.grid[st.wi];
      $("s-case").value = "dash";
      loadSignal({ name: "대시보드에서 고른 창", session: w.session, win: w.win, dash: true, t: tEnd(w) });
    }
  });
  document.addEventListener("keydown", (e) => {
    if (pageNow() !== "dashboard" || e.altKey || e.ctrlKey || e.metaKey || !(e.target instanceof Element)) return;
    if (e.target.closest("input, select, textarea, button, td, summary, .js-plotly-plot")) return;
    if (e.key === "ArrowLeft" && st.wi > 0) { setWindow(st.wi - 1, false); e.preventDefault(); }
    if (e.key === "ArrowRight" && st.wi < st.grid.length - 1) { setWindow(st.wi + 1, false); e.preventDefault(); }
  });
}
// 환자 목록: 10명 모두 보이되 웹 실제 추론은 시연 환자만(다른 환자를 추론 가능한 것처럼 보이지 않게 선택 불가)
async function fillPatients() {
  let list = [st.patient];
  try { st.patients = await api("/api/patients"); list = st.patients.map((p) => p.patient); } catch (e) { PAGE_ERRORS.push("patients: " + e.message); }
  if (!list.includes(st.patient)) list.unshift(st.patient);
  $("c-patient").innerHTML = list.map((p) => (p === st.patient ? `<option value="${p}" selected>${p}  PhysioCGM, 웹 추론 지원</option>`
    : `<option value="${p}" disabled>${p}  웹 추론 미지원</option>`)).join("");
  if (st.grid) renderPatientInfo();
}

// 시간축(접힌 영역): 선택 모델의 추론 가능 지평 원점수(층 A 진한 점, 층 B 회색 점), 임계값 점선, 선택 시점 세로선. 열 때만 그린다
function renderTimeline(P, w) {
  const traces = [];
  const shapes = [];
  const selScore = {};
  const HC = { 15: "#0D8780", 30: "#0C2A46", 45: "#5E6B78", 60: "#86C6C0" };
  P.combos.filter((c) => c.model === st.model && c.bundle).forEach((c) => {
    // 5분 넘게 떨어진 창 사이는 선을 끊는다(기록 공백을 이어 그리지 않음). x = 예측 시점(창 끝 t_ns, 연구·검증 화면과 같음)
    const x = [], y = [], col = [];
    P.keys.forEach((k, i) => {
      if (i > 0 && k.t_ns - P.keys[i - 1].t_ns > 300e9) { x.push(null); y.push(null); col.push(C.line); }
      x.push(iso(k.t_ns)); y.push(c.score[i]); col.push(k.tier === "A" ? HC[c.horizon] : C.gray);
    });
    traces.push({ type: "scatter", mode: "lines+markers", x, y, line: { width: 1, color: HC[c.horizon] }, marker: { size: 4, color: col },
      name: `${c.horizon}분`, hovertemplate: `예측 시점 %{x}<br>${c.horizon}분 지평 원점수 %{y:.4f}<extra></extra>` });
    const si = P.keys.findIndex((k) => k.session === w.session && k.win === w.win);
    if (si >= 0) selScore[c.horizon] = c.score[si];
    shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, y0: c.thr, y1: c.thr, line: { color: C.risk, width: 1, dash: "dash" } });
  });
  const ws = iso(tEnd(w));
  shapes.push({ type: "line", x0: ws, x1: ws, yref: "paper", y0: 0, y1: 1, line: { color: C.teal, width: 2 } });
  const el = $("ts-plot");
  el.dataset.selX = ws;
  el.dataset.selScore = JSON.stringify(selScore);
  if (!traces.length) {
    Plotly.purge(el);
    el.innerHTML = `<div class="empty">${esc(modelLabel(st.model))}, ${st.set}는 추론이 연결된 지평이 없습니다. 모델이나 특징 집합을 바꾸어 연결된 지평을 확인하세요.</div>`;
    delete el.dataset.bound;
    return;
  }
  if (el.querySelector(".empty")) el.innerHTML = "";
  const tmin = P.keys[0].t_ns, tmax = P.keys[P.keys.length - 1].t_ns;
  const lo = iso(Math.max(tmin, tEnd(w) - 12 * 3600e9)), hi = iso(Math.min(tmax, tEnd(w) + 12 * 3600e9));
  Plotly.react(el, traces, plotLayout({ shapes, xaxis: Object.assign(plotLayout().xaxis, { range: [lo, hi] }),
    yaxis: { title: { text: "원점수", font: { size: 12 } }, gridcolor: "#EEF1F4", zeroline: false }, showlegend: traces.length > 1 }), PLOT_CFG);
  refit(el);
  if (!el.dataset.bound) {
    el.dataset.bound = "1";
    el.on("plotly_click", (ev) => {
      const pt = ev.points[0];
      if (!pt || pt.x == null) return;
      const t = Date.parse(String(pt.x).replace(" ", "T") + "Z") * 1e6;
      const i = st.grid.findIndex((g) => tEnd(g) === t);
      if (i >= 0) setWindow(i, true);   // 계산된 점을 고른 것이므로 바로 실행
    });
  }
}

// ---------------------------------------------------------------- 공통: 시각·그래프 스타일
// 자료 시각은 기록 기기 시각(시간대 없음)을 ns로 바꾼 값이다. 브라우저 시간대로 옮기지 않도록 UTC 기준 문자열로만 바꾼다.
const iso = (ns) => new Date(ns / 1e6).toISOString().slice(0, 19).replace("T", " ");
const hm = (ns) => iso(ns).slice(5, 16);
const hmOnly = (ns) => iso(ns).slice(11, 16);
const tEnd = (w) => w.t_start_ns + 300e9;   // 예측 시점 t = 5분 창 끝(연구 라벨 t_label과 같음)

const C = { ink: "#0C2A46", ink2: "#51606F", ink3: "#626E7B", line: "#E1E6EB", teal: "#0D8780", tealL: "#86C6C0", risk: "#C0262D",
  amber: "#B97700", amberL: "#E2B04F", amberD: "#7A4A00", gray: "#9AA5B1" };
function plotLayout(extra) {
  return Object.assign({
    margin: { l: 64, r: 16, t: 8, b: 36 }, paper_bgcolor: "#FFFFFF", plot_bgcolor: "#FFFFFF",
    font: { family: getComputedStyle(document.body).fontFamily, size: 12, color: C.ink2 },
    xaxis: { type: "date", gridcolor: "#EEF1F4", linecolor: C.line, tickformat: "%m-%d %H:%M", hoverformat: "%Y-%m-%d %H:%M",
      nticks: window.innerWidth < 600 ? 3 : window.innerWidth < 1100 ? 5 : undefined },
    yaxis: { gridcolor: "#EEF1F4", linecolor: C.line, zeroline: false }, showlegend: false, hovermode: "closest",
  }, extra || {});
}
const PLOT_CFG = { displaylogo: false, responsive: true, displayModeBar: false };   // 확대는 드래그, 원래 크기는 두 번 클릭
// 그린 직후 레이아웃(스크롤 막대 유무 등)이 바뀌면 그래프 폭이 용기 폭과 어긋나므로 다음 화면 갱신 때 한 번 더 맞춘다
const refit = (el) => requestAnimationFrame(() => { if (el && el.offsetWidth) Plotly.Plots.resize(el); });
// U1: 그래프를 그린 뒤 용기 폭이 바뀌면(숨김 해제, 창 크기·사이드바 변화) 그려진 폭과 용기 폭이 어긋날 수 있어 용기 크기를 감시해 다시 맞춘다.
// (참고: 캡처의 오른쪽 회색 띠는 이것이 원인이 아니었다. headless 소프트웨어 렌더링(--disable-gpu) 캡처 흔적, v112 기록)
const plotWatch = new ResizeObserver((ents) => ents.forEach((e) => {
  const el = e.target, fl = el._fullLayout;
  if (fl && el.offsetWidth && Math.abs(fl.width - el.clientWidth) > 1) Plotly.Plots.resize(el);
}));
function watchPlots() { document.querySelectorAll(".plot").forEach((el) => plotWatch.observe(el)); }

// ---------------------------------------------------------------- 환자 데이터(시연 환자 1명)
// U1: ECG 품질 미통과는 회색 단계(진할수록 앞 단계에서 탈락), 앰버는 CGM 기반 평가 제외 전용이라 쓰지 않는다
const QLANES = [["A", "층 A (학습·주 평가)", C.teal], ["B", "층 B (보조 적용)", C.tealL], ["L3", "L3 길이 부족", "#C3CBD3"],
  ["L2", "L2 R피크 판정 실패", "#9AA5B1"], ["L1", "L1 신호 품질 미달", "#6B7784"], ["L0", "L0 기록 이상", "#4B5763"]];
// CGM 원자료는 검증 화면과 환자 기록 개요가 같은 요청을 나눠 쓴다(전에는 두 곳이 따로 받아 시작 때 2번 요청)
function loadCgm() {
  if (!vst.cgmP) vst.cgmP = api("/api/eval/cgm").catch((e) => { vst.cgmP = null; throw e; });
  return vst.cgmP;
}
// 환자 기록 개요(펼쳐보기 안): 열 때만 그린다. 품질 격자는 시작 때 받은 st.grid, 라벨은 검증 화면과 같은 캐시를 쓴다
// (2026-11-30 3차: 전에는 시작할 때마다 quality·cgm·labels를 다시 받아 같은 요청이 2번씩 나갔다)
async function renderPatients() {
  const [ov, cgm, labMap] = await busy("page-dashboard", Promise.all([loadOverview(), loadCgm(), loadLabels(30)]));
  const q = st.grid, lab = [...labMap.values()];
  st.ptDone = true;
  const qc = ov.quality_counts;
  const nfail = ov.n_grid - ov.n_pass;
  $("pt-stats").innerHTML = [
    ["세션", ov.sessions.length, "개"], ["ECG 기록", ov.n_ecg_files, `개, ${ov.ecg_mb.toLocaleString()} MB`], ["5분 창", ov.n_grid.toLocaleString(), "개"],
    ["층 A 창", ov.n_tierA.toLocaleString(), "개"], ["층 B 창", ov.n_tierB.toLocaleString(), "개"],
    ["품질 미통과", nfail.toLocaleString(), `개 (${(100 * nfail / ov.n_grid).toFixed(1)}%)`],
  ].map(([k, n, u]) => `<div><dt>${k}</dt><dd>${n}<small>${u}</small></dd></div>`).join("");
  // 품질 판정 레인 그래프(접힌 영역이 열려 있을 때만 폭이 있다)
  const lane = (r) => (r.category === "pass" ? r.tier : r.category);
  const traces = QLANES.map(([key, name, color]) => {
    const rows = q.filter((r) => lane(r) === key);
    return { type: "scatter", mode: "markers", name, x: rows.map((r) => iso(r.t_start_ns)), y: rows.map(() => name),
      marker: { symbol: "line-ns", size: 14, line: { width: 2, color } },
      text: rows.map((r) => `${r.session}, ${r.record}, 창 ${r.win}<br>${r.fail_level}${r.l2_hr_bpm ? `<br>심박 ${Math.round(r.l2_hr_bpm)} bpm` : ""}`),
      hovertemplate: "%{x}<br>%{text}<extra></extra>" };
  });
  Plotly.react("pt-quality", traces, plotLayout({ yaxis: { categoryorder: "array", categoryarray: QLANES.map((l) => l[1]).reverse(), gridcolor: "#EEF1F4",
    automargin: true }, margin: { l: 150, r: 16, t: 8, b: 36 } }), PLOT_CFG);
  refit($("pt-quality"));
  // 세션 표
  $("pt-sessions").innerHTML = "<thead><tr><th>세션(기록 시작)</th><th>기록</th><th class='num'>ECG 파일</th><th>기간</th><th class='num'>5분 창</th>" +
    "<th class='num'>층 A</th><th class='num'>층 B</th><th>품질 미통과</th><th><span class='sr-only'>이동</span></th></tr></thead><tbody>" +
    ov.sessions.map((s) => `<tr><td>${esc(s.session)}</td><td>${esc(s.records.join(", "))}</td><td class="num">${s.ecg_mb ?? "–"} MB</td>` +
      `<td>${hm(s.start_ns)} ~ ${hm(s.end_ns)}</td><td class="num">${s.n_grid}</td><td class="num">${s.n_tierA}</td><td class="num">${s.n_tierB}</td>` +
      `<td class="q">${Object.entries(s.n_fail).sort().map(([k, v]) => `${k} ${v}`).join(", ") || "없음"}</td>` +
      `<td><button type="button" class="btn-text pt-go" data-session="${esc(s.session)}" aria-label="${esc(s.session)} 세션을 대시보드에서 보기">대시보드</button></td></tr>`).join("") + "</tbody>";
  // 세션 -> 대시보드: 그 세션의 마지막 층 A 창(없으면 첫 창)으로 이동(점수를 보지 않는 규칙)
  $("pt-sessions").querySelectorAll("button.pt-go").forEach((b) => b.addEventListener("click", () => {
    const idx = st.grid.map((g, i) => [g, i]).filter(([g]) => g.session === b.dataset.session);
    if (!idx.length) return;
    const a = idx.filter(([g]) => g.category === "pass" && g.tier === "A");
    st.wi = (a.length ? a[a.length - 1] : idx[0])[1];
    st.dash.run = false;
    location.hash = `#dashboard?set=${st.set}&model=${st.model}&t=${tEnd(st.grid[st.wi])}`;
    window.scrollTo({ top: 0, behavior: "smooth" });
  }));
  // 사후 검증 자료 요약(값은 보이지 않고 범위만)
  const num = cgm.filter((r) => r.kind === "num");
  const ys = lab.filter((r) => r.y === 1 || r.y === 0);
  $("pt-eval").innerHTML = [["CGM 관측", `${cgm.length.toLocaleString()}개 (수치 ${num.length.toLocaleString()}, Low ${cgm.filter((r) => r.kind === "Low").length}, High ${cgm.filter((r) => r.kind === "High").length})`],
    ["CGM 기간", `${hm(cgm[0].t_ns)} ~ ${hm(cgm[cgm.length - 1].t_ns)}`],
    ["30분 지평 라벨", `${lab.length.toLocaleString()}창 중 평가 대상 ${ys.length.toLocaleString()} (양성 ${ys.filter((r) => r.y === 1).length}), 평가 제외 ${lab.length - ys.length}`],
    ["시간 정렬", "ECG와 CGM은 각 기기 시각 그대로이며 시계 차이를 보정하지 않습니다"]]
    .map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("");
}

// ---------------------------------------------------------------- 예측 결과 검증(W4: 사후 CGM·라벨·사건 표, 추론 경로와 분리)
// 경보·귀속·탐지·오경보는 서버가 연구 함수(event_eval.patient_eval)로 계산한 값을 그대로 그린다. 화면에서 다시 판정하지 않는다.
const VCAT = [["neg", "평가 음성", "#C9D1D9"], ["pos", "평가 양성(사건 전)", "#0C2A46"], ["cgm_excl", "CGM 기반 평가 제외", "#B97700"],
  ["ecg_fail", "ECG 품질 미통과", "#5E6B78"], ["tier_b", "층 B (사건 평가 미포함)", "#86C6C0"]];
const vst = { tab: "one", h: 30, r: 30, data: null, cgm: null, focus: null, sel: null };
const fmt2 = (v) => (Math.round(v * 100) / 100).toFixed(2);
async function renderVerify() {
  if (!st.patient) return;
  const tk = ticket("verify"), req = `${st.set}|${st.model}|${vst.h}|${vst.r}`;
  loadCgm();
  setVerifyTab(vst.tab);
  const [cgm, V] = await busy("page-verify", Promise.all([vst.cgmP, loadVerify(st.set, st.model, vst.h, vst.r)]));
  if (isStale("verify", tk)) return;   // 그 사이 지평·불응기·집합·모델이 바뀜
  vst.cgm = cgm;
  vst.data = V;
  $("page-verify").dataset.rendered = req;   // 요청한 조건(검증 불가 응답에는 조건 필드가 없음)
  const head = $("v-verdict");
  renderVerifyOne(V);
  if (!V.available) {
    head.innerHTML = `<div class="v-text"><p class="v-line">${esc(modelLabel(st.model))}, ${st.set}, ${vst.h}분 지평은 사건 단위로 검증할 수 없습니다(추론 미연동).</p>` +
      `<p class="v-sub">${V.has_fold ? "연구 checkpoint는 있지만 웹앱용 모델을 연결하지 않았습니다." : `이 환자를 뺀 LOSO 모델이 학습되지 않았습니다(${esc(V.status.status_label)}).`} 추론이 연결된 모델·특징 집합·예측 지평 조합을 선택하세요.</p></div>`;
    $("v-kpis").innerHTML = ""; $("v-rtab").innerHTML = "";
    Plotly.purge("v-plot");
    $("v-plot").innerHTML = `<div class="empty">추론이 연결된 조합을 고르면 시간축이 표시됩니다.</div>`;
    delete $("v-plot").dataset.bound;
    $("v-events").innerHTML = "";
    $("v-aux").innerHTML = "";
    $("v-cases").innerHTML = "";
    renderVerifySel(V);   // 선택 시각(vst.sel)은 유지: 개별 예측 검증 탭과 메뉴 간 조건 전달에 계속 쓴다
    syncHash();
    return;
  }
  const s = V.summary;
  const miss = s.n_events_eval - s.n_detected;
  head.innerHTML = `<div class="v-text"><p class="v-line">${esc(st.patient)} 전체 기록: 평가 가능한 사건 ${s.n_events_eval}개 중 ${s.n_detected}개를 미리 경보했고 ${miss}개를 놓쳤습니다${s.n_refractory_masked ? `(불응기로 가려진 ${s.n_refractory_masked}개 포함)` : ""}.</p>` +
    `<p class="v-sub">${esc(st.set)}, ${esc(modelLabel(st.model))}, ${vst.h}분 지평, 불응기 R${V.refract}. 원점수가 임계값 ${V.thr.toFixed(4)} 이상이고 직전 ${V.refract}분 안에 경보가 없을 때 사건 단위 경보로 셉니다. 창 하나의 임계값 초과와 같지 않습니다.</p></div>` +
    `<span class="match ${V.match ? "ok" : "bad"}" title="연구 checkpoint: 사건 ${V.research.n_events}, 탐지 ${V.research.n_detected}, 경보 ${V.research.n_fired}, 오경보 ${V.research.n_false_alarm}">` +
    `${V.match ? "연구 결과와 일치" : "연구 결과와 다름"}</span>`;
  renderEventKpis(V);
  renderCases(V);
  renderVerifySel(V);
  renderVerifyPlot(V);
  // 사건 표
  $("v-events").innerHTML = "<thead><tr><th>사건</th><th>시작</th><th>결과</th><th>첫 경보</th><th class='num'>선행 시간</th><th>평가 제외 사유</th></tr></thead><tbody>" +
    V.events.map((e) => `<tr data-on="${e.onset_ns}" tabindex="0"><td>${e.event}</td><td>${iso(e.onset_ns).slice(5, 16)}</td>` +
      `<td><span class="chip ${evChip(e)[0]}">${evChip(e)[1]}</span></td>` +
      `<td>${e.first_alarm_ns ? iso(e.first_alarm_ns).slice(5, 16) : "–"}</td><td class="num">${e.lead_min != null ? `${e.lead_min.toFixed(1)}분` : "–"}</td>` +
      `<td class="q">${esc(e.reason)}</td></tr>`).join("") + "</tbody>";
  $("v-events").querySelectorAll("tr[data-on]").forEach((tr) => {
    const go = () => { vst.focus = Number(tr.dataset.on); vst.sel = null; renderVerifySel(V); renderVerifyPlot(V); $("v-plot").scrollIntoView({ block: "nearest" }); };
    tr.addEventListener("click", go);
    tr.addEventListener("keydown", (ev) => { if (ev.key === "Enter") go(); });
  });
  // 보조: 평가 제외 사유 수
  const ex = Object.entries(V.cgm_excl_by_state).sort((a, b) => b[1] - a[1])
    .map(([k, v]) => `${k === "rec_excl" ? "회복기 제외" : (V.state_ko[k] || k)} ${v}`).join(", ");
  const ef = Object.entries(V.ecg_fail_by_level).sort().map(([k, v]) => `${k} ${v}`).join(", ");
  const cc = V.cat_counts;
  $("v-aux").innerHTML = [
    ["저혈당 사건 정의", "CGM 70 mg/dL 이하가 15분 이상 이어진 새 사건입니다. 시작 = 그 묶음의 첫 70 이하 측정이며 바로 앞 측정이 70 초과일 때만 확실한 시작으로 봅니다. 예측 시점에 이미 저혈당이거나 회복 직후(35분)인 창은 예측 대상이 아닙니다."],
    ["예측 범위와 선행 시간", `${vst.h}분 지평 예측은 예측 시점 t 초과 ~ t + ${vst.h}분 안에 새 사건이 시작하는지를 봅니다. 선행 시간 = 사건 시작 시각 - 그 사건에 귀속된 첫 경보의 예측 시점이며, 사후에 잰 값입니다. 모델이 시작 시각을 알려 주는 것은 아닙니다.`],
    ["평가에 쓴 창", `층 A 라벨 음성 ${cc.neg || 0}창, 양성 ${cc.pos || 0}창입니다. 사건 귀속은 경보 시점 뒤 ${vst.h}분 안에 시작하는 사건입니다.`],
    ["CGM 기반 평가 제외", `${cc.cgm_excl || 0}창(${ex}). 예측 성공이나 실패로 세지 않습니다.`],
    ["ECG 품질 미통과", `${cc.ecg_fail || 0}창(${ef}). 신호가 없어 예측하지 않았으며 평가 제외와 따로 셉니다.`],
    ["층 B", `${cc.tier_b || 0}창. 점수는 있지만 연구 사건 평가에 넣지 않습니다.`],
    ["사건 단위와 창 단위", "이 화면은 저혈당 사건 하나를 한 번으로 세는 사건 단위 평가입니다(탐지율·오경보·선행 시간). 5분 창 하나를 한 표본으로 보는 분류 성능(AUROC 등)은 모델 성능 분석에 있습니다."],
    ["표에 없는 사건", `ECG 기록 기간 밖 사건 ${V.n_events_outside}개와 시작 시각이 불확실한 사건 ${V.n_events_uncertain}개는 표에 넣지 않았습니다. 평가 제외 사유는 웹앱 분류입니다.`],
  ].map(([h, t]) => `<section><h3>${h}</h3><p>${esc(t)}</p></section>`).join("");
  syncHash();
}

// 사건 결과 칩: 평가 가능 사건은 연구 판정 그대로, 평가 불가는 CGM 기반 제외(앰버)와 ECG로 예측 불가(회색)를 나눈다
function evChip(e) {
  if (e.evaluable) return [e.result === "예측 성공" ? "complete" : "risk-o", e.result];
  if (e.reason.includes("ECG")) return ["partial", "ECG로 예측 불가"];
  if (e.reason.includes("층 B")) return ["partial", "층 B만"];
  return ["pending", "평가 제외"];
}

function renderVerifyPlot(V) {
  const W = V.windows;
  const xs = W.map((w) => iso(w.t_ns));
  const traces = [];
  const shapes = [];
  // 1단: CGM(사후 자료)
  traces.push({ type: "scatter", mode: "lines", x: vst.cgm.map((c) => iso(c.t_ns)), y: vst.cgm.map((c) => c.value_mgdl), yaxis: "y",
    name: "CGM (사후)", line: { color: C.ink, width: 1.3 }, connectgaps: false, hovertemplate: "%{x}<br>CGM %{y} mg/dL<extra></extra>" });
  shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: 70, y1: 70, line: { color: C.risk, width: 1, dash: "dot" } });
  V.events.forEach((e) => shapes.push({ type: "rect", x0: iso(e.onset_ns), x1: iso(e.end_ns), yref: "y domain", y0: 0, y1: 1, fillcolor: "#FCEBEC",
    line: { width: 0 }, layer: "below" }));
  // 2단: 원점수·임계값·경보(서버 판정 그대로)
  const sx = [], sy = [];
  W.forEach((w, i) => {
    if (i > 0 && w.t_ns - W[i - 1].t_ns > 300e9) { sx.push(null); sy.push(null); }
    sx.push(xs[i]); sy.push(w.score);
  });
  traces.push({ type: "scatter", mode: "lines", x: sx, y: sy, yaxis: "y2", name: "원점수", line: { color: C.ink2, width: 1 }, hovertemplate: "%{x}<br>원점수 %{y:.4f}<extra></extra>" });
  shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, yref: "y2", y0: V.thr, y1: V.thr, line: { color: C.risk, width: 1, dash: "dash" } });
  const pick = (f) => W.filter(f);
  const tA = pick((w) => w.fired && w.y === 1), fA = pick((w) => w.fired && w.y === 0), sp = pick((w) => w.suppressed);
  traces.push({ type: "scatter", mode: "markers", x: tA.map((w) => iso(w.t_ns)), y: tA.map((w) => w.score), yaxis: "y2", name: "사건 귀속 경보",
    marker: { symbol: "triangle-up", size: 11, color: C.risk }, hovertemplate: "%{x}<br>경보(사건 귀속)<extra></extra>" });
  traces.push({ type: "scatter", mode: "markers", x: fA.map((w) => iso(w.t_ns)), y: fA.map((w) => w.score), yaxis: "y2", name: "오경보",
    marker: { symbol: "triangle-up-open", size: 10, color: C.risk, line: { width: 1.5 } }, hovertemplate: "%{x}<br>오경보<extra></extra>" });
  traces.push({ type: "scatter", mode: "markers", x: sp.map((w) => iso(w.t_ns)), y: sp.map((w) => w.score), yaxis: "y2", name: "불응기 억제",
    marker: { size: 4, color: C.gray }, hovertemplate: "%{x}<br>임계값 이상, 불응기로 발령 안 함<extra></extra>" });
  // 예측 지평 띠: 사건에 귀속된 경보 시점 ~ 시점 + H분
  tA.forEach((w) => shapes.push({ type: "rect", x0: iso(w.t_ns), x1: iso(w.t_ns + vst.h * 60e9), yref: "y2 domain", y0: 0, y1: 1,
    fillcolor: "#E3F2F0", line: { width: 0 }, layer: "below" }));
  // 3단: 평가 레인
  VCAT.forEach(([k, name, col]) => {
    const r = pick((w) => w.eval_cat === k);
    traces.push({ type: "scatter", mode: "markers", x: r.map((w) => iso(w.t_ns)), y: r.map(() => 0), yaxis: "y3", name,
      marker: { symbol: "line-ns", size: 16, line: { width: 3, color: col } },
      customdata: r.map((w) => (k === "cgm_excl" ? (V.state_ko[w.state] || w.state) : "")),
      hovertemplate: `%{x}<br>${name}%{customdata}<extra></extra>` });
  });
  // 보기 범위: 고른 사건 앞뒤 4시간, 없으면 첫 평가 사건(시간순, 결과를 보지 않는 규칙)
  const first = V.events.find((e) => e.evaluable);
  const c = vst.focus || (first ? first.onset_ns : W[0].t_ns);
  // 선택 시점(대시보드 연결·시연 사례): 세로선 + 검사용 기록
  const el = $("v-plot");
  if (vst.sel) {
    shapes.push({ type: "line", x0: iso(vst.sel), x1: iso(vst.sel), yref: "paper", y0: 0, y1: 1, line: { color: C.teal, width: 2 } });
    const sw = W.find((w) => w.t_ns === vst.sel);
    el.dataset.selX = iso(vst.sel);
    el.dataset.selScore = sw && sw.score != null ? String(sw.score) : "";
  } else { delete el.dataset.selX; delete el.dataset.selScore; }
  const range = [iso(c - 4 * 3600e9), iso(c + 4 * 3600e9)];
  const ax = (dom, title, extra) => Object.assign({ domain: dom, gridcolor: "#EEF1F4", zeroline: false, title: { text: title, font: { size: 12 } } }, extra || {});
  Plotly.react("v-plot", traces, plotLayout({
    height: 520, margin: { l: 70, r: 16, t: 8, b: 36 }, shapes, showlegend: true,
    legend: { orientation: "h", y: -0.08, font: { size: 12 } },
    xaxis: Object.assign(plotLayout().xaxis, { range, anchor: "y3" }),
    yaxis: ax([0.56, 1], "CGM mg/dL"), yaxis2: ax([0.16, 0.5], "원점수"),
    yaxis3: ax([0, 0.08], "평가", { showticklabels: false, range: [-1, 1], showgrid: false }),
  }), PLOT_CFG);
  refit($("v-plot"));
}

// 평가 구분 이름(서버 eval_cat)
const VCAT_KO = { pos: "평가 창(양성)", neg: "평가 창(음성)", cgm_excl: "CGM 기반 평가 제외", ecg_fail: "ECG 품질 미통과", tier_b: "층 B(연구 사건 평가 제외)" };

// 선택 시점 상자: 대시보드 연결·시연 사례로 고른 예측 시점의 창 판정·연구 평가·실제 결과(사후)
function renderVerifySel(V) {
  const el = $("v-sel");
  if (!vst.sel || !V.available) { el.hidden = true; el.innerHTML = ""; return; }
  el.hidden = false;
  const w = V.windows.find((x) => x.t_ns === vst.sel);
  const t = vst.sel, H = V.horizon;
  const head = `<h2>선택한 예측 시점 ${iso(t).slice(5, 16)}</h2>`;
  if (!w) { el.innerHTML = head + `<p class="hint">이 시점의 창이 검증 표에 없습니다(기록 공백 등).</p>`; return; }
  const judge = w.score == null ? "점수 없음" : w.score >= V.thr ? `임계값 이상 (원점수 ${w.score.toFixed(4)} >= ${V.thr.toFixed(4)})` : `임계값 미만 (원점수 ${w.score.toFixed(4)} < ${V.thr.toFixed(4)})`;
  const evalc = (VCAT_KO[w.eval_cat] || w.eval_cat) + (w.eval_cat === "cgm_excl" ? `: ${V.state_ko[w.state] || w.state}` : "");
  const research = w.fired ? `경보로 셈 (불응기 ${V.refract}분)` : w.suppressed ? `불응기로 세지 않음 (직전 ${V.refract}분 안에 경보)` : (w.eval_cat === "pos" || w.eval_cat === "neg") ? "경보 아님" : "연구 사건 평가 대상 아님";
  let outcome;
  if (w.y === 1) {
    const e = V.events.find((x) => x.onset_ns > t && x.onset_ns <= t + H * 60e9);
    outcome = `범위 안에 새 저혈당 시작${e ? `: 사건 ${e.event}, 시작 ${iso(e.onset_ns).slice(5, 16)}` : ""}`;
  } else if (w.y === 0) outcome = "범위 안에 새 저혈당 시작 없음";
  else outcome = "판정 제외 (위 평가 구분 참고)";
  const kind = w.fired && w.y === 1 ? "예측 성공 (사건에 귀속된 경보)" : w.fired && w.y === 0 ? "오경보" : !w.fired && w.y === 1 ? "이 시점에는 경보 없음" : "";
  const rows = [["ECG 입력", `${iso(t - 300e9).slice(5, 16)} ~ ${hmOnly(t)}`], ["예측 시점", iso(t).slice(5, 16)],
    ["예측 범위", `${hmOnly(t)} 초과 ~ ${hmOnly(t + H * 60e9)} (${H}분 지평)`], ["창 판정", judge], ["연구 평가 구분", evalc],
    ["연구 사건 경보", research], ["실제 결과 (사후 CGM)", outcome]].concat(kind ? [["이 시점의 판정", kind]] : []);
  el.innerHTML = head + `<dl class="p-kv sel-kv">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("")}</dl>` +
    `<p class="hint">${esc(V.set)}, ${esc(modelLabel(V.model))}, ${H}분 지평, 불응기 ${V.refract}분 기준입니다.</p>`;
}

// ---------------------------------------------------------------- 예측 결과 검증: 개별 예측(5분 창 하나) 검증(2026-11-30)
// 라벨(y)·사건 시작은 서버 라벨 표(/api/eval/labels, 연구 라벨 그대로), 점수·임계값은 검증 API(연구 사건 평가와 같은 추론)에서 읽는다.
// 창 판정은 연구와 같은 비교(score >= thr). 라벨이 없는 창(CGM 기반 평가 제외 등)은 '검증 불가'로 둔다.
const labP = {};
function loadLabels(h) {
  if (!labP[h]) labP[h] = api(`/api/eval/labels?h=${h}`).then((L) => new Map(L.map((r) => [r.t_ns, r]))).catch((e) => { delete labP[h]; throw e; });
  return labP[h];
}
const verifyT = () => vst.sel || (st.grid ? tEnd(st.grid[st.wi]) : null);
const CONF_KO = { TP: "참 양성", FP: "거짓 양성", TN: "참 음성", FN: "거짓 음성", NA: "검증 불가" };
async function renderVerifyOne(V) {
  const t = verifyT(), H = vst.h, tk = ticket("vone");
  if (!t) return;
  let L, cgm;
  try { [L, cgm] = await Promise.all([loadLabels(H), vst.cgmP]); } catch (e) { $("v-one-head").innerHTML = retryBox(`라벨을 불러오지 못했습니다. ${e.message}`, "verify"); return; }
  if (isStale("vone", tk)) return;
  const g = st.grid.find((x) => tEnd(x) === t);
  const lab = L.get(t);
  const win = V && V.available ? V.windows.find((x) => x.t_ns === t) : null;
  const score = win && win.score != null ? win.score : null;
  const thr = V && V.available ? V.thr : null;
  const linked = !!(V && V.available);
  const y = lab ? lab.y : null;
  let judge, jstate;
  if (!g || g.category !== "pass") { judge = "분석 불가 (ECG 품질 미통과)"; jstate = "quality"; }
  else if (!linked) { judge = "추론 미연동 (웹앱 모델 없음)"; jstate = "nobundle"; }
  else if (score == null) { judge = "점수 없음"; jstate = "quality"; }
  else { jstate = score >= thr ? "risk" : "below"; judge = DSTATE[jstate][0]; }
  let conf = "NA", confWhy = "";
  if (y !== 1 && y !== 0) confWhy = lab ? `실제 라벨을 확정할 수 없는 창(${(V && V.state_ko && V.state_ko[lab.state]) || lab.state || "평가 제외"}${lab.rec_excl ? ", 회복기" : ""})` : "라벨 표에 없는 창";
  else if (jstate === "risk") conf = y === 1 ? "TP" : "FP";
  else if (jstate === "below") conf = y === 1 ? "FN" : "TN";
  else confWhy = "모델 판정이 없어 비교할 수 없음";
  const eo = lab ? lab.event_onset : null;
  const onset = eo == null || eo === "" ? null : typeof eo === "number" ? eo : Date.parse(String(eo).replace(" ", "T") + "Z") * 1e6;
  const onsetIn = onset && onset > t && onset <= t + H * 60e9 ? onset : null;
  const head = $("v-one-head");
  head.innerHTML = `<div class="v-text"><p class="v-line">${iso(t).slice(0, 16)} 기준, ${H}분 이내 예측을 실제 CGM으로 확인합니다.</p>` +
    `<p class="v-sub">${esc(st.set)}, ${esc(modelLabel(st.model))}. 기준 시각은 대시보드에서 고른 시각을 따릅니다. 사건 단위 탭의 시연 사례를 누르면 그 시각으로 바뀝니다.</p></div>` +
    `<span class="conf-tag ${conf}" title="${CONF_KO[conf]}">${conf === "NA" ? "검증 불가" : conf}</span>`;
  const rows = [
    ["ECG 입력 구간", `${iso(t - 300e9).slice(5, 16)} ~ ${hmOnly(t)}`], ["예측 기준 시각", iso(t).slice(0, 16)],
    ["예측 지평", `${H}분 이내 (${hmOnly(t)} 초과 ~ ${hmOnly(t + H * 60e9)})`],
    ["모델 원점수", score != null ? score.toFixed(4) : "–"], ["적용 임계값", thr != null ? thr.toFixed(4) : "–"], ["창 판정", judge],
    ["실제 라벨", y === 1 ? "양성: 범위 안에 새 저혈당 시작" : y === 0 ? "음성: 범위 안에 새 저혈당 시작 없음" : "검증 불가"],
    ["실제 새 저혈당 시작", onsetIn ? `${iso(onsetIn).slice(5, 16)} (기준 시각 뒤 ${((onsetIn - t) / 60e9).toFixed(1)}분)` : y === 0 ? "범위 안 없음" : "–"],
  ];
  $("v-one-detail").innerHTML = `<div class="dstate"><span class="conf"><span class="conf-tag ${conf}">${conf === "NA" ? "?" : conf}</span><small>${esc(conf === "NA" ? confWhy : CONF_KO[conf])}</small></span></div>` +
    `<dl class="kv-d">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>` +
    `<p class="d-note">창 하나의 임계값 초과는 사건 단위 경보와 다릅니다. 사건 단위 경보는 불응기(R${vst.r})를 적용해 사건 단위 검증 탭에서 셉니다.</p>`;
  // 그래프: 기준 시각 앞 1시간 ~ 예측 범위 끝 뒤 1시간
  const a = t - 3600e9, b = t + (H + 60) * 60e9;
  const C2 = cgm.filter((c) => c.t_ns >= a && c.t_ns <= b);
  const el = $("v-one-plot");
  el.innerHTML = "";
  const shapes = [
    { type: "rect", x0: iso(t - 300e9), x1: iso(t), yref: "paper", y0: 0, y1: 1, fillcolor: "rgba(12,42,70,0.16)", line: { width: 0 }, layer: "below" },
    { type: "rect", x0: iso(t), x1: iso(t + H * 60e9), yref: "paper", y0: 0, y1: 1, fillcolor: "rgba(13,135,128,0.12)", line: { width: 0 }, layer: "below" },
    { type: "line", xref: "paper", x0: 0, x1: 1, y0: 70, y1: 70, line: { color: C.risk, width: 1.2, dash: "dot" } },
    { type: "line", x0: iso(t), x1: iso(t), yref: "paper", y0: 0, y1: 1, line: { color: C.teal, width: 2 } },
  ];
  const ann = [{ x: iso(t - 150e9), yref: "paper", y: 1, yanchor: "bottom", text: "ECG 입력", showarrow: false, font: { size: 11, color: C.ink } },
    { x: iso(t + H * 30e9), yref: "paper", y: 1, yanchor: "bottom", text: `예측 대상 ${H}분`, showarrow: false, font: { size: 11, color: C.teal } }];
  if (onset && onset >= a && onset <= b) {
    shapes.push({ type: "line", x0: iso(onset), x1: iso(onset), yref: "paper", y0: 0, y1: 1, line: { color: C.risk, width: 2 } });
    ann.push({ x: iso(onset), yref: "paper", y: 0.02, yanchor: "bottom", xanchor: "left", text: " 새 저혈당 시작", showarrow: false, font: { size: 11, color: C.risk } });
  }
  const ys = C2.map((c) => c.value_mgdl).filter((v) => v != null);
  Plotly.react(el, [{ type: "scatter", mode: "lines+markers", x: C2.map((c) => iso(c.t_ns)), y: C2.map((c) => c.value_mgdl), line: { color: C.ink, width: 1.6 }, marker: { size: 4, color: C.ink },
    connectgaps: false, hovertemplate: "%{x|%H:%M}<br>CGM %{y} mg/dL<extra></extra>", name: "CGM (사후)" }],
  plotLayout({ height: 330, margin: { l: 56, r: 16, t: 22, b: 36 }, shapes, annotations: ann,
    xaxis: Object.assign(plotLayout().xaxis, { range: [iso(a), iso(b)], tickformat: "%H:%M" }),
    yaxis: { title: { text: "CGM mg/dL", font: { size: 12 } }, gridcolor: "#EEF1F4", zeroline: false, range: [Math.min(50, ...(ys.length ? ys : [60])) - 5, Math.max(180, ...(ys.length ? ys : [150])) + 10] } }), PLOT_CFG);
  if (!C2.length) el.insertAdjacentHTML("afterbegin", `<p class="hint">이 구간에 CGM 기록이 없습니다.</p>`);
  refit(el);
  $("page-verify").dataset.one = `${t}|${H}|${conf}|${score == null ? "" : score}`;
}

// 사건 단위 요약 수치(R 하나): 서버 연구 사건 평가 결과(summary)와 사건 표의 선행 시간
function evSummary(V) {
  const s = V.summary;
  const lead = V.events.filter((e) => e.evaluable && e.lead_min != null).map((e) => e.lead_min).sort((a, b) => a - b);
  const med = lead.length ? (lead.length % 2 ? lead[(lead.length - 1) / 2] : (lead[lead.length / 2 - 1] + lead[lead.length / 2]) / 2) : null;
  return { ev: s.n_events_eval, det: s.n_detected, miss: s.n_events_eval - s.n_detected, fired: s.n_fired, fa: s.n_false_alarm, ta: s.n_true_alarm,
    rate: s.n_events_eval ? s.n_detected / s.n_events_eval : null, fah: s.neg_hours ? s.n_false_alarm / s.neg_hours : null, ppv: s.n_fired ? s.n_true_alarm / s.n_fired : null, lead: med, nlead: lead.length };
}
const vCache = {};
function loadVerify(set, model, h, r) {
  const k = `${set}|${model}|${h}|${r}`;
  if (!vCache[k]) vCache[k] = api(`/api/eval/verify?set=${set}&model=${model}&h=${h}&r=${r}`).catch((e) => { delete vCache[k]; throw e; });
  return vCache[k];
}
async function renderEventKpis(V) {
  const E = evSummary(V);
  const k = [
    ["유효 저혈당 사건", E.ev, "개", "평가 가능 사건"], ["탐지 사건", E.det, "개", "사건 전에 경보"], ["미탐지 사건", E.miss, "개", ""],
    ["전체 경보", E.fired, "회", `불응기 R${V.refract}`], ["오경보", E.fa, "회", ""],
    ["사건 탐지율", E.rate == null ? "–" : E.rate.toFixed(3), "", `${E.det}/${E.ev}`], ["FA/h", E.fah == null ? "–" : E.fah.toFixed(2), "", "평가 음성 관찰 시간당"],
    ["경보 PPV", E.ppv == null ? "–" : E.ppv.toFixed(3), "", `참 경보 ${E.ta}회`], ["Lead time 중앙값", E.lead == null ? "–" : E.lead.toFixed(1), E.lead == null ? "" : "분", `탐지 ${E.nlead}건`],
  ];
  $("v-kpis").innerHTML = k.map(([a, v, u, sub], i) => `<div${i === 5 ? ' class="main-k"' : ""}><dt>${a}</dt><dd>${v}${u ? `<small>${u}</small>` : ""}</dd>${sub ? `<span class="kpi-sub">${esc(sub)}</span>` : ""}</div>`).join("");
  // R15·R30·R60 비교(같은 집합·모델·지평)
  const tk = ticket("vr");
  let rows;
  try { rows = await Promise.all([15, 30, 60].map((r) => loadVerify(st.set, st.model, vst.h, r))); } catch (e) { $("v-rtab").innerHTML = `<tbody><tr><td class="q">불응기 비교를 불러오지 못했습니다. ${esc(e.message)}</td></tr></tbody>`; return; }
  if (isStale("vr", tk)) return;
  $("v-rtab").innerHTML = `<thead><tr><th>경보 억제</th><th class="num">유효 사건</th><th class="num">탐지</th><th class="num">미탐지</th><th class="num">경보</th><th class="num">오경보</th><th class="num">탐지율</th><th class="num">FA/h</th><th class="num">PPV</th><th class="num">Lead time 중앙값</th><th>연구 결과 대조</th></tr></thead><tbody>` +
    rows.map((X) => { const e = evSummary(X); return `<tr class="${X.refract === 30 ? "hl" : ""}"><th scope="row">R${X.refract}${X.refract === 30 ? " (주)" : " (보조)"}</th><td class="num">${e.ev}</td><td class="num">${e.det}</td><td class="num">${e.miss}</td><td class="num">${e.fired}</td><td class="num">${e.fa}</td>` +
      `<td class="num">${e.rate == null ? "–" : e.rate.toFixed(3)}</td><td class="num">${e.fah == null ? "–" : e.fah.toFixed(2)}</td><td class="num">${e.ppv == null ? "–" : e.ppv.toFixed(3)}</td><td class="num">${e.lead == null ? "–" : e.lead.toFixed(1) + "분"}</td>` +
      `<td><span class="chip ${X.match ? "ok" : "risk-o"}">${X.match ? "일치" : "다름"}</span></td></tr>`; }).join("") + "</tbody>";
}
function setVerifyTab(t) {
  vst.tab = t === "event" ? "event" : "one";
  $("v-tabs").querySelectorAll("[role=tab]").forEach((b) => { const on = b.dataset.vt === vst.tab; b.setAttribute("aria-selected", on ? "true" : "false"); b.tabIndex = on ? 0 : -1; });
  $("v-one").hidden = vst.tab !== "one";
  $("v-event").hidden = vst.tab !== "event";
  document.querySelectorAll(`#v-${vst.tab} .js-plotly-plot`).forEach((el) => Plotly.Plots.resize(el));
}

// 시연 사례: 현재 설정에서 시간순 첫 성공·오경보·미탐지(결과 크기를 보고 고르지 않는 규칙). 전체 성능을 대표하지 않음
function renderCases(V) {
  const el = $("v-cases");
  const ok = V.events.filter((e) => e.evaluable && e.result === "예측 성공").sort((a, b) => a.onset_ns - b.onset_ns)[0];
  const fa = V.windows.filter((w) => w.fired && w.y === 0).sort((a, b) => a.t_ns - b.t_ns)[0];
  const ms = V.events.filter((e) => e.evaluable && e.result !== "예측 성공").sort((a, b) => a.onset_ns - b.onset_ns)[0];
  // 미탐지 사례의 시점 = 그 사건을 예측했어야 할 양성 창 중 사건 시작에 가장 가까운 예측 시점
  const msT = ms ? Math.max(...V.windows.filter((w) => w.y === 1 && w.t_ns < ms.onset_ns && ms.onset_ns - w.t_ns <= V.horizon * 60e9).map((w) => w.t_ns)) : -Infinity;
  const cases = [
    ok && ["성공", `사건 ${ok.event}, ${hm(ok.first_alarm_ns)} 경보`, ok.first_alarm_ns, ok.onset_ns],
    fa && ["오경보", `${hm(fa.t_ns)} 경보, 범위 안 시작 없음`, fa.t_ns, fa.t_ns],
    ms && isFinite(msT) && ["미탐지", `사건 ${ms.event}, ${hm(ms.onset_ns)} 시작`, msT, ms.onset_ns],
  ].filter(Boolean);
  const s = V.summary;
  el.innerHTML = `<div class="cases-h"><h2>시연 사례</h2><p class="hint">현재 설정에서 시간순으로 처음 나오는 성공·오경보·미탐지 사례입니다. 사례 하나는 전체 성능을 대표하지 않습니다. 전체: 평가 가능 사건 ${s.n_events_eval}개 중 ${s.n_detected}개 경보, 오경보 ${s.n_false_alarm}회.</p></div>` +
    `<div class="cases-b">${cases.map(([k, lab, t, f]) => `<button type="button" class="case" data-kind="${k}" data-t="${t}" data-f="${f}"><span class="k">${k}</span>${esc(lab)}</button>`).join("")}</div>`;
  el.querySelectorAll("button.case").forEach((b) => b.addEventListener("click", () => {
    vst.sel = Number(b.dataset.t); vst.focus = Number(b.dataset.f);
    el.querySelectorAll("button.case").forEach((x) => x.setAttribute("aria-pressed", x === b ? "true" : "false"));
    renderVerifySel(V); renderVerifyPlot(V); renderVerifyOne(V); syncHash();
    $("v-sel").scrollIntoView({ block: "nearest", behavior: "smooth" });
  }));
}

// 주소 #verify?t=..&set=..&model=..&h=.. (대시보드 연결): 같은 시점·집합·모델·지평으로 맞춘다
// 집합·모델은 applyGlobalQuery가 맞춘다. 여기서는 지평·불응기·선택 시점. 바뀌었으면 true
function applyVerifyQuery() {
  const q = st.query;
  if (!q) return false;
  let ch = false;
  if ((q.get("vt") === "one" || q.get("vt") === "event") && q.get("vt") !== vst.tab) { setVerifyTab(q.get("vt")); ch = true; }
  const h = Number(q.get("h")), r = Number(q.get("r")), t = Number(q.get("t"));
  if (HORIZONS.includes(h) && h !== vst.h) { vst.h = h; $("v-h").value = String(h); ch = true; }
  if ([15, 30, 60].includes(r) && r !== vst.r) { vst.r = r; $("v-r").value = String(r); ch = true; }
  if (t && t !== vst.sel) { vst.sel = t; vst.focus = t; ch = true; }
  if (!q.get("t") && vst.sel && q.get("h")) { vst.sel = null; ch = true; }
  return ch;
}

function bindVerify() {
  $("v-tabs").querySelectorAll("[role=tab]").forEach((b) => b.addEventListener("click", () => { setVerifyTab(b.dataset.vt); if (vst.data) renderVerifyOne(vst.data); syncHash(); }));
  $("v-h").addEventListener("change", (e) => { vst.h = Number(e.target.value); vst.focus = null; vst.sel = null; renderVerify().catch(verifyError); });
  $("v-r").addEventListener("change", (e) => { vst.r = Number(e.target.value); renderVerify().catch(verifyError); });
}
function verifyError(e) { $("v-one-head").innerHTML = retryBox(`검증 자료를 불러오지 못했습니다. ${e.message}`, "verify"); $("v-verdict").innerHTML = retryBox(`검증 자료를 불러오지 못했습니다. ${e.message}`, "verify"); }
// 추론 응답을 받지 못했을 때: 연결 여부를 알 수 없으므로 '미연동'으로 요약하지 않는다(점검 ?audit=error에서 발견, 2026-11-30 3차)
function summaryError(e) {
  const el = $("d-brief");
  el.dataset.state = "error";
  el.dataset.summary = `${st.set}|${st.grid ? tEnd(st.grid[st.wi]) : ""}|error|`;
  $("sig-title").textContent = "결과를 불러오지 못함";
  $("sig-msg").textContent = "추론 결과를 불러오지 못해 이 시각의 판정을 알릴 수 없습니다. 아래 오류 안내의 '다시 시도'를 누르세요.";
  $("sig-sub").textContent = e.message;
  $("cmp-hint").textContent = "추론 결과를 불러오지 못해 칸 상태(연결 여부 포함)를 확인할 수 없습니다. 아래 칸 상태는 확인 전 표시입니다.";
}
function dashError(e) {
  summaryError(e); setAlert("error", "화면을 갱신하지 못했습니다", `${e.message} 아래 버튼으로 다시 시도할 수 있습니다.`, []); $("alert-msg").insertAdjacentHTML("afterend", `<button type="button" class="btn-retry" data-retry="all">다시 시도</button>`); }
function perfError(e) { $("p-verdict").innerHTML = retryBox(`성능 집계를 불러오지 못했습니다. ${e.message}`, "perf"); }
function loadOverview() {
  if (!st.ovP) st.ovP = api("/api/infer/overview").then((o) => (st.ov = o)).catch((e) => { st.ovP = null; throw e; });
  return st.ovP;
}
function patientsError(e) { $("pt-stats").innerHTML = retryBox(`환자 자료를 불러오지 못했습니다. ${e.message}`, "patients"); }

// ---------------------------------------------------------------- ECG·HRV 분석(경로 B = 원본 ECG 직접 추론, 경로 A = 동결 특징)
// 품질·R-peak·특징·점수는 서버가 연구 함수로 계산한 값과 대조 결과를 그대로 그린다. 화면에서 다시 판정하지 않는다.
// 2026-11-30: 처리 흐름 6단계, RR·심박수, 집합별 모델 입력 특징(단위·의미), 보조 분석(PSD = 연구 F2 독립 재계산 함수, Poincaré = M0 이웃 쌍).
const sst = { cases: null, cur: null, data: null, seg: 0, aux: {} };
const isTrue = (b) => b === true;
// 특징 설명(NeuroKit2 0.2.13 hrv_time·hrv_nonlinear·hrv_frequency 정의와 v1 M0 정의). [단위, 의미]. 계산에는 쓰지 않는다.
const FEAT_DESC = {
  MeanNN: ["ms", "NN 간격의 평균. 심박이 빠를수록 작아짐"], SDNN: ["ms", "NN 간격의 표준편차. 5분 전체 변동 크기"],
  RMSSD: ["ms", "이웃 NN 간격 차이의 제곱평균제곱근. 박동 사이 짧은 변화"], pNN50: ["%", "이웃 NN 차이가 50 ms를 넘는 비율"],
  SD2: ["ms", "Poincaré plot 긴 축 방향 퍼짐. 비교적 긴 변동"],
  SDANN1: ["ms", "1분 구간별 평균 NN의 표준편차"], SDNNI1: ["ms", "1분 구간별 SDNN의 평균"],
  CVNN: ["비율", "SDNN / MeanNN"], MedianNN: ["ms", "NN 간격의 중앙값"], MadNN: ["ms", "NN 간격의 중앙값 절대 편차"],
  MCVNN: ["비율", "MadNN / MedianNN"], IQRNN: ["ms", "NN 간격의 사분위 범위"], SDRMSSD: ["비율", "SDNN / RMSSD"],
  Prc20NN: ["ms", "NN 간격의 20 백분위수"], Prc80NN: ["ms", "NN 간격의 80 백분위수"], pNN20: ["%", "이웃 NN 차이가 20 ms를 넘는 비율"],
  HTI: ["무단위", "HRV 삼각 지수. NN 개수 / 히스토그램 최빈 칸 높이"], CVSD: ["비율", "RMSSD / MeanNN"],
  MinNN: ["ms", "가장 짧은 NN 간격"], MaxNN: ["ms", "가장 긴 NN 간격"], TINN: ["ms", "NN 히스토그램을 삼각형으로 근사한 밑변 폭"],
  CSI: ["비율", "심장 교감 지수. SD2 / SD1"], CVI: ["무단위", "심장 미주 지수. log10(16 x SD1 x SD2)"], CSI_Modified: ["ms", "수정 CSI. (4 x SD2)^2 / (4 x SD1)"],
  PIP: ["비율", "심박 변화 방향이 바뀌는 변곡점의 비율"], IALS: ["무단위", "가속·감속 구간 평균 길이의 역수"],
  PSS: ["비율", "짧은 가속·감속 구간(3 박동 미만)에 속한 간격의 비율"], PAS: ["비율", "가속과 감속이 번갈아 나오는 구간에 속한 간격의 비율"],
  GI: ["%", "Guzik 지수. Poincaré 대각선 위쪽 점의 거리 비중"], SI: ["%", "Slope 지수. 대각선 위쪽 점의 각도 비중"],
  AI: ["%", "Area 지수. 대각선 위쪽 점의 면적 비중"], PI: ["%", "Porta 지수. 대각선 아래쪽 점의 개수 비중"],
  C1d: ["비율", "단기 변동(SD1) 중 감속 기여"], SD1d: ["ms", "감속 쪽 단기 변동"], SD1a: ["ms", "가속 쪽 단기 변동"],
  C2d: ["비율", "장기 변동(SD2) 중 감속 기여"], SD2d: ["ms", "감속 쪽 장기 변동"], SD2a: ["ms", "가속 쪽 장기 변동"],
  Cd: ["비율", "전체 변동(SDNN) 중 감속 기여"], SDNNd: ["ms", "감속 쪽 전체 변동"], SDNNa: ["ms", "가속 쪽 전체 변동"],
  DFA_alpha1: ["무단위", "탈경향 변동 분석 단기 척도 지수(4~16 박동)"], DFA_alpha2: ["무단위", "탈경향 변동 분석 장기 척도 지수(16 박동 이상)"],
  ApEn: ["무단위", "근사 엔트로피. 패턴 반복이 적을수록 큼"], SampEn: ["무단위", "표본 엔트로피. 패턴 반복이 적을수록 큼"],
  ShanEn: ["bit", "섀넌 엔트로피. 간격 분포의 퍼짐"], FuzzyEn: ["무단위", "퍼지 엔트로피"], MSEn: ["무단위", "다중 척도 엔트로피"],
  CMSEn: ["무단위", "복합 다중 척도 엔트로피"], RCMSEn: ["무단위", "개선 복합 다중 척도 엔트로피"],
  CD: ["무단위", "상관 차원"], HFD: ["무단위", "Higuchi 프랙털 차원"], KFD: ["무단위", "Katz 프랙털 차원"], LZC: ["무단위", "Lempel-Ziv 복잡도"],
  Symbolic_EqualProb4_0V: ["비율", "기호 동역학(4 기호): 3 박동 패턴 중 변화 없는 패턴 비율"],
  Symbolic_EqualProb4_1V: ["비율", "기호 동역학(4 기호): 한 번 변하는 패턴 비율"],
  Symbolic_EqualProb4_2LV: ["비율", "기호 동역학(4 기호): 같은 방향으로 두 번 변하는 패턴 비율"],
  Symbolic_EqualProb4_2UV: ["비율", "기호 동역학(4 기호): 반대 방향으로 두 번 변하는 패턴 비율"],
  VLF: ["ms²", "0.0033~0.04 Hz 파워. 5분 창에서는 최소 주파수 이상 부분만"], LF: ["ms²", "0.04~0.15 Hz 파워"], VHF: ["ms²", "0.4~0.5 Hz 파워"],
  TP: ["ms²", "대역 파워 합(5분 창에서는 제한 대역)"], LFHF: ["비율", "LF / HF"], LFn: ["비율", "LF / TP"], HFn: ["비율", "HF / TP"], LnHF: ["ln(ms²)", "HF 파워의 자연로그"],
};
const MFDFA_DESC = { Width: "다중 프랙털 스펙트럼 폭", Peak: "스펙트럼 정점 위치", Mean: "스펙트럼 평균", Max: "스펙트럼 최댓값", Delta: "양 끝 차이",
  Asymmetry: "비대칭", Fluctuation: "요동 크기", Increment: "증가 정도" };
function featDesc(name) {
  if (FEAT_DESC[name]) return FEAT_DESC[name];
  const m = /^MFDFA_alpha([12])_(\w+)$/.exec(name);
  if (m) return ["무단위", `다중 프랙털 DFA ${m[1] === "1" ? "단기" : "장기"} 척도: ${MFDFA_DESC[m[2]] || m[2]}`];
  return ["", ""];
}

async function initSignal() {
  if (sst.cases) return;
  const R = await api("/api/infer/raw/cases");
  sst.cases = R.cases;
  $("s-case").innerHTML = R.cases.map((c, i) => `<option value="${i}">검증 사례: ${esc(c.name)}</option>`).join("") + `<option value="dash" hidden>대시보드에서 고른 창</option>`;
  $("s-case").addEventListener("change", (e) => { if (e.target.value !== "dash") loadSignal(sst.cases[Number(e.target.value)]); });
  const dashCase = (w) => ({ name: "대시보드에서 고른 창", session: w.session, win: w.win, dash: true, t: tEnd(w) });
  $("s-dash").addEventListener("click", () => { $("s-case").value = "dash"; loadSignal(dashCase(st.grid[st.wi])); });
  $("s-tabs").querySelectorAll("[role=tab]").forEach((b) => b.addEventListener("click", () => {
    if (b.dataset.set !== st.set) { $("sel-set").value = b.dataset.set; $("sel-set").dispatchEvent(new Event("change")); }
  }));
  $("s-aux-fold").addEventListener("toggle", () => { if ($("s-aux-fold").open) renderAuxPlots(); });
  const want = st.query && st.query.get("case");
  if ((want === "대시보드에서 고른 창" || want === null) && st.grid) {   // 기본 = 대시보드의 예측 기준 시각 창(메뉴 간 조건 유지)
    const t = Number((st.query && st.query.get("t")) || tEnd(st.grid[st.wi]));
    const i = st.grid.findIndex((g) => tEnd(g) === t);
    if (i >= 0) { $("s-case").value = "dash"; loadSignal(dashCase(st.grid[i])); return; }
  }
  const k = want ? sst.cases.findIndex((c) => c.name === want) : -1;
  $("s-case").value = String(Math.max(k, 0));
  loadSignal(sst.cases[Math.max(k, 0)]);
}
async function loadSignal(c) {
  sst.cur = c;
  $("s-verdict").innerHTML = `<div class="v-text"><p class="v-line">${esc(c.name)}: 원본 ECG에서 계산하는 중입니다.</p><p class="v-sub">처음 계산은 파일에서 필요한 구간을 찾느라 수 초 걸립니다.</p></div>`;
  try {
    const D = await busy("page-ecg", loadRaw(c));   // 대시보드와 같은 창이면 같은 응답을 다시 받지 않는다(읽기만 하므로 공유 가능)
    if (sst.cur !== c) return;
    sst.data = D;
    renderSignal();
    if ($("s-aux-fold").open) renderAuxPlots();
    syncHash();
  } catch (e) {
    if (sst.cur === c) $("s-verdict").innerHTML = retryBox(`원본 ECG를 계산하지 못했습니다. ${e.message}`, "signal");
  }
}
function scoreRow(D) { return (D.compare.scores || []).find((s) => s.set === st.set && s.model === st.model && s.horizon === 30); }
function renderSignal() {
  const D = sst.data;
  if (!D) return;
  $("page-ecg").dataset.rendered = `${sst.cur ? sst.cur.name : ""}|${st.set}|${st.model}|${D.t_end_ns}`;
  const q = D.quality, K = D.compare;
  const t0 = iso(D.t_start_ns).slice(5, 16), t1 = iso(D.t_end_ns).slice(11, 16);
  const hasVal = !!D.tier;
  const allOk = isTrue(K.quality_ok) && isTrue(K.tier_ok) &&
    (hasVal ? isTrue(K.peaks_ok) && isTrue(K.features_ok) && K.scores.every((s) => s.ok) : isTrue(K.no_value_ok));
  const sr = scoreRow(D);
  const fl = String(q.fail_level || ""), fk = fl.slice(0, 2), fwhy = fl.includes(":") ? fl.slice(fl.indexOf(":") + 1) : "";
  const lead = hasVal ? `${t0}~${t1} 창은 품질을 통과한 층 ${D.tier} 창입니다(${D.tier === "A" ? "주 분석 대상" : "보조 분석 대상"}).` : `${t0}~${t1} 창은 ${QTEXT[fk] || fl}로 판정되어 분석하지 않습니다.`;
  let sub;
  if (!hasVal) sub = `연구 판정 코드 ${fl}. R-peak·HRV·점수는 계산하지 않습니다(연구와 같음). 위험이 없다는 뜻이 아니며, 아래에 신호와 품질 판정만 표시합니다.`;
  else if (sr) sub = `ECG 입력 ${t0}~${t1}, 예측 기준 ${t1}. ${st.set}, ${modelLabel(st.model)}, 30분 지평 원점수가 임계값 ${sr.thr.toFixed(4)} ${sr.b >= sr.thr ? "이상(임계값 초과)" : "미만"}입니다. 두 경로 결과가 같습니다.`;
  else sub = `${st.set}, ${modelLabel(st.model)}는 웹앱 모델이 연결되지 않아 점수를 계산하지 않았습니다(추론 미연동). 특징까지 대조합니다.`;
  const paths = hasVal && sr ? `<p class="paths"><span><span class="path a">A 동결 특징</span>원점수 <span class="v">${sr.a.toFixed(6)}</span></span>` +
    `<span><span class="path b">B 원본 ECG</span>원점수 <span class="v">${sr.b.toFixed(6)}</span></span><span class="eq">차이 ${sr.diff === 0 ? "0" : sr.diff.toExponential(1)}</span></p>` : "";
  $("s-verdict").innerHTML = `<div class="v-text"><p class="v-line">${esc(lead)}</p><p class="v-sub">${esc(sub)}</p>${paths}</div>` +
    `<span class="match ${allOk ? "ok" : "bad"}">${allOk ? "원본 재계산 = 저장 값" : "원본 재계산과 저장 값 다름"}</span>`;
  const cols = new Set((st.sets || {})[st.set] || []);
  const fr = (D.features || []).filter((f) => cols.has(f.col));
  const nFeat = fr.filter((f) => f.b != null).length;
  const R = D.rr;
  const steps = [
    ["원본 ECG", `${D.signal.t_s.length.toLocaleString()}개 표본, 250 Hz, 앞 문맥 ${D.context_s}초 포함`, "done"],
    ["전처리·품질", hasVal ? `NeuroKit2 ecg_clean, 품질 통과(층 ${D.tier}${q.retry !== "not_needed" ? `, 재시도 ${q.retry}` : ""})` : `${QTEXT[fk] || fl}에서 멈춤${fwhy ? ` (${fwhy})` : ""}`, hasVal ? "done" : "stop"],
    ["R-peak 검출", hasVal ? `${K.n_peaks}개${isTrue(K.peaks_ok) ? ", 저장 피크와 같음" : ", 저장 피크와 다름"}` : "계산 안 함", hasVal ? "done" : "na"],
    ["RR 간격", hasVal && R ? `${R.n_rr}개 중 ${R.n_rr - R.n_excl}개 사용, ${R.n_excl}개 제외(300~2000 ms 밖)` : "계산 안 함", hasVal ? "done" : "na"],
    ["HRV 특징", hasVal ? `${st.set} ${nFeat}/${fr.length}개 계산, 최대 차 ${K.features_dmax === 0 ? "0" : K.features_dmax.toExponential(1)}` : "계산 안 함", hasVal ? "done" : "na"],
    ["모델 입력", hasVal ? (sr ? `원점수 ${sr.b.toFixed(4)}, ${sr.alarm_b ? "임계값 초과" : "임계값 미만"}` : `${st.set} ${fr.length}개 열, 모델 미연동`) : "입력 없음(분석 불가)", hasVal && sr ? "done" : "na"],
  ];
  $("s-steps").innerHTML = steps.map(([h, t, s]) => `<li data-s="${s}"><b>${h}</b>${esc(t)}</li>`).join("");
  renderStrip(D);
  renderDetail(D);
  renderRR(D);
  renderFeat(D);
  const tm = D.timing;
  $("s-aux").innerHTML = [
    ["경로 A와 경로 B", "경로 A는 동결 특징 파일에서 값을 읽어 저장 모델에 넣습니다. 경로 B는 같은 창을 원본 ECG에서 품질 판정, R-peak 검출, HRV 계산까지 다시 하고 저장 모델에 넣습니다. 두 경로의 모델과 임계값은 같습니다."],
    ["미래 신호", "창 끝(예측 기준 시각) 이후 ECG는 읽은 구간에서 잘라 계산에 넘기지 않습니다. 검출용 앞 문맥은 20초이며 세션 시작보다 앞으로 가지 않습니다."],
    ["RR 규칙", "HRV 특징은 5분 창 안에서 끝나는 RR 간격으로 계산합니다(첫 간격은 창 직전 마지막 R-peak에서 시작할 수 있음). 300 ms 미만이나 2000 ms 초과 RR은 빼고(M0 규칙), 이웃 차이 특징은 원래 RR 번호가 이어진 쌍만 씁니다."],
    ["ECG 외 정보", "세션 시작·끝 시각과 기록 번호(v1 세션 표)로 문맥 한계와 다른 세션 겹침을 판정합니다. 기기의 다른 파일(요약·RR·가속도), 라벨, CGM은 읽지 않습니다."],
    ["계산 시간", `읽기 ${tm.read_s}초(${D.read.mode === "block" ? "필요한 구간만" : "세션 전체"}), 품질 ${tm.quality_s}초${hasVal ? `, R-peak·F0 ${tm.peaks_f0_s}초, F1 ${tm.f1_s}초, F2 ${tm.f2_s}초` : ""}.`],
  ].map(([h, t]) => `<section><h3>${h}</h3><p>${esc(t)}</p></section>`).join("");
}
function renderStrip(D) {
  const x = D.signal.t_s, y = D.signal.clean;
  // 5차: WebGL 대신 SVG(대시보드와 같음). 표본 수는 그대로
  const traces = [{ type: "scatter", mode: "lines", x, y, line: { color: C.ink, width: 0.8 }, hoverinfo: "skip", name: "전처리 ECG" }];
  if (D.peaks) {
    traces.push({ type: "scatter", mode: "markers", x: D.peaks.map((i) => x[i]), y: D.peaks.map((i) => y[i]), marker: { color: C.teal, size: 5 },
      name: "R-peak", hovertemplate: "창 시작부터 %{x:.3f}초<extra>R-peak</extra>" });
  }
  const shapes = [{ type: "rect", x0: x[0], x1: 0, yref: "paper", y0: 0.16, y1: 1, fillcolor: "#EDF0F3", line: { width: 0 }, layer: "below" },
    { type: "line", x0: 300, x1: 300, yref: "paper", y0: 0, y1: 1, line: { color: C.ink, width: 1.5 } }];
  (D.segments || []).forEach((s) => shapes.push({ type: "rect", x0: s.seg * 10 + 0.15, x1: s.seg * 10 + 9.85, yref: "paper", y0: 0, y1: 0.1,
    fillcolor: s.seg_bad ? "#3E4A56" : "#CFE8E5", line: { width: 0 } }));
  // 구간 상세에서 보는 범위(틸 테두리). 연동 여부와 상관없이 위치를 보여 준다
  const [w0, w1] = zv.ecg;
  shapes.push({ type: "rect", x0: w0, x1: w1, yref: "paper", y0: 0.14, y1: 1, fillcolor: "rgba(13,135,128,0.08)", line: { color: C.teal, width: 1.5 } });
  const el = $("s-strip");
  el._zWin = shapes.length - 1;
  const tickv = [-20, 0, 60, 120, 180, 240, 300];
  Plotly.react("s-strip", traces, plotLayout({ height: 250, margin: { l: 24, r: 16, t: 8, b: 40 }, shapes, dragmode: "zoom",
    xaxis: { range: [x[0], 301], minallowed: x[0], maxallowed: 301, tickvals: tickv, ticktext: tickv.map((v) => (v < 0 ? "-20초(문맥)" : hmsOf(D.t_start_ns + v * 1e9))),
      title: { text: "시각 (창 시작 기준, 회색 = 앞 문맥, 틸 테두리 = 구간 상세 범위)", font: { size: 12 } }, gridcolor: "#EEF1F4", zeroline: false,
      anchor: "free", position: 0 },   // 눈금 글자를 10초 조각 품질 띠 아래에 둔다(이전에는 띠와 겹침)
    yaxis: { showticklabels: false, gridcolor: "#EEF1F4", zeroline: false, domain: [0.16, 1] } }), PLOT_CFG);
  zSetup(el, { bounds: [x[0], 301], def: [x[0], 301], minSpan: 1, yfit: true });
  if (!el.dataset.bound) {
    // 그래프(파형·조각 띠 위치)를 누르면 구간 상세가 그 위치를 가운데로 이동(길이는 유지). 입력 구간 밖(앞 문맥)은 0초로 맞춤
    el.on("plotly_click", (ev) => {
      const t = ev.points[0].x, d = $("s-detail");
      if (!d._z) return;
      const [a, b] = d._z.cur || zv.ecg, s = b - a;
      zSetX(d, t - s / 2, t + s / 2, true);
    });
    el.dataset.bound = "1";
  }
  refit(el);
}
const hmsOf = (ns) => iso(ns).slice(11, 19);
// 구간 상세(5차): 빠른 구간(5분~5초)·좌우 이동·확대로 고른 범위를 그린다. 보이는 범위와 앞뒤 한 구간 길이만 잘라 그려
// (5분 원본+전처리 15만 점을 늘 그리지 않음) 표본은 줄이지 않는다. 범위는 입력 구간 [0, 300초] 안
function renderDetail(D) {
  const el = $("s-detail");
  zSetup(el, { bounds: [0, 300], def: [0, 10], minSpan: 1, yfit: true, mode: "pan",
    custom: (lo, hi) => drawDetail(D, lo, hi),
    label: (a, b) => `${hmsMs(D.t_start_ns / 1e6 + a * 1000, b - a)}~${hmsMs(D.t_start_ns / 1e6 + b * 1000, b - a)}`,
    onRange: (a, b) => { zv.ecg = [a, b]; detailHead(D, a, b); if (el._zLoaded && (a < el._zLoaded[0] - 1e-6 || b > el._zLoaded[1] + 1e-6)) drawDetail(D, a, b); zLinkFrom("s-detail", a, b); } });
  const [lo, hi] = zClamp(el._z, zv.ecg[0], zv.ecg[1]);
  zSetX(el, lo, hi, true);
}
function detailHead(D, a, b) {
  const sg = (D.segments || []).filter((g) => g.seg * 10 < b - 1e-9 && g.seg * 10 + 10 > a + 1e-9), bad = sg.filter((g) => g.seg_bad).length;
  $("s-detail-h").textContent = `구간 상세: ${hmsMs(D.t_start_ns / 1e6 + a * 1000, b - a)}~${hmsMs(D.t_start_ns / 1e6 + b * 1000, b - a)}` +
    (sg.length ? ` (10초 조각 ${sg.length}개${bad ? ` 중 불량 ${bad}개` : " 모두 통과"})` : "");
}
function drawDetail(D, lo, hi) {
  const el = $("s-detail"), x = D.signal.t_s, s = hi - lo;
  const a = Math.max(0, lo - s), b = Math.min(300, hi + s);
  let i0 = x.findIndex((v) => v >= a), i1 = x.findIndex((v) => v > b);
  if (i0 < 0) i0 = x.length;
  if (i1 < 0) i1 = x.length;
  const sl = (arr) => arr.slice(i0, i1);
  const xs = sl(x), n = xs.length, ty = n > 30000 ? "scattergl" : "scatter";   // 30,000점이 넘는 긴 구간만 WebGL(빠른 그리기)
  const t = ecgTier(s);
  const traces = [
    { type: ty, mode: "lines", x: xs, y: sl(D.signal.raw), yaxis: "y", line: { color: C.gray, width: ECG_LW[t] }, name: "원본 ECG", hovertemplate: "창 시작부터 %{x:.3f}초<br>원본 값 %{y}<extra>원본</extra>" },
    { type: ty, mode: "lines", x: xs, y: sl(D.signal.clean), yaxis: "y2", line: { color: C.ink, width: ECG_LW[t] }, name: "전처리 ECG", hovertemplate: "창 시작부터 %{x:.3f}초<br>전처리 값 %{y:.1f}<extra>전처리</extra>" }];
  if (D.peaks) {
    const pk = D.peaks.filter((i) => x[i] >= a && x[i] <= b);
    const gap = pk.map((i) => { const j = D.peaks.indexOf(i); return j > 0 ? (x[i] - x[D.peaks[j - 1]]) * 1000 : null; });
    traces.push({ type: "scatter", mode: "markers", x: pk.map((i) => x[i]), y: pk.map((i) => D.signal.clean[i]), yaxis: "y2", name: "R-peak", customdata: gap,
      marker: { color: C.teal, size: ECG_MK[t] + 1, symbol: "triangle-down" }, hovertemplate: "창 시작부터 %{x:.3f}초<br>직전 R-peak와 간격 %{customdata:.0f} ms<extra>R-peak</extra>" });
  }
  el._zLoaded = [a, b];
  el._zTier = t;
  const lay = plotLayout({ height: 320, margin: { l: 56, r: 16, t: 8, b: 36 }, dragmode: (el._z && el._z.mode) || "pan",
    xaxis: { range: [lo, hi], minallowed: 0, maxallowed: 300, anchor: "y2", gridcolor: "#EEF1F4", zeroline: false, title: { text: "창 시작부터 초", font: { size: 12 } } },
    yaxis: { domain: [0.55, 1], title: { text: "원본", font: { size: 12 } }, gridcolor: "#EEF1F4", zeroline: false },
    yaxis2: { domain: [0, 0.45], title: { text: "전처리", font: { size: 12 } }, gridcolor: "#EEF1F4", zeroline: false } });
  if (el._zH0 && el._fullLayout) lay.height = el._fullLayout.height;   // 확장 보기 중이면 높이 유지
  const yr = zYUpdate(el, lo, hi, traces);   // 보이는 구간 값으로 세로 범위
  lay.yaxis.range = yr["yaxis.range"]; lay.yaxis2.range = yr["yaxis2.range"];
  Plotly.react(el, traces, lay, PLOT_CFG);
  zBind(el);
  refit(el);
}
// RR(위)과 심박수(아래, 60,000 / RR). 같은 RR을 단위만 바꿔 보인다(새 계산 규칙 없음)
function renderRR(D) {
  const el = $("s-rr");
  if (!D.rr) { Plotly.purge(el); el.style.height = "auto"; el.innerHTML = `<div class="empty">품질 판정에서 멈춘 창이라 RR을 계산하지 않았습니다.</div>`; return; }
  el.innerHTML = "";
  el.style.height = "300px";
  const c = D.ctx_n / D.fs, R = D.rr;
  const pick = (f) => R.rr_ms.map((v, i) => [R.rr_end_s[i] - c, v, R.keep[i]]).filter(f);
  const k = pick((r) => r[2]), e = pick((r) => !r[2]);
  const kv = k.map((r) => r[1]), pad = 60;
  const yl = kv.length ? [Math.max(0, Math.min(...kv) - pad), Math.max(...kv) + pad] : [300, 2000];
  const ax = (dom, t) => ({ domain: dom, title: { text: t, font: { size: 12 } }, gridcolor: "#EEF1F4", zeroline: false });
  Plotly.react(el, [
    { type: "scatter", mode: "lines+markers", x: k.map((r) => r[0]), y: k.map((r) => r[1]), line: { color: C.ink, width: 1 }, marker: { color: C.ink, size: 3 }, name: "사용 RR", hovertemplate: "%{x:.1f}초 %{y:.0f} ms<extra></extra>" },
    // 축은 사용 RR 기준. 범위 밖 제외 RR은 위·아래 끝에 세모로 두고 실제 값은 마우스 정보로 보인다(사용 RR이 납작해지지 않게)
    { type: "scatter", mode: "markers", x: e.map((r) => r[0]), y: e.map((r) => Math.max(yl[0], Math.min(yl[1], r[1]))), customdata: e.map((r) => r[1]),
      marker: { color: C.risk, size: 8, symbol: e.map((r) => (r[1] > yl[1] ? "triangle-up-open" : r[1] < yl[0] ? "triangle-down-open" : "circle-open")) }, name: "제외 RR", hovertemplate: "%{x:.1f}초 %{customdata:.0f} ms 제외<extra></extra>" },
    { type: "scatter", mode: "lines", x: k.map((r) => r[0]), y: k.map((r) => 60000 / r[1]), yaxis: "y2", line: { color: C.teal, width: 1.4 }, name: "심박수", hovertemplate: "%{x:.1f}초 %{y:.1f} bpm<extra></extra>" },
  ], plotLayout({ height: 300, margin: { l: 56, r: 16, t: 8, b: 36 }, showlegend: true, legend: { orientation: "h", x: 0, y: 1.08, font: { size: 11.5 } },
    shapes: [{ type: "rect", x0: zv.ecg[0], x1: zv.ecg[1], yref: "paper", y0: 0, y1: 1, fillcolor: "rgba(13,135,128,0.07)", line: { color: C.teal, width: 1 }, layer: "below" }],
    xaxis: { range: [0, 300], minallowed: 0, maxallowed: 300, anchor: "y2", gridcolor: "#EEF1F4", zeroline: false, title: { text: "창 시작부터 초", font: { size: 12 } } },
    yaxis: Object.assign(ax([0.52, 1], "RR ms"), { range: yl }), yaxis2: ax([0, 0.44], "bpm") }), PLOT_CFG);
  // 5차: 같은 시간축(창 시작부터 초)이라 구간 상세와 범위를 연동할 수 있다
  el._zWin = 0;
  zSetup(el, { bounds: [0, 300], def: [0, 300], minSpan: 1, yfit: true, onRange: (a, b) => zLinkFrom("s-rr", a, b) });
  if (zv.link) zSetX(el, zv.ecg[0], zv.ecg[1], false);
  $("s-rr-hint").textContent = `사용 RR ${R.n_rr - R.n_excl}개, 제외 RR ${R.n_excl}개(빨간 빈 표시, M0 규칙 300~2000 ms 밖, 축 밖 값은 끝에 세모). 심박수 = 60,000 / 사용 RR.`;
  refit(el);
}
function renderFeat(D) {
  $("s-tabs").querySelectorAll("[role=tab]").forEach((b) => { b.setAttribute("aria-selected", b.dataset.set === st.set ? "true" : "false"); b.tabIndex = b.dataset.set === st.set ? 0 : -1; });
  const order = (st.sets ? st.sets[st.set] : []);
  const byCol = new Map((D.features || []).map((f) => [f.col, f]));
  const fi = st.dash.fi;
  const prev = st.set === "M1" ? new Set(st.sets.M0) : st.set === "M2" ? new Set(st.sets.M1) : new Set();
  $("s-feat-h").textContent = `모델 입력 특징: ${st.set} ${order.length}개`;
  $("s-feat-note").textContent = `${SETINFO[st.set][1]} 표 순서 = 모델 입력 열 순서. 특징 수가 많다고 예측 성능이 반드시 좋아지지는 않습니다.` + (st.set !== "M0" ? ` '추가' = ${st.set === "M1" ? "M0" : "M1"}에 없던 특징.` : "");
  if (!D.tier) { $("s-feat").innerHTML = `<tbody><tr><td class="q">품질 판정에서 멈춘 창이라 특징을 계산하지 않았습니다. 경로 A에도 이 창의 특징은 없습니다(모델 입력 없음).</td></tr></tbody>`; return; }
  const f = (v) => (v == null ? "결측" : Math.abs(v) >= 1000 || (v !== 0 && Math.abs(v) < 0.01) ? v.toPrecision(6) : v.toFixed(4));
  $("s-feat").innerHTML = "<thead><tr><th>특징</th><th>계열</th><th>단위</th><th>의미</th><th class='num'><span class='path a'>A</span>동결 값</th><th class='num'><span class='path b'>B</span>원본 재계산</th><th class='num'>B - A</th></tr></thead><tbody>" +
    order.map((col) => {
      const r = byCol.get(col) || { col, a: null, b: null, ok: false, diff: null };
      const info = fi && fi.features[col];
      const name = info ? info.name : col;
      const [u, mean] = featDesc(name);
      return `<tr class="${prev.size && !prev.has(col) ? "new" : ""}"><td class="fn">${esc(name)}</td><td class="ff">${esc(info ? info.family_ko : "")}</td><td class="fu">${esc(u)}</td><td class="fm">${esc(mean)}</td>` +
        `<td class="num">${f(r.a)}</td><td class="num">${f(r.b)}</td>` +
        `<td class="num ${r.ok ? "" : "bad"}">${r.diff == null ? (r.ok ? "둘 다 결측" : "결측 다름") : r.diff === 0 ? "0" : r.diff.toExponential(1)}</td></tr>`;
    }).join("") + "</tbody>";
}
// 보조 분석: 접힌 영역을 열 때만 계산·그림(서버도 창마다 한 번 계산 후 재사용)
// PSD 대조 문구: F2 계산값 개수·일치 수와 '현재 집합의 모델 입력' 개수를 실제 입력 구성(st.sets)에서 센다.
// 2026-11-30 수정: 이전 문구 "모델 입력 F2 특징 10개 모두 일치"는 틀림. F2 계산값은 10개지만 입력 구성 표에서 ULF(구조적 결측)·HF(LnHF와 중복)는
// 입력이 아니고 VHF는 M2에만 있다(M1 7개, M2 8개). 값 대조 결과는 그대로이고 개수 설명만 바로잡는다.
function psdMatchText(cm) {
  const keys = Object.keys(cm);
  const nMatch = keys.filter((k) => cm[k].cls === "match").length;
  const nan = keys.filter((k) => cm[k].cls === "both_nan");
  const bad = keys.filter((k) => cm[k].cls !== "match" && cm[k].cls !== "both_nan");
  const sets = st.sets || {};
  const cols = new Set(sets[st.set] || []);
  const inSet = keys.filter((k) => cols.has(`NK_${k}`));
  const unused = keys.filter((k) => !Object.values(sets).some((c) => c.includes(`NK_${k}`)));
  return `F2 계산값 ${keys.length}개를 같은 창의 경로 B 특징과 대조: 일치 ${nMatch}개` +
    (nan.length ? `, 양쪽 결측 ${nan.join("·")}` : "") + (bad.length ? `, 불일치 ${bad.join("·")}` : "") + ". " +
    (inSet.length ? `이 중 ${st.set} 모델 입력은 ${inSet.length}개(${inSet.join(", ")})입니다.` : `${st.set} 모델 입력에는 F2 특징이 없습니다.`) +
    (unused.length ? ` ${unused.join("·")}는 승인된 입력 구성 표에서 모델 입력으로 쓰지 않습니다.` : "");
}
async function renderAuxPlots() {
  const D = sst.data;
  if (!D) return;
  const k = `${D.session}|${D.win}`, tk = ticket("aux");
  const psd = $("s-psd"), poin = $("s-poin");
  if (!D.tier) {
    [psd, poin].forEach((el) => { Plotly.purge(el); el.innerHTML = `<div class="empty">품질 판정에서 멈춘 창이라 RR 기반 보조 분석을 하지 않습니다.</div>`; });
    $("s-psd-note").textContent = ""; $("s-poin-note").textContent = ""; return;
  }
  if (!sst.aux[k]) sst.aux[k] = api(`/api/infer/aux?session=${encodeURIComponent(D.session)}&win=${D.win}`).catch((e) => { delete sst.aux[k]; throw e; });
  let A;
  try { A = await busy("page-ecg", sst.aux[k]); } catch (e) { psd.innerHTML = poin.innerHTML = `<div class="empty">보조 분석을 계산하지 못했습니다. ${esc(e.message)}</div>`; return; }
  if (isStale("aux", tk) || sst.data !== D) return;
  // PSD
  const P = A.psd;
  if (!P || !P.available) { Plotly.purge(psd); psd.innerHTML = `<div class="empty">${esc((P && P.reason) || "스펙트럼 없음")}</div>`; }
  else {
    psd.innerHTML = "";
    const BC = { VLF: "rgba(94,107,120,0.10)", LF: "rgba(13,135,128,0.12)", HF: "rgba(12,42,70,0.08)", VHF: "rgba(94,107,120,0.06)" };
    const shapes = Object.entries(P.bands).filter(([b]) => BC[b]).map(([b, [lo, hi]]) => ({ type: "rect", x0: Math.max(lo, P.min_frequency_hz), x1: hi, yref: "paper", y0: 0, y1: 1, fillcolor: BC[b], line: { width: 0 }, layer: "below" }));
    const ann = Object.entries(P.bands).filter(([b]) => BC[b]).map(([b, [lo, hi]]) => ({ x: (Math.max(lo, P.min_frequency_hz) + hi) / 2, yref: "paper", y: 1, yanchor: "top", text: b, showarrow: false, font: { size: 11, color: C.ink2 } }));
    Plotly.react(psd, [{ type: "scatter", mode: "lines", x: P.freq, y: P.psd, line: { color: C.ink, width: 1.4 }, fill: "tozeroy", fillcolor: "rgba(12,42,70,0.06)",
      hovertemplate: "%{x:.3f} Hz<br>%{y:.1f} ms²/Hz<extra></extra>" }],
    plotLayout({ height: 290, margin: { l: 60, r: 12, t: 8, b: 40 }, shapes, annotations: ann,
      xaxis: { range: [0, 0.5], title: { text: "주파수 Hz", font: { size: 12 } }, gridcolor: "#EEF1F4", zeroline: false },
      yaxis: { title: { text: "PSD ms²/Hz", font: { size: 12 } }, gridcolor: "#EEF1F4", zeroline: false } }), PLOT_CFG);
    zSetup(psd, { bounds: [0, 0.5], def: [0, 0.5], minSpan: 0.005, yfit: true });   // 주파수 축: 시간축 연동 대상 아님
    refit(psd);
    const cm = P.compare, lf = cm.LF, hfn = cm.HFn;
    $("s-psd-cap").textContent = `(Welch, 보간 ${P.interp_rate_hz} Hz, 구간 ${P.nperseg}표본)`;
    $("s-psd-note").textContent = `연구 F2 계산(hrv_f2.indep_spectrum, F2 주 설정)과 같은 함수로 그린 스펙트럼입니다. 최소 주파수 ${P.min_frequency_hz.toFixed(4)} Hz 아래(ULF·VLF 일부)는 5분 창에서 계산하지 않습니다. ` +
      psdMatchText(cm) + ` (LF ${lf.indep == null ? "결측" : lf.indep.toFixed(1)} ms², HFn ${hfn.indep == null ? "결측" : hfn.indep.toFixed(3)}).`;
  }
  // Poincaré
  const Q = A.poincare;
  poin.innerHTML = "";
  const all = Q.x.concat(Q.y), lo = Math.min(...all) - 20, hi = Math.max(...all) + 20;
  Plotly.react(poin, [
    { type: "scatter", mode: "lines", x: [lo, hi], y: [lo, hi], line: { color: C.ink3, width: 1, dash: "dot" }, hoverinfo: "skip", name: "x = y", zskip: true },
    { type: "scatter", mode: "markers", x: Q.x, y: Q.y, marker: { color: "rgba(13,135,128,0.55)", size: 5 }, hovertemplate: "RR n %{x:.0f} ms<br>RR n+1 %{y:.0f} ms<br>차이 %{customdata:.0f} ms<extra></extra>", customdata: Q.x.map((v, i) => Q.y[i] - v), name: "이웃 RR 쌍" },
  ], plotLayout({ height: 290, margin: { l: 60, r: 12, t: 8, b: 40 },
    xaxis: { range: [lo, hi], title: { text: "RR n (ms)", font: { size: 12 } }, gridcolor: "#EEF1F4", zeroline: false, constrain: "domain" },
    yaxis: { range: [lo, hi], title: { text: "RR n+1 (ms)", font: { size: 12 } }, gridcolor: "#EEF1F4", zeroline: false, scaleanchor: "x" } }), PLOT_CFG);
  zSetup(poin, { bounds: [lo, hi], def: [lo, hi], minSpan: (hi - lo) / 50, wheel: "xy" });   // RR-RR 축: 시간축 연동 대상 아님, 가로·세로 같은 비율
  refit(poin);
  $("s-poin-note").textContent = `원래 RR 번호가 이어진 이웃 쌍 ${Q.n_pairs}개(M0 규칙, 제외 RR 때문에 끊긴 곳 ${Q.n_breaks}곳은 잇지 않음). ` +
    `SD1 ${Q.sd1 == null ? "결측" : Q.sd1.toFixed(1)} ms, SD2 ${Q.sd2 == null ? "결측" : Q.sd2.toFixed(1)} ms. 이 쌍으로 다시 계산한 SD2 = 모델 입력 M0_SD2: ${Q.sd2_match ? "일치" : "불일치"}.`;
}

// ---------------------------------------------------------------- 모델 성능 분석(W5: 10명 LOSO 연구 집계, 부분 결과)
// 값은 서버가 model_nested.aggregate로 만든 것만 쓴다. 미완료 조합은 상태만. 순위·'최고' 표시 없음(최종 선정은 본실험 뒤).
const pst = { tab: "overview", data: null, metric: "macro_auroc", r: 30, ev: "main", sel: { set: "M1", model: "lr_fixed", horizon: 30 }, started: false, polling: false, pending: 0 };
const SETS = ["M0", "M1", "M2"];
const f3 = (v) => (v == null ? "–" : v.toFixed(3));
const sgn3 = (v) => (v == null ? "–" : (v >= 0 ? "+" : "") + v.toFixed(3));
const EVM = { det_rate: "det_rate", fa_per_h: "fa_per_h", ppv: "ppv" };
// 지표 정의: 값, 구간, 막대 축(구간 막대를 그릴 때), 기준선, 보조 글
function metricOf(v, key, r) {
  if (!v) return null;
  const e = (k) => v[`ev_R${r}_${k}`];
  switch (key) {
    case "macro_auroc": return { val: v.macro_auroc, lo: v.macro_auroc_lo, hi: v.macro_auroc_hi, dom: [0.3, 0.7], ref: 0.5, txt: f3(v.macro_auroc) };
    case "auroc": return { val: v.auroc, lo: v.auroc_lo, hi: v.auroc_hi, dom: [0.3, 0.7], ref: 0.5, txt: f3(v.auroc) };
    case "macro_auprc": return { val: v.macro_auprc, txt: f3(v.macro_auprc), sub: `양성 비율 ${f3(v.prevalence)}` };
    case "brier": return v.brier == null ? { na: "값 없음" } : { val: v.brier, txt: v.brier.toFixed(4), sub: "낮을수록 점수와 결과가 가까움(통합)" };
    case "lift": return { val: v.lift, txt: v.lift == null ? "–" : v.lift.toFixed(2), sub: "1 = 양성 비율 수준" };
    case "det_rate": return e("events") == null ? { na: "사건 평가 없음" } : { val: e("det_rate"), txt: f3(e("det_rate")), sub: `${e("detected")}/${e("events")} 사건` };
    case "fa_per_h": return e("events") == null ? { na: "사건 평가 없음" } : { val: e("fa_per_h"), txt: e("fa_per_h") == null ? "–" : e("fa_per_h").toFixed(2), sub: `오경보 ${e("false_alarm")}회` };
    case "ppv": return e("events") == null ? { na: "사건 평가 없음" } : { val: e("ppv"), txt: f3(e("ppv")) };
    case "lead": {
      const L = (v.lead || []).find((x) => x.refract === r);
      if (!L) return { na: "사건 평가 없음" };
      if (!L.events_match) return { na: "저장 값과 불일치" };
      return { val: L.lead_median, txt: L.lead_median == null ? "–" : `${L.lead_median.toFixed(1)}분`,
        sub: L.lead_median == null ? "탐지 사건 없음" : `[${L.lead_q1.toFixed(1)}, ${L.lead_q3.toFixed(1)}] 탐지 ${L.n_detected}건` };
    }
  }
  return null;
}
function ciBar(m) {
  if (!m || m.lo == null || m.hi == null || !m.dom) return "";
  const [a, b] = m.dom, W = 88, x = (u) => Math.max(0, Math.min(W, ((u - a) / (b - a)) * W));
  return `<svg class="ci" viewBox="0 0 ${W} 10" width="${W}" height="10" aria-hidden="true"><line x1="${x(m.ref)}" x2="${x(m.ref)}" y1="0" y2="10" class="ci-ref"/>` +
    `<line x1="${x(m.lo)}" x2="${x(m.hi)}" y1="5" y2="5" class="ci-rng"/><circle cx="${x(m.val)}" cy="5" r="2.6" class="ci-pt"/></svg>`;
}
const cellOf = (set, model, H) => (pst.data.grid || []).find((g) => g.set === set && g.model === model && g.horizon === H);

async function initPerf() {
  if (!pst.started) {
    pst.started = true;
    $("p-metric").addEventListener("change", (e) => { pst.metric = e.target.value; renderPerf(); });
    $("p-r").addEventListener("change", (e) => { pst.r = Number(e.target.value); renderPerf(); });
    $("p-ev").addEventListener("change", (e) => { pst.ev = e.target.value; renderPerf(); });
    $("p-csv-grid").addEventListener("click", () => csvGrid());
    $("p-csv-cls").addEventListener("click", () => csvCls());
    $("p-tabs").querySelectorAll("[role=tab]").forEach((b) => b.addEventListener("click", () => setPerfTab(b.dataset.pt)));
    $("p-fs-pair").addEventListener("change", () => { renderPaired(); renderPtDiff(pst.data); });
  }
  // U3·U4: 주소 쿼리(#performance?set=&model=&h=&ev=&metric=&r=)로 비교 조건을 연다(새로고침·뒤로 가기·발표에서 같은 조건 재현)
  const q = st.query;
  if (q && [...q.keys()].length) {
    const ns = { set: SETS.includes(q.get("set")) ? q.get("set") : pst.sel.set, model: MODELS.some(([m]) => m === q.get("model")) ? q.get("model") : pst.sel.model,
      horizon: HORIZONS.includes(Number(q.get("h"))) ? Number(q.get("h")) : pst.sel.horizon };
    let ch = ns.set !== pst.sel.set || ns.model !== pst.sel.model || ns.horizon !== pst.sel.horizon;
    pst.sel = ns;
    if ((q.get("ev") === "main" || q.get("ev") === "applyB") && q.get("ev") !== pst.ev) { pst.ev = q.get("ev"); $("p-ev").value = pst.ev; ch = true; }
    if ([...$("p-metric").options].some((o) => o.value === q.get("metric")) && q.get("metric") !== pst.metric) { pst.metric = q.get("metric"); $("p-metric").value = pst.metric; ch = true; }
    if ([15, 30, 60].includes(Number(q.get("r"))) && Number(q.get("r")) !== pst.r) { pst.r = Number(q.get("r")); $("p-r").value = String(pst.r); ch = true; }
    if (PTABS.includes(q.get("tab")) && q.get("tab") !== pst.tab) { setPerfTab(q.get("tab")); ch = false; }
    if (pst.data && ch) renderPerf();
  }
  if (!pst.data) await pollPerf(false);
  // 화면을 보는 동안만 1분마다 새 checkpoint 확인(서버가 목록만 비교, 새 것이 있으면 필요한 가족만 다시 계산)
  if (!pst.timer) pst.timer = setInterval(checkPerf, 60000);
}
async function checkPerf() {
  if ((location.hash || "").split("?")[0] !== "#performance" || pst.polling || !pst.data) return;
  try {
    const d = await api("/api/eval/perf");
    if (d.phase !== "ready") return;
    if (d.recomputing) { setRefreshLabel(d.pending); await pollPerf(true); return; }
    if (d.time !== pst.data.time) { pst.data = d; renderPerf(); } else setRefreshLabel(d.pending);
  } catch (e) { /* 다음 확인 때 다시 시도(화면 값은 그대로) */ }
}
// 새 checkpoint 반영 버튼은 본실험 완료(60/60) 뒤 필요 없어 화면에서 뺐다. 대기 수만 상태 줄에 보인다.
function setRefreshLabel(n) { pst.pending = n || 0; }
async function pollPerf(refresh) {
  if (pst.polling) return;
  pst.polling = true;
  const t0 = pst.data ? pst.data.time : null;
  try {
    for (let i = 0; ; i++) {
      const d = await api("/api/eval/perf");
      if (d.phase === "error") { $("p-verdict").innerHTML = `<p class="v-line">성능 집계를 만들지 못했습니다.</p><p class="v-sub">${esc((d.error || "").split("\n")[0])}</p>`; return; }
      if (d.phase === "ready" && !d.recomputing && (!refresh || d.time !== t0)) { pst.data = d; renderPerf(); return; }
      if (d.phase === "ready" && !pst.data) { pst.data = d; renderPerf(); }
      if (!pst.data) $("p-verdict").innerHTML = `<p class="v-line">연구 집계 함수로 성능을 계산하는 중입니다.</p><p class="v-sub">저장된 집계가 있으면 몇 초, 처음이면 완료 조합마다 환자 부트스트랩 1,000회를 계산해 조합당 15초 안팎 걸립니다. ${i * 3}초 경과</p>`;
      await new Promise((r) => setTimeout(r, 3000));
    }
  } finally { pst.polling = false; }
}

function renderPerf() {
  const D = pst.data;
  if (!D) return;
  const I = D.integrity;
  const K = D.cache || { n_reused: 0, n_computed: 0 };
  const done = !D.partial;
  // 무결성: 기존 파일 변경·사라짐, 알 수 없는 새 파일이 있으면 경고. 연구 집계 파일은 따로 센다(v117 (가) 수정, 숨기지 않음)
  const agg = I.n_new_agg || 0;
  $("p-verdict").innerHTML = `<div class="v-text"><p class="v-line">${done ? "본실험 60개 조합이 모두 10개 LOSO 폴드를 마쳤습니다(외부 폴드 600개)." : `부분 결과입니다. 60개 조합 중 ${D.n_complete}개가 10개 LOSO 폴드를 모두 마쳤습니다.`}</p>` +
    `<p class="v-sub">사전 지정 주 비교 밖의 조합 비교는 모두 탐색이며, 이 화면은 모델 순위를 매기지 않습니다. 최종 모델·특징 집합·예측 지평은 연구 결정 전입니다.</p>` +
    `<details class="v-more"><summary>집계 기준과 무결성 확인</summary><dl class="p-state">` +
    `<div><dt>집계 기준</dt><dd>${esc(D.time)}</dd></div>` +
    `<div><dt>checkpoint</dt><dd>해시 확인 ${D.n_results}/${D.n_expected}개</dd></div>` +
    `<div><dt>집계 방법</dt><dd>저장 집계 ${K.n_reused}개 재사용, 새 계산 ${K.n_computed}개${pst.pending ? `, 대기 ${pst.pending}개` : ""}</dd></div>` +
    `<div><dt>무결성</dt><dd>기존 ${I.ledger_n_before}개 중 변경 ${I.n_changed}, 사라짐 ${I.n_missing}. 새 파일: 정상 checkpoint ${I.n_new_ckpt}, 연구 집계 ${agg}, 그 밖 ${I.n_new_other}</dd></div>` +
    `</dl></details></div>` +
    `<span class="match ${I.ok ? "ok" : "bad"}" title="${I.ok ? "" : esc([...I.changed, ...I.missing, ...I.new_other].slice(0, 8).join(", "))}">${I.ok ? "본실험 기존 파일 변경 없음" : "본실험 파일 변경 감지"}</span>`;
  renderPerfAux(D);
  renderPerfTab();
}

function renderPrimary(D) {
  const P = D.primary_def;
  const row = (D.paired || []).find((x) => x.primary);
  const a = cellOf(P.a, P.model, P.H), b = cellOf(P.b, P.model, P.H);
  const el = $("p-primary-plot");
  if (!row) {
    Plotly.purge(el); el.style.display = "none";
    $("p-primary-text").innerHTML = `<p class="pp-main">아직 계산할 수 없습니다.</p><p class="hint">M1 ${esc(a ? a.status_label : "–")}, M0 ${esc(b ? b.status_label : "–")}. 두 조합이 모두 10폴드를 마쳐야 계산합니다.</p>`;
    return;
  }
  el.style.display = "";
  const inc0 = row.lo <= 0 && row.hi >= 0;
  const va = a.values.main, vb = b.values.main;
  const lim = Math.max(0.15, Math.abs(row.lo) + 0.02, Math.abs(row.hi) + 0.02);
  Plotly.react(el, [
    { x: [row.lo, row.hi], y: [0, 0], mode: "lines", line: { color: C.teal, width: 6 }, hoverinfo: "skip" },
    { x: [row.diff], y: [0], mode: "markers", marker: { color: C.ink, size: 13, line: { color: "#fff", width: 2 } },
      hovertemplate: `차이 ${sgn3(row.diff)}<br>95% 구간 [${sgn3(row.lo)}, ${sgn3(row.hi)}]<extra></extra>` },
  ], plotLayout({ margin: { l: 16, r: 16, t: 6, b: 30 }, xaxis: { range: [-lim, lim], zeroline: true, zerolinecolor: C.ink2, zerolinewidth: 1.5,
    gridcolor: "#EEF1F4", tickformat: "+.2f", title: { text: "M1 - M0 환자 평균 AUROC", font: { size: 11.5 } } },
    yaxis: { visible: false, range: [-1, 1] } }), PLOT_CFG);
  refit(el);
  $("p-primary-text").innerHTML = `<p class="pp-main">${sgn3(row.diff)} <small>[${sgn3(row.lo)}, ${sgn3(row.hi)}]</small></p>` +
    `<p class="pp-sub">${inc0 ? "95% 구간이 0을 포함합니다. M1이 M0보다 낫다고 말할 근거는 아직 부족합니다." : "95% 구간이 0을 포함하지 않습니다."}</p>` +
    `<p class="hint">M1 ${f3(va.macro_auroc)} [${f3(va.macro_auroc_lo)}, ${f3(va.macro_auroc_hi)}], M0 ${f3(vb.macro_auroc)} [${f3(vb.macro_auroc_lo)}, ${f3(vb.macro_auroc_hi)}], 부트스트랩 ${row.boot_ok}회.</p>`;
}

// U4 히트맵 색: AUROC(환자 평균·통합)만 고정 범위로 칠한다. 0.50 이하 무색, 0.50~0.75를 옅은 틸 -> 진한 틸, 0.75 이상은 가장 진함.
// 조합이 늘어도 같은 값은 같은 색이다(U3의 상대 색은 폐기). 다른 지표는 근거 있는 고정 기준이 없어 색 없이 값만 보인다.
const HEAT_AUC = [0.5, 0.75];
function heatScale() {
  const auc = pst.metric === "macro_auroc" || pst.metric === "auroc";
  return auc ? { lo: HEAT_AUC[0], hi: HEAT_AUC[1], auc } : null;
}
function heatBg(val, H) {
  if (!H || val == null || !Number.isFinite(val) || val <= H.lo) return "";
  const f = Math.max(0, Math.min(1, (val - H.lo) / (H.hi - H.lo)));
  return ` style="background:rgba(13,135,128,${(0.08 + 0.34 * f).toFixed(3)})"`;
}

function renderPerfTable(D) {
  const mname = $("p-metric").selectedOptions[0].textContent;
  const HS = heatScale();
  $("p-heat-key").innerHTML = HS ? `<span class="hk-bar" aria-hidden="true"></span>고정 색 범위: AUROC 0.50 이하 무색, 0.50에서 0.75까지 진해지고 0.75 이상은 가장 진합니다. 칸의 숫자가 실제 값입니다.`
    : "이 지표는 고정 색 기준이 없어 색 없이 값만 표시합니다. 색 히트맵은 AUROC 지표에서 보입니다.";
  $("p-table-h").textContent = `조합별 ${mname} (탐색 비교)`;
  const P = D.primary_def;
  let h = `<thead><tr><th>모델</th><th>집합</th>${HORIZONS.map((H) => `<th class="cell">${H}분</th>`).join("")}</tr></thead><tbody>`;
  for (const [m, lab] of MODELS) {
    SETS.forEach((s, i) => {
      const top = st.set === s && st.model === m ? " sel-row" : "";
      h += `<tr class="${i === 0 ? "grp" : ""}${top}">${i === 0 ? `<th scope="row" rowspan="3">${esc(lab)}</th>` : ""}<td class="set">${s}</td>`;
      for (const H of HORIZONS) {
        const g = cellOf(s, m, H);
        const sel = pst.sel.set === s && pst.sel.model === m && pst.sel.horizon === H ? " on" : "";
        const prim = s === P.a && m === P.model && H === P.H ? " prim" : "";
        const v = g && g.values[pst.ev];
        let inner;
        if (!g || !g.complete) inner = `<span class="chip ${g ? g.status : "pending"}">${esc(g ? g.status_label : "학습 미완료")}</span>`;
        else if (!v) inner = `<span class="q">값 없음</span>`;
        else {
          const mm = metricOf(v, pst.metric, pst.r);
          inner = mm.na ? `<span class="q">${esc(mm.na)}</span>` : `<span class="pv">${mm.txt}</span>${ciBar(mm)}${mm.sub ? `<span class="q">${esc(mm.sub)}</span>` : ""}`;
        }
        const mmh = g && g.complete && v ? metricOf(v, pst.metric, pst.r) : null;
        h += `<td class="cell pc${sel}${prim}"${mmh && !mmh.na ? heatBg(mmh.val, HS) : ""} tabindex="0" data-s="${s}" data-m="${m}" data-h="${H}" aria-label="${esc(lab)} ${s} ${H}분">${inner}</td>`;
      }
      h += "</tr>";
    });
  }
  $("p-table").innerHTML = h + "</tbody>";
  $("p-table").querySelectorAll("td.pc").forEach((td) => {
    const pick = () => { pst.sel = { set: td.dataset.s, model: td.dataset.m, horizon: Number(td.dataset.h) }; renderPerfTab(); };
    td.addEventListener("click", pick);
    td.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
  });
}

function renderPerfSel(D) {
  const { set, model, horizon } = pst.sel;
  const g = cellOf(set, model, horizon);
  const name = `${modelLabel(model)}, ${set}, ${horizon}분`;
  $("p-sel-h").textContent = name;
  const el = $("p-pts");
  const v = g && g.complete ? g.values[pst.ev] : null;
  if (!v) {
    Plotly.purge(el);
    el.innerHTML = `<p class="empty">${g ? esc(g.status_label) : "학습 미완료"}. 10개 폴드가 모두 끝나면 환자별 결과를 보입니다.</p>`;
    $("p-kv").innerHTML = "";
    return;
  }
  el.innerHTML = "";
  const rows = (D.patients || []).filter((p) => p.set === set && p.model === model && p.horizon === horizon && p.eval_set === pst.ev);
  const okr = rows.filter((p) => p.auroc != null);
  const solid = okr.filter((p) => p.status !== "불안정"), hollow = okr.filter((p) => p.status === "불안정");
  const nev = rows.filter((p) => p.auroc == null);
  const tip = (p) => `${p.patient}<br>AUROC ${f3(p.auroc)}<br>AUPRC ${f3(p.auprc)} (양성 비율 ${f3(p.prevalence)})<br>사건 ${p.n_events}, 양성 창 ${p.n_pos}`;
  Plotly.react(el, [
    { x: solid.map((p) => p.patient), y: solid.map((p) => p.auroc), mode: "markers", marker: { color: C.ink, size: 10 }, text: solid.map(tip), hovertemplate: "%{text}<extra></extra>" },
    { x: hollow.map((p) => p.patient), y: hollow.map((p) => p.auroc), mode: "markers", marker: { color: "#fff", size: 10, line: { color: C.ink, width: 1.8 } }, text: hollow.map((p) => tip(p) + "<br>사건 3개 미만(불안정)"), hovertemplate: "%{text}<extra></extra>" },
  ], plotLayout({ margin: { l: 52, r: 12, t: 8, b: 40 },
    xaxis: { type: "category", categoryorder: "array", categoryarray: rows.map((p) => p.patient).sort(), gridcolor: "#F3F5F7", linecolor: C.line },
    yaxis: { range: [0, 1], dtick: 0.25, gridcolor: "#EEF1F4", title: { text: "환자별 AUROC", font: { size: 11.5 } } },
    shapes: [
      ...(v.macro_auroc_lo != null && v.macro_auroc_hi != null ? [{ type: "rect", xref: "paper", x0: 0, x1: 1, y0: v.macro_auroc_lo, y1: v.macro_auroc_hi, fillcolor: "rgba(13,135,128,0.13)", line: { width: 0 }, layer: "below" }] : []),
      { type: "line", xref: "paper", x0: 0, x1: 1, y0: 0.5, y1: 0.5, line: { color: C.ink3, width: 1, dash: "dot" } },
      { type: "line", xref: "paper", x0: 0, x1: 1, y0: v.macro_auroc, y1: v.macro_auroc, line: { color: C.teal, width: 1.5 } }],
    annotations: [{ xref: "paper", x: 0, y: 0.97, xanchor: "left", yanchor: "top", text: `<b>—</b> 환자 평균 ${f3(v.macro_auroc)}, 옅은 띠 = 95% 구간 [${f3(v.macro_auroc_lo)}, ${f3(v.macro_auroc_hi)}]   <span style="color:${C.ink3}">··· 0.5 무작위 수준</span>`, showarrow: false, font: { size: 11, color: C.teal } }] }), PLOT_CFG);
  el.dataset.macro = JSON.stringify([v.macro_auroc, v.macro_auroc_lo, v.macro_auroc_hi]);
  refit(el);
  $("p-sel-hint").textContent = `환자별 성능 분포(환자 1명 = 점 1개, 외부 폴드 평가 점수). 환자 ${rows.length}명 중 AUROC 계산 ${okr.length}명` + (hollow.length ? `, 빈 점 ${hollow.length}명은 평가 사건 3개 미만(불안정)` : "") +
    (nev.length ? `, 평가 불가 ${nev.map((p) => p.reason ? `${p.patient} (${p.reason})` : p.patient).join(", ")}` : "") + ".";
  const r = pst.r, e = (k) => v[`ev_R${r}_${k}`];
  const L = (v.lead || []).find((x) => x.refract === r);
  const kv = [
    ["환자 평균 AUROC", `${f3(v.macro_auroc)} [${f3(v.macro_auroc_lo)}, ${f3(v.macro_auroc_hi)}]`],
    ["통합 AUROC", `${f3(v.auroc)} [${f3(v.auroc_lo)}, ${f3(v.auroc_hi)}]`],
    ["AUPRC", `환자 평균 ${f3(v.macro_auprc)}, 통합 ${f3(v.auprc)}`],
    ["양성 비율 대비 향상도", `${v.lift == null ? "–" : v.lift.toFixed(2)} (통합 AUPRC ÷ 양성 비율 ${f3(v.prevalence)})`],
  ];
  if (e("events") != null) {
    kv.push([`사건 탐지 (불응기 ${r}분)`, `${e("detected")}/${e("events")} = ${f3(e("det_rate"))}`]);
    kv.push(["시간당 오경보", `${e("fa_per_h") == null ? "–" : e("fa_per_h").toFixed(2)}회 (${e("false_alarm")}회)`]);
    kv.push(["경보 PPV", f3(e("ppv"))]);
  } else kv.push(["사건 지표", "층 B 적용 평가에는 사건 단위 평가가 없습니다"]);
  if (L) kv.push(["선행 시간", !L.events_match ? "저장 사건 수와 불일치(값 숨김)" : L.lead_median == null ? "탐지 사건 없음"
    : `중앙값 ${L.lead_median.toFixed(1)}분 [${L.lead_q1.toFixed(1)}, ${L.lead_q3.toFixed(1)}], 탐지 ${L.n_detected}건`]);
  kv.push(["평가 창", `양성 ${v.n_pos.toLocaleString()}, 음성 ${v.n_neg.toLocaleString()}, 평가 가능 환자 ${v.n_patients_evaluable}/${v.n_patients}`]);
  kv.push(["checkpoint 출처", (g.sources || []).map((s) => ({ main: "본실험", primary: "주 비교 보조 실행", par: "병렬 측정", pilot: "파일럿" }[s] || s)).join(", ")]);
  $("p-kv").innerHTML = kv.map(([k, x]) => `<dt>${esc(k)}</dt><dd>${esc(x)}</dd>`).join("");
}

// ---------------------------------------------------------------- U3 같은 조건의 모델 비교(5분 창 단위, 통합 기준)
// 모델 색: 범주 5개, 빨강(경보)·앰버(CGM 제외)는 쓰지 않는다.
const MODEL_COLOR = { lr_fixed: "#0C2A46", lr_tuned: "#5B83B5", rf: "#0D8780", xgb: "#7A5BA6", lgbm: "#8C7A2B" };
const EV_KO = { main: "층 A 주 평가", applyB: "층 B 적용(보조)" };
const pct = (v) => (v == null ? "–" : (v * 100).toFixed(1) + "%");
const cvCache = {};
async function loadCurves(set, h, ev) {
  const k = `${set}|${h}|${ev}|${pst.data.time}`;
  if (!cvCache[k]) cvCache[k] = api(`/api/eval/curves?set=${set}&h=${h}&ev=${ev}`).catch((e) => { delete cvCache[k]; throw e; });
  return cvCache[k];
}

async function renderCompare(D) {
  const { set, horizon } = pst.sel, ev = pst.ev;
  const tk = ticket("curves");
  $("p-cmp-h").textContent = `같은 조건의 모델 비교: ${set}, ${horizon}분 지평, ${EV_KO[ev]}`;
  const roc = $("p-roc"), prc = $("p-prc");
  let J;
  try { J = await busy("page-performance", loadCurves(set, horizon, ev)); } catch (e) { if (!isStale("curves", tk)) $("p-cv-note").textContent = `곡선을 불러오지 못했습니다: ${e.message}`; return; }
  if (isStale("curves", tk) || pst.sel.set !== set || pst.sel.horizon !== horizon || pst.ev !== ev) return;   // 그 사이 선택이 바뀜
  pst.curves = J;
  $("page-performance").dataset.rendered = `${set}|${horizon}|${ev}`;
  if (J.phase !== "ready") { $("p-cv-note").textContent = "성능 집계를 준비하는 중입니다."; return; }
  const done = J.models.filter((m) => m.complete && m.roc && !m.refreshing);
  const wait = J.models.filter((m) => !m.complete || m.refreshing);
  roc.dataset.models = JSON.stringify(done.map((m) => [m.model, m.auroc]));
  prc.dataset.models = JSON.stringify(done.map((m) => [m.model, m.auprc, m.prevalence]));
  if (!done.length) {
    Plotly.purge(roc); Plotly.purge(prc);
    roc.innerHTML = prc.innerHTML = `<p class="empty">이 조건에서 10개 폴드를 모두 마친 모델이 아직 없습니다. 곡선은 모델이 끝나면 그립니다.</p>`;
  } else {
    roc.innerHTML = prc.innerHTML = "";
    const lab = (m) => modelLabel(m.model);
    const opMark = (m, x, y) => ({ x: [x], y: [y], mode: "markers", showlegend: false, marker: { size: 10, color: "#fff", line: { color: MODEL_COLOR[m.model], width: 2.2 } },
      hovertemplate: `${esc(lab(m))}<br>폴드별 임계값 적용 운영점<br>%{xaxis.title.text}: %{x:.3f}<br>%{yaxis.title.text}: %{y:.3f}<extra></extra>` });
    const ax = (t) => ({ range: [0, 1], dtick: 0.25, gridcolor: "#EEF1F4", zeroline: false, title: { text: t, font: { size: 11.5 } } });
    const leg = { orientation: "h", x: 0, y: -0.2, font: { size: 11.5 } };
    Plotly.react(roc, [
      { x: [0, 1], y: [0, 1], mode: "lines", line: { color: C.ink3, width: 1, dash: "dot" }, name: "무작위 수준 (AUROC 0.5)", hoverinfo: "skip" },
      ...done.map((m) => ({ x: m.roc.x, y: m.roc.y, mode: "lines", line: { color: MODEL_COLOR[m.model], width: 2 }, name: `${lab(m)} ${f3(m.auroc)}`,
        hovertemplate: `${esc(lab(m))}<br>1 - 특이도 %{x:.3f}<br>재현율 %{y:.3f}<extra></extra>` })),
      ...done.map((m) => opMark(m, 1 - m.specificity, m.recall)),
      { x: [null], y: [null], mode: "markers", name: "폴드별 임계값 적용 운영점", marker: { size: 10, color: "#fff", line: { color: C.ink2, width: 2 } }, hoverinfo: "skip" },
    ], plotLayout({ margin: { l: 52, r: 14, t: 8, b: 40 }, xaxis: ax("1 - 특이도"), yaxis: ax("재현율"), legend: leg, showlegend: true }), PLOT_CFG);
    const prev = done[0].prevalence;
    const ymax = Math.min(1, Math.max(0.1, ...done.map((m) => Math.max(...m.pr.y.slice(1)) * 1.1), prev * 3));
    Plotly.react(prc, [
      { x: [0, 1], y: [prev, prev], mode: "lines", line: { color: C.ink3, width: 1, dash: "dot" }, name: `양성 비율 기준선 ${f3(prev)}`, hoverinfo: "skip" },
      ...done.map((m) => ({ x: m.pr.x, y: m.pr.y, mode: "lines", line: { color: MODEL_COLOR[m.model], width: 2, shape: "vh" }, name: `${lab(m)} ${f3(m.auprc)}`,
        hovertemplate: `${esc(lab(m))}<br>재현율 %{x:.3f}<br>정밀도 %{y:.3f}<extra></extra>` })),
      ...done.map((m) => opMark(m, m.recall, m.precision)),
      { x: [null], y: [null], mode: "markers", name: "폴드별 임계값 적용 운영점", marker: { size: 10, color: "#fff", line: { color: C.ink2, width: 2 } }, hoverinfo: "skip" },
    ], plotLayout({ margin: { l: 52, r: 14, t: 8, b: 40 }, xaxis: ax("재현율"), yaxis: Object.assign(ax("정밀도"), { range: [0, ymax], dtick: null }), legend: leg, showlegend: true }), PLOT_CFG);
    refit(roc); refit(prc);
  }
  $("p-cv-note").textContent = (done.length ? `범례 숫자는 통합 AUROC(왼쪽)·통합 AUPRC(오른쪽, Average Precision)입니다. 빈 원 = 폴드별 임계값 적용 운영점: 각 폴드 학습 환자에서 정한 기존 임계값을 그 폴드 평가 창에 적용해 모은 재현율·특이도(정밀도)입니다. 폴드마다 임계값이 달라 통합 곡선 위에 꼭 놓이지는 않습니다. ` : "") +
    `PR 점선은 양성 비율 기준선으로, 이 평가 집단의 양성 비율(무작위로 고를 때의 정밀도)입니다.` + (wait.length ? ` 곡선 없음: ${wait.map((m) => `${modelLabel(m.model)}(${m.refreshing ? "갱신 중" : m.status_label})`).join(", ")}.` : "");
  renderCls(J);
}

function renderCls(J) {
  const sel = pst.sel.model;
  let h = `<thead><tr><th>모델</th><th class="num">통합 AUROC</th><th class="num">통합 AUPRC</th><th class="num">Accuracy</th><th class="num">Precision</th>` +
    `<th class="num">Recall</th><th class="num">Specificity</th><th class="num">F1</th></tr></thead><tbody>`;
  for (const m of J.models) {
    const on = m.model === sel ? " on" : "";
    const dot = `<span class="mdot" style="background:${MODEL_COLOR[m.model]}" aria-hidden="true"></span>`;
    if (!m.complete || m.refreshing || m.confusion == null) {
      h += `<tr class="cls-row${on}" data-m="${m.model}" tabindex="0"><th scope="row">${dot}${esc(modelLabel(m.model))}</th><td colspan="7"><span class="chip ${m.status || "pending"}">${esc(m.refreshing ? "갱신 중" : m.status_label || "학습 미완료")}</span> <span class="q">${m.refreshing ? "" : `${m.n_done}/${m.n_folds}폴드`}</span></td></tr>`;
      continue;
    }
    h += `<tr class="cls-row${on}" data-m="${m.model}" tabindex="0"><th scope="row">${dot}${esc(modelLabel(m.model))}</th><td class="num">${f3(m.auroc)}</td><td class="num">${f3(m.auprc)}</td>` +
      `<td class="num">${pct(m.accuracy)}</td><td class="num">${pct(m.precision)}</td><td class="num">${pct(m.recall)}</td><td class="num">${pct(m.specificity)}</td><td class="num">${f3(m.f1)}</td></tr>`;
  }
  $("p-cls").innerHTML = h + "</tbody>";
  $("p-cls").querySelectorAll("tr.cls-row").forEach((tr) => {
    const pick = () => { pst.sel = Object.assign({}, pst.sel, { model: tr.dataset.m }); renderCls(J); renderBest(pst.data); syncHash(); };
    tr.addEventListener("click", pick);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
  });
  renderCm(J.models.find((m) => m.model === sel), J);
}

function renderCm(m, J) {
  const el = $("p-cm");
  if (!m || !m.complete || m.refreshing || m.confusion == null) {
    el.innerHTML = `<h3>혼동 행렬: ${esc(modelLabel(pst.sel.model))}</h3><p class="empty">${esc(m ? (m.refreshing ? "갱신 중" : m.status_label) : "학습 미완료")}. 10개 폴드가 모두 끝나면 보입니다.</p>`;
    delete el.dataset.cm;
    return;
  }
  const c = m.confusion, P = c.tp + c.fn, N = c.fp + c.tn;
  el.dataset.cm = JSON.stringify(c);
  const cell = (k, n, of, what) => `<div class="cm-c cm-${k}"><b>${n.toLocaleString()}</b><span>${what} ${of ? pct(n / of) : "–"}</span></div>`;
  el.innerHTML = `<h3>혼동 행렬: ${esc(modelLabel(m.model))}</h3>` +
    `<div class="cm-g" role="table" aria-label="혼동 행렬">` +
    `<div class="cm-h"></div><div class="cm-h">임계값 이상<br><small>양성 판정</small></div><div class="cm-h">임계값 미만<br><small>음성 판정</small></div>` +
    `<div class="cm-r">실제 양성<br><small>범위 안 새 저혈당 시작 ${P.toLocaleString()}창</small></div>${cell("tp", c.tp, P, "TP, 양성 중")}${cell("fn", c.fn, P, "FN, 양성 중")}` +
    `<div class="cm-r">실제 음성<br><small>${N.toLocaleString()}창</small></div>${cell("fp", c.fp, N, "FP, 음성 중")}${cell("tn", c.tn, N, "TN, 음성 중")}` +
    `</div><p class="hint">5분 창 ${(P + N).toLocaleString()}개. 폴드마다 그 폴드 학습 환자에서 정한 기존 임계값(학습 환자 내부 교차검증 점수 중 음성 창의 90% 분위수)을 그대로 씁니다. 평가 환자로 임계값을 다시 맞추지 않습니다. ` +
    `양성 비율이 ${pct(m.prevalence)}라 모두 음성이라고 해도 Accuracy가 ${pct(1 - m.prevalence)}입니다. Accuracy만으로 판단하지 말고 Recall·Precision·AUPRC를 함께 봅니다.</p>`;
}

function renderTrend(D) {
  const mname = $("p-metric").selectedOptions[0].textContent;
  const { set, horizon } = pst.sel;
  $("p-byh-cap").textContent = `예측 지평별: ${mname}, 특징 집합 ${set}`;
  $("p-bys-cap").textContent = `특징 집합별: ${mname}, ${horizon}분 지평`;
  const auc = pst.metric === "macro_auroc" || pst.metric === "auroc";
  const pts = (xs, get) => {
    const tr = [], miss = [];
    MODELS.forEach(([m, lab], k) => {
      const x = [], y = [], lo = [], hi = [], tx = [];
      xs.forEach((xv, i) => {
        const g = get(m, xv);
        const v = g && g.complete && g.values[pst.ev];
        const mm = v && metricOf(v, pst.metric, pst.r);
        if (!mm || mm.na || mm.val == null) { miss.push(`${lab} ${typeof xv === "number" ? xv + "분" : xv}`); return; }
        x.push(i + (k - 2) * 0.07); y.push(mm.val);
        lo.push(mm.lo != null ? mm.val - mm.lo : null); hi.push(mm.hi != null ? mm.hi - mm.val : null); tx.push(`${lab}<br>${typeof xv === "number" ? xv + "분" : xv}<br>${mname} ${mm.txt}` + (mm.lo != null ? `<br>95% 구간 [${f3(mm.lo)}, ${f3(mm.hi)}]` : ""));
      });
      if (x.length) tr.push({ x, y, text: tx, mode: "lines+markers", name: lab, line: { color: MODEL_COLOR[m], width: 1.4 }, marker: { color: MODEL_COLOR[m], size: 8 },
        error_y: lo.some((u) => u != null) ? { type: "data", symmetric: false, array: hi, arrayminus: lo, color: MODEL_COLOR[m], thickness: 1.2, width: 3 } : undefined,
        hovertemplate: "%{text}<extra></extra>" });
    });
    return { tr, miss };
  };
  const draw = (el, xs, ticks, get, xt) => {
    const { tr, miss } = pts(xs, get);
    el.dataset.n = String(tr.reduce((a, t) => a + t.x.length, 0));
    if (!tr.length) { Plotly.purge(el); el.innerHTML = `<p class="empty">이 조건에서 끝난 조합이 없습니다.</p>`; return miss; }
    el.innerHTML = "";
    Plotly.react(el, tr, plotLayout({ margin: { l: 52, r: 12, t: 8, b: 40 }, showlegend: true, legend: { orientation: "h", x: 0, y: -0.24, font: { size: 11.5 } },
      xaxis: { tickvals: xs.map((_, i) => i), ticktext: ticks, range: [-0.5, xs.length - 0.5], zeroline: false, gridcolor: "#F3F5F7", title: { text: xt, font: { size: 11.5 } } },
      yaxis: { gridcolor: "#EEF1F4", title: { text: mname, font: { size: 11.5 } } },
      shapes: auc ? [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0.5, y1: 0.5, line: { color: C.ink3, width: 1, dash: "dot" } }] : [] }), PLOT_CFG);
    refit(el);
    return miss;
  };
  const m1 = draw($("p-byh"), HORIZONS, HORIZONS.map((H) => `${H}분`), (m, H) => cellOf(set, m, H), "예측 지평");
  const m2 = draw($("p-bys"), SETS, SETS, (m, s) => cellOf(s, m, horizon), "특징 집합");
  const ev = ["det_rate", "fa_per_h", "ppv", "lead"].includes(pst.metric);
  $("p-trend-note").textContent = `끝나지 않았거나 값이 없어 빠진 조합: 지평별 ${m1.length}개, 집합별 ${m2.length}개. ` +
    (ev ? "사건 단위 지표(불응기 " + pst.r + "분 적용)입니다. " : "5분 창 단위 지표입니다. ") + (auc ? "점선 = 0.5(무작위 수준). " : "") + "탐색 비교이며 최종 모델·지평 선정 근거가 아닙니다.";
}

function renderPerfAux(D) {
  const I = D.integrity;
  $("p-aux").innerHTML = [
    ["집계 방식", `연구 집계 함수(model_nested.aggregate)를 그대로 씁니다. 조합의 10개 외부 폴드(평가 환자 1명씩)가 모두 있어야 값을 만들고, 95% 구간은 환자 부트스트랩 ${D.n_boot}회입니다. 미완료 조합은 상태만 보입니다.`],
    ["사건 지표와 선행 시간", `경보 = 원점수가 학습 환자 안에서 정한 임계값 이상, 불응기 15·30(주)·60분. 선행 시간은 탐지된 사건의 (사건 시작 - 첫 귀속 경보) 분이며, 폴드 밖 점수로 연구 사건 평가 함수를 다시 돌려 얻습니다. 다시 센 사건·탐지·경보·오경보 수가 checkpoint 저장 값과 같을 때만 보입니다.`],
    ["평가 대상", "주 평가는 층 A(품질 통과·HRV 후보) 창입니다. 층 B 적용은 같은 모델을 층 B 창에 적용한 보조 결과이며 사건 단위 평가가 없습니다."],
    ["checkpoint 출처", "기대 해시와 같은 checkpoint만 씁니다. 같은 작업이 여러 곳에 있으면 본실험, 주 비교 보조 실행, 병렬 측정, 파일럿 순서로 고릅니다. 해시가 같으면 결과도 같습니다."],
    ["본실험 무결성", `${D.base_time}부터 본실험 폴더 파일의 지문(sha256)을 기록합니다. 이번 확인에서 기록된 ${I.n_base}개 중 변경 ${I.n_changed}개, 사라짐 ${I.n_missing}개. 지난 확인 뒤 새로 생긴 파일 ${I.n_new}개 중 정상 checkpoint 파일 ${I.n_new_ckpt}개, 그 밖 ${I.n_new_other}개. 정상 checkpoint는 기록에 더하고, 이상이 있으면 기록을 바꾸지 않습니다. 실행 중 계속 쓰는 감시 기록(resource)은 제외합니다.`],
    ["선정 보류", D.partial
      ? "본실험이 진행 중이라 일부 조합만 끝났습니다. 끝난 조합끼리의 비교는 탐색이며, 최종 모델과 최적 예측 지평은 본실험이 끝난 뒤 정합니다."
      : "60개 조합이 모두 끝났습니다. 사전 지정 주 비교 밖의 조합 비교는 모두 탐색이며, 최종 모델·특징 집합·예측 지평은 아직 정하지 않았습니다(연구 결정 전)."],
    ["창 단위와 사건 단위", "AUROC·AUPRC·혼동 행렬·Accuracy·Precision·Recall·Specificity·F1은 5분 창 하나를 한 표본으로 보는 창 단위 분류 성능입니다. 사건 탐지율·시간당 오경보·경보 PPV·선행 시간은 불응기를 적용한 경보로 저혈당 사건을 세는 사건 단위 평가이며 서로 다른 질문에 답합니다."],
    ["환자 평균과 통합", "환자 평균(Macro)은 환자마다 계산한 값의 평균이고 95% 구간은 환자 부트스트랩입니다. 통합(Pooled)은 모든 평가 환자의 창을 한데 모아 한 번 계산합니다. ROC·PR 곡선, 범례 숫자, 혼동 행렬과 분류 지표 표는 모두 통합 기준이고, 히트맵과 환자별 그림은 고른 지표·환자 평균 기준입니다."],
    ["분류 지표 정의", "임계값 이상 = 양성 판정. Precision = TP / (TP + FP), Recall(재현율·민감도) = TP / (TP + FN), Specificity = TN / (TN + FP), F1 = 2 x Precision x Recall / (Precision + Recall), Accuracy = (TP + TN) / 전체. AUPRC는 연구와 같은 Average Precision입니다. 양성 창이 2% 안팎이라 Accuracy는 거의 항상 높게 나오므로 단독으로 쓰지 않습니다."],
  ].map(([h, p]) => `<div><h3>${esc(h)}</h3><p>${esc(p)}</p></div>`).join("");
}

// ---------------------------------------------------------------- 모델 성능 분석 6탭(2026-11-30)
// 탭 1~4는 본실험 공식 집계(/api/eval/perf, /api/eval/curves). 탭 4 짝 차이·환자별 차이와 탭 5 추가 분석은 공식 추가 분석 폴더 표(/api/eval/extra) 그대로.
// 판정 문구는 사전 고정 해석 규칙(design-notes 2026-11-29): Holm 통과 = '다중 비교 후에도 0을 벗어남', BH만 = 'BH 기준 탐색적 신호',
// 원 95% 구간만 0 밖 = '탐색적 신호(보정 전)', 그 밖 = '차이 확인 안 됨'. '입증'이라는 말은 쓰지 않는다.
const PTABS = ["overview", "model", "horizon", "set", "event", "external"];
const xCache = {};
function loadExtra(kind) {
  if (!xCache[kind]) xCache[kind] = api(`/api/eval/extra/${kind}`).catch((e) => { delete xCache[kind]; throw e; });
  return xCache[kind];
}
const parseKey = (s) => { const m = /\((\d+), '(M\d)', '(\w+)'\)/.exec(s || ""); return m ? { H: Number(m[1]), set: m[2], model: m[3] } : null; };
function verdictOf(r) {
  if (r.holm != null && r.holm < 0.05) return ["다중 비교 후에도 0을 벗어남", "v-holm"];
  if (r.bh != null && r.bh < 0.05) return ["BH 기준 탐색적 신호", "v-bh"];
  if (r.lo != null && r.hi != null && (r.lo > 0 || r.hi < 0)) return ["탐색적 신호(보정 전)", "v-raw"];
  return ["차이 확인 안 됨", "v-none"];
}
const fp = (p) => (p == null ? "–" : p < 0.001 ? "<0.001" : p.toFixed(3));
const ciTxt = (lo, hi) => `[${sgn3(lo)}, ${sgn3(hi)}]`;
const srcLine = (X) => `출처: ${X.folder} (${Object.entries(X.files).map(([n, h]) => `${n} sha256 ${h.slice(0, 12)}`).join(", ")})`;

function setPerfTab(t) {
  pst.tab = PTABS.includes(t) ? t : "overview";
  $("p-tabs").querySelectorAll("[role=tab]").forEach((b) => { const on = b.dataset.pt === pst.tab; b.setAttribute("aria-selected", on ? "true" : "false"); b.tabIndex = on ? 0 : -1; });
  PTABS.forEach((k) => { $(`pp-${k}`).hidden = k !== pst.tab; });
  // 외부 검증 탭은 상단 지표 선택을 쓰지 않는다
  document.querySelector("#page-performance .ph .ctl").hidden = pst.tab === "external";
  if (pst.data) renderPerfTab();
  requestAnimationFrame(() => document.querySelectorAll(`#pp-${pst.tab} .js-plotly-plot`).forEach((el) => Plotly.Plots.resize(el)));
}
// 보이는 탭만 그린다(숨은 탭의 그래프는 폭이 0이라 열 때 그림)
function renderPerfTab() {
  const D = pst.data;
  if (!D) return;
  const t = pst.tab;
  if (t === "overview") { renderKpisP(D); renderPerfTable(D); renderPerfSel(D); renderPrimary(D); renderCohort(); renderHz(D); renderFindings(D); }
  if (t === "model") { renderCompare(D); renderBest(D); }
  if (t === "horizon") { renderTrend(D); renderHzEvents(D); }
  if (t === "set") { renderTrend(D); renderPaired(D); renderPtDiff(D); }
  if (t === "event") { renderEvTab(D); renderNull(D); renderQuality(); renderLayerB(); }
  if (t === "external") renderExternal();
  syncHash();
}

// 8.1 종합: 핵심 수치
function renderKpisP(D) {
  const folds = (D.grid || []).reduce((a, g) => a + (g.n_done || 0), 0);
  const v30 = cellOf("M0", "lr_fixed", 30), v = v30 && v30.values.main;
  const prow = (D.paired || []).find((x) => x.primary);
  const k = [
    ["본실험 조합", `${D.n_complete}/${D.n_combos}`, "", "모델 5 x 특징 집합 3 x 지평 4"],
    ["외부 LOSO 폴드", folds.toLocaleString(), "", "조합당 10폴드(평가 환자 1명씩)"],
    ["환자", v ? v.n_patients : "–", "명", "PhysioCGM, 환자 단위 분할"],
    ["평가 창 (30분)", v ? (v.n_pos + v.n_neg).toLocaleString() : "–", "", v ? `양성 ${v.n_pos.toLocaleString()} (${pct(v.prevalence)})` : ""],
    ["저혈당 사건 (30분)", v && v[`ev_R30_events`] != null ? v[`ev_R30_events`] : "–", "개", "평가 가능 사건, 층 A"],
    ["사전 지정 주 비교", prow ? sgn3(prow.diff) : "–", "", prow ? `M1 - M0 ${ciTxt(prow.lo, prow.hi)}, ${prow.lo <= 0 && prow.hi >= 0 ? "0 포함" : "0 미포함"}` : ""],
  ];
  $("p-kpis").innerHTML = k.map(([a, val, u, sub], i) => `<div${i === 5 ? ' class="main-k"' : ""}><dt>${a}</dt><dd>${val}${u ? `<small>${u}</small>` : ""}</dd><span class="kpi-sub">${esc(sub)}</span></div>`).join("");
}
// 데이터셋·환자 구성(기존 환자 데이터 메뉴의 연구용 구성 통계)
async function renderCohort() {
  if (!st.patients) { try { st.patients = await api("/api/patients"); } catch (e) { $("p-cohort").innerHTML = `<tbody><tr><td class="q">${esc(e.message)}</td></tr></tbody>`; return; } }
  const P = st.patients;
  const tot = P.reduce((a, p) => [a[0] + p.n_windows, a[1] + p.n_tierA, a[2] + (p.n_label_windows || 0)], [0, 0, 0]);
  $("p-cohort").innerHTML = `<thead><tr><th>환자</th><th class="num">세션</th><th>기간</th><th class="num">분석 창(30분)</th><th class="num">층 A</th><th class="num">층 B</th><th class="num">30분 라벨 창(A+B)</th><th>웹 실제 추론</th></tr></thead><tbody>` +
    P.map((p) => `<tr class="${p.web_infer ? "hl" : ""}"><th scope="row">${esc(p.patient)}</th><td class="num">${p.sessions.length}</td><td>${iso(p.start_ns).slice(5, 10)}~${iso(p.end_ns).slice(5, 10)}</td>` +
      `<td class="num">${p.n_windows.toLocaleString()}</td><td class="num">${p.n_tierA.toLocaleString()}</td><td class="num">${(p.n_windows - p.n_tierA).toLocaleString()}</td>` +
      `<td class="num">${p.n_label_windows == null ? "–" : p.n_label_windows.toLocaleString()}</td><td>${p.web_infer ? '<span class="chip ok">지원</span>' : '<span class="q">미지원</span>'}</td></tr>`).join("") +
    `<tr><th scope="row">합계</th><td></td><td></td><td class="num">${tot[0].toLocaleString()}</td><td class="num">${tot[1].toLocaleString()}</td><td class="num">${(tot[0] - tot[1]).toLocaleString()}</td><td class="num">${tot[2].toLocaleString()}</td><td></td></tr></tbody>`;
}
// 지평별 양성 창·사건(층 A 주 평가). 같은 지평은 모델·집합과 관계없이 같은 창을 쓴다
function renderHz(D) {
  $("p-hz").innerHTML = `<thead><tr><th>지평</th><th class="num">평가 창</th><th class="num">양성 창</th><th class="num">양성 비율</th><th class="num">평가 가능 사건</th><th class="num">평가 환자</th></tr></thead><tbody>` +
    HORIZONS.map((H) => { const g = cellOf("M0", "lr_fixed", H), v = g && g.values.main; if (!v) return `<tr><th>${H}분</th><td colspan="5" class="q">값 없음</td></tr>`;
      return `<tr><th scope="row">${H}분 이내</th><td class="num">${(v.n_pos + v.n_neg).toLocaleString()}</td><td class="num">${v.n_pos.toLocaleString()}</td><td class="num">${pct(v.prevalence)}</td>` +
        `<td class="num">${v.ev_R30_events == null ? "–" : v.ev_R30_events}</td><td class="num">${v.n_patients_evaluable}/${v.n_patients}</td></tr>`; }).join("") + "</tbody>";
}
function renderFindings(D) {
  const prow = (D.paired || []).find((x) => x.primary);
  const items = [
    ["사전 지정 주 비교", prow ? `30분 지평 고정 LR의 M1 - M0 환자 평균 AUROC 차이는 ${sgn3(prow.diff)} ${ciTxt(prow.lo, prow.hi)}로 95% 구간이 ${prow.lo <= 0 && prow.hi >= 0 ? "0을 포함합니다. M1이 M0보다 낫다고 말할 근거는 확인되지 않았습니다" : "0을 포함하지 않습니다"}.` : "계산 전"],
    ["전체 성능 수준", "60개 조합 환자 평균 AUROC는 0.432~0.560이며, 95% 구간 하한이 0.5를 넘은 조합은 3개(하한 0.5015~0.5020)입니다. 창 단위 분류와 사건 단위 성능 모두 무작위 수준과 크게 다르지 않았습니다(Lift 0.82~1.52)."],
    ["관찰된 경향(탐색)", "부스팅(XGBoost·LightGBM)은 지평에 덜 민감하게 0.52~0.53 수준, LR은 짧은 지평에서만 0.5를 넘는 경향, M1·M2가 M0보다 높은 경향, M2는 M1보다 높지 않음, 층 B 적용은 대부분 층 A보다 낮음. 모두 탐색 관찰입니다."],
    ["다중 비교", "모델 간·지평 간·특징 집합 간 비교에서 Holm 보정 후에도 0을 벗어난 비교는 0건입니다. BH(FDR 5%) 기준으로 모델 간 11건, 특징 집합 간 8건이 탐색적 신호로 남습니다(환자 평균 AUROC)."],
    ["긴 지평의 사건 탐지율", "지평이 길수록 사건 탐지율이 높아지지만(0.168 -> 0.297), Circular shift 무작위 대조에서도 비슷하게 높아져(0.135 -> 0.281) 증가분 대부분은 구조 효과입니다."],
    ["결론과 한계", "현재 조건(PhysioCGM 10명, 5분 HRV)에서 HRV만으로 유용한 저혈당 예측 근거는 확인되지 않았습니다. 환자 10명이라 구간이 넓고 환자 간 차이가 큽니다. D1NAMO 공식 결과의 연결 상태와 평가 범위는 ‘외부 검증’ 탭에서 확인할 수 있습니다. 이 결과는 후향 연구 평가이며 진단·치료 효과를 뜻하지 않습니다."],
  ];
  $("p-findings").innerHTML = items.map(([h, p]) => `<section><h3>${esc(h)}</h3><p>${esc(p)}</p></section>`).join("") +
    `<section><h3>출처</h3><p>results/v2/main_result_synthesis_20261129_a/report.md, main_result_analysis_20261129_a/report.md, main_result_shift_null_20261130_a/report.md(0장 '한눈에 보기')</p></section>`;
}

// 8.2 모델별 관측 범위(현재 지표, 층 A·B 선택 반영)
function renderBest(D) {
  const mname = $("p-metric").selectedOptions[0].textContent;
  $("p-best-hint").textContent = `${mname}: 모델마다 12개 조합(특징 집합 3 x 지평 4)에서 관측된 최소·최대입니다. 관측된 최고값은 통계적으로 입증된 우수성이 아니며 이 화면은 모델 순위를 매기지 않습니다.`;
  $("p-best").innerHTML = `<thead><tr><th>모델</th><th class="num">관측 최소</th><th>최소 조합</th><th class="num">관측 최대</th><th>최대 조합</th><th class="num">12개 평균</th></tr></thead><tbody>` +
    MODELS.map(([m, lab]) => {
      const vals = [];
      SETS.forEach((s) => HORIZONS.forEach((H) => { const g = cellOf(s, m, H), v = g && g.complete && g.values[pst.ev]; const mm = v && metricOf(v, pst.metric, pst.r); if (mm && !mm.na && mm.val != null) vals.push([mm.val, mm.txt, `${s}, ${H}분`]); }));
      if (!vals.length) return `<tr><th scope="row">${esc(lab)}</th><td colspan="5" class="q">값 없음</td></tr>`;
      const lo = vals.reduce((a, b) => (b[0] < a[0] ? b : a)), hi = vals.reduce((a, b) => (b[0] > a[0] ? b : a));
      const mean = vals.reduce((a, b) => a + b[0], 0) / vals.length;
      return `<tr><th scope="row"><span class="mdot" style="background:${MODEL_COLOR[m]}"></span>${esc(lab)}</th><td class="num">${lo[1]}</td><td class="q">${lo[2]}</td><td class="num">${hi[1]}</td><td class="q">${hi[2]}</td><td class="num">${mean.toFixed(3)}</td></tr>`;
    }).join("") + "</tbody>";
}

// 8.3 지평별 사건 단위
async function renderHzEvents(D) {
  const { set, model } = pst.sel, r = pst.r;
  let N = null;
  try { N = (await loadExtra("shift_null")).tables.null_compare; } catch (e) { /* 대조 없이 본실험 값만 */ }
  $("p-hzev-hint").textContent = `${modelLabel(model)}, ${set}, 층 A, 불응기 R${r}. 무작위 대조 = Circular shift 200회 평균(같은 조합). 지평이 길수록 사건마다 미리 알릴 수 있는 양성 창과 경보 기회가 늘어 탐지율이 구조적으로 오릅니다.`;
  $("p-hzev").innerHTML = `<thead><tr><th>지평</th><th class="num">양성 창</th><th class="num">사건</th><th class="num">탐지</th><th class="num">탐지율</th><th class="num">무작위 대조 탐지율</th><th class="num">FA/h</th><th class="num">PPV</th><th class="num">Lead time 중앙값</th></tr></thead><tbody>` +
    HORIZONS.map((H) => {
      const g = cellOf(set, model, H), v = g && g.values.main;
      if (!v) return `<tr><th>${H}분</th><td colspan="8" class="q">값 없음</td></tr>`;
      const e = (k) => v[`ev_R${r}_${k}`];
      const L = (v.lead || []).find((x) => x.refract === r && x.events_match);
      const nr = N && N.find((x) => x.horizon === H && x.set === set && x.model === model && x.R === r && x.metric === "det_rate");
      return `<tr><th scope="row">${H}분 이내</th><td class="num">${v.n_pos.toLocaleString()}</td><td class="num">${e("events")}</td><td class="num">${e("detected")}</td><td class="num">${f3(e("det_rate"))}</td>` +
        `<td class="num">${nr ? `${f3(nr.null_mean)} <span class="q">[${f3(nr.null_lo)}, ${f3(nr.null_hi)}]</span>` : "–"}</td><td class="num">${e("fa_per_h") == null ? "–" : e("fa_per_h").toFixed(2)}</td><td class="num">${f3(e("ppv"))}</td>` +
        `<td class="num">${L && L.lead_median != null ? L.lead_median.toFixed(1) + "분" : "–"}</td></tr>`;
    }).join("") + "</tbody>";
  $("p-hz-note").innerHTML = `<b>예측 지평 해석.</b> 각 지평은 기준 시각 이후 그 시간 안의 새 저혈당 시작을 뜻하며 15·30·45·60분은 서로 겹칩니다(배타 구간이 아님). 지평이 길수록 양성 창과 사건 탐지 기회가 늘어 사건 탐지율이 높아지는 구조가 있으므로, 지평 간 탐지율 차이를 모델 능력 차이로 바로 읽지 않습니다. 같은 조합의 무작위 대조 범위와 함께 봅니다.`;
  // 지평별 사건 탐지율 그림(모델별 실선, 무작위 대조 평균 점선)
  const el = $("p-byh2"), tr = [];
  MODELS.forEach(([m, lab]) => {
    const y = HORIZONS.map((H) => { const g = cellOf(set, m, H), v = g && g.values.main; return v ? v[`ev_R${r}_det_rate`] : null; });
    tr.push({ x: HORIZONS.map((H) => `${H}분`), y, mode: "lines+markers", name: lab, line: { color: MODEL_COLOR[m], width: 1.6 }, marker: { size: 7, color: MODEL_COLOR[m] }, hovertemplate: `${lab}<br>%{x} 탐지율 %{y:.3f}<extra></extra>` });
  });
  if (N) {
    const y = HORIZONS.map((H) => { const rs = N.filter((x) => x.horizon === H && x.set === set && x.R === r && x.metric === "det_rate"); return rs.length ? rs.reduce((a, b) => a + b.null_mean, 0) / rs.length : null; });
    tr.push({ x: HORIZONS.map((H) => `${H}분`), y, mode: "lines", name: "무작위 대조 평균(5모델)", line: { color: C.ink3, width: 2, dash: "dash" }, hovertemplate: "무작위 대조 %{y:.3f}<extra></extra>" });
  }
  $("p-byh2-cap").textContent = `예측 지평별 사건 탐지율: ${set}, R${r}`;
  Plotly.react(el, tr, plotLayout({ margin: { l: 52, r: 12, t: 8, b: 40 }, showlegend: true, legend: { orientation: "h", x: 0, y: -0.24, font: { size: 11.5 } },
    xaxis: { type: "category", gridcolor: "#F3F5F7", title: { text: "예측 지평", font: { size: 11.5 } } },
    yaxis: { range: [0, 0.6], gridcolor: "#EEF1F4", title: { text: "사건 탐지율", font: { size: 11.5 } } } }), PLOT_CFG);
  refit(el);
}

// 8.4 특징 집합 짝 차이(FS 묶음, 다중 비교 보정 포함)
async function renderPaired() {
  const pair = $("p-fs-pair").value;
  let X;
  try { X = await busy("page-performance", loadExtra("compare")); } catch (e) { $("p-paired").innerHTML = `<tbody><tr><td class="q">${esc(e.message)}</td></tr></tbody>`; return; }
  const [A, B] = pair.split(" - ");
  const met = pst.metric === "auroc" ? "auroc" : "macro_auroc";
  const rows = X.tables.compare_pairs.filter((r) => r.family === "FS" && r.metric === met).map((r) => Object.assign({ ka: parseKey(r.a), kb: parseKey(r.b) }, r))
    .filter((r) => r.ka && r.kb && r.ka.set === A && r.kb.set === B);
  const fam = X.tables.family_summary.find((f) => f.family === "FS" && f.metric === met);
  $("p-fs-hint").textContent = `같은 모델·지평에서 ${pair}의 ${met === "auroc" ? "통합" : "환자 평균"} AUROC 차이와 환자 부트스트랩 95% 구간입니다. FS 묶음 ${fam ? fam.n : 60}개 비교 기준 Holm·BH 보정 p값(묶음 전체: 보정 전 0 밖 ${fam ? fam.raw_out : "–"}, Holm ${fam ? fam.holm : "–"}, BH ${fam ? fam.bh : "–"}). 사전 지정 주 비교(30분 고정 LR M1 - M0)는 종합 결과 탭에 따로 있습니다. ${srcLine(X)}`;
  $("p-paired").innerHTML = `<thead><tr><th>모델</th><th>지평</th><th class="num">차이</th><th class="num">95% 구간</th><th class="num">p</th><th class="num">Holm</th><th class="num">BH</th><th>판정</th></tr></thead><tbody>` +
    MODELS.map(([m, lab]) => HORIZONS.map((H) => {
      const r = rows.find((x) => x.ka.model === m && x.ka.H === H);
      if (!r) return `<tr><th>${esc(lab)}</th><td>${H}분</td><td colspan="6" class="q">없음</td></tr>`;
      const [vt, vc] = verdictOf(r);
      const sel = pst.sel.model === m && pst.sel.horizon === H ? " hl" : "";
      return `<tr class="${sel}"><th scope="row">${esc(lab)}</th><td>${H}분</td><td class="num">${sgn3(r.diff)}</td><td class="num">${ciTxt(r.lo, r.hi)}</td><td class="num">${fp(r.p)}</td><td class="num">${fp(r.holm)}</td><td class="num">${fp(r.bh)}</td><td><span class="verd ${vc}">${vt}</span></td></tr>`;
    }).join("")).join("") + "</tbody>";
}
// 환자별 차이(고른 모델·지평, 층 A 환자별 AUROC 표)
async function renderPtDiff(D) {
  const pair = $("p-fs-pair").value, [A, B] = pair.split(" - "), { model, horizon } = pst.sel;
  let X;
  try { X = await loadExtra("synthesis"); } catch (e) { return; }
  const M = X.tables.patient_auroc_matrix_tierA;
  const ca = `H${horizon}_${A}_${model}`, cb = `H${horizon}_${B}_${model}`;
  const rows = M.map((r) => [r.patient, r[ca], r[cb]]).filter((r) => r[1] != null && r[2] != null);
  const d = rows.map((r) => r[1] - r[2]);
  $("p-ptdiff-hint").textContent = `${modelLabel(model)}, ${horizon}분: 환자마다 ${pair} AUROC 차이(층 A). 점 하나 = 환자 1명. 0보다 큰 환자 ${d.filter((x) => x > 0).length}/${d.length}명. 환자별 차이는 기술값이며 검정하지 않았습니다. 출처: ${X.folder}/patient_auroc_matrix_tierA.csv`;
  const el = $("p-ptdiff");
  Plotly.react(el, [{ x: rows.map((r) => r[0]), y: d, type: "bar", marker: { color: d.map((x) => (x > 0 ? C.teal : C.gray)) },
    hovertemplate: `%{x}<br>${pair} %{y:+.3f}<extra></extra>` }],
  plotLayout({ margin: { l: 52, r: 12, t: 8, b: 40 }, xaxis: { type: "category", gridcolor: "#F3F5F7" },
    yaxis: { gridcolor: "#EEF1F4", zeroline: true, zerolinecolor: C.ink2, title: { text: `${pair} AUROC`, font: { size: 11.5 } } } }), PLOT_CFG);
  refit(el);
}

// 8.5 사건 단위(본실험) + 추가 분석(탐색)
function renderEvTab(D) {
  const { set, horizon } = pst.sel;
  $("p-ev-hint").textContent = `${set}, ${horizon}분 지평, 층 A. 사건 단위 = 불응기를 적용한 경보로 저혈당 사건을 셉니다. R30이 주 결과이고 R15·R60은 보조입니다. 5분 창 단위 분류 성능과 다른 질문입니다.`;
  const cell = (v, R, k) => v[`ev_R${R}_${k}`];
  $("p-evtab").innerHTML = `<thead><tr><th>모델</th><th class="num">사건</th><th class="num">R15 탐지율</th><th class="num">R30 탐지율</th><th class="num">R60 탐지율</th><th class="num">R30 FA/h</th><th class="num">R30 PPV</th><th class="num">R30 Lead time</th></tr></thead><tbody>` +
    MODELS.map(([m, lab]) => {
      const g = cellOf(set, m, horizon), v = g && g.values.main;
      if (!v) return `<tr><th>${esc(lab)}</th><td colspan="7" class="q">값 없음</td></tr>`;
      const L = (v.lead || []).find((x) => x.refract === 30 && x.events_match);
      return `<tr class="${pst.sel.model === m ? "hl" : ""}"><th scope="row"><span class="mdot" style="background:${MODEL_COLOR[m]}"></span>${esc(lab)}</th><td class="num">${cell(v, 30, "events")}</td>` +
        `<td class="num">${f3(cell(v, 15, "det_rate"))}</td><td class="num"><b>${f3(cell(v, 30, "det_rate"))}</b></td><td class="num">${f3(cell(v, 60, "det_rate"))}</td>` +
        `<td class="num">${cell(v, 30, "fa_per_h") == null ? "–" : cell(v, 30, "fa_per_h").toFixed(2)}</td><td class="num">${f3(cell(v, 30, "ppv"))}</td><td class="num">${L && L.lead_median != null ? L.lead_median.toFixed(1) + "분" : "–"}</td></tr>`;
    }).join("") + "</tbody>";
}
async function renderNull(D) {
  const { set, model, horizon } = pst.sel, r = pst.r;
  let X;
  try { X = await busy("page-performance", loadExtra("shift_null")); } catch (e) { $("p-nulltab").innerHTML = `<tbody><tr><td class="q">${esc(e.message)}</td></tr></tbody>`; return; }
  const N = X.tables.null_compare;
  $("p-null-hint").textContent = `라벨을 환자 안에서 원형으로 밀어(Circular shift, 200회) 점수와 사건의 시간 관계만 끊은 무작위 대조입니다. 같은 조합의 실제 값이 무작위 범위 밖인지 봅니다. ${modelLabel(model)}, ${set}, R${r}. 다중 비교(Holm·BH) 후 무작위보다 낫다고 남은 조합은 세 지표·세 불응기 모두 0건입니다(보고서 0장). ${srcLine(X)}`;
  const el = $("p-null");
  const obs = [], lo = [], hi = [], mean = [];
  HORIZONS.forEach((H) => { const x = N.find((z) => z.horizon === H && z.set === set && z.model === model && z.R === r && z.metric === "det_rate"); obs.push(x ? x.observed : null); lo.push(x ? x.null_lo : null); hi.push(x ? x.null_hi : null); mean.push(x ? x.null_mean : null); });
  const xs = HORIZONS.map((H) => `${H}분`);
  Plotly.react(el, [
    { x: xs, y: hi, mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
    { x: xs, y: lo, mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: "rgba(94,107,120,0.16)", name: "무작위 대조 95% 범위", hoverinfo: "skip" },
    { x: xs, y: mean, mode: "lines", line: { color: C.ink3, dash: "dash", width: 1.5 }, name: "무작위 대조 평균", hovertemplate: "무작위 평균 %{y:.3f}<extra></extra>" },
    { x: xs, y: obs, mode: "lines+markers", line: { color: C.teal, width: 2 }, marker: { size: 8 }, name: "실제 탐지율", hovertemplate: "실제 %{y:.3f}<extra></extra>" },
  ], plotLayout({ margin: { l: 52, r: 12, t: 8, b: 40 }, showlegend: true, legend: { orientation: "h", x: 0, y: -0.22, font: { size: 11.5 } },
    xaxis: { type: "category", gridcolor: "#F3F5F7" }, yaxis: { range: [0, 0.6], gridcolor: "#EEF1F4", title: { text: "사건 탐지율", font: { size: 11.5 } } } }), PLOT_CFG);
  refit(el);
  const MK = { det_rate: "사건 탐지율", fa_per_h: "FA/h", ppv: "경보 PPV" };
  $("p-nulltab").innerHTML = `<thead><tr><th>${horizon}분 지표</th><th class="num">실제</th><th class="num">무작위 평균</th><th class="num">무작위 95% 범위</th><th class="num">백분위</th><th class="num">p(더 나음)</th><th class="num">Holm</th><th class="num">BH</th></tr></thead><tbody>` +
    Object.entries(MK).map(([k, lab]) => { const x = N.find((z) => z.horizon === horizon && z.set === set && z.model === model && z.R === r && z.metric === k);
      if (!x) return `<tr><th>${lab}</th><td colspan="7" class="q">없음</td></tr>`;
      const d = k === "fa_per_h" ? 2 : 3;
      return `<tr><th scope="row">${lab}</th><td class="num">${x.observed.toFixed(d)}</td><td class="num">${x.null_mean.toFixed(d)}</td><td class="num">[${x.null_lo.toFixed(d)}, ${x.null_hi.toFixed(d)}]</td><td class="num">${x.percentile.toFixed(2)}</td><td class="num">${fp(x.p_better)}</td><td class="num">${fp(x.holm)}</td><td class="num">${fp(x.bh)}</td></tr>`; }).join("") + "</tbody>";
}
async function renderQuality() {
  const { set, model, horizon } = pst.sel;
  let X;
  try { X = await loadExtra("quality"); } catch (e) { $("p-qtab").innerHTML = `<tbody><tr><td class="q">${esc(e.message)}</td></tr></tbody>`; return; }
  const AX = { F: "R-peak 일치도(F1 = 1 vs < 1)", R: "RR 제외 비율(0 vs 0 초과)", K: "ECG kSQI(상위 vs 하위 3분위)" };
  $("p-q-hint").textContent = `층 A 공식 점수를 품질 구간으로 나눠 본 같은 환자 AUROC 차이(높은 품질 - 낮은 품질)입니다. 재학습·새 품질 판정 없음. 60조합 요약: 품질이 높은 창만 평가해도 성능이 오르지 않았고, kSQI 축만 BH 8건의 탐색적 신호가 있으나 비교 가능한 환자가 6~7명이고 라벨과 품질이 엮여 있습니다. ${modelLabel(model)}, ${set}, ${horizon}분. ${srcLine(X)}`;
  const rows = X.tables.contrasts.filter((r) => r.horizon === horizon && r.set === set && r.model === model);
  $("p-qtab").innerHTML = `<thead><tr><th>품질 축</th><th>비교</th><th class="num">비교 환자</th><th class="num">AUROC 차이</th><th class="num">95% 구간</th><th class="num">p</th><th class="num">Holm</th><th class="num">BH</th><th>판정</th></tr></thead><tbody>` +
    ["F", "R", "K"].map((a) => { const r = rows.find((x) => x.axis === a); if (!r) return `<tr><th>${AX[a]}</th><td colspan="8" class="q">없음</td></tr>`;
      const [vt, vc] = verdictOf(r);
      return `<tr><th scope="row">${AX[a]}</th><td>${esc(r.stratum_hi)} - ${esc(r.stratum_lo)}</td><td class="num">${r.n_pat_paired}</td><td class="num">${sgn3(r.diff)}</td><td class="num">${ciTxt(r.lo, r.hi)}</td><td class="num">${fp(r.p)}</td><td class="num">${fp(r.holm)}</td><td class="num">${fp(r.bh)}</td><td><span class="verd ${vc}">${vt}</span></td></tr>`; }).join("") + "</tbody>";
}
async function renderLayerB() {
  const { set, model, horizon } = pst.sel, r = pst.r;
  let X;
  try { X = await loadExtra("layer_b"); } catch (e) { $("p-btab").innerHTML = `<tbody><tr><td class="q">${esc(e.message)}</td></tr></tbody>`; return; }
  const c = X.tables.contrasts.find((x) => x.kind === "B-A" && x.horizon === horizon && x.set === set && x.model === model);
  const E = X.tables.events_A_vs_AB.filter((x) => x.horizon === horizon && x.set === set && x.model === model && x.R === r);
  $("p-b-hint").textContent = `층 B = M0 계산은 통과했지만 재시도 품질 기준(K1·K3)을 채우지 못해 학습에 쓰지 않은 창입니다. 층 A 학습 모델을 그대로 적용했습니다. 60조합 요약: 층 B 환자 평균 AUROC가 층 A보다 낮은 조합 41/60, A+B 통합 시 사건 탐지율 상승은 구조 효과로 설명됩니다(초과 BH 0). ${modelLabel(model)}, ${set}, ${horizon}분, R${r}. ${srcLine(X)}`;
  const [vt, vc] = c ? verdictOf(c) : ["–", "v-none"];
  $("p-btab").innerHTML = `<thead><tr><th>구분</th><th class="num">사건</th><th class="num">탐지</th><th class="num">탐지율</th><th class="num">FA/h</th><th class="num">PPV</th><th class="num">경보</th></tr></thead><tbody>` +
    E.map((x) => `<tr><th scope="row">${x.layer === "A" ? "층 A 단독 (공식)" : "층 A+B 통합"}</th><td class="num">${x.n_events}</td><td class="num">${x.n_detected}</td><td class="num">${f3(x.det_rate)}</td><td class="num">${x.fa_per_h.toFixed(2)}</td><td class="num">${f3(x.ppv)}</td><td class="num">${x.n_fired.toLocaleString()}</td></tr>`).join("") +
    (c ? `<tr><th scope="row">창 단위 B - A (같은 환자 AUROC)</th><td colspan="6">${sgn3(c.diff)} ${ciTxt(c.lo, c.hi)}, 비교 환자 ${c.n_pat_paired}명, Holm ${fp(c.holm)}, BH ${fp(c.bh)}, <span class="verd ${vc}">${vt}</span></td></tr>` : "") + "</tbody>";
}

// 8.6 외부 검증(Phase 2, 2026-11-30): 외부 검증 세션의 공식 결과 폴더(config external_result) 표를 읽어 그대로 보인다.
// 새 계산 없음(차이·평균도 공식 파일 값). 값이 없는 칸은 '산출 안 됨'으로 0과 구분한다. 행은 결과표와 같은 모델 순서로 고정(값으로 정렬하지 않음).
const pext = { set: "M1", ev: "main", h: 30, S: null };
// 해석상 주의: 숫자는 공식 결과 표에서 계산해 넣고, 확인하지 않은 설명(기기·환경 차이 등)은 쓰지 않는다
function extLimits(allMain, nPat) {
  const ev = allMain.map((r) => r.n_pat_eval).filter((x) => x != null);
  const lo = ev.length ? Math.min(...ev) : null, hi = ev.length ? Math.max(...ev) : null;
  return [
    `외부 검증 환자는 ${nPat}명이고, AUROC를 계산할 수 있는 환자는 조합에 따라 ${lo === null ? "–" : lo === hi ? lo : `${lo}~${hi}`}명입니다. 환자 평균 AUROC와 그 구간은 이 환자 수 안에서만 해석합니다.`,
    "외부 데이터셋은 학습에 쓴 PhysioCGM과 다른 데이터셋입니다. 내부·외부 차이의 원인(모델, 자료 차이, 환자 수)을 이 결과만으로 가르지 않습니다.",
    "외부 데이터로 모델과 임계값을 다시 맞추지 않았습니다. 경보 판정은 학습 쪽에서 정한 임계값 그대로입니다.",
    "내부·외부 차이는 값만 나란히 보입니다. 통계 검정을 하지 않았으며, 이 화면은 모델 순위를 매기거나 모델을 고르지 않습니다.",
    "점수와 지표는 저혈당 발생 확률이 아닙니다.",
  ];
}
const EXT_NA = `<span class="q">산출 안 됨</span>`;
function extNum(v, d = 3) { return v == null ? EXT_NA : Number(v).toFixed(d); }
function extCi(v, lo, hi) { return v == null ? EXT_NA : `${v.toFixed(3)}${lo != null && hi != null ? ` <span class="q">[${lo.toFixed(3)}, ${hi.toFixed(3)}]</span>` : ""}`; }
const EXT_FLOW = `<ol class="flow"><li><b>학습: PhysioCGM 10명</b>본실험과 같은 특징 집합·모델·하이퍼파라미터 탐색 규칙으로 학습합니다.</li>` +
  `<li><b>평가: D1NAMO</b>학습에 쓰지 않은 다른 데이터셋 환자로 평가합니다. D1NAMO 자료로 모델·임계값을 다시 맞추지 않습니다.</li>` +
  `<li><b>비교</b>내부(LOSO) 결과와 같은 지표(환자 평균·통합 AUROC, AUPRC, 사건 단위)로 나란히 봅니다.</li></ol>`;
async function renderExternal() {
  const el = $("p-ext");
  let S;
  try { S = await api("/api/eval/external"); } catch (e) {
    pext.S = null;
    el.dataset.state = "error";
    el.innerHTML = retryBox(`외부 검증 상태를 불러오지 못했습니다. ${e.message}`, "ext");
    return;
  }
  el.dataset.state = S.state;
  if (S.state === "ready") { pext.S = S; renderExtReady(); return; }
  const why = { pending: "공식 결과 폴더가 설정되지 않았습니다.", missing: `공식 결과 폴더(${S.folder || ""})를 찾지 못했습니다.`,
    demo: "Demo Mode의 가상 자료로는 외부 데이터셋(D1NAMO) 검증을 만들지 않습니다. 이 화면은 시연 미지원입니다.",
    incomplete: `공식 결과 폴더에 필요한 파일 또는 열이 없습니다: ${(S.missing || []).join(", ")}.`,
    checks_failed: `공식 결과 폴더의 자체 검사가 ${S.checks ? `${S.checks.n_ok}/${S.checks.n}` : ""} 통과여서 값을 보이지 않습니다. 실패 검사: ${S.checks ? S.checks.failed.join(", ") : ""}.` }[S.state] || "";
  pext.S = null;
  el.innerHTML = `<section class="panel"><div class="ext-wait"><span class="ext-badge">${esc(S.state === "pending" ? "공식 결과 미설정" : S.label)}</span><div><p class="v-line">외부 검증 결과를 표시할 수 없습니다.</p>` +
    `<p class="v-sub">${esc(why)}</p></div></div></section>` +
    `<section class="panel"><div class="p-head"><h2>검증 구조</h2></div>${EXT_FLOW}</section>`;
}
function extSel(id, lab, opts, cur) {
  return `<label>${lab} <select id="${id}">${opts.map(([v, t]) => `<option value="${v}"${String(v) === String(cur) ? " selected" : ""}>${t}</option>`).join("")}</select></label>`;
}
function renderExtReady() {
  const S = pext.S, T = S.tables, el = $("p-ext"), ev = pext.ev === "main";
  const combo = T.ext_combo.filter((r) => r.eval_set === pext.ev && r.set === pext.set);
  const iv = T.int_vs_ext.filter((r) => r.set === pext.set);
  const pats = [...new Set(T.ext_patient.map((r) => String(r.patient)))].sort();
  const allMain = T.ext_combo.filter((r) => r.eval_set === "main");
  const rng = (k) => { const v = allMain.map((r) => r[k]).filter((x) => x != null); if (!v.length) return "–"; const a = Math.min(...v), b = Math.max(...v); return a === b ? `${a}` : `${a}~${b}`; };
  const rows = MODELS.flatMap(([m, lab]) => HORIZONS.map((H) => {
    const r = combo.find((x) => x.model === m && x.horizon === H), i = iv.find((x) => x.model === m && x.horizon === H);
    const head = `<th scope="row" style="white-space:nowrap"><span class="mdot" style="background:${MODEL_COLOR[m]}"></span>${esc(SHORT[m] || lab)}</th><td class="num" style="white-space:nowrap">${H}분</td>`;
    if (!r) return `<tr>${head}<td colspan="${ev ? 12 : 7}" class="q">공식 결과에 이 조합이 없습니다</td></tr>`;
    const diff = !i || i.diff_auroc == null ? EXT_NA : (i.diff_auroc >= 0 ? "+" : "") + i.diff_auroc.toFixed(3);
    return `<tr>${head}<td class="num">${r.n_pos ?? "–"} / ${r.n_rows ?? "–"}</td><td class="num">${r.n_pat_eval ?? "–"} / ${r.n_patients ?? "–"}</td>` +
      `<td class="num">${extCi(r.macro_auroc, r.macro_lo, r.macro_hi)}</td><td class="num">${extCi(r.auroc, r.auroc_lo, r.auroc_hi)}</td>` +
      `<td class="num">${extNum(r.auprc)}</td><td class="num">${extNum(r.lift, 2)}</td><td class="num">${extNum(r.brier)}</td>` +
      (ev ? `<td class="num">${extNum(r.R30_det_rate)}</td><td class="num">${extNum(r.R30_fa_per_h, 2)}</td><td class="num">${extNum(r.R30_ppv)}</td>` +
        `<td class="num">${i ? extNum(i.int_auroc) : EXT_NA}</td><td class="num">${diff}</td>` : "") + `</tr>`;
  })).join("");
  const pr = T.ext_patient.filter((r) => r.set === pext.set && Number(r.horizon) === pext.h);
  const ptRows = pats.map((p) => {
    const rs = pr.filter((r) => String(r.patient) === p), r0 = rs[0];
    if (!r0) return `<tr><th scope="row">${esc(p)}</th><td colspan="${MODELS.length + 3}" class="q">이 지평 결과 없음</td></tr>`;
    const okp = r0.status === "정상";
    return `<tr><th scope="row">${esc(p)}</th><td>${okp ? "평가 가능" : `<span class="q">${esc(r0.status)}${r0.reason ? `(${esc(r0.reason)})` : ""}</span>`}</td><td class="num">${r0.n_pos ?? "–"}</td><td class="num">${r0.n_neg ?? "–"}</td>` +
      MODELS.map(([m]) => { const r = rs.find((x) => x.model === m); return `<td class="num">${r && r.auroc != null ? r.auroc.toFixed(3) : `<span class="q">${okp ? "산출 안 됨" : "평가 불가"}</span>`}</td>`; }).join("") + `</tr>`;
  }).join("");
  const gl = { model: "모델", set: "특징 집합", horizon: "예측 지평" };
  const gName = (g) => (g.group === "all" ? "60개 조합 전체" : `${gl[g.group] || g.group}: ${g.group === "model" ? modelLabel(g.value) : g.group === "horizon" ? `${g.value}분` : g.value}`);
  const gRows = T.group_means.map((g) => `<tr${g.group === "all" ? ' class="ext-total"' : ""}><th scope="row">${esc(gName(g))}</th><td class="num">${g.n}</td>` +
    `<td class="num">${extNum(g.int_macro_auroc)}</td><td class="num">${extNum(g.ext_macro_auroc)}</td><td class="num">${extNum(g.int_auroc)}</td><td class="num">${extNum(g.ext_auroc)}</td><td class="num">${extNum(g.diff_auroc)}</td></tr>`).join("");
  el.innerHTML = `<section class="panel"><div class="ext-wait"><span class="chip ok">${esc(S.label)}</span><div>` +
    `<p class="v-line">D1NAMO 외부 검증 공식 결과입니다. 외부 검증 작업이 만든 결과 파일 값을 그대로 보입니다.</p>` +
    `<p class="v-sub">결과 폴더 자체 검사 ${S.checks.n_ok}/${S.checks.n} 통과</p>` +
    `<details class="ext-source"><summary>결과 출처와 검증 기록</summary><p>결과 폴더 ${esc(S.folder)}${S.run ? `, 실행 폴더 ${esc(S.run)}` : ""}. 조합 표 sha256 ${esc(S.sha256["ext_combo.csv"].slice(0, 12))}.${S.note ? " " + esc(S.note) : ""}</p></details></div></div></section>` +
    `<section class="panel"><div class="p-head"><h2>평가 조건</h2></div><ul class="legend">` +
    `<li><span>데이터셋</span><b>D1NAMO (학습에 쓰지 않음)</b></li><li><span>대상 환자</span><b>${pats.length}명: ${esc(pats.join(", "))}</b></li>` +
    `<li><span>평가 가능 환자(층 A 주 평가)</span><b>${rng("n_pat_eval")}명. 조합·지평마다 다르며, 양성 창과 음성 창이 모두 있어야 AUROC를 계산합니다</b></li>` +
    `<li><span>평가 창(층 A 주 평가)</span><b>${rng("n_rows")}개, 양성 창 ${rng("n_pos")}개, 사건 ${rng("n_events")}개</b></li>` +
    `<li><span>평가 대상</span><b>층 A가 주 평가, 층 B는 보조 적용</b></li></ul>${EXT_FLOW}</section>` +
    `<section class="panel"><div class="p-head"><h2>조합별 외부 성능</h2><div class="ctl">${extSel("ext-set", "특징 집합", SETS.map((s) => [s, s]), pext.set)}` +
    `${extSel("ext-ev", "평가 대상", [["main", "층 A 주 평가"], ["applyB", "층 B 적용 (보조)"]], pext.ev)}</div></div>` +
    `<p class="hint">행 순서는 결과표와 같은 고정 순서입니다(값으로 정렬하지 않음). 괄호는 95% 구간입니다. '산출 안 됨'은 0이 아니라 계산할 수 없었던 칸입니다(예: 평가 가능 환자 없음).` +
    `${ev ? " 사건 단위는 불응기 R30(주) 기준이고, 내부 값은 PhysioCGM 10명 LOSO 본실험입니다." : " 층 B는 사건 단위·내부 비교를 표시하지 않습니다."}</p>` +
    `<div class="ptools"><button type="button" class="btn-text" id="ext-csv">CSV 저장 (이 집합·평가 대상의 외부 성능)</button><span class="hint ext-scroll-note">표가 화면보다 넓으면 좌우로 이동해 나머지 열을 확인하세요.</span></div>` +
    `<div class="tscroll ext-scroll" role="region" aria-label="조합별 외부 성능 표" tabindex="0"><table class="tbl" id="ext-tab"><thead><tr><th>모델</th><th class="num">지평</th><th class="num">양성 / 평가 창</th><th class="num">평가 가능 / 환자</th>` +
    `<th class="num">환자 평균 AUROC</th><th class="num">통합 AUROC</th><th class="num">AUPRC</th><th class="num">Lift</th><th class="num">Brier</th>` +
    (ev ? `<th class="num">사건 탐지율</th><th class="num">FA/h</th><th class="num">PPV</th><th class="num">내부 통합 AUROC</th><th class="num">외부 - 내부</th>` : "") +
    `</tr></thead><tbody>${rows}</tbody></table></div></section>` +
    `<section class="panel"><div class="p-head"><h2>환자별 AUROC</h2><div class="ctl">${extSel("ext-h", "예측 지평", HORIZONS.map((H) => [H, `${H}분`]), pext.h)}</div></div>` +
    `<p class="hint">${esc(pext.set)}, 층 A 주 평가. 양성 창이나 음성 창이 없는 환자는 AUROC를 계산하지 않습니다(평가 불가).</p>` +
    `<div class="tscroll"><table class="tbl" id="ext-pt"><thead><tr><th>환자</th><th>상태</th><th class="num">양성 창</th><th class="num">음성 창</th>${MODELS.map(([m, lab]) => `<th class="num">${esc(SHORT[m] || lab)}</th>`).join("")}</tr></thead><tbody>${ptRows}</tbody></table></div></section>` +
    `<section class="panel"><div class="p-head"><h2>내부·외부 평균 비교</h2></div><p class="hint">층 A 주 평가. 묶음 안 조합 값의 단순 평균(공식 결과 파일 값)이며 통계 검정이 아닙니다.</p>` +
    `<div class="tscroll ext-scroll" role="region" aria-label="내부·외부 평균 비교 표" tabindex="0"><table class="tbl" id="ext-grp"><thead><tr><th>묶음</th><th class="num">조합</th><th class="num">내부 환자 평균 AUROC</th><th class="num">외부 환자 평균 AUROC</th><th class="num">내부 통합 AUROC</th><th class="num">외부 통합 AUROC</th><th class="num">외부 - 내부(통합)</th></tr></thead><tbody>${gRows}</tbody></table></div></section>` +
    `<section class="panel" id="ext-interpretation"><div class="p-head"><h2>해석상 주의</h2></div><ul class="ext-limits">${extLimits(allMain, pats.length).map((t) => `<li>${esc(t)}</li>`).join("")}</ul></section>`;
  $("ext-set").onchange = (e) => { pext.set = e.target.value; renderExtReady(); };
  $("ext-ev").onchange = (e) => { pext.ev = e.target.value; renderExtReady(); };
  $("ext-h").onchange = (e) => { pext.h = Number(e.target.value); renderExtReady(); };
  $("ext-csv").onclick = () => {
    const head = ["결과 폴더", "평가 대상", "특징 집합", "모델", "예측 지평(분)", "평가 창", "양성 창", "사건", "환자", "평가 가능 환자", "환자 평균 AUROC", "95% 하한", "95% 상한",
      "통합 AUROC", "95% 하한", "95% 상한", "AUPRC", "양성 비율", "Lift", "Brier", "R30 사건 탐지율", "R30 시간당 오경보", "R30 PPV", "내부 통합 AUROC", "외부 - 내부(통합 AUROC)"];
    const out = MODELS.flatMap(([m, lab]) => HORIZONS.map((H) => {
      const r = combo.find((x) => x.model === m && x.horizon === H) || {}, i = iv.find((x) => x.model === m && x.horizon === H) || {};
      return [S.folder, EV_KO[pext.ev], pext.set, lab, H, r.n_rows, r.n_pos, r.n_events, r.n_patients, r.n_pat_eval, r.macro_auroc, r.macro_lo, r.macro_hi, r.auroc, r.auroc_lo, r.auroc_hi,
        r.auprc, r.prevalence, r.lift, r.brier, r.R30_det_rate, r.R30_fa_per_h, r.R30_ppv, ev ? i.int_auroc : null, ev ? i.diff_auroc : null];
    }));
    saveCsv(`gluvi_external_D1NAMO_${pext.set}_${EV_FILE[pext.ev]}.csv`, head, out);
  };
}

// ---------------------------------------------------------------- U4 내보내기(CSV·PNG): 표시 중인 집계 값만, 조건·집계 시점 포함. 원본·checkpoint는 내보내지 않음
function download(name, blobOrUrl) {
  const a = document.createElement("a");
  a.href = typeof blobOrUrl === "string" ? blobOrUrl : URL.createObjectURL(blobOrUrl);
  a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  if (typeof blobOrUrl !== "string") setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
const csvCell = (v) => (v == null || (typeof v === "number" && !Number.isFinite(v)) ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
const LAST_CSV = {};   // 점검용: 마지막으로 만든 CSV 내용(?audit=csv에서는 내려받지 않고 점검 출력에만 담음)
function saveCsv(name, header, rows) {
  LAST_CSV[name] = [header, ...rows];
  if (AUDIT === "csv") return;
  const txt = "\ufeff" + [header, ...rows].map((r) => r.map(csvCell).join(",")).join("\r\n");   // BOM: 엑셀에서 한글이 깨지지 않게
  download(name, new Blob([txt], { type: "text/csv;charset=utf-8" }));
}
const stamp = (t) => String(t || "").replace(/[-: ]/g, "").slice(0, 12);
const EV_FILE = { main: "layerA", applyB: "layerB" };
// 60조합 표: 연구 집계 값 그대로(미완료는 상태만). 지표 열은 화면의 모든 지표
function csvGrid() {
  const D = pst.data; if (!D) return;
  const ev = pst.ev, r = pst.r;
  const head = ["집계 시점", "평가 대상", "불응기(분)", "모델", "특징 집합", "예측 지평(분)", "상태", "완료 폴드", "환자 평균 AUROC", "환자 평균 AUROC 95% 하한", "환자 평균 AUROC 95% 상한",
    "통합 AUROC", "통합 AUROC 95% 하한", "통합 AUROC 95% 상한", "통합 AUPRC(AP)", "환자 평균 AUPRC", "양성 비율", "양성 비율 대비 향상도", "특이도(폴드별 임계값)",
    "양성 창", "음성 창", "평가 사건", "탐지 사건", "사건 탐지율", "오경보", "시간당 오경보", "경보 PPV", "선행 시간 중앙값(분)", "선행 시간 Q1", "선행 시간 Q3", "checkpoint 출처"];
  const rows = [];
  for (const [m, lab] of MODELS) for (const s of SETS) for (const H of HORIZONS) {
    const g = cellOf(s, m, H);
    const v = g && g.complete ? g.values[ev] : null;
    const base = [D.time, EV_KO[ev], r, lab, s, H, g ? g.status_label : "학습 미완료", g ? `${g.n_done}/${g.n_folds}` : ""];
    if (!v) { rows.push(base); continue; }
    const e = (k) => v[`ev_R${r}_${k}`];
    const L = (v.lead || []).find((x) => x.refract === r && x.events_match);
    rows.push(base.concat([v.macro_auroc, v.macro_auroc_lo, v.macro_auroc_hi, v.auroc, v.auroc_lo, v.auroc_hi, v.auprc, v.macro_auprc, v.prevalence, v.lift, v.test_spec,
      v.n_pos, v.n_neg, e("events"), e("detected"), e("det_rate"), e("false_alarm"), e("fa_per_h"), e("ppv"), L && L.lead_median, L && L.lead_q1, L && L.lead_q3,
      (g.sources || []).join(" ")]));
  }
  saveCsv(`gluvi_performance_60combos_${EV_FILE[ev]}_R${r}_${stamp(D.time)}.csv`, head, rows);
}
// 같은 조건 모델 비교표(통합 기준, 폴드별 기존 임계값)
function csvCls() {
  const J = pst.curves, D = pst.data; if (!J || !D) return;
  const head = ["집계 시점", "평가 대상", "특징 집합", "예측 지평(분)", "집계 기준", "모델", "상태", "완료 폴드", "통합 AUROC", "통합 AUPRC(AP)", "양성 비율", "Accuracy", "Precision",
    "Recall", "Specificity", "F1", "TP", "FP", "FN", "TN", "임계값 규칙"];
  const rows = J.models.map((m) => {
    const base = [D.time, EV_KO[J.eval_set], J.set, J.horizon, "통합(Pooled), 5분 창 단위", modelLabel(m.model), m.status_label, `${m.n_done}/${m.n_folds}`];
    if (!m.complete || m.confusion == null) return base;
    const c = m.confusion;
    return base.concat([m.auroc, m.auprc, m.prevalence, m.accuracy, m.precision, m.recall, m.specificity, m.f1, c.tp, c.fp, c.fn, c.tn,
      "폴드별 기존 임계값(학습 환자 내부 교차검증 음성 점수 90% 분위수), 재최적화 없음"]);
  });
  saveCsv(`gluvi_model_compare_${J.set}_H${J.horizon}_${EV_FILE[J.eval_set]}_${stamp(D.time)}.csv`, head, rows);
}
// 그래프별 내보내기 제목: 지금 보이는 조건
function plotMeta(id) {
  const base = `${st.patient || ""} 시연 환자, ${st.set}, ${modelLabel(st.model)}`;
  const P = pst.data ? `집계 ${pst.data.time}, ${EV_KO[pst.ev]}` : "";
  return ({
    "ts-plot": ["예측 점수 시간축 (창별 독립 예측)", `${base}, 고른 예측 시점 ${st.grid ? iso(tEnd(st.grid[st.wi])) : ""}`],
    "pt-quality": ["5분 창 품질 판정", `${st.patient || ""} 시연 환자`],
    "s-strip": ["5분 ECG(전처리)와 R피크", `${sst.cur ? sst.cur.name : ""}, ${sst.data ? iso(sst.data.t_start_ns) + " ~ " + iso(sst.data.t_end_ns) : ""}`],
    "d-ecg": ["직전 5분 ECG(전처리)와 R피크", `${st.patient || ""}, 보는 구간 ${$("d-ecg")._z && $("d-ecg")._z.cur ? $("d-ecg")._z.label(...$("d-ecg")._z.cur) : ""}, 예측 기준 ${st.grid ? iso(tEnd(st.grid[st.wi])) : ""}`],
    "s-detail": ["구간 상세: 원본·전처리 ECG와 R피크", `${sst.cur ? sst.cur.name : ""}, ${$("s-detail-h").textContent.replace("구간 상세: ", "")}`],
    "s-psd": ["주파수 영역 파워 스펙트럼(PSD)", `${sst.data ? iso(sst.data.t_start_ns) + " ~ " + iso(sst.data.t_end_ns) : ""}`],
    "s-poin": ["Poincaré plot", `${sst.data ? iso(sst.data.t_start_ns) + " ~ " + iso(sst.data.t_end_ns) : ""}`],
    "s-rr": ["RR 간격", `${sst.data ? iso(sst.data.t_start_ns) + " ~ " + iso(sst.data.t_end_ns) : ""}`],
    "v-plot": ["경보와 실제 혈당 (사후 검증)", `${base}, ${vst.h}분 지평, 불응기 ${vst.r}분`],
    "p-roc": ["ROC 곡선 (통합, 5분 창 단위)", `${pst.sel.set}, ${pst.sel.horizon}분 지평, ${P}`],
    "p-prc": ["Precision-Recall 곡선 (통합, 5분 창 단위)", `${pst.sel.set}, ${pst.sel.horizon}분 지평, ${P}`],
    "p-byh": [`예측 지평별 ${$("p-metric").selectedOptions[0].textContent}`, `특징 집합 ${pst.sel.set}, ${P}, 불응기 ${pst.r}분`],
    "p-bys": [`특징 집합별 ${$("p-metric").selectedOptions[0].textContent}`, `${pst.sel.horizon}분 지평, ${P}, 불응기 ${pst.r}분`],
    "p-pts": ["환자별 AUROC", `${modelLabel(pst.sel.model)}, ${pst.sel.set}, ${pst.sel.horizon}분, ${P}`],
  })[id] || [id, base];
}
async function savePng(el) {
  if (!el.data || !el._fullLayout) return;
  const [title, sub] = plotMeta(el.id);
  const lay = JSON.parse(JSON.stringify(el.layout));
  const w = Math.max(640, el.clientWidth), h = (el.clientHeight || 300) + 70;
  lay.title = { text: `<b>${esc(title)}</b><br><span style="font-size:11px">${esc(sub)}. GLUVI 연구용 후향 분석, 점수는 확률이 아님</span>`, x: 0.01, xanchor: "left", y: 0.98, yanchor: "top", font: { size: 14 } };
  lay.margin = Object.assign({}, lay.margin || {}, { t: ((lay.margin && lay.margin.t) || 8) + 64 });
  lay.width = w; lay.height = h;
  const url = await Plotly.toImage({ data: el.data, layout: lay }, { format: "png", width: w, height: h, scale: 2 });
  download(`gluvi_${el.id}_${stamp(new Date().toISOString())}.png`, url);
}
// ---------------------------------------------------------------- 그래프 조작(2026-11-30 5차)
// 대상 = 대시보드 ECG, ECG·HRV 분석 메뉴의 5분 띠·구간 상세·RR·PSD·Poincaré. 검증·성능 메뉴는 기존 '원래 범위·PNG' 도구 그대로.
// 조작은 보이는 범위만 바꾼다. 데이터·R-peak·품질·HRV·추론 요청을 다시 계산하지 않고, 예측 기준 시각(st.wi)·URL도 바꾸지 않는다.
// 휠 규칙: Ctrl+휠 = 확대·축소(그래프 위에서만 브라우저 확대 대신 동작), Shift+휠 = 좌우 이동, 그냥 휠 = 페이지 스크롤(가로채지 않음).
// 범위 제한: 시간축은 ECG 입력 구간 [0, 300초](5분 띠만 앞 문맥 포함) 밖으로 나가지 않는다(축 minallowed·maxallowed + 직접 보정).
const SPANS = [[300, "5분"], [60, "60초"], [30, "30초"], [10, "10초"], [5, "5초"]];
// 시간축 연동은 기본 꺼짐: 켜 두면 RR 그래프가 처음부터 10초로 좁아져 RR이 몇 개만 보인다(5차 캡처 확인). 위치는 5분 띠·RR의 틸 상자로 늘 보인다
const zv = { dash: [0, 300], ecg: [0, 10], link: false, syncing: false };
const ZHELP = "Ctrl+휠: 확대·축소 / Shift+휠: 좌우 이동 / 그냥 휠: 페이지 스크롤 / 드래그: 고른 방식(이동 또는 상자 확대) / 축 눈금을 끌면 그 축만 확대·이동 / 두 번 클릭: 원래 범위";
// 도구 줄 HTML. o.spans = 빠른 구간 선택·좌우 이동 표시, o.yfit = 'Y 자동', o.link = 시간축 연동 스위치
function zBarHtml(id, o) {
  const b = (act, txt, tip, extra) => `<button type="button" class="zb" data-z="${act}" title="${esc(tip)}"${extra || ""}>${txt}</button>`;
  return `<div class="zbar" data-for="${id}" role="toolbar" aria-label="그래프 조작" title="${esc(ZHELP)}">` +
    (o.spans ? `<div class="zseg" role="group" aria-label="보는 구간 길이">${SPANS.map(([s, t]) => `<button type="button" data-span="${s}" aria-pressed="false">${t}</button>`).join("")}</div>` +
      `<span class="znav">${b("prev", "&#8249;", "이전 구간", ' aria-label="이전 구간"')}<span class="zrange" aria-live="polite"></span>${b("next", "&#8250;", "다음 구간", ' aria-label="다음 구간"')}</span>` : "") +
    `<span class="ztools"><span class="zmode" role="group" aria-label="드래그 방식"><span class="zl">드래그</span>` +
      `<button type="button" data-mode="pan" aria-pressed="false" title="그래프를 끌어 좌우·위아래로 이동">이동</button><button type="button" data-mode="zoom" aria-pressed="false" title="끌어서 만든 상자 범위로 확대">상자 확대</button></span>` +
    b("in", "+", "가운데를 기준으로 2배 확대", ' aria-label="확대"') + b("out", "&minus;", "가운데를 기준으로 2배 축소", ' aria-label="축소"') +
    b("reset", "원래 범위", "처음 보기로 되돌립니다(두 번 클릭과 같음)") +
    (o.yfit ? b("yfit", "Y 자동", "지금 보이는 구간의 값에 맞춰 세로 범위를 조정") : "") +
    (o.link ? `<label class="zlink" title="켜면 구간 상세와 RR 그래프의 시간 범위를 함께 움직입니다. 꺼도 5분 띠와 RR 그래프의 틸 상자가 구간 상세 위치를 보여 줍니다(PSD·Poincaré는 시간축이 아니라 제외)"><input type="checkbox" data-z="link"> 시간축 연동</label>` : "") +
    b("full", "확장", "그래프를 화면 가득 크게 봅니다(Esc로 닫기)") + b("png", "PNG", "지금 보이는 범위를 PNG로 저장") +
    `<span class="zkeys">Ctrl+휠 확대, Shift+휠 이동</span></span></div>`;
}
// el에 조작 설정을 붙인다. cfg: {bounds:[lo,hi], def:[lo,hi], toX, fromX, minSpan, yfit, wheel:'x'|'xy', spans, mode, custom(lo,hi), onRange(lo,hi)}
const ID = (v) => v;
function zSetup(el, cfg) {
  el._z = Object.assign({ toX: ID, fromX: (v) => Number(v), wheel: "x", mode: "zoom" }, cfg);
  zBind(el);
  if (!el.dataset.zdom) {   // DOM 이벤트는 요소가 그대로라 한 번만
    el.addEventListener("wheel", zWheel, { passive: false });
    el.addEventListener("dblclick", () => zReset(el));
    el.dataset.zdom = "1";
  }
  zUi(el);
}
// Plotly 범위 변경 이벤트 연결. 아직 한 번도 그리지 않은 요소(el.on 없음)는 그린 뒤 다시 부른다.
// purge 뒤 다시 그리면 Plotly 이벤트가 지워지므로 그릴 때마다 붙인다(중복 방지로 이전 것을 먼저 뗌)
function zBind(el) {
  if (!el.on) return;
  if (el._zh && el.removeListener) el.removeListener("plotly_relayout", el._zh);
  el._zh = () => zSync(el);
  el.on("plotly_relayout", el._zh);
}
// 축 범위(문자열 시각 또는 숫자) -> 초
function zRange(el) {
  const z = el._z, r = el._fullLayout.xaxis.range;
  return [z.fromX(r[0]), z.fromX(r[1])];
}
function zClamp(z, lo, hi) {
  const [b0, b1] = z.bounds, full = b1 - b0;
  const s = Math.min(Math.max(hi - lo, z.minSpan || full / 2000), full);
  let a = (lo + hi) / 2 - s / 2;
  a = Math.min(Math.max(a, b0), b1 - s);
  return [a, a + s];
}
// 보이는 x 구간의 y 값으로 세로 범위(여백 8%). 축마다 따로. 축 밖 값을 끝에 두는 표시용 점도 실제 그린 값 기준
function zYUpdate(el, lo, hi, data) {
  const z = el._z, X0 = z.toX(lo), X1 = z.toX(hi), acc = {};
  (data || el.data || []).forEach((t) => {
    if (t.zskip || !t.y || t.mode === "text") return;
    const ax = t.yaxis && t.yaxis !== "y" ? `yaxis${t.yaxis.slice(1)}` : "yaxis";
    const a = acc[ax] || (acc[ax] = [Infinity, -Infinity]);
    for (let i = 0; i < t.x.length; i++) {
      const x = t.x[i];
      if (x < X0 || x > X1) continue;
      const y = t.y[i];
      if (y == null || !isFinite(y)) continue;
      if (y < a[0]) a[0] = y;
      if (y > a[1]) a[1] = y;
    }
  });
  const upd = {};
  Object.entries(acc).forEach(([ax, [a, b]]) => {
    if (!isFinite(a)) return;
    const p = (b - a) * 0.08 || Math.abs(a) * 0.1 || 1;
    upd[`${ax}.range`] = [a - p, b + p];
  });
  return upd;
}
// 보이는 범위를 [lo, hi]초로. fitY = 세로 범위도 맞춤(빠른 구간·좌우 이동 때)
function zSetX(el, lo, hi, fitY) {
  const z = el._z;
  if (z && z.custom) { [lo, hi] = zClamp(z, lo, hi); z.custom(lo, hi); zAfter(el, lo, hi); return Promise.resolve(); }   // 구간 상세: 보이는 구간만 잘라 다시 그림(첫 그림 포함)
  if (!z || !el._fullLayout) return Promise.resolve();
  [lo, hi] = zClamp(z, lo, hi);
  const upd = { "xaxis.range": [z.toX(lo), z.toX(hi)], "xaxis.autorange": false };
  if (fitY && z.yfit) Object.assign(upd, zYUpdate(el, lo, hi));
  return Plotly.relayout(el, upd);
}
// Plotly가 범위를 바꾼 뒤(드래그·축 끌기·relayout): 범위 밖이면 되돌리고, 상태·연동·도구 줄을 갱신
function zSync(el) {
  const z = el._z;
  if (!z || !el._fullLayout || !el._fullLayout.xaxis) return;
  const [lo, hi] = zRange(el);
  const [cl, ch] = zClamp(z, lo, hi), tol = (z.bounds[1] - z.bounds[0]) * 1e-6;
  if (Math.abs(cl - lo) > tol || Math.abs(ch - hi) > tol) { zSetX(el, cl, ch, false); return; }
  zAfter(el, lo, hi);
}
function zAfter(el, lo, hi) {
  const z = el._z;
  z.cur = [lo, hi];
  if (z.onRange) z.onRange(lo, hi);
  zUi(el);
}
function zUi(el) {
  const z = el._z, bar = document.querySelector(`.zbar[data-for="${el.id}"]`);
  if (!z || !bar) return;
  const cur = z.cur || z.def || z.bounds, s = cur[1] - cur[0];
  bar.querySelectorAll("[data-span]").forEach((b) => b.setAttribute("aria-pressed", Math.abs(Number(b.dataset.span) - s) < 1e-3 ? "true" : "false"));
  const mode = (el._fullLayout && el._fullLayout.dragmode) || z.mode;
  bar.querySelectorAll("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.mode === mode ? "true" : "false"));
  const rg = bar.querySelector(".zrange");
  if (rg && z.label) rg.textContent = z.label(cur[0], cur[1]);
  const pv = bar.querySelector('[data-z="prev"]'), nx = bar.querySelector('[data-z="next"]');
  if (pv) pv.disabled = cur[0] <= z.bounds[0] + 1e-6;
  if (nx) nx.disabled = cur[1] >= z.bounds[1] - 1e-6;
  const mini = document.querySelector(`.zmini[data-for="${el.id}"] .zwin`);
  if (mini) {
    const full = z.bounds[1] - z.bounds[0];
    mini.style.left = `${((cur[0] - z.bounds[0]) / full) * 100}%`;
    mini.style.width = `${Math.max((s / full) * 100, 0.6)}%`;
  }
}
function zReset(el) {
  const z = el._z;
  if (!z) return;
  if (z.custom) { zSetX(el, z.def[0], z.def[1], true); return; }
  const init = Object.assign({}, el._u4init || {});
  if (z.def) { init["xaxis.range"] = [z.toX(z.def[0]), z.toX(z.def[1])]; init["xaxis.autorange"] = false; }
  Plotly.relayout(el, init);
}
// 휠: Ctrl/Shift가 없으면 아무것도 하지 않아 페이지가 스크롤된다. 연속 휠은 화면 갱신 한 번에 모아 적용
function zWheel(e) {
  const el = e.currentTarget, z = el._z;
  if (!z || !el._fullLayout || !(e.ctrlKey || e.shiftKey)) return;
  e.preventDefault();
  const d = e.deltaY || e.deltaX;   // Shift+휠은 브라우저가 가로 휠(deltaX)로 바꿔 보내기도 한다
  if (!d) return;
  const fl = el._fullLayout, box = el.getBoundingClientRect(), sz = fl._size;
  const fx = Math.min(1, Math.max(0, (e.clientX - box.left - sz.l) / sz.w));
  const [lo, hi] = el._zPend || zRange(el), s = hi - lo;
  let next;
  if (!e.ctrlKey) { const step = Math.sign(d) * s * 0.2; next = [lo + step, hi + step]; }
  else { const f = d > 0 ? 1.25 : 0.8, c = lo + s * fx; next = [c - s * f * fx, c + s * f * (1 - fx)]; }
  el._zPend = zClamp(z, next[0], next[1]);
  if (e.ctrlKey && z.wheel === "xy") {   // Poincaré: 가로·세로를 같은 비율로
    const fy = Math.min(1, Math.max(0, 1 - (e.clientY - box.top - sz.t) / sz.h)), yr = el._zPendY || fl.yaxis.range.slice(), ys = yr[1] - yr[0];
    const f = d > 0 ? 1.25 : 0.8, c = yr[0] + ys * fy;
    el._zPendY = [c - ys * f * fy, c + ys * f * (1 - fy)];
  }
  if (el._zRaf) return;
  // 화면 갱신 주기(약 16 ms)마다 한 번 적용. requestAnimationFrame은 백그라운드·headless에서 멈출 수 있어 타이머를 쓴다
  el._zRaf = setTimeout(() => {
    const [a, b] = el._zPend, y = el._zPendY;
    el._zRaf = el._zPend = el._zPendY = null;
    if (y && !z.custom) Plotly.relayout(el, { "xaxis.range": [z.toX(a), z.toX(b)], "xaxis.autorange": false, "yaxis.range": y, "yaxis.autorange": false });
    else zSetX(el, a, b, false);
  }, 16);
}
// 확장 보기: 그래프가 든 카드를 화면 가득(고정 위치) 띄운다. Fullscreen API 대신 같은 페이지 안 겹침 표시(창 전환·권한 없음)
function zFull(el, on) {
  const card = el.closest(".cv") || el.closest(".panel");
  if (!card) return;
  const open = on === undefined ? !card.classList.contains("zfull") : on;
  card.classList.toggle("zfull", open);
  document.body.classList.toggle("zfull-on", !!document.querySelector(".zfull"));
  const btn = document.querySelector(`.zbar[data-for="${el.id}"] [data-z="full"]`);
  if (btn) btn.textContent = open ? "닫기" : "확장";
  if (open) { el._zH0 = el._zH0 || el._fullLayout.height; el._zStyleH = el.style.height; }
  const h = open ? Math.max(320, window.innerHeight - 190) : el._zH0;
  el.style.height = open ? `${h}px` : el._zStyleH;
  // 확장 때는 카드 폭을 직접 넣는다(Plots.resize만으로는 폭이 이전 카드 폭에 머묾, 5차 측정 1051 px vs 용기 1323 px).
  // 닫을 때 width를 지워(null) 다시 자동 폭으로 돌린다
  Plotly.relayout(el, open ? { height: h, width: el.clientWidth } : { height: h, width: null }).then(() => { if (!open) Plotly.Plots.resize(el); });
  if (!open) { el._zH0 = null; }
}
function addZoomTools() {
  [["d-ecg", { spans: true, yfit: true }], ["s-strip", { yfit: true }], ["s-detail", { spans: true, yfit: true, link: true }], ["s-rr", { yfit: true }],
    ["s-psd", { yfit: true }], ["s-poin", {}]].forEach(([id, o]) => {
    const el = $(id);
    if (!el || document.querySelector(`.zbar[data-for="${id}"]`)) return;
    el.insertAdjacentHTML("beforebegin", zBarHtml(id, o));
    if (o.spans) el.insertAdjacentHTML("afterend", `<div class="zmini" data-for="${id}" title="5분 전체에서 지금 보는 구간(틸). 누르면 그 위치로 이동"><span class="zwin"></span></div>`);
  });
  document.addEventListener("click", (e) => {
    if (!(e.target instanceof Element)) return;   // 문서·글자 노드에서 온 클릭은 무시
    const bar = e.target.closest(".zbar"), mini = e.target.closest(".zmini");
    const el = $((bar || mini || {}).dataset ? (bar || mini).dataset.for : "");
    if (!el || !el._z || !el._fullLayout) return;
    const z = el._z, [lo, hi] = z.cur || zRange(el), s = hi - lo;
    if (mini) {
      const r = mini.getBoundingClientRect(), c = z.bounds[0] + ((e.clientX - r.left) / r.width) * (z.bounds[1] - z.bounds[0]);
      zSetX(el, c - s / 2, c + s / 2, true); return;
    }
    const sp = e.target.closest("[data-span]"), md = e.target.closest("[data-mode]"), b = e.target.closest("[data-z]");
    if (sp) {   // 같은 가운데를 두고 길이만 바꾼다(5분은 전체)
      const n = Number(sp.dataset.span), c = (lo + hi) / 2;
      zSetX(el, n >= z.bounds[1] - z.bounds[0] ? z.bounds[0] : c - n / 2, n >= z.bounds[1] - z.bounds[0] ? z.bounds[1] : c + n / 2, true); return;
    }
    if (md) { z.mode = md.dataset.mode; Plotly.relayout(el, { dragmode: md.dataset.mode }).then(() => zUi(el)); return; }
    if (!b || b.tagName === "INPUT") return;
    const act = b.dataset.z;
    if (act === "prev") zSetX(el, lo - s, hi - s, true);
    else if (act === "next") zSetX(el, lo + s, hi + s, true);
    else if (act === "in" || act === "out") {
      const f = act === "in" ? 0.5 : 2, c = (lo + hi) / 2;
      if (z.wheel === "xy" && !z.custom) {
        const yr = el._fullLayout.yaxis.range, yc = (yr[0] + yr[1]) / 2, ys = (yr[1] - yr[0]) * f;
        const [a, c2] = zClamp(z, c - s * f / 2, c + s * f / 2);
        Plotly.relayout(el, { "xaxis.range": [a, c2], "yaxis.range": [yc - ys / 2, yc + ys / 2], "yaxis.autorange": false });
      } else zSetX(el, c - s * f / 2, c + s * f / 2, false);
    } else if (act === "reset") zReset(el);
    else if (act === "yfit") Plotly.relayout(el, zYUpdate(el, lo, hi));
    else if (act === "full") zFull(el);
    else if (act === "png") savePng(el).catch(() => {});
  });
  document.addEventListener("change", (e) => {
    if (e.target.matches('.zbar [data-z="link"]')) { zv.link = e.target.checked; if (zv.link && $("s-detail")._z) { const [a, b] = $("s-detail")._z.cur || zv.ecg; zLinkFrom("s-detail", a, b); } }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") document.querySelectorAll(".zfull .plot").forEach((p) => zFull(p, false));
  });
}
// 시간축 연동(ECG·HRV 메뉴): 구간 상세·RR 중 하나가 움직이면 다른 쪽과 5분 띠의 표시 상자를 같은 범위로. PSD·Poincaré는 대상 아님
function zLinkFrom(src, lo, hi) {
  ["s-strip", "s-rr"].forEach((id) => {   // 구간 상세에서 보는 범위 상자(연동과 상관없이 늘 갱신)
    const g = $(id);
    if (src === "s-detail" && g && g._fullLayout && g._zWin != null) Plotly.relayout(g, { [`shapes[${g._zWin}].x0`]: lo, [`shapes[${g._zWin}].x1`]: hi });
  });
  if (!zv.link || zv.syncing) return;
  zv.syncing = true;
  const tgt = src === "s-detail" ? "s-rr" : "s-detail", el = $(tgt);
  const done = () => { zv.syncing = false; };
  if (el && el._z && el._fullLayout) {
    const [a, b] = el._z.cur || zRange(el);
    if (Math.abs(a - lo) > 1e-6 || Math.abs(b - hi) > 1e-6) { Promise.resolve(zSetX(el, lo, hi, tgt === "s-detail")).then(done, done); return; }
  }
  done();
}
// ECG 파형 선 굵기·R-peak 크기: 보는 구간이 짧을수록 굵게(5분 0.8 px·5 px -> 10초 이하 1.6 px·9 px). 값은 그대로, 표시만
const ecgTier = (s) => (s > 60 ? 0 : s > 15 ? 1 : 2);
const ECG_LW = [0.8, 1.2, 1.6], ECG_MK = [5, 7, 9];
function ecgRestyle(el, s) {
  const t = ecgTier(s);
  if (el._zTier === t) return;
  el._zTier = t;
  const iLine = [], iPk = [];
  (el.data || []).forEach((d, i) => (d.mode === "markers" ? iPk : iLine).push(i));
  if (iLine.length) Plotly.restyle(el, { "line.width": ECG_LW[t] }, iLine);
  if (iPk.length) Plotly.restyle(el, { "marker.size": ECG_MK[t] }, iPk);
}
// 시각 문자열 <-> 창 시작 기준 초(대시보드 날짜 축). Plotly가 돌려주는 범위 문자열은 밀리초 아래 자리가 붙을 수 있어 3자리로 자른다
function dateToSec(v, x0ms) {
  if (typeof v === "number") return (v - x0ms) / 1000;
  let s = String(v).replace(" ", "T");
  if (s.length === 10) s += "T00:00";
  s = s.replace(/(\.\d{3})\d+/, "$1");
  return (Date.parse(s + "Z") - x0ms) / 1000;
}

// 그래프 도구 줄: 확대 상태에서 원래 범위로, PNG 저장. 확대는 드래그, 두 번 클릭(터치는 두 번 탭)도 원래 범위
// 대시보드 ECG·ECG·HRV 분석 그래프는 위 zbar 도구 줄을 쓴다(2026-11-30 5차)
const TOOL_PLOTS = ["ts-plot", "pt-quality", "v-one-plot", "v-plot", "p-roc", "p-prc", "p-byh", "p-byh2", "p-bys", "p-ptdiff", "p-pts", "p-null"];
function addPlotTools() {
  TOOL_PLOTS.forEach((id) => {
    const el = $(id);
    if (!el || el.previousElementSibling && el.previousElementSibling.classList.contains("ptools")) return;
    el.insertAdjacentHTML("beforebegin", `<div class="ptools" data-for="${id}" title="그래프를 드래그하면 확대, 두 번 클릭하면 원래 범위">` +
      `<button type="button" class="btn-text" data-act="reset" title="드래그로 확대한 그래프를 원래 범위로 되돌립니다. 그래프를 두 번 클릭해도 됩니다.">원래 범위</button><button type="button" class="btn-text" data-act="png">PNG 저장</button></div>`);
  });
  document.addEventListener("click", (e) => {
    if (!(e.target instanceof Element)) return;
    const b = e.target.closest(".ptools [data-act]");
    if (!b) return;
    const el = $(b.closest(".ptools").dataset.for);
    if (!el || !el._fullLayout) return;
    if (b.dataset.act === "reset" && el._u4init) Plotly.relayout(el, el._u4init);
    if (b.dataset.act === "png") savePng(el).catch(() => {});
  });
}
// 그릴 때 준 축 범위를 기억해 '원래 범위'로 되돌린다(범위를 안 준 축은 자동 범위)
const plotlyReact = Plotly.react.bind(Plotly);
Plotly.react = function (gd, data, layout, cfg) {
  const el = typeof gd === "string" ? $(gd) : gd;
  const init = {};
  Object.keys(layout || {}).filter((k) => /^[xy]axis\d*$/.test(k)).forEach((k) => {
    const r = layout[k] && layout[k].range;
    if (r) { init[`${k}.range`] = r.slice(); init[`${k}.autorange`] = false; } else init[`${k}.autorange`] = true;
  });
  if (el) el._u4init = init;
  return plotlyReact(gd, data, layout, cfg);
};
// 점검(race): 앞선 요청을 일부러 늦게 돌려 '늦게 온 응답이 최신 선택을 덮는지'를 실제 브라우저에서 확인(주소 ?audit=race에서만)
function auditDelay(path) {
  const slow = /set=M1/.test(path) || /h=45/.test(path) && /verify/.test(path);
  return new Promise((r) => setTimeout(r, slow ? 2500 : 30));
}
// 점검 전용(?audit=nav): 대시보드에서 시각·집합을 바꾸고 예측 실행 -> 사이드 메뉴로 ECG·검증·성능·대시보드를 차례로 눌러
// 각 화면이 같은 조건(시각·집합·모델)으로 그려졌는지 기록한다(실제 클릭 이벤트 경로)
async function auditNav() {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const go = async (pg, ms) => { document.querySelector(`.side nav a[data-page="${pg}"]`).click(); await wait(ms); };
  const log = [];
  const t0 = 1656428700000000000;   // 06-28 15:05 층 A 창
  const i = st.grid.findIndex((g) => tEnd(g) === t0);
  $("sel-set").value = "M1"; $("sel-set").dispatchEvent(new Event("change")); await wait(1500);
  setWindow(i, true); await wait(3000);
  const snap = (k) => log.push({ step: k, hash: location.hash.slice(0, 120), wiT: tEnd(st.grid[st.wi]), set: st.set, model: st.model, run: st.dash.run,
    dash: $("page-dashboard").dataset.rendered, ecg: $("page-ecg").dataset.rendered || null, ecgT: sst.cur ? sst.cur.t || null : null,
    verify: $("page-verify").dataset.rendered || null, one: $("page-verify").dataset.one || null, summary: $("d-brief").dataset.summary || null, loads: LOADS });
  snap("dashboard 15:05 M1 run");
  await go("ecg", 5000); snap("-> ecg");
  await go("verify", 4000); snap("-> verify");
  await go("performance", 3000); snap("-> performance");
  await go("dashboard", 2500); snap("-> dashboard");
  st.navLog = log;
}
// 점검 전용(?audit=zoom): 그래프 조작을 실제 이벤트·버튼으로 해 보고 범위·표본 수·R-peak 위치·예측 결과 불변을 기록
async function auditZoom() {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const L = [], rng = (el) => (el._z && el._z.cur ? el._z.cur.map((v) => Math.round(v * 1000) / 1000) : null);
  const click = (id, sel) => { document.querySelector(`.zbar[data-for="${id}"] ${sel}`).click(); };
  const wheel = (el, o) => { const r = el.getBoundingClientRect(), ev = new WheelEvent("wheel", Object.assign({ clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, bubbles: true, cancelable: true }, o)); el.dispatchEvent(ev); return ev.defaultPrevented; };
  // 보이는 범위 안 신호 점 수와 R-peak(그린 위치·값 vs API의 피크 표본 번호로 계산한 위치·값)
  const visible = (el, D) => {
    const [lo, hi] = el._z.cur, z = el._z, X0 = z.toX(lo), X1 = z.toX(hi);
    const sig = el.data[0], pk = el.data[1];
    const nSig = sig.x.filter((x) => x >= X0 && x <= X1).length;
    const drawn = pk.x.filter((x) => x >= X0 && x <= X1);
    const ts = D.signal.t_s, ids = D.peaks.filter((i) => ts[i] >= 0 && z.toX(ts[i]) >= X0 && z.toX(ts[i]) <= X1);
    const want = ids.map((i) => z.toX(ts[i]));
    const vals = pk.x.map((x, k) => [x, pk.y[k]]).filter(([x]) => x >= X0 && x <= X1).map(([, v]) => v);
    return { nSig, expect: Math.round((hi - lo) * D.fs), peaksDrawn: drawn.length, peaksApi: want.length, peaksSameTime: JSON.stringify(drawn) === JSON.stringify(want),
      peaksSameValue: JSON.stringify(vals) === JSON.stringify(ids.map((i) => D.signal.clean[i])) };
  };
  const sumCalls = (re) => Object.entries(API_LOG).filter(([k]) => re.test(k)).reduce((a, [, v]) => a + v, 0);
  const pred = () => ({ key: $("d-brief").dataset.summary, msg: $("sig-msg").textContent, cells: [...document.querySelectorAll("#cmp td.cell")].map((td) => td.dataset.state + (td.textContent || "").replace(/\s+/g, "")).join("|"),
    wi: st.wi, hash: location.hash, predictCalls: sumCalls(/infer\/predict/), rawCalls: sumCalls(/infer\/raw\?/) });
  const el = $("d-ecg"), w = st.grid[st.wi], D = await loadRaw(w);
  const before = pred();
  L.push(["init", rng(el), el._fullLayout.dragmode, el.data[0].line.width, el.data[0].x.length]);
  click("d-ecg", '[data-span="10"]'); await wait(800); L.push(["span10", rng(el), el.data[0].line.width, el.data[1].marker.size, visible(el, D)]);
  click("d-ecg", '[data-z="next"]'); await wait(800); L.push(["next", rng(el)]);
  click("d-ecg", '[data-z="prev"]'); await wait(500); click("d-ecg", '[data-z="prev"]'); await wait(800);
  L.push(["prev x2 (0에서 멈춤)", rng(el), document.querySelector('.zbar[data-for="d-ecg"] [data-z="prev"]').disabled]);
  click("d-ecg", '[data-span="5"]'); await wait(800); L.push(["span5", rng(el), visible(el, D)]);
  const pPlain = wheel(el, { deltaY: 100 }); await wait(400); L.push(["그냥 휠(가로채지 않음)", pPlain, rng(el)]);
  const pCtrl = wheel(el, { deltaY: 100, ctrlKey: true }); await wait(600); L.push(["ctrl+휠 축소", pCtrl, rng(el)]);
  wheel(el, { deltaY: -100, ctrlKey: true }); await wait(600); L.push(["ctrl+휠 확대", rng(el)]);
  const pShift = wheel(el, { deltaX: 100, shiftKey: true }); await wait(600); L.push(["shift+휠(deltaX) 이동", pShift, rng(el)]);
  for (let k = 0; k < 30; k++) { wheel(el, { deltaY: 100, ctrlKey: true }); await wait(40); }
  await wait(800); L.push(["ctrl+휠 30번 축소(5분에서 멈춤)", rng(el)]);
  click("d-ecg", '[data-span="30"]'); await wait(600);
  await Plotly.relayout(el, { "xaxis.range": [el._z.toX(-20), el._z.toX(5)] }); await wait(800); L.push(["입력 구간 앞으로 끌기(보정)", rng(el)]);
  click("d-ecg", '[data-mode="zoom"]'); await wait(500); L.push(["드래그 방식 상자 확대", el._fullLayout.dragmode]);
  click("d-ecg", '[data-mode="pan"]'); await wait(500); L.push(["드래그 방식 이동", el._fullLayout.dragmode]);
  click("d-ecg", '[data-z="in"]'); await wait(600); L.push(["+", rng(el)]);
  click("d-ecg", '[data-z="out"]'); await wait(600); L.push(["-", rng(el)]);
  click("d-ecg", '[data-z="yfit"]'); await wait(500); L.push(["Y 자동", el._fullLayout.yaxis.range.map((v) => Math.round(v))]);
  const mini = document.querySelector('.zmini[data-for="d-ecg"]'), r0 = mini.getBoundingClientRect();
  mini.dispatchEvent(new MouseEvent("click", { clientX: r0.left + r0.width * 0.75, clientY: r0.top + 4, bubbles: true })); await wait(700);
  L.push(["5분 띠 75% 클릭", rng(el)]);
  click("d-ecg", '[data-z="full"]'); await wait(900); L.push(["확장", el._fullLayout.height, document.querySelectorAll(".zfull").length, el.clientWidth, el._fullLayout.width, el.closest(".panel").clientWidth]);
  document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true })); await wait(900); L.push(["Esc 닫기", el._fullLayout.height, document.querySelectorAll(".zfull").length, el.clientWidth, el._fullLayout.width]);
  let png = null; const dl = download; download = (n, u) => { png = [n, String(u).slice(0, 22), String(u).length]; };
  click("d-ecg", '[data-z="png"]'); await wait(3000); download = dl; L.push(["PNG", png]);
  el.dispatchEvent(new MouseEvent("dblclick", { bubbles: true })); await wait(900); L.push(["두 번 클릭 = 원래 범위", rng(el), el.data[0].line.width]);
  click("d-ecg", '[data-span="10"]'); await wait(700);
  const after = pred();
  setWindow(st.wi - 1, true); await wait(5000);
  const w2 = st.grid[st.wi], D2 = await loadRaw(w2);
  L.push(["시각 변경(한 칸 앞)", rng(el), el._z.label(...el._z.cur), iso(D2.t_start_ns), el.data[0].x[0], visible(el, D2)]);
  const k1 = $("d-brief").dataset.summary;
  $("c-run").click(); await wait(5000);
  L.push(["다시 실행", rng(el), k1 === $("d-brief").dataset.summary, $("d-brief").dataset.summary, el.data[0].x.length]);
  st.zoomTest = { L, before, after, unchanged: before.key === after.key && before.msg === after.msg && before.cells === after.cells && before.wi === after.wi && before.hash === after.hash && before.predictCalls === after.predictCalls && before.rawCalls === after.rawCalls };
}
// 점검 전용(?audit=zoome): ECG·HRV 메뉴 구간 상세·시간축 연동·PSD·Poincaré
async function auditZoomEcg() {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const L = [], rng = (el) => (el._z && el._z.cur ? el._z.cur.map((v) => Math.round(v * 1000) / 1000) : null);
  const click = (id, sel) => { document.querySelector(`.zbar[data-for="${id}"] ${sel}`).click(); };
  const d = $("s-detail"), rr = $("s-rr"), strip = $("s-strip"), D = sst.data;
  const win = () => { const sh = strip.layout.shapes[strip._zWin]; return [Math.round(sh.x0 * 1000) / 1000, Math.round(sh.x1 * 1000) / 1000]; };
  const vis = () => {
    const [lo, hi] = d._z.cur, cl = d.data[1], pk = d.data[2], ts = D.signal.t_s;
    const ids = D.peaks.filter((i) => ts[i] >= lo && ts[i] <= hi);
    return { n: cl.x.filter((x) => x >= lo && x <= hi).length, expect: Math.round((hi - lo) * D.fs), type: cl.type,
      pkTime: JSON.stringify(pk.x.filter((x) => x >= lo && x <= hi)) === JSON.stringify(ids.map((i) => ts[i])),
      pkVal: JSON.stringify(pk.x.map((x, k) => [x, pk.y[k]]).filter(([x]) => x >= lo && x <= hi).map(([, v]) => v)) === JSON.stringify(ids.map((i) => D.signal.clean[i])), nPk: ids.length };
  };
  const before = { verdict: $("s-verdict").textContent, steps: $("s-steps").textContent, feat: $("s-feat").textContent };
  const rrBox = () => { const sh = rr.layout.shapes[rr._zWin]; return [sh.x0, sh.x1]; };
  L.push(["init(연동 기본 꺼짐)", rng(d), rng(rr), win(), rrBox(), vis()]);
  const lk = document.querySelector('.zbar[data-for="s-detail"] [data-z="link"]');
  lk.checked = true; lk.dispatchEvent(new Event("change", { bubbles: true })); await wait(1000);
  L.push(["연동 켬", rng(d), rng(rr)]);
  click("s-detail", '[data-span="30"]'); await wait(1000); L.push(["상세 30초", rng(d), rng(rr), win(), vis()]);
  click("s-detail", '[data-z="next"]'); await wait(1000); L.push(["상세 다음", rng(d), rng(rr), win()]);
  click("s-detail", '[data-span="300"]'); await wait(2000); L.push(["상세 5분", rng(d), rng(rr), vis()]);
  click("s-detail", '[data-span="5"]'); await wait(1000); L.push(["상세 5초", rng(d), rng(rr), win(), vis()]);
  await Plotly.relayout(rr, { "xaxis.range": [100, 160] }); await wait(1500); L.push(["RR 범위 100~160 -> 상세 따라옴", rng(d), rng(rr), win(), vis()]);
  await Plotly.relayout(d, { "xaxis.range": [250, 320] }); await wait(1500); L.push(["상세를 300초 밖으로 끌기(보정)", rng(d), rng(rr)]);
  lk.checked = false; lk.dispatchEvent(new Event("change", { bubbles: true }));
  click("s-detail", '[data-span="10"]'); await wait(1000); L.push(["연동 끔 + 상세 10초", rng(d), rng(rr), win(), rrBox()]);
  lk.checked = true; lk.dispatchEvent(new Event("change", { bubbles: true })); await wait(1000); L.push(["연동 켬", rng(d), rng(rr)]);
  const p0 = rng($("s-psd")), q0 = rng($("s-poin"));
  click("s-detail", '[data-z="prev"]'); await wait(1000);
  L.push(["상세 이동 뒤 PSD·Poincaré 그대로", p0, rng($("s-psd")), q0, rng($("s-poin"))]);
  click("s-psd", '[data-z="in"]'); await wait(700); L.push(["PSD +", rng($("s-psd")), rng(d)]);
  click("s-psd", '[data-z="reset"]'); await wait(700); L.push(["PSD 원래 범위", rng($("s-psd"))]);
  click("s-poin", '[data-z="in"]'); await wait(700); L.push(["Poincaré +", rng($("s-poin")), $("s-poin")._fullLayout.yaxis.range.map(Math.round)]);
  click("s-strip", '[data-z="in"]'); await wait(700); L.push(["5분 띠 +", rng(strip)]);
  click("s-strip", '[data-z="reset"]'); await wait(700); L.push(["5분 띠 원래 범위", rng(strip)]);
  const after = { verdict: $("s-verdict").textContent, steps: $("s-steps").textContent, feat: $("s-feat").textContent };
  st.zoomTest = { L, unchanged: before.verdict === after.verdict && before.steps === after.steps && before.feat === after.feat, verdict: after.verdict.slice(0, 90) };
}
// 점검 전용(?audit=ext): 외부 검증 탭의 표(집합 3 x 평가 대상 2), 환자별 표(지평 4), 평균 비교 표, CSV 내용을 모아 공식 결과 파일과 대조할 수 있게 기록
async function auditExt() {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  for (let k = 0; k < 100 && !pext.S; k++) await wait(300);
  if (!pext.S) { st.extTest = { err: "외부 검증 결과 없음", state: $("p-ext").dataset.state || null }; return; }
  const rowsOf = (id) => [...document.querySelectorAll(`#${id} tbody tr`)].map((tr) => [...tr.children].map((c) => c.textContent.replace(/\s+/g, " ").trim()));
  const out = { tables: {}, patients: {}, csv: {}, groups: null, state: $("p-ext").dataset.state };
  const dl = download; download = () => {};
  for (const ev of ["main", "applyB"]) for (const s_ of SETS) {
    pext.set = s_; pext.ev = ev; renderExtReady(); await wait(100);
    out.tables[`${s_}|${ev}`] = rowsOf("ext-tab");
    $("ext-csv").click();
    out.csv[`${s_}|${ev}`] = LAST_CSV[`gluvi_external_D1NAMO_${s_}_${EV_FILE[ev]}.csv`] || null;
  }
  for (const s_ of SETS) for (const h of HORIZONS) {
    pext.set = s_; pext.ev = "main"; pext.h = h; renderExtReady(); await wait(60);
    out.patients[`${s_}|${h}`] = rowsOf("ext-pt");
  }
  out.groups = rowsOf("ext-grp");
  download = dl;
  st.extTest = out;
}
function auditRace() {
  const page = pageNow();
  if (page === "performance") {
    const tryClick = (n) => {   // 표가 늦게 그려질 수 있어 칸이 생길 때까지 기다린다(최대 약 40초)
      const c1 = document.querySelector('#p-table td[data-s="M1"][data-m="lr_fixed"][data-h="30"]');
      const c2 = document.querySelector('#p-table td[data-s="M2"][data-m="rf"][data-h="45"]');
      if (c1 && c2) { c1.click(); setTimeout(() => c2.click(), 120); setTimeout(() => $("pt-model").click(), 700); }   // 칸을 연달아 누른 뒤 모델별 비교 탭을 연다
      else if (n > 0) setTimeout(() => tryClick(n - 1), 500);
    };
    tryClick(80);
    return;
  }
  $("sel-set").value = "M1"; $("sel-set").dispatchEvent(new Event("change"));
  setTimeout(() => { $("sel-set").value = "M2"; $("sel-set").dispatchEvent(new Event("change")); }, 120);
  if (page === "verify") {
    setTimeout(() => { $("sel-set").value = "M0"; $("sel-set").dispatchEvent(new Event("change")); }, 240);
    setTimeout(() => { $("v-h").value = "45"; $("v-h").dispatchEvent(new Event("change")); }, 360);
    setTimeout(() => { $("v-h").value = "30"; $("v-h").dispatchEvent(new Event("change")); }, 480);
  }
}

// ---------------------------------------------------------------- 모델 학습 현황
async function renderRegistry() {
  const tk = ticket("reg");
  const reg = await api(`/api/registry?set=${st.set}`);
  if (isStale("reg", tk)) return;
  const s = reg.summary;
  $("sys-status").textContent = `checkpoint ${s.n_found}/${s.n_expected}` + (s.n_mismatch ? `, 해시 불일치 ${s.n_mismatch}` : "");
  if (pst.data) renderPerfTable(pst.data);   // 상단 집합·모델 선택 행 표시만 갱신
}

async function renderAll() {
  renderSignal();
  // 검증 화면은 보이는 동안만 다시 계산한다(전에는 어느 화면에서든 집합·모델을 바꾸면 검증 자료 R15·R30·R60을 받아 왔다)
  const onVerify = pageNow() === "verify";
  vst.dirty = !onVerify;
  try { await Promise.all([renderDashboard(), renderRegistry(), onVerify ? renderVerify().catch(verifyError) : null]); }
  catch (e) { dashError(e); }
  syncHash();
}

// ---------------------------------------------------------------- 시작: 서버 준비 상태를 기다린다
// Demo Mode 표시: 서버가 가상 시연 표지를 찾았을 때만 켠다(실제 연구 자료 모드에서는 보이지 않음)
function setDemoBanner(s) {
  const on = !!(s && s.demo_mode);
  $("demo-banner").hidden = !on;
  document.body.classList.toggle("is-demo", on);
  if (on) { $("ctx-perf").innerHTML = `<span class="ctx-k">평가</span><strong>가상 10명 LOSO, 경량 모델(고정 LR) 12개 조합</strong>`; }
}

async function boot() {
  watchPlots();
  addPlotTools();
  addZoomTools();
  route();
  window.addEventListener("hashchange", route);
  for (;;) {
    try { st.status = await api("/api/status"); } catch (e) { st.status = { phase: "offline", error: e.message }; }
    setDemoBanner(st.status);
    if (st.status.phase === "ready") break;
    if (st.status.phase === "error") { setAlert("error", "자료 준비 실패", st.status.error.split("\n")[0], []); $("sys-status").textContent = "오류"; return; }
    $("sys-status").textContent = `분석 준비 중 ${Math.round(st.status.elapsed_s || 0)}초`;
    await new Promise((r) => setTimeout(r, 2000));
  }
  const s = st.status;
  $("sys-status").textContent = `checkpoint ${s.registry.n_found}/${s.registry.n_expected}`;
  $("sys-status").title = `연구 코드 ${s.code_version}, ${s.code_sha}`;
  st.sets = s.set_cols;   // 집합별 입력 열(신호 분석 특징 표)
  st.patient = s.demo_patient;   // 시연 환자 1명(config.json). 연구 평가는 10명 그대로
  $("demo-patient").textContent = st.patient;
  st.grid = (await api("/api/infer/quality")).slice().sort((x, y) => x.t_start_ns - y.t_start_ns);
  st.wi = lastTierA();
  bindDash();
  fillDates();
  fillPatients();
  loadFeatInfo().then(() => { if (pageNow() === "dashboard") renderSetInfo(); }).catch((e) => PAGE_ERRORS.push("feature_info: " + e.message));
  $("sel-set").addEventListener("change", (e) => { st.set = e.target.value; renderAll(); });
  $("sel-model").addEventListener("change", (e) => { st.model = e.target.value; renderAll(); });
  bindVerify();
  loadOverview().then(() => renderPatientInfo()).catch((e) => PAGE_ERRORS.push("overview: " + e.message));   // 기록 정보 줄만(개요 그림은 펼칠 때)
  if ($("d-rec-fold").open) renderPatients().catch(patientsError);
  st.ready = true;
  // 주소에 상태가 있으면(새로고침·딥링크) 먼저 맞추고 그린다
  if (pageNow() !== "performance") { applyGlobalQuery(st.query || new URLSearchParams()); const t = Number((st.query || new URLSearchParams()).get("t")); const i = t ? st.grid.findIndex((g) => tEnd(g) === t) : -1; if (i >= 0 && pageNow() === "dashboard") st.wi = i; if (pageNow() === "verify") applyVerifyQuery(); }
  renderAll();
  route();
  if (AUDIT === "race") setTimeout(auditRace, 4000);
  if (AUDIT === "nav") setTimeout(auditNav, 4000);
  // 캡처 전용(?shot=...): 확대 상태 화면을 찍으려고 버튼을 눌러 둔다(그래프 상태는 URL에 저장하지 않으므로)
  const SHOT = new URLSearchParams(location.search).get("shot");
  if (SHOT) setTimeout(() => {
    const c = (id, sel) => { const b = document.querySelector(`.zbar[data-for="${id}"] ${sel}`); if (b) b.click(); };
    if (SHOT === "dash10") c("d-ecg", '[data-span="10"]');
    if (SHOT === "dashfull") { c("d-ecg", '[data-span="30"]'); setTimeout(() => c("d-ecg", '[data-z="full"]'), 800); }
    if (SHOT === "ecg5") { c("s-detail", '[data-span="5"]'); $("s-aux-fold").open = true; }
    if (SHOT === "ecg30") c("s-detail", '[data-span="30"]');
  }, 9000);
  if (AUDIT === "ext") setTimeout(() => auditExt().catch((e) => { st.extTest = { err: String(e.stack) }; }), 6000);
  if (AUDIT === "zoom") setTimeout(() => auditZoom().catch((e) => { st.zoomTest = { err: String(e.stack) }; }), 6000);
  if (AUDIT === "zoome") setTimeout(() => { $("s-aux-fold").open = true; setTimeout(() => auditZoomEcg().catch((e) => { st.zoomTest = { err: String(e.stack) }; }), 5000); }, 6000);
  // 점검 전용(?audit=loadbar): 같은 화면에서 겹친 느린 요청 2개(300ms·600ms)와 빠른 요청 1개(10ms)가 끝난 뒤 상단 막대가 꺼지는지
  if (AUDIT === "loadbar") setTimeout(() => {
    const w = (ms) => new Promise((r) => setTimeout(r, ms));
    const pg = pageNow() === "performance" ? "page-performance" : `page-${pageNow()}`;
    st.lbTest = { before: LOADS };
    setTimeout(() => { st.lbTest.mid = LOADS; st.lbTest.midOn = $("loadbar").classList.contains("on"); }, 400);
    Promise.all([busy(pg, w(300)), busy(pg, w(600)), busy(pg, w(10)), busy(pg, Promise.reject(new Error("x"))).catch(() => {})])
      .then(() => { st.lbTest.after = LOADS; st.lbTest.on = $("loadbar").classList.contains("on"); });
  }, 5000);
  if (AUDIT === "aux") setTimeout(() => { $("s-aux-fold").open = true; }, 5000);   // 점검 전용: 보조 분석 접힘 영역 열기
  if (AUDIT === "csv") setTimeout(() => { csvGrid(); csvCls(); }, 8000);
  if (AUDIT) setTimeout(runAudit, AUDIT === "race" ? 16000 : AUDIT === "nav" ? 26000 : AUDIT === "zoom" ? 45000 : AUDIT === "zoome" ? 40000 : AUDIT === "ext" ? 30000 : 9000);
}

// ---------------------------------------------------------------- U4 자동 점검 출력(주소에 ?audit=1이 있을 때만, 화면에 보이지 않음)
// headless 브라우저(--dump-dom)로 배치 넘침·선택 상태를 읽기 위한 기록. 일반 사용에서는 실행되지 않는다.
const AUDIT = new URLSearchParams(location.search).get("audit");
function scrollParent(el) {
  for (let p = el.parentElement; p && p !== document.body; p = p.parentElement) {
    const o = getComputedStyle(p).overflowX;
    if (o === "auto" || o === "scroll" || o === "hidden") return p;
  }
  return null;
}
function runAudit() {
  const vw = document.documentElement.clientWidth;
  const page = document.querySelector(".page:not([hidden])");
  const over = [];
  document.querySelectorAll(".page:not([hidden]) *, .topbar *, .side *").forEach((el) => {
    const r = el.getBoundingClientRect();
    if (!r.width || r.right <= vw + 1) return;
    const sp = scrollParent(el);
    if (sp && sp.getBoundingClientRect().right <= vw + 1) return;   // 안쪽 스크롤 영역 안(허용)
    const pr = el.parentElement.getBoundingClientRect();
    if (pr.right > vw + 1 && el.parentElement !== document.body) return;   // 바깥쪽 넘침만 기록
    over.push({ el: el.tagName.toLowerCase() + (el.id ? "#" + el.id : "") + (el.className && typeof el.className === "string" ? "." + el.className.trim().split(/\s+/).join(".") : ""), right: Math.round(r.right), w: Math.round(r.width) });
  });
  // 카드 안 넘침: 카드 오른쪽 테두리를 넘는 자식(안쪽 스크롤 영역 안은 허용)
  const inCard = [];
  document.querySelectorAll(".page:not([hidden]) .panel, .page:not([hidden]) .res-card, .page:not([hidden]) .alert").forEach((cd) => {
    const cr = cd.getBoundingClientRect().right;
    cd.querySelectorAll("*").forEach((el) => {
      const r = el.getBoundingClientRect();
      if (!r.width || r.right <= cr + 1) return;
      const sp = scrollParent(el);
      if (sp && cd.contains(sp) && sp.getBoundingClientRect().right <= cr + 1) return;
      if (el.parentElement.getBoundingClientRect().right > cr + 1 && el.parentElement !== cd) return;
      inCard.push({ card: cd.id || cd.className, el: el.tagName.toLowerCase() + (el.id ? "#" + el.id : "") + (typeof el.className === "string" && el.className ? "." + el.className.trim().split(/\s+/).join(".") : ""), by: Math.round(r.right - cr) });
    });
  });
  over.push(...inCard.map((x) => Object.assign({ kind: "card" }, x)));
  const nm = (el) => el.tagName.toLowerCase() + (el.id ? "#" + el.id : "") + (typeof el.className === "string" && el.className ? "." + el.className.trim().split(/\s+/).join(".") : "");
  const widest = [...document.querySelectorAll("body *")].filter((el) => !el.closest("[hidden]") && !el.closest(".tscroll, .tabs") && el.getBoundingClientRect().width > 0)   // 안쪽 스크롤 영역 안은 제외
    .map((el) => [nm(el), Math.round(el.getBoundingClientRect().right)]).filter((x) => x[1] > vw + 1).sort((a, b) => b[1] - a[1]).slice(0, 30);
  // 점검 전용: 안쪽 스크롤이 아닌데(overflow visible) 자식이 더 넓은 요소 = 화면 전체 가로 스크롤의 원인 후보
  const swWide = [...document.querySelectorAll(".page:not([hidden]) *")].filter((el) => el.clientWidth > 0 && el.scrollWidth > el.clientWidth + 1 && getComputedStyle(el).overflowX === "visible" && !el.closest("svg"))
    .map((el) => [nm(el), el.clientWidth, el.scrollWidth]).slice(0, 12);
  window.scrollTo(5000, window.scrollY);   // 실제로 가로로 밀리는지(밀린 거리 = 가로 스크롤)
  const scrollX = Math.round(window.scrollX);
  window.scrollTo(0, window.scrollY);
  const out = document.createElement("pre");
  out.id = "audit"; out.hidden = true;
  out.textContent = JSON.stringify({ vw, sw: document.documentElement.scrollWidth, page: page && page.id, over: over.slice(0, 25), n_over: over.length,
    tsample: st.grid ? [tEnd(st.grid[0]), tEnd(st.grid[Math.floor(st.grid.length / 2)])] : [],
    retry: [...document.querySelectorAll(".btn-retry")].map((b) => (b.closest("section") || b.parentElement).id || "alert"),
    heat: [...document.querySelectorAll("#p-table td.pc")].map((td) => [td.dataset.s, td.dataset.m, Number(td.dataset.h), td.querySelector(".pv") ? td.querySelector(".pv").textContent : null, td.style.backgroundColor || ""]),
    heatRaw: [...document.querySelectorAll("#p-table td.pc")].map((td) => td.getAttribute("style") || ""),   // 앱이 쓴 원본 색 값(브라우저가 8비트로 줄이기 전)
    texts: Object.fromEntries(["ts-hint", "p-cv-note", "p-heat-key", "p-sel-h", "s-feat-h", "cmp-hint", "s-psd-note", "c-info"].map((k) => [k, $(k) ? $(k).textContent : null])),
    csv: LAST_CSV,
    tabs: { perf: pst.tab, verify: vst.tab, set: st.set, model: st.model }, ecg: ($("page-dashboard") || {}).dataset ? $("page-dashboard").dataset.ecg || null : null,
    one: $("page-verify").dataset.one || null, ext: $("p-ext").dataset.state || null,
    swWide,
    plots: [...document.querySelectorAll(".page:not([hidden]) .js-plotly-plot")].map((e) => [e.id, Math.round(e.getBoundingClientRect().width), Math.round(e.getBoundingClientRect().height), (e.data || []).length]),
    cells: [...document.querySelectorAll("#cmp td.cell")].map((td) => td.dataset.state).reduce((a, k) => ((a[k] = (a[k] || 0) + 1), a), {}),
    kpis: [...document.querySelectorAll(".page:not([hidden]) .kpis dd")].map((d) => d.textContent).slice(0, 12),
    rendered: Object.fromEntries([...document.querySelectorAll("[data-rendered]")].map((e) => [e.id, e.dataset.rendered])), hash: location.hash, errors: PAGE_ERRORS.slice(0, 10), scrollX, widest,
    lbTest: st.lbTest || null,
    navLog: st.navLog || null,
    zoomTest: st.zoomTest || null,
    extTest: st.extTest || null,
    calls: Object.fromEntries(Object.entries(API_LOG).map(([k, v]) => [k.length > 90 ? k.slice(0, 90) + "…" : k, v])),
    loadbar: { on: $("loadbar").classList.contains("on"), loads: LOADS, busy: [...document.querySelectorAll(".page")].filter((p) => p._busy || p.hasAttribute("aria-busy")).map((p) => p.id + ":" + (p._busy || 0)) },
    summary: $("d-brief") ? { state: $("d-brief").dataset.state || null, key: $("d-brief").dataset.summary || null, title: $("sig-title").textContent, msg: $("sig-msg").textContent, sub: $("sig-sub").textContent } : null,
    summaryTest: AUDIT === "summary" ? summarySelfTest() : null,
    cmpScroll: $("cmp") ? [$("cmp").parentElement.scrollWidth, $("cmp").parentElement.clientWidth, $("cmp").parentElement.scrollHeight, $("cmp").parentElement.clientHeight] : null,
    boxes: [...document.querySelectorAll(".page:not([hidden]), .page:not([hidden]) .panel, .page:not([hidden]) .tscroll, .main, .shell")].map((e) => [nm(e), Math.round(e.getBoundingClientRect().width), e.scrollWidth, getComputedStyle(e).overflowX]).slice(0, 12) });
  document.body.appendChild(out);
}
boot();
