# v2 전용 기준 값. 단위 4(2026-11-17 CJ 조건부 승인)에서 처음 만든다.
# 원칙(v2/CLAUDE.md 11절): 기존 scripts/common/constants.py는 수정하지 않는다. 여기에는 v2 전용 값만 둔다.
#   - "확정": CJ 결정으로 확정된 값
#   - "비교": 단위 4 확보량 조사에서 나란히 비교하는 후보 값(최종 기준 아님)
#   - "미결정": None으로 두어 실수로 쓰이면 오류가 나게 한다
# 값 변경은 제안만 하고 CJ 승인 후 바꾼다.

# ---------------------------------------------------------------- 확정 (v2/design-notes.md 결정 기록)
MGDL_PER_MMOL = 18.016          # D1NAMO mmol/L -> mg/dL 환산 계수. 원래 값 보존, 반올림 없이 판정
HYPO_MGDL = 70.0                # 저혈당 = 값 <= 70 mg/dL (v1의 < 70 과 다름)
HORIZONS_MIN = (15, 30, 45, 60)  # 예측 지평: t 이후 (t, t+H] 안의 신규 저혈당 시작
ECG_INPUT_MIN = 5               # ECG 입력 후보 = 예측 시점 직전 [t-5분, t)
DAY_START_HOUR = 6              # 낮·밤 분포 집계 경계(v1과 같음). 낮 = 06:00~23:59. 모델 분리에는 쓰지 않음

# PhysioCGM 문자열 값. 숫자로 바꾸지 않는다
CGM_LOW_TEXT = "Low"
CGM_HIGH_TEXT = "High"
# 의미 근거: Dexcom G6 매뉴얼 검색 요약(Low < 40, High > 400 mg/dL). 원문 대조 안 함
LOW_HIGH_SOURCE_NOTE = "[문헌-미확인] Dexcom G6 매뉴얼 검색 요약(data-notes-archive 8.3 D1·D4), 원문 대조 안 함"

# ---------------------------------------------------------------- 비교 (단위 4 확보량 조사용, 최종 기준 아님)
# Low·High 처리: A = 판정 보류(주 집계), B = Low는 저혈당 쪽·High는 비저혈당 쪽(참고 집계)
LOW_HIGH_MODES = ("A_pending", "B_meaning")
# CGM 연속 끊김: strict = 인접 간격 > 7.5분(측정 1회라도 빠지면 끊김), v1 = 인접 간격 >= 15분
GAP_VARIANTS = {"strict7.5": (">", 7.5), "v1_15": (">=", 15.0)}
# 저혈당 지속 조건(첫~마지막 <= 70 측정의 실제 시각 차, 분). 0 = 단발
PERSIST_MIN = (0, 5, 10, 15)
CGM_NOMINAL_STEP_MIN = 5        # 개수 기준 비교용: N분 지속 = 측정 N/5 + 1개 이상
# 예측 시점 t 직전 최근 CGM 허용 시간(분)
RECENT_CGM_MIN = (5, 10)
# 예측 시점 격자(잠정): 시계 정각 기준 5분
GRID_STEP_MIN = 5
# 재발 후보 표시(제외하지 않음): 앞 이벤트 끝 -> 다음 시작 간격
RELAPSE_MARK_MIN = (30, 60)
# 회복 중 표시(제외하지 않음): 앞 이벤트 끝 -> t 간격
RECOVERY_MARK_MIN = (30, 60)
# 정상 대조 후보(잠정 조사 기준, 최종 선정 아님)
CONTROL_HALF_WINDOW_MIN = 60    # [t-60, t+60] 안의 모든 측정 > 70, 끊김 없음
CONTROL_EVENT_PRE_MIN = 120     # 어떤 저혈당 후보의 [시작-120분, 끝+60분]과도 겹치지 않음
CONTROL_EVENT_POST_MIN = 60
CONTROL_RANGE_HIGH_MGDL = 180.0  # 변형: 70 < 값 <= 180

# ---------------------------------------------------------------- 비교 (2단계 CGM 사건 정의 파일럿, 2026-11-18 CJ 승인, 최종 기준 아님)
# ⑨ 독립 사건 회복시간 후보(분): 앞 사건 끝(첫 > 70 측정) -> 다음 저혈당 시작. 회복시간 < R이면 병합. 45는 신규 후보
RECOVERY_CANDIDATES_MIN = (15, 30, 45, 60)
# ⑥ ECG 입력 길이 후보(분): 예측 시점 직전 [t-L, t). 5 = 비교 기준값(ECG_INPUT_MIN과 같음). 45는 신규 후보
ECG_INPUT_CANDIDATES_MIN = (5, 10, 15, 30, 45, 60)
# ⑧·⑨ 적용 순서: P1 지속 -> 병합, P2 병합 -> 지속(elapsed = 첫~마지막 <= 70 경과, observed = 묶음별 <= 70 관측 지속의 합),
#                 P3 첫 묶음 지속 충족으로 시작 + 이후 묶음은 회복 < R이면 같은 사건(우선 검토 기준, 확정 아님)
EVENT_ORDER_VARIANTS = ("P1", "P2_elapsed", "P2_observed", "P3")
# 회복 구간의 CGM 끊김·보류 처리: G1 = 분리하되 "독립 불확실" 표시(주), G2 = 회복 < R이면 병합, G3 = 분리·표시 없음
RECOVERY_GAP_VARIANTS = ("G1", "G2", "G3")
# 보완(2026-11-18 CJ 승인, 최종 기준 아님). 회복 구간 유형: T0 정상 회복 확인, T1 Low만(> 70 관측 없음), T1b Low + > 70 섞임,
#   T2 High·70을 사이에 둔 같은 시각 충돌, T3 CGM 끊김. T4(기록 시작·끝)는 연결이 아니라 사건 표시.
# G4 = T1 연결만 "Low 보류 경과시간"(첫 Low 관측 -> 다음 <= 70 시작, 정상 회복시간 아님) < R이면 병합, 나머지는 G1과 같음(민감도)
RECOVERY_GAP_VARIANTS_EXT = ("G1", "G2", "G3", "G4")
# 회복시간 측정: a = 다음 <= 70 시작 - 첫 > 70(기존), b = 연속 > 70 관측 구간(첫~마지막)의 합(관측된 시간만),
#   c = > 70 관측 개수 x 명목 간격 CGM_NOMINAL_STEP_MIN(실제 관측 간격과 다름)
RECOVERY_MEASURES = ("a_first_to_next", "b_normal_span", "c_normal_count")
# 경계: lt = 회복 < R(기존), le = 회복 <= R, lt_minus1 = 회복 < R - 1분, lt_plus1 = 회복 < R + 1분(반올림 없음)
BOUNDARY_VARIANTS = ("lt", "le", "lt_minus1", "lt_plus1")

# ---------------------------------------------------------------- 비교 (CGM 시각 계단 처리, 2026-11-18 CJ 승인 1~2단계, 최종 기준 아님)
# 계단 = 같은 송신기 안에서 송신기 시각(Transmitter Time) 순서로 이웃한 두 EGV 행의
#   "표시 시각(Timestamp) - 송신기 시각" 변화가 이 값(분)을 넘는 곳(> 30분). 송신기 시각은 탐지·순서 확인에만 쓰고
#   ECG와 맞는 절대 시각으로 보지 않는다. 2026-11-18 재검증: 계단 아닌 오프셋 변화 최대 94초, 가장 작은 계단 0.999시간
CLOCK_STEP_MIN_JUMP_MIN = 30
# 계단 처리 비교: none = 처리 없음(기존과 같음), B_flag = 표시 시각 유지 + 계단 구간 불확실 표시(주),
#   D_exclude = 뒤로 간 계단의 겹침 구간 관측 제외(민감도). C(송신기 시각 정렬)는 보류.
#   B의 TC(시각 불확실 연결)는 표시와 병합 판정을 분리해 설계한다. 병합 규칙 변경은 후속 결정(CJ 2026-11-18)
CLOCK_HANDLING_VARIANTS = ("none", "B_flag", "D_exclude")

# ECG 세션 연결: 세션 사이 간격이 이 값 이하면 이어진 것으로 본다(v1 ECG 끊김 기준과 같음)
ECG_JOIN_GAP_S = 1.0

# ---------------------------------------------------------------- 비공개 설정(공개 저장소에는 넣지 않음)
# 실제 환자의 측정 시각·환자별 파생 값은 코드에 두지 않고 config_private/private_params.json 에서 읽는다
# (형식은 config_private/private_params.example.json). 파일이나 키가 없으면 공개용 기본값(빈 값)을 쓰고,
# 그 사실을 표준 오류로 알린다. 조용히 대체하지 않는다.
import json as _json
import sys as _sys
from pathlib import Path as _Path

PRIVATE_PARAMS_PATH = _Path(__file__).resolve().parents[2] / "config_private" / "private_params.json"
_WARNED = set()


def load_private(key, default):
    """비공개 설정 파일에서 key 값을 읽는다. 입력: 키 이름, 기본값. 출력: 파일 값(없으면 기본값, 표준 오류에 경고 1회)."""
    data = {}
    if PRIVATE_PARAMS_PATH.exists():
        try:
            data = _json.loads(PRIVATE_PARAMS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            print(f"[!] 비공개 설정을 읽지 못함({e}) -> 공개용 기본값 사용", file=_sys.stderr)
    if key in data:
        return data[key]
    if key not in _WARNED:
        _WARNED.add(key)
        print(f"[!] 비공개 설정 '{key}' 없음 -> 공개용 기본값(빈 값) 사용. 실제 자료 대조·표시 기능이 제한된다", file=_sys.stderr)
    return default

# 시간 정렬 불확실 구간(표시만, 시간 이동 없음). 해당 환자·구간은 비공개 설정(align_uncertain)에서 읽는다
ALIGN_UNCERTAIN = tuple(tuple(r) for r in load_private("align_uncertain", []))   # 실제 값은 비공개 설정


# 공개 코드에는 실제 환자 ID 대신 별칭(P01, D01 …)을 쓴다. 별칭->실제 ID 지도는 비공개 설정(pid_aliases)에서 읽는다.
PID_ALIASES = dict(load_private("pid_aliases", {}))


def pid(token):
    """환자 ID 별칭을 실제 ID로 바꾼다. 입력: 별칭 또는 이미 실제 ID인 문자열. 출력: 지도에 있으면 실제 ID, 없으면 입력 그대로."""
    return PID_ALIASES.get(token, token)

# ---------------------------------------------------------------- 미결정 (None: 쓰이면 오류가 나야 함)
FINAL_PERSIST_MIN = None        # 최종 지속 조건
FINAL_GAP_RULE = None           # 최종 CGM 허용 간격
FINAL_RECOVERY_EXCLUDE_MIN = None  # 회복 제외 시간
FINAL_RELAPSE_RULE = None       # 재발 처리
FINAL_RECENT_CGM_MIN = None     # 최종 최근 CGM 허용 시간
FINAL_CONTROL_RULE = None       # 정상 대조 최종 선정
LOEO_BUFFER_MIN = None          # C5


def require(value, name):
    """미결정 값을 쓰려는 코드를 막는다. 입력: 값, 이름. 출력: 값(None이면 ValueError)."""
    if value is None:
        raise ValueError(f"{name}은(는) 아직 CJ가 정하지 않은 기준이다(constants_v2 미결정)")
    return value
