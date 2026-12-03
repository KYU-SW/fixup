"""
constants.py — 프로젝트 전체에서 쓰는 기준 값 모음.

값을 바꾸려면 코드에서 바로 고치지 말고 먼저 제안한다(CLAUDE.md).
각 값 옆에 근거 문서를 적는다.
"""

import math

# --- 신호 형식 (data-notes.md 1장에서 실제 파일로 확인) ---
ECG_FS_HZ = 250          # Zephyr ECG 샘플링 주파수(4ms 간격)
SUMMARY_FS_HZ = 1        # Zephyr 요약 파일(Summary/SummaryEnhanced) 기록 주기

# Zephyr CSV의 Time 열 형식: 일/월/년 (예: 08/06/2022 13:32:45.441)
ZEPHYR_TIME_FORMAT = "%d/%m/%Y %H:%M:%S.%f"

# --- 기기 기준 품질 (project-plan.md 6.2, 출처: Quamer et al. 2025, Scientific Data, p4-5 (CJ 원문 확인 2026-11-08)) ---
# 원 논문은 박동(beat) 단위로 판정하고, 여기서는 Summary 1Hz 행 단위로 적용한다(통과율을 원문과 그대로 비교하지 않음).
DEVICE_HRC_PASS = 100           # HRConfidence가 이 값과 같아야 통과
DEVICE_ECG_NOISE_MAX = 0.001    # ECGNoise가 이 값 "미만"이어야 통과

# --- 자체 품질 판정 단위 (design-notes 2026-11-09 "자체 품질 판정 틀"·"평탄·포화 판정 정의 고정") ---
QUALITY_SEGMENT_SEC = 10  # 판정 조각 길이. Li 2008 bSQI 창(w = 10 s, ms p3)과 같음
# 평탄 지표(flat_min_range) 블록 길이(250Hz에서 500샘플). 2026-11-09에 1 -> 2:
# 1초 블록에서는 RR > 1초인 박동 사이 블록(R피크 0개)이 낮게 나와 기준이 심박에 따라 달라졌다(8/8, data-notes-archive 10장)
QUALITY_BLOCK_SEC = 2

# --- 평탄·포화 기준값 (design-notes 2026-11-09 "평탄 블록 2초, 평탄·포화 기준값 확정") ---
# 출처: results/ecg_quality/flat_saturation/flat_sat_thresholds_all_block2s.csv (육안 표본 59개, 저혈당 라벨 미사용)
# 탈락 = flat_min_range < FLAT_T_* 또는 max_run_len > RUN_T. 판정은 메인 값, 엄격·느슨은 민감도 분석용
FLAT_T_MAIN = 39.5    # 편평 구간 기준(근거 세션 값은 내부 기록 참조, 공개본에서는 생략)
FLAT_T_STRICT = 41.0  # 불확실 = 아님 가정의 엄격 기준(근거는 내부 기록 참조)
FLAT_T_LOOSE = 22.5   # 불확실 = 가능 가정의 느슨한 기준(근거는 내부 기록 참조)
RUN_T = 401.5         # 같은 값 최장 연속(샘플) 기준. 근거는 내부 기록 참조, 세 시나리오 같음

# --- bSQI 계산 규칙 (design-notes 2026-11-09 "bSQI 계산 규칙 확정") ---
BSQI_WINDOW_SEC = 10   # w = 10 s (Li 2008 ms p3, [문헌-확인]). QUALITY_SEGMENT_SEC와 같아야 한다
BSQI_MATCH_MS = 150    # γ = 150 ms (Li 2008 ms p3, ANSI/AAMI EC57 권고 인용, [문헌-확인])
# 앞뒤 여유(초): "여유를 더 늘려도 10초 안 박동 목록이 바뀌지 않는 최소값" 규칙의 결과.
# results/ecg_quality/bsqi_check/margin_invariance.csv(표본 5개, 최대 RR 1.37초)에서 20초 이상이 60초와 같음
BSQI_MARGIN_SEC = 20
# 판정 지표 = 어긋난 박동 수 N_mismatch = N_all - N_matched, 탈락 = N_mismatch > T_mis 또는 N_all = 0
# (design-notes 2026-11-09 "bSQI 판정 지표 = N_mismatch", "bSQI 기준값 확정"). LT = manikandan2012, DF = hamilton2002
# 출처: results/ecg_quality/bsqi/bsqi_thresholds_all_mk_mis.csv (2026-11-09, 육안 표본 59개, 저혈당 라벨 미사용)
# 메인 값으로 판정하고 엄격·느슨은 민감도 분석용
BSQI_T_MIS_MAIN = 1        # bSQI 불일치 기준(근거는 내부 기록 참조)
BSQI_T_MIS_STRICT = 0.5    # 불확실 = 아님 가정의 엄격 기준(근거는 내부 기록 참조)
BSQI_T_MIS_LOOSE = math.inf  # 불확실 = 가능 가정: 분리 불가 -> bSQI로 거르지 않음(근거는 내부 기록 참조)

# --- 재현성 ---
RANDOM_SEED = 42  # 무작위 구간 추출 등에 쓰는 고정 시드

# --- 저혈당 에피소드 판정 (design-notes 2026-11-06 결정, project-plan 0.2·0.4·3.3) ---
# 경계는 원래 단위로 비교한다(변환 반올림으로 경계값 판정이 바뀌지 않게).
HYPO_L1_MMOL = 3.9        # D1NAMO: < 3.9 mmol/L 이면 저혈당, >= 3.9 이면 종료 쪽
HYPO_L1_MGDL = 70         # PhysioCGM: < 70 mg/dL 이면 저혈당, >= 70 이면 종료 쪽
HYPO_L2_MMOL = 3.0        # L2(보조): < 3.0 mmol/L (Battelino B3·B4, [문헌-미확인])
HYPO_L2_MGDL = 54         # PhysioCGM L2(보조): < 54 mg/dL. project-plan 3.3 표기, 원문 미확인 (design-notes 2026-11-08)
HYPO_L2_MGDL_NOTE = "54 mg/dL는 원문 미확인([문헌-미확인])"  # 결과 파일·요약에 붙이는 표시
EPISODE_MIN_SPAN_MIN = 15     # 시작·종료: 첫~마지막 해당 값의 시각 차가 이 값 이상
CGM_GAP_BREAK_MIN = 15        # 인접 CGM 간격이 이 값 이상이면 연속이 끊김(판정 불가)
EPISODE_COUNT_RULE_N = 3      # 보조 "3개 연속" 규칙의 값 개수
CGM_SHORT_INTERVAL_MIN = 4.5  # 이보다 짧은 간격은 그대로 두고 건수만 보고(규칙 2)
CGM_LOW_TEXT = "Low"          # PhysioCGM: 40 mg/dL 미만 표시 -> 저혈당 쪽(규칙 1)
CGM_HIGH_TEXT = "High"        # PhysioCGM: 400 mg/dL 초과 표시 -> 저혈당 아님 쪽(규칙 1)

# 정답 구간(라벨): 에피소드 시작 30분 전 ~ 시작 후 15분 (project-plan 0.2)
LABEL_PRE_MIN = 30
LABEL_POST_MIN = 15
# "ECG 있음"·"기기 품질 통과": 정답 구간 안에 끊김 없이 이어진 부분이 이 길이 이상 (design-notes 2026-11-06, 2026-11-08)
LABEL_MIN_CONTINUOUS_MIN = 5

# 에피소드 낮 구분: 시작 시각 06:00~23:59 (Battelino 구분, panel 2 원문 확인 전)
EPISODE_DAY_START_HOUR = 6
def _pid(token):
    """공개 코드의 환자 ID 별칭(예: P01)을 비공개 설정(pid_aliases)의 실제 ID로 바꾼다. 설정이 없으면 별칭을 그대로 돌려준다(해당 환자 자료는 찾지 못한다)."""
    import sys as _sys
    from pathlib import Path as _Path
    for _b in _Path(__file__).resolve().parents:
        if (_b / "scripts" / "common" / "constants_v2.py").exists():
            if str(_b / "scripts" / "common") not in _sys.path:
                _sys.path.insert(0, str(_b / "scripts" / "common"))
            break
    import constants_v2 as _cv
    return _cv.pid(token)


# 메인 제외 환자(ECG 품질: 기기 통과율 0.2%·0.8%, data-notes 2장)
EPISODE_EXCLUDED_PATIENTS = (_pid("D01"), _pid("D02"))

# G1 충족 기준 (design-notes 2026-11-06)
G1_MIN_EPISODES = 30              # 정답 구간에 ECG가 있는 메인 에피소드 전체 수
G1_MIN_EPISODES_PER_PATIENT = 2   # 환자당 에피소드 수 기준
G1_MIN_PATIENTS = 8               # 위 기준을 넘는 환자 수

# --- 5분 창·라벨 (project-plan 6.1, 대화용 결정 2026-11-10) ---
WINDOW_STEP_MIN = 5         # 판단 시각 t 간격(분). t는 시계 정각 기준 00·05·10…분 (6.1 "판단 단위 5분마다")
WINDOW_INPUT_MIN = 60       # 입력 창 = [t - 60분, t) (6.1 "직전 60분 ECG")
WINDOW_DAY_START_HOUR = 6   # 낮 창 = t가 06:00~23:59. 에피소드 낮 구분(EPISODE_DAY_START_HOUR)과 같게 맞춤
RECOVERY_EXCLUDE_MIN = 60   # 에피소드 종료 후 회복 제외 길이(분) (6.1 "종료 후 60분(회복)")
BASELINE_WARMUP_HOUR = 6    # 환자의 첫 ECG 기록 시작부터 제외하는 시간 (6.1 "기록 시작 후 첫 6시간(기준선 준비)")

# --- 17명 파형 개발 예비 조사 (design-notes 2026-11-13 "17명 파형 개발 예비 조사 조건·A단계 구현") ---
# Q1 조건부 개발 표본. 파형 추출률·자동 경계 정확도·재현성 검증용이 아니다. 사용처: scripts/waveform_pilot.py
PILOT_N_PATIENTS = 17                 # 19명 - EPISODE_EXCLUDED_PATIENTS(D01·D02), project-plan 11장 "유효 약 17명"
PILOT_SEGMENT_MIN = 5                 # 측정 구간 [t - 5분, t)
PILOT_SUBSEG_SEC = 10                 # Q1 판정 조각(QUALITY_SEGMENT_SEC와 같아야 함) -> 30조각 모두 메인 pass
PILOT_CANDIDATES_PER_PATIENT = 5      # 환자당 후보 상한(시스템 오류 후보도 셈, 검사 도중 중단은 안 셈)
PILOT_DAY_START_HOUR = WINDOW_DAY_START_HOUR  # t 기준 06:00~23:59, warmup 미적용
PILOT_RETRY_EXTRA_MARGIN_SEC = 1      # 20초 처리 여유와 별도인 재시도 추가 뒤 여유(ecg_bsqi 재시도 21초)
PILOT_BEAT_PRE_FRAC = 0.35            # 박동 창 = 중앙 RR의 앞 35%
PILOT_BEAT_POST_FRAC = 0.65           # 박동 창 = 중앙 RR의 뒤 65%
PILOT_GRID_MS = 4                     # 공통 시간축·표시 격자(1샘플)
PILOT_MARK_LIMIT_SEC = 300            # CJ 표시 구간당 5분(운영 값, 실행 조건 지문에서 제외)
PILOT_CJ_TOTAL_SEC = 7200             # CJ 표시 총 2시간(운영 값, 지문 제외)
PILOT_COMPUTE_BUDGET_SEC = 10800      # 계산 3시간(candidates·select·template·figures 벽시계 합, 운영 값, 지문 제외)
# 시드: RANDOM_SEED를 np.random.SeedSequence 루트로 쓰고 spawn(3) 순서를 고정한다.
#       [0] 선정(환자 ID 정렬순 spawn(PILOT_N_PATIENTS)) [1] 1명 시험 환자 [2] 표시 순서

# --- 낮 시간 창 ---
# 임시(기존 수치 비교용), 메인 분석 낮 창은 미결.
# data-notes.md 2장의 D1NAMO 낮/밤 통과율은 08:00~21:59(시 기준 8 <= hour < 22)일 때만 재현됐다(2026-11-06).
DAY_START_HOUR = 8
DAY_END_HOUR_EXCLUSIVE = 22
