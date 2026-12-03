<p align="center">
  <img src="docs/7.%20%EA%B8%B0%ED%83%80/%EB%A1%9C%EA%B3%A0/%ED%94%84%EB%A1%9C%EC%A0%9D%ED%8A%B8%20%EB%A1%9C%EA%B3%A0.png" alt="Gluvi - Vital Life, Smarter Glucose Care" width="420">
</p>

<h1 align="center">Gluvi</h1>

<p align="center">
  ECG에서 추출한 HRV 특징을 활용하여 미래 일정 시간 이내의 저혈당 발생 가능성을 예측하는 시스템
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-0F2A4A?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/FastAPI-0F2A4A?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/scikit--learn-0F2A4A?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/XGBoost-0F2A4A" alt="XGBoost">
  <img src="https://img.shields.io/badge/LightGBM-0F2A4A" alt="LightGBM">
  <img src="https://img.shields.io/badge/NeuroKit2-0F2A4A" alt="NeuroKit2">
  <img src="https://img.shields.io/badge/Plotly-0F2A4A?logo=plotly&logoColor=white" alt="Plotly">
</p>

<p align="center">
  <b>FIXUP</b> &nbsp;|&nbsp; 건양대학교 의료IT공학과 &nbsp;|&nbsp; 융합설계II
</p>

## 목차

1. [프로젝트 소개](#1-프로젝트-소개)
2. [주요 기능](#2-주요-기능)
3. [기술 스택](#3-기술-스택)
4. [저장소 구조](#4-저장소-구조)
5. [프로젝트 산출물](#5-프로젝트-산출물)
6. [설치 및 실행](#6-설치-및-실행)
7. [데이터 및 개인정보 보호](#7-데이터-및-개인정보-보호)
8. [개발팀](#8-개발팀)

## 1. 프로젝트 소개

Gluvi는 심전도(ECG)에서 추출한 심박 변동성(HRV) 특징을 이용해, 기준 시각 이후 15·30·45·60분 이내에 신규 저혈당이 시작될 가능성을 예측하는 시스템입니다.

- 이미 발생한 저혈당을 알아내는 탐지 시스템이 아니라, 앞으로 일정 시간 안에 저혈당이 새로 시작될지를 예측하는 것이 목표입니다.
- 혈당 수치를 측정하거나 추정하지 않습니다. 연속혈당측정기(CGM) 값은 모델 입력에 사용하지 않고, 예측 결과를 사후에 확인하는 용도로만 사용합니다.
- 모델 학습과 평가는 환자 단위 교차 검증(LOSO)으로 수행합니다.

이 저장소는 예측 시스템의 코드와 웹 기반 분석 화면의 공개용 사본이며, 임상적으로 검증된 의료 시스템이 아닙니다. 진단이나 치료 판단에 사용할 수 없습니다.

## 2. 주요 기능

| 구분 | 내용 |
|---|---|
| 신호 품질 판정 | 5분 단위 ECG 창마다 기록, 신호, R-peak, 길이 기준으로 품질을 판정합니다. |
| HRV 특징 추출 | R-peak 검출 후 시간 영역, 주파수 영역, 비선형 HRV 특징을 계산하고 특징 집합(M0, M1, M2)을 구성합니다. |
| 예측 모델 학습 | Logistic Regression, Random Forest, XGBoost, LightGBM을 환자 단위 Nested LOSO로 학습하고 평가합니다. |
| 정보 누출 점검 | 환자 단위 분할과 학습 데이터 안에서의 설정 선택 등을 자동으로 점검합니다. |
| 웹 분석 화면 | 대시보드, ECG·HRV 분석, 예측 결과 검증, 모델 성능 분석의 4개 메뉴를 제공합니다. |
| 가상 데이터 시연 | 실제 환자와 무관한 가상 데이터를 생성하고 가벼운 모델을 학습해 웹 화면을 시연할 수 있습니다. |

## 3. 기술 스택

| 분류 | 기술 | 용도 |
|---|---|---|
| 언어 | Python 3.12 | 전처리, 모델링, 웹 서버 |
| 신호 처리 | NeuroKit2, SciPy | ECG 정리, R-peak 검출, HRV 계산 |
| 데이터 처리 | NumPy, pandas, statsmodels | 데이터 구성, 통계 분석 |
| 머신러닝 | scikit-learn, XGBoost, LightGBM, Optuna | 모델 학습, 하이퍼파라미터 탐색 |
| 웹 백엔드 | FastAPI, Uvicorn | 분석 결과 API와 화면 제공 |
| 웹 프런트엔드 | HTML, CSS, JavaScript, Plotly | 분석 화면과 그래프 |

전체 의존성과 버전은 [requirements.txt](requirements.txt)에 있습니다.

## 4. 저장소 구조

```text
.
├── scripts/                 분석·모델링 코드
│   ├── common/              공통 상수와 설정 처리
│   ├── preprocessing/       ECG 품질 판정, 자료 동결
│   ├── labeling/            저혈당 사건 정의와 라벨 생성
│   ├── features/            HRV 특징 추출, 모델 입력 구성
│   ├── training/            모델 학습(Nested LOSO)
│   ├── evaluation/          성능 평가, 정보 누출 점검
│   ├── analysis/            결과 분석과 비교
│   ├── external_validation/ 외부 데이터셋 검증
│   ├── tests/               웹 시스템 점검
│   └── demo/                가상 데이터 생성과 시연 준비
├── web/                     웹 시스템
│   ├── server.py            FastAPI 서버
│   └── static/              화면(HTML, CSS, JavaScript)
├── config_private/          비공개 설정 예시 파일만 포함
├── docs/                    프로젝트 문서
├── requirements.txt         의존성 목록
└── README.md
```

데이터, 학습 모델, 실행 결과 폴더(`data/`, `results/`)는 저장소에 포함되지 않으며 Git 추적에서 제외됩니다.

## 5. 프로젝트 산출물

| 폴더 | 관리하는 문서 | 역할 |
|---|---|---|
| [1. 제안](docs/1.%20%EC%A0%9C%EC%95%88) | 팀 프로젝트 편성서, 프로젝트 제안서, 초기 개발 기획서, 로고선정서 | 프로젝트의 목적과 범위, 팀 구성, 초기 개발 계획을 정리합니다. |
| [2. 분석](docs/2.%20%EB%B6%84%EC%84%9D) | 형상관리계획서, 위험관리계획서, 품질관리계획서, 요구사항분석서, 요구사항심사서 | 관리 계획을 세우고 요구사항을 도출·심사합니다. |
| [3. 설계](docs/3.%20%EC%84%A4%EA%B3%84) | 기본설계서, 상세설계서 | 시스템 구조와 세부 구현 방식을 정의합니다. |
| [4. 구현](docs/4.%20%EA%B5%AC%ED%98%84) | 소스코드 관련 문서 | 구현 결과물과 소스코드를 설명하는 문서를 관리합니다. 소스코드 자체는 `scripts/`와 `web/`에 있습니다. |
| [5. 시험](docs/5.%20%EC%8B%9C%ED%97%98) | 단위시험 계획서·결과서, 통합시험 계획서·결과서 | 시험 계획을 세우고 시험 결과를 기록합니다. |
| [6. 완료](docs/6.%20%EC%99%84%EB%A3%8C) | 사용자 매뉴얼, 개발완료 보고서 | 사용 방법과 개발 결과를 종합합니다. |
| [7. 기타](docs/7.%20%EA%B8%B0%ED%83%80) | 로고, 문서 양식, 문제 정의, 발표 자료, 산출물 통합본, 자료 조사, 피드백, 회의록 | 위 단계에 속하지 않는 보조 자료를 관리합니다. |
| [프로젝트 일정 (365)](docs/%ED%94%84%EB%A1%9C%EC%A0%9D%ED%8A%B8%20%EC%9D%BC%EC%A0%95%20%28365%29) | 프로젝트 일정 파일 | 개발 일정을 관리합니다. |

## 6. 설치 및 실행

Python 3.12가 필요합니다.

**1) 저장소 받기와 환경 준비**

```bash
git clone https://github.com/KYU-SW/fixup.git
cd fixup
python -m venv .venv
```

가상환경을 활성화합니다.

```bash
# Windows (PowerShell)
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

**2) 가상 데이터 생성과 모델 학습**

```bash
python scripts/demo/make_demo_data.py --workers 4
```

- 가상 환자 10명의 데이터를 만들고 경량 모델(고정 Logistic Regression)을 학습합니다. 4개 작업 프로세스 기준 약 1~2분 걸립니다.
- `data/`, `results/` 폴더에 이미 내용이 있으면 덮어쓰지 않고 중단합니다.

**3) 웹 서버 실행**

```bash
python web/server.py
```

브라우저에서 `http://127.0.0.1:8770`에 접속합니다. 포트는 `--port` 옵션으로 바꿀 수 있습니다.

**시연 모드 안내**

- 시연 모드에서는 화면 상단에 `DEMO MODE · SYNTHETIC DATA`가 표시됩니다.
- 화면의 환자, 특징, 모델, 성능은 모두 가상 데이터에서 만든 값이며 실제 데이터로 얻은 결과가 아닙니다.
- 원본 ECG 직접 추론, 외부 검증, 추가 분석은 시연에서 지원하지 않으며 `시연 미지원`으로 안내됩니다.
- 실제 데이터로 실행하려면 이 저장소에 포함되지 않은 데이터와 설정이 필요합니다.

## 7. 데이터 및 개인정보 보호

- 실제 환자 데이터셋, 전처리 데이터, 학습된 모델, 실험 결과 파일은 이 저장소에 포함되어 있지 않습니다.
- 비공개 설정값은 저장소에 포함되지 않으며, `config_private/`에는 형식을 보여 주는 예시 파일만 있습니다.
- 위 항목은 `.gitignore`로 Git 추적에서 제외합니다.
- 시연에 사용하는 데이터는 모두 가상으로 생성한 것이며 실제 환자와 관련이 없습니다.

## 8. 개발팀

| 항목 | 내용 |
|---|---|
| 팀명 | FIXUP |
| 소속 | 건양대학교 의료IT공학과 |
| 교과목 | 융합설계II |
