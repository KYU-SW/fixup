# 류마티스관절염(RA) 손 X-ray AI — 프로젝트 주제 정리

> 과목: 3학년 2학기 설계
> 작성일: 2026-09-09

---

## 1. 주제 (한 줄)

**RAM-H1200 데이터셋으로 손 X-ray의 관절 단위(per-joint) SvdH 점수를 예측하되, RA 데이터 특유의 클래스 불균형과 서수(ordinal) 특성을 제대로 다루는 딥러닝 기법을 제안한다.**

- 제목 가안: *클래스 불균형·서수 특성을 고려한 손 X-ray 관절 단위 SvdH 점수 자동화*
- 핵심 프레이밍: 단순 "RA/정상 분류"가 아니라 **관절 단위 SvdH 점수 예측**으로 문제를 재정의 → 최근 동향과 정렬되고 차별화됨

---

## 2. 태스크 정의 (프로젝트의 뼈대)

이 프로젝트가 푸는 문제 = **per-joint ordinal SvdH scoring**.

- **입력**: 관절 ROI crop (RAM-H1200이 제공, 224×224)
- **출력**: 관절별 SvdH 등급
  - JSN(관절 간격 협착): 15개 관절, 등급 **0~4**
  - BE(뼈 침식): 16개 관절, 등급 **0·1·2·3·5**
- **공식화**: 등급에 순서가 있으므로 일반 softmax 다중분류가 아닌 **서수 분류(ordinal classification)** 로 푼다
  - 구현: 5개 등급을 4개의 이진 임계값("이 점수보다 큰가")으로 예측 → 양성 개수를 세어 최종 등급 산출 (BCEWithLogitsLoss)
- **1차 타깃 = JSN** (BE보다 쉽고 성능 천장이 높음) → 동일 방법을 BE로 확장해 완성도 확보

> 참고: "per-joint 서수 점수화"가 **푸는 문제(what)**, 아래 3장의 불균형·서수 기법이 **더 잘 푸는 방법(how, novelty)**. 둘은 같은 축이며 분리되지 않는다.

---

## 3. 방법

- **베이스라인**: RAM-H1200 벤치마크 백본(ResNet / EfficientNet / MobileViT 등) + 기본 ordinal 세팅을 먼저 재현해 기준선 확보
- **Novelty 훅 (딱 하나로 고정)**: 불균형·서수 인식 기법
  - 예: class-balanced 또는 focal 계열 손실을 ordinal 공식화와 결합, 필요 시 확률 캘리브레이션까지
  - 목표: 벤치마크의 **QWK / BACC를 유의미하게 개선**
- **원칙**: 기법 쌓기 금지. 하나만 선택하고, 그것이 왜 이 데이터의 문제("대부분 등급 0" 불균형 + "인접 등급 구분 애매" 서수)에 적합한지로 논증

---

## 4. 평가지표

| 지표 | 역할 |
|---|---|
| **QWK** (quadratic weighted kappa) | 주지표. 서수 일치도 |
| MAE | 평균 절대 오차 |
| BACC (balanced accuracy) | 불균형 보정 정확도 |
| within-one accuracy | ±1 등급 허용 정확도 |

- **ACC 단독 사용 금지** — 대부분 등급 0이라 착시가 생김
- RAM-H1200 벤치마크 표(참고: JSN 최고 QWK ≈ 0.60, BE 최고 QWK ≈ 0.45) 대비 개선폭으로 기여 주장

---

## 5. 데이터셋

**RAM-H1200 단독 사용.** patient-level split 그대로 — 학습은 train/val, 성능 측정은 test.

| 항목 | 내용 |
|---|---|
| 규모 | 손 X-ray 1,200장 (RA 241명 + 정상 50명, 6개 기관·일본) |
| 용량 | 약 2.75GB |
| 라이선스 | **CC BY-NC-SA 4.0** (비상업 + 동일공유, 인용 필수) |
| 구성 | `Segmentation/` + `SvdH_Scoring/{BE, JSN}` (관절 crop + COCO/score JSON) + `Metadata.xlsx` |
| 분할 | patient-level train/val/test 사전 제공 (데이터 누수 없음) |

**링크**
- 데이터셋(HuggingFace): https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1
- 벤치마크 코드(GitHub): https://github.com/YSongxiao/RAM-H1200
- 논문(arXiv): https://arxiv.org/abs/2605.05616

```bash
git clone https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1
```

> 주의: 저자가 후속판(RAM10K) 예고, 폴더도 `-v1` → 재현성 위해 특정 커밋/버전으로 고정해 사용.

---

## 6. 범위

- **포함**: crop 기반 per-joint 서수 점수화 / 불균형·서수 기법 / JSN(+BE)
- **제외**(장비·시간상 잘라냄): 전체 손 분할, BE 픽셀 분할, 멀티태스크 통합, 관절 검출 직접 구현(제공 crop 사용)
- **스트레치(여유 시)**: 외부검증(Wang / RA2-DREAM에 inference), structure-aware 확장
  - 외부검증은 **학습에 불필요** — 완성된 모델에 inference만. 단 라벨 체계·crop 규격이 호환될 때만.

---

## 7. 진행 순서

1. 데이터 다운로드 → 로더 + 평가 파이프라인 구축, 벤치 백본 하나 재현해 수치 검증
2. novelty 기법 구현 → **JSN**에서 베이스라인 대비 비교실험
3. 동일 방법 **BE**로 확장, 지표 정리
4. (여유) ablation / 외부검증 → 논문 초안

---

## 8. 목표 성과

- **학부 설계 요건 충족** + **논문 1편** 동시 달성
- 목표 venue: 국내 학회(KCC / 한국정보과학회 / 대한전자공학회) 또는 MICCAI 워크숍
- 난이도: 작동시키기 = 중 / 논문거리 만들기 = 상. 단 데이터가 잘 정비돼 진입장벽은 낮은 편
