# 교육자용 안내 · AI 기반 인체 모션 생성 및 분석

**메카노바이오 시스템 데이터 분석 및 AI 모델 마스터과정**

이 폴더에는 학생용 실습지와 같은 구성에 **정답 예시 코드를 채운 노트북**, 차시별 정답 함수 파일, 실행 예시가 있습니다. 학생에게 배포하지 마세요.

**실습 환경** Google Colab · Google Drive · T4 GPU(1·2차시) / CPU(3·4차시)
**학생용 안내** [학생용 README](../README.md) · [학생용 자료](../%ED%95%99%EC%83%9D%EC%9A%A9)

---

## 수업 전 준비

1. 아래 표의 **교육자용 노트북**을 Colab에서 열고 내 Drive에 사본을 저장합니다.
2. 차시별 **준비 ZIP**을 받아 Google Drive의 **내 드라이브**에 업로드합니다. ZIP 파일명은 바꾸지 않습니다.
3. 1·2차시는 **런타임 → 런타임 유형 변경 → T4 GPU**를 선택합니다.
4. `RUN_NAME`은 `educator_dayN_..._v1`로 고정되어 있어 그대로 1→2→3차시를 순서대로 끝까지 실행합니다(학생용은 `student_dayN_..._v1`). 이 결과 폴더를 학생 결과와 비교할 **사전 실행 결과**로 보관합니다.
5. 학생에게는 학생용 노트북과 학생용 ZIP만 안내합니다.

## 차시별 자료

| 차시 | 배울 내용 | 교육자용 노트북 | 준비 파일 | 정답 함수 |
|---|---|---|---|---|
| 1차시 | MAT 읽기·채널 선택·재표본화·TimeVAE·Optuna | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/helperlab/mbio_motion_analysis_ai/blob/main/%EA%B5%90%EC%9C%A1%EC%9E%90%EC%9A%A9/1%EC%B0%A8%EC%8B%9C/01_%EB%8D%B0%EC%9D%B4%ED%84%B0%EC%A0%84%EC%B2%98%EB%A6%AC_TimeVAE_Optuna.ipynb) | [학생용 ZIP](https://raw.githubusercontent.com/helperlab/mbio_motion_analysis_ai/main/%ED%95%99%EC%83%9D%EC%9A%A9/1%EC%B0%A8%EC%8B%9C/education_student_assets.zip) · [강사용 ZIP](https://raw.githubusercontent.com/helperlab/mbio_motion_analysis_ai/main/%EA%B5%90%EC%9C%A1%EC%9E%90%EC%9A%A9/1%EC%B0%A8%EC%8B%9C/education_day1_assets.zip) | [edu_timevae.py](./1%EC%B0%A8%EC%8B%9C/edu_timevae.py) |
| 2차시 | 로우패스·UMAP·t-SNE·DTC 군집화 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/helperlab/mbio_motion_analysis_ai/blob/main/%EA%B5%90%EC%9C%A1%EC%9E%90%EC%9A%A9/2%EC%B0%A8%EC%8B%9C/02_%EA%B5%90%EC%9C%A1%EC%9E%90%EC%9A%A9_%EB%A1%9C%EC%9A%B0%ED%8C%A8%EC%8A%A4_%EC%A6%9D%EA%B0%95%EB%B6%84%EC%84%9D_DTC.ipynb) | [ZIP 다운로드](https://raw.githubusercontent.com/helperlab/mbio_motion_analysis_ai/main/%EA%B5%90%EC%9C%A1%EC%9E%90%EC%9A%A9/2%EC%B0%A8%EC%8B%9C/education_day2_assets.zip) | [day2_answers.py](./2%EC%B0%A8%EC%8B%9C/day2_answers.py) |
| 3차시 | 군집 구성·평균 궤적·정상 참조 비교 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/helperlab/mbio_motion_analysis_ai/blob/main/%EA%B5%90%EC%9C%A1%EC%9E%90%EC%9A%A9/3%EC%B0%A8%EC%8B%9C/03_%EA%B5%90%EC%9C%A1%EC%9E%90%EC%9A%A9_%EA%B5%B0%EC%A7%91%ED%95%B4%EC%84%9D_%EC%A0%95%EC%83%81%EC%B0%B8%EC%A1%B0%EB%B9%84%EA%B5%90.ipynb) | [ZIP 다운로드](https://raw.githubusercontent.com/helperlab/mbio_motion_analysis_ai/main/%EA%B5%90%EC%9C%A1%EC%9E%90%EC%9A%A9/3%EC%B0%A8%EC%8B%9C/education_day3_assets.zip) | [day3_answers.py](./3%EC%B0%A8%EC%8B%9C/day3_answers.py) |
| 4차시 | 미니프로젝트·결과 정리·제출 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/helperlab/mbio_motion_analysis_ai/blob/main/%EA%B5%90%EC%9C%A1%EC%9E%90%EC%9A%A9/4%EC%B0%A8%EC%8B%9C/04_%EA%B5%90%EC%9C%A1%EC%9E%90%EC%9A%A9_%EB%AF%B8%EB%8B%88%ED%94%84%EB%A1%9C%EC%A0%9D%ED%8A%B8_%EC%A0%9C%EC%B6%9C%EA%B0%80%EC%9D%B4%EB%93%9C.ipynb) | 앞선 차시 결과 활용 | 없음(자유 작성) |

- 1차시 교육자용 노트북은 학생과 같은 **`education_student_assets.zip`**으로 실행합니다. `education_day1_assets.zip`은 정답 함수(`edu_timevae.py`)가 들어 있는 강사용 ZIP이므로 학생에게 배포하지 않습니다.
- 2·3차시 ZIP은 학생용과 교육자용이 **같은 파일**입니다.

### 실행 예시

| 차시 | 실행 예시 | 주의 |
|---|---|---|
| 1차시 | [01_사용자실행본](./1%EC%B0%A8%EC%8B%9C/%EC%8B%A4%ED%96%89%EC%98%88%EC%8B%9C/01_%EC%82%AC%EC%9A%A9%EC%9E%90%EC%8B%A4%ED%96%89%EB%B3%B8_%EB%8D%B0%EC%9D%B4%ED%84%B0%EC%A0%84%EC%B2%98%EB%A6%AC_TimeVAE_Optuna.ipynb) | 최종 2000 epochs 재학습 셀이 **없는 이전 버전**입니다. |
| 2차시 | [02_사용자실행본_ae200_dtc200](./2%EC%B0%A8%EC%8B%9C/%EC%8B%A4%ED%96%89%EC%98%88%EC%8B%9C/02_%EC%82%AC%EC%9A%A9%EC%9E%90%EC%8B%A4%ED%96%89%EB%B3%B8_ae200_dtc200_20261127.ipynb) | 20 epochs 생성본을 사용해 120개 중 98개가 한 군집에 몰린 결과입니다. |

> 두 실행 예시는 현재 노트북과 결과가 다릅니다. 학생 결과와 비교할 때는 수업 전 직접 실행한 결과를 사용하세요.

---

## 차시별 진행 흐름

| 이동 | 학생이 가져올 자료 |
|---|---|
| 1차시 → 2차시 | `day2_input_unfiltered_120.npz`, `preprocessed_30x600x6.npz`, `selection_summary.json`, `selection_table.csv` |
| 2차시 → 3차시 | `day3_handoff.json`과 같은 결과 폴더의 산출물(`dtc_k4.zip` 등) |
| 3차시 → 4차시 | 군집 분석 결과·그림·선택 또는 보류 근거 |

### 사전 실행 참고 값 (RTX 4090 기준, 2026-12-21)

| 차시 | 결과 | 연산 시간 | T4 예상 |
|---|---|---|---|
| 1차시 | 30 trials 완료, 선정 trial MMD² 0.475 → 2000 epochs 재학습 후 0.309 | Optuna 89초, 재학습 58초 | 약 5~8분, 3~5분 |
| 2차시 | k=4·5·6 모두 빈 군집 없음, 잠정 BSS 후보 k=4 (군집 크기 30/48/8/34) | DTC 14초 | 1~2분 |
| 3차시 | 전체 검증 통과 | 수 초 | CPU 가능 |

생성본 간 평균 상관계수(시퀀스별 z-score 후)는 20 epochs 0.9995, 2000 epochs 0.51, 원본 0.55였습니다. 시드가 같아도 GPU 종류에 따라 선정 trial과 점수가 달라질 수 있습니다.

---

## 학생이 자주 막히는 곳

| 차시·실습 | 증상 | 안내할 내용 |
|---|---|---|
| 1차시 A | `KeyError` | MAT 안의 키 이름은 `gait_cycles`이고 반환 키는 `cycles`입니다. 채널명 뒤에 공백이 있습니다. 먼저 키 목록을 출력하도록 안내합니다. |
| 1차시 F | 시간 초과·재개 오류 | 조건이 가장 많은 실습입니다(40~90분 소요 예상). 중단된 RUNNING trial을 FAIL로 바꾸는 방법은 Optuna 공식 문서에 없어 힌트가 필요합니다. |
| 1차시 F | `run_config.json` 불일치 | 설정에 실행 시각 같은 가변 값을 넣으면 재접속할 때마다 새 `RUN_NAME`을 요구합니다. |
| 1차시 H | 원본 30개 불일치 | 원본 `data`를 `float32`로 변환하지 않도록 안내합니다. |
| 2차시 B → 3차시 | 3차시 첫 셀에서 필터 조건 오류 | `padlen=None`으로 저장해도 2차시 검증은 통과하지만, 3차시 `load_reference`는 `padlen==15`를 요구합니다. 2차시에서 **정수 15로 저장**하도록 안내합니다. |
| 2차시 B | 검증 B 실패 | 600포인트 전체를 한 번에 필터링하면 실패합니다. 주기(200포인트)마다 적용해야 합니다. |
| 3차시 F | 마지막 셀 오류 | `FINAL_K`와 20자 이상의 `DECISION_REASON`을 직접 작성해야 합니다. |
| 공통 | ZIP 검색 결과 여러 개 | 이전 수강·사본으로 같은 이름의 ZIP이 2개 이상이면 자동 검색이 실패합니다. `ZIP_PATH`를 직접 입력합니다. |

### 예상 소요 시간 (학생 바이브 코딩 기준)

| 차시 | 배정 | 예상 |
|---|---|---|
| 1차시 | 120분 | 150~200분 — 실습 F를 미리 설명하거나 시간을 추가로 확보하세요. |
| 2차시 | 120분 | 90~120분 |
| 3차시 | 120분 | 80~110분 |
| 4차시 | 자유 | 30~60분 |

---

## 수업 전 점검 사항

- **정답 노출:** 저장소가 공개 상태이면 학생도 이 폴더의 정답 노트북과 `*_answers.py`를 볼 수 있습니다. 교육자용 자료는 비공개 저장소나 별도 Drive로 옮기는 것을 권장합니다.
- **epochs 표기:** `day2_support.DEFAULT_DTC`와 `model_manifest.json`은 AE/DTC 50 epochs, 노트북은 200 epochs로 설정합니다. 수업에서는 노트북 값(200)을 기준으로 안내하세요.
- **로컬 경로:** `asset_manifest.json`, `model_manifest.json`에 제작 PC의 로컬 경로가 기록되어 있습니다. 필요하면 배포 전에 정리하세요.

## 자료 출처

- Van Criekinge et al. (2023), *Scientific Data* 10:852. https://doi.org/10.1038/s41597-023-02767-y
- Desai et al. (2021), TimeVAE. https://arxiv.org/abs/2111.08095
- Madiraju et al. (2018), Deep Temporal Clustering. https://arxiv.org/abs/1802.01059
- Gretton et al. (2012), A Kernel Two-Sample Test. https://www.jmlr.org/papers/v13/gretton12a.html

본 실습은 교육용 축소 실험이며 임상적 타당성이나 보행 보조 효과를 검증하지 않습니다.
