# AI 기반 인체 모션 생성 및 분석

**메카노바이오 시스템 데이터 분석 및 AI 모델 마스터과정**

보행 관절각 데이터를 전처리하고, TimeVAE로 새로운 보행 궤적을 생성합니다. DTC로 비슷한 보행 시퀀스를 묶고, 군집별 움직임과 정상 참조 궤적의 차이를 살펴봅니다.

**실습 환경** Google Colab · Google Drive · Python  
**진행 방식** 개념 이해 → AI 프롬프트 작성 → 코드 실행·검증 → 결과 해석

[학생용 자료](./%ED%95%99%EC%83%9D%EC%9A%A9)

---

## 처음 참여하셨나요?

1. Google 계정으로 로그인합니다.
2. 아래 표에서 **1차시 ZIP 다운로드**를 눌러 준비 파일을 받습니다.
3. 받은 ZIP을 **Google Drive의 내 드라이브**에 업로드합니다. ZIP 파일명은 유지합니다.
4. **Open in Colab** 버튼으로 실습 노트북을 열고, 내 Drive에 사본을 저장합니다.
5. 학습을 진행하는 차시는 Colab에서 **런타임 → 런타임 유형 변경 → T4 GPU**를 선택합니다.
6. 노트북 위쪽부터 순서대로 실행합니다. `RUN_NAME`은 미리 정해져 있으므로 이름을 입력하지 않고 그대로 실행합니다. 설정을 바꿔 새로 실험할 때만 끝의 `v1`을 `v2`처럼 바꿉니다.

> 교육생은 **학생용** 자료로 시작하세요. 노트북의 함수 작성란에 AI와 함께 만든 코드를 넣고, 별도의 검증 셀로 확인합니다.

## 📝 교육 만족도 설문

교육에 참여해 주셔서 감사합니다! 😊  
더 나은 교육을 위해 설문에 참여해 주시면 감사하겠습니다.

👉 [설문 참여하기](https://docs.google.com/forms/d/e/1FAIpQLSd9Fr8B9bw2TiafhFQPT2Hwol69h2OixO5bXrX440yqI4jnqw/viewform)

1. Google 계정으로 로그인합니다.
2. 아래 표에서 **1차시 ZIP 다운로드**를 눌러 준비 파일을 받습니다.
3. 받은 ZIP을 **Google Drive의 내 드라이브**에 업로드합니다. ZIP 파일명은 유지합니다.
4. **Open in Colab** 버튼으로 실습 노트북을 열고, 내 Drive에 사본을 저장합니다.
5. 학습을 진행하는 차시는 Colab에서 **런타임 → 런타임 유형 변경 → T4 GPU**를 선택합니다.
6. 노트북 위쪽부터 순서대로 실행합니다. `RUN_NAME`은 미리 정해져 있으므로 이름을 입력하지 않고 그대로 실행합니다. 설정을 바꿔 새로 실험할 때만 끝의 `v1`을 `v2`처럼 바꿉니다.

> 교육생은 **학생용** 자료로 시작하세요. 노트북의 함수 작성란에 AI와 함께 만든 코드를 넣고, 별도의 검증 셀로 확인합니다.

## 차시별 바로가기

| 차시 | 배울 내용 | 실습 실행 | 준비 파일 |
|---|---|---|---|
| 1차시 | MAT 읽기·채널 선택·재표본화·TimeVAE·Optuna | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/helperlab/mbio_motion_analysis_ai/blob/main/%ED%95%99%EC%83%9D%EC%9A%A9/1%EC%B0%A8%EC%8B%9C/01_%ED%95%99%EC%83%9D%EC%9A%A9_%EB%8D%B0%EC%9D%B4%ED%84%B0%EC%A0%84%EC%B2%98%EB%A6%AC_TimeVAE_Optuna.ipynb) | [ZIP 다운로드](https://raw.githubusercontent.com/helperlab/mbio_motion_analysis_ai/main/%ED%95%99%EC%83%9D%EC%9A%A9/1%EC%B0%A8%EC%8B%9C/education_student_assets.zip) |
| 2차시 | 로우패스·UMAP·t-SNE·DTC 군집화 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/helperlab/mbio_motion_analysis_ai/blob/main/%ED%95%99%EC%83%9D%EC%9A%A9/2%EC%B0%A8%EC%8B%9C/02_%ED%95%99%EC%83%9D%EC%9A%A9_%EB%A1%9C%EC%9A%B0%ED%8C%A8%EC%8A%A4_%EC%A6%9D%EA%B0%95%EB%B6%84%EC%84%9D_DTC.ipynb) | [ZIP 다운로드](https://raw.githubusercontent.com/helperlab/mbio_motion_analysis_ai/main/%ED%95%99%EC%83%9D%EC%9A%A9/2%EC%B0%A8%EC%8B%9C/education_day2_assets.zip) |
| 3차시 | 군집 구성·평균 궤적·정상 참조 비교 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/helperlab/mbio_motion_analysis_ai/blob/main/%ED%95%99%EC%83%9D%EC%9A%A9/3%EC%B0%A8%EC%8B%9C/03_%ED%95%99%EC%83%9D%EC%9A%A9_%EA%B5%B0%EC%A7%91%ED%95%B4%EC%84%9D_%EC%A0%95%EC%83%81%EC%B0%B8%EC%A1%B0%EB%B9%84%EA%B5%90.ipynb) | [ZIP 다운로드](https://raw.githubusercontent.com/helperlab/mbio_motion_analysis_ai/main/%ED%95%99%EC%83%9D%EC%9A%A9/3%EC%B0%A8%EC%8B%9C/education_day3_assets.zip) |
| 4차시 | 미니프로젝트·결과 정리·논문 능동학습·제출 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/helperlab/mbio_motion_analysis_ai/blob/main/%ED%95%99%EC%83%9D%EC%9A%A9/4%EC%B0%A8%EC%8B%9C/04_%ED%95%99%EC%83%9D%EC%9A%A9_%EB%AF%B8%EB%8B%88%ED%94%84%EB%A1%9C%EC%A0%9D%ED%8A%B8_%EC%A0%9C%EC%B6%9C%EA%B0%80%EC%9D%B4%EB%93%9C.ipynb) | 앞선 차시 결과 · [능동학습 지침](./Adaptive_Active_Material_Learning_Prompt.md) · 논문 PDF |

ZIP 링크는 파일을 받는 용도입니다. 다운로드한 파일을 Google Drive에 업로드한 다음 노트북에서 경로를 지정합니다. 2·3차시도 해당 차시의 ZIP을 준비하세요.

## 4차시 논문 능동학습

4차시에는 결과를 제출하기 전에 아래 논문 중 1편을 골라 AI와 질문·답변 방식으로 학습합니다. [능동학습 지침](./Adaptive_Active_Material_Learning_Prompt.md)을 복사해 ChatGPT 또는 Claude 새 대화에 붙여 넣고, 논문 PDF를 첨부한 뒤 시작합니다. 30분 정도 걸리며, 자세한 순서는 4차시 노트북에 있습니다.

1. Deep Temporal Clustering of Pathological Gait Recovery Patterns in Post-Stroke Patients Using Joint-Angle Trajectories: A Longitudinal Study
2. Deep Temporal Clustering of Pathological Gait Patterns in Post-Stroke Patients Using Joint Angle Trajectories: A Cross-Sectional Study
3. GaitEncoder: A Foundation Model of Gait Kinematics for Diverse Clinical Applications and Pathologies

## 1차시 파일 오류 및 참석 못 하신 분 용 1차시 파일 
https://drive.google.com/drive/folders/1_v_ITwObUIO6x7cBQoKaLZbBhpBDmCYe?usp=drive_link

해당 파일 다운후 압축 해제 후 본인 드라이브에 업로드 해야 2차시에서 사용 가능합니다. 


## 실습은 이렇게 진행합니다

- **제공 셀**을 실행해 환경과 자료를 준비합니다.
- **실습 설명**을 읽고 목적·입출력·조건을 포함한 AI 프롬프트를 작성합니다.
- AI가 만든 코드를 검토한 뒤 함수 작성란에 넣습니다.
- **검증 셀**을 실행하고, 오류가 발생하면 원인을 찾아 수정합니다.
- 그래프와 수치를 확인하고 본인의 해석을 기록합니다.

`NotImplementedError`는 함수 작성이 필요한 실습 위치를 뜻합니다. 해당 함수 본문을 작성한 뒤 실행하세요.

## 다음 차시에는 무엇을 가져오나요?

| 이동 | 사용할 자료 |
|---|---|
| 1차시 → 2차시 | `day2_input_unfiltered_120.npz`, `preprocessed_30x600x6.npz`, `selection_summary.json`, `selection_table.csv` |
| 2차시 → 3차시 | `day3_handoff.json`과 같은 결과 폴더의 관련 산출물 |
| 3차시 → 4차시 | 군집 분석 결과·그림·선택 또는 보류 근거 |

결과 폴더 전체를 Drive에 유지하세요. 다음 차시의 `DAY1_RUN` 또는 `DAY2_RUN`에는 실제 이전 차시 결과 폴더를 지정합니다.

## 실행 중 막혔을 때

| 상황 | 먼저 확인할 내용 |
|---|---|
| `NameError`가 발생함 | 필요한 변수나 함수를 만드는 앞쪽 셀을 실행했는지 확인합니다. |
| ZIP 검색 결과가 0개 또는 여러 개임 | ZIP 업로드 여부를 확인하고 `ZIP_PATH`에 정확한 경로를 입력합니다. |
| 입력·설정이 기존 실험과 다르다는 오류 | 학습 조건을 바꿨다면 새 `RUN_NAME`으로 시작합니다. |
| Colab 연결이 끊김 | 같은 `RUN_NAME`과 설정으로 준비 셀부터 실행하고 저장 상태를 확인합니다. |
| 생성본이 한 군집에 모임 | 1차시의 **최종 TimeVAE 재학습(2000 epochs)** 셀을 실행했고 2차시가 그 결과 폴더를 불러왔는지 먼저 확인합니다. 그래도 몰리면 군집별 원본·생성본 수를 따로 확인하고 관찰 결과와 한계를 기록합니다. 강사가 안내하는 저장 결과 예시로 비교·해석을 이어갈 수 있습니다. |

## 결과 정리와 제출

### 매 차시 제출

**그날 실습한 Colab 노트북을 내려받아 아래 제출 폴더에 업로드합니다.**

📂 **[1차 단기교육 제출 폴더](https://drive.google.com/drive/folders/1AlhV8zvnyJK0Fy3-zo8LEyXWt4CvJ0nt?usp=sharing)**

1. 실습을 마친 뒤 Colab에서 **파일 → 다운로드 → .ipynb 다운로드**를 누릅니다.
2. 내려받은 파일 이름을 **`이름_N차시.ipynb`** 형식으로 바꿉니다. 예: `홍길동_1차시.ipynb`
3. 위 제출 폴더를 열고 파일을 끌어다 놓아 업로드합니다.

- 실행 결과(그래프·출력)와 기록란이 보이도록 **실행한 상태 그대로** 저장합니다.
- 같은 차시를 다시 제출할 때는 `홍길동_1차시_v2.ipynb`처럼 이름을 바꿔 올립니다.
- 4차시 결과 정리를 Word·PDF로 작성했다면 같은 폴더에 `이름_4차시.pdf`처럼 올립니다.

### 결과 정리

4차시 가이드에 따라 필요한 표·그래프와 해석을 정리합니다. 사용한 AI 프롬프트, 오류 수정 과정, 선택한 군집 수 또는 선정 보류 이유를 함께 기록하세요.

생성 시퀀스는 추가로 측정한 환자 수에 포함하지 않습니다. 군집 번호는 임상적 중증도 순서를 뜻하지 않습니다.


