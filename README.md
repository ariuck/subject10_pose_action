# Pose-based Action Recognition — 데이터 파이프라인과 모델 실험

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO11n--pose-111F68?style=flat-square&logo=yolo&logoColor=white)
![ByteTrack](https://img.shields.io/badge/ByteTrack-tracking-555555?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)

> [포트폴리오 홈](https://github.com/ariuck) · **이 모델을 웹 서비스로 배포한 프로젝트: [vision_action_platform](https://github.com/ariuck/vision_action_platform)** · 같은 동작의 3D 모션캡처: [vicon_fastapi](https://github.com/ariuck/vicon_fastapi)

YOLO Pose로 찾은 관절을 Feature로 바꾸고, 시간 변화를 Random Forest로 분류해 **무인 상점 이상행동 17개**를 인식하는 프로젝트입니다.
6개 일상 동작 샘플로 파이프라인을 먼저 검증한 뒤, 팀원 5명이 직접 촬영한 영상(17동작 × 정면 · 측면 · 후면)에 적용했습니다.

영상 촬영은 팀원 5명이 함께 했고, **데이터 정리 · QA, Feature 설계, 모델 학습 · 평가, 실시간 · 다중 인물 인식은 직접 구현**했습니다.
막혔던 문제와 해결 과정은 [`reports/improvement_log.md`](reports/improvement_log.md)에 날짜순으로 기록했습니다.

![전체 흐름](docs/images/pipeline_overall.png)

## 핵심 결과

| 항목 | 결과 |
|---|---|
| 데이터 | 170개 영상 · 70,159 Frame 중 Pose 성공 **99.7%**, 자동 QA + 직접 확인으로 170개 승인 (+ 후면 85개) |
| Feature 설계 | 측면 눕기에서 어깨 폭 정규화 붕괴(차이 8.199) → **상체 길이 정규화로 0.438**, 팀 Feature 7개 추가로 Validation 오답 **13 → 9** |
| 동작 분류 (17개) | 처음 보는 사람 기준(5명 교차 평가) **0.635 → 0.761** (후면 추가) → 서비스 단계에서 **0.881** |
| 실시간 인식 | 처음 보는 사람 영상 Raw 예측 20/26 정답, Threshold 조정으로 Stable 일치 0 → **0.65** |
| 다중 인물 | ByteTrack Track ID별 Feature Buffer · 상태 관리, 가림 시 ID 재연결 분석 |

## 파이프라인

```mermaid
flowchart TB
    subgraph data["데이터"]
        vid["촬영 영상<br/>5명 × 17동작 × 정면·측면·후면"]
        kp["YOLO11n-pose<br/>17 Keypoint + Confidence"]
        qa["자동 QA → 직접 확인<br/>AUTO_PASS 166 / CHECK 4 → 170 승인"]
        seg["동작 구간 표시<br/>in_action"]
    end

    subgraph feat["Feature"]
        norm["Hip Center 이동<br/>+ 상체 길이 정규화"]
        f45["45-D Frame Feature<br/>좌표 34 + 관절각도 4 + 팀 Feature 7"]
        seq["30 Step Resampling<br/>→ 1,350 Feature"]
    end

    subgraph model["학습 · 평가"]
        split["사람 단위 Split<br/>Train S01~S03 · Val S04 · Test S05"]
        rf["Random Forest 300 Tree<br/>Macro F1로 조건 선택"]
        loso["5명 교차 평가 (LOSO)"]
    end

    subgraph rt["실시간"]
        win["Sliding Window 5초<br/>0.25초마다 예측"]
        stab["Confidence Threshold<br/>+ 5개 중 3표 안정화"]
        trk["ByteTrack<br/>Track ID별 Buffer"]
    end

    vid --> kp --> qa --> seg --> norm --> f45 --> seq --> split --> rf --> loso
    rf --> win --> stab
    trk --> win
```

## 1. Pose 추론과 품질 분석

```text
JPG / MP4 / Phone Camera → YOLO Pose → Person BBox → COCO 17 Keypoint → Confidence → 조건별 · Frame별 품질 비교
```

| 촬영 조건 | 평균 Keypoint Confidence | LOW 관절 |
|---|---|---|
| 정면 | 0.96~0.98 | 거의 없음 |
| 측면 | 0.82~0.86 | 거의 모든 Frame 4개 (반대쪽 눈 · 귀 · 손목) |
| 먼 거리 (BBox 면적 절반) | 0.971 | 거의 그대로 |
| 바닥에 눕기 · 엎드리기 | 0.724 | 최대 11개 |

- 품질에는 **거리보다 방향**이 더 큰 영향을 줬습니다.
- 벽에 붙어 웅크린 장면은 1,512 Frame 중 171 Frame에서 사람을 찾지 못했습니다 — 팀 동작에 바닥 자세가 많아 이후에도 따로 확인했습니다.
- 측면에서 가려진 팔이 Threshold 0.30에서는 앞쪽 팔 위에 겹쳐 그려졌고, 0.50으로 올리면 걸러졌습니다.

## 2. Feature 설계 — 관절각도 · 정규화 · 팀 Feature

**정규화 효과 확인**

| 비교 | Pixel 평균 거리 | 정규화 후 |
|---|---:|---:|
| 같은 사람 · 같은 자세, 가까이 / 멀리 | 163.60 | 0.086 |
| 다른 사람 · 비슷한 팔 올리기 | 69.40 | 0.339 |
| 왼팔 vs 오른팔 올리기 (좌우 반전 후) | — | 0.609 → 0.121 |

좌우 반전은 x 부호만 바꾸면 안 되고 **Left / Right 관절 번호도 교환**해야 했습니다.

**Confidence가 높은데 위치가 틀린 관절** — 허리를 숙인 측면 사진에서 왼팔꿈치 · 손목이 오른팔 위에 겹쳐 찍혔는데 Confidence는 0.817 / 0.884였습니다. Confidence 검사로는 걸러지지 않아, 한쪽 관절이 반대쪽 팔다리 선에 거의 붙어 있으면(overlap < 0.05) 낮은 쪽 각도를 SKIP하는 검사를 추가했습니다. ([기록](reports/day03/bend_pose_left_right_check.md))

**어깨 폭 정규화가 무너진 문제** — 팀 동작에 적용하자 두 가지가 막혔습니다.

1. 무릎 각도로 서기(161~173°)와 눕기(159~164°)를 구분하지 못함 — 누워도 다리는 펴져 있음
2. 측면 눕기에서 두 어깨가 겹쳐 어깨 폭이 18.99px까지 줄어, 같은 자세인데 가까이 / 멀리 차이가 **8.199**로 튐

어깨는 옆에서 겹치지만 **어깨-골반 길이(상체 길이)는 옆에서도 유지**되므로 기준을 바꿨습니다.

| 상체 길이 정규화 | 차이 |
|---|---:|
| 눕기, 가까이 / 멀리 | 0.438 |
| 서기, 가까이 / 멀리 | 0.167 |
| 눕기 vs 서기 | **1.209** |

각도 대신 직접 만든 **팀 Feature 7개**:

| Feature | 구분하려는 동작 |
|---|---|
| `torso_tilt_deg` · `bbox_aspect_ratio` · `hip_floor_height` | 눕기 · 쓰러짐 (뒤로 넘어지기: 상체 기울기 약 7° → 77~93°) |
| `left/right_ankle_speed` | 차기 |
| `left/right_wrist_speed` | 던지기 · 두드리기 |

60 FPS에서는 인접 Frame 속도가 관절 떨림에 크게 튀어, **0.1초(6 Frame) 간격 + 상체 길이 정규화**로 계산했습니다.

## 3. Sequence Dataset 구축

```text
S0x_A0nn_T0t.mp4 (실명 대신 S01~S05) → Clip Manifest → Keypoint Dataset (Pixel 좌표 + Confidence + BBox)
→ 자동 QA (AUTO_PASS 166 / CHECK 4) → 직접 확인 (PASS 170) → 동작 구간 표시 → 45-D Sequence 170개
```

- Pose 성공 69,926 / 70,159 Frame (99.7%), 실패는 모두 바닥에서 몸을 말거나 엎드린 장면
- 같은 동작의 정면 · 측면 결과가 같은 이름으로 저장돼 서로 덮어씀 → Label에 `_front` / `_side` 구분
- 휴대폰 영상은 메타데이터 Frame 수가 실제보다 1~6개 많아 마지막 Frame에서 멈춤 → **실제로 읽히는 Frame 기준**으로 수정
- 뒤로 / 앞으로 넘어지기는 시작 · 끝 자세가 같고 **중간에만 차이** (골반이 1초에 190px 하강 vs 380px 전진) — 단일 Frame이 아니라 Sequence가 필요한 이유를 데이터로 확인

보고서: [`team03_data_preparation_report.md`](reports/team_projects/team03/team03_data_preparation_report.md)

## 4. 데이터 QA와 사람 단위 Split

- 샘플 데이터 자동 QA에서 CHECK 5개 → 원본을 열어 보니 **옷걸이에 걸린 외투를 두 번째 사람으로 인식**한 것. 숫자만 믿었으면 멀쩡한 Clip 5개를 버릴 뻔했습니다.
- Frame 단위 무작위 Split은 모든 사람 · 모든 Clip이 Train과 Test 양쪽에 들어감 → 같은 사람의 동작을 외워도 점수가 잘 나옴
- 알고 싶은 것은 **"처음 보는 사람의 동작도 맞히는가"** 이므로 사람 단위로 나눔: Train S01~S03 (102) / Validation S04 (34) / Test S05 (34)
- 측면 영상은 반대쪽 관절이 가려져 QA에 자주 걸려, 판단용 참고 열 3개를 추가해 CHECK 원인을 바로 볼 수 있게 했습니다.

## 5. 동작 분류 모델 실험

```text
Keypoint CSV → Frame Feature → 30 Step Resampling → Random Forest (300 Tree) → Validation → 오분류 분석 → Feature 비교 → Final Test
```

학습 Clip이 102개로 적고, Feature 중요도를 확인하며 직접 설계하기 위해 Random Forest로 시작했습니다. 17개 동작을 같은 무게로 보도록 **Macro F1**로 조건을 골랐습니다.

**한 번에 한 조건만 바꿔 Validation(S04) 비교**

| 조건 | Feature | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Baseline (38-D) | 1,140 | 0.6176 | 0.6235 |
| Static (가운데 Frame) | 38 | 0.6471 | 0.6020 |
| 좌표만 | 1,020 | 0.6176 | 0.5905 |
| **팀 45-D** | 1,350 | 0.7353 | **0.7196** |
| 동작 구간만 | 1,140 | 0.7353 | 0.7098 |
| 정면만 / 측면만 | 1,140 | 0.7647 / 0.5882 | 0.7157 / 0.4902 |

![조건별 · Feature 단계별 Validation Macro F1](docs/images/team03_validation_comparison.png)

- Feature를 한 단계씩 늘리자 자세 3개 → 0.678, 발목 속도 → 0.710, 손목 속도 → 0.720으로 상승
- "동작 구간만"도 오답 9개였지만, **실시간에서는 동작 시작 · 끝을 미리 알 수 없어** 채택하지 않음

**Final Test (S05)**: 45-D Accuracy 0.6471 / Macro F1 0.6020 (기본 38-D 0.5882 / 0.5652)

<img src="docs/images/team03_test_confusion_45d.png" alt="45-D 모델 Test Confusion Matrix" width="600">

틀린 12개 중 대부분이 팔 · 다리를 쓰는 서서 하는 동작 → 몸통 박치기로 몰림. 밀치기 · 잡고 흔들기 · 샷건은 **자세만 보면 거의 같고, 실제 차이는 앞에 있는 물체**였습니다.

**한 사람 점수를 믿지 않기** — Validation 0.7353 vs Test 0.6471. 사람 번호를 다시 정하기 전에는 같은 방법으로 Test 0.7647이었습니다. **Test하는 사람에 따라 10%p 넘게 달라져** 5명 교차 평가로 바꿨습니다.

| 45-D Train 구성 (사람 · 동작당) | 5명 평균 Accuracy | 후면 | 평균 Confidence |
|---|---:|---:|---:|
| 정면 + 측면 | 0.635 | 0.282 | 0.290 |
| + 후면 | **0.761** | **0.765** | 0.303 |
| + 후면 + 측면 좌우 반전 | 0.753 | 0.718 | **0.325** |

- 후면 데이터가 가장 큰 효과 — 5명 모두 상승
- 측면 반전은 정확도 차이(−0.008)가 사람 간 차이(약 0.05)보다 작아 효과 없음으로 판단, 정확도가 같고 Confidence가 높은 구성을 서비스 모델로 선택
- 이후 동작 구간 학습 · 결정적인 순간 특징 · 증강 · ExtraTrees로 **0.881**까지 개선 ([vision_action_platform](https://github.com/ariuck/vision_action_platform#모델-성능을-올린-과정))

상세: [`model_improvement.md`](reports/team_projects/team03/model_improvement.md) · [`augmentation_hflip.md`](reports/team_projects/team03/augmentation_hflip.md)

## 6. 실시간 Sliding Window 인식

```text
Saved MP4 / Phone Camera → YOLO Pose → Frame Feature → 최근 5초 Window (80% 이상 차면 예측)
→ 30 Step → Random Forest (0.25초마다) → Confidence Threshold (미만 UNKNOWN) → 최근 5개 중 3표 → Stable Action
```

학습에 쓰지 않은 사람의 "바닥에 앉기" 영상(10.9초):

| Threshold | UNKNOWN 비율 | Stable 일치 | Raw 정답 |
|---:|---:|---:|---:|
| 0.55 (기본) | 1.00 | 0.00 | 20 / 26 |
| **0.20** | 0.35 | **0.65** | 20 / 26 |

- 모델은 26번 중 20번을 맞게 봤지만, 17개 동작으로 투표가 나뉘어 Confidence가 0.12~0.34 → 기본 기준에서 전부 보류
- 실제 Confidence 범위(평균 0.25)에 맞춰 Threshold만 0.20으로 바꾸자 5.9~10.1초 구간이 안정적으로 인식, 틀린 Raw 6개(0.12~0.18)는 걸러짐
- 처리 속도: 640×480 영상 37 FPS, 1080×1920 영상 22 FPS

상세: [`mini_challenge_summary.md`](reports/day07/challenge/team03/mini_challenge_summary.md) · [`runtime_comparison.md`](reports/day07/runtime_comparison.md) · [`fps_test.md`](reports/day07/fps_test.md)

## 7. 다중 인물 Tracking

```text
Video / Camera → YOLO Pose + ByteTrack → Track ID → ID마다 Feature Buffer · 5초 Window · 안정화 → ID별 Action
```

| 2인 상호작용 영상 | Frame | Unique ID | 두 ID 동시 검출 | 추가 ID |
|---|---:|---:|---:|---:|
| 악수 | 30 | 2 | 1.00 | 0 |
| 포옹 | 33 | 4 | 0.55 | 2 |
| 발차기 | 18 | 2 | 1.00 | 0 |

- 흔들린 것은 빠른 발차기가 아니라 **몸이 겹친 포옹** — 뒤에 가려진 사람의 ID가 33 Frame 중 17 Frame에서 사라짐
- ID 4개라는 숫자만 보면 ID Switch처럼 보이지만, 결과 영상을 직접 확인하니 원래 번호가 다시 붙음 → **Track Lost 후 재연결 + 낮은 Confidence 중복 Track**으로 판단
- 새 ID는 WARMING_UP부터, 2초 넘게 안 보이면 상태 삭제 — 잠깐 가려진 사람의 Buffer를 바로 지우지 않도록 설계

상세: [`id_switch_cases.md`](reports/day08/id_switch_cases.md)

## 한계와 다음 단계

- **물체와 닿는 동작끼리 혼동** — 밀치기는 Validation · Test 모두 한 번도 맞히지 못함. 키오스크 · 기계 위치(ROI · 객체 검출)와 손-물체 거리 Feature가 필요
- **정면 카메라의 누운 자세** — 측면은 BBox 비율 · 골반 높이로 잘 갈리지만 정면에서는 약함
- **정상 행동 데이터 없음** — 이상행동 17개만 학습해 "정상 vs 이상"은 판단할 수 없음
- **사람 5명** — 교차 평가에서도 사람별 정확도 0.69~0.82로 차이가 큼
- **짧은 동작** — 5초 Window가 4초를 채워야 예측을 시작해 짧은 두드리기 · 던지기를 놓침
- **시계열 모델 미비교** — LSTM 등과는 아직 비교하지 않음

## 실행

```bash
git clone https://github.com/ariuck/subject10_pose_action.git
cd subject10_pose_action
uv sync                       # pyproject.toml (ultralytics, opencv, scikit-learn, lap …)
```

| 단계 | 위치 |
|---|---|
| 설정 (Split · Baseline · Realtime · Multi-person) | [`configs/`](configs) |
| 팀 Feature | `src/team_features.py` |
| 다중 인물 상태 관리 | `src/multi_person_utils.py` |
| 팀 데이터 QA · Feature · 학습 · 실시간 | `scripts/team03/` |
| 학습된 모델 정보 (Feature 순서 · 학습 정보) | `artifacts/team03/day06/` |
| 분석 기록 | [`reports/`](reports) · [`improvement_log.md`](reports/improvement_log.md) |

촬영 영상 · Keypoint 원본 · 모델 가중치는 개인정보와 용량 때문에 저장소에 포함하지 않습니다. 사람은 실명 대신 S01~S05로 표기했습니다.

## 환경

Python 3.12 · PyTorch 2.15 + CUDA 13.2 (RTX 3060) · Ultralytics 8.4 (YOLO11n-pose) · OpenCV 5.0 · scikit-learn 1.9 · pandas · NumPy · Matplotlib · WSL2 Ubuntu · uv
