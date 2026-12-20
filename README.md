# 골프 동작 분류 (putt / approach / half / full)

MediaPipe Pose로 뽑은 3D 관절 좌표(33개 × xyz)를 60프레임 창으로 잘라 MLP로 분류한다.
AI와 머신러닝 기말 프로젝트.

- 원본 영상과 데모 영상은 올리지 않았다. 관절 좌표(키포인트)만 들어 있다.
- 경로는 모두 이 폴더 기준 상대 경로다. 어느 위치에 내려받아도 아래 명령 그대로 실행된다.

## 1. 환경과 설치

Python 3.11 (3.11.18에서 확인)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

명령은 모두 이 README가 있는 폴더에서 실행한다.

## 2. 재실행 순서 (p1_2 → p2 → p3 → p4)

| 순서 | 명령 | 하는 일 | 만들어지는 것 |
|---|---|---|---|
| 1 | `python scripts/p1_2_post_processing.py` | 키포인트 높이 보정, Unity용 CSV (시각화용. 학습에는 쓰지 않음) | `data/processed/` |
| 2 | `python scripts/p2_create_dataset.py` | 준비 구간 잘라내기 + 60프레임 창 | `data/dataset/` |
| 3 | `python scripts/p3_train_mlp.py` | 학습 (학습 명령) | `checkpoints/best_mlp.pth` |
| 4 | `python scripts/p4_predict.py` | 영상 하나 예측 + viser 화면 | 터미널 출력, `data/output/` |

- 1번과 4번은 마지막에 viser 화면을 띄운다. 브라우저에서 http://localhost:8080 을 열어 보고, 끝낼 때는 터미널에서 Ctrl+C.
- 1번은 학습에 필요하지 않다. 건너뛰고 2번부터 실행해도 결과는 같다.
- `scripts/p1_create_raw_keypoints.py`(영상 → 키포인트)는 영상이 있어야 실행된다. 영상을 올리지 않았으므로 그 결과인 `data/raw_keypoints/`를 넣어 두었다. 직접 찍은 영상으로 해 보려면 `videos/{putt,approach,half,full}/{front,side,diagonal}/`에 넣고 실행한다.
- 학습된 모델(`checkpoints/best_mlp.pth`)이 들어 있으므로 학습 없이 4번이나 데모만 실행해도 된다.

## 3. 학습 명령

```bash
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
```

학습 영상 120개 전부로 30 epoch 학습하고 마지막 epoch을 `checkpoints/best_mlp.pth`에 저장한다 (seed 42, Adam 0.001, 배치 16, CrossEntropy). CPU로 1분 안팎.

Baseline(창 30, 잘라내기 없음) 모델은 `checkpoints/baseline_seq30_best_mlp.pth`에 있다.

## 4. 데모 실행 방법

학습에 쓰지 않은 테스트 영상의 키포인트로 실행한다.

```bash
# (가) 영상 하나의 예측과 뼈대 보기
python scripts/p4_predict.py data/test_keypoints/half/front__IMG_9548.npz

# (나) 프레임마다의 예측과 확신도 보기 (원본 뼈대와 다듬은 뼈대를 나란히 표시)
python scripts/view_compare.py test/half/front__IMG_9548
```

(나)에 넣을 수 있는 이름은 `test/동작/파일이름` 또는 `test2/동작/파일이름`이다 (`data/test_keypoints/`, `data/test2_keypoints/` 안의 파일, `.npz` 제외). 보고서와 데모 영상에 나온 영상은 아래와 같다.

| 이름 | 정답 | 영상 전체 예측 | 볼 것 |
|---|---|---|---|
| `test/putt/front__IMG_9531` | putt | putt | 스트로크가 끝난 뒤(3.3초 이후) 프레임 예측이 full로 바뀜 |
| `test/putt/diagonal__IMG_9533` | putt | putt | |
| `test/approach/front__IMG_9546` | approach | approach | |
| `test/approach/side__IMG_9537` | approach | approach | |
| `test/half/front__IMG_9548` | half | half | 스윙 초반 프레임은 approach |
| `test/half/side__IMG_9540` | half | half | |
| `test/full/front__IMG_9560` | full | full | |
| `test/full/diagonal__IMG_9558` | full | full | |
| `test/half/diagonal__IMG_9562` | half | half | 프레임 예측은 대부분 full |
| `test/half/front__IMG_9549` | half | approach (틀림) | 마지막 0.6초만 half |
| `test2/putt/side__ext_IMG_7460_2` | putt | approach (틀림) | 다른 사람 · 다른 장소 |

실행한 뒤 브라우저에서 http://localhost:8080 을 연다.

테스트 영상 전체를 제출한 모델로 예측해 맞힌 수 세기:

```bash
python scripts/test_eval.py            # 직접 찍은 테스트 30개  -> 29 / 30
python scripts/test_eval.py --test2    # 다른 사람 · 다른 장소 9개 -> 8 / 9
```

Unity 화면 (데모 영상에 쓴 것):

```bash
python scripts/make_demo_files.py      # data/demo/ 에 영상마다 뼈대 CSV(_post)와 프레임별 예측 CSV(_pred)를 만든다
```

`unity/`의 스크립트 세 개를 수업에서 받은 Unity 프로젝트의 같은 이름 파일 자리에 넣는다 (`ActionLabelOverlay.cs`는 새 파일). `BlazeDataExtraction`이 붙은 오브젝트에 `ActionLabelOverlay`를 추가하고 `Pred Folder`에 `data/demo/test` 경로를 적은 뒤, `_post.csv`를 불러와 재생하면 화면 왼쪽 위에 프레임별 예측이 표시된다.

## 5. 결과 요약

학습 영상 120개 안에서 잰 영상 단위 정확도 (세 방향을 섞어 4-fold, 10번 반복, 평가 1,200번)

| | Baseline (창 30) | 잘라내기만 | 창 60만 | 최종 (잘라내기 + 창 60) |
|---|---|---|---|---|
| 정확도 | 0.916 | 0.942 | 0.906 | 0.936 |
| 풀 → 하프 (200번 중) | 58 | 31 | 54 | 18 |
| 하프 · 풀 혼동 (양방향) | 76 | 45 | 82 | 30 |
| 퍼트 · 어프로치 혼동 | 0 | 4 | 3 | 20 |

학습에 쓰지 않은 테스트 영상 (제출한 모델)

| | 맞힌 수 | 틀린 영상 |
|---|---|---|
| 직접 찍은 30개 | 29 / 30 | 정면 하프 → 어프로치 |
| 다른 사람 · 다른 장소 9개 | 8 / 9 | 측면 퍼트 → 어프로치 |

- 분명한 효과가 있었던 것은 준비 구간 잘라내기다 (10번 모두 Baseline보다 높음).
- 하프 · 풀 혼동은 줄었지만 퍼트 · 어프로치 혼동이 새로 생겼고, 고치지 못했다.
- 테스트 영상은 수가 적어 Baseline과의 차이를 가릴 수 없었다 (Baseline: 30개 평균 0.944, 9개 중 9개). 모델은 학습 영상 120개 안에서 잰 결과로 골랐다.
- 한계: 학습 영상 120개 중 81개가 한 사람이다. 사람을 통째로 빼고 학습하면 0.60 ~ 0.70이다.

## 폴더 구성

```
scripts/
  p1_create_raw_keypoints.py   영상 -> 키포인트 (영상이 있어야 실행됨)
  p1_2_post_processing.py      키포인트 높이 보정 (시각화용)
  p2_create_dataset.py         준비 구간 잘라내기 + 60프레임 창
  p3_train_mlp.py              학습
  p4_predict.py                영상 하나 예측 + viser
  swing_crop.py                준비 구간 잘라내기 (p2, p4가 불러 씀)
  test_eval.py                 테스트 영상 전체 예측
  view_compare.py              프레임별 예측을 보는 viser 뷰어
  make_demo_files.py           Unity 데모용 뼈대 · 예측 CSV 만들기
  vis_postprocess.py, golf_rules.py   뷰어 화면용 뼈대 다듬기 (모델 입력에는 쓰지 않음)
utils/        viser 뷰어
unity/        Unity 시각화 스크립트 (예측 패널 ActionLabelOverlay.cs, 수정한 BlazeDataExtraction.cs · BlazePoseDataFile.cs)
data/
  raw_keypoints/{approach,full,half,putt}/   학습 영상 120개의 키포인트 (파일 이름 앞이 촬영 방향)
  test_keypoints/, test2_keypoints/          테스트 영상 30개 + 9개의 키포인트 (학습에 쓰지 않음)
  dataset/                                   p2가 만든 학습용 창
  manifest_train.csv, test_manifest.csv, test2_manifest.csv   영상별 라벨 · 방향
checkpoints/  best_mlp.pth (최종), baseline_seq30_best_mlp.pth (Baseline)
```
