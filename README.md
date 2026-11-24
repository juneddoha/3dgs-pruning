# 3D Gaussian Splatting Pruning 비교

Bonsai 사전 학습 모델에서 Random, Opacity, Importance 방식으로 Gaussian을 제거하고, 75%, 50%, 25% 유지율에서 파일 크기와 렌더링 품질·속도를 비교한다. 실험에는 원본 1개와 경량화 모델 9개를 사용한다.

## 입력과 실행

[Bonsai 데이터 폴더](https://huggingface.co/datasets/Kyungwan/3dgs-svraster-demo/tree/main/scenes/bonsai)에서 `3dgs.ply`와 `alignment.runtime.json`을 받아 `data/`에 둔다. 이번 실행에 사용한 `data/3dgs.ply`의 SHA-256은 `75fa3b54517654551df7faf25f776bf7d967636e41b307e7258b722eb3c0fe0f`이다.

Windows PowerShell에서 프로젝트 루트를 기준으로 실행한다. 이번 노트북 실행에는 Python 3.8.3과 기존 NumPy 1.18.5를 사용했다. NumPy가 없는 환경에서는 `python -m pip install -r requirements.txt`로 설치한다.

```powershell
python -B src/inspect_ply.py data/3dgs.ply
python -B -m unittest discover -s tests -v
python -B src/run_experiments.py data/3dgs.ply
```

배치 실행은 `outputs/models/`에 모델 9개, `outputs/pruning_results.csv`에 원본을 포함한 10행을 기록한다. 결과가 이미 있으면 새 폴더를 지정해 재실행한다.

```powershell
python -B src/run_experiments.py data/3dgs.ply --output-dir outputs/repeat
```

단일 모델 생성이 필요하면 다음과 같이 실행한다. 출력 파일의 부모 폴더가 있어야 한다.

```powershell
python -B src/pruning.py data/3dgs.ply outputs/random_50_check.ply --method random --keep-percent 50
```

## PLY 분석과 모델 생성 결과

원본은 168,043,405바이트이며, 1,581바이트 헤더와 677,588개의 248바이트 레코드로 구성된다. `binary_little_endian 1.0` 포맷의 `vertex` 요소 하나에 위치 3개, 법선 3개, 색상 SH 계수 48개, 불투명도 1개, 스케일 3개, 회전 4개를 모두 32비트 실수로 저장한다. 검사 명령으로 전체 이름과 타입을 확인할 수 있다.

헤더에는 OpenSplat의 30,000번째 반복에서 내보냈다는 주석이 있다. OpenSplat의 저장 및 렌더링 코드와 실제 값 범위를 대조해 불투명도는 logit, 스케일은 로그값으로 처리했다. 실제 레코드의 모든 필드를 검사한 결과 NaN과 Inf는 0개였다. [OpenSplat 소스](https://github.com/WebODM/OpenSplat/blob/main/model.cpp)

- Random은 seed 42로 생성한 하나의 순열을 세 유지율에서 재사용한다.
- Opacity는 logit을 내림차순으로 정렬한다.
- Importance는 `alpha × (sx × sy × sz)^(2/3)`를 로그 공간에서 계산해 내림차순으로 정렬한다.

유지 개수는 `floor(N × 유지율)`이다. 점수가 같으면 원본 순서가 앞선 레코드를 우선한다. 원본을 읽기 전용으로 메모리 매핑하고, 선택된 레코드를 원본 순서로 묶어서 쓴다. 출력 PLY를 다시 열고 헤더와 본문이 기대값과 바이트 단위로 일치하는지 검사한다.

| 유지율 | Gaussian 수 | 모델당 크기 (바이트) |
| ---: | ---: | ---: |
| 100% | 677,588 | 168,043,405 |
| 75% | 508,191 | 126,032,949 |
| 50% | 338,794 | 84,022,493 |
| 25% | 169,397 | 42,012,037 |

세 방법의 유지 개수와 레코드 너비가 같으므로 같은 유지율에서 파일 크기도 같다. CSV의 `rank_seconds`는 방법별 공유 순위 계산 시간이고, `write_verify_seconds`는 모델별 선택, 저장 및 검증 시간이다.

## 데스크탑 렌더링

`alignment.runtime.json`에는 3DGS 모델에서 COLMAP 월드로의 변환과 기준 카메라 1개가 있다. 데스크탑에서 원본 로딩과 기준 카메라 적용을 검증한 뒤, 같은 카메라·해상도·렌더러 설정으로 10개 모델의 이미지와 FPS를 수집한다. PSNR은 같은 시점의 원본 렌더링을 기준으로 계산한다. 현재 확인된 결과는 PLY 구조, 유지 개수, 파일 크기, Pruning 실행 시간이다. 렌더링 호환성, PSNR 및 FPS는 데스크탑 검증이 남아 있다.
