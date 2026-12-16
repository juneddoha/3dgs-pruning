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

## 최종 실험 환경과 측정 방법

| 항목 | 조건 |
| --- | --- |
| 장면 및 모델 | Bonsai, 원본 1개와 경량화 모델 9개 |
| 데스크탑 | AMD Ryzen 5 7500F, NVIDIA RTX 4070 SUPER (12 GB), DDR5 |
| 렌더러 및 브라우저 | SuperSplat v3.9.2, Chrome |
| 모니터 주사율 | 180 Hz |
| 화질 평가 | View01·View02 고정 카메라, 1280×720 PNG |
| 성능 평가 | View01 고정 카메라, 1278×1171 뷰포트, 모델 한 개씩 로딩 |
| 성능 표본 | 모델 로딩 후 5초 워밍업, 이후 10초 간격으로 3회 기록 |

- **PSNR**은 각 시점의 `original.png`를 기준으로 전체 8비트 RGB 픽셀의 MSE에서 `10 × log10(255² / MSE)`로 계산한다. 리사이즈와 크롭 없이 평가하며 알파 채널은 제외한다. 평균 PSNR은 두 시점의 dB 값의 산술평균이다. 원본의 자체 비교 값은 `inf`로 기록한다.
- **FPS, GPU Median, GPU P95**는 각 회차에 기록한 값을 모델별로 산술평균하고 표본 표준편차(`n−1`, `n = 3`)를 계산한다. GPU P95 평균은 회차별 P95 세 값의 산술평균이다.
- **GPU 처리 시간 감소율**은 `(원본 평균 시간 − 모델 평균 시간) / 원본 평균 시간 × 100`이다. **GPU 시간 기준 속도 향상 배수**는 `원본 평균 시간 / 모델 평균 시간`이다. Median과 P95 각각 같은 통계량끼리 비교한다. 배수는 GPU 프레임 시간의 비율로 해석한다.

## 최종 결과와 한계

- **실측 FPS는 모든 모델과 회차에서 180이었다.** 모니터의 180 Hz와 일치하므로 주사율 상한의 영향을 받은 것으로 해석한다. GPU 중앙값의 3회 평균은 원본 2.49 ms에서 경량화 모델 1.68–2.29 ms로 줄었다. 감소율은 8.03–32.53%, GPU 시간 기준 배수는 1.09–1.48배다. P95의 3회 평균은 원본 2.71 ms에서 1.70–2.40 ms로 줄었고, 감소율은 11.44–37.27%, GPU 시간 기준 배수는 1.13–1.59배다.
- **Random 25%는 GPU 중앙값과 P95가 가장 짧았다.** 각각 1.68 ms와 1.70 ms를 기록했고, 평균 PSNR은 16.61 dB였다. **Opacity 75%는 평균 PSNR이 가장 높았다.** 39.72 dB에서 GPU 중앙값 2.08 ms를 기록해 원본보다 16.60% 짧았다. Opacity 50%는 29.64 dB, 1.79 ms였다.
- 같은 유지율에서 세 방법의 Gaussian 개수와 PLY 크기는 같다. 코드는 순위 상위 `floor(N × 유지율)`개의 고정 폭 레코드를 원본 속성 그대로 기록한다. Opacity는 불투명도 기준이고, Importance는 불투명도에 3축 스케일로 계산한 크기 항을 곱한다. Importance 모델의 평균 GPU 중앙값은 세 유지율 모두 Opacity보다 길었다. 더 큰 Gaussian에 가중치를 주는 선택이 화면에서 처리할 픽셀 수에 영향을 줬을 가능성이 있다. 이번 측정은 화면 점유 면적과 GPU 단계별 비용을 따로 집계하지 않아 원인을 분리할 수 없다. [Pruning 구현](src/pruning.py#L43)
- 두 시점의 평균 PSNR은 세 유지율 모두 Opacity가 가장 높았다. View02의 25% 유지율에서는 Importance가 Opacity보다 1.38 dB 높아, 강한 Pruning에서 시점에 따라 순위가 바뀌었다.
- 화질은 Bonsai 한 장면의 두 고정 시점과 원본 모델 렌더링을 기준으로 평가했다. 성능 비교는 View01 고정 시점, 지정된 뷰포트 크기, 모델당 세 표본에 한정된다. 두 지표를 함께 그린 그래프에서 PSNR은 두 시점 평균이고 GPU 시간은 View01 측정값이다.

## 결과 파일과 재현

- [FPS 및 GPU 시간 원본 CSV](outputs/fps_results.csv) — 모델 10개, 모델당 3회
- [View01·View02 PSNR CSV](outputs/view01_view02_psnr.csv)
- [최종 실험 CSV](outputs/final_results.csv) — 모델별 Pruning·PSNR·FPS·GPU 결과 통합
- 보고서용 PDF 그래프 — [평균 PSNR](outputs/graphs/final/mean_psnr_by_retention.pdf), [GPU 처리 시간](outputs/graphs/final/gpu_time_by_retention.pdf), [PLY 크기](outputs/graphs/final/ply_size_by_retention.pdf), [PSNR과 GPU 시간 비교](outputs/graphs/final/psnr_gpu_tradeoff.pdf)

NumPy, Pillow, ReportLab이 설치된 환경에서 프로젝트 루트 기준으로 실행한다. 각 명령은 현재 입력을 읽고 출력만 지정한 폴더에 기록한다.

```powershell
python -B src/evaluate.py --view both --output-dir outputs/psnr_recheck
python -B src/summarize_experiments.py --output-dir outputs/final_recheck
```
