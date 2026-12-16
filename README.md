# 3D Gaussian Splatting Pruning

사전 학습된 3D Gaussian Splatting(3DGS) 모델에서 Gaussian을 얼마나 줄일 수 있는지, 그리고 그때 화질과 GPU 프레임 시간이 어떻게 달라지는지 비교했다. Bonsai 장면에 **Random, Opacity, Importance Pruning**을 직접 구현하고, 세 가지 유지율(25%, 50%, 75%)에서 원본과 경량화 모델 9개를 평가했다.

**Opacity 50%**는 Gaussian을 절반으로 줄여 PLY 크기를 **168.04 MB에서 84.02 MB**로 줄였다. 두 시점 평균 PSNR은 **29.64 dB**였고, View01의 GPU 중앙 프레임 시간은 **2.49 ms에서 1.79 ms로 감소(28.11%)**했다. 모든 모델의 관측 FPS는 180으로 동일했다.

[YouTube 시연 영상](https://youtu.be/yYIw5J6ivb8) · [최종 실험 결과 CSV](outputs/final_results.csv)

## 시스템 흐름

![원본 PLY 로딩부터 Pruning, 렌더링, 실험 결과 통합까지의 흐름](outputs/figures/system_pipeline.svg)

## 렌더링 비교

아래는 동일한 View01 카메라에서 원본과 세 가지 50% 유지율 모델을 비교한 이미지다. 50% 모델의 PLY 크기는 모두 84.02 MB다.

| 원본 | Random 50% |
| :---: | :---: |
| ![View01 원본](outputs/renders/view01/original.png) | ![View01 Random 50%](outputs/renders/view01/random_50.png) |
| **Opacity 50%** | **Importance 50%** |
| ![View01 Opacity 50%](outputs/renders/view01/opacity_50.png) | ![View01 Importance 50%](outputs/renders/view01/importance_50.png) |

[View01 전체 렌더링](outputs/renders/view01) · [View02 전체 렌더링](outputs/renders/view02)

## 실험 결과

| 모델 | Gaussian 수 | PLY 크기 | 평균 PSNR | GPU 중앙 프레임 시간 |
| :--- | ---: | ---: | ---: | ---: |
| Original | 677,588 | 168.04 MB | 기준 이미지 | 2.49 ms |
| Opacity 75% | 508,191 | 126.03 MB | 39.72 dB | 2.08 ms |
| Opacity 50% | 338,794 | 84.02 MB | 29.64 dB | 1.79 ms |
| Random 25% | 169,397 | 42.01 MB | 16.61 dB | 1.68 ms |

MB는 1,000,000바이트 기준이다. Opacity 75%는 평균 PSNR이 가장 높았고, Random 25%는 GPU 중앙 프레임 시간이 가장 짧았다. Opacity는 세 유지율 모두에서 두 시점 평균 PSNR이 가장 높았다. View02의 25%에서는 Importance가 Opacity보다 1.38 dB 높았다.

![평균 PSNR과 View01 GPU 중앙 프레임 시간의 관계](outputs/graphs/final/psnr_gpu_tradeoff.png)

[유지율별 평균 PSNR](outputs/graphs/final/mean_psnr_by_retention.png) · [유지율별 GPU 프레임 시간](outputs/graphs/final/gpu_time_by_retention.png)

- **화질**은 두 고정 시점의 1280×720 렌더링에서 원본 모델 이미지를 기준으로 전체 RGB 픽셀 PSNR을 계산하고, 두 dB 값의 산술평균을 사용했다.
- **성능**은 SuperSplat v3.9.2와 Chrome에서 AMD Ryzen 5 7500F 및 RTX 4070 SUPER로 측정했다. View01, 1278×1171 뷰포트에서 모델을 하나씩 로딩한 뒤 5초간 워밍업하고 10초 간격으로 세 번 기록했다. 표는 세 회차의 GPU 중앙 프레임 시간 평균이다. CSV에는 회차별 값과 평균, P95, 표본 표준편차를 제공한다.
- **해석 범위**는 Bonsai 한 장면, 화질 두 시점, 성능 한 시점이다. 관측 FPS 180은 모니터의 180 Hz와 일치한다. 위의 28.11%는 측정한 GPU 프레임 시간 감소율이다.

[Pruning CSV](outputs/pruning_results.csv) · [View01 PSNR](outputs/view01_psnr.csv) · [두 시점 PSNR](outputs/view01_view02_psnr.csv) · [회차별 성능 CSV](outputs/fps_results.csv)

## 구현

| 방법 | Gaussian 순위 계산 |
| :--- | :--- |
| Random | 시드 42의 순열을 생성하고 모든 유지율에서 같은 순열을 사용한다. |
| Opacity | 저장된 opacity logit을 내림차순 정렬한다. Sigmoid는 단조 증가하므로 실제 불투명도로 정렬한 것과 순서가 같다. |
| Importance | 불투명도 `α`와 스케일 `sₓ, sᵧ, s_z`를 사용해 `α × (sₓ × sᵧ × s_z)^(2/3)`의 순위를 구한다. 저장된 log-scale과 `logaddexp`를 사용해 로그 공간에서 계산한다. |

이 데이터의 PLY는 248바이트 Gaussian 레코드로 구성된다. 입력을 NumPy `memmap`으로 읽고, `floor(N × 유지율)`개의 레코드를 선택한다. 점수가 같은 경우 원본 순서를 유지한다. 선택한 레코드를 원본 순서로 저장하고 생성된 PLY를 다시 열어 헤더와 본문을 바이트 단위로 검증한다. 같은 유지율이면 모든 방법의 레코드 수와 크기가 동일하다.

[PLY 파서](src/inspect_ply.py) · [Pruning 구현](src/pruning.py) · [배치 실행](src/run_experiments.py) · [합성 PLY 테스트](tests/test_pruning.py)

## 실행과 재현

아래 명령은 저장소 루트에서 실행한다. 최초 Pruning 실험에는 Windows에서 Python 3.8.3과 NumPy 1.18.5를 사용했다.

### 설치 및 테스트

```powershell
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

단위 테스트는 합성 PLY를 사용한다.

### Bonsai 모델 생성

배포처에서 Bonsai의 `3dgs.ply`를 내려받아 `data/3dgs.ply`에 둔다. 이번 실험에 사용한 파일의 SHA-256은 `75fa3b54517654551df7faf25f776bf7d967636e41b307e7258b722eb3c0fe0f`다. [Bonsai 모델 다운로드](https://huggingface.co/datasets/Kyungwan/3dgs-svraster-demo/tree/main/scenes/bonsai)

```powershell
python -B src/inspect_ply.py data/3dgs.ply
python -B src/run_experiments.py data/3dgs.ply --output-dir outputs/repeat
```

이 명령은 `outputs/repeat/models/`에 모델 9개와 `outputs/repeat/pruning_results.csv`를 생성한다. 해당 경로에 결과물이 이미 있으면 새 출력 디렉터리를 지정한다.

### 저장된 렌더링과 측정값 재분석

```powershell
python -B src/evaluate.py --view both --output-dir outputs/psnr_recheck
python -B src/summarize_experiments.py --output-dir outputs/final_recheck
```

첫 명령은 저장된 PNG 20개와 Pruning CSV로 PSNR을 재계산한다. 두 번째 명령은 저장소에 포함된 두 시점 PSNR CSV와 회차별 성능 CSV를 읽어 최종 CSV와 PDF 그래프를 재생성한다. 출력 경로에 이전 결과물이 있으면 새 경로를 지정한다.

SuperSplat 프로젝트에 저장된 카메라 설정은 아래와 같다. 렌더링을 다시 할 때는 같은 시점에서 모델을 하나씩 표시해 내보낸다. PNG에는 내보내기 시점의 카메라나 레이어 상태가 기록되지 않아, 아래 값은 저장된 프로젝트 상태를 기준으로 한다.

| 시점 | 초점 좌표 | 방위각 | 고도각 | 거리 | FOV |
| :--- | :--- | ---: | ---: | ---: | ---: |
| View01 | `(0.009691, 0.664275, 2.136360)` | 181.5° | 30.5° | 0.186243 | 85° |
| View02 | `(-0.152153, 0.124539, 0.679410)` | 358.8° | −56.5° | 0.070189 | 85° |

## 데이터 출처

- **장면**은 Mip-NeRF 360의 Bonsai다. [Mip-NeRF 360](https://jonbarron.info/mipnerf360/)
- **입력 모델**은 Hugging Face에 배포된 Bonsai 3DGS 모델이다. 배포 카드에는 Apache-2.0이 표시되어 있다. 다운로드 시 적용되는 자료의 이용 조건은 해당 출처에서 확인할 수 있다. [3DGS · SVRaster Demo](https://huggingface.co/datasets/Kyungwan/3dgs-svraster-demo)
- **모델 형식과 렌더링**은 PLY 헤더에 표기된 OpenSplat의 저장 방식과 SuperSplat을 사용했다. 이 저장소의 비교 이미지는 배포된 3DGS 모델과 이 프로젝트의 Pruning 결과를 SuperSplat에서 렌더링한 것이다. [OpenSplat](https://github.com/WebODM/OpenSplat) · [SuperSplat](https://superspl.at/editor)
