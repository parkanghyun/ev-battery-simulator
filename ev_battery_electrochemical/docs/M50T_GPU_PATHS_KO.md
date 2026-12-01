# M50T DFN·ROM의 GPU 가속 가능성 조사

조사일: 2026-11-06. 대상: 현재 M50T 복합음극 DFN과 실험용 배치 ROM. 이 문서는 코드·패키지·공식 자료를 읽은 조사 결과다. GPU 설치, GPU 서버 생성, GPU 속도 측정은 하지 않았다.

**현재 프로그램을 GPU 서버로 옮기는 것만으로는 빨라지지 않는다. 가장 먼저 검토할 GPU 개발 방향은 이미 만든 ‘배치 ROM’의 비선형 계산까지 GPU 안에서 한꺼번에 처리하는 방식이다.** 실제 이득은 아직 알 수 없다. 이미 빠르게 만든 CPU 배치 구현과 비교해야 하며, 원래 느린 구현과 비교해서 큰 배수를 붙이면 안 된다.

## 1. 현재 환경에서 확인한 사실

| 항목 | 확인 결과 | 의미 |
| --- | --- | --- |
| Python / PyBaMM | 3.13.2 / 26.10.1.1 | 설치된 버전을 기준으로 소스를 확인했다. |
| pybammsolvers / CasADi | 0.11.1 / 3.8.1 | 현재 IDAKLU·네이티브 C 계산 경로는 CPU 경로다. |
| JAX / jaxlib / CuPy / PyTorch | 현재 서버에 없음 | GPU용 프로그램이 이미 설치된 상태가 아니다. |
| 서버 GPU | 현재 c8a.2xlarge, `nvidia-smi` 실행 파일 없음 | 현재 서버는 NVIDIA GPU 인스턴스가 아니다. |
| 모델 | 108S32P의 3,456개 물리 셀을 27개 직렬 구역×8개 병렬 대표, 총 216개 계산 상태로 표현 | 216개는 독립적인 내부 이력을 가지지만 직렬 구역 대표화의 근사는 유지된다. GPU가 이를 없애 주지는 않는다. |
| 빠른 DFN 격자 | 미분 상태 87개+대수 상태 8개=전체 상태 95개/대표 셀 | 큰 행렬 하나보다 작은 비선형 문제 여러 개에 가깝다. GPU가 항상 유리한 크기는 아니다. |
| 실험용 ROM | 대표 셀마다 16개 축소 상태, 서로 다른 기준 상태·연산자·용량·저항 | 동일한 셀 한 개의 결과를 216번 복사하는 방식으로 바꾸면 안 된다. |

패키지 정보와 설치 파일의 해시는 동봉한 `research.json`에 기록했다. PyBaMM 공식 릴리스 태그의 세 파일을 내려받아 **설치 파일과 SHA256이 같은 것**까지 확인했다. 따라서 아래의 CPU 전용·이벤트 제한은 오래된 문서만 보고 추측한 내용이 아니다. [해당 버전 JAX 솔버 소스](https://github.com/pybamm-team/PyBaMM/blob/pybamm-v26.10.1.1/packages/pybamm/src/pybamm/solvers/jax_solver.py), [IDAKLU-JAX 소스](https://github.com/pybamm-team/PyBaMM/blob/pybamm-v26.10.1.1/packages/pybamm/src/pybamm/solvers/idaklu_jax.py)

## 2. 가능한 경로와 우선순위

| 경로 | 지금 바로 GPU 사용? | 우리 모델에서 필요한 작업 | 판단 |
| --- | --- | --- | --- |
| 현재 IDAKLU/AOT C 코드를 GPU 인스턴스에서 실행 | 아니오 | GPU 솔버와 잔차 함수까지 새로 연결해야 함 | 서버 유형만 바꾸지 않는다. |
| `IDAKLUJax`로 감싸기 | 아니오 | 설치 소스의 XLA 등록이 `platform="cpu"` | 자동미분·JAX 연동 기능이지 CUDA 전환이 아니다. |
| 순수 `JaxSolver(method="BDF")` | GPU 경로는 있음, 이 모델의 작동은 미확인 | cubic OCP 변환, 전체 그래프 호환, 종료 이벤트 대체, 상태 복구 검증 | 완전 DFN GPU 연구 후보. 단순 솔버 교체로 취급하면 안 됨. |
| JAX 또는 CuPy로 배치 ROM 전체를 GPU 상주화 | 현재는 아니오 | 원본 비선형 함수·뉴턴 반복·출력·물리 검사까지 이식 | **가장 먼저 만들 짧은 실험 후보** |
| CasADi CUDA 생성기·CusADi | 설치 버전 그대로는 미지원 | GPU 코드 생성 경로, 보간·함수 호출·FP64 검증 | 비선형 원본 함수 이식의 보조 후보 |
| FNO·DeepONet 등 신경망 대리모델 | 학습·배포 후 가능 | 우리 DFN 교사 데이터 생성, 학습, 범위 밖 입력 판정, 물리 검증 | 큰 후속 연구. 이번 즉시 최적화와 분리 |

### 2.1 IDAKLU-JAX와 순수 JAX 솔버는 다르다

설치된 `idaklu_jax.py`의 624·753·957·1098행은 네이티브 함수를 CPU용 XLA 호출로 등록한다. `jax.jit`로 호출할 수 있다는 것과 GPU에서 IDA/KLU 적분을 수행한다는 것은 다르다. SUNDIALS 자체의 GPU 지원도 CUDA 벡터·행렬·선형해법과 GPU 잔차 구현을 함께 구성하는 별도 경로이며, 현재 KLU 바이너리에 GPU가 자동 연결되는 구조가 아니다. [설치 버전 공식 소스](https://github.com/pybamm-team/PyBaMM/blob/pybamm-v26.10.1.1/packages/pybamm/src/pybamm/solvers/idaklu_jax.py), [SUNDIALS GPU 구성](https://sundials.readthedocs.io/en/latest/sundials/Install_link.html)

순수 `JaxSolver`는 다른 구현이다. 기본 BDF는 PyBaMM의 **자체 JAX BDF 코드**를 사용한다. 현재 코드에 Diffrax 의존성이 있는 것은 아니다. 질량행렬과 대수방정식을 다루고 GPU에서는 `vmap`으로 입력 묶음을 계산하는 경로가 있다. 각 행의 초기 상태도 묶어 전달한다. 그러나 설치 코드 143행에서 종료 이벤트를 가진 모델을 명시적으로 거부한다. 전압·농도 경계 등을 지워서 실행만 성공시키면 기존 모델과 같은 실험이라고 할 수 없다. 짧은 구간으로 나누고 경계 감지·시각·재시작을 별도로 구현해 CPU 기준과 비교해야 한다. [JAX 솔버](https://github.com/pybamm-team/PyBaMM/blob/pybamm-v26.10.1.1/packages/pybamm/src/pybamm/solvers/jax_solver.py), [자체 BDF 구현](https://github.com/pybamm-team/PyBaMM/blob/pybamm-v26.10.1.1/packages/pybamm/src/pybamm/solvers/jax_bdf_solver.py)

### 2.2 복합음극과 current-sigmoid 자체를 포기할 이유는 없다

우리 모델에는 음극 두 상, `current sigmoid` OCP, lumped 열 모델이 있다. 이 옵션 이름만으로 JAX에서 불가능하다고 단정할 수는 없다. 지수·시그모이드 같은 연산은 GPU에서도 계산할 수 있다. 문제는 **실제로 만들어진 전체 계산 그래프와 보간 함수**다.

현재 Chen2020_composite 계열의 graphite OCP는 cubic `pybamm.Interpolant`를 사용한다. 설치 구현은 SciPy `CubicSpline`을 호출하며, `EvaluatorJax`는 일반 NumPy 함수가 아닌 콜백을 그대로 보관하여 호출한다. SciPy 공식 표에서도 이 함수의 JAX 경로는 JIT와 GPU를 지원하는 경로로 표시되지 않는다. 또한 설치 JAX 변환기에는 `SparseStack`과 일부 희소행렬 연산의 제한이 있다. **우리 복합 DFN 전체 그래프를 JAX로 변환하여 동작 확인한 적은 없다.** [PyBaMM JAX 변환기](https://github.com/pybamm-team/PyBaMM/blob/pybamm-v26.10.1.1/packages/pybamm/src/pybamm/expression_tree/operations/evaluate_python.py), [복합음극 OCP](https://github.com/pybamm-team/PyBaMM/blob/pybamm-v26.10.1.1/packages/pybamm/src/pybamm/input/parameters/lithium_ion/Chen2020_composite.py), [SciPy CubicSpline](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html)

가능한 대응은 같은 절점·다항식 계수·경계조건·외삽 규칙을 가진 piecewise cubic 평가를 JAX/CUDA로 옮기는 것이다. 편하게 선형 보간으로 바꾸는 것은 수치 구현의 이식과 다른 변경이다. 함수값뿐 아니라 1차 도함수, 절점 양옆, SOC 경계에서 원본과 대조해야 한다.

## 3. 가장 현실적인 개발 후보: GPU 상주 배치 ROM

CPU 배치 ROM은 이미 216개의 서로 다른 상태를 배열로 모아 처리한다. 이 구조를 활용하되, `numpy`를 `cupy`로 이름만 바꾸는 방식은 충분하지 않다. 현재 원본 DFN의 비선형 `f`, 대수 잔차 `g`, 야코비안, 관측 함수가 CasADi CPU 함수다. 이것들을 CPU에 남기면 뉴턴 반복마다 CPU↔GPU 전송과 동기화가 생긴다. 행렬 계산만 GPU로 옮기는 이득보다 손해가 커질 수 있다. 이는 현재 함수 호출 구조에 근거한 개발 판단이며 아직 측정한 결과는 아니다.

이식할 단위는 다음 전체 묶음이다.

1. 행별 기준 상태·축소 기저·연산자·용량·저항·잠재 상태를 GPU에 유지한다.
2. 같은 원본 그래프의 비선형 함수와 대수 야코비안을 모든 행에 대해 GPU에서 평가한다.
3. 각 행의 8×8 뉴턴 문제를 묶어 풀되, 수렴한 행은 멈추고 실패한 행만 감쇠·재시도한다. 행별 수렴 마스크가 필요하다.
4. 16차원 축소 상태의 진행, 전압·온도·발열·리튬 재고·화학양론 경계를 같은 장치에서 계산한다.
5. 모든 행이 유효할 때만 한 번에 상태를 확정한다. 한 행의 실패가 나머지 행의 이력을 일부 바꾸면 안 된다.
6. 팩 회로의 병렬 전류 분배, 직렬 가중치 1/1/10, 냉각·노화·CSV·저장 복구까지 연결한 전체 시간을 별도로 잰다.

CuPy는 묶음 선형해법과 커스텀 CUDA 커널을 제공한다. JAX는 자동미분·JIT·`vmap`·제어 흐름을 함께 사용할 수 있다. **먼저 JAX의 전체 함수 이식 가능성을 확인하고, 보간·CasADi 그래프 때문에 막히면 FP64 CUDA 함수+CuPy 묶음 계산을 비교하는 순서**가 적절하다. 어느 쪽이 빠르다는 실측 근거는 아직 없다. [CuPy 선형해법](https://docs.cupy.dev/en/stable/reference/generated/cupy.linalg.solve.html), [JAX JIT](https://docs.jax.dev/en/latest/jit-compilation.html), [CuPy 커스텀 커널](https://docs.cupy.dev/en/stable/user_guide/kernel.html)

216행은 GPU에 작은 작업일 수 있다. 대표 셀 수를 검증 목적으로 늘리거나, 서로 독립인 여러 차량·조건을 함께 계산할 때 장치 이용률이 더 좋아질 가능성이 있다. 반대로 같은 차량의 100사이클은 직전 상태와 노화를 이어 받아야 하므로 100개의 독립 작업으로 나눌 수 없다. 독립 차량의 묶음과 시간 순서를 구분해야 한다.

### CPU에서 이미 확인된 비교 기준

216개의 서로 다른 행에 1초 간격 6개 입력을 적용한 짧은 서버 실험에서 개별 ROM 1.28754초, CPU 배치 ROM 0.277744초로 약 4.64배 차이가 났다. 같은 조건의 순차 AOT DFN은 1.64954초였다. ROM 준비 시간 3.3156초는 별도다. 배치와 개별 ROM의 상태 차이는 기록상 0이며, DFN 대비 최대 셀 전압 차이는 약 0.00000269V였다.

이 수치는 **짧은 전류 입력 시험**이다. 팩의 전류 분배·회생 제어·열·노화·구간 전환·장기 재기준화 비용을 포함한 100사이클 실험의 속도나 정확도를 뜻하지 않는다. GPU 후보는 최소한 이 최적화된 CPU 배치와 전체 앱 기준을 모두 이겨야 한다. 원시 기록: `outputs/m50t_rom_research_20261106/batch216/result.json`.

## 4. CasADi CUDA 경로는 어디까지 와 있는가

설치 CasADi 3.8.1의 현재 CPU용 C 생성물이 CUDA에서 바로 실행되지는 않는다. CasADi 공식 CUDA 코드 생성 PR #4291은 조사 시점에도 `open`, `merged_at=null`이다. `casadi-on-gpu`는 이 별도 CUDA 생성 브랜치가 필요하다고 명시한다. 설치된 정식 버전의 기본 기능으로 간주하면 안 된다. 이 프로젝트의 공개 인터페이스는 float32 사용도 명시하므로 우리 FP64 뉴턴 기준과 별도 비교가 필요하다. [공식 CUDA PR](https://github.com/casadi/casadi/pull/4291), [프로젝트 작성자의 요구사항](https://github.com/edxmorgan/casadi-on-gpu)

CusADi는 CasADi 표현식을 CUDA로 생성하여 많은 입력을 병렬 평가하는 연구 경로다. 소스에는 double용 생성 함수도 있지만, 공개 테스트 환경은 CasADi 3.6.5·CUDA 12.3으로 현재와 다르다. 연산 사전은 주로 스칼라 심볼 연산을 다룬다. 우리 원본 그래프의 BSpline·MX 함수 호출·네이티브 External을 처리하는지는 확인되지 않았다. 현재 원본 관측 함수는 SX 확장이 불가능하면 MX로 유지하며, AOT 후에는 CPU External이 된다. 따라서 CPU `.dll`/`.so`를 그대로 GPU 커널에서 호출하려는 방식은 사용할 수 없다. CPU 함수로 컴파일하기 전 그래프에서 지원 연산을 조사하고 보간을 명시적으로 이식해야 한다. [CusADi 논문](https://arxiv.org/abs/2408.09662), [작성자 코드](https://github.com/se-hwan/cusadi), [연산 사전](https://github.com/se-hwan/cusadi/blob/main/src/CusadiOperations.py)

## 5. 버전·정밀도·실행 환경

PyBaMM 26.10.1.1의 설치 메타데이터는 JAX `>=0.7.0,<0.12.0`을 요구한다. 조사일 PyPI 최신 JAX 0.12.0.1을 무조건 설치하면 범위를 벗어난다. 별도 Linux 실험 환경 후보는 JAX 0.11.2와 같은 버전의 jaxlib·CUDA 플러그인이다. Python 3.13용 Linux CUDA13 플러그인 휠은 존재한다. 이것은 **패키지 후보가 있다는 확인**이며, 우리 모델과 드라이버의 실행 호환성을 확인했다는 뜻은 아니다. CUDA 버전에 맞는 NVIDIA 드라이버가 필요하다. [JAX 배포 메타데이터](https://pypi.org/pypi/jax/0.11.2/json), [CUDA 플러그인 메타데이터](https://pypi.org/pypi/jax-cuda13-plugin/0.11.2/json), [공식 설치 표](https://docs.jax.dev/en/latest/installation.html)

CuPy CUDA13 패키지 14.2.0에도 Python 3.13 Linux 휠이 있다. 기본 NumPy 범위는 현재 환경과 맞지만, `[all]` 추가 기능의 SciPy `<1.18` 조건은 현재 SciPy 1.18.1과 다르다. 기존 실행 환경을 건드리지 않는 별도 환경에서 의존성을 고정해야 한다. Windows 자체의 JAX NVIDIA GPU는 공식 지원 경로가 아니므로 AWS Linux 실험이 더 단순하다. [CuPy 배포 메타데이터](https://pypi.org/pypi/cupy-cuda13x/json), [JAX 운영체제 지원](https://docs.jax.dev/en/latest/installation.html)

처음에는 CPU와 같은 FP64로 이식해 연산 차이만 비교한다. FP32·혼합 정밀도는 그다음 별도 근사 변경이다. 특히 대수 잔차·뉴턴 수렴·작은 전류에서의 current-sigmoid·리튬 재고는 전압이 비슷하다는 이유만으로 통과시킬 수 없다. A10G/L4의 광고상 Tensor Core 성능은 주로 다른 정밀도의 작업 수치다. GPU FP32·AI 연산량을 우리 FP64 솔버 속도로 환산하지 않는다. [NVIDIA GPU 종류](https://developer.nvidia.com/cuda/gpus), [CUDA 연산 처리량 표](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-c-programming-guide/index.html)

원본 ROM의 대수 잔차 기준은 `1e-10`이고 리튬 재고 보존 기준은 `max(1e-12, 초기재고×1e-10)`이다. 이를 유지하는 FP64 시험이 먼저다. NVIDIA 공식 표 7에서 A10의 CC8.6과 L4의 CC8.9는 기본 덧셈·곱셈·곱셈누산 결과 수가 SM당·클록당 FP32 128, FP64 2로 표시된다. H100의 CC9.0은 FP32 128, FP64 64다. 이는 **기본 명령의 SM당 처리량**이며 전체 카드의 성능비나 우리 프로그램의 속도비가 아니다. 다만 저렴한 그래픽·추론용 GPU의 FP32 광고 수치로 FP64 해법을 고르면 안 되는 구체적인 이유가 된다. H100도 비용과 작은 작업량 때문에 유리하다고 미리 결론 내릴 수 없다. [GPU별 CC](https://developer.nvidia.com/cuda/gpus), [기본 명령 표 7](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-c-programming-guide/index.html#arithmetic-instructions)

## 6. GPU 서버 비용: 속도가 몇 배여야 유리한가

아래는 us-east-1, Linux, Shared, 일반 On-Demand의 **계산 자원 요금**이다. AWS 공식 가격표 버전 20261104210305, 게시일 2026-11-04, 적용일 2026-11-01을 읽었다. EBS·공인 IPv4·전송·세금은 제외한다. Capacity Block 등의 다른 상품 행은 제외했으며, 무료 GPU 요금으로 해석하지 않았다. 지역에 상품이 있다는 것과 해당 계정·가용영역에서 즉시 확보 가능하다는 것은 다르다. GPU vCPU 한도·가용 용량 확인이 필요하다. [AWS 고정 버전 가격표](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/20261104210305/us-east-1/index.csv)

| 유형 | GPU / 시스템 RAM | USD/시간 | 현재 CPU 대비 시간당 요금 | 계산비도 줄기 위한 전체 속도 향상 |
| --- | --- | ---: | ---: | ---: |
| 현재 c8a.2xlarge | 없음 / 16GiB | 0.43108 | 1.00배 | 기준 |
| g6.xlarge | L4 1개, GPU 24GB / RAM 16GiB | 0.80480 | 1.867배 | 1.867배 초과 |
| g6.2xlarge | L4 1개, GPU 24GB / RAM 32GiB | 0.97760 | 2.268배 | 2.268배 초과 |
| g5.xlarge | A10G 1개, GPU 24GB / RAM 16GiB | 1.00600 | 2.334배 | 2.334배 초과 |
| g5.2xlarge | A10G 1개, GPU 24GB / RAM 32GiB | 1.21200 | 2.811배 | 2.811배 초과 |

GPU와 시스템 RAM은 별개다. GPU 이식이 완성되지 않아 CPU 함수가 계속 주요 작업을 처리하면 이 인스턴스의 더 적거나 다른 세대 CPU가 오히려 불리할 수 있다. G5·G6의 공식 설명이 그래픽·신경망 성능을 강조한다는 사실도 DFN 속도 보증으로 읽으면 안 된다. [AWS G5 구성](https://aws.amazon.com/ec2/instance-types/g5/), [AWS G6 구성](https://aws.amazon.com/ec2/instance-types/g6/)

예를 들어 CPU 계산에 H시간이 걸리고 GPU의 실제 전체 속도 향상이 S배라면 GPU 계산비는 `H/S × GPU시간당요금`이다. 초기 컴파일·ROM 생성·데이터 전송·검증·재기준화 시간도 H 또는 GPU 시간에 포함해야 한다. 20달러의 계산 자원 예산만 보면 현재 CPU 약 46.4시간, g6.xlarge 약 24.9시간이다. GPU 실측 전에는 100사이클 소요시간이나 비용 절감 배수를 제시할 수 없다.

## 7. 신경망 대리모델은 왜 바로 쓰지 않는가

배터리 신경 연산자 연구는 실제로 존재한다. 예를 들어 Panahi 등의 PE-FNO 논문은 SPM에서 여러 전류 모양과 SOC 범위를 다루고 큰 가속을 보고한다. 그러나 대상이 **SPM**이며 우리 복합음극 DFN·셀 편차·노화·팩 전류 분배가 검증된 사전 학습 모델이라는 뜻은 아니다. 논문의 배수를 우리 모델에 적용할 근거는 없다. [원 논문](https://arxiv.org/abs/2508.08087)

우리 용도로 만들려면 초기 SOC·온도·내부 농도 이력, 충방전·회생·휴지, 용량·저항 변화의 범위를 정하고 DFN 교사 데이터를 생성해야 한다. 학습에 쓰지 않은 차량 기원·조건·시간 구간에서 검증하고, 범위 밖이면 DFN으로 돌아가는 판정과 이력 복구도 있어야 한다. 노화 정답을 얻는 과정은 신경망 도입만으로 해결되지 않는다. 비용은 `교사 데이터 생성 + GPU 학습 + 검증 + 배포`이며, 이 비용을 회수할 충분한 반복 사용이 있을 때 유리하다. 현 단계의 첫 후보로는 학습이 필요 없는 물리 기반 배치 ROM이 더 직접적이라는 판단이다.

## 8. 바로 실행 가능한 짧은 검증 순서

1. **GPU 비용 발생 전**: 원본 f/g/J/관측·보간 그래프의 연산 목록과 코드 해시를 고정한다. CPU AOT External 이전의 그래프를 대상으로 CUDA/JAX 변환 가능 여부를 점검한다.
2. **함수 이식 검증**: 원본 cubic OCP의 값·도함수, current-sigmoid의 영전류 양옆, 비선형 함수·야코비안을 같은 상태에서 FP64 CPU 기준과 비교한다. 이 단계에서 물리·보간 변경을 섞지 않는다.
3. **짧은 독립 셀 묶음**: 8/32/216행에 6개의 짧은 충방전·미소전류·휴지 입력을 넣는다. 다른 SOC·용량·저항·온도의 행을 포함하고 상태 차이가 보존되는지 본다. 한 행 실패 시 전체 무수정, 저장·복구·재시도도 확인한다.
4. **속도 구분**: 환경 준비, 첫 JIT·CUDA 문맥, 모델/ROM 생성, 첫 호출, 충분히 준비된 반복 호출, 전송 포함 전체 시간을 따로 기록한다. CUDA 이벤트나 `block_until_ready()`로 비동기 작업 완료 후 시간을 잰다. [CuPy 측정 지침](https://docs.cupy.dev/en/stable/user_guide/performance.html), [JAX 측정 지침](https://docs.jax.dev/en/latest/benchmarking.html)
5. **팩 짧은 대조**: 비선형 병렬 전류 분배, 회생, SOC 경계, 미소 주차 전류, 전압·열·Ah·Wh·전류 합·직렬 전압 합을 포함해 현재 CPU 앱과 비교한다. 셀 묶음만의 가속 배수를 팩 배수로 발표하지 않는다.
6. **채택 판단**: 전체 실행 속도와 시간당 요금의 비율이 유리하고 상태·경계·재시작 기준을 만족할 때만 장기 실험에 연결한다. GPU가 불리하면 CPU 배치 ROM을 유지한다. 100사이클을 먼저 돌려 GPU의 유불리를 확인할 필요는 없다.

현재 조사로 확정할 수 있는 것은 ‘구현 가능한 GPU 후보와 구체적인 장애물’까지다. GPU 가속 배수·장기 정확도·100사이클 시간은 확인되지 않았다. 사용자 데이터, 기존 실험 결과, 실행 환경, 운영 모델은 이 조사에서 변경하지 않았다.
