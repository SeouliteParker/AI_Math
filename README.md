# AI_Math — AI 학습의 수학적 원리

AI 모델의 학습에 필요한 선형대수, 미적분, 역전파, 최적화, 확률·통계를 NumPy로 직접 계산하고 Matplotlib으로 시각화한 프로젝트입니다. PyTorch, TensorFlow, JAX 등의 자동 미분 라이브러리는 사용하지 않았습니다.

**학습 흐름:** 입력·가중치의 행렬 계산 → 순전파(예측) → 손실 계산 → 역전파(기울기) → 최적화(가중치 갱신). 확률·통계는 예측의 의미와 손실 함수의 선택 근거를 제공합니다.

## 미션 평가 목차 (29문항)

각 문항은 **① 결과물·실행 방법 → ② 코드 위치 → ③ 기본 공식 → ④ 미션 예시 계산 → ⑤ 핵심 답변 → ⑥ 상세 답변** 순서로 확인할 수 있습니다. Notebook 셀 번호는 첫 Markdown 셀을 1번으로 센 번호이며, 행 번호는 GitHub의 원본 파일 기준입니다.

| 평가 영역 | 문항 바로가기 |
|---|---|
| 항목 1 · 선형대수 | [01 행렬 변환](#q01) · [02 행렬식과 면적](#q02) · [03 Power Iteration](#q03) · [04 SVD](#q04) |
| 항목 1 · 미적분 | [05 수치미분](#q05) · [06 Gradient](#q06) |
| 항목 1 · 역전파 | [07 고정 예제 손계산](#q07) · [08 NumPy 검증](#q08) |
| 항목 1 · 최적화 | [09 GD 수렴](#q09) · [10 학습률 발산](#q10) · [11 Momentum 비교](#q11) · [12 타원형 함수](#q12) |
| 항목 1 · 확률·통계 | [13 PDF·PMF](#q13) · [14 Softmax](#q14) · [15 손실과 MLE](#q15) |
| 항목 2 · 설계 및 문서화 | [16 모듈 분리](#q16) · [17 Notebook 구조](#q17) · [18 수식 문서화](#q18) · [19 재현성](#q19) |
| 항목 3 · 원리 및 실험 | [20 면적 검증 이유](#q20) · [21 대칭행렬·수렴](#q21) · [22 역전파 연쇄법칙](#q22) · [23 MSE–MLE 유도](#q23) · [24 Momentum 실험](#q24) |
| 항목 4 · 핵심 개념 | [25 고유벡터](#q25) · [26 Learning Rate](#q26) · [27 MSE와 정규분포](#q27) · [28 연쇄법칙](#q28) · [29 Momentum](#q29) |

### 평가 전에 확인할 사항

- Q04: 원본 이미지가 64×64이므로 요청 k=100의 실제 사용 특이값은 64개입니다. 세 요청값의 결과를 한 Figure로 출력하지만, 실제 rank 100 복원을 별도로 요구한다면 이미지 크기를 변경해야 합니다.
- Q07: Notebook에 손계산에 해당하는 수식 유도와 수치 대입을 기록했습니다. 종이에 직접 작성한 손계산 증빙을 요구하는 경우 별도 작성이 필요합니다.
- Q10: 원형 함수에서는 lr=0.5가 한 번에 원점에 도달하고, lr=1.0은 진동, lr=1.2는 발산합니다. lr≥0.5인 모든 경우가 발산하는 것은 아닙니다.
- 실험 수치는 기존 저장 결과 및 동일 소스의 앞선 실행 검증값을 정리한 것입니다. 출력 자릿수에 따른 반올림을 포함합니다.

## 실행 환경 및 방법

| 항목 | 프로젝트 지정 환경 |
|---|---|
| Python | 3.9.6 |
| NumPy | 2.0.2 |
| Matplotlib | 3.9.4 |
| Seaborn | 0.13.2 |
| Notebook | 7.5.8 |

프로젝트 루트에서 실행합니다.

~~~bash
git clone https://github.com/SeouliteParker/AI_Math.git
cd AI_Math
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python src/linear_algebra.py
python src/calculus.py
python src/optimizer.py
python -m notebook
~~~

Windows PowerShell의 가상환경 활성화 명령은 .venv\Scripts\Activate.ps1 입니다.

Notebook에서 notebooks/backprop_derivation.ipynb와 notebooks/probability_loss.ipynb를 각각 열고 **Run All**을 실행합니다. 확률 Notebook의 상대 경로 ../outputs는 Notebook의 작업 디렉터리가 notebooks/일 때 프로젝트의 outputs/를 가리킵니다.

## 항목 1. 구현 및 결과 검증

### 선형대수

<a name="q01"></a>
### Q01. Python 실행 시 회전·스케일링·전단 변환 그래프 3종이 정상 출력되는가?

**결과물:** [outputs/matrix_transformations.png](outputs/matrix_transformations.png)

![단위 원의 회전, 스케일링, 전단 변환 비교](outputs/matrix_transformations.png)

**실행:** python src/linear_algebra.py

**코드:** [단위 원 생성·행렬 곱 10–18행](src/linear_algebra.py#L10-L18) · [변환 행렬 정의, 3개 그래프 생성 및 저장 21–81행](src/linear_algebra.py#L21-L81)

**기본 공식:** 좌표 벡터 $v=(x,y)^T$에 변환 행렬 $A$를 곱하면 $v'=Av$입니다.

$$
R=\begin{bmatrix}\cos45^\circ&-\sin45^\circ\\\sin45^\circ&\cos45^\circ\end{bmatrix},\quad
S=\begin{bmatrix}2&0\\0&0.5\end{bmatrix},\quad
H=\begin{bmatrix}1&1\\0&1\end{bmatrix}
$$

| 변환 | 수치 대입 | 의미 |
|---|---|---|
| 회전 | (1,0) → (0.7071,0.7071) | 반시계 방향 45° |
| 스케일링 | (1,0) → (2,0), (0,1) → (0,0.5) | 가로 2배, 세로 0.5배 |
| 전단 | (0,1) → (1,1) | y에 비례하여 x 이동 |

**핵심 답변:** 원본과 변환된 좌표를 각각 그려 하나의 Figure에 3개 그래프를 비교 출력했습니다.

**상세 답변:** 원을 회전하면 외형이 같아 두 선이 겹치는 것이 정상입니다. 코드의 plot은 PNG 저장 후 Figure를 닫으므로 터미널 실행 시 별도 그래프 창이 뜨지 않아도 정상입니다.

<a name="q02"></a>
### Q02. det(A) 기반 면적비 검증 결과가 오차 1% 이내인가?

**결과물:** python src/linear_algebra.py의 터미널 출력.

| 변환 | 실제 면적비 | 절댓값 det(A) | 상대오차 | 검증 |
|---|---:|---:|---:|---|
| 회전 | 1.000000 | 1.000000 | 0.000000% | PASS |
| 스케일링 | 1.000000 | 1.000000 | 0.000000% | PASS |
| 전단 | 1.000000 | 1.000000 | 0.000000% | PASS |

**코드:** [신발끈 공식과 면적비 검증 84–116행](src/linear_algebra.py#L84-L116) · [세 행렬 검증 실행 213–235행](src/linear_algebra.py#L213-L235)

**기본 공식:**

$$
\det\begin{bmatrix}a&b\\c&d\end{bmatrix}=ad-bc,\quad
r=\frac{S_{\mathrm{after}}}{S_{\mathrm{before}}}=|\det(A)|
$$

$$
\mathrm{Error}(\%)=\frac{|r-|\det(A)||}{|\det(A)|}\times100
$$

**예시:** 스케일링의 행렬식은 2×0.5−0×0=1. 가로가 2배, 세로가 절반이므로 면적은 그대로입니다. 실제 면적비 1과 예상 면적비 1의 차이는 0입니다.

**핵심 답변:** 세 변환의 상대오차가 모두 표시상 0%로 1% 이내입니다. 단위 원을 구성하는 점들의 다각형 면적을 신발끈 공식으로 구한 뒤 변환 전후 비율을 비교했습니다.

**상세 답변:** 세 변환 모두 표시상 오차 0%, 기준 1% 이내입니다. 행렬식이 0인 경우 코드에서는 절대오차로 비교합니다.

<a name="q03"></a>
### Q03. Power Iteration 고유값과 linalg.eig 결과의 오차가 5% 이내인가?

**결과물:** python src/linear_algebra.py의 Power Iteration Validation.

| 측정 항목 | 결과 |
|---|---|
| Power Iteration 고유값 | 4.618034 |
| NumPy 고유값 | 4.618034 |
| 고유벡터 | [0.85065045, 0.52573169] |
| 반복 횟수 | 21 |
| 오차 | 0.000000% (출력 자릿수), PASS |

**코드:** [Power Iteration 구현 119–148행](src/linear_algebra.py#L119-L148) · [검증 행렬·np.linalg.eig·오차 238–259행](src/linear_algebra.py#L238-L259)

**기본 공식:**

$$
Av=\lambda v,\qquad v_{t+1}=\frac{Av_t}{\|Av_t\|_2},\qquad \lambda_{t+1}=v_{t+1}^TAv_{t+1}
$$

**예시:** 테스트 행렬 A=[[4,1],[1,3]]의 두 고유값은 $(7+\sqrt5)/2\approx4.618034$와 $(7-\sqrt5)/2\approx2.381966$입니다. 구한 벡터를 A에 곱하면 약 [3.9283,2.4278]이며, 4.618034를 벡터에 곱한 결과와 거의 같습니다.

**핵심 답변:** NumPy와의 고유값 오차가 표시상 0%로 기준 5% 이내입니다. 벡터에 행렬을 반복해서 곱하고 길이를 1로 정규화해 지배 고유벡터 방향으로 수렴시켰습니다.

**상세 답변:** 검증에만 사용한 NumPy 고유값과의 상대오차는 5%보다 작습니다. 대칭행렬 선택 및 종료 기준은 [Q21](#q21)을 참고합니다.

<a name="q04"></a>
### Q04. SVD 압축에서 k=10, 50, 100 복원 결과가 하나의 Figure에 비교 출력되어 있는가?

**결과물:** [outputs/svd_compression.png](outputs/svd_compression.png)

![원본과 k=10,50,100 요청의 SVD 복원 비교](outputs/svd_compression.png)

**실행:** python src/linear_algebra.py

**코드:** [특이값 분해·상위 k개 복원 151–165행](src/linear_algebra.py#L151-L165) · [64×64 샘플 생성, Figure, MSE 168–211행](src/linear_algebra.py#L168-L211)

**기본 공식:**

$$
A=U\Sigma V^T,\qquad A_k=U_k\Sigma_k V_k^T,\qquad
\mathrm{MSE}=\frac{1}{mn}\sum_{i,j}(A_{ij}-(A_k)_{ij})^2
$$

| 요청 k | 실제 k | MSE |
|---:|---:|---:|
| 10 | 10 | 0.000508 |
| 50 | 50 | 0.000008 |
| 100 | 64 | 0.000000 (반올림) |

**예시:** k=10이면 64×10의 U, 10×10의 대각행렬 Σ, 10×64의 Vᵀ를 곱하여 64×64의 근사 이미지를 만듭니다. k를 늘리면 보존하는 특이값 성분이 늘어납니다.

**핵심 답변:** 원본과 세 요청값의 복원 결과가 1행 4열 Figure에 저장됩니다.

**상세 답변:** 단, 원본 크기 때문에 k=100 복원은 실제 k=64입니다. 이는 코드가 min(k, len(singular_values))로 제한한 결과이며, 실제 rank 100을 구현한 것은 아닙니다.

### 미적분

<a name="q05"></a>
### Q05. 수치미분과 해석해의 오차가 1e-4 이내인가?

**결과물:** python src/calculus.py의 Numerical Differentiation Validation.

~~~text
Numerical derivative: 6.00000000
Analytical derivative: 6.00000000
Absolute error: 0.0000000000
Validation: PASS
~~~

**코드:** [중심차분법·검증 함수 10–17행](src/calculus.py#L10-L17) · [오차 계산 및 PASS 20–33행](src/calculus.py#L20-L33)

**기본 공식:**

$$
f(x)=x^2,\qquad f'(x)=2x,\qquad
f'(x)\approx\frac{f(x+h)-f(x-h)}{2h}
$$

**예시:** x=3, h=0.00001에서 f(3.00001)=9.0000600001, f(2.99999)=8.9999400001입니다. 차이 0.00012를 0.00002로 나누면 6입니다. 해석미분도 2×3=6입니다.

**핵심 답변:** 절대오차가 기준 0.0001 이하이므로 PASS입니다.

**상세 답변:** 화면에서 0으로 보이는 것은 출력 자릿수에서 반올림된 결과이며 부동소수점 오차가 있을 수 있습니다.

<a name="q06"></a>
### Q06. Gradient 화살표가 등고선에 수직 방향으로 표시되어 있는가?

**결과물:** [outputs/gradient_contour.png](outputs/gradient_contour.png)

![원형 등고선과 바깥쪽을 향하는 Gradient 화살표](outputs/gradient_contour.png)

**실행:** python src/calculus.py

**코드:** [Gradient 정의 36–38행](src/calculus.py#L36-L38) · [등고선 contour·화살표 quiver 41–81행](src/calculus.py#L41-L81)

**기본 공식:**

$$
f(x,y)=x^2+y^2,\quad
\nabla f=(2x,2y)
$$

**예시:** (1,2)에서 Gradient는 (2,4)입니다. 이 점의 원형 등고선 접선 방향 중 하나인 (−2,1)과 내적하면 2×(−2)+4×1=0입니다. 두 방향은 수직입니다.

**핵심 답변:** 원점 외의 Gradient 화살표는 등고선에 수직입니다. Gradient는 함수값이 가장 빠르게 증가하는 방향입니다.

**상세 답변:** 코드에서는 좌표별 Gradient를 빨간 화살표로 표시해 수직 관계를 확인합니다. 원점은 Gradient가 0이므로 방향이 정의되지 않습니다.

### 역전파

<a name="q07"></a>
### Q07. 필수 고정 예제(x=[1,0], W1, b1, W2, b2, Sigmoid, BCE)로 손계산이 수행되어 있는가?

**결과물:** [notebooks/backprop_derivation.ipynb](notebooks/backprop_derivation.ipynb) — 셀 2·3은 순전파 및 손실, 셀 5는 수식 유도입니다.

**코드:** [순전파 32–72행](notebooks/backprop_derivation.ipynb#L32-L72) · [BCE 90–120행](notebooks/backprop_derivation.ipynb#L90-L120) · [수식 유도 207–297행](notebooks/backprop_derivation.ipynb#L207-L297)

~~~text
x  = [1,0]
W1 = [[0.1,0.2],[0.3,0.4]]
b1 = [0,0]
W2 = [0.5,0.6]
b2 = 0
y  = 1
~~~

입력 노드 2개 → 은닉 노드 2개 → 출력 노드 1개이며 두 층 모두 Sigmoid를 사용합니다.

**기본 공식:**

$$
\sigma(z)=\frac1{1+e^{-z}},\qquad \sigma'(z)=\sigma(z)(1-\sigma(z))
$$

$$
L=-[y\log\hat y+(1-y)\log(1-\hat y)]
$$

**순전파 손계산:**

| 단계 | 수치 대입 | 결과 (반올림) |
|---|---|---|
| z1=W1×x+b1 | [0.1×1+0.2×0, 0.3×1+0.4×0] | [0.1000,0.3000] |
| a1=σ(z1) | [1/(1+e^-0.1), 1/(1+e^-0.3)] | [0.5250,0.5744] |
| z2=W2×a1+b2 | 0.5×0.524979+0.6×0.574443 | 0.6072 |
| ŷ=σ(z2) | 1/(1+e^-0.607155) | 0.647292 |
| L=BCE | −log(0.647292), y=1 | 0.434958 |

**핵심 답변:** 고정 입력과 가중치를 사용하여 순전파·BCE를 계산하고 Notebook Markdown에 역전파 수식과 기대값을 기록했습니다.

**상세 답변:** 역전파 6단계의 손계산은 [Q22](#q22)에 제시합니다. 종이에 별도로 작성하는 증빙은 이 저장소의 Notebook 기록과 구분합니다.

<a name="q08"></a>
### Q08. 역전파 손계산과 NumPy 코드 결과가 소수점 4자리까지 일치하는가?

**결과물:** [backprop_derivation.ipynb의 셀 6](notebooks/backprop_derivation.ipynb) — 6개 기울기 Final Validation: PASS.

**코드:** [기울기 계산 152–200행](notebooks/backprop_derivation.ipynb#L152-L200) · [수치 비교 321–363행](notebooks/backprop_derivation.ipynb#L321-L363)

| 기울기 | 손계산 기대값 | NumPy (4자리) | Shape | 검증 |
|---|---|---|---|---|
| ∂L/∂ŷ | -1.5449 | -1.5449 | 스칼라 | PASS |
| ∂L/∂z2 | -0.3527 | -0.3527 | 스칼라 | PASS |
| ∂L/∂W2 | [-0.1852,-0.2026] | [-0.1852,-0.2026] | (2,) | PASS |
| ∂L/∂a1 | [-0.1764,-0.2116] | [-0.1764,-0.2116] | (2,) | PASS |
| ∂L/∂z1 | [-0.0440,-0.0517] | [-0.0440,-0.0517] | (2,) | PASS |
| ∂L/∂W1 | [[-0.0440,0],[-0.0517,0]] | [[-0.0440,-0],[-0.0517,-0]] | (2,2) | PASS |

**기본 개념 및 구현 예시:** 각 기대값과 계산값을 소수점 4자리로 반올림한 뒤 배열의 모든 원소가 같은지 비교합니다.

~~~python
passed = np.array_equal(
    np.round(expected, 4),
    np.round(actual, 4)
)
~~~

**핵심 답변:** 여섯 기울기가 모두 네 자리까지 일치합니다.

**상세 답변:** 두 번째 은닉층 기울기는 주어진 고정값으로 계산할 때 -0.0517입니다. 미션 참고값 -0.0513과 다르며, 수식 및 대입 과정을 Q22에서 확인할 수 있습니다. -0.0과 0.0의 수치값은 같습니다.

### 최적화

<a name="q09"></a>
### Q09. Vanilla GD lr=0.1, 100회 반복 후 원점 반경 1 이내에 도달하는가?

**결과물:** python src/optimizer.py의 Vanilla GD Validation.

| 측정 항목 | 결과 |
|---|---|
| 초기점 | (5,5) |
| 최종 좌표 | 약 (1.0185e-9, 1.0185e-9) |
| 원점 거리 | 약 1.44e-9 |
| 최종 Loss | 약 2.075e-18 |
| 검증 | PASS (코드는 더 엄격한 반경 0.1 미만) |

**코드:** [목적함수 및 VanillaGD 8–27행](src/optimizer.py#L8-L27) · [100회 실행·검증 30–46행](src/optimizer.py#L30-L46)

**기본 공식:**

$$
f(x,y)=x^2+y^2,\quad \nabla f=(2x,2y),\quad w_{t+1}=w_t-\eta\nabla f(w_t)
$$

**예시:** η=0.1일 때 초기점 (5,5), Gradient (10,10)에서 (5,5)−0.1×(10,10)=(4,4)입니다. 두 번째는 (3.2,3.2)입니다. 매회 좌표가 0.8배이므로 100회 후 x=y=5×0.8^100입니다.

**핵심 답변:** 원점 거리는 좌표의 유클리드 노름으로 확인하며, 미션 조건인 반경 1과 코드 조건 0.1을 모두 충족합니다.

**상세 답변:** np.linalg.norm(x)는 두 좌표 제곱합의 제곱근을 구합니다. 반복 후 거리 약 1.44e-9는 0.1보다 훨씬 작으므로 PASS가 출력됩니다.

<a name="q10"></a>
### Q10. lr=0.5 이상에서 발산 현상이 그래프로 확인되는가?

**결과물:** [outputs/learning_rate_experiment.png](outputs/learning_rate_experiment.png) · [outputs/divergence_paths.png](outputs/divergence_paths.png)

![학습률별 Loss 변화](outputs/learning_rate_experiment.png)

![학습률 0.5, 1.0, 1.2의 이동 경로](outputs/divergence_paths.png)

**실행:** python src/optimizer.py

**코드:** [학습률별 15회 Loss 실험 158–197행](src/optimizer.py#L158-L197) · [8회 이동 경로 비교 303–366행](src/optimizer.py#L303-L366)

**기본 공식:** 원형 함수에서 $x_{t+1}=(1-2\eta)x_t$, y에도 같은 배율이 적용됩니다.

| lr | 갱신 배율 | (5,5)에서 15회 후 Loss | 관찰 |
|---:|---:|---:|---|
| 0.1 | 0.8 | 약 0.061897 | 수렴 |
| 0.5 | 0 | 0 | 한 번에 원점 |
| 1.0 | -1 | 50 | 진동 |
| 1.2 | -1.4 | 약 1.21×10⁶ | 발산 |

**예시:** lr=1.2이면 x=5→−7→9.8로 부호가 바뀌면서 절댓값이 1.4배 커집니다.

**핵심 답변:** lr=0.5 이상인 실험 중 lr=1.2에서 발산을 확인했습니다.

**상세 답변:** 그러나 이 목적함수의 정확한 발산 조건은 lr>1입니다. lr=0.5는 발산하지 않습니다. 그래프의 로그축에서는 0의 로그를 피하기 위해 표시용 Loss 하한을 1e-20으로 둡니다.

<a name="q11"></a>
### Q11. Momentum과 Vanilla GD의 수렴 경로가 하나의 Figure에 비교되어 있는가?

**결과물:** [outputs/optimizer_comparison.png](outputs/optimizer_comparison.png)

![원형 목적함수에서 Vanilla GD와 Momentum 이동 경로](outputs/optimizer_comparison.png)

**실행:** python src/optimizer.py

**코드:** [Momentum 클래스 49–68행](src/optimizer.py#L49-L68) · [100회 비교 71–92행](src/optimizer.py#L71-L92) · [경로 저장·그래프 95–155행](src/optimizer.py#L95-L155)

**기본 공식:**

$$
\mathrm{GD}:\ w_{t+1}=w_t-\eta g_t
$$

$$
\mathrm{Momentum}:\ v_{t+1}=\beta v_t+\eta g_t,\quad w_{t+1}=w_t-v_{t+1}
$$

**예시:** 초기점 (5,5), lr=0.1, β=0.9, 초기 velocity=(0,0)입니다. 첫 이동은 두 방법 모두 (4,4). 두 번째 GD는 (3.2,3.2), Momentum은 velocity=(0.9×1+0.1×8, 같은 값)=(1.7,1.7)이므로 (2.3,2.3)입니다.

| 100회 뒤 원점 거리 | Vanilla GD | Momentum |
|---|---:|---:|
| 원형 함수 | 약 1.44e-9 | 약 0.02016 |

**핵심 답변:** 동일 초기점과 학습률로 두 경로를 하나의 등고선 Figure에 비교했습니다.

**상세 답변:** 이 원형 함수의 조건에서는 최종 거리 기준 GD가 더 작습니다. Momentum이 항상 더 빠르다는 뜻은 아닙니다.

<a name="q12"></a>
### Q12. 타원형 함수 f(x,y)=x²+10y²에서 두 옵티마이저의 수렴 경로가 비교되어 있는가?

**결과물:** [outputs/elliptical_comparison.png](outputs/elliptical_comparison.png)

![타원형 목적함수에서 두 옵티마이저의 수렴 경로](outputs/elliptical_comparison.png)

**실행:** python src/optimizer.py

**코드:** [목적함수·Gradient 200–207행](src/optimizer.py#L200-L207) · [두 경로 및 최종 Loss 비교 210–270행](src/optimizer.py#L210-L270)

**기본 공식:** $f(x,y)=x^2+10y^2,\ \nabla f=(2x,20y)$.

**예시:** 초기 (5,5), lr=0.01에서 Gradient=(10,100)이므로 첫 이동은 (4.9,4.0)입니다. 이후 GD는 x 방향 0.98배, y 방향 0.8배씩 이동합니다.

| 조건: lr=0.01, 100회, Momentum β=0.9 | 최종 Loss |
|---|---:|
| Vanilla GD | 0.439699 |
| Momentum | 0.002480 |

**핵심 답변:** 같은 초기값에서 두 알고리즘을 100회 실행하여 타원형 등고선 위에 비교했습니다.

**상세 답변:** 해당 조건에서 Momentum의 최종 Loss가 약 177배 작습니다. 학습률별 추가 비교는 [Q24](#q24)에 제시합니다.

### 확률·통계

<a name="q13"></a>
### Q13. 정규분포 PDF 2종, 베르누이 PMF 2종이 각각 하나의 Figure에 비교 출력되어 있는가?

**결과물 1:** [outputs/normal_distributions.png](outputs/normal_distributions.png)

![정규분포 N(0,1), N(2,0.5) PDF](outputs/normal_distributions.png)

**결과물 2:** [outputs/bernoulli_distributions.png](outputs/bernoulli_distributions.png)

![베르누이 p=0.3, p=0.7 PMF](outputs/bernoulli_distributions.png)

**실행:** [notebooks/probability_loss.ipynb](notebooks/probability_loss.ipynb) 셀 2·3.

**코드:** [정규분포 PDF 35–73행](notebooks/probability_loss.ipynb#L35-L73) · [베르누이 PMF 101–155행](notebooks/probability_loss.ipynb#L101-L155)

**기본 공식:**

$$
p(x)=\frac{1}{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right),\qquad
P(X=x)=p^x(1-p)^{1-x},\ x\in\{0,1\}
$$

| 분포 | 파라미터 | 의미 |
|---|---|---|
| N(0,1) | 평균 0, 분산 1 | 중심 x=0에서 PDF 약 0.3989 |
| N(2,0.5) | 평균 2, 분산 0.5 | 중심 x=2에서 PDF 약 0.5642 |
| B(0.3) | 성공확률 0.3 | P(0)=0.7, P(1)=0.3 |
| B(0.7) | 성공확률 0.7 | P(0)=0.3, P(1)=0.7 |

**핵심 답변:** PDF 두 곡선은 하나의 선 그래프에, PMF 두 분포는 하나의 막대그래프에 비교했습니다.

**상세 답변:** PDF는 연속형 확률밀도로 전체 면적이 1이고, PMF는 이산형 확률로 각 값의 확률 합이 1입니다. 베르누이의 확률 합 검증 또한 PASS입니다.

<a name="q14"></a>
### Q14. Softmax 출력 합과 1의 차이가 1e-6 이내인가?

**결과물:** [probability_loss.ipynb](notebooks/probability_loss.ipynb) 셀 4.

~~~text
Input scores: [2.0, 1.0, 0.1]
Probabilities: [0.65900114, 0.24243297, 0.09856589]
Probability sum: 1.0000000000
Error: 0.0000000000
Validation: PASS
~~~

**코드:** [Softmax 구현·검증 176–206행](notebooks/probability_loss.ipynb#L176-L206)

**기본 공식:**

$$
p_i=\frac{e^{z_i-m}}{\sum_j e^{z_j-m}},\quad m=\max_j z_j,\qquad \sum_i p_i=1
$$

**예시:** 입력 [2,1,0.1]에서 최대값 2를 빼면 [0,-1,-1.9], 지수값은 [1,0.367879,0.149569]입니다. 각 지수값을 합 1.517448로 나누면 위의 확률이 나옵니다.

**핵심 답변:** 확률 합과 1의 절대오차를 구해 `assert error <= 1e-6`으로 확인했습니다.

**상세 답변:** 최대값을 빼는 것은 비율을 유지하면서 큰 지수값으로 인한 오버플로 위험을 줄이기 위함입니다.

<a name="q15"></a>
### Q15. MSE–MLE, Cross-Entropy–MLE 연결이 수식으로 유도되어 있는가?

**결과물:** [probability_loss.ipynb](notebooks/probability_loss.ipynb) 셀 5 Markdown.

**코드:** [정규분포와 MSE 유도 214–281행](notebooks/probability_loss.ipynb#L214-L281) · [이진 Cross-Entropy 285–348행](notebooks/probability_loss.ipynb#L285-L348) · [다중 Cross-Entropy 350–379행](notebooks/probability_loss.ipynb#L350-L379)

**기본 개념:** MLE(Maximum Likelihood Estimation, 최대우도추정)는 관찰된 데이터가 나올 가능도(우도)를 최대화하는 모델 파라미터를 찾는 방법입니다. 로그함수는 단조 증가하므로 로그우도를 최대화해도 최적 파라미터는 같습니다.

**① 정규분포 → MSE**

독립적인 정규 오차와 고정 분산을 가정하면

$$
-\log\mathcal L(\theta)=\frac n2\log(2\pi\sigma^2)+\frac1{2\sigma^2}\sum_i(y_i-\hat y_i)^2
$$

첫 항은 상수이므로 우도를 최대화하면 MSE를 최소화하는 것과 같은 최적해를 얻습니다. 전체 유도는 [Q23](#q23)에 있습니다.

**② 베르누이 분포 → Binary Cross-Entropy (BCE)**

$$
\mathcal L(\theta)=\prod_i \hat y_i^{y_i}(1-\hat y_i)^{1-y_i}
$$

$$
-\frac1n\log\mathcal L(\theta)
=-\frac1n\sum_i[y_i\log\hat y_i+(1-y_i)\log(1-\hat y_i)]=\mathrm{BCE}
$$

예: 정답 y=1, 예측 0.647292일 때 음의 로그우도=−log(0.647292)=0.434958로 Q07의 BCE와 같습니다.

**③ 범주형 분포 → Categorical Cross-Entropy**

$$
\mathcal L(\theta)=\prod_i\prod_c p_{ic}^{y_{ic}},\quad
-\frac1n\log\mathcal L(\theta)=-\frac1n\sum_i\sum_c y_{ic}\log p_{ic}=\mathrm{CE}
$$

여기서 y는 원-핫 정답, p는 Softmax 확률입니다. 예: Q14에서 첫 번째가 정답이면 CE=−log(0.65900114)≈0.417.

**핵심 답변:** 연속형 회귀, 이진 분류, 다중 분류에서 각각 정규·베르누이·범주형 확률모델의 음의 로그우도를 손실로 연결했습니다.

**상세 답변:** 확률 모델이 정해지면 해당 모델의 우도를 손실로 바꾸는 근거가 생깁니다. 예측 확률과 실제 정답을 연결하는 계산이며, 학습 단계에서는 이 손실의 기울기를 이용합니다.

## 항목 2. 프로젝트 구조와 구현 설명

<a name="q16"></a>
### Q16. src/ 모듈을 어떤 기준으로 분리했고 각 역할과 책임은 무엇인가?

**결과물:** [src/](src/) · [notebooks/](notebooks/) · [requirements.txt](requirements.txt) · [outputs/](outputs/)

~~~text
AI_Math/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── linear_algebra.py
│   ├── calculus.py
│   └── optimizer.py
├── notebooks/
│   ├── backprop_derivation.ipynb
│   └── probability_loss.ipynb
└── outputs/
    ├── matrix_transformations.png
    ├── svd_compression.png
    ├── gradient_contour.png
    ├── optimizer_comparison.png
    ├── learning_rate_experiment.png
    ├── divergence_paths.png
    ├── elliptical_comparison.png
    ├── normal_distributions.png
    └── bernoulli_distributions.png
~~~

| 모듈 | 역할·책임 | 대표 코드 |
|---|---|---|
| linear_algebra.py | 행렬 계산, 면적·고유값 검증, 영상 압축 | [transform_points 16–18](src/linear_algebra.py#L16-L18), [power_iteration 119–148](src/linear_algebra.py#L119-L148) |
| calculus.py | 수치미분·Gradient 계산 및 시각화 | [numerical_derivative 10–12](src/calculus.py#L10-L12), [plot_gradient 41–81](src/calculus.py#L41-L81) |
| optimizer.py | 가중치 또는 좌표 갱신, 알고리즘 성능 비교 | [VanillaGD 18–27](src/optimizer.py#L18-L27), [Momentum 49–68](src/optimizer.py#L49-L68) |
| backprop_derivation.ipynb | 순전파·연쇄법칙 유도·검증 | [Markdown 및 검증 셀](notebooks/backprop_derivation.ipynb) |
| probability_loss.ipynb | 확률분포, Softmax, 손실의 확률적 근거 | [확률 및 MLE Notebook](notebooks/probability_loss.ipynb) |

**기본 개념:** 관심사 분리(Separation of Concerns). 계산 함수와 그래프·검증 함수를 구분하면 수정과 테스트가 쉽습니다.

**구현 예시:** 각 Python 파일의 실행 진입점은 [linear_algebra 213행](src/linear_algebra.py#L213), [calculus 84행](src/calculus.py#L84), [optimizer 368행](src/optimizer.py#L368)입니다.

~~~python
if __name__ == "__main__":
    # 해당 모듈의 실험 실행
~~~

**핵심 답변:** 수학 영역별로 독립 실행 가능한 모듈을 나눴으며, 수식 유도와 과정 확인이 중요한 역전파 및 확률·통계는 Notebook으로 분리했습니다.

**상세 답변:** 각 스크립트는 직접 실행할 때만 실험을 실행합니다. 따라서 다른 파일에서 계산 함수를 import하여 사용할 때 불필요한 그래프 생성이 자동 실행되지 않습니다.

<a name="q17"></a>
### Q17. 역전파 Notebook의 손계산 과정과 NumPy 검증 코드를 어떻게 구조화했는가?

**결과물:** [notebooks/backprop_derivation.ipynb](notebooks/backprop_derivation.ipynb). 실제 파일명은 일부 질문의 backpop_diviation.ipynb가 아닌 backprop_derivation.ipynb입니다.

| 셀 | 유형 | 역할 및 근거 |
|---|---|---|
| 1 | Markdown | 제목 |
| 2 | Code | [고정 입력과 순전파](notebooks/backprop_derivation.ipynb#L32-L72) |
| 3 | Code | [BCE 손실 계산](notebooks/backprop_derivation.ipynb#L90-L120) |
| 4 | Code | [6개 기울기 계산, Shape 확인](notebooks/backprop_derivation.ipynb#L152-L200) |
| 5 | Markdown | [수식 유도 및 손계산 기대값](notebooks/backprop_derivation.ipynb#L207-L297) |
| 6 | Code | [기대값과 실제값 비교](notebooks/backprop_derivation.ipynb#L321-L363) |

**기본 개념 및 예시:** Markdown은 수식과 계산 근거를 읽는 영역이고, Code는 계산을 실제 실행하는 영역입니다. 셀 5에 기록한 ∂L/∂z1=[−0.0440,−0.0517]을 셀 6의 hand_calculated에 정의하고 numpy_results와 비교합니다.

~~~python
np.array_equal(np.round(expected, 4), np.round(actual, 4))
~~~

**핵심 답변:** 순전파와 손실, 역전파 계산, 수식 유도, 결과 검증을 별도 셀에 배치하여 추적 가능하도록 했습니다.

**상세 답변:** 전체 Run All 후 여섯 비교가 모두 PASS인지 확인합니다.

<a name="q18"></a>
### Q18. 수학공식을 코드에 어떻게 문서화했는가?

**결과물:** Python 함수의 Docstring·주석 및 Notebook의 Markdown 수식.

**사례 1: 행렬 변환** — [linear_algebra.py 16–18행](src/linear_algebra.py#L16-L18)

~~~python
def transform_points(matrix, points):
    """Apply a 2x2 matrix transformation to 2D points."""
    return matrix @ points
~~~

수학 기호 $v'=Av$의 행렬 곱을 Python의 @ 연산으로 표현했습니다.

**사례 2: 중심차분** — [calculus.py 10–12행](src/calculus.py#L10-L12)

~~~python
def numerical_derivative(f, x, h=1e-5):
    """Calculate a numerical derivative using central differences."""
    return (f(x + h) - f(x - h)) / (2 * h)
~~~

공식의 분자와 분모를 코드에 그대로 대응시켰습니다.

**사례 3: 타원형 Gradient** — [optimizer.py 200–207행](src/optimizer.py#L200-L207). Docstring에 함수식을 기록하고 $2x,20y$를 반환합니다.

**사례 4: MLE 유도** — [probability_loss.ipynb 214–281행](notebooks/probability_loss.ipynb#L214-L281). Markdown의 LaTeX 수식으로 정규분포 가정부터 로그우도, MSE의 등가성까지 설명합니다.

**핵심 답변:** 간단한 공식은 함수명·Docstring·코드 표현으로 연결했고, 긴 유도 과정은 Notebook Markdown에서 단계별로 보여주었습니다.

**상세 답변:** 이 README는 수식과 소스 위치를 한 곳에서 대조할 수 있도록 보완한 문서입니다.

<a name="q19"></a>
### Q19. 프로젝트 재현성을 위해 어떤 조치를 취했는가?

**결과물:** [requirements.txt](requirements.txt) · [.gitignore](.gitignore) · 실행 방법 · 저장된 [PNG 결과](outputs/).

| 조치 | 실제 근거 |
|---|---|
| 난수 시드 | [Power Iteration 119–124행](src/linear_algebra.py#L119-L124), [SVD 샘플 168–181행](src/linear_algebra.py#L168-L181), 확률 Notebook 셀 2 |
| 고정 샘플 데이터 | [64×64 합성 이미지](src/linear_algebra.py#L172-L183), [역전파 고정 입력·가중치](notebooks/backprop_derivation.ipynb#L32-L72) |
| 고정 실험 설정 | [GD 초기점, 학습률, 반복 횟수](src/optimizer.py#L30-L46) |
| 의존성 버전 | [requirements.txt](requirements.txt) |
| 실행 방식 | 독립 실행 진입점과 Notebook Run All |
| 결과 저장 | outputs/ PNG, Notebook 출력, 터미널 PASS |

**기본 개념:** 재현성은 같은 입력과 실행 조건에서 동일한 실험을 반복할 수 있도록 하는 것입니다.

~~~python
np.random.seed(42)
~~~

~~~bash
python -m pip install -r requirements.txt
~~~

**핵심 답변:** 난수 시드, 고정 입력 및 조건, 의존성 버전, 실행 경로와 결과를 기록했습니다.

**상세 답변:** 운영체제·하위 의존성·BLAS 등의 차이로 미세한 부동소수점 오차는 있을 수 있으므로 검증에 허용오차를 설정했습니다.

## 항목 3. 수학적 원리와 실험 설명

<a name="q20"></a>
### Q20. 행렬식이 면적 변화율과 같음을 왜 검증하고, 코드에서 어떻게 확인했는가?

**결과물:** [Q02 면적비 결과](#q02) · [Q01 변환 그림](#q01).

**코드:** [신발끈 공식 84–92행](src/linear_algebra.py#L84-L92) · [실제·이론 면적비 비교 95–116행](src/linear_algebra.py#L95-L116)

**기본 공식:**

$$
S=\frac12\left|\sum_{i=1}^{N}(x_i y_{i+1}-y_i x_{i+1})\right|,\quad
\frac{S_{\mathrm{after}}}{S_{\mathrm{before}}}=|\det(A)|
$$

마지막 점의 다음 점은 첫 점입니다. 코드의 np.roll은 이웃 좌표를 한 칸 이동해 이 계산을 수행합니다.

**예시:** 스케일링 (2,0.5)에서는 단위 원의 면적 π가 반지름 2와 0.5인 타원의 면적 π×2×0.5=π가 됩니다. 실제 코드는 원을 다각형으로 근사하지만 전후 비율은 동일하게 1입니다.

**핵심 답변:** 행렬식의 절댓값이 선형변환의 면적 배율이라는 이론을 좌표 변환 및 기하학적 면적 계산으로 독립 확인함으로써 행렬 적용과 면적 공식이 올바른지 검증합니다.

**상세 답변:** 세 변환이 모두 면적 보존 예제이므로, 추가로 det≠1인 행렬을 시험하면 일반적인 배율 검증을 강화할 수 있습니다.

<a name="q21"></a>
### Q21. Power Iteration에서 대칭행렬을 사용한 이유와 tol, max_iter 설정은?

**결과물:** [Q03 고유값 검증 및 21회 수렴](#q03).

**코드:** [power_iteration 119–148행](src/linear_algebra.py#L119-L148) · [검증 행렬 및 NumPy 비교 240–259행](src/linear_algebra.py#L240-L259)

**기본 공식:** 대칭행렬은 $A=A^T$이며 실수 고유값과 서로 직교하는 고유벡터를 갖도록 선택할 수 있습니다.

$$
A=\begin{bmatrix}4&1\\1&3\end{bmatrix},\qquad
\det(A-\lambda I)=(4-\lambda)(3-\lambda)-1
$$

$$
\lambda^2-7\lambda+11=0,\qquad \lambda=\frac{7\pm\sqrt5}{2}
$$

**예시 및 조건:** 두 고유값의 절댓값 비율은 약 2.382/4.618=0.516입니다. 지배 고유값은 양수이고 절댓값이 다른 고유값보다 크며, 초기 벡터에 그 방향 성분이 있어 반복이 안정적으로 수렴합니다.

~~~python
# 기존 구현의 종료 조건
if (
    np.linalg.norm(new_vector - vector) < tol
    and abs(new_eigenvalue - eigenvalue) < tol
):
    return new_eigenvalue, new_vector, iteration + 1
~~~

tol=1e-6: 연속 벡터 차이 및 고유값 변화가 모두 이 값보다 작을 때 종료. max_iter=1000: 최대 반복 한도이며 미수렴하면 RuntimeError를 발생시킵니다.

**핵심 답변:** 대칭행렬은 고유값이 실수이고 이 실험에서는 지배 고유값이 뚜렷하므로 검증에 적합합니다.

**상세 답변:** 대칭이라는 조건만으로 모든 행렬의 Power Iteration 수렴이 보장되지는 않습니다. 현재 양의 지배 고유값, 고유값 간격, 초기 벡터 조건에서 21회에 수렴했습니다.

<a name="q22"></a>
### Q22. 2층 신경망의 역전파에서 연쇄 법칙이 필요한 이유와 ∂L/∂W1까지의 손계산은?

**결과물:** [backprop_derivation.ipynb](notebooks/backprop_derivation.ipynb) 셀 4·5·6 및 [Q08 검증표](#q08).

**코드:** [역전파 계산 152–183행](notebooks/backprop_derivation.ipynb#L152-L183) · [6단계 Markdown 유도 234–289행](notebooks/backprop_derivation.ipynb#L234-L289)

**기본 공식:** $dy/dx=(dy/du)(du/dx)$. 신경망에서 W1의 변화는 z1→a1→z2→ŷ→L 순으로 전달되므로 각 단계의 미분을 곱합니다. 아래에서는 중간값을 충분한 정밀도로 사용한 뒤 최종 네 자리로 반올림합니다.

**손계산 준비:** [Q07](#q07)에서 x=[1,0], a1≈[0.524979,0.574443], W2=[0.5,0.6], ŷ≈0.647292, y=1.

**1단계. 손실을 예측값으로 미분**

$$
\frac{\partial L}{\partial\hat y}=-\frac y{\hat y}+\frac{1-y}{1-\hat y}=-\frac1{0.647292}\approx-1.5449
$$

**2단계. 출력층 선형값으로 미분**

$$
\frac{\partial L}{\partial z_2}=\frac{\partial L}{\partial\hat y}\hat y(1-\hat y)=\hat y-y\approx-0.3527
$$

**3단계. 출력층 가중치 W2로 미분**

$$
\frac{\partial L}{\partial W_2}=\frac{\partial L}{\partial z_2}a_1\approx-0.352708[0.524979,0.574443]=[-0.1852,-0.2026]
$$

**4단계. 은닉층 활성화 a1로 미분**

$$
\frac{\partial L}{\partial a_1}=\frac{\partial L}{\partial z_2}W_2\approx-0.352708[0.5,0.6]=[-0.1764,-0.2116]
$$

**5단계. 은닉층 선형값 z1으로 미분**

$$
\frac{\partial L}{\partial z_1}=\frac{\partial L}{\partial a_1}\odot a_1(1-a_1)
$$

첫 원소: −0.176354×0.524979×(1−0.524979)≈−0.0440.

두 번째 원소: −0.211625×0.574443×(1−0.574443)≈−0.0517.

**6단계. 첫 번째 층 가중치 W1로 미분**

$$
\frac{\partial L}{\partial W_1}=\frac{\partial L}{\partial z_1}x^T
=\begin{bmatrix}-0.0440\\-0.0517\end{bmatrix}
\begin{bmatrix}1&0\end{bmatrix}
=\begin{bmatrix}-0.0440&0\\-0.0517&0\end{bmatrix}
$$

여기서 ⊙는 같은 위치 원소끼리의 곱, 마지막 식은 외적(np.outer)입니다. x₂=0이므로 W1의 두 번째 열 기울기는 0입니다.

**핵심 답변:** 앞쪽 가중치는 손실에 직접 연결되지 않으므로 연쇄법칙으로 중간 단계들의 변화율을 곱해 손실에 대한 기울기를 구합니다.

**상세 답변:** 역전파는 기울기를 계산하는 단계이고, 실제 가중치를 바꾸는 것은 이후 최적화 단계입니다.

<a name="q23"></a>
### Q23. MSE 최소화가 정규분포 가정하에서 MLE와 동일한 이유는?

**결과물:** [probability_loss.ipynb](notebooks/probability_loss.ipynb) 셀 5의 MSE and Maximum Likelihood Estimation.

**코드:** [정규 오차, 조건부 PDF, 로그우도 유도 214–281행](notebooks/probability_loss.ipynb#L214-L281)

**1단계. 예측과 관측값의 관계 가정**

$$
y_i=f_\theta(x_i)+\epsilon_i,\qquad \epsilon_i\sim\mathcal N(0,\sigma^2)
$$

θ는 학습할 파라미터, ε는 오차입니다. 각 오차는 독립이고 같은 고정 분산을 가진다고 가정합니다.

**2단계. 각 관측값의 조건부 확률밀도**

$$
p(y_i|x_i,\theta)=\frac{1}{\sqrt{2\pi\sigma^2}}
\exp\left(-\frac{(y_i-f_\theta(x_i))^2}{2\sigma^2}\right)
$$

**3단계. 독립 관측값의 밀도를 곱해 우도 구성**

$$
\mathcal L(\theta)=\prod_{i=1}^n p(y_i|x_i,\theta)
$$

**4단계. 로그를 취해 곱을 합으로 바꿈**

$$
\log\mathcal L(\theta)=-\frac n2\log(2\pi\sigma^2)-\frac1{2\sigma^2}\sum_{i=1}^n(y_i-f_\theta(x_i))^2
$$

**5단계. 최대화 문제를 최소화 문제로 변환**

분산이 고정되어 있으면 첫 항은 θ와 무관한 상수입니다. 두 번째 항은 제곱오차가 작아질수록 커집니다.

$$
\arg\max_\theta\mathcal L(\theta)=\arg\min_\theta\sum_i(y_i-f_\theta(x_i))^2=\arg\min_\theta\frac1n\sum_i(y_i-f_\theta(x_i))^2
$$

**예시:** 정답 [3,5,7], 예측 [2,5,8]이라면 오차 [1,0,-1], 제곱오차합 2, MSE=2/3≈0.6667입니다. σ²=1로 고정한 경우 음의 로그우도는 상수+1이므로, 더 작은 제곱오차를 만드는 모델이 더 높은 우도를 갖습니다.

**핵심 답변:** 정규분포를 따르는 독립 오차와 고정 분산을 가정하면 음의 로그우도는 MSE의 양의 상수배와 상수의 합이 됩니다.

**상세 답변:** 따라서 MSE 최소화와 MLE의 최적 파라미터가 같습니다. MSE 자체가 확률값이라는 뜻은 아닙니다.

<a name="q24"></a>
### Q24. Momentum이 더 빠르게 수렴하는 원리와 타원형 함수에서 차이가 두드러지는 이유는?

**결과물:** [outputs/elliptical_comparison.png](outputs/elliptical_comparison.png) · python src/optimizer.py의 Momentum Advantage Experiment.

**코드:** [Momentum 49–68행](src/optimizer.py#L49-L68) · [타원형 실험 200–270행](src/optimizer.py#L200-L270) · [학습률별 추가 실험 273–300행](src/optimizer.py#L273-L300)

**기본 공식:** $v_{t+1}=0.9v_t+\eta\nabla f(w_t),\quad w_{t+1}=w_t-v_{t+1}$.

**예시:** 초기 (5,5), lr=0.01. 첫 이동은 두 방법 모두 (4.9,4). 다음 Gradient는 (9.8,80)입니다. GD는 (4.802,3.2), Momentum은 이전 이동 (0.1,1)에 0.9를 곱해 더하므로 (4.712,2.3)입니다.

| 타원형 함수, 100회 | Vanilla GD Loss | Momentum Loss |
|---:|---:|---:|
| lr=0.005 | 3.34949205 | 0.00366794 |
| lr=0.010 | 0.43969867 | 0.00247956 |
| lr=0.020 | 0.00711519 | 0.00712596 |
| lr=0.040 | 0.00000143 | 0.00078282 |

**핵심 답변:** Momentum은 이전 이동량을 누적하여 완만한 방향의 진행을 가속합니다. 타원형 함수는 y 방향 곡률이 x의 10배여서 lr=0.01 실험에서 효과가 두드러집니다.

**상세 답변:** GD에서는 가파른 방향이 학습률의 한계를 정하고 완만한 방향으로는 느리게 이동할 수 있습니다. Momentum은 같은 방향의 이전 이동을 누적해 완만한 방향 진행을 가속하고, 방향이 번갈아 바뀌는 기울기는 일부 상쇄할 수 있습니다. 이 실험의 lr=0.01에서는 손실이 약 177배 낮지만, 다른 학습률에서는 GD가 더 낮을 수도 있습니다. 최종 손실 비율을 수렴 시간의 배율로 해석하지 않습니다.

## 항목 4. 핵심 개념 질문

<a name="q25"></a>
### Q25. 고유값 분해에서 고유벡터가 나타내는 기하학적 의미는?

**결과물:** [Q03 고유벡터 검증](#q03).

**코드:** [power_iteration 119–148행](src/linear_algebra.py#L119-L148) · [고유값 검증 240–259행](src/linear_algebra.py#L240-L259)

**공식:** $Av=\lambda v,\quad v\ne0$.

**예시:** A=[[4,1],[1,3]], v≈[0.85065,0.52573]에 A를 곱하면 약 [3.9283,2.4278]입니다. 이는 v에 4.618034를 곱한 것과 같은 방향입니다.

**핵심 답변:** 고유벡터는 행렬 변환 후에도 같은 직선 위에 남는 0이 아닌 벡터입니다.

**상세 답변:** 고유값은 그 방향의 배율이고, 음수이면 방향이 반대가 됩니다. 고유값이 0이면 영벡터로 변합니다. 고유벡터를 통해 변환이 각 특징 방향을 어떻게 확대·축소하는지 해석할 수 있습니다.

<a name="q26"></a>
### Q26. Learning Rate가 너무 크면 어떤 문제가 발생하는가?

**결과물:** [Q10 학습률 실험 그래프](#q10).

**코드:** [VanillaGD 갱신식 25–27행](src/optimizer.py#L25-L27) · [학습률별 실험 158–197행](src/optimizer.py#L158-L197)

**공식:** $w_{t+1}=w_t-\eta g_t$. 원형 함수에서는 $x_{t+1}=(1-2\eta)x_t$.

**예시:** x=5에서 lr=1이면 5→−5→5로 진동하고, lr=1.2이면 5→−7→9.8로 절댓값이 커집니다.

**핵심 답변:** 학습률이 너무 크면 최소점을 지나치며 진동하거나 발산합니다. 학습률은 한 번 이동할 크기를 결정합니다.

**상세 답변:** 너무 크면 최소점을 지나쳐 반복 진동하거나 손실이 확대되어 발산합니다. 원형 함수는 `0 < lr < 1`에서 수렴하며, 타원형 함수에서는 y 방향 갱신 배율이 1−20lr이므로 Vanilla GD의 전체 수렴에는 `0 < lr < 0.1`이 필요합니다. 따라서 적절한 학습률은 함수 곡률에 따라 달라집니다.

<a name="q27"></a>
### Q27. MSE 손실 함수와 정규분포 가정은 어떻게 연결되는가?

**결과물:** [Q23 MSE–MLE 전체 유도](#q23).

**코드:** [probability_loss.ipynb 214–281행](notebooks/probability_loss.ipynb#L214-L281)

**공식:**

$$
\mathrm{MSE}=\frac1n\sum_i(y_i-\hat y_i)^2,\quad
-\log\mathcal L=\frac n2\log(2\pi\sigma^2)+\frac n{2\sigma^2}\mathrm{MSE}
$$

**예시:** 정답 5에 대한 예측값이 4이면 제곱오차 1, 예측값이 2이면 제곱오차 9입니다. 평균 0의 같은 분산인 정규 오차모델에서는 두 번째 오차에 더 낮은 밀도가 부여됩니다.

**핵심 답변:** 오차가 독립적이고 평균 0, 고정 분산의 정규분포를 따른다면 작은 제곱오차를 만드는 모델이 관측 데이터를 설명할 우도가 더 높습니다.

**상세 답변:** 따라서 음의 로그우도를 줄이는 최적화가 MSE 최소화로 연결됩니다.

<a name="q28"></a>
### Q28. 2층 신경망에서 연쇄법칙은 어떻게 적용되는가?

**결과물:** [Q22 단계별 손계산](#q22) · [Q08 검증표](#q08).

**코드:** [역전파 구현 152–183행](notebooks/backprop_derivation.ipynb#L152-L183) · [연쇄법칙 수식 234–289행](notebooks/backprop_derivation.ipynb#L234-L289)

**기본 공식:** 은닉 노드 j, 입력 i에 대한 가중치 $W_{1,ji}$의 손실 기울기는

$$
\frac{\partial L}{\partial W_{1,ji}}=
\frac{\partial L}{\partial\hat y}\frac{\partial\hat y}{\partial z_2}
\frac{\partial z_2}{\partial a_{1,j}}\frac{\partial a_{1,j}}{\partial z_{1,j}}
\frac{\partial z_{1,j}}{\partial W_{1,ji}}
$$

$$
=(\hat y-y)W_{2,j}\,a_{1,j}(1-a_{1,j})x_i
$$

**예시:** W1의 첫 행 첫 열은 (0.647292−1)×0.5×0.524979×(1−0.524979)×1≈−0.0440입니다.

**핵심 답변:** 마지막 손실의 변화율부터 시작해 각 계산 단계의 미분을 순서대로 곱하면 앞쪽 가중치의 기울기를 얻을 수 있습니다.

**상세 답변:** 이렇게 계산한 기울기를 최적화가 가중치 수정에 사용합니다.

<a name="q29"></a>
### Q29. Momentum이 Vanilla GD보다 빠르게 수렴하는 이유는?

**결과물:** [Q11 원형 함수 비교](#q11) · [Q12 타원형 함수 비교](#q12) · [Q24 학습률별 결과](#q24).

**코드:** [VanillaGD 18–27행](src/optimizer.py#L18-L27) · [Momentum 49–68행](src/optimizer.py#L49-L68)

**공식:**

$$
\mathrm{GD}:w_{t+1}=w_t-\eta g_t,\quad
\mathrm{Momentum}:v_{t+1}=\beta v_t+\eta g_t,\ w_{t+1}=w_t-v_{t+1}
$$

**예시:** 설명용으로 같은 방향의 기울기 2가 계속된다고 가정하고 lr=0.1, β=0.9이면 GD 이동량은 매번 0.2입니다. Momentum의 이동량은 0.2→0.38→0.542로 누적됩니다. 실제 실험에서는 위치에 따라 기울기가 바뀝니다.

**핵심 답변:** Momentum은 현재 기울기만 사용하는 GD와 달리 이전 이동량도 감쇠해 반영하므로 일관된 방향으로 진행할 때 가속할 수 있습니다.

**상세 답변:** 반대로 관성 때문에 최소점을 지나칠 수 있으므로 항상 더 빠르지는 않습니다. 이 프로젝트에서는 타원형 함수의 lr=0.01 조건에서 효과를 확인했습니다.

## 구현 제약 및 추가 과제

- NumPy로 핵심 계산, Matplotlib으로 시각화하며 자동 미분 프레임워크를 사용하지 않았습니다.
- np.linalg.eig는 Power Iteration의 검증에만 사용합니다. SVD는 np.linalg.svd를 사용합니다.
- 추가 학습 과제인 Adam, Newton Method, Entropy·KL-Divergence·Cross-Entropy 별도 구현은 현재 범위에 포함하지 않았습니다. Cross-Entropy의 수식 유도 및 역전파 예제의 BCE 계산은 구현되어 있습니다.

