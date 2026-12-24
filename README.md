# AI_Math

AI 모델의 학습 원리를 수학으로 직접 구현하고 검증하는 프로젝트입니다. NumPy로 계산하고 Matplotlib으로 행렬 변환과 학습 경로, 확률분포를 시각화했습니다. 자동 미분 프레임워크(PyTorch, TensorFlow, JAX)는 사용하지 않습니다.

## 목차

- [1. 프로젝트 개요](#overview)
- [2. 구조 및 개발 환경](#structure)
- [3. 선형대수](#linear-algebra)
- [4. 미적분](#calculus)
- [5. 신경망과 역전파](#neural-network)
- [6. 최적화](#optimization)
- [7. 확률·통계와 손실 함수](#probability)
- [8. 실행 방법](#run)
- [9. 검증 결과 및 제한 사항](#validation)

<a name="overview"></a>
## 1. 프로젝트 개요

이번 프로젝트는 복잡한 AI 학습을 구성하는 수학적 계산을 작은 실험으로 나누어 이해하는 데 목적이 있습니다.

~~~mermaid
flowchart LR
 A["입력 · 가중치"] --> B["순전파 · 예측"]
 B --> C["손실 계산"]
 C --> D["역전파 · 기울기"]
 D --> E["최적화 · 가중치 갱신"]
 E --> B
~~~

| 수학 영역 | AI 학습에서의 역할 | 구현 |
|---|---|---|
| 선형대수 | 데이터를 벡터·행렬로 구조화하고 계산 | 행렬 변환, 고유값, SVD |
| 미적분 | 값의 변화율과 손실의 기울기 계산 | 중심차분, Gradient |
| 역전파 | 손실에 대한 각 가중치의 기울기 계산 | 2층 신경망, 연쇄법칙 |
| 최적화 | 기울기를 사용하여 가중치 갱신 | Vanilla GD, Momentum |
| 확률·통계 | 예측 확률과 손실 함수의 통계적 근거 | PDF, PMF, Softmax, MLE |

실험은 각 원리를 분리하여 확인하도록 설계했습니다. 최적화 실험은 신경망 학습 전체가 아니라 목적함수의 좌표 갱신을 직접 보여주는 별도 실험입니다.

<a name="structure"></a>
## 2. 구조 및 개발 환경

<a name="modules"></a>
### 2.1 디렉터리 구조 및 모듈 책임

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
| linear_algebra.py | 행렬 계산, 면적·고유값 검증, 영상 압축 | [transform_points 16–18](src/linear_algebra.py#L16-L18), [power_iteration 125–154](src/linear_algebra.py#L125-L154) |
| calculus.py | 수치미분·Gradient 계산 및 시각화 | [numerical_derivative 10–12](src/calculus.py#L10-L12), [plot_gradient 41–81](src/calculus.py#L41-L81) |
| optimizer.py | 가중치 또는 좌표 갱신, 알고리즘 성능 비교 | [run 30–37](src/optimizer.py#L30-L37), [VanillaGD 18–27](src/optimizer.py#L18-L27), [Momentum 53–72](src/optimizer.py#L53-L72) |
| backprop_derivation.ipynb | 순전파·연쇄법칙 유도·검증 | [Markdown 및 검증 셀](notebooks/backprop_derivation.ipynb) |
| probability_loss.ipynb | 확률분포, Softmax, 손실의 확률적 근거 | [확률 및 MLE Notebook](notebooks/probability_loss.ipynb) |

**개념:** 관심사 분리(Separation of Concerns). 계산 함수와 그래프·검증 함수를 구분하면 수정과 테스트가 쉽습니다.

**구현 예시:** 각 Python 파일의 실행 진입점은 [linear_algebra 219행](src/linear_algebra.py#L219), [calculus 84행](src/calculus.py#L84), [optimizer 302행](src/optimizer.py#L302)입니다.

~~~python
if __name__ == "__main__":
    # 해당 모듈의 실험 실행
~~~

수학 영역별로 독립 실행 가능한 모듈을 나눴으며, 수식 유도와 과정 확인이 중요한 역전파 및 확률·통계는 Notebook으로 분리했습니다.

각 스크립트는 직접 실행할 때만 실험을 실행합니다. 따라서 다른 파일에서 계산 함수를 import하여 사용할 때 불필요한 그래프 생성이 자동 실행되지 않습니다.

<a name="environment"></a>
### 2.2 개발 환경

| 항목 | 프로젝트 지정 환경 |
|---|---|
| Python | 3.9.6 |
| NumPy | 2.0.2 |
| Matplotlib | 3.9.4 |
| Seaborn | 0.13.2 |
| Jupyter Notebook | 7.5.8 |

<a name="documentation"></a>
### 2.3 수학 공식의 코드 문서화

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

**사례 3: 타원형 Gradient** — [optimizer.py 166–173행](src/optimizer.py#L166-L173). Docstring에 함수식을 기록하고 $2x,20y$를 반환합니다.

**사례 4: MLE 유도** — [probability_loss.ipynb 214–281행](notebooks/probability_loss.ipynb#L214-L281). Markdown의 LaTeX 수식으로 정규분포 가정부터 로그우도, MSE의 등가성까지 설명합니다.

간단한 공식은 함수명·Docstring·코드 표현으로 연결했고, 긴 유도 과정은 Notebook Markdown에서 단계별로 보여주었습니다.

이 README는 수식과 소스 위치를 한 곳에서 대조할 수 있도록 보완한 문서입니다.

<a name="reproducibility"></a>
### 2.4 재현 가능한 실험

**결과물:** [requirements.txt](requirements.txt) · [.gitignore](.gitignore) · 실행 방법 · 저장된 [PNG 결과](outputs/).

| 조치 | 실제 근거 |
|---|---|
| 난수 시드 | [Power Iteration 125–130행](src/linear_algebra.py#L125-L130), [SVD 샘플 174–187행](src/linear_algebra.py#L174-L187), 확률 Notebook 셀 2 |
| 고정 샘플 데이터 | [64×64 합성 이미지](src/linear_algebra.py#L178-L189), [역전파 고정 입력·가중치](notebooks/backprop_derivation.ipynb?plain=1#L38-L72) |
| 고정 실험 설정 | [GD 초기점, 학습률, 반복 횟수](src/optimizer.py#L40-L50) |
| 의존성 버전 | [requirements.txt](requirements.txt) |
| 실행 방식 | 독립 실행 진입점과 Notebook Run All |
| 결과 저장 | outputs/ PNG, Notebook 출력, 터미널 PASS |

**개념:** 재현성은 같은 입력과 실행 조건에서 동일한 실험을 반복할 수 있도록 하는 것입니다.

~~~python
np.random.seed(42)
~~~

~~~bash
python -m pip install -r requirements.txt
~~~

난수 시드, 고정 입력 및 조건, 의존성 버전, 실행 경로와 결과를 기록했습니다.

운영체제·하위 의존성·BLAS 등의 차이로 미세한 부동소수점 오차는 있을 수 있으므로 검증에 허용오차를 설정했습니다.

<a name="linear-algebra"></a>
## 3. 선형대수

선형대수는 좌표와 데이터를 행렬로 변환하고, 변환에서 보존되는 방향과 주요 패턴을 해석하는 데 사용됩니다. 실험은 [src/linear_algebra.py](src/linear_algebra.py)에서 실행합니다.

<a name="matrix"></a>
### 3.1 회전·스케일링·전단 변환

**결과물:** [outputs/matrix_transformations.png](outputs/matrix_transformations.png)

![단위 원의 회전, 스케일링, 전단 변환 비교](outputs/matrix_transformations.png)

**실행:** python src/linear_algebra.py

**코드:** [단위 원 생성·행렬 곱 10–18행](src/linear_algebra.py#L10-L18) · [변환 행렬 정의, 3개 그래프 생성 및 저장 21–87행](src/linear_algebra.py#L21-L87)

**수학적 원리:** 좌표 벡터 $v=(x,y)^T$에 변환 행렬 $A$를 곱하면 $v'=Av$입니다.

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

원본과 변환된 좌표를 각각 그려 하나의 Figure에 3개 그래프를 비교 출력했습니다.

원을 회전하면 외형이 같아 두 선이 겹치는 것이 정상입니다. 회전 여부는 점 (1,0)이 (0.7071,0.7071)로 이동한 표시로 확인합니다. 코드의 plot은 PNG 저장 후 Figure를 닫으므로 터미널 실행 시 별도 그래프 창이 뜨지 않아도 정상입니다.

<a name="area"></a>
### 3.2 행렬식과 면적 변화율

**결과물:** python src/linear_algebra.py의 터미널 출력.

| 변환 | 실제 면적비 | 절댓값 det(A) | 상대오차 | 검증 |
|---|---:|---:|---:|---|
| 회전 | 1.000000 | 1.000000 | 0.000000% | PASS |
| 스케일링 | 1.000000 | 1.000000 | 0.000000% | PASS |
| 전단 | 1.000000 | 1.000000 | 0.000000% | PASS |

**코드:** [신발끈 공식과 면적비 검증 90–122행](src/linear_algebra.py#L90-L122) · [세 행렬 검증 실행 219–241행](src/linear_algebra.py#L219-L241)

**수학적 원리:**

$$
\det\begin{bmatrix}a&b\\c&d\end{bmatrix}=ad-bc,\quad
r=\frac{S_{\mathrm{after}}}{S_{\mathrm{before}}}=|\det(A)|
$$

$$
\mathrm{Error}(\%)=\frac{|r-|\det(A)||}{|\det(A)|}\times100
$$

**예시:** 스케일링의 행렬식은 2×0.5−0×0=1. 가로가 2배, 세로가 절반이므로 면적은 그대로입니다. 실제 면적비 1과 예상 면적비 1의 차이는 0입니다.

세 변환의 상대오차가 모두 표시상 0%로 1% 이내입니다. 단위 원을 구성하는 점들의 다각형 면적을 신발끈 공식으로 구한 뒤 변환 전후 비율을 비교했습니다.

세 변환 모두 표시상 오차 0%, 기준 1% 이내입니다. 행렬식이 0인 경우 코드에서는 절대오차로 비교합니다.

<a name="area-principle"></a>
#### 다각형 면적 계산 원리

**코드:** [신발끈 공식 90–98행](src/linear_algebra.py#L90-L98) · [실제·이론 면적비 비교 101–122행](src/linear_algebra.py#L101-L122)

**수학적 원리:**

$$
S=\frac12\left|\sum_{i=1}^{N}(x_i y_{i+1}-y_i x_{i+1})\right|,\quad
\frac{S_{\mathrm{after}}}{S_{\mathrm{before}}}=|\det(A)|
$$

마지막 점의 다음 점은 첫 점입니다. 코드의 np.roll은 이웃 좌표를 한 칸 이동해 이 계산을 수행합니다.

**예시:** 스케일링 (2,0.5)에서는 단위 원의 면적 π가 반지름 2와 0.5인 타원의 면적 π×2×0.5=π가 됩니다. 실제 코드는 원을 다각형으로 근사하지만 전후 비율은 동일하게 1입니다.

행렬식의 절댓값이 선형변환의 면적 배율이라는 이론을 좌표 변환 및 기하학적 면적 계산으로 독립 확인함으로써 행렬 적용과 면적 공식이 올바른지 검증합니다.

세 변환이 모두 면적 보존 예제이므로, 추가로 det≠1인 행렬을 시험하면 일반적인 배율 검증을 강화할 수 있습니다.

<a name="eigen"></a>
### 3.3 고유값과 고유벡터 추정

**결과물:** python src/linear_algebra.py의 Power Iteration Validation.

| 측정 항목 | 결과 |
|---|---|
| Power Iteration 고유값 | 4.618034 |
| NumPy 고유값 | 4.618034 |
| 고유벡터 | [0.85065045, 0.52573169] |
| 반복 횟수 | 21 |
| 오차 | 0.000000% (출력 자릿수), PASS |

**코드:** [Power Iteration 구현 125–154행](src/linear_algebra.py#L125-L154) · [검증 행렬·np.linalg.eig·오차 244–265행](src/linear_algebra.py#L244-L265)

**수학적 원리:**

$$
Av=\lambda v,\qquad v_{t+1}=\frac{Av_t}{\|Av_t\|_2},\qquad \lambda_{t+1}=v_{t+1}^TAv_{t+1}
$$

**예시:** 테스트 행렬 A=[[4,1],[1,3]]의 두 고유값은 $(7+\sqrt5)/2\approx4.618034$와 $(7-\sqrt5)/2\approx2.381966$입니다. 구한 벡터를 A에 곱하면 약 [3.9283,2.4278]이며, 4.618034를 벡터에 곱한 결과와 거의 같습니다.

NumPy와의 고유값 오차가 표시상 0%로 기준 5% 이내입니다. 벡터에 행렬을 반복해서 곱하고 길이를 1로 정규화해 지배 고유벡터 방향으로 수렴시켰습니다.

검증에만 사용한 NumPy 고유값과의 상대오차는 5%보다 작습니다. 대칭행렬 선택 및 종료 기준은 [Power Iteration 수렴 조건](#eigen-convergence)을 참고합니다.

고유벡터는 행렬 변환 후에도 같은 직선 위에 남는 0이 아닌 벡터입니다.

고유값은 그 방향의 배율이고, 음수이면 방향이 반대가 됩니다. 고유값이 0이면 영벡터로 변합니다. 고유벡터를 통해 변환이 각 특징 방향을 어떻게 확대·축소하는지 해석할 수 있습니다.

<a name="eigen-convergence"></a>
#### 대칭행렬과 반복 수렴 조건

**코드:** [power_iteration 125–154행](src/linear_algebra.py#L125-L154) · [검증 행렬 및 NumPy 비교 246–265행](src/linear_algebra.py#L246-L265)

**수학적 원리:** 대칭행렬은 $A=A^T$이며 실수 고유값과 서로 직교하는 고유벡터를 갖도록 선택할 수 있습니다.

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

대칭행렬은 고유값이 실수이고 이 실험에서는 지배 고유값이 뚜렷하므로 검증에 적합합니다.

대칭이라는 조건만으로 모든 행렬의 Power Iteration 수렴이 보장되지는 않습니다. 현재 양의 지배 고유값, 고유값 간격, 초기 벡터 조건에서 21회에 수렴했습니다.

<a name="svd"></a>
### 3.4 SVD 이미지 압축 및 복원

**결과물:** [outputs/svd_compression.png](outputs/svd_compression.png)

![원본과 k=10,50,100 요청의 SVD 복원 비교](outputs/svd_compression.png)

**실행:** python src/linear_algebra.py

**코드:** [특이값 분해·상위 k개 복원 157–171행](src/linear_algebra.py#L157-L171) · [64×64 샘플 생성, Figure, MSE 174–217행](src/linear_algebra.py#L174-L217)

**수학적 원리:**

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

원본과 세 요청값의 복원 결과가 1행 4열 Figure에 저장됩니다.

단, 원본 크기 때문에 k=100 복원은 실제 k=64입니다. 이는 코드가 min(k, len(singular_values))로 제한한 결과이며, 실제 rank 100을 구현한 것은 아닙니다.

<a name="calculus"></a>
## 4. 미적분

미분은 입력이 변할 때 함수 결과가 얼마나 빠르게 변하는지를 계산합니다. 신경망에서는 손실에 대한 가중치의 변화율을 계산하여 개선 방향을 찾습니다. 실험은 [src/calculus.py](src/calculus.py)에서 수행합니다.

<a name="derivative"></a>
### 4.1 중심차분법을 이용한 수치미분

**결과물:** python src/calculus.py의 Numerical Differentiation Validation.

~~~text
Numerical derivative: 6.00000000
Analytical derivative: 6.00000000
Absolute error: 0.0000000000
Validation: PASS
~~~

**코드:** [중심차분법·검증 함수 10–17행](src/calculus.py#L10-L17) · [오차 계산 및 PASS 20–33행](src/calculus.py#L20-L33)

**수학적 원리:**

$$
f(x)=x^2,\qquad f'(x)=2x,\qquad
f'(x)\approx\frac{f(x+h)-f(x-h)}{2h}
$$

**예시:** x=3, h=0.00001에서 f(3.00001)=9.0000600001, f(2.99999)=8.9999400001입니다. 차이 0.00012를 0.00002로 나누면 6입니다. 해석미분도 2×3=6입니다.

절대오차가 기준 0.0001 이하이므로 PASS입니다.

화면에서 0으로 보이는 것은 출력 자릿수에서 반올림된 결과이며 부동소수점 오차가 있을 수 있습니다.

<a name="gradient"></a>
### 4.2 등고선과 Gradient 시각화

**결과물:** [outputs/gradient_contour.png](outputs/gradient_contour.png)

![원형 등고선과 바깥쪽을 향하는 Gradient 화살표](outputs/gradient_contour.png)

**실행:** python src/calculus.py

**코드:** [Gradient 정의 36–38행](src/calculus.py#L36-L38) · [등고선 contour·화살표 quiver 41–81행](src/calculus.py#L41-L81)

**수학적 원리:**

$$
f(x,y)=x^2+y^2,\quad
\nabla f=(2x,2y)
$$

**예시:** (1,2)에서 Gradient는 (2,4)입니다. 이 점의 원형 등고선 접선 방향 중 하나인 (−2,1)과 내적하면 2×(−2)+4×1=0입니다. 두 방향은 수직입니다.

원점 외의 Gradient 화살표는 등고선에 수직입니다. Gradient는 함수값이 가장 빠르게 증가하는 방향입니다.

코드에서는 좌표별 Gradient를 빨간 화살표로 표시해 수직 관계를 확인합니다. 원점은 Gradient가 0이므로 방향이 정의되지 않습니다.

<a name="neural-network"></a>
## 5. 신경망과 역전파

순전파는 가중치로 예측값을 계산하고, 손실 함수는 예측과 실제 정답의 차이를 수치화합니다. 역전파는 이 손실을 각 가중치로 미분하여 수정에 필요한 기울기를 구합니다.

<a name="forward"></a>
### 5.1 두 층 신경망의 고정 예제 및 순전파

**결과물:** [notebooks/backprop_derivation.ipynb](notebooks/backprop_derivation.ipynb) — 셀 2·3은 순전파 및 손실, 셀 5는 수식 유도입니다.

**코드:** [순전파 38–72행](notebooks/backprop_derivation.ipynb?plain=1#L38-L72) · [BCE 97–115행](notebooks/backprop_derivation.ipynb?plain=1#L97-L115) · [수식 유도 209–300행](notebooks/backprop_derivation.ipynb?plain=1#L209-L300)

#### 초기 설정값과 Shape

| 기호 | 의미 | 설정값 | NumPy Shape |
|---|---|---|---|
| x | 입력 벡터 | [1, 0] | (2,) |
| W1 | 1차 가중치 행렬 | [[0.1, 0.2], [0.3, 0.4]] | (2, 2) |
| b1 | 1차 편향 벡터 | [0, 0] | (2,) |
| W2 | 2차 가중치 벡터 | [0.5, 0.6] | (2,) |
| b2 | 2차 편향 | 0 | () |
| y | 실제 정답 | 1 | () |

입력 노드 2개 → 은닉 노드 2개 → 출력 노드 1개이며 두 층 모두 Sigmoid를 사용합니다. 입력값은 고정하고 가중치와 편향은 최적화 단계에서 수정합니다. 행렬과 벡터는 숫자의 배열 구조이며, 가중치·편향은 숫자의 역할입니다.

#### 순전파와 역전파 통합 흐름도

~~~mermaid
flowchart LR
  subgraph F["순전파 ↓ · 함수값 계산"]
    direction TB
    F0["초기 설정 x, W1, b1, W2, b2, y"]
    F1["1차 선형변환 z1 = W1x + b1"]
    F2["1차 활성화(비선형 가공) a1 = σ(z1)"]
    F3["2차 선형변환 z2 = W2a1 + b2"]
    F4["2차 활성화 ŷ = σ(z2)"]
    F5["BCE 손실 L"]
    F0 --> F1 --> F2 --> F3 --> F4 --> F5
  end
  subgraph B["역전파 ↑ · 변화율 계산"]
    direction BT
    B0["7-1. ∂L/∂ŷ"]
    B1["7-2. ∂L/∂z2"]
    B2["7-4. ∂L/∂a1"]
    B3["7-5. ∂L/∂z1"]
    G2["7-3. ∂L/∂W2, ∂L/∂b2"]
    G1["7-6. ∂L/∂W1, ∂L/∂b1"]
    B0 --> B1 --> B2 --> B3 --> G1
    B1 --> G2
  end
  F5 --> B0
  G1 --> O["최적화 · 가중치와 편향 수정"]
  G2 --> O
  classDef target fill:#dcfce7,stroke:#15803d,color:#14532d
  class G1,G2 target
~~~

순전파는 현재 매개변수로 예측값을 계산합니다. 역전파는 기존 계산을 반대 순서로 미분하여 기울기를 구합니다. 두 편향과 두 가중치의 기울기가 최적화에 전달되며, 역전파 자체는 매개변수를 변경하지 않습니다.

#### 1차 선형변환

$$
z_1=W_1x+b_1
=\begin{bmatrix}0.1&0.2\\0.3&0.4\end{bmatrix}
\begin{bmatrix}1\\0\end{bmatrix}
+\begin{bmatrix}0\\0\end{bmatrix}
$$

$$
=\begin{bmatrix}0.1\times1+0.2\times0+0\\0.3\times1+0.4\times0+0\end{bmatrix}
=\begin{bmatrix}0.1\\0.3\end{bmatrix}
$$

가중치 행렬의 각 행과 입력 벡터를 곱하고 더한 후 해당 편향을 더합니다.

#### 1차 활성화(비선형 가공)

$$
\sigma(z)=\frac{1}{1+e^{-z}},\qquad e\approx2.71828
$$

$$
a_1=\sigma(z_1)
=\begin{bmatrix}\frac1{1+e^{-0.1}}\\\frac1{1+e^{-0.3}}\end{bmatrix}
\approx\begin{bmatrix}\frac1{1+0.904837}\\\frac1{1+0.740818}\end{bmatrix}
\approx\begin{bmatrix}0.524979\\0.574443\end{bmatrix}
$$

#### 2차 선형변환

$$
z_2=W_2a_1+b_2
\approx0.5\times0.524979+0.6\times0.574443+0
\approx0.607155
$$

앞 단계에서 얻은 활성화값을 다음 선형변환의 입력으로 사용합니다.

#### 2차 활성화(최종 예측값)

$$
\hat y=\sigma(z_2)
\approx\frac1{1+e^{-0.607155}}
\approx\frac1{1+0.544899}
\approx0.647292
$$

#### BCE 손실값 계산

$$
L=-[y\ln(\hat y)+(1-y)\ln(1-\hat y)]
$$

$$
L=-[1\ln(\hat y)+0\ln(1-\hat y)]
=-\ln(\hat y)\approx0.434958
$$

자연로그 계산의 원리를 이해하기 위해 테일러 급수로도 근사할 수 있습니다. 여기서는 신경망 입력 x와 혼동하지 않도록 로그의 입력을 p로 표시합니다.

$$
\ln(p)=-\sum_{k=1}^{\infty}\frac{(1-p)^k}{k},\qquad 0<p<1
$$

p=0.647292를 대입하면 1−p=0.352708입니다.

| 항 | 계산 | 근사값 |
|---|---|---:|
| 1 | 0.352708 | 0.352708 |
| 2 | 0.352708² / 2 | 0.062201 |
| 3 | 0.352708³ / 3 | 0.014626 |
| 4 | 0.352708⁴ / 4 | 0.003869 |
| 5 | 0.352708⁵ / 5 | 0.001092 |
| 6 | 0.352708⁶ / 6 | 0.000321 |
| 7 | 0.352708⁷ / 7 | 0.000097 |
| 8 | 0.352708⁸ / 8 | 0.000030 |

항을 계속 더하고 마이너스를 붙이면 약 −0.434958입니다. 표의 8개 항만 더한 값은 근사값이며, 최종값은 더 많은 항을 사용한 결과입니다. y=1이므로 두 번째 로그에는 0이 곱해져 손실에 영향을 주지 않습니다. 실제 코드는 직접 급수를 구현하지 않고 np.log를 사용합니다.

**BCE 손실값: 0.434958 (소수점 4자리: 0.4350).** 중간 계산은 반올림하지 않은 값을 사용하고 표시만 반올림합니다.

<a name="backprop"></a>
### 5.2 연쇄법칙을 적용한 역전파 수식 유도

**결과물:** [backprop_derivation.ipynb](notebooks/backprop_derivation.ipynb) 셀 4·5·6 및 [역전파 검증](#backprop-check).

**코드:** [역전파 계산 154–184행](notebooks/backprop_derivation.ipynb?plain=1#L154-L184) · [6단계 Markdown 유도 236–292행](notebooks/backprop_derivation.ipynb?plain=1#L236-L292)

연쇄법칙은 앞뒤로 연결된 함수들의 미분값을 이용해 전체 변화율을 계산하는 방법입니다. 순전파에서 얻은 값을 사용하여 손실부터 역순으로 계산합니다. 여기서 변화율은 시간이나 속도가 아니라 매개변수 변화에 대한 손실의 변화입니다.

#### 7-1 손실을 예측값으로 미분

BCE의 미분 공식에 실제 정답 y=1과 예측값을 대입합니다.

$$
\frac{\partial L}{\partial\hat y}=-\frac{y}{\hat y}+\frac{1-y}{1-\hat y}
\approx-\frac{1}{0.647292}+\frac{0}{0.352708}
\approx-1.544899
$$

#### 7-2 출력층 선형변환값 z2에 대한 손실의 기울기

시그모이드 미분의 일반 공식과 출력층에 적용한 공식은 같은 계산 규칙입니다.

$$
\sigma'(z)=\sigma(z)(1-\sigma(z)),\qquad
\frac{\partial\hat y}{\partial z_2}=\hat y(1-\hat y)
$$

$$
\frac{\partial\hat y}{\partial z_2}
\approx0.647292\times(1-0.647292)
=0.647292\times0.352708\approx0.228305
$$

연쇄법칙으로 두 미분값을 곱합니다.

$$
\frac{\partial L}{\partial z_2}
=\frac{\partial L}{\partial\hat y}\frac{\partial\hat y}{\partial z_2}
=\hat y-y\approx-0.352708
$$

즉, 약 −1.544899 × 0.228305 = −0.352708입니다.

#### 7-3 2차 가중치와 편향의 기울기

$$
\frac{\partial L}{\partial W_2}
=\frac{\partial L}{\partial z_2}a_1^T
\approx-0.352708[0.524979,0.574443]
\approx[-0.185165,-0.202611]
$$

수학적으로 열벡터 a1을 행벡터로 표현할 때 전치 T를 사용합니다. 이 예제의 NumPy W2와 a1은 모두 1차원 배열 (2,)이므로 전치해도 Shape는 변하지 않습니다.

편향 b2는 z2=W2a1+b2에서 그대로 더해지는 값입니다. b2가 0이든 다른 숫자든 b2 변화량만큼 z2가 변화하므로 편향에 대한 z2의 미분값은 수학적으로 1입니다.

$$
\frac{\partial z_2}{\partial b_2}=1,\qquad
\frac{\partial L}{\partial b_2}
=\frac{\partial L}{\partial z_2}\frac{\partial z_2}{\partial b_2}
\approx-0.352708\times1=-0.352708
$$

초기 편향값은 설정값이고, 편향에 대한 선형변환의 미분값 1은 수학적 계산 결과입니다. 편향에 대한 손실의 기울기는 학습 단계마다 달라집니다.

#### 7-4 1차 활성화값 a1에 대한 손실의 기울기

$$
\frac{\partial L}{\partial a_1}
=W_2^T\frac{\partial L}{\partial z_2}
\approx\begin{bmatrix}0.5\\0.6\end{bmatrix}(-0.352708)
\approx\begin{bmatrix}-0.176354\\-0.211625\end{bmatrix}
$$

출력층 기울기를 각 2차 가중치에 곱해 은닉층으로 전달합니다.

#### 7-5 1차 선형변환값 z1에 대한 손실의 기울기

$$
\frac{\partial L}{\partial z_1}
=\frac{\partial L}{\partial a_1}\odot a_1\odot(1-a_1)
$$

순전파에서 구한 활성화값은 [0.524979,0.574443]입니다. 각각의 Sigmoid 미분값을 먼저 구합니다.

$$
0.524979(1-0.524979)\approx0.249376
$$

$$
0.574443(1-0.574443)\approx0.244458
$$

7-4의 기울기와 같은 위치끼리 곱합니다(원소별 곱셈 ⊙).

$$
\frac{\partial L}{\partial z_1}
\approx\begin{bmatrix}-0.176354\\-0.211625\end{bmatrix}
\odot\begin{bmatrix}0.524979\\0.574443\end{bmatrix}
\odot\begin{bmatrix}0.475021\\0.425557\end{bmatrix}
$$

$$
\approx\begin{bmatrix}-0.176354\times0.249376\\-0.211625\times0.244458\end{bmatrix}
\approx\begin{bmatrix}-0.043979\\-0.051734\end{bmatrix}
$$

#### 7-6 1차 가중치와 편향의 기울기

$$
\frac{\partial L}{\partial W_1}
=\frac{\partial L}{\partial z_1}x^T
\approx\begin{bmatrix}-0.043979\\-0.051734\end{bmatrix}
\begin{bmatrix}1&0\end{bmatrix}
$$

$$
\approx\begin{bmatrix}
-0.043979\times1&-0.043979\times0\\
-0.051734\times1&-0.051734\times0
\end{bmatrix}
=\begin{bmatrix}-0.043979&0\\-0.051734&0\end{bmatrix}
$$

이 연산은 외적(np.outer)입니다. 입력의 두 번째 성분이 0이므로 첫 번째 가중치 행렬의 두 번째 열 기울기는 0입니다.

각 1차 편향은 대응하는 선형변환 결과에 그대로 더해지므로 해당 성분의 미분값은 1이며, 다른 성분에 대한 미분값은 0입니다.

$$
\frac{\partial L}{\partial b_1}
=\frac{\partial L}{\partial z_1}
\approx\begin{bmatrix}-0.043979\\-0.051734\end{bmatrix}
$$

역전파의 최종 목적은 W1, W2, b1, b2에 대한 손실의 기울기를 얻는 것입니다. 가중치나 편향을 바꾸는 과정은 아직 수행하지 않았습니다.

#### 개별 가중치에 대한 연쇄법칙

은닉 노드 j, 입력 i에 대한 가중치의 손실 기울기는 다음과 같습니다.

$$
\frac{\partial L}{\partial W_{1,ji}}=
\frac{\partial L}{\partial\hat y}\frac{\partial\hat y}{\partial z_2}
\frac{\partial z_2}{\partial a_{1,j}}\frac{\partial a_{1,j}}{\partial z_{1,j}}
\frac{\partial z_{1,j}}{\partial W_{1,ji}}
$$

$$
=(\hat y-y)W_{2,j}\,a_{1,j}(1-a_{1,j})x_i
$$

예시: W1의 첫 행 첫 열은 (0.647292−1)×0.5×0.524979×(1−0.524979)×1≈−0.0440입니다.

<a name="backprop-check"></a>
### 5.3 손계산 기대값과 NumPy 결과 비교

**기존 Notebook 검증:** [backprop_derivation.ipynb의 셀 6](notebooks/backprop_derivation.ipynb) — 미션에서 요구하는 6개 기울기 Final Validation: PASS.

**코드:** [기울기 계산 154–203행](notebooks/backprop_derivation.ipynb?plain=1#L154-L203) · [수치 비교 330–373행](notebooks/backprop_derivation.ipynb?plain=1#L330-L373)

**추가 검증:** 고정 예제의 순전파 결과 4개, 손실값 1개, 기존 6개 역전파 기울기, 편향 기울기 2개까지 총 13개 항목을 별도 NumPy 계산으로 비교했습니다. 기존 Notebook의 검증 항목을 변경한 것은 아닙니다.

| 계산 대상 | 손계산 기대값 (4자리) | NumPy (4자리) | Shape | 검증 |
|---|---|---|---|---|
| z1 | [0.1000,0.3000] | [0.1000,0.3000] | (2,) | PASS |
| a1 | [0.5250,0.5744] | [0.5250,0.5744] | (2,) | PASS |
| z2 | 0.6072 | 0.6072 | () | PASS |
| ŷ | 0.6473 | 0.6473 | () | PASS |
| L | 0.4350 | 0.4350 | () | PASS |
| ∂L/∂ŷ | -1.5449 | -1.5449 | () | PASS |
| ∂L/∂z2 | -0.3527 | -0.3527 | () | PASS |
| ∂L/∂W2 | [-0.1852,-0.2026] | [-0.1852,-0.2026] | (2,) | PASS |
| ∂L/∂b2 | -0.3527 | -0.3527 | () | PASS |
| ∂L/∂a1 | [-0.1764,-0.2116] | [-0.1764,-0.2116] | (2,) | PASS |
| ∂L/∂z1 | [-0.0440,-0.0517] | [-0.0440,-0.0517] | (2,) | PASS |
| ∂L/∂W1 | [[-0.0440,0],[-0.0517,0]] | [[-0.0440,0],[-0.0517,0]] | (2,2) | PASS |
| ∂L/∂b1 | [-0.0440,-0.0517] | [-0.0440,-0.0517] | (2,) | PASS |

13개 항목 모두 소수점 넷째 자리까지 일치했습니다. -0.0과 0.0은 수치상 같습니다.

#### 추가 검증 재현 코드

다음 코드는 별도 Python 실행 환경 또는 Notebook 셀에서 실행하여 위 표를 다시 확인할 수 있습니다.

~~~python
import numpy as np

x = np.array([1., 0.])
W1 = np.array([[0.1, 0.2], [0.3, 0.4]])
b1 = np.zeros(2)
W2 = np.array([0.5, 0.6])
b2, y = 0., 1.

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# 순전파 및 손실
z1 = W1 @ x + b1
a1 = sigmoid(z1)
z2 = W2 @ a1 + b2
y_pred = sigmoid(z2)
loss = -(y * np.log(y_pred) + (1-y) * np.log(1-y_pred))

# 역전파
d_y = -y / y_pred + (1-y) / (1-y_pred)
d_z2 = d_y * y_pred * (1-y_pred)
d_W2 = d_z2 * a1
d_b2 = d_z2
d_a1 = W2 * d_z2
d_z1 = d_a1 * a1 * (1-a1)
d_W1 = np.outer(d_z1, x)
d_b1 = d_z1.copy()

checks = [
    ("z1", z1, [0.1000, 0.3000], (2,)),
    ("a1", a1, [0.5250, 0.5744], (2,)),
    ("z2", z2, 0.6072, ()),
    ("y_pred", y_pred, 0.6473, ()),
    ("loss", loss, 0.4350, ()),
    ("d_y", d_y, -1.5449, ()),
    ("d_z2", d_z2, -0.3527, ()),
    ("d_W2", d_W2, [-0.1852, -0.2026], (2,)),
    ("d_b2", d_b2, -0.3527, ()),
    ("d_a1", d_a1, [-0.1764, -0.2116], (2,)),
    ("d_z1", d_z1, [-0.0440, -0.0517], (2,)),
    ("d_W1", d_W1, [[-0.0440, 0], [-0.0517, 0]], (2, 2)),
    ("d_b1", d_b1, [-0.0440, -0.0517], (2,)),
]

for name, actual, expected, shape in checks:
    passed = (
        np.shape(actual) == shape
        and np.array_equal(np.round(actual, 4), np.round(expected, 4))
    )
    print(name, np.round(actual, 4), np.shape(actual),
          "PASS" if passed else "FAIL")
    assert passed, name

print("Final Validation: PASS (13/13)")
~~~

Notebook Markdown으로 수식을 기록한 것과 종이에 직접 손계산한 증빙은 구분합니다. 별도 추가 검증 결과는 현재 고정 예제에 해당하며 모든 입력에서의 기울기 정확성을 보장하는 것은 아닙니다.

<a name="notebook"></a>
### 5.4 Notebook의 계산 및 검증 구조

**결과물:** [notebooks/backprop_derivation.ipynb](notebooks/backprop_derivation.ipynb). 

| 셀 | 유형 | 역할 및 근거 |
|---|---|---|
| 1 | Markdown | 제목 |
| 2 | Code | [고정 입력과 순전파](notebooks/backprop_derivation.ipynb?plain=1#L38-L72) |
| 3 | Code | [BCE 손실 계산](notebooks/backprop_derivation.ipynb?plain=1#L97-L115) |
| 4 | Code | [6개 기울기 계산, Shape 확인](notebooks/backprop_derivation.ipynb?plain=1#L154-L203) |
| 5 | Markdown | [수식 유도 및 손계산 기대값](notebooks/backprop_derivation.ipynb?plain=1#L209-L300) |
| 6 | Code | [기대값과 실제값 비교](notebooks/backprop_derivation.ipynb?plain=1#L330-L373) |

**기본 개념 및 예시:** Markdown은 수식과 계산 근거를 읽는 영역이고, Code는 계산을 실제 실행하는 영역입니다. 셀 5에 기록한 ∂L/∂z1=[−0.0440,−0.0517]을 셀 6의 hand_calculated에 정의하고 numpy_results와 비교합니다.

~~~python
np.array_equal(np.round(expected, 4), np.round(actual, 4))
~~~

순전파와 손실, 역전파 계산, 수식 유도, 결과 검증을 별도 셀에 배치하여 추적 가능하도록 했습니다.

전체 Run All 후 여섯 비교가 모두 PASS인지 확인합니다.

<a name="optimization"></a>
## 6. 최적화

최적화는 계산된 기울기를 이용하여 목적함수를 최소화하도록 파라미터를 이동시키는 과정입니다. [src/optimizer.py](src/optimizer.py)는 원형 및 타원형 목적함수에서 이를 비교합니다.

<a name="gd"></a>
### 6.1 Vanilla Gradient Descent 수렴

**결과물:** python src/optimizer.py의 Vanilla GD Validation.

| 측정 항목 | 결과 |
|---|---|
| 초기점 | (5,5) |
| 최종 좌표 | 약 (1.0185e-9, 1.0185e-9) |
| 원점 거리 | 약 1.44e-9 |
| 최종 Loss | 약 2.075e-18 |
| 검증 | PASS (코드는 더 엄격한 반경 0.1 미만) |

**코드:** [목적함수 및 VanillaGD 8–27행](src/optimizer.py#L8-L27) · [100회 실행·검증 40–50행](src/optimizer.py#L40-L50)

**수학적 원리:**

$$
f(x,y)=x^2+y^2,\quad \nabla f=(2x,2y),\quad w_{t+1}=w_t-\eta\nabla f(w_t)
$$

**예시:** η=0.1일 때 초기점 (5,5), Gradient (10,10)에서 (5,5)−0.1×(10,10)=(4,4)입니다. 두 번째는 (3.2,3.2)입니다. 매회 좌표가 0.8배이므로 100회 후 x=y=5×0.8^100입니다.

원점 거리는 좌표의 유클리드 노름으로 확인하며, 반경 1 및 코드의 더 엄격한 반경 0.1 조건을 모두 충족합니다.

np.linalg.norm(x)는 두 좌표 제곱합의 제곱근을 구합니다. 반복 후 거리 약 1.44e-9는 0.1보다 훨씬 작으므로 PASS가 출력됩니다.

<a name="learning-rate"></a>
### 6.2 학습률에 따른 수렴·진동·발산

**결과물:** [outputs/learning_rate_experiment.png](outputs/learning_rate_experiment.png) · [outputs/divergence_paths.png](outputs/divergence_paths.png)

![학습률별 Loss 변화](outputs/learning_rate_experiment.png)

![학습률 0.5, 1.0, 1.2의 이동 경로](outputs/divergence_paths.png)

**실행:** python src/optimizer.py

**코드:** [학습률별 15회 Loss 실험 130–163행](src/optimizer.py#L130-L163) · [8회 이동 경로 비교 244–299행](src/optimizer.py#L244-L299)

**수학적 원리:** 원형 함수에서 $x_{t+1}=(1-2\eta)x_t$, y에도 같은 배율이 적용됩니다.

| lr | 갱신 배율 | (5,5)에서 15회 후 Loss | 관찰 |
|---:|---:|---:|---|
| 0.1 | 0.8 | 약 0.061897 | 수렴 |
| 0.5 | 0 | 0 | 한 번에 원점 |
| 1.0 | -1 | 50 | 진동 |
| 1.2 | -1.4 | 약 1.21×10⁶ | 발산 |

**예시:** lr=1.2이면 x=5→−7→9.8로 부호가 바뀌면서 절댓값이 1.4배 커집니다.

lr=0.5 이상인 실험 중 lr=1.2에서 발산을 확인했습니다.

그러나 이 목적함수의 정확한 발산 조건은 lr>1입니다. lr=0.5는 발산하지 않습니다. 그래프의 로그축에서는 0의 로그를 피하기 위해 표시용 Loss 하한을 1e-20으로 둡니다.

타원형 함수에서는 y 방향 갱신 배율이 1−20lr이므로 Vanilla GD의 전체 수렴에는 $0<\eta<0.1$이 필요합니다. 적절한 학습률은 함수의 곡률에 따라 달라집니다.

<a name="momentum"></a>
### 6.3 Momentum의 이동량 누적과 경로 비교

**결과물:** [outputs/optimizer_comparison.png](outputs/optimizer_comparison.png)

![원형 목적함수에서 Vanilla GD와 Momentum 이동 경로](outputs/optimizer_comparison.png)

**실행:** python src/optimizer.py

**코드:** [Momentum 클래스 53–72행](src/optimizer.py#L53-L72) · [100회 비교 75–84행](src/optimizer.py#L75-L84) · [경로 저장·그래프 87–127행](src/optimizer.py#L87-L127)

**수학적 원리:**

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

동일 초기점과 학습률로 두 경로를 하나의 등고선 Figure에 비교했습니다.

이 원형 함수의 조건에서는 최종 거리 기준 GD가 더 작습니다. Momentum이 항상 더 빠르다는 뜻은 아닙니다.

<a name="ellipse"></a>
### 6.4 타원형 목적함수에서의 수렴 경로

**결과물:** [outputs/elliptical_comparison.png](outputs/elliptical_comparison.png)

![타원형 목적함수에서 두 옵티마이저의 수렴 경로](outputs/elliptical_comparison.png)

**실행:** python src/optimizer.py

**코드:** [목적함수·Gradient 166–173행](src/optimizer.py#L166-L173) · [두 경로 및 최종 Loss 비교 176–221행](src/optimizer.py#L176-L221)

**수학적 원리:** $f(x,y)=x^2+10y^2,\ \nabla f=(2x,20y)$.

**예시:** 초기 (5,5), lr=0.01에서 Gradient=(10,100)이므로 첫 이동은 (4.9,4.0)입니다. 이후 GD는 x 방향 0.98배, y 방향 0.8배씩 이동합니다.

| 조건: lr=0.01, 100회, Momentum β=0.9 | 최종 Loss |
|---|---:|
| Vanilla GD | 0.439699 |
| Momentum | 0.002480 |

같은 초기값에서 두 알고리즘을 100회 실행하여 타원형 등고선 위에 비교했습니다.

해당 조건에서 Momentum의 최종 Loss가 약 177배 작습니다. 학습률별 추가 비교는 [학습률별 비교](#momentum-experiment)에 제시합니다.

<a name="momentum-experiment"></a>
#### 학습률별 최종 손실 비교

**코드:** [Momentum 53–72행](src/optimizer.py#L53-L72) · [타원형 실험 166–221행](src/optimizer.py#L166-L221) · [학습률별 추가 실험 224–241행](src/optimizer.py#L224-L241)

**수학적 원리:** $v_{t+1}=0.9v_t+\eta\nabla f(w_t),\quad w_{t+1}=w_t-v_{t+1}$.

**예시:** 초기 (5,5), lr=0.01. 첫 이동은 두 방법 모두 (4.9,4). 다음 Gradient는 (9.8,80)입니다. GD는 (4.802,3.2), Momentum은 이전 이동 (0.1,1)에 0.9를 곱해 더하므로 (4.712,2.3)입니다.

| 타원형 함수, 100회 | Vanilla GD Loss | Momentum Loss |
|---:|---:|---:|
| lr=0.005 | 3.34949205 | 0.00366794 |
| lr=0.010 | 0.43969867 | 0.00247956 |
| lr=0.020 | 0.00711519 | 0.00712596 |
| lr=0.040 | 0.00000143 | 0.00078282 |

Momentum은 이전 이동량을 누적하여 완만한 방향의 진행을 가속합니다. 타원형 함수는 y 방향 곡률이 x의 10배여서 lr=0.01 실험에서 효과가 두드러집니다.

GD에서는 가파른 방향이 학습률의 한계를 정하고 완만한 방향으로는 느리게 이동할 수 있습니다. Momentum은 같은 방향의 이전 이동을 누적해 완만한 방향 진행을 가속하고, 방향이 번갈아 바뀌는 기울기는 일부 상쇄할 수 있습니다. 이 실험의 lr=0.01에서는 손실이 약 177배 낮지만, 다른 학습률에서는 GD가 더 낮을 수도 있습니다. 최종 손실 비율을 수렴 시간의 배율로 해석하지 않습니다.

<a name="probability"></a>
## 7. 확률·통계와 손실 함수

확률분포는 관측값 및 예측 결과의 불확실성을 표현하고, 확률 모델의 우도는 학습할 손실 함수를 선택하는 수학적 근거가 됩니다. 실험과 수식 유도는 [notebooks/probability_loss.ipynb](notebooks/probability_loss.ipynb)에 있습니다.

<a name="distributions"></a>
### 7.1 정규분포 PDF와 베르누이 PMF

**결과물 1:** [outputs/normal_distributions.png](outputs/normal_distributions.png)

![정규분포 N(0,1), N(2,0.5) PDF](outputs/normal_distributions.png)

**결과물 2:** [outputs/bernoulli_distributions.png](outputs/bernoulli_distributions.png)

![베르누이 p=0.3, p=0.7 PMF](outputs/bernoulli_distributions.png)

**실행:** [notebooks/probability_loss.ipynb](notebooks/probability_loss.ipynb) 셀 2·3.

**코드:** [정규분포 PDF 35–73행](notebooks/probability_loss.ipynb#L35-L73) · [베르누이 PMF 101–155행](notebooks/probability_loss.ipynb#L101-L155)

**수학적 원리:**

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

PDF 두 곡선은 하나의 선 그래프에, PMF 두 분포는 하나의 막대그래프에 비교했습니다.

PDF는 연속형 확률밀도로 전체 면적이 1이고, PMF는 이산형 확률로 각 값의 확률 합이 1입니다. 베르누이의 확률 합 검증 또한 PASS입니다.

<a name="softmax"></a>
### 7.2 Softmax 확률 변환 및 검증

**결과물:** [probability_loss.ipynb](notebooks/probability_loss.ipynb) 셀 4.

~~~text
Input scores: [2.0, 1.0, 0.1]
Probabilities: [0.65900114, 0.24243297, 0.09856589]
Probability sum: 1.0000000000
Error: 0.0000000000
Validation: PASS
~~~

**코드:** [Softmax 구현·검증 176–206행](notebooks/probability_loss.ipynb#L176-L206)

**수학적 원리:**

$$
p_i=\frac{e^{z_i-m}}{\sum_j e^{z_j-m}},\quad m=\max_j z_j,\qquad \sum_i p_i=1
$$

**예시:** 입력 [2,1,0.1]에서 최대값 2를 빼면 [0,-1,-1.9], 지수값은 [1,0.367879,0.149569]입니다. 각 지수값을 합 1.517448로 나누면 위의 확률이 나옵니다.

확률 합과 1의 절대오차를 구해 `assert error <= 1e-6`으로 확인했습니다.

최대값을 빼는 것은 비율을 유지하면서 큰 지수값으로 인한 오버플로 위험을 줄이기 위함입니다.

<a name="likelihood"></a>
### 7.3 최대우도추정과 손실 함수

**결과물:** [probability_loss.ipynb](notebooks/probability_loss.ipynb) 셀 5 Markdown.

**코드:** [정규분포와 MSE 유도 214–281행](notebooks/probability_loss.ipynb#L214-L281) · [이진 Cross-Entropy 285–348행](notebooks/probability_loss.ipynb#L285-L348) · [다중 Cross-Entropy 350–379행](notebooks/probability_loss.ipynb#L350-L379)

**개념:** MLE(Maximum Likelihood Estimation, 최대우도추정)는 관찰된 데이터가 나올 가능도(우도)를 최대화하는 모델 파라미터를 찾는 방법입니다. 로그함수는 단조 증가하므로 로그우도를 최대화해도 최적 파라미터는 같습니다.

<a name="mse-mle"></a>
#### 7.3.1 정규분포 오차와 MSE의 관계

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

정규분포를 따르는 독립 오차와 고정 분산을 가정하면 음의 로그우도는 MSE의 양의 상수배와 상수의 합이 됩니다.

따라서 MSE 최소화와 MLE의 최적 파라미터가 같습니다. MSE 자체가 확률값이라는 뜻은 아닙니다.

<a name="cross-entropy"></a>
#### 7.3.2 베르누이·범주형 분포와 Cross-Entropy

**베르누이 분포 → Binary Cross-Entropy (BCE)**

$$
\mathcal L(\theta)=\prod_i \hat y_i^{y_i}(1-\hat y_i)^{1-y_i}
$$

$$
-\frac1n\log\mathcal L(\theta)
=-\frac1n\sum_i[y_i\log\hat y_i+(1-y_i)\log(1-\hat y_i)]=\mathrm{BCE}
$$

예: 정답 y=1, 예측 0.647292일 때 음의 로그우도=−log(0.647292)=0.434958로 순전파에서 구한 BCE와 같습니다.

**범주형 분포 → Categorical Cross-Entropy**

$$
\mathcal L(\theta)=\prod_i\prod_c p_{ic}^{y_{ic}},\quad
-\frac1n\log\mathcal L(\theta)=-\frac1n\sum_i\sum_c y_{ic}\log p_{ic}=\mathrm{CE}
$$

여기서 y는 원-핫 정답, p는 Softmax 확률입니다. 예: Softmax에서 첫 번째가 정답이면 CE=−log(0.65900114)≈0.417.

연속형 회귀, 이진 분류, 다중 분류에서 각각 정규·베르누이·범주형 확률모델의 음의 로그우도를 손실로 연결했습니다.

확률 모델이 정해지면 해당 모델의 우도를 손실로 바꾸는 근거가 생깁니다. 예측 확률과 실제 정답을 연결하는 계산이며, 학습 단계에서는 이 손실의 기울기를 이용합니다.

<a name="run"></a>
## 8. 실행 방법

프로젝트 루트에서 다음 명령을 실행합니다.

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

Windows PowerShell에서는 .venv\Scripts\Activate.ps1 로 가상환경을 활성화합니다. Notebook은 notebooks/backprop_derivation.ipynb 및 notebooks/probability_loss.ipynb를 각각 열어 Run All을 실행합니다. 확률 Notebook의 작업 디렉터리가 notebooks/일 때 ../outputs는 프로젝트의 outputs/ 폴더입니다.

<a name="validation"></a>
## 9. 검증 결과 및 제한 사항

| 실험 | 기준 | 결과 |
|---|---|---|
| 행렬 변환 | 회전, 스케일링, 전단 그래프 | 1개 Figure에 3종 저장 |
| 행렬식·면적비 | 상대오차 1% 이하 | 세 변환 PASS, 표시상 0% |
| Power Iteration | NumPy 고유값 대비 오차 5% 이하 | PASS, 표시상 0% |
| SVD | k=10,50,100 요청 비교 | 1개 Figure, 실제 k=10,50,64 |
| 수치미분 | 절대오차 1e-4 이하 | PASS |
| Gradient | 등고선과 수직 | 원점 제외 수직 관계 시각화 |
| 역전파 | 고정 예제, 소수점 4자리 비교 | Notebook 6개 기울기 PASS, README 추가 검증 13개 항목 PASS |
| Vanilla GD | lr=0.1, 100회, 반경 1 이내 | PASS, 거리 약 1.44e-9 |
| 학습률 | 수렴·진동·발산 비교 | lr=0.5 수렴, 1.0 진동, 1.2 발산 |
| Momentum | 원형·타원형 함수 경로 비교 | 각각 한 Figure에 비교 |
| PDF·PMF | 두 정규분포 및 두 베르누이 분포 | 각각 한 Figure에 비교 |
| Softmax | 확률 합 오차 1e-6 이하 | PASS |
| MLE | MSE·BCE·CE와의 수식 연결 | Notebook Markdown에 유도 |

### 실험 범위와 제한

- SVD 원본 크기 64×64 때문에 요청 k=100은 실제 k=64로 제한됩니다. 실제 rank 100 복원이 필요하면 샘플 이미지를 변경해야 합니다.
- 원형 목적함수의 Vanilla GD에서 lr=0.5는 한 번에 원점에 도달하며 lr>1에서 발산합니다.
- 역전파의 수식 및 기대값은 Notebook Markdown에 기록되어 있습니다. 종이에 직접 작성한 증빙은 별도로 준비해야 합니다.
- Momentum의 우위는 함수 및 학습률에 따라 달라집니다. 최종 손실비와 수렴 시간비는 동일하지 않습니다.
- 표시된 수치는 반올림한 값입니다.

Adam, Newton Method, Entropy·KL-Divergence·Cross-Entropy의 별도 구현은 추가 학습 범위입니다. BCE 계산과 Cross-Entropy의 수식 유도는 현재 구현에 포함되어 있습니다.
