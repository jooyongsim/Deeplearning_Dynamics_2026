# Advanced Deep Learning — 중간고사 모범답안 및 채점 기준

Learning to Push: Imitation Learning and RL on PushT · 총 10문항 · 100점

앞서 만든 중간고사 문제의 모범답안, 단계별 풀이, 부분점수 채점 기준입니다. 강의자료의 물리 모델과 학습 알고리즘을 기준으로 하되, 이해를 돕기 위한 추가 설명은 구분해서 제시합니다.

## 전체 정답 요약

| 문제 | 주제                 | 핵심 정답                                     | 배점  |
| -- | ------------------ | ----------------------------------------- | --- |
| 1  | PD Control         | \\(\zeta\approx1.006\\)                   | 10  |
| 2  | Contact Velocity   | \\(\mathbf v_C=(2.2,1.0)\\)               | 10  |
| 3  | Normal Impulse     | \\(j_n\approx0.6345\\)                    | 12  |
| 4  | Coulomb Friction   | \\(j_t=-1.2\\)                            | 8   |
| 5  | Floor Damping      | \\(d\_{\mathrm{slide}}=0.3\\,\mathrm m\\) | 10  |
| 6  | Simulation Substep | 20 substeps, \\(\bar F=6\\,\mathrm N\\)   | 10  |
| 7  | Behavior Cloning   | MSE prediction \\(=(0,0)\\)               | 10  |
| 8  | Diffusion Policy   | \\(a^k=1.0\\)                             | 10  |
| 9  | Return / Advantage | \\(G_0=5.23,\ \delta_t=1.7\\)             | 10  |
| 10 | PPO                | Clipped objective \\(=2.4\\)              | 10  |
|    | 총점                 |                                           | 100 |

# Part A. Rigid Body Physics — 40점

## 문제 1. PD Control and Critical Damping (10점)

### (a) 위치 오차에 대한 미분방정식 유도 — 3점

주어진 PD controller:

\\[ \ddot x_P=K_p(x^\*-x_P)-K_d\dot x_P \\]

목표 위치가 일정할 때 오차를 \\(e=x_P-x^\*\\)로 정의하면,

\\[ \dot e=\dot x_P,\qquad \ddot e=\ddot x_P \\]

입니다.

따라서

\\[ \ddot e=-K_pe-K_d\dot e \\]

정리하면

\\[ \boxed{\ddot e+K_d\dot e+K_pe=0} \\]

입니다.

부분점수 기준: 오차 정의 1점, PD 식에 대입 1점, 최종 미분방정식 1점.

### (b) 자연진동수와 damping ratio — 3점

표준 2차 시스템은

\\[ \ddot e+2\zeta\omega_n\dot e+\omega_n^2e=0 \\]

이므로 계수를 비교하면

\\[ \omega_n^2=K_p,\qquad 2\zeta\omega_n=K_d \\]

입니다.

\\[ \omega_n=\sqrt{80} \\]

\\[ \boxed{\omega_n\approx8.944\ \mathrm{rad/s}} \\]

\\[ \zeta=\frac{18}{2\sqrt{80}} \\]

\\[ \boxed{\zeta\approx1.006} \\]

부분점수 기준: 표준형 비교 1점, \\(\omega_n\\) 계산 1점, \\(\zeta\\) 계산 1점.

### (c) Damping ratio 비교 — 4점

| 조건            | 응답 특성                                            |
| ------------- | ------------------------------------------------ |
| \\(\zeta<1\\) | Underdamped: 진동하며 overshoot 가능                   |
| \\(\zeta=1\\) | Critically damped: 정지 초기조건에서 overshoot 없이 빠르게 수렴 |
| \\(\zeta>1\\) | Overdamped: 진동은 없으나 수렴이 느림                       |

\\(\zeta\approx1.006\\)은 거의 critical damping에 해당합니다. 따라서 pusher가 목표 위치에 빠르게 접근하면서 불필요한 진동을 억제할 수 있습니다.

단, 초기속도가 존재하거나 목표가 움직이는 상황, 또는 코드의 속도 제한과 이산화 효과까지 고려하면 overshoot이 절대 발생하지 않는다는 보장은 없습니다.

부분점수 기준: 세 종류 구분 각 1점(3점), critical damping을 선택하는 이유 1점.

## 문제 2. Contact Point Velocity (10점)

### (a) 접촉점 속도 계산 — 4점

주어진 조건:

\\[ \mathbf v_G=(1.2,0.4),\quad \omega=2,\quad \mathbf r=(0.3,-0.5) \\]

강체의 접촉점 속도는

\\[ \mathbf v_C=\mathbf v_G+\boldsymbol\omega\times\mathbf r \\]

입니다.

2D에서

\\[ \boldsymbol\omega\times\mathbf r =(-\omega r_y,\omega r_x) \\]

이므로

\\[ =(-2(-0.5),2(0.3)) =(1.0,0.6) \\]

입니다.

따라서

\\[ \mathbf v_C=(1.2,0.4)+(1.0,0.6) \\]

\\[ \boxed{\mathbf v_C=(2.2,1.0)\ \mathrm{m/s}} \\]

부분점수 기준: 접촉점 속도식 1점, 2D cross product 전개 2점, 최종 계산 1점.

### (b) Normal relative velocity — 3점

\\[ \mathbf v_P=(2.0,0),\qquad \mathbf n=(1,0) \\]

먼저 상대속도:

\\[ \mathbf v\_{\mathrm{rel}}=\mathbf v_C-\mathbf v_P \\]

\\[ =(2.2,1.0)-(2.0,0) =(0.2,1.0) \\]

Normal 성분은

\\[ v_n=\mathbf v\_{\mathrm{rel}}\cdot\mathbf n \\]

\\[ =(0.2,1.0)\cdot(1,0) \\]

\\[ \boxed{v_n=0.2\ \mathrm{m/s}} \\]

부분점수 기준: 상대속도 1점, normal projection 1점, 계산 1점.

### (c) 접근 또는 분리 판단 — 3점

이 문제의 normal은 pusher에서 T를 향하는 방향입니다.

따라서

\\[ v_n<0\Rightarrow\text{Approaching} \\]

\\[ v_n>0\Rightarrow\text{Separating} \\]

입니다.

여기서는

\\[ \boxed{v_n=0.2>0} \\]

이므로 두 접촉점은 normal 방향으로 서로 멀어지는 중입니다.

따라서 이 순간의 접근속도를 제거하기 위한 normal collision impulse는 필요하지 않습니다.

부분점수 기준: 부호 규칙 설명 1점, 분리 판단 1점, impulse와 연결 1점.

## 문제 3. Normal Impulse and Angular Motion (12점)

주어진 조건:

\\[ m=1,\quad I_G=0.434,\quad \mathbf r=(-0.25,-0.5) \\]

\\[ \mathbf n=(1,0),\quad \mathbf v_P=(1,0),\quad e=0 \\]

충돌 전 T는 정지해 있습니다.

### (a) Effective inverse mass — 3점

\\[ K_n=\frac1m+\frac{(\mathbf r\times\mathbf n)^2}{I_G} \\]

2D cross product는

\\[ \mathbf r\times\mathbf n=r_xn_y-r_yn_x \\]

이므로

\\[ =(-0.25)(0)-(-0.5)(1)=0.5 \\]

입니다.

따라서

\\[ K_n=1+\frac{0.5^2}{0.434} \\]

\\[ \boxed{K_n\approx1.576} \\]

단위는 \\(\mathrm{kg^{-1}}\\)입니다.

부분점수 기준: cross product 1점, \\(K_n\\) 식 대입 1점, 결과 1점.

### (b) Normal impulse — 3점

T가 정지했으므로

\\[ \mathbf v_C=(0,0) \\]

이고,

\\[ \mathbf v\_{\mathrm{rel}}=(-1,0) \\]

입니다.

따라서

\\[ v_n=(-1,0)\cdot(1,0)=-1 \\]

Normal impulse는

\\[ j_n=-\frac{(1+e)v_n}{K_n} \\]

\\[ =-\frac{(1+0)(-1)}{1.576} \\]

\\[ \boxed{j_n\approx0.6345\ \mathrm{N\\,s}} \\]

입니다.

부분점수 기준: \\(v_n=-1\\) 계산 1점, impulse 공식 1점, 수치 계산 1점.

### (c) 충돌 후 선속도와 각속도 — 4점

Normal impulse vector:

\\[ \mathbf J=j_n\mathbf n=(0.6345,0) \\]

선속도 변화는

\\[ \Delta\mathbf v_G=\frac{\mathbf J}{m} \\]

이므로

\\[ \boxed{\mathbf v_G^+=(0.6345,0)\ \mathrm{m/s}} \\]

입니다.

각속도 변화는

\\[ \Delta\omega=\frac{\mathbf r\times\mathbf J}{I_G} \\]

\\[ =\frac{(-0.25)(0)-(-0.5)(0.6345)}{0.434} \\]

\\[ =\frac{0.31725}{0.434} \\]

\\[ \boxed{\omega^+\approx0.731\ \mathrm{rad/s}} \\]

입니다.

양의 각속도이므로 반시계방향으로 회전합니다.

부분점수 기준: impulse vector 1점, 선속도 1점, 각속도 계산 1점, 회전 방향 1점.

### (d) COM 높이에서 충돌한다면? — 2점

현재처럼 normal이 \\((1,0)\\)이고 접촉점 높이가 COM과 같다면 \\(r_y=0\\)이므로

\\[ \mathbf r\times\mathbf n=0 \\]

입니다.

따라서

\\[ \boxed{\Delta\omega=0} \\]

즉, normal impulse로 인한 회전은 발생하지 않고 병진운동만 발생합니다.

부분점수 기준: Torque가 0인 이유 1점, 회전 변화가 없다는 결론 1점.

## 문제 4. Coulomb Friction Impulse (8점)

### (a) 이상적인 friction impulse — 2점

\\[ j_t^\*=-\frac{v_t}{K_t} \\]

주어진 값은

\\[ v_t=1.5,\qquad K_t=0.75 \\]

이므로

\\[ j_t^\*=-\frac{1.5}{0.75} \\]

\\[ \boxed{j_t^\*=-2.0\ \mathrm{N\\,s}} \\]

입니다.

부분점수 기준: 공식 1점, 계산 1점.

### (b) Coulomb friction limit — 3점

\\[ |j_t|\leq\mu j_n \\]

\\[ \mu j_n=0.4(3)=1.2 \\]

따라서 허용 범위는

\\[ -1.2\leq j_t\leq1.2 \\]

입니다.

\\[ j_t=\operatorname{clip}(-2,-1.2,1.2) \\]

\\[ \boxed{j_t=-1.2\ \mathrm{N\\,s}} \\]

부분점수 기준: 마찰 한계 계산 1점, 허용 범위 1점, clamp 결과 1점.

### (c) Sliding velocity가 완전히 사라지는가? — 3점

아니요.

Sliding을 완전히 제거하기 위해 필요한 impulse의 크기는 2.0이지만, 실제 허용되는 크기는 1.2뿐입니다.

따라서 접선 상대속도 변화는

\\[ \Delta v_t=K_tj_t \\]

\\[ =0.75(-1.2)=-0.9 \\]

이고,

\\[ v_t^+=1.5-0.9 \\]

\\[ \boxed{v_t^+=0.6\ \mathrm{m/s}} \\]

입니다.

즉, 마찰로 미끄러짐이 감소하지만 완전히 없어지지는 않습니다.

부분점수 기준: 마찰 한계 때문에 sliding이 남는다는 설명 1점, 속도 변화 계산 1점, 잔여속도 1점.

# Part B. PushT Simulation — 20점

## 문제 5. Floor Damping and Overshoot (10점)

### (a) 속도 방정식과 0.5초 후 속도 — 3점

주어진 미분방정식:

\\[ \frac{dv}{dt}=-c_vv \\]

변수를 분리하면

\\[ \frac{dv}{v}=-c_vdt \\]

적분하면

\\[ \ln|v|=-c_vt+C \\]

따라서

\\[ \boxed{v(t)=v_0e^{-c_vt}} \\]

입니다.

\\[ v_0=0.9,\qquad c_v=3 \\]

이므로

\\[ v(0.5)=0.9e^{-1.5} \\]

\\[ \boxed{v(0.5)\approx0.201\ \mathrm{m/s}} \\]

부분점수 기준: 변수분리 또는 미분방정식 풀이 1점, 일반해 1점, 수치 계산 1점.

### (b) 추가 이동거리 — 3점

속도를 시간에 대해 적분하면

\\[ d\_{\mathrm{slide}}=\int_0^\infty v(t)\\,dt \\]

\\[ =\int_0^\infty0.9e^{-3t}\\,dt \\]

\\[ =\left[-\frac{0.9}{3}e^{-3t}\right]\_0^\infty \\]

따라서

\\[ \boxed{d\_{\mathrm{slide}}=\frac{v_0}{c_v}=0.3\ \mathrm m} \\]

입니다.

부분점수 기준: 거리 적분식 1점, 적분 과정 1점, 결과 1점.

### (c) Expert가 목표 근처에서 속도를 줄이는 이유 — 4점

T 물체는 pusher가 밀기를 멈춘 후에도 관성으로 계속 움직입니다.

현재 damping 모델에서 추가 이동거리는

\\[ \boxed{d\_{\mathrm{slide}}=\frac{v}{c_v}} \\]

입니다.

따라서 목표까지 남은 거리를 \\(d_g\\)라고 하면, 단순한 일직선 운동에서 overshoot을 피하기 위한 근사적인 속도 조건은

\\[ \frac{v}{c_v}\leq d_g \\]

즉,

\\[ \boxed{v\leq c_vd_g} \\]

입니다.

목표까지 남은 거리가 줄어들수록 허용 가능한 T의 속도도 작아져야 합니다.

따라서 Scripted Expert는 목표 근처에서 pushing 속도 또는 pushing 명령의 크기를 줄여 T가 목표를 지나치는 것을 방지하려고 합니다.

부분점수 기준: 관성에 의한 추가 이동 1점, \\(v/c_v\\)와 연결 1점, overshoot 방지 원리 1점, 목표 근처 감속 전략 설명 1점.

## 문제 6. Physics Substep and Code Interpretation (10점)

### (a) Substep 실행 횟수 — 3점

\\[ n=\operatorname{round}\left(\frac{\texttt{frame\\\_dt}}{\texttt{physics\\\_dt}}\right) \\]

\\[ =\frac{0.1}{0.005} \\]

\\[ \boxed{n=20} \\]

따라서 `substep()`은 20번 호출됩니다.

부분점수 기준: 식 설정 1점, 값 대입 1점, 결과 1점.

### (b) Semi-implicit Euler — 3점

Semi-implicit Euler에서는 속도를 먼저 업데이트하고 새로운 속도로 위치를 업데이트합니다.

\\[ \boxed{\mathbf v\_{k+1}=\mathbf v_k+\mathbf a_k\Delta t} \\]

\\[ \boxed{\mathbf x\_{k+1}=\mathbf x_k+\mathbf v\_{k+1}\Delta t} \\]

코드로 표현하면:

```
vel += acc * dtpos += vel * dt
```

Explicit Euler와의 차이는 위치를 계산할 때 이전 속도 대신 업데이트된 속도를 사용한다는 점입니다.

부분점수 기준: 속도 먼저 갱신 1점, 속도식 1점, 위치식 1점.

### (c) Average contact force — 4점

전체 impulse는

\\[ \mathbf J\_{\mathrm{sum}}=(0.6,0)\ \mathrm{N\\,s} \\]

입니다.

전체 시뮬레이션 시간은

\\[ \Delta t\_{\mathrm{total}}=20(0.005)=0.1\ \mathrm s \\]

입니다.

Impulse 정의:

\\[ \mathbf J=\int\mathbf F\\,dt \\]

따라서 평균 contact force는

\\[ \bar{\mathbf F}=\frac{\mathbf J\_{\mathrm{sum}}}{\Delta t\_{\mathrm{total}}} \\]

\\[ =\frac{(0.6,0)}{0.1} \\]

\\[ \boxed{\bar{\mathbf F}=(6,0)\ \mathrm N} \\]

입니다.

Impulse는 힘의 시간 적분이므로, 전체 시간으로 나누면 해당 구간의 평균 힘이 됩니다.

부분점수 기준: 전체 시간 계산 1점, impulse–force 관계 1점, 수치 계산 1점, 평균 힘의 물리적 의미 1점.

# Part C. Imitation Learning — 20점

## 문제 7. Behavior Cloning and Multimodality (10점)

### (a) MSE를 최소화하는 policy 출력 — 3점

Expert demonstration이

\\[ a_1=(-1,0),\qquad a_2=(1,0) \\]

이고 두 행동이 각각 50%의 확률로 나타납니다.

Behavior Cloning의 MSE loss는

\\[ L(\phi)=\mathbb E\left[\\|\pi\_\phi(o)-a\\|^2\right] \\]

입니다.

MSE를 최소화하는 예측값은 조건부 평균입니다.

\\[ \pi^\*(o)=\mathbb E[a\mid o] \\]

따라서

\\[ \pi^\*(o)=0.5(-1,0)+0.5(1,0) \\]

\\[ \boxed{\pi^\*(o)=(0,0)} \\]

입니다.

부분점수 기준: MSE loss 표현 1점, 조건부 평균 성질 1점, 결과 1점.

### (b) 왜 실패할 수 있는가? — 3점

두 demonstration은 각각 장애물의 왼쪽 또는 오른쪽을 돌아가는 유효한 행동입니다.

하지만 두 행동을 평균내면

\\[ a\_{\mathrm{mean}}=(0,0) \\]

이 되어, pusher가 움직이지 않거나 장애물을 피하지 못하는 행동을 선택할 수 있습니다.

이것이 multimodality 문제입니다.

서로 다른 두 개의 올바른 행동이 존재할 때, 그 평균은 올바른 행동이 아닐 수 있습니다.

부분점수 기준: 두 유효한 행동의 존재 1점, 평균 행동의 문제점 1점, multimodality와 연결 1점.

### (c) Diffusion Policy가 해결할 수 있는 이유 — 4점

MLP Behavior Cloning은 하나의 평균 행동을 예측합니다.

반면 Diffusion Policy는 조건부 행동 분포를 학습합니다.

\\[ \boxed{p\_\phi(a\mid o)} \\]

Inference 과정에서 random noise로부터 행동을 생성하기 때문에 같은 observation에 대해 서로 다른 행동을 샘플링할 수 있습니다.

예를 들어

\\[ a=(-1,0) \\]

또는

\\[ a=(1,0) \\]

중 하나를 생성할 수 있습니다.

따라서 두 행동을 평균내는 대신, demonstration에 존재하는 서로 다른 행동 모드를 표현할 수 있습니다.

물론 두 모드를 실제로 잘 학습했는지는 모델과 데이터 품질에 달려 있습니다.

부분점수 기준: 평균 예측과 분포 학습의 차이 1점, 조건부 분포 표현 1점, noise sampling 설명 1점, multimodal action 생성 설명 1점.

## 문제 8. Diffusion Policy (10점)

### (a) Forward diffusion 계산 — 3점

주어진 식:

\\[ a^k=\sqrt{\bar\alpha_k}a^0+\sqrt{1-\bar\alpha_k}\epsilon \\]

조건은

\\[ a^0=2,\qquad \bar\alpha_k=0.64,\qquad\epsilon=-1 \\]

입니다.

먼저

\\[ \sqrt{0.64}=0.8 \\]

\\[ \sqrt{1-0.64}=\sqrt{0.36}=0.6 \\]

이므로

\\[ a^k=0.8(2)+0.6(-1) \\]

\\[ =1.6-0.6 \\]

\\[ \boxed{a^k=1.0} \\]

입니다.

부분점수 기준: 두 계수 계산 1점, 식 대입 1점, 최종 결과 1점.

### (b) Noise prediction loss — 3점

Diffusion Policy의 학습 목표는 다음과 같습니다.

\\[ \boxed{ L(\phi)= \mathbb E\_{a^0,k,\epsilon} \left[ \\|\epsilon\_\phi(a^k,k,o)-\epsilon\\|^2 \right] } \\]

여기서

- \\(a^k\\): noise가 추가된 action
- \\(k\\): diffusion timestep
- \\(o\\): observation
- \\(\epsilon\\): 실제로 추가한 noise
- \\(\epsilon\_\phi\\): neural network가 예측한 noise

입니다.

Neural network는 noise가 섞인 행동과 observation을 보고, 원래 추가된 noise를 예측하도록 학습됩니다.

예측한 noise를 이용하여 noisy action에서 clean action을 점진적으로 복원할 수 있습니다.

부분점수 기준: Loss 식 1점, network의 입력과 출력 설명 1점, noise prediction의 목적 1점.

### (c) MLP-BC와 Diffusion Policy의 inference 비교 — 4점

|               | MLP Behavior Cloning    | Diffusion Policy           |
| ------------- | ----------------------- | -------------------------- |
| 입력            | Observation             | Observation + Random noise |
| 출력            | 하나의 행동 또는 action chunk  | Sampling된 action chunk     |
| 추론            | 일반적으로 한 번의 forward pass | 여러 denoising step          |
| Multimodality | MSE 학습 시 평균으로 수렴        | 여러 행동 모드 표현 가능             |
| 계산 비용         | 낮음                      | 상대적으로 높음                   |

MLP-BC는

\\[ \boxed{a=\pi\_\phi(o)} \\]

를 직접 계산합니다.

반면 Diffusion Policy는

\\[ a^K\sim\mathcal N(0,I) \\]

에서 시작하여

\\[ a^K\rightarrow a^{K-1}\rightarrow\cdots\rightarrow a^0 \\]

순서로 noise를 제거합니다.

강의자료에서는 \\(K=50\\) denoising step을 사용하는 DDPM 방식을 다룹니다.

부분점수 기준: MLP 추론 설명 1점, Diffusion 추론 설명 1점, multimodality 비교 1점, 계산 비용 비교 1점.

# Part D. Reinforcement Learning — 20점

## 문제 9. Return, Value Function and Advantage (10점)

### (a) Discounted return 계산 — 3점

Discounted return은

\\[ G_t=\sum\_{k=0}^{T-t-1}\gamma^k r\_{t+k} \\]

입니다.

주어진 값은

\\[ r_0=1,\quad r_1=2,\quad r_2=3,\quad\gamma=0.9 \\]

이므로

\\[ G_0=r_0+\gamma r_1+\gamma^2r_2 \\]

\\[ =1+0.9(2)+0.9^2(3) \\]

\\[ =1+1.8+2.43 \\]

\\[ \boxed{G_0=5.23} \\]

부분점수 기준: Return 공식 1점, Discount factor 적용 1점, 결과 1점.

### (b) TD error 계산 — 3점

TD error는

\\[ \boxed{\delta_t=r_t+\gamma V(s\_{t+1})-V(s_t)} \\]

입니다.

주어진 값:

\\[ r_t=1,\quad V(s_t)=2,\quad V(s\_{t+1})=3 \\]

따라서

\\[ \delta_t=1+0.9(3)-2 \\]

\\[ =1+2.7-2 \\]

\\[ \boxed{\delta_t=1.7} \\]

입니다.

양의 TD error는 실제 보상과 다음 상태의 예상 가치를 합한 값이 현재 value estimate보다 크다는 뜻입니다.

부분점수 기준: TD error 공식 1점, 값 대입 1점, 결과 1점.

### (c) Advantage의 의미 — 4점

Advantage function은

\\[ \boxed{A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)} \\]

입니다.

즉, 특정 행동이 해당 상태에서 policy의 평균적인 행동보다 얼마나 좋은지 측정합니다.

- \\(A^\pi(s,a)>0\\): 평균보다 좋은 행동이므로 해당 행동의 확률을 증가시키는 방향으로 학습합니다.
- \\(A^\pi(s,a)<0\\): 평균보다 나쁜 행동이므로 해당 행동의 확률을 감소시키는 방향으로 학습합니다.

강의자료에서는 advantage를 추정할 때 GAE(Generalized Advantage Estimation)를 사용합니다.

\\[ \boxed{ \hat A_t= \sum\_{l=0}^{\infty}(\gamma\lambda)^l\delta\_{t+l} } \\]

실제 유한한 rollout에서는 episode 종료 여부와 bootstrap value를 고려합니다.

부분점수 기준: Advantage 공식 1점, 물리적·통계적 의미 1점, positive advantage 설명 1점, negative advantage 설명 1점.

## 문제 10. PPO and BC Fine-tuning (10점)

### (a) Clipped objective 계산 — 3점

PPO의 clipped objective는

\\[ L^{\mathrm{CLIP}}= \mathbb E\left[ \min\left( \rho_t\hat A_t, \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t \right) \right] \\]

입니다.

주어진 조건:

\\[ \rho_t=1.5,\quad\hat A_t=2,\quad\epsilon=0.2 \\]

먼저 clipping 범위는

\\[ [1-\epsilon,1+\epsilon]=[0.8,1.2] \\]

입니다.

따라서

\\[ \operatorname{clip}(1.5,0.8,1.2)=1.2 \\]

이고, 두 항은

\\[ \rho_t\hat A_t=1.5(2)=3.0 \\]

\\[ \operatorname{clip}(\rho_t,0.8,1.2)\hat A_t=1.2(2)=2.4 \\]

입니다.

따라서

\\[ \boxed{\min(3.0,2.4)=2.4} \\]

가 정답입니다.

주의할 점은 강의자료의 optimizer용 actor loss에는 음의 부호가 붙는다는 것입니다.

\\[ L\_{\mathrm{actor}}=-L^{\mathrm{CLIP}} \\]

따라서 이 샘플의 loss 기여값은 \\(-2.4\\)이지만, 문제에서 요구한 clipped objective의 괄호 안 값은 \\(2.4\\) 입니다.

부분점수 기준: Clipping 범위 1점, 두 항 계산 1점, 최솟값 선택 1점.

### (b) PPO에서 clipping하는 이유 — 3점

PPO에서 probability ratio는

\\[ \rho_t=\frac{\pi\_\phi(a_t\mid s_t)} {\pi\_{\mathrm{old}}(a_t\mid s_t)} \\]

입니다.

이는 정책을 업데이트한 후 특정 행동의 확률이 얼마나 달라졌는지 나타냅니다.

Policy가 한 번에 너무 크게 변하면 이전에 학습한 유용한 행동이 사라지거나 학습이 불안정해질 수 있습니다.

Clipping은 advantage의 부호에 따라 지나치게 유리한 확률비 변화가 목적함수 값을 계속 개선하지 못하도록 제한합니다.

따라서 policy update를 보다 안정적으로 만드는 역할을 합니다.

단, clipping은 실제 policy 변화량을 엄격하게 보장하는 hard constraint는 아닙니다.

부분점수 기준: Probability ratio 의미 1점, 과도한 업데이트의 문제 설명 1점, clipping의 안정화 효과 1점.

### (c) BC → PPO Fine-tuning의 장점 — 4점

처음부터 PPO를 학습하는 경우 초기 policy는 대부분 무작위 행동을 생성합니다.

PushT에서는 올바른 위치에서 올바른 방향으로 T를 밀어야 하므로 성공적인 행동을 우연히 발견하기 어렵습니다.

반면 Behavior Cloning을 통해 expert demonstration을 먼저 학습하면 기본적인 pushing strategy를 이미 갖춘 상태에서 RL을 시작합니다.

따라서 PPO는 성공적인 행동을 처음부터 발견하기보다 이미 학습한 policy를 개선하는 데 집중할 수 있습니다.

예를 들어 BC policy가 특정 상황에서 T를 너무 강하게 밀어 overshoot한다면, PPO는 reward를 통해 이런 행동을 개선할 수 있습니다.

BC 초기화의 주요 장점은 다음과 같습니다.

1. 초기 탐색이 더 효율적일 수 있습니다.
2. 성공 보상을 더 자주 경험할 수 있습니다.
3. 실제 rollout을 통해 BC의 covariate shift와 recovery 부족 문제를 보완할 수 있습니다.
4. Demonstration의 행동을 바탕으로 reward를 최대화하도록 추가 학습할 수 있습니다.

다만 초기 BC policy의 품질, reward 설계, exploration 크기에 따라 성능 향상을 보장할 수는 없습니다.

부분점수 기준: 무작위 탐색의 어려움 1점, BC의 유용한 초기 policy 설명 1점, PPO에 의한 성능 개선 설명 1점, sample efficiency 또는 recovery와 연결 1점.

# 전체 부분점수 채점표

실제 시험 채점 시 다음 표를 사용할 수 있습니다.

현재 점수

# 0

/ 100점

초기화&#x20;

각 소문항의 획득 점수를 선택하면 총점이 자동 계산됩니다.

1\. PD Control

0/10

(a) / 3점0점

(b) / 3점0점

(c) / 4점0점

2\. Contact Velocity

0/10

(a) / 4점0점

(b) / 3점0점

(c) / 3점0점

3\. Normal Impulse

0/12

(a) / 3점0점

(b) / 3점0점

(c) / 4점0점

(d) / 2점0점

4\. Friction Impulse

0/8

(a) / 2점0점

(b) / 3점0점

(c) / 3점0점

5\. Floor Damping

0/10

(a) / 3점0점

(b) / 3점0점

(c) / 4점0점

6\. Simulation Substep

0/10

(a) / 3점0점

(b) / 3점0점

(c) / 4점0점

7\. Behavior Cloning

0/10

(a) / 3점0점

(b) / 3점0점

(c) / 4점0점

8\. Diffusion Policy

0/10

(a) / 3점0점

(b) / 3점0점

(c) / 4점0점

9\. Return and Advantage

0/10

(a) / 3점0점

(b) / 3점0점

(c) / 4점0점

10\. PPO

0/10

(a) / 3점0점

(b) / 3점0점

(c) / 4점0점

채점 결과 복사&#x20;

## 채점 시 공통 원칙

계산 문제는 올바른 물리 모델을 세웠는지 → 값을 정확히 대입했는지 → 최종 결과와 단위가 올바른지를 구분해서 평가하는 것이 적절합니다. 앞 단계의 단순 산술 오류 때문에 뒤의 모든 계산을 중복 감점하지 않고, 일관된 풀이를 사용했다면 후속 단계에 부분점수를 부여할 수 있습니다.

개념 설명 문제는 핵심 용어를 단순히 나열하는 것보다, 원인과 결과를 연결하는 설명에 높은 점수를 부여하는 것이 좋습니다.

## 시험 준비에서 특히 중요한 네 가지 연결 관계

① Contact velocity → Normal impulse

\\[ \mathbf v_C=\mathbf v_G+\boldsymbol\omega\times\mathbf r \\]

\\[ j_n=-\frac{(1+e)v_n}{K_n} \\]

접촉점의 상대속도로 충돌을 판단하고 impulse를 계산합니다.

② Impulse → Translation + Rotation

\\[ \Delta\mathbf v_G=\frac{\mathbf J}{m},\qquad \Delta\omega=\frac{\mathbf r\times\mathbf J}{I_G} \\]

같은 impulse라도 접촉 위치에 따라 회전량이 달라집니다.

③ Demonstration → Behavior Cloning → Diffusion Policy

\\[ \pi\_{\mathrm{MSE}}^\*(o)=\mathbb E[a\mid o] \\]

MSE는 평균 행동을 배우지만, Diffusion Policy는 조건부 행동 분포를 학습하여 multimodality를 표현할 수 있습니다.

④ Behavior Cloning → PPO Fine-tuning

\\[ A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s) \\]

Demonstration으로 기본 행동을 익힌 뒤, 실제 rollout과 reward를 이용해 policy를 개선합니다.

이 10문항을 모두 이해했다면 PushT에서 물리 시뮬레이션이 상태를 변화시키는 과정부터, demonstration으로 policy를 학습하고 PPO로 개선하는 과정까지 핵심 연결고리를 설명할 수 있습니다.