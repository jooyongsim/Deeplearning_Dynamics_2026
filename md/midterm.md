# Advanced Deep Learning — 중간고사 예상문제

출제 범위: Learning to Push: Imitation Learning and RL on PushT (첨부 강의자료 59쪽)

첨부한 강의자료를 바탕으로 대학교 기계공학·AI 융합 과목 수준의 중간고사를 구성했습니다. 단순 암기보다 물리식 유도, 수치 계산, Python 코드 해석, Imitation Learning과 Reinforcement Learning의 원리 이해를 평가하도록 만들었습니다.

시험 시간

## 100분

총점

## 100점

문항 수

## 10문항

출제 구성

Part A · Rigid Body Physics

40점

Part B · PushT Simulation

20점

Part C · Imitation Learning

20점

Part D · Reinforcement Learning

20점

계산기 사용 가능 · 풀이 과정 필수 · 수치 답은 소수 셋째 자리까지

## Part A. Rigid Body Physics (40점)

### 문제 1. PD Control and Critical Damping (10점)

PushT에서 pusher는 다음 PD controller에 의해 움직인다.

\\[ \mathbf a_P=K_p(\mathbf x^\*-\mathbf x_P)-K_d\mathbf v_P \\]

\\(K_p=80,\ K_d=18\\)이다.

(a) (3점) 목표 위치가 고정되어 있을 때, 위치 오차 \\(e=x_P-x^\*\\)에 대한 2차 미분방정식을 유도하시오.

(b) (3점) 자연진동수 \\(\omega_n\\)과 damping ratio \\(\zeta\\)를 계산하시오.

(c) (4점) Underdamped, critically damped, overdamped를 비교하고, \\(\zeta\approx1\\)을 선택하는 이유를 설명하시오.

### 문제 2. Contact Point Velocity (10점)

T 물체의 질량중심 속도와 각속도가 다음과 같다.

\\[ \mathbf v_G=(1.2,0.4)\ \mathrm{m/s}, \quad \omega=2\ \mathrm{rad/s} \\]

질량중심에서 접촉점까지의 위치벡터는

\\[ \mathbf r=(0.3,-0.5)\ \mathrm m \\]

이다.

(a) (4점) 접촉점의 속도 \\(\mathbf v_C\\)를 계산하시오.

(b) (3점) Pusher 속도가 \\(\mathbf v_P=(2.0,0)\ \mathrm{m/s}\\), normal vector가 \\(\mathbf n=(1,0)\\)일 때, normal relative velocity \\(v_n\\)을 계산하시오.

(c) (3점) 두 물체가 접근하는지 분리되는지 판단하고 그 이유를 설명하시오.

### 문제 3. Normal Impulse and Angular Motion (12점)

질량 \\(m=1\ \mathrm{kg}\\), 관성모멘트 \\(I_G=0.434\ \mathrm{kg\\,m^2}\\)인 T 물체가 정지해 있다.

Pusher가 \\(\mathbf v_P=(1,0)\ \mathrm{m/s}\\)로 움직여 T를 민다.

접촉 조건은 다음과 같다.

\\[ \mathbf r=(-0.25,-0.5)\ \mathrm m, \quad \mathbf n=(1,0), \quad e=0 \\]

Pusher는 kinematic body이고 마찰은 없다고 가정한다.

(a) (3점) Effective inverse mass \\(K_n\\)을 계산하시오.

\\[ K_n=\frac1m+\frac{(\mathbf r\times\mathbf n)^2}{I_G} \\]

(b) (3점) Normal impulse \\(j_n\\)을 계산하시오.

(c) (4점) 충돌 후 T의 질량중심 속도와 각속도를 계산하시오.

(d) (2점) 접촉점이 질량중심 높이에 있다면 회전운동이 어떻게 달라지는지 설명하시오.

### 문제 4. Coulomb Friction Impulse (8점)

Normal impulse를 적용한 직후 다음 값이 얻어졌다.

\\[ v_t=1.5\ \mathrm{m/s},\quad K_t=0.75\ \mathrm{kg^{-1}} \\]

\\[ \mu=0.4,\quad j_n=3\ \mathrm{N\\,s} \\]

(a) (2점) Sliding velocity를 완전히 없애는 이상적인 \\(j_t^\*\\)를 계산하시오.

(b) (3점) Coulomb friction limit을 적용하여 실제 \\(j_t\\)를 구하시오.

(c) (3점) 접선 방향 상대속도가 완전히 0이 되는지 판단하고, 이유를 설명하시오.

## Part B. PushT Simulation (20점)

### 문제 5. Floor Damping and Overshoot (10점)

T 물체가 바닥 위에서 속도 \\(v_0=0.9\ \mathrm{m/s}\\)로 미끄러지고 있다.

바닥 마찰은 다음 viscous damping 모델을 따른다.

\\[ \frac{dv}{dt}=-c_vv,\qquad c_v=3\ \mathrm{s^{-1}} \\]

(a) (3점) \\(v(t)\\)를 구하고, \\(t=0.5\ \mathrm s\\)에서의 속도를 계산하시오.

(b) (3점) 더 이상 외력이 작용하지 않는다면 T가 추가로 이동하는 총거리를 계산하시오.

(c) (4점) Scripted expert가 목표 위치에 가까워질수록 pusher의 움직임을 느리게 만드는 이유를 설명하시오.

### 문제 6. Physics Substep and Code Interpretation (10점)

다음은 PushT simulator의 일부 코드이다.

```
def advance(self, frame_dt):
    n = max(1, int(round(
        frame_dt / self.physics_dt
    )))
    self._j_sum[:] = 0.0

    for _ in range(n):
        self.substep(self.physics_dt)

    F = self._j_sum / (n * self.physics_dt)

```

(a) (3점) `frame_dt=0.1`초, `physics_dt=0.005`초일 때 `substep()`은 몇 번 실행되는가?

(b) (3점) 하나의 `substep()`에서 semi-implicit Euler를 사용한다고 할 때, 위치와 속도 중 무엇을 먼저 업데이트하는가? 수식과 함께 설명하시오.

(c) (4점) `_j_sum`이 \\((0.6,0)\ \mathrm{N\\,s}\\)일 때 평균 contact force `F`를 계산하고, 왜 impulse를 시간으로 나누는지 설명하시오.

## Part C. Imitation Learning (20점)

### 문제 7. Behavior Cloning and Multimodality (10점)

PushT에서 로봇이 T 물체의 왼쪽 또는 오른쪽을 돌아서 목표에 접근할 수 있다고 가정한다.

같은 observation \\(o\\)에 대해 expert의 행동이 다음과 같이 기록되었다.

\\[ a_1=(-1,0),\qquad a_2=(1,0) \\]

각 행동은 50%의 확률로 선택되었다.

(a) (3점) Mean Squared Error (MSE)를 최소화하는 deterministic Behavior Cloning policy의 출력 \\(\pi\_\phi(o)\\)를 계산하시오.

(b) (3점) 계산된 행동이 실제 PushT task에서 실패할 수 있는 이유를 설명하시오.

(c) (4점) Diffusion Policy가 이러한 multimodality 문제를 해결할 수 있는 이유를 설명하시오.

### 문제 8. Diffusion Policy (10점)

Diffusion Policy는 action chunk에 noise를 추가한 뒤, neural network를 이용하여 noise를 제거하는 방법을 학습한다.

Forward diffusion 과정은 다음과 같다.

\\[ a^k=\sqrt{\bar\alpha_k}a^0+\sqrt{1-\bar\alpha_k}\epsilon \\]

여기서 \\(\epsilon\sim\mathcal N(0,I)\\)이다.

(a) (3점) \\(a^0=2\\), \\(\bar\alpha_k=0.64\\), \\(\epsilon=-1\\)일 때 \\(a^k\\)를 계산하시오.

(b) (3점) Diffusion Policy의 noise prediction loss를 수식으로 나타내고, neural network가 무엇을 학습하는지 설명하시오.

(c) (4점) Diffusion Policy의 inference 과정과 일반적인 MLP Behavior Cloning의 inference 과정을 비교하시오.

## Part D. Reinforcement Learning (20점)

### 문제 9. Return, Value Function and Advantage (10점)

어떤 RL agent가 다음 세 단계의 reward를 받았다고 가정한다.

\\[ r_0=1,\quad r_1=2,\quad r_2=3 \\]

Discount factor는 \\(\gamma=0.9\\)이며 \\(t=2\\) 이후 episode가 종료된다.

(a) (3점) Discounted return \\(G_0\\)를 계산하시오.

(b) (3점) 다음 상태에서

\\[ r_t=1,\quad V(s_t)=2,\quad V(s\_{t+1})=3 \\]

일 때 TD error \\(\delta_t\\)를 계산하시오.

(c) (4점) Advantage \\(A^\pi(s,a)\\)의 의미를 설명하고, positive advantage와 negative advantage가 policy update에 미치는 영향을 설명하시오.

### 문제 10. PPO and BC Fine-tuning (10점)

PPO는 다음 clipped objective를 사용한다.

\\[ L^{\mathrm{CLIP}} = \mathbb E\left[ \min\left( \rho_t\hat A_t, \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t \right) \right] \\]

여기서

\\[ \rho_t= \frac{\pi\_\phi(a_t\mid s_t)} {\pi\_{\mathrm{old}}(a_t\mid s_t)} \\]

이다. \\(\epsilon=0.2\\)로 가정한다.

(a) (3점) \\(\rho_t=1.5,\ \hat A_t=2\\)일 때 clipped objective의 괄호 안 값을 계산하시오.

(b) (3점) PPO에서 probability ratio를 clipping하는 이유를 설명하시오.

(c) (4점) PushT task에서 Behavior Cloning으로 학습한 policy를 PPO로 fine-tuning하는 것이 처음부터 PPO를 학습하는 것보다 유리할 수 있는 이유를 설명하시오.

## 셀프 채점용 답안지

실제 시험처럼 풀어볼 수 있도록 정답은 먼저 공개하지 않았습니다. 아래에 각 문항의 답안을 직접 작성하고 채점·해설을 요청할 수 있습니다.

문항별 답안 작성

총 100점
