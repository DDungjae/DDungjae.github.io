---
title: "Neural Ordinary Differential Equations"
date: 2026-12-28
excerpt: "Ricky T.Q. Chen et al., NeurIPS 2018"
categories: ["paper-review"]
tags: ["ODE", "generative-model"]
header:
  teaser: /assets/images/neural-ordinary-differential-equations/resnet-vs-ode.png
---

[https://arxiv.org/pdf/1806.07366](https://arxiv.org/pdf/1806.07366)

### Introduction

![Figure 1: Residual network와 ODE network 비교](/assets/images/neural-ordinary-differential-equations/resnet-vs-ode.png)

Residual network나 RNN과 같은 모델은 여러 hidden state의 값을 이전 hidden state의 값을 반영해 업데이트 하는 과정으로 구성되었다.

$$
\mathbf{h}_{t+1}=\mathbf{h}_t+f(\mathbf{h}_t, \theta_t)
$$

이때 레이어를 추가해 각 스텝을 작게 만들면 이를 ODE 형태로 볼 수 있게 된다. 그렇다면 $$\mathbf{h}(0)$$에서 시작해 마지막 레이어인 $$\mathbf{h}(T)$$를 구하는 것을 이 ODE의 해를 구하는 것으로도 볼 수 있다.

$$
\frac{d\mathbf{h}(t)}{dt}=f(\mathbf{h}(t), t, \theta)
$$

이렇게 neural ODE 형태로 모델을 구성하는 것은 다음과 같은 장점을 가진다.

- Memory efficiency
- Adaptive computation
- Scalable and invertible normalizing flows
- Continuous time-series models

### Reverse-mode automatic differentiation of ODE solutions

Neural ODE와 같은 연속적인 시간에 따른 네트워크를 학습할 때 어려운 점은 역전파를 수행하는 것이다. 물론 일반적인 backpropagation을 통해서도 gradient를 구할 수는 있지만 이는 너무 큰 메모리 사용량을 필요로 한다.

$$
\begin{aligned}
z_1&=z_0+\Delta t f(z_0, \theta)\\
z_2&=z_1+\Delta t f(z_1, \theta)\\
&\vdots\\
z_t&=z_{t-1}+\Delta t f(z_{t-1}, \theta)
\end{aligned}
$$

$$
\frac{dL}{d\theta}=\sum_{i=1}^{t}\frac{\partial L}{\partial z_t}\left(\prod_{j=i+1}^{t}\frac{\partial z_j}{\partial z_{j-1}}\right)\frac{\partial z_i}{\partial\theta}
$$

Gradient를 계산할 때 중간 단계인 $$z_i$$가 필요하고 이는 forward process에서 계산 후 저장이 되어야 하기 때문에 $$O(N)$$의 메모리 비용이 발생하게 된다. 또한 수치 계산에서의 오차가 누적이 되기도 한다. 이에 대한 대안으로 adjoint sensitivity method를 사용하고 이는 스텝 수에 상관없이 동일한 메모리를 사용하며 수치 오류도 줄일 수 있도록 한다.

$$
L(\mathbf{z}(t_1))=L\left(\mathbf{z}(t_0)+\int^{t_1}_{t_0}f(\mathbf{z}(t), t, \theta)dt\right)=L(\text{ODESolve}(\mathbf{z}(t_0), f, t_0, t_1, \theta))
$$

Loss function이 위와 같이 나타난다고 할 때 파라미터 업데이트를 위해서는 $$\theta$$에 대한 gradient를 구해야 하고 adjoint를 도입한다.

$$
\begin{aligned}
&\mathbf{a}(t)=\frac{\partial L}{\partial \mathbf{z}(t)}, \quad \frac{d\mathbf{a}(t)}{dt}=-\mathbf{a}(t)^\top\frac{\partial f(\mathbf{z}(t), t, \theta)}{\partial \mathbf{z}}\\
&a(t-\Delta t)\approx a(t)+\left(\frac{\partial f}{\partial z}\right)^\top a(t)\Delta t
\end{aligned}
$$

위와 같이 adjoint의 미분 결과는 chain rule을 사용해 구할 수 있고 이를 사용해 adjoint의 이전 state 또한 구할 수 있다.

$$
\frac{dL}{d\theta}
=
-\int_{t_1}^{t_0}
a(t)^\top\frac{\partial f}{\partial\theta}dt
$$

Adjoint state를 도입하고 그 시간에 따른 변화율을 ODE로 나타낼 수 있어 backpropagation 자체를 하나의 ODE 초기값 문제로 표현할 수 있다. 이를 통해 Forward 과정의 중간 연산 결과를 저장하지 않고도 gradient를 계산할 수 있으며 메모리 비용은 $$O(1)$$로 네트워크 깊이에 의존하지 않게 된다.

```python
# Algorithm 1. Reverse-mode derivative of an ODE initial value problem

# Input: dynamics parameters θ, start time t0, stop time t1,
#        final state z(t1), loss gradient ∂L/∂z(t1)

# Define initial augmented state
s0 = [z_t1, dL_dz_t1, zeros_like(theta)]

# Define dynamics on augmented state
def aug_dynamics(s, t, theta):
    z, a, _ = s

    # Compute vector-Jacobian products
    return [
        f(z, t, theta),
        -a.T @ df_dz,
        -a.T @ df_dtheta
    ]

# Solve reverse-time ODE
z_t0, dL_dz_t0, dL_dtheta = ODESolve(
    s0, aug_dynamics, t1, t0, theta
)

# Return gradients
return dL_dz_t0, dL_dtheta
```

Algorithm 1의 목적은 파라미터 업데이트에 필요한 $$\frac{dL}{d\theta}$$를 구하는 것이다. Forward 과정에서 최종 상태 $$\mathbf{z}(t_1)$$을 얻고, Loss를 이 상태에 대해 미분하면 역방향 적분의 시작점에서 $$\mathbf{a}(t_1)=\nabla_{\mathbf{z}(t_1)}L$$을 구할 수 있다.

그렇다면 $$\frac{dL}{d\theta}$$를 구하려면 어떤 정보가 필요할까? Eq. (5)를 보면 각 시점에서 $$\mathbf{a}(t)^\top\frac{\partial f}{\partial\theta}$$를 계산해 적분해야 한다. 이때 $$\mathbf{a}(t)$$는 앞에서 유도한 Eq. (4)를 역방향으로 풀어 구할 수 있다. Adjoint state를 열벡터로 쓰면 다음과 같다.

$$
\frac{d\mathbf{a}(t)}{dt}=-\left(\frac{\partial f}{\partial\mathbf{z}}\right)^\top\mathbf{a}(t)
$$

여기서 Eq. (4)의 $$\frac{\partial f}{\partial\mathbf{z}}$$와 Eq. (5)의 $$\frac{\partial f}{\partial\theta}$$를 계산하려면 모두 해당 시점의 $$\mathbf{z}(t)$$가 필요하다. Forward 과정에서 중간 상태를 저장하지 않았더라도, 최종 상태 $$\mathbf{z}(t_1)$$에서 출발해 다음 ODE를 역방향으로 적분하면 $$\mathbf{z}(t)$$를 복원할 수 있다.

$$
\frac{d\mathbf{z}(t)}{dt}=f(\mathbf{z}(t),t,\theta)
$$

따라서 $$\mathbf{z}(t)$$, $$\mathbf{a}(t)$$, 그리고 0으로 초기화한 파라미터 gradient 누적값을 하나의 Augmented State로 묶는다. 이렇게 하면 Solver를 한 번 호출해 $$t_1$$에서 $$t_0$$까지 역방향으로 적분하면서 중간 상태를 복원하고, Adjoint state를 계산하고, 파라미터 gradient를 누적할 수 있다. 이 과정에서 Forward의 모든 중간 상태를 저장할 필요가 없으므로 적분 단계 수에 대한 메모리 비용은 $$O(1)$$이다.

![Algorithm 1: augmented state를 역방향으로 한 번 적분해 z, a, gradient를 함께 계산](/assets/images/neural-ordinary-differential-equations/adjoint-algorithm.png)

결국 neural ODE는 두 번의 ODE를 풀며 기존 neural network에서의 두 가지 문제를 개선한다. 기존 Backpropagation은 gradient 계산을 위해 Forward 과정의 중간 연산 결과를 저장해야 한다. 이를 해결하기 위해 Adjoint state를 도입하여 gradient의 시간에 따른 변화율을 미분방정식으로 표현하였다. 이를 기존 상태 방정식과 함께 역방향으로 적분함으로써 중간 상태를 복원하는 동시에 gradient를 계산할 수 있게 되어, 네트워크 깊이에 대한 메모리 비용을 일정하게 유지할 수 있다.

### Replacing residual networks with ODEs for supervised learning

![Table 1: MNIST 성능 비교](/assets/images/neural-ordinary-differential-equations/mnist-table.png)

ODE network를 사용해서 기존의 ResNet과의 성능을 MNIST 데이터셋에 대해 비교한 결과이다. RK-Net은 ODE solver를 사용하지만 adjoint state를 도입하지 않고 backpropagation으로 gradient를 계산했고 ODE-Net에서 이전에 언급한 adjoint state를 도입해서 gradient를 계산하게 된다. RK-Net과 ODE-Net은 ResNet의 각 레이어에서 다른 파라미터를 요구하는 것과 달리 모든 timestep에서 파라미터를 공유하기 때문에 파라미터 개수가 적은 것을 볼 수 있다. RK-Net과 ODE-Net은 적은 파라미터를 가지고도 사실상 ResNet과 동일한 성능을 달성했다.

![Figure 3: 학습된 ODE-Net의 NFE 통계](/assets/images/neural-ordinary-differential-equations/nfe-statistics.png)

위의 figure에서는 NFE와 오차, 연산 시간의 관계를 보여준다. (a)에서는 tolerance를 낮출수록 NFE가 증가하고, numerical error가 감소하는 경향을 확인할 수 있다. (b)에서는 forward process의 계산 시간이 거의 NFE에 비례함을 볼 수 있으며 (c)를 통해서는 backward process의 NFE가 forward process의 대략 절반 수준임을 확인할 수 있다. (d)에서는 학습이 진행됨에 따라 NFE가 증가하며 이는 학습될수록 복잡해지는 dynamics에 solver가 적응한 결과로 볼 수 있다. 결국 neural ODE의 계산 깊이는 고정되는 것이 아니며 tolerance와 dynamics의 특성에 따라 동적으로 결정된다.

### Continuous Normalizing Flows

$$
\mathbf{z}_1=f(\mathbf{z}_0)\Rightarrow \log p(\mathbf{z}_1)=\log p(\mathbf{z}_0)-\log \lvert \det\frac{\partial f}{\partial \mathbf{z}_0}\rvert
$$

어느 확률변수 $$\mathbf{z}_0$$에 $$f$$라는 변환을 취해 $$\mathbf{z}_1$$으로 변환을 했다고 해보자. Change of variable 공식을 적용 후 로그를 취하면 변환 후 확률변수의 분포를 알 수 있다. 하지만 여기서의 병목은 $$\det \frac{\partial f}{\partial \mathbf{z}_0}$$를 구하는 것인데 $$D\times D$$ Jacobian의 det를 구하기 위해서는 $$O(D^3)$$의 연산량이 필요하다. 하지만 planar normalizing flow를 적용한다면 det을 쉽게 구할 수 있다.

$$
\begin{aligned}
\mathbf{z}_1&=\mathbf{z}_0+uh(w^\top z_0+b)\\
\det J&=1+u^\top \nabla_z h
\end{aligned}
$$

Planar normalizing flow는 hidden unit이 하나인 경우 쉽게 det를 계산할 수 있도록 하지만 hidden unit이 늘어난다면 det 계산상의 이점을 잃게 된다. 따라서 이를 해결하기 위해 이러한 변환 $$f$$ 자체를 연속적인 ODE로 정의한다면 확률 밀도의 변화율을 trace를 사용해 쉽게 구할 수 있다.

$$
\begin{aligned}
\frac{d\mathbf{z}(t)}{dt}&=f_\theta(z(t), t)\\
\frac{d\log p(z(t))}{dt}&=-\text{Tr}\left(\frac{\partial f}{\partial z}\right)
\end{aligned}
$$

Hidden unit이 여러 개로 구성된 경우에도 미분의 선형성으로 인해 확률밀도의 변화율을 쉽게 계산할 수 있다. 즉 선형성이 없는 det 연산을 선형성을 가지는 연산으로 변환해 연산량을 줄이는 것이다.

$$
\frac{dz(t)}{dt}
=\sum_{n=1}^{M}f_n(z(t))
$$

또한 hypernetwork를 사용한다면 시간에 따라서 달라지는 가중치를 사용해 각 hidden unit이 timestep에 따라서 다르게 작동하도록 한다.

$$
\frac{dz}{dt}
=\sum_{n=1}^{M}\sigma_n(t)f_n(z)
$$

![Figure 4: Normalizing flow와 continuous normalizing flow 비교](/assets/images/neural-ordinary-differential-equations/nf-vs-cnf.png)

위 figure는 normalizing flow와 continuous normalizing flow를 비교한다. CNF에서 NF보다 낮은 loss (KL-divergence)를 달성함을 확인할 수 있다.

![Figure 5: noise에서 data로의 변환 시각화](/assets/images/neural-ordinary-differential-equations/noise-to-data.png)
