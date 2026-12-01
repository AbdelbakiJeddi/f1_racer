# PPO course — review before rework

Fill the **Decision** column: keep / change / drop / merge. We go page by page.

## 1. What exists now (16 pages)

| # | Page | Content | Interactive | Decision |
|---|---|---|---|---|
| 0 | MDP | labels vs rewards, 5 MDP parts, Markov, POMDP (actor vs critic inputs), why 30 Hz, terminated vs truncated | steering-lag timeline | |
| 1 | Return | return in 3 steps, γ read 3 ways, why 0.99, termination = hidden penalty, reward × dt, your reward bound | γ slider | |
| 2 | Value | V and Q, Bellman derived, MC vs TD, δ, critic network | value spread (sweep / TD) | |
| 3 | Policy | Gaussian, log-prob derived, ±1 clamp cost, actuator lag, entropy, init_std 0.2 | σ / clamp figure | |
| 4 | Gradient | log-derivative trick, REINFORCE, why noisy, link to rsl_rl loss | REINFORCE toy, batch size | |
| 5 | Baseline | why subtract b is unbiased (proof), variance, advantage A = G − V, advantage normalisation | gradient-estimate histogram | |
| 6 | GAE | MC vs TD flaws, n-step telescoping, GAE derivation, λ horizon 16.8 steps, backward loop, time-out bootstrap | λ weights; 10-step backward GAE | |
| 7 | Trust region | why reuse a batch, importance sampling, ratio, KL for Gaussians, TRPO vs PPO, adaptive lr servo | old vs new Gaussian, ratio, KL | |
| 8 | Clip | L^CLIP, 4 cases, pessimism, value clip (units issue), entropy term, reading σ from entropy | objective vs ratio, ε slider | |
| 9 | rsl_rl | one iteration end to end, batch arithmetic, epochs × mini-batches, grad clipping | iteration timeline, batch calculator | |
| 10 | Networks | actor/critic sizes and counts, privileged critic, ELU, input scale | activation plot | |
| 11 | Mini-PPO | full PPO in JS on 1-D lane keeping | live training, 6 knobs | |
| 12 | Read data | reading order, run phases, every tag (meaning / healthy / alarm) | real run explorer | |
| 13 | Tune | protocol, symptom → fix table, measured ablations | A/B test on mini-PPO | |
| 14 | Rewards | core / shaping / regularisers, boundary case, potential shaping, hacking | reward vs lateral offset | |
| 15 | Build | 10-step design method, domain randomisation, evaluation, cheat sheet, synthesis | — | |

Known weak points (my own read):
- Pages are dense; several sections assume earlier pages were fully absorbed.
- No "map" page: where PPO sits among RL methods, and what the course is building towards.
- No single pseudo-code view of PPO until page 9.
- Implementation details (normalisation, init, squashing) are scattered or missing.
- Pages 9–15 mix "how PPO works" with "how to use it on this project"; the two could be separate parts.

## 2. How good courses structure PPO

| Source | Order | Strength to borrow |
|---|---|---|
| OpenAI Spinning Up ([PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html)) | key concepts → kinds of algorithms → intro to policy optimisation (simplest PG, reward-to-go, baselines) → algorithm pages (VPG, TRPO, PPO) | one question drives PPO: *largest safe improvement step from current data*; PPO-Clip vs PPO-Penalty; clean pseudo-code per algorithm |
| Hugging Face Deep RL course ([unit 8](https://huggingface.co/learn/deep-rl-course/unit8), [PPO blog](https://www.huggingface.co/blog/deep-rl-ppo)) | value-based first, then policy gradient, actor-critic (A2C), then PPO coded from scratch (CleanRL) | short theory then build; PPO loss as clip + value + entropy |
| Berkeley CS285 ([course](https://rail.eecs.berkeley.edu/deeprlcourse)) | lec 5 policy gradients → lec 6 actor-critic → lec 9 advanced PG (trust region, natural gradient, PPO) | rigorous derivation path; trust region motivated by policy improvement bound |
| ICLR blog "37 implementation details" ([post](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details)) | 13 core + 9 continuous-control details, each linked to code | a checklist of what real PPO does beyond the paper |

Common structure across them:
1. Problem + vocabulary (MDP, return, value)
2. Policy gradient from scratch (REINFORCE, reward-to-go, baseline)
3. Actor-critic (advantage, GAE)
4. Trust region → PPO (ratio, clip, KL)
5. Implementation details
6. Practice: train, read, tune

Our pages 0–8 already follow 1–4. Missing or thin: **reward-to-go** (causality), **actor-critic as its own step (A2C)**, **implementation details as a page**, **pseudo-code early**.

## 3. Papers that help, cleared down

| Paper | One-line takeaway | Helps page | Use? |
|---|---|---|---|
| Schulman et al. 2017, PPO ([arXiv 1707.06347](https://arxiv.org/abs/1707.06347)) | clip objective; PPO-Clip vs PPO-Penalty; 2 core equations | 7–8 | |
| Schulman et al. 2015, GAE ([arXiv 1506.02438](https://arxiv.org/abs/1506.02438)) | λ trades bias for variance; derivation we use | 6 | |
| Schulman et al. 2015, TRPO ([arXiv 1502.05477](https://arxiv.org/abs/1502.05477)) | monotonic improvement bound → why a trust region | 7 | |
| Engstrom et al. 2020, Implementation Matters ([arXiv 2005.12729](https://arxiv.org/abs/2005.12729)) | most of PPO's gain over TRPO comes from code-level tricks (reward scaling, orthogonal init); they also change how well the trust region is enforced | new "implementation details" page | |
| Andrychowicz et al. 2021, What Matters in On-Policy RL ([arXiv 2006.05990](https://arxiv.org/abs/2006.05990)) | 250 000 agents, 50+ choices: evidence-based defaults (obs normalisation, init, policy std, γ, λ) | 13 tuning, 10 networks | |
| Huang et al. 2022, 37 implementation details ([ICLR blog](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details)) | checklist; continuous-control set (state-independent log σ, action clipping, obs/reward normalisation) | new details page | |
| Rudin et al. 2022, Learning to Walk in Minutes ([arXiv 2109.11978](https://arxiv.org/abs/2109.11978)) | the paper behind rsl_rl: thousands of envs, short rollouts, large batch, KL-adaptive lr, time-out bootstrap | 9 | |
| Pinto et al. 2018, Asymmetric Actor Critic ([arXiv 1710.06542](https://arxiv.org/abs/1710.06542)) | critic on full state, actor on images; + domain randomisation → sim-to-real | 10, 15, CNN course | |
| Tobin et al. 2017, Domain Randomization ([arXiv 1703.06907](https://arxiv.org/abs/1703.06907)) | randomise rendering so real images look like one more variation | 15, CNN course | |
| Ng, Harada, Russell 1999, potential-based shaping (ICML) | shaping that provably keeps the optimal policy | 14 | |
| Fuchs et al. 2021, Gran Turismo ([arXiv 2008.07971](https://arxiv.org/abs/2008.07971)) | course-progress reward beats humans; one track per policy | 14 (racing reward) | |
| Song et al. 2023, Optimal Control vs RL in racing ([arXiv 2310.10943](https://arxiv.org/abs/2310.10943)) | RL wins because it optimises a better objective (task-level reward), not a tracked trajectory | 14, 15 | |

## 4. Proposed new outline (to discuss)

| Part | Pages | Change vs now |
|---|---|---|
| A. The problem | 0 MDP · 1 Return · 2 Value | keep, lighter |
| B. Policy gradient | 3 Policy · 4 Gradient + reward-to-go · 5 Baseline/advantage | add reward-to-go |
| C. Actor-critic | 6 Actor-critic (A2C loop, pseudo-code) · 7 GAE | new A2C page |
| D. PPO | 8 Trust region · 9 Clip · 10 PPO algorithm (pseudo-code + rsl_rl loop) | merge 9 into 10 |
| E. Make it work | 11 Implementation details (37-details, Engstrom, Andrychowicz) · 12 Networks · 13 Mini-PPO | new details page |
| F. Use it | 14 Read data · 15 Tune · 16 Reward design · 17 Build + synthesis | keep, tie to papers |


---

# 6. Course v3 — follows Spinning Up + CS285, linked to the project

Feedback: content unclear. Audience: **engineering graduate** (calculus, probability, linear algebra, control basics; new to RL).

## Reference syllabi (fetched 2026-11-27)

**Spinning Up** ([Part 1](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) · [Part 2](https://spinningup.openai.com/en/latest/spinningup/rl_intro2.html) · [Part 3](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) · [PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html))
- Part 1, key concepts: agent–env loop · state vs observation · action spaces · deterministic vs stochastic policy · diagonal Gaussian (sample, log-likelihood) · trajectory · return (finite / discounted) · RL problem J(π) · V, Q, V*, Q* · Bellman · advantage A = Q − V · MDP 5-tuple
- Part 2, taxonomy: model-free vs model-based · policy optimisation (on-policy) vs Q-learning (off-policy) · trade-offs · where PPO sits
- Part 3, policy optimisation: simplest PG derivation (log-derivative trick, env terms drop out) · EGLP lemma · reward-to-go · baselines · general form with Φ<sub>t</sub> (return, reward-to-go, advantage)
- PPO page: PPO-Clip vs PPO-Penalty · simplified clip min(r·A, g(ε, A)) · 2-case reading · KL early stop · 7-line pseudo-code

**Berkeley CS285** ([course](https://rail.eecs.berkeley.edu/deeprlcourse)), slide titles extracted from the PDFs
- Policy Gradients: objective → direct differentiation → evaluating the gradient → **comparison to maximum likelihood** → Gaussian policies → partial observability → what is wrong (variance) → causality (reward-to-go) → baselines → autodiff → PG in practice
- Off-Policy Policy Gradient: problem with PG (on-policy, one step per batch) → importance sampling → off-policy PG → first-order approximation → **clipped importance weights** → clipped IS policy gradient (= PPO idea)
- Actor-Critic: value functions as baseline → value fitting → MC vs bootstrapped evaluation → discount factors → batch / online actor-critic → critics as baselines → n-step returns → **GAE**

**Hugging Face** (intros only were readable): REINFORCE → A2C (actor + critic) → PPO (ratio clipped to [1−ε, 1+ε]), each coded.

## v3 outline

Each lesson: goal · prerequisites · **one main diagram** · derivation in numbered steps (one line each + why) · engineering analogy · in the project (file:line) · reading (exact section of Spinning Up / CS285 slide). No questions: no self-checks, no predict-first boxes.

| # | Lesson | Source followed | Project link | Decision |
|---|---|---|---|---|
| 1 | The RL loop: agent, environment, observation, action, reward, return, J(π) | SU Part 1 | 7 obs, 2 actions, 30 Hz, 40 s episodes | |
| 2 | Policies: deterministic vs stochastic, diagonal Gaussian, log-likelihood | SU Part 1 · CS285 PG "Gaussian policies" | actor 256-128-64, init_std 0.2, ±1 clamp | |
| 3 | Value functions, Bellman, advantage | SU Part 1 | privileged critic 128-64-32 | |
| 4 | Map of RL algorithms; why PPO for this robot | SU Part 2 | 64 parallel envs, on-policy | |
| 5 | Policy gradient derived; PG = weighted maximum likelihood | SU Part 3 · CS285 PG parts 1–2 | rsl_rl surrogate loss | |
| 6 | Variance reduction: EGLP lemma, reward-to-go, baselines | SU Part 3 · CS285 PG part 3 | advantage normalisation | |
| 7 | Actor-critic: fitting V, MC vs bootstrap, discount, A2C loop | CS285 Actor-Critic parts 1–3 | γ 0.99, value loss | |
| 8 | n-step returns and GAE | CS285 Actor-Critic part 4 | λ 0.95, time-out bootstrap | |
| 9 | Reusing data: importance sampling → clipped weights | CS285 Off-Policy PG | ratio, 5 epochs × 4 mini-batches | |
| 10 | PPO: clip objective, 2 cases, KL, pseudo-code | SU PPO page | rsl_rl ppo.py loop, adaptive lr | |
| 11 | Implementation details that matter | 37 details · Engstrom 2020 · Andrychowicz 2021 · Rudin 2022 | our config vs the checklist | |
| 12 | Practice: train, read TensorBoard, tune | — | logged run, symptom table | |
| 13 | Reward design for racing | Ng 1999 · Fuchs 2021 · Song 2023 | our 7 reward terms, boundary case | |
| 14 | Sim-to-real: privileged critic, domain randomisation, evaluation | Pinto 2018 · Tobin 2017 | DR just added; f1 tracks | |

What changes vs now:
- Lesson order and content follow the two references; our project becomes the worked example, not the frame.
- One idea per lesson, slower derivations, standard notation (θ, π<sub>θ</sub>, τ, J, Φ<sub>t</sub>) as in the references.
- Interactive widgets only where they clarify (Gaussian, γ, clip, GAE weights); the rest are static diagrams.
- Reused from v2: verified numbers, mini-PPO (moves to lesson 12), run explorer, ablations.
