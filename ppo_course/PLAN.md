# PPO course plan

Built with the `course-maker` skill (v2). Separate pages, full-width text|figure split, fiche style.
Shared: `assets/course.css`, `assets/course.js` (nav, predict, timeline engine, chart, bars), `assets/run.js` (TensorBoard export of run `2026-11-25_01-11-15_wheel-limit_vision-memory_center-heading`).
Page sources: `_build/` (lib2.py helpers; q0 = pages 0–1, q1 = 2–4, q2 = 5–8, q3 = 9–15, qi = index). `assets/minippo.js` = in-page PPO used by pages 11 and 13.
Rebuild: `cd _build && for f in q0 q1 q2 q3 qi; do python3 $f.py; done`.
`draft-v1/` = first short version, kept for reference only.

| # | File | Notion | Status |
|---|---|---|---|
| 0 | 00-mdp.html | RL problem, MDP, Markov, POMDP, terminated vs truncated | done |
| 1 | 01-return.html | return, γ, termination as penalty, reward × dt | done |
| 2 | 02-value.html | V, Q, Bellman, MC vs TD, critic | done |
| 3 | 03-policy.html | Gaussian policy, log-prob, ±1 clamp, actuator lag, entropy | done |
| 4 | 04-gradient.html | log-derivative trick, REINFORCE, noise | done |
| 5 | 05-baseline.html | baseline, advantage, variance proof | done |
| 6 | 06-gae.html | n-step, λ, time-out bootstrap | done |
| 7 | 07-trust.html | distribution shift, importance ratio, KL | done |
| 8 | 08-clip.html | clip 4 cases, ε, value clip, entropy term | done |
| 9 | 09-rslrl.html | epochs, minibatches, adv normalisation, grad norm, adaptive KL bounds | done |
| 10 | 10-networks.html | sizes, ELU, privileged critic, obs scaling | done |
| 11 | 11-mini-ppo.html | JS PPO on 1-D lane keeping, live params | done |
| 12 | 12-read.html | every tag + real run (run.js) | done |
| 13 | 13-tune.html | method, ablations, symptom table, playground | done |
| 14 | 14-rewards.html | potential shaping, hacking, boundary case | done |
| 15 | 15-build.html | design method, randomisation, eval, cheat sheet | done |

## Verified numbers (node)
- steering: EMA 0.3 + slew 0.1 rad/step: 0→0.45 rad 90 % in 7 steps; reversal 90 % in 12 steps (0.4 s)
- γ 0.99: horizon 100 steps (3.3 s), half-life 69; 0.99^25 = 0.78, 0.9^25 = 0.07
- corridor 11 cells, drift .25/.5/.25, γ .99: V centre 29.83, next to line 9.64; γ .9: 8.28
- REINFORCE toy (μ .6, a* .1, σ .2): batch 1 sd 2.37, 51 % wrong sign; batch 8 sd .84, 6.6 %; with baseline b = E[R] batch 1 sd 1.54, 7.6 % (b = −1: sd 3.49)
- clamp: μ .9 σ .2 → 30.9 % clipped; σ 1 μ 0 → 31.7 %
- current reward best per step 7.5 × 1/30 = 0.25 → return bound 25 (logged run: 13.3)

## Config at time of writing (re-read before continuing)
centering 1.0 (std .25), progress 2.0, heading .5, slow_speed −1 (1.5 m/s), boundary −2 (margin .50), steering_smoothness −.15, steering_rate −.1; max_speed 3.0; lap_completed termination present but never fires (detector lived in removed reward).

## Verified numbers, pages 5–15
- baseline toy batch 1: none sd 2.36 / 50 % wrong; b = E[R] sd 1.54 / 7.6 %; b = −1 sd 3.49 / 49 %
- GAE γλ 0.9405: horizon 16.8 steps (0.56 s), half weight 11.3 steps, weight beyond 60 steps 2.5 %
- KL: σ .2, desired 0.01 ↔ mean shift 0.028 (0.7° steer); shift .03 → 17.8 % of samples outside [0.8, 1.2]
- entropy: 2 dims σ .2 → −0.381 (logged −0.369); −5.435 → σ 0.016 (logged std 0.019)
- networks: actor 7→256→128→64→2 = 43 330 weights; critic 8→128→64→32→1 = 11 521
- boundary: active for wheel extent 0.50–0.56 m (|e| 0.36–0.42), max −0.0072/step vs centering 0.24
- mini-PPO (5 seeds, 60 it.): default reaches 130 at it. ~5, final 144.1, σ .205, KL .0055; full ablation table on page 13
- logged run: time_out = 1 at iteration 71 (291 k samples, 2.7 h driving)
