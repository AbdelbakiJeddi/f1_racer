from lib2 import *
PPO="rsl_rl/algorithms/ppo.py"
AG=P+"config/f1_car/agents/rsl_rl_ppo_cfg.py"
ENV=P+"config/f1_car/env_cfg.py"

# ================= PAGE 9 : RSL_RL =================
b = sec("One iteration, end to end","the loop", split(
"""<p class="lead">Pages 0–8 gave every piece. Here they run in order. One <b>iteration</b> of <code>OnPolicyRunner</code> = collect, estimate, update.</p>
<p>Step through it. Each box is one stage; the caption says what happens and with which of your parameters.</p>""",
"<div id='it-tl'></div><div id='it-f'></div>"))

b += sec("The batch arithmetic","your numbers", split(
"""<p>Change the sizes and see what one iteration contains. Defaults are your config.</p>"""+
widget(rng("ne","num_envs ",8,512,8,64)+rng("ns","num_steps_per_env ",16,256,8,64)+rng("nm","num_mini_batches ",1,16,1,4)+rng("nep","num_learning_epochs ",1,10,1,5),"<div class='read' id='ba-t'></div>"),
"""<p>Things to read in it:</p>
<ul><li><b>Batch size</b> = envs × steps. More samples, less gradient noise (page 4), but each iteration takes longer.</li>
<li><b>Steps per env</b> sets how far GAE can look with real rewards before bootstrapping. 64 steps = 2.1 s, longer than the 0.56 s GAE horizon, so it is enough.</li>
<li><b>Gradient steps</b> = epochs × mini-batches. More reuse of each sample, more drift from the data's policy; the clip and the KL servo keep it in check.</li></ul>"""+
"<p>Your logged run reached time-out on every episode at iteration 71: 71 × 4096 = 291 k samples, about 2.7 hours of simulated driving.</p>"))

b += sec("Mini-batches and epochs","why both", split(
"""<p>An <b>epoch</b> is one pass over the whole batch. Each epoch shuffles the 4096 samples and cuts them into <code>num_mini_batches</code> pieces; each piece gives one gradient step.</p>
<ul><li>Mini-batches give several cheap, slightly noisy steps instead of one exact one: faster progress per batch.</li>
<li>Epochs reuse the data again. The first epoch is almost plain policy gradient (r ≈ 1); later epochs are where the clip starts to bite.</li></ul>""",
why("5 epochs × 4 mini-batches","Standard for rsl_rl locomotion. In the mini-PPO (5 seeds): 1 epoch needs 11 iterations to reach a return of 130 instead of 5; 20 epochs with the clip are as good as 5, while 20 epochs without it collapse one seed to 13. The clip is what makes data reuse safe.")))

b += sec("Gradient clipping","max_grad_norm = 1.0", split(
"""<p>Before each optimiser step, if the gradient vector is longer than 1.0 it is scaled down to length 1.0. The direction is kept, only the step size is capped.</p>
<p>It protects against the rare mini-batch with a huge advantage (a crash that the critic did not expect) moving the network a lot in one step. Actor and critic are clipped separately.</p>""",
anchor([(PPO+":166","compute_returns: GAE over the rollout (page 6)"),(PPO+":191","advantage normalisation"),(PPO+":210","for batch in generator: epochs × mini-batches"),(PPO+":241","KL check and learning-rate servo (page 7)"),(PPO+":285","total loss (page 8)"),(PPO+":309","clip_grad_norm_(actor, max_grad_norm)"),(AG,"num_steps_per_env 64, num_learning_epochs 5, num_mini_batches 4, max_grad_norm 1.0")])))

s9 = r'''
const st=[['collect','64 envs × 64 steps with the current policy: obs, action, log π, V, reward, done, time-out. Time-outs get r += γ·V (page 6).'],
 ['bootstrap','V of the observation after the last step, for every env: the future beyond the rollout.'],
 ['GAE','backward loop: δ, then A = δ + γλ·A_next, return target = A + V. γ 0.99, λ 0.95.'],
 ['normalise','A ← (A − mean) / std over all 4096 samples.'],
 ['epoch loop','5 times: shuffle, cut into 4 mini-batches of 1024.'],
 ['mini-batch','new log π and V on the old samples; ratio r = exp(new − old log π); KL between old and new Gaussians.'],
 ['lr servo','KL > 0.02 → lr / 1.5; KL < 0.005 → lr × 1.5 (bounds 1e-5 … 1e-2).'],
 ['loss','clipped surrogate (ε 0.2) + 1.0 × clipped value loss − 0.008 × entropy.'],
 ['step','backprop, clip gradient norm to 1.0 per network, Adam step. Back to mini-batch until 20 steps are done.'],
 ['log','means of the losses, lr, σ, episode stats → TensorBoard. Next iteration.']];
const it=timeline('it-tl',()=>st.length,k=>{ let s=''; st.forEach(([n],i)=>{ const x=10+(i%5)*142, y=i<5?20:120; s+=box(x,y,128,64,[n],{col:i==k?C.acc:i<k?C.good:C.mut,fill:i==k?C.tint:'#fff'}); });
 s+=L([[700,52],[712,52],[712,100],[80,100],[80,118]],{col:C.mut,arrow:true})+L([[364,184],[364,200],[80,200],[80,186]],{col:C.mut,dash:true,arrow:true})+T(222,214,'repeated for 5 epochs × 4 mini-batches = 20 steps',{size:11,col:C.mut});
 svg('it-f',720,222,s); return '<b>'+st[k][0]+'</b>: '+st[k][1]; },{ms:900});
it.reset();
bind(['ne','ns','nm','nep'],v=>{ const B=v.ne*v.ns, mb=Math.floor(B/v.nm), g=v.nm*v.nep;
 $('ba-t').textContent=`batch            ${B} samples\nmini-batch       ${mb} samples\ngradient steps   ${g} per iteration\ndriving per env  ${(v.ns/30).toFixed(2)} s per iteration (30 Hz)\nsim time / iter  ${(B/30/60).toFixed(1)} min of driving in total\n600 iterations   ${(600*B/1e6).toFixed(2)} M samples = ${(600*B/30/3600).toFixed(1)} h of driving`; });
'''
page("09-rslrl","9 · PPO in rsl_rl","One iteration end to end: batch arithmetic, epochs, mini-batches, gradient clipping.",b,s9)

# ================= PAGE 10 : NETWORKS =================
b = sec("Two networks, two jobs","actor and critic", split(
"""<p class="lead">The <b>actor</b> maps what the car sees to a Gaussian over actions (page 3). The <b>critic</b> maps the state to a value (page 2). They share nothing in your config: separate weights, separate inputs, separate gradient clipping.</p>"""+
table(["","actor","critic"],[["inputs","7: e_lat, e_heading, confidence, vx, vy, ωz, steer","8: privileged, exact track errors from the oracle"],["hidden","256 → 128 → 64","128 → 64 → 32"],["output","2 means (steer, throttle) + 2 log σ","1 value"],["weights","43 330 + 2","11 521"],["runs on the car","yes","no, training only"]]),
fig("net-fig","Asymmetric actor-critic: the actor only sees what a real car could measure; the critic sees ground truth.")))

b += sec("Why a privileged critic is allowed","asymmetric actor-critic", split(
"""<p>The policy gradient needs <i>some</i> baseline; page 5 proved any state-dependent b keeps it unbiased. Nothing says the baseline must use the actor's inputs. A critic that sees the exact lateral error predicts the return better, so advantages are less noisy, so the actor learns faster.</p>
<p>The critic is thrown away after training. The deployed policy only needs the camera and the car's own sensors.</p>""",
why("not give the actor the oracle too","Then the actor would learn to rely on exact track errors that do not exist on a real car. The camera features are noisy and sometimes wrong; the actor must learn to drive with them. The DR noise on these features (page 15) makes that explicit.")))

b += sec("Width, depth, activation","the choices", split(
"""<p>Each layer computes h = act(W·x + b). Count: inputs × outputs + outputs per layer.</p>"""+
read("actor:  7·256+256 = 2 048\\n        256·128+128 = 32 896\\n        128·64+64 = 8 256\\n        64·2+2 = 130          total 43 330\\ncritic: 8·128+128 + 128·64+64 + 64·32+32 + 32+1 = 11 521")+
"""<p>Tiny by deep-learning standards; the task is low-dimensional. The cost of a step is dominated by camera rendering, not by these networks.</p>""",
widget("<label>activation <select id='act'><option>elu</option><option>relu</option><option>tanh</option></select></label>","<div id='act-c'></div>")+
"""<p><b>ELU</b> is smooth and lets small negative values through, so neurons do not "die" like ReLU units that get stuck at 0. Common choice for continuous control.</p>"""))

b += sec("Input scale matters","obs_normalization = False", split(
"""<p>A network learns fastest when its inputs are around ±1. Your actor inputs already are: e_lat is clipped to ±1, angles are in radians, speeds stay below 3 m/s, steer below 0.45 rad. That is why normalisation is off.</p>
<p>If you add an input in other units (pixels, millimetres, wheel speeds in rad/s ≈ 60) turn <code>obs_normalization</code> on: rsl_rl then keeps a running mean and std and rescales every input.</p>""",
why("the actor is bigger than the critic","An unusual choice: most configs use a critic at least as large as the actor, because the value function is often the harder one to fit. Here the critic has clean privileged inputs, so it can be small. A test worth running: swap the sizes and compare the iteration at which time-out reaches 1.")+
anchor([(AG,"actor hidden_dims [256, 128, 64], critic [128, 64, 32], activation elu, obs_normalization False, init_std 0.2"),(P+"mdp/observations.py:128","actor input: cat(features, vx, vy, wz, steer) = 7 values"),(P+"mdp/observations.py:54","critic input: privileged_track_state")])))

s10 = r'''
svg('net-fig',720,210, box(10,20,170,70,['camera → detector','e_lat, e_heading, conf'])+box(10,110,170,70,['oracle (sim only)','exact track errors'],{col:C.acc})+
 box(260,20,190,70,['actor','256 → 128 → 64'],{col:C.blue})+box(260,110,190,70,['critic','128 → 64 → 32'],{col:C.mut})+
 box(530,20,180,70,['steer, throttle','μ and σ'],{col:C.blue})+box(530,110,180,70,['V(s)','used for A only'],{col:C.mut})+
 L([[180,55],[258,55]],{arrow:true})+L([[180,145],[258,145]],{col:C.acc,arrow:true})+L([[450,55],[528,55]],{col:C.blue,arrow:true})+L([[450,145],[528,145]],{arrow:true})+
 L([[180,70],[230,70],[230,130],[258,130]],{dash:true,col:C.mut,arrow:true})+T(360,204,'the critic may also see vehicle state; the actor never sees the oracle',{size:11,col:C.mut}));
bind(['act'],v=>{ const f={elu:x=>x>0?x:Math.exp(x)-1,relu:x=>Math.max(0,x),tanh:Math.tanh}[v.act], xs=[...Array(121).keys()].map(i=>-3+i*0.05);
 chart('act-c',[{pts:xs.map(x=>[x,f(x)]),col:C.blue,label:v.act},{pts:xs.map(x=>[x,(f(x+1e-3)-f(x-1e-3))/2e-3]),col:C.acc,dash:true,label:'slope'}],{xmin:-3,xmax:3,ymin:-1.2,ymax:3,xl:'pre-activation',h:220}); });
'''
page("10-networks","10 · Networks","Actor and critic sizes, the privileged critic, activations and input scale.",b,s10)

# ================= PAGE 11 : MINI-PPO =================
b = sec("A complete PPO in this page","what runs", split(
"""<p class="lead">Below is real PPO, not an animation: rollouts, GAE with time-out bootstrap, advantage normalisation, the clipped surrogate, epochs, mini-batches, gradient clipping and Adam, all in about 150 lines of JavaScript.</p>
<p>The task is your track reduced to one dimension:</p>
<ul><li>state: lateral offset y and heading error ψ;</li><li>action: steering in [−1, 1], with heading noise every step;</li><li>reward: the centering bell of your config (std 0.25);</li><li>off-track at |y| &gt; 0.46 m (terminated), time-out at 150 steps (truncated).</li></ul>""",
"""<p>Actor: μ = w<sub>y</sub>·y + w<sub>ψ</sub>·ψ + b, with a learned log σ. A good driver has <b>negative</b> gains: steer back when off-centre or misaligned. Critic: a quadratic in (y, ψ), refitted to the GAE return targets every iteration.</p>
<p>Defaults: lr 0.02, ε 0.2, 5 epochs × 4 mini-batches, γ 0.99, λ 0.95, 2048 steps per iteration. Verified over 5 seeds: return 130 (of 150) after 5 iterations, 144 after 40, σ settles at 0.2, 2 % of samples clipped.</p>"""))

b += sec("Train it","live", split(
widget(rng("m-lr","lr ",0.001,0.1,0.001,0.02)+rng("m-clip","ε (0 = no clip) ",0,0.5,0.01,0.2)+rng("m-ep","epochs ",1,20,1,5)+rng("m-lam","λ ",0,1,0.05,0.95)+rng("m-ent","entropy coef ",0,0.1,0.005,0)+rng("m-seed","seed ",1,9,1,1)+
"<button id='m-go'>Train 60 iterations</button> <button id='m-stop'>Stop</button>","<div class='read' id='m-t'>press Train</div>")+
pred("pr-m"),
fig("m-c","Mean episode return per iteration (max 150: 150 steps × reward 1)")+fig("m-s","Policy σ per iteration")+fig("m-r","One episode of the current policy, started at y = 0.2 m, ψ = 0.15 rad. Orange: the lines.")))

b += sec("What to try","experiments", split(
table(["change","what you should see (5-seed means)"],[
["ε = 0","learns as fast, but σ collapses to 0.02: exploration is gone"],["ε = 0, epochs 20","return drops after the first iterations; one seed falls to 13"],
["lr 0.002","needs ~21 iterations instead of 5"],["epochs 1","needs ~11 iterations"],["λ = 0","plateaus near 131; 11 % of samples clipped"],["entropy 0.05","σ stays near 0.65: a noisy driver forever"]]),
key("Every PPO knob trades speed of learning against stability. The clip is what lets you buy speed (more epochs, bigger lr) without paying with collapse.")))

s11 = r'''
predict('pr-m','set ε = 0 (no clip) and train. What happens to σ?',['it stays near 0.5','it settles near 0.2 as with the clip','it collapses towards 0'],2,
 'Without the clip, 20 gradient steps per batch push σ down freely: the mean over 5 seeds ends at 0.018. With ε = 0.2 it settles near 0.2. Exploration dies, and on a harder task learning would stall.');
let run=null, hist=[], timer=null, agent=null;
function drawM(){ chart('m-c',[{pts:hist.map((h,i)=>[i,h.ret]),col:C.blue,dots:false}],{xmin:0,xmax:60,ymin:0,ymax:150,xl:'iteration',h:200});
 chart('m-s',[{pts:hist.map((h,i)=>[i,h.std]),col:C.acc}],{xmin:0,xmax:60,ymin:0,ymax:0.8,xl:'iteration',h:160});
 const tr=agent.rollout(7,true), W=720,H=170, X=k=>50+k/150*(W-70), Y=y=>H/2-y/0.6*(H/2-15);
 let s=L([[50,Y(0.46)],[W-20,Y(0.46)]],{col:C.acc,sw:2})+L([[50,Y(-0.46)],[W-20,Y(-0.46)]],{col:C.acc,sw:2})+L([[50,Y(0)],[W-20,Y(0)]],{col:C.line,dash:true});
 s+=L(tr.map((p,k)=>[X(k).toFixed(1),Y(p.y).toFixed(1)]),{col:C.blue,sw:2.5})+T(44,Y(0)+4,'0',{a:'end',size:11,col:C.mut})+T(W-20,H-2,`${tr.length-1} steps`,{a:'end',size:11,col:C.mut});
 svg('m-r',W,H,s);
 const h=hist[hist.length-1]; $('m-t').textContent=`iteration ${hist.length-1}: return ${h.ret.toFixed(1)}  episode length ${h.len.toFixed(0)}  σ ${h.std.toFixed(3)}\ngains w_y ${h.w[0].toFixed(2)}  w_ψ ${h.w[1].toFixed(2)}  b ${h.w[2].toFixed(2)}   clipped ${(100*h.clipFrac).toFixed(1)} %  KL ${h.kl.toFixed(4)}`; }
function start(){ clearTimeout(timer); const g=id=>+$(id).value;
 agent=MiniPPO.create({lr:g('m-lr'),clip:g('m-clip'),epochs:g('m-ep'),minibatches:4,lam:g('m-lam'),gamma:0.99,ent:g('m-ent'),std0:0.5,steps:2048,seed:g('m-seed')});
 hist=[]; const tick=()=>{ hist.push(agent.iterate()); drawM(); if(hist.length<60) timer=setTimeout(tick,30); }; tick(); }
['m-lr','m-clip','m-ep','m-lam','m-ent','m-seed'].forEach(id=>{ const f=()=>{ $(id+'-o').textContent=$(id).value; }; $(id).addEventListener('input',f); f(); });
$('m-go').onclick=start; $('m-stop').onclick=()=>clearTimeout(timer);
start();
'''
page("11-mini-ppo","11 · Live mini-PPO","A complete PPO, running in this page, on a one-dimensional lane-keeping car.",b,'</script><script src="assets/minippo.js"></script><script>'+s11)

# ================= PAGE 12 : READ =================
b = sec("Reading a run","method", split(
"""<p class="lead">TensorBoard shows about twenty curves. Read them in a fixed order, from "is the task solved" down to "is the optimiser healthy":</p>
<ol><li><b>Outcome</b>: Train/mean_episode_length, Episode_Termination/*. Is the car surviving, and why do episodes end?</li>
<li><b>Objective</b>: Train/mean_reward, Episode_Reward/*. Which terms earn and which cost?</li>
<li><b>Policy</b>: Policy/mean_std, Loss/entropy. Is it still exploring, or certain?</li>
<li><b>Optimiser</b>: Loss/learning_rate, Loss/value, Loss/surrogate. Is the update well-behaved?</li></ol>""",
"""<p>Your run <code>2026-11-25_01-11-15_wheel-limit_vision-memory_center-heading</code> (centering 3.5, heading 0.5, no progress term) is loaded below. Note the unit: <code>Episode_Reward/x</code> is the episode sum of term x divided by the episode length limit (40 s), so it is a <b>per-second</b> rate. Centering ends at 3.49 of a possible 3.5.</p>"""+
read("phase 1    0 – ~55   learn not to crash: off_track ≈ 1, episodes grow 43 → 720 steps\\nphase 2  ~55 – 71    survive: off_track falls, time_out reaches 1 at iteration 71\\nphase 3   71 – 238   refine: σ peak 0.28 → 0.019, value loss → 8e-5, reward → 151")))

b += sec("Explore the run","interactive", split(
widget("<label>curve <select id='tag'></select></label><label>compare with <select id='tag2'><option value=''>(none)</option></select></label>","<div id='run-c'></div><div class='read' id='run-t'></div>")+pred("pr-run"),
"<div id='tag-help'></div>"))

b += sec("Every tag","reference", table(["tag","meaning","healthy","alarm"],[
["Train/mean_reward","mean episode return (sum of reward × dt)","rises, then flat near the bound","flat from the start: reward too sparse or too small"],
["Train/mean_episode_length","steps per episode (max 1200)","rises to 1200","stuck low: terminations dominate"],
["Episode_Termination/off_track","fraction of ended episodes that hit a line","falls to 0","stays high: task too hard or observations broken"],
["Episode_Termination/time_out","fraction ending at 40 s","rises to 1","0 while reward rises: the reward is earned by short episodes"],
["Episode_Termination/rollover","fraction flipped","0","&gt; 0: speed or steering too aggressive (page 13)"],
["Episode_Reward/&lt;term&gt;","per-second contribution of each term","main terms near weight × 1","a penalty dominating: weights mis-scaled"],
["Policy/mean_std","σ averaged over actions","slow decrease","collapse in a few iterations, or growth"],
["Loss/entropy","Σ ½ ln(2πe σ²)","follows σ","—"],
["Loss/learning_rate","current lr of the KL servo","moves inside (1e-5, 1e-2)","pinned at 1e-5: every step overshoots the KL"],
["Loss/value","critic regression loss","falls by orders of magnitude","grows: critic cannot follow, rescale rewards"],
["Loss/surrogate","clipped policy loss","small, around 0, noisy","large and drifting: check advantages"]]))

s12 = r'''
const help={'Train/mean_reward':'Sum of all weighted terms over an episode. Upper bound here: (3.5 + 0.5) × 40 s = 160. The run ends at 151: the remaining 9 are the penalties and small centering errors.',
 'Train/mean_episode_length':'In steps (30 per second). 1200 = the full 40 s. It reaches 1200 at iteration 71 and stays.',
 'Episode_Termination/off_track':'Fraction of the episodes that ended in this iteration because a wheel reached the line. Near 1 early: every episode ends by crashing.',
 'Episode_Termination/time_out':'Fraction ending at 40 s. The mirror image of off_track here, because rollover and lap_completed never fire.',
 'Episode_Termination/lap_completed':'Always 0: its detector lived in a reward term that was removed, so it never fires.',
 'Episode_Termination/rollover':'Always 0 at 3 m/s on this track.',
 'Episode_Reward/centering':'Per-second rate, weight 3.5 in this run. 3.49 at the end: the car is almost exactly centred.',
 'Episode_Reward/heading':'cos(heading error) × 0.5 per second. 0.4997: aligned with the track.',
 'Episode_Reward/slow_speed':'Penalty below 1.5 m/s. Around −0.48 at iteration 50: the car first learned to survive by crawling, then sped up (−0.009 at the end).',
 'Episode_Reward/boundary':'Practically 0 all run long: it only acts in a 6 cm band before the line (page 14).',
 'Episode_Reward/steering_smoothness':'Penalty on knuckle angular velocity. It grows (more negative) while the car learns to steer actively, then eases.',
 'Episode_Reward/steering_rate':'Penalty on action changes. Small throughout.',
 'Policy/mean_std':'σ starts at the init_std 0.2, rises to 0.28 while the policy searches, then shrinks to 0.019 once the task is solved.',
 'Loss/entropy':'Follows σ: −0.37 at σ 0.2, −5.4 at σ 0.016 (page 8).',
 'Loss/learning_rate':'The KL servo of page 7. Up to the 1e-2 ceiling while far from good, down to 7.6e-5 at the end as σ shrinks.',
 'Loss/value':'Peaks at 7.1 when episodes suddenly get long (returns jump), then falls to 8e-5: the critic predicts the return almost exactly.',
 'Loss/surrogate':'Small and noisy around 0: normal. Its value is not a progress measure.'};
const tags=Object.keys(RUN).sort(); $('tag').innerHTML=tags.map(t=>`<option${t=='Train/mean_reward'?' selected':''}>${t}</option>`).join(''); $('tag2').innerHTML+=tags.map(t=>`<option>${t}</option>`).join('');
predict('pr-run','which curve tells you first that the task is solved?',['Train/mean_reward','Episode_Termination/time_out','Loss/value'],1,
 'time_out jumps to 1 at iteration 71: from then on no episode ends by a crash. The reward keeps creeping up for another 160 iterations, so it is a poor "done" signal; the value loss lags behind the policy.');
bind(['tag','tag2'],v=>{ const s=[{pts:RUN[v.tag],col:C.blue,label:v.tag}];
 if(v.tag2){ const a=RUN[v.tag].map(p=>p[1]), b=RUN[v.tag2].map(p=>p[1]), sa=Math.max(...a)-Math.min(...a)||1, sb=Math.max(...b)-Math.min(...b)||1, ma=Math.min(...a), mb=Math.min(...b);
  s.push({pts:RUN[v.tag2].map(p=>[p[0],ma+(p[1]-mb)/sb*sa]),col:C.acc,dash:true,label:v.tag2+' (rescaled)'}); }
 chart('run-c',s,{xl:'iteration',h:260,hover:true,log:v.tag=='Loss/learning_rate'||v.tag=='Loss/value',vlines:[{x:71,label:'solved',col:C.good}]});
 const a=RUN[v.tag].map(p=>p[1]); $('run-t').textContent=`${v.tag}: first ${fmt(a[0])}   min ${fmt(Math.min(...a))}   max ${fmt(Math.max(...a))}   last ${fmt(a[a.length-1])}   (${a.length} iterations)`;
 $('tag-help').innerHTML=`<div class="why"><b>${v.tag}</b><br>${help[v.tag]||''}</div>`; });
'''
page("12-read","12 · Reading the data","Every TensorBoard curve, in reading order, on your real run.",b,s12,data=True)

# ================= PAGE 13 : TUNE =================
b = sec("A method, not a list of tricks","how to tune", split(
"""<p class="lead">Tuning by feel wastes days. A short protocol:</p>
<ol><li><b>Fix the measure first.</b> Pick the curve that defines success (iteration at which time_out reaches 1, final lap time on unseen tracks) before changing anything.</li>
<li><b>Diagnose before you change.</b> Read the run in the order of page 12; name the symptom.</li>
<li><b>Change one thing.</b> Two changes at once cannot be told apart.</li>
<li><b>Use at least 2–3 seeds.</b> In the mini-PPO a single seed can look broken or brilliant by chance.</li>
<li><b>Change environment before algorithm.</b> Rewards, observations and terminations matter far more than PPO knobs, which are usually fine at their defaults.</li></ol>""",
key("Most failures are in the MDP (reward, observation, termination), not in PPO. Touch the algorithm last.")))

b += sec("Symptom → cause → fix","diagnosis table", table(["symptom (curves)","likely cause","try"],[
["reward flat, σ grows, episodes short","no useful signal: the reward does not distinguish better from worse early on","denser core reward (centering); check observation sign conventions"],
["σ collapses in a few iterations, reward stalls","exploration lost too early","entropy_coef ↑ (0.008 → 0.01–0.02), init_std ↑, desired_kl ↓"],
["learning_rate pinned at 1e-5","every update overshoots the KL","fewer epochs, larger batch, check reward scale"],
["learning_rate pinned at 1e-2, slow progress","updates too timid","more epochs, desired_kl ↑ (0.01 → 0.02)"],
["Loss/value grows or stays high","returns too large or changing too fast for the critic","rescale rewards, turn off value clipping, bigger critic"],
["time_out = 1 but reward low, slow_speed negative","the car survives by crawling","raise progress / slow_speed weights, or min_speed"],
["steering oscillates (steering_rate large)","high gain policy, or latency","steering_rate weight, action delay in DR, lower max_steer_rate"],
["perfect on the training track, fails on another","memorised one track","random start point, random tracks, DR (page 15)"],
["rollover &gt; 0","physics limit: pitch-up above ~3.4 m/s","max_speed 3.0 (measured with test_top_speed.py)"]]))

b += sec("Break it: A/B test","interactive", split(
"""<p>Two mini-PPO configurations, 3 seeds each, same seeds for both. The thick line is the mean, the thin ones the seeds. Change one knob in B and look at the gap, and at the seed spread.</p>"""+
widget("<b>B differs from the default in:</b><label>knob <select id='ab-k'><option value='clip'>ε</option><option value='lr'>lr</option><option value='epochs'>epochs</option><option value='lam'>λ</option><option value='ent'>entropy coef</option></select></label>"+rng("ab-v","value ",0,1,0.01,0.05)+"<button id='ab-go'>Run A vs B</button>","<div class='read' id='ab-t'></div>"),
fig("ab-c","Return per iteration. Blue: A (default). Orange: B.")))

b += sec("Ablations measured","mini-PPO, 5 seeds, 60 iterations", table(["config","iterations to return 130","final return","final σ","mean KL per update"],[
["default (lr .02, ε .2, 5 ep, λ .95)","5","144.1","0.205","0.0055"],["no clip","2–6","143.0","0.018","2.55"],["no clip, 20 epochs","1–4 then decline","100.4 (one seed 13)","0.018","12.0"],
["20 epochs","5","144.1","0.288","0.0056"],["1 epoch","8–14","142.4","0.185","0.0042"],["lr 0.002","17–23","139.8","0.233","0.0038"],["lr 0.1","5–6","144.1","0.269","0.0072"],
["λ 0","6–7","131.4","0.193","0.016"],["λ 1","5–6","144.0","0.193","0.0049"],["ε 0.05","10–15","143.3","0.430","0.0007"],["ε 0.5","3–4","143.8","0.035","0.044"],["entropy 0.05","5–6","143.7","0.649","0.0056"]]))

s13 = r'''
const base={lr:0.02,clip:0.2,epochs:5,minibatches:4,lam:0.95,gamma:0.99,ent:0,std0:0.5,steps:2048};
const lim={clip:[0,0.5,0.01,0.05],lr:[0.001,0.1,0.001,0.002],epochs:[1,20,1,1],lam:[0,1,0.05,0],ent:[0,0.1,0.005,0.05]};
function setK(){ const [a,b,s,d]=lim[$('ab-k').value], e=$('ab-v'); e.min=a; e.max=b; e.step=s; e.value=d; $('ab-v-o').textContent=d; }
$('ab-k').onchange=setK; $('ab-v').oninput=()=>$('ab-v-o').textContent=$('ab-v').value; setK();
function runAB(){ const k=$('ab-k').value, v=+$('ab-v').value, N=40, curves={A:[],B:[]};
 for(const [name,o] of [['A',base],['B',{...base,[k]:v}]]) for(let sd=1;sd<=3;sd++){ const a=MiniPPO.create({...o,seed:sd}); const c=[]; for(let i=0;i<N;i++) c.push([i,a.iterate().ret]); curves[name].push(c); }
 const mean=cs=>cs[0].map((_,i)=>[i,cs.reduce((s,c)=>s+c[i][1],0)/cs.length]);
 const ser=[...curves.A.map(c=>({pts:c,col:'#a5c8ee'})),...curves.B.map(c=>({pts:c,col:'#f5b28c'})),{pts:mean(curves.A),col:C.blue,label:'A default'},{pts:mean(curves.B),col:C.acc,label:`B ${k} = ${v}`}];
 chart('ab-c',ser,{xmin:0,xmax:N-1,ymin:0,ymax:150,xl:'iteration',h:240});
 const fin=cs=>cs.map(c=>c.slice(-10).reduce((s,p)=>s+p[1],0)/10);
 const fa=fin(curves.A), fb=fin(curves.B), m=a=>a.reduce((s,x)=>s+x,0)/a.length;
 $('ab-t').textContent=`final return (last 10 iterations)\nA: ${fa.map(x=>x.toFixed(1)).join(' / ')}   mean ${m(fa).toFixed(1)}\nB: ${fb.map(x=>x.toFixed(1)).join(' / ')}   mean ${m(fb).toFixed(1)}`; }
$('ab-go').onclick=runAB; runAB();
'''
page("13-tune","13 · Tuning","A protocol, a symptom table, and measured ablations you can rerun.",b,'</script><script src="assets/minippo.js"></script><script>'+s13)

# ================= PAGE 14 : REWARDS =================
b = sec("The reward is the task","the problem", split(
"""<p class="lead">PPO optimises exactly what the reward says, not what you meant. Every gap between the two will be found and used. Designing the reward is the main design act in RL.</p>
<p>Your current terms, per step, each multiplied by its weight and by dt = 1/30:</p>"""+
table(["term","formula","weight"],[["centering","exp(−e²/(2·0.25²))","1.0"],["progress","velocity along the track tangent (m/s)","2.0"],["heading","cos(heading error)","0.5"],["slow_speed","max(0, 1.5 − v)","−1.0"],["boundary","max(0, wheel extent − 0.50)²","−2.0"],["steering_smoothness","Σ knuckle angular velocity²","−0.15"],["steering_rate","(Δ steer action)²","−0.1"]]),
"""<p>Three families:</p><ul><li><b>Core</b>: what success means (progress, centering).</li><li><b>Shaping</b>: hints that make the core easier to learn (heading).</li><li><b>Regularisers</b>: costs on behaviour you do not want (smoothness, rate, slow speed).</li></ul>
<p>And one hidden term: every <b>termination</b> removes all future reward, a penalty worth up to the whole remaining return (page 1).</p>"""))

b += sec("Break it: the reward across the track","interactive", split(
"""<p>Per-step reward (before × dt) as a function of the lateral offset, for a straight car at 2.5 m/s and aligned. The orange line is the termination: a wheel reaches the line at |e| = 0.42 m (0.56 − 0.14 m wheel offset).</p>"""+pred("pr-rw"),
widget(rng("w-c","centering weight ",0,4,0.1,1)+rng("w-s","centering std ",0.05,0.6,0.01,0.25)+rng("w-b","boundary weight ",0,50,0.5,2)+rng("w-m","boundary margin ",0.2,0.56,0.01,0.5),"<div id='rw-c'></div><div class='read' id='rw-t'></div>")))

b += sec("The boundary case","a penalty that never speaks", split(
"""<p>The boundary penalty starts when the outer wheel is within the margin (0.50 m from the centre) and the episode ends at 0.56 m. It only exists in a <b>6 cm</b> band, and at its maximum it is (0.06)² × 2 = −0.0072 per step. Centering at that point still gives +0.24.</p>
<p>Your logged run confirms it: <code>Episode_Reward/boundary</code> never got below −0.00025. The term is effectively off. What actually keeps the car away from the lines is the termination, whose cost is the lost future, and the centering bell.</p>""",
why("fix it or drop it","A safety penalty should start early enough to steer the policy before it fails: e.g. margin 0.35 m, so it covers the last 21 cm with a gradient. Or remove it and let termination + centering do the job, which the logged run shows already works. Keeping a term that never acts only adds a knob to worry about.")))

b += sec("Shaping without changing the task","potential-based shaping", split(
"""<p>Shaping rewards can change the optimal policy by accident. There is one family that provably cannot: <b>potential-based shaping</b>. Pick any function Φ(s) and add</p>"""+
eq("F(s, s′) = γ·Φ(s′) − Φ(s)")+
"""<p>Over an episode the added terms telescope:</p>"""+eq("Σ<sub>t</sub> γ<sup>t</sup>F<sub>t</sub> = γ<sup>T</sup>Φ(s<sub>T</sub>) − Φ(s<sub>0</sub>)")+
"""<p>They only depend on the start and end states, not on the path in between, so every policy's return shifts by the same amount from a given start: the ranking of policies, and the optimum, are unchanged (Ng, Harada, Russell 1999).</p>""",
"""<p>Example: Φ = distance travelled along the centreline. Then F ≈ progress per step, a dense signal for "go forward" that cannot create a new optimum. Your <code>progress</code> term (velocity along the tangent) is close to this in spirit.</p>
<p><code>centering</code> and <code>heading</code> are <b>not</b> potential-based: they define what good driving is (stay centred) and do change the optimum. That is intended: an F1 racing line cuts corners, and a centering reward forbids it.</p>"""))

b += sec("Reward hacking","what the policy will find", table(["reward","exploit","seen here?","guard"],[
["survival / centering only","stand still in the middle","yes: slow_speed ≈ −0.48 at iteration 50 in the logged run","progress term, slow_speed penalty"],
["progress = speed along tangent","drive in circles on a wide track","no (narrow track, termination)","tangent projection, off-track termination"],
["lap bonus","cross the start line back and forth","the lap term was removed","count only forward crossings with progress"],
["penalty on steering","drive straight off the track","no (termination costs more)","keep penalties small vs the core"],
["timeout = failure (no bootstrap)","rush or give up near 40 s","no: rsl_rl bootstraps time-outs","time_out=True in the termination term"]])+
anchor([(P+"mdp/rewards.py:42","centering bell"),(P+"mdp/rewards.py:80","boundary_penalty with wheel_lateral_extent"),(P+"mdp/terminations.py","off_track at wheel extent ≥ 0.56 m"),(ENV+":239","RewardsCfg weights")]))

s14 = r'''
predict('pr-rw','with the current weights, how much does the boundary term change the reward curve?',['a deep valley near the lines','a small dip','nothing visible'],2,
 'It only acts between |e| = 0.36 and 0.42 m (wheel extent 0.50 to 0.56) and peaks at −0.0072. On a curve whose scale is ~6 per step, that is invisible. Raise its weight to 50 or move the margin to 0.35 to see it.');
bind(['w-c','w-s','w-b','w-m'],v=>{ const ys=[...Array(85).keys()].map(i=>-0.42+i*0.01), v0=2.5;
 const f=e=>{ const c=v.w_c*Math.exp(-e*e/(2*v.w_s*v.w_s)), ext=Math.abs(e)+0.14, b=-v.w_b*Math.max(0,ext-v.w_m)**2; return {c,b,t:c+b+2*v0+0.5}; };
 chart('rw-c',[{pts:ys.map(e=>[e,f(e).t]),col:C.blue,label:'total per step'},{pts:ys.map(e=>[e,f(e).c]),col:C.good,dash:true,label:'centering'},{pts:ys.map(e=>[e,f(e).b]),col:C.acc,label:'boundary'}],
  {xmin:-0.42,xmax:0.42,xl:'lateral offset e (m)',h:250,vlines:[{x:-0.42,label:'line',col:C.acc},{x:0.42,label:'line',col:C.acc}]});
 const e0=0.42-0.001, band=Math.max(0,0.56-v.w_m);
 $('rw-t').textContent=`boundary active over the last ${(100*band).toFixed(0)} cm before the line; worst ${(f(e0).b).toFixed(4)} per step\ncentering at the line ${f(e0).c.toFixed(3)}   progress (2 × 2.5 m/s) 5.0 and heading 0.5 are constant here`; });
'''
s14 = s14.replace("v.w_c","v['w-c']").replace("v.w_s","v['w-s']").replace("v.w_b","v['w-b']").replace("v.w_m","v['w-m']")
page("14-rewards","14 · Reward design","Core, shaping and regularisers; the boundary case; potential shaping; hacking.",b,s14)

# ================= PAGE 15 : BUILD =================
b = sec("Designing a policy from scratch","the method", (
"""<p class="lead">Everything in this course, as the order in which you make decisions for a new robot task.</p>"""+
table(["step","decide","in this project"],[
["1 task","what success is, measured how","finish laps without touching a line, fast; metric: laps done, lap time on unseen tracks"],
["2 actor inputs","only what the real robot can sense, scaled near ±1","camera → detector (3) + vx, vy, ωz, steer"],
["3 critic inputs","anything the simulator knows","oracle track errors (privileged)"],
["4 actions","physical meaning, limits, actuator model","steer ±0.45 rad, speed 0–3 m/s, EMA + slew + latency"],
["5 rate","control frequency vs reaction needed","30 Hz: 7 steps to full lock"],
["6 terminations","true failures only; time limit as truncation","off_track, rollover; time_out 40 s"],
["7 reward","dense core + small regularisers; check scale","centering, progress, heading; penalties ≤ core/10"],
["8 randomisation","everything that will differ in reality","see below"],
["9 algorithm","PPO defaults first","this config"],
["10 evaluate, then tune","held-out tracks, several seeds; one change at a time","pages 12–13"]])))

b += sec("Domain randomisation","from one simulator to many", split(
"""<p>A policy trained in one exact world learns that world's details: one track, one grip, one light, zero delay. Randomising them during training forces it to learn what is common to all, which is what transfers.</p>"""+
table(["what","range (now in env_cfg.py)","models"],[
["start point","anywhere on the lap, ±0.2 m, ±9°","no memorised corner sequence"],["wheel friction","static 1.6–2.6, dynamic 1.3–2.1","tyres, dust"],
["chassis mass","× 0.85–1.15","battery, payload"],["lighting","dome 350–900, sun 500–1500, every 5–15 s","time of day, clouds"],
["detector noise","Gaussian σ 0.02 on the actor features","blur, worn paint, glare"],["action latency","0–2 control steps (0–67 ms)","camera pipeline, servo delay"]]),
why("the critic gets no noise","Its inputs stay exact. Noise belongs to what the deployed policy will face; the critic is never deployed, and a clean critic gives cleaner advantages.")+
why("randomise ranges, not single values","The policy must work for every value in the range, so ranges should cover reality with some margin, but not so wide that the task becomes impossible. Start moderate; widen if real-world tests fail.")+
anchor([(ENV+":175","EventCfg: reset_pose, wheel_friction, chassis_mass, lighting"),(P+"mdp/actions.py","max_delay_steps = 2, per-env delay sampled at reset"),(P+"mdp/events.py","CarEvents.randomize_lighting")])))

b += sec("Evaluate like you mean it","held-out tests", split(
"""<ul><li><b>Unseen tracks.</b> Generate f1 tracks with seeds never used in training (<code>scripts/preview_tracks.py</code>, <code>test_single_lap.py --track_type f1</code>).</li>
<li><b>Deterministic actions.</b> Evaluate the mean μ, not samples: that is what the car will run.</li>
<li><b>Several seeds of training.</b> Report the spread, not the best run.</li>
<li><b>Stress tests.</b> Lowest friction, longest latency, darkest light of the DR ranges, one at a time: find the weak axis.</li></ul>""",
key("A policy is only as good as the hardest test it passed. Training reward measures fit, not skill.")))

b += sec("Cheat sheet","every parameter", table(["parameter","yours","page","raise it when","lower it when"],[
["gamma","0.99","1","rewards come late (long-horizon goals)","only short-term matters; learning is noisy"],
["lam","0.95","6","critic is poor early","advantages are too noisy"],
["clip_param ε","0.2","8","learning is too slow and KL tiny","σ collapses or returns fall after rising"],
["desired_kl","0.01","7","updates are timid (lr at 1e-2)","instability, lr pinned at 1e-5"],
["learning_rate","5e-4 (start)","7","— (adaptive)","—"],
["num_learning_epochs","5","9","data is expensive","KL overshoots"],
["num_mini_batches","4","9","batch is large","mini-batch &lt; ~512 samples"],
["num_steps_per_env","64","9","GAE needs longer real horizons","iterations are too slow"],
["entropy_coef","0.008","8","σ collapses early","the policy stays noisy when solved"],
["init_std","0.2","3","no exploration at the start","actions clip at ±1 too often"],
["value_loss_coef","1.0","2","critic lags (shared networks)","critic dominates (shared networks)"],
["max_grad_norm","1.0","9","—","rare huge updates"],
["actor / critic sizes","256-128-64 / 128-64-32","10","underfitting","overfitting, slow"],
["reward weights","see page 14","14","a term should matter more","a term dominates"],
["max_speed","3.0 m/s","—","after fixing the pitch-up","rollover &gt; 0"]]))

b += sec("The whole course in one paragraph","synthesis", key(
"""An RL task is an MDP (0); the policy maximises the discounted return (1), estimated with a learned value V (2). The policy is a Gaussian (3) improved by the policy gradient (4), made usable by a baseline that turns rewards into advantages (5), estimated with GAE (6). PPO reuses each batch for many steps by weighting samples with probability ratios (7) and clipping them so the policy stays in a trust region (8), run by rsl_rl as epochs of mini-batches with a KL-driven learning rate (9) on two small networks with a privileged critic (10). You can watch it work (11), read its curves (12), tune it by protocol (13), and design the reward (14) and the whole system (15)."""))

s15 = ""
page("15-build","15 · Build your own + synthesis","The design method, domain randomisation, evaluation, and a cheat sheet of every parameter.",b,s15)
