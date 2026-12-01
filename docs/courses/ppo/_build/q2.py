from lib2 import *
PPO="rsl_rl/algorithms/ppo.py"
AG=P+"config/f1_car/agents/rsl_rl_ppo_cfg.py"

# ================= PAGE 5 : BASELINE =================
b = sec("Every action gets pushed the same way","the problem", split(
"""<p class="lead">In the toy problem of page 4 every reward is negative: R = −(a − a*)² ≤ 0. So REINFORCE <i>lowers</i> the probability of every action it samples, the good ones too. Only the amounts differ.</p>
<p>The update still points the right way <b>on average</b>, but each single estimate is dominated by "everything was bad". That is where the 50 % wrong-sign steps at batch size 1 come from.</p>
<p>The fix is to judge each action against what was <b>expected</b>, not against zero.</p>""",
read("μ = 0.6, a* = 0.1, σ = 0.2      expected reward E[R] = −0.29\\n  sample a = 0.45   R = −0.12   R − E[R] = +0.17   → make more likely\\n  sample a = 0.80   R = −0.49   R − E[R] = −0.20   → make less likely\\nwithout a baseline both get 'make less likely'")))

b += sec("Subtracting a baseline is free","derivation", split(
"""<p>Replace R by R − b, where b does not depend on the action. The gradient estimate becomes (R − b)·∇log π(a). Its average changes by:</p>"""+
eq("E[ b·∇log π(a) ] = b · ∫ π(a)·∇log π(a) da\\n                 = b · ∫ ∇π(a) da          (log-derivative trick, page 4)\\n                 = b · ∇ ∫ π(a) da\\n                 = b · ∇ 1 = 0")+
"""<p>Probabilities always sum to 1, so their gradient sums to 0. Any b that does not depend on a leaves the average gradient <b>unchanged</b>: no bias.</p>
<p>It does change the <b>variance</b>. The best constant is close to the average reward: then R − b is small, positive for better-than-usual actions, negative for worse ones.</p>""",
fig("bl-fig","Same three samples, judged against 0 (left) and against the expected reward (right). Only the right one tells good from bad.")+
why("b must not depend on a","If b used the action, the integral above would not factor out b and the proof breaks: the gradient would be biased. b may depend on the <b>state</b> though, which is exactly what V(s) does.")))

b += sec("Break it: measure the variance","interactive", split(
"""<p>The same toy, frozen at μ = 0.6. Each click draws 2000 gradient estimates with the chosen batch size and baseline, and plots their spread. The true gradient is −1.0.</p>"""+pred("pr-bl")+
"<p class='small'>Verified with 200 000 draws, batch 1: no baseline sd 2.36 and 50 % wrong sign; b = E[R] sd 1.54 and 7.6 %; b = −1.0 sd 3.49 and 49 %, worse than no baseline. Batch 8 without baseline: sd 0.84, 6.6 %.</p>",
widget("<label>baseline <select id='blm'><option value='0'>none (b = 0)</option><option value='1'>b = E[R] = −0.29</option><option value='2'>b = −1.0 (bad guess)</option></select></label>"+rng("blb","batch size ",1,64,1,1),
"<div id='bl-h'></div><div class='read' id='bl-t'></div>"))+
key("A baseline never biases the gradient and can cut its noise a lot. A bad baseline (far from the average reward) helps less, and can even hurt."))

b += sec("From baseline to advantage","the key quantity", split(
"""<p>In a real episode the expected future reward depends on where the car is. The natural state-dependent baseline is the value V(s) from page 2:</p>"""+
eq("A(s<sub>t</sub>, a<sub>t</sub>) = G<sub>t</sub> − V(s<sub>t</sub>)        estimated advantage\\n          ≈ Q(s<sub>t</sub>,a<sub>t</sub>) − V(s<sub>t</sub>)")+
"""<p>Read it as a question to the critic: <b>did this action do better than the policy usually does from here?</b></p>
<ul><li>A &gt; 0: better than usual, make it more likely.</li><li>A &lt; 0: worse than usual, make it less likely.</li><li>A ≈ 0: as expected, leave it.</li></ul>""",
eq("policy gradient = E[ A(s,a) · ∇log π(a|s) ]")+
"""<p>A position near the line has a low V. A correcting steer there gets a positive advantage even if its reward is small, because it did better than the low expectation. Raw rewards cannot express that.</p>"""+
why("the critic matters so much","The advantage is only as good as V. A wrong critic gives wrong signs to many actions. This is why a privileged critic (page 2) and a well-fitted value loss pay off directly in actor learning speed.")))

b += sec("Normalising the advantages","rsl_rl detail", split(
"""<p>After computing all advantages of one batch, rsl_rl rescales them to mean 0 and standard deviation 1:</p>"""+
eq("A ← (A − mean(A)) / (std(A) + 1e-8)")+
"""<p>Two effects:</p><ul><li><b>Scale-free.</b> Multiply every reward by 10 and the update is the same. The learning rate keeps one meaning whatever your reward weights are.</li>
<li><b>Half up, half down.</b> About half the samples are pushed up and half down in every batch, a batch-level baseline on top of V.</li></ul>""",
anchor([(PPO+":188","advantages = returns − values"),(PPO+":190","normalised over the whole batch (normalize_advantage_per_mini_batch = False)"),(AG,"no override: the default batch-level normalisation is used")])+
deep("the optimal constant baseline","<p>Minimising the variance of (R − b)·g with g = ∇log π gives b* = E[R·g²] / E[g²], a reward average weighted by how strongly each sample pushes the gradient. In practice E[R] (or V(s)) is close enough and much simpler to learn.</p>")))

s5 = r'''
svg('bl-fig',720,170,(()=>{ let s=''; const pts=[[0.45,-0.12],[0.80,-0.49],[0.6,-0.29]], cols=[C.good,C.acc,C.mut];
 [[0,'judged against 0'],[370,'judged against E[R] = −0.29']].forEach(([ox,t],j)=>{ s+=T(ox+175,16,t,{b:true});
  pts.forEach(([a,r],i)=>{ const adv=j? r+0.29 : r, x=ox+60+i*105, h=adv*180; s+=`<rect x="${x}" y="${h<0?90:90-h}" width="50" height="${Math.abs(h)||1}" fill="${cols[i]}" opacity=".8"/>`+T(x+25,160,`a=${a}`,{size:11,col:C.mut})+T(x+25,h<0?90-h+14:90-h-5,(adv>0?'+':'')+adv.toFixed(2),{size:11}); });
  s+=L([[ox+40,90],[ox+360,90]],{col:C.fg,sw:1}); }); return s; })());
predict('pr-bl','batch size 1, which baseline gives the fewest wrong-sign gradient estimates?',['none','b = E[R]','b = −1.0'],1,
 'b = E[R] centres the reward: 7.6 % wrong sign instead of 50 %. b = −1.0 is a constant too, so the average is still right, but it is far from the typical reward: the spread grows from 2.36 to 3.49, worse than no baseline at all.');
const astar=0.1, mu0=0.6, sg=0.2;
bind(['blm','blb'],v=>{ const b=[0,-0.29,-1.0][+v.blm], est=[];
 for(let k=0;k<2000;k++){ let g=0; for(let j=0;j<v.blb;j++){ const a=mu0+sg*randn(); g+=(-((a-astar)**2)-b)*(a-mu0)/(sg*sg);} est.push(g/v.blb); }
 const lo=-8,hi=6,nb=28,h=Array(nb).fill(0); est.forEach(g=>{ const i=Math.floor((Math.max(lo,Math.min(hi-1e-9,g))-lo)/(hi-lo)*nb); h[i]++; });
 bars('bl-h',h,{labels:h.map((_,i)=>i%4==0?(lo+i*(hi-lo)/nb).toFixed(0):''),cols:h.map((_,i)=>lo+(i+.5)*(hi-lo)/nb>0?C.acc:C.blue),xl:'gradient estimate (true value −1.0)',fmtv:()=>'',h:200});
 const m=est.reduce((a,b)=>a+b,0)/est.length, sd=Math.sqrt(est.reduce((a,b)=>a+(b-m)**2,0)/est.length), wr=est.filter(g=>g>0).length/est.length;
 $('bl-t').textContent=`mean ${m.toFixed(2)} (true −1.00)   sd ${sd.toFixed(2)}   wrong sign (orange) ${(100*wr).toFixed(1)} %`; });
'''
page("05-baseline","5 · Baseline and advantage","Judge each action against what was expected: unbiased, and far less noisy.",b,s5)

# ================= PAGE 6 : GAE =================
b = sec("Two estimates, two flaws","the problem", split(
"""<p class="lead">Page 5 needs A = G − V. Page 2 gave two ways to estimate how good an outcome was:</p>"""+
table(["","Monte Carlo: G<sub>t</sub> − V(s<sub>t</sub>)","one-step TD: δ<sub>t</sub>"],[
["uses","all real rewards to the end","one real reward + V(s<sub>t+1</sub>)"],["bias","none","as wrong as V is"],["variance","high: hundreds of random rewards","low: one random reward"],["needs","the episode end (up to 1200 steps)","one step"]])+
"""<p>Your rollouts are only <b>64 steps</b> per env per iteration, and episodes last up to 1200. Pure Monte Carlo is not even available. We need something in between, with a dial.</p>""",
read("rollout per iteration:   64 envs × 64 steps = 4096 samples\\nepisode length:          up to 1200 steps (40 s)\\n→ most rollouts end mid-episode: the rest of the return must come from V")))

b += sec("n-step advantages","derivation", split(
"""<p>Trust n real rewards, then hand over to the critic:</p>"""+
eq("A<sup>(n)</sup><sub>t</sub> = r<sub>t</sub> + γr<sub>t+1</sub> + … + γ<sup>n−1</sup>r<sub>t+n−1</sub> + γ<sup>n</sup>V(s<sub>t+n</sub>) − V(s<sub>t</sub>)")+
"""<p>Write each reward with its TD error, r<sub>k</sub> = δ<sub>k</sub> − γV(s<sub>k+1</sub>) + V(s<sub>k</sub>). The V terms cancel in pairs (a telescoping sum):</p>"""+
eq("A<sup>(n)</sup><sub>t</sub> = δ<sub>t</sub> + γδ<sub>t+1</sub> + … + γ<sup>n−1</sup>δ<sub>t+n−1</sub>")+
"<p>n = 1 is TD, n = ∞ is Monte Carlo. Small n: low variance, more bias. Large n: the opposite.</p>",
"""<p><b>GAE</b> does not pick one n. It averages all of them with geometrically decaying weights (1 − λ)λ<sup>n−1</sup>:</p>"""+
eq("A<sup>GAE</sup><sub>t</sub> = (1−λ) Σ<sub>n≥1</sub> λ<sup>n−1</sup> A<sup>(n)</sup><sub>t</sub>\\n         = Σ<sub>k≥0</sub> (γλ)<sup>k</sup> δ<sub>t+k</sub>")+
"""<p>The second line follows by plugging in the δ form and summing the geometric series. One dial, λ:</p>
<ul><li>λ = 0: A = δ<sub>t</sub>, pure TD.</li><li>λ = 1: A = Σ γ<sup>k</sup>δ<sub>t+k</sub> = G<sub>t</sub> − V(s<sub>t</sub>), pure Monte Carlo.</li></ul>"""))

b += sec("Break it: how far does the credit reach?","interactive", split(
"""<p>The weight GAE puts on the TD error k steps ahead is (γλ)<sup>k</sup>. Move λ and watch how far into the future an action is still held responsible.</p>"""+pred("pr-gae")+
"<p class='small'>Your config: γ = 0.99, λ = 0.95, so γλ = 0.9405. Effective horizon 1/(1 − γλ) = 16.8 steps = 0.56 s. Half of the total weight sits in the first 11.3 steps.</p>",
widget(rng("gl","λ ",0,1,0.01,0.95)+rng("gg","γ ",0.9,0.999,0.001,0.99),"<div id='gae-c'></div><div class='read' id='gae-t'></div>")))

b += sec("Computing it backwards","the rsl_rl loop", split(
"""<p>The sum over the future is computed in one backward pass over the rollout, using the recursion</p>"""+
eq("A<sub>t</sub> = δ<sub>t</sub> + γλ·(1 − done<sub>t</sub>)·A<sub>t+1</sub>\\nreturn target<sub>t</sub> = A<sub>t</sub> + V(s<sub>t</sub>)")+
"""<p>Step through a 10-step rollout of one env. It contains one <b>time-out</b> and one <b>off-track</b> termination. Toggle the time-out bootstrap to see what it protects.</p>""",
widget("<label><input type='checkbox' id='gb' checked> bootstrap time-outs (rsl_rl does)</label>","<div id='gb-tl'></div><div id='gb-f'></div><div class='read' id='gb-t'></div>")))

b += sec("Time-outs are not failures","the bootstrap", split(
"""<p>An episode stopped at 40 s did not fail; the car could have kept going. If the loop treated it like off_track, the last steps would get V(s′) = 0: "the future is worth nothing". The policy would learn that driving well near the time limit is pointless.</p>
<p>rsl_rl fixes this when storing the transition: on a time-out it adds the critic's value of the current state to the reward,</p>"""+
eq("r<sub>t</sub> ← r<sub>t</sub> + γ·V(s<sub>t</sub>)·time_out<sub>t</sub>")+
"<p>so the cut-off future is replaced by its estimate, and the GAE loop can then treat every done the same way.</p>",
why("λ = 0.95","A short horizon (λ small) trusts the critic heavily; while V is still wrong, every advantage inherits its error. In the mini-PPO of page 11, λ = 0 reaches return 131 instead of 144 (5 seeds), with 11 % of samples clipped instead of 2 %. λ = 0.95–0.98 is the common range: almost Monte Carlo over ~0.5 s, then the critic.")+
anchor([(PPO+":154","time_outs: rewards += γ · values · time_out"),(PPO+":178","last step of the rollout: bootstrap from V of the next observation"),(PPO+":182","δ = r + (1 − done)·γ·V(s′) − V(s)"),(PPO+":184","A = δ + (1 − done)·γλ·A_next"),(AG,"gamma = 0.99, lam = 0.95")])))

s6 = r'''
predict('pr-gae','with your γ = 0.99 and λ = 0.95, roughly how far ahead does an action still get credit?',['2 steps','17 steps (0.56 s)','200 steps (7 s)'],1,
 'The weights (γλ)^k decay with γλ = 0.9405: effective horizon 1/(1 − 0.9405) = 16.8 steps. Beyond about 2 s (60 steps) the weight is under 3 %: the critic carries the rest.');
bind(['gl','gg'],v=>{ const q=v.gl*v.gg, pts=[...Array(61).keys()].map(k=>[k,q**k]);
 chart('gae-c',[{pts,col:C.blue,label:'weight on δ(t+k)'}],{xmin:0,xmax:60,ymin:0,ymax:1,xl:'k steps ahead (30 per second)',h:220,vlines:q<1?[{x:Math.min(60,1/(1-q)),label:'horizon',col:C.acc}]:[]});
 const H=q<1?1/(1-q):Infinity, half=q>0&&q<1?Math.log(0.5)/Math.log(q):0;
 $('gae-t').textContent=`γλ = ${q.toFixed(4)}   effective horizon ${isFinite(H)?H.toFixed(1)+' steps = '+(H/30).toFixed(2)+' s':'∞ (Monte Carlo)'}   half the weight within ${half.toFixed(1)} steps`; });
const rs=[0.9,0.85,0.95,0.9,0.8,0.9,0.6,0.3,0.9,0.95], vs=[14,13.5,13.8,14,13,13.6,9,4,13,13.5], vnext=13.9;
const term=[0,0,0,0,1,0,0,1,0,0].map(Boolean), tout=[0,0,0,0,1,0,0,0,0,0].map(Boolean);
// step 4: time-out (episode reached 40 s); step 7: off-track; step 9: end of rollout
let gl=[];
function gae(boot){ const g=.99,l=.95, n=rs.length, A=Array(n), d=Array(n); let a=0;
 for(let k=n-1;k>=0;k--){ const r=rs[k]+(boot&&tout[k]?g*vs[k]:0); const vN=k==n-1?vnext:vs[k+1]; const nt=term[k]?0:1;
  d[k]=r+nt*g*vN-vs[k]; a=d[k]+nt*g*l*a; A[k]=a; gl.push(k); } return {A,d}; }
let G=null;
const gt=timeline('gb-tl',()=>11,k=>{ const s=10-k; let o=''; const W=720,X=i=>40+i*66;
 for(let i=0;i<10;i++){ const done=i>=s, col=term[i]?(tout[i]?C.blue:C.acc):C.fg;
  o+=R(X(i),20,58,46,{col,fill:done?C.tint:'#fff'})+T(X(i)+29,38,`t=${i}`,{b:true,size:11})+T(X(i)+29,56,`r ${rs[i]}`,{size:10.5,col:C.mut});
  o+=T(X(i)+29,84,`V ${vs[i]}`,{size:10.5,col:C.mut});
  if(done) o+=T(X(i)+29,104,`δ ${G.d[i].toFixed(2)}`,{size:10.5})+T(X(i)+29,122,`A ${G.A[i].toFixed(2)}`,{size:11,b:true,col:G.A[i]<0?C.acc:C.good});
  if(term[i]) o+=T(X(i)+29,146,tout[i]?'time-out':'off-track',{size:10.5,col});
 }
 svg('gb-f',W,155,o);
 $('gb-t').textContent= k==0?'Start at the last step (t = 9) and walk backwards.':`computed t = ${s}: δ = ${G.d[s].toFixed(2)}, A = ${G.A[s].toFixed(2)}`+(tout[s]?($('gb').checked?'   time-out: reward got +γ·V(s) = +'+(0.99*vs[s]).toFixed(2)+', the future is estimated, not zeroed':'   time-out treated as failure: the future counts as 0, A collapses'):term[s]?'   off-track: no future, the chain restarts here':'');
 return k==0?'nothing computed yet':`step back to t = ${s}`; },{ms:500});
bind(['gb'],v=>{ G=gae(v.gb); gt.reset(); });
'''
page("06-gae","6 · GAE","n-step returns, the λ dial, and why a time-out is not a crash.",b,s6)

# ================= PAGE 7 : TRUST REGION =================
b = sec("One gradient step per batch is wasteful","the problem", split(
"""<p class="lead">Collecting a batch costs real simulation time: 4096 samples, 64 steps × 64 envs, with camera rendering. REINFORCE uses them for <b>one</b> gradient step and throws them away.</p>
<p>Taking several steps on the same batch is tempting. But after the first step the policy has changed, and the samples now come from an <b>older</b> policy. The plain gradient formula assumed the samples come from the policy being improved.</p>""",
read("rsl_rl, your config:\\n  4096 samples × 5 epochs ÷ 4 mini-batches\\n  = 20 gradient steps on each batch\\n  steps 2 … 20 all use data from an older policy")))

b += sec("Importance sampling","derivation", split(
"""<p>We want the average advantage under the <b>new</b> policy, but only have samples from the <b>old</b> one. Reweight each sample by how much more (or less) likely the new policy makes it:</p>"""+
eq("E<sub>a∼π<sub>new</sub></sub>[ A ] = ∫ π<sub>new</sub>(a)·A da\\n             = ∫ π<sub>old</sub>(a) · (π<sub>new</sub>(a)/π<sub>old</sub>(a)) · A da\\n             = E<sub>a∼π<sub>old</sub></sub>[ r(a)·A ]")+
"""<p>with the <b>probability ratio</b></p>"""+eq("r(a) = π<sub>new</sub>(a|s) / π<sub>old</sub>(a|s) = exp( log π<sub>new</sub> − log π<sub>old</sub> )")+
"""<p>r = 1: no change for this action. r = 1.3: the new policy picks it 30 % more often.</p>""",
"""<p>The <b>surrogate objective</b> L(θ) = E<sub>old</sub>[ r·A ] can be maximised with many gradient steps on one batch. At θ = θ<sub>old</sub>, r = 1 and ∇r = ∇log π, so its gradient is exactly the policy gradient of page 5. Away from θ<sub>old</sub> it is only an approximation:</p>
<ul><li>the advantages were measured for the <b>old</b> policy;</li><li>where π<sub>old</sub> is small, r can explode and one sample dominates.</li></ul>
<p>So the surrogate is only trustworthy in a small region around the old policy: the <b>trust region</b>.</p>"""))

b += sec("Break it: move the policy","interactive", split(
"""<p>Old policy: your initial Gaussian, mean 0, σ = 0.2. Shift the new mean and change its σ. The figure shows both densities, the ratio r(a) and the region where r leaves [0.8, 1.2], the PPO clip range of page 8.</p>"""+pred("pr-kl")+
eq("KL(π<sub>old</sub> ‖ π<sub>new</sub>) = ln(σ<sub>n</sub>/σ<sub>o</sub>) + (σ<sub>o</sub>² + (μ<sub>o</sub>−μ<sub>n</sub>)²) / (2σ<sub>n</sub>²) − ½"),
widget(rng("kd","mean shift ",-0.2,0.2,0.005,0.03)+rng("ks","σ new / σ old ",0.5,1.5,0.01,1),"<div id='kl-c'></div><div class='read' id='kl-t'></div>")))

b += sec("Measuring distance: KL divergence","a ruler for policies", split(
"""<p>Parameter distance is meaningless (a tiny weight change can flip the policy). What matters is how different the <b>action distributions</b> are. The standard ruler is the Kullback–Leibler divergence: 0 for identical policies, growing with the difference.</p>
<p>For your Gaussian with σ = 0.2, a pure mean shift Δ gives KL = Δ²/(2σ²). So <code>desired_kl = 0.01</code> means a mean shift of about <b>0.028</b> per action dimension per iteration: 0.7° of steering (0.028 × 0.45 rad).</p>""",
"""<p><b>TRPO</b> (the predecessor) solves "maximise the surrogate subject to KL ≤ δ" with second-order optimisation: exact but expensive. <b>PPO</b> replaces the hard constraint by two cheap tools:</p>
<ul><li>the <b>clip</b> in the loss (page 8), per sample;</li><li>an <b>adaptive learning rate</b> driven by the measured KL, per mini-batch.</li></ul>"""))

b += sec("The adaptive learning rate","schedule = adaptive", split(
"""<p>After every mini-batch rsl_rl measures the mean KL between the policy before and after the step and adjusts the learning rate:</p>"""+
table(["measured KL","action","your values"],[["&gt; 2 × desired_kl","lr ÷ 1.5 (floor 1e-5)","KL &gt; 0.02"],["&lt; desired_kl / 2","lr × 1.5 (ceiling 1e-2)","KL &lt; 0.005"],["in between","keep","0.005 – 0.02"]])+
"""<p>The learning rate is therefore not a fixed choice but a <b>servo on policy change</b>. <code>learning_rate = 5e-4</code> is only its starting point.</p>""",
"""<p>Your logged run: lr started at 4.4e-5, rose to the 1e-2 ceiling while the policy was far from good, then fell to 7.6e-5 as σ shrank from 0.2 to 0.019. A smaller σ makes the same mean shift a bigger KL (Δ²/2σ²), so the servo has to slow down.</p>"""+
why("desired_kl = 0.01","It is the standard value for locomotion-style tasks in rsl_rl. Larger (0.02–0.05) learns faster but risks collapse; smaller (0.005) is safer and slower. In the mini-PPO without clip, the mean KL per update is 2.55, 460 times the clipped run's 0.0055.")+
anchor([(PPO+":241","KL computed from old and new μ, σ when schedule == adaptive"),(PPO+":253","kl > 2·desired_kl → lr / 1.5, floor 1e-5"),(PPO+":255","kl < desired_kl / 2 → lr × 1.5, ceiling 1e-2"),(AG,"schedule='adaptive', desired_kl=0.01, learning_rate=5e-4")])))

s7 = r'''
predict('pr-kl','new mean shifted by +0.03 (σ unchanged). How many sampled actions fall outside the clip range [0.8, 1.2]?',['almost none','about 18 %','more than half'],1,
 'A shift of 0.03 is small in KL (0.011) but the ratio r(a) = exp(Δ(a − μ)/σ² − Δ²/2σ²) grows linearly in the exponent with a: about 18 % of the old policy\'s samples already have r outside [0.8, 1.2] (verified, 400 000 draws). Those are the samples the clip will stop pushing.');
bind(['kd','ks'],v=>{ const so=0.2, mn=v.kd, sn=so*v.ks, pdf=(a,m,s)=>Math.exp(-((a-m)**2)/(2*s*s))/(s*Math.sqrt(2*Math.PI));
 const xs=[...Array(161).keys()].map(i=>-0.8+i*0.01);
 const po=xs.map(a=>[a,pdf(a,0,so)]), pn=xs.map(a=>[a,pdf(a,mn,sn)]), rr=xs.map(a=>[a,Math.min(3,pdf(a,mn,sn)/pdf(a,0,so))]);
 chart('kl-c',[{pts:po,col:C.mut,label:'old π (σ 0.2)'},{pts:pn,col:C.blue,label:'new π'},{pts:rr.map(([a,r])=>[a,r*1.0]),col:C.acc,label:'ratio r(a), capped at 3',dash:true}],{xmin:-0.8,xmax:0.8,ymin:0,ymax:3,xl:'action a',h:240,vlines:[{x:-0.4,label:'',col:C.line},{x:0.4,label:'',col:C.line}]});
 const kl=Math.log(sn/so)+(so*so+mn*mn)/(2*sn*sn)-0.5; let out=0; const N=20000; for(let i=0;i<N;i++){ const a=so*randn(), r=pdf(a,mn,sn)/pdf(a,0,so); if(r<0.8||r>1.2) out++; }
 $('kl-t').textContent=`KL = ${kl.toFixed(4)}   (desired_kl 0.01: ${kl>0.02?'lr would be divided by 1.5':kl<0.005?'lr would be multiplied by 1.5':'lr kept'})\nold-policy samples with r outside [0.8, 1.2]: ${(100*out/N).toFixed(1)} %`; });
'''
page("07-trust","7 · Trust region","Reusing a batch for many steps: importance ratios, KL, and the adaptive learning rate.",b,s7)

# ================= PAGE 8 : CLIP =================
b = sec("The surrogate can be gamed","the problem", split(
"""<p class="lead">Maximising E[r·A] with 20 gradient steps has an obvious exploit: for a sample with A &gt; 0, keep raising r without limit. The objective grows forever, while the real policy drifts far outside the region where the old advantages mean anything.</p>
<p>PPO's answer is one line: stop rewarding the ratio once it has moved enough.</p>""",
eq("L<sup>CLIP</sup> = E[ min( r·A ,  clip(r, 1−ε, 1+ε)·A ) ]          ε = clip_param = 0.2")))

b += sec("The four cases","derivation", split(
"""<p>Per sample, the min of the clipped and unclipped terms gives four situations. Gradient means: this sample still pushes the policy.</p>"""+
table(["advantage","ratio","which term is smaller","gradient"],[
["A &gt; 0 (good action)","r &lt; 1 + ε","r·A","<b class='ok'>yes</b>: raise its probability"],
["A &gt; 0","r ≥ 1 + ε","(1+ε)·A, constant","<b class='ko'>0</b>: already raised enough"],
["A &lt; 0 (bad action)","r &gt; 1 − ε","r·A","<b class='ok'>yes</b>: lower its probability"],
["A &lt; 0","r ≤ 1 − ε","(1−ε)·A, constant","<b class='ko'>0</b>: already lowered enough"]]),
"""<p>Two more facts hide in the min:</p>
<ul><li><b>It is pessimistic.</b> A good action whose ratio <i>fell</i> (A &gt; 0, r &lt; 1 − ε) is not clipped: the loss still pulls it back up. The clip only removes gradients that would make the objective look <i>better</i>, never ones that repair damage.</li>
<li><b>It is per sample.</b> No global constraint is solved. Samples that moved enough simply stop contributing; the rest keep training.</li></ul>"""+
key("The clip does not forbid big changes. It removes the incentive to make them, sample by sample, inside one batch.")))

b += sec("Break it: drag the ratio","interactive", split(
"""<p>The objective of one sample as a function of its ratio r. Flat parts are where the gradient is zero.</p>"""+pred("pr-clip")+
"""<p class='small'>Mini-PPO (page 11), 5 seeds: ε = 0.05 needs 13 iterations to reach return 130 (KL 0.0007 per update); ε = 0.2 needs 5; ε = 0.5 needs 4 but drives σ down to 0.035 and the KL to 0.044. Without clip and 20 epochs, one seed collapses to a return of 13.</p>""",
widget("<label>advantage <select id='ca'><option value='1'>A &gt; 0</option><option value='-1'>A &lt; 0</option></select></label>"+rng("ce","ε ",0.05,0.5,0.01,0.2),"<div id='clip-c'></div><div class='read' id='clip-t'></div>")))

b += sec("The value loss is clipped too","use_clipped_value_loss = True", split(
"""<p>The critic gets the same treatment: its new prediction may move at most ε away from the prediction made when the data was collected, unless that makes the loss smaller.</p>"""+
eq("V<sub>clip</sub> = V<sub>old</sub> + clip(V − V<sub>old</sub>, −ε, ε)\\nvalue loss = max( (V − target)², (V<sub>clip</sub> − target)² )"),
"""<p>Note the units: ε = 0.2 here is in <b>return units</b>, not a ratio. Your returns reach about 25 (page 1). A critic that is wrong by 5 can only move 0.2 per sample per update through the clipped branch, so value clipping slows the critic when rewards are large.</p>"""+
why("keep it anyway","It stabilises the critic in the same way as the actor clip. If Loss/value stays high while the reward is fine, it is a candidate to turn off (use_clipped_value_loss = False) or to rescale the rewards.")))

b += sec("The entropy bonus and the total loss","what is minimised", split(
eq("loss = surrogate_loss + value_loss_coef · value_loss − entropy_coef · entropy\\n     = −L<sup>CLIP</sup>     + 1.0 · value_loss        − 0.008 · H(π)")+
"""<p>The entropy of a Gaussian per action dimension is ½·ln(2πe·σ²): it only depends on σ. The bonus pushes σ up, against the surrogate that tends to shrink it once the policy is good. It is a brake on premature certainty.</p>
<p>You can read σ straight from <code>Loss/entropy</code>. Your run starts at −0.369: two dimensions at σ = 0.2 give 2 × ½·ln(2πe·0.04) = −0.381. It ends at −5.43, about σ = 0.016 per dimension, matching <code>Policy/mean_std</code> = 0.019.</p>""",
why("entropy_coef = 0.008","Small enough that a good policy can still become precise (σ fell to 0.019), large enough to keep exploring early. In the mini-PPO, 0.05 keeps σ at 0.65 for good, far too noisy for a car.")+
anchor([(PPO+":270","surrogate = −A · ratio"),(PPO+":271","surrogate_clipped = −A · clamp(ratio, 1 − ε, 1 + ε)"),(PPO+":274","surrogate_loss = max(surrogate, surrogate_clipped).mean()  (max of negatives = min)"),(PPO+":278","value_clipped"),(PPO+":285","loss = surrogate + value_loss_coef·value_loss − entropy_coef·entropy"),(AG,"clip_param 0.2, entropy_coef 0.008, value_loss_coef 1.0")])))

s8 = r'''
predict('pr-clip','A > 0 and the ratio has reached 1.25. What does this sample contribute to the next gradient step?',['a strong push up','nothing','a push back down'],1,
 'For A > 0 and r > 1 + ε the min selects the constant (1 + ε)·A: zero gradient. The sample has done its job; it is not pushed further and not pulled back either.');
bind(['ca','ce'],v=>{ const A=+v.ca, e=v.ce, xs=[...Array(161).keys()].map(i=>i*0.0125);
 const un=xs.map(r=>[r,r*A]), cl=xs.map(r=>[r,Math.min(r*A,Math.max(1-e,Math.min(1+e,r))*A)]);
 chart('clip-c',[{pts:un,col:C.mut,dash:true,label:'r · A (unclipped)'},{pts:cl,col:C.acc,label:'L CLIP'}],{xmin:0,xmax:2,ymin:-2,ymax:2,xl:'ratio r',h:240,vlines:[{x:1-e,label:'1−ε',col:C.blue},{x:1,label:'1',col:C.mut},{x:1+e,label:'1+ε',col:C.blue}]});
 $('clip-t').textContent = A>0 ? `A > 0: gradient for r < ${(1+e).toFixed(2)}, flat (zero gradient) beyond.\nThe left side is not clipped: a good action that became rarer is always pushed back.` : `A < 0: gradient for r > ${(1-e).toFixed(2)}, flat below.\nThe right side is not clipped: a bad action that became more likely is always pushed back down.`; });
'''
page("08-clip","8 · The PPO clip","The four cases of the clipped objective, the value clip, and the entropy term.",b,s8)
