# 执行反馈核验　T46–T49

> [归档说明](../../../../archive/README.md)　理论文件相对 `tmps/deciprobe-theory-20261223/`。

理论正文（`round2/execution-feedback.md`） · 总览（`round2/summary.md`）

2026-12-23，独立仓库前置提交 `d221ff043183e1b2afef1b17bab04bbf7e24ae4f`，主项目只读基准 `ce6a4f1f6faead6bdf0294d7cb268acb1e025650`。简报 SHA-256 `f25be19b6b4b7a5393350e56e7bd2758500dbe3579fe2a32b0ca14d840636837`，末节 §10.5。未读取工作负载真值，未调用外部服务或模型。

## 方法

下面是一段可直接交给 `python3 -B` 的完整代码。CPython 3.13.5，标准库，确定性枚举，无随机种子。金额及概率使用整数和 `Fraction`，无浮点比较。

- `worlds` 在查询开始前固定环境、所有参考位、门控及可能的附加等级，随后把环境身份从可见状态中去掉。`exact` 在相容世界集合中递推，枚举停机、每个逐项请求和判组。每个可见观测分支独立检查余额。开组同时扣门控及全组核验费。对不同环境中相同的可见结果只选同一续策。它不调用排序、前缀或计数公式。
- `fixed` 用截断分布计算前缀价值。返回值第三项为该指定前缀后无条件判组的期望，只有合适的排序前缀才能把它当作立即判组最优值。`pair` 分别保留 00、01、10、11，独立计算指定两步规则的优势。它们与世界递推共用输入，不共用决策实现。
- `tag=(i,t)` 表示第 $i$ 项的已付额外读出。该单项以概率 $t$ 揭示一个只在本合成例中能识别环境的等级，否则给出相同的无信息标记。其他项读出不含该标记。等级与二元参考位分开记录，没有给真实策略免费提供环境身份。
- 这些核验只对给定合成世界成立。T47 的任意先验结论与 T48 的一般界由正文证明，有限网格没有覆盖连续参数空间。

## 覆盖与结果

| 核验 | 结果 |
|---|---|
| T46、T47，3 种公共排序，2 种环境赔率尺度组合，2 种门控对，2 种组费，1 或 2 次前移，4 种名额 | 192 个起点的纯扫、立即判组、最优值、指定队首价值均相符。只可前移一次时另对每个组外首查逐一比较 |
| T46.3，移除一个候选的截断分布 | 173 次反卷积与直接重算的期望相同，含接近 1 的概率 |
| T47.2，环境改变赔率比但保持排序 | 次强项唯一最优，相对队首增 $21/4000$ |
| T48.1，偏离共同赔率的网格 | 48 个起点通过强制首项的误差上界，含 16 个两席起点另查完整排序损失 |
| T48.2，条件模式总变差 | 16 个网格和 T49.3 逐点通过。后者总变差 $1/5$，遗忘具体模式损失 $297/262144$，用实际总变差给出的界为 $2889/655360$ |
| T48.3、T49.2 | 枚举四条确定规则及其两两混合与等遗憾直线的交点，最坏遗憾 $6909/327680$ |
| T49.1，弱项附带读出 | $t=0,1/2,2/3,1$ 分别检查负收益、负收益、并列、严格获益，并检查少一次预算时的窗口 |
| T49.3，顺序自适应 | 36 条两步规则、其中 12 条固定顺序，与全世界最优值核对。完整反馈相对只记总数增 $297/262144$，动态选第二项再增 $27/262144$ |
| T47.1，强项带有可模拟弱项的读出 | 18 个起点的队首、前缀公式和全树最优值相同 |

## 代码

```python
from fractions import Fraction as F
from itertools import product, permutations, combinations
from functools import cache
from math import prod
import sys

print(sys.version.split()[0])
h=F(1,2)
q=F(1,4)
ideal=(0,1,1)
bad=(1,1,1)

# A row of model is (prior, outside rates, group rates, open probabilities by count).
# Extra observation in item i is a grade tag or an erasure, already paid by that S0.
def worlds(model,tag=None):
    out=[]
    for e,(prior,O,G,op) in enumerate(model):
        for bits in product((0,1),repeat=len(O)+len(G)):
            p=prior*prod(x if b else 1-x for x,b in zip(O+G,bits))
            g=op[sum(bits[len(O):])]
            for z,t in enumerate((1-g,g)):
                for s,u in ((-1,1-tag[1]),(e,tag[1])) if tag else ((-1,1),):
                    if p*t*u: out.append((bits,z,s,p*t*u))
    assert sum(w[-1] for w in out)==1
    return out

# No rank, count, horizon shortcut or oracle at any decision.
def exact(model,B,K,tag=None,c=1,cg=1):
    W=worlds(model,tag)
    m=len(model[0][1])
    n=len(W[0][0])
    G=set(range(m,n))
    @cache
    def choices(A,R,b,k,allow):
        res={'stop':F(0)}
        if k==0:return res
        for a in (*R,'gate'):
            gate=a=='gate'
            if gate and not(allow and G.issubset(R)):continue
            groups={}
            for i in A:
                bits,z,s,w=W[i]
                if gate:
                    obs=(bits[m:] if z else (),-1)
                else:
                    obs=((bits[a],),s if tag and a==tag[0] else -1)
                groups.setdefault(obs,[]).append(i)
            new=tuple(j for j in R if j not in (G if gate else {a}))
            v=F(0)
            for (seen,_),sub in groups.items():
                cost=c*len(seen)+cg*gate
                if b<cost:break
                hit=min(k,sum(seen))
                v+=hit*sum(W[i][-1] for i in sub)
                v+=max(choices(tuple(sub),new,b-cost,k-hit,allow and not gate).values())
            else: res[a]=v
        return res
    args=tuple(range(len(W))),tuple(range(n)),B,K
    D=max(choices(*args,False).values())
    Q=choices(*args,True)
    choices.cache_clear()
    return D,Q

def dist(P):
    a=[F(1)]
    for p in P:
        a=[(1-p)*x+p*y for x,y in zip(a+[0],[0]+a)]
    return a

def phi(P,d):
    return sum(min(i,d)*p for i,p in enumerate(dist(P)))

# Separate calculation using terminal direct and gate values. A fixed-first variant
# evaluates all possible first outside items whenever the free prefix length is one.
def fixed(model,B,K,c=1,cg=1,first=None,tag=None):
    l=len(model[0][2])
    r=(B-cg)//c-l
    assert 0<r<len(model[0][1])
    if first is not None:assert r==1
    cols={}
    D=I=L=F(0)
    for e,(prior,O,G,op) in enumerate(model):
        a=O[:r] if first is None else (O[first],)
        rest=O[r:] if first is None else O[:first]+O[first+1:]
        n=B//c
        vals=sorted(O+G,reverse=True)
        D+=prior*phi(vals[:n],K)
        L+=prior*(phi(vals[:n],K)-phi(a+tuple(sorted(rest+G,reverse=True)[:n-r]),K))
        u=[p*z for p,z in zip(dist(G),op)]
        for j,p in enumerate(dist(a)):
            if j>=K:continue
            d=K-j
            direct=phi(sorted(rest+G,reverse=True)[:n-r],d)
            gate=(1-sum(u))*phi(rest[:l],d)+sum(min(i,d)*x for i,x in enumerate(u))
            for s,v in ((-1,1-tag[1]),(e,tag[1])) if tag and (tag[0]==first or (first is None and tag[0]<r)) else ((-1,1),):
                key=j,s
                cols[key]=cols.get(key,0)+prior*p*v*(gate-direct)
    I=sum(max(x,0) for x in cols.values())
    return D,D-L+I,D-L+sum(cols.values()),L,I,cols

def rate(w,t):
    return F(w*t,1+w*t)

N=0
for weights,gw in [((6,4,2),(5,1)),((5,4,3,1),(6,2)),((6,3,2),(5,4,1))]:
    for odds in [(F(1,8),F(1,2)),(F(1,4),1)]:
        for law in [(ideal,bad),((q,1,h),(0,h,q))]:
            model=[]
            for t,op in zip(odds,law):
                if len(gw)==3:op=op+(op[-1],)
                model.append((h,tuple(rate(w,t) for w in weights),tuple(rate(w,t) for w in gw),op))
            for cg,r,K in product((1,2),(1,2),(1,2,3,4)):
                B=cg+2*(r+len(gw))
                D,Q=exact(model,B,K,c=2,cg=cg)
                d,v,g,L,I,_=fixed(model,B,K,2,cg)
                assert L==0 and (D,max(Q.values()),Q['gate'],Q[0])==(d,v,g,v)
                if r==1:
                    for i in range(len(weights)):
                        assert Q[i]==fixed(model,B,K,2,cg,i)[1]
                N+=1
print('common odds',N)

# A common order with changing relative odds.
Oa=(F(4,5),F(7,10),F(3,10))
Ob=(F(4,5),F(2,5),F(3,10))
rank=[(h,Oa,(q,q),ideal),(h,Ob,(q,q),(0,q,q))]
D,Q=exact(rank,4,2)
assert Q[1]>Q[0]==D and Q[1]==max(Q.values())
print('rank',D,Q, 'gain',Q[1]-D)

# Quota polarity and the two pure contingent decisions.
p=F(1,8)
pol=[(h,(p,)*3,(p,p),ideal),(h,(1-p,)*3,(1-p,)*2,bad)]
D,Q=exact(pol,4,2)
_,v,g,_,_,cols=fixed(pol,4,2)
assert cols[0,-1]>0>cols[1,-1] and v==max(Q.values()) and g==Q['gate']
print('quota',D,g,v,cols)
a,b=[fixed([(F(1),O,G,op)],4,2)[-1] for _,O,G,op in pol]
a0,a1=a[0,-1],a[1,-1]
b0,b1=-b[0,-1],-b[1,-1]
print('regret weights',a0,a1,b0,b1)
s=(a0+a1)/(a0+b0)
points=[(a0*(1-i)+a1*(1-j),b0*i+b1*j) for i,j in product((0,1),repeat=2)]
risk=min(max(x,y) for x,y in points)
for (u,v),(x,y) in permutations(points,2):
    if u>v and x<y:
        t=(y-x)/(u-v+y-x)
        risk=min(risk,t*u+(1-t)*x)
assert 0<s<1 and risk==b0*s
print('minimax',s,risk)

# Candidate 2 is outside the best direct prefix.
O=(h,h,F(10,41))
side=[(h,O,(q,q),op) for op in (ideal,bad)]
for t in (0,h,F(2,3),1):
    tag=2,t
    D,Q=exact(side,4,2,tag)
    _,v,_,L,I,_=fixed(side,4,2,first=2,tag=tag)
    assert D==F(43,32) and Q[2]==v and v-D==(15*t-10)*F(1,2624) and Q[0]==D
    assert max(Q.values())==max(v,D)
    print('grade',t,'loss',L,'gain',I,'net',v-D)
D,Q=exact(side,3,2,(2,1))
assert max(Q.values())==D>Q['gate']
print('last window',D,Q['gate'])

# All two-step prefix rules, with posterior decisions kept separate by bit pattern.
def pair(model,rule):
    base=F(0)
    scores={}
    for i,j in product((0,1),repeat=2):
        f,s=rule[0],rule[1+i]
        k=2-i-j
        delta=F(0)
        for prior,O,G,op in model:
            w=prior*(O[f] if i else 1-O[f])*(O[s] if j else 1-O[s])
            R=tuple(x for a,x in enumerate(O) if a not in (f,s))
            D=phi(sorted(R+G,reverse=True)[:3],k)
            u=[p*z for p,z in zip(dist(G),op)]
            g=(1-sum(u))*phi(R,k)+sum(min(k,t)*x for t,x in enumerate(u))
            delta+=w*(g-D)
            base+=w*(i+j+D)
        scores[i,j]=delta
    return base+sum(max(0,x) for x in scores.values()), scores

oa=(F(7,8),F(3,4),F(5,8),q)
ob=(F(3,4),F(3,4),F(3,8),q)
two=[(1-q,oa,(q,q),ideal),(q,ob,(q,q),(F(1,8),q,q))]
D,Q=exact(two,5,2)
rules={(i,j,k):pair(two,(i,j,k))[0] for i,j,k in product(range(4),repeat=3) if i not in (j,k)}
win=(0,2,1)
opt=rules[win]
fix=max(x for (i,j,k),x in rules.items() if j==k)
cnt=fixed(two,5,2)[1]
assert [key for key,x in rules.items() if x==opt]==[win]
assert opt==max(Q.values()) and opt>fix>cnt>D
print('adaptive in 1/262144',*[x*262144 for x in (D,cnt,fix,opt)])
print('signed gains',*[{k:v*262144 for k,v in pair(two,s)[1].items()} for s in [(0,1,1),win]])

def defect(model):
    e=F(0)
    for i,j in combinations(range(len(model[0][1])),2):
        ab=[(O[i]-O[j],O[j]*(1-O[i])) for _,O,_,_ in model]
        for (a,b),(u,v) in combinations(ab,2):
            e=max(e,abs(a*v-b*u)/(b+v))
    return e

# A near-common-odds grid including first-step and count-only checks.
count=0
for i,j,k in product(range(1,5),range(1,5),(1,2,3)):
    pa=(F(3,4),F(1,2),F(1,3),q)
    pb=(F(3,4)+F(i-2,32),F(1,2)+F(j-2,32),F(1,3),q)
    model=[(h,pa,(q,q),ideal),(h,pb,(q,q),(0,q,q))]
    D,Q=exact(model,5,k)
    bound=(k-1)*defect(model)
    assert 0<=max(Q.values())-Q[0]<=bound
    if k==2:
        f=pair(model,(0,1,1))[0]
        assert 0<=max(Q.values())-f<=2*bound
        assert f>=fixed(model,5,k)[1]
    count+=1
print('defect',count,'two-step e',defect(two))

# With an auxiliary readout on the strongest item, it can simulate weaker readouts.
count=0
for r,k,t in product((1,2),(1,2,3),(q,h,1)):
    tag=0,t
    D,Q=exact(pol,3+r,k,tag)
    assert Q[0]==max(Q.values())==fixed(pol,3+r,k,tag=tag)[1]
    count+=1
print('leading grade',count)

# Direct TV checks before applying the coarser log-odds bound.
def check_patterns(model):
    odds=[O[0]*(1-O[1])/(O[1]*(1-O[0])) for _,O,_,_ in model]
    R=max(odds)/min(odds)
    tv=abs(odds[0]/(1+odds[0])-odds[1]/(1+odds[1]))
    assert (1+tv)**2 <= R*(1-tv)**2
    total=F(0)
    for prior,O,G,op in model:
        t=fixed([(F(1),O,G,op)],5,2)[-1]
        total+=prior*abs(t[1,-1])
    loss=pair(model,(0,1,1))[0]-fixed(model,5,2)[1]
    assert 0<=loss<=total*tv
    return tv,loss,total*tv
print('pattern TV, loss, bound',*check_patterns(two))
for i,j in product(range(1,5),repeat=2):
    pb=(F(3,4)+F(i-2,32),F(1,2)+F(j-2,32),F(1,3),q)
    check_patterns([(h,pa,(q,q),ideal),(h,pb,(q,q),(0,q,q))])

# Leave-one computation for T46.3, including a mass very close to 1.
def trunc_without(f,p,k):
    out=[]
    last=F(0)
    for j in range(k):
        last=((f[j] if j<len(f) else 0)-p*last)/(1-p)
        out.append(last)
    return out+[1-sum(out)]

cnt=0
for P in [(F(9999,10000),h,q),oa,ob,(h,h,q,q,F(10,41))]:
    for n in range(1,len(P)+1):
        f=dist(P[:n])
        for i in range(n):
            for k in range(1,len(P)+1):
                vals=trunc_without(f,P[i],k)
                assert all(z>=0 for z in vals)
                assert sum(j*z for j,z in enumerate(vals))==phi(P[:i]+P[i+1:n],k)
                cnt+=1
print('leave one',cnt)
```

## 标准输出

```text
3.13.5
common odds 192
rank 6491/4000 {'stop': Fraction(0, 1), 0: Fraction(6491, 4000), 1: Fraction(407, 250), 2: Fraction(6491, 4000), 3: Fraction(6491, 4000), 4: Fraction(6491, 4000), 'gate': Fraction(10139, 6400)} gain 21/4000
quota 2545/2048 82511/65536 645/512 {(0, -1): Fraction(35, 2048), (1, -1): Fraction(-49, 65536)}
regret weights 245/4096 343/32768 105/4096 49/4096
minimax 329/400 6909/327680
grade 0 loss 5/1312 gain 0 net -5/1312
grade 1/2 loss 5/1312 gain 15/5248 net -5/5248
grade 2/3 loss 5/1312 gain 5/1312 net 0
grade 1 loss 5/1312 gain 15/2624 net 5/2624
last window 19/16 25/32
adaptive in 1/262144 492368 493070 493367 493394
signed gains {(0, 0): Fraction(-1452, 1), (0, 1): Fraction(-297, 1), (1, 0): Fraction(999, 1), (1, 1): Fraction(0, 1)} {(0, 0): Fraction(-3936, 1), (0, 1): Fraction(27, 1), (1, 0): Fraction(999, 1), (1, 1): Fraction(0, 1)}
defect 48 two-step e 1/4
leading grade 18
pattern TV, loss, bound 1/5 297/262144 2889/655360
leave one 173
```
