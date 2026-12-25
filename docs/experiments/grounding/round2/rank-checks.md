# 直扫方向冲突的核验　T50–T54

> [归档说明](../../../../archive/README.md)　理论文件相对 `tmps/deciprobe-theory-20261223/`。

理论与证明（`round2/rank-conflict.md`） · 总览（`round2/summary.md`）

2026-12-23。独立仓库起点 `25621a26e68f0993b9f6514d228bb1f3c69a961b`，主项目只读基准 `ce6a4f1f6faead6bdf0294d7cb268acb1e025650`。经验简报末节 §10.5，SHA-256 `f25be19b6b4b7a5393350e56e7bd2758500dbe3579fe2a32b0ca14d840636837`。仅使用合成输入，未访问外部服务或工作负载答案。

## 方法与结果

整段代码可直接交给 `python3 -B`。CPython 3.13.5，标准库，使用整数质量与 `Fraction`。确定性穷举，无随机种子。`vector` 的值依次为 $(F_0,V_0,F_+,V_+)$，与正文一致。

- `expand` 按给定环境、潜在参考位和门控生成世界，随后删除环境标签。算例门控按组内阳性数给定开组概率。`tree` 枚举逐项、判组和停机，在相同可见观测下统一选择下一步。关组观测为空元组，开组观测为有序核验向量。分支费超预算则排除整个动作。它不调用集合公式或直扫上界。`fixed` 直接枚举固定直扫集合与固定判组路线的嵌套集合。
- T50 中交换两步的两个方向分别强制执行，19 对逐一相等，含三环境、有噪门控和不同名额。五候选例另核对四类策略值。
- T51 对 81 个单名额状态核对纯扫、立即判组、可用的每个强制首项、最优逐项首步和总价值。两类项二分规则与逐集合枚举比较 3,600 次，包含零质量、强制首项、并列与容量限制。
- T52 在两个临界值、内外共 7 点核对严格符号，另核对已知环境、混合环境、改变误开与环境依赖的对照。`losses` 独立枚举全部纯扫集合、关组列表与开空首项，计算所有点及任意两点连线与对角线交点的最大损失最小值。二维凸包上最小值必有顶点或这类边上交点达到。
- T53 对 324 个状态核对 $0\le L\le U-V_0$，另对 128 个含并列的状态核对达界等价性，其中 88 个有共同最优集合。`tagged` 另用后验递推，在 36 个状态检查附加等级的重叠界。附加等级以概率 $1-\eta$ 揭示环境，否则给出同一空标记。$n=2,k=1$ 时完全识别与仅见二元位分别得 $7/8$ 与 $27/32$。
- T54 对 21 对不同八分数核对两名额闭式，另核对三种名额、三候选反例及用严格上界判定的例子。保留了推翻“四候选一定最少”的三候选输入。网格只用于查错，连续参数结论见正文证明。

## 可复算代码

```python
from fractions import Fraction as F
from itertools import combinations, product
from functools import cache
from math import comb, prod, lcm
import sys

print('Python',sys.version.split()[0])
h,q,e=F(1,2),F(1,4),F(1,8)
# Row (weight, outside probabilities, group probabilities, gate probabilities by count).
def expand(M):
    W=[]
    for w,O,G,U in M:
        for bits in product((0,1),repeat=len(O)+len(G)):
            p=w*prod(x if y else 1-x for x,y in zip(O+G,bits))
            a=U[sum(bits[len(O):])]
            for gate,t in enumerate([1-a,a]):
                if p*t: W.append((bits,gate,p*t))
    d=lcm(*(a.denominator for _,_,a in W))
    assert sum(a for _,_,a in W)==1
    return [(b,g,int(a*d)) for b,g,a in W],d

def tree(M,B,K,c=1,g=1,postfirst=None):
    W,d=expand(M)
    m=len(M[0][1])
    N=len(W[0][0])
    G=set(range(m,N))
    @cache
    def node(I,rest,b,k,allow):
        out={'stop':0}
        if k==0:return out
        for a in (*rest,'G'):
            gate=a=='G'
            if gate and not(allow and G.issubset(rest)):continue
            cells={}
            for i in I:
                y,z,_=W[i]
                obs=(y[m:] if z else ()) if gate else (y[a],)
                cells.setdefault(obs,[]).append(i)
            nxt=tuple(j for j in rest if j not in (G if gate else {a}))
            val=0
            for obs,J in cells.items():
                cost=c*len(obs)+g*gate
                if cost>b:break
                r=min(k,sum(obs))
                sub=node(tuple(J),nxt,b-cost,k-r,allow and not gate)
                after=max(sub.values())
                if gate and b==B and postfirst is not None and k>r:
                    after=sub[postfirst]
                val+=r*sum(W[i][2] for i in J)+after
            else: out[a]=val
        return out
    I,R=tuple(range(len(W))),tuple(range(N))
    D=max(node(I,R,B,K,False).values())
    Q=node(I,R,B,K,True)
    # Forced first item followed by the gate, including a possible stop at saturation.
    C=[]
    if B>=g+c*(len(G)+1):
        for i in range(m):
            s=0
            for hit in (0,1):
                J=tuple(j for j in I if W[j][0][i]==hit)
                if not J:continue
                sub=node(J,tuple(j for j in R if j!=i),B-c,K-hit,True)
                s+=hit*sum(W[j][2] for j in J)+(sub['G'] if K>hit else 0)
            C.append(F(s,d))
    node.cache_clear()
    return F(D,d),{a:F(x,d) for a,x in Q.items()},C

# Enumerate the frozen lists directly on worlds. A plan containing S1 uses one
# outside order, opening and closing use prefixes of different lengths.
def fixed(M,B,K,c=1,g=1):
    W,d=expand(M)
    m,l=len(M[0][1]),len(M[0][2])
    n=min(m+l,B//c)
    D=max(sum(w*min(K,sum(y[i] for i in A)) for y,z,w in W)
          for A in combinations(range(m+l),n))
    if B<g+c*l:return F(D,d),None
    r=min(m,(B-g)//c-l)
    t=min(m,(B-g)//c)
    V=0
    for T in combinations(range(m),t):
        for R in combinations(T,r):
            V=max(V,sum(w*min(K,(sum(y[m:])+sum(y[i] for i in R)) if z
                               else sum(y[i] for i in T)) for y,z,w in W))
    return F(D,d),F(V,d)

def vector(M,B,K,c=1,g=1):
    d,f=fixed(M,B,K,c,g)
    a,Q,C=tree(M,B,K,c,g)
    j=max(Q.values())
    return (d,a,max(d,f) if f is not None else d,j),Q,C

def flip(alpha,beta):
    return [(h,(1-q,e,e,e),(e/2,)*2,(alpha,1,1)),
            (h,(e,h,h,h),(e/2,)*2,(beta,1,1))]

M=flip(1,e/2)
v,Q,C=vector(M,7,1,2)
print('routing',v,'Q0',max(Q[i] for i in range(6)),'commit',C)
assert v==(F(407,512),)*3+(F(26693,32768),)
assert v[3]-v[1]==F(645,32768)
assert fixed(M,7,1,2)[1]==max(C)==F(203419,262144)
assert max(Q[i] for i in range(6))==v[1]
for i,t in enumerate(C):
    assert tree(M,7,1,2,postfirst=i)[1]['G']==t
for _,O,G,U in M:
    d,T,_=tree([(1,O,G,U)],7,1,2)
    assert d>T['G'] and d==max(T.values())
    print('known',d,T['G'])
V,Q,_=vector(flip(F(17,32),F(17,32)),7,1,2)
assert Q['G']==F(2738329,4194304)<V[0] and len(set(V))==1
print('decoupled',V[0],Q['G'])

def sgn(a):return (a>0)-(a<0)
knots=[F(1,32),F(31,675),F(1,16),F(1,10),F(11,90),F(1,8),h]
for b in knots:
    M=flip(1,b)
    v,Q,C=vector(M,7,1,2)
    assert sgn(Q['G']-v[1])==sgn(F(11,90)-b)
    assert max(Q[i] for i in range(6))==v[1]
    _,O,G,U=M[1]
    db,T,_=tree([(1,O,G,U)],7,1,2)
    assert sgn(T['G']-db)==sgn(F(31,675)-b)
print('endpoints and interiors',len(knots))

def mirror(l,u):
    return [(h,(x,x),(y,y),(0,1,1)) for x,y in [(l,u),(u,l)]]
count=0
for l,u in combinations((F(i,8) for i in range(1,8)),2):
    s,p=l+u,l*u
    d=(3-p)*s/2
    a=d+(u-l)**2/2
    t=2*s-4*p+p*s
    v,Q,_=vector(mirror(l,u),3,2)
    assert (v,Q['G'])==((d,a,max(d,t),max(a,t)),t)
    count+=1
print('mirror',count)
for K in (1,2,3):
    v,_,_=vector(mirror(q,h),3,K)
    print('mirror K',K,'values',v,'interaction',v[3]-v[1]-v[2]+v[0])

# Best response after a mandatory single outside check then the gate, and
# all-failure set minima. Weights include the probability of the gate branch.
def miss(P,a,require=None):
    n=min(len(P[0][1]),a)
    return min(sum(w*prod(1-O[i] for i in T) for w,O in P)
               for T in combinations(range(len(P[0][1])),n)
               if require is None or require in T)

def k1(M,B,c,g):
    m,l=len(M[0][1]),len(M[0][2])
    r=(B-g)//c-l
    D=1-miss([(w,O+G) for w,O,G,U in M],B//c)
    branches=[([],r+l),([],r)]
    for w,O,G,U in M:
        pm=prod(1-x for x in G)
        branches[0][0].append((w*(1-sum(p*u for p,u in zip(dist(G),U))),O))
        branches[1][0].append((w*pm*U[0],O))
    val=1-sum(miss(P,a) for P,a in branches)
    force=[1-sum(miss(P,a,i) for P,a in branches) for i in range(m)] if r else []
    return D,val,force

def dist(P):
    z=[F(1)]
    for p in P:z=[(1-p)*x+p*y for x,y in zip(z+[0],[0]+z)]
    return z
def phi(P,k):
    return sum(min(k,j)*x for j,x in enumerate(dist(P)))

# Adaptive direct upper bound by charging every unfilled bit pattern.
def upper(M,n,k):
    P=[(w,O+G) for w,O,G,U in M]
    n=min(n,len(P[0][1]))
    V=sum(w*phi(sorted(A,reverse=True)[:n],k) for w,A in P)
    gap=F(0)
    for j in range(n+1 if k>=n else k):
        R=[]
        for w,A in P:
            c=prod(sorted(A)[:j])*prod(sorted(1-x for x in A)[:n-j])
            R.append((w*c,A))
        first=sum(w*sum(sorted(A,reverse=True)[:n]) for w,A in R)
        u=[sum(w*A[i] for w,A in R) for i in range(len(R[0][1]))]
        gap+=comb(n,j)*(first-sum(sorted(u,reverse=True)[:n]))
    return V,gap

def losses(M):
    X=F(207,256)
    Y=F(7,8)
    def values(S):
        U=[]
        for _,O,G,Z in M:
            T,k=expand([(1,O,G,Z)])
            U.append(F(sum(w*int(S(y,z)) for y,z,w in T),k))
        return X-U[0],Y-U[1]
    pure=[values(lambda y,z:any(y[i] for i in T)) for T in combinations(range(6),3)]
    gate=[values(lambda y,z:(any(y[4:]) or y[i]) if z else any(y[t] for t in T))
          for i in range(4) for T in combinations(range(4),3)]
    def minimax(P):
        P=set(P)
        best=min(max(a,b) for a,b in P)
        for (a,b),(u,v) in product(P,repeat=2):
            if a<b and u>v:
                t=(u-v)/(u-v+b-a)
                best=min(best,t*a+(1-t)*u)
        return best
    return minimax(pure),minimax(pure+gate)
assert losses(flip(1,e/2))==(F(735,9376),F(87,3146))
print('worst regret',*losses(flip(1,e/2)))

tests=hits=checks=0
for l,u in [(q,h),(e,1-e),(q,1-q)]:
    for w in [q,h,1-q]:
        for Z in [(0,1,1),(e,1-q,h),(1,1,1)]:
            M=[(w,(u,l,l,u),(l,u),Z),(1-w,(l,u,u,l),(u,l),(0,1,1))]
            for B in [3,4,5]:
                D,Q,C=tree(M,B,1)
                a,b,f=k1(M,B,1,1)
                assert (a,b,f)==(D,Q['G'],C)
                assert max(Q.values())==max(D,b)
                assert max(Q[i] for i in range(6))==max([D]+f)
                tests+=1
                for K in (1,2,3,5):
                    V,gap=upper(M,B,K)
                    d,T,R=tree(M,B,K)
                    assert 0<=gap<=V-d
                    checks+=1
                    hits+=int(gap>0)
                    for i,t in enumerate(R):
                        assert t<=T[i] and t<=T['G']
print('one-slot',tests,'rank bounds',checks,'positive',hits)

# Fixed, adaptive and environment-aware gaps in the mirror example.
a=mirror(q,h)
V,gap=upper(a,3,2)
print('mirror rank upper',V,gap,V-gap)
print('two-set conflict',k1(flip(1,e/2),7,2,1))
print('five-item timing',vector([(F(1),(h,h,h),(q,q),(0,1,1))],4,2)[0])

def threshold(nx,ny,b,X,Y,mu,forced):
    lo=max(0,b-ny,int(forced==0))
    hi=min(b,nx,b-int(forced==1))
    if lo>hi:return None
    A=[w*(1-y)**b for w,y in zip(mu,Y)]
    rho=[(1-x)/(1-y) for x,y in zip(X,Y)]
    while lo<hi:
        j=(lo+hi)//2
        if sum(a*(r-1)*r**j for a,r in zip(A,rho))>=0:hi=j
        else:lo=j+1
    return sum(a*r**lo for a,r in zip(A,rho))
total=0
for X,Y in [((1-e,e),(q,h)),((1-e/2,e),(1-q,q)),((h,q),(q,h))]:
    for nx,ny in product(range(1,5),repeat=2):
        for mu in [(1,0),(0,1),(h,h),(e,1-e),(0,0)]:
            P=[(w,(x,)*nx+(y,)*ny) for w,x,y in zip(mu,X,Y)]
            for b in range(1,nx+ny+1):
                for force,idx in [(None,None),(0,0),(1,nx)]:
                    assert threshold(nx,ny,b,X,Y,mu,force)==miss(P,b,idx)
                    total+=1
print('two-type',total)
bad=[(h,(1-e/2,1-e/2,1-q,1-q)),(h,(e,e,q,q))]
assert miss(bad,2)==F(5,16)<miss(bad,2,0)==F(43,128)

# Test that a common best set, rather than a full common order, is necessary.
cnt=zero=0
for w in [q,h]:
    for A,B in [((e,q,h,1-q),(e,q,1-q,h)),((h,h,q,e),(q,h,h,e)),
                ((e,q,1-e,h),(h,q,1-e,e)),((q,h,h,h),(h,q,h,h))]:
        P=[(w,A[:2],A[2:],(0,1,1)),(1-w,B[:2],B[2:],(0,1,1))]
        for n,k in product(range(1,5),range(1,5)):
            common=any(all(sum(x[i] for i in S)==sum(sorted(x,reverse=True)[:n])
                           for x in [A,B]) for S in combinations(range(4),n))
            u,gap=upper(P,n,k)
            d,_,_=tree(P,n,k)
            assert 0<=gap<=u-d and common==(u==d)==(gap==0)
            cnt+=1
            zero+=common
print('attainment',cnt,'common',zero)
small=[(h,(F(11,20)+d,),(F(3,10)+d,F(3,10)-d),(0,1,1))
       for d in (F(1,10),-F(1,10))]
v,Q,_=vector(small,5,2,2)
assert v==(F(17,20),F(87,100),F(108,125),F(87,100))
print('three-item',v)
v,Q,_=vector(mirror(e,h),3,2)
u,gap=upper(mirror(e,h),3,2)
assert (v[1],u,gap,Q['G'])==(F(253,256),F(35,32),F(15,256),F(133,128))
assert v[1]<=u-gap<Q['G']<u
print('decisive',v[1],u,gap,u-gap,Q['G'])

# Extra score reveals the environment with probability 1-eta independently
# at each visit. Until the first reveal, update only on the observed bit.
def tagged(P,n,k,eta):
    @cache
    def solve(R,n,k,w):
        if not k or not n:return F(0)
        def step(i):
            T=tuple(x for x in R if x!=i)
            v=F(0)
            for y in (0,1):
                a=tuple(t*(A[i] if y else 1-A[i]) for t,A in zip(w,P))
                v+=sum(a)*y
                v+=eta*sum(a)*solve(T,n-1,k-y,tuple(t/sum(a) for t in a))
                for j,t in enumerate(a):
                    if t:
                        one=tuple(F(j==l) for l in range(len(P)))
                        v+=(1-eta)*t*solve(T,n-1,k-y,one)
            return v
        return max(map(step,R))
    return solve(tuple(range(len(P[0]))),n,k,(h,h))
P=((1-q,h,q),(1-q,q,h))
M=[(h,A[:1],A[1:],(0,1,1)) for A in P]
for n,k,eta in product((1,2,3),(1,2,3),(F(0),q,h,F(1))):
    u,gap=upper(M,n,k)
    val=tagged(P,n,k,eta)
    assert val<=u-gap*eta**(n-1)
    if n==2:assert (val==u)==(eta==0)
print('tagged',36,'perfect',tagged(P,2,1,F(0)),'binary',tagged(P,2,1,F(1)))


# Verify the exchange without assuming common ranks or a two-environment model.
M=[(q,(e,h,q),(q,h),(e,1-q,1)),(h,(1-e,q,h),(h,e),(1,h,e)),
   (q,(q,e,1-q),(1-e,1-q),(0,1,1))]
cnt=0
for k in range(1,6):
    D,Q,C=tree(M,4,k)
    for i,t in enumerate(C):
        assert tree(M,4,k,postfirst=i)[1]['G']==t
        cnt+=1
    assert (Q['G']>max(Q[i] for i in range(5)))==(
        Q['G']>D and all(Q['G']-t>Q[i]-t for i,t in enumerate(C)))
print('exchanges',cnt+4)

```

## 标准输出

```text
Python 3.13.5
routing (Fraction(407, 512), Fraction(407, 512), Fraction(407, 512), Fraction(26693, 32768)) Q0 407/512 commit [Fraction(203419, 262144), Fraction(36061, 65536), Fraction(36061, 65536), Fraction(36061, 65536)]
known 207/256 799/1024
known 7/8 28493/32768
decoupled 407/512 2738329/4194304
endpoints and interiors 7
mirror 21
mirror K 1 values (Fraction(49, 64), Fraction(49, 64), Fraction(55, 64), Fraction(55, 64)) interaction 0
mirror K 2 values (Fraction(69, 64), Fraction(71, 64), Fraction(35, 32), Fraction(71, 64)) interaction -1/64
mirror K 3 values (Fraction(9, 8), Fraction(37, 32), Fraction(9, 8), Fraction(37, 32)) interaction 0
worst regret 735/9376 87/3146
one-slot 81 rank bounds 324 positive 324
mirror rank upper 19/16 3/64 73/64
two-set conflict (Fraction(407, 512), Fraction(26693, 32768), [Fraction(203419, 262144), Fraction(36061, 65536), Fraction(36061, 65536), Fraction(36061, 65536)])
five-item timing (Fraction(3, 2), Fraction(3, 2), Fraction(3, 2), Fraction(195, 128))
two-type 3600
attainment 128 common 88
three-item (Fraction(17, 20), Fraction(87, 100), Fraction(108, 125), Fraction(87, 100))
decisive 253/256 35/32 15/256 265/256 133/128
tagged 36 perfect 7/8 binary 27/32
exchanges 19
```
