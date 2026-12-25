# 第一轮理论核对与复现

> [归档说明](../../../../archive/README.md)　理论文件相对 `tmps/deciprobe-theory-20261223/`。

2026-12-23，仓库 `ce6a4f1f6faead6bdf0294d7cb268acb1e025650`，CPU，CPython 3.13.5，标准库，确定性枚举，无随机种子。下列为本次临时核对实际采用的 Python 片段，逐段在独立解释器中运行即可。原有 `checks.log` 属于历史版本，与本轮分开。未读取外部标签或未派发分数。片段不依赖模型、GPU 或网络。

统一模型（`contract-synthesis.md`） · 联合复核定理（`scan-or-verify.md`）

## 1. 所有候选有个体证据

日志（`verification-t32.log`） 共 2,522,520 个非终止缓存状态，含递归子状态。概率为八分格，候选数至多 7。穷举所有首查与停止，分支的续值亦由全动作最优化取得，待核规则只在比较时使用。真实价值乘以 D 的 b+1 次方后为整数。每次检查使 b 减 1，因而可以全程用整数精确计算。

```python
from functools import cache
from itertools import combinations_with_replacement
from math import comb
from sys import version
print(version)
D=8
levels=range(D,-1,-1)
for A,F in [(2,1),(1,2),(1,0),(1,1),(3,5)]:
    checks=[0,0,0,0]
    @cache
    def V(p,k,b):
        n=len(p)
        stop=sum(max(0,(A+F)*x-F*D) for x in p[:k])
        if not n or not k or not b: return stop*D**b
        q=[stop*D**b]
        for i,x in enumerate(p):
            r=p[:i]+p[i+1:]
            q.append(x*(A*D**b+V(r,k-1,b-1))+(D-x)*V(r,k,b-1))
        h=sum((A+F)*x>=F*D for x in p)
        if h>k: pick=[k,k+1]; cat=0
        elif h==k: pick=[k]; cat=1
        else:
            w=[min(A*x,F*(D-x)) for x in p]
            pick=[i for i in (h,h+1) if 1<=i<=n and w[i-1]==max(w)]
            cat=2 if h else 3
        best=max(q)
        assert pick and all(q[i]==best for i in pick),(A,F,p,k,b,h,q,pick)
        checks[cat]+=1
        return best
    for n in range(1,8):
        for p in combinations_with_replacement(levels,n):
            for k in range(1,n+1):
                for b in range(1,n+1): V(p,k,b)
    print("A,F",A,F,"counts h>k, h=k, 0<h<k, h=0",checks,"total",sum(checks),flush=True)
    V.cache_clear()
```

## 2. 首扫和复核共存

日志（`verification-joint.log`） 共 3,021,538 次规则指定动作与全动作最优值的比较，包括并列时的多个检查。概率为六分格，候选数至多 6。已有资格但低于阈值的项可按未查不能返回处理。状态包含两个队列的所有可能重数组合。两个网格有重叠，不将它们相加当作独立样本。

```python
from functools import cache
from itertools import combinations_with_replacement as tuples
import sys
print(sys.version)
D=6
for A,F in [(2,1),(1,2),(1,0),(1,1),(3,5)]:
    types=[(x,1) for x in range(D,-1,-1) if (A+F)*x>=F*D]+[(x,0) for x in range(D,-1,-1)]
    count=[0]*5
    @cache
    def value(s,k,b):
        H=[i for i,(_,e) in enumerate(s) if e]
        h=len(H)
        base=sum((A+F)*s[i][0]-F*D for i in H[:k])
        if not b or not s or not k:return base*D**b
        q=[]
        for i,(p,e) in enumerate(s):
            rest=s[:i]+s[i+1:]
            q.append(p*(A*D**b+value(rest,k-1,b-1))+(D-p)*value(rest,k,b-1))
        best=max(*q,base*D**b)
        u=h if h<len(s) else None
        def ok(i,c):
            assert best==q[i],(A,F,s,k,b,i,c,q)
            count[c]+=1
        if h>=k:
            if h>k and (u is None or s[k][0]>=s[u][0]): ok(k,0)
            if u is not None and (A+F)*s[u][0]>=D*F and (h==k or s[k][0]<=s[u][0]): ok(u,1)
            if h==k and (u is None or (A+F)*s[u][0]<=D*F): ok(k-1,2)
        else:
            a=F*(D-s[h-1][0]) if h else -1
            d=A*s[u][0] if u is not None else -1
            if a>=d:ok(h-1,3)
            if d>=a:ok(u,4)
        return best
    for n in range(1,7):
        for s in tuples(types,n):
            for k in range(1,n+1):
                for b in range(1,n+1):value(s,k,b)
    print(A,F,"rule checks (outside old,new,inside,slack old,new)",*count,"total",sum(count),flush=True)
    value.cache_clear()
```

## 3. 解析算例、参考迁移和历史表格算术

日志（`verification-transfer.log`） 包括 24,960 个成对重评分检验、三项例子的 151 个权重比及交点核对、Main1 与简报转移数复算。例子的数值已除以 A，不含相同缺额项。下列检查与理论公式分别计算，不能从这些有限样例推断定理的普遍性。

```python
from fractions import Fraction as Q
from itertools import product, combinations
from functools import cache
def gain(y,s,k,A,F):
    return sum(A if y[i] else -F for i in s)-min(k,sum(y))
ids=range(3)
sets=[set(i for i in ids if j>>i&1) for j in range(8)]
labels=list(product((0,1),repeat=3))
cases=0
for k in range(4):
 for a,b in product(sets,repeat=2):
    if max(len(a),len(b))>k: continue
    for y,z in product(labels,repeat=2):
        for A,F in [(2,1),(2,5),(6,1)]:
            d=gain(y,a,k,A,F)-gain(y,b,k,A,F)-gain(z,a,k,A,F)+gain(z,b,k,A,F)
            assert d==(A+F)*sum(((i in a)-(i in b))*(y[i]-z[i]) for i in ids)
            assert abs(d)<=(A+F)*sum(y[i]!=z[i] for i in a^b)
            cases+=1
print('T33',cases,'paired comparisons')
p=(Q(3,5),Q(4,5),Q(1,5))
for t in range(151):
    r=Q(t,100)
    @cache
    def value(s,k,b):
        stop=sum(sorted([max(0,p[i]-r*(1-p[i])) for i in s if i!=2],reverse=True)[:k])
        if not k or not b or not s:return stop
        return max(stop,max(p[i]*(1+value(s-{i},k-1,b-1))+(1-p[i])*value(s-{i},k,b-1) for i in s))
    best=value(frozenset(ids),2,2)
    fixed=[]
    for x,y in combinations(ids,2):
        rest=set(ids)-{x,y}
        fixed.append(p[x]+p[y]+(1-p[x]*p[y])*sum(p[j]-r*(1-p[j]) for j in rest if j!=2))
    assert best==max(Q('1.504')-Q('.176')*r,Q('1.48')-Q('.08')*r,Q('1.4'))
    assert (best>max(fixed))==(Q(1,4)<r<1)
    if t in (0,25,50,100,150): print('T32',r,best,max(fixed),best-max(fixed))
print('T32 151 ratios OK')
for a,f in [(2,1),(2,5),(6,1)]: print('T35',a,f,(429-531)*a+(1145-944)*f)
print('brief gold,ref',1822+3981+2147+3208,3557+8621)
```
