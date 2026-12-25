# T38–T45 复核记录

> [归档说明](../../../../archive/README.md)　理论文件相对 `tmps/deciprobe-theory-20261223/`。

2026-12-23。主项目只读基准 `ce6a4f1f6faead6bdf0294d7cb268acb1e025650`，独立仓库 `d95421b`，简报 SHA-256 `f25be19b6b4b7a5393350e56e7bd2758500dbe3579fe2a32b0ca14d840636837`，末节 §10.5。接手时第二轮四份 Markdown 均未跟踪。下表记录修订前 SHA-256，初始 bundle 不含第二轮。

| 文件 | 修订前 SHA-256 |
|---|---|
| theorem.md | `d92186ba9e90b6b675af502b16634604aab38393d50a0fa9505dbaddfce8dd7c` |
| costs.md | `197c3d84c1ed17653461821db5e193a3b7c703556105cec96ef47557687f99dd` |
| checks.md | `d16c6cf63cd89bd54485b15d6492e05793ac1e9d92a3939a1a6f90601b6328cd` |
| summary.md | `e0253c0957d9afa5d1837550a08dfce9d222895fdaf964d8446b4bc4cd46156d` |

## 复核范围

在 CPython 3.13.5 下从 [checks.md](checks.md) 提取四段代码，以 `python3 -B` 分别运行，标准输出均逐字相同。包括五候选、四成员、预算断崖、11,520 组递推比较、816 组名额检查、450 个 Sturm 根计数及列出的边界数例。原网格只取无噪和固定误关率，且组费为逐项费的 1 或 2 倍。第 3 段的达标费用仅算两路线，第 4 段曲面只查代数。有限枚举没有替代一般证明。

| 命题 | 复核结论与更正 |
|---|---|
| T38 | 保留双差值。纯逐项可达最优不排除其他并列。补足时域和潜在门控条件，改正必关时逻辑覆盖的费用比较 |
| T39 | 保留前移充分条件。原达标例还有费用 $7/4$ 的直接策略。撤回六例都证明严格立即最优、规模最小的说法 |
| T40 | 原任意噪声结论为假。见下方五项反例。给出新的仿射交换证明，受限门控下删除前缀与组内最高先验的比较以及额外后向递推 |
| T41 | 原连续性与相邻异号不能排除同一名额的多根。用成功位置集合计数补证所有组宽，修正饱和名额的并列与组费算术 |
| T42 | 关组边际不能代替每次重查的条件后验。补归纳，区分理想选择性门控与能从实际读出实施的规则 |
| T43 | 证明通用计数谱可恢复。界对给定矩约束紧，两个单独价值区间交叠不足以断定动作不可识别。补充多阳分层反例 |
| T44 | 区分真实最坏费用、预测和保守上界。等费替换只有弱支配。固定附加费才可直接平移预算，动态合批须另证模拟关系 |
| T45 | 强基线与付费信号（`round2/selection.md`） 给出单组未知门控下的精确选择和不可达下界。此处另用纯决策点凸包核对最坏遗憾 |

## 两个改变行动的反例

**T40 原前缀规则。** 见 [定理与修正](../../../../theory/mechanisms.md)。若先查 $4/5$，命中后保留 $9/10$ 作直查，未中后判组。若先查 $9/10$，也按相同分支选择，却少得 $1/200$ 期望 TP。最小组宽 2 即能失效。这里没有声称候选总数最小。

**T43 的更强反例。** 在 [Catalog](../../../../system/statistics/catalog.py) 的 0、1、至少 2 阳分层下，原反例 III 的单阳比例不同。现在取四成员组、五个独立组外项（概率各 $1/3$），组外与组独立，$c_g=c_0=1,B=5,K=3$，完美 OR。两环境以 $4/5$ 全空。其余质量在 A 全部给三阳，在 B 各半给二阳和四阳，给定个数后位置均匀。

两者均有组类质量 $(4/5,0,1/5)$，各类开关质量、按类汇总的正负成员期望数、成员边际 $3/20$、误开误关及成员漏阳率均相同。完美参考直接读出取 0、1 时，跳过的全是空组阴性。开组未截断均值均为 3，截断到三席后却分别为 3 和 $5/2$。两环境纯扫最优均为 $131/81$，A 判组得 $671/405$，B 判组得 $1261/810$，相对纯扫分别为 $+16/405$ 和 $-49/810$。这里比较的是上述总体摘要，若保留已核验开组的逐组记录就能区分，未断言所有可见历史同分布。

## 新增 CPU 核验

下面的代码只用 Python 标准库，无随机数。`exact` 按可见结果收缩相容世界，逐项比较所有首查与判组，不调用原四段的求解器。该核验固定无失败、尽力执行、强制开组全查、关组冻结。T45 的信号例将成本统一乘 2 后用整数预算，所列预算 8 和 7 分别对应可执行余额 4 和 3.5。最后独立比较纯信号规则与所有两点混合在遗憾对角线上的交点。

```python
from fractions import Fraction as F
from functools import cache
from itertools import product, combinations
from math import prod, comb

# 以剩余项和相容世界子集为状态。原子分支只按可见结果合并。
def exact(O, group, c, cg, B, K):
    m=len(O)
    rows=[(o+g,z,w*prod(p if i else 1-p for i,p in zip(o,O)))
          for o in product((0,1),repeat=m) for g,z,w in group if w]
    rows=[r for r in rows if r[2]]
    assert sum(r[2] for r in rows)==1
    n=len(rows[0][0])
    G=tuple(range(m,n))
    @cache
    def actions(I,R,b,k,gate):
        out={'stop':F(0)}
        if k==0:return out
        for a in (*R,'group'):
            branch={}
            if a=='group' and (not gate or not set(G)<=set(R)):continue
            for i in I:
                y,z,w=rows[i]
                key=(y[m:] if z else ()) if a=='group' else (y[a],)
                branch.setdefault(key,[]).append(i)
            removed=G if a=='group' else (a,)
            nxt=tuple(i for i in R if i not in removed)
            val=F(0)
            for obs,J in branch.items():
                cost=c*len(obs)+(cg if a=='group' else 0)
                if cost>b:break
                hit=min(k,sum(obs))
                val+=hit*sum(rows[i][2] for i in J)
                val+=max(actions(tuple(J),nxt,b-cost,k-hit,gate and a!='group').values())
            else:out[a]=val
        return out
    root=(tuple(range(len(rows))),tuple(range(n)),B,K)
    v0=max(actions(*root,False).values())
    allq=actions(*root,True)
    actions.cache_clear()
    return v0,allq

def law(P):
    for y in product((0,1),repeat=len(P)):
        yield y,prod(p if bit else 1-p for bit,p in zip(y,P))

def gated(P,op):
    return [(g,z,w*(op[sum(g)] if z else 1-op[sum(g)]))
            for g,w in law(P) for z in (0,1)]

def value(P,k):
    return sum(min(k,sum(y))*w for y,w in law(P))

h=F(1,2)
O=(F(9,10),F(4,5),h)
v,q=exact(O,gated((h,h),(F(1,5),0,1)),2,1,7,2)
assert [1000*t for t in (v,q['group'],q[0],q[1],max(q.values()))]==[1840,1833,1851,1856,1856]
print('T40 old',v,q['group'],q[0],q[1])

count=0
for O in [(h,F(1,3),F(1,4)),(1,h,0),(F(3,4),F(2,3),h,h)]:
    for P in [(F(3,4),F(2,3)),(1,h),(F(4,5),h,F(1,5))]:
        l=len(P)
        for op in [(0,)+(1,)*l,(F(1,5),F(3,4),F(1,4),0)[:l+1]]:
            group=gated(P,op)
            for cg,r,k in product((1,2),(1,2),range(1,5)):
                b=cg+2*l+2*r
                D,Q=exact(O,group,2,cg,b,k)
                dx=gx=wx=F(0)
                for bits,w in law(O[:r]):
                    hit=min(k,sum(bits))
                    d=k-hit
                    direct=value(sorted(O[r:]+P,reverse=True)[:l+cg//2],d)
                    close=value(O[r:r+l],d)
                    gate=sum(t*(min(d,sum(g)) if z else close) for g,z,t in group)
                    dx+=w*(hit+direct)
                    gx+=w*(hit+gate)
                    wx+=w*(hit+max(direct,gate))
                assert (D,Q['group'],max(Q.values()),Q[0])==(dx,gx,wx,wx)
                count+=1
print('T40 prefix',count)

# 直接按前后两半成功数聚合系数，与阈值证明的符号相核对。
count=0
for l in range(2,17):
    for r in range(1,l):
        for d in range(2,l+r+1):
            a=[comb(l,j)*min(j,d) for j in range(2*l+1)]
            for i,j in product(range(l+1),range(r+1)):
                loss=(min(i+j,d)-min(i,d))*comb(l,i)*comb(r,j)
                for t in range(l-r+1):
                    a[i+j+t]-=loss*comb(l-r,t)
            assert a[1]>0>a[l+1]
            signs=[x>0 for x in a if x]
            assert signs==sorted(signs,reverse=True)
            count+=1
print('T41 signs',count)

for counts in [(0,0,0,F(1,5),0),(0,0,F(1,10),0,F(1,10))]:
    group=[((0,)*4,0,F(4,5))]
    for j,w in enumerate(counts):
        if w:
            for S in combinations(range(4),j):
                group.append((tuple(int(i in S) for i in range(4)),1,w/comb(4,j)))
    v,q=exact((F(1,3),)*5,group,1,1,5,3)
    assert v==F(131,81) and q['group']==(F(671,405) if counts[3] else F(1261,810))
    assert q['group']-v==(F(16,405) if counts[3] else -F(49,810))
    print('T43 classes',v,q['group'])

for op in [(0,1,1),(1,1,1)]:
    for b in (8,7):
        v,q=exact((h,)*3,gated((F(1,4),)*2,op),2,2,b,2)
        assert v==(F(3,2) if b==8 else F(11,8))
        assert max(q.values())==v+(F(3,128) if b==8 and not op[0] else 0)
        print('T45',op[0],b,v,max(q.values()))
# 两环境误选损失，以线性规划的纯规则点和每条边与对角线的交点核验。
a,b=F(3,128),F(3,16)
assert F(8,9)*a*F(3,4)-F(1,9)*b*F(1,4)==F(1,96)
for alpha in (0,F(1,18),F(1,9)):
    v,q=exact((h,)*3,gated((F(1,4),)*2,(alpha,1,1)),2,2,8,2)
    assert q['group'] < v and max(q.values())-v==a*(1-9*alpha)
def regret(s):
    pts=[(a*(1-s*x-(1-s)*y),b*((1-s)*x+s*y)) for x,y in product((0,1),repeat=2)]
    vals=[max(p) for p in pts]
    for (u,v),(i,j) in combinations(pts,2):
        if (u-v)*(i-j)<0:
            t=(j-i)/(u-v+j-i)
            vals.append(t*u+(1-t)*i)
    return min(vals)
assert regret(h)==F(1,48) and regret(F(3,4))==F(3,176)
print('T45 minimax',regret(h),regret(F(3,4)))
```

标准输出如下。

```text
T40 old 46/25 1833/1000 1851/1000 232/125
T40 prefix 288
T41 signs 1920
T43 classes 131/81 671/405
T43 classes 131/81 1261/810
T45 0 8 3/2 195/128
T45 0 7 11/8 11/8
T45 1 8 3/2 3/2
T45 1 7 11/8 11/8
T45 minimax 1/48 3/176
```
