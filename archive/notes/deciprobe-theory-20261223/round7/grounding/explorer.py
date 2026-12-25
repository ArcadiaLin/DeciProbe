"""Offline sensitivity page using frozen estimates and 20 paid aggregate rows."""

import json
import re
from fractions import Fraction as Q
from pathlib import Path
from sys import argv

HERE = Path(__file__).resolve().parent
LABELS = ("0.8", "2", "4", "9")
WIDTHS = (1, 4, 8, 16, 32)
PROFILES = ("bal", "hp", "hr")


def estimates(rows, tiers):
    out = [
        "# T163 四档首判的可复算输入",
        "",
        "[模型与限制](README.md) · [登记条件](scope.md) · [交互图生成器](explorer.py)",
        "",
        "以下只列聚合量，不含候选身份、分数、测试结果或外部答案。所有四元组依次为 0.8B、2B、4B、9B。每种效用的每项预计增量相对留空，已按对应损失调整录取规则。来源为同题冻结目录。不同宽度共用这些增量。",
        "",
        "| 谓词 | 均衡 | 高精 | 高召回 |",
        "|---|---|---|---|",
    ]

    def entry(name, quads):
        out.append("| " + name + " | " + " | ".join(" ".join(map(str, q)) for q in quads) + " |")

    for name, r in rows.items():
        entry(
            name,
            [[r["points"][profile, 32]["points"][t][0] for t in tiers] for profile in PROFILES],
        )
    out.extend(
        [
            "",
            "第二张表为同样 32 项在所示同档宽度下全部直扫的模拟总费，单位为卡纳秒，逐笔向上取整。对每个数除以 32 再换算成秒即可得到每项均价。收益增量按每项给出。",
            "",
            "| 谓词 | 宽 1 | 宽 4 | 宽 8 | 宽 16 | 宽 32 |",
            "|---|---|---|---|---|---|",
        ]
    )
    for name, r in rows.items():
        entry(
            name,
            [[32 * 10**9 * r["points"]["bal", w]["points"][t][1] for t in tiers] for w in WIDTHS],
        )
    return "\n".join(out) + "\n"


def data():
    index = {}
    for line in (HERE / "estimates.md").read_text().splitlines():
        if not re.match(r"^\| [a-z0-9_]+ \|", line):
            continue
        key, *quads = line[2:-2].split(" | ")
        item = index.setdefault(key, {})
        mode = {3: "g", 5: "c"}[len(quads)]
        assert mode not in item
        item[mode] = [s.split() for s in quads]
        assert all(len(xs) == 4 for xs in item[mode])
    assert len(index) == 27
    leaders = {}
    source = (HERE / "tables.md").read_text()
    for name, record in index.items():
        assert max(map(int, record["c"][0])) > 0
        vector = []
        for g in record["g"]:
            values = list(map(Q, g))
            assert max(values) == values[-1] > 0
            champion = []
            for c in record["c"]:
                assert min(map(int, c)) > 0
                rates = [x / int(y) for x, y in zip(values, c, strict=True)]
                assert rates.count(max(rates)) == 1
                champion.append(LABELS[rates.index(max(rates))])
            vector.append(" → ".join(champion))
        leaders[name] = vector
        assert "| " + name + " | " + " | ".join(vector) + " |" in source.replace("☆", "")
    assert sum(len({v.split()[-1] for v in a}) > 1 for a in leaders.values()) == 13
    from .contrast import attach

    attach(index, source)
    return index


def page():
    return HTML.replace("___TABLE___", json.dumps(data(), separators=(",", ":")))


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    if argv[1:] == ["--html"]:
        print(page(), end="")
    elif argv[1:] == ["--estimates"]:
        from .tariffs import TIERS, all_curves

        print(estimates(all_curves(), TIERS), end="")
    elif argv[1:]:
        raise SystemExit("options: --html, --estimates")
    else:
        assert "___TABLE___" not in page()
        print("T163 offline explorer verified, 405 aggregate choices")


HTML = r"""<!DOCTYPE html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>DeciProbe · 首判档位与费用</title>
<style>
:root{font:15px/1.55 system-ui,"Noto Sans CJK SC",sans-serif;color:#102e3e;background:#f5f5ef;--sea:#005d62;--f:#f5f5ef;--mut:#536877;--edge:#d8e1df}
body{margin:auto;max-width:1100px;padding:26px 4vw}*{box-sizing:border-box}
header,.row{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
header{color:var(--sea);font:bold 13px ui-monospace,monospace;letter-spacing:1px;border-bottom:1px solid #a4b7b6;padding:4px 0 16px}
h1{font-size:clamp(26px,4vw,39px);letter-spacing:-.04em;line-height:1.25;margin:25px 0 9px}
h2{font-size:17px;margin:0 0 10px}p{margin:4px 0 13px;color:var(--mut)}
section{background:white;border:1px solid var(--edge);border-radius:14px;padding:20px;margin-top:15px;min-width:0}
main{display:grid;grid-template-columns: minmax(280px, 34%) 1fr;gap:15px}
label{display:block;font-weight:600;font-size:14px;margin:5px 0}select,button,input{font:inherit;cursor:pointer;accent-color:var(--sea)}
select,button{background:white;color:#172f40;border:1px solid #b6c7c7;border-radius:7px;padding:6px 10px}
select,input[type=range]{width:100%;margin:0 0 8px}select{min-height:39px}button:hover,button:focus{border-color:var(--sea);background:#e0f3ef}
output{float:right;color:var(--sea);font-variant-numeric:tabular-nums}
.duo{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.note{font-size:13px;color:var(--mut)}.card{padding:12px 14px;background:#e3f3ed;border-radius:10px;color:#00574c}
.card+div{color:#884519;background:#fff1e0}.card strong{display:block;font-size:26px;font-weight:680;line-height:1.4}
svg{display:block;width:100%;height:auto;margin:6px 0;font:14px system-ui,sans-serif}
#legend{display:flex;gap:16px;flex-wrap:wrap;margin:0 0 10px;font-size:13px}
.dot{display:inline-block;vertical-align:middle;width:11px;height:11px;border-radius:8px;margin-right:4px}
.wrap{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums;text-align:right}
td,th{border-bottom:1px solid #e8eeed;padding:9px 10px}th{font-size:13px;color:#476071}th:first-child,td:first-child{text-align:left}
td button{padding:6px 10px;min-width:48px;width:100%;font-weight:600}
td button[aria-current=true]{box-shadow:0 0 0 2px var(--sea);background:#dcf1eb}
#bands{margin-top:18px;border-top:1px solid #e1e8e8;padding-top:15px}
#rail{position:relative;margin:16px 0 8px;height:13px;background:#e1e8e8;border-radius:6px}
#rail span{position:absolute;height:100%;border-radius:2px}
#rail mark{position:absolute;background:#122f3d;width:3px;top:-6px;bottom:-6px;outline:1.5px solid #fff}
#ranges{display:flex;gap:14px;flex-wrap:wrap;font-size:14px;margin:14px 0 5px}
#context{background:#f1f5f8;padding:12px 14px;border-radius:9px;min-height:64px;font-size:14px}
footer{font-size:13px;color:var(--mut);padding:16px 2px 30px}
@media(max-width:770px){main{grid-template-columns:1fr;gap:0}body{padding:14px 12px}section{padding:14px}.duo{gap:8px}.card{padding:10px}.card strong{font-size:21px}td,th{padding:7px}}
</style></head>
<body><header><span>DeciProbe　/　T163</span><span>MAIN4　·　CAL　/　A800</span></header>
<h1>首判选哪一档，取决于怎样计价</h1>
<p>同批 32 项只选一档。比较单位费用的增量和达到质量线的最低费用。可切换到五个已付小样，检查目录和判别结果的差别。</p>
<main>
<section>
<div class="row"><h2>查询条件</h2><button id="reset">恢复原价</button></div>
<label for="basis">比较依据</label><select id="basis"><option value="0">冻结目录与报价 · 27 题</option><option value="1">已付小样与同域报价 · 5 题</option></select>
<label for="task">谓词</label><select id="task"></select>
<div class="duo"><div><label for="profile">效用</label><select id="profile"><option value="0">均衡</option><option value="1">高精</option><option value="2">高召回</option></select></div>
<div><label for="width">同档宽度</label><select id="width"></select></div></div>
<div id="paired" hidden><label for="eta">小样增量权重 <output id="wt"></output></label><input id="eta" type="range" min="0" max="1000" value="1000"><p class="note" id="panelNote"></p></div>
<label for="epsilon">允许相对损失 <output id="et"></output></label><input id="epsilon" type="range" min="0" max="1000" value="60">
<p class="note" id="lossNote"></p>
<label for="which">只调整这一档的费用</label><select id="which"></select>
<label for="scale">原报价的倍数 <output id="st"></output></label><input id="scale" type="range" min="1" max="200" value="100">
<div id="context" aria-live="polite"></div>
</section>
<section>
<div class="duo" aria-live="polite">
<div class="card">单位费用增量最高<strong id="winner"></strong><span id="density"></span></div>
<div class="card">达标最便宜<strong id="accepted"></strong><span id="fee"></span></div>
</div>
<div class="wrap"><svg id="chart" role="img" aria-label="横轴为每项模拟费用，纵轴为相对留空的增量。虚线为质量要求。详细值见下表。" viewBox="0 0 610 294" style="min-width:365px"></svg></div>
<div id="legend"></div><div class="note">横轴为每项模拟卡毫秒。纵轴为增量 G。橙色虚线是质量线，过原点的绿线斜率对应最高收益密度。档位是离散选项。</div>
<div id="bands" hidden>
<h2>小样权重改变时，哪档单位费用增量最高</h2>
<div class="note">左端为目录，右端为小样。竖线为当前权重，色带按精确交点划分。</div>
<div id="rail" aria-hidden="true"></div><div id="ranges"></div>
<div class="note" id="extra"></div>
</div>
</section>
</main>
<section><h2>同一档位在三个目标下的表现</h2>
<div class="wrap"><table><thead><tr><th>档位</th><th>每项增量 G</th><th>卡毫秒 / 项</th><th>增量 / 卡秒</th><th>相对损失</th><th>是否达标</th><th>支持单价 λ</th></tr></thead><tbody id="rows"></tbody></table></div>
<p class="note" style="margin-top:10px">支持单价是 G − λ × 每项卡秒 取最大值的 λ 区间，包含端点，也与留空比较。没有支持价格的档位仍可能最省费。数表显示近似值，比较使用有理数。</p>
</section>
<section><h2 id="matrixTitle"></h2><p class="note" id="matrixNote"></p>
<div class="wrap"><table><thead><tr id="matrixHead"></tr></thead><tbody id="matrix"></tbody></table></div>
</section>
<footer>使用 Main4 冻结校准目录、校准区请求长度和 A800 模拟价表。增量相对留空，9B 直接判断为参考。放缩只作用于指定档位的费用。27 题按同题边际估值。五个已付小样是离线诊断，所有回执在比较前已结算。不同身份组不能视作配对预测。图中没有实机速度、外部标签或独立收益检验。详情见第七轮 T163。</footer>
<script>
"use strict";
const table=___TABLE___;
const $=id=>document.getElementById(id), tier=['0.8B','2B','4B','9B','留空'], profiles=['均衡','高精','高召回'], widths=[1,4,8,16,32];
const ink=['#006859','#2057a5','#bd5939','#70469a','#405765'];
const Q=(a,b=1n)=>b<0n?[-a,-b]:[a,b],read=s=>Q(...s.split('/').map(BigInt)),nil=Q(0n),
    sub=([a,b],[c,d])=>Q(a*d-b*c,b*d), div=([a,b],[c,d])=>Q(a*d,b*c),
    mul=([a,b],[c,d])=>Q(a*c,b*d),cmp=(u,v)=>Math.sign(Number(sub(u,v)[0])),dec=([a,b])=>Number(a)/Number(b);
const max=(u,v)=>cmp(u,v)>0?u:v,fmt=(z,n=4)=>Number.isFinite(z)?Number(z.toPrecision(n)).toString():'∞';
function points(record,p,w,t,s,eta=null){
    const v=record.g[p].map((x,i)=>{
        const price=(eta===null?record.c[w]:record.panel.c)[i];
        const c=Q(BigInt(price)*BigInt(i===t?s:100),3200000000000n);
        const g=eta===null?read(x):sub(read(x),mul(sub(read(x),read(record.panel.g[p][i])),Q(BigInt(eta),1000n)));
        return {i,g,c,d:div(g,c)};
    });
    return [...v,{i:4,g:nil,c:nil,d:nil}];
}
function support(v,all){
    let lo=nil,hi=null;
    for(const u of all){
        const z=cmp(u.c,v.c);
        if(!z){ if(cmp(u.g,v.g)>0)return '无';continue; }
        const x=div(sub(u.g,v.g),sub(u.c,v.c));
        if(z>0)lo=max(lo,x);
        else if(!hi||cmp(x,hi)<0)hi=x;
    }
    if(hi&&cmp(lo,hi)>0)return '无';
    return '['+fmt(dec(lo))+', '+(hi?fmt(dec(hi))+']':'∞)');
}
function best(all,key,sign=1){
    const peak=all.reduce((a,b)=>cmp(a[key],b[key])*sign>=0?a:b);
    return all.filter(x=>cmp(x[key],peak[key])===0);
}
const names=all=>all.map(x=>tier[x.i]).join(' / '),dot=i=>'<span class="dot" style="background:'+ink[i]+'"></span>';
function intervals(rec,p,a,s){
    const u=points(rec,p,4,a,s,0),v=points(rec,p,4,a,s,1000);
    const one=Q(1n),parts=[];
    for(let i=0;i<4;i++){
        let lo=nil,hi=one;
        for(let j=0;j<5;j++){
            const x=sub(u[i].d,u[j].d),y=sub(v[i].d,v[j].d);
            if(cmp(x,nil)<0&&cmp(y,nil)<0){hi=Q(-1n);break;}
            if(cmp(x,nil)<0)lo=max(lo,div(x,sub(x,y)));
            if(cmp(y,nil)<0){
                const cut=div(x,sub(x,y));if(cmp(hi,cut)>0)hi=cut;
            }
        }
        if(cmp(hi,lo)>=0)parts.push({i,lo,hi});
    }
    return parts.sort((x,y)=>cmp(x.lo,y.lo));
}
function paint(all,bar,leader){
    const width=505,height=230;
    const xm=Math.max(...all.map(v=>dec(v.c)))*1.08,
        bottom=Math.min(...all.map(v=>dec(v.g)))*1.1,top=cmp(all[3].g,nil)>0?1.13*dec(all[3].g):(-bottom||1)/10;
    const X=x=>77+x*width/xm,Y=y=>20+(top-y)*height/(top-bottom);
    function line(x1,y1,x2,y2,color,dash=''){
        return '<line stroke="'+color+'" stroke-width="1.3" stroke-dasharray="'+dash+'" x1="'+X(x1)+'" y1="'+Y(y1)+'" x2="'+X(x2)+'" y2="'+Y(y2)+'"/>';
    }
    function label(x,y,s,align){
        return '<text x="'+x+'" y="'+y+'" fill="#395165" text-anchor="'+align+'">'+s+'</text>';
    }
    let svg='';
    for(let i=0;i<5;i++){
        const t=bottom+i*(top-bottom)/4,x=xm*i/4;
        svg+=line(0,t,xm,t,'#e1e8e8')+label(65,Y(t)+5,fmt(t,3),'end');
        svg+=label(X(x),276,fmt(x*1000,3),'middle');
    }
    const d=dec(leader.d),xe=d>0?Math.min(xm,top/d):0;
    svg+=line(0,0,xm,0,'#879ba6')+line(0,dec(bar),xm,dec(bar),'#c76b00','6 4')+line(0,0,xe,xe*d,'#087362');
    for(const v of all.slice(0,4)){
        svg+='<circle cx="'+X(dec(v.c))+'" cy="'+Y(dec(v.g))+'" r="7" fill="'+ink[v.i]+'" stroke="#fff" stroke-width="2"><title>'+tier[v.i]+' · '+fmt(dec(v.g),5)+'</title></circle>';
    }
    $('chart').innerHTML=svg;
}
function refresh(){
    const panel=$('basis').value==='1',task=$('task');
    if(task.dataset.kind!==$('basis').value){
        const keys=Object.keys(table).filter(k=>!panel||table[k].panel);
        options('task',keys,keys.includes(task.value)?task.value:panel?'biodex_reaction':'ag_business');
        task.dataset.kind=$('basis').value;
    }
    if(panel)$('width').value='4';
    $('width').disabled=panel;
    $('paired').hidden=!panel;
    const rec=table[task.value],p=+$('profile').value,w=+$('width').value;
    const a=+$('which').value,s=+$('scale').value,e=+$('epsilon').value,eta=panel?+$('eta').value:null;
    const all=points(rec,p,w,a,s,eta),ref=all[3].g,positive=cmp(ref,nil)>0;
    const bar=mul(ref,Q(BigInt(1000-e),1000n)),valid=v=>cmp(v.g,bar)>=0;
    const top=best(all,'d'),ok=best(all.filter(valid),'c',-1);
    if(panel){
        $('wt').textContent=(eta/10).toFixed(1)+'%';
        $('panelNote').textContent='32 项中有 '+rec.panel.n+' 个参考阳性。固定面板报价，0% 用冻结目录增量，100% 用已付判别增量，中间值只做敏感性分析。';
    }
    $('epsilon').disabled=!positive;
    $('lossNote').textContent=positive?'相对 9B 增量的容限。取 100% 时允许留空。这里没有 LIMIT 或覆盖义务。':
        '参考增量为零，无法归一化。按至少达到零增量比较，允许留空。';
    $('winner').textContent=positive?names(top):'无正增量';
    $('density').textContent=positive?fmt(dec(top[0].d),5)+' 增量 / 卡秒':'留空无需收费';
    $('accepted').textContent=names(ok);
    $('fee').textContent=fmt(dec(ok[0].c)*32000,5)+' 卡毫秒 / 32 项';
    $('et').textContent=positive?(e/10).toFixed(1)+'%':'不适用';
    $('st').textContent=(s/100).toFixed(2)+' ×';
    const base=points(rec,p,w,a,100,eta);
    const rival=best(base.filter(v=>v.i!==a),'d')[0],target=base[a];
    $('context').textContent=tier[a]+(cmp(target.g,nil)<=0?' 增量非正，单独降价不能让它严格胜过留空。':
        cmp(rival.d,nil)<=0?' 是唯一正增量档，有限正价下密度领先。':
        ' 价格为原价的 '+fmt(dec(div(target.d,rival.d)),5)+' 倍时，收益密度与 '+tier[rival.i]+' 打平。低于此值才严格领先。');
    paint(all,bar,top[0]);
    $('bands').hidden=!panel;
    if(panel){
        const parts=intervals(rec,p,a,s).filter(t=>cmp(t.lo,t.hi)<0);
        const pct=x=>fmt(100*dec(x),5)+'%';
        $('rail').innerHTML=parts.map(x=>'<span style="left:'+100*dec(x.lo)+'%;width:'+100*dec(sub(x.hi,x.lo))+'%;background:'+ink[x.i]+'"></span>').join('')+
            '<mark style="left:calc('+eta/10+'% - 1.5px)"></mark>';
        $('ranges').innerHTML=parts.map(x=>'<span>'+dot(x.i)+tier[x.i]+'　'+pct(x.lo)+' – '+pct(x.hi)+'</span>').join('');
        $('extra').textContent=rec.panel.n?'交点处允许并列。仅显示有正长度的区间，数值经舍入。':'只在权重小于 100% 时适用。小样没有参考阳性，最右端没有正增量档。';
    }
    $('rows').innerHTML=all.map(v=>'<tr><td>'+dot(v.i)+tier[v.i]+'</td><td>'+fmt(dec(v.g),6)+'</td><td>'+fmt(1000*dec(v.c),5)+'</td><td>'+(v.i===4?'—':fmt(dec(v.d),5))+'</td><td>'+(positive?fmt(100*dec(div(sub(ref,v.g),ref)),5)+'%':'—')+'</td><td>'+(valid(v)?'达标':'未达')+'</td><td>'+support(v,all)+'</td></tr>').join('');
    $('matrixTitle').textContent=panel?'同一档位价格下，增量来源会改变首选吗':'按效用和批宽查看收益密度最高的档位';
    $('matrixNote').textContent=panel?'点击权重可切换。报价固定为小样单波费用，沿用上方的放缩。小样权重没有统计置信度含义。':'点击任一格切换条件。所有格子都使用上方指定的价格倍数。';
    const columns=panel?[0,250,500,750,1000]:widths;
    $('matrixHead').innerHTML='<th>'+(panel?'效用 ＼ 小样权重':'效用 ＼ 宽度')+'</th>'+columns.map(x=>'<th>'+(panel?x/10+'%':x)+'</th>').join('');
    $('matrix').innerHTML=profiles.map((name,j)=>'<tr><td>'+name+'</td>'+columns.map((x,i)=>{
        const winners=best(points(rec,j,panel?4:i,a,s,panel?x:null),'d');
        const empty=cmp(winners[0].d,nil)<=0;
        return '<td><button data-p="'+j+'" data-w="'+i+'" aria-current="'+(p===j&&(panel?x===eta:w===i))+'" style="color:'+ink[empty?4:winners[0].i]+'">'+(empty?'无正增量':names(winners))+'</button></td>';
    }).join('')+'</tr>').join('');
}
function options(id,names,at){
    $(id).innerHTML=names.map((v,i)=>'<option value="'+(id==='task'?v:i)+'">'+v+'</option>').join('');
    $(id).value=at;
}
options('task',Object.keys(table),'ag_business');
options('width',widths,'4');
options('which',tier.slice(0,4),'2');
$('legend').innerHTML=tier.slice(0,4).map((v,i)=>'<span>'+dot(i)+v+'</span>').join('');
document.addEventListener('input',refresh);
$('reset').addEventListener('click',()=>{$('scale').value='100';refresh()});
$('matrix').addEventListener('click',e=>{
    const v=e.target.dataset;
    if(v.p!==undefined){
        $('profile').value=v.p;
        if($('basis').value==='1')$('eta').value=String(+v.w*250);else $('width').value=v.w;
        refresh();
    }
});
refresh();
</script></body></html>
"""


if __name__ == "__main__":
    main()
