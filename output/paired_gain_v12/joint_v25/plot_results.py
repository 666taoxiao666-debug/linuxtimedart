"""Render the locked development comparisons using a CJK font."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

folder = Path(__file__).resolve().parent
records = json.loads((folder/"rounds/results.json").read_bytes())["scores"]
fonts = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
family = next(f for f in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if f in fonts)
plt.rcParams.update({"font.family":family,
                     "font.size":10.5, "text.color":"#183549","axes.unicode_minus":False})
ink, blue, teal, rust, grid = "#16384f", "#315ab1", "#008174", "#b94731", "#e1e7ec"
fig = plt.figure(figsize=(12.2,6.6),dpi=160)
fig.text(.053,.925,"四小时联合预测    |    三场收益与 HoT 高功率漂移",fontsize=18,weight="bold")
fig.text(.054,.866,"V2 开发回放  ·  35,510 个机组窗  ·  纵轴为 V22 变差评分减候选评分，单位为百万分之一，正值表示改善",color="#425e72",fontsize=11)
left = fig.add_axes([.078,.216,.37,.487])
right = fig.add_axes([.57,.216,.38,.487])
for ax in (left,right):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=grid,lw=.9)
    ax.axhline(0,color=ink,lw=1.2)
    ax.tick_params(length=0,pad=8,labelcolor="#29475a")
left.set_title("V27 相对 V22 的改善",loc="left",fontsize=13,pad=40,weight="bold")
right.set_title("HoT 各功率段对总体改善的贡献",loc="left",fontsize=13,pad=40,weight="bold")
for g,offset,color,marker,label in (("v15",-.13,blue,"o","V15 底座"),("strong",.13,teal,"D","强连续底座")):
    for j,farm in enumerate(("Kelmarsh","Penmanshiel","HoT")):
        r = records[g][farm]["v27"]["v22"]["vs"]
        lo,hi = [v*1e6 for v in r["d7"]]
        mean = r["mean"]*1e6
        left.errorbar(j+offset,mean,yerr=[[mean-lo],[hi-mean]],color=color,capsize=5,
                      fmt=marker,markersize=7,lw=2,label=label if j==0 else None)
        left.text(j+offset,hi+19,f"{mean:.0f}",ha="center",color=color,fontsize=10)
left.set_xticks(range(3),["Kelmarsh","Penmanshiel","HoT"])
left.set_ylim(-40,680)
left.set_yticks([0,150,300,450,600])
left.set_xlim(-.45,2.45)
left.legend(loc="lower left",bbox_to_anchor=(-.035,1.006),ncol=2,frameon=False,
            borderaxespad=0,handletextpad=.25,columnspacing=1.4,fontsize=10)
hot = records["v15"]["HoT"]["contributions"]
for i,v in enumerate(("v24","v25","v26","v27")):
    high, other = [hot[tag][v]["contribution"]["mean"]*1e6 for tag in ("high","other")]
    right.bar(i,other,.5,color=teal)
    right.bar(i,high,.5,bottom=max(other,0) if high>0 else 0,color=rust)
    net = high+other
    right.scatter(i,net,color=ink,s=49,edgecolor="white",zorder=3)
    right.annotate(f"{net:+.0f}",(i,max(net,other) if net>0 else high),xytext=(0,10 if net>0 else -14),
                   ha="center",textcoords="offset points",fontsize=11,weight="bold")
right.set_xticks(range(4),["V24","V25","V26","V27"])
right.set_yticks([-1200,-900,-600,-300,0,300])
right.set_ylim(-1370,550)
right.set_xlim(-.5,3.5)
handles = [Line2D([],[],marker=m,color=c,linestyle="none",markersize=8,label=tag)
           for m,c,tag in (("s",rust,"高功率"),("s",teal,"其余功率"),("o",ink,"总体"))]
right.legend(handles=handles,loc="lower left",bbox_to_anchor=(-.035,1.006),frameon=False,ncol=3,
             borderaxespad=0,handletextpad=.25,columnspacing=1.2,fontsize=10)
fig.text(.053,.105,"左图误差线为按起报配对的 7 日时间块 95% 区间。右图使用 V15 底座，高功率指起报实测功率达到额定的 94%。",color="#38566b")
summary = records["v15"]["HoT"]
share = summary["diagnostics"]["high"]["n"]/summary["v27"]["rows"]
def amounts(tag):
    first,last = [hot[tag][v]["contribution"]["mean"]*1e6 for v in ("v24","v27")]
    return f"从 {first:+,.0f} 变为 {last:+,.0f}".replace("-","−")
note = f"HoT 高功率段占 {share:.1%}。其总体贡献{amounts('high')}，其余功率段的贡献{amounts('other')}。"
fig.text(.053,.060,note,color="#38566b")
fig.savefig(folder/"comparison.png",facecolor="white")
