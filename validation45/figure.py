from pathlib import Path
import csv, math, html
ROOT=Path(__file__).resolve().parent
with (ROOT/'segment_results.csv').open(encoding='utf8') as inp:
    rows=list(csv.DictReader(inp))
rows.sort(key=lambda row:-float(row['global_ct_mae']))
W,H=1100,1450
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
     '<title>CT sampling error for the other 45 PHerc0500P2 segments</title>',
     '<desc>Each row is one segment. The local map reduces mean absolute error on 44 of 45 segments.</desc>',
     '<rect width="100%" height="100%" fill="#fcfbf6"/>']
dark='#183333'
base='#957960'
local='#006d67'
dim='#415b61'
bad='#ac4025'

def text(x,y,s,size=14,c=dark,anchor="start",heavy=400):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{heavy}" text-anchor="{anchor}" font-family="Segoe UI,Arial,sans-serif" fill="{c}">{html.escape(s)}</text>')
def line(x,y,a,b,color,w=1):
    svg.append(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{color}" stroke-width="{w}"/>')
def circle(x,y,c):
    svg.append(f'<circle cx="{x}" cy="{y}" r="4.3" fill="{c}" stroke="#ffffff" stroke-width="0.8"/>')
def xx(v):
    return 216+(math.log10(v)+3.2)*134

text(42,39,'PHerc0500P2   /   9.362 µm   /   DIRECT LOOKUP',14,local,heavy=700)
text(42,82,'CT sampling error fell on 44 of 45 segments',34,dark,heavy=700)
text(42,114,'Absolute gray error on a 0–255 scale, averaged per segment. Smaller values are better. Axis is logarithmic.',17,dim)
circle(48,146,base)
text(61,151,'Single median spacing',15,base)
circle(280,146,local)
text(293,151,'Local spacing',15,local)
circle(466,146,bad)
text(479,151,'Local error increased',15,bad)
line(42,171,1060,171,dark)
for j in range(len(rows)):
    y=223+25*j
    if j%2==0:svg.append(f'<rect x="35" y="{y-13}" width="1030" height="25" fill="#f0f3ed"/>')
for tick in [.001,.01,.1,1,10]:
    x=xx(tick)
    line(x,206,x,1336,'#cedad4')
    text(x,195,str(tick),13,dim,'middle')
text(45,195,'Segment',14,dim,heavy=700)
for x,label in [(865,'Single'),(960,'Local'),(1052,'Probes')]:text(x,195,label,14,dim,'end',700)
for j,row in enumerate(rows):
    a=float(row['global_ct_mae'])
    b=float(row['local_ct_mae'])
    assert 220<min(xx(a),xx(b)) and max(xx(a),xx(b))<807
    x=xx(a)
    z=xx(b)
    y=223+25*j
    color=local if b<a else bad
    if color==bad:svg.append(f'<rect x="35" y="{y-13}" width="1030" height="25" fill="#ffe2d5"/>')
    text(45,y+5,row['segment'],14,dark if b<a else color,heavy=400 if b<a else 700)
    line(x,y,z,y,'#9aa9a0' if b<a else bad,2)
    circle(x,y,base)
    circle(z,y,color)
    text(865,y+5,f'{a:.4f}',14,base,'end')
    text(960,y+5,f'{b:.4f}',14,color,'end',600)
    text(1052,y+5,row['probes'],14,dim,'end')
line(42,1344,1060,1344,dark)
text(42,1371,'5,164 matched interior probes across 42 CT blocks. Colors compare the two methods within each row.',15,dark,heavy=600)
text(42,1398,'A probe targets a point four voxels along a 3D chord inside an input triangle. This checks consistency with the input mesh.',14,dim)
text(42,1424,'Vesuvius Challenge, Giorgio Angelotti et al. • Derived data CC BY-NC 4.0 • Script and table included in this folder.',13,dim)
svg.append('</svg>')
(ROOT/'interior-errors.svg').write_text('\n'.join(svg)+'\n',encoding='utf8',newline='\n')
