"""Generate an offline HTML report with cell-level error maps and CT measurements."""
from pathlib import Path
import json
import numpy as np
from regrid import complete, lengths, read_mesh

ROOT = Path(__file__).resolve().parent
COLORS = ['#14716b','#79b4a9','#e9ce81','#d57b44','#963f30','#b6b9bd']
LABELS = ['under 2%', '2–5%', '5–10%', '10–20%', '20% or more','excluded']


def diagram(e,accepted,full):
    # The raster is cell-indexed, with color runs represented by SVG paths.
    labels = np.where(full,np.where(accepted,np.digitize(e,[2,5,10,20]),5),-1)
    paths = [[] for _ in COLORS]
    for y,row in enumerate(labels):
        changes = np.flatnonzero(np.diff(np.r_[-1,row,-1]))
        for x,end in zip(changes[:-1],changes[1:]):
            if row[x] >= 0:
                paths[row[x]].append(f'M{x} {y}h{end-x}v1H{x}z')
    content = ''.join(f'<path fill="{color}" d="{"".join(commands)}"/>'
                      for color,commands in zip(COLORS,paths))
    return f'<svg viewBox="0 0 {full.shape[1]} {full.shape[0]}" shape-rendering="crispEdges">{content}</svg>'


def section(key,title):
    root = ROOT/'results'/key
    info = json.loads((root/'metrics.json').read_text(encoding='utf8'))
    ct = json.loads((root/'ct_reserved.json').read_text(encoding='utf8'))
    p,_ = read_mesh(ROOT/'data'/key)
    with np.load(root/'correspondence.npz',allow_pickle=False) as arc:
        uv,keep = arc['destination_xy'].astype(float),arc['accepted']
    dist = lengths(p)[...,4:]
    full = complete(p)
    panels = ''
    for label,den,measure in [('Single scale',info['median_step'],'global_median_same_cells'),
                              ('Local map',info['output_step']*lengths(uv)[...,4:],'local_uv_same_cells')]:
        pct = 100*np.abs(dist/np.maximum(den,1e-12)-1)
        p90 = info['absolute_diagonal_pitch_error_pct'][measure]['p90']
        panels += f'<figure><figcaption>{label} <b>{p90:.2f}% P90</b></figcaption>'
        panels += diagram(pct.max(-1),keep,full)+'</figure>'
    rows = ''
    for tile in ct['tiles']:
        m = tile['gray_mae']
        cells = ''.join(f'<td class="{"warn" if m[k]>m["global_median"] else ""}">{m[k]:.3f}</td>'
                        for k in ('global_median','local_map','exported'))
        rows += f'<tr><td>{tile["zyx"].replace("_"," / ")}</td><td>{tile["n"]}</td>{cells}</tr>'
    avg = ''.join(f'<td>{ct["ct_absolute_gray_error_0_255"][k]["mean"]:.3f}</td>'
                  for k in ('global_median','local_map','exported'))
    return f"""<section><h2>{title}</h2>
    <p>{info['fitted_cells']:,} of {info['source_cells']:,} source cells retained for the fit.
    The exported mesh has {info['area_pct_of_all']:.1f}% of the original triangulated area.</p>
    <div class="maps">{panels}</div>
    <h3>CT samples on 11 reserved blocks</h3>
    <div class="table"><table><thead><tr><th>Block (z / y / x)</th><th>Probes</th>
    <th>Single scale</th><th>Local map</th><th>Export</th></tr></thead>
    <tbody>{rows}</tbody><tfoot><tr><th>All probes</th><td>{ct['ct_probes']:,}</td>{avg}</tr></tfoot>
    </table></div></section>"""


def export_svg():
    """Vector comparison for the project page, in original cell coordinates."""
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="424" viewBox="0 0 920 424">',
           '<rect width="920" height="424" fill="#faf9f5"/>',
           '<g font-family="sans-serif" fill="#182f3b">',
           '<text x="20" y="31" font-size="20">PHerc0500P2 · diagonal pitch error</text>',
           '<text x="20" y="54" font-size="13">Each cell shows its larger error. P90 pools both diagonals on the same accepted cells.</text>']
    for slot,key in enumerate(('native','t2')):
        directory = ROOT/'results'/key
        src,_ = read_mesh(ROOT/'data'/key)
        info = json.loads((directory/'metrics.json').read_text(encoding='utf8'))
        with np.load(directory/'correspondence.npz',allow_pickle=False) as arc:
            uv,keep = arc['destination_xy'].astype(float),arc['accepted']
        actual = lengths(src)[...,4:]
        for j,(label,den,measure) in enumerate([
                ('single scale',info['median_step'],'global_median_same_cells'),
                ('local map',info['output_step']*lengths(uv)[...,4:],'local_uv_same_cells')]):
            x = 20 + 224*(slot*2+j)
            name = ['Original','T2'][slot]
            err = np.abs(actual/np.maximum(den,1e-12)-1)*100
            chart = diagram(err.max(-1),keep,complete(src))
            svg.append(f'<text x="{x}" y="88" font-size="15">{name} · {label}</text>')
            p90 = info['absolute_diagonal_pitch_error_pct'][measure]['p90']
            svg.append(f'<text x="{x}" y="110" font-size="17" font-weight="bold" fill="#00645d">{p90:.2f}% P90</text>')
            svg.append(f'<rect x="{x}" y="122" width="202" height="250" fill="#fff"/>')
            svg.append(chart.replace('<svg ',f'<svg x="{x}" y="122" width="202" height="250" '))
    for i,(color,label) in enumerate(zip(COLORS,LABELS)):
        x = 20+145*i
        svg.append(f'<rect x="{x}" y="391" width="14" height="14" fill="{color}"/>')
        svg.append(f'<text x="{x+20}" y="403" font-size="14">{label}</text>')
    svg.append('</g></svg>')
    (ROOT/'spacing.svg').write_text('\n'.join(svg),encoding='utf8')


if __name__ == '__main__':
    export_svg()
    legend = ''.join(f'<span><i style="background:{c}"></i>{t}</span>' for c,t in zip(COLORS,LABELS))
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>PHerc0500P2 · Local spacing and CT sampling</title>
    <style>
    body{max-width:880px;margin:0 auto;padding:4% 5%;color:#182f3b;background:#faf9f5;font:16px/1.52 system-ui,sans-serif}
    h1,h2{font:normal clamp(30px,5vw,53px)/1.05 Georgia,serif;letter-spacing:-.028em;margin:14px 0}
    h2{font-size:32px} h3{font-size:19px}h4{letter-spacing:.12em;font-size:12px;color:#00645d}
    p{max-width:750px} .maps{display:grid;grid-template-columns:1fr 1fr;gap:12px}
    figure{margin:0;background:#fff;padding:12px;border:1px solid #d7dedb}
    figcaption{display:flex;justify-content:space-between;flex-wrap:wrap;margin-bottom:8px}
    b{color:#00645d}svg{display:block;width:100%;height:auto;max-height:410px}
    .key{display:flex;flex-wrap:wrap;gap:8px 19px;font-size:13px}
    i{display:inline-block;width:11px;height:11px;margin-right:6px}
    section,footer{border-top:2px solid #183847;margin-top:31px;padding-top:10px}
    .table{overflow-x:auto}table{width:100%;font-size:14px;border-collapse:collapse;font-variant-numeric:tabular-nums;text-align:right}
    td,th{padding:5px 9px;border-bottom:1px solid #d4dcd7;white-space:nowrap}
    td:first-child,th:first-child{text-align:left}tfoot{font-weight:bold;background:#dcece5}
    .warn{color:#9b3916;background:#f8e8de}footer{font-size:14px}
    @media print{section{break-before:page}body{padding:0;font-size:13px}svg{max-height:345px}td,th{padding:3px 6px}}
    </style><main><h4>PHERC0500P2 &nbsp; / &nbsp; 20250611171318 &nbsp; / &nbsp; 9.362 µm</h4>
    <h1>Restoring local spacing on a papyrus surface</h1>
    <p>On both grids, direct lookup on the fitted surface reduced mean absolute CT sampling error
    on all 11 reserved blocks. Interpolating the exported grid a second time gave smaller gains
    overall and made some individual blocks worse.</p>
    <p><b>Reading the maps</b> &nbsp;Each source cell shows its larger absolute diagonal pitch error.
    P90 pools both diagonals of all fitted cells. Gray marks excluded geometry. White marks missing input.</p>
    <div class="key">"""+legend+"""</div>
    <p><b>Reading the tables</b> &nbsp;Lower is better. Values are mean absolute differences on the
    0–255 gray scale, measured four voxels along source edges. Orange marks a regression relative
    to the single-scale baseline. The reference uses the original 3D chord. This measures sampling
    consistency. The experiment does not measure ink recognition.</p>"""
    html += section('native','Original grid · 167 × 135')+section('t2','T2 grid · 362 × 291')
    html += """<footer>Both meshes describe the same segment. See README.md for the selection procedure,
    limitations and citation. Derived from Vesuvius Challenge, CT Scans of Herculaneum Papyri,
    CC BY-NC 4.0.</footer></main></html>"""
    (ROOT/'evidence.html').write_text(html,encoding='utf8')
