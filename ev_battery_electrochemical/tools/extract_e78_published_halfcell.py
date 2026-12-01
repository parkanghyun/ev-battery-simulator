"""Read-only extraction of published E78 half-cell curves from PDF vector paths.

Requires PyMuPDF (available in the local system Python). The result is published
plot reconstruction, NOT raw experimental samples and NOT uniquely identified
absolute stoichiometry. It is archived as evidence, not applied to the solver.
The paper checksum pins page and path indexes so a different PDF is rejected.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import statistics
import fitz

ROOT=Path(__file__).resolve().parents[1]
EXPECTED='ecaf30875fde7a0513346287618b2e58974f1b2b052a12947f75c5b2ea300549'


def segments(drawing):
    result=[]
    for item in drawing['items']:
        if item[0]=='l':
            result.append((tuple(item[1]),tuple(item[2])))
        elif item[0]=='c':
            p=[tuple(q) for q in item[1:]]
            points=[]
            for k in range(31):
                t=k/30;u=1-t
                points.append(tuple(u**3*p[0][j]+3*u*u*t*p[1][j]+3*u*t*t*p[2][j]+t**3*p[3][j] for j in (0,1)))
            result.extend(zip(points,points[1:]))
        else:
            raise ValueError(f'Unexpected path primitive {item[0]}')
    return result


def centre_at_x(edges,x):
    crossings=[]
    for a,b in edges:
        if min(a[0],b[0])<=x<max(a[0],b[0]) and abs(b[0]-a[0])>1e-10:
            t=(x-a[0])/(b[0]-a[0]);crossings.append(a[1]+t*(b[1]-a[1]))
    if len(crossings)<2:
        return None
    return (min(crossings)+max(crossings))/2


def extract():
    source=ROOT/'calibration/sources/Gunter_Wassiliadis_2022_E78.pdf'
    raw=source.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=EXPECTED:
        raise ValueError('Published PDF checksum mismatch; vector path indexes are not portable')
    doc=fitz.open(source);page=doc[6];draw=page.get_drawings()
    result={
        'artifact_kind':'published_halfcell_vector_plot_reconstruction_NOT_raw_experimental_data',
        'source':{'doi':'https://doi.org/10.1149/1945-7111/ac4e11',
            'url':'https://mediatum.ub.tum.de/doc/1654613/1654613.pdf','sha256':EXPECTED,
            'license':'CC BY 4.0','pdf_page':7,'figure':'6(a),(b)'},
        'method':'Sample polygon outline of colored PDF vector curves, centre opposing vertical intersections, then map published axis ticks. Cubic Bezier edges subdivided into 30 segments.',
        'conditions':'Post-mortem E78 half cells, C/50, 20C. Half-cell added electrolyte is not the unknown pristine-cell electrolyte.',
        'limitations':['Plot reconstruction, not raw samples; graphical width/axis calibration uncertainty remains.',
            'Published lithiation percent is normalized half-cell accessible capacity, not independently identified chemical stoichiometry x in Li_x host.',
            'A new independently checked electrode-balancing fit is required before replacing solver OCP functions.',
            'These curves are evidence-only; current dynamic fit retains the separately disclosed effective OCP construction.'],
        'curves':{}}
    for name,index,x0,x1,y0,y1,v0,v1,clip in (
            ('negative',25,109.878,285.118,203.067,132.772,0.,1.,(0.,1.)),
            ('positive',58,328.928,504.169,203.067,132.773,2.5,4.3,(2.5,4.3))):
        edges=segments(draw[index]);z=[];voltage=[]
        for k in range(1,1000):
            x=x0+(x1-x0)*k/1000;y=centre_at_x(edges,x)
            if y is None: continue
            v=v0+(y-y0)/(y1-y0)*(v1-v0)
            if not clip[0]<=v<=clip[1]: continue
            z.append(k/1000);voltage.append(v)
        if len(z)<900 or any(voltage[k+1]-voltage[k]>.01 for k in range(len(voltage)-1)):
            raise ValueError(f'Published {name} curve could not be reconstructed reliably')
        result['curves'][name]={'normalized_accessible_halfcell_lithiation':z,'potential_v_vs_li':voltage,
            'pdf_vector_path_index':index,'axis_calibration_points_pdf_pt':[x0,x1,y0,y1],
            'voltage_axis_bounds':[v0,v1], 'conservative_graphic_half_linewidth_voltage_v':
                .5*.981/abs(y1-y0)*abs(v1-v0)}
    output=ROOT/'calibration/e78_halfcell_published_plot.json'
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps({'output':str(output),'points':{n:len(c['potential_v_vs_li']) for n,c in result['curves'].items()}}))


if __name__=='__main__':
    extract()
