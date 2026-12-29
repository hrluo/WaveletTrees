"""Render Table S49c directly from unrounded Sobol estimates and paired MCSEs."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re

TERMS = ('variance','squared_bias','variance_minus_bias')
SIGNALS = [f'{family}{i}' for family in 'ABC' for i in (1,2,3)]
RATIOS = ('0.1','0.3','0.5')


def display(value, field):
    d = Decimal(str(value))
    if not d.is_finite() or (field=='mcse' and d<0): raise ValueError(value)
    # Same precision as the surrounding tables. Round only once.
    decimals = min(4,(2 if field=='mean' else 1)-d.adjusted()) if d else 4
    v = d.quantize(Decimal(1).scaleb(-decimals),rounding=ROUND_HALF_UP)
    return format(v if v else abs(v),'f')


def render(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    data = {(r['signal'],r['rho'],r['term']):r for r in rows}
    if len(data)!=81 or len(rows)!=81 or any(r['n']!='20' or r['table']!='S49c' for r in rows):
        raise ValueError('Expected all 81 S49c estimates for 20 replications')
    lines = []
    for signal in SIGNALS:
        for rho in RATIOS:
            values = [data[signal,rho,t] for t in TERMS]
            v,b,g = [float(r['mean']) for r in values]
            if abs(v-b-g)>1e-12: raise ValueError('Invalid paired difference')
            cells = [signal if rho=='0.1' else '',rho]
            for row in values:
                cells.append('$'+display(row['mean'],'mean')+r'\,('+display(row['mcse'],'mcse')+')$')
            lines.append(' & '.join(cells)+r' \\')
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True,help='Fresh S49c.csv')
    p.add_argument('--output',type=Path,required=True,help='New file, rows or revised full LaTeX source')
    p.add_argument('--supplement',type=Path,help='Insert rows into a copy of this source')
    a = p.parse_args()
    rows = render(a.input)
    if a.supplement:
        tex = a.supplement.read_text()
        start = tex.index(r'\paragraph{Squared bias and variance near mesh edges in high-and-sharp regions.}')
        end = tex.index(r'\paragraph{Rotating the mesh after a shared first stage.}',start)
        section = tex[start:end]
        pattern = re.compile(r'^(?:[ABC][123])? & 0\.[135] & [^\n]+\\\\$',re.M)
        found = pattern.findall(section)
        if len(found)!=27 or any(x.split(' & ')[:2]!=y.split(' & ')[:2] for x,y in zip(rows,found)):
            raise ValueError('Unexpected table structure or row order')
        it = iter(rows)
        section = pattern.sub(lambda m:next(it),section)
        section = section.replace('Sobol sequences sampling uniform orientations.',r'Sobol sequences sampling uniform orientations (seeds 20261228--20261231).')
        body = tex[:start]+section+tex[end:]
    else:
        body = '\n'.join(rows)+'\n'
    with a.output.open('x') as f: f.write(body)
    print('Rendered 27 rows with 81 estimates and 81 paired MCSEs.')


if __name__=='__main__':
    main()
