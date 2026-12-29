"""Regenerate Tables S49a–c, their paired uncertainties and the overlap sensitivity check."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
from table_s49c import display, render
from geometry import ROOT, RATIOS, SEEDS, masks, observed, integrate


def write(out, name, rows):
    with (out / (name+".csv")).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def average(x, mask):
    n = mask.sum(axis=1)
    return np.divide(np.sum(x*mask, axis=1), n, where=n>0, out=np.full(len(mask), np.nan))


def contrast(values):
    v = values[np.isfinite(values)]
    if len(v) < 2:
        raise ValueError("Insufficient paired replications")
    return len(v), v.mean(), v.std(ddof=1)/np.sqrt(len(v))


def components(err, w, q):
    # Distinct-replication products from a weighted Gram matrix, with all
    # delete-one statistics obtained by dropping one row and one column.
    n = len(err)
    a = w*err
    gram = (a/q) @ a.T
    np.fill_diagonal(gram, 0.)
    total = gram.sum()
    bias = np.r_[total/(n*(n-1)), (total-gram.sum(0)-gram.sum(1))/((n-1)*(n-2))]
    mse = (w*err**2).sum(1)
    mse = np.r_[mse.mean(), (mse.sum()-mse)/(n-1)]
    return np.stack([mse-bias, bias])


def decomposition(x, y, group, q):
    result = np.zeros((2, len(x)+1))
    for sign, probabilities in zip([1, -1], q, strict=True):
        mask = group == sign
        if not (mask.any(1).all() and (probabilities>0).all()):
            raise ValueError("Empty band or zero integration weight")
        w = mask/mask.sum(1)[:,None]
        result += sign*(components(x,w,probabilities)-components(y,w,probabilities))
    return np.vstack([result, result[0]-result[1]])


def overlap(x, y, group):
    include = ((group==1).sum(0)>=2) & ((group==-1).sum(0)>=2)
    result = np.zeros(2)
    for sign in (1,-1):
        mask = group[:,include] == sign
        count = mask.sum(0)
        for method, e in ((1,x),(-1,y)):
            mu = (e[:,include]*mask).sum(0)/count
            var = (((e[:,include]-mu)**2)*mask).sum(0)/(count-1)
            result += sign*method*np.array([var.mean(), (mu**2-var/count).mean()])
    return include.mean(), *result


def compare(out, rows):
    def key(r):
        return tuple(r[k] for k in ("table", "signal", "rho", "term"))
    results = Path(__file__).parent / "results"
    with (results/"printed_S49.csv").open() as f:
        ref = {key(r):r for r in csv.DictReader(f)}
    if len(ref) != 324 or len(rows) != 324 or {key(r) for r in rows} != ref.keys():
        raise ValueError("Unexpected S49 inventory")
    checks = []
    for row in rows:
        target = ref[key(row)]
        if row["n"] != int(target["n"]):
            raise ValueError(f"Replication count mismatch for {key(row)}")
        for column in ("mean","mcse"):
            printed = target[column]
            diff = float(row[column])-float(printed)
            unit = 10.**(-len(printed.split(".")[1]))
            earlier = target["earlier_"+column]
            earlier_ok = abs(float(earlier)-row[column]) <= .00005+1e-13
            rounded = Decimal(str(float(row[column]))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
            projected = rounded.quantize(Decimal(printed), rounding=ROUND_HALF_UP)
            checks.append(dict(two_stage_result=str(projected),earlier=earlier, matches_four_decimals=earlier_ok,
                               via_earlier_rounding=earlier_ok and projected==Decimal(printed), table=row["table"], signal=row["signal"], rho=row["rho"],
                               term=row["term"], field=column, printed=printed,
                               recomputed=row[column], difference=diff,
                               within_rounding=abs(diff)<=unit*.5+1e-13))
    write(out,"rounding_check",checks)
    # The four-decimal reference values are a separate input. Check the
    # complete rounding procedure, including the S49c reference.
    with (out/"historical_display.csv").open("x",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["table","signal","rho","term","n","mean","mcse"])
        for k,r in ref.items():
            rendered = [Decimal(r["earlier_"+c]).quantize(Decimal(r["prior_"+c]),rounding=ROUND_HALF_UP)
                        for c in ("mean","mcse")]
            if any(v != Decimal(r["prior_"+c]) for v,c in zip(rendered,("mean","mcse"))):
                raise ValueError(f"Reference rounding differs for {k}")
            w.writerow([*k,r["n"],*rendered])
    with (results/"S49c_reintegration.csv").open() as f:
        seeded = {key(r):r for r in csv.DictReader(f)}
    active = {key(r):r for r in rows if r["table"]=="S49c"}
    if seeded.keys() != active.keys():
        raise ValueError("Different integration keys")
    for k,entry in seeded.items():
        for field in ("mean","mcse"):
            np.testing.assert_allclose(float(entry[field]),active[k][field],rtol=0,atol=2e-11)
            if display(active[k][field],field) != ref[k][field]:
                raise ValueError(f"Updated S49c mismatch {k} {field}")
    with (out/"S49c_rows.tex").open("x") as f:
        f.write("\n".join(render(out/"S49c.csv"))+"\n")
    print("S49c  Verified all 162 values against the independently repeatable integration.")
    for t in ("S49a","S49b","S49c"):
        subset = [r for r in checks if r["table"] == t]
        failures = sum(not r["within_rounding"] for r in subset)
        print(f"{t}  {len(subset)-failures}/{len(subset)} numeric entries at printed precision. "
              f"Maximum absolute difference {max(abs(r['difference']) for r in subset):.6g}")
        if t=="S49c":
            if failures: raise ValueError("S49c rounding mismatch")
            continue
        matched = sum(r["via_earlier_rounding"] for r in subset)
        print(f"{t}  {matched}/{len(subset)} using the four-decimal reference values first.")
        if matched != len(subset):
            raise ValueError(f"Check {out/'rounding_check.csv'}")


def run(args):
    src = args.data_root / "analysis_inputs"
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    with np.load(src/"aligned/grid.npz") as source:
        grid = dict(source)
    regions = dict(masks(grid))
    group = {g:observed(src/"rotated_grid",g) for g in ("AB","C")}
    integrals = integrate(grid,regions)
    np.savez(out/"sobol_sums.npz", seeds=SEEDS, **integrals)
    rows, details, sensitivity, geometry, scrambles = [], [], [], [], []
    for s, masks_s in regions.items():
        b = group["C" if s[0] == "C" else "AB"]
        high, low = masks_s["high_sharp"], masks_s["small_flat"]
        n = integrals[s+"_n"]
        q = integrals[s].sum(0)/n.sum()
        np.testing.assert_allclose(q.sum(1),1.,atol=2e-14,rtol=0)
        geometry.append(dict(signal=s, high_sharp=int(high.sum()), small_flat=int(low.sum()),
                             accepted=int(n.sum()), draws=65536))
        for rho in RATIOS:
            with np.load(src/"aligned"/f"{s}_noise{rho}.npz") as fit:
                x, y = (fit[k]-grid[s] for k in ("boost","rrb"))
            gain = x**2-y**2
            near, far = (average(gain, b==sign) for sign in (1,-1))
            h, l = (gain[:,m].mean(1) for m in (high,low))
            a = dict(near=near,far=far,near_minus_far=near-far,
                     high_sharp=h,small_flat=l,high_minus_low=h-l)
            ch, cl = (average(gain,(b==1)&m)-average(gain,(b==-1)&m) for m in (high,low))
            within = dict(high_sharp=ch,small_flat=cl,high_minus_low=ch-cl)
            for table, values in [("S49a",a),("S49b",within)]:
                for term, vector in values.items():
                    count, v, se = contrast(vector)
                    rows.append(dict(table=table,signal=s,rho=rho,term=term,n=count,mean=v,mcse=se))
                    for rep,value in enumerate(vector):
                        details.append(dict(table=table,signal=s,rho=rho,term=term,
                                            replication=rep,gain=value if np.isfinite(value) else ""))
            err = (x[:,high],y[:,high],b[:,high])
            c = decomposition(*err,q)
            np.testing.assert_allclose(c[0,0]+c[1,0],ch.mean(),atol=2e-13,rtol=0)
            terms = ["variance","squared_bias","variance_minus_bias"]
            for term,v in zip(terms,c):
                se = v[1:].std(ddof=0)*np.sqrt(len(x)-1)
                rows.append(dict(table="S49c",signal=s,rho=rho,term=term,n=len(x),mean=v[0],mcse=se))
            for seed, part, total in zip(SEEDS,integrals[s],n):
                d = decomposition(*err,part/total)
                scrambles.append(dict(signal=s,rho=rho,seed=seed,accepted=int(total),
                                      **dict(zip(terms,d[:,0]))))
            fraction,var,bias = overlap(*err)
            sensitivity.append(dict(signal=s,rho=rho,coverage=fraction,variance=var,
                                    squared_bias=bias,high_gain_pct=100*h.mean()/np.mean(x[:,high]**2),
                                    low_gain_pct=100*l.mean()/np.mean(x[:,low]**2)))
    for t in ("S49a","S49b","S49c"):
        write(out,t,[r for r in rows if r["table"]==t])
    write(out,"paired_gains",details)
    write(out,"sensitivity",sensitivity)
    write(out,"mask_sizes",geometry)
    write(out,"scrambles",scrambles)
    compare(out,rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,default=ROOT)
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())
