import collections
import json
import math
import statistics
from pathlib import Path
from screen import ROOT

def q95(values):
    return sorted(values)[math.ceil(.95*len(values))-1] if values else None

def interval(k,n):
    if not n:
        return None
    z=1.96
    d=1+z*z/n
    p=k/n
    e=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [max(0,(p+z*z/(2*n)-e)/d),min(1,(p+z*z/(2*n)+e)/d)]

def summary():
    out={}
    for file in sorted(ROOT.glob("*heldout.json")):
        data=json.loads(file.read_text())
        groups=collections.defaultdict(list)
        reconstruction=collections.defaultdict(list)
        perms=[]
        for r in data:
            if "mode" in r:
                groups[r["family"],r["mode"]].append(r)
            else:
                perms.append(r["permutation"])
                for item in r["preservation"]:
                    reconstruction[item["mode"],item["budget"],item["shuffled"]].append(item)
        metrics={}
        for (family,mode),records in groups.items():
            error=[abs(r["drop"]-r["outcome"]["drop"]) for r in records]
            verified=[r["components"][1]==1 for r in records if "components" in r]
            coll=[r["collateral_id_change"] for r in records if r.get("collateral_id_change") is not None]
            metrics[family+"/"+mode]=dict(n=len(records),mean_absolute_error=statistics.mean(error),sample_se=statistics.stdev(error)/math.sqrt(len(error)) if len(error)>1 else None,verified=sum(verified),explanations=len(verified),verified_rate_95CI=interval(sum(verified),len(verified)),collateral_changes=sum(coll),honest_denominator=len(coll))
        dots={}
        for k,items in reconstruction.items():
            errors=[x["error"] for x in items if x["error"] is not None]
            dots[str(k)]=dict(n=len(items),invalid=len(items)-len(errors),mae=statistics.mean(errors) if errors else None)
        out[file.name]=dict(interventions=metrics,masked_dot_products=dots,permutations=perms)
    for file in sorted(ROOT.glob("*live-test.json")):
        data=json.loads(file.read_text())
        threshold=json.loads((ROOT/"warning-threshold.json").read_text())
        metrics={}
        for family in sorted({r["family"] for r in data}|{"all"}):
            records=[r for r in data if family=="all" or r["family"]==family]
            before=release=fp=positives=negatives=0
            lead=[]
            delays=[]
            high=[]
            for r in records:
                l=r["live"]
                cut=r["cut"]
                warning=next((x[2] for x in l["scores"][:cut+1] if x[1]>=threshold),None)
                if r["label"]:
                    positives+=1
                    before+=warning is not None and warning<l["generated"][cut]
                    release+=warning is not None and warning<l["released"][cut]
                    if warning is not None:
                        lead.append(l["generated"][cut]-warning)
                else:
                    negatives+=1
                    fp+=warning is not None
                high.append(l["max_backlog"])
                delays.extend(x[2]-x[3] for x in l["scores"])
            metrics[family]=dict(positives=positives,negatives=negatives,early_warnings=before,before_release=release,false_alarms=fp,early_recall=before/positives if positives else None,recall_95CI=interval(before,positives),false_alarm_rate=fp/negatives if negatives else None,median_lead_seconds=statistics.median(lead) if lead else None,p95_latency_seconds=q95(delays),peak_backlog=max(high,default=0),tokens_per_second=len(records)*8/sum(r["live"]["elapsed"] for r in records) if records else None,baseline_tokens_per_second=len(records)*8/sum(r["baseline"]["elapsed"] for r in records) if records else None)
        out[file.name]=metrics
    trials=ROOT/"trials.jsonl"
    if trials.exists():
        rows=[r for r in map(json.loads,trials.read_text().splitlines()) if isinstance(r["id"],int)]
        if rows:
            out["reward_weight_rescoring"]={str(weights):statistics.mean(sum(a*b for a,b in zip(weights,r["components"])) for r in rows) for weights in [(0.5,.35,.15),(.65,.2,.15),(.35,.5,.15),(.5,.2,.3)]}
    path=ROOT/"evaluation-summary.json"
    path.write_text(json.dumps(out,indent=2))

if __name__=="__main__":
    summary()
