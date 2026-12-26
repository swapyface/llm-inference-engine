"""Explicit opt-in performance gates for matched load reports."""
import argparse
import json
from math import isfinite
from pathlib import Path


def compare(baseline,candidate,*,max_throughput_drop=.15,max_p95_increase=.25,max_rejection_increase=.05):
    """Reject incomparable reports; compare relative metrics and offered rejection.

    Timing gates should run on controlled hardware, not shared CI runners.
    """
    for key in ("schema_version","backend","device","environment","config","settings",
                "weights_sha256","workload_sha256","semantic_sha256"):
        if baseline.get(key) is None or baseline.get(key)!=candidate.get(key):
            raise ValueError(f"incomparable reports: {key}")
    if any(not isfinite(v) or v<0 or v>1 for v in
           (max_throughput_drop,max_p95_increase,max_rejection_increase)):
        raise ValueError("thresholds must be fractions in [0,1]")
    def cells(report):
        out={}
        for c in report["cells"]:
            for mode,m in c["metrics"].items():
                key=(c["offered_rps"],mode)
                if key in out:
                    raise ValueError("duplicate benchmark cell")
                out[key]=m
        return out
    a,b=cells(baseline),cells(candidate)
    if not a or a.keys()!=b.keys():
        raise ValueError("incomparable benchmark cells")
    checks=[]
    for key,x in a.items():
        y=b[key]
        def check(metric,old,new,limit,direction):
            if any(type(v) not in (int,float) or not isfinite(v) or v<0 for v in (old,new)):
                raise ValueError(f"invalid metric {metric}")
            passed=new>=limit if direction=="min" else new<=limit
            checks.append({"offered_rps":key[0],"mode":key[1],"metric":metric,
                           "baseline":old,"candidate":new,"limit":limit,"passed":passed})
        check("output_tokens_per_second",x["output_tokens_per_second"],y["output_tokens_per_second"],
              x["output_tokens_per_second"]*(1-max_throughput_drop),"min")
        for metric in ("ttft_ms","latency_ms"):
            if x[metric] is None or y[metric] is None:
                raise ValueError(f"no completed requests for {metric} comparison")
            check(metric+"_p95",x[metric]["p95"],y[metric]["p95"],
                  x[metric]["p95"]*(1+max_p95_increase),"max")
        def rejected(m):
            if type(m["offered"]) is not int or m["offered"]<=0 or not 0<=m["rejected"]<=m["offered"]:
                raise ValueError("invalid offered/rejected counts")
            return m["rejected"]/m["offered"]
        old,new=rejected(x),rejected(y)
        check("rejection_fraction",old,new,min(1,old+max_rejection_increase),"max")
    return {"passed":all(c["passed"] for c in checks),"checks":checks,
            "thresholds":{"max_throughput_drop":max_throughput_drop,"max_p95_increase":max_p95_increase,
                          "max_rejection_increase":max_rejection_increase}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("--max-throughput-drop",type=float,default=.15)
    p.add_argument("--max-p95-increase",type=float,default=.25)
    p.add_argument("--max-rejection-increase",type=float,default=.05)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    try:
        r=compare(json.loads(a.baseline.read_text()),json.loads(a.candidate.read_text()),
                  max_throughput_drop=a.max_throughput_drop,max_p95_increase=a.max_p95_increase,
                  max_rejection_increase=a.max_rejection_increase)
    except (ValueError,KeyError,OSError) as exc:
        p.error(str(exc))
    response=json.dumps(r,indent=2,allow_nan=False)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(response+"\n")
    print(response)
    if not r["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
