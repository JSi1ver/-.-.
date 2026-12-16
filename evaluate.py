"""Пересчитать сводные показатели из двух CSV, созданных experiment.py."""
import csv
from collections import defaultdict

from sklearn.metrics import f1_score

from experiment import RESULTS, STATES, truth_at
from monitor import Episode


def read(name):
    with (RESULTS/name).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate():
    groups=defaultdict(list)
    for row in read("observations.csv"):
        groups[row["method"]].append(row)
    events=defaultdict(list)
    for row in read("events.csv"):
        events[row["method"],row["mode"],row["seed"]].append(int(row["end_s"]))
    reference=Episode(8)
    expected=[i+1 for i in range(60) if reference.step(truth_at(i),1)]
    with (RESULTS/"summary.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["method","n","correct","unknown","macro_f1","timely","issued","expected"])
        for method,rows in groups.items():
            y=[r["truth"] for r in rows]
            pred=[r["prediction"] for r in rows]
            series={(r["mode"],r["seed"]) for r in rows}
            issued=timely=0
            for mode,seed in series:
                remaining=sorted(events[method,mode,seed])
                issued+=len(remaining)
                for target in expected:
                    candidates=[t for t in remaining if abs(t-target)<=1]
                    if candidates:
                        remaining.remove(min(candidates,key=lambda t:abs(t-target)))
                        timely+=1
            writer.writerow([method,len(rows),sum(a==b for a,b in zip(y,pred)),pred.count("unknown"),
                f"{f1_score(y,pred,labels=STATES[:3],average='macro'):.6f}",
                timely,issued,len(series)*len(expected)])

if __name__=="__main__":
    evaluate()
