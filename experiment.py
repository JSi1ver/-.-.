"""Воспроизводимый опыт с искусственными боковыми силуэтами."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from monitor import Episode, classify, extract, analyze

HERE = Path(__file__).resolve().parent
STATES = ["empty", "standing", "lying", "unknown"]
MODES = ["clean", "light", "screen", "mixed"]
DATA = HERE / "demo"
RESULTS = HERE / "results"


def background():
    y, x = np.indices((64, 96))
    return (65 + x//12 + y//9).astype(np.int16)


def render(state, rng, mode, frame_id):
    bg = background()
    im = Image.fromarray(bg.astype("uint8"))
    draw = ImageDraw.Draw(im)
    if state != "empty":
        x, y = int(rng.integers(10,21)), int(rng.integers(12,21))
        w, h = int(rng.integers(40,54)), int(rng.integers(14,24))
        shade = int(rng.integers(137,197))
        legs = int(rng.integers(11,21) if state=="standing" else rng.integers(1,6))
        draw.ellipse((x,y,x+w,y+h),fill=shade)
        for pos in [0.20,0.33,0.72,0.82]:
            a = x+int(pos*w)
            draw.rectangle((a,y+h//2,a+3,y+h+legs),fill=shade)
        draw.ellipse((x+w-7,y-5,x+w+10,y+8),fill=shade)
        draw.polygon([(x+w+1,y-3),(x+w-1,y-10),(x+w+7,y-3)],fill=shade)
    arr = np.asarray(im,dtype=np.int16).copy()
    if mode in ["screen","mixed"] and 11 <= frame_id % 28 <= 19:
        arr[31:43] = bg[31:43]
    if mode in ["light","mixed"]:
        arr += int(36*np.sin(frame_id/7))
    if mode == "mixed" and 36 <= frame_id <= 47:
        arr[18:51,63:88] += 65
    noise = rng.normal(0, 2.5, bg.shape).round().astype(np.int16)
    return np.clip(arr + noise, 0, 255)


def truth_at(t):
    if t<6 or t>=55:
        return "empty"
    if 15<=t<29 or 40<=t<50:
        return "lying"
    return "standing"


def train():
    rng = np.random.default_rng(2026)
    rows, target = [], []
    for i in range(600):
        state = ["lying","standing"][i%2]
        status, feat, _ = extract(render(state,rng,"clean",i), background())
        if status=="object":
            rows.append(feat)
            target.append(int(state=="standing"))
    scaler = StandardScaler().fit(rows)
    clf = LogisticRegression(C=1.0, max_iter=500).fit(scaler.transform(rows), target)
    return dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                weights=clf.coef_[0].tolist(),intercept=float(clf.intercept_[0]),
                n_train=len(rows))


def study():
    RESULTS.mkdir(exist_ok=True)
    (DATA/"frames").mkdir(parents=True,exist_ok=True)
    model = train()
    model_path = HERE/"model.json"
    model_path.write_text(json.dumps(model,indent=2),encoding="utf-8")
    bg = background()
    Image.fromarray(bg.astype("uint8")).save(DATA/"background.png")
    records, events = [], []
    variants = [("model",.70,True),("ratio",.70,True),("raw",.70,False),
                ("low",.50,True),("high",.90,True)]
    for mode in MODES:
        for seed in [11,23,37]:
            rng = np.random.default_rng(seed)
            machines = {v[0]:Episode(8) for v in variants}
            for t in range(60):
                truth = truth_at(t)
                frame = render(truth,rng,mode,t)
                if seed == 11 and mode == "mixed":
                    Image.fromarray(frame.astype("uint8")).save(DATA/"frames"/f"{t:06}.png")
                for name,cutoff,comp in variants:
                    label,score = classify(frame,bg,model,name,cutoff,comp)
                    records.append((mode,seed,t,truth,name,label,score))
                    if machines[name].step(label,1):
                        events.append((mode,seed,name,t+1))
    for file,header,rows in [
        ("observations.csv",["mode","seed","frame","truth","method","prediction","score"],records),
        ("events.csv",["mode","seed","method","end_s"],events)]:
        with (RESULTS/file).open("w",encoding="utf-8",newline="") as out:
            writer=csv.writer(out)
            writer.writerow(header)
            writer.writerows(rows)
    analyze(DATA/"frames",DATA/"background.png",model_path,DATA/"journal.csv")
    print("Обучающих наблюдений:",model["n_train"],"строк сравнения:",len(records))


if __name__=="__main__":
    study()
