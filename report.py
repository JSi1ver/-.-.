"""Построить автономный HTML-отчёт по журналу monitor.py."""
import argparse
import csv
from collections import Counter
from html import escape
from pathlib import Path

NAMES={"lying":"Лежит","standing":"Стоит","empty":"Пусто","unknown":"Неопределённо"}


def build(journal, output):
    with open(journal, encoding="utf-8", newline="") as stream:
        rows=list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Журнал пуст")
    totals=Counter()
    for r in rows:
        totals[r["state"]]+=float(r["end_s"])-float(r["start_s"])
    summary="".join(f"<li>{label} — {totals[key]:g} с</li>" for key,label in NAMES.items())
    strip="".join(f'<span class="{r["state"]}" title="{r["start_s"]} с: {NAMES[r["state"]]}"></span>' for r in rows)
    event_rows=[r for r in rows if r["review"]=="1"]
    events="".join(f'<li>Конец интервала {r["end_s"]} с, непрерывное лежание {r["lying_s"]} с</li>' for r in event_rows) or "<li>Нет отметок</li>"
    details="".join("<tr>"+"".join(f"<td>{escape(v)}</td>" for v in
        [r["frame"],r["start_s"],r["end_s"],NAMES[r["state"]],r["score"] or "—",r["review"]])+"</tr>" for r in rows)
    page=f"""<!doctype html><html lang="ru"><meta charset="utf-8"><title>КиберСтадо — журнал зоны</title>
<style>body{{margin:3rem auto;max-width:60rem;font:16px/1.5 system-ui;color:#172c35;padding:0 1rem}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;border-bottom:1px solid #ccc;padding:.4rem}}
.strip{{display:flex;height:1.6rem}}span{{flex:1}}.lying{{background:#22695d}}.standing{{background:#8ac2b5}}
.empty{{background:#ddd}}.unknown{{background:#ba7734}}ul{{padding-left:1.5rem}}</style>
<h1>КиберСтадо</h1><p>Журнал одной зоны наблюдения · {len(rows)} интервалов</p>
<h2>Время по состояниям</h2><ul>{summary}</ul><div class="strip">{strip}</div>
<p>Тёмно-зелёный — лежит, светло-зелёный — стоит, серый — пусто, охра — неопределённо.</p>
<h2>Интервалы для просмотра</h2><ul>{events}</ul><h2>Покадровый журнал</h2>
<table><thead><tr><th>Кадр</th><th>Начало, с</th><th>Конец, с</th><th>Состояние</th><th>Оценка</th><th>Отметка</th></tr></thead><tbody>{details}</tbody></table></html>"""
    Path(output).write_text(page,encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal")
    parser.add_argument("output")
    args=parser.parse_args()
    build(args.journal,args.output)
