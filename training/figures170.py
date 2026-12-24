"""Only committed records, unsmoothed series and gaps for missing endpoints."""
import html
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from training.storage170 import locate,lines,LOGS,read


def plot(title,xs):
    points = [(i,x) for i,x in enumerate(xs) if x is not None]
    head = "<h3>"+html.escape(title)+"</h3>"
    if not points:
        return head+"No observations"
    low,high = min(x for _,x in points),max(x for _,x in points)
    out = [head,f"min {low:.9g} / max {high:.9g} / index 1..{len(xs)}",
           '<svg viewBox="0 0 960 175" style="width:100%;background:#eff6fa">']
    prev = None
    for i,x in points:
        a,b = 10+940*i/max(len(xs)-1,1),155-135*(x-low)/(high-low or 1)
        if prev and prev[0]==i-1:
            out.append(f'<line x1="{prev[1]}" y1="{prev[2]}" x2="{a}" y2="{b}" stroke="#25758b"/>')
        out.append(f'<circle cx="{a}" cy="{b}" r="2.5" fill="#143556"><title>{i+1} | {x}</title></circle>')
        prev = i,a,b
    return "".join(out)+"</svg>"


def export(run):
    point,meta = locate(run)
    u,a,e = [lines(run,k,meta) for k in ("updates","actions","episodes")]
    label = read(run/"config.json")["profile"]
    charts = ["<!doctype html><meta charset=utf-8><title>Agent-D raw</title>",
              "<body style='font:16px system-ui;max-width:1100px;margin:auto'>",
              f"<h1>Agent-D / {html.escape(label)} / {point.name}</h1>",
              "Raw only. Batch reward uses each batch lambda and planned denominator. "
              "Initial and calibration batches have denominator 4, online 32. "
              "Episodes in completion-batch and slot order. Failure utility is not E2E."]
    for key in ("reward","fixed","actor_norm","critic_norm","lam_old"):
        charts.append(plot("Batch / "+key,[v[key] for v in u]))
    for key in ("main","critic","aux"):
        charts.append(plot("Batch loss / "+key,[v["loss"][key] for v in u]))
    for k,name in enumerate(("joint","resource","conditional identity")):
        charts.append(plot("Batch MC entropy / "+name,[v["entropy"][k] for v in u]))
    charts.append(plot("Empirical extended KL / last trial",[
        v["proposal"]["trials"][-1]["kl"] if v["proposal"] and v["proposal"]["trials"] else None for v in u]))
    charts.append(plot("Cumulative accepted fraction",[v["progress"]["accepted"]/i if i else None
                                                       for i,v in enumerate(u)]))
    for key in ("cost","fixed_return","f","e2e"):
        charts.append(plot("Episode / "+key,[v[key] for v in e]))
    charts.append(plot("Cumulative failed fraction / descriptive only",
                       [sum(x["f"] for x in e[:i])/i for i in range(1,len(e)+1)]))
    charts.append(plot("Failure time (s)",[v["time"] if v["f"] else None for v in e]))
    for key in ("replicas","changes","reward","physical","extra"):
        charts.append(plot("Action / "+key,[v[key] for v in a]))
    for i in range(22):
        charts.append(plot("Action / stage "+str(i),[v["stages"][i] for v in a]))
    page = run/"figures"/(point.name+".html")
    page.write_text("".join(charts)+"</body>",encoding="utf8")
    path = page.with_suffix(".zip")
    with ZipFile(path,"w",ZIP_DEFLATED) as z:
        z.write(page,page.name)
        for key in ("identity.json","config.json"):
            z.write(run/key,key)
        for f in LOGS:
            with (run/f).open("rb") as src:
                z.writestr(f,src.read(meta["offsets"][f]))
    print("EXPORT",len(u),len(a),len(e),page,path)
