import re,pathlib,sys,collections
sys.path.insert(0,str(pathlib.Path(__file__).parent))
from lint import parse, section
OUT=pathlib.Path(__file__).parent/"out" if (pathlib.Path(__file__).parent/"out").is_dir() else pathlib.Path(__file__).parent.parent
T={}
for f in sorted(OUT.glob("*.md")):
    if re.fullmatch(r"(?:DEC|FIX|FEAT)-\d{3}",f.stem):
        fm,body=parse(f); T[fm["id"]]=(fm,body)
def key(i): p,n=i.split("-"); return ({"FIX":0,"FEAT":1,"DEC":2}[p],int(n))
pri=lambda fm: next(l for l in fm["labels"] if l.startswith("priority"))[-2:]
size=lambda b: (re.search(r"\*\*Size:\*\* (\w)",b) or [None,"?"])[1]
dep={k:set(v[0].get("depends_on") or []) for k,v in T.items()}
# checks
bad=[]
for k,(fm,body) in T.items():
    d=section(body,"Dependencies") or ""; m=re.search(r"\*\*Blocked by:\*\*(.*?)(?=\*\*Blocks:\*\*|\Z)",d,re.S)
    ids=(set(re.findall(r"\b(?:DEC|FIX|FEAT)-\d{3}\b",m.group(1))) if m else set())
    if dep[k]-ids: bad.append((k,"not named under Blocked by",sorted(dep[k]-ids)))
    for x in dep[k]:
        if x not in T: bad.append((k,"unknown",x))
order=[];done=set();rem=set(T)
while rem:
    ready=sorted((k for k in rem if dep[k]<=done),key=lambda k:(pri(T[k][0]),key(k)))
    if not ready: sys.exit(f"cycle among {sorted(rem)}")
    k=ready[0]; order.append(k); done.add(k); rem.remove(k)
pos={k:i+1 for i,k in enumerate(order)}
import json as _json
_posted=pathlib.Path(__file__).parent/"posted.json"
NUM=_json.loads(_posted.read_text()) if _posted.exists() else {}
c=collections.Counter((k.split("-")[0],pri(T[k][0])) for k in T)
L=["# Roadmap tickets: NNx research and ecosystem roadmap","",
f"{len(T)} tickets for the thekaveh/NNx board that implement the recommendations of the roadmap study (`../reports/NNx research and ecosystem roadmap.md`), in the board's own format (Summary, Context, Acceptance criteria, Evidence, Scope, Dependencies). Each is detailed enough for a junior engineer to implement without guessing.",
"",
"- **Written against:** develop `747ac31`. The study's measurements were taken at develop `5235014`. The research notes and scripts are linked at commit `173f95b`.",
"- **Scope:** the study's P0, P1 and P2 tiers, plus decision tickets for its strategic calls. Its P3 and Decline items are recorded as non-goals by FIX-173.",
"- **Checked against the board's open and closed issues.** Each ticket's `related_issues:` lists the issues it builds on.","",
"| | P1 | P2 | P3 | Total |","|---|---:|---:|---:|---:|"]
for p in ("FIX","FEAT","DEC"):
    r=[c[(p,x)] for x in ("P1","P2","P3")]; L.append(f"| {p} | "+" | ".join(map(str,r))+f" | {sum(r)} |")
L.append("| **All** | "+" | ".join(str(sum(c[(p,x)] for p in ('FIX','FEAT','DEC'))) for x in ("P1","P2","P3"))+f" | {len(T)} |")
L+=["","- **READY:** start once the tickets in `Blocked by` have merged.",
"- **DECISION:** the owner records an option in a comment first; the worker steps for each option are in the ticket.",
"- **Order:** a work order that respects every dependency, highest priority first.",
"- **Labels:** every ticket also carries `roadmap: 2026-12-03`.",
"- **Posting:** `python3 _meta/post_tickets.py` (dry run), then `--yes`. `_meta/posted.json` records each ID's issue number, so a rerun never posts a ticket twice. Tickets with status DROP are skipped. A body longer than GitHub allows (FEAT-179, FEAT-181, FEAT-186 and FEAT-204) is split at a Proposal step, and the rest of the Proposal is posted as the issue's first comment.",
"- **Board:** these are issues in the repository's Issues list. To put every issue on a GitHub Projects board and keep its Status in step, run `python3 ../review-tickets/_meta/sync_project.py` (dry run), then `--yes`; it covers every issue in the repository, including these. It needs `gh` with the `project` scope.","",
"| Order | ID | Issue | Title | Pri | Size | Status | Blocked by | Sources | Board history |","|---:|---|---|---|---|---|---|---|---|---|"]
for k in sorted(T,key=key):
    fm,b=T[k]
    iss=f"[#{NUM[k]}](https://github.com/thekaveh/NNx/issues/{NUM[k]})" if k in NUM else '—'
    L.append(f"| {pos[k]} | [{k}]({k}.md) | {iss} | {fm['title'][len(k)+3:]} | {pri(fm)} | {size(b)} | {fm['status']} | {', '.join(sorted(dep[k],key=key)) or '—'} | {', '.join(fm.get('sources') or []) or '—'} | {', '.join('#'+str(n) for n in (fm.get('related_issues') or [])) or '—'} |")
(OUT/"README.md").write_text("\n".join(L)+"\n")
print("tickets",len(T),"| dependency problems:",bad,"| first 12 in order:",order[:12])
