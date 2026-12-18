"""Separate arithmetic value matching from lm-eval string matching; preserve both official scores."""
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

run=Path(__file__).resolve().parent
data=json.loads((run/'summary.json').read_text())
def value(x):
    cleaned=x.replace('$','').replace(',','').removesuffix('.')
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None

results={}
for c in data['cases']:
    if c['state']!='complete':
        continue
    extracted=c['marks']['flexible_predictions']
    numeric=[value(s)==value(q['answer']) and value(s) is not None for s,q in zip(extracted,data['questions'],strict=True)]
    standard=c['marks']['flexible']
    gains=[i+1 for i,(a,b) in enumerate(zip(standard,numeric)) if b and not a]
    losses=[i+1 for i,(a,b) in enumerate(zip(standard,numeric)) if a and not b]
    entry=dict(flexible=sum(standard), numeric=sum(numeric), extra=gains, lost=losses,
               strict_extractable=len(standard)-c['marks']['strict_predictions'].count('[invalid]'))
    results[c['key']]=entry
print(json.dumps(results,ensure_ascii=False,indent=2))
