"""Interval stats for one run vs GT (lengths, coverage, position vs GT). Usage: python interval_lengths.py <run_name>"""
import json, re, sys, statistics as st, collections
ROOT='/nfs/data_lambda/enegrini/EvaOmni'
ann={r['qa_id']:r for r in json.load(open(f'{ROOT}/data/test_file.json'))}
def recs(p):
    txt=open(p).read(); dec=json.JSONDecoder(); i=0
    while i<len(txt):
        while i<len(txt) and txt[i].isspace(): i+=1
        if i>=len(txt): break
        o,i=dec.raw_decode(txt,i); yield o
TS=re.compile(r'(\d+):(\d+(?:\.\d+)?)\s*,\s*(\d+):(\d+(?:\.\d+)?)')
ivs=lambda s:[(int(a)*60+float(b), int(c)*60+float(d)) for a,b,c,d in TS.findall(s)]
def field(raw,key,other):
    i=raw.find('"%s"'%key)
    if i<0: return None
    j=raw.find('"%s"'%other,i); seg=raw[i:j if j>0 else len(raw)]
    return ivs(seg)
run=sys.argv[1]; rows=[]
for o in recs(f'{ROOT}/custom/output/{run}/output.jsonl'):
    if o.get('status')!='ok': continue
    raw=o['output']['raw_response']; a=ann[o['qa_id']]
    loop=o['output']['stop_cause']!='natural_stop'
    for mod,key,oth in (('visual','visual_evidence','audio_evidence'),('audio','audio_evidence','zzz')):
        p=field(raw,key,oth); g=[x for e in a['evidence'].get(mod,[]) for x in ivs(e['time'])]
        lp=o['output'].get('answer_logprobs') or {}
        rows.append(dict(qa=o['qa_id'],mod=mod,pred=p,gt=g,T=o['input']['video_seconds'],loop=loop,cap=a['capability'],lvl=a['level'],
          q=a['question'],opts=a['options'],ans=a['answer'],chosen=lp.get('chosen'),gtev=a['evidence'].get(mod,[]),raw=raw))
q=lambda xs:(lambda s:{p:round(s[min(len(s)-1,int(p/100*len(s)))],1) for p in (10,25,50,75,90)})(sorted(xs))
print('stop causes:',collections.Counter(r['loop'] for r in rows if r['mod']=='visual'))
for mod in ('visual','audio'):
    R=[r for r in rows if r['mod']==mod and not r['loop']]
    pl=[e-s for r in R if r['pred'] for s,e in r['pred']]; gl=[e-s for r in R for s,e in r['gt']]
    print(f'== {mod} (no loop): q {len(R)}, empty {sum(1 for r in R if not r["pred"])}')
    print(' pred len q', q(pl),'mean',round(st.mean(pl),1),'n',len(pl))
    print(' GT   len q', q(gl),'mean',round(st.mean(gl),1))
    print(' pred hist', sorted(collections.Counter(round(x) for x in pl).items())[:12])
    print(' #pred per q', sorted(collections.Counter(len(r['pred'] or []) for r in R).items()))
    print(' share pred<=3s',round(sum(x<=3 for x in pl)/len(pl),3),' GT<=3s',round(sum(x<=3 for x in gl)/len(gl),3))
    # per-question: pred total vs GT total
    rat=[sum(e-s for s,e in r['pred'])/sum(e-s for s,e in r['gt']) for r in R if r['pred'] and r['gt'] and sum(e-s for s,e in r['gt'])>0]
    print(' per-q total pred/GT median',round(st.median(rat),2),' share <1:',round(sum(x<1 for x in rat)/len(rat),2))
    # where does pred lie relative to GT
    def rel(r):
        s=[]
        for ps,pe in r['pred']:
            if any(ps>=gs-0.5 and pe<=ge+0.5 for gs,ge in r['gt']): s.append('inside')
            elif any(ps<ge and pe>gs for gs,ge in r['gt']): s.append('partial')
            else: s.append('outside')
        return s
    c=collections.Counter(x for r in R if r['pred'] for x in rel(r)); print(' pred vs GT:',dict(c))
