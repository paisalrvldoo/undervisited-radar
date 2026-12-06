import json,os
from math import log as L
E=os.environ.get;I=E('MAKEFUN_INPUT_DIR','/input')+'/';O=E('MAKEFUN_OUTPUT_DIR','/output')+'/'
for f in os.listdir(I):
 G=json.load(open(I+f))['games']
 r=sorted(L((sum(g['daily_visits'][-7:])+1)/(sum(g['daily_visits'][:7])+1))for g in G)
 D=r[len(r)//2];n=int(3.67+39.47*D)
 S=[]
 for g in G:
  d=g['daily_visits'];v=g['visits'];a=g['days_since_release']
  if v<25000:
   y=[L(x+1)for x in d[-a:]];k=len(y);l=L(min(d[-1],3.41*d[-2])+1)
   s=sum((i-k/2+.5)*y[i]for i in range(k))/max(1,k*k*k/12-k/12)
   S+=[(l+(4.32+1.09*D)*s-1.46*L(1e5-v)+.17*L((g['favorites']+1)/(v+1))+.27*L(g['avg_session_min']+.1)-.23*(L(max(d)+1)-l)+.22*L(a)-.55*max([0]+[q-p for p,q in zip(y,y[1:])]),g['id'])]
 json.dump([i for s,i in sorted(S)[::-1][:max(n,0)][:10]],open(O+f[:-2]+'out','w'))
