import{readdirSync,readFileSync,writeFileSync,mkdirSync}from"node:fs"
const E=process.env,I=E.MAKEFUN_INPUT_DIR||"/input",O=E.MAKEFUN_OUTPUT_DIR||"/output"
let[t,s,l]=readFileSync(new URL("m",import.meta.url),"utf8").split("\n"),p=0,q=0
t=t.split(";").map(r=>{let[d,v]=r.split(":"),c=0;return v.split(",").map(x=>(c+=+x)/10**d)})
l=l.split(",")
const R=()=>{let c=s.charCodeAt(p++)-97;return c<0?l[q++]/1e4:[c,t[c][s.charCodeAt(p++)-48],R(),R()]}
const J=[]
while(p<s.length)J.push(R())
const L=Math.log,M=Math.max,N=Math.min
const z=x=>isFinite(x)?x:0
const n=(x,d)=>isFinite(x=+x)?x:d
const S=a=>a.sort((x,y)=>x-y)
const A=a=>{let s=0;for(const v of a)s+=v;return a.length?s/a.length:0}
const D=g=>(Array.isArray(g.daily_visits)?g.daily_visits:[]).map(v=>M(0,+v||0))
const G=(p,v)=>p-L(1+M(0,1e5-v))
function F(y){
let k=y.length,m=(k-1)/2,u=A(y),a=0,b=0,c=0,s=0,i
if(k<2)return[0,0,0]
for(i=0;i<k;i++){let x=i-m,w=y[i]-u;a+=x*w;b+=x*x;c+=w*w}
let p=a/b,r=c>1e-12?a*a/(b*c):0
for(i=0;i<k;i++){let w=y[i]-(u+p*(i-m));s+=w*w}
return[z(p),z(r),k>2?z(Math.sqrt(s/(k-2))):0]
}
function P(t,x){
while(typeof t!="number")t=x[t[0]]<=t[1]?t[2]:t[3]
return t
}
function erf(x){
let s=x<0?-1:1
x=Math.abs(x)
let t=1/(1+.3275911*x)
return s*(1-((((1.061405429*t-1.453152027)*t+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-x*x))
}
const H=[0]
for(let k=1;k<11;k++)H[k]=H[k-1]+1/Math.log2(k+1)
function C(q){
let o=q.slice(0,10),T=new Float64Array(20),X,i,j,c,k
T[0]=1
for(const p of q.slice(10))if(p>1e-4){
X=new Float64Array(20)
for(c=0;c<20;c++){X[c]+=T[c]*(1-p);X[N(19,c+1)]+=T[c]*p}
T=X
}
X=new Float64Array(20)
let e=Math.exp(-.35)
for(j=0;j<11;j++){
if(j)e*=.35/j
for(c=0;c<20;c++)X[N(19,c+j)]+=T[c]*e
}
T=X
let m=o.length,R=[new Float64Array(11),new Float64Array(11),new Float64Array(11)],Z=[0,0,0],g=new Float64Array(11)
for(let s=0;s<1<<m;s++){
let r=1,h=0,w=0
for(i=0;i<m;i++){
if(s>>i&1){r*=o[i];h++;w+=1/Math.log2(i+2)}else r*=1-o[i]
g[i+1]=w
}
if(r<1e-12)continue
for(k=m+1;k<11;k++)g[k]=w
for(j=0;j<20;j++){
let a=r*T[j],u=h+j,v=N(10,u)
if(a<1e-12)continue
for(c=0;c<3;c++)if(u>=[2,4,11][c]&&u<=[4,8,99][c]){
Z[c]+=a
for(k=1;k<11;k++){let y=g[k]/H[M(k,v)];R[c][k]+=a*2*((y>=.2)+(y>=.4)+(y>=.6))}
}
}
}
for(c=0;c<3;c++)if(Z[c]>1e-12)for(k=1;k<11;k++)R[c][k]/=Z[c];else R[c][[2,5,10][c]]=3
return R
}
function solve(t){
let g=JSON.parse(t.replace(/^\uFEFF/,""))?.games,V=[],W=[],Y=[],Q=[]
g=Array.isArray(g)?g.filter(x=>x&&typeof x=="object"):[]
for(const x of g){
let d=D(x),k=d.length,a=n(x.days_since_release,0),i
if(n(x.visits,0)>=25e3&&a>60&&k>1){
let j=N(7,k),p=0,q=0
for(i=0;i<j;i++){p+=d[i];q+=d[k-j+i]}
if(p>0&&q>0)V.push(L(q/p))
}
if(k>1&&d.every(v=>v>0)){
let l=d.map(L),s=F(l)[0],j=0
for(i=1;i<k;i++)j=M(j,l[i]-l[i-1])
if(a>60&&j<1.2)W.push(s)
if(a>=15&&a<=60)Y.push(s)
}
}
let r=V.length?(S(V),V.length%2?V[V.length>>1]:(V[(V.length>>1)-1]+V[V.length>>1])/2):0
let e=W.length>2?(S(W),A(W.slice(W.length*.1|0,W.length-(W.length*.1|0)))):NaN,c=W.length>2?e:0
let y=NaN
if(Y.length>4){S(Y);let p=(Y.length-1)*.9,o=Math.floor(p),h=Math.ceil(p);y=Y[o]+(Y[h]-Y[o])*(p-o)}
let pr=g.map(x=>{
let d=D(x),k=d.length,a=M(1,n(x.days_since_release,1)),b=k?d.slice(k-M(1,N(k,a,14))):[0],l=b.length
let m3=A(b.slice(-3)),m7=A(b.slice(-7)),u=b.map(v=>L(1+v)),f=F(u.slice(-7)),h=F(u)
let q=b[0],o=0,j=0,i,v=M(0,n(x.visits,0)),w=M(0,n(x.favorites,0)),fr=v>0?N(1,w/v):0,s=M(0,n(x.avg_session_min,0))
for(i=1;i<l;i++){if(b[i]>=q){q=b[i];o=i}j=M(j,u[i]-u[i-1])}
let R=L(fr+.001),T=L(s+.1)
let X=[L(1+b[l-1]),L(1+m3),L(1+m7),f[0],h[0],L((q+1)/(m3+1)),L(a),a<=14?1:0,a<=2?1:0,fr,R,s,T,L(1+v),f[1],L((m3+1)/(A(b.slice(M(0,l-7),M(0,l-3)))+1)),r,f[0]-r,j,h[1],h[2],l>1?o/(l-1):1,R+T,c,h[0]-c,L((v+1)/(a*(m7+1)))].map(z)
let p=8.4432
for(const t of J)p+=P(t,X)
return p
})
g.forEach((x,i)=>{if(+x.visits<25e3)Q.push(G(pr[i],+x.visits||0))})
Q.sort((a,b)=>b-a)
let K=0
if(Q.length){
let v=[e,y,Q[0]],nf=v.filter(isFinite).length
let ll=[[-.025152,.052741,-.69978],[-.010358,.10229,-.22833],[-.00013716,.14734,.20298],[.025088,.20861,.76584]].map(m=>{let s=0;for(let j=0;j<3;j++)if(isFinite(v[j]))s-=.5*((v[j]-m[j])/[.0025,.014,.16][j])**2;return s/2})
let mx=M(...ll),w=ll.map((l,i)=>[2/17,6/17,3/17,6/17][i]*Math.exp(l-mx)),Z=w[0]+w[1]+w[2]+w[3],P=w.map(x=>x/Z)
let R=C(Q.map(m=>.5*(1+erf(m/.71461/Math.SQRT2)))),bv=nf>1?5*P[0]:-1
K=nf>1?0:1
for(let k=1;k<=N(10,Q.length);k++){let u=P[1]*R[0][k]+P[2]*R[1][k]+P[3]*R[2][k];if(u>bv+1e-12){bv=u;K=k}}
}
let U=new Set,c2=[]
g.forEach((x,i)=>{
let d=typeof x.id=="string"?x.id:""
if(!d||U.has(d)||!(n(x.visits,1e9)<25e3))return
U.add(d)
let m=G(pr[i],n(x.visits,0))
c2.push([isFinite(m)?m:-1e9,d])
})
c2.sort((a,b)=>b[0]-a[0]||(a[1]<b[1]?-1:1))
return c2.slice(0,N(10,K)).map(x=>x[1])
}
try{mkdirSync(O,{recursive:!0})}catch{}
let fl=[]
try{fl=readdirSync(I).filter(f=>f.endsWith(".in")).sort()}catch{}
for(const f of fl){
let r=[]
try{r=solve(readFileSync(I+"/"+f,"utf8"))}catch{}
try{writeFileSync(O+"/"+f.slice(0,-3)+".out",JSON.stringify({ranked:r})+"\n")}catch{}
}
