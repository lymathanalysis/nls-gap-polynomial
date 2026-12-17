"""All-p verification for the normalized scalar zero count, S=3.

Run 'python verify_strip.py' next to strip_coefficients.json (Python 3.10+).
Only the optional '--refit' uses NumPy. Every certificate inequality is
checked over the rationals, including when a fresh fit is requested.
The file contains two arrays of rows [i,j,[n_0,...,n_k]]. Each row denotes
T_i(u) T_j(v) sum_l n_l T_l(2s/3-1) / 2**58. The polynomials P,G are the
radial primitives of s*A and s*C with values 0,1 at the origin, respectively.
The edge and tail tests are conditional on a ground state at the parameters
under consideration. The only restriction of a Bernstein polynomial is the
affine change to 1/6<=theta<=1/3 for the lower edge, where beta_lo>=0.
See polynomial_proof_zh.md for the proof and the definitions of all margins.
"""
import json
from pathlib import Path
from fractions import Fraction as Q
from math import comb, lcm
from functools import lru_cache
import sys

S=3
def need(ok, why):
    if not ok: raise ArithmeticError(why)

# The variables are x=2s/S-1, u and v, all in [-1,1].
# Store integer Chebyshev coefficients divided by one common denominator.
def addto(d,key,a):
    if key not in d: d[key]=a.copy()
    else:
        b=d[key]
        if len(b)<len(a): b.extend([0]*(len(a)-len(b)))
        for k,z in enumerate(a): b[k]+=z

def series_product(a,b):
    """Exact radial Chebyshev product, with the denominator 2 left out."""
    z=[0]*(len(a)+len(b)-1)
    for i,r in enumerate(a):
        if r:
            for j,s in enumerate(b):
                if s:
                    y=r*s
                    z[i+j]+=y
                    z[abs(i-j)]+=y
    return z

class Polynomial:
    def __init__(self,d,den=1):
        self.d={key:a for key,a in d.items() if any(a)}
        self.den=den
    def __neg__(self): return self*(-1)
    def __add__(self,b):
        if not isinstance(b,Polynomial): b=one*b
        e=lcm(self.den,b.den)
        z={}
        for p in [self,b]:
            h=e//p.den
            for key,a in p.d.items(): addto(z,key,[v*h for v in a])
        return Polynomial(z,e)
    __radd__=__add__
    def __sub__(self,b): return self+(-b)
    def __rsub__(self,b): return -self+b
    def __mul__(self,b):
        if not isinstance(b,Polynomial):
            return Polynomial({k:[v*b.numerator for v in a] for k,a in self.d.items()},self.den*b.denominator)
        z={}
        if all(len(r)==1 for r in self.d.values()) and all(len(r)==1 for r in b.d.values()):
            for (i,j),a in self.d.items():
                for (k,l),r in b.d.items():
                    w=a[0]*r[0]
                    for I in (i+k,abs(i-k)):
                        for J in (j+l,abs(j-l)):
                            z[I,J]=z.get((I,J),0)+w
            return Polynomial({key:[w] for key,w in z.items()},4*self.den*b.den)
        for (i,j),a in self.d.items():
            for (k,l),r in b.d.items():
                raw=series_product(a,r)
                for I in (i+k,abs(i-k)):
                    for J in (j+l,abs(j-l)):
                        addto(z,(I,J),raw)
        return Polynomial(z,8*self.den*b.den)
    __rmul__=__mul__
    def norm(self):
        return Q(sum(sum(map(abs,a)) for a in self.d.values()),self.den)
    def end(self,sign=1):
        return Polynomial({key:[sum(a[::2])+sign*sum(a[1::2])] for key,a in self.d.items()},self.den)
    def ds(self):
        d={}
        for key,a in self.d.items():
            # 2/S times derivative wrt x
            b=[0]*(len(a)+1)
            for i in range(len(a)-1,0,-1): b[i-1]=b[i+1]+2*i*a[i]
            b[0]//=2
            d[key]=[2*y for y in b[:len(a)-1]]
        return Polynomial(d,self.den*S)
    def integral(self):
        # Integral from 0 to s. T_0 integrates to T_1, T_1 to T_2/4.
        h=4*lcm(*range(1,1+max(map(len,self.d.values()))))
        z={}
        for key,a in self.d.items():
            b=[0]*(len(a)+1)
            b[1]=a[0]*h
            if len(a)>1:b[2]=a[1]*(h//4)
            for i in range(2,len(a)):
                b[i+1]+=a[i]*(h//(2*(i+1)))
                b[i-1]-=a[i]*(h//(2*(i-1)))
            b[0]=sum(b[1::2])-sum(b[2::2])
            z[key]=[S*i for i in b]
        return Polynomial(z,2*h*self.den)

one=Polynomial({(0,0):[1]})
u=Polynomial({(1,0):[1]})
v=Polynomial({(0,1):[1]})
s=Polynomial({(0,0):[S,S]},2)

def parameters(p0,p1):
    theta=(1-u)*(Q(1,2)/p1)+(1+u)*(Q(1,2)/p0)
    lo=Q(3,5)*theta*(6*theta-1)
    hi=Q(373,200)*theta*theta+Q(1,16)*theta*(1-3*theta)*(1-3*theta)
    beta=((1-v)*lo+(1+v)*hi)*Q(1,2)
    return theta,beta

def residual(p0,p1,data):
    theta,beta=parameters(p0,p1)
    A,C=[Polynomial({(i,j):a for i,j,a in part},2**58) for part in data]
    A=A-A.end(-1)+4*(beta-1)
    P=(s*A).integral()
    G=1+(s*C).integral()
    q=1+theta*P
    U=beta*q-Q(1,8)*(2*A+s*A.ds())
    need(not (U.end(-1)-1).d,'initial U')
    need(not (P.ds()-s*A).d and not (G.ds()-s*C).d,'primitive')
    need(not P.end(-1).d and not (G.end(-1)-1).d,'initial data')
    D=q*U.ds()-s*A*U
    lap=2*C+s*C.ds()
    lam=LAM
    R=q*(lam*q+U)*lap+8*U*(U+(lam-theta*beta)*q)*G
    return A,C,P,G,q,U,D,R

# T_k(2t-1) = sum_i (-1)^(k-i) binom(2k,2i) t^i(1-t)^(k-i).
# Elevate to Bernstein degree N by multiplying by (t+(1-t))^(N-k).
@lru_cache(None)
def bern(n,N):
    need(N>=n,'Bernstein degree')
    den=lcm(*(comb(N,j) for j in range(N+1)))
    rows=[]
    for j in range(N+1):
        w=den//comb(N,j)
        rows.append([w*sum((-1)**(k-i)*comb(2*k,2*i)*comb(N-k,j-i)
                          for i in range(max(0,j-N+k),min(j,k)+1)) for k in range(n+1)])
    return den,rows

def elevate(row,mat):
    return [sum(x*y for x,y in zip(row,L)) for L in mat]

def bounds3(poly,N=90):
    # tensor Bernstein hull on the entire parameter patch, including both edges
    m=max(k[0] for k in poly.d); h=max(k[1] for k in poly.d)
    n=max(map(len,poly.d.values()))-1
    e,X=bern(n,N); f,B=bern(m,m+4); g,H=bern(h,h+4)
    arrays={key:elevate(a,X) for key,a in poly.d.items()}
    lo=hi=None
    for k in range(N+1):
        co=[[0]*(h+1) for _ in range(m+1)]
        for (i,j),a in arrays.items(): co[i][j]=a[k]
        vrows=[elevate(row,H) for row in co]
        for r in zip(*vrows):
            vals=elevate(r,B)
            low=min(vals); high=max(vals)
            if lo is None or low<lo: lo=low
            if hi is None or high>hi: hi=high
    denom=poly.den*e*f*g
    return Q(lo,denom),Q(hi,denom)

# Error bounds for the comparator V - theta*beta*V/(lambda+V).
LAM=Q(21,100)
D_MAX=Q('3.3e-10')
R_MAX=Q('5e-11')
M=Q(9,100)
DW=Q('1e-7')
DF=Q('1.2e-6')
EW=Q('1.35e-6')    # |w-P|
EJ=Q('2.7e-6')     # |j-sP'|
EV=Q('1.5e-6')     # |V-U/qtilde|
EF=Q('2.1e-5')     # |F_lambda-G|
EG=Q('4.2e-5')     # |s F_lambda'-sG'|

def check_errors():
    # For theta<=1/3 and 0<beta<=beta_hi<=.21, mu^2 S^2<6.
    need(8*LAM*S*S/3<6,'mu bound')
    # sinh(x)/x <= 1+(6/6)/(1-6/20) < 5/2 for x^2<=6.
    need(1+1/(1-Q(6,20))<Q(5,2),'sinh bound')
    eu=S*D_MAX/M
    need(8*eu<=DW and R_MAX/(LAM*M*M)+8*eu/M<=DF,'residual transfer')
    b=Q(5,2)*DW                     # |w'-P'|/s
    need(b*S*S/2<=EW and b*S*S<=EJ,'ground errors')
    need(eu/M+EW<=EV,'potential error')
    f=DF+Q(4,3)*b*S*S               # |F_lambda'-G'|/s
    need(f*S*S/2<=EF and f*S*S<=EG and f<Q(15,1000),'comparison errors')
    need(Q(4,257**2)<Q(1,16*256)*(1-Q(3,256))**2,'anchor')
    need(Q(373,1800)<LAM,'beta cap')


def restrict(p,side):
    d={}
    for (i,j),a in p.d.items():
        addto(d,(i,0),[sum(a)*side**j])
    return Polynomial(d,p.den)

def bern_sign(name,p,nu=0,nv=0,lower=False):
    m=max(k[0] for k in p.d); h=max(k[1] for k in p.d)
    f,B=bern(m,m+nu); g,H=bern(h,h+nv)
    co=[[0]*(h+1) for _ in range(m+1)]
    for (i,j),a in p.d.items(): co[i][j]=sum(a)
    vrows=[elevate(row,H) for row in co]
    ucols=[elevate(row,B) for row in zip(*vrows)]
    denom=f*g*p.den
    if lower:
        # theta from 1/6 to 1/3 corresponds to (u+1)/2 from 125/253 to 1.
        need(h==0 and nv==0,'lower edge')
        r=ucols[0]
        vals=[]
        while r:
            vals.append(r[-1]*253**(len(r)-1))
            r=[128*i+125*j for i,j in zip(r,r[1:])]
        ucols=[vals]
        denom*=253**(m+nu)
    low=Q(min(map(min,ucols)),denom)
    print('   ',name,m,h,float(low),flush=True)
    need(low>0,name)
    return low

def endpoint_signs(A,C,G,q,U):
    t,B=parameters(3,256)
    y=q.end()
    qlo=y-t*EW; qhi=y+t*EW
    jlo=-9*A.end()-EJ; jhi=-9*A.end()+EJ
    a=-G.end()+EF
    d=-9*C.end()-EG
    N=U.end()+y*EV
    K=(1-t)*jlo
    L=restrict(2*t*jlo-qhi,-1)
    bern_sign("lower-1",L,lower=True)
    bern_sign("lower-2",L*L-288*t*restrict(B,-1)*restrict(qhi,-1)*restrict(qhi,-1),lower=True)
    # Upper edge violates the strict lower bound for z^3/(1+z).
    Z=t*restrict(jhi,1)
    x=restrict(qlo,1)
    Y=restrict(y,1)
    H=restrict(N,1)
    upper=(72*t*restrict(B,1)*(1+t)*Y-144*H*t*t)*x*x*(x+Z)-(1+t)*Y*Z*Z*Z
    bern_sign("upper",upper)
    bern_sign("a",-G.end()-EF)
    bern_sign("d",d)
    bern_sign("k",(1-2*t)*K-2*(1-t)*qhi)
    bern_sign("c",y-54*N)
    # Positive denominators have been cleared from the tail inequality.
    D0=LAM*y+N
    margin=(K-2*(1-t)*qhi)*d*y*D0-72*N*(D0-t*B*y)*qhi*a
    bern_sign("tail",margin)


# Optional search only. The checker does not trust floating-point fits.
@lru_cache(None)
def matrices(S,n):
    import numpy as np
    from numpy.polynomial import chebyshev as ch
    x=np.cos(np.pi*np.arange(n+1)/n)
    x[0]=1; x[-1]=-1
    t=(x+1)/2
    I=np.eye(n+1)
    J=np.array([S*S*ch.chebval(x,ch.chebint(ch.chebmul([.25,.25],v),lbnd=-1)) for v in I]).T
    L=np.array([2*ch.chebval(x,v)+(1+x)*ch.chebval(x,ch.chebder(v)) for v in I]).T
    return x,t,J,L
def point(S,theta,b,n=36):
    import numpy as np
    from numpy.polynomial import chebyshev as ch
    x,t,J,L=matrices(S,n)
    coeff=ch.chebfit(x,-4*(1-b)/(1+(S*t)**2),n)
    for k in range(10):
        q=1+theta*(J@coeff)
        V=abs(q)**(1/theta-1)
        res=L@coeff-8*q*(b-V)
        coeff-=np.linalg.solve(L+8*(V-b*theta)[:,None]*J,res)
    q=1+theta*(J@coeff)
    V=abs(q)**(1/theta-1)
    H=V*(1-theta*b/(.21+V))
    c=np.linalg.solve(L+8*H[:,None]*J,-8*H)
    return coeff,c

def fit(p0,p1,m=24,h=12,n=36):
    import numpy as np
    from numpy.polynomial import chebyshev as ch
    def nodes(k):
        x=np.cos(np.pi*(np.arange(k+1)+.5)/(k+1))
        return x,np.linalg.inv(ch.chebvander(x,k))
    a,E=nodes(m); b,H=nodes(h)
    vals=np.zeros((2,m+1,h+1,n+1))
    for i,U in enumerate(a):
        th=(1-U)/(2*float(p1))+(1+U)/(2*float(p0))
        lo=.6*th*(6*th-1)
        hi=1.865*th*th+th*(1-3*th)**2/16
        for j,V in enumerate(b):
            beta=lo+(1+V)*(hi-lo)/2
            vals[:,i,j,:]=point(S,th,beta,n)
    c=np.einsum('ai,bj,cijl->cabl',E,H,vals)
    def table(x):
        out=[]
        for i in range(m+1):
            for j in range(h+1):
                a=[int(round(y*2**58)) if abs(y)>5e-16 else 0 for y in x[i,j]]
                while a and not a[-1]: a.pop()
                if a: out.append([i,j,a])
        return out
    return [table(x) for x in c]

def verify(data):
    need(len(data)==2,'expected two coefficient arrays')
    for part in data:
        need(len({(i,j) for i,j,a in part})==len(part),'duplicate row')
        for i,j,a in part:
            need(type(i) is int and type(j) is int and 0<=i<=24 and 0<=j<=12,'degree')
            need(1<=len(a)<=37 and all(type(x) is int for x in a),'integer coefficients')
    print("Computing the two polynomial residuals exactly ...",flush=True)
    A,C,P,G,q,U,D,R=residual(3,256,data)
    dn,rn=D.norm(),R.norm()
    print("Chebyshev sums (display rounded):",float(dn),float(rn),flush=True)
    need(dn<D_MAX and rn<R_MAX,'residual bounds')
    need(max(map(len,P.d.values()))<=39 and max(map(len,G.d.values()))<=39,'radial degree')
    print("Tensor Bernstein ranges (display rounded):")
    for name,F,lo,hi in [('A',A,-5,-Q('0.09')),('C',C,-5,-Q('0.015')),
                         ('qtilde',q,M,1),('G',G,-Q('0.86'),1),('U',U,0,2)]:
        a,b=bounds3(F)
        print("   ",name,float(a),float(b),flush=True)
        need(a>lo and b<=hi,name)
    check_errors()
    print("Endpoint polynomial, degrees in u,v and minimum Bernstein coefficient:")
    endpoint_signs(A,C,G,q,U)
    print("PASS: one pair of polynomials on [0,3] for all 3 < p <= 256.")

if __name__=='__main__':
    if sys.argv[1:]==['--refit']:
        coefficients=fit(3,256,24,12,36)
    elif len(sys.argv)==1:
        coefficients=json.loads(Path(__file__).with_name('strip_coefficients.json').read_text(encoding='ascii'))
    else:
        raise SystemExit('usage: python verify_strip.py [--refit]')
    verify(coefficients)
