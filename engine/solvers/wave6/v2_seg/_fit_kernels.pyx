# cython: language_level=3, cdivision=True, nonecheck=True, boundscheck=False, wraparound=False
"""Optional binary64 fit kernels. Build with build_kernels.py.

Preserve the reference reduction order, BLAS matrix shapes, LAPACK pivoting,
NumPy trigonometry and hypot. Only independent element operations are fused.
"""
import numpy as np
cimport numpy as cnp
cimport cython
from libc.math cimport sqrt, fabs
from scipy.linalg.cython_lapack cimport dgesv

ctypedef cnp.float64_t real

cdef inline void unit(double* a) noexcept:
    cdef double n = sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2])
    if n < 1e-15:
        a[0] = a[1] = 0.
        a[2] = 1.
    else:
        n = 1./n
        a[0] *= n
        a[1] *= n
        a[2] *= n

cdef inline void basis(double* a, double* u, double* v) noexcept:
    unit(a)
    if fabs(a[0]) <= .9:
        u[0], u[1], u[2] = 0., a[2], -a[1]
    else:
        u[0], u[1], u[2] = -a[2], 0., a[0]
    unit(u)
    v[0] = a[1]*u[2]-a[2]*u[1]
    v[1] = a[2]*u[0]-a[0]*u[2]
    v[2] = a[0]*u[1]-a[1]*u[0]
    unit(v)

cdef inline double floor_R(double r) noexcept:
    return max(1.08*r, r+.05)+1e-7

cdef bint solve(cnp.ndarray[real, ndim=2] H, cnp.ndarray[real, ndim=1] g, double lam,
                cnp.ndarray[real, ndim=1] x) except -1:
    # LAPACK consumes column-major data and overwrites both buffers.
    cdef double hd[49]
    cdef int piv[7]
    cdef int i,j,k=H.shape[0],info,nrhs=1
    for i in range(k):
        x[i] = g[i]
        for j in range(k):
            hd[k*i+j] = H[j,i]
        hd[k*i+i] += lam * max(H[i,i], 1.e-6)
    dgesv(&k,&nrhs,hd,&k,piv,&x[0],&k,&info)
    if info:
        return False
    for i in range(k):
        x[i] = -x[i]
    return True


cdef class Model:
    """Scratch arrays for one weighted LM solve, including rejected trials."""
    cdef int k
    cdef Py_ssize_t n
    cdef cnp.ndarray points, q, er, rho, z, res, J, work, weighted, meridian
    cdef double radius
    cdef double ca, sa

    def __init__(self, int k, cnp.ndarray[real, ndim=2] pts):
        if not 4 <= k <= 7 or pts.shape[1] != 3:
            raise ValueError("invalid model or point dimension")
        self.k, self.n, self.points = k, pts.shape[0], pts
        self.q = np.empty((self.n,3))
        self.er = np.empty_like(self.q)
        self.rho = np.empty(self.n)
        self.res = np.empty(self.n)
        self.work = np.empty(self.n)
        self.J = np.empty((self.n,k))
        self.weighted = np.empty_like(self.J)
        self.meridian = np.empty(self.n)

    cdef double cost(self, cnp.ndarray[real, ndim=1] a, cnp.ndarray[real, ndim=1] c,
                     double r, double t, cnp.ndarray[real, ndim=1] w, bint linearize):
        cdef Py_ssize_t i
        cdef int k = self.k
        cdef double x,y,z,d,b
        cdef cnp.ndarray[real, ndim=2] p=self.points
        # The model owns these C-contiguous work arrays for the whole solve.
        # Borrow their storage without opening buffers on every iteration.
        cdef double *q=<double*>self.q.data
        cdef double *er=<double*>self.er.data
        cdef double *rho=<double*>self.rho.data
        cdef double *res=<double*>self.res.data
        cdef double *work=<double*>self.work.data
        cdef double *h=NULL
        for i in range(self.n):
            q[3*i+0] = p[i,0]-c[0]
            q[3*i+1] = p[i,1]-c[1]
            q[3*i+2] = p[i,2]-c[2]
        if k != 4:
            self.z = self.q @ a
            h=<double*>self.z.data
        if k == 6:
            self.ca, self.sa = np.cos(t), np.sin(t)
        for i in range(self.n):
            x,y,z = q[3*i+0],q[3*i+1],q[3*i+2]
            if k != 4:
                x -= h[i]*a[0]
                y -= h[i]*a[1]
                z -= h[i]*a[2]
            d = sqrt(x*x+y*y+z*z)
            rho[i] = d
            if linearize:
                b = d if d > 1.e-12 else 1.
                er[3*i+0],er[3*i+1],er[3*i+2] = x/b,y/b,z/b
            if k == 6:
                res[i] = (d-r)*self.ca-h[i]*self.sa
            else:
                res[i] = d-r
        if k == 7:
            np.hypot(self.res,self.z,out=self.res)
            # Keep meridian length for the analytic derivative.
            if linearize:
                self.meridian[:] = self.res
            self.res -= t
        for i in range(self.n):
            work[i] = w[i]*res[i]*res[i]
        return self.work.sum()


    cdef void weight_jac(self, cnp.ndarray[real, ndim=1] weights):
        cdef Py_ssize_t i
        cdef int j
        cdef double *J=<double*>self.J.data
        cdef double *W=<double*>self.weighted.data
        for i in range(self.n):
            for j in range(self.k):
                W[i*self.k+j]=J[i*self.k+j]*weights[i]

    cdef void jac(self, u, v):
        cdef Py_ssize_t i
        cdef int k=self.k
        cdef double f,b,d
        cdef double *J=<double*>self.J.data
        cdef double *er=<double*>self.er.data
        cdef double *rho=<double*>self.rho.data
        cdef double *m=<double*>self.meridian.data
        cdef double *z
        cdef cnp.ndarray[real, ndim=1, mode="c"] x,y,xq,yq
        if k == 4:
            for i in range(self.n):
                J[i*k+0],J[i*k+1],J[i*k+2],J[i*k+3] = -er[3*i+0],-er[3*i+1],-er[3*i+2],-1.
            return
        z = <double*>self.z.data
        x,y = self.er @ u, self.er @ v
        if k >= 6:
            xq,yq = self.q @ u, self.q @ v
        for i in range(self.n):
            if k == 5:
                J[i*k+0],J[i*k+1] = -z[i]*x[i],-z[i]*y[i]
                J[i*k+2],J[i*k+3],J[i*k+4] = -x[i],-y[i],-1.
            elif k == 6:
                J[i*k+0] = -z[i]*self.ca*x[i]-self.sa*xq[i]
                J[i*k+1] = -z[i]*self.ca*y[i]-self.sa*yq[i]
                J[i*k+2],J[i*k+3],J[i*k+4] = -self.ca*x[i],-self.ca*y[i],-self.ca
                J[i*k+5] = -(rho[i]-self.radius)*self.sa-z[i]*self.ca
            else:
                d = m[i] if m[i] > 1.e-12 else 1.
                f,b = (rho[i]-self.radius)/d,z[i]/d
                J[i*k+0] = -f*z[i]*x[i]+b*xq[i]
                J[i*k+1] = -f*z[i]*y[i]+b*yq[i]
                J[i*k+2],J[i*k+3] = -f*x[i],-f*y[i]
                J[i*k+4],J[i*k+5],J[i*k+6] = -b,-f,-1.

    def trial(self, cnp.ndarray[real, ndim=1] a, cnp.ndarray[real, ndim=1] c,
              double r, double t, cnp.ndarray[real, ndim=1] w):
        if (self.points is None or self.points.shape[0]!=self.n or self.points.shape[1]!=3
                or a.shape[0]!=3 or c.shape[0]!=3 or w.shape[0]!=self.n):
            raise ValueError("invalid trial input")
        return self.cost(a,c,r,t,w,False)

    def run(self, cnp.ndarray[real, ndim=1] weights, origin, axis, double r,
            double t, double max_r, double max_angle, int iterations, anchor=None, bint probe=False):
        """k = 4 sphere, 5 cylinder, 6 cone, 7 torus. t = angle or minor radius."""
        cdef int k=self.k, i,j
        cdef cnp.ndarray[real, ndim=1] c=np.array(origin,dtype=float,order='C',copy=True)
        cdef cnp.ndarray[real, ndim=1] a=np.array(axis,dtype=float,order='C',copy=True)
        cdef cnp.ndarray[real, ndim=1] u=np.empty(3), v=np.empty(3), na=np.empty(3), nc=np.empty(3)
        cdef cnp.ndarray[real, ndim=1] step, full=np.empty(k), reduced
        if k==7:
            reduced=np.empty(6)
        if k in (5,6) and anchor is None and not probe:
            raise ValueError("an axial reference is required")
        cdef double lam=1.e-3, cost=0., trial, dr, dt, drop, norm2, slope, shift
        cdef bint reuse=False, active=False, accepted=False
        if self.points is None or self.points.shape[0]!=self.n or self.points.shape[1]!=3 or weights.shape[0] != self.n or a.shape[0]!=3 or c.shape[0]!=3:
            raise ValueError("invalid LM input shape")
        jt = self.weighted.T
        for i in range(iterations):
            if k != 4:
                basis(&a[0], &u[0], &v[0])
                if reuse and a.tobytes() != previous:
                    reuse = False
            if not reuse:
                # Preserve the trial's exact linearization only if the
                # next basis normalization did not move the axis by a bit.
                if k != 4:
                    previous = a.tobytes()
                    if accepted and previous != trial_axis:
                        accepted = False
                self.radius = r
                if accepted:
                    cost = trial
                    accepted = False
                else:
                    cost = self.cost(a,c,r,t,weights,True)
                self.jac(u,v)
                if probe:
                    return self.res.copy(), self.J.copy()
                self.weight_jac(weights)
                H,g = jt @ self.J, jt @ self.res
                if k == 7:
                    linear_res = self.res.copy()
                reuse = True
                active = False
            step = full
            if not solve(H,g,lam,step):
                break
            dr = r+step[3 if k==4 else 4 if k<7 else 5]
            dt = t
            if k == 7:
                dt += step[6]
                if dt > 1.e-3 and dr < floor_R(dt):
                    if not active:
                        slope = 1.08 if t*1.08 >= t+.05 else 1.
                        J6 = np.empty((self.n,6))
                        J6[:,:5] = self.J[:,:5]
                        J6[:,5] = self.J[:,5]*slope+self.J[:,6]
                        jt6 = J6.T*weights
                        H6,g6 = jt6@J6,jt6@linear_res
                        active = True
                    step = reduced
                    if not solve(H6,g6,lam,step):
                        lam *= 10.
                        continue
                    dt = t+step[5]
                    dr = floor_R(dt)
                if dt <= 1.e-3 or dr < floor_R(dt)-1.e-12 or dr>max_r or dt>max_r:
                    lam *= 10.
                    continue
            elif k == 6:
                dt += step[5]
                if not (1.e-4 < dr < max_r and 1.e-4 < fabs(dt) < max_angle):
                    lam *= 10.
                    continue
            elif dr <= 1.e-4 or dr > max_r:
                lam *= 10.
                continue
            if k==4:
                for j in range(3):
                    nc[j] = c[j]+step[j]
            else:
                for j in range(3):
                    na[j] = a[j]+step[0]*u[j]+step[1]*v[j]
                    nc[j] = c[j]+step[2]*u[j]+step[3]*v[j]
                    if k==7:
                        nc[j] += step[4]*a[j]
                unit(&na[0])
                if k!=7:
                    shift = np.dot(nc-anchor,na)
                    for j in range(3):
                        nc[j] -= shift*na[j]
                    if dt<0.:
                        dt = -dt
                        na *= -1.
            trial = self.cost(na,nc,dr,dt,weights,True)
            if trial < cost:
                accepted = True
                if k!=4:
                    trial_axis = na.tobytes()
                drop = cost-trial
                c,nc = nc,c
                if k!=4:
                    a,na = na,a
                r,t = dr,dt
                reuse = False
                lam = max(lam*.3,1.e-9)
                if k==4:
                    if sqrt(np.dot(step,step))<1.e-8:
                        break
                else:
                    norm2 = np.dot(step,step)
                    if k==7:
                        if drop <= 1.e-9*max(cost,1.e-14) or norm2<1.e-15:
                            break
                    elif drop <= 1.e-8*max(cost,1.e-12) or norm2<1.e-14:
                        break
            else:
                lam *= 5.
                if lam>1.e8:
                    break
        return c,a,r,t


def samples(cnp.ndarray[real, ndim=3] tri):
    cdef Py_ssize_t i,n=tri.shape[0]
    cdef int j
    cdef double a,b,c,t=1./3.
    if tri.shape[1]!=3 or tri.shape[2]!=3:
        raise ValueError("expected triangles")
    cdef cnp.ndarray[real, ndim=3] out=np.empty((n,7,3))
    for i in range(n):
        for j in range(3):
            a,b,c = tri[i,0,j], tri[i,1,j], tri[i,2,j]
            out[i,0,j],out[i,1,j],out[i,2,j] = a,b,c
            out[i,3,j],out[i,4,j],out[i,5,j] = .5*a+.5*b,.5*b+.5*c,.5*a+.5*c
            out[i,6,j] = a*t+b*t+c*t
    return out

def valid_normals(cnp.ndarray[real, ndim=3] tri, cnp.ndarray[real, ndim=1] area, double total):
    cdef Py_ssize_t i,n=tri.shape[0]
    cdef int j,k
    cdef double a,b,c,d,cut=max(1.e-9,1.e-5*(total/max(n,1)))
    if tri.shape[1]!=3 or tri.shape[2]!=3 or area.shape[0]!=n:
        raise ValueError("expected matching triangles and areas")
    cdef cnp.ndarray[cnp.npy_bool, ndim=1] mask = np.empty(n, dtype=bool)
    cdef bint any_valid=False
    for i in range(n):
        d = 0.
        for j in range(3):
            k = 0 if j==2 else j+1
            a,b,c = tri[i,k,0]-tri[i,j,0],tri[i,k,1]-tri[i,j,1],tri[i,k,2]-tri[i,j,2]
            d = max(d,a*a+b*b+c*c)
        mask[i] = area[i]>=cut and 2.*area[i]/max(sqrt(d),1.e-12)>=.015
        any_valid |= mask[i]
    if not any_valid:
        mask = area >= max(1.e-9,1.e-6*(total/max(n,1)))
        if not mask.any():
            mask.fill(True)
    return mask

# NumPy uses this same lower-triangle gufunc for binary64 eigh.
# Keep the public implementation on builds without the gufunc.
_eigh = getattr(getattr(np.linalg, "_umath_linalg", None), "eigh_lo", np.linalg.eigh)


def plane(cnp.ndarray[real, ndim=3] tri, cnp.ndarray[real, ndim=2] normals,
          cnp.ndarray[real, ndim=2] centers, cnp.ndarray[real, ndim=1] w,
          int steps, double scale):
    """Triangle integrals. Accumulate all four moment matrices in one traversal."""
    cdef int j,k,l,it
    cdef Py_ssize_t n=tri.shape[0],i
    cdef double sums[4][3][3]
    cdef double d[3]
    cdef double total,s,t,cut,u
    if (tri.shape[1]!=3 or tri.shape[2]!=3 or normals.shape[1]!=3 or centers.shape[1]!=3
            or normals.shape[0]!=n or centers.shape[0]!=n or w.shape[0]!=n or n<2 or steps<1):
        raise ValueError("invalid plane input")
    cdef cnp.ndarray[real, ndim=1] cur=w, origin=np.empty(3), axis=np.empty(3), res
    cdef cnp.ndarray[real, ndim=2] cov=np.empty((3,3))
    cdef cnp.ndarray[real, ndim=2] proj
    cdef cnp.ndarray[real, ndim=1] ordered
    for it in range(steps):
        total=cur.sum()
        if total<1.e-15:
            cur=w
            total=cur.sum()
        for j in range(3):
            origin[j]=0.
            for i in range(n):
                origin[j]+=cur[i]*centers[i,j]
            origin[j]/=total
        for l in range(4):
            for j in range(3):
                for k in range(j+1):
                    sums[l][j][k]=0.
        for i in range(n):
            s=cur[i]/(12.*total)
            for l in range(4):
                for j in range(3):
                    d[j]=(tri[i,l,j] if l<3 else centers[i,j])-origin[j]
                for j in range(3):
                    t=s*d[j]
                    for k in range(j+1):
                        sums[l][j][k]+=t*d[k]
        for j in range(3):
            for k in range(j+1):
                cov[j,k]=cov[k,j]=sums[0][j][k]+sums[1][j][k]+sums[2][j][k]+9.*sums[3][j][k]
        axis[:] = _eigh(cov)[1][:,0]
        if not (axis[0]==axis[0] and axis[1]==axis[1] and axis[2]==axis[2]):
            axis[:] = np.linalg.eigh(cov)[1][:,0]
        unit(&axis[0])
        # IRLS uses absolute residuals, so only the final sign matters.
        if it+1<steps:
            rel = tri-origin
            proj = rel@axis
            res = np.empty(n)
            for i in range(n):
                res[i] = max(fabs(proj[i,0]),fabs(proj[i,1]),fabs(proj[i,2]))
            ordered=res.copy()
            if n<=32:
                ordered.sort()
            else:
                ordered.partition(((n-1)//2,n//2))
            cut = max(1.e-6, 3.*max(scale,ordered[n//2]+ordered[(n-1)//2]))
            cur=np.empty(n)
            for i in range(n):
                u=res[i]/cut
                t=1.-u*u
                cur[i]=w[i]*(t*t) if u<1. else 0.
    if (cur*(normals@axis)).sum()<0.:
        axis *= -1.
    return origin,axis



def norm3(cnp.ndarray[real, ndim=2] data):
    cdef Py_ssize_t i, n=data.shape[0]
    cdef cnp.ndarray[real, ndim=1] out=np.empty(n)
    cdef double x,y,z
    if data.shape[1]!=3:
        raise ValueError("expected three columns")
    for i in range(n):
        x,y,z = data[i,0],data[i,1],data[i,2]
        out[i] = sqrt(x*x+y*y+z*z)
    return out

def exceeds_vertex_limit(kind, params, cnp.ndarray[real, ndim=3] tri, double limit):
    """Conservative scalar screen for a single boundary triangle.

    Evaluate the distance to the infinite support (double cone for cone).
    All close calls still go through the original seven-point evaluator.
    """
    cdef double x,y,z,h,rho,a,b,c,r=0.,t=0.,ca=1.,sa=0.,err,scale
    cdef int i,k
    if tri.shape[0]!=1 or tri.shape[1]!=3 or tri.shape[2]!=3 or limit<=0.:
        return False
    if kind=="plane":
        k=0
        origin=params["origin"]
        a,b,c=params["normal"]
    elif kind=="sphere":
        k=1
        origin=params["center"]
        a=b=c=0.
        r=params["radius"]
    elif kind=="cylinder":
        k=2
        origin=params["origin"]
        a,b,c=params["axis"]
        r=params["radius"]
    elif kind=="cone":
        k=3
        origin=params["apex"]
        a,b,c=params["axis"]
        ca=np.cos(params["half_angle"])
        sa=np.sin(params["half_angle"])
    elif kind=="torus":
        k=4
        origin=params["center"]
        a,b,c=params["axis"]
        r=params["major_radius"]
        t=params["minor_radius"]
    else:
        return False
    cdef double ox,oy,oz
    ox,oy,oz=origin
    for i in range(3):
        x,y,z=tri[0,i,0]-ox,tri[0,i,1]-oy,tri[0,i,2]-oz
        scale=fabs(x)+fabs(y)+fabs(z)+fabs(r)+fabs(t)
        h=x*a+y*b+z*c
        if k==0:
            err=h
        else:
            x-=h*a
            y-=h*b
            z-=h*c
            rho=sqrt(x*x+y*y+z*z)
            if k==4:
                err=sqrt((rho-r)*(rho-r)+h*h)-t
            elif k==3:
                err=rho*ca-h*sa
            else:
                err=rho-r
        if fabs(err)>limit*1.01+1.e-11*scale:
            return True
    return False

# Explore all possible nearest-spine frames at a single vertex x.
from libc.math cimport sin, cos
cdef bint _possible(double[:,::1] rows, double* n, double* u, double* v,
                    double delta, double mid, double half, double lo, double hi,
                    double gap, double s, double d, int depth, int* fuel) noexcept:
    # At x let h*n point from the nearest spine point to x, e be
    # the spine tangent and U the outward spine radial. For offset v,
    # t=|e.v|, m=|v|^2, A=R+h*n.U+v.U, exact squared spine distance is
    # h^2 + 2h*n.v + m - 2R*(hypot(A,t)-A). It lies in (r +/- d)^2.
    # With D0=||h*n+v_perp||, A<=R+D0, so distance <= hypot(R+D0,t)-R.
    # Thus D0 >= h-2d-sag(s,t), s <= R+r-d. Squaring yields the lower
    # bound below (trivial if h <= 2d+sag, by D0^2 >= 0).
    # For the upper bound orient e so U.f>=0, f=n cross e. Then v.U>=-L
    # for L=min(|v|, |v.n|+max(0,-v.f)). When gap <= R-h and gap>L,
    # 2R*(hypot(A,t)-A) <= R*t^2/(R-h-L). Use r<=h+d.
    # The six normalized cube faces cover n. Normalization is 1-Lipschitz
    # there. A shortest rotation taking the cell center to n moves every
    # basis vector by <= delta. The remaining circle spans all tangent
    # directions, adding <= half to the chord uncertainty. Unresolved
    # cells, depth limits and work limits always mean "possible".
    cdef double a=cos(mid), b=sin(mid), ev,bv,nv,l,m,t,h,t2,slack
    cdef double e[3]
    cdef double f[3]
    cdef int j,i
    fuel[0]-=1
    if fuel[0]<=0:
        return True
    for j in range(3):
        e[j]=a*u[j]+b*v[j]
        f[j]=a*v[j]-b*u[j]
    for i in range(rows.shape[0]):
        nv=rows[i,0]*n[0]+rows[i,1]*n[1]+rows[i,2]*n[2]
        l=rows[i,3]
        m=rows[i,4]
        slack=delta*l + 1.e-10*s
        ev=fabs(rows[i,0]*e[0]+rows[i,1]*e[1]+rows[i,2]*e[2])
        t=max(0.,ev-(delta+half)*l-1.e-10*s)
        t2=t*t
        # D <= hypot(R + ||h n + v_perp||, t) - R.
        if nv+slack < -2*d-(m-t2)/(2*lo)-t2/(s+sqrt(s*s-m)):
            return False
        if l>=gap:
            bv=rows[i,0]*f[0]+rows[i,1]*f[1]+rows[i,2]*f[2]
            h=min(l,fabs(nv)+slack+max(0.,(delta+half)*l-bv))
            if h>=gap:
                continue
        else:
            h=l
        t=min(l,ev+(delta+half)*l+1.e-10*s)
        t2=t*t
        if nv-slack > 2*d*(1+d/lo) - (m-t2)/(2*hi) + .5*t2*(1+h/lo)/(gap-h):
            return False
    if depth==0 or half<delta:
        return True
    return (_possible(rows,n,u,v,delta,mid-half*.5,half*.5,lo,hi,gap,s,d,depth-1,fuel)
            or _possible(rows,n,u,v,delta,mid+half*.5,half*.5,lo,hi,gap,s,d,depth-1,fuel))

cdef bint _frame(double[:,::1] rows,int dim,double sign,double a,double b,double size,
                 double lo,double hi,double gap,double s,double d,int depth,int* fuel) noexcept:
    cdef double n[3]
    cdef double u[3]
    cdef double v[3]
    cdef double delta=size*1.415
    cdef double pi=3.141592653589793
    cdef int i,j
    n[dim]=sign
    n[(dim+1)%3]=a
    n[(dim+2)%3]=b
    basis(n,u,v)
    if not _possible(rows,n,u,v,delta,0.,pi,lo,hi,gap,s,d,12,fuel):
        return False
    if depth==0 or fuel[0]<=0:
        return True
    size*=.5
    for i in range(2):
        for j in range(2):
            if _frame(rows,dim,sign,a+(2*i-1)*size,b+(2*j-1)*size,size,
                      lo,hi,gap,s,d,depth-1,fuel):
                return True
    return False

def cap_test(double[:,::1] rows, double lo, double hi, double gap, double s, double d):
    cdef int i,j, fuel=50000
    if rows.shape[1]!=5:
        raise ValueError("invalid offsets")
    for i in range(3):
        for j in range(2):
            if _frame(rows,i,2*j-1,0.,0.,1.,lo,hi,gap,s,d,10,&fuel):
                return False
    return True




def plane_moments(cnp.ndarray[real,ndim=4] tri, cnp.ndarray[real,ndim=3] centers,
                  cnp.ndarray[real,ndim=2] w, cnp.ndarray[real,ndim=1] total):
    # Same four independent triangle-integral reductions as scalar TLS.
    cdef Py_ssize_t m=tri.shape[0], n=tri.shape[1], b,i
    cdef double sums[4][3][3]
    cdef double d[3]
    cdef int j,l,k
    cdef double s,t
    if (tri.shape[2]!=3 or tri.shape[3]!=3 or centers.shape[0]!=m
            or centers.shape[1]!=n or centers.shape[2]!=3 or w.shape[0]!=m
            or w.shape[1]!=n or total.shape[0]!=m):
        raise ValueError("invalid batch dimensions")
    cdef cnp.ndarray[real,ndim=2] origin=np.empty((m,3))
    cdef cnp.ndarray[real,ndim=3] cov=np.empty((m,3,3))
    for b in range(m):
        for j in range(3):
            t=0.
            for i in range(n):
                t+=w[b,i]*centers[b,i,j]
            origin[b,j]=t/total[b]
        for l in range(4):
            for j in range(3):
                for k in range(j+1):
                    sums[l][j][k]=0.
        for i in range(n):
            s=w[b,i]/(12.*total[b])
            for l in range(4):
                for j in range(3):
                    d[j]=(tri[b,i,l,j] if l<3 else centers[b,i,j])-origin[b,j]
                for j in range(3):
                    t=s*d[j]
                    for k in range(j+1):
                        sums[l][j][k]+=t*d[k]
        for j in range(3):
            for k in range(j+1):
                cov[b,j,k]=cov[b,k,j]=sums[0][j][k]+sums[1][j][k]+sums[2][j][k]+9.*sums[3][j][k]
    return origin,cov


def batch_mask(cnp.ndarray[real,ndim=4] tri, cnp.ndarray[real,ndim=2] area,
               cnp.ndarray[real,ndim=1] total):
    cdef Py_ssize_t m=tri.shape[0],n=tri.shape[1],i,b
    cdef int j,k
    cdef double x,y,z,d,cut
    cdef bint found
    if (tri.shape[2]!=3 or tri.shape[3]!=3 or area.shape[0]!=m
            or area.shape[1]!=n or total.shape[0]!=m or n<1):
        raise ValueError("invalid batch dimensions")
    cdef cnp.ndarray[cnp.npy_bool,ndim=2] mask=np.empty((m,n),dtype=bool)
    for b in range(m):
        found=False
        cut=max(1.e-9,1.e-5*(total[b]/n))
        for i in range(n):
            d=0.
            for j in range(3):
                k=0 if j==2 else j+1
                x=tri[b,i,k,0]-tri[b,i,j,0]
                y=tri[b,i,k,1]-tri[b,i,j,1]
                z=tri[b,i,k,2]-tri[b,i,j,2]
                d=max(d,x*x+y*y+z*z)
            mask[b,i]=area[b,i]>=cut and 2.*area[b,i]/max(sqrt(d),1.e-12)>=.015
            found |= mask[b,i]
        if not found:
            cut=max(1.e-9,1.e-6*(total[b]/n))
            for i in range(n):
                mask[b,i]=area[b,i]>=cut
                found |= mask[b,i]
            if not found:
                for i in range(n):
                    mask[b,i]=True
    return mask


@cython.boundscheck(True)
def components(cnp.ndarray[cnp.int32_t,ndim=1] ids, cnp.ndarray[cnp.int32_t,ndim=1] ptr,
               cnp.ndarray[cnp.int32_t,ndim=1] neighbors, cnp.ndarray[cnp.int32_t,ndim=1] edges,
               cnp.ndarray[cnp.npy_bool,ndim=1] allowed):
    # Preserve seed and CSR order, including the first visit of duplicate IDs.
    cdef Py_ssize_t i,j,head,tail
    cdef int f,nb
    cdef cnp.ndarray[cnp.npy_bool,ndim=1] todo=np.zeros(ptr.shape[0]-1,dtype=bool)
    cdef cnp.ndarray[cnp.int32_t,ndim=1] queue=np.empty_like(ids)
    result=[]
    for i in range(ids.shape[0]):
        todo[ids[i]]=True
    for i in range(ids.shape[0]):
        f=ids[i]
        if not todo[f]:
            continue
        todo[f]=False
        queue[0]=f
        head,tail=0,1
        while head<tail:
            f=queue[head]
            head+=1
            for j in range(ptr[f],ptr[f+1]):
                nb=neighbors[j]
                if todo[nb] and (allowed is None or allowed[edges[j]]):
                    todo[nb]=False
                    queue[tail]=nb
                    tail+=1
        result.append(queue[:tail].copy())
    return result

def metrics(kind, params, cnp.ndarray[real,ndim=3] tri, cnp.ndarray[real,ndim=2] normals,
            cnp.ndarray[real,ndim=2] centers, areas, quad, result_type, weights=None):
    """Fused sample construction, distance and normal evaluation.

    Keep NumPy matvec operations (including the original row counts), hypot,
    angular functions, einsum and pairwise reductions exactly as in Python.
    The sign of distance is immaterial to both error paths.
    """
    cdef Py_ssize_t n=tri.shape[0],i,base
    cdef int j,k,width=7
    cdef double r=0., t=0., ca=1.,sa=0.,sign=1.
    cdef double x,y,z,a,b,c,ln,inv,h,rho,side,third=1./3.
    cdef cnp.ndarray[real,ndim=1] o,axis,height,dist,dots,err,ang,ordered,aw
    cdef cnp.ndarray[real,ndim=2] q,sn,d
    if (tri.shape[1]!=3 or tri.shape[2]!=3 or normals.shape[0]!=n or normals.shape[1]!=3
            or centers.shape[0]!=n or centers.shape[1]!=3 or n==0):
        raise ValueError("invalid evaluation support")
    if kind=="plane":
        k=3
        o=np.asarray(params["origin"],dtype=float)
        axis=np.asarray(params["normal"],dtype=float)
        if areas is None:
            width=3
    else:
        sign=1. if weights is not None or params["outward"] else -1.
        if kind=="sphere":
            k=4
            o=np.asarray(params["center"],dtype=float)
            axis=o
            r=params["radius"]
        else:
            axis=np.asarray(params["axis"],dtype=float)
            if kind=="cylinder":
                k=5
                o=np.asarray(params["origin"],dtype=float)
                r=params["radius"]
            elif kind=="cone":
                k=6
                o=np.asarray(params["apex"],dtype=float)
                t=params["half_angle"]
                ca,sa=np.cos(t),np.sin(t)
            elif kind=="torus":
                k=7
                o=np.asarray(params["center"],dtype=float)
                r,t=params["major_radius"],params["minor_radius"]
            else:
                raise ValueError("invalid primitive")
    if o.shape[0]!=3 or axis.shape[0]!=3:
        raise ValueError("invalid axis or origin")
    q=np.empty((n*width,3))
    for i in range(n):
        base=width*i
        for j in range(3):
            a,b,c=tri[i,0,j],tri[i,1,j],tri[i,2,j]
            q[base,j],q[base+1,j],q[base+2,j]=a-o[j],b-o[j],c-o[j]
            if width==7:
                q[base+3,j]=.5*a+.5*b-o[j]
                q[base+4,j]=.5*b+.5*c-o[j]
                q[base+5,j]=.5*a+.5*c-o[j]
                q[base+6,j]=a*third+b*third+c*third-o[j]
    if k==3:
        dist=q@axis
        dots=np.einsum("ij,j->i",normals,axis)
    else:
        dist=np.empty(n*width)
        if k!=4:
            height=q@axis
        for i in range(n*width):
            x,y,z=q[i,0],q[i,1],q[i,2]
            if k!=4:
                h=height[i]
                x-=h*axis[0]
                y-=h*axis[1]
                z-=h*axis[2]
            rho=sqrt(x*x+y*y+z*z)
            if k==6:
                side=rho*ca-h*sa
                if h*ca+rho*sa<0.:
                    x,y,z=q[i,0],q[i,1],q[i,2]
                    ln=sqrt(x*x+y*y+z*z)
                    side=ln if side>=0. else -ln
                dist[i]=side
            else:
                dist[i]=rho-r
        if k==7:
            np.hypot(dist,height,out=dist)
            dist-=t
        sn=centers-o
        if k!=4:
            height=sn@axis
        for i in range(n):
            x,y,z=sn[i,0],sn[i,1],sn[i,2]
            if k!=4:
                h=height[i]
                x-=h*axis[0]
                y-=h*axis[1]
                z-=h*axis[2]
            ln=sqrt(x*x+y*y+z*z)
            if ln<=1.e-12:
                ln=1.
            x,y,z=x/ln,y/ln,z/ln
            if k==6:
                x,y,z=ca*x-sa*axis[0],ca*y-sa*axis[1],ca*z-sa*axis[2]
            if k==7:
                x=centers[i,0]-(o[0]+r*x)
                y=centers[i,1]-(o[1]+r*y)
                z=centers[i,2]-(o[2]+r*z)
                ln=sqrt(x*x+y*y+z*z)
                if ln<=1.e-12:
                    ln=1.
                x,y,z=x/ln,y/ln,z/ln
            sn[i,0],sn[i,1],sn[i,2]=x*sign,y*sign,z*sign
        dots=np.einsum("ij,ij->i",normals,sn)
        if weights is not None:
            params["outward"]=bool((weights*dots).sum()>=0.)
            if not params["outward"]:
                dots *= -1.
    for i in range(n):
        if dots[i]>1.:
            dots[i]=1.
        elif dots[i]<-1.:
            dots[i]=-1.
    err=np.degrees(np.arccos(dots))
    d=np.abs(dist).reshape(n,width)
    if areas is None:
        mv=d[:,:3].max(axis=1)
        return mv, mv if width==3 else d.max(axis=1), err
    cdef double total=areas.sum(), rms,peak_v,peak_i,max_n,mean_n,pos,f,p95,low,high
    cdef Py_ssize_t lo,hi
    peak_v=d[:,:3].max()
    peak_i=d.max()
    if total>0.:
        rms=sqrt((areas*((d*d)@quad)).sum()/total)
    else:
        rms=sqrt(np.mean(d*d))
    mask=valid_normals(tri,areas,total)
    ang=err[mask]
    aw=areas[mask]
    inv=aw.sum()
    mean_n=(aw*ang).sum()/inv if inv>0. else np.mean(ang)
    pos=.95*(ang.shape[0]-1)
    lo=<Py_ssize_t>pos
    hi=min(lo+1,ang.shape[0]-1)
    max_n=ang.max()
    if ang.shape[0]<=32:
        ang.sort()
    else:
        ang.partition((lo,hi))
    low,high=ang[lo],ang[hi]
    f=pos-lo
    p95=low+(high-low)*f if f<.5 else high-(high-low)*(1.-f)
    return result_type(kind,params,peak_v,peak_i,rms,max_n,p95,mean_n,total,n)

def extent(cnp.ndarray[real,ndim=2] points):
    cdef Py_ssize_t i
    cdef int j
    cdef double lo[3]
    cdef double hi[3]
    cdef double x
    if not points.shape[0] or points.shape[1]!=3:
        raise ValueError("expected nonempty points")
    for j in range(3):
        lo[j]=hi[j]=points[0,j]
    for i in range(1,points.shape[0]):
        for j in range(3):
            x=points[i,j]
            if x<lo[j]:
                lo[j]=x
            if x>hi[j]:
                hi[j]=x
    return np.array([hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]])


def cone_design(cnp.ndarray[real,ndim=1] x, cnp.ndarray[real,ndim=1] y,
                cnp.ndarray[real,ndim=1] z, cnp.ndarray[real,ndim=1] nx,
                cnp.ndarray[real,ndim=1] ny, cnp.ndarray[real,ndim=1] w):
    cdef Py_ssize_t n=x.shape[0],i,m=0,j=0
    cdef double sw,mx,my
    if y.shape[0]!=n or z.shape[0]!=n or nx.shape[0]!=n or ny.shape[0]!=n or w.shape[0]!=n:
        raise ValueError("different support lengths")
    cdef cnp.ndarray[real,ndim=1] length=np.hypot(nx,ny), b
    cdef cnp.ndarray[real,ndim=2] A
    for i in range(n):
        m+=length[i]>.05
    if m<4:
        return None
    A=np.empty((2*m,4))
    b=np.empty(2*m)
    for i in range(n):
        if length[i]>.05:
            sw=sqrt(w[i])
            mx=nx[i]/length[i]
            my=ny[i]/length[i]
            A[j,0],A[j,1],A[j,2],A[j,3]=sw,0.,sw*mx,sw*z[i]*mx
            A[j+m,0],A[j+m,1],A[j+m,2],A[j+m,3]=0.,sw,sw*my,sw*z[i]*my
            b[j],b[j+m]=sw*x[i],sw*y[i]
            j+=1
    return A,b


def circle_design(cnp.ndarray[real,ndim=1] x, cnp.ndarray[real,ndim=1] y,
                  cnp.ndarray[real,ndim=1] nx, cnp.ndarray[real,ndim=1] ny,
                  cnp.ndarray[real,ndim=1] w, double total, double max_r):
    """Normal-guided candidates and row-ordered weighted Kasa design."""
    cdef Py_ssize_t n=x.shape[0],i,m=0,j=0
    cdef double sw,dx,dy,mx,my,mxb,myb,den,rho,xb,yb
    if y.shape[0]!=n or nx.shape[0]!=n or ny.shape[0]!=n or w.shape[0]!=n:
        raise ValueError("different support lengths")
    cdef cnp.ndarray[real,ndim=1] length=np.hypot(nx,ny), b=np.empty(n)
    cdef cnp.ndarray[real,ndim=1] tmp=np.empty(n), tmp2=np.empty(n), valid=np.empty(n)
    cdef cnp.ndarray[real,ndim=2] A=np.empty((n,3))
    xb=(w*x).sum()/total
    yb=(w*y).sum()/total
    for i in range(n):
        dx,dy=x[i]-xb,y[i]-yb
        sw=sqrt(w[i])
        A[i,0],A[i,1],A[i,2]=2.*dx*sw,2.*dy*sw,sw
        b[i]=(dx*dx+dy*dy)*sw
        if length[i]>.15:
            valid[m]=w[i]
            tmp[m]=w[i]*(nx[i]/length[i])
            tmp2[m]=w[i]*(ny[i]/length[i])
            m+=1
    cands=[]
    if m>=3:
        if m<n:
            total=valid[:m].sum()
            tmp=tmp[:m]
            tmp2=tmp2[:m]
        mxb=tmp.sum()/total
        myb=tmp2.sum()/total
        for i in range(n):
            if length[i]>.15:
                mx=nx[i]/length[i]-mxb
                my=ny[i]/length[i]-myb
                tmp[j]=w[i]*(mx*mx+my*my)
                tmp2[j]=w[i]*((x[i]-xb)*mx+(y[i]-yb)*my)
                j+=1
        den=tmp.sum()
        if den>1.e-8*total:
            rho=tmp2.sum()/den
            if 1.e-4<fabs(rho)<max_r:
                cands.append((xb-rho*mxb,yb-rho*myb,fabs(rho)))
    return cands,xb,yb,A,b


def moment(cnp.ndarray[real,ndim=1] w, cnp.ndarray[real,ndim=2] a,
           cnp.ndarray[real,ndim=2] b):
    """Ordered binary64 i,ij,ik->jk, including both triangles of the matrix."""
    cdef double sums[3][3]
    cdef double t
    cdef Py_ssize_t i
    cdef int j,k
    cdef cnp.ndarray[real,ndim=2] out=np.empty((3,3))
    if a.shape[1]!=3 or b.shape[1]!=3 or a.shape[0]!=w.shape[0] or b.shape[0]!=w.shape[0]:
        raise ValueError("invalid moment support")
    for j in range(3):
        for k in range(3):
            sums[j][k]=0.
    for i in range(w.shape[0]):
        for j in range(3):
            t=w[i]*a[i,j]
            for k in range(3):
                sums[j][k]+=t*b[i,k]
    for j in range(3):
        for k in range(3):
            out[j,k]=sums[j][k]
    return out
