"""Predeclared predictions. Pure NumPy, no autograd or grid sampler."""
import numpy as np

def coordinates(loc,size):
    # Separate FP32 operations. CPU 2.6 unnormalize: (grid+1)*(size/2)-.5.
    a=loc.astype('d')*size-.5
    s=size.astype('f')
    b=loc*s-np.float32(.5)
    grid=2*loc-1
    c=(grid+1)*(s/2)-np.float32(.5)
    assert b.dtype==c.dtype==np.float32
    return a,b.astype('d'),c.astype('d')

class Oracle:
    def __init__(self,data):
        v,l,w,sh,st,u=data
        self.loc=l
        self.size=np.broadcast_to(sh[:,::-1][None,None,None,:,None,:],l.shape)
        self.a,self.b,self.c=coordinates(l,self.size)
        self.v=v.astype('d')
        self.start=st[None,None,None,:,None]
        self.width=self.size[...,0]
        self.w=w.astype('d')
        self.u=u.astype('d').reshape(*l.shape[:3],v.shape[-1])
        self.batch=np.arange(len(l))[:,None,None,None,None]
        self.head=np.arange(l.shape[2])[None,None,:,None,None]

    def pixel(self,ij):
        valid=((ij>=0)&(ij<self.size)).all(-1)
        index=self.start+ij[...,1]*self.width+ij[...,0]
        return self.v[self.batch,np.where(valid,index,0),self.head]*valid[...,None]

    def calc(self,z,strict=False,left=False):
        # For an exact knot choose the floor cell (right). Left is diagnostic only.
        lo=(np.ceil(z)-1 if left else np.floor(z)).astype('int64')
        x,y=np.moveaxis(z-lo,-1,0)
        p,q,r,s=[self.pixel(lo+d) for d in ((0,0),(1,0),(0,1),(1,1))]
        def blend(v,t,f):
            return v*(1-f[...,None])+t*f[...,None]
        vv=blend(blend(p,q,x),blend(r,s,x),y)
        out=(vv*self.w[...,None]).sum((3,4)).reshape(*z.shape[:2],-1)
        def dot(v):
            return np.einsum('bqhlpc,bqhc->bqhlp',v,self.u)
        corners=np.stack(list(map(dot,(p,q,r,s))),-1)
        a,b,c,d=np.moveaxis(corners,-1,0)
        slope=np.stack(((b-a)*(1-y)+(d-c)*y,(c-a)*(1-x)+(d-b)*x),-1)
        g=slope*self.size*self.w[...,None]
        if strict:
            g*=((z>-1)&(z<self.size)).all(-1,keepdims=True)
        return g,corners,out,dot(vv)

    def predictions(self):
        return (self.calc(self.a)[0],self.calc(self.b,strict=True)[0],self.calc(self.c)[0])

    def value_gradient(self,z,strict):
        lo=np.floor(z).astype('int64')
        frac=z-lo
        g=np.zeros_like(self.v)
        for d in ((0,0),(0,1),(1,0),(1,1)):
            pos=lo+d
            mask=((pos>=0)&(pos<self.size)).all(-1)
            if strict:mask&=((z>-1)&(z<self.size)).all(-1)
            idx=self.start+pos[...,1]*self.width+pos[...,0]
            coeff=np.where(d,frac,1-frac).prod(-1)*self.w*mask
            update=coeff[...,None]*self.u[:,:,:,None,None,:]
            np.add.at(g,(self.batch,np.where(mask,idx,0),self.head),update)
        return g
