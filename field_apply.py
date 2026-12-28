"""Project phrase variation away from register and range on the actual voiced clock."""
import torch
from torch.nn import functional as F
from phrase_field import K,sample,frames
def predict(system,z,seq,d,q):
    model=system.field
    seed=system.field_seed
    mode=system.reading
    pts=sample(q,d)
    if mode=='off':return torch.zeros_like(q[0,:,0])
    if mode in ('center','register','shape'):
        raw=model.make(z,seq,d,pts,seed,mode)
        return frames(raw,d,q)
    stable=model.make(z,seq,d,pts,seed,'center')
    center=frames(stable,d,q)
    idx=torch.searchsorted(d[0].cumsum(0),torch.arange(q.size(1),device=d.device),right=True)
    mask=(idx<d.size(1))&(seq[0,idx.clamp_max(d.size(1)-1),0]>=4)
    w=q[0,:,3].sigmoid().square()*mask
    mass=w.sum().clamp_min(1.e-6);mean=lambda x:(x*w).sum()/mass
    anchor=(q[0,:,0]+center)*K
    level=anchor-mean(anchor)
    def adjust(mode):
        gesture=model.make(z,seq,d,pts,seed,mode)
        x=frames(gesture-stable,d,q)*K*mask
        # In the weighted inner product both constraint vectors fade at unvoiced frames.
        u=w/mean(w).clamp_min(1.e-7)
        v=w*(level-mean(u*level))
        x=x-mean(x)*u
        x=x-v*mean(x*level)/mean(level*v).clamp_min(1.e-6)
        x=x-mean(x)*u
        return x/mean(x.square()).clamp_min(1.e-10).sqrt()
    pair=torch.stack([adjust('phrase'),adjust('independent')])
    scale=(1.85/pair.abs().max().clamp_min(1.)).clamp_max(.72)
    noise=scale*pair
    system.field_stats=torch.stack([torch.stack((mean(g),mean(g*level),mean(g.square()).sqrt(),mean((center*K).abs())))for g in noise])
    if mode not in ('phrase','independent'):raise ValueError('unknown register mode')
    return center+noise[int(mode=='independent')]/K
def joined(system,tr,changes):
    from sequence import encode_units
    seq,off,size,_=encode_units(system.lex,tr['units'],system.words)
    tok=torch.tensor([seq],device=system.dev)
    units=len(seq);z=torch.zeros((1,units,396),device=system.dev)
    owner=[None]*units;views=[]
    for (a,b,left,right,edges,loc,sz,y),latent,move in zip(tr['parts'],tr['latents'],changes):
        q=torch.as_tensor(y,device=system.dev).clone()
        q[:,0]+=move
        views.append((left,right,edges,loc,sz))
        for k in range(a,b):
            for j in range(size[k]):
                u=loc[k-left]+j;w=off[k]+j
                assert owner[w]is None
                owner[w]=q[edges[u]:edges[u+1]]
                z[0,w]=latent[0,u]
    # Nonlexical tokens have zero displacement and mark phrase boundaries.
    rest=torch.tensor([[0.,0.,0.,-30.]],device=system.dev)
    cells=[a if a is not None else rest for a in owner]
    widths=torch.tensor([[len(x)for x in cells]],device=system.dev)
    correction=predict(system,z,tok,widths,torch.cat(cells)[None])
    chunks=correction.split(widths[0].tolist())
    for (left,right,edges,loc,sz),move in zip(views,changes):
        for k in range(left,right):
            for j in range(size[k]):
                unit=loc[k-left]+j;sl=slice(edges[unit],edges[unit+1])
                value=chunks[off[k]+j]
                if len(value)!=sl.stop-sl.start:
                    value=F.interpolate(value[None,None],size=sl.stop-sl.start,mode='linear',align_corners=False)[0,0]
                move[sl]+=value
    return changes
