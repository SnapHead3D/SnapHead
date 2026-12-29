"""Supplement coarse segmentation with regional hair texture and color evidence."""
import numpy as np
from .grow import blur, ramp
from core.wholehead import light


def zones(b):
    x,y,z=np.moveaxis(b['T'],-1,0)
    x=np.abs(x)
    valid=(b['w']>.5)&~b['lip']
    regions=dict(chin=(y>-78)&(y<-54)&(x<24)&(z>60),
                 jaw=(y>-62)&(y<-30)&(x>34)&(x<58),
                 lip=(y>-31)&(y<-14)&(x<27)&(z>70))
    P=b['photo']
    color=lambda c: (c[...,0]-c[...,2])/np.maximum(c@light.GREY,.001)
    delta=color(P)-color(b['S'])
    result={}
    for k,region in regions.items():
        m=valid&region
        if m.sum()<300:
            result[k]=dict(cover=0.,pale=0.,rough=0.,warmth=0.,light=0.)
            continue
        def med(a):
            return round(float(np.median(a[m])),4)
        result[k]=dict(cover=med(b['a']),pale=med(b['white']),rough=med(b['rough']),
                       warmth=med(delta),light=med((P@light.GREY)/max(b['S']@light.GREY,.001)))
    return result


def resolve(b,amount,fallback):
    z=zones(b)
    lip,chin,jaw=(z[k] for k in ('lip','chin','jaw'))
    coarse=min(chin['rough'],jaw['rough'])
    # A white jaw has little contrast against skin. Require broad bright
    # texture on both the chin and cheek to avoid teeth or a specular patch.
    if min(chin['pale'],jaw['pale'])>.48 and coarse>3 and amount>.18:
        return 'full',z,'pale'
    if min(jaw['rough'],chin['rough'])>3 and jaw['cover']>.5 and amount>.24:
        return ('full' if max(chin['rough'],jaw['rough'])>8 or chin['cover']>.85 else 'short'),z,'filled'
    # Low-contrast ginger or blond hair often has no positive mask pixels.
    if coarse>2 and min(lip['warmth'],chin['warmth'])>.12 and jaw['warmth']>.15 and lip['cover']>.2:
        return ('short' if min(chin['cover'],jaw['cover'])>.46 else 'stubble'),z,'warm'
    if jaw['cover']>.25 and coarse>2 and chin['pale']>.65 and jaw['pale']<.3:
        return 'heavy',z,'mixed'
    return fallback,z,'contrast'


def adjust(p,z,kind):
    if kind=='pale':
        for zone,src in [('lip','lip'),('side','jaw'),('jaw','jaw'),('chin','chin'),('soul','chin')]:
            white=z[src]['pale']*np.clip(z[src]['light']*1.42,.40,.97)
            p['g_'+zone]=float(white)
            p['d_'+zone]=max(.58,p['d_'+zone])
        p['g_neck']=p['g_chin']*.92
        p['l_chin']*=1.25
        p['l_lip']*=1.1
        p['curl']=.67
        p['white']=1.32
        p['g_side']=max(.74,p['g_side'])
        p['g_jaw']=max(.77,p['g_jaw'])
        p['l_side']*=1.25
        p['l_jaw']*=1.25
        p['shade']=.22
    if kind=='warm':
        p['tone']=1.65
    if kind=='mixed':
        p['d_side']*=.4
        p['d_jaw']*=.65
    p['d_side']*=.86 if kind=='pale' else .60
    if kind!='pale':
        p['d_jaw']*=.82
        p['d_cheek']*=.70
        p['shade']*=.75
    p['cheek_soft']=max(p['cheek_soft'],21)
    p['d_neck']=min(p['d_neck'],p['d_chin']*.76)


def balance(P,o,note):
    # Under occlusion, blend only the weaker-side profile into the reliable
    # one. Retain independent edits and independent visible strand samples.
    from .model import grid, density
    energy={}
    for side,k in ((-1,'right'),(1,'left')):
        X,Y=grid((230,150,1050,440),2,side)
        energy[k]=float(density(P[k],X,Y)[0][X>0].sum())
    weak=min(energy,key=energy.get)
    strong='right' if weak=='left' else 'left'
    mix=float(ramp((.65-energy[weak]/max(energy[strong],1))/.48))
    if mix:
        P[weak]={k:(1-mix)*v+mix*P[strong][k] for k,v in P[weak].items()}
        note['side'].setdefault(weak,{})['symmetry_weight']=round(mix,3)
        m=np.s_[:,:640] if weak=='right' else np.s_[:,640:]
        o['w'][m]*=1-mix*.9
    for a in P.values():
        a['amount']=.56
        a['width']*=.79
        a['powder']=.26
    return P


def residual(raw,base,xyz,brow,beard,vis,kind,lip):
    """Preserve observed fine color variation at visible roots. Removal still
    uses the clean underlayer. Never propagate high frequencies around the head."""
    I=light.linear(raw.astype('f'))
    x,y,z=np.moveaxis(xyz,-1,0)
    front=ramp((z-42)/30)
    # Replace some base coverage by measured detail in the same mask, with
    # the largest weight in the moustache and lowest in unseen cheek areas.
    weights=ramp(blur(brow,4)/.06)*.90
    if beard is not None:
        area=ramp(blur(beard,5)/.19)
        lower=area*front*vis*(1-.80*lip)
        weights=np.maximum(weights,lower*(.93 if kind in ('pale','mixed','warm') else .79))
    return base+(I-base)*weights[...,None]

def repair_occlusion(img,b,unreliable):
    # In sunglasses portraits a saturated streak can survive the skin
    # reconstruction below the outer canthus. Only borrow across that streak
    # with strong disagreement, without touching eyelids, nose, or the mouth.
    if not unreliable:
        return img,0.
    x,y,z=np.moveaxis(b['T'],-1,0)
    lateral=(np.abs(x)>36)&(np.abs(x)<65)&(y>-23)&(y<27)&(z>42)
    ref=blur(img,5)
    peer=ref[:,::-1]
    deviation=np.abs(np.log((ref+.01)/(peer+.01))).max(2)
    gap=(peer@light.GREY-ref@light.GREY)/np.maximum(peer@light.GREY,.02)
    bad=lateral & (gap>.24) & (deviation>.38) & (b['w']<.6)
    if bad.sum()<65:
        return img,0.
    a=blur(bad.astype('f'),5)
    m=(ramp(a/.6)*blur(lateral.astype("f"),9))[...,None]
    return img+(peer-img)*m,float(m.sum())
