"""Iluminación R4: simulación reproducible, no calibración de cámara."""
import torch
import torch.nn.functional as F
VIEWS=("normal","atenuada","sombra_lateral","tinte_calido","sin_luz_visible")
PARAMS={
"normal":"archivo recibido sin alterar iluminación",
"atenuada":"RGB × 0.38 + ruido gaussiano leve (σ=0.010), semilla fija",
"sombra_lateral":"sombra lineal lateral: ganancia 0.29–0.92",
"tinte_calido":"ganancia RGB (0.83, 0.66, 0.47) simulada",
"sin_luz_visible":"RGB exactamente cero; sin sensor/cámara reales ni medida en lux",
}
MIN_P85=.105
MIN_SPAN=.040
def raw01(raw):
    return raw.float()/255. if raw.dtype==torch.uint8 else raw.float()
def scenario(raw,kind,start=0):
    x=raw01(raw)
    B,_,H,W=x.shape
    if kind=="normal":return x
    if kind=="sin_luz_visible":return torch.zeros_like(x)
    if kind=="atenuada":
        # Seed tied to input sequence for reproducibility; software noise, not sensor simulation.
        rng=torch.Generator().manual_seed(73977+int(start))
        return (x*.38+torch.randn(x.shape,generator=rng)*.010).clamp_(0,1)
    if kind=="sombra_lateral":
        r=torch.linspace(.29,.92,W,dtype=x.dtype).view(1,1,1,W)
        rr=r.flip(-1)
        masks=torch.where(((torch.arange(B)+start)%2==0).view(-1,1,1,1),r,rr)
        return x*masks
    if kind=="tinte_calido":return x*torch.tensor([.83,.66,.47]).view(1,3,1,1)
    raise ValueError(kind)
def check_visibility(x):
    # Center 80% on the input; do not let external padded corners certify visibility.
    B,_,H,W=x.shape
    c=x[:,:,H//10:H-H//10,W//10:W-W//10]
    l=c[:,0]*.2126+c[:,1]*.7152+c[:,2]*.0722
    q=torch.quantile(l.flatten(1),torch.tensor([.10,.85,.90]),dim=1)
    ok=(q[1]>=MIN_P85)&(q[2]-q[0]>=MIN_SPAN)
    return ok,q[1],q[2]-q[0]
def augment_light(x):
    B,C,H,W=x.shape
    choose=torch.rand(B,1,1,1)<.68
    gain=.25+torch.rand(B,1,1,1)*.78
    x=x*torch.where(choose,gain,torch.ones_like(gain))
    colors=.70+torch.rand(B,C,1,1)*.50
    x=x*torch.where(torch.rand(B,1,1,1)<.45,colors,torch.ones_like(colors))
    ramp=torch.linspace(.27,1,W).view(1,1,1,-1)
    ramp=torch.where(torch.rand(B,1,1,1)<.50,ramp,ramp.flip(-1))
    x=x*torch.where(torch.rand(B,1,1,1)<.30,ramp,torch.ones_like(ramp))
    noise=torch.randn_like(x)*(.005+torch.rand(B,1,1,1)*.012)
    return (x+noise).clamp_(0,1)
def safe_policy(p,t,vis):
    q,k=p.max(1)
    threshold=torch.tensor(t+[1.01],dtype=p.dtype)[k]
    return torch.where(vis & (k<2) & (q>=threshold),k,torch.full_like(k,2))

