import numpy as np, torchvision, torchvision.transforms as T, onnxruntime as ort, json
tst=torchvision.datasets.CIFAR100("data",train=False,download=False,transform=T.ToTensor())
X=np.stack([tst[i][0].numpy() for i in range(len(tst))]).astype(np.float32); Y=np.array(tst.targets)
def logits(p):
    s=ort.InferenceSession(p,providers=["CPUExecutionProvider"]); return np.concatenate([s.run(None,{"input":X[i:i+1000]})[0] for i in range(0,len(X),1000)])
def H(z):
    z=z-z.max(1,keepdims=True); p=np.exp(z); p/=p.sum(1,keepdims=True); p=np.clip(p,1e-12,1); return -(p*np.log(p)).sum(1)
out={}
for tag,suf in (("old_style_name","qdq_pc_percentile"),):
    L=[logits(f"out/mnv3l2_c100_{e}_{suf}.onnx") for e in ("exit1","exit2","final")]
    Hs=[H(l) for l in L[:2]]; pr=[l.argmax(1) for l in L]
    for i,n in enumerate(("exit1","exit2","final")): print(n,"acc",round(100*(pr[i]==Y).mean(),2))
    rows=[]
    for tau in np.round(np.arange(0.5,4.51,0.25),2):
        e1=Hs[0]<tau; e2=(~e1)&(Hs[1]<tau); f=~(e1|e2)
        pred=np.where(e1,pr[0],np.where(e2,pr[1],pr[2])); acc=100*(pred==Y).mean()
        rows.append((float(tau),round(acc,2),round(100*e1.mean(),1),round(100*e2.mean(),1),round(100*f.mean(),1)))
        print(rows[-1])
    out[tag]=rows
json.dump(out,open("out/entropy_table.json","w"))
