import numpy as np, torchvision, torchvision.transforms as T, onnxruntime as ort, json, os, sys
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType, CalibrationMethod
from onnxruntime.quantization.shape_inference import quant_pre_process
te=T.ToTensor()
cal=torchvision.datasets.CIFAR100("data",train=True,download=True,transform=te); tst=torchvision.datasets.CIFAR100("data",train=False,download=True,transform=te)
idx=np.random.RandomState(0).choice(len(cal),256,replace=False); calx=np.stack([cal[i][0].numpy() for i in idx]).astype(np.float32)
X=np.stack([tst[i][0].numpy() for i in range(len(tst))]).astype(np.float32); Y=np.array(tst.targets)
class R(CalibrationDataReader):
    def __init__(s): s.it=iter([{"input":calx[i:i+1]} for i in range(len(calx))])
    def get_next(s): return next(s.it,None)
def acc(p):
    s=ort.InferenceSession(p,providers=["CPUExecutionProvider"]); return float(100*(np.concatenate([s.run(None,{"input":X[i:i+1000]})[0].argmax(1) for i in range(0,len(X),1000)])==Y).mean())
res={}
for nm in ("exit1","exit2","final"):
    fp=f"out/mnv3l2_c100_{nm}_fp32.onnx"; pre=f"out/_pre_{nm}.onnx"; quant_pre_process(fp,pre)
    for tag,kw in (("pc_minmax",dict(per_channel=True,calibrate_method=CalibrationMethod.MinMax)),
                   ("pc_entropy",dict(per_channel=True,calibrate_method=CalibrationMethod.Entropy)),
                   ("pc_percentile",dict(per_channel=True,calibrate_method=CalibrationMethod.Percentile,extra_options={"CalibPercentile":99.99}))):
        q=f"out/mnv3l2_c100_{nm}_qdq_{tag}.onnx"
        quantize_static(pre,q,R(),quant_format=QuantFormat.QDQ,activation_type=QuantType.QUInt8,weight_type=QuantType.QInt8,**kw)
        res[f"{nm}_{tag}"]=acc(q); print(nm,tag,res[f"{nm}_{tag}"],flush=True)
    os.remove(pre)
json.dump(res,open("out/requant_results.json","w"),indent=1)
