# P3 E2a: a second early-exit ladder with credible CIFAR-100 accuracy (22 Nov 2026).
# MobileNetV3-Small, ImageNet-1k weights, stem stride 1 for 32x32 inputs, two early exits + final head,
# trained jointly. Exports three ONNX models (prefix + its head), input in [0,1] NCHW (normalisation is
# inside the model, matching the Pi harness which feeds raw/255), FP32 and static INT8 QDQ (MinMax, 256
# calibration images, the best setting in the paper's calibration sweep).
import subprocess, json, time, os, sys
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout[:600])
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime==1.24.4", "onnxscript"], check=False)
import torch, torch.nn as nn, torch.nn.functional as F, torchvision, torchvision.transforms as T
import numpy as np
torch.manual_seed(1337); np.random.seed(1337)
dev = "cuda"
OUT = "/kaggle/working"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
tr = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor()])
te = T.ToTensor()
dtr = torchvision.datasets.CIFAR100("/kaggle/tmp", train=True, download=True, transform=tr)
dte = torchvision.datasets.CIFAR100("/kaggle/tmp", train=False, download=True, transform=te)
ltr = torch.utils.data.DataLoader(dtr, batch_size=128, shuffle=True, num_workers=4, drop_last=True)
lte = torch.utils.data.DataLoader(dte, batch_size=500, shuffle=False, num_workers=4)
E1, E2 = 3, 7          # exit after features[E1-1] and features[E2-1]

class Head(nn.Module):
    def __init__(s, c):
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(c, 256, 1, bias=False), nn.BatchNorm2d(256), nn.Hardswish())
        s.fc = nn.Linear(256, 100)
    def forward(s, x): return s.fc(torch.flatten(F.adaptive_avg_pool2d(s.c(x), 1), 1))

class Ladder(nn.Module):
    def __init__(s):
        super().__init__()
        m = torchvision.models.mobilenet_v3_small(weights=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        m.features[0][0].stride = (1, 1)
        s.f = m.features; s.pool = m.avgpool
        s.cls = m.classifier; s.cls[3] = nn.Linear(s.cls[3].in_features, 100)
        ch = lambda k: [mod for mod in s.f[k - 1].modules() if isinstance(mod, nn.Conv2d)][-1].out_channels
        s.h1, s.h2 = Head(ch(E1)), Head(ch(E2))
        s.register_buffer("mean", MEAN); s.register_buffer("std", STD)
    def forward(s, x):
        x = (x - s.mean) / s.std
        a = s.f[:E1](x); b = s.f[E1:E2](a); c = s.f[E2:](b)
        return s.h1(a), s.h2(b), s.cls(torch.flatten(s.pool(c), 1))

class Exit(nn.Module):
    def __init__(s, L, k): super().__init__(); s.L, s.k = L, k
    def forward(s, x):
        L = s.L; x = (x - L.mean) / L.std; a = L.f[:E1](x)
        if s.k == 1: return L.h1(a)
        b = L.f[E1:E2](a)
        if s.k == 2: return L.h2(b)
        return L.cls(torch.flatten(L.pool(L.f[E2:](b)), 1))

net = Ladder().to(dev)
EP = int(os.environ.get("EPOCHS", "40"))
opt = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4, nesterov=True)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.05, total_steps=EP * len(ltr), pct_start=0.15)
scaler = torch.amp.GradScaler()
def evaluate(model):
    model.eval(); c = [0, 0, 0]; n = 0
    with torch.no_grad():
        for x, y in lte:
            x, y = x.to(dev), y.to(dev)
            for i, o in enumerate(model(x)): c[i] += (o.argmax(1) == y).sum().item()
            n += len(y)
    return [100 * v / n for v in c]
log = []
t0 = time.time()
for ep in range(EP):
    net.train()
    for x, y in ltr:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            o1, o2, o3 = net(x); loss = 0.5 * F.cross_entropy(o1, y) + 0.7 * F.cross_entropy(o2, y) + F.cross_entropy(o3, y)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
    acc = evaluate(net) if (ep % 5 == 4 or ep == EP - 1) else None
    log.append({"epoch": ep + 1, "loss": float(loss), "test_acc": acc, "t": round(time.time() - t0)})
    print(log[-1], flush=True)
final_acc = evaluate(net)
torch.save(net.state_dict(), f"{OUT}/ladder2.pt")
net = net.cpu().eval()
names = {1: "exit1", 2: "exit2", 3: "final"}
for k, nm in names.items():
    torch.onnx.export(Exit(net, k).eval(), torch.zeros(1, 3, 32, 32), f"{OUT}/mnv3l2_c100_{nm}_fp32.onnx", input_names=["input"],
                      output_names=["logits"], dynamic_axes={"input": {0: "N"}, "logits": {0: "N"}}, opset_version=17, dynamo=False)
# static INT8 QDQ, MinMax, 256 calibration images from the TRAIN split (no augmentation)
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType, CalibrationMethod
from onnxruntime.quantization.shape_inference import quant_pre_process
cal = torchvision.datasets.CIFAR100("/kaggle/tmp", train=True, download=False, transform=te)
idx = np.random.RandomState(0).choice(len(cal), 256, replace=False)
calx = np.stack([cal[i][0].numpy() for i in idx]).astype(np.float32)
class R(CalibrationDataReader):
    def __init__(s, name): s.it = iter([{name: calx[i:i + 1]} for i in range(len(calx))])
    def get_next(s): return next(s.it, None)
res = {"train_log": log, "test_acc_torch": dict(zip(names.values(), final_acc))}
X = np.stack([dte[i][0].numpy() for i in range(len(dte))]).astype(np.float32); Y = np.array(dte.targets)
for nm in names.values():
    fp = f"{OUT}/mnv3l2_c100_{nm}_fp32.onnx"; pre = f"{OUT}/_pre_{nm}.onnx"; q = f"{OUT}/mnv3l2_c100_{nm}_qdq_clean.onnx"
    quant_pre_process(fp, pre)
    quantize_static(pre, q, R("input"), quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, per_channel=False)
    os.remove(pre)
    for tag, path in (("fp32", fp), ("qdq", q)):
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"]); pr = []
        for i in range(0, len(X), 500): pr.append(s.run(None, {"input": X[i:i + 500]})[0].argmax(1))
        res[f"test_acc_onnx_{nm}_{tag}"] = float(100 * (np.concatenate(pr) == Y).mean())
    print(nm, res[f"test_acc_onnx_{nm}_fp32"], res[f"test_acc_onnx_{nm}_qdq"], flush=True)
json.dump(res, open(f"{OUT}/ladder2_results.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "train_log"}, indent=1))
