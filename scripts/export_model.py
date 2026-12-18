"""Export the pinned public checkpoint using PyTorch's restricted weights loader."""
import hashlib, sys, torch, importlib
from pathlib import Path
source=Path(sys.argv[1]); dest=Path(sys.argv[2])
assert hashlib.sha256(source.read_bytes()).hexdigest()=='ad21e33f0962e3a23119223e0f82ef7d189ef118a8d4b79d51ab62187612e93c'
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules import Conv, Concat, Bottleneck, C2f, DFL, SPPF, Detect
from ultralytics.utils import IterableSimpleNamespace
from ultralytics.utils.loss import BboxLoss, DFLoss, v8DetectionLoss
from ultralytics.utils.tal import TaskAlignedAssigner
from torch.nn import SiLU, BatchNorm2d, ModuleList, Sequential, Conv2d, Identity, BCEWithLogitsLoss, MaxPool2d, Upsample
safe=[set,DetectionModel,Conv,Concat,Bottleneck,C2f,DFL,SPPF,Detect,IterableSimpleNamespace,BboxLoss,DFLoss,v8DetectionLoss,TaskAlignedAssigner,SiLU,BatchNorm2d,ModuleList,Sequential,Conv2d,Identity,BCEWithLogitsLoss,MaxPool2d,Upsample]
torch.set_num_threads(4)
with torch.serialization.safe_globals(safe):
    ckpt=torch.load(source, map_location='cpu', weights_only=True)
model=(ckpt.get('ema') or ckpt['model']).float().eval()
print('classes:',model.names,flush=True)
assert list(model.names.values())==['Resistor','Capacitor','Diode','LED','IC','Connector','Switch/Button','Header','Crystal','Debug/TP']
model=model.fuse(verbose=False)
for m in model.modules():
    if isinstance(m,Detect):
        m.export=True; m.format='onnx'; m.dynamic=False
with torch.no_grad():
    x=torch.zeros((1,3,640,640))
    print('output:',model(x).shape,flush=True)
    torch.onnx.export(model,x,str(dest),input_names=['images'],output_names=['output0'],opset_version=17,dynamo=False)
print(dest, dest.stat().st_size,flush=True)
