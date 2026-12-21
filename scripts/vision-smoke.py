from pathlib import Path
import numpy as np, onnxruntime as ort
root=Path('preview-v2/vendor/vision')
for n,inputname,size,shapes in [('pcb.onnx','images',640,[(1,14,8400)]),('axial.onnx','pixels',96,[(1,5),(1,4)])]:
 s=ort.InferenceSession(str(root/n),providers=['CPUExecutionProvider'])
 o=s.run(None,{inputname:np.zeros((1,3,size,size),np.float32)})
 assert [x.shape for x in o]==shapes
 assert all(np.isfinite(x).all() for x in o)
 print(n, 'OK', [x.shape for x in o])
