import numpy as np, random, math, cv2, torch, sys
from torch import nn
from PIL import Image,ImageDraw,ImageFilter
from torch.utils.data import TensorDataset,DataLoader
random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.set_num_threads(6)
S=96
labels=['unknown','resistor','diode','capacitor','ic']
def col(a,b):return tuple(random.randint(x,y) for x,y in zip(a,b))
def sample(k):
 base=col((35,58,20),(165,175,120)); im=Image.new('RGB',(S,S),base); d=ImageDraw.Draw(im)
 for _ in range(random.randint(6,18)):
  x,y=random.randrange(S),random.randrange(S); xx,yy=x+random.randrange(-65,65),y+random.randrange(-65,65)
  d.line([(x,y),(xx,y),(xx,yy)],fill=col((80,90,45),(200,205,165)),width=random.randint(1,3))
 for _ in range(random.randint(3,14)):
  x,y=random.randrange(S),random.randrange(S); r=random.randint(1,4); d.ellipse((x-r,y-r,x+r,y+r),fill=col((125,130,115),(230,230,220)),outline=col((45,55,30),(100,110,75)))
 # draw isolated object onto alpha layer at center, then rotate
 def part(k,w,h):
  a=Image.new('RGBA',(S,S)); q=ImageDraw.Draw(a)
  x,y=(S-w)//2,(S-h)//2; z=x+w; t=y+h
  if k in (1,2):
   # metal axial leads outside the body, ceramic or moulded cylinder
   for line in [-1,0,1]:
    c=(180+line*20,185+line*20,170+line*20,255)
    q.line((x-random.randint(7,21),S//2+line,z+random.randint(7,21),S//2+line),fill=c,width=1)
   if k==1:
    c=random.choice([(205,179,146),(230,204,176),(177,139,94),(204,196,181),(134,173,173),(178,162,130),(221,199,178)])
   else:c=random.choice([(46,49,45),(66,75,73),(25,27,29),(83,89,84),(120,53,23)])
   q.rounded_rectangle((x,y,z,t),radius=max(2,h//3),fill=c)
   bands=random.randint(3,5) if k==1 else 1
   colors=[(120,68,42),(180,44,37),(33,33,32),(235,115,38),(50,100,77),(100,94,150),(180,150,60),(130,130,130),(219,212,188)]
   for j in range(bands):
    p=x+int((.12+j*.75/max(1,bands-1))*w) if k==1 else z-int(.18*w)
    b=random.choice(colors) if k==1 else random.choice([(151,159,152),(203,202,190),(115,134,125)])
    q.rectangle((p,y+1,p+max(1,int(w*random.uniform(.045,.09))),t-1),fill=b)
   # realistic gradient without making sharp band colors absolute
   ar=np.array(a); yy=np.arange(S); factor=.65+.43*np.maximum(0,1-abs(yy-(y+h*.35))/max(1,h*.72))
   ar[:,:,:3]=np.clip(ar[:,:,:3]*factor[:,None,None],0,255).astype('uint8'); a=Image.fromarray(ar)
  elif k==3:
   c=random.choice([(179,56,36),(214,129,33),(216,175,46),(42,48,47),(160,109,50)])
   q.line((S//2,y-7,S//2,t+7),fill=(174,175,165),width=3)
   if c[0]<80:
    q.ellipse((x,y,z,t),fill=c); q.ellipse((x+2,y+2,z-2,t-2),fill=col((163,168,165),(234,235,235)),outline=(50,50,50),width=2)
    q.line((x+w//3,y+h//3,z-w//3,t-h//3),fill=(120,128,128),width=1)
   else:
    q.rounded_rectangle((x,y,z,t),radius=max(2,min(w,h)//2),fill=c); q.ellipse((x+w*.2,y+h*.11,x+w*.65,y+h*.39),fill=tuple(min(255,p+28) for p in c))
  elif k==4:
   c=col((27,29,29),(94,97,98)); q.rounded_rectangle((x,y,z,t),radius=2,fill=c,outline=(110,110,105),width=1)
   for xx in np.linspace(x+3,z-3,random.randint(4,9)):
    q.rectangle((xx-1,y-4,xx+1,y+1),fill=(187,187,174));q.rectangle((xx-1,t-1,xx+1,t+4),fill=(187,187,174))
   for i in range(random.randint(2,3)):
    q.text((x+3,y+2+6*i),''.join(random.choices('123456789ABCDEF',k=random.randint(3,7))),fill=(140,145,142))
  return a
 if k:
  w=random.randint(24,59); h=random.randint(8,22) if k in (1,2) else random.randint(18,48)
  if k==3:w=random.randint(13,36);h=random.randint(16,42)
  a=part(k,w,h); angle=random.choice([0,0,90,90,180,270])+random.uniform(-25,25)
  a=a.rotate(angle,Image.Resampling.BILINEAR)
  dx,dy=random.randint(-9,9),random.randint(-9,9)
  im.paste(a,(dx,dy),a)
  rad=math.radians(angle); bw=abs(w*math.cos(rad))+abs(h*math.sin(rad)); bh=abs(w*math.sin(rad))+abs(h*math.cos(rad))
  box=[(48+dx)/96,(48+dy)/96,bw/96,bh/96]
 else:
  # pads, screw holes, and non-targets; no foreground centred component
  x,y=48+random.randint(-7,7),48+random.randint(-7,7)
  if random.random()<.6:
   r=random.randint(3,15);d.ellipse((x-r,y-r,x+r,y+r),fill=(160,166,150),outline=(75,85,66),width=3)
  box=[.5,.5,0,0]
 ar=np.array(im).astype('float32'); ar*=np.random.uniform(.7,1.22,(1,1,3)); ar+=np.random.normal(0,random.uniform(2,12),ar.shape); ar=np.clip(ar,0,255).astype('uint8')
 if random.random()<.4:ar=cv2.GaussianBlur(ar,(3,3),random.uniform(.4,1.2))
 return ar,box
class Net(nn.Module):
 def __init__(self):
  super().__init__()
  layers=[]; prev=3
  for c in [16,24,40,64]:
   layers.extend([nn.Conv2d(prev,c,3,padding=1),nn.BatchNorm2d(c),nn.ReLU(),nn.MaxPool2d(2)]);prev=c
  self.conv=nn.Sequential(*layers);self.fc=nn.Sequential(nn.Flatten(),nn.Linear(64*6*6,128),nn.ReLU());self.cls=nn.Linear(128,5);self.box=nn.Linear(128,4)
 def forward(self,x):
  x=self.fc(self.conv(x));return self.cls(x),torch.sigmoid(self.box(x))
if __name__=='__main__':
 N=6500; X=np.empty((N,3,S,S),np.uint8); Y=np.empty(N,np.int64); B=np.empty((N,4),np.float32)
 for i in range(N):
  k=i%5;a,b=sample(k);X[i]=a.transpose(2,0,1);Y[i]=k;B[i]=b
 ds=TensorDataset(torch.from_numpy(X),torch.from_numpy(Y),torch.from_numpy(B));loader=DataLoader(ds,batch_size=96,shuffle=True)
 net=Net(); opt=torch.optim.AdamW(net.parameters(),lr=.001)
 for e in range(10):
  correct=total=0
  for x,y,b in loader:
   cl,bb=net(x.float()/255); loss=nn.functional.cross_entropy(cl,y)+5*nn.functional.smooth_l1_loss(bb[y!=0],b[y!=0]);opt.zero_grad();loss.backward();opt.step();correct+=(cl.argmax(1)==y).sum().item();total+=len(y)
  print(e,correct/total,flush=True)
 net.eval()
 torch.onnx.export(net,torch.zeros((1,3,S,S)),sys.argv[1],input_names=['pixels'],output_names=['class_logits','box'],opset_version=17,dynamo=False)
