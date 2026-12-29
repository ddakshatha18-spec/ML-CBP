"""Exploratory lightweight U-Net screening. Not the final ResNet34 experiment."""
import argparse,csv,json,random,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
sys.path.insert(0,str(Path('real_work/repo/src').resolve()))
from losses import CombinedLoss
sys.path.insert(0,str(Path('p4_classical').resolve()))
from run_ablation import pooled_metrics,NAMES,WEIGHTS

class Block(nn.Sequential):
    def __init__(self,a,b):
        super().__init__(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True))
class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__();self.e1=Block(3,8);self.e2=Block(8,16);self.e3=Block(16,32)
        self.pool=nn.MaxPool2d(2);self.middle=Block(32,64)
        self.u3=nn.ConvTranspose2d(64,32,2,2);self.d3=Block(64,32)
        self.u2=nn.ConvTranspose2d(32,16,2,2);self.d2=Block(32,16)
        self.u1=nn.ConvTranspose2d(16,8,2,2);self.d1=Block(16,8)
        self.out=nn.Conv2d(8,6,1)
    def forward(self,x):
        a=self.e1(x);b=self.e2(self.pool(a));c=self.e3(self.pool(b));d=self.middle(self.pool(c))
        d=self.d3(torch.cat([self.u3(d),c],dim=1));d=self.d2(torch.cat([self.u2(d),b],dim=1));d=self.d1(torch.cat([self.u1(d),a],dim=1))
        return self.out(d)

class CachedDataset(Dataset):
    cache={}
    def __init__(self,root,split,size,augment):
        self.augment=augment;self.keys=[]
        for line in (root/f'{split}.txt').read_text().splitlines():
            if not line.strip():continue
            ip,mp=line.split();key=(ip,mp,size)
            if key not in self.cache:
                with Image.open(root/ip) as i,Image.open(root/mp) as m:
                    self.cache[key]=(i.convert('RGB').resize((size,size),Image.Resampling.BILINEAR),m.convert('L').resize((size,size),Image.Resampling.NEAREST))
            self.keys.append(key)
    def __len__(self):return len(self.keys)
    def __getitem__(self,i):
        im,m=self.cache[self.keys[i]]
        if self.augment:
            if random.random()<.5:im,m=TF.hflip(im),TF.hflip(m)
            if random.random()<.2:im,m=TF.vflip(im),TF.vflip(m)
            if random.random()<.5:
                angle=random.uniform(-15,15)
                im=TF.rotate(im,angle,InterpolationMode.BILINEAR,fill=0)
                m=TF.rotate(m,angle,InterpolationMode.NEAREST,fill=255)
            if random.random()<.5:
                im=TF.adjust_brightness(im,random.uniform(.9,1.1));im=TF.adjust_contrast(im,random.uniform(.9,1.1))
        return TF.normalize(TF.to_tensor(im),[.485,.456,.406],[.229,.224,.225]),torch.from_numpy(np.array(m)).long()

def main():
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['dup','full','basic','elastic','paste','balance','real'])
    p.add_argument('--epochs',type=int,default=3);p.add_argument('--size',type=int,default=128);p.add_argument('--eval-size',type=int,default=256)
    p.add_argument('--batch',type=int,default=8);p.add_argument('--threads',type=int,default=2);p.add_argument('--seed',type=int,default=42);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    root=Path('real_work/LUTSeg')
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    cfg={'architecture':'Lightweight 3-level U-Net (8/16/32/64 channels), randomly initialized','epochs':a.epochs,'seed':a.seed,'train_size':a.size,'eval_size':a.eval_size,'batch':a.batch,'learning_rate':.001,'class_weights':WEIGHTS,'optimizer':'Adam','device':'CPU','note':'Exploratory screening ONLY; different architecture and hyperparameters from the full ResNet34 study; not directly comparable.'}
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2))
    val=CachedDataset(root,'val',a.eval_size,False);vl=DataLoader(val,batch_size=a.batch)
    rows=[]
    for arm in a.arms:
        t0=time.monotonic();random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
        split='train' if arm=='real' else f'train_p4_{arm}'
        td=CachedDataset(root,split,a.size,True);tl=DataLoader(td,batch_size=a.batch,shuffle=True)
        net=SmallUNet().to(memory_format=torch.channels_last)
        crit=CombinedLoss(num_classes=6,class_weights=torch.tensor(WEIGHTS))
        opt=torch.optim.Adam(net.parameters(),lr=.001)
        for ep in range(a.epochs):
            net.train();losses=[]
            for im,m in tl:
                opt.zero_grad(set_to_none=True)
                pred=net(im.contiguous(memory_format=torch.channels_last))
                loss=crit(pred,m);loss.backward();opt.step()
                losses.append(float(loss.item()))
            print('DONE',arm,ep+1,'/',a.epochs,'loss',np.mean(losses),'sec',round(time.monotonic()-t0,1),flush=True)
        cm=np.zeros((6,6),dtype=np.int64);net.eval()
        with torch.no_grad():
            for im,m in vl:
                pred=net(im.contiguous(memory_format=torch.channels_last)).argmax(1).numpy()
                gt=m.numpy();valid=gt!=255
                cm+=np.bincount(6*gt[valid]+pred[valid],minlength=36).reshape(6,6)
        dice,iou,precision,recall=pooled_metrics(cm)
        row={'arm':arm,'samples':len(td),'epochs':a.epochs,'seed':a.seed,'tissue_dice':float(dice[1:].mean()),'tissue_iou':float(iou[1:].mean()),'necrotic_precision':float(precision[4]),'necrotic_recall':float(recall[4]),**{f'dice_{n.lower()}':float(dice[i]) for i,n in enumerate(NAMES)},'training_loss':float(np.mean(losses)),'seconds':round(time.monotonic()-t0,1)}
        rows.append(row);(a.out/f'{arm}_result.json').write_text(json.dumps(row,indent=2));np.savetxt(a.out/f'{arm}_confusion.csv',cm,delimiter=',',fmt='%d')
        with (a.out/'results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
        print('RESULT',json.dumps(row),flush=True)
        del net,opt,crit
if __name__=='__main__':main()
