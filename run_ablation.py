"""Run P4 ablations using teammates' p3 LUTSegDataset, loss and training metric.
Requires cloned ML-CBP p3 branch and its dependencies. No GAN.
"""
import argparse, csv, json, random, sys
from pathlib import Path
import numpy as np

NAMES=['Background','Epithelial','Slough','Granulation','Necrotic','Other']
ARMS=['real','dup','basic','elastic','paste','balance','full']
WEIGHTS=[0.0815,0.3712,0.4980,0.3763,1.1845,3.4885]

def pooled_metrics(cm):
    cm=np.asarray(cm,dtype=float)
    tp=np.diag(cm); true=cm.sum(1); pred=cm.sum(0)
    dice=np.divide(2*tp,true+pred,out=np.zeros(6),where=true+pred>0)
    iou=np.divide(tp,true+pred-tp,out=np.zeros(6),where=true+pred-tp>0)
    precision=np.divide(tp,pred,out=np.zeros(6),where=pred>0)
    recall=np.divide(tp,true,out=np.zeros(6),where=true>0)
    return dice,iou,precision,recall

def run(args):
    import torch
    import segmentation_models_pytorch as smp
    from torch.utils.data import DataLoader
    sys.path.insert(0,str(args.repo.resolve()/'src'))
    from dataset import LUTSegDataset
    from losses import CombinedLoss
    from metrics import dice_score
    device=torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'))
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for arm in args.arms:
        split='train' if arm=='real' else f'train_p4_{arm}'
        for seed in args.seeds:
            run_dir=args.out/f'{arm}_s{seed}'
            run_dir.mkdir(exist_ok=False)
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
            # The original dataset's online augmentation stays enabled in EVERY arm.
            train=LUTSegDataset(str(args.root),split=split,image_size=(384,384),augment=True)
            val=LUTSegDataset(str(args.root),split='val',image_size=(384,384),augment=False)
            final_val=LUTSegDataset(str(args.root),split='val',image_size=(256,256),augment=False)
            tl=DataLoader(train,batch_size=2,shuffle=True,num_workers=0)
            vl=DataLoader(val,batch_size=2,shuffle=False,num_workers=0)
            fl=DataLoader(final_val,batch_size=2,shuffle=False,num_workers=0)
            model=smp.Unet(encoder_name='resnet34',encoder_weights='imagenet',in_channels=3,classes=6).to(device)
            loss=CombinedLoss(num_classes=6,class_weights=torch.tensor(WEIGHTS,dtype=torch.float32,device=device))
            opt=torch.optim.Adam(model.parameters(),lr=.001)
            best=-1.; best_epoch=0
            checkpoint=run_dir/'best.pth'
            history=[]
            for epoch in range(1,args.epochs+1):
                model.train();train_losses=[]
                for images, masks in tl:
                    images,masks=images.to(device),masks.to(device)
                    opt.zero_grad();L=loss(model(images),masks);L.backward();opt.step()
                    train_losses.append(float(L.detach().item()))
                model.eval();scores=[]
                with torch.no_grad():
                    for images,masks in vl:
                        scores.append(dice_score(model(images.to(device)),masks.to(device),num_classes=6))
                score=float(np.mean(scores))
                history.append({'epoch':epoch,'train_loss':float(np.mean(train_losses)),'val_batch_dice':score})
                if score>best:
                    best=score;best_epoch=epoch;torch.save(model.state_dict(),checkpoint)
                print(arm,seed,epoch,score,flush=True)
            (run_dir/'history.json').write_text(json.dumps(history,indent=2))
            model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
            model.eval();cm=np.zeros((6,6),dtype=np.int64)
            with torch.no_grad():
                for images,masks in fl:
                    pred=model(images.to(device)).argmax(1).cpu().numpy()
                    gt=masks.numpy();valid=gt!=255
                    cm+=np.bincount(6*gt[valid]+pred[valid],minlength=36).reshape(6,6)
            dice,iou,precision,recall=pooled_metrics(cm)
            with (run_dir/'class_metrics.csv').open('w',newline='') as f:
                wr=csv.writer(f);wr.writerow(['class','dice','iou','precision','recall','ground_truth_pixels'])
                wr.writerows((name,dice[i],iou[i],precision[i],recall[i],int(cm[i,:].sum())) for i,name in enumerate(NAMES))
            np.savetxt(run_dir/'confusion_matrix.csv',cm,delimiter=',',fmt='%d')
            row={'arm':arm,'seed':seed,'samples':len(train),'epochs':args.epochs,'best_epoch':best_epoch,'tissue_dice':float(dice[1:].mean()),'necrotic_precision':float(precision[4]),'necrotic_recall':float(recall[4]),**{f'dice_{n.lower()}':float(dice[i]) for i,n in enumerate(NAMES)}}
            (run_dir/'result.json').write_text(json.dumps(row,indent=2))
            rows.append(row)
            with (args.out/'results.csv').open('w',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
            del model,opt,loss
            if torch.cuda.is_available():torch.cuda.empty_cache()
    summary={}
    for arm in args.arms:
        ar=[r for r in rows if r['arm']==arm]
        summary[arm]={k:{'mean':float(np.mean([r[k] for r in ar])),'sample_sd':float(np.std([r[k] for r in ar],ddof=1)) if len(ar)>1 else None} for k in ar[0] if k.startswith('dice_') or k in ('tissue_dice','necrotic_precision','necrotic_recall')}
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True,help='Local ML-CBP repo, checked out to p3 branch')
    p.add_argument('--root',type=Path,required=True,help='Folder with original and P4 train manifests')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,1,2,3,4,5,6,7])
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--device',choices=['cpu','cuda','mps'])
    run(p.parse_args())
