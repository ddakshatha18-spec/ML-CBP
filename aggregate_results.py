"""Collate the actual screening results and independently recompute Dice/IoU."""
import csv,json,shutil
from pathlib import Path
import numpy as np
root=Path('real_work')
out=Path('p4_actual_delivery/results/model_screening')
out.mkdir(exist_ok=True,parents=True)
sources=[root/'screening_results',root/'parallel_basic_elastic',root/'parallel_paste_balance',root/'parallel_real']
order=['real','dup','basic','elastic','paste','balance','full']; rows={}
configs=[]
for src in sources:
 if (src/'config.json').exists():configs.append(json.load(open(src/'config.json')))
 for f in src.glob('*_result.json'):
  d=json.load(open(f)); arm=d['arm']; cm=np.loadtxt(src/f'{arm}_confusion.csv',delimiter=',',dtype=np.int64)
  tp=np.diag(cm);gt=cm.sum(1);pred=cm.sum(0); denom=gt+pred
  dice=np.divide(2*tp,denom,out=np.zeros(6,dtype=float),where=denom!=0)
  union=gt+pred-tp; iou=np.divide(tp,union,out=np.zeros(6,dtype=float),where=union!=0)
  assert abs(dice[1:].mean()-d['tissue_dice'])<1e-12
  assert abs(iou[1:].mean()-d['tissue_iou'])<1e-12
  assert int(cm.sum())==30*256*256
  assert arm not in rows,arm
  rows[arm]=d
  shutil.copy2(f,out/f.name)
  shutil.copy2(src/f'{arm}_confusion.csv',out/f'{arm}_confusion.csv')
assert len(configs)==4 and all(c==configs[0] for c in configs)
(out/'config.json').write_text(json.dumps(configs[0],indent=2))
assert len(rows)==7, f'Only {len(rows)} / 7 arms complete'
with (out/'screening_results.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=[*rows['dup'],'tissue_dice_delta_vs_dup','relative_delta_vs_dup_pct']);w.writeheader()
 for arm in order:
  d=rows[arm];gap=d['tissue_dice']-rows['dup']['tissue_dice']
  w.writerow({**d,'tissue_dice_delta_vs_dup':gap,'relative_delta_vs_dup_pct':100*gap/rows['dup']['tissue_dice']})
  print(arm,round(d['tissue_dice'],4),round(d['tissue_iou'],4),round(d['dice_necrotic'],4),round(gap,4))
print('All seven results verified from 30-image pooled matrices with 1,966,080 validation pixels each.')
