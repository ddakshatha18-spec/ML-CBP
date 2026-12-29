import sys,json,hashlib,csv
from pathlib import Path
sys.path.insert(0,str(Path('p4_classical').resolve()))
from augment import generate
root=Path('real_work/LUTSeg').resolve()
splits={name:[ln.split() for ln in (root/f'{name}.txt').read_text().splitlines() if ln.strip()] for name in ('train','val')}
patients={name:{Path(r[0]).parts[1] for r in rows} for name,rows in splits.items()}
assert not patients['train'] & patients['val']
assert len(splits['train'])==111 and len(splits['val'])==30
assert len(patients['train'])==34 and len(patients['val'])==5
print('Verified patient split: ',{k:len(v) for k,v in patients.items()},flush=True)
expected={ln.split(maxsplit=1)[1].lstrip('* '):ln.split(maxsplit=1)[0] for ln in (root/'checksums.sha256').read_text().splitlines() if ln.strip()}
files={p for rows in splits.values() for row in rows for p in row}
assert all(hashlib.sha256((root/p).read_bytes()).hexdigest()==expected[p] for p in files)
print('Verified SHA-256 for',len(files),'image/mask files.',flush=True)
res=generate(root,384,42)
res['source_release']='ksanchez84/LUTSeg, e5115d4b2e5ecfc727f530deca9f3b0d032fb4bb, CC BY 4.0'
res['verified_files']=len(files)
res['train_patients']=len(patients['train']);res['validation_patients']=len(patients['val'])
res['patient_overlap']=len(patients['train']&patients['val'])
Path('real_work/p4_real_data_results.json').write_text(json.dumps(res,indent=2))
print(json.dumps(res,indent=2),flush=True)
