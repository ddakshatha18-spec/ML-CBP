from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import urlopen, Request
from urllib.parse import quote
import hashlib,time,json
root=Path('real_work/LUTSeg');base='https://huggingface.co/datasets/ksanchez84/LUTSeg/resolve/e5115d4b2e5ecfc727f530deca9f3b0d032fb4bb/'
def fetch(p, expected=None):
 out=root/p;out.parent.mkdir(exist_ok=True,parents=True)
 if out.exists() and (expected is None or hashlib.sha256(out.read_bytes()).hexdigest()==expected):return
 for trial in range(5):
  try:
   with urlopen(Request(base+quote(p),headers={'User-Agent':'LUTSeg-research-download'}),timeout=35) as r: b=r.read()
   if expected and hashlib.sha256(b).hexdigest()!=expected:raise ValueError('Checksum mismatch '+p)
   out.write_bytes(b);return
  except Exception as e:
   if trial==4:raise
   time.sleep(2+trial)
for p in ['train.txt','val.txt','checksums.sha256','README.md','LICENSE','class_map.json','VERSION','metadata.jsonl']:fetch(p)
expected={ln.split(maxsplit=1)[1].lstrip('* '):ln.split(maxsplit=1)[0] for ln in (root/'checksums.sha256').read_text().splitlines() if ln.strip()}
files={p for n in ['train.txt','val.txt'] for line in (root/n).read_text().splitlines() for p in line.split()}
print('Downloading',len(files),'files, checksum coverage',sum(p in expected for p in files),flush=True)
with ThreadPoolExecutor(max_workers=12) as pool:
 futures={pool.submit(fetch,p,expected.get(p)):p for p in sorted(files)}
 for i, fut in enumerate(as_completed(futures),1):
  fut.result()
  if i%30==0 or i==len(files): print(i,'/',len(files),flush=True)
print('All files downloaded and verified.')
