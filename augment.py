"""P4: create sample-count-matched, train-only offline augmentation manifests.
Masks must use class IDs 0..5 or ignore=255, as in LUTSeg.
"""
from pathlib import Path
import argparse, csv, hashlib, json
import numpy as np
from PIL import Image, ImageEnhance
from scipy.ndimage import gaussian_filter, map_coordinates, label

CLASSES = (0, 1, 2, 3, 4, 5, 255)
ARMS = ('dup', 'basic', 'elastic', 'paste', 'balance', 'full')
RESAMPLE = Image.Resampling


def read_manifest(root, name):
    result = []
    for line in (root / name).read_text().splitlines():
        if not line.strip():
            continue
        parts = tuple(line.split())
        if len(parts) != 2:
            raise ValueError(f'Expected two paths per line: {line}')
        for p in parts:
            path = (root / p).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f'Missing or out-of-root path: {p}')
        result.append(parts)
    if not result:
        raise ValueError(f'Empty manifest: {name}')
    return result


def read_pair(root, pair, size):
    with Image.open(root / pair[0]) as src, Image.open(root / pair[1]) as msk:
        if src.size != msk.size:
            raise ValueError(f'Image/mask dimensions disagree: {pair}')
        if msk.mode == 'P':
            # Preserve palette indices rather than interpreting them as luminance.
            mask = np.asarray(msk)
        elif msk.mode in ('L', 'I', 'I;16'):
            mask = np.asarray(msk)
        else:
            mask = np.asarray(msk.convert('L'))
        if not np.isin(mask, CLASSES).all():
            raise ValueError(f'Non-LUTSeg mask labels: {pair}')
        mask = Image.fromarray(mask.astype(np.uint8)).resize((size, size), RESAMPLE.NEAREST)
        image = src.convert('RGB').resize((size, size), RESAMPLE.BILINEAR)
        return np.array(image), np.array(mask)


def basic(image, mask, rng):
    image, mask = Image.fromarray(image), Image.fromarray(mask)
    if rng.random() < .5:
        image, mask = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < .2:
        image, mask = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM), mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    # Geometry is applied identically; only interpolation differs.
    angle = float(rng.uniform(-15, 15))
    image = image.rotate(angle, RESAMPLE.BILINEAR, fillcolor=(0, 0, 0))
    mask = mask.rotate(angle, RESAMPLE.NEAREST, fillcolor=255)
    image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(.9, 1.1)))
    image = ImageEnhance.Contrast(image).enhance(float(rng.uniform(.9, 1.1)))
    return np.array(image), np.array(mask)


def elastic(image, mask, rng):
    h, w = mask.shape
    # Small smooth displacement field; max displacement 1.5% of width or height.
    sigma = max(2., min(h, w) * .035)
    fields = [gaussian_filter(rng.normal(size=(h, w)), sigma, mode='reflect') for _ in range(2)]
    bound = min(h, w) * .015
    dy, dx = [f * bound / max(np.max(np.abs(f)), 1e-9) for f in fields]
    y, x = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    coords = [y + dy, x + dx]
    out = np.stack([map_coordinates(image[:, :, c].astype(float), coords, order=1, mode='constant', cval=0) for c in range(3)], axis=-1)
    return np.clip(out, 0, 255).astype(np.uint8), map_coordinates(mask, coords, order=0, mode='constant', cval=255).astype(np.uint8)


def copy_paste(image, mask, donor_image, donor_mask, rng):
    """Paste a real connected necrotic component into a valid wound-only region.
    No background, ignored pixels, or epithelial rim may be overwritten.
    Reject oversized or unplaceable components; keep image and label aligned.
    """
    components, count = label(donor_mask == 4)
    out_image, out_mask = image.copy(), mask.copy()
    wound_count = int(np.isin(mask, [1, 2, 3, 4, 5]).sum())
    candidates = [i for i in range(1, count + 1) if 8 <= (components == i).sum() <= .20 * wound_count]
    rng.shuffle(candidates)
    valid = np.isin(mask, [2, 3])
    for ident in candidates[:10]:
        ys, xs = np.where(components == ident)
        y0, x0 = int(ys.min()), int(xs.min())
        yy, xx = ys-y0, xs-x0
        h, w = int(yy.max()+1), int(xx.max()+1)
        if h > mask.shape[0] or w > mask.shape[1]:
            continue
        possible = np.argwhere(valid)
        if not len(possible):
            continue
        for position in possible[rng.permutation(len(possible))[:300]]:
            y, x = map(int, position)
            y -= h//2; x -= w//2
            if y < 0 or x < 0 or y+h > mask.shape[0] or x+w > mask.shape[1]:
                continue
            ty, tx = y+yy, x+xx
            if valid[ty, tx].all():
                out_image[ty, tx] = donor_image[ys, xs]
                out_mask[ty, tx] = 4
                return out_image, out_mask, int(len(ys))
    return out_image, out_mask, 0


def histogram(mask):
    return np.array([(mask == i).sum() for i in range(6)], dtype=np.int64)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(root, size=384, seed=42):
    root = Path(root).resolve()
    train = read_manifest(root, 'train.txt'); val = read_manifest(root, 'val.txt')
    train_paths = {(root/p).resolve() for row in train for p in row}
    val_paths = {(root/p).resolve() for row in val for p in row}
    if train_paths & val_paths:
        raise ValueError('Train/validation file overlap; aborting.')
    # Check duplicate content across split as well, including renamed copies.
    train_img_hashes = {digest(root/r[0]) for r in train}
    val_img_hashes = {digest(root/r[0]) for r in val}
    if train_img_hashes & val_img_hashes:
        raise ValueError('Train/validation image content overlap; aborting.')
    initial = {name: digest(root/name) for name in ('train.txt', 'val.txt')}
    output = root / f'p4_offline_s{seed}_{size}'
    output.mkdir(exist_ok=False)
    items = [read_pair(root, row, size) for row in train]
    original_hist = sum((histogram(m) for _,m in items), start=np.zeros(6,dtype=np.int64))
    rare = [i for i,(_, m) in enumerate(items) if (m == 4).sum() >= 8]
    if not rare:
        raise ValueError('No usable Necrotic class in train split.')
    # Equal numbers of originals and extras for each non-baseline arm.
    results = {}; trace = []
    for arm in ARMS:
        extra_pairs = []; hist = original_hist.copy(); paste_success = 0
        arm_dir = output / arm; arm_dir.mkdir()
        for j in range(len(train)):
            rng = np.random.default_rng(np.random.SeedSequence([seed,j,0]))
            i = j if arm not in ('balance','full') else int(rng.choice(rare))
            image, mask = items[i]
            donor = None; pasted = 0
            if arm == 'dup':
                extra_pairs.append(train[i])
            else:
                image, mask = basic(image, mask, np.random.default_rng(np.random.SeedSequence([seed,j,1])))
                if arm in ('elastic','full'):
                    image, mask = elastic(image, mask, np.random.default_rng(np.random.SeedSequence([seed,j,2])))
                if arm in ('paste','full'):
                    choices = [k for k in rare if k != i]
                    if choices:
                        donor = int(rng.choice(choices))
                        image, mask, pasted = copy_paste(image, mask, *items[donor], rng)
                        paste_success += int(pasted > 0)
                if image.shape[:2] != mask.shape or not np.isin(mask, CLASSES).all():
                    raise AssertionError('Mask integrity failure')
                ip = arm_dir/f'{j:04d}_image.png'; mp = arm_dir/f'{j:04d}_mask.png'
                Image.fromarray(image).save(ip); Image.fromarray(mask).save(mp)
                extra_pairs.append((str(ip.relative_to(root)),str(mp.relative_to(root))))
            hist += histogram(mask)
            trace.append({'arm':arm,'source_image':train[i][0],'donor_image':train[donor][0] if donor is not None else '', 'pasted_pixels':pasted,'output_image':extra_pairs[-1][0],'output_mask':extra_pairs[-1][1]})
        manifest = root / f'train_p4_{arm}.txt'
        if manifest.exists():
            raise FileExistsError(f'Refusing to overwrite {manifest}')
        manifest.write_text('\n'.join(' '.join(row) for row in train+extra_pairs)+'\n')
        results[arm] = {'samples':len(train+extra_pairs),'unique_generated_pairs':0 if arm=='dup' else len(extra_pairs),'pixel_counts':hist.tolist(),'necrotic_wound_share':float(hist[4]/max(1,hist[1:].sum())), 'successful_pastes':paste_success}
    assert all(initial[name] == digest(root/name) for name in initial)
    info = {'original_train':len(train),'validation':len(val),'rare_source_images':len(rare),'seed':seed,'size':size,'original_pixel_counts':original_hist.tolist(),'original_necrotic_wound_share':float(original_hist[4]/max(1,original_hist[1:].sum())),'arms':results, 'split_file_checksums_unchanged':True,'path_and_image_hash_overlap':False,'patient_split_assumed_from_supplied_manifests':True}
    with (output/'manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(trace[0]));writer.writeheader();writer.writerows(trace)
    (output/'dataset_summary.json').write_text(json.dumps(info,indent=2))
    return info

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--size',type=int,default=384)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    print(json.dumps(generate(args.root,args.size,args.seed),indent=2))
