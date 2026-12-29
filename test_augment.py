"""Synthetic fixtures only: test data integrity, not segmentation accuracy."""
import tempfile
from pathlib import Path
import json, unittest
import numpy as np
from PIL import Image
from augment import generate, read_manifest, read_pair, copy_paste, basic, elastic, CLASSES

class TestP4(unittest.TestCase):
    def test_copy_paste_exact(self):
        mask=np.zeros((64,64),np.uint8);mask[8:56,8:56]=3;mask[8:10,8:56]=1
        donor=np.zeros_like(mask);donor[30:36,20:26]=4
        image=np.zeros((64,64,3),np.uint8); di=image.copy();di[donor==4]=[53,20,10]
        x,y,pixels=copy_paste(image,mask,di,donor,np.random.default_rng(42))
        self.assertEqual(pixels,36)
        changed=y!=mask
        self.assertTrue(np.all(mask[changed]==3))
        self.assertTrue(np.all(y[changed]==4))
        self.assertTrue(np.all(x[changed]==[53,20,10]))
        self.assertTrue(np.array_equal(x[~changed],image[~changed]))
    def test_geometries(self):
        mask=np.zeros((64,64),np.uint8);mask[15:50,15:50]=2;mask[30:40,30:40]=4;mask[0,:]=255
        image=np.repeat(mask[:,:,None],3,axis=2)
        for fn in (basic,elastic):
            a,b=fn(image,mask,np.random.default_rng(29))
            self.assertEqual(a.shape[:2],b.shape)
            self.assertTrue(np.isin(b,CLASSES).all())
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'images').mkdir();(root/'masks').mkdir()
            rows=[]
            for i in range(10):
                mask=np.zeros((96,96),np.uint8);mask[12:84,12:84]=3
                mask[12:16,12:84]=1;mask[18:34,20:70]=2
                if i in (0,1,2): mask[50:58,50:58]=4
                image=np.zeros((96,96,3),np.uint8);image[:]=[60+i,75,80]
                for cls, color in [(1,[230,175,135]),(2,[200,190,90]),(3,[158,75,70]),(4,[55,30,20])]:image[mask==cls]=color
                image[0,0]=[i,0,0]
                row=(f'images/{i}.png',f'masks/{i}.png')
                Image.fromarray(image).save(root/row[0]);Image.fromarray(mask).save(root/row[1]);rows.append(row)
            for name, subset in [('train',rows[:8]),('val',rows[8:])]:
                (root/f'{name}.txt').write_text('\n'.join(' '.join(r) for r in subset)+'\n')
            validation_before=(root/'val.txt').read_bytes()
            info=generate(root,size=96,seed=42)
            self.assertEqual(info['original_train'],8)
            self.assertEqual(info['validation'],2)
            self.assertEqual(info['rare_source_images'],3)
            self.assertTrue(info['split_file_checksums_unchanged'])
            self.assertEqual(validation_before,(root/'val.txt').read_bytes())
            for arm,summary in info['arms'].items():
                self.assertEqual(summary['samples'],16)
                loaded=read_manifest(root,f'train_p4_{arm}.txt')
                self.assertEqual(loaded[:8],rows[:8])
                self.assertFalse(set(loaded)&set(rows[8:]))
                for pair in loaded: read_pair(root,pair,96)
            self.assertGreater(info['arms']['balance']['necrotic_wound_share'], info['original_necrotic_wound_share'])
            self.assertGreater(info['arms']['paste']['successful_pastes'],0)
            self.assertGreater(info['arms']['full']['successful_pastes'],0)
            Path(__file__).with_name('fixture_results.json').write_text(json.dumps(info,indent=2))
    def test_reject_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);Image.new('RGB',(8,8)).save(r/'x.png');Image.new('L',(8,8)).save(r/'m.png')
            for name in ('train','val'):(r/f'{name}.txt').write_text('x.png m.png\n')
            with self.assertRaisesRegex(ValueError,'overlap'):generate(r,size=8)

if __name__=='__main__': unittest.main(verbosity=2)
