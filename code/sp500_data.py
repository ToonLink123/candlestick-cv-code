import glob, io, os
from multiprocessing import Pool
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from common import SP500_DIR, CACHE, split_of

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _read_shard(path):
    t = pq.read_table(path, columns=['image', 'label', 'ticker', 'end_date', 'pct_return'])
    imgs = t.column('image').combine_chunks().field('bytes').to_pylist()
    meta = pd.DataFrame({'ticker': t.column('ticker').to_pylist(), 'end_date': t.column('end_date').to_pylist(),
                         'pct_return': t.column('pct_return').to_numpy(), 'label6': t.column('label').to_numpy()})
    return meta, imgs


def pack(part):
    blob_f = os.path.join(CACHE, f'sp500_{part}.blob')
    meta_f = os.path.join(CACHE, f'sp500_{part}_meta.parquet')
    if os.path.exists(meta_f):
        return
    files = sorted(glob.glob(os.path.join(SP500_DIR, f'{part}-*.parquet')))
    metas, off = [], 0
    with open(blob_f + '.tmp', 'wb') as fb, Pool(12) as pool:
        for i, (meta, imgs) in enumerate(pool.imap(_read_shard, files)):
            lens = np.array([len(b) for b in imgs], np.int64)
            meta['offset'] = off + np.concatenate([[0], np.cumsum(lens)[:-1]])
            meta['length'] = lens
            off += int(lens.sum())
            fb.write(b''.join(imgs))
            metas.append(meta)
            print(part, i + 1, '/', len(files), flush=True)
    os.rename(blob_f + '.tmp', blob_f)
    m = pd.concat(metas, ignore_index=True)
    m.to_parquet(meta_f)


def load_meta():
    f = os.path.join(CACHE, 'sp500_meta_all.parquet')
    if os.path.exists(f):
        return pd.read_parquet(f)
    ms = []
    for part in ('train', 'test'):
        m = pd.read_parquet(os.path.join(CACHE, f'sp500_{part}_meta.parquet'))
        m['part'] = part
        ms.append(m)
    m = pd.concat(ms, ignore_index=True)
    m['split'] = split_of(m['end_date'].values)
    m['up'] = (m['label6'] >= 3).astype(int)
    m.to_parquet(f)
    return m


def decode(b, size):
    im = Image.open(io.BytesIO(b)).convert('RGB')
    if im.size != (size, size):
        im = im.resize((size, size), Image.BILINEAR)
    return np.asarray(im)


class SP500Images(torch.utils.data.Dataset):
    def __init__(self, meta, target='up', size=224):
        self.part = meta['part'].values
        self.off = meta['offset'].values
        self.len = meta['length'].values
        self.y = meta[target].values.astype(np.int64)
        self.idx = meta.index.values
        self.size = size
        self.blobs = None

    def __len__(self):
        return len(self.y)

    def _blob(self, part):
        if self.blobs is None:
            self.blobs = {p: np.memmap(os.path.join(CACHE, f'sp500_{p}.blob'), dtype=np.uint8, mode='r')
                          for p in ('train', 'test')}
        return self.blobs[part]

    def raw(self, i):
        b = self._blob(self.part[i])[self.off[i]:self.off[i] + self.len[i]].tobytes()
        return decode(b, self.size)

    def __getitem__(self, i):
        x = (self.raw(i).astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), self.y[i], self.idx[i]


if __name__ == '__main__':
    pack('test')
    pack('train')
    m = load_meta()
    print(m.groupby('split').agg(n=('up', 'size'), up_rate=('up', 'mean')))
    print(m.groupby('part').ticker.nunique())
