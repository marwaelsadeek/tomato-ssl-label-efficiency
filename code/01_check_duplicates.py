"""Check for exact and near-duplicate images between the training and test folders.

Uses a 64-bit difference hash (dHash) on the original images. A Hamming
distance of 0 means visually identical; <= 4 means near-duplicate.
"""
import numpy as np
from PIL import Image

from common import DATA_DIR, _list_split, out, save_json


def dhash(path, hash_size=8):
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return np.packbits(bits).view(">u8")[0]


def main():
    tr_paths, tr_y = _list_split("train")
    te_paths, te_y = _list_split("val")
    tr_h = np.array([dhash(p) for p in tr_paths], dtype=np.uint64)
    te_h = np.array([dhash(p) for p in te_paths], dtype=np.uint64)

    # Hamming distance from every test image to its closest training image.
    min_d, nearest = [], []
    for h in te_h:
        x = np.bitwise_xor(tr_h, h)
        d = np.array([bin(int(v)).count("1") for v in x])
        j = int(d.argmin())
        min_d.append(int(d[j]))
        nearest.append(j)
    min_d = np.array(min_d)

    within_train = len(tr_h) - len(np.unique(tr_h))
    res = {
        "n_train_images": len(tr_paths),
        "n_test_images": len(te_paths),
        "test_exact_hash_match_in_train": int((min_d == 0).sum()),
        "test_near_duplicate_in_train_hamming_le_4": int((min_d <= 4).sum()),
        "exact_hash_duplicates_within_train": int(within_train),
        "examples": [
            {"test": te_paths[i].replace(str(DATA_DIR) + "/", ""),
             "train": tr_paths[nearest[i]].replace(str(DATA_DIR) + "/", ""),
             "hamming": int(min_d[i]),
             "same_class": bool(te_y[i] == tr_y[nearest[i]])}
            for i in np.argsort(min_d)[:20]
        ],
    }
    save_json(res, out("results", "duplicates.json"))
    print({k: v for k, v in res.items() if k != "examples"})


if __name__ == "__main__":
    main()
