import os, pickle, numpy as np
from PIL import Image

SRC = "./data/cifar100"           # pickle 所在
DST = "./data/cifar100_images"    # 输出（先输出到新目录，安全）

for mode, fname in [("train", "train"), ("val", "test")]:
    path = os.path.join(SRC, fname)
    print(f"读 {path} ...")
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")

    data   = d[b"data"]           # (N, 3072) uint8
    labels = d[b"fine_labels"]    # (N,) 0-99

    # 转成 (N, 32, 32, 3)
    data = data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)

    for i in range(100):
        os.makedirs(f"{DST}/{mode}/{str(i).zfill(3)}", exist_ok=True)

    for idx in range(len(labels)):
        lb = labels[idx]
        img = Image.fromarray(data[idx])
        img.save(f"{DST}/{mode}/{str(lb).zfill(3)}/{idx:06d}.png")
        if idx % 10000 == 0:
            print(f"  {mode}: {idx}")
    print(f"  {mode}: 完成 {len(labels)} 张")

print("✅ 完成 →", DST)
