import os
from os.path import join, splitext

ROOT = "./data/cifar100"

# 建索引：索引 -> (类别, 路径)
index = {}
for mode in ("train", "val"):
    d = join(ROOT, mode)
    index[mode] = {}
    for cls in sorted(os.listdir(d)):
        for f in os.listdir(join(d, cls)):
            idx = int(splitext(f)[0])              # 000000 -> 0
            index[mode][idx] = (int(cls), join(d, cls, f))

def check(txt, mode):
    miss = mismatch = ok = 0
    with open(txt) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            cls_str, fname = line.split("/")
            expect_cls = int(cls_str)
            idx = int(splitext(fname)[0])

            hit = index[mode].get(idx)
            if hit is None:
                miss += 1
                continue
            if hit[0] != expect_cls:
                mismatch += 1
                if mismatch <= 3:
                    print(f"  标签不符: {line} → 实际 {hit[0]}")
                continue
            ok += 1
    print(f"{os.path.basename(txt)}: 匹配 {ok}, 缺失 {miss}, 标签不符 {mismatch}")

check("tools/cifar100_train.txt", "train")
check("tools/cifar100_val.txt",   "val")
print(f"你的数据量: train={len(index['train'])}, val={len(index['val'])}")
