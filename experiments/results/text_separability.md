# 文本原型可分性诊断

- 模型：ViT-B-32
- 提示：`a photo of a {class}.`，文本特征 L2 归一化后算余弦相似度

| 数据集 | 类别数 | 非对角均值 | 最近邻均值 | 最大最近邻 | 余量 | 最近邻 > 0.9 比例 |
|---|---:|---:|---:|---:|---:|---:|
| cifar100 | 100 | 0.6921 | 0.8400 | 0.9367 | 0.1600 | 2.00% |
| flowers102 | 102 | 0.5756 | 0.7703 | 0.9756 | 0.2297 | 7.84% |
| dtd | 47 | 0.6961 | 0.8013 | 0.9007 | 0.1987 | 4.26% |

## cifar100 最相似的 5 对类名

- `girl ~ woman`：0.9367
- `dolphin ~ whale`：0.8984
- `bicycle ~ motorcycle`：0.8965
- `lion ~ tiger`：0.8954
- `man ~ woman`：0.8944

## flowers102 最相似的 5 对类名

- `english marigold ~ marigold`：0.9756
- `petunia ~ mexican petunia`：0.9598
- `tree mallow ~ mallow`：0.9286
- `water lily ~ lotus`：0.9127
- `pelargonium ~ geranium`：0.8977

## dtd 最相似的 5 对类名

- `spiralled ~ swirly`：0.9007
- `dotted ~ polka-dotted`：0.8823
- `pitted ~ potholed`：0.8454
- `braided ~ woven`：0.8425
- `flecked ~ pitted`：0.8350
