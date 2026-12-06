# AI core

华为的晟腾950 采用的是 达芬奇架构，把算向量（vector）和算矩阵（cube）的拆成两种核
![Ascend_core](images/Ascend_core.png)

## cube


## HBM
晟腾的缓存hbm 需要 程序员自行管理,需要在代码中显示说明
![Ascend_HBM](images/Ascend_HBM.png)

MTE，专门的搬运部件，一次可以实现搬运和计算重叠起来

## cube 和 vector 核的对齐