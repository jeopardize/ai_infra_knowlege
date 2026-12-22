单边通信库
> https://gitcode.com/cann/hixl

HIXL提供简易、可靠的单边通信接口，可在本地内存数据准备就绪之后，通过单边操作完成向远端内存的直接数据传输。

| 协议 | 定位 | 典型场景 | 关键特征 |
|------|------|----------|----------|
| **UB_CTP** | 基于 topo 的 UB 传输链路 | 超节点内、同实例（superpod_<id>） | placement 可为 `ub_ctp:device` / `ub_ctp:host`（支持 Device+Host 纯 URMA 路径）；有 mesh（PEER2PEER 直连）和 CLOS（PEER2NET 经交换平面）两种拓扑，默认优先 CLOS；生成时读取驱动 topo、NPU、rootinfo 地址表；地址用 EID |
| **UB_RTP** | UB over NPU 的 ScaleOut（横向扩展）链路 | 超节点内、超节点间 | `ub_rtp:device`（DSMI InterconType 4 = UB_RTP over NPU）；支持自动选取 scaleout 口（2026/06 引入，Issue #302）；内部枚举叫 UBG |
| **UBoE** | UB over Ethernet（基于 IP 的以太网）链路 | 超节点内、超节点间 | `uboe:device`（InterconType 0/2 = UBoE over Switch），仅 Device 侧；comm_id 是 IP；支持多通道并发提升小包带宽（2026/04 支持，Issue #275） |