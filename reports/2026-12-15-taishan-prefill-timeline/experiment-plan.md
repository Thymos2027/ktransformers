# 单卡 Streaming Prefill 交叉验证

继承 2026-11-27 Step 0 的固定镜像、源码、模型、冻结请求和温控。只使用 NPU 2。1024 和 4096 各生成一个 token。按 clean、profile、trace 顺序启动三个隔离进程，每档预热一次。clean 和 profile 各测两次。trace 进程每档先测两次仅 Event，再各采一次 Level0 和 Level1。profile 用短请求触发数据落盘，不计入结果。

逐段同步组以服务端 Prefill 为分母，统计 H2D、AscendC、后处理、NZ 四项。Event 在原始流上记录每层两段，转换段含准备和可能的设备空闲。Level 组用窗口内 forward 墙钟为分母，单独报告 start、stop，保留原始 TTFT，不将带采集的时间当生产成绩。所有正式请求检查 43 层和首 token，只有一个输出无法验证长序列一致性。原始 trace 保存在远端 prof_out，核对导出、设备轨道和内容后才能验收。
