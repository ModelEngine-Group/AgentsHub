# CHANGELOG

## v0.1.0（2026-12-02）

首个版本：STM32 + Keil MDK 固件多智能体协作系统。

### 新增

- **1 主 + 4 子智能体**
  - `stm32_copilot`：四工作流路由、并行分派、证据复核、分歧汇总
  - `hw_expert`：`.ioc`/初始化配置分析、时钟计算、SVD 位域核验、软硬件测点
  - `firmware_dev`：工程导览、C 代码起草、受控写盘、新源文件挂接
  - `rt_reviewer`：中断阻塞、ISR 共享变量竞态、栈与内存预算
  - `build_diag`：`.uvprojx` 编译集、构建日志与 map、真实构建、修错循环

- **19 个 MCP 工具**，只读 12 / 写盘 7，按最小权限分配给子智能体
- **Streamable HTTP 适配层**：把 stdio 工具暴露为远程 MCP，供 Nexent 接入
- **可复现样例工程**：STM32H743VITx + HAL 最小 Keil 工程，含 `isr_blocking` 反例与构建日志

### 验收

5 个平台用例全部通过：单点 SVD 查询、双维度体检、中断阻塞审查、构建日志分析、受控改码计划。详见 `eval/验收表.md`。
