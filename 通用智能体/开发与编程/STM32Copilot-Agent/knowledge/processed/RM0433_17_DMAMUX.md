# 17 DMA request multiplexer (DMAMUX)

> 来源：STM32 参考手册章节转录；原书第 695-717 页。

## 17.1 Introduction

A peripheral indicates a request for DMA transfer by setting its DMA request signal. The DMA request is pending until served by the DMA controller that generates a DMA acknowledge signal, and the corresponding DMA request signal is deasserted.

In this document, the set of control signals required for the DMA request/acknowledge protocol is not explicitly shown or described, and it is referred to as DMA request line.

The DMAMUX request multiplexer enables routing a DMA request line between the peripherals and the DMA controllers of the product. The routing function is ensured by a programmable multi-channel DMA request line multiplexer. Each channel selects a unique DMA request line, unconditionally or synchronously with events from its DMAMUX synchronization inputs. The DMAMUX may also be used as a DMA request generator from programmable events on its input trigger signals.

The number of DMAMUX instances and their main characteristics are specified in Section 17.3.1.

The assignment of DMAMUX request multiplexer inputs to the DMA request lines from peripherals and to the DMAMUX request generator outputs, the assignment of DMAMUX request multiplexer outputs to DMA controller channels, and the assignment of DMAMUX synchronizations and trigger inputs to internal and external signals depend upon product implementation. They are detailed in Section 17.3.2.

## 17.2 DMAMUX main features

• Up to 16-channel programmable DMA request line multiplexer output

• Up to 8-channel DMA request generator

• Up to 32 trigger inputs to DMA request generator

• Up to 16 synchronization inputs

• Per DMA request generator channel:

– DMA request trigger input selector

– DMA request counter

– Event overrun flag for selected DMA request trigger input

• Per DMA request line multiplexer channel output:

– Up to 107 input DMA request lines from peripherals

– One DMA request line output

– Synchronization input selector

– DMA request counter

– Event overrun flag for selected synchronization input

– One event output, for DMA request chaining

## 17.3 DMAMUX implementation

### 17.3.1 DMAMUX1 and DMAMUX2 instantiation

The product integrates two instances of DMA request multiplexer:

• DMAMUX1 for DMA1 and DMA2 (D2 domain)

• DMAMUX2 for BDMA (D3 domain)

DMAMUX1 and DMAMUX2are instantiated with the hardware configuration parameters listed in the following table.

Table 123. DMAMUX1 and DMAMUX2 instantiation

| Feature | DMAMUX1 | DMAMUX2 |
| --- | --- | --- |
| Number of DMAMUX output request channels | 16 | 8 |
| Number of DMAMUX request generator channels | 8 | 8 |
| Number of DMAMUX request trigger inputs | 8 | 32 |
| Number of DMAMUX synchronization inputs | 8 | 16 |
| Number of DMAMUX peripheral request inputs | 107 | 12 |

### 17.3.2 DMAMUX1 mapping

The mapping of resources to DMAMUX1 is hardwired.

DMAMUX1 is used with DMA1 and DMA2 in D2 domain

• DMAMUX1 channels 0 to 7 are connected to DMA1 channels 0 to 7

• DMAMUX1 channels 8 to 15 are connected to DMA2 channels 0 to 7

Table 124. DMAMUX1: assignment of multiplexer inputs to resources

| DMA request MUX input | Resource | DMA request MUX input | Resource | DMA request MUX input | Resource |
| --- | --- | --- | --- | --- | --- |
| 1 | dmamux1 req gen0 _ _ | 44 | usart2 tx dma _ _ | 87 | sai1a dma _ |
| 2 | dmamux1 req gen1 _ _ | 45 | usart3 rx dma _ _ | 88 | sai1b dma _ |
| 3 | dmamux1 req gen2 _ _ | 46 | usart3 tx dma _ _ | 89 | sai2a dma _ |
| 4 | dmamux1 req gen3 _ _ | 47 | TIM8 CH1 _ | 90 | sai2b dma _ |
| 5 | dmamux1 req gen4 _ _ | 48 | TIM8 CH2 _ | 91 | swpmi rx dma _ _ |
| 6 | dmamux1 req gen5 _ _ | 49 | TIM8 CH3 _ | 92 | swpmi tx dma _ _ |
| 7 | dmamux1 req gen6 _ _ | 50 | TIM8 CH4 _ | 93 | spdifrx dat dma _ _ |
| 8 | dmamux1 req gen7 _ _ | 51 | TIM8 UP _ | 94 | spdifrx ctrl dma _ _ |
| 9 | adc1 dma _ | 52 | TIM8 TRIG _ | 95 | HR REQ(1) _ |
| 10 | adc2 dma _ | 53 | TIM8 COM _ | 96 | HR REQ(2) _ |
| 11 | TIM1 CH1 _ | 54 | Reserved | 97 | HR REQ(3) _ |
| 12 | TIM1 CH2 _ | 55 | TIM5 CH1 _ | 98 | HR REQ(4) _ |
| 13 | TIM1 CH3 _ | 56 | TIM5 CH2 _ | 99 | HR REQ(5) _ |
| 14 | TIM1 CH4 _ | 57 | TIM5 CH3 _ | 100 | HR REQ(6) _ |
| 15 | TIM1 UP _ | 58 | TIM5 CH4 _ | 101 | dfsdm1 dma0 _ |
| 16 | TIM1 TRIG _ | 59 | TIM5 UP _ | 102 | dfsdm1 dma1 _ |
| 17 | TIM1 COM _ | 60 | TIM5 TRIG _ | 103 | dfsdm1 dma2 _ |
| 18 | TIM2 CH1 _ | 61 | spi3 rx dma _ _ | 104 | dfsdm1 dma3 _ |
| 19 | TIM2 CH2 _ | 62 | spi3 tx dma _ _ | 105 | TIM15 CH1 _ |
| 20 | TIM2 CH3 _ | 63 | uart4 rx dma _ _ | 106 | TIM15 UP _ |
| 21 | TIM2 CH4 _ | 64 | uart4 tx dma _ _ | 107 | TIM15 TRIG _ |
| 22 | TIM2 UP _ | 65 | uart5 rx dma _ _ | 108 | TIM15 COM _ |
| 23 | TIM3 CH1 _ | 66 | uart5 tx dma _ _ | 109 | TIM16 CH1 _ |
| 24 | TIM3 CH2 _ | 67 | dac ch1 dma _ _ | 110 | TIM16 UP _ |
| 25 | TIM3 CH3 _ | 68 | dac ch2 dma _ _ | 111 | TIM17 CH1 _ |
| 26 | TIM3 CH4 _ | 69 | TIM6 UP _ | 112 | TIM17 UP _ |
| 27 | TIM3 UP _ | 70 | TIM7 UP _ | 113 | sai3 a dma _ _ |
| 28 | TIM3 TRIG _ | 71 | usart6 rx dma _ _ | 114 | sai3 b dma _ _ |
| 29 | TIM4 CH1 _ | 72 | usart6 tx dma _ _ | 115 | adc3 dma _ |
| 30 | TIM4 CH2 _ | 73 | i2c3 rx dma _ _ | 116 | Reserved |
| 31 | TIM4 CH3 _ | 74 | i2c3 tx dma _ _ | 117 | Reserved |
| 32 | TIM4 UP _ | 75 | dcmi dma _ | 118 | Reserved |
| 33 | i2c1 rx dma _ _ | 76 | cryp in dma _ _ | 119 | Reserved |
| 34 | i2c1 tx dma _ _ | 77 | cryp out dma _ _ | 120 | Reserved |
| 35 | i2c2 rx dma _ _ | 78 | hash in dma _ _ | 121 | Reserved |
| 36 | i2c2 tx dma _ _ | 79 | uart7 rx dma _ _ | 122 | Reserved |

Table 124. DMAMUX1: assignment of multiplexer inputs to resources (continued)

| DMA request MUX input | Resource | DMA request MUX input | Resource | DMA request MUX input | Resource |
| --- | --- | --- | --- | --- | --- |
| 37 | spi1 rx dma _ _ | 80 | uart7 tx dma _ _ | 123 | Reserved |
| 38 | spi1 tx dma _ _ | 81 | uart8 rx dma _ _ | 124 | Reserved |
| 39 | spi2 rx dma _ _ | 82 | uart8 tx dma _ _ | 125 | Reserved |
| 40 | spi2 tx dma _ _ | 83 | spi4 rx dma _ _ | 126 | Reserved |
| 41 | usart1 rx dma _ _ | 84 | spi4 tx dma _ _ | 127 | Reserved |
| 42 | usart1 tx dma _ _ | 85 | spi5 rx dma _ _ | - | - |
| 43 | usart2 rx dma _ _ | 86 | spi5 tx dma _ _ | - | - |

Table 125. DMAMUX1: assignment of multiplexer inputs to resources

| DMA request MUX input | Resource | DMA request MUX input | Resource | DMA request MUX input | Resource |
| --- | --- | --- | --- | --- | --- |
| 1 | dmamux1 req gen0 _ _ | 44 | usart2 tx dma _ _ | 87 | sai1a dma _ |
| 2 | dmamux1 req gen1 _ _ | 45 | usart3 rx dma _ _ | 88 | sai1b dma _ |
| 3 | dmamux1 req gen2 _ _ | 46 | usart3 tx dma _ _ | 89 | sai2a dma _ |
| 4 | dmamux1 req gen3 _ _ | 47 | TIM8 CH1 _ | 90 | sai2b dma _ |
| 5 | dmamux1 req gen4 _ _ | 48 | TIM8 CH2 _ | 91 | swpmi rx dma _ _ |
| 6 | dmamux1 req gen5 _ _ | 49 | TIM8 CH3 _ | 92 | swpmi tx dma _ _ |
| 7 | dmamux1 req gen6 _ _ | 50 | TIM8 CH4 _ | 93 | spdifrx dat dma _ _ |
| 8 | dmamux1 req gen7 _ _ | 51 | TIM8 UP _ | 94 | spdifrx ctrl dma _ _ |
| 9 | adc1 dma _ | 52 | TIM8 TRIG _ | 95 | HR REQ(1) _ |
| 10 | adc2 dma _ | 53 | TIM8 COM _ | 96 | HR REQ(2) _ |
| 11 | TIM1 CH1 _ | 54 | Reserved | 97 | HR REQ(3) _ |
| 12 | TIM1 CH2 _ | 55 | TIM5 CH1 _ | 98 | HR REQ(4) _ |
| 13 | TIM1 CH3 _ | 56 | TIM5 CH2 _ | 99 | HR REQ(5) _ |
| 14 | TIM1 CH4 _ | 57 | TIM5 CH3 _ | 100 | HR REQ(6) _ |
| 15 | TIM1 UP _ | 58 | TIM5 CH4 _ | 101 | dfsdm1 dma0 _ |
| 16 | TIM1 TRIG _ | 59 | TIM5 UP _ | 102 | dfsdm1 dma1 _ |
| 17 | TIM1 COM _ | 60 | TIM5 TRIG _ | 103 | dfsdm1 dma2 _ |
| 18 | TIM2 CH1 _ | 61 | spi3 rx dma _ _ | 104 | dfsdm1 dma3 _ |
| 19 | TIM2 CH2 _ | 62 | spi3 tx dma _ _ | 105 | TIM15 CH1 _ |
| 20 | TIM2 CH3 _ | 63 | uart4 rx dma _ _ | 106 | TIM15 UP _ |
| 21 | TIM2 CH4 _ | 64 | uart4 tx dma _ _ | 107 | TIM15 TRIG _ |
| 22 | TIM2 UP _ | 65 | uart5 rx dma _ _ | 108 | TIM15 COM _ |
| 23 | TIM3 CH1 _ | 66 | uart5 tx dma _ _ | 109 | TIM16 CH1 _ |
| 24 | TIM3 CH2 _ | 67 | dac ch1 dma _ _ | 110 | TIM16 UP _ |
| 25 | TIM3 CH3 _ | 68 | dac ch2 dma _ _ | 111 | TIM17 CH1 _ |

Table 125. DMAMUX1: assignment of multiplexer inputs to resources (continued)

| DMA request MUX input | Resource | DMA request MUX input | Resource | DMA request MUX input | Resource |
| --- | --- | --- | --- | --- | --- |
| 26 | TIM3 CH4 _ | 69 | TIM6 UP _ | 112 | TIM17 UP _ |
| 27 | TIM3 UP _ | 70 | TIM7 UP _ | 113 | sai3 a dma _ _ |
| 28 | TIM3 TRIG _ | 71 | usart6 rx dma _ _ | 114 | sai3 b dma _ _ |
| 29 | TIM4 CH1 _ | 72 | usart6 tx dma _ _ | 115 | adc3 dma _ |
| 30 | TIM4 CH2 _ | 73 | i2c3 rx dma _ _ | 116 | Reserved |
| 31 | TIM4 CH3 _ | 74 | i2c3 tx dma _ _ | 117 | Reserved |
| 32 | TIM4 UP _ | 75 | dcmi dma _ | 118 | Reserved |
| 33 | i2c1 rx dma _ _ | 76 | cryp in dma _ _ | 119 | Reserved |
| 34 | i2c1 tx dma _ _ | 77 | cryp out dma _ _ | 120 | Reserved |
| 35 | i2c2 rx dma _ _ | 78 | hash in dma _ _ | 121 | Reserved |
| 36 | i2c2 tx dma _ _ | 79 | uart7 rx dma _ _ | 122 | Reserved |
| 37 | spi1 rx dma _ _ | 80 | uart7 tx dma _ _ | 123 | Reserved |
| 38 | spi1 tx dma _ _ | 81 | uart8 rx dma _ _ | 124 | Reserved |
| 39 | spi2 rx dma _ _ | 82 | uart8 tx dma _ _ | 125 | Reserved |
| 40 | spi2 tx dma _ _ | 83 | spi4 rx dma _ _ | 126 | Reserved |
| 41 | usart1 rx dma _ _ | 84 | spi4 tx dma _ _ | 127 | Reserved |
| 42 | usart1 tx dma _ _ | 85 | spi5 rx dma _ _ | - | - |
| 43 | usart2 rx dma _ _ | 86 | spi5 tx dma _ _ | - | - |

Table 126. DMAMUX1: assignment of trigger inputs to resources

| Trigger input | Resource | Trigger input | Resource |
| --- | --- | --- | --- |
| 0 | dmamux1 evt0 _ | 4 | lptim2 out _ |
| 1 | dmamux1 evt1 _ | 5 | lptim3 out _ |
| 2 | dmamux1 evt2 _ | 6 | extit0 |
| 3 | lptim1 out _ | 7 | TIM12 TRGO _ |

Table 127. DMAMUX1: assignment of synchronization inputs to resources

| Sync. input | Resource | Sync. input | Resource |
| --- | --- | --- | --- |
| 0 | dmamux1 evt0 _ | 4 | lptim2 out _ |
| 1 | dmamux1 evt1 _ | 5 | lptim3 out _ |
| 2 | dmamux1 evt2 _ | 6 | extit0 |
| 3 | lptim1 out _ | 7 | TIM12 TRGO _ |

### 17.3.3 DMAMUX2 mapping

DMAMUX2 channels 0 to 7 are connected to BDMA channels 0 to 7.

Table 128. DMAMUX2: assignment of multiplexer inputs to resources

| DMA request MUX input | Resource | DMA request MUX input | Resource |
| --- | --- | --- | --- |
| 1 | dmamux2 req gen0 _ _ | 17 | adc3 dma _ |
| 2 | dmamux2 req gen1 _ _ | 18 | Reserved |
| 3 | dmamux2 req gen2 _ _ | 19 | Reserved |
| 4 | dmamux2 req gen3 _ _ | 20 | Reserved |
| 5 | dmamux2 req gen4 _ _ | 21 | Reserved |
| 6 | dmamux2 req gen5 _ _ | 22 | Reserved |
| 7 | dmamux2 req gen6 _ _ | 23 | Reserved |
| 8 | dmamux2 req gen7 _ _ | 24 | Reserved |
| 9 | lpuart1 rx dma _ _ | 25 | Reserved |
| 10 | lpuart1 tx dma _ _ | 26 | Reserved |
| 11 | spi6 rx dma _ _ | 27 | Reserved |
| 12 | spi6 tx dma _ _ | 28 | Reserved |
| 13 | i2c4 rx dma _ _ | 29 | Reserved |
| 14 | i2c4 tx dma _ _ | 30 | Reserved |
| 15 | sai4 a dma _ _ | 31 | Reserved |
| 16 | sai4 b dma _ _ | 32 | Reserved |

Table 129. DMAMUX2: assignment of trigger inputs to resources

| Trigger input | Resource | Trigger input | Resource |
| --- | --- | --- | --- |
| 0 | dmamux2 evt0 _ | 16 | spi6 wkup _ |
| 1 | dmamux2 evt1 _ | 17 | Comp1 out _ |
| 2 | dmamux2 evt2 _ | 18 | Comp2 out _ |
| 3 | dmamux2 evt3 _ | 19 | RTC wkup _ |
| 4 | dmamux2 evt4 _ | 20 | Syscfg exti0 mux _ _ |
| 5 | dmamux2 evt5 _ | 21 | Syscfg exti2 mux _ _ |
| 6 | dmamux2 evt6 _ | 22 | I2c4 event it _ _ |
| 7 | lpuart rx wkup _ _ | 23 | spi6 it _ |
| 8 | lpuart tx wkup _ _ | 24 | Lpuart1 it T _ _ |
| 9 | lptim2 wkup _ | 25 | Lpuart1 it R _ _ |
| 10 | lptim2 out _ | 26 | adc3 it _ |
| 11 | lptim3 wkup _ | 27 | adc3 awd1 _ |
| 12 | lptim3 out _ | 28 | bdma ch0 it _ _ |
| 13 | Lptim4 ait _ | 29 | bdma ch1 it _ _ |
| 14 | Lptim5 ait _ | 30 | Reserved |
| 15 | I2c4 wkup _ | 31 | Reserved |

Table 130. DMAMUX2: assignment of synchronization inputs to resources

| Sync input | Resource | Sync input | Resource |
| --- | --- | --- | --- |
| 0 | dmamux2 evt0 _ | 16 | Reserved |
| 1 | dmamux2 evt1 _ | 17 | Reserved |
| 2 | dmamux2 evt2 _ | 18 | Reserved |
| 3 | dmamux2 evt3 _ | 19 | Reserved |
| 4 | dmamux2 evt4 _ | 20 | Reserved |
| 5 | dmamux2 evt5 _ | 21 | Reserved |
| 6 | lpuart1 rx wkup _ _ | 22 | Reserved |
| 7 | lpuart1 tx wkup _ _ | 23 | Reserved |
| 8 | Lptim2 out _ | 24 | Reserved |
| 9 | Lptim3 out _ | 25 | Reserved |
| 10 | I2c4 wkup _ | 26 | Reserved |
| 11 | spi6 wkup _ | 27 | Reserved |
| 12 | Comp1 out _ | 28 | Reserved |
| 13 | RTC wkup _ | 29 | Reserved |
| 14 | Syscfg exti0 mux _ _ | 30 | Reserved |
| 15 | Syscfg exti2 mux _ _ | 31 | Reserved |

## 17.4 DMAMUX functional description

### 17.4.1 DMAMUX block diagram

Figure 84 shows the DMAMUX block diagram.

Figure 84. DMAMUX block diagram *[图略]*

32-bit AHB bus

dmamux_hclk

Channel m DMAMUX Request multiplexer

AHB slave

|  |  |  | Channel m DMAMUX CmCR _ Channel 1 Channel 0 DMAMUX C0CR _ Channel select Ctrl 2 3 Sync 2 1 |  |  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  | Channel 1 Channel 0 DMAMUX C0CR _ Channel select Ctrl 2 3 Sync 2 1 |  |  |  |  |  |  |  |  |
| qx |  |  |  |  |  |  |  |  |  |  |  |
|  |  | Channel 0 DMAMUX C0CR _ Channel select Ctrl n+p+2 n+3 Sync n+2 n+1 s 1 0 2 1 | Channel 0 DMAMUX C0CR _ Channel select Ctrl 2 3 Sync 2 1 |  |  |  |  |  |  |  |  |
|  |  |  | DMAMUX C0CR _ |  |  |  |  |  |  |  |  |
|  |  |  | 2 3 2 1 |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |  | 1 |  |
|  |  |  |  |  |  |  |  |  |  | 0 |  |
|  |  |  |  |  |  |  |  |  |  | m |  |
|  |  |  |  |  |  |  |  |  |  | 1 |  |
|  |  |  |  |  |  |  |  |  |  | 0 |  |
|  |  |  |  |  | s 1 0 |  |  |  |  |  |  |

interface

p

dmamux_reqx

DMA requests from peripherals:

1

dmamux_req_inx

0 Channel select Ctrl

DMA requests to DMA controllers: dmamux_req_outx

Request generator

n

Channel n

dmamux_req_genx

DMAMUX_RGCnCR

DMA channels events: dmamux_evtx

1

Channel 1

DMAMUX_RGC1CR

0

Channel 0

DMAMUX_RGC0CR

Interrupt interface

0 1 t

0 1 s

Interrupt: dmamux_ovr_it

dmamux_syncx Trigger inputs:

Synchronization inputs:

Control registers

dmamux_trgx

DMAMUX features two main sub-blocks: the request line multiplexer and the request line generator.

The implementation assigns:

• DMAMUX request multiplexer sub-block inputs (dmamux_reqx) from peripherals (dmamux_req_inx) and from channels of the DMAMUX request generator sub-block (dmamux_req_genx)

• DMAMUX request outputs to channels of DMA controllers (dmamux_req_outx)

• Internal or external signals to DMA request trigger inputs (dmamux_trgx)

• Internal or external signals to synchronization inputs (dmamux_syncx)

### 17.4.2 DMAMUX signals

Table 131 lists the DMAMUX signals.

Table 131. DMAMUX signals

| Signal name | Description |
| --- | --- |
| dmamux hclk _ | DMAMUX AHB clock |
| dmamux req inx _ _ | DMAMUX DMA request line inputs from peripherals |
| dmamux trgx _ | DMAMUX DMA request triggers inputs (to request generator sub-block) |
| dmamux req genx _ _ | DMAMUX request generator sub-block channels outputs |
| dmamux reqx _ | DMAMUX request multiplexer sub-block inputs (from peripheral requests and request generator channels) |
| dmamux syncx _ | DMAMUX synchronization inputs (to request multiplexer sub-block) |
| dmamux req outx _ _ | DMAMUX requests outputs (to DMA controllers) |
| dmamux evtx _ | DMAMUX events outputs |
| dmamux ovr it _ _ | DMAMUX overrun interrupts |

### 17.4.3 DMAMUX channels

A DMAMUX channel is a request multiplexer channel that can include, depending upon the selected input of the request multiplexer, an additional DMAMUX request generator channel.

A DMAMUX request multiplexer channel is connected and dedicated to a single channel of DMA controller(s).

Channel configuration procedure

Follow the sequence below to configure a DMAMUX x channel and the related DMA channel y:

1. Set and configure completely the DMA channel y, except enabling the channel y.

2. Set and configure completely the related DMAMUX y channel.

3. Last, activate the DMA channel y by setting the EN bit in the DMA y channel register.

### 17.4.4 DMAMUX request line multiplexer

The DMAMUX request multiplexer with its multiple channels ensures the actual routing of DMA request/acknowledge control signals, named DMA request lines.

Each DMA request line is connected in parallel to all the channels of the DMAMUX request line multiplexer.

A DMA request is sourced either from the peripherals, or from the DMAMUX request generator.

The DMAMUX request line multiplexer channel x selects the DMA request line number as configured by the DMAREQ_ID field in the DMAMUX_CxCR register.

Note: The null value in the field DMAREQ_ID corresponds to no DMA request line selected.

Caution: A same non-null DMAREQ_ID cannot be programmed to different x and y DMAMUX request multiplexer channels (via DMAMUX_CxCR and DMAMUX_CyCR), except when the application guarantees that the two connected DMA channels are not simultaneously active.

On top of the DMA request selection, the synchronization mode and/or the event generation may be configured and enabled, if required.

Synchronization mode and channel event generation

Each DMAMUX request line multiplexer channel x can be individually synchronized by setting the synchronization enable (SE) bit in the DMAMUX_CxCR register.

DMAMUX has multiple synchronization inputs. The synchronization inputs are connected in parallel to all the channels of the request multiplexer.

The synchronization input is selected via the SYNC_ID field in the DMAMUX_CxCR register of a given channel x.

When a channel is in this synchronization mode, the selected input DMA request line is propagated to the multiplexer channel output, once a programmable rising/falling edge is detected on the selected input synchronization signal, via the SPOL[1:0] field of the DMAMUX_CxCR register.

Additionally, internally to the DMAMUX request multiplexer, there is a programmable DMA request counter, which can be used for the channel request output generation, and for an event generation. An event generation on the channel x output is enabled through the EGE bit (event generation enable) of the DMAMUX_CxCR register.

As shown in Figure 86, upon the detected edge of the synchronization input, the pending selected input DMA request line is connected to the DMAMUX multiplexer channel x output.

Note: If a synchronization event occurs while there is no pending selected input DMA request line, it is discarded. The following asserted input request lines is not connected to the DMAMUX multiplexer channel output until a synchronization event occurs again.

From this point on, each time the connected DMAMUX request is served by the DMA controller (a served request is deasserted), the DMAMUX request counter is decremented. At its underrun, the DMA request counter is automatically loaded with the value in the NBREQ field of the DMAMUX_CxCR register and the input DMA request line is disconnected from the multiplexer channel x output.

Thus, the number of DMA requests transferred to the multiplexer channel x output following a detected synchronization event, is equal to the value in the NBREQ field, plus one.

Note: The NBREQ field value can be written by software only when both synchronization enable bit (SE) and event generation enable bit (EGE) of the corresponding multiplexer channel x are disabled.

Figure 85. Synchronization mode of the DMAMUX request line multiplexer channel *[图略]*

Selected DMA request line transferred to the output

DMA request pending DMA requests served

Selected dmamux_reqx

| 4 |  | 3 | 2 | 1 | 0 | 4 |
| --- | --- | --- | --- | --- | --- | --- |

dmamux_syncx

dmamux_req_outx

DMA request counter

dmamux_evtx

DMA request counter underrun DMA request counter auto-reload to NBREQ Input DMA request line disconnected from output

Synchronization event Input DMA request line connected to output

Example: DMAMUX_CCRx configured with: NBREQ=4, SE=1, EGE=1, SPOL=01 (rising edge)

Figure 86. Event generation of the DMA request line multiplexer channel *[图略]*

Selected DMA request line transferred to the output

DMA request pending

|  | 3 |  | 1 | 0 |  | 3 | 2 | 1 | 0 |  | 3 | 2 | 1 | 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  | 2 |  |  |  |  |  |  |  |  |  |  |  |  |

Selected dmamux_reqx

dmamux_req_outx

DMA request counter

SE

EGE

dmamux_evtx

DMA request counter reaches zero

Event is generated on the output DMA request counter auto-reloads with NBREQ value

Example with: DMAMUX_CCRx configured with: NBREQ=3, SE=0, EGE=1

If EGE is enabled, the multiplexer channel generates a channel event, as a pulse of one AHB clock cycle, when its DMA request counter is automatically reloaded with the value of the programmed NBREQ field, as shown in Figure 85 and Figure 86.

Note: If EGE is enabled and NBREQ = 0, an event is generated after each served DMA request.

Note: A synchronization event (edge) is detected if the state following the edge remains stable for more than two AHB clock cycles.

Upon writing into DMAMUX_CxCR register, the synchronization events are masked during three AHB clock cycles.

Synchronization overrun and interrupt

If a new synchronization event occurs before the request counter underrun (the internal request counter programmed via the NBREQ field of the DMAMUX_CxCR register), the synchronization overrun flag bit SOFx is set in the DMAMUX_CSR register.

Note: The request multiplexer channel x synchronization must be disabled (DMAMUX_CxCR.SE = 0) when the use of the related channel of the DMA controller is completed. Else, upon a new detected synchronization event, there is a synchronization overrun due to the absence of a DMA acknowledge (that is, no served request) received from the DMA controller.

The overrun flag SOFx is reset by setting the associated clear synchronization overrun flag bit CSOFx in the DMAMUX_CFR register.

Setting the synchronization overrun flag generates an interrupt if the synchronization overrun interrupt enable bit SOIE is set in the DMAMUX_CxCR register.

### 17.4.5 DMAMUX request generator

The DMAMUX request generator produces DMA requests following trigger events on its DMA request trigger inputs.

The DMAMUX request generator has multiple channels. DMA request trigger inputs are connected in parallel to all channels.

The outputs of DMAMUX request generator channels are inputs to the DMAMUX request line multiplexer.

Each DMAMUX request generator channel x has an enable bit GE (generator enable) in the corresponding DMAMUX_RGxCR register.

The DMA request trigger input for the DMAMUX request generator channel x is selected through the SIG_ID (trigger signal ID) field in the corresponding DMAMUX_RGxCR register.

Trigger events on a DMA request trigger input can be rising edge, falling edge or either edge. The active edge is selected through the GPOL (generator polarity) field in the corresponding DMAMUX_RGxCR register.

Upon the trigger event, the corresponding generator channel starts generating DMA requests on its output. Each time the DMAMUX generated request is served by the connected DMA controller (a served request is deasserted), a built-in (inside the DMAMUX request generator) DMA request counter is decremented. At its underrun, the request generator channel stops generating DMA requests and the DMA request counter is automatically reloaded to its programmed value upon the next trigger event.

Thus, the number of DMA requests generated after the trigger event is GNBREQ + 1.

Note: The GNBREQ field value can be written by software only when the enable GE bit of the corresponding generator channel x is disabled.

There is no hardware write protection.

A trigger event (edge) is detected if the state following the edge remains stable for more than two AHB clock cycles.

Upon writing into DMAMUX_RGxCR register, the trigger events are masked during three AHB clock cycles.

Trigger overrun and interrupt

If a new DMA request trigger event occurs before the DMAMUX request generator counter underrun (the internal counter programmed via the GNBREQ field of the DMAMUX_RGxCR register), and if the request generator channel x was enabled via GE, then the request trigger event overrun flag bit OFx is asserted by the hardware in the DMAMUX_RGSR register.

Note: The request generator channel x must be disabled (DMAMUX_RGxCR.GE = 0) when the usage of the related channel of the DMA controller is completed. Else, upon a new detected trigger event, there is a trigger overrun due to the absence of an acknowledge (that is, no served request) received from the DMA.

The overrun flag OFx is reset by setting the associated clear overrun flag bit COFx in the DMAMUX_RGCFR register.

Setting the DMAMUX request trigger overrun flag generates an interrupt if the DMA request trigger event overrun interrupt enable bit OIE is set in the DMAMUX_RGxCR register.

## 17.5 DMAMUX interrupts

An interrupt can be generated upon:

• a synchronization event overrun in each DMA request line multiplexer channel

• a trigger event overrun in each DMA request generator channel

For each case, per-channel individual interrupt enable, status, and clear flag register bits are available.

Table 132. DMAMUX interrupts

| Interrupt signal | Interrupt event | Event flag | Clear bit | Enable bit |
| --- | --- | --- | --- | --- |
| dmamuxovr it _ | Synchronization event overrun on channel x of the DMAMUX request line multiplexer | SOFx | CSOFx | SOIE |
|  | Trigger event overrun on channel x of the DMAMUX request generator | OFx | COFx | OIE |

## 17.6 DMAMUX registers

Refer to the table containing register boundary addresses for the DMAMUX1 and DMAMUX2 base address.

DMAMUX registers may be accessed per byte (8-bit), half-word (16-bit), or word (32-bit). The address must be aligned with the data size.

### 17.6.1 DMAMUX1 request line multiplexer channel x configuration register (DMAMUX1_CxCR)

Address offset: 0x000 + 0x04 * x (x = 0 to 15)

Reset value: 0x0000 0000

31 30 29 28 27 26 25 24 23 22 21 20 19 18 17 16

| Res. | Res. | Res. | Res. | Res. | SYNC ID[2:0] _ |  |  | NBREQ[4:0] |  |  |  |  | SPOL[1:0] |  | SE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  | rw | rw | rw | rw | rw | rw | rw | rw | rw | rw | rw |

15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0

| Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  | rw | rw |  | rw | rw | rw | rw | rw | rw | rw |

Bits 31:27 Reserved, must be kept at reset value.

Bits 26:24 SYNC_ID[2:0]: Synchronization identification

Selects the synchronization input (see Table 127: DMAMUX1: assignment of synchronization inputs to resources).

Bits 23:19 NBREQ[4:0]: Number of DMA requests minus 1 to forward

Defines the number of DMA requests to forward to the DMA controller after a synchronization event, and/or the number of DMA requests before an output event is generated. This field must only be written when both SE and EGE bits are low.

Bits 18:17 SPOL[1:0]: Synchronization polarity

Defines the edge polarity of the selected synchronization input: 00: No event (no synchronization, no detection). 01: Rising edge 10: Falling edge 11: Rising and falling edges

Bit 16 SE: Synchronization enable

0: Synchronization disabled 1: Synchronization enabled

Bits 15:10 Reserved, must be kept at reset value.

Bit 9 EGE: Event generation enable

0: Event generation disabled 1: Event generation enabled

Bit 8 SOIE: Synchronization overrun interrupt enable

0: Interrupt disabled 1: Interrupt enabled

Bit 7 Reserved, must be kept at reset value.

Bits 6:0 DMAREQ_ID[6:0]: DMA request identification

Selects the input DMA request. See the DMAMUX table about assignments of multiplexer inputs to resources.

### 17.6.2 DMAMUX2 request line multiplexer channel x configuration register (DMAMUX2_CxCR)

Address offset: 0x000 + 0x04 * x, where x = 0 to 7

Reset value: 0x0000 0000

31 30 29 28 27 26 25 24 23 22 21 20 19 18 17 16

| Res. | Res. | Res. | SYNC ID[4:0] _ |  |  |  |  | NBREQ[4:0] |  |  |  |  | SPOL[1:0] |  | SE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  | rw | rw | rw | rw | rw | rw | rw | rw | rw | rw | rw | rw | rw |

15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0

| Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | Res. | Res. | DMAREQ ID[4:0] _ |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  | rw | rw |  |  |  | rw | rw | rw | rw | rw |

Bits 31:29 Reserved, must be kept at reset value.

Bits 28:24 SYNC_ID[4:0]: Synchronization identification

Selects the synchronization input (see Table 129: DMAMUX2: assignment of trigger inputs to resources)

Bits 23:19 NBREQ[4:0]: Number of DMA requests minus 1 to forward

Defines the number of DMA requests to forward to the DMA controller after a synchronization event, and/or the number of DMA requests before an output event is generated. This field shall only be written when both SE and EGE bits are low.

Bits 18:17 SPOL[1:0]: Synchronization polarity

Defines the edge polarity of the selected synchronization input: 00: no event (no synchronization, no detection). 01: rising edge 10: falling edge 11: rising and falling edges

Bit 16 SE: Synchronization enable

0: synchronization disabled 1: synchronization enabled

Bits 15:10 Reserved, must be kept at reset value.

Bit 9 EGE: Event generation enable

0: event generation disabled 1: event generation enabled

Bit 8 SOIE: Synchronization overrun interrupt enable

0: interrupt disabled 1: interrupt enabled

Bits 7:5 Reserved, must be kept at reset value.

Bits 4:0 DMAREQ_ID[4:0]: DMA request identification

Selects the input DMA request. (see the DMAMUX table about assignments of multiplexer inputs to resources).

### 17.6.3 DMAMUX1 request line multiplexer interrupt channel status register (DMAMUX1_CSR)

Address offset: 0x080

Reset value: 0x0000 0000

31 30 29 28 27 26 25 24 23 22 21 20 19 18 17 16

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0

| SOF15 | SOF14 | SOF13 | SOF12 | SOF11 | SOF10 | SOF9 | SOF8 | SOF7 | SOF6 | SOF5 | SOF4 | SOF3 | SOF2 | SOF1 | SOF0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r | r | r | r | r | r | r | r | r | r | r | r | r | r | r | r |

Bits 31:16 Reserved, must be kept at reset value.

Bits 15:0 SOF[15:0]: Synchronization overrun event flag

The flag is set when a synchronization event occurs on a DMA request line multiplexer channel x, while the DMA request counter value is lower than NBREQ. The flag is cleared by writing 1 to the corresponding CSOFx bit in DMAMUX_CFR register. For DMAMUX2 bits 15:8 are reserved, keep them at reset value.

### 17.6.4 DMAMUX2 request line multiplexer interrupt channel status register (DMAMUX2_CSR)

Address offset: 0x080

Reset value: 0x0000 0000

31 30 29 28 27 26 25 24 23 22 21 20 19 18 17 16

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | SOF7 | SOF6 | SOF5 | SOF4 | SOF3 | SOF2 | SOF1 | SOF0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |  | r | r | r | r | r | r | r | r |

Bits 31:8 Reserved, must be kept at reset value.

Bits 7:0 SOF[7:0]: Synchronization overrun event flag

The flag is set when a new synchronization event occurs on a DMA request line multiplexer channel x before the request counter underrun (the internal request counter programmed via the NBREQ field of the DMAMUX_CxCR register). The flag is cleared by writing 1 to the corresponding CSOFx bit in DMAMUX2_CFR register.

### 17.6.5 DMAMUX1 request line multiplexer interrupt clear flag register (DMAMUX1_CFR)

Address offset: 0x084

Reset value: 0x0000 0000

31 30 29 28 27 26 25 24 23 22 21 20 19 18 17 16

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0

| CSOF 15 | CSOF 14 | CSOF 13 | CSOF 12 | CSOF 11 | CSOF 10 | CSOF 9 | CSOF 8 | CSOF 7 | CSOF 6 | CSOF 5 | CSOF 4 | CSOF 3 | CSOF 2 | CSOF 1 | CSOF 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| w | w | w | w | w | w | w | w | w | w | w | w | w | w | w | w |

Bits 31:16 Reserved, must be kept at reset value.

Bits 15:0 CSOF[15:0]: Clear synchronization overrun event flag

Writing 1 in each bit clears the corresponding overrun flag SOFx in the DMAMUX_CSR register.

### 17.6.6 DMAMUX2 request line multiplexer interrupt clear flag register (DMAMUX2_CFR)

Address offset: 0x084

Reset value: 0x0000 0000

31 30 29 28 27 26 25 24 23 22 21 20 19 18 17 16

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | CSOF7 | CSOF6 | CSOF5 | CSOF4 | CSOF3 | CSOF2 | CSOF1 | CSOF0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |  | w | w | w | w | w | w | w | w |

Bits 31:8 Reserved, must be kept at reset value.

Bits 7:0 CSOF[7:0]: Clear synchronization overrun event flag

Writing 1 in each bit clears the corresponding overrun flag SOFx in the DMAMUX2_CSR register.

### 17.6.7 DMAMUX1 request generator channel x configuration register (DMAMUX1_RGxCR)

Address offset: 0x100 + 0x04 * x (x = 0 to 7)

Reset value: 0x0000 0000

31 30 29 28 27 26 25 24 23 22 21 20 19 18 17 16

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | GNBREQ[4:0] |  |  |  |  | GPOL[1:0] |  | GE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |  | rw | rw | rw | rw | rw | rw | rw | rw |

15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | OIE | Res. | Res. | Res. | Res. | Res. | SIG ID[2:0] _ |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  | rw |  |  |  |  |  | rw | rw | rw |

Bits 31:24 Reserved, must be kept at reset value.

Bits 23:19 GNBREQ[4:0]: Number of DMA requests to be generated (minus 1)

Defines the number of DMA requests to be generated after a trigger event. The actual number of generated DMA requests is GNBREQ +1. Note: This field must be written only when GE bit is disabled.

Bits 18:17 GPOL[1:0]: DMA request generator trigger polarity

Defines the edge polarity of the selected trigger input 00: No event, i.e. no trigger detection nor generation. 01: Rising edge 10: Falling edge 11: Rising and falling edges

Bit 16 GE: DMA request generator channel x enable

0: DMA request generator channel x disabled 1: DMA request generator channel x enabled

Bits 15:9 Reserved, must be kept at reset value.

Bit 8 OIE: Trigger overrun interrupt enable

0: Interrupt on a trigger overrun event occurrence is disabled 1: Interrupt on a trigger overrun event occurrence is enabled

Bits 7:3 Reserved, must be kept at reset value.

Bits 2:0 SIG_ID[2:0]: Signal identification

Selects the DMA request trigger input used for the channel x of the DMA request generator (see Table 126: DMAMUX1: assignment of trigger inputs to resources)

### 17.6.8 DMAMUX2 request generator channel x configuration register (DMAMUX2_RGxCR)

Address offset: 0x100 + 0x04 * x (x = 0 to 7)

Reset value: 0x0000 0000

31 30 29 28 27 26 25 24 23 22 21 20 19 18 17 16

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | GNBREQ[4:0] |  |  |  |  | GPOL[1:0] |  | GE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |  | rw | rw | rw | rw | rw | rw | rw | rw |

15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | OIE | Res. | Res. | Res. | SIG ID[4:0] _ |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  | rw |  |  |  | rw | rw | rw | rw | rw |

Bits 31:24 Reserved, must be kept at reset value.

Bits 23:19 GNBREQ[4:0]: Number of DMA requests to be generated (minus 1)

Defines the number of DMA requests to be generated after a trigger event. The actual number of generated DMA requests is GNBREQ+1. Note: This field shall only be written when GE bit is disabled.

Bits 18:17 GPOL[1:0]: DMA request generator trigger polarity

Defines the edge polarity of the selected trigger input 00: no event. I.e. none trigger detection nor generation. 01: rising edge 10: falling edge 11: rising and falling edge

Bit 16 GE: DMA request generator channel x enable

0: DMA request generator channel x disabled 1: DMA request generator channel x enabled

Bits 15:9 Reserved, must be kept at reset value.

Bit 8 OIE: Trigger overrun interrupt enable

0: interrupt on a trigger overrun event occurrence is disabled 1: interrupt on a trigger overrun event occurrence is enabled

Bits 7:5 Reserved, must be kept at reset value.

Bits 4:0 SIG_ID[4:0]: Signal identification

Selects the DMA request trigger input used for the channel x of the DMA request generator (see Table 128: DMAMUX2: assignment of multiplexer inputs to resources)

### 17.6.9 DMAMUX1 request generator interrupt status register (DMAMUX1_RGSR)

Address offset: 0x140

Reset value: 0x0000 0000

31 30 29 28 27 26 25 24 23 22 21 20 19 18 17 16

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0

| OF15 | OF14 | OF13 | OF12 | OF11 | OF10 | OF9 | OF8 | OF7 | OF6 | OF5 | OF4 | OF3 | OF2 | OF1 | OF0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r | r | r | r | r | r | r | r | r | r | r | r | r | r | r | r |

Bits 31:16 Reserved, must be kept at reset value.

Bits 15:0 OF[15:0]: Trigger overrun event flag

The flag is set when a new trigger event occurs on DMA request generator channel x, before the request counter underrun (the internal request counter programmed via the GNBREQ field of the DMAMUX_RGxCR register). The flag is cleared by writing 1 to the corresponding COFx bit in the DMAMUX_RGCFR register.

### 17.6.10 DMAMUX2 request generator interrupt status register (DMAMUX2_RGSR)

Address offset: 0x140

Reset value: 0x0000 0000

31 30 29 28 27 26 25 24 23 22 21 20 19 18 17 16

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | OF7 | OF6 | OF5 | OF4 | OF3 | OF2 | OF1 | OF0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |  | r | r | r | r | r | r | r | r |

Bits 31:8 Reserved, must be kept at reset value.

Bits 7:0 OF[7:0]: Trigger overrun event flag

The flag is set when a new trigger event occurs on DMA request generator channel x. The flag is cleared by writing 1 to the corresponding COFx bit in the DMAMUX2_RGCFR register.

### 17.6.11 DMAMUX1 request generator interrupt clear flag register (DMAMUX1_RGCFR)

Address offset: 0x144

Reset value: 0x0000 0000

31 30 29 28 27 26 25 24 23 22 21 20 19 18 17 16

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0

| COF15 | COF14 | COF13 | COF12 | COF11 | COF10 | COF9 | COF8 | COF7 | COF6 | COF5 | COF4 | COF3 | COF2 | COF1 | COF0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| w | w | w | w | w | w | w | w | w | w | w | w | w | w | w | w |

Bits 31:16 Reserved, must be kept at reset value.

Bits 15:0 COF[15:0]: Clear trigger overrun event flag

Writing 1 in each bit clears the corresponding overrun flag OFx in the DMAMUX_RGSR register.

### 17.6.12 DMAMUX2 request generator interrupt clear flag register (DMAMUX2_RGCFR)

Address offset: 0x144

Reset value: 0x0000 0000

31 30 29 28 27 26 25 24 23 22 21 20 19 18 17 16

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0

| Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | COF7 | COF6 | COF5 | COF4 | COF3 | COF2 | COF1 | COF0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |  | w | w | w | w | w | w | w | w |

Bits 31:8 Reserved, must be kept at reset value.

Bits 7:0 COF[7:0]: Clear trigger overrun event flag

Writing 1 in each bit clears the corresponding overrun flag OFx in the DMAMUX2_RGSR register.

### 17.6.13 DMAMUX register map

The following table summarizes the DMAMUX registers and reset values. Refer to the register boundary address table for the DMAMUX register base address.

Table 133. DMAMUX register map and reset values

| Offset | Register name | 31 | 30 | 29 | 28 | 27 | 26 | 25 | 24 | 23 | 22 | 21 | 20 | 19 | 18 | 17 | 16 | 15 | 14 | 13 | 12 | 11 | 10 | 9 | 8 | 7 | 6 | 5 | 4 | 3 | 2 | 1 | 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0x000 | DMAMUX C0CR(1)(2) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x004 | DMAMUX C1CR(1)(2) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x008 | DMAMUX C2CR(1)(2) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x00C | DMAMUX C3CR(1)(2) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x010 | DMAMUX C4CR(1)(2) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x014 | DMAMUX C5CR(1)(2) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x018 | DMAMUX C6CR(1)(2) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x01C | DMAMUX C7CR(1)(2) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x020 | DMAMUX C8CR(3) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x024 | DMAMUX C9CR(3) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x028 | DMAMUX C10CR(3) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x02C | DMAMUX C11CR(3) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x030 | DMAMUX C12CR(3) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x034 | DMAMUX C13CR(3) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x038 | DMAMUX C14CR(3) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x03C | DMAMUX C15CR(3) _ | Res. | Res. | Res. | Res. | Res. | SYNC ID _ [2:0] |  |  | NBREQ[4:0] |  |  |  |  | SPOL [1:0] |  | SE | Res. | Res. | Res. | Res. | Res. | Res. | EGE | SOIE | Res. | DMAREQ ID[6:0] _ |  |  |  |  |  |  |
|  | Reset value |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  | 0 | 0 |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x040 - 0x07C | Reserved |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 0x080 | DMAMUX CSR(4) _ | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | SOF15 | SOF14 | SOF13 | SOF12 | SOF11 | SOF10 | SOF9 | SOF8 | SOF7 | SOF6 | SOF5 | SOF4 | SOF3 | SOF2 | SOF1 | SOF0 |
|  | Reset value |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Table 133. DMAMUX register map and reset values (continued)

| Offset | Register name | 31 | 30 | 29 | 28 | 27 | 26 | 25 | 24 | 23 | 22 | 21 | 20 | 19 | 18 | 17 | 16 | 15 | 14 | 13 | 12 | 11 | 10 | 9 | 8 | 7 | 6 | 5 | 4 | 3 | 2 | 1 | 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0x084 | DMAMUX CFR(4) _ | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | CSOF15 | CSOF14 | CSOF13 | CSOF12 | CSOF11 | CSOF10 | CSOF9 | CSOF8 | CSOF7 | CSOF6 | CSOF5 | CSOF4 | CSOF3 | CSOF2 | CSOF1 | CSOF0 |
|  | Reset value |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x088 - 0x0FC | Reserved |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 0x100 | DMAMUX RG0CR(5) _ | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | GNBREQ[4:0] |  |  |  |  | GPOL [1:0] |  | GE | Res. | Res. | Res. | Res. | Res. | Res. | Res. | OIE | Res. | Res. | Res. | Res. | Res. | SIG ID _ [2:0] |  |  |
|  | Reset value |  |  |  |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  |  | 0 |  |  |  |  |  | 0 | 0 | 0 |
| 0x104 | DMAMUX RG1CR(5) _ | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | GNBREQ[4:0] |  |  |  |  | GPOL [1:0] |  | GE | Res. | Res. | Res. | Res. | Res. | Res. | Res. | OIE | Res. | Res. | Res. | Res. | Res. | SIG ID _ [2:0] |  |  |
|  | Reset value |  |  |  |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  |  | 0 |  |  |  |  |  | 0 | 0 | 0 |
| 0x108 | DMAMUX RG2CR(5) _ | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | GNBREQ[4:0] |  |  |  |  | GPOL [1:0] |  | GE | Res. | Res. | Res. | Res. | Res. | Res. | Res. | OIE | Res. | Res. | Res. | Res. | Res. | SIG ID _ [2:0] |  |  |
|  | Reset value |  |  |  |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  |  | 0 |  |  |  |  |  | 0 | 0 | 0 |
| 0x10C | DMAMUX RG3CR(5) _ | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | GNBREQ[4:0] |  |  |  |  | GPOL [1:0] |  | GE | Res. | Res. | Res. | Res. | Res. | Res. | Res. | OIE | Res. | Res. | Res. | Res. | Res. | SIG ID _ [2:0] |  |  |
|  | Reset value |  |  |  |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |  |  |  | 0 |  |  |  |  |  | 0 | 0 | 0 |
| 0x140 | DMAMUX RGSR(4) _ | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | OF15 | OF14 | OF13 | OF12 | OF11 | OF10 | OF9 | OF8 | OF7 | OF6 | OF5 | OF4 | OF3 | OF2 | OF1 | OF0 |
|  | Reset value |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0x144 | DMAMUX RGCFR(4) _ | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | Res. | COF15 | COF14 | COF13 | COF12 | COF11 | COF10 | COF9 | COF8 | COF7 | COF6 | COF5 | COF4 | COF3 | COF2 | COF1 | COF0 |
|  | Reset value |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

1. For DMAMUX2 bits 6:5 are reserved.

2. For DMAMUX2 bits 28:24 correspond to SYNC_ID[4:0].

3. Only applies to DMAMUX1. For DMAMUX2 the word is reserved.

4. For DMAMUX2 bits 15:8 are reserved.

5. Valid for DMAMUX1. For DMAMUX2 bits 4:0 are for SIG_ID[4:0].

Refer to Section 2.3: Memory organization for the register boundary addresses.
