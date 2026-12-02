# 4 Cortex-M7 peripherals

> 来源：STM32 参考手册章节转录；原书第 183-252 页。

## 4.1 About the Cortex-M7 peripherals

The address map of the Private peripheral bus (PPB) is:

Table 39. Core peripheral register regions

| Address | Core peripheral | Description |
| --- | --- | --- |
| 0xE000E008-0xE000E00F | System control block | Table 50 on page 192 |
| 0xE000E010-0xE000E01F | System timer | Table 71 on page 213 |
| 0xE000E100-0xE000E4EF | Nested Vectored Interrupt Controller | Table 40 on page 184 |
| 0xE000ED00-0xE000ED3F | System control block | Table 50 on page 192 |
| 0xE000ED78- 0xE000ED84 | Processor features | Table 77 on page 217 |
| 0xE000ED90-0xE000EDB8 | Memory Protection Unit | Table 84 on page 222 |
| 0xE000EF00-0xE000EF03 | Nested Vectored Interrupt Controller | Table 40 on page 184 |
| 0xE000EF30-0xE000EF44 | Floating-Point Unit | Table 94 on page 233 |
| 0xE000EF50-0xE000EF78 | Cache maintenance operations | Table 100 on page 240 |
| 0xE000EF90-0xE000EFA8 | Access control | Table 104 on page 245 |

In the register descriptions:

• the register type is described as follows:

RW Read and write. RO Read-only. WO Write-only.

• the required privilege gives the privilege level required to access the register, as follows:

Privileged

Only privileged software can access the register. Unprivileged

Both unprivileged and privileged software can access the register.

Attempting to access a privileged register from unprivileged software results in a BusFault.

## 4.2 Nested Vectored Interrupt Controller

This section describes the NVIC and the registers it uses. The NVIC supports:

• 1 to 240 interrupts.

• A programmable priority level of 0-255 for each interrupt. A higher level corresponds to a lower priority, so level 0 is the highest interrupt priority.

• Level and pulse detection of interrupt signals.

• Dynamic reprioritization of interrupts.

• Grouping of priority values into group priority and subpriority fields.

• Interrupt tail-chaining.

• An external Non Maskable Interrupt (NMI)

The processor automatically stacks its state on exception entry and unstacks this state on exception exit, with no instruction overhead. This provides low latency exception handling. The hardware implementation of the NVIC registers is:

Table 40. NVIC register summary

| Address | Name | Type | Required privilege | Reset value | Description |
| --- | --- | --- | --- | --- | --- |
| 0xE000E100- 0xE000E11C | NVIC ISER0- _ NVIC ISER7 _ | RW | Privileged | 0x00000000 | Interrupt set-enable registers on page 185 |
| 0XE000E180- 0xE000E19C | NVIC ICER0- _ NVIC ICER7 _ | RW | Privileged | 0x00000000 | Interrupt clear-enable registers on page 186 |
| 0XE000E200- 0xE000E21C | NVIC ISPR0- _ NVIC ISPR7 _ | RW | Privileged | 0x00000000 | Interrupt set-pending registers on page 186 |
| 0XE000E280- 0xE000E29C | NVIC ICPR0- _ NVIC ICPR7 _ | RW | Privileged | 0x00000000 | Interrupt clear-pending registers on page 187 |
| 0xE000E300- 0xE000E31C | NVIC IABR0- _ NVIC IABR7 _ | RW | Privileged | 0x00000000 | Interrupt active bit registers on page 188 |
| 0xE000E400- 0xE000E4EF | NVIC IPR0- _ NVIC IPR59 _ | RW | Privileged | 0x00000000 | Interrupt priority registers on page 188 |
| 0xE000EF00 | STIR | WO | Configurable(1) | 0x00000000 | Software trigger interrupt register on page 189 |

1. See the register description for more information.

### 4.2.1 Accessing the Cortex®-M7 NVIC registers using CMSIS

CMSIS functions enable the software portability between different Cortex®-M profile processors. To access the NVIC registers when using CMSIS, use the following functions:

Table 41. CMSIS access NVIC functions

| CMSIS function | Description |
| --- | --- |
| void NVIC EnableIRQ(IRQn Type IRQn)(1) _ _ | Enables an interrupt or exception. |
| void NVIC DisableIRQ(IRQn Type IRQn)(1) _ _ | Disables an interrupt or exception. |
| void NVIC SetPendingIRQ(IRQn Type _ _ IRQn)(1) | Sets the pending status of interrupt or exception to 1. |
| void NVIC ClearPendingIRQ(IRQn Type _ _ IRQn)(1) | Clears the pending status of interrupt or exception to 0. |
| uint32 t NVIC GetPendingIRQ(IRQn Type _ _ _ IRQn)(1) | Reads the pending status of interrupt or exception. This function returns non-zero value if the pending status is set to 1. |
| void NVIC SetPriority(IRQn Type IRQn, _ _ uint32 t priority)(1) _ | Sets the priority of an interrupt or exception with configurable priority level to 1. |
| uint32 t NVIC GetPriority(IRQn Type _ _ _ IRQn)(1) | Reads the priority of an interrupt or exception with configurable priority level. This function return the current priority level. |

1. The input parameter IRQn is the IRQ number, see Table 19 on page 40 for more information.

### 4.2.2 Interrupt set-enable registers

The NVIC_ISER0-NVIC_ISER7 registers enable interrupts, and show which interrupts are enabled. See the register summary in Table 40 on page 184 for the register attributes.

The bit assignments are:

Figure 17. ISER bit assignments *[图略]*

31 0

SETENA bits

Table 42. ISER bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:0] | SETENA | Interrupt set-enable bits. Write: 0: No effect. 1: Enable interrupt. Read: 0: Interrupt disabled. 1: Interrupt enabled. |

If a pending interrupt is enabled, the NVIC activates the interrupt based on its priority. If an interrupt is not enabled, asserting its interrupt signal changes the interrupt state to pending, but the NVIC never activates the interrupt, regardless of its priority.

### 4.2.3 Interrupt clear-enable registers

The NVIC_ICER0-NVIC_ICER7 registers disable interrupts, and show which interrupts are enabled. See the register summary in Table 40 on page 184 for the register attributes.

The bit assignments are:

Figure 18. ICER bit assignment *[图略]*

31 0

CLRENA bits

Table 43. ICER bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:0] | CLRENA | Interrupt clear-enable bits. Write: 0: No effect. 1: Disable interrupt. Read: 0: Interrupt disabled. 1: Interrupt enabled. |

### 4.2.4 Interrupt set-pending registers

The NVIC_ISPR0-NVIC_ISPR7 registers force interrupts into the pending state, and show which interrupts are pending. See the register summary in Table 40 on page 184 for the register attributes.

The bit assignments are:

Figure 19. ISPR bit assignments *[图略]*

31 0

SETPEND bits

Table 44. ISPR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:0] | SETPEND | Interrupt set-pending bits. Write: 0: No effect. 1: Changes interrupt state to pending. Read: 0: Interrupt is not pending. 1: Interrupt is pending. |

Writing 1 to the ISPR bit corresponding to:

• An interrupt that is pending has no effect.

• A disabled interrupt sets the state of that interrupt to pending.

### 4.2.5 Interrupt clear-pending registers

The NVIC_ICPR0-NCVIC_ICPR7 registers remove the pending state from interrupts, and show which interrupts are pending. See the register summary in Table 40 on page 184 for the register attributes.

The bit assignments are:

Figure 20. ICPR bit assignments *[图略]*

31 0

CLRPEND bits

Table 45. ICPR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:0] | CLRPEND | Interrupt clear-pending bits. Write: 0: No effect. 1: Removes pending state an interrupt. Read: 0: Interrupt is not pending. 1: Interrupt is pending. |

Writing 1 to an ICPR bit does not affect the active state of the corresponding interrupt.

### 4.2.6 Interrupt active bit registers

The NVIC_IABR0-NVIC_IABR7 registers indicate which interrupts are active. See the register summary in Table 40 on page 184 for the register attributes.

The bit assignments are:

Figure 21. IABR bit assignments *[图略]*

31 0

ACTIVE bits

Table 46. IABR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:0] | ACTIVE | Interrupt active flags: 0: Interrupt not active. 1: Interrupt active. |

A bit is read as one if the status of the corresponding interrupt is active or active and pending.

### 4.2.7 Interrupt priority registers

The NVIC_IPR0-NVIC_IPR59 registers provide an 8-bit priority field for each interrupt. These registers are byte-accessible. See the register summary in Table 40 on page 184 for their attributes. Each register holds four priority fields as shown:

Figure 22. IPR bit assignments *[图略]*

31 24 23 16 15 8 7 0

| PRI_N239 | PRI_N238 | PRI_N237 | PRI_N236 |
| --- | --- | --- | --- |

. . . . . .

. . . . . .

| PRI_N4n+3 | PRI_N4n+2 | PRI_N4n+1 | PRI_N4n |
| --- | --- | --- | --- |

| PRI_N3 | PRI_N2 | PRI_N1 | PRI_N0 |
| --- | --- | --- | --- |

Table 47. IPR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:24] | Priority, byte offset 3 | Each priority field holds a priority value, 0-255. The lower the value, the greater the priority of the corresponding interrupt. The processor implements only bits[7:n] of each field, bits[n-1:0] read as zero and ignore writes. |
| [23:16] | Priority, byte offset 2 |  |
| [15:8] | Priority, byte offset 1 |  |
| [7:0] | Priority, byte offset 0 |  |

See Accessing the Cortex®-M7 NVIC registers using CMSIS on page 185 for more information about the access to the interrupt priority array, which provides the software view of the interrupt priorities.

Find the IPR number and byte offset for interrupt m as follows:

• the corresponding IPR number, see Table 46 on page 188 n is given by n = m DIV 4

• the byte offset of the required Priority field in this register is m MOD 4, where:

– Byte offset 0 refers to register bits[7:0].

– Byte offset 1 refers to register bits[15:8].

– Byte offset 2 refers to register bits[23:16].

– Byte offset 3 refers to register bits[31:24].

### 4.2.8 Software trigger interrupt register

Write to the STIR to generate an interrupt from software. See the register summary in Table 40 on page 184 for the STIR attributes.

When the USERSETMPEND bit in the SCR is set to 1, unprivileged software can access the STIR, see System control register on page 199.

Only privileged software can enable unprivileged access to the STIR.

The bit assignments are:

Figure 23. STIR bit assignments *[图略]*

9 31 0

8

| Reserved | INTID |
| --- | --- |

Table 48. STIR bit assignments

| Bits | Field | Function |
| --- | --- | --- |
| [31:9] | - | Reserved. |
| [8:0] | INTID | Interrupt ID of the interrupt to trigger, in the range 0-239. For example, a value of 0x03 specifies interrupt IRQ3. |

### 4.2.9 Level-sensitive and pulse interrupts

The processor supports both level-sensitive and pulse interrupts. The pulse interrupts are also described as edge-triggered interrupts.

A level-sensitive interrupt is held asserted until the peripheral deasserts the interrupt signal. Typically this happens because the ISR accesses the peripheral, causing it to clear the interrupt request. A pulse interrupt is an interrupt signal sampled synchronously on the rising edge of the processor clock. To ensure the NVIC detects the interrupt, the peripheral must assert the interrupt signal for at least one clock cycle, during which the NVIC detects the pulse and latches the interrupt.

When the processor enters the ISR, it automatically removes the pending state from the interrupt, see Hardware and software control of interrupts on page 190. For a level-sensitive interrupt, if the signal is not deasserted before the processor returns from the ISR, the interrupt becomes pending again, and the processor must execute its ISR again. This means that the peripheral can hold the interrupt signal asserted until it no longer requires servicing.

Hardware and software control of interrupts

• The Cortex®-M7 latches all interrupts. A peripheral interrupt becomes pending for one of the following reasons:

• The NVIC detects that the interrupt signal is HIGH and the interrupt is not active.

• The NVIC detects a rising edge on the interrupt signal.

• Software writes to the corresponding interrupt set-pending register bit, see Interrupt set-pending registers on page 186, or to the STIR to make an interrupt pending, see Software trigger interrupt register on page 189.

A pending interrupt remains pending until one of the following:

• The processor enters the ISR for the interrupt. This changes the state of the interrupt from pending to active. Then:

– For a level-sensitive interrupt, when the processor returns from the ISR, the NVIC samples the interrupt signal. If the signal is asserted, the state of the interrupt changes to pending, which might cause the processor to immediately re-enter the ISR. Otherwise, the state of the interrupt changes to inactive.

– For a pulse interrupt, the NVIC continues to monitor the interrupt signal, and if this is pulsed the state of the interrupt changes to pending and active. In this case, when the processor returns from the ISR the state of the interrupt changes to pending, which might cause the processor to immediately re-enter the ISR.

– If the interrupt signal is not pulsed while the processor is in the ISR, when the processor returns from the ISR the state of the interrupt changes to inactive.

• The software writes to the corresponding interrupt clear-pending register bit.

For a level-sensitive interrupt, if the interrupt signal is still asserted, the state of the interrupt does not change. Otherwise, the state of the interrupt changes to inactive.

For a pulse interrupt, the state of the interrupt changes to:

– Inactive, if the state was pending.

– Active, if the state was active and pending.

### 4.2.10 NVIC design hints and tips

Ensure that the software uses correctly aligned register accesses. The processor does not support unaligned accesses to NVIC registers. See the individual register descriptions for the supported access sizes.

An interrupt can enter pending state even if it is disabled. Disabling an interrupt only prevents the processor from taking that interrupt.

Before programming VTOR to relocate the vector table, ensure the vector table entries of the new vector table are set up for fault handlers, NMI, and all enabled exception-like interrupts. For more information see Vector table offset register on page 197.

NVIC programming hints

The software uses the CPSIE I and CPSID I instructions to enable and disable interrupts. The CMSIS provides the following intrinsic functions for these instructions:

void __disable_irq(void) // Disable Interrupts void __enable_irq(void) // Enable Interrupts

In addition, the CMSIS provides a number of functions for NVIC control, including:

Table 49. CMSIS functions for NVIC control

| CMSIS interrupt control function | Description |
| --- | --- |
| void NVIC SetPriorityGrouping(uint32 t _ _ priority grouping) _ | Set the priority grouping |
| void NVIC EnableIRQ(IRQn t IRQn) _ _ | Enable IRQn |
| void NVIC DisableIRQ(IRQn t IRQn) _ _ | Disable IRQn |
| uint32 t NVIC GetPendingIRQ (IRQn t IRQn) _ _ _ | Return true (IRQ-Number) if IRQn is pending |
| void NVIC SetPendingIRQ (IRQn t IRQn) _ _ | Set IRQn pending |
| void NVIC ClearPendingIRQ (IRQn t IRQn) _ _ | Clear IRQn pending status |
| uint32 t NVIC GetActive (IRQn t IRQn) _ _ _ | Return the IRQ number of the active interrupt |
| void NVIC SetPriority (IRQn t IRQn, _ _ uint32 t priority) _ | Set priority for IRQn |
| uint32 t NVIC GetPriority (IRQn t IRQn) _ _ _ | Read priority of IRQn |

The input parameter IRQn is the IRQ number, see Table 19 on page 40. For more information about these functions see the CMSIS documentation.

## 4.3 System control block

The System Control Block (SCB) provides system implementation information, and system control. This includes configuration, control, and reporting of the system exceptions. The system control block registers are:

Table 50. Summary of the system control block registers

| Address | Name | Type | Required privilege | Reset value | Description |
| --- | --- | --- | --- | --- | --- |
| 0xE000E008 | ACTLR | RW | Privileged | 0x00000000 | Auxiliary control register on page 193 |
| 0xE000ED00 | CPUID | RO | Privileged | 0x410FC270 | CPUID base register on page 194 |
| 0xE000ED04 | ICSR | RW(1) | Privileged | 0x00000000 | Interrupt control and state register on page 194 |
| 0xE000ED08 | VTOR | RW | Privileged | Unknown | Vector table offset register on page 197 |
| 0xE000ED0C | AIRCR | RW(1) | Privileged | 0xFA050000 | Application interrupt and reset control register on page 197 |
| 0xE000ED10 | SCR | RW | Privileged | 0x00000000 | System control register on page 199 |
| 0xE000ED14 | CCR | RW | Privileged | 0x00000200 | Configuration and control register on page 200 |
| 0xE000ED18 | SHPR1 | RW | Privileged | 0x00000000 | System handler priority register 1 on page 202 |
| 0xE000ED1C | SHPR2 | RW | Privileged | 0x00000000 | System handler priority register 2 on page 203 |
| 0xE000ED20 | SHPR3 | RW | Privileged | 0x00000000 | System handler priority register 3 on page 203 |
| 0xE000ED24 | SHCSR | RW | Privileged | 0x00000000 | System handler control and state register on page 204 |
| 0xE000ED28 | CFSR | RW | Privileged | 0x00000000 | Configurable fault status register on page 205 |
| 0xE000ED28 | MMSR(2) | RW | Privileged | 0x00 | MemManage fault address register on page 211 |
| 0xE000ED29 | BFSR(2) | RW | Privileged | 0x00 | BusFault status register on page 207 |
| 0xE000ED2A | UFSR(2) | RW | Privileged | 0x0000 | UsageFault status register on page 209 |
| 0xE000ED2C | HFSR | RW | Privileged | 0x00000000 | HardFault status register on page 210 |
| 0xE000ED34 | MMAR | RW | Privileged | Unknown | MemManage fault address register on page 211 |
| 0xE000ED38 | BFAR | RW | Privileged | Unknown | BusFault address register on page 212 |
| 0xE000ED3C | AFSR | RAZ/WI | Privileged | - | Auxiliary Fault Status register not implemented |

1. See the register description for more information.

2. A subregister of the CFSR.

### 4.3.1 Auxiliary control register

The ACTLR provides disable bits for the following processor functions:

• FPU exception outputs.

• Dual-issue functionality.

• Flushing of the trace output from the ITM and DWT.

• Dynamic read allocate mode.

By default this register is set to provide optimum performance from the Cortex®-M7 processor, and does not normally require modification.

See the register summary in Table 50 on page 192 for the ACTLR attributes. The bit assignments are:

Figure 24. ACTLR bit assignments *[图略]*

31 3 2 1 0

12 13

10 9 11

| Reserved |  |  |  | Reserved |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- |

DISITMATBFLUSH

DISFOLD Reserved

DISRAMODE

FPEXCODIS

Table 51. ACTLR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:13] | - | Reserved |
| [12] | DISITMATBFLUSH | Disables ITM and DWT ATB flush: 0: Normal operation. 1: ITM and DWT ATB flush disabled. |
| [11] | DISRAMODE | Disables dynamic read allocate mode for Write-Back Write-Allocate memory regions: 0: Normal operation. 1: Dynamic read allocate mode disabled. |
| [10] | FPEXCODIS | Disables FPU exception outputs: 0: Normal operation. 1: FPU exception outputs are disabled. |
| [9:3] | - | Reserved. |
| [2] | DISFOLD | Disables dual-issue functionality: 0: Normal operation. 1: Dual-issue functionality is disabled. Setting this bit decreases performance. |
| [1:0] | - | Reserved. |

### 4.3.2 CPUID base register

The CPUID register contains the processor part number, version, and implementation information. See the register summary in Table 50 on page 192 for its attributes. The bit assignments are:

Figure 25. CPUID bit assignments *[图略]*

31 16 15 4 3 0

24 23 20 19

| Implementer | Variant | Constant | PartNo | Revision |
| --- | --- | --- | --- | --- |

Table 52. CPUID bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:24] | Implementer | Implementer code: 0x41 Arm |
| [23:20] | Variant | Variant number, the r value in the rnpn product revision identifier: 0x0 Revision 0 |
| [19:16] | Constant | Reads as 0xF |
| [15:4] | PartNo | Part number of the processor: 0xC27: Cortex®-M7 |
| [3:0] | Revision | Revision number, the p value in the rnpn product revision identifier: 0x0: Patch 0 |

### 4.3.3 Interrupt control and state register

The ICSR:

• provides:

– A set-pending bit for the Non Maskable Interrupt (NMI) exception.

– Set-pending and clear-pending bits for the PendSV and SysTick exceptions.

• indicates:

– The exception number of the exception being processed.

– Whether there are preempted active exceptions.

– The exception number of the highest priority pending exception

– Whether any interrupts are pending.

See the register summary in Table 50 on page 192, and the type descriptions in Table 53 on page 195, for the ICSR attributes. The bit assignments are:

Figure 26. ICSR bit assignments *[图略]*

31 30 29 28 27 26 25 24 23 22 21 20 12 11 10 9 8 0

|  |  |  |  |  |  |  |  |  |  | VECTPENDING |  |  | VECTACTIVE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

Reserved NMIPENDSET

Reserved RETTOBASE Reserved ISRPENDING Reserved for Debug use Reserved PENDSTCLR PENDSTSET PENDSVCLR PENDSVSET

Table 53. ICSR bit assignments

| Bits | Name | Type | Function |
| --- | --- | --- | --- |
| [31] | NMIPENDSET | RW | NMI set-pending bit. Write: 0: No effect. 1: Changes NMI exception state to pending. Read: 0: NMI exception is not pending. 1: NMI exception is pending. Because NMI is the highest-priority exception, normally the processor enters the NMI exception handler as soon as it registers a write of 1 to this bit, and entering the handler clears this bit to 0. A read of this bit by the NMI exception handler returns 1 only if the NMI signal is reasserted while the processor is executing that handler. |
| [30:29] | - | - | Reserved. |
| [28] | PENDSVSET | RW | PendSV set-pending bit. Write: 0: No effect. 1: Changes PendSV exception state to pending. Read: 0: PendSV exception is not pending. 1: PendSV exception is pending. Writing 1 to this bit is the only way to set the PendSV exception state to pending. |
| [27] | PENDSVCLR | WO | PendSV clear-pending bit. Write: 0: No effect. 1: Removes the pending state from the PendSV exception. |
| [26] | PENDSTSET | RW | SysTick exception set-pending bit. Write: 0: No effect. 1: Changes SysTick exception state to pending. Read: 0: SysTick exception is not pending. 1: SysTick exception is pending. |

Table 53. ICSR bit assignments (continued)

| Bits | Name | Type | Function |
| --- | --- | --- | --- |
| [25] | PENDSTCLR | WO | SysTick exception clear-pending bit. Write: 0: No effect. 1: Removes the pending state from the SysTick exception. This bit is WO. On a register read its value is Unknown. |
| [24] | - | - | Reserved. |
| [23] | Reserved for Debug use | RO | This bit is reserved for Debug use and reads-as-zero when the processor is not in Debug. |
| [22] | ISRPENDING | RO | Interrupt pending flag, excluding NMI and Faults: 0: Interrupt not pending. 1: Interrupt pending. |
| [21] | - | - | Reserved. |
| [20:12] | VECTPENDING | RO | Indicates the exception number of the highest priority pending enabled exception: 0: No pending exceptions. Nonzero: The exception number of the highest priority pending enabled exception. The value indicated by this field includes the effect of the BASEPRI and FAULTMASK registers, but not any effect of the PRIMASK register. |
| [11] | RETTOBASE | RO | Indicates whether there are preempted active exceptions: 0: There are preempted active exceptions to execute. 1: There are no active exceptions, or the currently-executing exception is the only active exception. |
| [10:9] | - | - | Reserved. |
| [8:0] | VECTACTIVE(1) | RO | Contains the active exception number: 0: Thread mode 1: The exception number(1) of the currently active exception. Subtract 16 from this value to obtain the CMSIS IRQ number required to index into the Interrupt Clear-Enable, Set-Enable, Clear-Pending, Set- Pending, or Priority Registers, see Table 5 on page 24. |

1. This is the same value as IPSR bits[8:0], see Interrupt program status register on page 23.

When writing to the ICSR, the effect is unpredictable if the user:

• Writes 1 to the PENDSVSET bit and writes 1 to the PENDSVCLR bit.

• Writes 1 to the PENDSTSET bit and writes 1 to the PENDSTCLR bit.

### 4.3.4 Vector table offset register

The VTOR indicates the offset of the vector table base address from memory address 0x00000000. See the register summary in Table 50 on page 192 for its attributes. The bit assignments are:

Figure 27. VTOR bit assignments *[图略]*

31 9 8 0

| TBLOFF | Reserved |
| --- | --- |

Table 54. VTOR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:9] | TBLOFF | Vector table base offset field. It contains bits [31:9] of the offset of the table base from the bottom of the memory map. |
| [8:0] | - | Reserved. |

When setting TBLOFF, the user must align the offset to the number of exception entries in the vector table.

The table alignment requirements mean that bits [8:0] of the table offset are always zero.

Note: For VTOR alignment details, please refer to Vector table on page 42.

### 4.3.5 Application interrupt and reset control register

The AIRCR provides priority grouping control for the exception model, endian status for data accesses, and reset control of the system. See the register summary in Table 50 on page 192 and Table 55 on page 198 for its attributes.

To write to this register, the user must write 0x5FA to the VECTKEY field, otherwise the processor ignores the write.

The bit assignments are:

Figure 28. AIRCR bit assignments *[图略]*

31 16 15 14 11 10 8 7 3 2 1 0

| On read: VECTKEYSTAT On write: VECTKEY |  |  | Reserved |  | Reserved |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | ENDIANNESS |  |  |  |  |  |  |  |

|  | SYSRESETREQ |  |  |
| --- | --- | --- | --- |
| VECTCLRACTIVE |  |  |  |
|  |  | VECTRESET |  |

VECTRESET Reserved for Debug use

Table 55. AIRCR bit assignments

| Bits | Name | Type | Function |
| --- | --- | --- | --- |
| [31:16] | Read: VECTKEYSTAT Write: VECTKEY | RW | Register key: Reads as 0xFA05 On writes, write 0x5FA to VECTKEY, otherwise the write is ignored. |
| [15] | ENDIANNESS | RO | Data endianness bit: 0: Little-endian. |
| [14:11] | - | - | Reserved |
| [10:8] | PRIGROUP | RW | Interrupt priority grouping field. This field determines the split of group priority from subpriority, see Binary point. |
| [7:3] | - | - | Reserved. |
| [2] | SYSRESETREQ | WO | System reset request: 0: No system reset request. 1: Asserts a signal to the outer system that requests a reset. This is intended to force a large system reset of all major components except for debug. This bit reads as 0. |
| [1] | VECTCLRACTIVE | WO | Reserved for Debug use. This bit reads as 0. When writing to the register the user must write 0 to this bit, otherwise behavior is Unpredictable. |
| [0] | VECTRESET | WO | Reserved for Debug use. This bit reads as 0. When writing to the register the user must write 0 to this bit, otherwise behavior is Unpredictable. |

Binary point

The PRIGROUP field indicates the position of the binary point that splits the PRI_n fields in the Interrupt Priority Registers into separate group priority and subpriority fields. Table 56 shows how the PRIGROUP value controls this split.

If the user implements fewer than 8 priority bits he might require more explanation here, and want to remove invalid rows from the table, and modify the entries in the number of columns.

Table 56. Priority grouping

|  | Interrupt priority level value, PRI N[7:0] _ |  |  | Number of |  |
| --- | --- | --- | --- | --- | --- |
| PRIGROUP | Binary point(1) | Group priority bits | Subpriority bits | Group priorities | Subpriorities |
| 0b000 | bxxxxxxx.y | [7:1] | [0] | 128 | 2 |
| 0b001 | bxxxxxx.yy | [7:2] | [1:0] | 64 | 4 |
| 0b010 | bxxxxx.yyy | [7:3] | [2:0] | 32 | 8 |
| 0b011 | bxxxx.yyyy | [7:4] | [3:0] | 16 | 16 |
| 0b100 | bxxx.yyyyy | [7:5] | [4:0] | 8 | 32 |

Table 56. Priority grouping (continued)

|  | Interrupt priority level value, PRI N[7:0] _ |  |  | Number of |  |
| --- | --- | --- | --- | --- | --- |
| PRIGROUP | Binary point(1) | Group priority bits | Subpriority bits | Group priorities | Subpriorities |
| 0b101 | bxx.yyyyyy | [7:6] | [5:0] | 4 | 64 |
| 0b110 | bx.yyyyyyy | [7] | [6:0] | 2 | 128 |
| 0b111 | b.yyyyyyyy | None | [7:0] | 1 | 256 |

1. PRI_n[7:0] field showing the binary point. x denotes a group priority field bit, and y denotes a subpriority field bit.

Note: Determining preemption of an exception uses only the group priority field, see Interrupt priority grouping on page 43.

### 4.3.6 System control register

The SCR controls features of entry to and exit from Low-power state. See the register summary in Table 50 on page 192 for its attributes. The bit assignments are

Figure 29. SCR bit assignments: *[图略]*

31 4 3 2 1 0

5

| Reserved |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- |

SEVONPEND

Reserved

SLEEPDEEP

SLEEPONEXIT

Reserved

Table 57. SCR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:5] | - | Reserved. |
| [4] | SEVONPEND | Send Event on Pending bit: 0: Only enabled interrupts or events can wakeup the processor, disabled interrupts are excluded. 1: Enabled events and all interrupts, including disabled interrupts, can wakeup the processor. When an event or interrupt enters pending state, the event signal wakes up the processor from WFE. If the processor is not waiting for an event, the event is registered and affects the next WFE. The processor also wakes up on execution of an SEV instruction or an external event. |
| [3] | - | Reserved. |

Table 57. SCR bit assignments  (continued)

| Bits | Name | Function |
| --- | --- | --- |
| [2] | SLEEPDEEP | Controls whether the processor uses sleep or deep sleep as its Low- power mode: 0: Sleep. 1: Deep sleep. |
| [1] | SLEEPONEXIT | Indicates sleep-on-exit when returning from Handler mode to Thread mode: 0: Do not sleep when returning to Thread mode. 1: Enter sleep, or deep sleep, on return from an ISR. Setting this bit to 1 enables an interrupt driven application to avoid returning to an empty main application. |
| [0] | - | Reserved. |

### 4.3.7 Configuration and control register

The CCR controls entry to Thread mode and enables:

• The handlers for NMI, hard fault and faults escalated by FAULTMASK to ignore BusFaults.

• Trapping of divide by zero and unaligned accesses.

• Access to the STIR by unprivileged software, see Software trigger interrupt register on page 189.

• Instruction and data cache enable control.

See the register summary in Table 50 on page 192 for the CCR attributes.

The bit assignments are:

Figure 30. CCR bit assignments *[图略]*

31 10 9 8 7 5 4 3 2 1 0

15 16 17 18 19

| Reserved |  |  |  | Reserved |  |  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

BP

STKALIGN

IC

BFHFNMIGN

DC

Reserved

DIV_0_TRP

UNALIGN_TRP

Reserved

USERSETMPEND

NONBASETHRDENA

Table 58. CCR bit assignments

| Bits | Name | Type | Function |
| --- | --- | --- | --- |
| [31:19] | - | - | Reserved. |
| [18] | BP | RO | Always reads-as-one. It indicates branch prediction is enabled. |
| [17] | IC | RW | Enables L1 instruction cache: 0: L1 instruction cache disabled. 1: L1 instruction cache enabled. |
| [16] | DC | RW | Enables L1data cache: 0: L1 data cache disabled. 1: L1 data cache enabled. |
| [15:10] | - | - | Reserved. |
| [9] | STKALIGN | RO | Always reads-as-one. It indicates stack alignment on exception entry is 8-byte aligned. On exception entry, the processor uses bit[9] of the stacked PSR to indicate the stack alignment. On return from the exception it uses this stacked bit to restore the correct stack alignment. |
| [8] | BFHFNMIGN | RW | Enables handlers with priority -1 or -2 to ignore data BusFaults caused by load and store instructions. This applies to the hard fault, NMI, and FAULTMASK escalated handlers: 0:Data bus faults caused by load and store instructions cause a lock-up. 1: Handlers running at priority -1 and -2 ignore data bus faults caused by load and store instructions. Set this bit to 1 only when the handler and its data are in absolutely safe memory. The normal use of this bit is to probe system devices and bridges to detect control path problems and fix them. |
| [7:5] | - | - | Reserved. |
| [4] | DIV 0 TRP _ _ | RW | Enables faulting or halting when the processor executes an SDIV or UDIV instruction with a divisor of 0: 0: Do not trap divide by 0. 1: Trap divide by 0. When this bit is set to 0, a divide by zero returns a quotient of 0. |
| [3] | UNALIGN TRP _ | RW | Enables unaligned access traps: 0: Do not trap unaligned halfword and word accesses. 1: Trap unaligned halfword and word accesses. If this bit is set to 1, an unaligned access generates a UsageFault. Unaligned LDM, STM, LDRD, and STRD instructions always fault irrespective of whether UNALIGN TRP is set to 1. _ |
| [2] | - | - | Reserved. |

Table 58. CCR bit assignments  (continued)

| Bits | Name | Type | Function |
| --- | --- | --- | --- |
| [1] | USERSETMPEND | RW | Enables unprivileged software access to the STIR, see Software trigger interrupt register on page 189: 0: Disable. 1: Enable. |
| [0] | NONBASETHRDE NA | RW | Indicates how the processor enters Thread mode: 0: Processor can enter Thread mode only when no exception is active. 1: Processor can enter Thread mode from any level under the control of an EXC RETURN value, see Exception _ return on page 46. |

### 4.3.8 System handler priority registers

The SHPR1-SHPR3 registers set the priority level, 0 to 255 of the exception handlers that have configurable priority.

SHPR1-SHPR3 are byte accessible. See the register summary in Table 50 on page 192 for their attributes.

The system fault handlers and the priority field and register for each handler are:

Table 59. System fault handler priority fields

| Handler | Field | Register description |
| --- | --- | --- |
| MemManage | PRI 4 _ | System handler priority register 1 |
| BusFault | PRI 5 _ |  |
| UsageFault | PRI 6 _ |  |
| SVCall | PRI 11 _ | System handler priority register 2 |
| PendSV | PRI 14 _ | System handler priority register 3 |
| SysTick | PRI 15 _ |  |

Each PRI_n field is 8 bits wide, but the processor implements only bits[7:M] of each field, and bits[M-1:0] read as zero and ignore writes.

System handler priority register 1

The bit assignments are:

Figure 31. SHPR1 bit assignements *[图略]*

31 24 23 0

16 15 8 7

| Reserved | PRI 6 _ | PRI 5 _ | PRI 4 _ |
| --- | --- | --- | --- |

Table 60. SHPR1 register bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:24] | PRI 7 _ | Reserved |
| [23:16] | PRI 6 _ | Priority of system handler 6, UsageFault |
| [15:8] | PRI 5 _ | Priority of system handler 5, BusFault |
| [7:0] | PRI 4 _ | Priority of system handler 4, MemManage |

System handler priority register 2

The bit assignments are:

Figure 32. SHPR2 bit assignments *[图略]*

31 24 23 0

| PRI 11 _ | Reserved |
| --- | --- |

Table 61. SHPR2 register bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:24] | PRI 11 _ | Priority of system handler 11, SVCall |
| [23:0] | - | Reserved |

System handler priority register 3

The bit assignments are:

Figure 33. SHPR3 bit assignments *[图略]*

31 15 0 16 24 23

| PRI 15 _ | PRI 14 _ | Reserved |
| --- | --- | --- |

Table 62. SHPR3 register bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:24] | PRI 15 _ | Priority of system handler 15, SysTick exception |
| [23:16] | PRI 14 _ | Priority of system handler 14, PendSV |
| [15:0] | - | Reserved |

### 4.3.9 System handler control and state register

The SHCSR enables the system handlers, and indicates:

• The pending status of the BusFault, MemManage fault, and SVC exceptions.

• The active status of the system handlers.

See the register summary in Table 50 on page 192 for the SHCSR attributes. The bit assignments are:

Figure 34. SHCSR bit assignments *[图略]*

31 19 18 17 16 15 14 13 12 11 10 9 8 7 6 4 3 2 1 0

| Reserved |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

USGFAULTENA

BUSFAULTACT MEMFAULTACT

BUSFAULTENA MEMFAULTENA

Reserved

SVCALLPENDED

USGFAULTACT

BUSFAULTPENDED

Reserved

MEMFAULTPENDED

USGFAULTPENDED

SYSTICKACT

PENDSVACT

Reserved

MONITORACT

SVCALLACT

Table 63. SHCSR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:19] | - | Reserved |
| [18] | USGFAULTENA | UsageFault enable bit, set to 1 to enable(1) |
| [17] | BUSFAULTENA | BusFault enable bit, set to 1 to enable(1) |
| [16] | MEMFAULTENA | MemManage enable bit, set to 1 to enable(1) |
| [15] | SVCALLPENDED | SVCall pending bit, reads as 1 if exception is pending(2) |
| [14] | BUSFAULTPENDED | BusFault exception pending bit, reads as 1 if exception is pending(2) |
| [13] | MEMFAULTPENDED | MemManage exception pending bit, reads as 1 if exception is pending(2) |
| [12] | USGFAULTPENDED | UsageFault exception pending bit, reads as 1 if exception is pending(2) |
| [11] | SYSTICKACT | SysTick exception active bit, reads as 1 if exception is active(3) |
| [10] | PENDSVACT | PendSV exception active bit, reads as 1 if exception is active |
| [9] | - | Reserved |
| [8] | MONITORACT | Debug monitor active bit, reads as 1 if Debug monitor is active |
| [7] | SVCALLACT | SVCall active bit, reads as 1 if SVC call is active |
| [6:4] | - | Reserved |
| [3] | USGFAULTACT | UsageFault exception active bit, reads as 1 if exception is active |

Table 63. SHCSR bit assignments (continued)

| Bits | Name | Function |
| --- | --- | --- |
| [2] | - | Reserved |
| [1] | BUSFAULTACT | BusFault exception active bit, reads as 1 if exception is active |
| [0] | MEMFAULTACT | MemManage exception active bit, reads as 1 if exception is active |

1. Enable bits, set to 1 to enable the exception, or set to 0 to disable the exception.

2. Pending bits, read as 1 if the exception is pending, or as 0 if it is not pending. The user can write to these bits to change the pending status of the exceptions.

3. Active bits, read as 1 if the exception is active, or as 0 if it is not active. The user can write to these bits to change the active status of the exceptions, but see the Caution in this section.

If the user disables a system handler and the corresponding fault occurs, the processor treats the fault as a hard fault.

The user can write to this register to change the pending or active status of system exceptions. An OS kernel can write to the active bits to perform a context switch that changes the current exception type.

•A software that changes the value of an active bit in this register without correct adjustment to the stacked content can cause the processor to generate a fault exception. Ensure a software that writes to this register retains and subsequently restores the current active status.

• After having enabled the system handlers, if the user has to change the value of a bit in this register he must use a read-modify-write procedure to ensure that only the required bit is changed.

### 4.3.10 Configurable fault status register

The CFSR indicates the cause of a MemManage fault, BusFault, or UsageFault. See the register summary in Table 50 on page 192 for its attributes. The bit assignments are:

Figure 35. CFSR bit assignments *[图略]*

31 16 15 8 7 0

| Usage Fault Status Register | Bus Fault Status Register | Memory Management Fault Status Register |
| --- | --- | --- |

UFSR BFSR MMFSR

The following subsections describe the subregisters that make up the CFSR:

• MemManage fault status register on page 206.

• BusFault status register on page 207.

• UsageFault status register on page 209.

The CFSR is byte accessible. The CFSR or its subregisters can be accessed as follows:

• Access the complete CFSR with a word access to 0xE000ED28.

• Access the MMFSR with a byte access to 0xE000ED28.

• Access the MMFSR and BFSR with a halfword access to 0xE000ED28.

• Access the BFSR with a byte access to 0xE000ED29.

• Access the UFSR with a halfword access to 0xE000ED2A.

MemManage fault status register

The flags in the MMFSR indicate the cause of memory access faults. The bit assignments are:

Figure 36. MMFSR bit assignments *[图略]*

| 7 6 5 4 |  |  |  | 3 2 1 0 |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- |

MMARVALID

IACCVIOL

Reserved

DACCVIOL

Reserved MLSPERR

MSTKERR MUNSTKERR

Table 64. MMFSR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [7] | MMARVALID | MemManage Fault Address register (MMFAR) valid flag: 0: Value in MMAR is not a valid fault address. 1: MMAR holds a valid fault address. If a MemManage fault occurs and is escalated to a HardFault because of priority, the HardFault handler must set this bit to 0. This prevents problems on return to a stacked active MemManage fault handler whose MMAR value has been overwritten. |
| [6] | - | Reserved. |
| [5] | MLSPERR | 0: No MemManage fault occurred during floating-point lazy state preservation. 1: A MemManage fault occurred during floating-point lazy state preservation. |
| [4] | MSTKERR | MemManage fault on stacking for exception entry: 0: No stacking fault. 1: Stacking for an exception entry has caused one or more access violations. When this bit is 1, the SP is still adjusted but the values in the context area on the stack might be incorrect. The processor has not written a fault address to the MMAR. |

Table 64. MMFSR bit assignments (continued)

| Bits | Name | Function |
| --- | --- | --- |
| [3] | MUNSTKERR | MemManage fault on unstacking for a return from exception: 0: No unstacking fault. 1: Unstack for an exception return has caused one or more access violations. This fault is chained to the handler. This means that when this bit is 1, the original return stack is still present. The processor has not adjusted the SP from the failing return, and has not performed a new save. The processor has not written a fault address to the MMAR. |
| [2] | - | Reserved |
| [1] | DACCVIOL | Data access violation flag: 0: No data access violation fault. 1: The processor attempted a load or store at a location that does not permit the operation. When this bit is 1, the PC value stacked for the exception return points to the faulting instruction. The processor has loaded the MMAR with the address of the attempted access. |
| [0] | IACCVIOL | Instruction access violation flag: 0: No instruction access violation fault. 1: The processor attempted an instruction fetch from a location that does not permit execution. This fault occurs on any access to an XN region, even when the MPU is disabled or not present. When this bit is 1, the PC value stacked for the exception return points to the faulting instruction. The processor has not written a fault address to the MMAR. |

The MMFSR bits are sticky. This means as one or more fault occurs, the associated bits are set to 1. A bit that is set to 1 is cleared to 0 only by writing 1 to that bit, or by a reset.

BusFault status register

The flags in the BFSR indicate the cause of a bus access fault. The bit assignments are:

Figure 37. BFSR bit assignments *[图略]*

7 6 5 4 3 2 1 0

BFARVALID

IBUSERR

Reserved

PRECISERR

LSPERR

IMPRECISERR

STKERR UNSTKERR

Table 65. BFSR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [7] | BFARVALID | BusFault Address register (BFAR) valid flag: 0: Value in BFAR is not a valid fault address. 1: BFAR holds a valid fault address. The processor sets this bit to 1 after a BusFault where the address is known. Other faults can set this bit to 0, such as a MemManage fault occurring later. If a BusFault occurs and is escalated to a hard fault because of priority, the hard fault handler must set this bit to 0. This prevents problems if returning to a stacked active BusFault handler whose BFAR value has been overwritten. |
| [6] | - | Reserved. |
| [5] | LSPERR | 0: No bus fault occurred during floating-point lazy state preservation. 1: A bus fault occurred during floating-point lazy state preservation. |
| [4] | STKERR | BusFault on stacking for exception entry: 0: No stacking fault. 1: Stacking for an exception entry has caused one or more BusFaults. When the processor sets this bit to 1, the SP is still adjusted but the values in the context area on the stack might be incorrect. The processor does not write a fault address to the BFAR. |
| [3] | UNSTKERR | BusFault on unstacking for a return from exception: 0: No unstacking fault. 1: Unstack for an exception return has caused one or more BusFaults. This fault is chained to the handler. This means that when the processor sets this bit to 1, the original return stack is still present. The processor does not adjust the SP from the failing return, does not performed a new save, and does not write a fault address to the BFAR. |
| [2] | IMPRECISERR | Imprecise data bus error: 0: No imprecise data bus error. 1: A data bus error has occurred, but the return address in the stack frame is not related to the instruction that caused the error. When the processor sets this bit to 1, it does not write a fault address to the BFAR. This is an asynchronous fault. Therefore, if it is detected when the priority of the current process is higher than the BusFault priority, the BusFault becomes pending and becomes active only when the processor returns from all higher priority processes. If a precise fault occurs before the processor enters the handler for the imprecise BusFault, the handler detects both IMPRECISERR set to 1 and one of the precise fault status bits set to 1. |
| [1] | PRECISERR | Precise data bus error: 0: No precise data bus error. 1: A data bus error has occurred, and the PC value stacked for the exception return points to the instruction that caused the fault. When the processor sets this bit to 1, it writes the faulting address to the BFAR. |
| [0] | IBUSERR | Instruction bus error: 0: No instruction bus error. 1: Instruction bus error. The processor detects the instruction bus error on prefetching an instruction, but it sets the IBUSERR flag to 1 only if it attempts to issue the faulting instruction. When the processor sets this bit to 1, it does not write a fault address to the BFAR. |

The BFSR bits are sticky. This means as one or more fault occurs, the associated bits are set to 1. A bit that is set to 1 is cleared to 0 only by writing 1 to that bit, or by a reset.

UsageFault status register

The UFSR indicates the cause of a UsageFault. The bit assignments are:

Figure 38. UFSR bit assignments *[图略]*

15 10 9 8 7 4 3 2 1 0

| Reserved |  |  | Reserved |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- |

DIVBYZERO

NOCP

UNALIGNED

INVPC

INVSTATE

UNDEFINSTR

Table 66. UFSR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [15:10] | - | Reserved. |
| [9] | DIVBYZERO | Divide by zero UsageFault: 0: No divide by zero fault, or divide by zero trapping not enabled. 1: The processor has executed an SDIV or UDIV instruction with a divisor of 0. When the processor sets this bit to 1, the PC value stacked for the exception return points to the instruction that performed the divide by zero. Enable trapping of divide by zero by setting the DIV 0 TRP bit in the CCR _ _ to 1, see Configuration and control register on page 200. |
| [8] | UNALIGNED | Unaligned access UsageFault: 0: No unaligned access fault, or unaligned access trapping not enabled. 1: The processor has made an unaligned memory access. Enable trapping of unaligned accesses by setting the UNALIGN TRP bit _ in the CCR to 1, see Configuration and control register on page 200. Unaligned LDM, STM, LDRD, and STRD instructions always fault irrespective of the setting of UNALIGN TRP. _ |
| [7:4] | - | Reserved. |
| [3] | NOCP | No coprocessor UsageFault: 0: No UsageFault caused by attempting to access a coprocessor. 1: The processor has attempted to access a coprocessor. The processor does not support coprocessor instructions: |
| [2] | INVPC | Invalid PC load UsageFault, caused by an invalid PC load by EXC RETURN: _ 0: No invalid PC load UsageFault. 1: The processor has attempted an illegal load of EXC RETURN to the _ PC, as a result of an invalid context, or an invalid EXC RETURN value. _ When this bit is set to 1, the PC value stacked for the exception return points to the instruction that tried to perform the illegal load of the PC. |

Table 66. UFSR bit assignments (continued)

| Bits | Name | Function |
| --- | --- | --- |
| [1] | INVSTATE | Invalid state UsageFault: 0: No invalid state UsageFault. 1: The processor has attempted to execute an instruction that makes illegal use of the EPSR. When this bit is set to 1, the PC value stacked for the exception return points to the instruction that attempted the illegal use of the EPSR. This bit is not set to 1 if an undefined instruction uses the EPSR. |
| [0] | UNDEFINSTR | Undefined instruction UsageFault: 0: No undefined instruction UsageFault. 1: The processor has attempted to execute an undefined instruction. When this bit is set to 1, the PC value stacked for the exception return points to the undefined instruction. An undefined instruction is an instruction that the processor cannot decode. |

The UFSR bits are sticky. This means as one or more fault occurs, the associated bits are set to 1. A bit that is set to 1 is cleared to 0 only by writing 1 to that bit, or by a reset.

### 4.3.11 HardFault status register

The HFSR gives information about events that activate the HardFault handler. See the register summary in Table 50 on page 192 for its attributes.

This register is read, write to clear. This means that bits in the register read normally, but writing 1 to any bit clears that bit to 0. The bit assignments are:

Figure 39. HFSR bit assignments *[图略]*

31 30 2 1 0

29

|  |  | Reserved |  |  |
| --- | --- | --- | --- | --- |

FORCED VECTTBL

DEBUGEVT

Reserved

Table 67. HFSR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31] | DEBUGEVT | Reserved for Debug use. When writing to the register the user must write 1 to this bit, otherwise behavior is UNPREDICTABLE. |
| [30] | FORCED | Indicates a forced hard fault, generated by escalation of a fault with configurable priority that cannot be handled, either because of priority or because it is disabled: 0: No forced HardFault. 1: Forced HardFault. When this bit is set to 1, the HardFault handler must read the other fault status registers to find the cause of the fault. |
| [29:2] | - | Reserved. |
| [1] | VECTTBL | Indicates a BusFault on a vector table read during exception processing: 0: No BusFault on vector table read. 1: BusFault on vector table read. This error is always handled by the hard fault handler. When this bit is set to 1, the PC value stacked for the exception return points to the instruction that was preempted by the exception. |
| [0] | - | Reserved. |

The HFSR bits are sticky. This means as one or more fault occurs, the associated bits are set to 1. A bit that is set to 1 is cleared to 0 only by writing 1 to that bit, or by a reset.

### 4.3.12 MemManage fault address register

The MMFAR contains the address of the location that generated a MemManage fault. See the register summary in Table 50 on page 192 for its attributes. The bit assignments are:

Table 68. MMFAR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:0] | ADDRESS | When the MMARVALID bit of the MMFSR is set to 1, this field holds the address of the location that generated the MemManage fault |

When an unaligned access faults, the address is the actual address that faulted. Because a single read or write instruction can be split into multiple aligned accesses, the fault address can be any address in the range of the requested access size.

Flags in the MMFSR indicate the cause of the fault, and whether the value in the MMFAR is valid. See Configuration and control register on page 200.

### 4.3.13 BusFault address register

The BFAR contains the address of the location that generated a BusFault. See the register summary in Table 50 on page 192 for its attributes. The bit assignments are:

Table 69. BFAR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:0] | ADDRESS | When the BFARVALID bit of the BFSR is set to 1, this field holds the address of the location that generated the BusFault |

When an unaligned access faults the address in the BFAR is the one requested by the instruction, even if it is not the address of the fault.

Flags in the BFSR indicate the cause of the fault, and whether the value in the BFAR is valid. See Table 50 on page 192.

### 4.3.14 System control block design hints and tips

Ensure software uses aligned accesses of the correct size to access the system control block registers:

• Except for the CFSR and SHPR1-SHPR3, it must use aligned word accesses.

• For the CFSR and SHPR1-SHPR3 it can use byte or aligned halfword or word accesses.

The processor does not support unaligned accesses to system control block registers.

In a fault handler, to determine the true faulting address:

1. Read and save the MMFAR or BFAR value.

2. Read the MMARVALID bit in the MMFSR, or the BFARVALID bit in the BFSR. The MMFAR or BFAR address is valid only if this bit is 1.

The software must follow this sequence because another higher priority exception might change the MMFAR or BFAR value. For example, if a higher priority handler preempts the current fault handler, the other fault might change the MMFAR or BFAR value.

In addition, the CMSIS provides a number of functions for system control, including:

Table 70. CMSIS function for system control

| CMSIS system control function | Description |
| --- | --- |
| void NVIC SystemReset (void) _ | Reset the system |

## 4.4 System timer, SysTick

The processor has a 24-bit system timer, SysTick, that counts down from the reload value to zero, reloads, that is wraps to, the value in the SYST_RVR register on the next clock edge, then counts down on subsequent clocks.

When the processor is halted for debugging the counter does not decrement.

The system timer registers are:

Table 71. System timer registers summary

| Address | Name | Type | Required privilege | Reset value | Description |
| --- | --- | --- | --- | --- | --- |
| 0xE000E010 | SYST CSR _ | RW | Privileged | 0x00000004 | SysTick control and status register |
| 0xE000E014 | SYST RVR _ | RW | Privileged | UNKNOWN | SysTick reload value register |
| 0xE000E018 | SYST CVR _ | RW | Privileged | UNKNOWN | SysTick current value register |
| 0xE000E01C | SYST CALIB _ | RO | Privileged | 0xC0000000 | SysTick calibration value register |

### 4.4.1 SysTick control and status register

The SysTick SYST_CSR register enables the SysTick features. See the register summary in Table 71 for its attributes. The bit assignments are:

Figure 40. SysTick SYST_CSR bit assignments *[图略]*

31 17 16 15 3 2 1 0

| Reserved |  | Reserved | 0 | 0 | 0 |
| --- | --- | --- | --- | --- | --- |

COUNTFLAG CLKSOURCE

TICKINT

ENABLE

Table 72. SysTick SYST_CSR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:17] | - | Reserved. |
| [16] | COUNTFLAG | Returns 1 if timer counted to 0 since last time this was read. |
| [15:3] | - | Reserved. |
| [2] | CLKSOURCE | Indicates the clock source: – 0: External clock. – 1: Processor clock. |
| [1] | TICKINT | Enables SysTick exception request: 0: Counting down to zero does not assert the SysTick exception request. 1: Counting down to zero asserts the SysTick exception request. Software can use COUNTFLAG to determine if SysTick has ever counted to zero. |
| [0] | ENABLE | Enables the counter: 0: Counter disabled. 1: Counter enabled. |

When ENABLE is set to 1, the counter loads the RELOAD value from the SYST_RVR register and then counts down. On reaching 0, it sets the COUNTFLAG to 1 and optionally asserts the SysTick depending on the value of TICKINT. It then loads the RELOAD value again, and begins counting.

### 4.4.2 SysTick reload value register

The SYST_RVR register specifies the start value to load into the SYST_CVR register. See the register summary in Table 71 on page 213 for its attributes. The bit assignments are:

Figure 41. SYST_RVR bit assignments *[图略]*

| 31 | 24 |  |
| --- | --- | --- |
| Reserved |  | RELOAD |

Table 73. SYST_RVR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:24] | - | Reserved. |
| [23:0] | RELOAD | Value to load into the SYST CVR register when the counter is enabled and _ when it reaches 0, see Calculating the RELOAD value. |

Calculating the RELOAD value

The RELOAD value can be any value in the range 0x00000001-0x00FFFFFF. A start value of 0 is possible, but has no effect because the SysTick exception request and COUNTFLAG are activated when counting from 1 to 0.

The RELOAD value is calculated according to its use. For example, to generate a multi-shot timer with a period of N processor clock cycles, use a RELOAD value of N-1. If the SysTick interrupt is required every 100 clock pulses, set RELOAD to 99.

### 4.4.3 SysTick current value register

The SYST_CVR register contains the current value of the SysTick counter. See the register summary in Table 71 on page 213 for its attributes. The bit assignments are

Figure 42. SYST_CVR bit assignments: *[图略]*

| 31 | 24 |  |
| --- | --- | --- |
| Reserved |  | CURRENT |

Table 74. SYST_CVR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:24] | - | Reserved. |
| [23:0] | CURRENT | Reads return the current value of the SysTick counter. A write of any value clears the field to 0, and also clears the SYST CSR _ COUNTFLAG bit to 0. |

### 4.4.4 SysTick calibration value register

The SYST_CALIB register indicates the SysTick calibration properties. See the register summary in Table 71 on page 213 for its attributes. The bit assignments are:

Figure 43. SYST_CALIB bit assignments *[图略]*

| 31 | 30 | 29 | 24 |  |
| --- | --- | --- | --- | --- |
|  |  | Reserved |  | TENMS |

SKEW

NOREF

Table 75. SYST_CALIB bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31] | NOREF | Indicates whether the device provides a reference clock to the processor: 0: Reference clock provided. 1: No reference clock provided. If the device does not provide a reference clock, the SYST CSR.CLKSOURCE bit _ reads-as-one and ignores writes. |
| [30] | SKEW | Indicates whether the TENMS value is exact: 0: TENMS value is exact. 1: TENMS value is inexact, or not given. An inexact TENMS value can affect the suitability of SysTick as a software real time clock. |
| [29:24] | - | Reserved. |
| [23:0] | TENMS | Reload value for 10ms (100Hz) timing, subject to system clock skew errors. If the value reads as zero, the calibration value is not known. |

If the calibration information is not known, calculate the calibration value required from the frequency of the processor clock or external clock.

### 4.4.5 SysTick design hints and tips

The SysTick counter runs on the processor clock. If this clock signal is stopped for Lowpower mode, the SysTick counter stops.

Ensure the software uses aligned word accesses to access the SysTick registers.

The SysTick counter reload and current value are undefined at reset, the correct initialization sequence for the SysTick counter is:

1. Program reload value.

2. Clear current value.

3. Program Control and Status register.

In addition, the CMSIS provides a number of functions for SysTick control, including:

Table 76. CMSIS functions for SysTick control

| CMSIS SysTick control function | Description |
| --- | --- |
| uint32 t _ SysTick Config(uint32 t ticks) _ _ | Creates a periodic SysTick interrupt using the SysTick timer, with a interval defined by the ticks parameter. |

## 4.5 Processor features

The processor features registers provide a software with cache configuration information. The identification space registers are:

Table 77. Identification space summary

| Address | Name | Type | Required privilege | Reset value | Description |
| --- | --- | --- | --- | --- | --- |
| 0xE000ED78 | CLIDR | RO | Privileged | 0x09000003 | Cache level ID register |
| 0xE000ED7C | CTR | RO | Privileged | 0x8303C003 | Cache type register on page 218 |
| 0xE000ED80 | CCSIDR | RO | Privileged | Unknown | Cache size ID register on page 219 |
| 0xE000ED84 | CSSELR | RW | Privileged | Unknown | Cache size selection register on page 220 |

All the registers are only accessible by privileged loads and stores. Unprivileged accesses to these registers result in a BusFault.

### 4.5.1 Cache level ID register

The CLIDR identifies the type of cache, or caches, implemented at each level, and the level of coherency and unification. See the register summary in Table 77 on page 217 for its attributes. The bit assignments are:

Figure 44. CLIDR bit assignments *[图略]*

31 30 29 27 26 24 23 21 20 18 17 15 14 12 11 10 8 6 5 3 2 0

|  | LoU | LoC | LoUIS | CL 7 | CL 6 | CL 5 | CL 4 | CL 3 | CL 2 | CL 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

Reserved

Table 78. CLIDR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:30] | - | SBZ. |
| [29:27] | LoU | Level of Unification. 0b001: Level 2, if either cache is implemented. 0b000:Level 1, if neither instruction nor data cache is implemented. |
| [26:24] | LoC | Level of Coherency. 0b001: Level 2, if either cache is implemented. 0b000: Level 1, if neither instruction nor data cache is implemented. |
| [23:21] | LoUIS | RAZ. |
| [20:18] | CL 7 | 0b000: No cache at CL 7. |
| [17:15] | CL 6 | 0b000: No cache at CL 6. |

Table 78. CLIDR bit assignments (continued)

| Bits | Name | Function |
| --- | --- | --- |
| [14:12] | CL 5 | 0b000: No cache at CL 5. |
| [11:9] | CL 4 | 0b000: No cache at CL 4. |
| [8:6] | CL 3 | 0b000: No cache at CL 3. |
| [5:3] | CL 2 | 0b000: No cache at CL 2. |
| [2] | CL 1 | RAZ: Indicates no unified cache at CL1. |
| [1] | CL 1 | 1: Data cache is implemented. 0: No data cache is implemented. |
| [0] | CL 1 | 1: An instruction cache is implemented. 0: No instruction cache is implemented. |

### 4.5.2 Cache type register

The CTR provides information about the cache architecture. See the register summary in Table 77 on page 217 for its attributes. The bit assignments are:

Figure 45. CTR bit assignments *[图略]*

31 29 20 19 16 15 13 4 3 0

14 24 23 28 27

| 1 | 0 | 0 | 0 | CWG | ERG | DMinLine | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | IminLine |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

Format

Table 79. CTR bit assignments

| Bits | Name | Description |
| --- | --- | --- |
| [31:29] | Format | Register format. 0b100: Armv7 register format. |
| [28] | - | Reserved, RAZ. |
| [27:24] | CWG | Cache Writeback Granule. 0b0011: 8 word granularity for the Cortex®-M7 processor. |
| [23:20] | ERG | Exclusives Reservation Granule. 0b0000: The local monitor within the processor does not hold any physical address. It treats any STREX instruction access as matching the address of the previous LDREX instruction. This means that the implemented exclusive reservation granule is the entire memory address range. |
| [19:16] | DMinLine | Smallest cache line of all the data and unified caches under the core control. 0b0011: 8 words for the Cortex®-M7 processor. |
| [15:14] | - | All bits RAO. |

Table 79. CTR bit assignments (continued)

*[图略：该图形区域未转录]*

### 4.5.3 Cache size ID register

|  |  |  |  | NumSet |  | Assoc | LineSize |
| --- | --- | --- | --- | --- | --- | --- | --- |

Table 80. CCSIDR bit assignments

| Bits | Name | Function(1) |
| --- | --- | --- |
| [31] | WT | Indicates support available for Write-Through: 1: Write-Through support available. |
| [30] | WB | Indicates support available for Write-Back: 1: Write-Back support available. |
| [29] | RA | Indicates support available for read allocation: 1: Read allocation support available. |
| [28] | WA | Indicates support available for write allocation: 1: Write allocation support available. |
| [27:13] | NumSets | Indicates the number of sets as: (number of sets) - 1. |
| [12:3] | Associativity | Indicates the number of ways as: (number of ways) - 1. |
| [2:0] | LineSize | Indicates the number of words in each cache line. |

1. See Table 81 on page 220 for valid bit field encodings.

The LineSize field is encoded as 2 less than log(2) of the number of words in the cache line. For example, a value of 0x0 indicates there are four words in a cache line, that is the minimum size for the cache. A value of 0x1 indicates there are eight words in a cache line.

Table 81 shows the individual bit field and complete register encodings for the CCSIDR. Use this to determine the cache size for the L1 data or instruction cache selected by the Cache Size Selection Register (CSSELR). See Cache size selection register.

Table 81. CCSIDR encodings

| CSSELR | Cache | Size | Complete register encoding | Register bit field encoding |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  | WT | WB | RA | WA | NumSets | Assoc iativit y | LineSize |
| 0x0 | Data cache | 4 Kbytes | 0xF003E019 | 1 | 1 | 1 | 1 | 0x001F | 0x3 | 0x1 |
|  |  | 8 Kbytes | 0xF007E019 |  |  |  |  | 0x003F |  |  |
|  |  | 16 Kbytes | 0xF00FE019 |  |  |  |  | 0x007F |  |  |
|  |  | 32 Kbytes | 0xF01FE019 |  |  |  |  | 0x00FF |  |  |
|  |  | 64 Kbytes | 0xF03FE019 |  |  |  |  | 0x01FF |  |  |
| 0x1 | Instruction cache | 4 Kbytes | 0xF007E009 | 1 | 1 | 1 | 1 | 0x003F | 0x1 | 0x1 |
|  |  | 8 Kbytes | 0xF00FE009 |  |  |  |  | 0x007F |  |  |
|  |  | 16 Kbytes | 0xF01FE009 |  |  |  |  | 0x00FF |  |  |
|  |  | 32 Kbytes | 0xF03FE009 |  |  |  |  | 0x01FF |  |  |
|  |  | 64 Kbytes | 0xF07FE009 |  |  |  |  | 0x03FF |  |  |

### 4.5.4 Cache size selection register

The CSSELR selects the cache whose configuration is currently visible in the CCSIDR. See the register summary in Table 77 on page 217 for its attributes The bit assignments are:

Figure 47. CSSELR bit assignments *[图略]*

31 3 1 0

4

| Reserved | Level |  |
| --- | --- | --- |

InD

Table 82. CSSELR bit assignments

| Bit | Name | Description |
| --- | --- | --- |
| [31:4] | - | RESERVED |
| [3:1] | Level | Identifies the cache level selected. 0b000: Level 1 cache. This field is read only, writes are ignored. |
| [0] | InD | Enables selection of instruction or data cache: 0: Data cache. 1: Instruction cache. |

## 4.6 Memory protection unit

The Memory Protection Unit (MPU) divides the memory map into a number of regions, and defines the location, size, access permissions, and memory attributes of each region. It supports:

• Independent attribute settings for each region.

• Overlapping regions.

• Export of memory attributes to the system.

The memory attributes affect the behavior of memory accesses to the region. The Cortex®- M7 MPU defines:

• 8 or 16 separate memory regions, 0-7 or 0-15.

• A background region.

When memory regions overlap, a memory access is affected by the attributes of the region with the highest number. For example, the attributes for region 7 take precedence over the attributes of any region that overlaps region 7.

The background region has the same memory access attributes as the default memory map, but is accessible from privileged software only.

The Cortex®-M7 MPU memory map is unified. This means instruction accesses and data accesses have same region settings.

If a program accesses a memory location that is prohibited by the MPU, the processor generates a MemManage fault. This causes a fault exception, and might cause termination of the process in an OS environment. In an OS environment, the kernel can update the MPU region setting dynamically based on the process to be executed. Typically, an embedded OS uses the MPU for memory protection.

The configuration of MPU regions is based on memory types, see Memory regions, types and attributes on page 33.

Table 83 shows the possible MPU region attributes. These include Shareability and cache behavior attributes that are generally only relevant when the processor is configured with caches.

Table 83. Memory attributes summary

| Memory type | Shareability | Other attributes | Description |
| --- | --- | --- | --- |
| Strongly- ordered | - | - | All accesses to Strongly-ordered memory occur in program order. All Strongly-ordered regions are assumed to be shared. |
| Device | Shared | - | Memory-mapped peripherals that several processors share. |
| - | Non-shared | - | Memory-mapped peripherals that only a single processor uses. |

Table 83. Memory attributes summary (continued)

| Memory type | Shareability | Other attributes | Description |
| --- | --- | --- | --- |
| Normal | Shared | Non-cacheable Write- through Cacheable Write-back Cacheable | Normal memory that is shared between several processors. |
| - | Non-shared | Non-cacheable Write- through Cacheable Write-back Cacheable | Normal memory that only a single processor uses. |

Use the MPU registers to define the MPU regions and their attributes. The MPU registers are:

Table 84. MPU registers summary

| Address | Name | Type | Required privilege | Reset value | Description |
| --- | --- | --- | --- | --- | --- |
| 0xE000ED90 | MPU TYPE _ | RO | Privileged | 0x00000800 | MPU type register on page 223 |
| 0xE000ED94 | MPU CTRL _ | RW | Privileged | 0x00000000 | MPU control register on page 223 |
| 0xE000ED98 | MPU RNR _ | RW | Privileged | Unknown | MPU region number register on page 225 |
| 0xE000ED9C | MPU RBAR _ | RW | Privileged | Unknown | MPU region base address register on page 225 |
| 0xE000EDA0 | MPU RASR _ | RW | Privileged | -(1) | MPU region attribute and size register on page 226 |
| 0xE000EDA4 | MPU RBAR A1 _ _ | RW | Privileged | Unknown | Alias of RBAR, see MPU region base address register on page 225 |
| 0xE000EDA8 | MPU RASR A1 _ _ | RW | Privileged | -(1) | Alias of RASR, see MPU region attribute and size register on page 226 |
| 0xE000EDAC | MPU RBAR A2 _ _ | RW | Privileged | Unknown | Alias of RBAR, see MPU region base address register on page 225 |
| 0xE000EDB0 | MPU RASR A2 _ _ | RW | Privileged | -(1) | Alias of RASR, see MPU region attribute and size register on page 226 |
| 0xE000EDB4 | MPU RBAR A3 _ _ | RW | Privileged | Unknown | Alias of RBAR, see MPU region base address register on page 225 |
| 0xE000EDB8 | MPU RASR A3 _ _ | RW | Privileged | -(1) | Alias of RASR, see MPU region attribute and size register on page 226 |

1. Unknown apart from the ENABLE field, which is reset to 0.

### 4.6.1 MPU type register

The MPU_TYPE register indicates whether the MPU is present, and if so, how many regions it supports. If the MPU is not present the MPU_TYPE register is RAZ. See the register summary in Table 84 for its attributes. The bit assignments are:

Figure 48. TYPE bit assignments *[图略]*

31 24 23 16 15 8 7 1 0

| Reserved | IREGION | DREGION | Reserved |  |
| --- | --- | --- | --- | --- |

SEPARATE

Table 85. TYPE bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:24] | - | Reserved. |
| [23:16] | IREGION | Indicates the number of supported MPU instruction regions. Always contains 0x00. The MPU memory map is unified and is described by the DREGION field. |
| [15:8] | DREGION | Indicates the number of supported MPU data regions: 0x08: 8 MPU regions. 0x10: 16 MPU regions. |
| [7:1] | - | Reserved. |
| [0] | SEPARATE | Indicates support for unified or separate instruction and date memory maps: 0: Unified. |

### 4.6.2 MPU control register

The MPU_CTRL register:

• Enables the MPU.

• Enables the default memory map background region.

• Enables use of the MPU when in the hard fault, Non Maskable Interrupt (NMI), and FAULTMASK escalated handlers.

See the register summary in Table 84 on page 222 for the MPU_CTRL attributes. The bit assignments are:

Figure 49. MPU_CTRL bit assignments *[图略]*

31 1 0

3

2

| Reserved |  |  |  |
| --- | --- | --- | --- |

PRIVDEFENA

HFNMIENA

ENABLE

Table 86. MPU_CTRL bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:3] | - | Reserved. |
| [2] | PRIVDEFENA | Enables privileged software access to the default memory map: 0: If the MPU is enabled, disables use of the default memory map. Any memory access to a location not covered by any enabled region causes a fault. 1: If the MPU is enabled, enables use of the default memory map as a background region for privileged software accesses. When enabled, the background region acts as if it is region number -1. Any region that is defined and enabled has priority over this default map. If the MPU is disabled, the processor ignores this bit. |
| [1] | HFNMIENA | Enables the operation of MPU during hard fault, NMI, and FAULTMASK handlers. When the MPU is enabled: 0: MPU is disabled during hard fault, NMI, and FAULTMASK handlers, regardless of the value of the ENABLE bit. 1: The MPU is enabled during hard fault, NMI, and FAULTMASK handlers. When the MPU is disabled, if this bit is set to 1 the behavior is Unpredictable. |
| [0] | ENABLE | Enables the MPU: 0: MPU disabled. 1: MPU enabled. |

When ENABLE and PRIVDEFENA are both set to 1:

• For privileged accesses, the default memory map is as described in Cortex®-M7 configurations on page 30. Any access by privileged software that does not address an enabled memory region behaves as defined by the default memory map.

• Any access by unprivileged software that does not address an enabled memory region causes a MemManage fault.

XN and Strongly-ordered rules always apply to the System Control Space regardless of the value of the ENABLE bit.

When the ENABLE bit is set to 1, at least one region of the memory map must be enabled for the system to function unless the PRIVDEFENA bit is set to 1. If the PRIVDEFENA bit is set to 1 and no regions are enabled, then only privileged software can operate.

When the ENABLE bit is set to 0, the system uses the default memory map. This has the same memory attributes as if the MPU is not implemented, see Table 77 on page 217. The default memory map applies to accesses from both privileged and unprivileged software.

When the MPU is enabled, accesses to the System Control Space and vector table are always permitted. Other areas are accessible based on regions and whether PRIVDEFENA is set to 1.

Unless HFNMIENA is set to 1, the MPU is not enabled when the processor is executing the handler for an exception with priority –1 or –2. These priorities are only possible when handling a hard fault or NMI exception, or when FAULTMASK is enabled. Setting the HFNMIENA bit to 1 enables the MPU when operating with these two priorities.

### 4.6.3 MPU region number register

The MPU_RNR selects which memory region is referenced by the MPU_RBAR and MPU_RASR registers. See the register summary in Table 77 on page 217 for its attributes. The bit assignments are:

Figure 50. MPU_RNR bit assignments *[图略]*

31 8 7 0

| Reserved | REGION |
| --- | --- |

Table 87. MPU_RNR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:8] | - | Reserved. |
| [7:0] | REGION | Indicates the MPU region referenced by the MPU RBAR and MPU RASR _ _ registers. The MPU supports 8 or 16 memory regions, so the permitted values of this field are 0-7 or 0-15. |

Normally, the user writes the required region number to this register before accessing the MPU_RBAR or MPU_RASR. However the region number can be changed by writing to the MPU RBAR with the VALID bit set to 1, see MPU region base address register. This write updates the value of the REGION field.

### 4.6.4 MPU region base address register

The MPU_RBAR defines the base address of the MPU region selected by the MPU_RNR, and can update the value of the MPU_RNR. See the register summary in Table 84 on page 222 for its attributes.

Write MPU_RBAR with the VALID bit set to 1 to change the current region number and update the MPU_RNR. See the register summary in Table 84 on page 222 for its attributes. The bit assignments are

Figure 51. MPU_RBAR bit assignments: *[图略]*

31 N N-1 5 4 3 0

| ADDR | Reserved |  | REGION |
| --- | --- | --- | --- |

VALID

If the region size is 32B, the ADDR field is bits [31:5] and there is no Reserved field

Table 88. MPU_RBAR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:N] | ADDR | Region base address field. The value of N depends on the region size. For more information see The ADDR field. |
| [(N-1):5] | - | Reserved. |
| [4] | VALID | MPU Region Number valid bit: Write: 0: MPU RNR not changed, and the processor: _ Updates the base address for the region specified in the MPU RNR _ Ignores the value of the REGION field 1: The processor: Updates the value of the MPU RNR to the value of the REGION field _ Updates the base address for the region specified in the REGION field. Always reads as zero. |
| [3:0] | REGION | MPU region field: For the behavior on writes, see the description of the VALID field. On reads, returns the current region number, as specified by the RNR. |

The ADDR field

The ADDR field is bits[31:N] of the MPU_RBAR. The region size, as specified by the SIZE field in the MPU_RASR, defines the value of N:

N = Log2(Region size in bytes),

If the region size is configured to 4 Gbytes, in the MPU_RASR, there is no valid ADDR field. In this case, the region occupies the complete memory map, and the base address is 0x00000000.

The base address is aligned to the size of the region. For example, a 64KB region must be aligned on a multiple of 64KB, for example, at 0x00010000 or 0x00020000.

### 4.6.5 MPU region attribute and size register

The MPU_RASR defines the region size and memory attributes of the MPU region specified by the MPU_RNR, and enables that region and any subregions. See the register summary in Table 84 on page 222 for its attributes.

MPU_RASR is accessible using word accesses:

• The most significant halfword holds the region attributes.

• The least significant halfword holds the region size and the region and subregion enable bits.

The bit assignments are:

Figure 52. MPU_RASR bit assignments *[图略]*

31 29 28 27 26 24 23 22 21 19 18 17 16 15 8 7 6 5 1 0

|  |  |  | AP |  | TEX | S | C | B | SRD |  | SIZE |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

Reserved

Reserved

Reserved

XN

ENABLE

Reserved

Table 89. MPU_RASR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:29] | - | Reserved. |
| [28] | XN | Instruction access disable bit: 0: Instruction fetches enabled. 1: Instruction fetches disabled. |
| [27] | - | Reserved. |
| [26:24] | AP | Access permission field, see Table 93 on page 229. |
| [23:22] | - | Reserved. |
| [21:19, 17, 16] | TEX, C, B | Memory access attributes, see Table 91 on page 228. |
| [18] | S | Shareable bit, see Table 91 on page 228. |
| [15:8] | SRD | Subregion disable bits. For each bit in this field: 0: Corresponding sub-region is enabled. 1: Corresponding sub-region is disabled. See Subregions on page 231 for more information. Region sizes of 128 bytes and less do not support subregions. When writing the attributes for such a region, write the SRD field as 0x00. |
| [7:6] | - | Reserved. |
| [5:1] | SIZE | Specifies the size of the MPU protection region. The minimum permitted value is 4 (0b00100), see SIZE field values for more information. |
| [0] | ENABLE | Region enable bit. |

For information about access permission, see MPU access permission attributes on page 228.

SIZE field values

The SIZE field defines the size of the MPU memory region specified by the RNR. as follows:

(Region size in bytes) = 2(SIZE+1)

The smallest permitted region size is 32B, corresponding to a SIZE value of 4. Table 90 gives example SIZE values, with the corresponding region size and value of N in the MPU_RBAR.

Table 90. Example SIZE field values

| SIZE value | Region size | Value of N(1) | Note |
| --- | --- | --- | --- |
| 0b00100 (4) | 32 Bytes | 5 | Minimum permitted size |
| 0b01001 (9) | 1 Kbyte | 10 | - |
| 0b10011 (19) | 1 Mbyte | 20 | - |
| 0b11101 (29) | 1 Gbyte | 30 | - |
| 0b11111 (31) | 4 Gbytes | 32 | Maximum possible size |

1. In the MPU_RBAR, see MPU region base address register on page 225.

### 4.6.6 MPU access permission attributes

This section describes the MPU access permission attributes. The access permission bits, TEX, C, B, S, AP, and XN, of the RASR, control access to the corresponding memory region. If an access is made to an area of memory without the required permissions, then the MPU generates a permission fault. Table 91 shows encodings for the TEX, C, B, and S access permission bits.

Table 91. TEX, C, B, and S encoding

| TEX | C | B | S | Memory type | Shareability | Other attributes |
| --- | --- | --- | --- | --- | --- | --- |
| 0b000 | 0 | 0 | x(1) | Strongly- ordered | Shareable | - |
|  |  | 1 | x(1) | Device | Shareable | - |
|  | 1 | 0 | 0 | Normal | Not shareable | Outer and inner write-through. No write allocate. |
|  |  |  | 1 |  | Shareable |  |
|  |  | 1 | 0 | Normal | Not shareable | Outer and inner write-back. No write allocate. |
|  |  |  | 1 |  | Shareable |  |
| 0b001 | 0 | 0 | 0 | Normal | Not shareable | Outer and inner noncacheable. |
|  |  |  | 1 |  | Shareable |  |
|  |  | 1 | x(1) | Reserved encoding |  | - |
|  | 1 | 0 | x(1) | Implementation defined attributes. |  | - |
|  |  | 1 | 0 | Normal | Not shareable | Outer and inner write-back. Write and read allocate. |
|  |  |  | 1 |  | Shareable |  |
| 0b010 | 0 | 0 | x(1) | Device | Not shareable | Nonshared Device. |
|  |  | 1 | x(1) | Reserved encoding |  | - |
|  | 1 | x(1) | x(1) | Reserved encoding |  | - |

Table 91. TEX, C, B, and S encoding (continued)

| TEX | C | B | S | Memory type | Shareability | Other attributes |
| --- | --- | --- | --- | --- | --- | --- |
| 0b1BB | A | A | 0 | Normal | Not shareable | Cached memory, BB = outer policy, AA = inner policy. See Table 92 on page 229 for the encoding of the AA and BB bits. |
|  |  |  | 1 |  | Shareable |  |

1. The MPU ignores the value of this bit.

Table 92 shows the cache policy for memory attribute encodings with a TEX value is in the range 4-7.

Table 92. Cache policy for memory attribute encoding

| Encoding, AA or BB | Corresponding cache policy |
| --- | --- |
| 00 | Non-cacheable |
| 01 | Write back, write and read allocate |
| 10 | Write through, no write allocate |
| 11 | Write back, no write allocate |

Table 93 shows the AP encodings that define the access permissions for privileged and unprivileged software.

Table 93. AP encoding

| AP[2:0] | Privileged permissions | Unprivileged permissions | Description |
| --- | --- | --- | --- |
| 000 | No access | No access | All accesses generate a permission fault |
| 001 | RW | No access | Access from privileged software only |
| 010 | RW | RO | Writes by unprivileged software generate a permission fault |
| 011 | RW | RW | Full access |
| 100 | Unpredictable | Unpredictable | Reserved |
| 101 | RO | No access | Reads by privileged software only |
| 110 | RO | RO | Read only, by privileged or unprivileged software |
| 111 | RO | RO | Read only, by privileged or unprivileged software |

### 4.6.7 MPU mismatch

When an access violates the MPU permissions, the processor generates a MemManage fault, see Exceptions and interrupts on page 28. The MMFSR indicates the cause of the fault. See MemManage fault status register on page 206 for more information.

### 4.6.8 Updating an MPU region

To update the attributes for an MPU region, update the MPU_RNR, MPU_RBAR and MPU_RASR registers. It is possible to program each register separately, or use a multipleword write to program all of these registers. The MPU_RBAR and MPU_RASR aliases can be used to program up to four regions simultaneously using an STM instruction.

Updating an MPU region using separate words

Simple code to configure one region:

; R1 = region number ; R2 = size/enable ; R3 = attributes ; R4 = address LDR R0,=MPU_RNR ; 0xE000ED98, MPU region number register STR R1, [R0, #0x0] ; Region Number STR R4, [R0, #0x4] ; Region Base Address STRH R2, [R0, #0x8] ; Region Size and Enable STRH R3, [R0, #0xA] ; Region Attribute

Disable a region before writing new region settings to the MPU if the region being changed, has been previously enabled. For example:

; R1 = region number ; R2 = size/enable ; R3 = attributes ; R4 = address LDR R0,=MPU_RNR ; 0xE000ED98, MPU region number register STR R1, [R0, #0x0] ; Region Number BIC R2, R2, #1 ; Disable STRH R2, [R0, #0x8] ; Region Size and Enable STR R4, [R0, #0x4] ; Region Base Address STRH R3, [R0, #0xA] ; Region Attribute ORR R2, #1 ; Enable STRH R2, [R0, #0x8] ; Region Size and Enable

The software must use memory barrier instructions:

• Before MPU setup if there might be outstanding memory transfers, such as buffered writes, that might be affected by the change in MPU settings.

• After MPU setup if it includes memory transfers that must use the new MPU settings.

The software does not require any memory barrier instructions during MPU setup, because it accesses the MPU through the PPB, which is a Strongly-ordered memory region.

For example, if it is required that all of the memory access behavior to take effect immediately after the programming sequence, use a DSB instruction and an ISB instruction. A DSB is required after changing MPU settings, such as at the end of context switch. An ISB is required if the code that programs the MPU region or regions is entered using a branch or call. If the programming sequence is entered by taking an exception and the programming sequence is exited by using a return from exception then an ISB instruction is not required.

Updating an MPU region using multi-word writes

The user can program directly using multi-word writes, depending on how the information is divided. Consider the following reprogramming:

; R1 = region number ; R2 = address ; R3 = size, attributes in one LDR R0, =MPU_RNR ; 0xE000ED98, MPU region number register STR R1, [R0, #0x0] ; Region Number STR R2, [R0, #0x4] ; Region Base Address STR R3, [R0, #0x8] ; Region Attribute, Size and Enable

Use an STM instruction to optimize this:

; R1 = region number ; R2 = address ; R3 = size, attributes in one LDR R0, =MPU_RNR ; 0xE000ED98, MPU region number register STM R0, {R1-R3} ; Region Number, address, attribute, size and enable

The user can do this in two words for pre-packed information. This means that the MPU_RBAR contains the required region number and had the VALID bit set to 1, see MPU region base address register on page 225. Use this when the data is statically packed, for example in a boot loader:

; R1 = address and region number in one ; R2 = size and attributes in one LDR R0, =MPU_RBAR ; 0xE000ED9C, MPU Region Base register. STR R1, [R0, #0x0] ; Region base address and region number combined ; with VALID (bit 4) set to 1. STR R2, [R0, #0x4] ; Region Attribute, Size and Enable.

Subregions

Regions of 256 bytes or more are divided into eight equal-sized subregions. Set the corresponding bit in the SRD field of the MPU_RASR to disable a subregion, see MPU region attribute and size register on page 226. The least significant bit of SRD controls the first subregion, and the most significant bit controls the last subregion. Disabling a subregion means another region overlapping the disabled range matches instead. If no other enabled region overlaps the disabled subregion, and the access is unprivileged or the background region is disabled, the MPU issues a fault.

Regions of 32, 64, and 128 bytes do not support subregions, With regions of these sizes, The user must set the SRD field to 0x00, otherwise the MPU behavior is Unpredictable.

Example of SRD use

Two regions with the same base address overlap. Region one is 128 KB, and region two is 512 KB. To ensure the attributes from region one apply to the first 128 KB region, set the SRD field for region two to 0b00000011 to disable the first two subregions, as the figure shows.

Figure 53. Example of disabling subregion *[图略]*

Offset from base address

Region 2, with

subregions

512KB

|  | Disabled subregion |  |
| --- | --- | --- |
|  | Disabled subregion |  |

448KB

384KB

320KB

256KB

192KB

Region 1

128KB

64KB

Base address of both regions

0

### 4.6.9 MPU design hints and tips

To avoid an unexpected behavior, disable the interrupts before updating the attributes of a region that the interrupt handlers might access.

The processor does not support unaligned accesses to MPU registers.

The MPU registers support aligned word accesses only. The byte and halfword accesses are unpredictable.

When setting up the MPU, and if the MPU has previously been programmed, disable the unused regions to prevent any previous region settings from affecting the new MPU setup.

## 4.7 Floating-point unit

The Cortex®-M7 Floating-Point Unit (FPU) implements the FPv5 floating-point extensions.

The FPU fully supports single-precision and double-precision add, subtract, multiply, divide, multiply and accumulate, and square root operations. It also provides conversions between fixed-point and floating-point data formats, and floating-point constant instructions.

The FPU provides floating-point computation functionality that is compliant with the ANSI/IEEE Std 754-2008, IEEE Standard for Binary Floating-Point Arithmetic, referred to as the IEEE 754 standard.

The silicon vendor should also include the following text when implementations support single-precision FPU only. The FPU contains 32 single-precision extension registers, which can be also accessed as 16 doubleword registers for load, store, and move operations.

Table 94 shows the floating-point system registers in the Cortex®-M7 processor with FPU.

Table 94. Cortex®-M7 floating-point system registers

| Address | Name | Type | Required privilege | Reset | Description |
| --- | --- | --- | --- | --- | --- |
| 0xE000ED88 | CPACR | RW | Privileged | 0x00000000 | Coprocessor access control register on page 233 |
| 0xE000EF34 | FPCCR | RW | Privileged | 0xC0000000 | Floating-point context control register on page 234 |
| 0xE000EF38 | FPCAR | RW | Privileged | - | Floating-point context address register on page 236 |
| - | FPSCR (1) | RW | Unprivileged | - | Floating-point status control register on page 236 |
| 0xE000EF3C | FPDSC R | RW | Privileged | 0x00000000 | Floating-point default status control register on page 237 |

1. The FPSCR register is not memory-mapped, it can bee accessed using the VMSR and VMRS instructions, see VMRS on page 165 and VMSR on page 166. the software can only access the FPSCR when the FPU is enabled, see Enabling the FPU on page 238.

The following sections describe the floating-point system registers whose implementation is specific to this processor.

### 4.7.1 Coprocessor access control register

The CPACR register specifies the access privileges for coprocessors. See the register summary in Table 94 on page 233 for its attributes. The bit assignments are:

Figure 54. CPACR bit assignments *[图略]*

31 24 23 22 21 20 19 0

| Reserved | CP11 | CP10 | Reserved |
| --- | --- | --- | --- |

Table 95. CPACR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:24] | - | Reserved. Read as Zero, Write Ignore. |
| [2n+1:2n] for n values10 and 11 | CPn | Access privileges for coprocessor n. The possible values of each field are: 0b00: Access denied. Any attempted access generates a NOCP UsageFault. 0b01: Privileged access only. An unprivileged access generates a NOCP fault. 0b10: Reserved. The result of any access is Unpredictable. 0b11: Full access. |
| [19:0] | - | Reserved. Read as Zero, Write Ignore. |

### 4.7.2 Floating-point context control register

The FPCCR register sets or returns FPU control data. See the register summary in Table 94 on page 233 for its attributes. The bit assignments are:

Figure 55. FPCCR bit assignments *[图略]*

31 2 1 0

30 6 5 4 7 8 9

29

3

|  |  | Reserved |  |  |  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

LSPEN

MONRDY

ASPEN

Reserved

BFRDY

MMRDY

HFRDY

THREAD

Reserved

USER

LSPACT

Table 96. FPCCR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31] | ASPEN | Enables CONTROL.FPCA setting on execution of a floating-point instruction. This results in automatic hardware state preservation and restoration, for floating-point context, on exception entry and exit. 0: Disable CONTROL.FPCA setting on execution of a floating-point instruction. 1: Enable CONTROL.FPCA setting on execution of a floating-point instruction. |
| [30] | LSPEN | 0: Disable automatic lazy state preservation for floating-point context. 1: Enable automatic lazy state preservation for floating-point context. |
| [29:9] | - | Reserved. |

Table 96. FPCCR bit assignments (continued)

| Bits | Name | Function |
| --- | --- | --- |
| [8] | MONRDY | 0: DebugMonitor is disabled or priority did not permit setting MON PEND _ when the floating-point stack frame was allocated. 1: DebugMonitor is enabled and priority permits setting MON PEND when _ the floating-point stack frame was allocated. |
| [7] | - | Reserved. |
| [6] | BFRDY | 0: BusFault is disabled or priority did not permit setting the BusFault handler to the pending state when the floating-point stack frame was allocated. 1: BusFault is enabled and priority permitted setting the BusFault handler to the pending state when the floating-point stack frame was allocated. |
| [5] | MMRDY | 0: MemManage is disabled or priority did not permit setting the MemManage handler to the pending state when the floating-point stack frame was allocated. 1: MemManage is enabled and priority permitted setting the MemManage handler to the pending state when the floating-point stack frame was allocated. |
| [4] | HFRDY | 0: Priority did not permit setting the HardFault handler to the pending state when the floating-point stack frame was allocated. 1: Priority permitted setting the HardFault handler to the pending state when the floating-point stack frame was allocated. |
| [3] | THREAD | 0: Mode was not Thread Mode when the floating-point stack frame was allocated. 1: Mode was Thread Mode when the floating-point stack frame was allocated. |
| [2] | - | Reserved. |
| [1] | USER | 0: Privilege level was not user when the floating-point stack frame was allocated. 1: Privilege level was user when the floating-point stack frame was allocated. |
| [0] | LSPACT | 0: Lazy state preservation is not active. 1: Lazy state preservation is active. Floating-point stack frame has been allocated but saving state to it has been deferred. |

### 4.7.3 Floating-point context address register

The FPCAR register holds the location of the unpopulated floating-point register space allocated on an exception stack frame. See the register summary in Table 94 on page 233 for its attributes. The bit assignments are:

Figure 56. FPCAR bit assignments *[图略]*

31 2 0

3

|  | ADDRESS |  |
| --- | --- | --- |

Reserved

Table 97. FPCAR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:3] | ADDRESS | The location of the unpopulated floating-point register space allocated on an exception stack frame. |
| [2:0] | - | Reserved. Read as Zero, Writes Ignored. |

### 4.7.4 Floating-point status control register

The FPSCR register provides all necessary User level control of the floating-point system. The bit assignments are:

Figure 57. FPSCR bit assignments *[图略]*

31 30 29 28 27 26 25 24 23 22 21 8 7 6 5 4 3 2 1 0

| N | Z | C | V |  |  |  |  |  | Reserved |  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

Reserved

RMode IOC

IDC

AHP

FZ

Reserved

DZC

DN

IXC

OFC

UFC

Table 98. FPSCR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31] | N | Condition code flags. Floating-point comparison operations update these flags. N: Negative condition code flag. Z: Zero condition code flag. C: Carry condition code flag. V: Overflow condition code flag. |
| [30] | Z |  |
| [29] | C |  |
| [28] | V |  |
| [27] | - | Reserved. |
| [26] | AHP | Alternative half-precision control bit: 0: IEEE half-precision format selected. 1: Alternative half-precision format selected. |

Table 98. FPSCR bit assignments (continued)

| Bits | Name | Function |
| --- | --- | --- |
| [25] | DN | Default NaN mode control bit: 0: NaN operands propagate through to the output of a floating-point operation. 1: Any operation involving one or more NaNs returns the Default NaN. |
| [24] | FZ | Flush-to-zero mode control bit: 0: Flush-to-zero mode disabled. Behavior of the floating-point system is fully compliant with the IEEE 754 standard. 1: Flush-to-zero mode enabled. |
| [23:22] | RMode | Rounding Mode control field. The encoding of this field is: 0b00: Round to Nearest (RN) mode 0b01: Round towards Plus Infinity (RP) mode 0b10: Round towards Minus Infinity (RM) mode 0b11: Round towards Zero (RZ) mode. The specified rounding mode is used by almost all floating-point instructions. |
| [21:8] | - | Reserved. |
| [7] | IDC | Input Denormal cumulative exception bit, see bits [4:0]. |
| [6:5] | - | Reserved. |
| [4] | IXC | Cumulative exception bits for floating-point exceptions, see also bit [7]. Each of these bits is set to 1 to indicate that the corresponding exception has occurred since 0 was last written to it. IDC, bit[7]: Input Denormal cumulative exception bit. IXC: Inexact cumulative exception bit. UFC: Underflow cumulative exception bit. OFC: Overflow cumulative exception bit. DZC: Division by Zero cumulative exception bit. IOC: Invalid Operation cumulative exception bit. |
| [3] | UFC |  |
| [2] | OFC |  |
| [1] | DZC |  |
| [0] | IOC |  |

### 4.7.5 Floating-point default status control register

The FPDSCR register holds the default values for the floating-point status control data. See the register summary in Table 94 on page 233 for its attributes. The bit assignments are:

Figure 58. FPDSCR bit assignments *[图略]*

31 27 26 25 24 23 22 21 0

| Reserved |  |  | 0 | 0 | 0 |  | 0 | 0 |  | Reserved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | AHP |  |  |  |  |  |  |  | RMode |  |
|  |  | DN |  |  |  |  |  |  | FZ |  |

Table 99. FPDSCR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:27] | - | Reserved |
| [26] | AHP | Default value for FPSCR.AHP |

Table 99. FPDSCR bit assignments (continued)

| Bits | Name | Function |
| --- | --- | --- |
| [25] | DN | Default value for FPSCR.DN |
| [24] | FZ | Default value for FPSCR.FZ |
| [23:22] | RMode | Default value for FPSCR.RMode |
| [21:0] | - | Reserved |

### 4.7.6 Enabling the FPU

The FPU is disabled from reset. The user must enable it before using any floating-point instructions. Example 4-1: Enabling the FPU shows an example code sequence for enabling the FPU in privileged mode. The processor must be in privileged mode to read from and write to the CPACR.

Example 4-1: Enabling the FPU

CPACR EQU 0xE000ED88 LDR R0, =CPACR ; Read CPACR LDR r1, [R0] ; Set bits 20-23 to enable CP10 and CP11 ; coprocessors ORR R1, R1, #(0xF << 20) STR     R1, [R0] ; Write back the modified value to the CPACR DSB

ISB ; Reset pipeline now the FPU is enabled.

### 4.7.7 Enabling and clearing FPU exception interrupts

The FPU exception flags are generating an interrupt through the interrupt controller. The FPU interrupt is globally controlled through the interrupt controller.

There is no individual mask and the enable/disable of the FPU interrupts is done at interrupt controller level. As it occurs very frequently, the IXC exception flag is not connected to the interrupt controller, and cannot generate an interrupt. If needed, it must be managed by polling.

Clearing the FPU exception flags depends on the FPU context save/restore configuration:

• No floating-point register saving: when Floating-point context control register (FPCCR) Bit 30 LSPEN=0 and Bit 31 ASPEN=0. You must clear interrupt source in Floating-point Status and Control Register (FPSCR). Example:

register uint32_t fpscr_val = 0; fpscr_val  = __get_FPSCR(); { check exception flags } fpscr_val &= (uint32_t)~0x8F; // Clear all exception flags __set_FPSCR(fpscr_val); • Lazy save/restore: when Floating-point context control register (FPCCR) Bit 30 LSPEN=1 and Bit 31 ASPEN=X. In the case of lazy floating-point context save/restore, a dummy read access should be made to Floating-point Status and Control Register (FPSCR) to force state preservation and FPSCR clear. Then handle FPSCR in the stack. Example:

register uint32_t fpscr_val = 0; register uint32_t reg_val = 0; reg_val =  __get_FPSCR();        //dummy access fpscr_val=*(__IO uint32_t*)(FPU->FPCAR +0x40); { check exception flags } fpscr_val &= (uint32_t)~0x8F ;   // Clear all exception flags *(__IO uint32_t*)(FPU->FPCAR +0x40)=fpscr_val; __DMB() ; • Automatic floating-point registers save/restore: when Floating-point context control register (FPCCR) Bit 30 LSPEN=0 and Bit 31 ASPEN=1. In the case of automatic floating-point context save/restore, a read access should be made to Floating-point Status and Control Register (FPSCR) to force clear. Then handle FPSCR in the stack. Example:

// FPU Exception handler void FPU_ExceptionHandler(uint32_t lr, uint32_t sp) { register uint32_t fpscr_val;

if(lr == 0xFFFFFFE9) { sp = sp + 0x60; } else if(lr == 0xFFFFFFED)

{ sp = __get_PSP() + 0x60 ; } fpscr_val = *(uint32_t*)sp; { check exception flags } fpscr_val &= (uint32_t)~0x8F ;   // Clear all exception flags *(uint32_t*)sp = fpscr_val; __DMB() ; } // FPU IRQ Handler void __asm FPU_IRQHandler(void) { IMPORT  FPU_ExceptionHandler MOV R0, LR // move LR to R0 MOV R1, SP // Save SP to R1 to avoid any modification to // the stack pointer from FPU_ExceptionHandler VMRS R2, FPSCR // dummy read access, to force clear B FPU_ExceptionHandler BX LR }

## 4.8 Cache maintenance operations

The cache maintenance operations are only accessible by privileged loads and stores. Unprivileged accesses to these registers always generate a BusFault.

Table 100. Cache maintenance space register summary

| Address | Name | Type | Required privilege | Reset value | Description |
| --- | --- | --- | --- | --- | --- |
| 0xE000EF50 | ICIALLU | WO | Privileged | Unknown | Instruction cache invalidate all to the Point of Unification (PoU)(1) |
| 0xE000EF54 | - | - | - | - | Reserved |
| 0xE000EF58 | ICIMVAU | WO | Privileged | Unknown | Instruction cache invalidate by address to the PoU(1) |
| 0xE000EF5C | DCIMVAC | WO | Privileged | Unknown | Data cache invalidate by address to the Point of Coherency (PoC)(2) |
| 0xE000EF60 | DCISW | WO | Privileged | Unknown | Data cache invalidate by set/way |
| 0xE000EF64 | DCCMVAU | WO | Privileged | Unknown | Data cache by address to the PoU(1) |
| 0xE000EF68 | DCCMVAC | WO | Privileged | Unknown | Data cache clean by address to the PoC(2) |
| 0xE000EF6C | DCCSW | WO | Privileged | Unknown | Data cache clean by set/way |
| 0xE000EF70 | DCCIMVAC | WO | Privileged | Unknown | Data cache clean and invalidate by address to the PoC(2) |
| 0xE000EF74 | DCCISW | WO | Privileged | Unknown | Data cache clean and invalidate by set/way |
| 0xE000EF78 | BPIALL | RAZ/WI | Privileged | - | The BPIALL register is not implemented |

1. Cache maintenance operations by PoU can be used to synchronize data between the Cortex®-M7 data and instruction Caches, for example when the software uses self-modifying code.

2. Cache maintenance operations by PoC can be used to synchronize data between the Cortex®-M7 data cache and an external agent such as a system DMA.

### 4.8.1 Full instruction cache operation

The ICIALLU is WO and write data is ignored and reads return 0. Writes to this register perform the requested cache maintenance operation. The BPIALL register is not implemented in the Cortex-M7 processor as branch predictor maintenance is not required. The register is RAZ/WI.

### 4.8.2 Instruction and data cache operations by address

The cache maintenance operations registers are ICIMVAU, DCIMVAC, DCCMVAU, DCCMVAC, and DCCIMVAC. These registers are WO, reads return 0. See the register summary in Table 100 for their attributes. The bit assignments are:

Table 101. Cache operation registers bit assignments

| Bit | Name | Type | Function |
| --- | --- | --- | --- |
| [31:0] | MVA | WO | MVA of requested operation |

### 4.8.3 Data cache operations by set-way

The DCISW, DCCSW and DCCISW registers are WO. Reads return 0. See the register summary in Table 100 on page 240 for their attributes. The bit assignments are:

Figure 59. Cache operation bit assignments *[图略]*

31 30 29 5 4 1 0

14 13

| Way | Reserved | Set | Reserved | 0 |
| --- | --- | --- | --- | --- |

Table 102. Cache operations by set-way bit assignments

| Bit | Name | Type | Function |
| --- | --- | --- | --- |
| [31:30] | Way | WO | Way that operation applies to. For the data cache, values 0, 1, 2 and 3 are supported. |
| [29:14] | - | - | Reserved |
| [13:5] | Set | WO | Set/index that operation applies to. The number of indices in a cache depends on the configured cache size. When this is less than the maximum, use the LSB of this field. The number of sets in the cache can be determined by reading the Cache size ID register on page 219. |
| [4:1] | - | - | Reserved |
| [0] | - | - | Always reads as zero. |

### 4.8.4 Cortex®-M7 cache maintenance operations using CMSIS

CMSIS functions enable the software portability between different Cortex®-M profile processors. To access cache maintenance operations when using CMSIS, use the following functions:

Table 103. CMSIS access cache maintenance operations

| CMSIS function | Descriptions |
| --- | --- |
| void SCB EnableICache(void) _ | Invalidate and then enable instruction cache |
| void SCB DisableICache(void) _ | Disable instruction cache and invalidate its contents |
| void SCB InvalidateICache(void) _ | Invalidate instruction cache |
| void SCB EnableDCache(void) _ | Invalidate and then enable data cache |
| void SCB DisableDCache(void) _ | Disable data cache and then clean and invalidate its contents |
| void SCB InvalidateDCache(void) _ | Invalidate data cache |
| void SCB CleanDCache(void) _ | Clean data cache |
| void SCB CleanInvlaidateDCache(void) _ | Clean and invalidate data cache |

### 4.8.5 Initializing and enabling the L1-cache

The user can use cache maintenance operations for:

• Cache startup type operations.

• Manipulating the caches so that shared data is visible to other bus masters.

• Enabling data changed by an external DMA agent to be made visible to the Cortex®- M7 processor.

After enabling or disabling the instruction cache, the user must issue an ISB instruction to flush the pipeline. This ensures that all subsequent instruction fetches see the effect of enabling or disabling the instruction cache.

After reset, the user must invalidate each cache before enabling it.

When disabling the data cache, the user must clean the entire cache to ensure that any dirty data is flushed to external memory.

Before enabling the data cache, the user must invalidate the entire data cache if external memory might have changed since the cache was disabled.

Before enabling the instruction cache, the user must invalidate the entire instruction cache if external memory might have changed since the cache was disabled.

L1 data and instruction cache must be invalidated before they are enabled in the software, otherwise unpredictable behavior can occur.

Invalidate the entire data cache

The software can use the following code example to invalidate the entire data cache, if it has been included in the processor. The operation is carried out by iterating over each line of the cache and using the DCISW register in the Private Peripheral Bus (PPB) memory region to

invalidate the line. The number of cache ways and sets is determined by reading the CCSIDR register.

CCSIDR EQU 0xE000ED80

CSSELR EQU 0xE000ED84

DCISW EQU 0xE000EF60

MOV r0, #0x0

LDR r11, =CSSELR

STR r0, [r11] ; Select Data Cache size

DSB

LDR r11, =CCSIDR

LDR r2, [r11] ; Cache size identification

AND r1, r2, #0x7 ; Number of words in a cache line

ADD r7, r1, #0x4

MOV r1, #0x3ff

ANDS r4, r1, r2, LSR #3

MOV r1, #0x7fff

ANDS r2, r1, r2, LSR #13

CLZ r6, r4

LDR r11, =DCISW

inv_loop1

MOV r1, r4

inv_loop2

LSL r3, r1, r6

LSL r8, r2, r7

ORRr 3, r3, r8

STR r3, [r11] ; Invalidate D-cache line

SUBS r1, r1, #0x1

BGE inv_loop2

SUBS r2, r2, #0x1

BGE inv_loop1

DSB

ISB

Invalidate instruction cache

The user can use the following code example to invalidate the entire instruction cache, if it has been included in the processor. The operation is carried out by writing to the ICIALLU register in the PPB memory region.

ICIALLU EQU 0xE000EF50

MOV r0, #0x0

LDR r11, =ICIALLU

STR r0, [r11]

DSB

ISB

Enabling data and instruction caches

The user can use the following code example to enable the data and instruction cache after they have been initialized. The operation is carried out by modifying the CCR.IC and CCR.DC fields in the PPB memory region.

CCR EQU 0xE000ED14

LDR r11, =CCR

LDR r0, [r11]

ORR r0, r0, #0x1:SHL:16 ; Set CCR.DC field

ORR r0, r0, #0x1:SHL:17 ; Set CCR.IC field

STR r0, [r11]

DSB

ISB

### 4.8.6 Faults handling considerations

Cache maintenance operations can result in a BusFault. Such fault events are asynchronous.

This type of BusFault:

• Does not cause escalation to HardFault where a BusFault handler is enabled.

• Never causes lockup.

Because the fault event is asynchronous, the software code for cache maintenance operations should use memory barrier instructions, such as DSB, on completion so that the fault event can be observed immediately.

### 4.8.7 Cache maintenance design hints and tips

The user must always place a DSB and ISB instruction sequence after a cache maintenance operation to ensure that the effect is observed by any following instructions in the software.

When using a cache maintenance operation by address or set/way a DSB instruction must be executed after any previous load or store, and before the maintenance operation, to guarantee that the effect of the load or store is observed by the operation. For example, if a store writes to the address accessed by a DCCMVAC the DSB instruction guarantees that the dirty data is correctly cleaned from the data cache.

When one or more maintenance operations have been executed, use of a DSB instruction guarantees that they have completed and that any following load or store operations executes in order after the maintenance operations.

Cache maintenance operations always complete in-order with respect to each other. This means only one DSB instruction is required to guarantee the completion of a set of maintenance operations.

The following code sequence shows how to use cache maintenance operations to synchronize the data and instruction caches for self-modifying code. The sequence is entered with <Rx> containing the new 32-bit instruction. Use STRH in the first line instead of STR for a 16-bit instruction:

STR <Rx>, <inst_address1> DSB ; Ensure the data has been written to the ; cache.

STR <inst_address1>, DCCMVAU ; Clean data cache by MVA to point of

; unification (PoU). STR <inst_address1>, ICIMVAU ; Invalidate instruction cache by MVA to

; PoU. DSB ; Ensure completion of the invalidations. ISB ; Synchronize fetched instruction stream.

## 4.9 Access control

Control of the L1-cache ECC and attribute override, the priority of AHB slave traffic, and whether an access is mapped to TCM interfaces or AXI master interface, is defined by the access control registers. The access control registers are:

Table 104. Access control register summary

| Address | Name | Type | Required privilege | Reset value | Description |
| --- | --- | --- | --- | --- | --- |
| 0xE000EF90 | ITCMCR | RW | Privileged | 0x00000000 | Instruction and data tightly-coupled memory control registers on page 246 |
| 0xE000EF94 | DTCMCR | RW | Privileged | 0x00000000 |  |
| 0xE000EF98 | AHBPCR | RW | Privileged | 0x00000000 | AHBP control register on page 248 |
| 0xE000EF9C | CACR | RW | Privileged | -(1) | Auxiliary cache control register on page 249 |
| 0xE000EFA0 | AHBSCR | RW | Privileged | 0x00000800 | AHB slave control register on page 250 |
| 0xE000EFA8 | ABFSR | RW | Privileged | 0x00000000 | Auxiliary bus fault status register on page 251 |

1. The reset value is implementation and configuration dependent and the silicon vendor changes this. If cache ECC is configured the reset value is 0x00000000, if cache ECC is not configured the reset value is 0x00000002.

### 4.9.1 Instruction and data tightly-coupled memory control registers

The ITCMCR and DTCMCR control whether access is mapped to the TCM interfaces or the AXI master interface. The bit assignments are:

Figure 60. ITCMR and DTCMR bit assignments *[图略]*

31 7 6 3 2 1 0

| Reserved | SZ |  |  |  |
| --- | --- | --- | --- | --- |

RETEN

RMW

EN

Table 105. ITCMCR and DTCMCR bit assignments

| Bits | Name | Type | Function |
| --- | --- | --- | --- |
| [31:7] | - | - | Reserved, RAZ/WI. |
| [6:3] | SZ | RO | TCM size. Indicates the size of the relevant TCM: 0b0000: No TCM implemented. 0b0011: 4KB. 0b0100: 8KB. 0b0101: 16KB. 0b0110: 32KB. 0b0111: 64KB. 0b1000: 128KB. 0b1001: 256KB. 0b1010: 512KB. 0b1011: 1MB. 0b1100: 2MB. 0b1101: 4MB. 0b1110: 8MB. 0b1111: 16MB. All other encodings are reserved. |
| [2] | RETEN(1) | RW | Retry phase enable. When enabled the processor guarantees to honor the retry output on the corresponding TCM interface: 0: Retry phase disabled. 1: Retry phase enabled. |
| [1] | RMW(2) | RW | Read-Modify-Write (RMW) enable. Indicates that all sub-chunk writes to a given TCM use a RMW sequence: 0: RMW disabled. 1: RMW enabled. |
| [0] | EN | RW | TCM enable. When a TCM is disabled all accesses are made to the AXI master. 0: TCM disabled. 1: TCM enabled. |

1. The RETEN field in the ITCMCR and DTCMCR is used to support error detection and correction in the TCM.

2. The RMW field in the ITCMCR and DTCMCR is used to support error detection and correction in the TCM.

Enabling the TCM

The TCM interfaces can be enabled at reset in the system by an external signal on the processor. If they are disabled at reset then the following code example can be used to enable both the instruction and data TCM interfaces in software:

ITCMCR EQU 0xE000EF90 DTCMCR EQU 0xE000EF94

LDR r11, =ITCMCR LDR r0, [r11] ORR r0, r0, #0x1 ; Set ITCMCR.EN field STR r0, [r11]

LDR r11, =DTCMCR LDR r0, [r11] ORR r0, r0, #0x1 ; Set DTCMCR.EN field STR r0, [r11]

DSB ISB

Enabling the TCM retry and read-modify-write

If the TCM connected to the processor supports error detection and correction, the TCM interface should be configured to support the retry and read-modify-write features. These can be enabled at reset in the system by external signals on the processor. If they are disabled at reset then the following code example can be used to enable them in software:

ITCMCR EQU 0xE000EF90 DTCMCR EQU 0xE000EF94

LDR r11, =ITCMCR LDR r0, [r11] ORR r0, r0, #0x1:SHL:1 ; Set ITCMCR.RMW field ORR r0, r0, #0x1:SHL:2 ; Set ITCMCR.RETEN field STR r0, [r11]

LDR r11, =DTCMCR LDR r0, [r11] ORR r0, r0, #0x1:SHL:1 ; Set DTCMCR.RMW field ORR r0, r0, #0x1:SHL:2 ; Set DTCMCR.RETEN field STR r0, [r11]

DSB ISB

### 4.9.2 AHBP control register

The AHBPCR controls accesses to the device on the AHBP or AXI master interface. The bit assignments are:

Figure 61. AHBPCR bit assignments *[图略]*

31 3 2 1 0

4

| Reserved | SZ |  |
| --- | --- | --- |

EN

Table 106. AHBPCR bit assignments

| Bits | Name | Type | Function |
| --- | --- | --- | --- |
| [31:4] | - | - | Reserved, RAZ/WI. |
| [3:1] | SZ | RO | AHBP size: 0b001: 64 MBytes. 0b010: 128 MBytes. 0b011: 256 MBytes. 0b100: 512 MBytes. |
| [0] | EN | RW | AHBP enable: 0: AHBP disabled. When disabled all accesses are made to the AXI master. 1: AHBP enabled. |

Enabling the AHBP interface

The AHBP interface can be enabled at reset in the system by an external signal on the processor. If it is disabled at reset then the following code example can be used to enable the AHPB interface from software:

AHBPCR EQU 0xE000EF98

LDR r11, =AHBPCR LDR r0, [r11] ORR r0, r0, #0x1 ; Set AHBPCR.EN field STR r0, [r11]

DSB ISB

### 4.9.3 Auxiliary cache control register

The CACR controls the L1-cache ECC and attribute override. The bit assignments are:

Figure 62. CACR bit assignments *[图略]*

31 3 2 1 0

| Reserved |  |  |  |
| --- | --- | --- | --- |

FORCEWT

ECCEN

SIWT

Table 107. CACR bit assignments

| Bits | Name | Type | Function |
| --- | --- | --- | --- |
| [31:3] | - | - | Reserved, RAZ/WI. |
| [2] | FORCEWT | RW | Enables Force Write-through in the data cache: 0: Disables Force Write-Through. 1: Enables Force Write-Through. Cacheable Write-Back memory regions are treated as Write-Through. This bit is RAZ if the data cache is excluded. |
| [1] | ECCEN | RW | Enables ECC in the instruction and data cache: 0: Enables ECC in the instruction and data cache. 1: Disables ECC in the instruction and data cache. This bit is WI if both data cache and instruction cache are excluded or if ECC is not configured. If ECC is included in the processor the reset value of ECCEN is 0. If ECC is excluded the reset value of ECCEN is 1 |
| [0] | SIWT | RW | Enables cache coherency usage: 0: Normal Cacheable Shared locations are treated as being Non-cacheable. Programmed inner cacheability attributes are ignored. This is the default mode of operation for Shared memory. Caches are transparent to software for these locations and therefore no software maintenance is required to maintain coherency. 1: For the data cache, Normal Cacheable shared locations are treated as Write- through. For the instruction cache, shared locations are treated as being Non- cacheable. Programmed inner cacheability attributes are ignored. All writes are globally visible. Other memory agent updates are not visible to Cortex®-M7 software without suitable cache maintenance. Useful for heterogeneous MP-systems where, for example, Cortex®-M7 processor is integrated on the Accelerator Coherency Port (ACP) interface on an MP-capable processor. This bit is RAZ if the data cache is excluded. |

Disabling cache error checking and correction

If the cache error checking and correction is included in the processor it is enabled by default from reset. The following code example can be used to disable the feature. The operation is carried out by modifying the CACR.ECCEN field in the PPB memory region.

CACR EQU 0xE000EF9C LDR r11, =CACR LDR r0, [r11] BFC r0, #0x1, #0x1 ; Clear CACR.ECCEN STR r0, [r11]

DSB ISB

Care must be taken when the software changes CACR.ECCEN. If CACR.ECCEN changes when the caches contain data, ECC information in the caches might not be correct for the new setting, resulting in unexpected errors and data loss. Therefore the software must only change CACR.ECCEN when both caches are turned off and both caches must be invalidated after the change.

### 4.9.4 AHB slave control register

The AHBSCR is used by software to control the priority of AHB slave traffic. The bit assignments are:

Figure 63. AHBSCR bit assignments *[图略]*

31 2 1 0

15 11

10

| Reserved | INITCOUNT | TPRI | CTL |
| --- | --- | --- | --- |

Table 108. AHBSCR bit assignments

| Bits | Name | Type | Function |
| --- | --- | --- | --- |
| [31:16] | - | - | Reserved. |
| [15:11] | INITCOUNT | RW | Fairness counter initialization value. Use to demote access priority of the requestor selected by the AHBSCR.CTL field. The reset value is 0b01. For round-robin mode set INITCOUNT to 0b01 and AHBSCR.CTL to 0b00 or 0b01. INITCOUNT must not be set to 0b00 because the demoted requestor always takes priority when contention occurs, which can lead to livelock. INITCOUNT is not used when AHBSCR.CTL is 0b11. |

Table 108. AHBSCR bit assignments (continued)

| Bits | Name | Type | Function |
| --- | --- | --- | --- |
| [10:2] | TPRI | RW | Threshold execution priority for AHBS traffic demotion. 0b0xxxxxxx: Priority is TPRI[7:0]. This is the same as the NVIC register encodings. 0b11111111: Priority of -1. This is the priority of the HardFault exception. 0b11111110: Priority of -2. This is the priority of the NMI exception. |
| [1:0] | CTL | RW | AHBS prioritization control: 0b00: AHBS access priority demoted. This is the reset value. 0b01: Software access priority demoted. 0b10: AHBS access priority demoted by initializing the fairness counter to the AHBSCR.INITCOUNT value when the software execution priority is higher than or equal to the threshold level programmed in AHBSCR.TPRI. When the software execution priority is below this value, the fairness counter is initialized with 1 (round-robin). The threshold level encoding matches the NVIC encoding and uses arithmetically larger numbers to represent lower priority. 0b11: AHBSPRI signal has control of access priority. |

### 4.9.5 Auxiliary bus fault status register

The ABFSR stores information on the source of asynchronous bus faults. The ASBFSR bit assignments are:

Figure 64. ABFSR bit assignments *[图略]*

31 10 9 8 7 4 3 2 1 0

| Reserved |  | Reserved |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- |

EPPB

AXIMTYPE

AXIM

AHBP

DTCM

ITCM

Table 109. ABFSR bit assignments

| Bits | Name | Function |
| --- | --- | --- |
| [31:10] | - | Reserved |
| [9:8] | AXIMTYPE | Indicates the type of fault on the AXIM interface: b00: OKAY b01: EXOKAY b10: SLVERR b11: DECERR Only valid when AXIM is 1. |
| [7:5] | - | Reserved |
| [4] | EPPB | Asynchronous fault on EPPB interface. |

Table 109. ABFSR bit assignments (continued)

| Bits | Name | Function |
| --- | --- | --- |
| [3] | AXIM | Asynchronous fault on AXIM interface. |
| [2] | AHBP | Asynchronous fault on AHBP interface. |
| [1] | DTCM | Asynchronous fault on DTCM interface. |
| [0] | ITCM | Asynchronous fault on ITCM interface |

In the bus-fault handler, the software reads the BFSR, and if an asynchronous fault occurs, the ABFSR is read to determine which interfaces are affected. The ABFSR[4:0] fields remains valid until cleared by writing to the ABFSR with any value.

For more information about the BFSR, see BusFault status register on page 207.
