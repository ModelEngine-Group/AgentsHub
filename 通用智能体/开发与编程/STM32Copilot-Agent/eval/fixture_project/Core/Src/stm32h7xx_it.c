#include "main.h"

volatile uint32_t g_tick_count = 0;

void SysTick_Handler(void)
{
  /* 反例：中断服务函数内调用阻塞 API，用于演示 isr_blocking 规则命中 */
  HAL_Delay(1);
  g_tick_count++;
}

void EXTI0_IRQHandler(void)
{
  /* USER CODE BEGIN EXTI0_IRQn 0 */
  g_tick_count++;
  /* USER CODE END EXTI0_IRQn 0 */
}
