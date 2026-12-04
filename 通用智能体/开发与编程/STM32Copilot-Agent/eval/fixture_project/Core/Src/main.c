#include "main.h"

/* USER CODE BEGIN Includes */

/* USER CODE END Includes */

int main(void)
{
  HAL_Init();
  SystemClock_Config();
  LED_Init();

  /* USER CODE BEGIN 2 */

  /* USER CODE END 2 */

  while (1)
  {
    /* USER CODE BEGIN 3 */
    LED_Toggle();
    HAL_Delay(500);
    /* USER CODE END 3 */
  }
}
