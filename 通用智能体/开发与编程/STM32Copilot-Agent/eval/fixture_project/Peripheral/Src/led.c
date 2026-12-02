#include "main.h"

static uint8_t s_led_on = 0;

void LED_Init(void)
{
  s_led_on = 0;
}

void LED_Toggle(void)
{
  s_led_on = !s_led_on;
}
