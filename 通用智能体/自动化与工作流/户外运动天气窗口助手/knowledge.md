# 户外运动天气窗口助手知识库

## 天气与空气 WEATHER-SOURCE

实时模式分别请求 Open-Meteo 天气与空气质量接口，使用 temperature_2m、precipitation_probability、wind_speed_10m 和 us_aqi。注明 Open-Meteo 与 CAMS ENSEMBLE。来源 https://open-meteo.com/en/docs 和 https://open-meteo.com/en/docs/air-quality-api 。

## 筛选语义 WEATHER-THRESHOLD

温度、降雨概率、风速与 US AQI 上限来自使用者，示例数值不是健康建议。预报不是实测；US AQI 不自动当作中国 AQI。缺指标排除，窗口端点裁剪至用户时间范围。
