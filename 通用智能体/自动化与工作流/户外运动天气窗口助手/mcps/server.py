from runtime import *
from pathlib import Path

from datetime import datetime,timedelta,timezone

def fetch_forecast(data):
    import requests
    latitude=number(data.get('latitude'),'latitude',-90,90); longitude=number(data.get('longitude'),'longitude',-180,180)
    endpoints=[('https://api.open-meteo.com/v1/forecast',{'latitude':latitude,'longitude':longitude,'hourly':'temperature_2m,precipitation_probability,wind_speed_10m','timezone':'UTC','forecast_days':7,'temperature_unit':'celsius','wind_speed_unit':'kmh'}),('https://air-quality-api.open-meteo.com/v1/air-quality',{'latitude':latitude,'longitude':longitude,'hourly':'us_aqi','timezone':'UTC','forecast_days':7})]
    payloads=[]
    for url,params in endpoints:
        try:
            response=requests.get(url,params=params,timeout=(8,25),allow_redirects=False); response.raise_for_status(); payloads.append(response.json())
        except (requests.RequestException,ValueError): raise ValueError('forecast provider unavailable or response invalid; no fixture fallback was used')
    hourly=obj(payloads[0].get('hourly'),'weather hourly'); air=obj(payloads[1].get('hourly'),'air hourly')
    times=rows(hourly.get('time'),'weather time',200); air_times=rows(air.get('time'),'air time',200)
    for field in ('temperature_2m','precipitation_probability','wind_speed_10m'):
        if len(rows(hourly.get(field),field,200))!=len(times): raise ValueError('weather arrays length mismatch')
    if len(rows(air.get('us_aqi'),'us_aqi',200))!=len(air_times): raise ValueError('air arrays length mismatch')
    air_map=dict(zip(air_times,air['us_aqi']))
    result=[]
    for i,stamp in enumerate(times):
        following=i+1<len(times) and instant(times[i+1]+'Z')==instant(stamp+'Z')+timedelta(hours=1)
        result.append({'start':stamp+'Z','temperature_c':hourly['temperature_2m'][i],'rain_probability_percent':hourly['precipitation_probability'][i+1] if following else None,'wind_kmh':hourly['wind_speed_10m'][i],'us_aqi':air_map.get(stamp)})
    return result,{'mode':'live_forecast','retrieved_at':iso(datetime.now(timezone.utc)),'providers':['Open-Meteo','CAMS ENSEMBLE'],'urls':[url for url,_ in endpoints],'note':'模型预报，不代表现场实测或个人健康评估；降雨概率按接口 preceding-hour 语义取时段终点数据，末尾无后续数据的小时排除。'}

def analyze(data):
    mode=data.get('mode','fixture')
    if mode=='live': values,source=fetch_forecast(data)
    elif mode=='fixture': values=rows(data.get('forecast'),'forecast',200); source={'mode':'fixture','note':'合成样例，不是当前天气。'}
    else: raise ValueError('mode must be live or fixture')
    start,end=span(data.get('window'))
    if (end-start).total_seconds()>7*86400: raise ValueError('window must be at most seven days')
    thresholds=obj(data.get('thresholds'),'thresholds')
    low=number(thresholds.get('temperature_min_c'),'temperature minimum',-80,60); high=number(thresholds.get('temperature_max_c'),'temperature maximum',-80,60)
    if low>high: raise ValueError('temperature bounds inverted')
    rain=number(thresholds.get('rain_probability_max_percent'),'rain threshold',0,100); wind=number(thresholds.get('wind_max_kmh'),'wind threshold',0,400); aqi=number(thresholds.get('us_aqi_max'),'US AQI threshold',0,1000)
    minimum=integer(data.get('minimum_minutes',60),'minimum minutes',1,1440)
    if not values: raise ValueError('forecast is empty; supply data covering the requested window')
    accepted=[]; rejected=[]; known=set(); coverage=[]
    for row in values:
        obj(row); stamp=instant(row.get('start'))
        if stamp in known: raise ValueError('duplicate forecast timestamp')
        known.add(stamp); until=stamp+timedelta(hours=1)
        if until<=start or stamp>=end: continue
        metrics=[row.get(field) for field in ('temperature_c','rain_probability_percent','wind_kmh','us_aqi')]
        if any(value is None for value in metrics): rejected.append({'start':iso(stamp),'reason':'missing forecast metric'}); continue
        for metric in metrics: number(metric,'forecast metric')
        if not -100<=metrics[0]<=80 or not 0<=metrics[1]<=100 or metrics[2]<0 or metrics[3]<0: raise ValueError('invalid forecast metric range')
        coverage.append((max(start,stamp),min(end,until)))
        if low<=metrics[0]<=high and metrics[1]<=rain and metrics[2]<=wind and metrics[3]<=aqi: accepted.append((max(start,stamp),min(end,until)))
        else: rejected.append({'start':iso(stamp),'reason':'one or more user thresholds exceeded'})
    covered=merge_spans(coverage)
    if not covered: raise ValueError('no usable forecast measurements cover the requested window; this is missing data, not an unsuitable-weather result')
    coverage_complete=len(covered)==1 and covered[0]==(start,end)
    diagnostics=[] if coverage_complete else ['Forecast only partially covers the requested window; no conclusion is available for the missing periods.']
    intervals=merge_spans(accepted)
    windows=[{'start':iso(a),'end':iso(b),'minutes':round((b-a).total_seconds()/60,4)} for a,b in intervals if (b-a).total_seconds()>=minimum*60]
    return {'source':source,'thresholds':thresholds,'windows':windows,'window_count':len(windows),'coverage_complete':coverage_complete,'coverage_intervals':[{'start':iso(a),'end':iso(b)} for a,b in covered],'diagnostics':diagnostics,'rejected_hours':rejected,'note':'阈值由使用者设定，候选窗口不等于适合个人运动的保证；出发前复核当地预警。','_artifacts':[('weather-windows.json',json.dumps({'source':source,'windows':windows},ensure_ascii=False,indent=2),'application/json')]}

runtime = Runtime('fitness-weather-window', '户外运动天气窗口助手', 'fitness_weather_window', '读取实时天气与空气质量预报或明确标注的样例，按使用者阈值筛选连续候选时段。', package_root=Path(__file__).resolve().parents[1])

def run(payload: str) -> str:
    return runtime.process(payload, analyze)

if __name__ == "__main__":
    runtime.main(run)
