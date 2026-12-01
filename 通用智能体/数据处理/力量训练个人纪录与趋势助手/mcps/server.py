from runtime import *
from pathlib import Path

from html import escape

def analyze(data):
    records=rows(data.get('records'),'records',1000); unique(records)
    groups={}; skipped=[]
    for row in records:
        status=row.get('status','completed')
        if status not in ('completed','planned','unknown'): raise ValueError('invalid record status')
        if status!='completed': skipped.append(row['id']); continue
        date=day(row.get('date')); exercise=text(row.get('exercise'),'exercise'); equipment=text(row.get('equipment'),'equipment'); conditions=text(row.get('conditions'),'conditions')
        reps=integer(row.get('reps'),'reps',1,1000); load=number(row.get('weight'),'weight',0,2000)
        if row.get('unit') not in ('kg','lb'): raise ValueError('weight unit must be kg or lb')
        kg=load*(.45359237 if row['unit']=='lb' else 1)
        key=(exercise,equipment,conditions,reps)
        groups.setdefault(key,[]).append({'id':row['id'],'date':date.isoformat(),'weight_kg':kg,'source_value':load,'source_unit':row['unit']})
    result=[]
    for (exercise,equipment,conditions,reps),values in sorted(groups.items()):
        values.sort(key=lambda item:(item['date'],item['id']))
        best=max(item['weight_kg'] for item in values); first=values[0]['weight_kg']; last=values[-1]['weight_kg']
        result.append({'exercise':exercise,'equipment':equipment,'conditions':conditions,'reps':reps,'record_count':len(values),'best_weight_kg':round(best,6),'best_record_ids':[item['id'] for item in values if abs(item['weight_kg']-best)<1e-8],'first_to_last_kg':round(last-first,6),'change_percent':round((last-first)/first*100,4) if first else None,'history':values})
    artifacts=[]
    if result:
        index=integer(data.get('chart_group_index',0),'chart group index',0,len(result)-1); group=result[index]; history=group['history']; maximum=max(item['weight_kg'] for item in history) or 1
        days=[day(item['date']).toordinal() for item in history]; extent=max(days)-min(days) or 1
        coordinates=' '.join(f'{70+(d-min(days))/extent*620:.2f},{270-item["weight_kg"]/maximum*210:.2f}' for d,item in zip(days,history))
        title=escape(group['exercise']+' / '+str(group['reps'])+' reps / kg')
        svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="340" viewBox="0 0 760 340"><rect width="760" height="340" fill="white"/><text x="32" y="32" font-size="18">{title}</text><path d="M70 60 V270 H700" stroke="#555" fill="none"/><polyline points="{coordinates}" stroke="#176b87" stroke-width="3" fill="none"/><text x="8" y="70">{maximum:.2f} kg</text><text x="70" y="305">{history[0]["date"]}</text><text x="600" y="305">{history[-1]["date"]}</text></svg>'
        artifacts.append(('weight-trend.svg',svg,'image/svg+xml'))
    return {'groups':result,'group_count':len(result),'skipped_record_ids':skipped,'note':'只比较自报相同条件下的外部重量；数据变化不等于动作质量、能力诊断或加重量指令。','_artifacts':artifacts}

runtime = Runtime('fitness-personal-record', '力量训练个人纪录与趋势助手', 'fitness_personal_record', '按动作、器材、次数与自报训练条件分组比较外部重量，标记个人纪录并生成趋势图。', package_root=Path(__file__).resolve().parents[1])

def run(payload: str) -> str:
    return runtime.process(payload, analyze)

if __name__ == "__main__":
    runtime.main(run)
