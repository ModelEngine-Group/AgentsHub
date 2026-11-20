from runtime import *
from pathlib import Path

def analyze(data):
    rubric=obj(data.get('rubric'),'rubric'); source=obj(rubric.get('source'),'source')
    for field in ('title','version','url','status'): text(source.get(field),'source '+field,500)
    if source['status'] not in ('demo','provided'): raise ValueError('source status must be demo or provided')
    if text(data.get('population'),'population')!=text(rubric.get('population'),'rubric population'): raise ValueError('rubric population mismatch')
    as_of=day(data.get('as_of'))
    if rubric.get('valid_from') and as_of<day(rubric['valid_from']) or rubric.get('valid_until') and as_of>day(rubric['valid_until']): raise ValueError('rubric outside stated validity')
    events=unique(rows(rubric.get('events'),'events',30)); measurements=obj(data.get('measurements'),'measurements')
    if not events or set(measurements)-set(events): raise ValueError('unknown or empty event set')
    weights=[number(event.get('weight'),'weight',0,100) for event in events.values()]
    if abs(sum(weights)-100)>1e-8: raise ValueError('weights must sum to 100')
    def bands_score(value,bands,maximum,unmatched=None):
        bands=rows(bands,'bands',100)
        if not bands: raise ValueError('bands required')
        intervals=[]
        for band in bands:
            obj(band); lower=band.get('min'); upper=band.get('max')
            if lower is not None: number(lower,'minimum')
            if upper is not None: number(upper,'maximum')
            if lower is not None and upper is not None and lower>=upper: raise ValueError('empty scoring band')
            left=band.get('min_inclusive',True); right=band.get('max_inclusive',False)
            if not isinstance(left,bool) or not isinstance(right,bool): raise ValueError('band boundary flags must be boolean')
            score=number(band.get('score'),'band score',0,maximum)
            intervals.append((float('-inf') if lower is None else lower,float('inf') if upper is None else upper,left,right,score))
        intervals.sort()
        for a,b in zip(intervals,intervals[1:]):
            if a[1]>b[0] or a[1]==b[0] and a[3] and b[2]: raise ValueError('overlapping scoring bands')
        if value is None: return None
        matches=[band[4] for band in intervals if (value>band[0] or value==band[0] and band[2]) and (value<band[1] or value==band[1] and band[3])]
        if not matches and unmatched is not None: return unmatched
        if len(matches)!=1: raise ValueError('measurement outside exactly one scoring band')
        return matches[0]
    detail=[]; missing=[]; standard=0; values={}
    for identity,event in events.items():
        if identity not in measurements:
            missing.append(identity)
            bands_score(None,event.get('bands'),100)
            continue
        measured=obj(measurements[identity],'measurement')
        if measured.get('unit')!=text(event.get('unit'),'unit'): raise ValueError('measurement unit mismatch: '+identity)
        value=number(measured.get('value'),'measurement'); values[identity]=value
        score=bands_score(value,event.get('bands'),100); weighted=score*event['weight']/100
        standard+=weighted; detail.append({'event_id':identity,'value':value,'unit':event['unit'],'score':score,'weight':event['weight'],'weighted_score':round(weighted,6),'rule_ref':event.get('rule_ref',identity)})
    bonuses=[]; bonus_total=0
    bonus_rules=unique(rows(rubric.get('bonuses',[]),'bonuses',2),'event_id')
    for identity,bonus in bonus_rules.items():
        if identity not in events: raise ValueError('unknown bonus event')
        score=bands_score(values.get(identity),bonus.get('bands'),10,unmatched=0)
        if identity in values:
            bonus_total+=score
            bonuses.append({'event_id':identity,'bonus':score,'rule_ref':bonus.get('rule_ref',identity)})
    total=round(standard+bonus_total,6) if not missing else None
    levels=rows(rubric.get('levels'),'levels',20); level_pairs=[]
    for level in levels: level_pairs.append((number(level.get('minimum'),'level minimum',0,120),text(level.get('label'),'level label')))
    if not level_pairs or len({value for value,_ in level_pairs})!=len(level_pairs) or min(value for value,_ in level_pairs)!=0: raise ValueError('levels need unique thresholds including zero')
    grade=next((label for threshold,label in sorted(level_pairs,reverse=True) if total is not None and total>=threshold),None)
    return {'source':source,'population':rubric['population'],'as_of':as_of.isoformat(),'complete':not missing,'missing_events':missing,'events':detail,'standard_score':round(standard,6) if not missing else None,'partial_weighted_score':round(standard,6),'bonuses':bonuses,'bonus_score':bonus_total if not missing else None,'total_score':total,'grade':grade,'note':'演示规则结果仅用于验证软件；provided 表示使用者提供的条款，工具不替代学校成绩认定。','_artifacts':[('score-details.csv',csv_text(detail,['event_id','value','unit','score','weight','weighted_score','rule_ref']),'text/csv')]}

runtime = Runtime('fitness-campus-score', '校园体测成绩核算助手', 'fitness_campus_score', '按明确版本与适用人群的评分规则核算单项、加权总分和等级，保留条款来源与缺项。', package_root=Path(__file__).resolve().parents[1])

def run(payload: str) -> str:
    return runtime.process(payload, analyze)

if __name__ == "__main__":
    runtime.main(run)
