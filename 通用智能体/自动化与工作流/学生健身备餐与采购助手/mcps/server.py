from runtime import *
from pathlib import Path

from decimal import Decimal,ROUND_CEILING
import itertools
import unicodedata

def analyze(data):
    def allergen_tag(value): return unicodedata.normalize('NFKC',text(value,'allergen tag',100)).strip().casefold()
    foods=unique(rows(data.get('foods'),'foods',6)); excluded={allergen_tag(value) for value in rows(data.get('exclude_allergens',[]),'exclude allergens',30)}
    if not foods: raise ValueError('foods are required')
    servings=integer(data.get('servings',1),'servings',1,30); budget=integer(data.get('budget_cents'),'budget',0,10000000)
    targets=obj(data.get('targets_per_serving'),'targets per serving')
    if not targets or set(targets)-{'energy_kcal','protein_g','carb_g','fat_g'}: raise ValueError('unsupported or missing target metric')
    for metric,bounds in targets.items():
        obj(bounds); low=number(bounds.get('min',0),'target minimum',0,100000); high=number(bounds.get('max',100000),'target maximum',0,100000)
        if low>high: raise ValueError('target bounds inverted')
    accepted=[]; rejected=[]
    for identity,food in foods.items():
        allergens=food.get('allergens')
        if allergens is None and excluded:
            rejected.append({'id':identity,'reason':'allergen label unknown'}); continue
        allergens=rows(allergens if allergens is not None else [],'allergens',30)
        matched=excluded.intersection(allergen_tag(value) for value in allergens)
        if matched: rejected.append({'id':identity,'reason':'excluded allergen','matched_allergens':sorted(matched)}); continue
        portion=number(food.get('portion_g'),'portion grams',1,2000); package=number(food.get('package_g'),'package grams',1,100000)
        price=integer(food.get('package_price_cents'),'package price',0,1000000); inventory=number(food.get('inventory_g',0),'inventory grams',0,1000000)
        max_units=integer(food.get('max_portions_per_serving',3),'max portions',0,6)
        label=obj(food.get('per_100g'),'nutrition label')
        for metric in targets: number(label.get(metric),'nutrition '+metric,0,10000)
        accepted.append((identity,food,portion,package,price,inventory,max_units,label))
    combination_count=math.prod(item[6]+1 for item in accepted)
    if combination_count>100000: raise ValueError('combination limit exceeded (100000); reduce food options or portion counts')
    bounds={metric:(Decimal(str(targets[metric].get('min',0))),Decimal(str(targets[metric].get('max',100000)))) for metric in targets}
    choices=[]
    for identity,food,portion,package,price,inventory,max_units,label in accepted:
        portion_d,package_d,inventory_d=map(lambda value:Decimal(str(value)),(portion,package,inventory))
        nutrients={metric:Decimal(str(label[metric]))*portion_d/100 for metric in targets}
        options=[]
        for units in range(max_units+1):
            used=portion_d*units*servings; need=max(Decimal(0),used-inventory_d)
            packages=int((need/package_d).to_integral_value(rounding=ROUND_CEILING)) if units else 0
            remaining=inventory_d+packages*package_d-used if units else Decimal(0)
            item={'id':identity,'portions_per_serving':units,'used_g':float(used),'packages_to_buy':packages,'cost_cents':packages*price,'remaining_g':float(remaining)}
            options.append(({metric:value*units for metric,value in nutrients.items()},item,remaining))
        choices.append(options)
    best=None; feasible=0
    for counts in itertools.product(*(range(len(options)) for options in choices)):
        if not any(counts): continue
        selected=[options[units] for options,units in zip(choices,counts)]
        total_cost=sum(choice[1]['cost_cents'] for choice in selected)
        if total_cost>budget: continue
        totals={metric:sum((choice[0][metric] for choice in selected),Decimal(0)) for metric in targets}
        if any(not bounds[metric][0]<=value<=bounds[metric][1] for metric,value in totals.items()): continue
        feasible+=1; leftover=sum((choice[2] for choice in selected),Decimal(0)); rank=(total_cost,float(leftover),sum(counts),counts)
        if best is None or rank<best[0]:
            shopping=[choice[1] for choice,units in zip(selected,counts) if units]
            best=(rank,shopping,{metric:float(value) for metric,value in totals.items()})
    if best is None: return {'feasible':False,'feasible_combination_count':0,'excluded_foods':rejected,'note':'在给定食材、份数范围、标签、目标和预算内无可行组合；请由使用者调整条件。'}
    _,shopping,nutrients=best
    return {'feasible':True,'servings':servings,'total_cost_cents':sum(item['cost_cents'] for item in shopping),'nutrients_per_serving':nutrients,'shopping':shopping,'feasible_combination_count':feasible,'excluded_foods':rejected,'note':'营养值来自使用者提供的标签；这是给定目标下的采购计算，不自动制定减重或治疗饮食。','_artifacts':[('shopping-list.csv',csv_text(shopping,['id','portions_per_serving','used_g','packages_to_buy','cost_cents','remaining_g']),'text/csv')]}

runtime = Runtime('fitness-meal-shopping', '学生健身备餐与采购助手', 'fitness_meal_shopping', '按标签数据、用户预算和营养目标枚举可行备餐组合，计算整包装采购与库存余量。', package_root=Path(__file__).resolve().parents[1])

def run(payload: str) -> str:
    return runtime.process(payload, analyze)

if __name__ == "__main__":
    runtime.main(run)
