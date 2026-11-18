from runtime import *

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
    if math.prod(item[6]+1 for item in accepted)>200000: raise ValueError('combination limit exceeded; reduce food options or portion counts')
    best=None; feasible=0
    for counts in itertools.product(*(range(item[6]+1) for item in accepted)):
        if not any(counts): continue
        totals={metric:sum(Decimal(str(item[7][metric]))*Decimal(str(item[2]))*units/100 for item,units in zip(accepted,counts)) for metric in targets}
        if any(value<Decimal(str(targets[metric].get('min',0))) or value>Decimal(str(targets[metric].get('max',100000))) for metric,value in totals.items()): continue
        shopping=[]; total_cost=0; leftover=Decimal(0)
        for item,units in zip(accepted,counts):
            if not units: continue
            identity,food,portion,package,price,inventory,_,label=item
            used=Decimal(str(portion))*units*servings; need=max(Decimal(0),used-Decimal(str(inventory)))
            packages=int((need/Decimal(str(package))).to_integral_value(rounding=ROUND_CEILING)); cost=packages*price; remaining=Decimal(str(inventory))+packages*Decimal(str(package))-used
            total_cost+=cost; leftover+=remaining
            shopping.append({'id':identity,'portions_per_serving':units,'used_g':float(used),'packages_to_buy':packages,'cost_cents':cost,'remaining_g':float(remaining)})
        if total_cost>budget: continue
        feasible+=1; rank=(total_cost,float(leftover),sum(counts),counts)
        if best is None or rank<best[0]: best=(rank,shopping,{metric:float(value) for metric,value in totals.items()})
    if best is None: return {'feasible':False,'feasible_combination_count':0,'excluded_foods':rejected,'note':'在给定食材、份数范围、标签、目标和预算内无可行组合；请由使用者调整条件。'}
    _,shopping,nutrients=best
    return {'feasible':True,'servings':servings,'total_cost_cents':sum(item['cost_cents'] for item in shopping),'nutrients_per_serving':nutrients,'shopping':shopping,'feasible_combination_count':feasible,'excluded_foods':rejected,'note':'营养值来自使用者提供的标签；这是给定目标下的采购计算，不自动制定减重或治疗饮食。','_artifacts':[('shopping-list.csv',csv_text(shopping,['id','portions_per_serving','used_g','packages_to_buy','cost_cents','remaining_g']),'text/csv')]}

runtime = Runtime('fitness-meal-shopping', '学生健身备餐与采购助手', 'fitness_meal_shopping', '按标签数据、用户预算和营养目标枚举可行备餐组合，计算整包装采购与库存余量。', package_root=Path(__file__).resolve().parents[1])

def run(payload: str) -> str:
    return runtime.process(payload, analyze)

if __name__ == "__main__":
    runtime.main(run)
