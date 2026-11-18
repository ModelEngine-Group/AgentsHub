from runtime import *

import math
import xml.etree.ElementTree as ET

def analyze(data):
    raw=text(data.get('gpx'),'gpx',800000)
    if '<!DOCTYPE' in raw.upper() or '<!ENTITY' in raw.upper(): raise ValueError('DTD and entities are not accepted')
    try: source=ET.fromstring(raw)
    except ET.ParseError: raise ValueError('invalid GPX XML')
    namespace='http://www.topografix.com/GPX/1/1'; tag=lambda name:'{'+namespace+'}'+name
    if source.tag!=tag('gpx') or source.get('version')!='1.1': raise ValueError('GPX 1.1 namespace and version required')
    zones=[]
    for zone in rows(data.get('zones'),'zones',20):
        obj(zone,'sensitive zone')
        lat=number(zone.get('lat'),'latitude',-85,85); lon=number(zone.get('lon'),'longitude',-180,180); radius=number(zone.get('radius_m'),'radius',1,50000)
        zones.append((lat,lon,radius))
    if not zones: raise ValueError('at least one sensitive zone is required')
    def point(node):
        try: lat=float(node.attrib['lat']); lon=float(node.attrib['lon'])
        except (KeyError,ValueError,TypeError): raise ValueError('invalid GPX coordinate')
        return number(lat,'latitude',-85,85),number(lon,'longitude',-180,180)
    def projected(lat,lon,zone):
        zlat,zlon,_=zone
        dx=((lon-zlon+180)%360-180)*math.pi/180*6371008.8*math.cos(math.radians(zlat))
        dy=(lat-zlat)*math.pi/180*6371008.8
        return dx,dy
    def point_hidden(p): return any(math.hypot(*projected(*p,z))<=z[2] for z in zones)
    def edge_hidden(a,b):
        for zone in zones:
            ax,ay=projected(*a,zone); bx,by=projected(*b,zone); dx,dy=bx-ax,by-ay
            t=max(0,min(1,-(ax*dx+ay*dy)/(dx*dx+dy*dy))) if dx or dy else 0
            if math.hypot(ax+t*dx,ay+t*dy)<=zone[2]: return True
        return False
    ET.register_namespace('',namespace); output=ET.Element(tag('gpx'),version='1.1',creator='fitness-gpx-privacy')
    track=ET.SubElement(output,tag('trk')); count=removed=breaks=0; kept_points=[]
    for segment in source.findall('.//'+tag('trkseg')):
        destination=None; previous=None
        for node in segment.findall(tag('trkpt')):
            count+=1
            if count>10000: raise ValueError('GPX point limit exceeded')
            current=point(node)
            if point_hidden(current): removed+=1; destination=None; previous=None; continue
            if previous is not None and edge_hidden(previous,current): destination=None; breaks+=1
            if destination is None: destination=ET.SubElement(track,tag('trkseg'))
            ET.SubElement(destination,tag('trkpt'),lat=format(current[0],'.8f'),lon=format(current[1],'.8f'))
            kept_points.append(current); previous=current
    if count==0: raise ValueError('GPX has no track points')
    sanitized=ET.tostring(output,encoding='unicode',xml_declaration=True)
    return {'original_points':count,'retained_points':len(kept_points),'removed_points':removed,'crossing_edges_split':breaks,'retained_segments':len(track),'sanitized_gpx':sanitized,'fields_removed':['metadata','time','elevation','extensions','names','waypoints','routes','original creator'],'note':'几何检查使用敏感区附近的局部平面近似；区域外轨迹仍可能被关联识别，分享前需人工复核。','_artifacts':[('sanitized-track.gpx',sanitized,'application/gpx+xml')]}

runtime = Runtime('fitness-gpx-privacy', '运动轨迹隐私脱敏助手', 'fitness_gpx_privacy', '按指定敏感区域裁剪 GPX 轨迹，移除元数据，生成脱敏副本与几何检查结果。', package_root=Path(__file__).resolve().parents[1])

def run(payload: str) -> str:
    return runtime.process(payload, analyze)

if __name__ == "__main__":
    runtime.main(run)
