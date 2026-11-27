"""Build a versioned, article-level corpus from official public texts."""
import concurrent.futures
import json
import re
from datetime import date
from pathlib import Path
import requests
from bs4 import BeautifulSoup

SOURCES = [
 ("民法典","2020年通过",1260,"https://www.court.gov.cn/zixun/xiangqing/233181.html"),
 ("劳动合同法","2012年修正",98,"https://xfj.wuhan.gov.cn/zfxxgk/zc/flfg/202405/t20240529_2408770.shtml"),
 ("劳动争议调解仲裁法","2007年通过",54,"https://chinajob.mohrss.gov.cn/h5/c/2022-07-15/356212.shtml"),
 ("消费者权益保护法","2013年修正",63,"https://amr.yueyang.gov.cn/55964/65082/content_1925298.html"),
 ("消费者权益保护法实施条例","2024年公布",53,"https://www.mee.gov.cn/zcwj/gwywj/202403/t20240320_1068830.shtml"),
 ("电子商务法","2018年通过",89,"https://www.mofcom.gov.cn/zhrmghgdzswf/fg/art/2018/art_cc9187dd95cd40158552d78a610e8c29.html"),
]
digits="零一二三四五六七八九"
def number(s):
    n=0; a=0
    for c in s:
        if c in digits: a=digits.index(c)
        else: n+=(a or 1)*{"十":10,"百":100,"千":1000}[c]; a=0
    return n+a
def get(source):
    law,version,count,url=source
    r=requests.get(url,timeout=30); r.raise_for_status()
    soup=BeautifulSoup(r.content,"html.parser",from_encoding="utf-8")
    for n in soup(["script","style"]): n.decompose()
    # Keep inline markup together and preserve paragraph breaks.
    for n in soup.find_all(["p","br","div","li","h2","h3"]): n.insert_after("\n")
    lines=[re.sub(r"\s+"," ",s).strip() for s in soup.get_text().splitlines() if s.strip()]
    rows=[]; active=False
    for line in lines:
        m=re.match(r"^第([零一二三四五六七八九十百千]+)条[\s　]*(.*)",line)
        if m:
            i=number(m[1])
            if i==len(rows)+1:
                rows.append(dict(law=law,version=version,article=i,heading=m[0][:m.start(2)].strip(),text=m[2],url=url,retrieved=str(date.today())))
                active=True
                if i==count and m[2]:break
                continue
        if active:
            if re.match(r"^第[零一二三四五六七八九十百千]+[编章节分]",line): active=False
            else:
                rows[-1]["text"]+="\n"+line
                if len(rows)==count: break
    if len(rows)!=count or any(not x["text"].strip() for x in rows):raise ValueError((law,len(rows),count,lines[:4]))
    anchors={"民法典":(1260,"2021年1月1日"),"劳动合同法":(37,"提前三日"),"劳动争议调解仲裁法":(27,"一年"),"消费者权益保护法":(25,"消费者定作的"),"消费者权益保护法实施条例":(53,"2024年7月1日"),"电子商务法":(89,"2019年1月1日")}
    n,phrase=anchors[law]
    if phrase not in rows[n-1]["text"]: raise ValueError((law,"unexpected statutory text"))
    print(law,len(rows),flush=True)
    return rows
if __name__=="__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool: records=sum(pool.map(get,SOURCES),[])
    target = Path("base_snapshot")
    target.mkdir(exist_ok=True)
    (target / "articles.json").write_text(json.dumps(records,ensure_ascii=False),encoding="utf-8")
