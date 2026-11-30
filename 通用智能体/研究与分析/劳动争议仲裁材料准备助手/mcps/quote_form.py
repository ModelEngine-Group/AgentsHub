"""Local form for exact, single-pass verification of a cited labor article."""
import re
from html import escape
from urllib.parse import parse_qs

from starlette.responses import HTMLResponse

LAWS = (
    "劳动合同法", "劳动争议调解仲裁法",
    "最高人民法院关于审理劳动争议案件适用法律问题的解释（一）",
    "最高人民法院关于审理劳动争议案件适用法律问题的解释（二）",
)

CSS = """
*{box-sizing:border-box}body{margin:0;background:#f3f6f5;color:#183832;font:16px/1.65 'Source Sans 3','Microsoft YaHei',sans-serif}
main{max-width:810px;margin:4vh auto;padding:24px}h1{font-size:clamp(26px,5vw,38px);line-height:1.15}
form,section{background:white;border:1px solid #c8d8d2;border-radius:12px;padding:clamp(18px,4vw,30px);margin:20px 0}
label{display:block;font-weight:600;margin:0 0 14px}input,select,textarea{display:block;width:100%;padding:9px;margin-top:4px;border:1px solid #839a91;border-radius:5px;font:inherit;background:white;color:inherit}
textarea{min-height:100px}button{background:#175649;border:0;color:white;border-radius:6px;padding:9px 22px;font:inherit;cursor:pointer}
h2{font-size:21px;margin-top:0}a{color:#075c50}p{overflow-wrap:anywhere}small{color:#465b53}
"""
LINK = re.compile(r"\[([^\]\n]+)\]\((https://[^\s()]+)\)")


def show_result(card):
    # Escape everything first. Only hyperlink official URLs present in the service-generated card.
    safe = escape(card)
    safe = LINK.sub(r'<a href="\2" rel="noreferrer">\1</a>', safe)
    return ''.join('<p>' + part.replace('**', '').replace('\n', '<br>') + '</p>' for part in safe.split('\n\n'))


def register_form(mcp, make_card):
    @mcp.custom_route("/quote", methods=["GET", "POST"])
    async def quote_form(request):
        law, number, quote, result = LAWS[0], '', '', ''
        status = 200
        if request.method == "POST":
            if request.headers.get("content-type", "").split(";")[0] != "application/x-www-form-urlencoded":
                return HTMLResponse("请使用核验表单提交。", status_code=415)
            payload = bytearray()
            async for block in request.stream():
                if len(payload) + len(block) > 120_000:
                    return HTMLResponse("引文过长，请按条提交。", status_code=413)
                payload.extend(block)
            try:
                fields = parse_qs(payload.decode("utf-8"), keep_blank_values=True, max_num_fields=3, errors="strict")
                if set(fields) != {"law", "article", "quote"} or any(len(v) != 1 for v in fields.values()):
                    raise ValueError
                law, number, quote = (fields[key][0] for key in ("law", "article", "quote"))
                if law not in LAWS or not re.fullmatch(r"[1-9][0-9]{0,5}", number) or len(quote) > 6000:
                    raise ValueError
                result = show_result(make_card(law, int(number), quote))
            except (UnicodeError, ValueError):
                result, status = "<p>请选择馆藏法规，填写正整数条号及六千字以内的单条引文。</p>", 422
        options = ''.join(f'<option{" selected" if item == law else ""}>{escape(item)}</option>' for item in LAWS)
        panel = f'<section aria-live="polite"><h2>核验结果</h2>{result}</section>' if result else ''
        page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
        <title>劳动争议法条逐字核验</title><style>{CSS}</style><main><h1>劳动争议法条逐字核验</h1>
        <p>选择法规、填写条号，粘贴要核对的原文。比对忽略空白，保留字词、数字和标点。</p>
        <form method="post" action="/quote"><label>法规<select name="law">{options}</select></label>
        <label>条号<input name="article" inputmode="numeric" pattern="[1-9][0-9]{{0,5}}" value="{escape(number)}" placeholder="例如 37" required></label>
        <label>待核引文<textarea name="quote" maxlength="6000" required>{escape(quote)}</textarea></label>
        <button type="submit">核验引文</button></form>{panel}
        <small>核验范围为本库收录版本的条文文字。个案适用需结合事实和事件日期。</small></main></html>"""
        return HTMLResponse(page, status_code=status, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'"})
