---
name: locale-message-evidence
description: 将 ICU 消息目录的解析与变量检查结果整理成可定位的修复清单。
---

# 整理消息问题

确认哪份是源语言，哪份是待发布语言，调用 review_localization。原样传入两个 JSON 字符串。使用 JSON Pointer 定位嵌套键，语法错误带解析位置。保留命名参数及富文本标签名称。将 error 项与 review 项原样保留。不同语言的复数类别可以不同，具体显示效果需要实际语言环境确认。
