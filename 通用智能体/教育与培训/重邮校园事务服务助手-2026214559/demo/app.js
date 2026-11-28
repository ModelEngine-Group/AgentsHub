/* 校园事务演示：用确定性规则复现 Skill 流程与 MCP 工具调用轨迹。 */
(function () {
  'use strict';

  const DATA = window.CAMPUS_DATA || { course: {}, points: [], processes: [] };
  const POINTS = DATA.points || [];
  const PROCESSES = DATA.processes || [];
  const state = { lastPoint: null, traceCount: 0, lastMode: 'card' };
  const $ = (id) => document.getElementById(id);

  function escapeHtml(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, (ch) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    })[ch]);
  }

  function normalize(text) {
    return String(text || '').replace(/[\s，。；、（）()\[\]{}:：,./\\<>"'《》？?！!]+/g, ' ').trim().toLowerCase();
  }

  function bigrams(text) {
    const compact = normalize(text).replace(/\s+/g, '');
    const set = new Set();
    for (let i = 0; i < compact.length - 1; i += 1) set.add(compact.slice(i, i + 2));
    return set;
  }

  function locate(query, limit) {
    const grams = bigrams(query);
    const needle = normalize(query);
    const results = [];
    POINTS.forEach((point) => {
      let score = 0;
      if (needle.includes(point.id.toLowerCase())) score += 20;
      if (needle.includes(normalize(point.title))) score += 10;
      (point.keywords || []).forEach((kw) => {
        const kwNorm = normalize(kw);
        if (kwNorm && needle.includes(kwNorm)) score += 4;
        const shared = [...grams].filter((g) => kwNorm.includes(g)).length;
        score += shared * 2;
      });
      if (score >= 4) results.push({ id: point.id, title: point.title, chapter: point.chapter, page: point.page, score });
    });
    results.sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
    return { query, total: results.length, results: results.slice(0, limit || 3) };
  }

  function getOffice(pointId) {
    const p = POINTS.find((x) => x.id === pointId);
    return p ? { department: p.department, location: p.location, office_hour: p.office_hour, note: '演示数据，以学校官方通知为准。' } : { error: '未找到编号' };
  }

  function getMaterials(pointId) {
    const p = POINTS.find((x) => x.id === pointId);
    return p ? { materials: p.materials, common_gaps: [p.mistake], note: '演示数据，以学校官方通知为准。' } : { error: '未找到编号' };
  }

  function getProcess(point, query) {
    const byId = PROCESSES.find((x) => x.id === point.id);
    if (byId) return byId;
    return PROCESSES.find((x) => query.includes(x.name) || x.name.split('').some((c) => query.includes(c) && x.name.length <= 4)) || null;
  }

  function addTrace(name, input, output) {
    state.traceCount += 1;
    $('traceCount').textContent = state.traceCount + ' 次';
    const empty = $('traceList').querySelector('.empty-trace');
    if (empty) empty.remove();
    const item = document.createElement('div');
    item.className = 'trace-item';
    item.innerHTML = '<header><code>' + escapeHtml(name) + '</code><span>' + String(state.traceCount).padStart(2, '0') + '</span></header>' +
      '<pre>入参 ' + escapeHtml(JSON.stringify(input)) + '\n出参 ' + escapeHtml(JSON.stringify(output)) + '</pre>';
    $('traceList').prepend(item);
  }

  function addMessage(role, html) {
    const wrap = document.createElement('div');
    wrap.className = 'message ' + role;
    const avatar = document.createElement('div');
    avatar.className = 'avatar';
    avatar.textContent = role === 'user' ? '我' : '助';
    const bubble = document.createElement('div');
    bubble.className = 'bubble';
    bubble.innerHTML = html;
    wrap.appendChild(avatar);
    wrap.appendChild(bubble);
    $('messages').appendChild(wrap);
    $('messages').scrollTop = $('messages').scrollHeight;
  }

  function setSuggestions(items) {
    const box = $('suggestions');
    box.innerHTML = '';
    items.forEach((text) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = text;
      btn.addEventListener('click', () => send(text));
      box.appendChild(btn);
    });
  }

  function pointById(id) { return POINTS.find((p) => p.id === id); }

  function evidenceHtml(point) {
    return '<div class="evidence">依据：' + escapeHtml(point.chapter) + '，模拟手册第 ' + point.page + ' 页（演示数据，以学校官方通知为准） ' +
      '<button class="citation-btn" data-cite="' + escapeHtml(point.id) + '" type="button">查看事务详情</button></div>';
  }

  function renderCard(point, query) {
    const office = getOffice(point.id);
    const materials = getMaterials(point.id);
    addTrace('get_office_info', { topic_id: point.id }, { department: office.department, location: office.location });
    addTrace('check_material_list', { topic_id: point.id }, { count: materials.materials.length, common_gaps: materials.common_gaps[0] });
    addTrace('render_service_card', { topic_id: point.id, question: query.slice(0, 24) }, { ok: true });

    let body = '<h3>事务办理卡片 · ' + escapeHtml(point.id) + ' ' + escapeHtml(point.title) + '</h3>';
    body += '<p><b>你的问题</b>：' + escapeHtml(query.length > 42 ? query.slice(0, 42) + '…' : query) + '</p>';
    body += '<p><b>第一步</b>：' + escapeHtml(point.hints[0]) + '</p>';
    body += '<p><b>需要材料</b>：' + escapeHtml(materials.materials.join('、')) + '</p>';
    body += '<p><b>承办部门</b>：' + escapeHtml(office.department + ' · ' + office.location + ' · ' + office.office_hour) + '（模拟）</p>';
    body += evidenceHtml(point);
    body += '<p class="muted">下一步：回复「具体流程」查看分步路径，或告诉我你卡在哪一步。</p>';
    addMessage('assistant', body);
    state.lastPoint = point;
    state.lastMode = 'card';
    setSuggestions(['具体流程', '常见误区', '查看手册', '换一个问题']);
  }

  function renderProcess(point, label) {
    const process = getProcess(point, label);
    if (!process) {
      addTrace('get_process_steps', { topic_id: point.id }, { error: '暂无预置流程' });
      addMessage('assistant', '<h3>暂无预置流程</h3><p>这个事项没有预置的分步流程，我先给你第一步：' + escapeHtml(point.hints[0]) + '</p>' + evidenceHtml(point));
      setSuggestions(['需要材料', '查看手册', '换一个问题']);
      return;
    }
    addTrace('get_process_steps', { topic_id: process.id, name: process.name }, { steps: process.steps.length });
    let body = '<h3>分步办理 · ' + escapeHtml(process.name) + '</h3><ol>';
    process.steps.forEach((step) => { body += '<li>' + escapeHtml(step) + '</li>'; });
    body += '</ol><p class="muted">演示数据，以学校官方通知为准；不承诺审批结果。</p>' + evidenceHtml(point);
    addMessage('assistant', body);
    state.lastMode = 'process';
    setSuggestions(['常见误区', '需要材料', '换一个问题']);
  }

  function answerQuestion(query) {
    if (/身份证号|银行卡号|家庭住址/.test(query)) {
      addMessage('assistant', '<h3>提醒</h3><p>这类敏感信息请不要在对话中提供，建议通过学校官方渠道提交。我可以告诉你办理路径和材料清单。</p>');
      setSuggestions(['请假流程', '助学金材料', '校园卡补办']);
      return;
    }
    if (/帮我提交|替我办理|代我签字/.test(query)) {
      addMessage('assistant', '<h3>边界说明</h3><p>我不能代替你签字或提交申请。我可以给你分步路径、材料清单和承办部门，你自己完成提交会更稳妥。</p>');
      setSuggestions(['具体流程', '需要材料', '换一个问题']);
      return;
    }

    const located = locate(query, 3);
    addTrace('locate_service_topic', { query, limit: 3 }, { total: located.total, top: located.results[0] ? located.results[0].id : null });
    if (!located.results.length) {
      addMessage('assistant', '<h3>未在校园事务指南中检索到</h3><p>这个问题不在本演示知识库覆盖范围内，我不会编造规定。建议咨询对应部门或查阅学校官方通知。</p>');
      setSuggestions(['请假流程', '校园卡补办', '成绩复核']);
      state.lastPoint = null;
      return;
    }

    const point = pointById(located.results[0].id);
    addTrace('knowledge_base_search', { query: point.id + ' ' + point.title, top_k: 3 }, { chapter: point.chapter, page: point.page, hit: point.title });
    if (/流程|步骤|怎么走|怎么办|如何办/.test(query)) {
      renderProcess(point, query);
    } else {
      renderCard(point, query);
    }
  }

  function send(text) {
    const value = String(text || '').trim();
    if (!value) return;
    addMessage('user', escapeHtml(value));

    if (state.lastPoint) {
      if (/具体流程|流程|步骤/.test(value)) { renderProcess(state.lastPoint, state.lastPoint.title); return; }
      if (/常见误区|易错|注意/.test(value)) {
        addMessage('assistant', '<h3>常见误区 · ' + escapeHtml(state.lastPoint.id) + '</h3><p>' + escapeHtml(state.lastPoint.mistake) + '</p><p><b>参考结论</b>：' + escapeHtml(state.lastPoint.answer) + '</p>' + evidenceHtml(state.lastPoint));
        setSuggestions(['具体流程', '需要材料', '换一个问题']);
        return;
      }
      if (/需要材料|材料/.test(value)) {
        const materials = getMaterials(state.lastPoint.id);
        addTrace('check_material_list', { topic_id: state.lastPoint.id }, { count: materials.materials.length });
        addMessage('assistant', '<h3>材料清单 · ' + escapeHtml(state.lastPoint.id) + '</h3><ul>' + materials.materials.map((m) => '<li>' + escapeHtml(m) + '</li>').join('') + '</ul><p class="muted">' + escapeHtml(materials.common_gaps[0]) + '</p>' + evidenceHtml(state.lastPoint));
        setSuggestions(['具体流程', '常见误区', '换一个问题']);
        return;
      }
    }
    state.lastPoint = null;
    answerQuestion(value);
  }

  function showModal(id) {
    const point = pointById(id);
    if (!point) return;
    $('modalBody').innerHTML = '<h3>' + escapeHtml(point.id + ' ' + point.title) + '</h3>' +
      '<p class="muted">' + escapeHtml(point.chapter + ' · 模拟手册第 ' + point.page + ' 页（演示数据，以学校官方通知为准）') + '</p>' +
      '<p>' + escapeHtml(point.summary) + '</p>' +
      '<h4>要点</h4><ul>' + (point.key_points || []).map((x) => '<li>' + escapeHtml(x) + '</li>').join('') + '</ul>' +
      '<h4>常见误区</h4><p>' + escapeHtml(point.mistake) + '</p>' +
      '<h4>材料清单</h4><ul>' + (point.materials || []).map((x) => '<li>' + escapeHtml(x) + '</li>').join('') + '</ul>' +
      '<h4>承办部门</h4><p>' + escapeHtml(point.department + ' · ' + point.location + ' · ' + point.office_hour) + '（模拟）</p>' +
      '<h4>参考结论</h4><p>' + escapeHtml(point.answer) + '</p>';
    $('modal').classList.remove('hidden');
  }

  function init() {
    $('statPoints').textContent = POINTS.length;
    $('statProcesses').textContent = PROCESSES.length;
    const quick = ['校园卡丢了怎么办？', '请假要走什么流程？', '助学金申请需要哪些材料？', '成绩有异议怎么复核？', '宿舍没电了怎么办？'];
    const box = $('quickQuestions');
    quick.forEach((q) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = q;
      btn.addEventListener('click', () => send(q));
      box.appendChild(btn);
    });
    setSuggestions(['具体流程', '需要材料', '换一个问题']);

    $('chatForm').addEventListener('submit', (event) => {
      event.preventDefault();
      const input = $('userInput');
      send(input.value);
      input.value = '';
    });
    $('clearBtn').addEventListener('click', () => {
      $('messages').innerHTML = '';
      $('traceList').innerHTML = '<p class="empty-trace">发送问题后，这里会显示事项定位、部门查询、材料核对和流程工具的实际调用结果。</p>';
      state.traceCount = 0;
      state.lastPoint = null;
      $('traceCount').textContent = '0 次';
      addMessage('assistant', '<p>对话已清空。告诉我你要办什么事，我们从第一步开始。</p>');
    });
    $('messages').addEventListener('click', (event) => {
      const btn = event.target.closest('[data-cite]');
      if (btn) showModal(btn.getAttribute('data-cite'));
    });
    $('modalClose').addEventListener('click', () => $('modal').classList.add('hidden'));
    $('modal').addEventListener('click', (event) => {
      if (event.target === $('modal')) $('modal').classList.add('hidden');
    });
  }

  init();
})();
