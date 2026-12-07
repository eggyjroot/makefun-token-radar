// Token Launch Radar dashboard (radar-4). Reads window.RADAR and renders the ranked board
// (expected value = P(launch) x size-curve conditional value), filters + sortable columns,
// a per-protocol drawer (odds contributions, bootstrap rank range, size-curve scatter,
// waterfall, net-of-carry verdict with per-hour and pool sensitivity, farm plan), a model
// sandbox that re-ranks live, the 758-protocol ledger, and the methodology receipts
// (held-out gates, term tests, calibration). No network: every byte shown is in data.js.
// The integrity strip recomputes the board in-page: odds from stored coefficients, the
// size curve for every conditional value, EV per row, the FNV board hash, rank contiguity,
// watchlist coverage, ledger completeness, and the temporal gate from stored predictions.
// Hash state (#detail=<slug>&farm=1, #seg=early, #signal=..., #sandbox=1) deep-links views.
(function () {
  'use strict';
  var DATA = window.RADAR;
  if (!DATA) return;
  var app = document.getElementById('board');
  var state = {
    q: '', category: 'all', chain: 'all', segment: 'all', signal: 'all',
    sort: 'implied', dir: -1, selected: null, sandbox: false, farmScroll: false,
    offsetW: 1, valueScale: 1, oddsW: 1,
  };
  function fmtUsd(n) {
    if (n === null || n === undefined || !isFinite(n)) return 'n/a';
    if (Math.abs(n) >= 1e9) return '$' + (n / 1e9).toFixed(2) + 'B';
    if (Math.abs(n) >= 1e6) return '$' + (n / 1e6).toFixed(1) + 'M';
    if (Math.abs(n) >= 1e3) return '$' + Math.round(n / 1e3) + 'K';
    return '$' + Math.round(n);
  }
  function fmtFull(n) { return '$' + Math.round(n).toLocaleString('en-US'); }
  function fmtPct(n) {
    if (n === null || n === undefined || !isFinite(n)) return 'n/a';
    return (n > 0 ? '+' : '') + n.toFixed(2) + '%';
  }
  function fmtAge(days) {
    if (days === null || days === undefined) return 'unknown';
    if (days >= 365) return (days / 365).toFixed(1) + 'y';
    return Math.max(0, Math.round(days)) + 'd';
  }
  function esc(s) {
    return String(s === null || s === undefined ? '' : s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }
  function el(tag, attrs, children) {
    var node = document.createElement(tag);
    if (attrs) for (var k in attrs) {
      if (k === 'text') node.textContent = attrs[k];
      else if (k === 'html') node.innerHTML = attrs[k];
      else if (k.slice(0, 2) === 'on') node.addEventListener(k.slice(2), attrs[k]);
      else node.setAttribute(k, attrs[k]);
    }
    (children || []).forEach(function (c) { if (c) node.appendChild(typeof c === 'string' ? document.createTextNode(c) : c); });
    return node;
  }
  // Conditional value: log10(cond) = a + b*log10(TVL) + offset.
  function condOf(row) {
    var m = row.model;
    var logPred = m.curve_a + m.curve_b * Math.log10(Math.max(1, row.tvl_usd)) + m.cat_offset * state.offsetW;
    return Math.max(1, Math.round(Math.pow(10, logPred) * state.valueScale));
  }
  // Recompute odds from stored coefficients, exactly as lib/model.ts (rates are stored training statistics).
  function round4(n) { return Math.round(n * 1e4) / 1e4; }
  function rawFeature(name, row) {
    var o = DATA.odds;
    var logAge = row.age_days === null ? o.age_median_log : Math.log1p(row.age_days);
    if (name === 'log10 TVL') return Math.log10(Math.max(1, row.tvl_usd));
    if (name === 'momentum tanh(7d/25)') return row.change_7d === null ? 0 : Math.tanh(row.change_7d / 25);
    if (name === 'log age') return logAge;
    if (name === 'chains') return Math.min(row.chains.length, 10);
    if (name === 'category launch rate') return row.model.cat_rate;
    if (name.indexOf('peer launch rate') === 0) return row.model.peer_rate;
    if (name === 'log age squared') return logAge * logAge;
    if (name === '7d missing') return row.change_7d === null ? 1 : 0;
    if (name === 'age missing') return row.age_days === null ? 1 : 0;
    return 0;
  }
  function oddsParts(row) {
    var o = DATA.odds;
    var x = [1], raw = [];
    o.features.forEach(function (name, i) {
      var v = rawFeature(name, row);
      raw.push(v);
      x.push(name === '7d missing' || name === 'age missing' ? v : (v - o.mean[i]) / o.sd[i]);
    });
    var z = 0, contrib = [];
    for (var j = 0; j < x.length; j++) { var c = x[j] * o.coef[j]; contrib.push(c); z += c; }
    return { z: z, p: round4(Math.min(0.9999, Math.max(0.0001, 1 / (1 + Math.exp(-z))))), contrib: contrib, raw: raw };
  }
  function evOf(row) {
    return Math.max(1, Math.round(Math.pow(oddsParts(row).p, state.oddsW) * condOf(row)));
  }
  function withDefaults(fn) {
    var saved = { o: state.offsetW, s: state.valueScale, w: state.oddsW };
    state.offsetW = 1; state.valueScale = 1; state.oddsW = 1;
    var out = fn();
    state.offsetW = saved.o; state.valueScale = saved.s; state.oddsW = saved.w;
    return out;
  }
  function modelCheck() {
    return withDefaults(function () {
      return DATA.rows.every(function (r) { return evOf(r) === r.implied_value_usd && oddsParts(r).p === r.p_launch; });
    });
  }
  function boardHash() {
    var canonical = DATA.rows.map(function (r) { return r.slug + '|' + r.rank + '|' + r.implied_value_usd + '|' + r.p_launch.toFixed(4); }).join(';');
    var h = 0x811c9dc5;
    for (var i = 0; i < canonical.length; i++) { h ^= canonical.charCodeAt(i); h = Math.imul(h, 0x01000193); }
    var hex = (h >>> 0).toString(16);
    while (hex.length < 8) hex = '0' + hex;
    return hex;
  }
  function aucBrier(y, p) {
    var n = y.length, pos = 0, i;
    for (i = 0; i < n; i++) pos += y[i];
    var order = p.map(function (v, k) { return { v: v, k: k }; }).sort(function (a, b) { return a.v - b.v; });
    var ranks = new Array(n), rankPos = 0, brier = 0;
    for (i = 0; i < n;) {
      var j = i;
      while (j + 1 < n && order[j + 1].v === order[i].v) j++;
      var avg = (i + j) / 2 + 1;
      for (var k2 = i; k2 <= j; k2++) ranks[order[k2].k] = avg;
      i = j + 1;
    }
    for (i = 0; i < n; i++) { if (y[i] === 1) rankPos += ranks[i]; brier += (p[i] - y[i]) * (p[i] - y[i]); }
    return { auc: pos > 0 && pos < n ? (rankPos - pos * (pos + 1) / 2) / (pos * (n - pos)) : 0.5, brier: n ? brier / n : 0 };
  }
  function integrityChecks() {
    var evOk = withDefaults(function () {
      return DATA.rows.filter(function (r) { return evOf(r) === r.implied_value_usd && oddsParts(r).p === r.p_launch; }).length;
    });
    var ranksOk = DATA.rows.every(function (r, i) { return r.rank === i + 1 && (i === 0 || DATA.rows[i - 1].implied_value_usd >= r.implied_value_usd); });
    var watchOk = DATA.rows.filter(function (r) { return r.on_watchlist; }).length;
    var t = DATA.validation.temporal;
    var recomputed = aucBrier(t.predictions.y, t.predictions.p);
    var gateOk = Math.abs(recomputed.auc - t.auc) < 0.0015 && Math.abs(recomputed.brier - t.brier) < 0.0015;
    var bracket = DATA.rows.filter(function (r) { return r.rank >= r.rank_p10 && r.rank <= r.rank_p90; }).length;
    var condOk = withDefaults(function () {
      return DATA.rows.filter(function (r) { return condOf(r) === r.conditional_value_usd; }).length;
    });
    var ledgerOk = DATA.ledger.length === DATA.snapshot_size && DATA.ledger_counts.reduce(function (a, l) { return a + l.n; }, 0) === DATA.snapshot_size;
    return [
      { ok: evOk === DATA.rows.length, html: 'arithmetic = board.json <b>' + evOk + '/' + DATA.rows.length + ' rows</b>' },
      { ok: condOk === DATA.rows.length, html: 'curve recomputed <b>' + condOk + '/' + DATA.rows.length + ' conditional values</b>' },
      { ok: ledgerOk, html: 'ledger <b>' + DATA.ledger.length + '/' + DATA.snapshot_size + ' protocols</b>' },
      { ok: boardHash() === DATA.integrity.board_hash, html: 'board hash <b>' + boardHash() + '</b>' },
      { ok: ranksOk, html: 'ranks 1–' + DATA.rows.length + ' contiguous <b>' + (ranksOk ? '✓' : '✗') + '</b>' },
      { ok: watchOk === DATA.watchlist_size, html: 'watchlist covered <b>' + watchOk + '/' + DATA.watchlist_size + '</b>' },
      { ok: gateOk, html: 'temporal gate <b>AUC ' + recomputed.auc.toFixed(3) + ' · Brier ' + recomputed.brier.toFixed(3) + '</b>' },
      { ok: bracket === DATA.rows.length, html: 'point rank in bootstrap p10–p90 <b>' + bracket + '/' + DATA.rows.length + '</b>' },
    ];
  }
  var categories = [], chains = [], signals = [];
  DATA.rows.forEach(function (r) {
    if (r.category && categories.indexOf(r.category) < 0) categories.push(r.category);
    r.chains.forEach(function (c) { if (chains.indexOf(c) < 0) chains.push(c); });
    r.signals.forEach(function (s) { if (signals.indexOf(s) < 0) signals.push(s); });
  });
  categories.sort(); chains.sort(); signals.sort();
  function visibleRows() {
    var q = state.q.trim().toLowerCase();
    var rows = DATA.rows.filter(function (r) {
      if (state.segment === 'watchlist' && !r.on_watchlist) return false;
      if (state.segment === 'early' && !r.below_floor) return false;
      if (state.segment === 'borderline' && !r.house_excluded) return false;
      if (state.category !== 'all' && r.category !== state.category) return false;
      if (state.chain !== 'all' && r.chains.indexOf(state.chain) < 0) return false;
      if (state.signal !== 'all' && r.signals.indexOf(state.signal) < 0) return false;
      if (q) {
        var hay = (r.name + ' ' + r.slug + ' ' + (r.category || '') + ' ' + r.chains.join(' ')).toLowerCase();
        if (hay.indexOf(q) < 0) return false;
      }
      return true;
    });
    var key = {
      implied: function (r) { return evOf(r); },
      rank: function (r) { return r.rank; },
      tvl: function (r) { return r.tvl_usd; },
      growth: function (r) { return r.change_7d === null ? -1e9 : r.change_7d; },
      age: function (r) { return r.age_days === null ? -1 : r.age_days; },
      multiple: function (r) { return r.model.category_multiple; },
      odds: function (r) { return r.p_launch; },
      carry: function (r) { return r.carry.net_usd; },
      confidence: function (r) { return r.confidence; },
    }[state.sort];
    rows.sort(function (a, b) { return (key(a) - key(b)) * state.dir || a.rank - b.rank; });
    return rows;
  }
  function tagClass(sig) {
    if (sig === 'Watchlist core' || sig === 'Positive carry') return 'tag core';
    if (sig === 'Early gem' || sig === 'High launch odds') return 'tag gem';
    if (sig.indexOf('Caution') === 0) return 'tag warn';
    return 'tag';
  }
  function verdictChip(r) {
    return '<span class="verdict ' + r.carry.verdict + '">' + esc(r.carry.verdict_label.split(' — ')[0]) + ' ' + (r.carry.net_usd >= 0 ? '+$' : '−$') + Math.abs(r.carry.net_usd) + '</span>';
  }
  function header() {
    var top = DATA.rows[0];
    var t = DATA.validation.temporal;
    var wrap = el('div');
    var topbar = el('div', { 'class': 'top' }, [
      el('div', { 'class': 'brand' }, [
        el('div', { 'class': 'radar', 'aria-hidden': 'true' }),
        el('div', {}, [
          el('h1', { html: 'Token Launch Radar <span class="thin">— who launches next?</span>' }),
          el('p', { 'class': 'sub', text: DATA.board_size + ' pre-token protocols ranked by expected value: logistic launch odds validated on held-out gates (temporal AUC ' + t.auc.toFixed(3) + ', Brier ' + t.brier.toFixed(3) + ') × a size-curve value fitted on the ' + DATA.calibration_comps + ' live-token protocols — held-out blind miss ×' + DATA.value_model.temporal.curve_blind_miss.toFixed(2) + ' vs ×' + DATA.value_model.temporal.baseline_blind_miss.toFixed(2) + ' for the median-multiple baseline. Rank 1: ' + top.name + ' at ' + fmtUsd(top.implied_value_usd) + ' expected value (' + Math.round(top.p_launch * 100) + '% launch odds × ' + fmtUsd(top.conditional_value_usd) + ' if it launches).' }),
        ]),
      ]),
      el('div', { 'class': 'snap', html: 'Snapshot <b>' + esc(DATA.as_of) + '</b> · DefiLlama<br>Model <b>' + esc(DATA.model_version) + '</b> · ' + (modelCheck() ? 'arithmetic matches board.json ✓' : 'model check pending') }),
    ]);
    wrap.appendChild(topbar);
    var farmCount = DATA.rows.filter(function (r) { return r.carry.verdict === 'farm'; }).length;
    var stats = el('div', { 'class': 'stats' });
    [
      [DATA.watchlist_size + ' / ' + DATA.watchlist_size, 'Watchlist', true],
      [String(DATA.board_size), 'Ranked by EV', false],
      [t.auc.toFixed(3), 'AUC temporal', true],
      [DATA.validation.category_holdout.auc.toFixed(3), 'AUC category', false],
      ['×' + DATA.value_model.temporal.curve_blind_miss.toFixed(2), 'Blind miss (held-out)', true],
      [String(farmCount), 'Farm verdicts', false],
    ].forEach(function (s) {
      stats.appendChild(el('div', { 'class': 'stat' + (s[2] ? ' hl' : '') }, [
        el('div', { 'class': 'v', text: s[0] }), el('div', { 'class': 'k', text: s[1] }),
      ]));
    });
    wrap.appendChild(stats);
    var strip = el('div', { 'class': 'integrity' });
    integrityChecks().forEach(function (c) {
      strip.appendChild(el('span', { 'class': 'ichk' + (c.ok ? '' : ' bad'), html: (c.ok ? '✓ ' : '✗ ') + c.html }));
    });
    wrap.appendChild(strip);
    var laneNames = { 'ranked': 'ranked by EV', 'already-trading': 'already trading (calibration)', 'set-aside-product': 'product class set aside', 'set-aside-name': 'name-screened set aside', 'set-aside-ambiguous': 'ambiguous record set aside' };
    var ledger = el('div', { 'class': 'ledger-strip', html: '<b>' + DATA.snapshot_size + ' protocols accounted for:</b> ' + DATA.ledger_counts.map(function (l) { return '<span>' + l.n + ' ' + esc(laneNames[l.lane] || l.lane) + '</span>'; }).join(' · ') + ' — every set-aside carries its reason in the ledger view.' });
    wrap.appendChild(ledger);
    return wrap;
  }
  function topTen() {
    var wrap = el('div');
    wrap.appendChild(el('div', { 'class': 'section-title', text: 'Top 10 by EV' }));
    var table = el('table', { 'class': 'board top10' });
    table.appendChild(el('thead', {}, [el('tr', {}, [
      el('th', { 'class': 'l', text: 'Rank' }), el('th', { 'class': 'l', text: 'Protocol' }),
      el('th', { text: 'P(launch)' }), el('th', { text: 'If launches' }), el('th', { text: 'Expected value' }), el('th', { text: 'Carry' }),
    ])]));
    var tbody = el('tbody');
    DATA.rows.slice(0, 10).forEach(function (r) {
      tbody.appendChild(el('tr', { tabindex: '0', onclick: function () { select(r.slug, true); } }, [
        el('td', { 'class': 'l', html: '<span class="rkcell">' + r.rank + '</span> <span class="pmeta">' + r.rank_p10 + '–' + r.rank_p90 + '</span>' }),
        el('td', { 'class': 'l', html: '<span class="pname">' + esc(r.name) + '</span><br><span class="pmeta">' + esc(r.category || 'Uncategorised') + ' · TVL ' + fmtUsd(r.tvl_usd) + '</span>' }),
        el('td', { 'class': 'num', text: Math.round(r.p_launch * 100) + '%' }),
        el('td', { 'class': 'num muted', text: fmtUsd(r.conditional_value_usd) }),
        el('td', { 'class': 'num ivbig', text: fmtUsd(r.implied_value_usd) }),
        el('td', { html: verdictChip(r) }),
      ]));
    });
    table.appendChild(tbody);
    wrap.appendChild(el('div', { 'class': 'tablewrap' }, [table]));
    return wrap;
  }
  function heroCard(r, label) {
    return el('button', { 'class': 'card', onclick: function () { select(r.slug, true); } }, [
      el('div', { 'class': 'rk', text: label + ' · #' + r.rank + ' (range ' + r.rank_p10 + '–' + r.rank_p90 + ')' }),
      el('h3', { text: r.name }),
      el('div', { 'class': 'iv', text: fmtUsd(r.implied_value_usd) + ' expected value' }),
      el('div', { 'class': 'meta', text: Math.round(r.p_launch * 100) + '% launch odds × ' + fmtUsd(r.conditional_value_usd) + ' if it launches · ' + (r.category || 'Uncategorised') + ' · TVL ' + fmtUsd(r.tvl_usd) }),
      el('div', { html: verdictChip(r) + ' ' + r.signals.map(function (s) { return '<span class="' + tagClass(s) + '">' + esc(s) + '</span>'; }).join('') }),
    ]);
  }
  function hero() {
    var wrap = el('div');
    wrap.appendChild(el('div', { 'class': 'section-title', text: 'Top signals' }));
    var grid = el('div', { 'class': 'hero' });
    DATA.rows.slice(0, 3).forEach(function (r) { grid.appendChild(heroCard(r, 'Top value')); });
    wrap.appendChild(grid);
    var gems = DATA.rows.filter(function (r) { return r.below_floor; }).slice(0, 3);
    wrap.appendChild(el('div', { 'class': 'section-title', text: 'Early gems — below $50M' }));
    var grid2 = el('div', { 'class': 'hero' });
    gems.forEach(function (r) { grid2.appendChild(heroCard(r, 'Early find')); });
    wrap.appendChild(grid2);
    return wrap;
  }
  function selectBox(id, label, options, value, onchange) {
    var sel = el('select', { id: id, onchange: function (e) { onchange(e.target.value); } });
    options.forEach(function (o) {
      var opt = el('option', { value: o[0], text: o[1] });
      if (o[0] === value) opt.setAttribute('selected', 'selected');
      sel.appendChild(opt);
    });
    return el('div', {}, [el('label', { 'for': id, text: label }), sel]);
  }
  function controls(count) {
    var wrap = el('div', { 'class': 'controls controls-anchor' });
    var search = el('input', { type: 'search', id: 'q', placeholder: 'Search', value: state.q,
      oninput: function (e) { state.q = e.target.value; render(); } });
    wrap.appendChild(el('div', {}, [el('label', { 'for': 'q', text: 'Search' }), search]));
    wrap.appendChild(selectBox('cat', 'Category', [['all', 'All categories']].concat(categories.map(function (c) { return [c, c]; })), state.category,
      function (v) { state.category = v; render(); }));
    wrap.appendChild(selectBox('chain', 'Chain', [['all', 'All chains']].concat(chains.map(function (c) { return [c, c]; })), state.chain,
      function (v) { state.chain = v; render(); }));
    var seg = el('div', { 'class': 'seg', role: 'group' });
    [['all', 'All ranked'], ['watchlist', 'Watchlist core'], ['early', 'Early radar'], ['borderline', 'House-excluded'], ['live', 'Already trading'], ['ledger', '758 ledger']].forEach(function (s) {
      seg.appendChild(el('button', { 'aria-pressed': String(state.segment === s[0]), onclick: function () { state.segment = s[0]; render(); } }, [s[1]]));
    });
    wrap.appendChild(el('div', {}, [el('label', { text: 'Segment' }), seg]));
    var chipBox = el('div', { 'class': 'chips' });
    ['all'].concat(signals).forEach(function (s) {
      chipBox.appendChild(el('button', { 'class': 'chip', 'aria-pressed': String(state.signal === s),
        onclick: function () { state.signal = s; render(); } }, [s === 'all' ? 'Any signal' : s]));
    });
    wrap.appendChild(el('div', {}, [el('label', { text: 'Signal' }), chipBox]));
    wrap.appendChild(el('div', {}, [el('label', { text: 'Model sandbox' }),
      el('button', { 'class': 'chip', 'aria-pressed': String(state.sandbox), onclick: function () { state.sandbox = !state.sandbox; render(); } }, [state.sandbox ? 'Sandbox on' : 'Open sandbox'])]));
    wrap.appendChild(el('div', { 'class': 'count', text: count + ' rows · click a row for its farm plan' }));
    return wrap;
  }
  function sandboxPanel() {
    var panel = el('div', { 'class': 'panel' });
    panel.appendChild(el('h2', { text: 'Model sandbox' }));
    panel.appendChild(el('p', { 'class': 'muted small', text: 'Re-sorts live from the stored curve and odds coefficients. Defaults (offsets ×1.00, value ×1.00, odds weight 1.00) reproduce board.json exactly; odds weight 0 ranks by conditional value alone; offsets 0 prices every category on the global curve.' }));
    var grid = el('div', { 'class': 'sliders' });
    function slider(label, min, max, step, value, fmt, onchange) {
      var out = el('output', { text: fmt(value) });
      var input = el('input', { type: 'range', min: min, max: max, step: step, value: value,
        oninput: function (e) { var v = parseFloat(e.target.value); out.textContent = fmt(v); onchange(v); } });
      var head = el('div', { 'class': 'slider-head' }, [el('label', { text: label }), out]);
      return el('div', {}, [head, input]);
    }
    grid.appendChild(slider('Offset weight', 0, 1.5, 0.05, state.offsetW, function (v) { return '×' + v.toFixed(2); }, function (v) { state.offsetW = v; renderTableOnly(); }));
    grid.appendChild(slider('Curve value scale', 0.5, 2, 0.05, state.valueScale, function (v) { return '×' + v.toFixed(2); }, function (v) { state.valueScale = v; renderTableOnly(); }));
    grid.appendChild(slider('Odds weight (EV = p^w × value)', 0, 1.5, 0.05, state.oddsW, function (v) { return v.toFixed(2); }, function (v) { state.oddsW = v; renderTableOnly(); }));
    panel.appendChild(grid);
    return panel;
  }
  // Bear/base/bull on a log scale padded 25% past each end.
  function bandPos(bear, base, bull) {
    var lo = Math.log10(Math.max(1, bear)) - 0.25;
    var hi = Math.log10(Math.max(1, bull)) + 0.25;
    var pos = function (v) { return Math.max(0, Math.min(100, (Math.log10(Math.max(1, v)) - lo) / (hi - lo) * 100)); };
    return [pos(bear), pos(base), pos(bull)];
  }
  function th(label, key, cls) {
    var arrow = state.sort === key ? (state.dir < 0 ? ' ↓' : ' ↑') : '';
    return el('th', { 'class': cls || '' }, [el('button', { onclick: function () {
      if (state.sort === key) state.dir *= -1; else { state.sort = key; state.dir = key === 'rank' ? 1 : -1; }
      render();
    } }, [label + arrow])]);
  }
  function boardTable(rows) {
    var wrap = el('div', { 'class': 'tablewrap' });
    if (rows.length === 0) { wrap.appendChild(el('div', { 'class': 'empty', text: 'No protocol matches these filters. Loosen one.' })); return wrap; }
    var maxIv = Math.max.apply(null, rows.map(evOf));
    var table = el('table', { 'class': 'board' });
    table.appendChild(el('thead', {}, [el('tr', {}, [
      th('Rank', 'rank', 'l'), th('Protocol', 'rank', 'l'), th('TVL', 'tvl'), th('7d', 'growth'),
      th('P(launch)', 'odds'), th('EV', 'implied'), th('If launches', 'multiple'), el('th', { text: 'Bear–bull' }), th('Carry', 'carry'), th('Evidence', 'confidence'),
    ])]));
    var tbody = el('tbody');
    rows.forEach(function (r) {
      var iv = evOf(r);
      var bp = bandPos(r.bear_value_usd, iv, r.bull_value_usd);
      var bandLo = bp[0], bandBase = bp[1], bandHi = bp[2];
      var tr = el('tr', { 'class': state.selected === r.slug ? 'sel' : '', tabindex: '0',
        onclick: function () { select(r.slug, true); },
        onkeydown: function (e) { if (e.key === 'Enter') select(r.slug, true); } }, [
        el('td', { 'class': 'l', html: '<span class="rkcell">' + r.rank + '</span><br><span class="pmeta">' + r.rank_p10 + '–' + r.rank_p90 + '</span>' }),
        el('td', { 'class': 'l', html: '<span class="pname">' + esc(r.name) + '</span>' + (r.house_excluded ? ' <span class="tag bord">house-excluded</span>' : '') + '<br><span class="pmeta">' + esc(r.category || 'Uncategorised') + ' · ' + esc(r.chains.slice(0, 3).join(', ')) + (r.chains.length > 3 ? ' +' + (r.chains.length - 3) : '') + '</span>' }),
        el('td', { 'class': 'num', text: fmtUsd(r.tvl_usd) }),
        el('td', { 'class': 'num ' + ((r.change_7d || 0) >= 0 ? 'pos' : 'neg'), text: fmtPct(r.change_7d) }),
        el('td', { html: '<span class="pbar"><i style="width:' + Math.round(r.p_launch * 100) + '%"></i></span><span class="num">' + Math.round(r.p_launch * 100) + '%</span>' }),
        el('td', {}, [el('div', { 'class': 'ivcell' }, [
          el('span', { 'class': 'bar', html: '<i style="width:' + Math.max(2, iv / maxIv * 100).toFixed(1) + '%"></i>' }),
          el('span', { 'class': 'num', text: fmtUsd(iv) }),
        ])]),
        el('td', { 'class': 'num muted', text: fmtUsd(condOf(r)) }),
        el('td', {}, [el('span', { 'class': 'band', html: '<i style="left:' + bandLo.toFixed(1) + '%;width:' + Math.max(2, bandHi - bandLo).toFixed(1) + '%"></i><b style="left:' + bandBase.toFixed(1) + '%"></b>' })]),
        el('td', { html: verdictChip(r) }),
        el('td', { html: '<span class="grade ' + r.confidence_grade + '">' + r.confidence_grade + '</span> <span class="num muted">' + r.confidence + '</span>' }),
      ]);
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    wrap.appendChild(table);
    return wrap;
  }
  function liveTable() {
    var wrap = el('div', { 'class': 'tablewrap' });
    var table = el('table', { 'class': 'board' });
    table.appendChild(el('thead', {}, [el('tr', {}, [
      el('th', { 'class': 'l', text: 'Protocol (trades)' }), el('th', { text: 'Mcap' }), el('th', { text: 'TVL' }), el('th', { text: 'Mcap / TVL' }), el('th', { text: '7d' }),
    ])]));
    var tbody = el('tbody');
    DATA.live.forEach(function (r) {
      tbody.appendChild(el('tr', {}, [
        el('td', { 'class': 'l', html: '<span class="pname">' + esc(r.name) + '</span><br><span class="pmeta">' + esc(r.category || 'Uncategorised') + ' · ' + esc(r.chains.slice(0, 3).join(', ')) + '</span>' }),
        el('td', { 'class': 'num', text: fmtUsd(r.mcap_usd) }),
        el('td', { 'class': 'num', text: fmtUsd(r.tvl_usd) }),
        el('td', { 'class': 'num', text: r.multiple.toFixed(2) + '×' }),
        el('td', { 'class': 'num ' + ((r.change_7d || 0) >= 0 ? 'pos' : 'neg'), text: fmtPct(r.change_7d) }),
      ]));
    });
    table.appendChild(tbody);
    wrap.appendChild(table);
    return wrap;
  }
  function ledgerTable() {
    var q = state.q.trim().toLowerCase();
    var rows = DATA.ledger.filter(function (l) {
      return !q || (l.name + ' ' + l.slug + ' ' + l.lane).toLowerCase().indexOf(q) >= 0;
    });
    var wrap = el('div', { 'class': 'tablewrap' });
    var table = el('table', { 'class': 'board' });
    table.appendChild(el('thead', {}, [el('tr', {}, [
      el('th', { 'class': 'l', text: 'Protocol' }), el('th', { 'class': 'l', text: 'Lane' }), el('th', { text: 'TVL' }), el('th', { 'class': 'l', text: 'Reason' }),
    ])]));
    var tbody = el('tbody');
    rows.slice(0, 150).forEach(function (l) {
      tbody.appendChild(el('tr', {}, [
        el('td', { 'class': 'l', html: '<span class="pname">' + esc(l.name) + '</span>' }),
        el('td', { 'class': 'l', html: '<span class="tag">' + esc(l.lane) + '</span>' }),
        el('td', { 'class': 'num', text: fmtUsd(l.tvl_usd) }),
        el('td', { 'class': 'l pmeta', text: l.reason }),
      ]));
    });
    table.appendChild(tbody);
    wrap.appendChild(table);
    wrap.appendChild(el('div', { 'class': 'muted small', text: 'Showing ' + Math.min(150, rows.length) + ' of ' + rows.length + ' rows — search narrows the ledger. Lanes: ' + DATA.ledger_counts.map(function (l) { return l.n + ' ' + l.lane; }).join(' · ') + '.' }));
    return wrap;
  }
  function methodology() {
    var panel = el('div', { 'class': 'panel', id: 'method' });
    panel.appendChild(el('h2', { text: 'How the radar prices a launch' }));
    panel.appendChild(el('p', { 'class': 'formula', text: 'expected value = P(launch) × 10^(a + b·log10 TVL + category offset),  a = ' + DATA.value_model.a.toFixed(2) + ', b = ' + DATA.value_model.b.toFixed(2) + ' (Huber fit on ' + DATA.value_model.comps + ' live-token protocols)' }));
    var cols = el('div', { 'class': 'cols' });
    var left = el('div');
    left.appendChild(el('h3', { text: 'Launch odds' }));
    var o = DATA.odds, v = DATA.validation;
    left.appendChild(el('p', { 'class': 'muted', text: 'P(launch) is a logistic model on the snapshot: of ' + o.universe_n + ' screened protocols, ' + o.positives + ' already have a token (' + o.excluded_ambiguous + ' tracked-token/no-mcap excluded — outcome unobservable). Feature sets race below on held-out gates that never train on test rows: temporal (70/30 by date), category (each held out), 5-fold CV.' }));
    var gates = el('table', { 'class': 'mini' });
    gates.appendChild(el('thead', {}, [el('tr', {}, ['Gate', 'n', 'Pos', 'AUC', 'Brier', 'Naive', 'Log-loss'].map(function (h) { return el('th', { text: h }); }))]));
    var gb = el('tbody');
    [['In-sample (reference only)', v.in_sample], ['Temporal holdout (split ' + v.temporal.split_date + ')', v.temporal], ['Category holdout (' + v.category_holdout.categories_tested + ' categories)', v.category_holdout], ['5-fold cross-validation', v.cv5]].forEach(function (g) {
      gb.appendChild(el('tr', {}, [
        el('td', { text: g[0] }), el('td', { 'class': 'num', text: String(g[1].n) }),
        el('td', { 'class': 'num', text: String(g[1].positives) }),
        el('td', { 'class': 'num', text: g[1].auc.toFixed(3) }),
        el('td', { 'class': 'num', text: g[1].brier.toFixed(3) }),
        el('td', { 'class': 'num', text: (g[1].base_rate * (1 - g[1].base_rate)).toFixed(3) }),
        el('td', { 'class': 'num', text: g[1].log_loss.toFixed(3) }),
      ]));
    });
    gates.appendChild(gb);
    left.appendChild(gates);
    left.appendChild(el('p', { 'class': 'muted small', text: 'Naive Brier = always predicting the base rate; every held-out gate beats it. Temporal positives: only ' + v.temporal.positives + ', so its AUC is noisy (bootstrap 90% interval ' + v.calibration.auc_ci90[0].toFixed(2) + '–' + v.calibration.auc_ci90[1].toFixed(2) + '); category is the sterner gate. Calibration: ECE ' + v.calibration.ece.toFixed(3) + ', slope ' + v.calibration.slope.toFixed(2) + ' (1.00 perfect); predicted vs observed: ' + v.temporal.calibration_bins.filter(function (b) { return b.n > 0; }).map(function (b) { return b.bin + ' → ' + Math.round(b.observed * 100) + '% (n=' + b.n + ')'; }).join(' · ') + '.' }));
    left.appendChild(el('h3', { text: 'Feature sets raced' }));
    var cand = el('table', { 'class': 'mini' });
    cand.appendChild(el('thead', {}, [el('tr', {}, ['Set', 'T-AUC', 'T-Brier', 'C-AUC', 'C-Brier', 'Ships'].map(function (h) { return el('th', { text: h }); }))])); 
    var cdb = el('tbody');
    o.candidates.forEach(function (c) {
      cdb.appendChild(el('tr', {}, [
        el('td', { text: c.name }), el('td', { 'class': 'num', text: c.temporal_auc.toFixed(3) }),
        el('td', { 'class': 'num', text: c.temporal_brier.toFixed(3) }),
        el('td', { 'class': 'num', text: c.category_auc.toFixed(3) }),
        el('td', { 'class': 'num', text: c.category_brier.toFixed(3) }),
        el('td', { text: c.kept ? '✓ ships' : '—' }),
      ]));
    });
    cand.appendChild(cdb);
    left.appendChild(cand);
    left.appendChild(el('p', { 'class': 'muted small', text: 'Rule, stated before the race: ship the set minimising temporal + category Brier. Peer launch rate won temporal, lost category — it does not ship. The table is the receipt.' }));
    left.appendChild(el('h3', { text: 'Value: fitted size curve' }));
    var vm = DATA.value_model;
    left.appendChild(el('p', { 'class': 'muted', text: 'Conditional value: log10(mcap) = a + b·log10(TVL) + category offset, Huber-fitted on ' + vm.comps + ' live-token protocols (b = ' + vm.b.toFixed(2) + ': value grows slower than TVL). Offsets shrink by sample size. Blind miss = median multiplicative error held out.' }));
    var vt = el('table', { 'class': 'mini' });
    vt.appendChild(el('thead', {}, [el('tr', {}, ['Gate', 'n', 'Base RMSE', 'Curve RMSE', 'Base miss', 'Curve miss'].map(function (h) { return el('th', { text: h }); }))])); 
    var vtb = el('tbody');
    [['Temporal holdout', vm.temporal], ['Category holdout', vm.category]].forEach(function (g) {
      vtb.appendChild(el('tr', {}, [
        el('td', { text: g[0] }), el('td', { 'class': 'num', text: String(g[1].n) }),
        el('td', { 'class': 'num', text: g[1].baseline_rmse.toFixed(3) }),
        el('td', { 'class': 'num', text: g[1].curve_rmse.toFixed(3) }),
        el('td', { 'class': 'num', text: '×' + g[1].baseline_blind_miss.toFixed(2) }),
        el('td', { 'class': 'num', text: '×' + g[1].curve_blind_miss.toFixed(2) }),
      ]));
    });
    vt.appendChild(vtb);
    left.appendChild(vt);
    var tt = el('table', { 'class': 'mini' });
    tt.appendChild(el('thead', {}, [el('tr', {}, ['Term', 'T-RMSE', 'C-RMSE', 'Verdict'].map(function (h) { return el('th', { text: h }); }))])); 
    var ttb = el('tbody');
    vm.terms.forEach(function (t) {
      ttb.appendChild(el('tr', {}, [
        el('td', { text: t.name }), el('td', { 'class': 'num', text: t.temporal_rmse.toFixed(3) }),
        el('td', { 'class': 'num', text: t.category_rmse.toFixed(3) }),
        el('td', { text: t.kept ? '✓ kept' : 'dropped' }),
      ]));
    });
    tt.appendChild(ttb);
    left.appendChild(tt);
    left.appendChild(el('p', { 'class': 'muted small', text: 'A term ships only if it lowers RMSE on BOTH gates (curve alone: ' + vm.temporal.curve_rmse.toFixed(3) + ' / ' + vm.category.curve_rmse.toFixed(3) + '). The hand-set growth, track-record and chain multipliers fail and are dropped from value — they still move the odds, where they pass. Bear/bull = residual quantiles (p25 ' + vm.residual_q25.toFixed(2) + ', p75 ' + vm.residual_q75.toFixed(2) + ' log10), shrunk per category.' }));
    var right = el('div');
    right.appendChild(el('h3', { text: 'Rank ranges' }));
    right.appendChild(el('p', { 'class': 'muted', text: 'Every rank carries a p10–p90 range from ' + DATA.bootstrap.reps + ' seeded bootstrap replicates: resample odds rows and comparables, refit curve and odds, re-rank. P(top-10)/P(top-40) come from the same replicates; the point rank sits inside its range for ' + Math.round(DATA.integrity.rank_bracket_share * 100) + '% of rows.' }));
    right.appendChild(el('h3', { text: 'Farm verdicts are net of carry' }));
    var ca = DATA.carry_assumptions;
    right.appendChild(el('p', { 'class': 'muted', text: 'Expected reward = P(launch) × ' + Math.round(ca.alloc_share * 100) + '% farmer allocation × conditional value × your share of a pool at ' + Math.round(ca.pool_share_of_tvl * 100) + '% of TVL (share capped ' + Math.round(ca.share_cap * 100) + '%), minus gas, capital at ' + Math.round(ca.capital_apy * 100) + '% APY, time at $' + ca.time_rate_usd + '/hour. Verdicts: farm (net ≥ $40), marginal (−$30..$40), skip (<−$30). Each drawer prints break-even odds, net/hour, pool half/double sensitivity.' }));
    right.appendChild(el('h3', { text: 'Worked example' }));
    var r1 = DATA.rows[0];
    right.appendChild(el('p', { 'class': 'formula', text: '10^(' + r1.model.curve_a.toFixed(2) + ' + ' + r1.model.curve_b.toFixed(2) + '·log10(' + fmtUsd(r1.tvl_usd) + ') + ' + r1.model.cat_offset.toFixed(2) + ' ' + (r1.category || 'global') + ' offset) = ' + fmtUsd(r1.conditional_value_usd) + ' if it launches (' + r1.model.category_multiple.toFixed(2) + '× TVL); × ' + r1.p_launch.toFixed(2) + ' odds = ' + fmtUsd(r1.implied_value_usd) + ' EV' }));
    right.appendChild(el('h3', { text: 'All ' + DATA.snapshot_size + ' protocols, accounted for' }));
    right.appendChild(el('p', { 'class': 'muted', text: 'The ledger lists every protocol with lane and reason: ' + DATA.ledger_counts.map(function (l) { return l.n + ' ' + l.lane; }).join(' · ') + '. Nothing silently dropped; the ' + DATA.calibration_comps + ' already-trading protocols calibrate the curve, never ranked.' }));
    right.appendChild(el('div', { 'class': 'note', text: 'Reading honestly: "records no token" is DefiLlama\u2019s record as of ' + DATA.as_of + ', not proof none exists. ' + DATA.borderline_size + ' ranked protocols sit above the $50M floor outside the watchlist; flagged house-excluded, their plans start with verification. P(launch) is a propensity, not a dated prediction. EV is a model, not a promise.' }));
    cols.appendChild(left); cols.appendChild(right);
    panel.appendChild(cols);
    return panel;
  }
  function scatterSvg(r) {
    var W = 520, H = 290, L = 52, Rr = 12, T = 12, B = 34;
    var x0 = 6.6, x1 = 10.2, y0 = 5.4, y1 = 10.4;
    var X = function (v) { return L + (Math.log10(Math.max(1, v)) - x0) / (x1 - x0) * (W - L - Rr); };
    var Y = function (v) { return H - B - (Math.log10(Math.max(1, v)) - y0) / (y1 - y0) * (H - T - B); };
    var s = '<svg class="scatter" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Size curve">';
    [7, 8, 9, 10].forEach(function (g) {
      s += '<line x1="' + X(Math.pow(10, g)) + '" y1="' + T + '" x2="' + X(Math.pow(10, g)) + '" y2="' + (H - B) + '" class="grid"/>';
      s += '<text x="' + X(Math.pow(10, g)) + '" y="' + (H - 18) + '" class="ax" text-anchor="middle">' + fmtUsd(Math.pow(10, g)) + '</text>';
    });
    [6, 7, 8, 9, 10].forEach(function (g) {
      s += '<line x1="' + L + '" y1="' + Y(Math.pow(10, g)) + '" x2="' + (W - Rr) + '" y2="' + Y(Math.pow(10, g)) + '" class="grid"/>';
      s += '<text x="' + (L - 6) + '" y="' + (Y(Math.pow(10, g)) + 3) + '" class="ax" text-anchor="end">' + fmtUsd(Math.pow(10, g)) + '</text>';
    });
    var lx1 = Math.pow(10, x0), lx2 = Math.pow(10, x1);
    var ly = function (tvl) { return Math.pow(10, r.model.curve_a + r.model.curve_b * Math.log10(tvl) + r.model.cat_offset); };
    s += '<line x1="' + X(lx1) + '" y1="' + Y(ly(lx1)) + '" x2="' + X(lx2) + '" y2="' + Y(ly(lx2)) + '" class="curve"/>';
    DATA.comps.forEach(function (c) {
      var same = (c.category || 'Uncategorised') === (r.category || 'Uncategorised');
      s += '<circle cx="' + X(c.tvl_usd).toFixed(1) + '" cy="' + Y(c.mcap_usd).toFixed(1) + '" r="' + (same ? 3.4 : 2.2) + '" class="' + (same ? 'dot same' : 'dot') + '"/>';
    });
    s += '<circle cx="' + X(r.tvl_usd).toFixed(1) + '" cy="' + Y(r.conditional_value_usd).toFixed(1) + '" r="7" class="ring"/>';
    s += '<circle cx="' + X(r.tvl_usd).toFixed(1) + '" cy="' + Y(r.conditional_value_usd).toFixed(1) + '" r="2.6" class="core"/>';
    s += '<text x="' + Math.min(W - 150, X(r.tvl_usd) + 10) + '" y="' + Math.max(16, Y(r.conditional_value_usd) - 8) + '" class="lab2">' + esc(r.name) + ' · ' + fmtUsd(r.conditional_value_usd) + '</text>';
    s += '<text x="' + (W - Rr) + '" y="' + (H - 4) + '" class="ax" text-anchor="end">mcap ↑ · TVL →</text>';
    s += '</svg>';
    return el('div', { html: s });
  }
  function select(slug, push) {
    state.selected = slug;
    if (push) history.replaceState(null, '', '#detail=' + slug);
    render();
  }
  function closeDrawer() { state.selected = null; history.replaceState(null, '', '#'); render(); }
  function drawer(r) {
    var frag = document.createDocumentFragment();
    frag.appendChild(el('div', { 'class': 'scrim', onclick: closeDrawer }));
    var d = el('aside', { 'class': 'drawer', role: 'dialog', 'aria-label': r.name });
    d.appendChild(el('button', { 'class': 'close', onclick: closeDrawer }, ['Close ✕']));
    d.appendChild(el('div', { 'class': 'rk num', text: 'RANK #' + r.rank + ' · ' + (r.on_watchlist ? 'WATCHLIST' : r.house_excluded ? 'HOUSE-EXCL.' : 'EARLY') }));
    d.appendChild(el('h2', { text: r.name }));
    d.appendChild(el('div', { 'class': 'muted', text: (r.category || 'Uncategorised') + ' · ' + r.chains.join(', ') + ' · no token recorded ' + DATA.as_of }));
    d.appendChild(el('div', { html: r.signals.map(function (s) { return '<span class="' + tagClass(s) + '">' + esc(s) + '</span>'; }).join('') + ' <span class="grade ' + r.confidence_grade + '">Evidence ' + r.confidence_grade + ' · ' + r.confidence + '/100</span>' }));
    d.appendChild(el('div', { 'class': 'bigiv', text: fmtFull(r.implied_value_usd) }));
    d.appendChild(el('div', { 'class': 'muted small', text: 'expected value = ' + Math.round(r.p_launch * 100) + '% launch odds × ' + fmtUsd(r.conditional_value_usd) + ' if it launches. Band: the curve\u2019s residual quantiles for this category, scaled by the same odds:' }));
    var bp = bandPos(r.bear_value_usd, r.implied_value_usd, r.bull_value_usd);
    var lo = bp[0], base = bp[1], hi = bp[2];
    d.appendChild(el('div', { 'class': 'bandbig', html: '<i style="left:' + lo.toFixed(1) + '%;width:' + Math.max(2, hi - lo).toFixed(1) + '%"></i><b style="left:' + base.toFixed(1) + '%"></b>' }));
    d.appendChild(el('div', { 'class': 'bandlabels', html: '<span>Bear ' + fmtUsd(r.bear_value_usd) + '</span><span>Base ' + fmtUsd(r.implied_value_usd) + '</span><span>Bull ' + fmtUsd(r.bull_value_usd) + '</span>' }));
    d.appendChild(el('h3', { text: 'Launch odds' }));
    var odds = oddsParts(r);
    d.appendChild(el('div', { html: '<span class="bigp">' + Math.round(r.p_launch * 100) + '%</span> <span class="muted">modelled launch probability (temporal-gate AUC ' + DATA.validation.temporal.auc.toFixed(3) + '). Contributions to the log-odds:</span>' }));
    var ot = el('table', { 'class': 'mini' });
    ot.appendChild(el('thead', {}, [el('tr', {}, ['Feature', 'Value', 'Contrib.'].map(function (h) { return el('th', { text: h }); }))]));
    var ob = el('tbody');
    function featVal(name) {
      if (name === 'log10 TVL') return fmtUsd(r.tvl_usd);
      if (name === 'momentum tanh(7d/25)') return fmtPct(r.change_7d);
      if (name === 'log age') return fmtAge(r.age_days);
      if (name === 'chains') return String(r.chains.length);
      if (name === 'category launch rate') return Math.round(r.model.cat_rate * 100) + '% of category';
      if (name.indexOf('peer launch rate') === 0) return Math.round(r.model.peer_rate * 100) + '% of peers';
      if (name === 'log age squared') return fmtAge(r.age_days) + ' squared';
      if (name === '7d missing') return r.change_7d === null ? 'missing' : 'reported';
      if (name === 'age missing') return r.age_days === null ? 'missing' : 'reported';
      return '';
    }
    DATA.odds.features.forEach(function (f, i) {
      var c = odds.contrib[i + 1];
      ob.appendChild(el('tr', {}, [
        el('td', { text: f }), el('td', { 'class': 'num', text: featVal(f) }),
        el('td', { 'class': 'num ' + (c >= 0 ? 'pos' : 'neg'), text: (c >= 0 ? '+' : '') + c.toFixed(2) }),
      ]));
    });
    ot.appendChild(ob);
    d.appendChild(ot);
    d.appendChild(el('p', { 'class': 'muted small', text: 'Intercept ' + DATA.odds.coef[0].toFixed(2) + ' + contributions = log-odds ' + odds.z.toFixed(2) + ' → ' + Math.round(r.p_launch * 100) + '%, recomputed here from stored coefficients.' }));
    d.appendChild(el('h3', { text: 'Rank range — bootstrap' }));
    var n = DATA.rows.length;
    var rp = function (x) { return ((x - 1) / Math.max(1, n - 1) * 100).toFixed(1); };
    d.appendChild(el('div', { 'class': 'rkrange', html: '<i style="left:' + rp(r.rank_p10) + '%;width:' + Math.max(1.5, rp(r.rank_p90) - rp(r.rank_p10)) + '%"></i><em style="left:' + rp(r.rank_p50) + '%"></em><b style="left:' + rp(r.rank) + '%"></b>' }));
    d.appendChild(el('div', { 'class': 'bandlabels', html: '<span>p10 #' + r.rank_p10 + '</span><span>median #' + r.rank_p50 + '</span><span>point #' + r.rank + '</span><span>p90 #' + r.rank_p90 + '</span>' }));
    d.appendChild(el('p', { 'class': 'muted small', text: DATA.bootstrap.reps + ' replicates: P(top-10) ' + Math.round(r.p_top10 * 100) + '%, P(top-40) ' + Math.round(r.p_top40 * 100) + '%; EV range ' + fmtUsd(r.ev_p10_usd) + '–' + fmtUsd(r.ev_p90_usd) + ' (p10–p90).' }));
    d.appendChild(el('h3', { 'class': 'curve-anchor', text: 'On the size curve' }));
    d.appendChild(scatterSvg(r));
    d.appendChild(el('p', { 'class': 'muted small', text: 'Each dot is a live-token comparable (log TVL vs log market cap); teal shares this category. The line is the fitted curve with this category\u2019s offset; the ring is this protocol\u2019s conditional value.' }));
    d.appendChild(el('h3', { text: 'Model waterfall' }));
    var wf = el('div', { 'class': 'wf' });
    var steps = [
      ['TVL', fmtUsd(r.tvl_usd), 100],
      ['size curve: ' + r.model.curve_a.toFixed(2) + ' + ' + r.model.curve_b.toFixed(2) + '·log10(TVL)', fmtUsd(Math.pow(10, r.model.curve_a + r.model.curve_b * Math.log10(Math.max(1, r.tvl_usd)))), 100],
      ['+ ' + (r.category || 'global') + ' offset (' + r.model.category_comps + ' comps, shrunk)', (r.model.cat_offset >= 0 ? '+' : '') + r.model.cat_offset.toFixed(2) + ' log10', Math.min(100, Math.abs(r.model.cat_offset) / 0.6 * 100)],
      ['= value if it launches (' + r.model.category_multiple.toFixed(2) + '× TVL)', fmtUsd(r.conditional_value_usd), 100],
      ['× P(launch)', r.p_launch.toFixed(2) + '×', r.p_launch * 100],
    ];
    steps.forEach(function (s) {
      wf.appendChild(el('div', { 'class': 'row' }, [
        el('span', { 'class': 'lab', text: s[0] }),
        el('span', { 'class': 'wfbar', html: '<i style="width:' + Math.max(2, Math.min(100, s[2])).toFixed(1) + '%"></i>' }),
        el('span', { 'class': 'val', text: s[1] }),
      ]));
    });
    wf.appendChild(el('div', { 'class': 'row' }, [
      el('span', { 'class': 'lab', text: '= EV' }), el('span'),
      el('span', { 'class': 'val', text: fmtUsd(r.implied_value_usd) }),
    ]));
    d.appendChild(wf);
    d.appendChild(el('p', { 'class': 'muted small', text: 'Growth (' + fmtPct(r.change_7d) + '), age (' + fmtAge(r.age_days) + ') and chains (' + r.chains.length + ') were tested as value terms and dropped — each failed a held-out gate (methodology). They still move P(launch).' }));
    d.appendChild(el('h3', { text: 'Net-of-carry verdict' }));
    var cy = r.carry;
    d.appendChild(el('div', { html: verdictChip(r) + ' <span class="muted">' + esc(cy.verdict_label) + '</span>' }));
    var ct = el('table', { 'class': 'mini' });
    ct.appendChild(el('thead', {}, [el('tr', {}, ['Carry ($' + cy.capital_usd + ', ' + cy.hold_days + 'd)', 'USD'].map(function (h) { return el('th', { text: h }); }))]));
    var cbd = el('tbody');
    [
      ['Expected reward', cy.expected_gross_usd],
      ['Gas', -cy.gas_cost_usd],
      ['Capital (4% APY)', -cy.capital_cost_usd],
      ['Time ($12/h)', -cy.time_cost_usd],
      ['Net', cy.net_usd],
      ['Net/hour (' + cy.hours + 'h)', cy.net_per_hour_usd],
    ].forEach(function (row) {
      cbd.appendChild(el('tr', {}, [
        el('td', { text: row[0] }),
        el('td', { 'class': 'num ' + (row[1] >= 0 ? 'pos' : 'neg'), text: (row[1] >= 0 ? '+$' : '−$') + Math.abs(row[1]) }),
      ]));
    });
    ct.appendChild(cbd);
    d.appendChild(ct);
    d.appendChild(el('p', { 'class': 'muted small', text: 'Break-even odds: ' + (cy.breakeven_p > 1 ? 'above 100% — no launch chance pays at this size' : Math.round(cy.breakeven_p * 100) + '%') + ' (model: ' + Math.round(r.p_launch * 100) + '%). Pool share ' + (cy.pool_share * 100).toFixed(3) + '% of a pool at 1% of TVL; pool half → net ' + fmtUsd(cy.net_pool_half_usd) + ', double → ' + fmtUsd(cy.net_pool_double_usd) + '.' }));
    d.appendChild(el('h3', { text: 'Peers' }));
    d.appendChild(el('div', { 'class': 'kv', html:
      '<div><span>Category rank</span>#' + r.category_rank + '/' + r.category_size + ' in ' + esc(r.category || 'Uncategorised') + '</div>' +
      '<div><span>Category median</span>' + fmtUsd(r.category_median_implied) + '</div>' +
      '<div><span>Listed</span>' + esc(r.listed_at || 'not reported') + '</div>' +
      '<div><span>vs $50M floor</span>' + (r.below_floor ? 'below — early radar' : 'above') + '</div>' }));
    d.appendChild(el('h3', { 'class': 'farm-anchor', text: 'Farm plan — steps, costs, time' }));
    var ol = el('ol', { 'class': 'farm' });
    r.farm_steps.forEach(function (s) {
      var split = s.indexOf(' Cost: ');
      ol.appendChild(el('li', { html: esc(split >= 0 ? s.slice(0, split) : s) + (split >= 0 ? '<br><span class="ct">' + esc(s.slice(split + 1)) + '</span>' : '') }));
    });
    d.appendChild(ol);
    d.appendChild(el('div', { 'class': 'budget', html: 'Budget: <b class="num">' + fmtFull(r.farm_budget_usd) + '</b> (capital + gas + weekly activity). Gas figures are chain estimates, not quotes.' }));
    d.appendChild(el('p', { 'class': 'muted small', text: 'Provenance: snapshot ' + DATA.as_of + '. Fields: tvl_usd, change_7d, listed_at, chains, category. "Records no token" is DefiLlama\u2019s record, not proof none exists.' }));
    frag.appendChild(d);
    return frag;
  }
  var tableHost = null;
  function renderTableOnly() {
    if (!tableHost) return;
    var rows = visibleRows();
    tableHost.innerHTML = '';
    tableHost.appendChild(state.segment === 'live' ? liveTable() : state.segment === 'ledger' ? ledgerTable() : boardTable(rows));
  }
  function render() {
    var rows = visibleRows();
    app.innerHTML = '';
    app.appendChild(header());
    app.appendChild(topTen());
    app.appendChild(hero());
    app.appendChild(controls(state.segment === 'live' ? DATA.live.length : state.segment === 'ledger' ? DATA.ledger.length : rows.length));
    if (state.sandbox) app.appendChild(sandboxPanel());
    if (state.segment === 'live') {
      app.appendChild(el('div', { 'class': 'section-title', text: 'Already trading — off the ranked board' }));
    }
    if (state.segment === 'ledger') {
      app.appendChild(el('div', { 'class': 'section-title', text: '758-protocol ledger' }));
    }
    tableHost = el('div');
    tableHost.appendChild(state.segment === 'live' ? liveTable() : state.segment === 'ledger' ? ledgerTable() : boardTable(rows));
    app.appendChild(tableHost);
    app.appendChild(methodology());
    app.appendChild(el('footer', { html: 'Source: ' + esc(DATA.source) + '. Expected value and launch odds are this radar\u2019s model claims, never a promise. "Records no token" is DefiLlama\u2019s record as of ' + esc(DATA.as_of) + ', not proof none exists. Farm plans are educational estimates, not financial advice.' }));
    if (state.selected) {
      var r = DATA.rows.find(function (x) { return x.slug === state.selected; });
      if (r) app.appendChild(drawer(r));
      if (state.farmScroll) {
        var anchor = app.querySelector(state.farmScroll === 2 ? '.curve-anchor' : '.farm-anchor');
        if (anchor) {
          anchor.scrollIntoView({ block: 'start' });
          if (state.farmScroll === 1) { var dr = app.querySelector('.drawer'); if (dr) dr.scrollTop += 90; }
        }
      }
    }
    if (state.scrollTable) {
      var ca = app.querySelector('.controls-anchor');
      if (ca) ca.scrollIntoView({ block: 'start', behavior: 'instant' });
    }
    app.setAttribute('aria-busy', 'false');
  }
  function applyHash() {
    state.selected = null;
    state.farmScroll = false;
    state.scrollTable = false;
    var h = location.hash.replace(/^#/, '');
    h.split('&').forEach(function (part) {
      var kv = part.split('=');
      if (kv[0] === 'detail') state.selected = kv[1];
      if (kv[0] === 'seg') state.segment = kv[1];
      if (kv[0] === 'cat') state.category = decodeURIComponent(kv[1] || 'all');
      if (kv[0] === 'signal') state.signal = decodeURIComponent(kv[1] || 'all');
      if (kv[0] === 'sandbox') state.sandbox = kv[1] === '1';
      if (kv[0] === 'q') state.q = decodeURIComponent(kv[1] || '');
      if (kv[0] === 'farm') state.farmScroll = kv[1] === '2' ? 2 : kv[1] === '1' ? 1 : false;
      if (kv[0] === 'scroll') state.scrollTable = kv[1] === 'table';
    });
  }
  window.addEventListener('hashchange', function () { applyHash(); render(); });
  document.addEventListener('keydown', function (e) { if (e.key === 'Escape' && state.selected) closeDrawer(); });
  applyHash();
  render();
})();
