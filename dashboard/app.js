// Token Launch Radar dashboard (radar-3). Reads window.RADAR (written beside dashboard/ by
// main.ts from the same board as board.json) and renders: a ranked board of every pre-token
// protocol the snapshot supports, ordered by expected value = P(launch) x conditional launch
// value; filters + sortable columns; a per-protocol detail drawer (odds contributions,
// bootstrap rank range, model waterfall, bear/base/bull EV band, net-of-carry farm verdict,
// category peers, farm plan with costs and times); a model sandbox that recomputes the board
// live; the calibration evidence (live-token comparables); the odds validation gates; and a
// methodology panel. No network: every byte shown is in data.js.
//
// The integrity strip recomputes the board in the page: launch odds from the stored logistic
// coefficients and snapshot fields, EV = P(launch) x conditional value for every row, the
// FNV board hash, rank contiguity, watchlist coverage, and the temporal gate's AUC/Brier
// from its stored test predictions. Hash state (#detail=<slug>, #seg=early, #cat=...,
// #sandbox=1) deep-links a view, which is how the three submission screenshots were taken.
(function () {
  'use strict';
  var DATA = window.RADAR;
  if (!DATA) return;
  var app = document.getElementById('board');

  var state = {
    q: '', category: 'all', chain: 'all', segment: 'all', signal: 'all',
    sort: 'implied', dir: -1, selected: null, sandbox: false,
    growthW: 0.7, maturityOn: true, multScale: 1, oddsW: 1,
  };

  // ---- formatting -----------------------------------------------------------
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

  // ---- the model, mirrored from lib/model.ts --------------------------------
  function growthMultiplier(change7d, w) {
    var s = (change7d === null || change7d === undefined ? 0 : change7d) / 100;
    return 1 + (w * s) / (1 + 1.5 * Math.abs(s));
  }
  function maturityMultiplier(age) {
    var a = age === null || age === undefined ? 365 : age;
    var m = 0.55 + 0.45 * (1 - Math.exp(-a / 420));
    if (a > 1095) m *= 1 - 0.1 * Math.min((a - 1095) / 1095, 1);
    return m;
  }
  function chainMultiplier(chains) { return 1 + 0.02 * Math.min(Math.max(chains.length - 1, 0), 5); }
  // Recompute a row's conditional launch value under the sandbox settings.
  function condOf(row) {
    var rest = growthMultiplier(row.change_7d, state.growthW) *
      (state.maturityOn ? maturityMultiplier(row.age_days) : 1) * chainMultiplier(row.chains);
    return Math.max(1, Math.round(row.tvl_usd * row.model.category_multiple * state.multScale * rest));
  }
  // Recompute the launch odds from the stored coefficients and the snapshot fields, exactly
  // as lib/model.ts does (category rate is a stored training statistic, shown in the drawer).
  function round4(n) { return Math.round(n * 1e4) / 1e4; }
  function oddsParts(row) {
    var o = DATA.odds;
    var raw = [
      Math.log10(Math.max(1, row.tvl_usd)),
      row.change_7d === null ? 0 : Math.tanh(row.change_7d / 25),
      row.age_days === null ? o.age_median_log : Math.log1p(row.age_days),
      Math.min(row.chains.length, 10),
      row.model.cat_rate,
      row.change_7d === null ? 1 : 0,
      row.age_days === null ? 1 : 0,
    ];
    var x = [1];
    for (var i = 0; i < 5; i++) x.push((raw[i] - o.mean[i]) / o.sd[i]);
    x.push(raw[5], raw[6]);
    var z = 0, contrib = [];
    for (var j = 0; j < 8; j++) { var c = x[j] * o.coef[j]; contrib.push(c); z += c; }
    return { z: z, p: round4(Math.min(0.9999, Math.max(0.0001, 1 / (1 + Math.exp(-z))))), contrib: contrib, raw: raw };
  }
  function evOf(row) {
    return Math.max(1, Math.round(Math.pow(oddsParts(row).p, state.oddsW) * condOf(row)));
  }
  function withDefaults(fn) {
    var saved = { g: state.growthW, m: state.maturityOn, s: state.multScale, w: state.oddsW };
    state.growthW = 0.7; state.maturityOn = true; state.multScale = 1; state.oddsW = 1;
    var out = fn();
    state.growthW = saved.g; state.maturityOn = saved.m; state.multScale = saved.s; state.oddsW = saved.w;
    return out;
  }
  function modelCheck() {
    return withDefaults(function () {
      return DATA.rows.every(function (r) { return evOf(r) === r.implied_value_usd && oddsParts(r).p === r.p_launch; });
    });
  }
  // ---- integrity strip: the page re-derives the board and says so ------------------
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
    return [
      { ok: evOk === DATA.rows.length, html: 'page arithmetic = board.json <b>' + evOk + '/' + DATA.rows.length + ' rows</b>' },
      { ok: boardHash() === DATA.integrity.board_hash, html: 'board hash <b>' + boardHash() + '</b>' },
      { ok: ranksOk, html: 'ranks 1–' + DATA.rows.length + ' contiguous, EV non-increasing <b>' + (ranksOk ? '✓' : '✗') + '</b>' },
      { ok: watchOk === DATA.watchlist_size, html: 'watchlist covered <b>' + watchOk + '/' + DATA.watchlist_size + '</b>' },
      { ok: gateOk, html: 'temporal gate recomputed <b>AUC ' + recomputed.auc.toFixed(3) + ' · Brier ' + recomputed.brier.toFixed(3) + '</b>' },
      { ok: bracket === DATA.rows.length, html: 'point rank inside bootstrap p10–p90 <b>' + bracket + '/' + DATA.rows.length + '</b>' },
    ];
  }

  // ---- filtering / sorting ----------------------------------------------------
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

  // ---- header + hero ----------------------------------------------------------
  function header() {
    var top = DATA.rows[0];
    var t = DATA.validation.temporal;
    var wrap = el('div');
    var topbar = el('div', { 'class': 'top' }, [
      el('div', { 'class': 'brand' }, [
        el('div', { 'class': 'radar', 'aria-hidden': 'true' }),
        el('div', {}, [
          el('h1', { html: 'Token Launch Radar <span class="thin">— who launches next, and what is it worth?</span>' }),
          el('p', { 'class': 'sub', text: DATA.board_size + ' pre-token protocols ranked by expected value: launch odds from a logistic model validated on two held-out gates (temporal AUC ' + t.auc.toFixed(3) + ', Brier ' + t.brier.toFixed(3) + '), times a conditional value priced with multiples measured on the ' + DATA.calibration_comps + ' protocols whose token already trades. Rank 1 today: ' + top.name + ' at ' + fmtUsd(top.implied_value_usd) + ' expected value (' + Math.round(top.p_launch * 100) + '% launch odds × ' + fmtUsd(top.conditional_value_usd) + ' if it launches).' }),
        ]),
      ]),
      el('div', { 'class': 'snap', html: 'Snapshot <b>' + esc(DATA.as_of) + '</b> · DefiLlama protocol index<br>Model <b>' + esc(DATA.model_version) + '</b> · ' + (modelCheck() ? 'page arithmetic matches board.json ✓' : 'model check pending') }),
    ]);
    wrap.appendChild(topbar);
    var farmCount = DATA.rows.filter(function (r) { return r.carry.verdict === 'farm'; }).length;
    var stats = el('div', { 'class': 'stats' });
    [
      [DATA.watchlist_size + ' / ' + DATA.watchlist_size, 'Watchlist covered', true],
      [String(DATA.board_size), 'Pre-token ranked by EV', false],
      [t.auc.toFixed(3), 'Held-out AUC (temporal)', true],
      [t.brier.toFixed(3), 'Held-out Brier (temporal)', false],
      [fmtUsd(DATA.rows.reduce(function (a, r) { return a + r.implied_value_usd; }, 0)), 'Total expected value', false],
      [String(farmCount), 'Positive-carry farms', false],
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
    wrap.appendChild(el('div', { 'class': 'section-title', text: 'Strongest signals now' }));
    var grid = el('div', { 'class': 'hero' });
    DATA.rows.slice(0, 3).forEach(function (r) { grid.appendChild(heroCard(r, 'Top value')); });
    wrap.appendChild(grid);
    var gems = DATA.rows.filter(function (r) { return r.below_floor; }).slice(0, 3);
    wrap.appendChild(el('div', { 'class': 'section-title', text: 'Early gems — below the $50M house floor, ranked by the same model' }));
    var grid2 = el('div', { 'class': 'hero' });
    gems.forEach(function (r) { grid2.appendChild(heroCard(r, 'Early find')); });
    wrap.appendChild(grid2);
    return wrap;
  }

  // ---- controls + sandbox -----------------------------------------------------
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
    var wrap = el('div', { 'class': 'controls' });
    var search = el('input', { type: 'search', id: 'q', placeholder: 'Search name, category or chain', value: state.q,
      oninput: function (e) { state.q = e.target.value; render(); } });
    wrap.appendChild(el('div', {}, [el('label', { 'for': 'q', text: 'Search' }), search]));
    wrap.appendChild(selectBox('cat', 'Category', [['all', 'All categories']].concat(categories.map(function (c) { return [c, c]; })), state.category,
      function (v) { state.category = v; render(); }));
    wrap.appendChild(selectBox('chain', 'Chain', [['all', 'All chains']].concat(chains.map(function (c) { return [c, c]; })), state.chain,
      function (v) { state.chain = v; render(); }));
    var seg = el('div', { 'class': 'seg', role: 'group', 'aria-label': 'Segment' });
    [['all', 'All ranked'], ['watchlist', 'Watchlist core'], ['early', 'Early radar'], ['borderline', 'House-excluded'], ['live', 'Already trading']].forEach(function (s) {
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
    wrap.appendChild(el('div', { 'class': 'count', text: count + ' rows shown · click a row for its farm plan' }));
    return wrap;
  }
  function sandboxPanel() {
    var panel = el('div', { 'class': 'panel' });
    panel.appendChild(el('h2', { text: 'Model sandbox — re-rank the board with your own assumptions' }));
    panel.appendChild(el('p', { 'class': 'muted small', text: 'The board re-sorts live. At the defaults (growth weight 0.70, maturity on, multiples ×1.00, odds weight 1.00) the page reproduces board.json exactly; set the odds weight to 0 to rank by conditional value alone and see how much of each rank is launch probability.' }));
    var grid = el('div', { 'class': 'sliders' });
    function slider(label, min, max, step, value, fmt, onchange) {
      var out = el('output', { text: fmt(value) });
      var input = el('input', { type: 'range', min: min, max: max, step: step, value: value,
        oninput: function (e) { var v = parseFloat(e.target.value); out.textContent = fmt(v); onchange(v); } });
      var head = el('div', { 'class': 'slider-head' }, [el('label', { text: label }), out]);
      return el('div', {}, [head, input]);
    }
    grid.appendChild(slider('Growth weight', 0, 1.4, 0.05, state.growthW, function (v) { return v.toFixed(2); }, function (v) { state.growthW = v; renderTableOnly(); }));
    grid.appendChild(slider('Category multiples scale', 0.5, 2, 0.05, state.multScale, function (v) { return '×' + v.toFixed(2); }, function (v) { state.multScale = v; renderTableOnly(); }));
    grid.appendChild(slider('Launch-odds weight (EV = p^w × value)', 0, 1.5, 0.05, state.oddsW, function (v) { return v.toFixed(2); }, function (v) { state.oddsW = v; renderTableOnly(); }));
    var matBtn = el('button', { 'class': 'chip', 'aria-pressed': String(state.maturityOn), onclick: function () { state.maturityOn = !state.maturityOn; render(); } }, [state.maturityOn ? 'Track-record factor on' : 'Track-record factor off']);
    grid.appendChild(el('div', {}, [el('label', { text: 'Maturity' }), matBtn]));
    panel.appendChild(grid);
    return panel;
  }

  // Position a bear/base/bull triple on a log scale padded 25% past each end, so the
  // base marker never sits on the edge and the band width stays honest.
  function bandPos(bear, base, bull) {
    var lo = Math.log10(Math.max(1, bear)) - 0.25;
    var hi = Math.log10(Math.max(1, bull)) + 0.25;
    var pos = function (v) { return Math.max(0, Math.min(100, (Math.log10(Math.max(1, v)) - lo) / (hi - lo) * 100)); };
    return [pos(bear), pos(base), pos(bull)];
  }

  // ---- board table ------------------------------------------------------------
  function th(label, key, cls) {
    var arrow = state.sort === key ? (state.dir < 0 ? ' ↓' : ' ↑') : '';
    return el('th', { 'class': cls || '' }, [el('button', { onclick: function () {
      if (state.sort === key) state.dir *= -1; else { state.sort = key; state.dir = key === 'rank' ? 1 : -1; }
      render();
    } }, [label + arrow])]);
  }
  function boardTable(rows) {
    var wrap = el('div', { 'class': 'tablewrap' });
    if (rows.length === 0) { wrap.appendChild(el('div', { 'class': 'empty', text: 'No protocol matches these filters. Loosen one and the radar fills again.' })); return wrap; }
    var maxIv = Math.max.apply(null, rows.map(evOf));
    var table = el('table', { 'class': 'board' });
    table.appendChild(el('thead', {}, [el('tr', {}, [
      th('Rank', 'rank', 'l'), th('Protocol', 'rank', 'l'), th('TVL', 'tvl'), th('7d', 'growth'),
      th('P(launch)', 'odds'), th('Exp. value', 'implied'), th('If it launches', 'multiple'), el('th', { text: 'Bear–bull EV' }), th('Carry verdict', 'carry'), th('Evidence', 'confidence'),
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
      el('th', { 'class': 'l', text: 'Protocol (token already trades)' }), el('th', { text: 'Market cap' }), el('th', { text: 'TVL' }), el('th', { text: 'Mcap / TVL' }), el('th', { text: '7d' }),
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

  // ---- methodology ------------------------------------------------------------
  function methodology() {
    var panel = el('div', { 'class': 'panel', id: 'method' });
    panel.appendChild(el('h2', { text: 'How the radar prices a launch that has not happened' }));
    panel.appendChild(el('p', { 'class': 'formula', text: 'expected value = P(launch) × TVL × category multiple × growth × track record × chains' }));
    var cols = el('div', { 'class': 'cols' });
    var left = el('div');
    left.appendChild(el('h3', { text: 'Launch odds: a model with receipts' }));
    var o = DATA.odds, v = DATA.validation;
    left.appendChild(el('p', { 'class': 'muted', text: 'P(launch) is a logistic model fitted on the snapshot itself: of the ' + o.universe_n + ' protocols passing the eligibility screen (product classes and versioned names excluded), ' + o.positives + ' already have a token. Features: log TVL, bounded 7-day momentum, log age, chain count, the category\u2019s smoothed launch rate, and missing-data flags (' + o.excluded_ambiguous + ' protocols with a tracked token but no recorded market cap are excluded — their outcome is unobservable). Two held-out gates never train on their test rows: a temporal holdout (oldest 70% by listing date train, newest 30% test) and a category holdout (each category held out in turn). The integrity strip at the top recomputes the temporal gate from its stored predictions.' }));
    var gates = el('table', { 'class': 'mini' });
    gates.appendChild(el('thead', {}, [el('tr', {}, ['Gate', 'Test n', 'Positives', 'AUC', 'Brier', 'Naive Brier', 'Log-loss'].map(function (h) { return el('th', { text: h }); }))]));
    var gb = el('tbody');
    [['In-sample (reference only)', v.in_sample], ['Temporal holdout (split ' + v.temporal.split_date + ')', v.temporal], ['Category holdout (' + v.category_holdout.categories_tested + ' categories)', v.category_holdout]].forEach(function (g) {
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
    left.appendChild(el('p', { 'class': 'muted small', text: 'Naive Brier is the score of always predicting the base rate; both gates beat it. The temporal test set holds only ' + v.temporal.positives + ' positives — young protocols rarely have tokens yet — so its AUC is noisy; the category gate is the sterner test. Temporal calibration (predicted vs observed): ' + v.temporal.calibration_bins.filter(function (b) { return b.n > 0; }).map(function (b) { return b.bin + ' → ' + Math.round(b.observed * 100) + '% (n=' + b.n + ')'; }).join(' · ') + '.' }));
    left.appendChild(el('h3', { text: 'The multiple is measured, not guessed' }));
    left.appendChild(el('p', { 'class': 'muted', text: 'For each category the conditional value takes the median market-cap/TVL of the snapshot\u2019s own live-token protocols (' + DATA.calibration_comps + ' comparables; global median ' + DATA.global_median_multiple.toFixed(2) + '×). Ratios are winsorised to [0.005×, 3×] so one outlier token cannot price a whole category, and each median is shrunk toward the global median by sample size. Bear and bull bands use the 25th/75th percentiles, scaled by the same launch odds. A flat multiple would price a lender and a basis-trading venue identically; the snapshot says the market does not.' }));
    var cal = el('table', { 'class': 'mini' });
    cal.appendChild(el('thead', {}, [el('tr', {}, ['Category', 'Comps', 'Median mcap/TVL', 'Multiple used', 'Bear–bull'].map(function (h) { return el('th', { text: h }); }))]));
    var cb = el('tbody');
    DATA.calibration.slice(0, 10).forEach(function (c) {
      cb.appendChild(el('tr', {}, [
        el('td', { text: c.category }), el('td', { 'class': 'num', text: String(c.comps) }),
        el('td', { 'class': 'num', text: c.median_raw === null ? 'n/a' : c.median_raw.toFixed(2) + '×' }),
        el('td', { 'class': 'num', text: c.multiple.toFixed(2) + '×' }),
        el('td', { 'class': 'num', text: c.bear_multiple.toFixed(2) + '–' + c.bull_multiple.toFixed(2) + '×' }),
      ]));
    });
    cal.appendChild(cb);
    left.appendChild(cal);
    var right = el('div');
    right.appendChild(el('h3', { text: 'Rank ranges: bootstrap, not vibes' }));
    right.appendChild(el('p', { 'class': 'muted', text: 'Every rank carries a p10–p90 range from ' + DATA.bootstrap.reps + ' seeded bootstrap replicates: each resamples the odds training rows and the live-token calibration ratios, refits both models, and re-ranks the board. P(top-10) and P(top-40) in each drawer come from the same replicates. The bootstrap measures model uncertainty on a fixed ranked set — it does not resample which protocols exist, and the point rank sits inside its range for ' + Math.round(DATA.integrity.rank_bracket_share * 100) + '% of rows.' }));
    right.appendChild(el('h3', { text: 'Farm verdicts are net of carry' }));
    var ca = DATA.carry_assumptions;
    right.appendChild(el('p', { 'class': 'muted', text: 'Expected farmer reward = P(launch) × ' + Math.round(ca.alloc_share * 100) + '% farmer allocation × conditional value × your share of a farming pool sized at ' + Math.round(ca.pool_share_of_tvl * 100) + '% of TVL (share capped at ' + Math.round(ca.share_cap * 100) + '%), minus gas, capital at ' + Math.round(ca.capital_apy * 100) + '% APY over the hold, and time at $' + ca.time_rate_usd + '/hour. Verdicts: farm (net ≥ $40), marginal (−$30 to $40), skip (below −$30). Each drawer prints the break-even launch probability, so the verdict can be re-judged under your own assumptions. Growth: 1 + 0.7·s/(1+1.5|s|) discounts spikes; track record rises for three years, then decays gently; each extra chain adds 2% (cap +10%).' }));
    right.appendChild(el('h3', { text: 'Worked example — rank 1' }));
    var r1 = DATA.rows[0];
    right.appendChild(el('p', { 'class': 'formula', text: fmtUsd(r1.tvl_usd) + ' × ' + r1.model.category_multiple.toFixed(2) + ' × ' + r1.model.growth_multiplier.toFixed(3) + ' × ' + r1.model.maturity_multiplier.toFixed(3) + ' × ' + r1.model.chain_multiplier.toFixed(2) + ' = ' + fmtUsd(r1.conditional_value_usd) + ' if it launches; × ' + r1.p_launch.toFixed(2) + ' odds = ' + fmtUsd(r1.implied_value_usd) + ' EV' }));
    right.appendChild(el('div', { 'class': 'note', text: 'Reading the board honestly: "records no token" is DefiLlama\u2019s record as of ' + DATA.as_of + ', not proof none exists. ' + DATA.borderline_size + ' ranked protocols sit above the $50M floor but outside the house watchlist; they are flagged house-excluded and their farm plans start with a verification step. P(launch) is a cross-sectional propensity — which protocols like these already have tokens — not a dated prediction. Expected value is a model, not a promise.' }));
    cols.appendChild(left); cols.appendChild(right);
    panel.appendChild(cols);
    return panel;
  }

  // ---- detail drawer ------------------------------------------------------------
  function select(slug, push) {
    state.selected = slug;
    if (push) history.replaceState(null, '', '#detail=' + slug);
    render();
  }
  function closeDrawer() { state.selected = null; history.replaceState(null, '', '#'); render(); }
  function drawer(r) {
    var frag = document.createDocumentFragment();
    frag.appendChild(el('div', { 'class': 'scrim', onclick: closeDrawer }));
    var d = el('aside', { 'class': 'drawer', role: 'dialog', 'aria-label': r.name + ' detail' });
    d.appendChild(el('button', { 'class': 'close', onclick: closeDrawer }, ['Close ✕']));
    d.appendChild(el('div', { 'class': 'rk num', text: 'RANK #' + r.rank + ' · ' + (r.on_watchlist ? 'WATCHLIST CORE' : r.house_excluded ? 'HOUSE-EXCLUDED' : 'EARLY RADAR') }));
    d.appendChild(el('h2', { text: r.name }));
    d.appendChild(el('div', { 'class': 'muted', text: (r.category || 'Uncategorised') + ' · ' + r.chains.join(', ') + ' · records no token as of ' + DATA.as_of }));
    d.appendChild(el('div', { html: r.signals.map(function (s) { return '<span class="' + tagClass(s) + '">' + esc(s) + '</span>'; }).join('') + ' <span class="grade ' + r.confidence_grade + '">Evidence ' + r.confidence_grade + ' · ' + r.confidence + '/100</span>' }));
    d.appendChild(el('div', { 'class': 'bigiv', text: fmtFull(r.implied_value_usd) }));
    d.appendChild(el('div', { 'class': 'muted small', text: 'expected value = ' + Math.round(r.p_launch * 100) + '% launch odds × ' + fmtUsd(r.conditional_value_usd) + ' if it launches. Scenario band from the category\u2019s own live-token percentiles, scaled by the same odds:' }));
    var bp = bandPos(r.bear_value_usd, r.implied_value_usd, r.bull_value_usd);
    var lo = bp[0], base = bp[1], hi = bp[2];
    d.appendChild(el('div', { 'class': 'bandbig', html: '<i style="left:' + lo.toFixed(1) + '%;width:' + Math.max(2, hi - lo).toFixed(1) + '%"></i><b style="left:' + base.toFixed(1) + '%"></b>' }));
    d.appendChild(el('div', { 'class': 'bandlabels', html: '<span>Bear ' + fmtUsd(r.bear_value_usd) + '</span><span>Base ' + fmtUsd(r.implied_value_usd) + '</span><span>Bull ' + fmtUsd(r.bull_value_usd) + '</span>' }));

    d.appendChild(el('h3', { text: 'Launch odds — where the probability comes from' }));
    var odds = oddsParts(r);
    d.appendChild(el('div', { html: '<span class="bigp">' + Math.round(r.p_launch * 100) + '%</span> <span class="muted">modelled launch probability (logistic model, temporal-gate AUC ' + DATA.validation.temporal.auc.toFixed(3) + '). Feature contributions to the log-odds:</span>' }));
    var ot = el('table', { 'class': 'mini' });
    ot.appendChild(el('thead', {}, [el('tr', {}, ['Feature', 'Value', 'Contribution'].map(function (h) { return el('th', { text: h }); }))]));
    var ob = el('tbody');
    var featVals = [
      fmtUsd(r.tvl_usd), fmtPct(r.change_7d), fmtAge(r.age_days), String(r.chains.length),
      Math.round(r.model.cat_rate * 100) + '% of category', r.change_7d === null ? 'missing' : 'reported', r.age_days === null ? 'missing' : 'reported',
    ];
    DATA.odds.features.forEach(function (f, i) {
      var c = odds.contrib[i + 1];
      ob.appendChild(el('tr', {}, [
        el('td', { text: f }), el('td', { 'class': 'num', text: featVals[i] }),
        el('td', { 'class': 'num ' + (c >= 0 ? 'pos' : 'neg'), text: (c >= 0 ? '+' : '') + c.toFixed(2) }),
      ]));
    });
    ot.appendChild(ob);
    d.appendChild(ot);
    d.appendChild(el('p', { 'class': 'muted small', text: 'Intercept ' + DATA.odds.coef[0].toFixed(2) + ' + contributions = log-odds ' + odds.z.toFixed(2) + ' → ' + Math.round(r.p_launch * 100) + '%. Recomputed in this page from the stored coefficients.' }));

    d.appendChild(el('h3', { text: 'Rank range — bootstrap uncertainty' }));
    var n = DATA.rows.length;
    var rp = function (x) { return ((x - 1) / Math.max(1, n - 1) * 100).toFixed(1); };
    d.appendChild(el('div', { 'class': 'rkrange', html: '<i style="left:' + rp(r.rank_p10) + '%;width:' + Math.max(1.5, rp(r.rank_p90) - rp(r.rank_p10)) + '%"></i><em style="left:' + rp(r.rank_p50) + '%"></em><b style="left:' + rp(r.rank) + '%"></b>' }));
    d.appendChild(el('div', { 'class': 'bandlabels', html: '<span>p10 #' + r.rank_p10 + '</span><span>median #' + r.rank_p50 + '</span><span>point #' + r.rank + '</span><span>p90 #' + r.rank_p90 + '</span>' }));
    d.appendChild(el('p', { 'class': 'muted small', text: DATA.bootstrap.reps + ' bootstrap replicates: P(top-10) ' + Math.round(r.p_top10 * 100) + '%, P(top-40) ' + Math.round(r.p_top40 * 100) + '%; EV range ' + fmtUsd(r.ev_p10_usd) + '–' + fmtUsd(r.ev_p90_usd) + ' (p10–p90).' }));

    d.appendChild(el('h3', { text: 'Model waterfall — where the number comes from' }));
    var wf = el('div', { 'class': 'wf' });
    var steps = [
      ['TVL (snapshot)', fmtUsd(r.tvl_usd), 100],
      ['× category multiple (' + (r.category || 'global') + ', ' + r.model.category_comps + (r.model.category_comps === 1 ? ' comp' : ' comps') + (r.model.category_comps < 4 ? ' — shrunk to global' : '') + ')', r.model.category_multiple.toFixed(2) + '×', r.model.category_multiple / 2 * 100],
      ['× growth (7d ' + fmtPct(r.change_7d) + ')', r.model.growth_multiplier.toFixed(3) + '×', r.model.growth_multiplier / 1.4 * 100],
      ['× track record (' + fmtAge(r.age_days) + ')', r.model.maturity_multiplier.toFixed(3) + '×', r.model.maturity_multiplier * 100],
      ['× chains (' + r.chains.length + ')', r.model.chain_multiplier.toFixed(2) + '×', r.model.chain_multiplier / 1.1 * 100],
      ['= value if it launches', fmtUsd(r.conditional_value_usd), 100],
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
      el('span', { 'class': 'lab', text: '= expected value' }), el('span'),
      el('span', { 'class': 'val', text: fmtUsd(r.implied_value_usd) }),
    ]));
    d.appendChild(wf);

    d.appendChild(el('h3', { text: 'Net-of-carry farm verdict' }));
    var cy = r.carry;
    d.appendChild(el('div', { html: verdictChip(r) + ' <span class="muted">' + esc(cy.verdict_label) + '</span>' }));
    var ct = el('table', { 'class': 'mini' });
    ct.appendChild(el('thead', {}, [el('tr', {}, ['Carry math ($' + cy.capital_usd + ' capital, ' + cy.hold_days + 'd hold)', 'USD'].map(function (h) { return el('th', { text: h }); }))]));
    var cbd = el('tbody');
    [
      ['Expected reward (odds × 5% allocation × your pool share)', cy.expected_gross_usd],
      ['Gas (setup + weekly activity)', -cy.gas_cost_usd],
      ['Capital cost (4% APY over the hold)', -cy.capital_cost_usd],
      ['Time cost ($12/hour)', -cy.time_cost_usd],
      ['Net carry', cy.net_usd],
    ].forEach(function (row) {
      cbd.appendChild(el('tr', {}, [
        el('td', { text: row[0] }),
        el('td', { 'class': 'num ' + (row[1] >= 0 ? 'pos' : 'neg'), text: (row[1] >= 0 ? '+$' : '−$') + Math.abs(row[1]) }),
      ]));
    });
    ct.appendChild(cbd);
    d.appendChild(ct);
    d.appendChild(el('p', { 'class': 'muted small', text: 'Break-even launch probability: ' + (cy.breakeven_p > 1 ? 'above 100% — no launch chance pays for this plan at this size' : Math.round(cy.breakeven_p * 100) + '%') + ' (model says ' + Math.round(r.p_launch * 100) + '%). Pool share ' + (cy.pool_share * 100).toFixed(3) + '% of an assumed farming pool of 1% of TVL.' }));

    d.appendChild(el('h3', { text: 'Category peers' }));
    d.appendChild(el('div', { 'class': 'kv', html:
      '<div><span>Category rank</span>#' + r.category_rank + ' of ' + r.category_size + ' in ' + esc(r.category || 'Uncategorised') + '</div>' +
      '<div><span>Category median EV</span>' + fmtUsd(r.category_median_implied) + '</div>' +
      '<div><span>Listed (DefiLlama)</span>' + esc(r.listed_at || 'not reported') + '</div>' +
      '<div><span>TVL vs $50M floor</span>' + (r.below_floor ? 'below — early radar' : 'above') + '</div>' }));

    d.appendChild(el('h3', { text: 'Farm plan — concrete steps, costs and time' }));
    var ol = el('ol', { 'class': 'farm' });
    r.farm_steps.forEach(function (s) {
      var split = s.indexOf(' Cost: ');
      ol.appendChild(el('li', { html: esc(split >= 0 ? s.slice(0, split) : s) + (split >= 0 ? '<br><span class="ct">' + esc(s.slice(split + 1)) + '</span>' : '') }));
    });
    d.appendChild(ol);
    d.appendChild(el('div', { 'class': 'budget', html: 'All-in plan budget: <b class="num">' + fmtFull(r.farm_budget_usd) + '</b> (capital + estimated gas + weekly activity). Capital stays in the position; gas figures are estimates by chain, not quotes.' }));
    d.appendChild(el('p', { 'class': 'muted small', text: 'Provenance: snapshot ' + DATA.as_of + ' (' + DATA.source + '). Fields used: tvl_usd, change_7d, listed_at, chains, category. "Records no token" describes DefiLlama\u2019s record, not proof that no token exists.' }));
    frag.appendChild(d);
    return frag;
  }

  // ---- render -------------------------------------------------------------------
  var tableHost = null;
  function renderTableOnly() {
    if (!tableHost) return;
    var rows = visibleRows();
    tableHost.innerHTML = '';
    tableHost.appendChild(state.segment === 'live' ? liveTable() : boardTable(rows));
  }
  function render() {
    var rows = visibleRows();
    app.innerHTML = '';
    app.appendChild(header());
    app.appendChild(hero());
    app.appendChild(controls(state.segment === 'live' ? DATA.live.length : rows.length));
    if (state.sandbox) app.appendChild(sandboxPanel());
    if (state.segment === 'live') {
      app.appendChild(el('div', { 'class': 'section-title', text: 'Already trading — kept off the ranked board; these ' + DATA.live.length + ' largest live tokens anchor the calibration' }));
    }
    tableHost = el('div');
    tableHost.appendChild(state.segment === 'live' ? liveTable() : boardTable(rows));
    app.appendChild(tableHost);
    app.appendChild(methodology());
    app.appendChild(el('footer', { html: 'Source: ' + esc(DATA.source) + '. Expected value and launch odds are this radar\u2019s model claims, never a promise and never make.fun\u2019s. A protocol "records no token" in DefiLlama\u2019s index as of ' + esc(DATA.as_of) + '; that record is not proof none exists. Farm plans and carry verdicts are educational estimates under stated assumptions, not financial advice.' }));
    if (state.selected) {
      var r = DATA.rows.find(function (x) { return x.slug === state.selected; });
      if (r) app.appendChild(drawer(r));
    }
    app.setAttribute('aria-busy', 'false');
  }

  // ---- hash deep-links (also how the submission screenshots were taken) ----------
  function applyHash() {
    state.selected = null;
    var h = location.hash.replace(/^#/, '');
    h.split('&').forEach(function (part) {
      var kv = part.split('=');
      if (kv[0] === 'detail') state.selected = kv[1];
      if (kv[0] === 'seg') state.segment = kv[1];
      if (kv[0] === 'cat') state.category = decodeURIComponent(kv[1] || 'all');
      if (kv[0] === 'signal') state.signal = decodeURIComponent(kv[1] || 'all');
      if (kv[0] === 'sandbox') state.sandbox = kv[1] === '1';
      if (kv[0] === 'q') state.q = decodeURIComponent(kv[1] || '');
    });
  }
  window.addEventListener('hashchange', function () { applyHash(); render(); });
  document.addEventListener('keydown', function (e) { if (e.key === 'Escape' && state.selected) closeDrawer(); });
  applyHash();
  render();
})();
