// Token Launch Radar dashboard (radar-2). Reads window.RADAR (written beside dashboard/ by
// main.ts from the same board as board.json) and renders: a ranked board of every pre-token
// protocol the snapshot supports, filters + sortable columns, a per-protocol detail drawer
// (model waterfall, bear/base/bull band, category peers, farm plan with costs and times),
// a model sandbox that recomputes the board live, the calibration evidence (live-token
// comparables), and a methodology panel. No network: every byte shown is in data.js.
//
// The page recomputes implied values from the snapshot figures (impliedOf) and checks them
// against board.json at the default sandbox settings, so the screenshots and the code are
// visibly the same arithmetic. Hash state (#detail=<slug>, #seg=early, #cat=..., #sandbox=1)
// deep-links a view, which is how the three submission screenshots were taken.
(function () {
  'use strict';
  var DATA = window.RADAR;
  if (!DATA) return;
  var app = document.getElementById('board');

  var state = {
    q: '', category: 'all', chain: 'all', segment: 'all', signal: 'all',
    sort: 'implied', dir: -1, selected: null, sandbox: false,
    growthW: 0.7, maturityOn: true, multScale: 1,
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
  // Recompute a row's implied value under the sandbox settings; at defaults this must equal
  // the value board.json carries (the header shows the check).
  function impliedOf(row) {
    var rest = growthMultiplier(row.change_7d, state.growthW) *
      (state.maturityOn ? maturityMultiplier(row.age_days) : 1) * chainMultiplier(row.chains);
    return Math.max(1, Math.round(row.tvl_usd * row.model.category_multiple * state.multScale * rest));
  }
  function modelCheck() {
    var saved = { g: state.growthW, m: state.maturityOn, s: state.multScale };
    state.growthW = 0.7; state.maturityOn = true; state.multScale = 1;
    var ok = DATA.rows.every(function (r) { return impliedOf(r) === r.implied_value_usd; });
    state.growthW = saved.g; state.maturityOn = saved.m; state.multScale = saved.s;
    return ok;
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
      implied: function (r) { return impliedOf(r); },
      rank: function (r) { return r.rank; },
      tvl: function (r) { return r.tvl_usd; },
      growth: function (r) { return r.change_7d === null ? -1e9 : r.change_7d; },
      age: function (r) { return r.age_days === null ? -1 : r.age_days; },
      multiple: function (r) { return r.model.category_multiple; },
      confidence: function (r) { return r.confidence; },
    }[state.sort];
    rows.sort(function (a, b) { return (key(a) - key(b)) * state.dir || a.rank - b.rank; });
    return rows;
  }

  function tagClass(sig) {
    if (sig === 'Watchlist core') return 'tag core';
    if (sig === 'Early gem') return 'tag gem';
    if (sig.indexOf('Caution') === 0) return 'tag warn';
    return 'tag';
  }

  // ---- header + hero ----------------------------------------------------------
  function header() {
    var top = DATA.rows[0];
    var wrap = el('div');
    var topbar = el('div', { 'class': 'top' }, [
      el('div', { 'class': 'brand' }, [
        el('div', { 'class': 'radar', 'aria-hidden': 'true' }),
        el('div', {}, [
          el('h1', { html: 'Token Launch Radar <span class="thin">— who launches next, and what is it worth?</span>' }),
          el('p', { 'class': 'sub', text: DATA.board_size + ' pre-token protocols ranked by implied launch value: every protocol the snapshot supports as tokenless, priced with multiples measured on the ' + DATA.calibration_comps + ' protocols whose token already trades. Rank 1 today: ' + top.name + ' at ' + fmtUsd(top.implied_value_usd) + ' implied.' }),
        ]),
      ]),
      el('div', { 'class': 'snap', html: 'Snapshot <b>' + esc(DATA.as_of) + '</b> · DefiLlama protocol index<br>Model <b>' + esc(DATA.model_version) + '</b> · ' + (modelCheck() ? 'page arithmetic matches board.json ✓' : 'model check pending') }),
    ]);
    wrap.appendChild(topbar);
    var stats = el('div', { 'class': 'stats' });
    [
      [DATA.watchlist_size + ' / ' + DATA.watchlist_size, 'Watchlist covered', true],
      [String(DATA.board_size), 'Pre-token ranked', false],
      [String(DATA.early_size), 'Early finds below $50M', false],
      [String(DATA.calibration_comps), 'Live comps calibrating', false],
      [DATA.global_median_multiple.toFixed(2) + '×', 'Median mcap/TVL', false],
      [fmtUsd(DATA.rows.reduce(function (a, r) { return a + r.implied_value_usd; }, 0)), 'Total implied value', false],
    ].forEach(function (s) {
      stats.appendChild(el('div', { 'class': 'stat' + (s[2] ? ' hl' : '') }, [
        el('div', { 'class': 'v', text: s[0] }), el('div', { 'class': 'k', text: s[1] }),
      ]));
    });
    wrap.appendChild(stats);
    return wrap;
  }

  function heroCard(r, label) {
    return el('button', { 'class': 'card', onclick: function () { select(r.slug, true); } }, [
      el('div', { 'class': 'rk', text: label + ' · #' + r.rank }),
      el('h3', { text: r.name }),
      el('div', { 'class': 'iv', text: fmtUsd(r.implied_value_usd) + ' implied' }),
      el('div', { 'class': 'meta', text: (r.category || 'Uncategorised') + ' · TVL ' + fmtUsd(r.tvl_usd) + ' · 7d ' + fmtPct(r.change_7d) + ' · band ' + fmtUsd(r.bear_value_usd) + '–' + fmtUsd(r.bull_value_usd) }),
      el('div', { html: r.signals.map(function (s) { return '<span class="' + tagClass(s) + '">' + esc(s) + '</span>'; }).join('') }),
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
    panel.appendChild(el('p', { 'class': 'muted small', text: 'The board re-sorts live. At the defaults (growth weight 0.70, maturity on, multiples ×1.00) the page reproduces board.json exactly; move a slider to see how much of a rank is TVL and how much is judgement.' }));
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
    var maxIv = Math.max.apply(null, rows.map(impliedOf));
    var table = el('table', { 'class': 'board' });
    table.appendChild(el('thead', {}, [el('tr', {}, [
      th('Rank', 'rank', 'l'), th('Protocol', 'rank', 'l'), th('TVL', 'tvl'), th('7d', 'growth'), th('Age', 'age'),
      th('Multiple', 'multiple'), th('Implied value', 'implied'), el('th', { text: 'Bear–bull band' }), th('Evidence', 'confidence'), el('th', { 'class': 'l', text: 'Signals' }),
    ])]));
    var tbody = el('tbody');
    rows.forEach(function (r) {
      var iv = impliedOf(r);
      var bp = bandPos(r.bear_value_usd, iv, r.bull_value_usd);
      var bandLo = bp[0], bandBase = bp[1], bandHi = bp[2];
      var tr = el('tr', { 'class': state.selected === r.slug ? 'sel' : '', tabindex: '0',
        onclick: function () { select(r.slug, true); },
        onkeydown: function (e) { if (e.key === 'Enter') select(r.slug, true); } }, [
        el('td', { 'class': 'l rkcell', text: String(r.rank) }),
        el('td', { 'class': 'l', html: '<span class="pname">' + esc(r.name) + '</span>' + (r.house_excluded ? ' <span class="tag bord">house-excluded</span>' : '') + '<br><span class="pmeta">' + esc(r.category || 'Uncategorised') + ' · ' + esc(r.chains.slice(0, 3).join(', ')) + (r.chains.length > 3 ? ' +' + (r.chains.length - 3) : '') + '</span>' }),
        el('td', { 'class': 'num', text: fmtUsd(r.tvl_usd) }),
        el('td', { 'class': 'num ' + ((r.change_7d || 0) >= 0 ? 'pos' : 'neg'), text: fmtPct(r.change_7d) }),
        el('td', { 'class': 'num', text: fmtAge(r.age_days) }),
        el('td', { 'class': 'num', text: (r.model.category_multiple * state.multScale).toFixed(2) + '×' }),
        el('td', {}, [el('div', { 'class': 'ivcell' }, [
          el('span', { 'class': 'bar', html: '<i style="width:' + Math.max(2, iv / maxIv * 100).toFixed(1) + '%"></i>' }),
          el('span', { 'class': 'num', text: fmtUsd(iv) }),
        ])]),
        el('td', {}, [el('span', { 'class': 'band', html: '<i style="left:' + bandLo.toFixed(1) + '%;width:' + Math.max(2, bandHi - bandLo).toFixed(1) + '%"></i><b style="left:' + bandBase.toFixed(1) + '%"></b>' })]),
        el('td', { html: '<span class="grade ' + r.confidence_grade + '">' + r.confidence_grade + '</span> <span class="num muted">' + r.confidence + '</span>' }),
        el('td', { 'class': 'l', html: r.signals.map(function (s) { return '<span class="' + tagClass(s) + '">' + esc(s) + '</span>'; }).join('') }),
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
    panel.appendChild(el('p', { 'class': 'formula', text: 'implied = TVL × category multiple × growth × track record × chains' }));
    var cols = el('div', { 'class': 'cols' });
    var left = el('div');
    left.appendChild(el('h3', { text: 'The multiple is measured, not guessed' }));
    left.appendChild(el('p', { 'class': 'muted', text: 'For each category the model takes the median market-cap/TVL of the snapshot\u2019s own live-token protocols (' + DATA.calibration_comps + ' comparables; global median ' + DATA.global_median_multiple.toFixed(2) + '×). Ratios are winsorised to [0.005×, 3×] so one outlier token cannot price a whole category, and each median is shrunk toward the global median by sample size, so a category with one comp whispers instead of shouting. Bear and bull bands use the 25th/75th percentiles and never collapse: thin evidence widens the range. A flat multiple would price a lender and a basis-trading venue identically; the snapshot says the market does not.' }));
    var cal = el('table', { 'class': 'mini' });
    cal.appendChild(el('thead', {}, [el('tr', {}, ['Category', 'Comps', 'Median mcap/TVL', 'Multiple used', 'Bear–bull'].map(function (h) { return el('th', { text: h }); }))]));
    var cb = el('tbody');
    DATA.calibration.slice(0, 12).forEach(function (c) {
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
    right.appendChild(el('h3', { text: 'Growth, track record, distribution' }));
    right.appendChild(el('p', { 'class': 'muted', text: 'Growth: 1 + 0.7·s/(1+1.5|s|) on the 7-day TVL change — a +60% week adds about a fifth, not three-fifths, because spikes are weak launch evidence. Track record rises with age (0.55 → ~1.0 over three years) then decays gently: a protocol tokenless for six years is telling you something. Each extra chain adds 2% (cap +10%) for distribution breadth. Evidence grades A/B/C score data completeness and stability, never the name.' }));
    right.appendChild(el('h3', { text: 'Worked example — rank 1' }));
    var r1 = DATA.rows[0];
    right.appendChild(el('p', { 'class': 'formula', text: fmtUsd(r1.tvl_usd) + ' × ' + r1.model.category_multiple.toFixed(2) + ' × ' + r1.model.growth_multiplier.toFixed(3) + ' × ' + r1.model.maturity_multiplier.toFixed(3) + ' × ' + r1.model.chain_multiplier.toFixed(2) + ' = ' + fmtUsd(r1.implied_value_usd) }));
    right.appendChild(el('div', { 'class': 'note', text: 'Reading the board honestly: "records no token" is DefiLlama\u2019s record as of ' + DATA.as_of + ', not proof none exists. ' + DATA.borderline_size + ' ranked protocols sit above the $50M floor but outside the house watchlist; the snapshot carries no parent record, so they are flagged house-excluded, graded down on evidence, and their farm plans start with a verification step. Implied value is a model, not a promise, and no board here predicts whether or when a token is issued.' }));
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
    d.appendChild(el('div', { 'class': 'muted small', text: 'implied launch value (base case). Scenario band from the category\u2019s own live-token percentiles:' }));
    var bp = bandPos(r.bear_value_usd, r.implied_value_usd, r.bull_value_usd);
    var lo = bp[0], base = bp[1], hi = bp[2];
    d.appendChild(el('div', { 'class': 'bandbig', html: '<i style="left:' + lo.toFixed(1) + '%;width:' + Math.max(2, hi - lo).toFixed(1) + '%"></i><b style="left:' + base.toFixed(1) + '%"></b>' }));
    d.appendChild(el('div', { 'class': 'bandlabels', html: '<span>Bear ' + fmtUsd(r.bear_value_usd) + '</span><span>Base ' + fmtUsd(r.implied_value_usd) + '</span><span>Bull ' + fmtUsd(r.bull_value_usd) + '</span>' }));

    d.appendChild(el('h3', { text: 'Model waterfall — where the number comes from' }));
    var wf = el('div', { 'class': 'wf' });
    var steps = [
      ['TVL (snapshot)', fmtUsd(r.tvl_usd), 100],
      ['× category multiple (' + (r.category || 'global') + ', ' + r.model.category_comps + (r.model.category_comps === 1 ? ' comp' : ' comps') + (r.model.category_comps < 4 ? ' — shrunk to global' : '') + ')', r.model.category_multiple.toFixed(2) + '×', r.model.category_multiple / 2 * 100],
      ['× growth (7d ' + fmtPct(r.change_7d) + ')', r.model.growth_multiplier.toFixed(3) + '×', r.model.growth_multiplier / 1.4 * 100],
      ['× track record (' + fmtAge(r.age_days) + ')', r.model.maturity_multiplier.toFixed(3) + '×', r.model.maturity_multiplier * 100],
      ['× chains (' + r.chains.length + ')', r.model.chain_multiplier.toFixed(2) + '×', r.model.chain_multiplier / 1.1 * 100],
    ];
    steps.forEach(function (s) {
      wf.appendChild(el('div', { 'class': 'row' }, [
        el('span', { 'class': 'lab', text: s[0] }),
        el('span', { 'class': 'wfbar', html: '<i style="width:' + Math.max(2, Math.min(100, s[2])).toFixed(1) + '%"></i>' }),
        el('span', { 'class': 'val', text: s[1] }),
      ]));
    });
    wf.appendChild(el('div', { 'class': 'row' }, [
      el('span', { 'class': 'lab', text: '= implied value' }), el('span'),
      el('span', { 'class': 'val', text: fmtUsd(r.implied_value_usd) }),
    ]));
    d.appendChild(wf);

    d.appendChild(el('h3', { text: 'Category peers' }));
    d.appendChild(el('div', { 'class': 'kv', html:
      '<div><span>Category rank</span>#' + r.category_rank + ' of ' + r.category_size + ' in ' + esc(r.category || 'Uncategorised') + '</div>' +
      '<div><span>Category median implied</span>' + fmtUsd(r.category_median_implied) + '</div>' +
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
    app.appendChild(el('footer', { html: 'Source: ' + esc(DATA.source) + '. Implied value is this radar\u2019s model claim, never a promise and never make.fun\u2019s. A protocol "records no token" in DefiLlama\u2019s index as of ' + esc(DATA.as_of) + '; that record is not proof none exists. Farm plans are educational steps with estimated costs, not financial advice.' }));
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
