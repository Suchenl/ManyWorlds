/* ManyWorlds project page (v2). No dependencies.
   Data: data/paper.json (numbers copied from the paper) + data/media.json (videos, written by tools/make_media.py) +
   data/numbers.json (dataset numbers from scripts/dataset/dataset_numbers.py; fills {{key}} placeholders).
   An embedded snapshot (<script id="page-data">) is used when fetch fails (file://) or in the single-file build. */
(function () {
  "use strict";
  var FAM = {
    source: { label: "Source", color: "var(--f-source)" },
    scene: { label: "Scene", color: "var(--f-scene)" },
    lighting: { label: "Lighting", color: "var(--f-lighting)" },
    material: { label: "Material", color: "var(--f-material)" },
    clutter: { label: "Distractors", color: "var(--f-clutter)" },
    robot_appearance: { label: "Robot", color: "var(--f-robot_appearance)" },
    object: { label: "Object", color: "var(--f-object)" }
  };
  var FAM_ORDER = ["scene", "lighting", "material", "clutter", "robot_appearance", "object"];
  var REASON = {
    view: { t: "Camera view changed", d: "The edit re-framed, zoomed or rotated the view, so the recorded actions no longer project onto the image the same way." },
    keypoints: { t: "Robot motion drifts", d: "The robot tracked in the render leaves the motion tracked in the source (symmetric PCK below the bar): the arm lags, bends or is redrawn." },
    edit: { t: "Requested edit missing", d: "The VLM edit check does not see the requested change: the render is (nearly) a copy of the source." },
    dark: { t: "Too dark", d: "Mean luma below 15/255: the robot is no longer visible." },
    object: { t: "Object off its path", d: "The manipulated object's tracked centroid leaves the recorded trajectory." }
  };
  var CHECK_NAME = { "pck_0.05": "PCK₀.₀₅", motion_sym_pck03: "robot motion (sym. PCK)", struct_err: "camera (ECC)", view_err: "camera (SIFT)", p_edit: "edit p_yes", luma: "mean luma", obj_traj_err: "object trajectory" };
  var MEDIA_BASE = "";
  var NUM = {};
  function fill(s) { return String(s).replace(/\{\{(\w+)\}\}/g, function (m, k) { return Object.prototype.hasOwnProperty.call(NUM, k) ? NUM[k] : m; }); }
  function fillDom(root) {
    var w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT), n;
    while ((n = w.nextNode())) if (n.nodeValue.indexOf("{{") >= 0) n.nodeValue = fill(n.nodeValue);
  }
  var DUMP = /[?&]i18n_dump=1/.test(location.search);
  var GALLERY_PAGE = DUMP ? 1000 : window.innerWidth < 860 ? 6 : 12;

  function $(s, r) { return (r || document).querySelector(s); }
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function fmt(s) {
    return esc(s).replace(/\[\[(.+?)\]\]/g, '<span class="prov" title="provisional">$1</span>');
  }
  function prov(s) { return esc(s); }
  function media(p) { return /^(https?:)?\/\//.test(p) ? p : MEDIA_BASE + p; }
  function famChip(f, extra) {
    var m = FAM[f];
    if (!m && String(f).indexOf("+") >= 0) {
      m = { label: String(f).split("+").map(function (k) { return (FAM[k] || { label: k }).label; }).join(" + "), color: "#0f766e" };
    }
    m = m || { label: f, color: "#64748b" };
    return '<span class="fam" style="background:' + m.color + '">' + esc(m.label) + (extra ? " · " + esc(extra) : "") + "</span>";
  }
  function cap(s) { s = String(s || ""); return s.charAt(0).toUpperCase() + s.slice(1); }

  /* ---------- lazy videos: load + play when visible, pause when not ---------- */
  var io = "IntersectionObserver" in window ? new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      var v = e.target;
      if (e.isIntersecting) {
        if (!v.getAttribute("src") && v.dataset.src) { v.src = v.dataset.src; }
        var p = v.play(); if (p && p.catch) p.catch(function () {});
      } else if (!v.paused) { v.pause(); }
    });
  }, { rootMargin: "250px 0px" }) : null;
  function videoTag(info, cls) {
    return '<video class="' + (cls || "") + '" muted loop playsinline preload="none" poster="' + esc(media(info.poster)) +
      '" data-src="' + esc(media(info.src)) + '" width="' + info.w + '" height="' + info.h + '"></video>';
  }
  function watch(root) {
    Array.prototype.forEach.call((root || document).querySelectorAll("video[data-src]"), function (v) {
      if (v.dataset.watched) return;
      v.dataset.watched = "1";
      if (io) io.observe(v); else { v.src = v.dataset.src; v.autoplay = true; }
    });
  }

  /* ---------- hero: one source, many worlds ---------- */
  var FORM_OF = {
    "Franka Panda (PandaOmron)": "mobile",
    "ALOHA-AgileX": "bimanual", "ARX-X5 ×2": "bimanual", "Franka ×2": "bimanual", "Piper ×2": "bimanual", "UR5-WSG ×2": "bimanual",
    "Franka + Robotiq": "single", "Flexiv Rizon": "single", "UR5": "single", "UR5 + WSG-50": "single", "KUKA iiwa": "single", "WidowX 250": "single", "ARX5": "single",
    "ALOHA": "bimanual", "YAM ×2": "bimanual", "RealMan RS-02": "bimanual", "AIRBOT + dexterous hands": "bimanual",
    "Google Robot": "mobile", "Galaxea R1 Lite": "mobile", "Tianyi dual-arm": "mobile", "AIRBOT MMK2 mobile bimanual": "mobile",
    "AgiBot G1": "humanoid", "Galbot G1 wheeled humanoid": "humanoid", "Leju Kuavo 4 humanoid": "humanoid", "Unitree G1 humanoid": "humanoid"
  };
  var FORMS = [["single", "Single arm"], ["bimanual", "Bimanual"], ["mobile", "Mobile"], ["humanoid", "Humanoid"]];
  function renderWorlds(hero) {
    var tabs = $("#worlds-tabs"), stage = $("#wstage");
    if (!hero || !hero.length) { stage.innerHTML = ""; return; }
    tabs.innerHTML = [["sim", "Simulated"], ["real", "Real"]].map(function (d) {
      var rows = FORMS.map(function (f) {
        var items = [];
        hero.forEach(function (h, i) {
          if (h.domain === d[0] && FORM_OF[h.embodiment] === f[0]) items.push({ h: h, i: i });
        });
        items.sort(function (a, b) {
          return (a.h.dataset + "\0" + a.h.embodiment).localeCompare(b.h.dataset + "\0" + b.h.embodiment);
        });
        var btns = items.map(function (x) {
          return '<button class="wtab' + (x.i ? "" : " on") + '" data-i="' + x.i + '"><i class="' + x.h.domain + '"></i><span class="wtab-txt"><b>' + esc(x.h.embodiment) + "</b><small>" + esc(x.h.dataset) + "</small></span></button>";
        }).join("");
        return btns && '<div class="wtab-row"><span class="wtab-kind">' + f[1] + '</span><div class="wtab-chips">' + btns + "</div></div>";
      }).join("");
      return rows && '<div class="wtab-block"><span class="wtab-dom">' + d[1] + "</span>" + rows + "</div>";
    }).join("");
    function show(i) {
      var h = hero[i], v = h.video;
      Array.prototype.forEach.call(tabs.querySelectorAll(".wtab"), function (b) { b.classList.toggle("on", +b.dataset.i === i); });
      var cells = h.panels.map(function (p) {
        if (p === "source") return '<div class="wcell src"><span class="lab"><b style="background:var(--f-source)">Source</b><span class="et">recorded</span></span></div>';
        var e = h.edits[p] || "", nr = (h.not_released || []).indexOf(p) >= 0;
        return '<div class="wcell">' + (nr ? '<span class="ok bad" title="rejected by the Verifier">✗</span>' : '<span class="ok" title="released by the Verifier">✓</span>') + '<span class="lab" title="' + esc(e) + '"><b style="background:' + FAM[p].color + ';color:#fff">' + FAM[p].label + "</b></span></div>";
      }).join("");
      cells += '<div class="wcell info"><span class="k">' + (h.domain === "sim" ? "Simulated" : "Real") + " source · " + esc(h.embodiment) + '</span><span class="t">“' + esc(cap(h.task)) + '”</span><span class="d">Same recorded actions in all seven panels. ' + (6 - (h.not_released || []).length) + " / 6 worlds released by the Verifier.</span></div>";
      stage.innerHTML = '<video autoplay muted loop playsinline preload="auto" poster="' + esc(media(v.poster)) + '" src="' + esc(media(v.src)) + '" width="' + v.w + '" height="' + v.h + '"></video>' +
        '<div class="wgrid" style="grid-template-columns:repeat(' + v.cols + ',1fr);grid-template-rows:repeat(' + v.rows + ',1fr)">' + cells + "</div>";
      $("#wlegend").innerHTML = FAM_ORDER.map(function (f) {
        return '<div><b style="color:' + FAM[f].color + '">' + (FAM[f].label === "Robot" ? "Robot appearance" : FAM[f].label) + "</b> " + esc(h.edits[f] || "") + "</div>";
      }).join("");
      var vid = stage.querySelector("video"); var p = vid.play(); if (p && p.catch) p.catch(function () {});
    }
    tabs.addEventListener("click", function (e) { var b = e.target.closest(".wtab"); if (b) show(+b.dataset.i); });
    show(0);
  }

  function renderStats(stats) {
    $("#stats").innerHTML = stats.map(function (s) {
      return '<div class="stat"><div class="v">' + (s.prov ? prov(s.v) : esc(s.v)) + '</div><div class="k">' + esc(s.k) + "</div></div>";
    }).join("");
  }

  /* ---------- method / verifier ---------- */
  function renderFamilies(fams) {
    $("#families").innerHTML = "<thead><tr><th>Family</th><th>Mild</th><th>Moderate</th><th>Strong</th></tr></thead><tbody>" +
      fams.map(function (f) { return "<tr><td>" + famChip(f.key) + "</td><td>" + esc(f.a) + "</td><td>" + esc(f.b) + "</td><td>" + esc(f.c) + "</td></tr>"; }).join("") + "</tbody>";
  }
  /* ---------- six families, one pipeline ---------- */
  function vb(k) { return '<span class="vb ' + k + '">' + k + "</span>"; }
  function renderFamilyPipelines(P, M) {
    var F = P.family_pipelines; if (!F) return;
    var media = {};
    (M.gallery || []).forEach(function (g) { media[g.unit] = { g: g, rej: false }; });
    (M.rejected || []).forEach(function (g) { media[g.unit] = { g: g, rej: true }; });
    var variants = {}; (P.families || []).forEach(function (f) { variants[f.key] = f; });
    $("#fp-lead").textContent = F.lead;
    $("#fp-flow").innerHTML = F.flow.map(function (s, i) {
      var badges = i === 1 ? vb("plan") : i === 3 ? vb("judge") : "";
      return '<div class="fp-step' + (i === 2 ? " gen" : "") + '"><h4>' + esc(s.t) + "</h4><small>" + esc(s.d) + "</small>" +
        (badges ? '<div class="fp-b">' + badges + "</div>" : "") + "</div>";
    }).join('<span class="fp-arrow" aria-hidden="true">→</span>');
    $("#fp-roles").innerHTML = F.vlm_roles.map(function (r) {
      return '<div class="fp-role">' + vb(r.key) + "<p><b>" + esc(r.name) + "</b> · " + esc(r.model) + " — " + esc(r.d) + "</p></div>";
    }).join("");
    var checks = F.checks;
    $("#fp-tabs").innerHTML = F.families.map(function (f, i) {
      return '<button class="fp-tab' + (i ? "" : " on") + '" role="tab" aria-selected="' + (i ? "false" : "true") + '" data-k="' + f.key +
        '"><i style="background:' + FAM[f.key].color + '"></i>' + esc(f.key === "robot_appearance" ? "Robot appearance" : FAM[f.key].label) + "</button>";
    }).join("");
    $("#fp-panels").innerHTML = F.families.map(function (f, i) {
      var v = variants[f.key] || {};
      var chips = checks.map(function (c) {
        var badge = c[0] === "edit" || c[0] === "ghost" || c[0] === "start" ? vb("judge") : "";
        return '<span class="fp-chk' + (c[0] === f.bite ? " bite" : "") + '">' + esc(c[1]) + badge + "</span>";
      }).join("");
      var bars = checks.map(function (c) {
        var x = f.share[c[0]] || 0;
        return '<div class="bar fp-bar' + (c[0] === f.bite ? " bite" : "") + '"><label>' + esc(c[1]) + '</label><div class="track"><div class="fill" style="width:' + x +
          "%;background:" + (c[0] === f.bite ? FAM[f.key].color : "#cbd5e1") + '"></div></div><span class="pct">' + prov(x + "%") + "</span></div>";
      }).join("");
      var ex = f.examples.map(function (u) {
        var m = media[u]; if (!m) return "";
        var g = m.rej && f.failed && f.failed[u] ? Object.assign({}, m.g, { failed: f.failed[u] }) : m.g;
        return pairCard(g, m.rej);
      }).join("");
      return '<div class="fp-panel" role="tabpanel" data-k="' + f.key + '" style="--fc:' + FAM[f.key].color + '"' + (i ? " hidden" : "") + ">" +
        '<div class="fp-info card">' +
        '<div class="fp-mini"><span class="fp-node">' + (f.key === "object" ? "Tables or swap planner" : "Library or adapted") + vb("plan") +
        '</span><span class="fp-arrow">→</span><span class="fp-node">H3-turbo</span><span class="fp-tail"><span class="fp-arrow">→</span><span class="fp-chks">' + chips +
        '</span><span class="fp-arrow">→</span><span class="fp-node ok">Release</span></span></div>' +
        '<div class="fp-grid"><div><h4>What changes</h4><p>' + esc(f.changes) + "</p>" +
        '<ul class="fp-var"><li><b>a</b> ' + esc(v.a) + "</li><li><b>b</b> " + esc(v.b) + "</li><li><b>c</b> " + esc(v.c) + "</li></ul></div>" +
        "<div><h4>What must stay</h4><p>" + esc(f.keeps) + "</p><h4>Where the request comes from</h4><p>" + esc(f.request) + "</p></div></div>" +
        '<h4>Which check bites</h4><p class="fp-bite">' + esc(f.bite_text) + "</p>" +
        '<div class="bars fp-bars">' + bars + "</div>" +
        '<p class="note">' + prov(f.rejected.toLocaleString("en-US")) + " of " + f.n.toLocaleString("en-US") + " renders rejected.</p></div>" +
        '<div class="fp-ex">' + ex + "</div></div>";
    }).join("");
    $("#fp-note").textContent = F.share_note;
    function show(k) {
      Array.prototype.forEach.call(document.querySelectorAll(".fp-tab"), function (b) {
        var on = b.dataset.k === k; b.classList.toggle("on", on); b.setAttribute("aria-selected", on ? "true" : "false");
      });
      Array.prototype.forEach.call(document.querySelectorAll(".fp-panel"), function (p) { p.hidden = p.dataset.k !== k; });
      try { localStorage.setItem("mw-family", k); } catch (e) {}
    }
    $("#fp-tabs").addEventListener("click", function (e) { var b = e.target.closest(".fp-tab"); if (b) show(b.dataset.k); });
    var saved = null; try { saved = localStorage.getItem("mw-family"); } catch (e) {}
    var q = /[?&]family=([a-z_]+)/.exec(location.search);
    saved = q ? q[1] : saved;
    if (saved && F.families.some(function (f) { return f.key === saved; })) show(saved);
    watch($("#fp-panels"));
  }

  function renderChecks(P) {
    var icons = { camera: "◎", keypoints: "⌖", object: "◆", edit: "✎", ghost: "◌", temporal: "≋", start: "⏮", visibility: "☀" };
    $("#checks").innerHTML = P.checks.map(function (c) {
      return '<div class="check"><h3><span class="ic">' + icons[c.key] + "</span>" + esc(c.name) + '</h3><div class="how">' + esc(c.how) + '</div><div class="rule">' + esc(c.rule) +
        '</div><div class="catches">' + esc(c.catches) + '</div><div class="au"><span>Ref. AUROC <b>' + esc(c.ref) + "</b></span><span>Visual AUROC <b>" + esc(c.vis) + "</b></span></div></div>";
    }).join("");
    $("#checks-note").textContent = P.checks_note;
    $("#vstats").innerHTML = P.validation.map(function (s) { return '<div class="vstat"><div class="v">' + esc(s.v) + '</div><div class="k">' + esc(s.k) + "</div></div>"; }).join("");
    $("#baselines").innerHTML = P.baselines_metrics.map(function (b) { return '<div class="bm"><span>' + esc(b.name) + "<small>" + esc(b.k) + "</small></span><b>" + esc(b.v) + "</b></div>"; }).join("");
    var A = P.audit;
    if (A) {
      $("#audit-lead").textContent = A.lead;
      $("#audit").innerHTML = "<thead><tr>" + A.columns.map(function (c) { return "<th>" + esc(c) + "</th>"; }).join("") + "</tr></thead><tbody>" +
        A.rows.map(function (row) { return "<tr" + (/released/.test(row[0]) ? ' class="total"' : "") + ">" + row.map(function (c) { return "<td>" + esc(c) + "</td>"; }).join("") + "</tr>"; }).join("") + "</tbody>";
      $("#audit-note").textContent = A.note;
    }
    $("#blindspots").innerHTML = P.blind_spots.map(function (b) { return "<li>" + esc(b) + "</li>"; }).join("");
    $("#notgated").innerHTML = P.reported_not_gated.map(function (b) { return '<span class="chip">' + esc(b) + "</span>"; }).join("");
  }
  function renderRelease(P) {
    var r = P.release, pct = r.released / r.rendered * 100;
    $("#donut").innerHTML = "<span>" + (r.prov ? prov(r.rate + "%") : esc(r.rate + "%")) + "<small>released</small></span>";
    $("#donut").style.background = "conic-gradient(var(--ok) 0 " + pct.toFixed(2) + "%, #fecaca " + pct.toFixed(2) + "% 100%)";
    $("#rel-legend").innerHTML = "<div><b>" + prov(r.released.toLocaleString("en-US")) + "</b> released</div><div><b>" + r.rendered.toLocaleString("en-US") +
      "</b> requests (six families × up to three strengths, plus compositional edits)</div><div><b>" + prov(r.frames) + "</b> frames · <b>" + prov(String(r.hours)) + "</b> h of video</div><div class=\"muted\" style=\"font-size:13px\">Rejected renders of the first strength drawn per family get up to two new seeds; the rate counts the final decision per request.</div>";
    $("#fam-bars").innerHTML = r.families.map(function (f) {
      return '<div class="bar"><span>' + famChip(f.key) + '</span><div class="track"><div class="fill" style="width:' + f.rate + "%;background:" + FAM[f.key].color + '"></div></div><span class="pct">' + prov(f.rate.toFixed(0) + "%") + "</span></div>";
    }).join("");
    $("#fam-note").textContent = r.family_note + " Scene edits most often re-frame the view or redraw the robot.";
    var fm = P.fail_modes;
    var h = "<thead><tr><th>Family</th>" + fm.columns.map(function (c, i) { return "<th>" + esc(c) + (i ? " %" : "") + "</th>"; }).join("") + "</tr></thead><tbody>";
    fm.rows.forEach(function (row) {
      var vals = row.slice(2), mx = Math.max.apply(null, vals);
      h += "<tr" + (row[0] === "All" ? ' class="total"' : "") + "><td>" + esc(row[0]) + "</td><td>" + prov(row[1].toLocaleString("en-US")) + "</td>" +
        vals.map(function (v) { var a = v / 100; return '<td><span class="heat" style="background:rgba(220,38,38,' + (a * 0.55).toFixed(2) + ")" + (v === mx ? ";font-weight:800" : "") + '">' + prov(String(v)) + "</span></td>"; }).join("") + "</tr>";
    });
    $("#failmodes").innerHTML = h + "</tbody>";
    $("#failmodes-cap").textContent = fm.caption;
  }

  function renderCombo(items) {
    var grid = $("#combo-grid");
    if (!grid) return;
    grid.innerHTML = items.map(function (g) { return pairCard(g, false); }).join("");
    watch(grid);
  }

  /* ---------- gallery ---------- */
  var gstate = { family: "all", dataset: "all", domain: "all", shown: GALLERY_PAGE };
  function pairCard(g, rejected) {
    var v = g.video;
    var right = rejected ? '<span class="vlab bad">Re-rendered · ✗ rejected</span>' : '<span class="vlab ok">Re-rendered · ✓ released</span>';
    var reason = "";
    if (rejected) {
      var R = REASON[g.reason] || { t: g.reason, d: "" };
      reason = '<div class="reason"><b>' + esc(R.t) + "</b> — " + esc(R.d) + ' <span class="muted">Failed: ' + g.failed.map(function (f) { return esc(CHECK_NAME[f] || f); }).join(", ") + "</span></div>";
    }
    return '<article class="gcard"><div class="vwrap" style="aspect-ratio:' + v.w + "/" + v.h + '">' + videoTag(v) +
      '<div class="pair"><div><span class="vlab">Source</span></div><div>' + right + "</div></div></div>" +
      '<div class="gbody"><div class="gtitle">' + esc(g.dataset) + ' <span class="emb">' + esc(g.embodiment) + '</span><span class="spacer"></span>' +
      famChip(g.family, g.variant) + ' <span class="tag plain">' + (g.domain === "sim" ? "sim" : "real") + "</span></div>" +
      (g.task ? '<div class="gtask"><b>Task</b> · ' + esc(cap(g.task)) + "</div>" : "") +
      (g.edit ? '<div class="gedit" title="' + esc(g.edit) + '">' + esc(g.edit) + "</div>" : "") + reason + "</div></article>";
  }
  function interleave(items) {
    var buckets = {}, order = [];
    items.forEach(function (g) { if (!buckets[g.dataset]) { buckets[g.dataset] = []; order.push(g.dataset); } buckets[g.dataset].push(g); });
    var out = [], k = 0;
    while (out.length < items.length) {
      order.forEach(function (d) { var b = buckets[d]; if (b.length) out.push(b.splice((k * 7) % b.length, 1)[0]); });
      k++;
    }
    return out;
  }
  function renderGallery(items) {
    items = interleave(items);
    var datasets = [], seen = {};
    items.forEach(function (g) { if (!seen[g.dataset]) { seen[g.dataset] = 0; datasets.push(g.dataset); } seen[g.dataset]++; });
    var famCount = {}; items.forEach(function (g) { famCount[g.family] = (famCount[g.family] || 0) + 1; });
    function match(g, skip) {
      return (skip === "family" || gstate.family === "all" || g.family === gstate.family) && (skip === "dataset" || gstate.dataset === "all" || g.dataset === gstate.dataset) &&
        (skip === "domain" || gstate.domain === "all" || g.domain === gstate.domain);
    }
    function avail(kind, val) {  // samples this chip would show given the other two filters
      return items.filter(function (g) { return match(g, kind) && (val === "all" || g[kind] === val); }).length;
    }
    function btn(kind, val, label, n, dot) {
      if (n != null && val !== "all") n = avail(kind, val);
      if (val !== "all" && gstate[kind] !== val && avail(kind, val) === 0) return "";
      return '<button class="fbtn' + (gstate[kind] === val ? " on" : "") + '" data-k="' + kind + '" data-v="' + esc(val) + '">' + (dot ? '<i style="background:' + dot + '"></i>' : "") + esc(label) + (n != null ? " <small>" + n + "</small>" : "") + "</button>";
    }
    function draw() {
      var f = $("#filters");
      f.innerHTML = '<div class="frow"><span class="fl">Source</span>' + btn("domain", "all", "All", items.length) + btn("domain", "sim", "Simulated", null, "#a78bfa") + btn("domain", "real", "Real", null, "#34d399") + "</div>" +
        '<div class="frow"><span class="fl">Family</span>' + btn("family", "all", "All") + FAM_ORDER.map(function (k) { return btn("family", k, FAM[k].label === "Robot" ? "Robot appearance" : FAM[k].label, famCount[k] || 0, FAM[k].color); }).join("") + "</div>" +
        '<div class="frow"><span class="fl">Collection</span>' + btn("dataset", "all", "All") + datasets.map(function (d) { return btn("dataset", d, d, seen[d]); }).join("") + "</div>";
      var sel = items.filter(function (g) { return match(g); });
      var shown = sel.slice(0, gstate.shown);
      $("#gcount").textContent = "Showing " + shown.length + " of " + sel.length + " matching samples (" + items.length + " in the gallery).";
      $("#ggrid").innerHTML = shown.map(function (g) { return pairCard(g, false); }).join("") || '<p class="muted">No sample for this combination in the gallery.</p>';
      $("#gmore").innerHTML = sel.length > shown.length ? '<button id="gmore-btn">Show ' + Math.min(GALLERY_PAGE * 2, sel.length - shown.length) + " more (" + (sel.length - shown.length) + " hidden)</button>" : "";
      watch($("#ggrid"));
    }
    $("#filters").addEventListener("click", function (e) {
      var b = e.target.closest(".fbtn"); if (!b || b.disabled) return;
      gstate[b.dataset.k] = b.dataset.v; gstate.shown = GALLERY_PAGE; draw();
    });
    $("#gmore").addEventListener("click", function (e) { if (e.target.id === "gmore-btn") { gstate.shown += GALLERY_PAGE * 2; draw(); } });
    draw();
  }
  function renderRejects(items) {
    $("#rgrid").innerHTML = items.map(function (g) { return pairCard(g, true); }).join("");
    watch($("#rgrid"));
  }

  /* ---------- ghost arm ---------- */
  function renderGhost(items) {
    $("#gvids").innerHTML = items.map(function (g) {
      var v = g.video;
      return '<article class="gcard"><div class="vwrap" style="aspect-ratio:' + v.w + "/" + v.h + '">' + videoTag(v) +
        '<div class="tri"><div><span class="vlab">Source</span></div><div><span class="vlab bad">Both arms described</span></div><div><span class="vlab ok">Visible arm only</span></div></div></div>' +
        '<div class="gbody"><div class="gtitle">RoboTwin 2.0 <span class="emb">' + esc(cap(g.unit.split("-")[1].split("_")[0]).replace("Ur5", "UR5") + " ×2") + '</span><span class="spacer"></span>' + famChip(g.unit.split("__")[1].replace(/_(mild|moderate|strong)$/, "")) + "</div>" +
        '<div class="gtask"><b>Task</b> · ' + esc(cap(g.task)) + "</div>" +
        '<div class="prompts"><div class="prompt old"><span class="k">Robot description · old</span>' + esc(g.robot_old || "") + '</div><div class="prompt new"><span class="k">Robot description · visibility-aware</span>' + esc(g.robot || "") + "</div></div></div></article>";
    }).join("");
    watch($("#gvids"));
  }

  /* ---------- benchmark ---------- */
  function renderBenchVideos(items) {
    var tabs = $("#btabs"), stage = $("#bstage");
    if (!items || !items.length) return;
    tabs.innerHTML = items.map(function (b, i) {
      var fam = b.unit.split("__")[1].replace(/_(mild|moderate|strong)$/, "");
      return '<button class="wtab' + (i ? "" : " on") + '" data-i="' + i + '"><i style="background:' + FAM[fam].color + '"></i>' + esc(FAM[fam].label === "Robot" ? "Robot appearance" : FAM[fam].label) + " · " + esc(b.unit.split("-")[1].replace(/([a-z])([A-Z])/g, "$1 $2")) + "</button>";
    }).join("");
    function show(i) {
      var b = items[i], v = b.video;
      Array.prototype.forEach.call(tabs.children, function (t, j) { t.classList.toggle("on", j === i); });
      var cells = b.panels.map(function (p, j) {
        var key = b.panel_keys[j], tk = "";
        if (j === 0) tk = '<span class="tk">source-video track</span>';
        if (j === 5) tk = '<span class="tk">action track</span>';
        var cls = key === "source" || key === "robot-only" ? "vlab" : "vlab";
        return "<div>" + tk + '<span class="' + cls + '"' + (key === "source" || key === "robot-only" ? ' style="background:rgba(132,204,22,.92);color:#0b1020"' : "") + ">" + esc(p.replace(" (action-track input)", "")) + "</span></div>";
      }).join("");
      stage.innerHTML = '<video autoplay muted loop playsinline preload="metadata" poster="' + esc(media(v.poster)) + '" src="' + esc(media(v.src)) + '" width="' + v.w + '" height="' + v.h + '"></video><div class="bgrid">' + cells + "</div>";
      $("#bcap").innerHTML = "<b>Task</b> · " + esc(cap(b.task)) + " &nbsp;·&nbsp; <b>Edit</b> · " + esc(b.edit);
      var vid = stage.querySelector("video");
      if (io) { vid.removeAttribute("autoplay"); io.observe(vid); }
    }
    tabs.addEventListener("click", function (e) { var t = e.target.closest(".wtab"); if (t) show(+t.dataset.i); });
    show(0);
  }
  function cell(v) {
    var s = String(v), best = s.indexOf("**") === 0;
    if (best) s = s.slice(2);
    var cls = best ? "best" : s === "TBD" ? "tbd" : "";
    return "<td" + (cls ? ' class="' + cls + '"' : "") + ">" + fmt(s.replace(/^\+/, "+")) + "</td>";
  }
  function renderBenchTables(P) {
    var m = P.bench_main, h = "<thead><tr>";
    var g = m.groups, i = 0;
    while (i < g.length) { var j = i; while (j + 1 < g.length && g[j + 1] === g[i]) j++; h += '<th class="grp" colspan="' + (j - i + 1) + '">' + esc(g[i]) + "</th>"; i = j + 1; }
    h += "</tr><tr>" + m.columns.map(function (c) { return "<th>" + esc(c) + "</th>"; }).join("") + "</tr></thead><tbody>";
    m.sections.forEach(function (s) {
      if (s.title) h += '<tr class="sec"><td colspan="' + m.columns.length + '">' + esc(s.title) + "</td></tr>";
      s.rows.forEach(function (r) { h += "<tr>" + r.map(cell).join("") + "</tr>"; });
    });
    $("#bench-main").innerHTML = h + "</tbody>";
    $("#bench-main-cap").textContent = m.caption + " Bold: best in track. Class: G general, S sim-to-real, R robot-trained.";
    var sb = P.bench_samebase;
    $("#bench-samebase").innerHTML = "<thead><tr>" + sb.columns.map(function (c) { return "<th>" + esc(c) + "</th>"; }).join("") + "</tr></thead><tbody>" +
      sb.rows.map(function (r) { return "<tr" + (r[0].charAt(0) === "Δ" ? ' class="delta"' : "") + ">" + r.map(cell).join("") + "</tr>"; }).join("") + "</tbody>";
    $("#bench-samebase-cap").textContent = sb.caption;
    var tp = P.throughput;
    $("#throughput").innerHTML = "<thead><tr>" + tp.columns.map(function (c) { return "<th>" + esc(c) + "</th>"; }).join("") + "</tr></thead><tbody>" +
      tp.rows.map(function (r) { return "<tr>" + r.cells.map(function (c, k) { return "<td>" + ((r.prov || []).indexOf(k) >= 0 ? prov(c) : esc(c)) + "</td>"; }).join("") + "</tr>"; }).join("") + "</tbody>";
    $("#throughput-cap").textContent = tp.caption;
    $("#findings").innerHTML = P.findings.map(function (f) { return '<div class="finding"><h3>' + esc(f.t) + "</h3><p>" + esc(f.d) + "</p></div>"; }).join("");
  }

  function renderAblation(P) {
    var a = P.ablation;
    $("#ablation").innerHTML = "<thead><tr>" + a.columns.map(function (c) { return "<th>" + esc(c) + "</th>"; }).join("") + "</tr></thead><tbody>" +
      a.rows.map(function (r) { return "<tr><td><b>" + esc(r[0]) + "</b></td><td>" + esc(r[1]) + "</td><td>" + fmt(r[2]).replace("TBD", '<span class="tbd" style="color:var(--ink-3);font-style:italic">TBD</span>') + "</td></tr>"; }).join("") + "</tbody>";
    $("#ablation-cap").textContent = a.caption;
    $("#edit-gate-note").innerHTML = "<b>The edit gate in production.</b> " + fmt(a.edit_gate_note);
  }

  /* ---------- ablations: question / setup / result / takeaway per component ---------- */
  function renderAblations(P) {
    var A = P.ablations; if (!A) return;
    $("#abl-lead").textContent = A.lead;
    function row(k, v, cls) { return '<div class="abl-row' + (cls ? " " + cls : "") + '"><h4 class="abl-k">' + k + "</h4><p>" + fmt(v) + "</p></div>"; }
    function table(t) {
      return '<div class="tbl-wrap"><table class="t abl-t"><thead><tr>' + t.columns.map(function (c) { return "<th>" + esc(c) + "</th>"; }).join("") + "</tr></thead><tbody>" +
        t.rows.map(function (r) { return "<tr" + (r[0] === "All" ? ' class="total"' : r[0] === "Full rule" ? ' class="base"' : "") + ">" + r.map(cell).join("") + "</tr>"; }).join("") + "</tbody></table></div>";
    }
    function bars(b) {
      return '<div class="bars abl-bars">' + b.map(function (x) {
        return '<div class="bar"><label>' + esc(x.label) + '</label><div class="track"><div class="fill" style="width:' + x.v + "%;background:" + (x.hl ? "var(--ok)" : "#94a3b8") +
          '"></div></div><span class="pct">' + fmt(x.txt) + "</span></div>";
      }).join("") + "</div>";
    }
    function card(it) {  // conclusion first: the takeaway sits directly under the title
      var vis = it.table ? table(it.table) : it.bars ? bars(it.bars) : "";
      return '<article class="card abl-card' + (it.fig ? " wide" : "") + '" id="abl-' + it.key + '"><div class="abl-text"><h3>' + esc(it.t) + "</h3>" +
        row("Takeaway", it.takeaway, "tk") + row("Question", it.q) + row("Setup", it.setup) + row("Result", it.result) +
        '</div><div class="abl-vis" data-fig="' + esc(it.fig || "") + '">' + vis + "</div></article>";
    }
    // "verifier" (check ablation on model labels) sits next to the human-audited one in the Verifier chapter; "family" (per-family
    // rejections under the historical rule) is not shown: the Dataset chapter has the same table under the released rule.
    var slot = $("#abl-verifier-slot");
    if (slot) slot.innerHTML = A.items.filter(function (it) { return it.key === "verifier"; }).map(card).join("");
    $("#abl-cards").innerHTML = A.items.filter(function (it) { return it.key !== "family" && !(slot && it.key === "verifier"); }).map(card).join("");
    Array.prototype.forEach.call(document.querySelectorAll(".abl-vis[data-fig]"), function (v) {
      var f = v.dataset.fig && document.getElementById(v.dataset.fig);
      if (f) v.appendChild(f);
    });
    var pend = (A._pending || []).filter(function (x) { return !x.result; });
    $("#abl-pending").innerHTML = pend.length ? pend.map(function (x) {
      return '<div class="abl-pend"><span class="tag plain">In progress</span><h3>' + esc(x.t) + "</h3><p>" + esc(x.q) + "</p></div>";
    }).join("") : "";
    $("#abl-note").textContent = A.note.replace(/\[\[|\]\]/g, "");
  }

  function renderSources(S, M) {
    var poster = {};
    (M.hero || []).concat(M.gallery || []).forEach(function (x) {
      var p = x.video ? x.video.poster : (x.poster || null);
      if (p) (poster[x.group] = poster[x.group] || []).push({ p: p, cols: (x.video && x.video.cols) || 1, rows: (x.video && x.video.rows) || 1, robot: x.robot || "" });
    });
    function pick(r) {
      var c = poster[r.group] || [];
      return c.filter(function (q) { return r.match && q.robot.indexOf(r.match) >= 0; })[0] || c[0];
    }
    $("#src-lead").textContent = S.lead;
    ["sim", "real"].forEach(function (k) {
      var rows = S[k], n = rows.reduce(function (a, r) { return a + r.n; }, 0);
      var cols = {}; rows.forEach(function (r) { cols[r.collection] = 1; });
      $("#src-" + k + "-n").textContent = "· " + Object.keys(cols).length + " collections · " + rows.reduce(function (a, r) { return a + (r.configs || 1); }, 0) + " embodiments · " + n.toLocaleString("en-US") + " trajectories";
      $("#src-" + k).innerHTML = rows.map(function (r) {
        var q = pick(r);
        var img = '<div class="src-thumb">' + (q ? '<img loading="lazy" alt="" style="width:' + q.cols * 100 + '%;height:' + q.rows * 100 + '%" src="' + esc(media(q.p)) + '">' : "") + "</div>";
        return '<div class="src-card">' + img + '<div class="src-body"><div class="src-col">' + esc(r.collection) + '</div><b>' + esc(r.embodiment) + '</b><p>' + esc(r.robot) + '</p><div class="src-meta"><span>' + r.n + ' traj.</span><span class="chip">' + esc(r.geometry) + "</span></div></div></div>";
      }).join("");
    });
  }

  function renderDataset(P) {
    var d = P.dataset_compare;
    $("#dcompare").innerHTML = "<thead><tr>" + d.columns.map(function (x) { return "<th>" + esc(x) + "</th>"; }).join("") + "</tr></thead><tbody>" +
      d.rows.map(function (r, i) { return "<tr" + (i === d.rows.length - 1 ? ' class="total"' : "") + ">" + r.map(function (x) { return "<td>" + fmt(x) + "</td>"; }).join("") + "</tr>"; }).join("") + "</tbody>";
    $("#dcompare-cap").textContent = d.caption;
    var cv = P.coverage;
    if (cv) {
      $("#coverage-lead").innerHTML = fmt(cv.lead);
      $("#coverage").innerHTML = "<thead><tr>" + cv.columns.map(function (x) { return "<th>" + esc(x) + "</th>"; }).join("") + "</tr></thead><tbody>" +
        cv.rows.map(function (r) { return "<tr" + (r[0] === "All" ? ' class="total"' : "") + ">" + r.map(function (x) { return "<td>" + fmt(x) + "</td>"; }).join("") + "</tr>"; }).join("") + "</tbody>";
      $("#coverage-cap").textContent = cv.caption;
    }
    $("#bibtext").textContent = P.bibtex;
  }

  /* Long tables: <table data-keep="N"> shows its first N body rows (last |N| if negative) and a button for the rest. */
  function keyRows() {
    Array.prototype.forEach.call(document.querySelectorAll("table[data-keep]"), function (t) {
      var k = +t.dataset.keep, rows = t.tBodies[0] ? t.tBodies[0].rows : [], n = rows.length, hidden = 0;
      Array.prototype.forEach.call(rows, function (r, i) {
        if (k > 0 ? i >= k : i < n + k) { r.classList.add("more-row"); hidden++; }
      });
      if (!hidden) return;
      t.classList.add("keyrows");
      var b = document.createElement("button");
      b.type = "button"; b.className = "rows-more"; b.textContent = "Show all rows";
      b.addEventListener("click", function () { t.classList.remove("keyrows"); b.remove(); });
      (t.closest(".tbl-wrap") || t).insertAdjacentElement("afterend", b);
    });
  }
  /* Open folded notes and collapsed tables around an anchor target. */
  function reveal(el) {
    for (var p = el; p; p = p.parentElement) if (p.tagName === "DETAILS") p.open = true;
    var t = el.closest && el.closest("table.keyrows");
    if (t) { t.classList.remove("keyrows"); var b = (t.closest(".tbl-wrap") || t).nextElementSibling; if (b && b.className === "rows-more") b.remove(); }
  }

  function wireCopy() {
    document.addEventListener("click", function (e) {
      var b = e.target.closest("[data-copy]"); if (!b) return;
      var t = $(b.dataset.copy).textContent;
      function done() { b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1400); }
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(t).then(done, done);
      else { var ta = document.createElement("textarea"); ta.value = t; document.body.appendChild(ta); ta.select(); try { document.execCommand("copy"); } catch (x) {} ta.remove(); done(); }
    });
  }

  function render(paper, mediaData, meta) {
    MEDIA_BASE = meta.media_base || "";
    NUM = (meta.numbers && meta.numbers.values) || {};
    paper = JSON.parse(fill(JSON.stringify(paper)));
    fillDom(document.body);
    Array.prototype.forEach.call(document.querySelectorAll("[data-rel]"), function (a) { a.setAttribute("href", media(a.dataset.rel)); });
    var steps = [
      function () { renderWorlds(mediaData.hero); },
      function () { renderStats(paper.stats); },
      function () { renderSources(paper.sources, mediaData); },
      function () { renderFamilies(paper.families); },
      function () { renderFamilyPipelines(paper, mediaData); },
      function () { renderChecks(paper); },
      function () { renderRelease(paper); },
      function () { renderGallery(mediaData.gallery || []); },
      function () { renderCombo(mediaData.combo || []); },
      function () { renderRejects(mediaData.rejected || []); },
      function () { renderGhost(mediaData.ghost || []); },
      function () { renderBenchVideos(mediaData.bench || []); },
      function () { renderBenchTables(paper); },
      function () { renderAblation(paper); },
      function () { renderAblations(paper); },
      function () { renderDataset(paper); }
    ];
    steps.forEach(function (f) { try { f(); } catch (e) { if (window.console) console.error(e); } });
    keyRows();
    var target = location.hash.length > 1 && document.getElementById(location.hash.slice(1));
    if (target) { reveal(target); setTimeout(function () { target.scrollIntoView({ behavior: "instant", block: "start" }); }, 60); }
    window.addEventListener("hashchange", function () {
      var t = location.hash.length > 1 && document.getElementById(location.hash.slice(1));
      if (t) { reveal(t); t.scrollIntoView({ block: "start" }); }
    });
    $("#built").textContent = meta.source === "embedded" ? "Data: embedded snapshot" + (meta.built ? " (" + meta.built + ")" : "") : "Data: data/*.json";
  }

  /* ---------- language (EN / 中文) ----------
     window.I18N_ZH (assets/js/i18n_zh.js): exact[normalized English innerHTML] = Chinese innerHTML, plus re: [[regex, replacement]]
     for strings with counts. Untranslated elements stay in English; edit prompts and BibTeX are never translated. */
  var I18N_SEL = "h1,h2,h3,h4,p,li,th,td,figcaption,summary,button,a,.kicker,.figcap,.k,.wcell .t,.wcell .d,.how,.rule,.catches,.lab,.note,.lead,.et,small,label,.src-col,.chip,.fl,.pill-status,.progress-state,.vlab,.gtask,.reason,.fam,.tag,.au span,.eyebrow,.authors,.wcap,.wtab-dom,.wtab-kind,.btn,#rel-legend > div,.gcount,.fp-node,.fp-chk";
  var LANG = (function () {
    var q = /[?&]lang=(zh|en)/.exec(location.search), l = q ? q[1] : null;
    try { l = l || localStorage.getItem("mw-lang"); } catch (e) {}
    return l === "zh" ? "zh" : "en";
  })();
  function norm(s) { return s.replace(/\s+/g, " ").trim(); }
  function skip(e) { return e.closest("pre,script,textarea,.no-i18n,.wlegend"); }
  function topOf(n) {
    var t = null;
    for (var e = n.nodeType === 1 ? n : n.parentElement; e && e !== document.body; e = e.parentElement) if (e.matches(I18N_SEL)) t = e;
    return t;
  }
  function tops(root) {
    var out = [], t = topOf(root);
    if (t) return [t];
    Array.prototype.forEach.call(root.querySelectorAll(I18N_SEL), function (e) { if (topOf(e) === e) out.push(e); });
    return out;
  }
  function zhOf(k) {
    var D = window.I18N_ZH || {}, ex = D.exact || {};
    if (Object.prototype.hasOwnProperty.call(ex, k)) return ex[k];
    var re = D.re || [];
    for (var i = 0; i < re.length; i++) { var r = new RegExp("^" + re[i][0] + "$"); if (r.test(k)) return k.replace(r, re[i][1]); }
    return null;
  }
  function translate(root) {
    if (LANG !== "zh") return;
    tops(root).forEach(function (e) {
      if (skip(e) || (e.dataset.zh != null && e.dataset.zh === e.innerHTML)) return;
      var z = zhOf(norm(e.innerHTML));
      if (z == null) return;
      e.dataset.en = e.innerHTML; e.innerHTML = z; e.dataset.zh = e.innerHTML;
    });
  }
  function setLang(l) {
    LANG = l;
    try { localStorage.setItem("mw-lang", l); } catch (e) {}
    document.documentElement.lang = l === "zh" ? "zh-CN" : "en";
    var b = $("#lang-btn"); if (b) b.textContent = l === "zh" ? "EN" : "中文";
    if (l === "zh") translate(document.body);
    else Array.prototype.forEach.call(document.querySelectorAll("[data-en]"), function (e) { e.innerHTML = e.dataset.en; delete e.dataset.en; delete e.dataset.zh; });
  }
  function wireLang() {
    var b = $("#lang-btn");
    if (b) b.addEventListener("click", function () { setLang(LANG === "zh" ? "en" : "zh"); });
    if (window.MutationObserver) new MutationObserver(function (ms) {
      if (LANG !== "zh") return;
      ms.forEach(function (m) { translate(m.target.nodeType === 1 ? m.target : m.target.parentElement); });
    }).observe(document.body, { childList: true, subtree: true, characterData: true });
    setLang(LANG);
  }
  function dumpKeys() {
    var keys = {};
    function grab() { tops(document.body).forEach(function (e) { if (!skip(e)) { var k = norm(e.innerHTML); if (/[A-Za-z]/.test(k.replace(/<[^>]+>/g, ""))) keys[k] = 1; } }); }
    grab();
    Array.prototype.forEach.call(document.querySelectorAll(".wtab"), function (b) { b.click(); grab(); });
    var ta = document.createElement("textarea"); ta.id = "i18n-dump"; ta.textContent = JSON.stringify(Object.keys(keys)); document.body.appendChild(ta);
  }

  function boot() {
    wireCopy();
    wireLang();
    if (DUMP) setTimeout(dumpKeys, 3000);
    var emb = {};
    try { emb = JSON.parse($("#page-data").textContent || "{}"); } catch (e) { emb = {}; }
    function useEmbedded() { render(emb.paper || {}, emb.media || {}, { media_base: emb.media_base, built: emb.built, source: "embedded", numbers: emb.numbers }); }
    if (emb.prefer_embedded || !window.fetch || location.protocol === "file:") { useEmbedded(); return; }
    Promise.all(["data/paper.json", "data/media.json", "data/numbers.json"].map(function (u) {
      return fetch(u, { cache: "no-cache" }).then(function (r) { if (!r.ok) throw new Error(u); return r.json(); });
    })).then(function (d) { render(d[0], d[1], { media_base: "", source: "json", numbers: d[2] }); }, useEmbedded);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot); else boot();
})();
