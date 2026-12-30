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
  var GALLERY_PAGE = DUMP ? 1000 : window.innerWidth < 860 ? 3 : 6;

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
      if (e.isIntersecting && v.isConnected) {
        if (v.dataset.poster && !v.getAttribute("poster")) v.poster=v.dataset.poster;
        if (v.dataset.manual) {io.unobserve(v); return;}
        if (!v.getAttribute("src") && v.dataset.src) { v.src = v.dataset.src; }
        if (!reduceMotion.matches && !saveData && !$("#viewer").open) v.play().catch(function () {});
        else v.controls = true;
      } else if (!v.paused) { v.pause(); }
    });
  }, { rootMargin: "250px 0px" }) : null;
  function videoTag(info, cls) {
    return '<video class="' + (cls || "") + '" muted loop playsinline preload="none" data-poster="' + esc(media(info.poster)) +
      '" data-src="' + esc(media(info.src)) + '" width="' + info.w + '" height="' + info.h + '"></video>';
  }
  function watch(root) {
    Array.prototype.forEach.call((root || document).querySelectorAll("video[data-src]"), function (v) {
      if (v.dataset.watched) return;
      v.dataset.watched = "1";
      if (io) io.observe(v); else { v.src = v.dataset.src; v.controls=true; }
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
  /* All seven views come from one decoded frame of the original contact sheet. */
  const paths = {
    cube:"M12 2 3 7v10l9 5 9-5V7ZM3 7l9 5 9-5M12 12v10",
    pencil:"m3 21 5-1L21 7l-4-4L4 16ZM14 6l4 4",
    ghost:"M4 21V10a8 8 0 0 1 16 0v11l-4-3-4 3-4-3ZM9 9v2m6-2v2",
    start:"M5 4v16m14-16L8 12l11 8Z",
    sun:"M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1",
    quote:"M5 6h5v6c0 4-2 6-6 7l-1-2c3-1 4-2 4-5H3V8a2 2 0 0 1 2-2ZM16 6h5v6c0 4-2 6-6 7l-1-2c3-1 4-2 4-5h-4V8a2 2 0 0 1 2-2Z",
    prev:"m15 5-7 7 7 7",next:"m9 5 7 7-7 7",down:"m5 9 7 7 7-7",up:"M12 20V4m-7 7 7-7 7 7",
    arrow:"M3 12h18m-7-7 7 7-7 7",menu:"M3 8h18M3 16h18",close:"M5 5l14 14M5 19 19 5",
    grid:"M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7z",
    transcript:"M4 5h16M4 10h16M4 15h10M4 20h7",
    locate:"M12 2v3m0 14v3M2 12h3m14 0h3M12 4a8 8 0 1 0 0 16 8 8 0 1 0 0-16m0 6a2 2 0 1 0 0 4 2 2 0 1 0 0-4",
    pause:"M8 5v14M16 5v14",play:"M6 4v16l13-8Z",
    expand:"M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",
    info:"M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 11v5M12 7.5v.3",
    clock:"M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 6v6l4 2",
    data:"M4 6a8 3 0 1 0 16 0A8 3 0 1 0 4 6v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0",
    robot:"M3 21h13M5 21l3-5h4l2 5M7 12 4 7a3 3 0 0 1 4-4l9 4M12 13 9 7l7 3M18 6l-2 5 3 3m-1-8 4 3M12 13a3 3 0 1 1-6 0 3 3 0 1 1 6 0Z",
    layers:"m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
    camera:"M3 6h12v12H3ZM15 10l6-3v10l-6-3",
    check:"M12 2 3 6v5q0 7 9 11 9-4 9-11V6zM8 12l3 3 5-6"
  };
  function glyph(k) {
    return '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="'+(k==="pause"?3:1.8)+'" stroke-linejoin="round" stroke-linecap="round"><path d="'+paths[k]+'"/></svg>';
  }
  const word = (en, zh) => LANG === "zh" ? zh : en;
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const saveData = navigator.connection && navigator.connection.saveData;
  let refreshWorld = () => {};
  function renderWorlds(hero) {
    if (!hero || !hero.length) return;
    const stream = $("#stream"), choose = $("#robot-choice");
    const pair = $("#paired"), thumbs = $("#edits"), play = $("#play"), time = $("#timeline");
    const views = [...pair.querySelectorAll("canvas")], labels = $("#grid-labels");
    let index = 0, family = "robot_appearance", grid = false, paused = reduceMotion.matches || saveData;
    let visible = true, request, picture = null;
    const names = ["场景","光照","材质","干扰物","机械臂","物体"];
    const label = f => word(f==="clutter"?"Props":FAM[f].label, names[FAM_ORDER.indexOf(f)]);
    for (const [key, form] of FORMS) {
      const group = document.createElement("optgroup");
      group.label = form;
      hero.forEach((h,i) => {
        if ((FORM_OF[h.embodiment] || "single") === key)
          group.append(new Option(h.embodiment+" · "+h.dataset, i));
      });
      if(group.children.length) choose.append(group);
    }
    FAM_ORDER.forEach(f => {
      let button = document.createElement("button");
      button.innerHTML = "<canvas></canvas><span></span>";
      button.dataset.family = f;
      button.onclick = () => { family = f; grid = false; refreshWorld(); };
      thumbs.append(button);
    });
    const previews = [...thumbs.querySelectorAll("canvas")];
    function tile(c, image, j) {
      const v = hero[index].video, w = v.w/v.cols, h = v.h/v.rows;
      if(c.width!==w || c.height!==h) { c.width = w; c.height = h; }
      c.getContext("2d").drawImage(image, (j%v.cols)*w, Math.floor(j/v.cols)*h, w, h, 0, 0, w, h);
    }
    function draw() {
      const h = hero[index];
      const frame = stream.readyState >= 2 ? stream : picture;
      if (!frame) return;
      if (!grid) {
        tile(views[0],frame,0);
        tile(views[1],frame,h.panels.indexOf(family));
      }
      previews.forEach((c,i) => tile(c,frame,h.panels.indexOf(FAM_ORDER[i])));
      const ratio = stream.currentTime/(stream.duration || h.video.sec);
      time.value = Math.round(1000*ratio);
      time.style.setProperty("--pct",time.value/10+"%");
      $("#clock").textContent = stream.currentTime.toFixed(1)+" / "+(stream.duration || h.video.sec).toFixed(1)+"s";
    }
    function player() {
      play.innerHTML = glyph(stream.paused?"play":"pause");
      play.title = word(stream.paused?"Play":"Pause",stream.paused?"播放":"暂停");
      play.setAttribute("aria-label",play.title);
    }
    function loop() {
      draw();
      if (!stream.paused && visible && "requestVideoFrameCallback" in stream)
        request = stream.requestVideoFrameCallback(loop);
    }
    function toggle() {
      if (paused || !visible || document.hidden || $("#viewer").open && !$("#viewer").contains(stream)) stream.pause();
      else stream.play().catch(player);
    }
    stream.onplay = () => {
      if (request!=null) stream.cancelVideoFrameCallback(request);
      player(); loop();
    };
    if (!("requestVideoFrameCallback" in stream)) stream.ontimeupdate = draw;
    stream.onpause = player;
    stream.onloadeddata = stream.onseeked = draw;
    stream.onerror = () => {
      $("#unavailable").hidden = false;
      $("#unavailable").textContent = word("Video unavailable · showing preview","视频不可用，当前为预览图");
    };
    function change(i) {
      index = (i+hero.length)%hero.length;
      choose.value = index;
      const v = hero[index].video;
      picture = null;
      views.concat(previews).forEach(c=>c.getContext("2d").clearRect(0,0,c.width,c.height));
      $("#unavailable").hidden = true;
      stream.poster = media(v.poster);
      stream.src = media(v.src);
      const sheet = new Image();
      sheet.onload = () => { if (sheet.src===stream.poster) {picture=sheet;draw();} };
      sheet.src = stream.poster;
      $("#display").style.setProperty("--ratio",v.w/v.h);
      pair.style.setProperty("--tile",v.w/v.cols/(v.h/v.rows));
      $("#counter").textContent = String(index+1).padStart(2,"0")+" / "+hero.length;
      refreshWorld(); toggle();
    }
    refreshWorld = () => {
      const h = hero[index];
      const source = word("Source","原视频");
      const rejected = f => (h.not_released||[]).includes(f);
      const status = f => rejected(f) ? word("Rejected","未通过") : word("Released","已发布");
      $("#original").textContent = source;
      $("#variant").classList.toggle("rejected",rejected(family));
      $("#variant").textContent = label(family)+" · "+status(family);
      $("#task").textContent = cap(h.task);
      [...thumbs.children].forEach(b => {
        let f = b.dataset.family;
        b.setAttribute("aria-pressed", !grid && family===f);
        b.querySelector("span").textContent = label(f);
        b.title = h.edits[f];
      });
      $("#layout").setAttribute("aria-pressed",grid);
      $("#layout").title = grid ? word("Compare two views","对比两格") : word("All worlds","查看全部");
      $("#layout").setAttribute("aria-label", $("#layout").title);
      $("#display").classList.toggle("all",grid);
      pair.hidden = grid; labels.hidden = !grid;
      labels.innerHTML = h.panels.map(f => "<div><b>"+(f==="source"?source:label(f)+(rejected(f)?" ×":""))+"</b></div>").join("");
      labels.insertAdjacentHTML("beforeend", '<div class="sheet-title">'+glyph("layers")+'<strong>'+esc(h.dataset)+'</strong><span>'+esc(h.embodiment)+'</span></div>');
      $("#prompt").innerHTML = (grid?FAM_ORDER:[family]).map(f=>"<p><strong>"+label(f)+" · "+status(f)+"</strong> "+esc(h.edits[f])+"</p>").join("");
      player(); draw();
    };
    $("#prev").onclick = () => change(index-1);
    $("#next").onclick = () => change(index+1);
    choose.onchange = () => change(Number(choose.value));
    play.onclick = () => { paused = !stream.paused; toggle(); };
    $("#display").onclick = () => play.click();
    time.oninput = () => { if(stream.duration) stream.currentTime=stream.duration*time.value/1000; };
    $("#layout").onclick = () => { grid = !grid; refreshWorld(); };
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(entries => {visible=entries[0].isIntersecting;toggle();}).observe($("#display"));
    }
    document.addEventListener("visibilitychange",toggle);
    document.addEventListener("mw:focus",toggle);
    change(0);
  }

  function renderStats(stats) {
    const order=[1,2,3,0], icons=["layers","camera","robot","check"];
    const titles=[
      ["Verified video–action pairs","已验证的视频动作对"],
      ["Source demonstrations","原始演示"],
      ["Robot embodiments","机器人本体"],
      ["Action mismatch in human review","人工审核的动作不一致率"]
    ];
    $("#stats").innerHTML = order.map((j,i) => '<a href="'+["#dataset","#sources","#worlds","#v-human"][i]+'">'+
      glyph(icons[i])+'<span><strong>'+esc(stats[j].v)+'</strong><span class="local" data-zh-copy="'+titles[i][1]+'">'+titles[i][0]+'</span></span></a>').join("");
    localize();
  }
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
    $("#fp-tabs").addEventListener("keydown",e=>{
      const tabs=[...e.currentTarget.children], step=({ArrowRight:1,ArrowLeft:-1})[e.key];
      if (!step)return;
      e.preventDefault();
      const tab=tabs[(tabs.indexOf(e.target)+step+tabs.length)%tabs.length];tab.focus();tab.click();
    });
    $("#fp-tabs").addEventListener("click", function (e) { var b = e.target.closest(".fp-tab"); if (b) show(b.dataset.k); });
    var saved = null; try { saved = localStorage.getItem("mw-family"); } catch (e) {}
    var q = /[?&]family=([a-z_]+)/.exec(location.search);
    saved = q ? q[1] : saved;
    if (saved && F.families.some(function (f) { return f.key === saved; })) show(saved);
    watch($("#fp-panels"));
  }

  function renderChecks(P) {
    const icons = { camera:"camera", keypoints:"robot", object:"cube", edit:"pencil", ghost:"ghost", temporal:"clock", start:"start", visibility:"sun" };
    const zh = {camera:"相机视角",keypoints:"机器人运动",object:"操作物体",edit:"编辑是否完成",ghost:"多余部件",temporal:"时序稳定性",start:"初始状态",visibility:"曝光"};
    $("#checks").innerHTML = P.checks.map(function (c) {
      return '<div class="check"><h3><span class="ic">' + glyph(icons[c.key]) + '</span><span class="local" data-zh-copy="' + zh[c.key] + '">' + esc(c.name) + '</span></h3><div class="how">' + esc(c.how) + '</div><div class="rule">' + esc(c.rule) +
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
      '<div class="pair"><div><span class="vlab">Source</span></div><div>' + right + "</div></div>" + expandButton() + "</div>" +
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

    function match(g, skip) {
      return (skip === "family" || gstate.family === "all" || g.family === gstate.family) && (skip === "dataset" || gstate.dataset === "all" || g.dataset === gstate.dataset) &&
        (skip === "domain" || gstate.domain === "all" || g.domain === gstate.domain);
    }
    function avail(kind, val) {  // samples this chip would show given the other two filters
      return items.filter(function (g) { return match(g, kind) && (val === "all" || g[kind] === val); }).length;
    }
    function draw(append=false) {
      const f = $("#filters"), grid=$("#ggrid");
      const sel = items.filter(g => match(g));
      const shown = sel.slice(0,gstate.shown);
      const options = (kind,list) => list.map(([key,name])=>{
        const count=avail(kind,key);
        return '<option value="'+esc(key)+'"'+(gstate[kind]===key?' selected':'')+(count?'':' disabled')+'>'+esc(name)+' ('+count+')</option>';
      }).join("");
      const labels = ["场景","光照","材质","干扰物","机械臂","物体"];
      f.innerHTML='<div class="frow">'+["all",...FAM_ORDER].map((key,i)=>{
        const on = key===gstate.family;
        const text = i?word(FAM[key].label,labels[i-1]):word("All edits","全部编辑");
        return '<button class="fbtn'+(on?' on':'')+'" data-v="'+key+'" aria-pressed="'+on+'"'+
          (avail("family",key)?'':' disabled')+'>'+(i?'<i style="background:'+FAM[key].color+'"></i>':'')+text+'</button>';
      }).join("")+'</div><div class="picks"><select aria-label="Source" data-filter="domain">'+
        options("domain",[["all",word("All sources","全部来源")],["sim",word("Simulated","仿真")],["real",word("Real","真机")]])+
        '</select><select aria-label="Collection" data-filter="dataset">'+
        options("dataset",[["all",word("All collections","全部数据集")],...datasets.map(d=>[d,d])])+
        '</select></div>';
      $("#gcount").innerHTML=word("Showing "+shown.length+" of "+sel.length+" examples","显示 "+shown.length+" / "+sel.length+" 个样例")+
        (sel.length===items.length?'':' <button id="reset">'+word("Reset filters","重置筛选")+'</button>');
      if(!append){
        grid.querySelectorAll("video").forEach(v=>{ if(io)io.unobserve(v); v.pause(); });
        grid.replaceChildren();
      }
      grid.insertAdjacentHTML("beforeend",shown.slice(grid.children.length).map(g=>pairCard(g,false)).join(""));
      const left=sel.length-shown.length;
      $("#gmore").innerHTML=left?'<button id="gmore-btn">'+word("Load more","加载更多")+" · "+left+'</button>':"";
      watch(grid);
    }
    $("#filters").classList.add("no-i18n");
    $("#gcount").classList.add("no-i18n");
    $("#gcount").setAttribute("aria-live","polite");
    $("#filters").onclick = e => {
      const b = e.target.closest(".fbtn"); if(!b || b.disabled)return;
      gstate.family=b.dataset.v; gstate.shown=GALLERY_PAGE; draw();
      $('#filters [aria-pressed="true"]').focus({preventScroll:true});
    };
    $("#filters").onchange=e=>{
      const key=e.target.dataset.filter;
      gstate[key]=e.target.value;gstate.shown=GALLERY_PAGE;draw();
      $('#filters [data-filter="'+key+'"]').focus({preventScroll:true});
    };
    $("#gcount").onclick=e=>{
      if(e.target.id!=="reset")return;
      gstate={family:"all",dataset:"all",domain:"all",shown:GALLERY_PAGE};draw();
    };
    $("#gmore").onclick=()=>{
      const start=$("#ggrid").children.length;
      gstate.shown+=GALLERY_PAGE;draw(true);
      const first=$("#ggrid").children[start];
      if(first) $(".zoom",first).focus({preventScroll:true});
    };
    document.addEventListener("mw:lang",()=>draw(true));
    draw();
  }
  function renderRejects(items) {
    const cards = items.map(g=>pairCard(g,true));
    $("#rgrid").innerHTML = cards.slice(0,2).join("");
    if(cards.length>2){
      const more=document.createElement("details");
      more.className="fold";
      more.innerHTML='<summary class="local" data-zh-copy="查看更多未通过的案例">More rejected examples</summary><div class="ggrid">'+cards.slice(2).join("")+"</div>";
      $("#rgrid").after(more);watch(more);localize();
    }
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
      const old = $("video",stage); if(old && io){io.unobserve(old);old.pause();}
      Array.prototype.forEach.call(tabs.children, function (t, j) { t.classList.toggle("on", j === i); });
      var cells = b.panels.map(function (p, j) {
        var key = b.panel_keys[j], tk = "";
        if (j === 0) tk = '<span class="tk">source-video track</span>';
        if (j === 5) tk = '<span class="tk">action track</span>';
        var cls = key === "source" || key === "robot-only" ? "vlab" : "vlab";
        return "<div>" + tk + '<span class="' + cls + '"' + (key === "source" || key === "robot-only" ? ' style="background:rgba(132,204,22,.92);color:#0b1020"' : "") + ">" + esc(p.replace(" (action-track input)", "")) + "</span></div>";
      }).join("");
      stage.innerHTML = '<video muted loop playsinline preload="none" data-poster="' + esc(media(v.poster)) + '" data-src="' + esc(media(v.src)) + '" width="' + v.w + '" height="' + v.h + '"></video><div class="bgrid">' + cells + "</div>";
      $("#bcap").innerHTML = "<b>Task</b> · " + esc(cap(b.task)) + " &nbsp;·&nbsp; <b>Edit</b> · " + esc(b.edit);
      var vid = stage.querySelector("video");
      watch(stage);
      vid.controls=true;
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
      a.rows.map(function (r) { return "<tr><td><b>" + esc(r[0]) + "</b></td><td>" + esc(r[1]) + "</td><td>" + fmt(r[2]).replace("TBD", '<span class="tbd" style="color:var(--ink-3);font-weight:600">TBD</span>') + "</td></tr>"; }).join("") + "</tbody>";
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

  function localize() {
    document.querySelectorAll("[data-label-zh]").forEach(b=>{
      b.setAttribute("aria-label",word(b.dataset.labelEn,b.dataset.labelZh));
      b.title=b.getAttribute("aria-label");
    });
    document.querySelectorAll(".local").forEach(el=>{
      if (!el.dataset.original) el.dataset.original = el.textContent;
      const name = word(el.dataset.original, el.dataset.zhCopy);
      if (el.textContent !== name) el.textContent = name;
    });
    refreshWorld();
  }
  function policyPlot() {
    const panel=$("#policy-plot");
    const plots = ["#p-sim","#p-real"].map((key,i)=>{
      const rows = [...$("table",$(key).parentElement).tBodies[0].rows];
      const data = rows.map(r=>[r.cells[0].dataset.en||r.cells[0].textContent, ...[3,4].map(c=>parseFloat(r.cells[c].textContent))]);
      if(!i) data.pop();
      return data;
    });
    let selected=0;
    function show(){
      const data=plots[selected];
      const title=selected?word("Franka FR3","Franka FR3 真机"):word("RoboTwin 2.0","RoboTwin 2.0 仿真");
      const labels=selected?["原环境","光照","干扰物","背景"]:["原环境","光照","强光","新背景","机器人外观","混合"];
      panel.innerHTML='<div class="plot-top"><h3>'+word("Task success","任务成功率")+' · '+title+'</h3><div>'+
        [word("Simulation","仿真"),word("Real robot","真机")].map((t,i)=>'<button data-plot="'+i+'" aria-pressed="'+(selected===i)+'">'+t+'</button>').join("")+
        '</div></div><div class="plot-key"><span>'+word("Unverified","未筛选")+'</span><span>'+word("Verified","已筛选")+'</span></div>'+
        data.map(([name,a,b],i)=>'<div class="data-row"><span>'+esc(word(name,labels[i]))+'</span><div>'+
        [a,b].map(v=>'<div class="metric"><i style="width:'+v+'%"></i><b>'+v.toFixed(1)+'%</b></div>').join("")+
        '</div></div>').join("")+
        '<div class="plot-foot">'+word("0 to 100% success. ","成功率范围为 0 到 100%。")+
        (selected?word("60 trials per condition and training set.","每种条件、每个训练组各 60 次试验。"):word("Four tasks, three training seeds and 600 episodes per cell.","四个任务，三个训练种子，每个单元格 600 次评测。"))+'</div>';
    }
    panel.onclick=e=>{
      if(e.target.dataset.plot==null)return;
      selected=Number(e.target.dataset.plot);show();$('[aria-pressed="true"]',panel).focus({preventScroll:true});
    };
    document.addEventListener("mw:lang",show);show();
  }
  function wirePage() {
    document.querySelectorAll("video[data-manual]").forEach(v=>{
      if (io) io.observe(v); else v.poster = v.dataset.poster;
    });
    document.querySelectorAll("[data-icon]").forEach(b => b.innerHTML = glyph(b.dataset.icon));
    const menu = $("#mw-menu"), links = $("#nav-links"), dl = $(".downloads");
    function toggleMenu(open) {
      menu.setAttribute("aria-expanded",open);
      links.classList.toggle("opened",open);
      menu.innerHTML = glyph(open?"close":"menu");
    }
    menu.onclick = () => toggleMenu(!links.classList.contains("opened"));
    document.addEventListener("click",e=>{
      if (!e.composedPath().includes(menu) && links.classList.contains("opened")) toggleMenu(false);
      if (dl && (!dl.contains(e.target) || e.target.closest("a"))) dl.open = false;
      const a=e.target.closest("a[href^='#']");
      if(a) {
        const target=document.getElementById(a.hash.slice(1));
        if(target) reveal(target);
      }
    });
    document.addEventListener("keydown",e=>{
      if(e.key==="Escape") {
        if (links.classList.contains("opened")) menu.focus();
        toggleMenu(false); if(dl) dl.open=false;
      }
    });
    const nav = [...links.querySelectorAll("a")], bar = $("#read-progress");
    function progress() {
      const length = document.documentElement.scrollHeight - innerHeight;
      bar.style.transform = "scaleX("+(length>0?scrollY/length:0)+")";
      const current=nav.filter(a=>$(a.hash).getBoundingClientRect().top<innerHeight*.4).pop();
      nav.forEach(a=>{ if(a===current) a.setAttribute("aria-current","location"); else a.removeAttribute("aria-current"); });
    }
    window.addEventListener("scroll",progress,{passive:true}); progress();
    const modal = $("#viewer"), content=$(".content",modal);
    let restore = null;
    function open(node,trigger) {
      content.replaceChildren(node);
      modal.showModal();
      document.documentElement.classList.add("viewing");
      document.dispatchEvent(new Event("mw:focus"));
      modal.onclose=()=>{
        if(restore) restore();
        restore=null;
        content.replaceChildren();
        document.documentElement.classList.remove("viewing");
        document.dispatchEvent(new Event("mw:focus"));
        trigger.focus({preventScroll:true});
      };
    }
    $("#close-view").onclick = () => modal.close();
    modal.onclick = e=> { if(e.target===modal) modal.close(); };
    $("#focus-view").onclick = function() {
      const world=$("#worlds"), anchor=document.createElement("div");
      anchor.style.height = world.offsetHeight+"px";
      world.before(anchor);
      this.hidden=true;
      restore = ()=>{ anchor.replaceWith(world); this.hidden=false; };
      open(world,this);
    };
    document.addEventListener("click",e=>{
      const b=e.target.closest(".zoom");
      if(!b)return;
      const container=b.parentElement;
      const picture=$("img",container), clip=$("video",container);
      const view=document.createElement("figure");
      if(clip){
        const copy = document.createElement("video");
        copy.src=clip.currentSrc||clip.dataset.src||clip.src;
        copy.controls=true; copy.playsInline=true; copy.muted=true; copy.loop=true;
        copy.currentTime=clip.currentTime;
        const resume=!clip.paused;
        clip.pause(); view.append(copy);
        restore=()=>{ copy.pause(); if(resume)clip.play().catch(()=>{}); };
        if(!reduceMotion.matches)copy.play().catch(()=>{});
      }else if(picture){
        const clone=picture.cloneNode(); clone.loading="eager";
        view.append(clone);
      }
      const caption=$(".gbody",container.parentElement)||$(".figcap",container);
      if (caption) view.append(caption.cloneNode(true));
      open(view,b);
    });
    document.querySelectorAll(".fig").forEach(el=>{
      if($("img",el)) el.insertAdjacentHTML("beforeend",expandButton());
    });
    const film=$("#overview video");
    document.querySelectorAll('a[href="#overview"]').forEach(a=>a.addEventListener("click",()=>{
      if(film)film.play().catch(()=>{});
    }));
  }
  function expandButton(){
    return '<button class="zoom" aria-label="'+word("Enlarge","放大")+'">'+glyph("expand")+'</button>';
  }

  function wireCopy() {
    document.addEventListener("click",async e=>{
      const b=e.target.closest("[data-copy]");
      if(!b)return;
      const source=$(b.dataset.copy);
      let copied=false;
      try {await navigator.clipboard.writeText(source.textContent);copied=true;}
      catch {
        const range=document.createRange();
        range.selectNodeContents(source);
        const selection=getSelection();
        selection.removeAllRanges();selection.addRange(range);
        try { copied = document.execCommand("copy"); } catch {}
        if(copied)selection.removeAllRanges();
      }
      b.textContent = copied?word("Copied","已复制"):word("Select and copy","请手动复制");
      setTimeout(()=>b.textContent=word("Copy","复制"),1800);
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
    policyPlot();
    keyRows();
    localize();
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
  function skip(e) { return e.closest("pre,script,textarea,.no-i18n,.local,.wlegend"); }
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
    localize();
    document.dispatchEvent(new Event("mw:lang"));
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

  function wireFilm() {
    const host = $("#overview"), panel = $("#film-transcript"), data = $("#film-cues");
    if (!host || !panel || !data) return;
    const video = $("video", host), toggle = $(".film-toggle", host);
    const tools = $(".film-tools", host), follow = $(".film-follow", tools);
    const clock = $("time", tools), rows = JSON.parse(data.textContent);
    if (!rows.length) return;
    const stamp = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
    toggle.insertAdjacentHTML("afterbegin", glyph("transcript"));
    follow.insertAdjacentHTML("afterbegin", glyph("locate"));
    const status = document.createElement("span");
    status.className = "film-status no-i18n";
    status.setAttribute("role", "status");
    $(".ovw", host).appendChild(status);

    let active = -1, following = true, pending = -1, waitTimer = 0, frame = 0;
    const buttons = rows.map((row, i) => {
      const b = document.createElement("button"), time = document.createElement("time");
      b.type = "button";
      b.tabIndex = i === 0 ? 0 : -1;
      time.dateTime = "PT" + row.start + "S";
      time.textContent = stamp(row.start);
      b.appendChild(time);
      for (const lang of ["en", "zh"]) {
        const span = document.createElement("span");
        span.textContent = row[lang];
        span.lang = lang;
        b.appendChild(span);
      }
      b.addEventListener("click", () => jump(i));
      return b;
    });
    panel.append(...buttons);

    // Keep the page and keyboard focus still. Only move the transcript's scroll box.
    function reveal(i, smooth) {
      if (panel.hidden || i < 0) return;
      const b = buttons[i], h = panel.clientHeight;
      const top = Math.max(0, b.offsetTop - Math.max(0, (h - b.offsetHeight) / 2));
      const animate = smooth && !reduceMotion.matches && Math.abs(top - panel.scrollTop) < h;
      panel.scrollTo({top, behavior: animate ? "smooth" : "instant"});
    }
    function setFollow(on) {
      following = on;
      follow.setAttribute("aria-pressed", String(on));
    }
    function browse() {
      if (following) {
        setFollow(false);
        panel.scrollTop = panel.scrollTop; // Stop any in-flight smooth scroll.
      }
    }
    let focusIndex = 0;
    function tabStop(i) {
      if (i === focusIndex || i < 0) return;
      buttons[focusIndex].tabIndex = -1;
      buttons[i].tabIndex = 0;
      focusIndex = i;
    }
    function select(i, t, center) {
      const label = stamp(t);
      if (clock.textContent !== label) clock.textContent = label;
      if (i === active) return;
      if (active >= 0) buttons[active].removeAttribute("aria-current");
      active = i;
      buttons[i].setAttribute("aria-current", "true");
      if (following) {
        tabStop(i);
        if (center) reveal(i, true);
      }
    }
    function sync() {
      if (panel.hidden || pending >= 0) return;
      // Keep the preceding line highlighted through the narrator's short pauses.
      const t = video.currentTime;
      let i = 0;
      while (i + 1 < rows.length && rows[i + 1].start <= t) i++;
      select(i, t, true);
    }
    function tick() {
      frame = 0;
      sync();
      if (!video.paused && !panel.hidden) frame = requestAnimationFrame(tick);
    }
    function updateClock() {
      cancelAnimationFrame(frame);
      tick();
    }

    // Fetch metadata near the player, without downloading the whole film on page load.
    function prepare() {
      if (video.preload === "none") video.preload = "metadata";
    }
    if (!saveData && "IntersectionObserver" in window) {
      const near = new IntersectionObserver(entries => {
        if (entries.some(e => e.isIntersecting)) {
          prepare();
          near.disconnect();
        }
      }, {rootMargin:"280px 0px"});
      near.observe(host);
    }

    // Keep short seeks local. On slow ones fetch only this line's still, never a whole storyboard.
    const preview = new Image();
    preview.alt = "";
    preview.className = "film-preview";
    preview.hidden = true;
    preview.fetchPriority = "high";
    $(".ovw", host).insertBefore(preview, status);
    preview.onload = () => {
      if (pending >= 0 && status.textContent && preview.complete && preview.naturalWidth &&
          preview.getAttribute("src") === rows[pending].preview) preview.hidden = false;
    };
    function clearPreview() {
      clearTimeout(waitTimer);
      preview.hidden = true;
      status.classList.remove("locating");
      status.textContent = "";
    }
    // Leave native controls accessible if the user takes over during a slow seek.
    video.addEventListener("pointerdown", clearPreview);
    // One outstanding target, including during initial loading. A newer click supersedes it.
    function finish() {
      pending = -1;
      clearPreview();
      panel.removeAttribute("aria-busy");
      sync();
    }
    function seek() {
      if (pending < 0 || !video.readyState) return;
      // First visible frame of the 30 fps caption. Keep the native play/pause state.
      const target = Math.ceil(rows[pending].start * 30 - 1e-6) / 30;
      if (!video.seeking && Math.abs(video.currentTime - target) < .001) finish();
      else video.currentTime = target;
    }
    function jump(i) {
      pending = i;
      setFollow(true);
      select(i, rows[i].start, false);
      tabStop(i);
      // A visible line stays under the pointer during repeated clicks.
      const b = buttons[i], y = b.offsetTop - panel.scrollTop;
      if (y < 0 || y + b.offsetHeight > panel.clientHeight) reveal(i, false);
      clearPreview();
      panel.setAttribute("aria-busy", "true");
      waitTimer = setTimeout(() => {
        status.textContent = word("Seeking to ", "正在定位至 ") + stamp(rows[i].start) + "…";
        // Even a tiny still can queue behind a media request. Display the cue locally meanwhile.
        status.classList.add("locating");
        for (const text of buttons[i].querySelectorAll("span")) {
          const copy = text.cloneNode(true);
          copy.setAttribute("aria-hidden", "true");
          status.appendChild(copy);
        }
        if (!saveData && rows[i].preview) preview.src = rows[i].preview;
      }, 80);
      if (video.error) video.load();
      if (video.readyState) seek();
      else video.preload = "auto";
    }
    video.addEventListener("loadedmetadata", seek);
    video.addEventListener("seeked", () => { if (!video.seeking) finish(); });
    video.addEventListener("error", () => {
      if (pending < 0) return;
      finish();
      status.textContent = word("Video unavailable. Select a line to retry.", "视频加载失败，请点击文稿重试。");
    });
    for (const event of ["seeking", "timeupdate", "ended"]) video.addEventListener(event, sync);
    for (const event of ["play", "pause"]) video.addEventListener(event, updateClock);

    follow.addEventListener("click", () => {
      setFollow(!following);
      if (following) { tabStop(active); reveal(active, true); }
    });
    panel.addEventListener("wheel", e => { if (e.deltaY && !e.ctrlKey) browse(); }, {passive:true});
    panel.addEventListener("touchmove", browse, {passive:true});
    panel.addEventListener("pointerdown", e => { if (e.target === panel) browse(); });
    panel.addEventListener("keydown", e => {
      if (e.key === "Escape") {
        toggle.click();
        toggle.focus({preventScroll:true});
        return;
      }
      const i = buttons.indexOf(e.target);
      if (i < 0) return;
      if (e.key === "PageUp" || e.key === "PageDown") { browse(); return; }
      const n = {ArrowUp:i-1, ArrowDown:i+1, Home:0, End:buttons.length-1}[e.key];
      if (n == null) return;
      e.preventDefault();
      browse();
      if (!buttons[n]) return;
      tabStop(n);
      buttons[n].focus({preventScroll:true});
      reveal(n, false);
    });
    if ("ResizeObserver" in window) new ResizeObserver(() => {
      if (following) reveal(active, false);
    }).observe(panel);
    toggle.hidden = false;
    toggle.addEventListener("click", () => {
      tools.hidden = panel.hidden = !panel.hidden;
      toggle.setAttribute("aria-expanded", String(!panel.hidden));
      host.classList.toggle("reading", !panel.hidden);
      setFollow(true);
      updateClock();
      if (panel.hidden) { clearPreview(); return; }
      prepare();
      tabStop(active);
      reveal(active, false);
      const bounds = host.getBoundingClientRect();
      if (bounds.top < 70 || bounds.bottom > innerHeight) host.scrollIntoView({block:"start"});
    });
  }
  function boot() {
    wirePage();
    wireCopy();
    wireLang();
    wireFilm();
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
