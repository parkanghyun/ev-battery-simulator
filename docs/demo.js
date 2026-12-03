(() => {
  "use strict";

  const query = (id) => document.getElementById(id);
  const create = (tag, text) => {
    const element = document.createElement(tag);
    if (text !== undefined) element.textContent = text;
    return element;
  };
  const svgNamespace = "http://www.w3.org/2000/svg";
  function svgElement(tag, attributes, text) {
    const element = document.createElementNS(svgNamespace, tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    if (text !== undefined) element.textContent = text;
    return element;
  }

  const replays = window.REPLAYS;
  if (!Array.isArray(replays) || !replays.length) {
    query("error").hidden = false;
    query("error").textContent = "저장된 주행 기록을 불러올 수 없습니다. 페이지를 새로 고쳐 주세요.";
    return;
  }
  const signals = [
    { key: "v", name: "팩 전압", unit: "V", digits: 2, color: "#b9f76b" },
    { key: "i", name: "팩 전류", unit: "A", digits: 2, color: "#66e4d5" },
    { key: "soc", name: "배터리 잔량", unit: "%", digits: 2, color: "#9bb8ff" },
    { key: "temp", name: "온도", unit: "°C", digits: 2, color: "#ffc18a" }
  ];
  const buttons = new Map();
  let replay;
  let signal = signals[0];
  let position = 0;
  let cursor;
  let point;
  let axes;
  let animation = 0;
  let playing = false;
  const scrubber = query("scrubber");
  const plot = query("plot");

  function clock(seconds) {
    const whole = Math.max(0, Math.floor(seconds));
    const pair = (s) => String(s).padStart(2, "0");
    return (whole >= 3600 ? pair(Math.floor(whole / 3600)) + ":" : "") +
      pair(Math.floor(whole / 60) % 60) + ":" + pair(whole % 60);
  }

  for (const item of signals) {
    const button = create("button");
    button.type = "button";
    button.className = "signal";
    button.style.setProperty("--signal", item.color);
    const label = create("span", item.name);
    const reading = create("strong");
    const number = document.createTextNode("—");
    reading.append(number, create("small", item.unit));
    button.append(label, reading);
    button.addEventListener("click", () => {
      signal = item;
      drawPlot();
      updateCursor();
    });
    query("signals").append(button);
    buttons.set(item.key, { button, number, label });
  }
  for (const item of replays) {
    const option = create("option", item.title);
    option.value = item.id;
    query("run").append(option);
  }

  function drawPlot() {
    const rows = replay.rows;
    const values = rows.map((row) => row[signal.key]);
    const low = Math.min(...values);
    const high = Math.max(...values);
    const span = high - low;
    const pad = Math.max(0.01, span * .12);
    let bottom = low - pad;
    let top = high + pad;
    if (signal.key === "soc") {
      bottom = Math.max(0, bottom);
      top = Math.min(100, top);
    }
    const first = rows[0].t;
    const last = rows[rows.length - 1].t;
    const width = Math.max(120, plot.clientWidth);
    const height = Math.max(100, plot.clientHeight);
    const left = 48;
    const right = width - 8;
    const y0 = 12;
    const y1 = height - 9;
    axes = {
      left, right,
      x: (time) => left + (time - first) / (last - first || 1) * (right - left),
      y: (value) => y1 - (value - bottom) / (top - bottom || 1) * (y1 - y0)
    };
    const unitName = signal.key === "temp" ? replay.temperatureLabel : signal.name;
    query("plot-title").textContent = unitName + " 변화";
    query("plot-unit").textContent = signal.unit;
    query("plot-range").textContent = "최저 " + low.toFixed(2) + " · 최고 " + high.toFixed(2) + " " + signal.unit;
    for (const [key, entry] of buttons) entry.button.setAttribute("aria-pressed", String(key === signal.key));
    const elements = [svgElement("desc", { id: "chart-description" },
      replay.title + "의 " + unitName + " 그래프. 아래 재생 위치에서 원하는 시각의 값을 확인할 수 있습니다.")];
    plot.setAttribute("viewBox", "0 0 " + width + " " + height);
    for (let i = 0; i <= 4; i++) {
      const x = left + i * (right - left) / 4;
      elements.push(svgElement("line", { x1: x, y1: y0, x2: x, y2: y1, stroke: "#243647", "stroke-dasharray": "2 5" }));
    }
    const tickDigits = span > 20 ? 0 : span > 2 ? 1 : span < .07 ? 3 : 2;
    for (let i = 0; i <= 4; i++) {
      const value = bottom + i * (top - bottom) / 4;
      const y = axes.y(value);
      elements.push(svgElement("line", { x1: left, y1: y, x2: right, y2: y, stroke: "#2b3e50" }));
      elements.push(svgElement("text", { x: left - 6, y: y + 4, fill: "#a6b9c9", "text-anchor": "end", "font-size": 11.5 }, value.toFixed(tickDigits)));
    }
    if (signal.key === "i" && low < 0 && high > 0) {
      const y = axes.y(0);
      elements.push(svgElement("line", { x1: left, x2: right, y1: y, y2: y, stroke: "#66818d", "stroke-dasharray": "5 4" }));
    }
    const path = rows.map((row, index) => (index ? "L" : "M") + axes.x(row.t).toFixed(2) + "," + axes.y(row[signal.key]).toFixed(2)).join(" ");
    elements.push(svgElement("path", { d: path + " L" + right + "," + y1 + " L" + left + "," + y1 + " Z", fill: signal.color, "fill-opacity": .06 }));
    elements.push(svgElement("path", { d: path, fill: "none", stroke: signal.color, "stroke-width": 2.2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    cursor = svgElement("line", { y1: y0, y2: y1, stroke: "#e1ebf1", "stroke-dasharray": "3 3", opacity: .7 });
    point = svgElement("circle", { r: 4, stroke: signal.color, "stroke-width": 2, fill: "#fff" });
    plot.replaceChildren(...elements, cursor, point);
  }

  function updateCursor() {
    const row = replay.rows[position];
    const x = axes.x(row.t);
    cursor.setAttribute("x1", x);
    cursor.setAttribute("x2", x);
    point.setAttribute("cx", x);
    point.setAttribute("cy", axes.y(row[signal.key]));
  }

  function selectRow(index) {
    position = index;
    const row = replay.rows[index];
    for (const item of signals) buttons.get(item.key).number.data = row[item.key].toFixed(item.digits);
    const soc = Math.min(100, Math.max(0, row.soc));
    query("batteryScene").style.setProperty("--battery-energy", soc / 100);
    query("soc-fill").style.width = soc + "%";
    query("pack-soc").textContent = row.soc.toFixed(1);
    const phase = [row.phase, Number.isFinite(row.speed) ? row.speed.toFixed(1) + " km/h" : ""].filter(Boolean).join(" · ");
    query("phase").textContent = phase;
    query("phase").hidden = !phase;
    query("elapsed").textContent = clock(row.t);
    scrubber.value = index;
    scrubber.setAttribute("aria-valuetext", row.t + "초 " + (row.phase || ""));
    updateCursor();
  }

  function setPlaying(active) {
    cancelAnimationFrame(animation);
    playing = active;
    query("play-label").textContent = active ? "일시정지" : "재생";
    query("play-icon").textContent = active ? "Ⅱ" : "▶";
  }

  function closestRow(time) {
    const rows = replay.rows;
    let a = 0;
    let b = rows.length - 1;
    while (a < b) {
      const middle = Math.floor((a + b) / 2);
      if (rows[middle].t < time) a = middle + 1;
      else b = middle;
    }
    if (a > 0 && time - rows[a - 1].t <= rows[a].t - time) return a - 1;
    return a;
  }

  function loadReplay(id) {
    setPlaying(false);
    replay = replays.find((item) => item.id === id);
    const rows = replay.rows;
    const end = rows.length - 1;
    query("description").textContent = replay.description;
    query("source").textContent = replay.sourceLabel;
    query("source").href = replay.sourceUrl;
    query("source").hidden = !replay.sourceUrl;
    query("setup-list").replaceChildren(...replay.setup.map(([label, value]) => {
      const group = create("div");
      group.append(create("dt", label), create("dd", value));
      return group;
    }));
    buttons.get("temp").label.textContent = replay.temperatureLabel;
    scrubber.max = end;
    query("start-time").textContent = clock(rows[0].t);
    query("end-time").textContent = clock(rows[end].t);
    const events = query("events");
    events.replaceChildren(create("span", "시점 찾기"));
    function addEvent(label, predicate, largest) {
      let target = -1;
      rows.forEach((row, index) => {
        if (predicate(row) && (target < 0 || largest(row, rows[target]))) target = index;
      });
      if (target < 0) return;
      const button = create("button", label);
      button.type = "button";
      button.title = clock(rows[target].t);
      button.addEventListener("click", () => {
        setPlaying(false);
        signal = signals[1];
        drawPlot();
        selectRow(target);
      });
      events.append(button);
    }
    addEvent("최대 방전", (r) => r.i > 0, (r, prev) => r.i > prev.i);
    addEvent("최대 회생제동", (r) => r.phase === "회생제동" && r.i < 0, (r, prev) => r.i < prev.i);
    addEvent("첫 급속 충전 기록", (r) => r.phase === "급속 충전" && r.i < 0, () => false);
    events.hidden = events.children.length === 1;
    drawPlot();
    selectRow(0);
  }
  query("play").addEventListener("click", () => {
    if (playing) { setPlaying(false); return; }
    const rows = replay.rows;
    const end = rows.length - 1;
    if (position === end) selectRow(0);
    const start = performance.now();
    const initial = rows[position].t;
    const rate = (rows[end].t - rows[0].t) / 30000;
    setPlaying(true);
    function tick(now) {
      const time = initial + (now - start) * rate;
      const index = closestRow(time);
      if (position !== index) selectRow(index);
      if (time >= rows[end].t) setPlaying(false);
      else animation = requestAnimationFrame(tick);
    }
    animation = requestAnimationFrame(tick);
  });
  query("run").addEventListener("change", (event) => loadReplay(event.target.value));
  scrubber.addEventListener("input", () => {
    setPlaying(false);
    selectRow(Number(scrubber.value));
  });
  plot.addEventListener("click", (event) => {
    setPlaying(false);
    const rect = plot.getBoundingClientRect();
    const fraction = Math.max(0, Math.min(1, (event.clientX - rect.left - axes.left) / (axes.right - axes.left)));
    const rows = replay.rows;
    selectRow(closestRow(rows[0].t + fraction * (rows[rows.length - 1].t - rows[0].t)));
  });
  window.addEventListener("resize", () => { drawPlot(); updateCursor(); });
  document.addEventListener("visibilitychange", () => { if (document.hidden) setPlaying(false); });
  query("workspace").hidden = false;
  loadReplay(query("run").value);
})();
