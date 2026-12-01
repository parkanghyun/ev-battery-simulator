(() => {
  "use strict";
  const token = document.querySelector('meta[name="run-token"]').content;
  const form = document.querySelector("#conditions");
  if (!form) return;
  const $ = id => document.getElementById(id);
  const text = (id, value) => { const node = $(id); if (node) node.textContent = value; };
  const hidden = (id, value) => { const node = $(id); if (node) node.hidden = value; };
  const names = { urban: "도심 주행", highway: "고속도로 주행", general: "혼합 주행" };
  const descriptions = {
    urban: "정차와 출발이 반복되는 도심 패턴",
    highway: "일정 속도를 유지하는 고속 주행 패턴",
    general: "실측 도심·고속 속도 패턴을 조합한 주행"
  };
  const field = name => form.elements.namedItem(name);
  // Keep old E78 drafts intact, but never inject them into a new M50T plant.
  const batteryModel = document.querySelector('meta[name="battery-model"]')?.content || "";
  const usesM50t = batteryModel === "M50T_COMPOSITE_DFN_RESEARCH";
  const modelNamespace = batteryModel ? ":" + batteryModel : "";
  const storageKey = "evsim-ui-v5:" + location.host + modelNamespace;
  const legacyStorageKey = "evsim-ui-v4:" + location.host + location.pathname + modelNamespace;
  const studioPreferencesKey = "evsim-studio:" + location.host + modelNamespace;
  let previewTimer, previewRevision = 0, previewAbort, pollTimer, visualTimer;
  let active = null, lastProgress = 0, visualEnergy = .60;
  let batteryRecords = [];
  let lastResultColumns = null;
  let fleetProfiles = null, fleetIndex = 0, fleetEnabled = false, fleetDirty = false;
  const defaultFleetMaxVehicles = 100;
  let fleetLoading = true, fleetLinkedOff = false, fleetMaxVehicles = defaultFleetMaxVehicles;
  let fleetResult = null;
  const analysisBlobUrls = [];
  const singleDraftFields = [
    "driving_mode", "distance_km", "speed_kph", "park_time", "park_unit",
    "temperature_c", "initial_soc_pct", "hard_acceleration_count", "hard_braking_count",
    "lifetime_enabled", "battery_id", "cycle_count", "upper_soc_pct", "lower_soc_pct",
    "discharge_stop_mode", "post_charge_rest_minutes", "charge_kw", "charger_type"
  ];
  let singleDraft = null, singleSeed = 42, draftInitialized = false;
  let studioPreferences = {};
  try { studioPreferences = JSON.parse(localStorage.getItem(studioPreferencesKey) || "{}") || {}; }
  catch (_) { /* Preferences never contain battery states. */ }
  const fleetRequested = location.pathname.replace(/\/$/, "") === "/fleet" ||
    new URLSearchParams(location.search).get("fleet") === "1";
  fleetEnabled = fleetRequested || studioPreferences.fleetEnabled === true;
  singleDraft = sanitizeSingleDraft(studioPreferences.singleDraft);
  if (Number.isInteger(singleDraft?.seed)) singleSeed = singleDraft.seed;

  function payload() {
    const result = {
      interface_version: 3, driving_mode: field("driving_mode").value,
      distance_km: Number(field("distance_km").value), speed_kph: Number(field("speed_kph").value),
      park_time: Number(field("park_time").value), park_unit: field("park_unit").value,
      temperature_c: Number(field("temperature_c").value),
      initial_soc_pct: field("initial_soc_pct") ? Number(field("initial_soc_pct").value) : 60,
      hard_acceleration_count: Number(field("hard_acceleration_count").value),
      hard_braking_count: Number(field("hard_braking_count").value),
      seed: fleetEnabled && currentVehicle() ? currentVehicle().request.seed : singleSeed
    };
    if (field("lifetime_enabled") && field("lifetime_enabled").checked) {
      Object.assign(result, { lifetime_enabled: true, battery_id: field("battery_id").value.trim(),
        interface_version: 4, cycle_count: Number(field("cycle_count").value),
        upper_soc_pct: Number(field("upper_soc_pct").value), lower_soc_pct: Number(field("lower_soc_pct").value),
        discharge_stop_mode: field("discharge_stop_mode").value,
        post_charge_rest_minutes: Number(field("post_charge_rest_minutes").value),
        charge_kw: Number(field("charge_kw").value), charger_type: field("charger_type").value });
    }
    return result;
  }
  function selectedBattery(request = payload()) {
    return request.lifetime_enabled ? batteryRecords.find(record => record.battery_id === request.battery_id) : null;
  }
  function startingSoc(request = payload()) {
    const saved = selectedBattery(request);
    const soc = saved && saved.summary && saved.summary.soc_bms_pct;
    return Number.isFinite(soc) ? soc : request.initial_soc_pct;
  }
  function lifetimeControls() {
    if (fleetEnabled && field("lifetime_enabled")) field("lifetime_enabled").checked = true;
    const enabled = field("lifetime_enabled") && field("lifetime_enabled").checked;
    if (field("lifetime_enabled")) field("lifetime_enabled").disabled = Boolean(active) || fleetEnabled;
    if ($("lifetimeFields")) $("lifetimeFields").disabled = Boolean(active) || !enabled;
    const socMode = enabled && field("discharge_stop_mode").value === "soc";
    hidden("lowerSocField", !socMode);
    if (field("lower_soc_pct")) {
      field("lower_soc_pct").disabled = Boolean(active) || !socMode;
      const lower = Number(field("lower_soc_pct").value), upper = Number(field("upper_soc_pct").value);
      field("lower_soc_pct").setCustomValidity(socMode && lower >= upper ? "방전 종료 SOC는 충전 목표 SOC보다 낮아야 합니다." : "");
    }
    text("distanceLabel", socMode ? "주행 패턴 길이" : "주행 거리");
    text("stageDistanceLabel", socMode ? "패턴 길이" : "주행 거리");
    text("stageEventLabel", socMode ? "패턴당 급가속 / 급제동" : "급가속 / 급제동");
    text("signalCount", "6");
    text("parkTimeLabel", enabled ? "방전 후 휴지" : "주행 후 주차");
    text("cyclePatternNote", socMode ?
      "선택한 주행 패턴을 반복해 하한 SOC까지 방전합니다. 급가속·급제동 횟수는 패턴 1회당 적용됩니다." :
      "설정한 거리의 주행을 한 번 마치면 방전을 끝냅니다. 급가속·급제동 횟수는 사이클 1회당 적용됩니다.");
    const saved = enabled && selectedBattery();
    for (const node of [field("initial_soc_pct"), $("initialSocRange")]) {
      if (node) node.disabled = Boolean(active) || Boolean(saved);
    }
    if (!enabled) {
      text("batteryHistoryNote", "초기 SOC는 새 배터리에만 적용됩니다. 같은 이름을 입력하면 저장된 상태에서 이어집니다.");
    } else if (saved) {
      const info = saved.summary || {};
      const age = Number.isFinite(info.lifetime_elapsed_s) ? ` · 누적 ${duration(info.lifetime_elapsed_s)}` : "";
      const cycles = Number.isFinite(info.completed_cycles) ? ` · 누적 완료 ${info.completed_cycles.toLocaleString()}사이클` : "";
      const soc = Number.isFinite(info.soc_bms_pct) ? ` · 저장 SOC ${info.soc_bms_pct.toFixed(1)}%` : "";
      text("batteryHistoryNote", `저장된 배터리를 이어서 사용합니다. 체크포인트 #${saved.revision}${cycles}${age}${soc}. 초기 SOC는 적용하지 않습니다.`);
    } else {
      text("batteryHistoryNote", "새 이름이면 입력한 초기 SOC로 시작합니다. 같은 이름이 이미 있으면 저장 상태에서 이어집니다. 이름은 영문·숫자·밑줄·하이픈으로 입력하세요.");
    }
  }
  async function loadBatteries(refreshStage = true) {
    try {
      const response = await fetch("/api/batteries", { signal: AbortSignal.timeout(10000) });
      const data = await response.json();
      if (!response.ok || !Array.isArray(data.batteries)) throw new Error("history");
      batteryRecords = data.batteries;
      if ($("savedBatteries")) {
        $("savedBatteries").replaceChildren();
        for (const record of batteryRecords) {
          const option = document.createElement("option"); option.value = record.battery_id;
          option.label = `저장 체크포인트 #${record.revision}`; $("savedBatteries").append(option);
        }
      }
      lifetimeControls(); renderFleetControls(); if (refreshStage !== false && !active) updateStage();
    } catch (_) {
      if (field("lifetime_enabled") && field("lifetime_enabled").checked)
        text("batteryHistoryNote", "저장 이력을 조회하지 못했습니다. 같은 배터리 이름으로 실행하면 서버가 저장 상태를 확인합니다.");
    }
  }
  function duration(seconds) {
    if (seconds >= 86400) return `${(seconds / 86400).toLocaleString("ko-KR", { maximumFractionDigits: 2 })}일`;
    return seconds >= 3600 ? `${(seconds / 3600).toFixed(2)}시간` : `${(seconds / 60).toFixed(2)}분`;
  }
  function elapsedLabel(ms) {
    const s = Math.floor(Math.max(0, ms) / 1000);
    return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  }
  function status(message) { hidden("status", false); text("status", message); }
  function setState(state, label) {
    if ($("workspace")) $("workspace").dataset.state = state;
    text("runState", label);
  }
  function lock(locked) {
    form.querySelectorAll("input, select, textarea").forEach(node => { node.disabled = locked; });
    if ($("conditionFields")) $("conditionFields").disabled = locked;
    document.querySelectorAll("[data-mode]").forEach(node => { node.disabled = locked; });
    if ($("run")) $("run").disabled = locked;
    text("runButtonText", locked ? "데이터 생성 중" : fleetEnabled ?
      "선택한 " + (fleetProfiles ? fleetProfiles.vehicles.filter(vehicle => vehicle.enabled).length : 0) + "대 실행" : "시뮬레이션 실행");
    form.setAttribute("aria-busy", String(locked));
    lifetimeControls();
    renderFleetControls();
  }
  function updateStage() {
    lifetimeControls();
    const p = payload();
    const initialSoc = startingSoc(p);
    const saved = selectedBattery(p);
    text("stageSocLabel", saved ? "저장 SOC" : "초기 SOC");
    text("stageMode", names[p.driving_mode]);
    text("stageDistance", Number.isFinite(p.distance_km) ? p.distance_km.toLocaleString() : "—");
    text("stageSpeed", Number.isFinite(p.speed_kph) ? p.speed_kph.toLocaleString() : "—");
    text("stageTemp", Number.isFinite(p.temperature_c) ? p.temperature_c.toLocaleString() : "—");
    text("stageSoc", Number.isFinite(initialSoc) ? Number(initialSoc.toFixed(1)).toLocaleString() : "—");
    const socField = field("initial_soc_pct");
    const validSoc = Number.isFinite(p.initial_soc_pct) &&
      (!socField || !socField.validity || socField.validity.valid);
    if ($("initialSocRange") && validSoc) $("initialSocRange").value = p.initial_soc_pct;
    if (!active && validSoc) {
      setEnergy(initialSoc / 100);
      text("batteryLevelLabel", saved ? "저장 SOC · BMS" : "초기 SOC · BMS");
    }
    text("eventCount", `${p.hard_acceleration_count || 0} / ${p.hard_braking_count || 0}`);
    text("modeDescription", descriptions[p.driving_mode]);
    document.querySelectorAll("[data-mode]").forEach(node => {
      const selected = node.dataset.mode === p.driving_mode;
      node.setAttribute("aria-checked", String(selected));
      node.tabIndex = selected ? 0 : -1;
      node.classList.toggle("active", selected);
    });
  }
  function setEnergy(value) {
    if (!Number.isFinite(value)) return;
    visualEnergy = Math.max(0, Math.min(1, value));
    const percent = visualEnergy * 100;
    const label = Number(percent.toFixed(1)).toLocaleString("ko-KR", { maximumFractionDigits: 1 });
    for (const id of ["batteryScene", "miniBattery"]) {
      if ($(id)) $(id).style.setProperty("--battery-energy", visualEnergy.toFixed(6));
    }
    if ($("miniBattery")) {
      $("miniBattery").removeAttribute("aria-hidden");
      $("miniBattery").setAttribute("role", "img");
      $("miniBattery").setAttribute("aria-label", `배터리 잔량 ${label}%`);
    }
    for (const id of ["chargeMeter", "batteryScene"]) {
      if ($(id)) $(id).dataset.low = String(percent < 15);
    }
    text("batteryLevel", label);
  }
  function updateSocFromLog(log) {
    const matches = Array.from((log || "").matchAll(/SOC=([\d.]+)%/g));
    for (let index = matches.length - 1; index >= 0; index--) {
      const soc = Number(matches[index][1]);
      if (!Number.isFinite(soc) || soc < 0 || soc > 100) continue;
      setEnergy(soc / 100);
      text("batteryLevelLabel", "배터리 SOC · 계산값");
      if (active) { active.lastSocPct = soc; persist(); }
      break;
    }
  }
  function setProgress(value) {
    lastProgress = Math.max(lastProgress, Math.max(0, Math.min(100, Math.floor(value))));
    text("runPercent", `${lastProgress}%`);
    if ($("progressFill")) $("progressFill").style.width = `${lastProgress}%`;
    if ($("progressTrack")) $("progressTrack").setAttribute("aria-valuenow", String(lastProgress));
  }
  function beginVisual() {
    clearInterval(visualTimer);
    const initialSoc = active && Number.isFinite(active.lastSocPct) ? active.lastSocPct :
      active && Number.isFinite(startingSoc(active.request)) ? startingSoc(active.request) : startingSoc();
    setEnergy(initialSoc / 100);
    text("batteryLevelLabel", "배터리 SOC · 계산값");
    visualTimer = setInterval(() => {
      if (active) text("elapsedValue", elapsedLabel(Date.now() - active.startedAt));
    }, 1000);
  }
  function endVisual() {
    clearInterval(visualTimer);
    if (active) text("elapsedValue", elapsedLabel(Date.now() - active.startedAt));
    text("batteryLevelLabel", "마지막 SOC · BMS");
  }
  function persist() {
    try { active ? sessionStorage.setItem(storageKey, JSON.stringify(active)) : sessionStorage.removeItem(storageKey); }
    catch (_) { /* Storage availability does not affect generation. */ }
  }
  async function post(path, data, signal) {
    const response = await fetch(path, {
      method: "POST", headers: { "Content-Type": "application/json", "X-Run-Token": token },
      body: JSON.stringify(data), signal
    });
    let result;
    try { result = await response.json(); }
    catch (_) { throw new Error("서버 응답을 읽지 못했습니다. 화면을 새로고침해 주세요."); }
    if (!response.ok) {
      const error = new Error(response.status === 403 ? "화면을 새로고침한 뒤 다시 시작해 주세요." : result.error || "입력한 조건을 확인해 주세요.");
      error.status = response.status; throw error;
    }
    return result;
  }
  function renderPackModel(model) {
    if (!model) return;
    const { series, parallel, physical_cells: cells, independent_dfn_states: states,
      independent_series_zones: zones } = model;
    text("packTopology", `${series}S · ${parallel}P`);
    text("packTopologyDrawing", `${series}S / ${parallel}P`);
    text("packCellCount", cells.toLocaleString("ko-KR"));
    text("dfnStateCount", states.toLocaleString("ko-KR"));
    text("packModelDetail", `가상 팩은 ${series}직렬 × ${parallel}병렬, ${cells.toLocaleString("ko-KR")}셀입니다. ` +
      `웹에서는 직렬 대표 구간 ${zones}개에 병렬 대표 상태 ${states / zones}개씩을 두어 계산합니다.`);
  }
  function schedulePreview() {
    lastResultColumns = null;
    updateStage();
    if (active) return;
    const revision = ++previewRevision;
    clearTimeout(previewTimer);
    if (previewAbort) previewAbort.abort();
    text("estimate", "");
    previewTimer = setTimeout(async () => {
      if (!form.checkValidity() || active) return;
      previewAbort = new AbortController();
      try {
        const data = await post("/api/preview", payload(), previewAbort.signal);
        if (revision !== previewRevision || active) return;
        renderPackModel(data.battery_model);
        const request = payload();
        if (request.interface_version === 4) {
          const patternTime = Number.isFinite(data.drive_duration_s) ? `패턴 1회 ${duration(data.drive_duration_s)}` : "주행 패턴을 사용합니다";
          text("estimate", request.discharge_stop_mode === "soc" ?
            `${request.upper_soc_pct} → ${request.lower_soc_pct} → ${request.upper_soc_pct}% · ${request.cycle_count}사이클\n${patternTime} · SOC 도달에 따라 시간이 결정됩니다.` :
            `${request.distance_km}km 주행 → SOC ${request.upper_soc_pct}% 충전 · ${request.cycle_count}사이클\n${patternTime} · 준비 과정은 별도입니다.`);
        } else {
          text("estimate", `예상 주행 ${duration(data.drive_duration_s)} · 시뮬레이션 시간 ${duration(data.duration_s)}`);
        }
        text("engineStatus", "연결됨");
      } catch (error) {
        if (error.name === "AbortError" || revision !== previewRevision || active) return;
        text("estimate", error.message);
        text("engineStatus", "연결 확인");
      }
    }, 280);
  }
  function showFiles(id, summary) {
    const target = $("downloads");
    if (!target) return;
    clearAnalysisDownloads();
    target.replaceChildren();
    const hasRaw = summary.public_export?.schema === "pack_raw_six_v1";
    const files = hasRaw ? [["팩 원시 데이터 · 6열", "raw_input.csv"]] : [];
    if (summary.lifetime) files.push(["팀 연결 명세", "model_contract.json"]);
    files.push(["데이터 정보", "metadata.json"]);
    if (summary.analysis) files.push(["관측 분석 요약", "observation_analysis.json"]);
    for (const [label, file] of files) {
      const a = document.createElement("a");
      a.className = file === "raw_input.csv" ? "download" : "download secondary";
      a.href = file === "observation_analysis.json" ?
        analysisDownloadUrl(summary.analysis, file) : "/runs/" + encodeURIComponent(id) + "/team_data/" + file;
      a.download = file;
      const caption = document.createElement("span"); caption.className = "download-label"; caption.textContent = label;
      const type = document.createElement("span"); type.className = "download-type"; type.textContent = file.endsWith(".csv") ? "CSV" : "JSON";
      a.append(caption, type); target.append(a);
    }
    text("downloadNote", hasRaw ?
      "CSV 6열은 차량 ID, 사이클 ID, 시뮬레이션 시각(s), 팩 전압(V)·전류(A), 1번 모듈 온도(°C)입니다. 시간 간격은 구간에 따라 달라지며, 전류는 방전이 양수, 충전·회생이 음수입니다." :
      "이전 형식으로 저장된 결과입니다. 새 실행부터 팩 기준 6열 CSV가 생성됩니다.");
    hidden("resultPanel", false);
    hidden("fleetResultList", true);
    text("resultTitle", "시뮬레이션 데이터");
    showAnalysis(summary.analysis, "이번 실행 · 한 차량의 관측 기록", id, "team_data/");
  }
  function finish(data) {
    const id = active.jobId;
    endVisual(); hidden("retryPolling", true);
    if (data.state === "failed") {
      const message = (data.log || "").split(/\r?\n/).find(line => line.startsWith("ERROR:"));
      setState("failed", "생성 실패"); text("runPhase", "입력 조건과 오류 내용을 확인해 주세요.");
      status(message ? message.slice(6).trim() : "계산을 완료하지 못했습니다. 조건을 확인한 뒤 다시 시작해 주세요.");
    } else {
      const s = data.summary;
      showDfnDiagnostics(data.model_diagnostics);
      const finalSoc = s.battery_soc && s.battery_soc.final_bms_pct;
      if (Number.isFinite(finalSoc) && finalSoc >= 0 && finalSoc <= 100) setEnergy(finalSoc / 100);
      text("batteryLevelLabel", "최종 SOC · BMS");
      const completed = s.status === "completed";
      if (completed) setProgress(100);
      setState(completed ? "completed" : "stopped", completed ? "생성 완료" : s.cycle_protocol ? "사이클 미완료" : "보호 한계 도달");
      text("runPhase", completed ? "CSV 파일을 내려받을 수 있어요." : "종료 시점까지의 데이터를 저장했어요.");
      let summary = `${Number(s.observation_rows).toLocaleString()}행 · ${s.columns}열 · ${duration(s.duration_s)}`;
      if (s.electrical_cell_states) summary += ` · DFN 대표 상태 ${s.electrical_cell_states}개`;
      if (s.lifetime) {
        const life = s.lifetime;
        const elapsedSeconds = Number.isFinite(life.end_timestamp_s) ? life.end_timestamp_s : Number(life.total_age_days || 0) * 86400;
        summary += `\n배터리 ${life.battery_id} · 누적 ${duration(elapsedSeconds)} · ${Number(life.total_efc || 0).toFixed(3)} EFC`;
      }
      if (s.cycle_protocol) {
        const protocol = s.cycle_protocol;
        const completedCycles = Number(protocol.completed_cycles || 0);
        const requestedCycles = Number(protocol.requested_cycles || protocol.cycle_count || 0);
        summary += `\n이번 완료 ${completedCycles} / ${requestedCycles}사이클${completed ? "" : " · 미완료 구간 포함"} · 준비 과정은 사이클 수에서 제외`;
      }
      const soh = s.soh_estimation;
      hidden("sohMonitor", !soh);
      if (soh?.enabled === false) {
        text("sohMonitorValue", "—");
        text("sohMonitorLabel", "BMS SOH · 관측 추정 미적용");
      } else if (soh && Number.isFinite(soh.soh_bms_pct)) {
        text("sohMonitorValue", soh.soh_estimate_valid ? soh.soh_bms_pct.toFixed(2) + "%" : "—");
        text("sohMonitorLabel", soh.soh_estimate_valid ? "BMS SOH · 용량 추정" : "BMS SOH · 추정 대기");
        summary += soh.soh_estimate_valid ? "\nBMS SOH " + soh.soh_bms_pct.toFixed(2) + "% · 휴지 전압·전류 이력으로 추정" :
          "\nBMS SOH 추정 대기 · 관측 자료가 부족해 건강 상태를 확정하지 않습니다.";
      }
      text("resultSummary", summary);
      lastResultColumns = s.columns;
      text("signalCount", s.columns);
      const events = s.driving_event_summary;
      let message = completed ? "데이터 생성이 완료되었습니다." : `보호 한계에 도달했습니다. ${s.stop_reason || "종료 시점까지의 결과를 확인해 주세요."}`;
      if (s.cycle_protocol) {
        const protocol = s.cycle_protocol;
        const done = Number(protocol.completed_cycles || 0);
        const requested = Number(protocol.requested_cycles || protocol.cycle_count || 0);
        const efc = Number.isFinite(protocol.total_efc) ? protocol.total_efc : Number((s.lifetime || {}).total_efc || 0);
        message = completed ? `이번 실행 ${done} / ${requested}사이클을 완료했습니다. 누적 사용량 ${efc.toFixed(3)} EFC입니다.` :
          `사이클 운전이 중단되었습니다. 이번 완료 ${done} / ${requested}사이클이며 미완료 구간은 완료 횟수에 포함하지 않습니다. ${s.stop_reason || "종료 시점까지의 데이터를 확인해 주세요."}`;
      } else if (events && events.actual && events.requested) {
        message += ` 급가속 ${events.actual.hard_acceleration}/${events.requested.hard_acceleration}회 · 급제동 ${events.actual.hard_braking}/${events.requested.hard_braking}회`;
      }
      status(message); showFiles(id, s);
    }
    active = null; persist(); lock(false); loadBatteries(false);
  }
  function showDfnDiagnostics(diagnostics) {
    const valid = diagnostics?.aging_enabled === true && Number.isFinite(diagnostics.capacity_soh_model_pct);
    hidden("dfnModelMonitor", !valid); hidden("dfnModelScope", !valid);
    if (!valid) return;
    text("dfnModelCapacity", diagnostics.capacity_soh_model_pct.toFixed(2) + "%");
    text("dfnModelScope", "M50T 셀의 25°C 노화 실험을 적용한 모델 내부 용량입니다. 실제 배터리 수명과 BMS SOH를 추정하려면 별도 검증이 필요합니다.");
  }
  function pausePolling(message) {
    clearTimeout(pollTimer);
    text("runState", "연결 확인"); text("runPhase", "실행 상태를 다시 확인해 주세요.");
    status(`${message} 실행이 취소된 것은 아닙니다.`);
    hidden("retryPolling", false);
  }
  async function poll(id) {
    if (!active || active.jobId !== id) return;
    try {
      const response = await fetch(`/api/jobs/${encodeURIComponent(id)}`, { signal: AbortSignal.timeout(15000) });
      const data = await response.json();
      if (!active || active.jobId !== id) return;
      if (!response.ok) {
        if (response.status === 404) {
          endVisual(); setState("stopped", "상태 확인 불가");
          text("runPhase", "서버가 다시 시작되었는지 확인해 주세요.");
          status("저장된 실행 상태를 찾을 수 없습니다. 이전 작업의 완료 여부는 확인되지 않았습니다.");
          active = null; persist(); lock(false); hidden("retryPolling", true); return;
        }
        throw new Error(data.error || "실행 상태를 읽지 못했습니다.");
      }
      text("engineStatus", "연결됨"); hidden("retryPolling", true);
      if (active.kind === "fleet") {
        if (data.state === "running") {
          updateFleetProgress(data.progress || {}, data.log);
          pollTimer = setTimeout(() => poll(id), 1200);
        } else if (data.state === "completed" || data.state === "failed") finishFleet(data);
        else throw new Error("실행 상태를 다시 확인해 주세요.");
        return;
      }
      updateSocFromLog(data.log);
      if (data.state === "running") {
        const matches = Array.from((data.log || "").matchAll(/PROGRESS (\d+)%\s*\|\s*([^|\r\n]+)/g));
        const last = matches[matches.length - 1];
        const progress = last ? Math.min(99, Number(last[1])) : 0;
        setProgress(progress); text("runState", "생성 중");
        const phase = last ? last[2].trim() : "";
        text("runPhase", last && Number(last[1]) >= 100 ? "결과 파일을 정리하고 있어요." :
          /park|rest/.test(phase) ? "휴지 상태를 계산하고 있어요." :
          /drive|discharge/.test(phase) ? "주행 방전 데이터를 계산하고 있어요." :
          /charge/.test(phase) ? "목표 SOC까지 충전하고 있어요." : "배터리 모델을 준비하고 있어요.");
        const cycles = Array.from((data.log || "").matchAll(/CYCLE\s+(\d+)\/(\d+)/g));
        const currentCycle = cycles[cycles.length - 1];
        status(currentCycle ? `${currentCycle[1]} / ${currentCycle[2]}사이클을 계산하고 있습니다.` :
          active.request.interface_version === 4 ? "시작 SOC를 맞추거나 첫 사이클을 준비하고 있습니다." : "시뮬레이션 데이터를 생성하고 있습니다.");
        pollTimer = setTimeout(() => poll(id), 1000); return;
      }
      if (data.state !== "completed" && data.state !== "failed") throw new Error("실행 상태를 다시 확인해 주세요.");
      if (data.state === "completed" && !data.summary) throw new Error("결과 정보를 다시 확인해 주세요.");
      finish(data);
    } catch (error) {
      if (!active || active.jobId !== id) return;
      text("engineStatus", "연결 확인"); pausePolling("서버와 잠시 연결되지 않았습니다.");
    }
  }
  function makeNode(tag, className, value) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (value !== undefined) node.textContent = value;
    return node;
  }
  function number(value, digits = 2) {
    return value === null || value === undefined || value === "" || !Number.isFinite(Number(value)) ?
      "—" : Number(value).toLocaleString("ko-KR", { maximumFractionDigits: digits });
  }
  function currentVehicle() { return fleetProfiles?.vehicles[fleetIndex] || null; }
  function fleetNotice(message, error = false) {
    text("fleetNotice", message); hidden("fleetNotice", !message);
    $("fleetNotice")?.classList.toggle("error", error);
  }
  function persistStudio() {
    try {
      localStorage.setItem(studioPreferencesKey, JSON.stringify({
        fleetEnabled, selectedVehicleId: currentVehicle()?.vehicle_id || null,
        singleDraft,
        singleLinkedVehicleId: !fleetEnabled && fleetLinkedOff ? currentVehicle()?.vehicle_id || null : null
      }));
    } catch (_) { /* Server-side conditions remain usable without browser storage. */ }
  }
  function sanitizeSingleDraft(candidate) {
    if (!candidate || typeof candidate !== "object" || Array.isArray(candidate)) return null;
    const clean = {};
    for (const name of singleDraftFields) {
      const input = field(name), value = candidate[name];
      if (!input) continue;
      if (input.type === "checkbox") {
        if (typeof value === "boolean") clean[name] = value;
      } else if (input.type === "number") {
        if (typeof value === "number" && Number.isFinite(value)) clean[name] = value;
      } else if (input.tagName === "SELECT") {
        if (typeof value === "string" && [...input.options].some(option => option.value === value)) clean[name] = value;
      } else if (typeof value === "string" && value.length <= 64) clean[name] = value;
    }
    if (Number.isInteger(candidate.seed) && candidate.seed >= 0 && candidate.seed <= 4294967295)
      clean.seed = candidate.seed;
    return Object.keys(clean).length ? clean : null;
  }
  function persistSingleDraft() {
    if (fleetEnabled || active || !draftInitialized) return;
    const candidate = Object.assign({}, singleDraft || {});
    for (const name of singleDraftFields) {
      const input = field(name);
      if (!input) continue;
      if (input.type === "checkbox") candidate[name] = input.checked;
      else if (input.type === "number") {
        if (input.value !== "" && Number.isFinite(Number(input.value))) candidate[name] = Number(input.value);
      } else candidate[name] = input.value;
    }
    candidate.seed = singleSeed;
    singleDraft = sanitizeSingleDraft(candidate);
    persistStudio();
  }
  function restoreSingleDraft() {
    if (!singleDraft) return;
    for (const name of singleDraftFields) {
      if (!Object.hasOwn(singleDraft, name)) continue;
      const input = field(name);
      if (input.type === "checkbox") input.checked = singleDraft[name];
      else input.value = singleDraft[name];
    }
    if (field("lifetime_enabled").checked) $("lifetimeOptions").open = true;
  }
  function markFleetDirty() {
    fleetDirty = true;
    text("fleetSaveState", "저장하지 않은 변경");
  }
  function captureVehicle(force = false) {
    if ((!fleetEnabled && !force) || !currentVehicle() || active) return;
    const vehicle = currentVehicle();
    const nextRequest = Object.assign({}, vehicle.request, payload(), {
      interface_version: 4, lifetime_enabled: true,
      battery_id: field("battery_id").value.trim()
    });
    // The request is a flat scalar schema. Compare values, not JSON key order.
    const keys = new Set([...Object.keys(vehicle.request), ...Object.keys(nextRequest)]);
    if ([...keys].some(key => !Object.is(vehicle.request[key], nextRequest[key]))) {
      vehicle.request = nextRequest;
      markFleetDirty();
    }
    renderFleetControls();
  }
  function applyVehicle() {
    const vehicle = currentVehicle();
    if (!vehicle) return;
    for (const [name, value] of Object.entries(vehicle.request)) {
      const input = field(name);
      if (!input) continue;
      if (input.type === "checkbox") input.checked = value === true;
      else input.value = value ?? "";
    }
    field("lifetime_enabled").checked = true;
    $("lifetimeOptions").open = true;
    $("fleetVehicleName").value = vehicle.name;
    lastResultColumns = null;
    renderFleetControls();
    updateStage();
    schedulePreview();
  }
  function renderFleetControls() {
    const locked = Boolean(active);
    if ($("fleetToggle")) {
      $("fleetToggle").checked = fleetEnabled;
      $("fleetToggle").disabled = locked || fleetLoading || !fleetProfiles;
    }
    hidden("fleetControls", !fleetEnabled);
    text("studioModeTitle", fleetEnabled ? "차량별 조건을 한 곳에서" : "한 대의 배터리에 집중");
    text("studioModeNote", fleetEnabled ?
      "차량을 고르면 아래 조건이 바뀝니다. 체크한 차량을 순서대로 계산해요." :
      "조건을 바꾸고, 같은 화면에서 결과를 확인하세요.");
    const vehicles = fleetProfiles?.vehicles || [];
    const checked = vehicles.filter(vehicle => vehicle.enabled).length;
    text("runButtonText", locked ? "데이터 생성 중" : fleetEnabled ?
      (checked ? "선택한 " + checked + "대 실행" : "실행할 차량을 체크하세요") : "시뮬레이션 실행");
    if ($("run")) $("run").disabled = locked || (fleetEnabled && (fleetLoading || !checked));
    if (!fleetProfiles) return;
    const rail = $("fleetVehicleList");
    const railScroll = rail.scrollTop;
    const focused = document.activeElement;
    const focusSelector = rail.contains(focused) ?
      focused?.dataset.vehicleEnable !== undefined ? `[data-vehicle-enable="${focused.dataset.vehicleEnable}"]` :
      focused?.dataset.vehicleSelect !== undefined ? `[data-vehicle-select="${focused.dataset.vehicleSelect}"]` : null : null;
    const cards = vehicles.map((vehicle, index) => {
      const card = makeNode("div", "fleet-chip" + (index === fleetIndex ? " selected" : ""));
      const label = makeNode("label");
      const check = makeNode("input"); check.type = "checkbox";
      check.checked = vehicle.enabled; check.disabled = locked;
      check.dataset.vehicleEnable = String(index);
      check.setAttribute("aria-label", vehicle.name + " 실행 선택");
      label.append(check);
      const button = makeNode("button"); button.type = "button";
      button.dataset.vehicleSelect = String(index); button.disabled = locked;
      button.setAttribute("aria-pressed", String(index === fleetIndex));
      button.setAttribute("aria-label", vehicle.name + " 조건 편집");
      const saved = batteryRecords.find(record => record.battery_id === vehicle.request.battery_id);
      button.append(makeNode("strong", "", vehicle.name),
        makeNode("small", "", (names[vehicle.request.driving_mode] || "") + " · " +
          number(vehicle.request.distance_km) + "km · " + (saved ? "저장 이력" : "새 배터리")));
      card.append(label, button); return card;
    });
    const add = $("fleetAdd");
    add.disabled = locked || vehicles.length >= fleetMaxVehicles;
    add.title = vehicles.length >= fleetMaxVehicles ? "최대 " + fleetMaxVehicles + "대까지 등록할 수 있어요." :
      "선택 차량의 조건으로 새 배터리를 추가합니다. 실행할 차량은 체크해서 선택하세요.";
    rail.replaceChildren(...cards);
    rail.scrollTop = railScroll;
    if (focusSelector) rail.querySelector(focusSelector)?.focus({ preventScroll: true });
    const selected = currentVehicle();
    text("fleetSelectedId", selected.vehicle_id);
    text("fleetSelectionCount", "등록 " + vehicles.length + "대 · 실행 선택 " + checked + "대");
    text("fleetMaxVehicles", fleetMaxVehicles);
    $("fleetVehicleName").disabled = locked;
    if ($("fleetVehicleName").value !== selected.name) $("fleetVehicleName").value = selected.name;
    $("fleetSelectAll").checked = checked === vehicles.length;
    $("fleetSelectAll").indeterminate = checked > 0 && checked < vehicles.length;
    $("fleetSelectAll").disabled = locked;
    $("fleetSave").disabled = locked;
    $("fleetRemove").disabled = locked || vehicles.length <= 1;
    text("fleetSaveState", fleetDirty ? "저장하지 않은 변경" : "차량별 조건 준비됨");
  }
  function setFleetMode(enabled) {
    if (active || fleetLoading || !fleetProfiles) { renderFleetControls(); return; }
    if (fleetEnabled && !enabled) {
      captureVehicle();
      singleSeed = currentVehicle().request.seed;
      fleetLinkedOff = true;
    } else if (enabled && fleetLinkedOff) captureVehicle(true);
    fleetEnabled = enabled;
    if (enabled) applyVehicle();
    else {
      renderFleetControls(); updateStage(); schedulePreview();
      fleetNotice("선택한 차량의 조건을 유지했습니다. 등록 차량과 배터리 이력은 남아 있어요.");
    }
    if (!enabled) persistSingleDraft();
    persistStudio();
  }
  function addVehicle() {
    if (active || !fleetProfiles || fleetProfiles.vehicles.length >= fleetMaxVehicles ||
        !form.reportValidity()) return;
    captureVehicle();
    const numbers = fleetProfiles.vehicles.map(vehicle => Number(vehicle.vehicle_id.match(/\d+$/)?.[0]) || 0);
    const serial = Math.max(0, ...numbers) + 1;
    const vehicleId = "EV-" + String(serial).padStart(3, "0");
    const used = new Set([...batteryRecords.map(record => record.battery_id.toLowerCase()),
      ...fleetProfiles.vehicles.map(vehicle => vehicle.request.battery_id.toLowerCase())]);
    let batteryId;
    do {
      const bytes = new Uint32Array(1); crypto.getRandomValues(bytes);
      batteryId = "ev_" + Date.now().toString(36) + "_" + bytes[0].toString(36);
    } while (used.has(batteryId.toLowerCase()));
    const request = structuredClone(currentVehicle().request);
    request.battery_id = batteryId;
    fleetProfiles.vehicles.push({ vehicle_id: vehicleId, name: "차량 " + serial, enabled: false, request });
    fleetIndex = fleetProfiles.vehicles.length - 1;
    markFleetDirty(); applyVehicle(); persistStudio();
    $("fleetVehicleList").querySelector('[data-vehicle-select="' + fleetIndex + '"]')?.scrollIntoView({ block: "nearest", inline: "nearest" });
    fleetNotice("차량 한 대를 등록했어요. 조건을 수정한 뒤 실행할 차량의 체크를 켜 주세요. 배터리는 새 이력으로 시작합니다.");
    $("fleetVehicleName").focus(); $("fleetVehicleName").select();
  }
  function resultLink(jobId, relative, label, secondary = false) {
    const link = makeNode("a", secondary ? "download secondary" : "download", label);
    link.href = "/runs/" + encodeURIComponent(jobId) + "/" + relative;
    if (relative.endsWith(".html")) { link.target = "_blank"; link.rel = "noopener"; }
    else link.download = relative.split("/").pop();
    return link;
  }
  function analysisDownloadUrl(analysis, file, identity) {
    if (!analysis || file !== "observation_analysis.json") return "#";
    const content = JSON.stringify(analysis, null, 2) + "\n";
    const type = "application/json;charset=utf-8";
    const url = URL.createObjectURL(new Blob([content], { type }));
    analysisBlobUrls.push(url); return url;
  }
  function clearAnalysisDownloads() {
    while (analysisBlobUrls.length) URL.revokeObjectURL(analysisBlobUrls.pop());
  }
  function renderFleetResultRows() {
    if (!fleetResult) return;
    const stateNames = { queued: "대기", running: "계산 중", completed: "완료",
      stopped_at_limit: "미완료", interrupted: "중단", failed: "오류" };
    const rows = fleetResult.summary.vehicles.map(record => {
      const row = makeNode("article", "fleet-result-row" +
        (fleetResult.activeVehicleId === record.vehicle_id ? " active" : ""));
      const name = makeNode("div", "fleet-result-name");
      name.append(makeNode("strong", "", record.vehicle_name), makeNode("small", "", record.vehicle_id));
      const state = makeNode("span", "fleet-result-status " + record.status, stateNames[record.status] || record.status);
      const soc = makeNode("div", "fleet-result-number", number(record.final_soc_bms_pct, 1) + "%");
      soc.append(makeNode("small", "", "최종 SOC"));
      const cycles = makeNode("div", "fleet-result-number",
        number(record.completed_cycles || 0, 0) + " / " + number(record.requested_cycles, 0));
      cycles.append(makeNode("small", "", "완료 사이클"));
      const soh = makeNode("div", "fleet-result-number");
      const knownSoh = record.analysis?.soh;
      const qualified = knownSoh ? knownSoh.status === "valid" && knownSoh.estimate_valid === true :
        record.soh_estimate_valid === true;
      soh.textContent = qualified ? number(knownSoh?.value_pct ?? record.soh_bms_pct, 2) + "%" : "—";
      soh.append(makeNode("small", "", qualified ? "관측 SOH 추정" :
        usesM50t ? "SOH 관측 추정 미적용" : "SOH 추정 대기"));
      const inspect = makeNode("button", "fleet-result-select", "분석 보기");
      inspect.type = "button";
      inspect.addEventListener("click", () => showFleetDetail(record));
      const links = makeNode("div", "fleet-result-links");
      for (const [key, caption] of [["raw_input.csv", "팩 원시 CSV · 6열 ↓"],
        ["metadata.json", "데이터 정보 ↓"]]) {
        if (!record.files?.[key]) continue;
        const link = resultLink(fleetResult.jobId, record.files[key], caption, true);
        link.download = record.vehicle_id + "__" + record.battery_id + "__" + key;
        link.className = ""; links.append(link);
      }
      row.append(name, state, soc, cycles, soh, inspect, links);
      if (record.stop_reason) row.append(makeNode("p", "fleet-result-error", record.stop_reason));
      return row;
    });
    $("fleetResultList").replaceChildren(...rows); hidden("fleetResultList", false);
  }
  function showFleetDetail(record) {
    if (!fleetResult) return;
    fleetResult.activeVehicleId = record.vehicle_id;
    renderFleetResultRows();
    if (Number.isFinite(record.final_soc_bms_pct)) setEnergy(record.final_soc_bms_pct / 100);
    text("batteryLevelLabel", record.vehicle_name + " · 최종 SOC");
    showDfnDiagnostics(fleetResult.modelDiagnostics?.[record.vehicle_id]);
    const prefix = "vehicles/" + record.vehicle_id + "/team_data/";
    showAnalysis(record.analysis, record.vehicle_name + " · 이번 실행의 관측 기록", fleetResult.jobId, prefix);
  }
  function showFleetResult(jobId, summary, modelDiagnostics = {}) {
    clearAnalysisDownloads();
    if (!active) {
      setProgress(100);
      setState(summary.status === "completed" ? "completed" : "stopped", "최근 실행 결과");
      text("runPhase", "저장된 차량별 결과를 불러왔어요.");
    }
    fleetResult = { jobId, summary, modelDiagnostics, activeVehicleId: null };
    hidden("resultPanel", false); text("resultTitle", "차량별 시뮬레이션 데이터");
    text("resultSummary", summary.fleet_name + " · 완료 " + summary.completed_vehicles + "대 · 미완료 " +
      summary.incomplete_vehicles + "대 · 오류 " + summary.failed_vehicles + "대 / 선택 " + summary.requested_vehicles + "대");
    const links = [];
    for (const [key, caption] of [["raw_input.csv", "실행한 차량 통합 CSV · 6열"],
      ["fleet_csv.zip", "차량별 데이터 ZIP"], ["report.html", "결과 보고서 ↗"]])
      if (summary.files?.[key]) links.push(resultLink(jobId, summary.files[key], caption, key === "report.html"));
    $("downloads").replaceChildren(...links);
    text("downloadNote", "통합 CSV는 차량 ID로 구분합니다. 팩 전압·전류와 1번 모듈 온도를 포함하며, 차량별 CSV와 데이터 정보는 각 차량 행에서 받을 수 있습니다.");
    const selectedId = currentVehicle()?.vehicle_id;
    const selected = summary.vehicles.find(record => record.vehicle_id === selectedId && record.status !== "failed") ||
      summary.vehicles.find(record => record.status !== "failed") || summary.vehicles[0];
    if (selected) showFleetDetail(selected);
  }
  function updateFleetProgress(progress, log) {
    setState("running", "차량별 생성 중");
    setProgress(Math.min(99, Number(progress.progress_pct || 0)));
    const current = (progress.vehicles || []).find(record => record.vehicle_id === progress.current_vehicle_id);
    const done = (progress.vehicles || []).filter(record => record.status !== "running").length;
    text("runPhase", (progress.current_vehicle_id || "플릿") + " · " + done + " / " +
      (progress.requested_vehicles || active.fleetRequest.vehicles.filter(vehicle => vehicle.enabled).length) + "대 처리");
    if (Number.isFinite(current?.final_soc_bms_pct)) {
      setEnergy(current.final_soc_bms_pct / 100);
      text("batteryLevelLabel", current.vehicle_name + " · 계산 SOC");
      active.lastSocPct = current.final_soc_bms_pct; persist();
    } else updateSocFromLog(log);
    status(progress.message ? progress.message.replace(/PROGRESS\s+[\d.]+%\s*\|?\s*/g, "") :
      "선택한 차량을 한 대씩 계산하고 있습니다.");
  }
  function finishFleet(data) {
    const jobId = active.jobId;
    endVisual(); hidden("retryPolling", true);
    if (data.state === "completed" && data.summary?.kind === "fleet_result") {
      const complete = data.summary.status === "completed";
      setProgress(100); setState(complete ? "completed" : "stopped", complete ? "차량별 생성 완료" : "차량별 결과 확인");
      text("runPhase", "차량별 결과와 분석을 확인하세요.");
      status("완료 " + data.summary.completed_vehicles + "대 · 미완료 " + data.summary.incomplete_vehicles +
        "대 · 오류 " + data.summary.failed_vehicles + "대");
      showFleetResult(jobId, data.summary, data.model_diagnostics_by_vehicle); lastResultColumns = 6; text("signalCount", "6");
    } else {
      setState("failed", "플릿 실행 확인 필요");
      text("runPhase", "이미 저장된 배터리 이력은 유지됩니다.");
      status("차량별 계산을 끝내지 못했습니다. 저장 이력을 확인하고 다시 실행해 주세요.");
    }
    active = null; persist(); lock(false); loadBatteries(false);
  }
  async function saveFleet() {
    if (!fleetProfiles || active || !form.reportValidity()) return false;
    captureVehicle();
    if (!currentVehicle().name.trim()) { fleetNotice("차량 이름을 입력해 주세요.", true); return false; }
    $("fleetSave").disabled = true;
    try {
      const saved = await post("/api/fleet/save", fleetProfiles, AbortSignal.timeout(20000));
      const selectedId = currentVehicle().vehicle_id;
      fleetProfiles = saved.profiles;
      fleetIndex = Math.max(0, fleetProfiles.vehicles.findIndex(vehicle => vehicle.vehicle_id === selectedId));
      fleetDirty = false; renderFleetControls(); persistStudio();
      fleetNotice("등록 차량과 조건을 저장했어요. 배터리의 누적 상태는 기존 이력에 따로 보관됩니다.");
      return true;
    } catch (error) { fleetNotice(error.message, true); return false; }
    finally { renderFleetControls(); }
  }
  async function startFleet() {
    if (!fleetProfiles || fleetLoading || active) return;
    captureVehicle();
    const snapshot = structuredClone(fleetProfiles);
    if (!snapshot.vehicles.some(vehicle => vehicle.enabled)) return;
    clearTimeout(previewTimer); ++previewRevision; previewAbort?.abort();
    active = { kind: "fleet", jobId: null, startedAt: Date.now(),
      request: structuredClone(currentVehicle().request), fleetRequest: snapshot };
    lock(true); hidden("resultPanel", true); hidden("analysisPanel", true);
    hidden("retryPolling", true); hidden("sohMonitor", true); showDfnDiagnostics(null);
    lastProgress = 0; setProgress(0); setState("running", "차량별 준비 중");
    text("runPhase", "차량별 조건과 저장 상태를 준비합니다.");
    status("선택한 차량을 순서대로 계산합니다."); beginVisual(); fleetNotice("");
    try {
      const response = await post("/api/fleet/run", snapshot, AbortSignal.timeout(30000));
      if (!response.job_id) throw new Error("실행 번호를 받지 못했습니다.");
      active.jobId = response.job_id; fleetDirty = false; persist(); persistStudio();
      renderFleetControls(); poll(active.jobId);
    } catch (error) {
      endVisual(); active = null; persist(); lock(false);
      setState("failed", "시작 확인 필요"); text("runPhase", "차량 조건과 서버 연결을 확인하세요.");
      status(error.message + (error.status ? "" : " 응답이 끊긴 경우 계산이 시작됐을 수 있습니다."));
    }
  }
  function renderAnalysis(analysis, scope) {
    hidden("analysisPanel", false); text("analysisScope", scope);
    const quality = analysis.quality || {}, observation = analysis.summary || {}, soh = analysis.soh || {};
    const qualityNode = $("analysisQuality");
    qualityNode.className = "analysis-quality " + (quality.status || "warning");
    qualityNode.textContent = { ok: "관측 검사 완료", warning: "일부 확인 필요", invalid: "데이터 확인 필요" }[quality.status] || "분석 범위 확인";
    const metrics = [
      ["주행 거리", number(observation.distance_km), "km"],
      ["관측 시간", Number.isFinite(observation.duration_s) ? duration(observation.duration_s) : "—", ""],
      ["팩 내 최저·최고 온도", number(observation.battery_temp_min_c, 1) + "–" + number(observation.battery_temp_max_c, 1), "°C"],
      ["BMS SOC 범위", number(observation.soc_min_pct, 1) + "–" + number(observation.soc_max_pct, 1), "%"],
      ["방전 / 충전", number(observation.discharge_ah) + " / " + number(observation.charge_ah), "Ah"]
    ];
    $("analysisMetrics").replaceChildren(...metrics.map(([label, value, unit]) => {
      const metric = makeNode("dl", "analysis-metric");
      const result = makeNode("dd", "", value + (unit ? " " : ""));
      if (unit) result.append(makeNode("small", "", unit));
      metric.append(makeNode("dt", "", label), result); return metric;
    }));
    const qualified = soh.status === "valid" && soh.estimate_valid === true && Number.isFinite(soh.value_pct);
    const estimatorOff = usesM50t && !qualified;
    const sohLabel = estimatorOff ? "BMS SOH · 관측 추정 미적용" :
      soh.label || (qualified ? "관측 기반 SOH 추정" : "SOH 추정 대기");
    text("analysisSohLabel", sohLabel);
    text("analysisSohValue", qualified ? number(soh.value_pct, 2) + "%" : "—");
    text("analysisSohReason", estimatorOff ? "현재 M50T 모델은 BMS SOH를 산출하지 않습니다." :
      soh.reason || "유효한 용량 추정을 위한 관측 조건을 확인하세요.");
    hidden("sohMonitor", false);
    text("sohMonitorLabel", qualified ? "BMS SOH · 관측 추정" : sohLabel);
    text("sohMonitorValue", qualified ? number(soh.value_pct, 2) + "%" : "—");
    const guidance = (analysis.guidance || []).filter(item => !estimatorOff || item.code !== "soh_evidence_needed").map(item => {
      const card = makeNode("article", item.level || "");
      card.append(makeNode("strong", "", item.title || ""));
      if (item.evidence) card.append(makeNode("p", "", item.evidence));
      if (item.action) card.append(makeNode("p", "", item.action));
      return card;
    });
    $("analysisGuidance").replaceChildren(...(guidance.length ? guidance :
      [makeNode("p", "analysis-empty", "이 관측 기록에서 표시할 추가 안내가 없습니다.")]));
    const readiness = analysis.feature_readiness || {};
    $("analysisFeatures").replaceChildren(...(readiness.groups || []).map(group => {
      const card = makeNode("article", "analysis-feature " + group.status);
      const heading = makeNode("div");
      const label = group.name + (group.count ? " · " + group.count + "개" : "");
      heading.append(makeNode("strong", "", label), makeNode("span", "",
        { ready_for_summary: "관측 요약 가능", conditional: "조건 확인 필요", blocked: "현재 입력 부족" }[group.status] || "명세 확인 필요"));
      card.append(heading, makeNode("p", "", group.reason || ""));
      return card;
    }));
    const issues = quality.issues || [];
    $("analysisIssues").replaceChildren(...issues.map(item => makeNode("li", "", item.message || String(item))));
    $("analysisLimitations").replaceChildren(...(analysis.limitations || []).map(item => makeNode("li", "", String(item))));
  }
  function showAnalysis(analysis, scope) {
    if (analysis && analysis.kind === "observation_analysis") { renderAnalysis(analysis, scope); return; }
    hidden("analysisPanel", false);
    text("analysisScope", scope + " · 이 결과에는 새 관측 분석 정보가 없습니다. 새로 실행한 결과부터 확인할 수 있어요.");
    text("analysisQuality", "이전 결과");
    for (const id of ["analysisMetrics", "analysisGuidance", "analysisFeatures", "analysisIssues", "analysisLimitations"])
      $(id).replaceChildren();
    text("analysisSohValue", "—"); text("analysisSohLabel", "SOH 관측 정보 없음");
    text("analysisSohReason", "실행 결과의 SOH 품질 기록을 확인하세요.");
  }
  async function initializeFleet() {
    renderFleetControls();
    try {
      const response = await fetch("/api/fleet", { signal: AbortSignal.timeout(20000) });
      const data = await response.json();
      if (!response.ok || !Array.isArray(data.profiles?.vehicles) || !data.profiles.vehicles.length)
        throw new Error(data.error || "차량 조건을 불러오지 못했습니다.");
      fleetProfiles = data.profiles;
      fleetMaxVehicles = Number.isInteger(data.max_vehicles) && data.max_vehicles > 0 ?
        data.max_vehicles : defaultFleetMaxVehicles;
      fleetIndex = Math.max(0, fleetProfiles.vehicles.findIndex(vehicle => vehicle.vehicle_id === studioPreferences.selectedVehicleId));
      if (!fleetEnabled && typeof studioPreferences.singleLinkedVehicleId === "string") {
        const linkedIndex = fleetProfiles.vehicles.findIndex(vehicle => vehicle.vehicle_id === studioPreferences.singleLinkedVehicleId);
        fleetLinkedOff = linkedIndex >= 0;
        if (fleetLinkedOff) fleetIndex = linkedIndex;
      }
      if (Array.isArray(data.batteries)) batteryRecords = data.batteries;
      fleetLoading = false;
      if (active && active.kind !== "fleet") fleetEnabled = false;
      if (data.active_job_id && !active) {
        fleetEnabled = true;
        active = { kind: "fleet", jobId: data.active_job_id, startedAt: Date.now(),
          request: structuredClone(currentVehicle().request), fleetRequest: structuredClone(fleetProfiles) };
        persist(); lock(true); beginVisual(); poll(active.jobId);
      }
      if (fleetEnabled && !active) applyVehicle();
      else renderFleetControls();
      if (fleetEnabled && data.latest_run && !active) showFleetResult(data.latest_run.job_id, data.latest_run.summary, data.latest_run.model_diagnostics_by_vehicle);
      if (data.busy && !active) fleetNotice("다른 창에서 계산 중입니다. 완료된 뒤 새 실행을 시작해 주세요.");
      persistStudio();
      if (fleetRequested) {
        const cleanUrl = new URL(location.href);
        cleanUrl.searchParams.delete("fleet");
        if (cleanUrl.pathname.replace(/\/$/, "") === "/fleet") cleanUrl.pathname = "/";
        history.replaceState(null, "", cleanUrl.pathname + cleanUrl.search + cleanUrl.hash);
      }
    } catch (error) {
      fleetLoading = false; fleetEnabled = false; renderFleetControls();
      fleetNotice(error.message + " 화면을 새로고침해 다시 확인해 주세요.", true);
    }
  }
  $("fleetToggle").addEventListener("change", () => setFleetMode($("fleetToggle").checked));
  $("fleetAdd").addEventListener("click", addVehicle);
  $("fleetVehicleList").addEventListener("click", event => {
    const button = event.target.closest("[data-vehicle-select]");
    if (!button || active || !form.reportValidity()) return;
    captureVehicle(); fleetIndex = Number(button.dataset.vehicleSelect);
    applyVehicle(); persistStudio(); fleetNotice("");
  });
  $("fleetVehicleList").addEventListener("change", event => {
    const check = event.target.closest("[data-vehicle-enable]");
    if (!check || active) return;
    fleetProfiles.vehicles[Number(check.dataset.vehicleEnable)].enabled = check.checked;
    markFleetDirty(); renderFleetControls();
  });
  $("fleetVehicleName").addEventListener("input", () => {
    if (!currentVehicle() || active) return;
    currentVehicle().name = $("fleetVehicleName").value;
    markFleetDirty(); renderFleetControls();
  });
  $("fleetSelectAll").addEventListener("change", () => {
    if (!fleetProfiles || active) return;
    for (const vehicle of fleetProfiles.vehicles) vehicle.enabled = $("fleetSelectAll").checked;
    markFleetDirty(); renderFleetControls();
  });
  $("fleetSave").addEventListener("click", saveFleet);
  $("fleetRemove").addEventListener("click", () => {
    if (active || !fleetProfiles || fleetProfiles.vehicles.length <= 1) return;
    const removed = currentVehicle().name;
    fleetProfiles.vehicles.splice(fleetIndex, 1);
    fleetIndex = Math.min(fleetIndex, fleetProfiles.vehicles.length - 1);
    markFleetDirty(); applyVehicle(); persistStudio();
    fleetNotice(removed + "을 등록 목록에서 뺐어요. 저장한 배터리 이력과 이전 CSV는 그대로 남아 있습니다.");
  });
  window.addEventListener("beforeunload", event => {
    if (fleetDirty) { event.preventDefault(); event.returnValue = ""; }
  });
  if ($("initialSocRange")) $("initialSocRange").addEventListener("input", () => {
    if (active || !field("initial_soc_pct")) return;
    field("initial_soc_pct").value = $("initialSocRange").value;
    schedulePreview();
  });
  if ($("batteryHistoryRefresh")) $("batteryHistoryRefresh").addEventListener("click", loadBatteries);
  form.addEventListener("input", () => { captureVehicle(); persistSingleDraft(); schedulePreview(); });
  form.addEventListener("change", () => { captureVehicle(); persistSingleDraft(); schedulePreview(); });
  field("driving_mode").addEventListener("change", () => {
    field("speed_kph").value = { urban: 50, highway: 100, general: 70 }[field("driving_mode").value];
    schedulePreview();
  });
  document.querySelectorAll("[data-mode]").forEach(node => node.addEventListener("click", () => {
    if (active) return;
    field("driving_mode").value = node.dataset.mode;
    field("driving_mode").dispatchEvent(new Event("change", { bubbles: true }));
  }));
  const modeButtons = Array.from(document.querySelectorAll("[data-mode]"));
  modeButtons.forEach((node, index) => node.addEventListener("keydown", event => {
    if (active || !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === "Home" ? 0 : event.key === "End" ? modeButtons.length - 1 :
      (index + (["ArrowRight", "ArrowDown"].includes(event.key) ? 1 : -1) + modeButtons.length) % modeButtons.length;
    modeButtons[next].click(); modeButtons[next].focus();
  }));
  if ($("retryPolling")) $("retryPolling").addEventListener("click", () => {
    if (!active) return;
    hidden("retryPolling", true); text("runPhase", "연결을 다시 확인하고 있어요."); poll(active.jobId);
  });
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (active || !form.reportValidity()) return;
    if (fleetEnabled) { await startFleet(); return; }
    const request = payload();
    clearTimeout(previewTimer); ++previewRevision; if (previewAbort) previewAbort.abort();
    active = { jobId: null, startedAt: Date.now(), request };
    lock(true); hidden("resultPanel", true); hidden("analysisPanel", true); hidden("retryPolling", true); hidden("sohMonitor", true); showDfnDiagnostics(null);
    if ($("downloads")) $("downloads").replaceChildren();
    lastProgress = 0; setProgress(0); setState("running", "준비 중");
    text("runPhase", "시뮬레이션을 시작하고 있어요."); status("입력한 조건으로 작업을 준비하고 있습니다."); beginVisual();
    try {
      const data = await post("/api/run", request);
      if (!data.job_id) throw new Error("실행 번호를 받지 못했습니다.");
      active.jobId = data.job_id; persist(); poll(data.job_id);
    } catch (error) {
      endVisual(); active = null; persist(); lock(false); setState("failed", "시작 확인 필요");
      text("runPhase", "입력 조건 또는 서버 연결을 확인해 주세요.");
      status(error.status ? error.message : `${error.message} 응답이 끊긴 경우 서버에서 작업이 시작됐을 수 있습니다.`);
    }
  });

  // Restore an in-flight session after a browser refresh; no credentials are stored.
  try {
    const saved = JSON.parse(sessionStorage.getItem(storageKey) || sessionStorage.getItem(legacyStorageKey) || "null");
    if (saved && typeof saved.jobId === "string" && Number.isFinite(saved.startedAt) && saved.request) {
      if (!Number.isFinite(saved.request.initial_soc_pct)) saved.request.initial_soc_pct = 60;
      active = saved;
      if (Number.isInteger(saved.request.seed) && saved.request.seed >= 0 && saved.request.seed <= 4294967295)
        singleSeed = saved.request.seed;
      sessionStorage.removeItem(legacyStorageKey);
      if (active.kind === "fleet") fleetEnabled = true;
    }
  } catch (_) { /* Ignore unavailable or malformed browser storage. */ }
  draftInitialized = true;
  if (active) {
    for (const [name, value] of Object.entries(active.request)) if (field(name)) {
      if (field(name).type === "checkbox") field(name).checked = value === true;
      else field(name).value = value;
    }
    updateStage(); lock(true); setState("running", "상태 확인 중"); beginVisual(); poll(active.jobId);
  } else {
    if (!fleetEnabled) restoreSingleDraft();
    updateStage(); setProgress(0); text("elapsedValue", "00:00");
    text("batteryLevelLabel", "초기 SOC · BMS"); hidden("retryPolling", true); schedulePreview();
  }
  loadBatteries();
  initializeFleet();
})();
