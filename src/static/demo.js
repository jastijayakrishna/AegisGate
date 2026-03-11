/**
 * AegisGate Privacy Demo — Client-side logic.
 *
 * Calls /api/demo/analyze and renders the 3-column result view
 * with entity highlighting and risk analysis.
 */

(function () {
  "use strict";

  // DOM refs
  const promptInput = document.getElementById("promptInput");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const clearBtn = document.getElementById("clearBtn");
  const exampleButtons = document.getElementById("exampleButtons");
  const resultsGrid = document.getElementById("resultsGrid");
  const riskPanel = document.getElementById("riskPanel");

  const originalText = document.getElementById("originalText");
  const entitiesList = document.getElementById("entitiesList");
  const transformedText = document.getElementById("transformedText");
  const actionBadge = document.getElementById("actionBadge");
  const aiResponseText = document.getElementById("aiResponseText");

  const riskTask = document.getElementById("riskTask");
  const riskAction = document.getElementById("riskAction");
  const riskResidual = document.getElementById("riskResidual");
  const riskTime = document.getElementById("riskTime");
  const riskEntities = document.getElementById("riskEntities");
  const riskConfidence = document.getElementById("riskConfidence");
  const riskStages = document.getElementById("riskStages");
  const riskReason = document.getElementById("riskReason");

  // -----------------------------------------------------------------------
  // Load examples
  // -----------------------------------------------------------------------

  async function loadExamples() {
    try {
      const resp = await fetch("/api/demo/examples");
      if (!resp.ok) return;
      const examples = await resp.json();

      examples.forEach(function (ex) {
        const btn = document.createElement("button");
        btn.className = "demo-examples__btn";
        btn.textContent = ex.name;
        btn.title = ex.description;
        btn.addEventListener("click", function () {
          promptInput.value = ex.prompt;
          // Highlight active
          document.querySelectorAll(".demo-examples__btn").forEach(function (b) {
            b.classList.remove("demo-examples__btn--active");
          });
          btn.classList.add("demo-examples__btn--active");
        });
        exampleButtons.appendChild(btn);
      });
    } catch (e) {
      console.warn("Could not load examples:", e);
    }
  }

  // -----------------------------------------------------------------------
  // Analyze
  // -----------------------------------------------------------------------

  async function analyzePrompt() {
    const prompt = promptInput.value.trim();
    if (!prompt) return;

    // Show loading state
    analyzeBtn.disabled = true;
    analyzeBtn.innerHTML = '<span class="demo-spinner"></span>Analyzing...';

    try {
      const resp = await fetch("/api/demo/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: prompt }),
      });

      if (!resp.ok) {
        throw new Error("Analysis failed: " + resp.status);
      }

      var data = await resp.json();
      renderResults(data);
    } catch (e) {
      console.error("Analysis error:", e);
      originalText.innerHTML = '<span style="color: var(--red-500);">Error: ' + escapeHtml(e.message) + '</span>';
      resultsGrid.classList.remove("hidden");
    } finally {
      analyzeBtn.disabled = false;
      analyzeBtn.textContent = "Analyze & Transform";
    }
  }

  // -----------------------------------------------------------------------
  // Render results
  // -----------------------------------------------------------------------

  function renderResults(data) {
    resultsGrid.classList.remove("hidden");
    riskPanel.classList.remove("hidden");

    // Column 1: Original with entity highlighting
    originalText.innerHTML = highlightEntities(data.original, data.entities_detected);

    // Entity tags
    entitiesList.innerHTML = "";
    data.entities_detected.forEach(function (ent) {
      var tag = document.createElement("span");
      tag.className = "demo-entity demo-entity--" + ent.action;
      tag.textContent = ent.type + ": " + truncate(ent.value, 20);
      if (ent.replacement) {
        tag.title = ent.value + " -> " + ent.replacement;
      }
      entitiesList.appendChild(tag);
    });

    // Column 2: Transformed
    if (data.task_analysis.pii_action === "block") {
      transformedText.innerHTML = '<span style="color: var(--red-500); font-weight: 600;">' +
        escapeHtml(data.transformed) + '</span>';
    } else {
      transformedText.textContent = data.transformed;
    }

    // Action badge
    var action = data.task_analysis.pii_action;
    actionBadge.textContent = action;
    actionBadge.className = "demo-action-badge demo-action-badge--" + action;

    // Column 3: What AI sees
    if (data.task_analysis.pii_action === "block") {
      aiResponseText.innerHTML =
        '<div class="demo-panel__placeholder" style="color: var(--red-400);">' +
        'Request blocked. Nothing sent to AI.</div>';
    } else if (data.entities_detected.length === 0) {
      aiResponseText.innerHTML =
        '<div style="color: var(--green-500); margin-bottom: 8px;">No PII detected</div>' +
        '<div>' + escapeHtml(data.transformed) + '</div>';
    } else {
      aiResponseText.innerHTML =
        '<div style="color: var(--green-500); margin-bottom: 8px;">Safe to send - no real identities</div>' +
        '<div>' + escapeHtml(data.transformed) + '</div>';
    }

    // Risk analysis
    riskTask.textContent = formatTaskType(data.task_analysis.task_type);
    riskAction.textContent = action.toUpperCase();
    riskAction.className = "demo-risk__value demo-risk__value--" +
      (action === "block" ? "high" : action === "strip" ? "low" : "medium");

    var rr = data.risk_analysis.residual_risk;
    riskResidual.textContent = rr.charAt(0).toUpperCase() + rr.slice(1);
    riskResidual.className = "demo-risk__value demo-risk__value--" + rr;

    riskTime.textContent = data.processing_time_ms.toFixed(1) + " ms";
    riskEntities.textContent = data.entities_detected.length;
    riskConfidence.textContent = (data.task_analysis.confidence * 100).toFixed(0) + "%";

    // Stages
    riskStages.innerHTML = "";
    data.risk_analysis.cape_stages_applied.forEach(function (stage) {
      var el = document.createElement("span");
      el.className = "demo-risk__stage";
      el.textContent = formatStageName(stage);
      riskStages.appendChild(el);
    });

    riskReason.textContent = data.task_analysis.reason;
  }

  // -----------------------------------------------------------------------
  // Highlight entities in original text
  // -----------------------------------------------------------------------

  function highlightEntities(text, entities) {
    if (!entities || entities.length === 0) return escapeHtml(text);

    // Sort by start position descending to build from end
    var sorted = entities.slice().sort(function (a, b) { return b.start - a.start; });
    var result = text;

    sorted.forEach(function (ent) {
      var before = result.substring(0, ent.start);
      var match = result.substring(ent.start, ent.end);
      var after = result.substring(ent.end);

      var cls = "highlight-" + ent.action;
      result = before + '\x00SPAN_START\x00' + cls + '\x00SPAN_MID\x00' + match + '\x00SPAN_END\x00' + after;
    });

    // Escape HTML first, then restore our markers
    result = escapeHtml(result);
    result = result.replace(/\x00SPAN_START\x00([^\x00]+)\x00SPAN_MID\x00/g, '<span class="$1">');
    result = result.replace(/\x00SPAN_END\x00/g, '</span>');

    return result;
  }

  // -----------------------------------------------------------------------
  // Helpers
  // -----------------------------------------------------------------------

  function escapeHtml(str) {
    var div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  function truncate(str, maxLen) {
    if (str.length <= maxLen) return str;
    return str.substring(0, maxLen) + "...";
  }

  function formatTaskType(taskType) {
    var map = {
      "summarize": "Summarization",
      "translate": "Translation",
      "analyze": "Analysis",
      "code_review": "Code Review",
      "explain": "Explanation",
      "generate": "Document Generation",
      "extract": "Data Extraction",
      "fill_form": "Form Filling",
      "rewrite": "Rewriting",
      "credentials_detected": "Credentials Detected",
      "general": "General",
      "unknown": "Unknown",
    };
    return map[taskType] || taskType;
  }

  function formatStageName(stage) {
    var map = {
      "context_scoring": "Context Scoring",
      "semantic_substitution": "Semantic Substitution",
      "context_perturbation": "Context Perturbation",
      "inference_guard": "Inference Guard",
      "adversarial_probe": "Adversarial Probe",
      "pii_stripping": "PII Stripping",
      "pii_stripping_fallback": "PII Stripping (Fallback)",
      "blocked": "Blocked",
      "passthrough": "Passthrough",
    };
    return map[stage] || stage;
  }

  // -----------------------------------------------------------------------
  // Clear
  // -----------------------------------------------------------------------

  function clearResults() {
    promptInput.value = "";
    resultsGrid.classList.add("hidden");
    riskPanel.classList.add("hidden");
    originalText.innerHTML = '<div class="demo-panel__placeholder">Enter a prompt and click Analyze</div>';
    transformedText.innerHTML = '<div class="demo-panel__placeholder">Transformed prompt will appear here</div>';
    aiResponseText.innerHTML = '<div class="demo-panel__placeholder">This is what the AI would receive. No real identities.</div>';
    entitiesList.innerHTML = "";
    document.querySelectorAll(".demo-examples__btn").forEach(function (b) {
      b.classList.remove("demo-examples__btn--active");
    });
  }

  // -----------------------------------------------------------------------
  // Event listeners
  // -----------------------------------------------------------------------

  analyzeBtn.addEventListener("click", analyzePrompt);
  clearBtn.addEventListener("click", clearResults);

  // Ctrl+Enter to analyze
  promptInput.addEventListener("keydown", function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      analyzePrompt();
    }
  });

  // Init
  loadExamples();
})();
