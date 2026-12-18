(() => {
  "use strict";

  const STORAGE_KEY = "fairflag_web_state_v1";
  const DEMO_AUTHORITY_PASSCODE = "fairflag-staff";
  const SEED = window.FAIRFLAG_SEED;

  const ICONS = {
    target: `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#60A5FA" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <circle cx="12" cy="12" r="9"></circle>
      <circle cx="12" cy="12" r="5"></circle>
      <circle cx="12" cy="12" r="1.5" fill="#10B981" stroke="#10B981"></circle>
      <path d="M19 5l-5.5 5.5"></path>
      <path d="M15 5h4v4"></path>
    </svg>`,
    search: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <circle cx="11" cy="11" r="8"></circle>
      <path d="m21 21-4.3-4.3"></path>
    </svg>`,
    speaker: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
      <path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path>
      <path d="M19.07 4.93a10 10 0 0 1 0 14.14"></path>
    </svg>`,
    chevronRight: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="m9 18 6-6-6-6"></path>
    </svg>`,
    chevronDown: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="m6 9 6 6 6-6"></path>
    </svg>`,
  };

  function cloneSeedState() {
    return {
      orders: SEED.orders.map((o) => ({ ...o })),
      auditLog: SEED.audit_log.map((a) => ({ ...a })),
      auth: {
        role: null, // null | 'customer' | 'authority'
        user: "",
        customerOrderId: "ORD-13696",
        rememberMe: true,
      },
      loginForm: {
        role: "customer", // 'customer' | 'authority'
        showPassword: false,
        showForgot: false,
        error: "",
        customerId: "ORD-13696",
        customerPwd: "demo-customer",
        authorityId: "Analyst-01",
        authorityPwd: DEMO_AUTHORITY_PASSCODE,
      },
      ui: {
        page: "overview", // 'overview' | 'console' | 'detail' | 'decision'
        consoleTab: "orders", // 'orders' | 'fairness' | 'compliance'
        filterGroup: "All",
        filterStatus: "All",
        searchQuery: "",
        selectedOrderId: "ORD-12935",
        auditExpanded: false,
        speaking: false,
      },
    };
  }

  function loadState() {
    const base = cloneSeedState();
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return base;
      const saved = JSON.parse(raw);
      if (Array.isArray(saved.orders) && saved.orders.length === base.orders.length) {
        base.orders = saved.orders;
      }
      if (Array.isArray(saved.auditLog)) {
        base.auditLog = saved.auditLog;
      }
      if (saved.auth && (saved.auth.role === "authority" || saved.auth.role === "customer")) {
        base.auth = { ...base.auth, ...saved.auth };
      }
      if (saved.ui && typeof saved.ui === "object") {
        base.ui = { ...base.ui, ...saved.ui, speaking: false };
      }
    } catch (_err) {
      // Ignore corrupt localStorage and fall back to seed
    }
    return base;
  }

  let state = loadState();
  let toastTimer = null;

  function persistState() {
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          orders: state.orders,
          auditLog: state.auditLog,
          auth: state.auth,
          ui: { ...state.ui, speaking: false },
        })
      );
    } catch (_err) {
      // Ignore storage quota errors
    }
  }

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message) {
    const el = document.getElementById("toast");
    if (!el) return;
    el.textContent = message;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.classList.add("hidden");
    }, 3200);
  }

  function stopSpeech() {
    if ("speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
      } catch (_e) { }
    }
    state.ui.speaking = false;
  }

  function toggleSpeak(text) {
    if (state.ui.speaking) {
      stopSpeech();
      render();
      return;
    }
    state.ui.speaking = true;
    render();
    if ("speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(text);
        utter.rate = 1.0;
        utter.onend = () => {
          state.ui.speaking = false;
          render();
        };
        utter.onerror = () => {
          state.ui.speaking = false;
          render();
        };
        window.speechSynthesis.speak(utter);
        return;
      } catch (_e) { }
    }
    setTimeout(() => {
      state.ui.speaking = false;
      render();
    }, 2800);
  }

  function getOrderById(orderId) {
    return state.orders.find((o) => o.order_id === orderId) || state.orders[0];
  }

  function statusPillHtml(status) {
    const s = String(status || "Pending Review");
    let cls = "pill-amber";
    if (s === "Cleared") cls = "pill-emerald";
    else if (s === "Confirmed Fraud") cls = "pill-coral";
    else if (s === "Appeal Submitted") cls = "pill-blue";
    return `<span class="pill-badge ${cls}">${esc(s)}</span>`;
  }

  function syncHashFromState() {
    let targetHash = "#/login";
    if (state.auth.role === "customer") {
      targetHash = `#/customer/${encodeURIComponent(state.auth.customerOrderId)}`;
    } else if (state.auth.role === "authority") {
      if (state.ui.page === "overview") targetHash = "#/overview";
      else if (state.ui.page === "console") targetHash = "#/console";
      else if (state.ui.page === "detail") targetHash = `#/order/${encodeURIComponent(state.ui.selectedOrderId)}`;
      else if (state.ui.page === "decision") targetHash = `#/decision/${encodeURIComponent(state.ui.selectedOrderId)}`;
    }
    if (window.location.hash !== targetHash) {
      window.history.replaceState(null, "", targetHash);
    }
  }

  function applyHashRoute() {
    const hash = window.location.hash || "";
    if (!hash || hash === "#/login") return;
    if (state.auth.role === "authority") {
      if (hash === "#/overview") state.ui.page = "overview";
      else if (hash === "#/console") state.ui.page = "console";
      else if (hash.startsWith("#/order/")) {
        const oid = decodeURIComponent(hash.slice("#/order/".length));
        if (state.orders.some((o) => o.order_id === oid)) state.ui.selectedOrderId = oid;
        state.ui.page = "detail";
      } else if (hash.startsWith("#/decision/")) {
        const oid = decodeURIComponent(hash.slice("#/decision/".length));
        if (state.orders.some((o) => o.order_id === oid)) state.ui.selectedOrderId = oid;
        state.ui.page = "decision";
      }
    }
  }

  function navigateAuthority(page, orderId) {
    stopSpeech();
    if (orderId) state.ui.selectedOrderId = orderId;
    state.ui.page = page;
    persistState();
    syncHashFromState();
    render();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function recordOrderUpdate({ orderId, newStatus, appealSubmitted, appealNote, actionLabel, actor }) {
    const idx = state.orders.findIndex((o) => o.order_id === orderId);
    if (idx === -1) return;
    const prev = state.orders[idx];
    const cleanNote = appealNote && appealNote.trim() ? appealNote.trim() : prev.appeal_note;
    state.orders[idx] = {
      ...prev,
      review_status: newStatus,
      appeal_submitted: Boolean(appealSubmitted),
      appeal_note: cleanNote,
    };
    state.auditLog.unshift({
      timestamp_utc: new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
      actor: actor || "authority:Analyst-01",
      order_id: orderId,
      customer_group: prev.customer_group,
      action: actionLabel,
      review_status: newStatus,
      appeal_submitted: Boolean(appealSubmitted),
      appeal_note: cleanNote,
      y_prob: prev.y_prob,
    });
    persistState();
  }

  function handleLoginSubmit(role, identifier, password, rememberMe) {
    const ident = String(identifier || "").trim();
    const pwd = String(password || "").trim();
    if (!ident) {
      state.loginForm.error =
        role === "customer"
          ? "Please enter your Email or Customer ID."
          : "Please enter your Authority ID or Official Email.";
      render();
      return;
    }
    if (!pwd) {
      state.loginForm.error = "Please enter your password.";
      render();
      return;
    }

    if (role === "authority") {
      if (pwd !== DEMO_AUTHORITY_PASSCODE) {
        state.loginForm.error = `Invalid authority password. Use "${DEMO_AUTHORITY_PASSCODE}" for demo access.`;
        render();
        return;
      }
      state.loginForm.error = "";
      state.auth = {
        role: "authority",
        user: ident,
        customerOrderId: state.auth.customerOrderId,
        rememberMe: Boolean(rememberMe),
      };
      state.ui.page = "overview";
      persistState();
      syncHashFromState();
      render();
      return;
    }

    // Customer login
    const candidate = ident.toUpperCase();
    const exact = state.orders.find((o) => o.order_id.toUpperCase() === candidate);
    let resolvedOrderId = null;
    if (exact) {
      resolvedOrderId = exact.order_id;
    } else if (ident.includes("@") || !candidate.startsWith("ORD-")) {
      const firstPending = state.orders.find((o) => o.review_status === "Pending Review");
      resolvedOrderId = (firstPending || state.orders[0]).order_id;
    } else {
      state.loginForm.error = `Order ID "${candidate}" was not found in test orders.`;
      render();
      return;
    }

    state.loginForm.error = "";
    state.auth = {
      role: "customer",
      user: resolvedOrderId,
      customerOrderId: resolvedOrderId,
      rememberMe: Boolean(rememberMe),
    };
    persistState();
    syncHashFromState();
    render();
  }

  function logout() {
    stopSpeech();
    state.auth.role = null;
    state.auth.user = "";
    state.loginForm.role = "customer";
    state.loginForm.error = "";
    persistState();
    syncHashFromState();
    render();
  }

  function resetDemo() {
    stopSpeech();
    const currentAuth = { ...state.auth };
    localStorage.removeItem(STORAGE_KEY);
    state = cloneSeedState();
    state.auth = currentAuth;
    if (currentAuth.role === "authority") {
      state.ui.page = "overview";
    }
    persistState();
    syncHashFromState();
    render();
    showToast("Demo dataset and audit log reset to baseline.");
  }

  function renderTopbar() {
    if (!state.auth.role) return "";
    const isAuthority = state.auth.role === "authority";
    const stepsHtml = isAuthority
      ? `
        <nav class="topbar-nav" aria-label="Primary pages">
          <button class="nav-step ${state.ui.page === "overview" ? "active" : ""}" data-nav="overview">
            <span class="nav-step-num">1</span> Overview
          </button>
          <button class="nav-step ${state.ui.page === "console" ? "active" : ""}" data-nav="console">
            <span class="nav-step-num">2</span> Review Console
          </button>
          <button class="nav-step ${state.ui.page === "detail" ? "active" : ""}" data-nav="detail">
            <span class="nav-step-num">3</span> Order Detail
          </button>
          <button class="nav-step ${state.ui.page === "decision" ? "active" : ""}" data-nav="decision">
            <span class="nav-step-num">4</span> Reviewer Decision
          </button>
        </nav>
      `
      : "";

    return `
      <header class="topbar">
        <div class="topbar-inner">
          <div class="brand-group" id="brandHomeBtn" title="FAIRFLAG">
            <div class="brand-icon">${ICONS.target}</div>
            <div>
              <div class="brand-title">FAIRFLAG</div>
            </div>
          </div>
          ${stepsHtml}
          <div class="topbar-actions">
            <span class="role-chip ${isAuthority ? "authority" : "customer"}">
              ${isAuthority ? `Authority · ${esc(state.auth.user)}` : `Customer · ${esc(state.auth.customerOrderId)}`}
            </span>
            <button class="btn btn-ghost" id="resetDemoBtn" type="button">Reset Demo</button>
            <button class="btn" id="logoutBtn" type="button">Switch Role / Log Out</button>
          </div>
        </div>
      </header>
    `;
  }

  function renderLoginScreen() {
    const role = state.loginForm.role;
    const isCustomer = role === "customer";
    const idValue = isCustomer ? state.loginForm.customerId : state.loginForm.authorityId;
    const pwdValue = isCustomer ? state.loginForm.customerPwd : state.loginForm.authorityPwd;

    return `
      <main class="login-stage">
        <section class="login-card role-${role}" aria-label="Sign in to FAIRFLAG">
          <div class="login-brand">
            <div class="brand-icon">${ICONS.target}</div>
            <div>
              <div class="brand-title">FAIRFLAG</div>
              <div class="brand-sub">Cost-Aware, Fair &amp; Explainable Fraud Detection</div>
            </div>
          </div>

          <div class="segmented-pill" role="tablist" aria-label="Account role">
            <button
              type="button"
              role="tab"
              aria-selected="${isCustomer ? "true" : "false"}"
              class="seg-btn ${isCustomer ? "active-customer" : ""}"
              id="roleCustomerBtn"
            >Customer</button>
            <button
              type="button"
              role="tab"
              aria-selected="${!isCustomer ? "true" : "false"}"
              class="seg-btn ${!isCustomer ? "active-authority" : ""}"
              id="roleAuthorityBtn"
            >Authority</button>
          </div>

          <h1 class="login-heading">${isCustomer ? "Customer Return Portal" : "Authority Review Login"}</h1>
          <p class="login-sub">
            ${isCustomer
        ? "Check whether a return is suspected for extra review and submit an appeal."
        : "Sign in to access KPI metrics, flagged orders, SHAP reasons, and fairness audits."
      }
          </p>

          <form id="loginForm" novalidate>
            <div class="field-group">
              <label class="field-label" for="loginIdentifier">
                ${isCustomer ? "Email or Customer ID" : "Authority ID or Official Email"}
              </label>
              <input
                id="loginIdentifier"
                class="input"
                type="text"
                value="${esc(idValue)}"
                placeholder="${isCustomer ? "you@example.com or ORD-13696" : "analyst@fairflag.ai or Analyst-01"}"
                autocomplete="username"
              />
            </div>

            <div class="field-group">
              <label class="field-label" for="loginPassword">Password</label>
              <div class="input-wrap">
                <input
                  id="loginPassword"
                  class="input has-right-btn"
                  type="${state.loginForm.showPassword ? "text" : "password"}"
                  value="${esc(pwdValue)}"
                  placeholder="${isCustomer ? "Enter password" : "Enter staff access code"}"
                  autocomplete="current-password"
                />
                <button
                  type="button"
                  class="pwd-toggle-btn"
                  id="togglePwdBtn"
                  aria-label="${state.loginForm.showPassword ? "Hide password" : "Show password"}"
                >${state.loginForm.showPassword ? "Hide" : "Show"}</button>
              </div>
            </div>

            <div class="login-options-row">
              <label class="checkbox-label">
                <input type="checkbox" id="rememberMeCheck" ${state.auth.rememberMe ? "checked" : ""} />
                <span>Remember me</span>
              </label>
              <button type="button" class="link-btn" id="forgotPwdBtn">Forgot password?</button>
            </div>

            ${state.loginForm.showForgot
        ? `<div class="forgot-box">
                    ${isCustomer
          ? `<strong>Demo Customer Access:</strong> Use flagged Order ID <span class="mono">ORD-13696</span> (or any email / <span class="mono">ORD-...</span> ID) with any non-empty password.`
          : `<strong>Demo Authority Access:</strong> Use Staff ID <span class="mono">Analyst-01</span> (or <span class="mono">analyst@fairflag.ai</span>) and passcode <span class="mono">${DEMO_AUTHORITY_PASSCODE}</span>.`
        }
                  </div>`
        : ""
      }

            ${state.loginForm.error ? `<div class="form-error">${esc(state.loginForm.error)}</div>` : ""}

            <button
              type="submit"
              id="loginSubmitBtn"
              class="btn btn-full ${isCustomer ? "btn-customer" : "btn-primary"}"
            >${isCustomer ? "Login as Customer" : "Login as Authority"}</button>
          </form>
        </section>
      </main>
    `;
  }

  function renderPage1Overview() {
    const pendingCount = state.orders.filter((o) => o.review_status === "Pending Review").length;
    return `
      <main class="main-container">
        <section class="hero-header">
          <div class="hero-brand-row">
            <div class="hero-emblem">${ICONS.target}</div>
            <div>
              <h1 class="hero-title">FAIRFLAG</h1>
              <p class="hero-desc">
                Fair, cost-optimized order and return risk scoring paired with SHAP explanations, Fairlearn group calibration, and human-in-the-loop appeal support.
              </p>
            </div>
          </div>
        </section>

        <section class="kpi-grid" aria-label="Key Performance Metrics">
          <article class="kpi-card">
            <div class="kpi-label">Cost-Opt Recall / Precision</div>
            <div class="kpi-value tabular">59.0% / 12.0%</div>
            <span class="pill-badge pill-blue tabular">↑ Fair: 55.7% / 13.0%</span>
          </article>

          <article class="kpi-card">
            <div class="kpi-label">FPR Gap (Before → After)</div>
            <div class="kpi-value tabular">47.8%</div>
            <span class="pill-badge pill-emerald tabular">↓ -3.5% vs. 51.3%</span>
          </article>

          <article class="kpi-card">
            <div class="kpi-label">Total Cost (Fair-Adjusted)</div>
            <div class="kpi-value tabular">$9,858.36</div>
            <span class="pill-badge pill-amber tabular">↑ Default: 18,633 | Cost-Thr: 10,108</span>
          </article>

          <article class="kpi-card">
            <div class="kpi-label">Single-Order Latency</div>
            <div class="kpi-value tabular">7.32 ms</div>
            <span class="pill-badge pill-blue tabular">↑ ${pendingCount} orders pending review</span>
          </article>
        </section>

        <section class="pipeline-strip" aria-label="Pipeline Summary">
          <div class="pipeline-stages">
            <span class="pipeline-node">Orders + Returns</span>
            <span class="pipeline-arrow">→</span>
            <span class="pipeline-node">Fair Fraud Scorer</span>
            <span class="pipeline-arrow">→</span>
            <span class="pipeline-node">Explainable Reason</span>
            <span class="pipeline-arrow">→</span>
            <span class="pipeline-node">Group Fairness Check</span>
            <span class="pipeline-arrow">→</span>
            <span class="pipeline-node">Human Review &amp; Appeal</span>
          </div>
        </section>

        <div class="action-bar-right">
          <button type="button" class="btn btn-primary" id="proceedToConsoleBtn">
            Proceed to Review Console →
          </button>
        </div>
      </main>
    `;
  }

  function getFilteredOrders() {
    const q = state.ui.searchQuery.trim().toLowerCase();
    return state.orders.filter((o) => {
      if (state.ui.filterGroup !== "All" && o.customer_group !== state.ui.filterGroup) return false;
      if (state.ui.filterStatus !== "All" && o.review_status !== state.ui.filterStatus) return false;
      if (q && !o.order_id.toLowerCase().includes(q)) return false;
      return true;
    });
  }

  function renderConsoleOrdersTab() {
    const groups = ["All", ...Array.from(new Set(state.orders.map((o) => o.customer_group))).sort()];
    const statuses = [
      "All",
      ...Array.from(
        new Set(["Pending Review", "Cleared", "Confirmed Fraud", "Appeal Submitted", ...state.orders.map((o) => o.review_status)])
      ),
    ];
    const filtered = getFilteredOrders();
    const activeInFiltered = filtered.find((o) => o.order_id === state.ui.selectedOrderId);
    const activeOrder = activeInFiltered || filtered[0] || getOrderById(state.ui.selectedOrderId);
    if (activeOrder && activeOrder.order_id !== state.ui.selectedOrderId && filtered.length > 0 && !activeInFiltered) {
      state.ui.selectedOrderId = activeOrder.order_id;
    }

    const rowsHtml = filtered.length
      ? filtered
        .map((o) => {
          const selectedCls = o.order_id === state.ui.selectedOrderId ? "selected-row" : "";
          return `
              <tr class="${selectedCls}" data-order-row="${esc(o.order_id)}">
                <td class="mono">${esc(o.order_id)}</td>
                <td>${esc(o.customer_group)}</td>
                <td class="tabular">$${o.order_value.toFixed(2)}</td>
                <td class="tabular">${o.account_age_days}</td>
                <td class="tabular">${o.return_rate.toFixed(3)}</td>
                <td class="mono">${esc(o.payment_type)}</td>
                <td class="tabular">${o.y_prob.toFixed(3)}</td>
                <td class="mono tabular">${o.y_pred_fair}</td>
                <td>${statusPillHtml(o.review_status)}</td>
              </tr>
            `;
        })
        .join("")
      : `<tr><td colspan="9" style="text-align:center; padding:1.5rem; color:#94a3b8;">No orders match the current filters.</td></tr>`;

    const dropdownOptions = (filtered.length ? filtered : state.orders)
      .slice(0, 120)
      .map((o) => {
        const label = `${o.order_id} — ${o.customer_group} ($${o.order_value.toFixed(2)}, prob=${o.y_prob.toFixed(3)}, ${o.review_status})`;
        return `<option value="${esc(o.order_id)}" ${o.order_id === state.ui.selectedOrderId ? "selected" : ""}>${esc(label)}</option>`;
      })
      .join("");

    return `
      <div class="filter-row">
        <div>
          <label class="field-label" for="filterGroupSelect">Filter by Customer Group</label>
          <select id="filterGroupSelect" class="select">
            ${groups.map((g) => `<option value="${esc(g)}" ${g === state.ui.filterGroup ? "selected" : ""}>${esc(g)}</option>`).join("")}
          </select>
        </div>
        <div>
          <label class="field-label" for="filterStatusSelect">Filter by Review Status</label>
          <select id="filterStatusSelect" class="select">
            ${statuses.map((s) => `<option value="${esc(s)}" ${s === state.ui.filterStatus ? "selected" : ""}>${esc(s)}</option>`).join("")}
          </select>
        </div>
        <div>
          <label class="field-label" for="searchOrderInput">Search by Order ID</label>
          <div class="input-wrap">
            <span class="input-left-icon">${ICONS.search}</span>
            <input
              id="searchOrderInput"
              class="input has-left-icon"
              type="text"
              value="${esc(state.ui.searchQuery)}"
              placeholder="e.g. ORD-10250"
            />
          </div>
        </div>
      </div>

      <div class="table-meta">
        <span class="tabular">Showing <strong>${filtered.length}</strong> of <strong>${state.orders.length}</strong> test orders</span>
        <span>Click any row to sync the selector below</span>
      </div>

      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>order_id</th>
              <th>customer_group</th>
              <th>order_value</th>
              <th>account_age_days</th>
              <th>return_rate</th>
              <th>payment_type</th>
              <th>y_prob</th>
              <th>y_pred_fair</th>
              <th>review_status</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>

      <div class="inspect-bar">
        <div>
          <label class="field-label" for="inspectOrderSelect">Select an Order to Inspect &amp; Act</label>
          <select id="inspectOrderSelect" class="select mono">
            ${dropdownOptions}
          </select>
        </div>
        <button type="button" class="btn btn-primary" id="inspectOrderBtn">
          Inspect Order →
        </button>
      </div>
    `;
  }

  function renderConsoleFairnessTab() {
    const f = SEED.fairness;
    const b = SEED.baseline;
    const pb = SEED.public_benchmarks || {};
    const groups = Object.keys(f.before_by_group).sort();

    const groupRows = groups
      .map((grp) => {
        const bef = f.before_by_group[grp];
        const aft = f.after_by_group[grp];
        const thrAfter = f.group_thresholds[grp];
        return `
          <tr>
            <td>${esc(grp)}</td>
            <td class="tabular">${bef.count}</td>
            <td class="tabular">${b.best_threshold.toFixed(2)} → ${Number(thrAfter).toFixed(3)}</td>
            <td class="tabular">${(bef.false_positive_rate * 100).toFixed(2)}% → ${(aft.false_positive_rate * 100).toFixed(2)}%</td>
            <td class="tabular">${(bef.recall_score * 100).toFixed(2)}% → ${(aft.recall_score * 100).toFixed(2)}%</td>
            <td class="tabular">${bef.flagged_count} → ${aft.flagged_count}</td>
          </tr>
        `;
      })
      .join("");

    const fprBars = groups
      .map((grp) => {
        const bef = f.before_by_group[grp].false_positive_rate * 100;
        const aft = f.after_by_group[grp].false_positive_rate * 100;
        return `
          <div class="bar-row">
            <div class="bar-labels">
              <span>${esc(grp)}</span>
              <span class="tabular">${bef.toFixed(1)}% → ${aft.toFixed(1)}%</span>
            </div>
            <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill-before" style="width:${Math.min(100, bef).toFixed(1)}%"></div></div>
            <div class="bar-track"><div class="bar-fill-after" style="width:${Math.min(100, aft).toFixed(1)}%"></div></div>
          </div>
        `;
      })
      .join("");

    const adult = pb.uci_adult;
    const paysim = pb.paysim;
    const publicHtml =
      adult || paysim
        ? `
        <div class="surface-card" style="margin-top:1rem;">
          <h3 style="margin:0 0 0.75rem;">Public Benchmark Verification (PaySim &amp; UCI Adult)</h3>
          <div class="audit-two-col">
            ${paysim
          ? `<div class="surface-card" style="background:#0b1018;">
                    <div class="kpi-label">PaySim Fraud (TRANSFER / CASH_OUT)</div>
                    <p style="font-size:0.84rem; color:#94a3b8; margin:0.4rem 0 0.6rem;">
                      Dropped leakage: <span class="code-tag">${esc((paysim.dropped_leakage_columns || []).join(", "))}</span>
                    </p>
                    <div class="tabular" style="font-size:0.88rem;">
                      Default (0.50): Precision <strong>${(paysim.default_precision * 100).toFixed(2)}%</strong> · Recall <strong>${(paysim.default_recall * 100).toFixed(2)}%</strong> · FPR <strong>${(paysim.default_fpr * 100).toFixed(3)}%</strong><br/>
                      Cost-Opt (${paysim.best_threshold.toFixed(2)}): Recall <strong>${(paysim.cost_recall * 100).toFixed(2)}%</strong> · Saved <strong>$${paysim.savings_vs_default.toLocaleString()}</strong>
                    </div>
                  </div>`
          : ""
        }
            ${adult
          ? `<div class="surface-card" style="background:#0b1018;">
                    <div class="kpi-label">UCI Adult MetricFrame by sex</div>
                    <p style="font-size:0.84rem; color:#94a3b8; margin:0.4rem 0 0.6rem;">
                      Overall Accuracy <strong>${(adult.overall.accuracy * 100).toFixed(2)}%</strong> · FPR Gap: <strong>${(adult.fpr_gap_by_sex * 100).toFixed(2)}%</strong>
                    </p>
                    <div class="tabular" style="font-size:0.88rem;">
                      Female FPR: <strong>${(adult.by_sex.Female.false_positive_rate * 100).toFixed(2)}%</strong> (sel ${(adult.by_sex.Female.selection_rate * 100).toFixed(2)}%)<br/>
                      Male FPR: <strong>${(adult.by_sex.Male.false_positive_rate * 100).toFixed(2)}%</strong> (sel ${(adult.by_sex.Male.selection_rate * 100).toFixed(2)}%)
                    </div>
                  </div>`
          : ""
        }
          </div>
        </div>`
        : "";

    return `
      <div class="surface-card">
        <h2 style="margin:0 0 0.85rem; font-size:1.15rem;">Fairness &amp; Cost Audit (Before vs. After Calibration)</h2>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Customer Group</th>
                <th>Orders</th>
                <th>Threshold (Before → After)</th>
                <th>FPR (Before → After)</th>
                <th>Recall (Before → After)</th>
                <th>Flagged (Before → After)</th>
              </tr>
            </thead>
            <tbody>${groupRows}</tbody>
          </table>
        </div>

        <div class="audit-two-col">
          <div class="surface-card" style="background:#0b1018;">
            <h3 style="margin:0 0 0.75rem; font-size:0.98rem;">False-Positive Rate by Group (Amber = Before, Green = After)</h3>
            ${fprBars}
          </div>
          <div class="surface-card" style="background:#0b1018;">
            <h3 style="margin:0 0 0.75rem; font-size:0.98rem;">Total Cost Comparison</h3>
            <div class="bar-row">
              <div class="bar-labels"><span>Default (0.50)</span><span class="tabular">$${b.default_total_cost.toLocaleString()}</span></div>
              <div class="bar-track"><div class="bar-fill-before" style="width:100%"></div></div>
            </div>
            <div class="bar-row">
              <div class="bar-labels"><span>Cost Threshold (${b.best_threshold.toFixed(2)})</span><span class="tabular">$${b.cost_total_cost.toLocaleString()}</span></div>
              <div class="bar-track"><div class="bar-fill-blue" style="width:${((b.cost_total_cost / b.default_total_cost) * 100).toFixed(1)}%"></div></div>
            </div>
            <div class="bar-row">
              <div class="bar-labels"><span>Fairness-Adjusted</span><span class="tabular">$${f.after_overall.total_cost.toLocaleString()}</span></div>
              <div class="bar-track"><div class="bar-fill-after" style="width:${((f.after_overall.total_cost / b.default_total_cost) * 100).toFixed(1)}%"></div></div>
            </div>
            <p style="font-size:0.83rem; color:#94a3b8; margin:0.85rem 0 0;">
              Group-aware calibration narrowed max FPR gap from <strong>51.35% → 47.82%</strong> while reducing total fraud + $15 review cost by <strong>47.1%</strong>.
            </p>
          </div>
        </div>
      </div>
      ${publicHtml}
    `;
  }

  function renderConsoleComplianceTab() {
    return `
      <div class="surface-card">
        <h2 style="margin:0 0 0.9rem; font-size:1.15rem;">Compliance &amp; Responsible AI Governance</h2>
        <div style="display:grid; gap:0.85rem; color:#cbd5e1; font-size:0.92rem;">
          <div class="surface-card" style="background:#0b1018;">
            <strong>100% Seeded Synthetic Data (Zero Real PII):</strong> All 4,000 order-and-return records are synthetically generated with <span class="code-tag">np.random.seed(42)</span>. No real names, emails, card numbers, or government IDs exist in the operational dataset.
          </div>
          <div class="surface-card" style="background:#0b1018;">
            <strong>Protected-Segment Separation During Inference:</strong> <span class="code-tag">customer_group</span> is excluded from model training and inference features (<span class="code-tag">order_value</span>, <span class="code-tag">account_age_days</span>, <span class="code-tag">return_rate</span>, <span class="code-tag">payment_type</span>) and used strictly for post-hoc Fairlearn auditing and threshold calibration.
          </div>
          <div class="surface-card" style="background:#0b1018;">
            <strong>Human-in-the-Loop Appeal Protection:</strong> Flagged returns enter human review with a plain-English <span class="code-tag">shap.TreeExplainer</span> reason so shoppers can submit context and staff can approve or confirm flags with a full audit trail.
          </div>
          <div class="surface-card" style="background:#0b1018;">
            <strong>Regulatory Alignment (GDPR Art. 22 &amp; India DPDP Principles):</strong> Supports meaningful explanation of automated scoring logic, data minimization, group fairness verification across cohorts, and accessible grievance redressal.
          </div>
        </div>
      </div>
    `;
  }

  function renderPage2Console() {
    const t = state.ui.consoleTab;
    let bodyHtml = "";
    if (t === "orders") bodyHtml = renderConsoleOrdersTab();
    else if (t === "fairness") bodyHtml = renderConsoleFairnessTab();
    else bodyHtml = renderConsoleComplianceTab();

    return `
      <main class="main-container">
        <div class="tabs-header">
          <div class="tab-list" role="tablist">
            <button type="button" class="tab-btn ${t === "orders" ? "active" : ""}" data-console-tab="orders">
              Flagged Orders &amp; Agent Console
            </button>
            <button type="button" class="tab-btn ${t === "fairness" ? "active" : ""}" data-console-tab="fairness">
              Fairness &amp; Cost Audit (Before vs. After)
            </button>
            <button type="button" class="tab-btn ${t === "compliance" ? "active" : ""}" data-console-tab="compliance">
              Compliance &amp; Responsible AI Note
            </button>
          </div>
          <button type="button" class="btn btn-ghost" id="backToOverviewBtn">← Overview</button>
        </div>
        ${bodyHtml}
      </main>
    `;
  }

  function renderPage3Detail() {
    const order = getOrderById(state.ui.selectedOrderId);
    const noteValue = order.appeal_note || "";

    return `
      <main class="main-container">
        <div class="detail-header">
          <div class="detail-title-group">
            <h1>Order Detail:</h1>
            <span class="order-id-pill">${esc(order.order_id)}</span>
          </div>
          <button type="button" class="btn btn-ghost" id="backToOrdersBtn">← Back to Orders</button>
        </div>

        <section class="metric-strip-5" aria-label="Order metrics">
          <div class="strip-card">
            <div class="strip-label">Customer Group</div>
            <div class="strip-value">${esc(order.customer_group)}</div>
          </div>
          <div class="strip-card">
            <div class="strip-label">Order Value</div>
            <div class="strip-value tabular">$${order.order_value.toFixed(2)}</div>
          </div>
          <div class="strip-card">
            <div class="strip-label">Account Age</div>
            <div class="strip-value tabular">${order.account_age_days} days</div>
          </div>
          <div class="strip-card">
            <div class="strip-label">Return Rate</div>
            <div class="strip-value tabular">${(order.return_rate * 100).toFixed(1)}%</div>
          </div>
          <div class="strip-card">
            <div class="strip-label">Fraud Probability</div>
            <div class="strip-value tabular">${order.y_prob.toFixed(3)}</div>
          </div>
        </section>

        <div class="metadata-bar">
          <span>Payment Type: <strong>${esc(order.payment_type)}</strong></span>
          <span class="meta-sep">|</span>
          <span>Fair Model Flag (<span class="code-tag">y_pred_fair</span>): <span class="code-tag">${order.y_pred_fair}</span></span>
          <span class="meta-sep">|</span>
          <span>Review Status: ${statusPillHtml(order.review_status)}</span>
          <span class="meta-sep">|</span>
          <span>Appeal Submitted: <span class="code-tag">${order.appeal_submitted ? "True" : "False"}</span></span>
        </div>

        <section class="reason-callout">
          <div>
            <div class="reason-title">Read-Aloud Agent Reason:</div>
            <p class="reason-body">${esc(order.agent_reason)}</p>
          </div>
          <button
            type="button"
            class="speaker-btn ${state.ui.speaking ? "speaking" : ""}"
            id="speakReasonBtn"
            aria-label="Read aloud agent reason"
          >
            ${ICONS.speaker}
            <span>${state.ui.speaking ? "Speaking..." : "Read Aloud"}</span>
          </button>
        </section>

        <section class="surface-card">
          <div class="field-group" style="margin-bottom:0;">
            <label class="field-label" for="appealNoteInput">Customer Appeal / Review Note</label>
            <textarea
              id="appealNoteInput"
              class="textarea"
              rows="3"
              placeholder="e.g. Receipt uploaded / holiday return policy applies"
            >${esc(noteValue)}</textarea>
          </div>

          <div class="appeal-actions-row">
            <button type="button" class="btn" id="submitAppealBtn">Submit Appeal</button>
            <button type="button" class="btn btn-primary" id="proceedToDecisionBtn">
              Proceed to Reviewer Decision →
            </button>
          </div>
        </section>
      </main>
    `;
  }

  function renderPage4Decision() {
    const order = getOrderById(state.ui.selectedOrderId);
    const auditRows = state.auditLog
      .map(
        (entry) => `
        <tr>
          <td class="mono">${esc(entry.timestamp_utc)}</td>
          <td class="mono">${esc(entry.order_id)}</td>
          <td>${esc(entry.action)}</td>
          <td>${statusPillHtml(entry.review_status)}</td>
          <td style="white-space:normal; min-width:220px;">${esc(entry.appeal_note || "—")}</td>
        </tr>
      `
      )
      .join("");

    return `
      <main class="main-container">
        <div class="detail-header">
          <div class="detail-title-group">
            <h1>Reviewer Decision:</h1>
            <span class="order-id-pill">${esc(order.order_id)}</span>
            ${statusPillHtml(order.review_status)}
          </div>
          <button type="button" class="btn btn-ghost" id="backToDetailBtn">← Back to Order Detail</button>
        </div>

        <div class="metadata-bar">
          <span>Customer Group: <strong>${esc(order.customer_group)}</strong></span>
          <span class="meta-sep">|</span>
          <span>Order Value: <strong class="tabular">$${order.order_value.toFixed(2)}</strong></span>
          <span class="meta-sep">|</span>
          <span>Fraud Probability: <strong class="tabular">${order.y_prob.toFixed(3)}</strong></span>
          <span class="meta-sep">|</span>
          <span>Note: <strong>${esc(order.appeal_note || "No note recorded yet")}</strong></span>
        </div>

        <section class="decision-grid" aria-label="Reviewer Decision Controls">
          <div class="decision-box">
            <button type="button" class="btn btn-emerald btn-full" id="approveClearBtn">
              Approve / Clear Order
            </button>
            <p class="decision-helper">
              Marks <span class="mono">${esc(order.order_id)}</span> as <strong>Cleared</strong> and records human reviewer approval in the audit log.
            </p>
          </div>
          <div class="decision-box">
            <button type="button" class="btn btn-coral btn-full" id="confirmFraudBtn">
              Confirm Fraud
            </button>
            <p class="decision-helper">
              Marks <span class="mono">${esc(order.order_id)}</span> as <strong>Confirmed Fraud</strong> and appends the decision to the audit trail.
            </p>
          </div>
        </section>

        <section class="accordion">
          <button
            type="button"
            class="accordion-trigger"
            id="auditAccordionBtn"
            aria-expanded="${state.ui.auditExpanded ? "true" : "false"}"
          >
            <span>&gt; Persisted Appeal &amp; Review Audit Log (${state.auditLog.length} entries)</span>
            <span>${state.ui.auditExpanded ? ICONS.chevronDown : ICONS.chevronRight}</span>
          </button>
          ${state.ui.auditExpanded
        ? `<div class="accordion-body">
                  <div class="table-scroll" style="max-height:300px;">
                    <table class="data-table">
                      <thead>
                        <tr>
                          <th>Timestamp (UTC)</th>
                          <th>Order ID</th>
                          <th>Reviewer Action</th>
                          <th>Status</th>
                          <th>Appeal / Review Note</th>
                        </tr>
                      </thead>
                      <tbody>${auditRows}</tbody>
                    </table>
                  </div>
                </div>`
        : ""
      }
        </section>

        <div class="action-bar-right">
          <button type="button" class="btn btn-primary" id="proceedNextOrderBtn">
            Proceed to Next Order / Console →
          </button>
        </div>
      </main>
    `;
  }

  function renderCustomerPortal() {
    const order = getOrderById(state.auth.customerOrderId);
    const status = order.review_status;

    let bannerCls = "notice-amber";
    let bannerTitle = "Your return is suspected / flagged for extra review";
    let bannerBody =
      "Before any decision is finalized, please review the reason below and submit an appeal with supporting details for our review team.";

    if (status === "Appeal Submitted") {
      bannerCls = "notice-blue";
      bannerTitle = "Your return appeal has been submitted";
      bannerBody = "Our specialist team has received your explanation and added it to the review queue.";
    } else if (status === "Confirmed Fraud") {
      bannerCls = "notice-coral";
      bannerTitle = "Return remains flagged after review (Confirmed Fraud)";
      bannerBody = "If you have additional receipt or shipping proof, you may submit an updated appeal below.";
    } else if (status === "Cleared") {
      bannerCls = "notice-emerald";
      bannerTitle = "Your return is cleared";
      bannerBody = "No extra review or action is required.";
    }

    const myHistory = state.auditLog.filter((e) => e.order_id === order.order_id);

    return `
      <main class="main-container">
        <div class="detail-header">
          <div class="detail-title-group">
            <h1>Return Status:</h1>
            <span class="order-id-pill">${esc(order.order_id)}</span>
            ${statusPillHtml(status)}
          </div>
        </div>

        <div class="notice-banner ${bannerCls}">
          <div style="font-weight:700; font-size:1.05rem; margin-bottom:0.25rem;">${esc(bannerTitle)}</div>
          <div style="font-size:0.9rem; opacity:0.92;">${esc(bannerBody)}</div>
        </div>

        <section class="metric-strip-5" style="grid-template-columns:repeat(4, minmax(0, 1fr));">
          <div class="strip-card">
            <div class="strip-label">Order ID</div>
            <div class="strip-value mono">${esc(order.order_id)}</div>
          </div>
          <div class="strip-card">
            <div class="strip-label">Order Value</div>
            <div class="strip-value tabular">$${order.order_value.toFixed(2)}</div>
          </div>
          <div class="strip-card">
            <div class="strip-label">Payment Method</div>
            <div class="strip-value mono">${esc(order.payment_type.toUpperCase())}</div>
          </div>
          <div class="strip-card">
            <div class="strip-label">Current Status</div>
            <div class="strip-value">${esc(status)}</div>
          </div>
        </section>

        <section class="reason-callout">
          <div>
            <div class="reason-title">Why This Return Was Flagged:</div>
            <p class="reason-body">${esc(order.agent_reason)}</p>
          </div>
          <button
            type="button"
            class="speaker-btn ${state.ui.speaking ? "speaking" : ""}"
            id="speakReasonBtn"
          >
            ${ICONS.speaker}
            <span>${state.ui.speaking ? "Speaking..." : "Read Aloud"}</span>
          </button>
        </section>

        <section class="surface-card">
          <h2 style="margin:0 0 0.3rem; font-size:1.12rem;">Appeal Return</h2>
          <p style="margin:0 0 1rem; font-size:0.86rem; color:#94a3b8;">
            Submit your reason and supporting details below to update your status in the review queue immediately.
          </p>

          <form id="customerAppealForm">
            <div class="field-group">
              <label class="field-label" for="customerAppealReason">Appeal Reason</label>
              <select id="customerAppealReason" class="select">
                <option value="Valid receipt / proof of purchase available">Valid receipt / proof of purchase available</option>
                <option value="Holiday or seasonal return policy applies">Holiday or seasonal return policy applies</option>
                <option value="Item arrived damaged or defective">Item arrived damaged or defective</option>
                <option value="Other supporting explanation">Other supporting explanation</option>
              </select>
            </div>
            <div class="field-group">
              <label class="field-label" for="customerAppealNote">Supporting Note</label>
              <textarea
                id="customerAppealNote"
                class="textarea"
                rows="3"
                placeholder="Share receipt details, tracking number, or context..."
              >${esc(order.appeal_note || "")}</textarea>
            </div>
            <button type="submit" class="btn btn-customer">Submit Appeal Return</button>
          </form>
        </section>

        ${myHistory.length
        ? `<section class="surface-card" style="margin-top:1rem;">
                <h3 style="margin:0 0 0.7rem; font-size:0.98rem;">Your Return Review Updates (${myHistory.length})</h3>
                <div class="table-scroll" style="max-height:220px;">
                  <table class="data-table">
                    <thead>
                      <tr>
                        <th>Timestamp (UTC)</th>
                        <th>Action</th>
                        <th>Status</th>
                        <th>Note</th>
                      </tr>
                    </thead>
                    <tbody>
                      ${myHistory
          .map(
            (e) => `<tr>
                            <td class="mono">${esc(e.timestamp_utc)}</td>
                            <td>${esc(e.action)}</td>
                            <td>${statusPillHtml(e.review_status)}</td>
                            <td style="white-space:normal;">${esc(e.appeal_note || "—")}</td>
                          </tr>`
          )
          .join("")}
                    </tbody>
                  </table>
                </div>
              </section>`
        : ""
      }
      </main>
    `;
  }

  function bindEvents() {
    const logoutBtn = document.getElementById("logoutBtn");
    if (logoutBtn) logoutBtn.addEventListener("click", logout);

    const resetDemoBtn = document.getElementById("resetDemoBtn");
    if (resetDemoBtn) resetDemoBtn.addEventListener("click", resetDemo);

    const brandHomeBtn = document.getElementById("brandHomeBtn");
    if (brandHomeBtn && state.auth.role === "authority") {
      brandHomeBtn.addEventListener("click", () => navigateAuthority("overview"));
    }

    document.querySelectorAll("[data-nav]").forEach((btn) => {
      btn.addEventListener("click", () => navigateAuthority(btn.getAttribute("data-nav")));
    });

    // Login screen events
    const roleCustomerBtn = document.getElementById("roleCustomerBtn");
    const roleAuthorityBtn = document.getElementById("roleAuthorityBtn");
    if (roleCustomerBtn && roleAuthorityBtn) {
      roleCustomerBtn.addEventListener("click", () => {
        state.loginForm.role = "customer";
        state.loginForm.error = "";
        render();
      });
      roleAuthorityBtn.addEventListener("click", () => {
        state.loginForm.role = "authority";
        state.loginForm.error = "";
        render();
      });
    }

    const loginIdent = document.getElementById("loginIdentifier");
    const loginPwd = document.getElementById("loginPassword");
    if (loginIdent) {
      loginIdent.addEventListener("input", (e) => {
        if (state.loginForm.role === "customer") state.loginForm.customerId = e.target.value;
        else state.loginForm.authorityId = e.target.value;
      });
    }
    if (loginPwd) {
      loginPwd.addEventListener("input", (e) => {
        if (state.loginForm.role === "customer") state.loginForm.customerPwd = e.target.value;
        else state.loginForm.authorityPwd = e.target.value;
      });
    }

    const togglePwdBtn = document.getElementById("togglePwdBtn");
    if (togglePwdBtn) {
      togglePwdBtn.addEventListener("click", () => {
        state.loginForm.showPassword = !state.loginForm.showPassword;
        render();
      });
    }

    const forgotPwdBtn = document.getElementById("forgotPwdBtn");
    if (forgotPwdBtn) {
      forgotPwdBtn.addEventListener("click", () => {
        state.loginForm.showForgot = !state.loginForm.showForgot;
        render();
      });
    }

    const rememberMeCheck = document.getElementById("rememberMeCheck");
    if (rememberMeCheck) {
      rememberMeCheck.addEventListener("change", (e) => {
        state.auth.rememberMe = e.target.checked;
      });
    }

    const loginForm = document.getElementById("loginForm");
    if (loginForm) {
      loginForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const role = state.loginForm.role;
        const identVal = document.getElementById("loginIdentifier").value;
        const pwdVal = document.getElementById("loginPassword").value;
        const remVal = document.getElementById("rememberMeCheck").checked;
        handleLoginSubmit(role, identVal, pwdVal, remVal);
      });
    }

    // Page 1
    const proceedToConsoleBtn = document.getElementById("proceedToConsoleBtn");
    if (proceedToConsoleBtn) {
      proceedToConsoleBtn.addEventListener("click", () => navigateAuthority("console"));
    }

    // Page 2
    document.querySelectorAll("[data-console-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.ui.consoleTab = btn.getAttribute("data-console-tab");
        persistState();
        render();
      });
    });

    const backToOverviewBtn = document.getElementById("backToOverviewBtn");
    if (backToOverviewBtn) {
      backToOverviewBtn.addEventListener("click", () => navigateAuthority("overview"));
    }

    const filterGroupSelect = document.getElementById("filterGroupSelect");
    if (filterGroupSelect) {
      filterGroupSelect.addEventListener("change", (e) => {
        state.ui.filterGroup = e.target.value;
        persistState();
        render();
      });
    }

    const filterStatusSelect = document.getElementById("filterStatusSelect");
    if (filterStatusSelect) {
      filterStatusSelect.addEventListener("change", (e) => {
        state.ui.filterStatus = e.target.value;
        persistState();
        render();
      });
    }

    const searchOrderInput = document.getElementById("searchOrderInput");
    if (searchOrderInput) {
      searchOrderInput.addEventListener("input", (e) => {
        const pos = e.target.selectionStart;
        state.ui.searchQuery = e.target.value;
        persistState();
        render();
        const nextInput = document.getElementById("searchOrderInput");
        if (nextInput) {
          nextInput.focus();
          if (typeof pos === "number") nextInput.setSelectionRange(pos, pos);
        }
      });
    }

    document.querySelectorAll("[data-order-row]").forEach((tr) => {
      tr.addEventListener("click", () => {
        state.ui.selectedOrderId = tr.getAttribute("data-order-row");
        persistState();
        render();
      });
    });

    const inspectOrderSelect = document.getElementById("inspectOrderSelect");
    if (inspectOrderSelect) {
      inspectOrderSelect.addEventListener("change", (e) => {
        state.ui.selectedOrderId = e.target.value;
        persistState();
        render();
      });
    }

    const inspectOrderBtn = document.getElementById("inspectOrderBtn");
    if (inspectOrderBtn) {
      inspectOrderBtn.addEventListener("click", () => {
        const sel = document.getElementById("inspectOrderSelect");
        const oid = sel ? sel.value : state.ui.selectedOrderId;
        navigateAuthority("detail", oid);
      });
    }

    // Page 3
    const backToOrdersBtn = document.getElementById("backToOrdersBtn");
    if (backToOrdersBtn) {
      backToOrdersBtn.addEventListener("click", () => navigateAuthority("console"));
    }

    const speakReasonBtn = document.getElementById("speakReasonBtn");
    if (speakReasonBtn) {
      speakReasonBtn.addEventListener("click", () => {
        const oid = state.auth.role === "customer" ? state.auth.customerOrderId : state.ui.selectedOrderId;
        const ord = getOrderById(oid);
        toggleSpeak(ord.agent_reason);
      });
    }

    const submitAppealBtn = document.getElementById("submitAppealBtn");
    if (submitAppealBtn) {
      submitAppealBtn.addEventListener("click", () => {
        const noteEl = document.getElementById("appealNoteInput");
        const note = noteEl ? noteEl.value.trim() : "";
        const oid = state.ui.selectedOrderId;
        recordOrderUpdate({
          orderId: oid,
          newStatus: "Appeal Submitted",
          appealSubmitted: true,
          appealNote: note || "Customer submitted appeal for human review",
          actionLabel: "Submit Appeal",
          actor: `authority:${state.auth.user}`,
        });
        render();
        showToast(`Appeal recorded for ${oid}.`);
      });
    }

    const proceedToDecisionBtn = document.getElementById("proceedToDecisionBtn");
    if (proceedToDecisionBtn) {
      proceedToDecisionBtn.addEventListener("click", () => {
        const noteEl = document.getElementById("appealNoteInput");
        if (noteEl) {
          const idx = state.orders.findIndex((o) => o.order_id === state.ui.selectedOrderId);
          if (idx !== -1) state.orders[idx].appeal_note = noteEl.value;
        }
        navigateAuthority("decision", state.ui.selectedOrderId);
      });
    }

    // Page 4
    const backToDetailBtn = document.getElementById("backToDetailBtn");
    if (backToDetailBtn) {
      backToDetailBtn.addEventListener("click", () => navigateAuthority("detail", state.ui.selectedOrderId));
    }

    const approveClearBtn = document.getElementById("approveClearBtn");
    if (approveClearBtn) {
      approveClearBtn.addEventListener("click", () => {
        const ord = getOrderById(state.ui.selectedOrderId);
        recordOrderUpdate({
          orderId: ord.order_id,
          newStatus: "Cleared",
          appealSubmitted: ord.appeal_submitted,
          appealNote: ord.appeal_note || "Approved & cleared by human reviewer",
          actionLabel: "Approve / Clear Order",
          actor: `authority:${state.auth.user}`,
        });
        render();
        showToast(`Order ${ord.order_id} approved & cleared.`);
      });
    }

    const confirmFraudBtn = document.getElementById("confirmFraudBtn");
    if (confirmFraudBtn) {
      confirmFraudBtn.addEventListener("click", () => {
        const ord = getOrderById(state.ui.selectedOrderId);
        recordOrderUpdate({
          orderId: ord.order_id,
          newStatus: "Confirmed Fraud",
          appealSubmitted: ord.appeal_submitted,
          appealNote: ord.appeal_note || "Confirmed fraudulent after manual review",
          actionLabel: "Confirm Fraud",
          actor: `authority:${state.auth.user}`,
        });
        render();
        showToast(`Order ${ord.order_id} marked Confirmed Fraud.`);
      });
    }

    const auditAccordionBtn = document.getElementById("auditAccordionBtn");
    if (auditAccordionBtn) {
      auditAccordionBtn.addEventListener("click", () => {
        state.ui.auditExpanded = !state.ui.auditExpanded;
        persistState();
        render();
      });
    }

    const proceedNextOrderBtn = document.getElementById("proceedNextOrderBtn");
    if (proceedNextOrderBtn) {
      proceedNextOrderBtn.addEventListener("click", () => navigateAuthority("console"));
    }

    // Customer Portal Appeal Form
    const customerAppealForm = document.getElementById("customerAppealForm");
    if (customerAppealForm) {
      customerAppealForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const reason = document.getElementById("customerAppealReason").value;
        const details = document.getElementById("customerAppealNote").value.trim();
        const combined = details ? `${reason}: ${details}` : reason;
        const oid = state.auth.customerOrderId;
        recordOrderUpdate({
          orderId: oid,
          newStatus: "Appeal Submitted",
          appealSubmitted: true,
          appealNote: combined,
          actionLabel: "Customer Appeal Return",
          actor: `customer:${oid}`,
        });
        render();
        showToast(`Appeal submitted for ${oid}.`);
      });
    }
  }

  function render() {
    const root = document.getElementById("app");
    if (!root) return;

    let body = "";
    if (!state.auth.role) {
      body = renderLoginScreen();
    } else if (state.auth.role === "customer") {
      body = renderTopbar() + renderCustomerPortal();
    } else {
      let pageHtml = "";
      if (state.ui.page === "overview") pageHtml = renderPage1Overview();
      else if (state.ui.page === "console") pageHtml = renderPage2Console();
      else if (state.ui.page === "detail") pageHtml = renderPage3Detail();
      else if (state.ui.page === "decision") pageHtml = renderPage4Decision();
      body = renderTopbar() + pageHtml;
    }

    root.innerHTML = body;
    bindEvents();
  }

  window.addEventListener("hashchange", () => {
    applyHashRoute();
    render();
  });

  applyHashRoute();
  syncHashFromState();
  render();
})();
