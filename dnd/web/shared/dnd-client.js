/* Shared client library for LUMEN D&D 5e SRD 5.2.1 Single-Player & DM Studio */

(() => {
  const STORAGE_KEY = 'lumen_dnd521_campaigns_v1';
  const DM_SETTINGS_KEY = 'lumen_dnd521_dm_settings_v1';
  const DEFAULT_DM_SETTINGS = {
    tone: 'myst_mystery',
    strictness: 'strict_srd',
    narration_length: 'balanced',
    companion_chatter: 'active',
    show_telemetry: false,
    use_gemma4: true,
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const modOf = (score) => Math.floor((Number(score || 10) - 10) / 2);
  const fmtMod = (m) => (m >= 0 ? `+${m}` : `${m}`);
  const pbOf = (lvl) => 2 + Math.floor((Math.max(1, Number(lvl) || 1) - 1) / 4);
  const uid = (prefix = 'id') => `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;

  function rollSingleDie(sides) {
    return Math.floor(Math.random() * sides) + 1;
  }

  function roll4d6DropLowest() {
    const dice = [rollSingleDie(6), rollSingleDie(6), rollSingleDie(6), rollSingleDie(6)];
    const minVal = Math.min(...dice);
    const dropIdx = dice.indexOf(minVal);
    const total = dice.reduce((acc, v, idx) => acc + (idx === dropIdx ? 0 : v), 0);
    return { dice, dropIdx, minVal, total };
  }

  function readStore() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed.campaigns === 'object') {
          return parsed;
        }
      }
    } catch (err) {
      console.warn('Could not read campaign store:', err);
    }
    return { activeCampaignId: null, campaigns: {} };
  }

  function writeStore(store, markDirty = true) {
    const active = store?.campaigns?.[store?.activeCampaignId];
    if (markDirty && active && active.activeSaveId) {
      active.dirtySinceSave = true;
    }
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(store));
    } catch (err) {
      console.warn('Could not write campaign store:', err);
    }
    return store;
  }

  function getActiveCampaign() {
    const st = readStore();
    return st.campaigns[st.activeCampaignId] || Object.values(st.campaigns)[0] || null;
  }

  function setActiveCampaign(campaign, markDirty = true) {
    const st = readStore();
    if (!campaign || !campaign.id) return st;
    st.campaigns[campaign.id] = campaign;
    st.activeCampaignId = campaign.id;
    return writeStore(st, markDirty);
  }

  function clearCampaignStore() {
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch (err) {
      console.warn('Could not clear campaign store:', err);
    }
    return { activeCampaignId: null, campaigns: {} };
  }

  function getActiveHero(camp) {
    if (!camp || !Array.isArray(camp.party) || !camp.party.length) return null;
    return camp.party.find((h) => h.id === camp.activeHeroId) || camp.party[0];
  }

  function getDmSettings() {
    try {
      const raw = localStorage.getItem(DM_SETTINGS_KEY);
      if (raw) {
        return { ...DEFAULT_DM_SETTINGS, ...JSON.parse(raw) };
      }
    } catch (_) {}
    return { ...DEFAULT_DM_SETTINGS };
  }

  function saveDmSettings(nextSettings) {
    const merged = { ...DEFAULT_DM_SETTINGS, ...(nextSettings || {}) };
    try {
      localStorage.setItem(DM_SETTINGS_KEY, JSON.stringify(merged));
    } catch (_) {}
    return merged;
  }

  function renderSrdMarkdown(md) {
    let safe = esc(md || '');
    safe = safe.replace(/&lt;(\/?(?:table|thead|tbody|tr|th|td|strong|em|br|hr)(?:\s+colspan=&quot;\d+&quot;)?)&gt;/gi, (_, tag) => {
      return `<${tag.replace(/&quot;/g, '"')}>`;
    });
    safe = safe.replace(/^####\s+(.+)$/gm, '<h4>$1</h4>')
      .replace(/^###\s+(.+)$/gm, '<h3>$1</h3>')
      .replace(/^##\s+(.+)$/gm, '<h2>$1</h2>')
      .replace(/^#\s+(.+)$/gm, '<h2>$1</h2>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/_([^_]+)_/g, '<em>$1</em>')
      .replace(/^[-•]\s+(.+)$/gm, '<li>$1</li>')
      .replace(/\n\n+/g, '</p><p>');
    return `<p>${safe}</p>`;
  }

  // Light-dismiss coordinate fallback for browsers without dialog.closedBy (modern-web-guidance: light-dismiss-a-dialog)
  function bindDialogLightDismiss(root = document) {
    if ('closedBy' in HTMLDialogElement.prototype) return;
    for (const dialog of root.querySelectorAll('dialog[closedby="any"]')) {
      if (dialog.dataset.lightDismissBound) continue;
      dialog.dataset.lightDismissBound = '1';
      dialog.addEventListener('click', (event) => {
        if (event.target !== dialog) return;
        const rect = dialog.getBoundingClientRect();
        const inside = rect.top <= event.clientY && event.clientY <= rect.top + rect.height &&
                       rect.left <= event.clientX && event.clientX <= rect.left + rect.width;
        if (!inside) dialog.close();
      });
    }
  }

  // Accessible horizontal tablist (modern-web-guidance: tabs)
  function setupTablist(tablistEl) {
    if (!tablistEl) return;
    const tabs = Array.from(tablistEl.querySelectorAll('[role="tab"]'));
    function activate(tab) {
      for (const t of tabs) {
        const selected = t === tab;
        t.setAttribute('aria-selected', String(selected));
        const panel = $(t.dataset.panel);
        if (panel) panel.hidden = !selected;
      }
      tab.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    }
    for (const t of tabs) {
      t.addEventListener('click', () => activate(t));
      t.addEventListener('keydown', (e) => {
        const idx = tabs.indexOf(t);
        if (e.key === 'ArrowRight') {
          e.preventDefault();
          const next = tabs[(idx + 1) % tabs.length];
          next.focus();
          activate(next);
        } else if (e.key === 'ArrowLeft') {
          e.preventDefault();
          const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
          prev.focus();
          activate(prev);
        }
      });
    }
    return { activate };
  }

  // Post-interaction accessible validation & parent group styling (modern-web-guidance: validate-input-after-interaction & style-parent-with-has)
  function initAccessibleValidation(root = document) {
    let announcer = $('validationLiveAnnouncer');
    if (!announcer) {
      announcer = document.createElement('div');
      announcer.id = 'validationLiveAnnouncer';
      announcer.setAttribute('aria-live', 'polite');
      announcer.className = 'visually-hidden';
      document.body.append(announcer);
    }

    let announceTimer = null;
    let announcedField = null;
    const flagged = new WeakSet();
    const announced = new WeakSet();
    const dirtyState = new WeakMap();
    const supportsUserInvalid = typeof CSS !== 'undefined' && CSS.supports && CSS.supports('selector(:user-invalid)');
    const supportsHas = typeof CSS !== 'undefined' && CSS.supports && CSS.supports('selector(:has(a))');

    const linkError = (el, shown) => {
      const errorId = el.dataset.error;
      if (!errorId) return;
      const ids = (el.getAttribute('aria-describedby') || '').split(/\s+/).filter((id) => id && id !== errorId);
      if (shown) ids.push(errorId);
      if (ids.length) el.setAttribute('aria-describedby', ids.join(' '));
      else el.removeAttribute('aria-describedby');
    };

    const announceError = (el) => {
      const errNode = el.dataset.error ? $(el.dataset.error) : null;
      if (!errNode) return;
      const lbl = el.labels?.[0]?.textContent?.trim() || '';
      clearTimeout(announceTimer);
      announcer.textContent = '';
      announcedField = el;
      announceTimer = setTimeout(() => {
        announcer.textContent = (lbl ? `${lbl}: ` : '') + errNode.textContent.replace(/\s+/g, ' ').trim();
      }, 500);
    };

    const syncParentGroup = (el) => {
      if (supportsHas) return;
      const group = el.closest('.field-group');
      if (!group) return;
      const hasErr = group.querySelector(':is(:user-invalid, .user-invalid-fallback)');
      group.classList.toggle('has-error-fallback', Boolean(hasErr));
    };

    const syncAria = (el, allowAnnounce = false) => {
      if (!el?.matches?.('input, select, textarea')) return;
      let isInvalid = false;
      if (supportsUserInvalid) {
        isInvalid = el.matches(':user-invalid');
      } else {
        const st = dirtyState.get(el);
        isInvalid = Boolean(st?.hasBlurred && !el.validity.valid);
        el.classList.toggle('user-invalid-fallback', isInvalid);
        el.classList.toggle('user-valid-fallback', Boolean(st?.hasBlurred && el.validity.valid));
      }

      if (isInvalid) {
        if (allowAnnounce && !announced.has(el)) {
          announceError(el);
          announced.add(el);
        }
        el.setAttribute('aria-invalid', 'true');
        linkError(el, true);
        flagged.add(el);
      } else if (flagged.has(el) || el.getAttribute('aria-invalid') !== 'true') {
        el.setAttribute('aria-invalid', 'false');
        linkError(el, false);
        flagged.delete(el);
        announced.delete(el);
        if (announcedField === el) {
          clearTimeout(announceTimer);
          announcer.textContent = '';
        }
      }
      syncParentGroup(el);
    };

    root.querySelectorAll('input, select, textarea').forEach((el) => {
      if (!el.hasAttribute('aria-invalid')) el.setAttribute('aria-invalid', 'false');
    });

    root.addEventListener('blur', (e) => {
      const el = e.target;
      if (!el?.matches?.('input, select, textarea')) return;
      const st = dirtyState.get(el) || { hasInteracted: false, hasBlurred: false };
      st.hasBlurred = true;
      dirtyState.set(el, st);
      if (st.hasInteracted || !supportsUserInvalid) syncAria(el, true);
    }, true);

    root.addEventListener('input', (e) => {
      const el = e.target;
      if (!el?.matches?.('input, select, textarea')) return;
      const st = dirtyState.get(el) || { hasInteracted: false, hasBlurred: false };
      st.hasInteracted = true;
      dirtyState.set(el, st);
      if (el.hasAttribute('aria-invalid')) syncAria(el, false);
    });

    root.addEventListener('change', (e) => {
      const el = e.target;
      if (!el?.matches?.('input, select, textarea')) return;
      const st = dirtyState.get(el) || { hasInteracted: true, hasBlurred: true };
      st.hasInteracted = true;
      st.hasBlurred = true;
      dirtyState.set(el, st);
      syncAria(el, true);
    }, true);

    root.addEventListener('invalid', (e) => {
      const el = e.target;
      const st = { hasInteracted: true, hasBlurred: true };
      dirtyState.set(el, st);
      announced.add(el);
      syncAria(el, false);
    }, true);
  }

  // Toast Notifications (modern-web-guidance: persistent-toast-notifications)
  let pendingToastAfterModal = null;

  function ensureToastContainer() {
    let region = $('toastRegion');
    if (!region) {
      region = document.createElement('div');
      region.id = 'toastRegion';
      region.setAttribute('role', 'region');
      region.setAttribute('aria-label', 'Notifications');
      region.className = 'dnd-toast-stack';
      document.body.appendChild(region);
    }
    if (!$('srNotificationLive')) {
      const label = document.createElement('p');
      label.className = 'visually-hidden';
      label.textContent = 'Screen reader announcements';
      const live = document.createElement('div');
      live.id = 'srNotificationLive';
      live.className = 'visually-hidden';
      live.setAttribute('aria-live', 'polite');
      document.body.appendChild(label);
      document.body.appendChild(live);
    }
    return region;
  }

  function layoutToastStack() {
    const region = $('toastRegion');
    if (!region) return;
    let bottomPx = 16;
    for (const el of region.children) {
      const isOpen = el.classList.contains(':popover-open') || (typeof el.matches === 'function' && el.matches(':popover-open'));
      if (!isOpen) continue;
      el.style.insetBlockStart = 'auto';
      el.style.insetBlockEnd = `${bottomPx}px`;
      bottomPx += el.offsetHeight + 8;
    }
  }

  function showToast(message, variant = 'success') {
    if (document.querySelector('dialog[open]')) {
      pendingToastAfterModal = { message, variant };
      return;
    }
    const region = ensureToastContainer();
    const priorFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const el = document.createElement('div');
    el.id = uid('toast');
    el.className = 'dnd-toast';
    el.dataset.variant = variant;
    el.setAttribute('popover', 'manual');

    const msgSpan = document.createElement('span');
    msgSpan.className = 'flex-1 font-mono text-xs';
    msgSpan.textContent = message;

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'shrink-0 px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 border border-slate-600 text-[11px] font-mono text-slate-200 leading-none';
    closeBtn.setAttribute('popovertarget', el.id);
    closeBtn.setAttribute('popovertargetaction', 'hide');
    closeBtn.setAttribute('aria-label', 'Close notification');
    closeBtn.textContent = '✕';

    el.appendChild(msgSpan);
    el.appendChild(closeBtn);
    region.appendChild(el);

    let hideTimer = null;
    let closed = false;
    let wasFocusedOnClose = false;

    const finishClose = () => {
      if (closed) return;
      closed = true;
      clearTimeout(hideTimer);
      if (el.isConnected) el.remove();
      layoutToastStack();
      if (wasFocusedOnClose) {
        const nextBtn = region.querySelector('.dnd-toast button');
        if (nextBtn instanceof HTMLElement) {
          nextBtn.focus();
        } else if (priorFocus && priorFocus.isConnected) {
          priorFocus.focus();
        }
      }
    };

    const hideToastEl = () => {
      if (closed) return;
      wasFocusedOnClose = wasFocusedOnClose || el.contains(document.activeElement);
      if (typeof el.hidePopover === 'function') {
        try { el.hidePopover(); } catch (_) { el.classList.remove(':popover-open'); finishClose(); }
      } else {
        el.classList.remove(':popover-open');
        finishClose();
      }
    };

    el.addEventListener('beforetoggle', (e) => {
      if (e.newState === 'closed') {
        wasFocusedOnClose = wasFocusedOnClose || el.contains(document.activeElement);
      }
    });

    el.addEventListener('toggle', (e) => {
      if (e.newState === 'open') layoutToastStack();
      else finishClose();
    });

    closeBtn.addEventListener('click', () => {
      wasFocusedOnClose = true;
      setTimeout(() => {
        if (!closed && (!Object.hasOwn(HTMLElement.prototype, 'popover') || el.classList.contains(':popover-open'))) {
          el.classList.remove(':popover-open');
          finishClose();
        }
      }, 0);
    });

    if (typeof el.showPopover === 'function') {
      try { el.showPopover(); } catch (_) { el.classList.add(':popover-open'); }
    } else {
      el.classList.add(':popover-open');
    }
    requestAnimationFrame(layoutToastStack);

    if (typeof document.ariaNotify === 'function') {
      document.ariaNotify(message);
    } else {
      const live = $('srNotificationLive');
      if (live) {
        live.textContent = '';
        requestAnimationFrame(() => { live.textContent = message; });
      }
    }

    const scheduleHide = () => {
      clearTimeout(hideTimer);
      hideTimer = setTimeout(() => {
        if (el.contains(document.activeElement)) return;
        hideToastEl();
      }, 5000);
    };

    el.addEventListener('focusout', () => {
      requestAnimationFrame(() => {
        if (el.isConnected && !el.contains(document.activeElement)) scheduleHide();
      });
    });

    scheduleHide();
  }

  window.addEventListener('resize', layoutToastStack);

  // API helpers
  async function apiJson(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
    return data;
  }

  const fetchCatalog = () => apiJson('/api/dnd/catalog');
  const fetchClassSpells = (className, level) => apiJson('/api/dnd/character/spells', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ class_name: className, level }),
  });
  const fetchLegalActions = (character, turnEconomy, environment, inCombat) => apiJson('/api/dnd/character/legal-actions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ character, turn_economy: turnEconomy, environment, in_combat: inCombat }),
  });
  const generateParty = (payload) => apiJson('/api/dnd/party/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const playGuidedTurn = (payload) => apiJson('/api/dnd/play/turn', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const searchCompendium = (category = 'all', q = '', level = '', limit = 40) => {
    const qs = new URLSearchParams({ category, q, limit: String(limit) });
    if (level !== '' && level !== null && level !== undefined) qs.set('level', String(level));
    return apiJson(`/api/dnd/search?${qs.toString()}`);
  };

  const listSaves = () => apiJson('/api/dnd/saves');
  const saveToServer = (payload) => apiJson('/api/dnd/saves', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const loadFromServer = (saveId) => apiJson(`/api/dnd/saves/${encodeURIComponent(saveId)}`);
  const deleteFromServer = (saveId) => apiJson(`/api/dnd/saves/${encodeURIComponent(saveId)}`, { method: 'DELETE' });

  function applyLoadedSaveBundle(bundle) {
    let campaign = null;
    let meta = null;
    if (bundle?.campaign && Array.isArray(bundle.campaign.party)) {
      campaign = JSON.parse(JSON.stringify(bundle.campaign));
      meta = bundle.meta || null;
    } else if (bundle && Array.isArray(bundle.party)) {
      campaign = JSON.parse(JSON.stringify(bundle));
    } else {
      throw new Error('Invalid campaign or save file JSON.');
    }
    if (!campaign.id) campaign.id = uid('camp');
    if (meta?.save_id) {
      campaign.activeSaveId = meta.save_id;
      campaign.activeSaveName = meta.slot_name || campaign.title;
      campaign.lastSavedAt = meta.saved_at || '';
      campaign.dirtySinceSave = false;
    }
    setActiveCampaign(campaign, false);
    return { campaign, meta };
  }

  // Shared Save / Load Modal component mounted across Hub, Singleplayer, and DM Studio
  function mountSaveLoadModal(options = {}) {
    const { onCampaignLoaded = null, onSaved = null, allowSave = true } = options;
    ensureToastContainer();
    if ($('sharedSaveLoadDialog')) return window.LumenDnD._saveModalApi;

    const dlg = document.createElement('dialog');
    dlg.id = 'sharedSaveLoadDialog';
    dlg.className = 'dnd-dialog';
    dlg.setAttribute('closedby', 'any');
    dlg.setAttribute('aria-labelledby', 'sharedSaveLoadTitle');
    dlg.innerHTML = `
      <div class="bg-deck-900 border border-emerald-500/40 rounded-2xl shadow-2xl overflow-hidden flex flex-col max-h-[90vh]">
        <div class="flex items-center justify-between px-5 py-3.5 bg-deck-950 border-b border-slate-800">
          <div>
            <span class="text-[10px] font-mono uppercase tracking-wider text-emerald-400 block">PERSISTENT SERVER &amp; FILE CHECKPOINTS</span>
            <h2 id="sharedSaveLoadTitle" class="font-tech font-bold text-base uppercase tracking-wider text-white">Save &amp; Load Adventure</h2>
          </div>
          <button id="sharedCloseSaveLoadBtn" type="button" class="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-mono text-slate-200">✕ Close</button>
        </div>

        <div id="sharedSaveLoadTablist" role="tablist" aria-label="Save or Load Adventure" class="dnd-tablist px-5 bg-deck-950/60">
          ${allowSave ? '<button id="sharedTabSave" role="tab" type="button" aria-selected="true" data-panel="sharedPanelSave">💾 Save Game</button>' : ''}
          <button id="sharedTabLoad" role="tab" type="button" aria-selected="${allowSave ? 'false' : 'true'}" data-panel="sharedPanelLoad">📂 Load Game</button>
        </div>

        <div id="sharedSaveInlineAlert" role="alert" hidden class="mx-5 mt-3 px-3 py-2 rounded-lg border text-xs font-mono"></div>

        <div class="p-5 overflow-y-auto space-y-4 text-xs flex-1">
          ${allowSave ? `
          <section id="sharedPanelSave" role="tabpanel" aria-labelledby="sharedTabSave" class="space-y-4">
            <div id="sharedSavePreview" class="rounded-xl bg-deck-950 border border-slate-800 p-3.5 space-y-2"></div>
            <form id="sharedSaveForm" class="space-y-3">
              <div>
                <label for="sharedSaveNameInput" class="block font-mono text-slate-300 mb-1">Save Slot Name</label>
                <input id="sharedSaveNameInput" type="text" required maxlength="100" class="w-full bg-deck-950 border border-slate-700 focus:border-emerald-400 rounded-lg px-3 py-2 text-slate-100 focus:outline-none" />
              </div>
              <div>
                <label for="sharedSaveNotesInput" class="block font-mono text-slate-400 mb-1">Checkpoint Notes (Optional)</label>
                <input id="sharedSaveNotesInput" type="text" maxlength="240" placeholder="e.g., Entering rotunda after journal clue" class="w-full bg-deck-950 border border-slate-700 focus:border-emerald-400 rounded-lg px-3 py-2 text-slate-200 focus:outline-none" />
              </div>
              <div class="flex flex-wrap items-center justify-between gap-2 pt-2">
                <button id="sharedDownloadJsonBtn" type="button" class="px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600 text-slate-200 font-mono text-[11px]">⬇ Download Save File (.json)</button>
                <div class="flex flex-wrap gap-2">
                  <button id="sharedOverwriteBtn" type="button" hidden class="px-4 py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white font-tech font-bold uppercase tracking-wider">♻ Overwrite Current Save</button>
                  <button type="submit" class="px-5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-tech font-bold uppercase tracking-wider">💾 Save as New Slot</button>
                </div>
              </div>
            </form>
          </section>` : ''}

          <section id="sharedPanelLoad" role="tabpanel" aria-labelledby="sharedTabLoad" ${allowSave ? 'hidden' : ''} class="space-y-3">
            <div class="flex flex-wrap items-center gap-2">
              <label for="sharedSaveFilterInput" class="visually-hidden">Filter saved games</label>
              <input id="sharedSaveFilterInput" type="search" placeholder="Filter saves by name, world, or notes..." class="flex-1 min-w-[180px] bg-deck-950 border border-slate-700 focus:border-cyan-400 rounded-lg px-3 py-1.5 text-xs text-slate-100 focus:outline-none" />
              <button id="sharedRefreshSavesBtn" type="button" class="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600 text-slate-200 font-mono text-[11px]">🔄 Refresh</button>
              <label class="px-3 py-1.5 rounded-lg bg-amber-500/15 hover:bg-amber-500/30 border border-amber-500/40 text-amber-200 font-mono text-[11px] cursor-pointer">
                📁 Load .json File
                <input id="sharedImportFileInput" type="file" accept=".json,application/json" class="hidden" />
              </label>
            </div>
            <div id="sharedSavedList" class="space-y-2.5 max-h-[50vh] overflow-y-auto pr-1"></div>
          </section>
        </div>
      </div>
    `;
    document.body.appendChild(dlg);
    bindDialogLightDismiss(document);
    setupTablist($('sharedSaveLoadTablist'));

    let savesCache = [];
    let pendingDel = null;

    const showInlineAlert = (msg, variant = 'info') => {
      const box = $('sharedSaveInlineAlert');
      const cls = variant === 'error'
        ? 'mx-5 mt-3 px-3 py-2 rounded-lg border border-rose-500/50 bg-rose-950/50 text-rose-200 text-xs font-mono'
        : 'mx-5 mt-3 px-3 py-2 rounded-lg border border-cyan-500/40 bg-cyan-950/40 text-cyan-200 text-xs font-mono';
      box.className = cls;
      box.textContent = msg;
      box.hidden = false;
    };

    const renderSavePreview = () => {
      if (!allowSave) return;
      const camp = getActiveCampaign();
      const box = $('sharedSavePreview');
      const ow = $('sharedOverwriteBtn');
      if (!camp) {
        box.innerHTML = '<div class="text-slate-400 font-mono">No active campaign loaded yet.</div>';
        if (ow) ow.hidden = true;
        return;
      }
      const turns = Math.max(0, (camp.turns?.length || 1) - 1);
      const chips = (camp.party || []).map((h) => `<span class="px-2 py-0.5 rounded bg-deck-900 border border-slate-700 font-mono text-[10px]">${esc(h.name)} <strong class="text-emerald-300">${h.hp}/${h.maxHp}</strong></span>`).join('');
      box.innerHTML = `
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div class="font-tech font-bold text-sm text-amber-300">${esc(camp.title)}</div>
            <div class="text-[11px] font-mono text-slate-400">Round ${camp.round || 1} • ${turns} turns logged</div>
          </div>
          <span class="font-mono text-[11px] ${camp.activeSaveId ? 'text-emerald-300' : 'text-slate-400'}">${camp.activeSaveId ? `Linked: ${esc(camp.activeSaveName || camp.activeSaveId)}` : 'Not yet saved to server'}</span>
        </div>
        <div class="flex flex-wrap gap-1.5 pt-1">${chips}</div>
      `;
      if (ow) ow.hidden = !camp.activeSaveId;
    };

    const renderList = () => {
      const box = $('sharedSavedList');
      const q = ($('sharedSaveFilterInput')?.value || '').trim().toLowerCase();
      const rows = savesCache.filter((s) => !q || `${s.slot_name} ${s.campaign_title} ${s.notes} ${s.last_action}`.toLowerCase().includes(q));
      if (!rows.length) {
        box.innerHTML = `<div class="rounded-xl bg-deck-950 border border-slate-800 p-6 text-center text-slate-400 font-mono text-xs">${
          savesCache.length ? 'No saves match your filter.' : 'No saved games found yet. Start an adventure and click Save Game!'
        }</div>`;
        return;
      }
      box.innerHTML = rows.map((s) => {
        const whenStr = s.saved_at ? new Date(s.saved_at).toLocaleString() : '';
        const confirm = pendingDel === s.save_id;
        const chips = (s.party_summary || []).map((h) => `<span class="px-1.5 py-0.5 rounded bg-slate-900 border border-slate-700 font-mono text-[10px] text-slate-300">${esc(h.name)} L${h.level} (${h.hp}/${h.maxHp})</span>`).join('');
        return `
          <article class="rounded-xl bg-deck-950 border border-slate-800 p-3.5 space-y-2">
            <div class="flex flex-wrap items-start justify-between gap-2">
              <div class="min-w-0">
                <h3 class="font-tech font-bold text-sm text-white truncate">${esc(s.slot_name)}</h3>
                <div class="text-[11px] font-mono text-slate-400">${esc(s.campaign_title)} • Round ${s.round} • ${s.turn_count} turns • ${esc(whenStr)}</div>
              </div>
              <div class="flex flex-wrap items-center gap-1.5">
                <button type="button" data-id="${esc(s.save_id)}" class="shared-resume-btn px-3 py-1 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white font-tech font-bold text-[11px] uppercase">▶ Resume</button>
                <button type="button" data-id="${esc(s.save_id)}" class="shared-del-btn px-2.5 py-1 rounded-lg ${confirm ? 'bg-rose-600 text-white' : 'bg-rose-500/15 border border-rose-500/40 text-rose-300'} font-mono text-[11px]">${confirm ? 'Confirm?' : '🗑 Delete'}</button>
              </div>
            </div>
            ${s.notes ? `<p class="text-[11px] text-amber-200 font-mono">Note: ${esc(s.notes)}</p>` : ''}
            ${chips ? `<div class="flex flex-wrap gap-1">${chips}</div>` : ''}
          </article>
        `;
      }).join('');

      for (const b of box.querySelectorAll('.shared-resume-btn')) {
        b.addEventListener('click', async () => {
          try {
            const bundle = await loadFromServer(b.dataset.id);
            const loaded = applyLoadedSaveBundle(bundle);
            dlg.close();
            if (typeof onCampaignLoaded === 'function') {
              onCampaignLoaded(loaded);
            } else {
              showToast(`Resumed "${loaded.meta?.slot_name || loaded.campaign.title}"`, 'success');
            }
          } catch (err) {
            showInlineAlert(err.message, 'error');
          }
        });
      }
      for (const b of box.querySelectorAll('.shared-del-btn')) {
        b.addEventListener('click', async () => {
          const sid = b.dataset.id;
          if (pendingDel !== sid) {
            pendingDel = sid;
            renderList();
            return;
          }
          try {
            const res = await deleteFromServer(sid);
            pendingDel = null;
            savesCache = res.saves || [];
            renderList();
            showInlineAlert(`Deleted save slot "${sid}".`, 'info');
          } catch (err) {
            showInlineAlert(err.message, 'error');
          }
        });
      }
    };

    const refreshList = async () => {
      const data = await listSaves();
      savesCache = data.saves || [];
      renderList();
      return savesCache;
    };

    const performSave = async (overwrite = false) => {
      const camp = getActiveCampaign();
      if (!camp) return;
      const slotName = $('sharedSaveNameInput')?.value.trim() || camp.activeSaveName || `${camp.title} — Round ${camp.round || 1}`;
      const notes = $('sharedSaveNotesInput')?.value.trim() || '';
      const targetId = overwrite && camp.activeSaveId ? camp.activeSaveId : null;
      try {
        const res = await saveToServer({ campaign: camp, slot_name: slotName, notes, save_id: targetId, dice_history: [] });
        camp.activeSaveId = res.save.save_id;
        camp.activeSaveName = res.save.slot_name;
        camp.lastSavedAt = res.save.saved_at;
        camp.dirtySinceSave = false;
        setActiveCampaign(camp, false);
        savesCache = res.saves || savesCache;
        if (dlg.open) dlg.close();
        showToast(`${targetId ? 'Updated' : 'Saved'} "${res.save.slot_name}" (Round ${res.save.round})`, 'success');
        if (typeof onSaved === 'function') onSaved(res.save, savesCache);
      } catch (err) {
        if (dlg.open) showInlineAlert(err.message, 'error');
        else showToast(err.message, 'error');
      }
    };

    $('sharedCloseSaveLoadBtn').addEventListener('click', () => dlg.close());
    dlg.addEventListener('close', () => {
      pendingDel = null;
      if (pendingToastAfterModal) {
        const q = pendingToastAfterModal;
        pendingToastAfterModal = null;
        showToast(q.message, q.variant);
      }
    });
    if (allowSave) {
      $('sharedSaveForm').addEventListener('submit', (e) => { e.preventDefault(); performSave(false); });
      $('sharedOverwriteBtn').addEventListener('click', () => performSave(true));
      $('sharedDownloadJsonBtn').addEventListener('click', () => {
        const camp = getActiveCampaign();
        if (!camp) return;
        const bundle = { schema_version: '1.0', meta: { slot_name: $('sharedSaveNameInput')?.value.trim() || camp.title, saved_at: new Date().toISOString() }, campaign: camp };
        const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/json' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = `${(camp.title || 'dnd_adventure').replace(/[^a-z0-9]+/gi, '_').toLowerCase()}.dndsave.json`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      });
    }
    $('sharedSaveFilterInput').addEventListener('input', renderList);
    $('sharedRefreshSavesBtn').addEventListener('click', () => refreshList().catch((e) => showInlineAlert(e.message, 'error')));
    $('sharedImportFileInput').addEventListener('change', async (e) => {
      const file = e.target.files?.[0];
      e.target.value = '';
      if (!file) return;
      try {
        const parsed = JSON.parse(await file.text());
        const loaded = applyLoadedSaveBundle(parsed);
        dlg.close();
        if (typeof onCampaignLoaded === 'function') onCampaignLoaded(loaded);
        else showToast(`Loaded "${loaded.meta?.slot_name || loaded.campaign.title}"`, 'success');
      } catch (err) {
        showInlineAlert(err.message || 'Invalid JSON file.', 'error');
      }
    });

    const api = {
      open(mode = 'load') {
        $('sharedSaveInlineAlert').hidden = true;
        pendingDel = null;
        const camp = getActiveCampaign();
        if (allowSave && camp) {
          $('sharedSaveNameInput').value = camp.activeSaveName || `${camp.title} — Round ${camp.round || 1}`;
        }
        renderSavePreview();
        refreshList().catch((e) => showInlineAlert(e.message, 'error'));
        const tab = mode === 'save' && $('sharedTabSave') ? $('sharedTabSave') : $('sharedTabLoad');
        tab.click();
        dlg.showModal();
      },
      quickSave() { return performSave(Boolean(getActiveCampaign()?.activeSaveId)); },
      refreshList,
    };
    window.LumenDnD._saveModalApi = api;
    return api;
  }

  window.LumenDnD = {
    STORAGE_KEY,
    DM_SETTINGS_KEY,
    DEFAULT_DM_SETTINGS,
    $,
    esc,
    modOf,
    fmtMod,
    pbOf,
    uid,
    rollSingleDie,
    roll4d6DropLowest,
    readStore,
    writeStore,
    getActiveCampaign,
    setActiveCampaign,
    clearCampaignStore,
    getActiveHero,
    getDmSettings,
    saveDmSettings,
    renderSrdMarkdown,
    bindDialogLightDismiss,
    setupTablist,
    initAccessibleValidation,
    showToast,
    fetchCatalog,
    fetchClassSpells,
    fetchLegalActions,
    generateParty,
    playGuidedTurn,
    searchCompendium,
    listSaves,
    saveToServer,
    loadFromServer,
    deleteFromServer,
    applyLoadedSaveBundle,
    mountSaveLoadModal,
  };
})();
