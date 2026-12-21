(() => {
  const $ = (id) => document.getElementById(id);

  const state = {
    options: null,
    metrics: null,
  };

  const els = {
    form: $('predictForm'),
    city: $('city'),
    neighborhood: $('neighborhood'),
    zone: $('zone'),
    landUse: $('land_use'),
    facing: $('facing'),
    streetWidth: $('street_width_m'),
    area: $('area_m2'),
    areaRange: $('areaRange'),
    areaRangeVal: $('areaRangeVal'),
    submitBtn: $('submitBtn'),
    resetBtn: $('resetBtn'),
    formError: $('formError'),
    resultEmpty: $('resultEmpty'),
    resultContent: $('resultContent'),
    pricePerM2: $('pricePerM2'),
    totalPrice: $('totalPrice'),
    totalNote: $('totalNote'),
    confidenceBadge: $('confidenceBadge'),
    confidenceLabel: $('confidenceLabel'),
    confidenceMeter: $('confidenceMeter'),
    confidenceNote: $('confidenceNote'),
    mCity: $('mCity'),
    mNeigh: $('mNeigh'),
    mZone: $('mZone'),
    mUse: $('mUse'),
    mFacing: $('mFacing'),
    mSize: $('mSize'),
    neighHint: $('neighHint'),
    modelPillText: $('modelPillText'),
    metricsBody: $('metricsBody'),
    statModel: $('statModel'),
    statR2: $('statR2'),
    statMae: $('statMae'),
    statN: $('statN'),
    statRows: $('statRows'),
  };

  function fmtNumber(n, decimals) {
    return Number(n).toLocaleString('fr-FR', {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
  }

  function fmtMAD(n) {
    return fmtNumber(Math.round(n), 0) + ' MAD';
  }

  function setError(msg) {
    els.formError.textContent = msg || '';
    els.formError.classList.toggle('show', Boolean(msg));
  }

  function setLoading(loading) {
    els.submitBtn.disabled = loading;
    els.submitBtn.classList.toggle('is-loading', loading);
  }

  function populateSelect(select, values, opts) {
    const { placeholder, keepValue, defaultValue } = opts || {};
    const previous = keepValue ? select.value : '';
    select.innerHTML = '';
    if (placeholder) {
      const o = document.createElement('option');
      o.value = '';
      o.textContent = placeholder;
      select.appendChild(o);
    }
    values.forEach((v) => {
      const o = document.createElement('option');
      o.value = v;
      o.textContent = v;
      select.appendChild(o);
    });
    if (previous && values.includes(previous)) {
      select.value = previous;
    } else if (defaultValue && values.includes(defaultValue)) {
      select.value = defaultValue;
    }
  }

  function syncAreaRange() {
    const val = Number(els.area.value || 0);
    const min = Number(els.areaRange.min);
    const max = Number(els.areaRange.max);
    const clamped = Math.min(Math.max(val, min), max);
    els.areaRange.value = String(clamped);
    const pct = ((clamped - min) / (max - min)) * 100;
    els.areaRange.style.setProperty('--pct', pct + '%');
    els.areaRangeVal.textContent = fmtNumber(val || clamped, 0);
  }

  function onCityChange() {
    const city = els.city.value;
    const info = state.options && state.options.cities[city];
    if (!info) {
      populateSelect(els.neighborhood, [], { placeholder: "Sélectionnez d'abord une ville" });
      els.neighborhood.disabled = true;
      els.neighHint.textContent = 'Les quartiers sont filtrés par ville.';
      return;
    }
    const names = info.neighborhoods.map((n) => n.name);
    populateSelect(els.neighborhood, names, { placeholder: 'Sélectionner un quartier' });
    els.neighborhood.disabled = false;
    const count = names.length;
    els.neighHint.textContent = count + (count > 1 ? ' quartiers disponibles pour cette ville.' : ' quartier disponible pour cette ville.');
  }

  function confidenceUI(level) {
    const map = {
      high: { label: 'Confiance élevée', pct: 88, badge: 'Confiance élevée' },
      medium: { label: 'Confiance moyenne', pct: 58, badge: 'Moyenne' },
      low: { label: 'Confiance faible', pct: 28, badge: 'Confiance faible' },
    };
    return map[level] || { label: '—', pct: 0, badge: 'En attente' };
  }

  function showResult(payload) {
    els.resultEmpty.classList.add('hidden');
    els.resultContent.classList.add('show');

    els.pricePerM2.textContent = fmtNumber(payload.price_per_m2, 0);
    els.totalPrice.textContent = fmtMAD(payload.total_price);
    els.totalNote.textContent = 'Pour ' + fmtNumber(payload.inputs.area_m2, 0) + ' m² à ' + fmtNumber(payload.price_per_m2, 0) + ' MAD/m²';

    const c = confidenceUI(payload.confidence);
    els.confidenceBadge.dataset.level = payload.confidence;
    els.confidenceBadge.textContent = c.badge;
    els.confidenceLabel.textContent = c.label;
    els.confidenceMeter.style.width = c.pct + '%';
    els.confidenceMeter.className = 'meter-fill ' + (payload.confidence === 'medium' ? 'medium' : payload.confidence === 'low' ? 'low' : '');
    els.confidenceNote.textContent = payload.confidence_note || '';

    els.mCity.textContent = payload.inputs.city;
    els.mNeigh.textContent = payload.inputs.neighborhood;
    els.mZone.textContent = payload.inputs.zone;
    els.mUse.textContent = payload.inputs.land_use;
    els.mFacing.textContent = payload.inputs.facing;
    els.mSize.textContent = fmtNumber(payload.inputs.street_width_m, 0) + ' m / ' + fmtNumber(payload.inputs.area_m2, 0) + ' m²';
  }

  function renderMetrics(metrics) {
    const best = metrics.best_model;
    const bestRow = metrics.scores.find((r) => r.Model === best);

    els.modelPillText.textContent = 'Modèle ' + best + ' prêt';
    const dot = document.querySelector('.dot');
    if (dot) dot.classList.add('ready');

    els.statModel.textContent = best === 'Random Forest' ? 'Forêt aléatoire' : best;
    els.statR2.textContent = bestRow ? Number(bestRow['R2 test']).toFixed(2) : '—';
    els.statMae.textContent = bestRow ? fmtNumber(bestRow['MAE (MAD/m2)'], 0) : '—';
    els.statN.textContent = fmtNumber(metrics.n_rows, 0);
    els.statRows.textContent = fmtNumber(metrics.n_rows, 0);

    els.metricsBody.innerHTML = '';
    metrics.scores.forEach((row) => {
      const tr = document.createElement('tr');
      const isBest = row.Model === best;
      if (isBest) tr.className = 'best-row';

      const cells = [
        row.Model === 'Random Forest' ? 'Forêt aléatoire' : row.Model,
        Number(row['R2 train']).toFixed(3),
        Number(row['R2 test']).toFixed(3),
        Number(row['R2 cross-val']).toFixed(3),
        fmtNumber(row['MAE (MAD/m2)'], 1),
        fmtNumber(row['RMSE (MAD/m2)'], 1),
      ];

      cells.forEach((val, i) => {
        const td = document.createElement('td');
        if (i === 0 && isBest) {
          td.textContent = val + ' ';
          const tag = document.createElement('span');
          tag.className = 'best-tag';
          tag.textContent = 'Meilleur';
          td.appendChild(tag);
        } else {
          td.textContent = val;
        }
        tr.appendChild(td);
      });
      els.metricsBody.appendChild(tr);
    });
  }

  // Show only the zones of the selected city (zone names start with the city name)
  els.city.addEventListener('change', () => {
    const all = (state.options && state.options.zone) || [];
    const zones = all.filter((z) => z.startsWith(els.city.value));
    populateSelect(els.zone, zones.length ? zones : all, {});
  });

  function applyOptions(options) {
    state.options = options;
    const cityNames = Object.keys(options.cities);
    populateSelect(els.city, cityNames, { placeholder: 'Sélectionner une ville' });

    populateSelect(els.zone, options.zone || [], { placeholder: null, defaultValue: 'Non défini' });
    if (options.zone && options.zone.includes('Non défini')) {
      els.zone.value = 'Non défini';
    }

    populateSelect(els.landUse, options.land_use || [], { defaultValue: 'Résidentiel' });
    populateSelect(els.facing, options.facing || [], { defaultValue: 'Nord' });

    if (options.street_width_m) {
      els.streetWidth.min = options.street_width_m.min;
      els.streetWidth.max = options.street_width_m.max;
      if (!els.streetWidth.value) els.streetWidth.value = options.street_width_m.median;
    }
    if (options.area_m2) {
      els.area.min = options.area_m2.min;
      els.area.max = options.area_m2.max;
      els.areaRange.min = Math.max(100, Math.floor(options.area_m2.min));
      els.areaRange.max = Math.min(10000, Math.ceil(options.area_m2.max));
    }
    syncAreaRange();
  }

  async function loadInitial() {
    try {
      const [optRes, metRes] = await Promise.all([
        fetch('/api/options'),
        fetch('/api/metrics'),
      ]);
      if (!optRes.ok) throw new Error('Échec du chargement des options');
      if (!metRes.ok) throw new Error('Échec du chargement des métriques');
      const options = await optRes.json();
      const metrics = await metRes.json();
      state.metrics = metrics;
      applyOptions(options);
      renderMetrics(metrics);
    } catch (err) {
      console.error(err);
      els.modelPillText.textContent = 'Impossible de charger les données du modèle';
      els.metricsBody.innerHTML = '<tr><td colspan="6" class="table-loading">Impossible de charger les métriques. Vérifiez que le serveur est bien lancé.</td></tr>';
    }
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setError('');

    const payload = {
      city: els.city.value.trim(),
      neighborhood: els.neighborhood.value.trim(),
      zone: els.zone.value.trim() || 'Non défini',
      facing: els.facing.value.trim() || 'Nord',
      land_use: els.landUse.value.trim() || 'Résidentiel',
      street_width_m: els.streetWidth.value,
      area_m2: els.area.value,
    };

    if (!payload.city) return setError('Veuillez sélectionner une ville.');
    if (!payload.neighborhood) return setError('Veuillez sélectionner un quartier.');
    const area = Number(payload.area_m2);
    const sw = Number(payload.street_width_m);
    if (!area || area <= 0) return setError('Veuillez saisir une superficie valide.');
    if (!sw || sw <= 0) return setError('Veuillez saisir une largeur de rue valide.');

    setLoading(true);
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "L'estimation a échoué.");
      showResult(data);
    } catch (err) {
      setError(err.message || "Une erreur s'est produite. Veuillez réessayer.");
    } finally {
      setLoading(false);
    }
  }

  function handleReset() {
    els.form.reset();
    setError('');
    els.neighborhood.innerHTML = '<option value="">Sélectionnez d\'abord une ville</option>';
    els.neighborhood.disabled = true;
    els.neighHint.textContent = 'Les quartiers sont filtrés par ville.';
    els.resultEmpty.classList.remove('hidden');
    els.resultContent.classList.remove('show');
    els.confidenceBadge.dataset.level = 'none';
    els.confidenceBadge.textContent = 'En attente';
    els.confidenceMeter.style.width = '0%';
    if (state.options) {
      els.zone.value = state.options.zone.includes('Non défini') ? 'Non défini' : (state.options.zone[0] || '');
      els.landUse.value = state.options.land_use.includes('Résidentiel') ? 'Résidentiel' : (state.options.land_use[0] || '');
      els.facing.value = state.options.facing.includes('Nord') ? 'Nord' : (state.options.facing[0] || '');
      els.streetWidth.value = state.options.street_width_m ? state.options.street_width_m.median : 20;
      els.area.value = 600;
    } else {
      els.streetWidth.value = 20;
      els.area.value = 600;
    }
    syncAreaRange();
  }

  els.city.addEventListener('change', onCityChange);
  els.area.addEventListener('input', syncAreaRange);
  els.areaRange.addEventListener('input', (e) => {
    els.area.value = e.target.value;
    syncAreaRange();
  });
  els.form.addEventListener('submit', handleSubmit);
  els.resetBtn.addEventListener('click', handleReset);

  syncAreaRange();
  loadInitial();
})();
