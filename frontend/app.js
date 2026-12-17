/**
 * КредитЧек — клиентская логика формы и обращения к API.
 *
 * Ответственность:
 * - сбор/валидация данных формы;
 * - отправка POST /predict;
 * - обработка состояний: загрузка, ошибка поля, ошибка сервера, результат;
 * - отображение результата (одобрено/не одобрено).
 */
(() => {
  'use strict';

  // ---------------------------
  // Конфигурация
  // ---------------------------
  // В Docker/nginx фронт и API отдаются с одного origin, поэтому используем относительный путь.
  // Для локальной разработки (frontend на :5500, backend на :8001) используем прямой адрес backend.
  const defaultApiUrl = window.location.port === '5500'
    ? 'http://localhost:8001/predict'
    : '/predict';
  const API_URL = window.CREDIT_CHECK_API_URL || defaultApiUrl;

  // Значения соответствуют data_prep.py (INCOME_TYPES / NOT_WORKING_INCOME_TYPES)
  const NOT_WORKING_INCOME_TYPES = new Set(['Pensioner', 'Unemployed']);

  // Русские подписи для отображения в сводке результата
  const INCOME_TYPE_LABELS = {
    'Working': 'Наёмный сотрудник',
    'Commercial associate': 'Сотрудник коммерческой компании',
    'State servant': 'Госслужащий',
    'Businessman': 'Предприниматель',
    'Pensioner': 'Пенсионер',
    'Unemployed': 'Безработный',
    'Student': 'Студент',
    'Maternity leave': 'В декрете',
  };

  const EDUCATION_LABELS = {
    'Lower secondary': 'Основное общее (9 классов)',
    'Secondary / secondary special': 'Среднее / среднее специальное',
    'Incomplete higher': 'Неоконченное высшее',
    'Higher education': 'Высшее',
    'Academic degree': 'Учёная степень',
  };

  const FAMILY_STATUS_LABELS = {
    'Married': 'Женат / замужем',
    'Single / not married': 'Не женат / не замужем',
    'Civil marriage': 'Гражданский брак',
    'Separated': 'Разведён(а)',
    'Widow': 'Вдова / вдовец',
  };

  // Имена полей формы (ключи API)
  const FIELD_NAMES = [
    'credit_amount',
    'monthly_payment',
    'annual_income',
    'income_type',
    'experience_years',
    'age_years',
    'education',
    'family_status',
    'children_count',
    'own_realty',
    'own_car',
  ];

  // ---------------------------
  // DOM
  // ---------------------------
  const form = document.getElementById('loanForm');
  const submitBtn = document.getElementById('submitBtn');
  const submitBtnLabel = document.getElementById('submitBtnLabel');
  const serverError = document.getElementById('serverError');
  const serverErrorText = document.getElementById('serverErrorText');
  const retryBtn = document.getElementById('retryBtn');

  const formScreen = document.getElementById('formScreen');
  const resultScreen = document.getElementById('resultScreen');
  const resultBadge = document.getElementById('resultBadge');
  const resultBadgeIcon = document.getElementById('resultBadgeIcon');
  const resultTitle = document.getElementById('resultTitle');
  const resultSubtitle = document.getElementById('resultSubtitle');

  const editBtn = document.getElementById('editBtn');
  const resetBtn = document.getElementById('resetBtn');

  const toggleCalcBtn = document.getElementById('toggleCalcBtn');
  const paymentCalc = document.getElementById('paymentCalc');
  const applyCalcBtn = document.getElementById('applyCalcBtn');
  const calcHint = document.getElementById('calcHint');

  const howItWorksLink = document.getElementById('howItWorksLink');
  const howItWorksPanel = document.getElementById('howItWorksPanel');
  const closeInfoBtn = document.getElementById('closeInfoBtn');
  const brandLink = document.getElementById('brandLink');

  const incomeTypeEl = document.getElementById('income_type');
  const experienceEl = document.getElementById('experience_years');
  const experienceHint = document.getElementById('experienceHint');

  let lastPayload = null; // для повтора при ошибке сервера

  // ---------------------------
  // Утилиты
  // ---------------------------
  function onlyDigits(value) {
    return String(value ?? '').replace(/[^\d]/g, '');
  }

  function formatMoney(value) {
    const digits = onlyDigits(value);
    if (!digits) return '';
    return digits.replace(/\B(?=(\d{3})+(?!\d))/g, ' ');
  }

  function parseMoney(value) {
    const digits = onlyDigits(value);
    if (!digits) return NaN;
    return Number(digits);
  }

  function parseNumber(value) {
    if (value === null || value === undefined) return NaN;
    const normalized = String(value).trim().replace(/\s+/g, '').replace(',', '.');
    if (!normalized) return NaN;
    const num = Number(normalized);
    return Number.isFinite(num) ? num : NaN;
  }

  function formatRubles(value) {
    const num = Number(value);
    if (!Number.isFinite(num)) return '—';
    return new Intl.NumberFormat('ru-RU').format(Math.round(num)) + ' $';
  }

  function pluralYears(n) {
    const abs = Math.abs(Number(n));
    const mod10 = abs % 10;
    const mod100 = abs % 100;
    if (mod100 >= 11 && mod100 <= 14) return 'лет';
    if (mod10 === 1) return 'год';
    if (mod10 >= 2 && mod10 <= 4) return 'года';
    return 'лет';
  }

  function pluralChildren(n) {
    const abs = Math.abs(Number(n));
    const mod10 = abs % 10;
    const mod100 = abs % 100;
    if (mod100 >= 11 && mod100 <= 14) return 'детей';
    if (mod10 === 1) return 'ребёнок';
    if (mod10 >= 2 && mod10 <= 4) return 'ребёнка';
    return 'детей';
  }

  function getRadioValue(name) {
    const checked = form.querySelector(`input[name="${name}"]:checked`);
    return checked ? checked.value : null;
  }

  function setRadioValue(name, value) {
    const input = form.querySelector(`input[name="${name}"][value="${value}"]`);
    if (input) input.checked = true;
  }

  function getFieldContainer(name) {
    return form.querySelector(`[data-field="${name}"]`);
  }

  function getErrorEl(name) {
    return document.getElementById(`error-${name}`);
  }

  function getInputEl(name) {
    return form.elements.namedItem(name);
  }
  // ---------------------------
  // Ошибки полей / сервера
  // ---------------------------
  function clearFieldError(name) {
    const container = getFieldContainer(name);
    const errorEl = getErrorEl(name);
    const input = getInputEl(name);
    if (container) container.classList.remove('has-error');
    if (errorEl) errorEl.textContent = '';
    if (input && input instanceof HTMLElement) {
      input.classList.remove('has-error');
      input.removeAttribute('aria-invalid');
    }
  }

  function clearAllErrors() {
    FIELD_NAMES.forEach(clearFieldError);
    hideServerError();
  }

  function showFieldError(name, message) {
    const container = getFieldContainer(name);
    const errorEl = getErrorEl(name);
    const input = getInputEl(name);
    if (container) container.classList.add('has-error');
    if (errorEl) errorEl.textContent = message;
    if (input && input instanceof HTMLElement) {
      input.classList.add('has-error');
      input.setAttribute('aria-invalid', 'true');
    }
  }

  function showServerError(message) {
    serverErrorText.textContent = message || 'Проверьте подключение и попробуйте ещё раз.';
    serverError.classList.add('is-visible');
  }

  function hideServerError() {
    serverError.classList.remove('is-visible');
    serverErrorText.textContent = 'Проверьте подключение и попробуйте ещё раз.';
  }

  // Простейший маппинг текстов ошибок API на поля формы
  function mapApiErrorToField(detail) {
    if (!detail || typeof detail !== 'string') return null;
    const d = detail.toLowerCase();
    if (d.includes('годовой доход')) return 'annual_income';
    if (d.includes('сумм') && d.includes('кредит')) return 'credit_amount';
    if (d.includes('ежемесяч')) return 'monthly_payment';
    if (d.includes('возраст')) return 'age_years';
    if (d.includes('стаж')) return 'experience_years';
    if (d.includes('занятост')) return 'income_type';
    if (d.includes('образован')) return 'education';
    if (d.includes('семейн')) return 'family_status';
    if (d.includes('дет')) return 'children_count';
    if (d.includes('недвиж')) return 'own_realty';
    if (d.includes('автомоб')) return 'own_car';
    return null;
  }

  // ---------------------------
  // Специфичная логика полей
  // ---------------------------
  function syncExperienceState() {
    const incomeType = incomeTypeEl.value;
    const isNotWorking = NOT_WORKING_INCOME_TYPES.has(incomeType);

    experienceEl.disabled = isNotWorking;
    if (isNotWorking) {
      experienceEl.value = '';
      clearFieldError('experience_years');
      experienceHint.textContent = 'для пенсионеров и безработных не требуется';
    } else {
      experienceHint.textContent = 'для пенсионеров не нужен';
    }
  }

  function clampChildren(value) {
    const n = Number.parseInt(String(value), 10);
    if (!Number.isFinite(n)) return 0;
    return Math.min(20, Math.max(0, n));
  }

  function setChildrenValue(value) {
    const input = document.getElementById('children_count');
    input.value = String(clampChildren(value));
  }

  function setupMoneyInput(id) {
    const input = document.getElementById(id);
    input.addEventListener('input', () => {
      const cursorToEnd = document.activeElement === input;
      input.value = formatMoney(input.value);
      if (cursorToEnd) {
        // Простая стратегия: курсор в конец (для суммы это обычно удобно).
        input.setSelectionRange(input.value.length, input.value.length);
      }
      clearFieldError(id);
    });
    input.addEventListener('blur', () => {
      input.value = formatMoney(input.value);
    });
  }

  function setupCalculator() {
    toggleCalcBtn.addEventListener('click', () => {
      const isOpen = paymentCalc.classList.toggle('is-open');
      toggleCalcBtn.setAttribute('aria-expanded', String(isOpen));
      paymentCalc.setAttribute('aria-hidden', String(!isOpen));
      toggleCalcBtn.textContent = isOpen ? 'Скрыть расчёт' : 'Рассчитать';
    });

    applyCalcBtn.addEventListener('click', () => {
      const amount = parseMoney(document.getElementById('credit_amount').value);
      const term = parseNumber(document.getElementById('calcTerm').value);
      const annualRate = parseNumber(document.getElementById('calcRate').value);

      if (!Number.isFinite(amount) || amount <= 0) {
        showFieldError('credit_amount', 'Сначала укажите сумму кредита');
        document.getElementById('credit_amount').focus();
        return;
      }
      if (!Number.isFinite(term) || term <= 0 || term > 360) {
        calcHint.textContent = 'Укажите срок от 1 до 360 месяцев';
        return;
      }
      if (!Number.isFinite(annualRate) || annualRate < 0 || annualRate > 200) {
        calcHint.textContent = 'Укажите ставку от 0 до 200%';
        return;
      }

      // Аннуитетный платёж: P * r * (1+r)^n / ((1+r)^n - 1)
      const monthlyRate = annualRate / 100 / 12;
      let payment;
      if (monthlyRate === 0) {
        payment = amount / term;
      } else {
        const pow = Math.pow(1 + monthlyRate, term);
        payment = amount * monthlyRate * pow / (pow - 1);
      }

      const rounded = Math.round(payment);
      const paymentInput = document.getElementById('monthly_payment');
      paymentInput.value = formatMoney(String(rounded));
      clearFieldError('monthly_payment');
      calcHint.textContent = `Платёж рассчитан на ${Math.round(term)} мес. под ${annualRate}% годовых`;

      // Небольшая визуальная подсветка подставленного значения
      paymentInput.focus();
    });
  }
  // ---------------------------
  // Валидация и сбор payload
  // ---------------------------
  function validate() {
    clearAllErrors();
    let firstInvalid = null;
    const payload = {};

    const amount = parseMoney(form.elements.credit_amount.value);
    if (!Number.isFinite(amount) || amount <= 0) {
      showFieldError('credit_amount', 'Укажите сумму кредита больше 0');
      firstInvalid = firstInvalid || form.elements.credit_amount;
    } else {
      payload.credit_amount = amount;
    }

    const monthly = parseMoney(form.elements.monthly_payment.value);
    if (!Number.isFinite(monthly) || monthly <= 0) {
      showFieldError('monthly_payment', 'Укажите ежемесячный платёж больше 0');
      firstInvalid = firstInvalid || form.elements.monthly_payment;
    } else {
      payload.monthly_payment = monthly;
    }

    const income = parseMoney(form.elements.annual_income.value);
    if (!Number.isFinite(income) || income <= 0) {
      showFieldError('annual_income', 'Укажите годовой доход больше 0');
      firstInvalid = firstInvalid || form.elements.annual_income;
    } else {
      payload.annual_income = income;
    }

    const incomeType = String(form.elements.income_type.value || '').trim();
    if (!incomeType) {
      showFieldError('income_type', 'Выберите тип занятости');
      firstInvalid = firstInvalid || form.elements.income_type;
    } else {
      payload.income_type = incomeType;
    }

    const age = parseNumber(form.elements.age_years.value);
    if (!Number.isFinite(age) || age < 18 || age > 100) {
      showFieldError('age_years', 'Укажите возраст от 18 до 100 лет');
      firstInvalid = firstInvalid || form.elements.age_years;
    } else {
      payload.age_years = Math.round(age);
    }

    const isNotWorking = NOT_WORKING_INCOME_TYPES.has(incomeType);
    if (isNotWorking) {
      // Для пенсионеров/безработных стаж не требуется (data_prep сам выставит NaN + флаг)
      payload.experience_years = null;
    } else {
      const experienceRaw = String(form.elements.experience_years.value ?? '').trim();
      const experience = parseNumber(experienceRaw);
      if (!experienceRaw) {
        showFieldError('experience_years', 'Укажите стаж работы в годах');
        firstInvalid = firstInvalid || form.elements.experience_years;
      } else if (!Number.isFinite(experience) || experience < 0 || experience > 80) {
        showFieldError('experience_years', 'Стаж должен быть от 0 до 80 лет');
        firstInvalid = firstInvalid || form.elements.experience_years;
      } else if (Number.isFinite(age) && experience > age - 14) {
        showFieldError('experience_years', 'Стаж не может быть больше, чем возраст минус 14 лет');
        firstInvalid = firstInvalid || form.elements.experience_years;
      } else {
        payload.experience_years = Math.round(experience);
      }
    }

    const education = String(form.elements.education.value || '').trim();
    if (!education) {
      showFieldError('education', 'Выберите образование');
      firstInvalid = firstInvalid || form.elements.education;
    } else {
      payload.education = education;
    }

    const familyStatus = String(form.elements.family_status.value || '').trim();
    if (!familyStatus) {
      showFieldError('family_status', 'Выберите семейное положение');
      firstInvalid = firstInvalid || form.elements.family_status;
    } else {
      payload.family_status = familyStatus;
    }

    const children = clampChildren(form.elements.children_count.value);
    form.elements.children_count.value = String(children);
    payload.children_count = children;

    const ownRealty = getRadioValue('own_realty');
    const ownCar = getRadioValue('own_car');
    if (!ownRealty) {
      showFieldError('own_realty', 'Выберите значение');
    } else {
      payload.own_realty = ownRealty === 'yes';
    }
    if (!ownCar) {
      showFieldError('own_car', 'Выберите значение');
    } else {
      payload.own_car = ownCar === 'yes';
    }

    return { valid: !firstInvalid, payload, firstInvalid };
  }

  // ---------------------------
  // API
  // ---------------------------
  async function requestPrediction(payload) {
    let response;
    try {
      response = await fetch(API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
    } catch (err) {
      const networkError = new Error('Не удалось связаться с сервером. Проверьте подключение и попробуйте ещё раз.');
      networkError.isNetwork = true;
      throw networkError;
    }

    let data = null;
    const contentType = response.headers.get('content-type') || '';
    if (contentType.includes('application/json')) {
      try {
        data = await response.json();
      } catch {
        data = null;
      }
    }

    if (!response.ok) {
      const detail = extractErrorDetail(data) || `Ошибка сервера (${response.status})`;
      const error = new Error(detail);
      error.status = response.status;
      error.data = data;
      throw error;
    }

    return data;
  }

  function extractErrorDetail(data) {
    if (!data) return null;
    if (typeof data.detail === 'string') return data.detail;
    if (data.detail && typeof data.detail.detail === 'string') return data.detail.detail;
    if (typeof data.message === 'string') return data.message;
    if (data.error && typeof data.error.message === 'string') return data.error.message;
    return null;
  }
  // ---------------------------
  // Отображение результата
  // ---------------------------
  function showScreen(name) {
    const isResult = name === 'result';
    formScreen.classList.toggle('is-hidden', isResult);
    resultScreen.classList.toggle('is-hidden', !isResult);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  function getDecision(data) {
    // Бэкенд возвращает decision: "approve" | "reject".
    // Также поддерживаем возможные варианты из спеки.
    const raw = String((data && data.decision) || '').toLowerCase();
    if (raw === 'approve' || raw === 'approved') return 'approve';
    if (raw === 'reject' || raw === 'declined' || raw === 'deny') return 'reject';
    return null;
  }

  function renderSummary(payload) {
    document.getElementById('sum-credit_amount').textContent = formatRubles(payload.credit_amount);
    document.getElementById('sum-monthly_payment').textContent = formatRubles(payload.monthly_payment);
    document.getElementById('sum-annual_income').textContent = formatRubles(payload.annual_income);
    document.getElementById('sum-income_type').textContent = INCOME_TYPE_LABELS[payload.income_type] || payload.income_type || '—';

    const age = Number(payload.age_years);
    const ageText = Number.isFinite(age) ? `${age} ${pluralYears(age)}` : '—';
    const isNotWorking = NOT_WORKING_INCOME_TYPES.has(payload.income_type);
    let expText = 'не требуется';
    if (!isNotWorking) {
      const exp = Number(payload.experience_years);
      expText = Number.isFinite(exp) ? `${exp} ${pluralYears(exp)}` : '—';
    }
    document.getElementById('sum-experience_age').textContent = `${expText} / ${ageText}`;

    document.getElementById('sum-education').textContent = EDUCATION_LABELS[payload.education] || payload.education || '—';
    document.getElementById('sum-family_status').textContent = FAMILY_STATUS_LABELS[payload.family_status] || payload.family_status || '—';

    const children = Number(payload.children_count) || 0;
    const childrenText = `${children} ${pluralChildren(children)}`;
    const realtyText = payload.own_realty ? 'есть недвижимость' : 'без недвижимости';
    const carText = payload.own_car ? 'есть авто' : 'без авто';
    document.getElementById('sum-extra').textContent = `${childrenText}, ${realtyText}, ${carText}`;
  }

  function renderResult(data, payload) {
    const decision = getDecision(data);
    const approved = decision === 'approve';

    resultBadge.classList.toggle('is-reject', !approved);
    resultBadgeIcon.innerHTML = approved
      ? '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M7 12.5L10.2 15.7L17.5 8.5" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg>'
      : '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M8 8L16 16M16 8L8 16" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/></svg>';

    if (approved) {
      resultTitle.textContent = 'Кредит, скорее всего, одобрят';
      resultSubtitle.textContent = 'По указанным данным модель оценивает риск как низкий. Окончательное решение принимает банк.';
      document.getElementById('resultCardNote').textContent = 'Оценка основана на данных анкеты';
    } else {
      resultTitle.textContent = 'Кредит, скорее всего, не одобрят';
      resultSubtitle.textContent = 'По указанным данным модель оценивает риск как повышенный. Попробуйте изменить параметры, например уменьшить сумму или платёж.';
      document.getElementById('resultCardNote').textContent = 'Можно изменить параметры и проверить снова';
    }

    renderSummary(payload);
    showScreen('result');
  }

  // ---------------------------
  // Состояние загрузки
  // ---------------------------
  function setLoading(isLoading) {
    submitBtn.disabled = isLoading;
    submitBtn.classList.toggle('is-loading', isLoading);
    submitBtnLabel.textContent = isLoading ? 'Считаем…' : 'Узнать решение';
  }

  // ---------------------------
  // Submit / actions
  // ---------------------------
  async function submitPrediction() {
    hideServerError();
    const { valid, payload, firstInvalid } = validate();

    if (!valid) {
      if (firstInvalid && typeof firstInvalid.focus === 'function') {
        firstInvalid.focus({ preventScroll: false });
        firstInvalid.scrollIntoView({ block: 'center', behavior: 'smooth' });
      }
      return;
    }

    lastPayload = payload;
    setLoading(true);

    try {
      const data = await requestPrediction(payload);
      const decision = getDecision(data);
      if (!decision) {
        throw new Error('Сервис вернул неожиданный ответ. Попробуйте ещё раз.');
      }
      renderResult(data, payload);
    } catch (err) {
      handleSubmitError(err);
    } finally {
      setLoading(false);
    }
  }

  function handleSubmitError(err) {
    const status = err && err.status;
    const detail = err && err.message ? err.message : 'Не удалось получить результат.';

    // Ошибки валидации (422) / бизнес-валидации (400) — показываем у поля, если можем определить.
    if (status === 400 || status === 422) {
      const fieldName = mapApiErrorToField(detail);
      if (fieldName) {
        showFieldError(fieldName, detail);
        const input = getInputEl(fieldName);
        if (input && typeof input.focus === 'function') {
          input.focus();
          input.scrollIntoView({ block: 'center', behavior: 'smooth' });
        }
        return;
      }
      showServerError(detail);
      return;
    }

    if (err && err.isNetwork) {
      showServerError('Не удалось связаться с сервером. Проверьте, запущен ли backend, и попробуйте ещё раз.');
      return;
    }

    showServerError(detail || 'Не удалось получить результат. Попробуйте ещё раз.');
  }
  function resetForm(fullReset) {
    if (fullReset) {
      form.reset();
      // Явные дефолты (на случай reset-поведения браузера)
      setChildrenValue(0);
      setRadioValue('own_realty', 'no');
      setRadioValue('own_car', 'no');
      document.getElementById('education').value = 'Higher education';
      document.getElementById('family_status').value = 'Married';
      document.getElementById('income_type').value = 'Working';
      document.getElementById('credit_amount').value = '';
      document.getElementById('monthly_payment').value = '';
      document.getElementById('annual_income').value = '';
      document.getElementById('age_years').value = '';
      document.getElementById('experience_years').value = '';
      calcHint.textContent = 'Подставим платёж в поле выше';
    }

    clearAllErrors();
    syncExperienceState();
  }

  // ---------------------------
  // Init
  // ---------------------------
  function bindEvents() {
    setupMoneyInput('credit_amount');
    setupMoneyInput('monthly_payment');
    setupMoneyInput('annual_income');
    setupCalculator();

    incomeTypeEl.addEventListener('change', () => {
      syncExperienceState();
      clearFieldError('income_type');
    });

    // Очистка ошибок при вводе
    ['age_years', 'experience_years', 'education', 'family_status'].forEach((name) => {
      const el = getInputEl(name);
      if (!el) return;
      el.addEventListener('input', () => clearFieldError(name));
      el.addEventListener('change', () => clearFieldError(name));
    });

    // Stepper детей
    document.getElementById('childrenDec').addEventListener('click', () => {
      setChildrenValue(clampChildren(form.elements.children_count.value) - 1);
      clearFieldError('children_count');
    });
    document.getElementById('childrenInc').addEventListener('click', () => {
      setChildrenValue(clampChildren(form.elements.children_count.value) + 1);
      clearFieldError('children_count');
    });
    form.elements.children_count.addEventListener('input', () => {
      const cleaned = String(form.elements.children_count.value).replace(/[^\d]/g, '');
      form.elements.children_count.value = cleaned;
      clearFieldError('children_count');
    });
    form.elements.children_count.addEventListener('blur', () => {
      setChildrenValue(form.elements.children_count.value);
    });

    // Submit
    form.addEventListener('submit', (event) => {
      event.preventDefault();
      submitPrediction();
    });

    retryBtn.addEventListener('click', () => {
      hideServerError();
      if (lastPayload) {
        submitPrediction();
      } else {
        form.requestSubmit ? form.requestSubmit() : submitPrediction();
      }
    });

    editBtn.addEventListener('click', () => {
      showScreen('form');
    });

    resetBtn.addEventListener('click', () => {
      resetForm(true);
      showScreen('form');
    });

    howItWorksLink.addEventListener('click', (event) => {
      event.preventDefault();
      howItWorksPanel.classList.toggle('is-hidden');
      if (!howItWorksPanel.classList.contains('is-hidden')) {
        howItWorksPanel.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    });

    closeInfoBtn.addEventListener('click', () => {
      howItWorksPanel.classList.add('is-hidden');
    });

    brandLink.addEventListener('click', (event) => {
      event.preventDefault();
      showScreen('form');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  }

  function init() {
    bindEvents();
    resetForm(true);
    // Значения по умолчанию как в макете
    document.getElementById('credit_amount').value = formatMoney('500000');
    document.getElementById('monthly_payment').value = formatMoney('25000');
    document.getElementById('annual_income').value = formatMoney('1800000');
    document.getElementById('age_years').value = '35';
    document.getElementById('experience_years').value = '5';
    document.getElementById('income_type').value = 'Working';
    document.getElementById('education').value = 'Higher education';
    document.getElementById('family_status').value = 'Married';
    setChildrenValue(1);
    setRadioValue('own_realty', 'no');
    setRadioValue('own_car', 'no');
    syncExperienceState();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
