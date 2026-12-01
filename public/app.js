/**
 * RetainAI - Employee Churn Prediction Frontend Controller
 * Supports dual-mode: Node.js Express Backend API or Standalone Browser Client-Side ML
 */

// Model Parameters & Weights (Z-score normalization & logistic regression weights)
const ML_PARAMS = {
  scaler: {
    age: { mean: 36.92, std: 9.13 },
    salary: { mean: 6502.93, std: 4707.95 },
    totalWorkingYears: { mean: 11.27, std: 7.78 },
    yearsAtCompany: { mean: 7.00, std: 6.12 },
    jobSatisfaction: { mean: 2.72, std: 1.10 },
    performanceRating: { mean: 3.15, std: 0.36 },
    workLifeBalance: { mean: 2.76, std: 0.70 },
    yearsSinceLastPromotion: { mean: 2.18, std: 3.22 },
    distanceFromHome: { mean: 9.19, std: 8.10 }
  },
  weights: {
    intercept: -0.68,
    age: -0.38,
    salary: -0.45,
    totalWorkingYears: -0.25,
    yearsAtCompany: -0.22,
    jobSatisfaction: -0.52,
    performanceRating: 0.12,
    workLifeBalance: -0.34,
    yearsSinceLastPromotion: 0.35,
    distanceFromHome: 0.28,
    overtime_Yes: 0.88,
    overtime_No: -0.45,
    dept_Sales: 0.22,
    dept_RD: -0.15,
    dept_HR: 0.10,
    role_SalesExecutive: 0.24,
    role_ResearchScientist: -0.12,
    role_LaboratoryTechnician: 0.31,
    role_SoftwareEngineer: 0.14,
    role_Manager: -0.48,
    role_HealthcareRepresentative: -0.28,
    role_HumanResources: 0.20
  }
};

// Initial state
let employeesDatabase = [];
let lastCalculatedPrediction = null;
let currentBatchData = [];
let isServerOnline = false;

// Chart instances
let deptChartInstance = null;
let riskDistChartInstance = null;
let overtimeChartInstance = null;

// DOM Content Loaded
document.addEventListener('DOMContentLoaded', async () => {
  initNavigation();
  initDragAndDrop();
  await checkServerStatus();
  await loadEmployees();
  renderDashboard();
});

// Tab Navigation
function initNavigation() {
  const navBtns = document.querySelectorAll('.nav-btn');
  navBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      navBtns.forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));

      btn.classList.add('active');
      const tabId = btn.getAttribute('data-tab');
      const targetPane = document.getElementById(tabId);
      if (targetPane) {
        targetPane.classList.add('active');
        if (tabId === 'dashboard-tab') {
          setTimeout(renderDashboard, 100);
        } else if (tabId === 'directory-tab') {
          renderDirectoryTable();
        }
      }
    });
  });

  // Churn Form Submit
  const form = document.getElementById('churnForm');
  if (form) {
    form.addEventListener('submit', (e) => {
      e.preventDefault();
      runSinglePrediction();
    });
  }
}

// Check Backend Server Status
async function checkServerStatus() {
  const statusBadge = document.getElementById('systemStatusBadge');
  try {
    const res = await fetch('/api/analytics', { method: 'GET' });
    if (res.ok) {
      isServerOnline = true;
      statusBadge.innerHTML = '<i class="fa-solid fa-server"></i> API Connected';
      statusBadge.className = 'badge status-badge';
    } else {
      throw new Error();
    }
  } catch (err) {
    isServerOnline = false;
    statusBadge.innerHTML = '<i class="fa-solid fa-bolt"></i> Client-Side ML Active';
    statusBadge.className = 'badge tech-badge';
  }
}

// Pure JavaScript ML Classifier
function calculateMLPrediction(emp) {
  const w = ML_PARAMS.weights;
  const s = ML_PARAMS.scaler;

  const age = Number(emp.age) || 30;
  const rawSalary = Number(emp.salary) || 45000;
  const currency = (emp.currency || 'INR').toUpperCase();
  // Scale INR to dataset baseline (e.g. 45000 INR -> 4500 model scale)
  const salary = currency === 'INR' ? (rawSalary / 10) : rawSalary;
  const currSymbol = currency === 'INR' ? '₹' : '$';

  const totalWorkingYears = Number(emp.totalWorkingYears) || 5;
  const yearsAtCompany = Number(emp.yearsAtCompany) || 2;
  const jobSatisfaction = Number(emp.jobSatisfaction) || 3;
  const performanceRating = Number(emp.performanceRating) || 3;
  const workLifeBalance = Number(emp.workLifeBalance) || 3;
  const yearsSinceLastPromotion = Number(emp.yearsSinceLastPromotion) || 1;
  const distanceFromHome = Number(emp.distanceFromHome) || 5;

  const overtime = (emp.overtime || '').trim().toLowerCase() === 'yes';
  const department = (emp.department || 'Research & Development').trim();
  const jobRole = (emp.jobRole || 'Software Engineer').trim();

  // Linear combination z
  let z = w.intercept;
  z += ((age - s.age.mean) / s.age.std) * w.age;
  z += ((salary - s.salary.mean) / s.salary.std) * w.salary;
  z += ((totalWorkingYears - s.totalWorkingYears.mean) / s.totalWorkingYears.std) * w.totalWorkingYears;
  z += ((yearsAtCompany - s.yearsAtCompany.mean) / s.yearsAtCompany.std) * w.yearsAtCompany;
  z += ((jobSatisfaction - s.jobSatisfaction.mean) / s.jobSatisfaction.std) * w.jobSatisfaction;
  z += ((performanceRating - s.performanceRating.mean) / s.performanceRating.std) * w.performanceRating;
  z += ((workLifeBalance - s.workLifeBalance.mean) / s.workLifeBalance.std) * w.workLifeBalance;
  z += ((yearsSinceLastPromotion - s.yearsSinceLastPromotion.mean) / s.yearsSinceLastPromotion.std) * w.yearsSinceLastPromotion;
  z += ((distanceFromHome - s.distanceFromHome.mean) / s.distanceFromHome.std) * w.distanceFromHome;

  z += overtime ? w.overtime_Yes : w.overtime_No;

  if (department.includes('Sales')) z += w.dept_Sales;
  else if (department.includes('Human') || department === 'HR') z += w.dept_HR;
  else z += w.dept_RD;

  if (jobRole.includes('Sales')) z += w.role_SalesExecutive;
  else if (jobRole.includes('Scientist')) z += w.role_ResearchScientist;
  else if (jobRole.includes('Technician')) z += w.role_LaboratoryTechnician;
  else if (jobRole.includes('Manager') || jobRole.includes('Lead')) z += w.role_Manager;
  else if (jobRole.includes('Healthcare')) z += w.role_HealthcareRepresentative;
  else if (jobRole.includes('Human')) z += w.role_HumanResources;
  else z += w.role_SoftwareEngineer;

  // Interaction boost
  if (overtime && workLifeBalance <= 2 && jobSatisfaction <= 2) z += 0.75;
  if (yearsSinceLastPromotion >= 5 && performanceRating >= 3) z += 0.55;
  if (salary < 4000 && yearsAtCompany >= 4) z += 0.40;
  if (jobSatisfaction >= 4 && workLifeBalance >= 3 && !overtime) z -= 0.60;

  // Sigmoid
  const rawProb = 1 / (1 + Math.exp(-z));
  const churnProbability = Math.min(Math.max(rawProb, 0.04), 0.96);
  const churnPercentage = parseFloat((churnProbability * 100).toFixed(1));

  let riskLevel = 'Low';
  let predictionLabel = 'Low Risk (Likely to Stay)';
  let riskBadgeClass = 'risk-success';

  if (churnProbability >= 0.65) {
    riskLevel = 'High';
    predictionLabel = 'High Risk of Leaving (Churn)';
    riskBadgeClass = 'risk-danger';
  } else if (churnProbability >= 0.40) {
    riskLevel = 'Moderate';
    predictionLabel = 'Moderate Risk (Monitor Closely)';
    riskBadgeClass = 'risk-warning';
  }

  // Contributing factors
  const factors = [];
  if (overtime) {
    factors.push({ factor: 'Frequent Overtime', impact: 'Increases Churn', type: 'negative', weight: '+26%' });
  } else {
    factors.push({ factor: 'Standard Hours (No Overtime)', impact: 'Supports Retention', type: 'positive', weight: '-14%' });
  }

  if (jobSatisfaction <= 2) {
    factors.push({ factor: `Low Job Satisfaction (${jobSatisfaction}/4)`, impact: 'Severe Turnover Risk', type: 'negative', weight: '+22%' });
  } else if (jobSatisfaction >= 4) {
    factors.push({ factor: 'High Job Satisfaction (4/4)', impact: 'Strong Retention Driver', type: 'positive', weight: '-18%' });
  }

  if (salary < 4500) {
    factors.push({ factor: `Below Median Salary (${currSymbol}${rawSalary.toLocaleString()})`, impact: 'Compensation Concern', type: 'negative', weight: '+19%' });
  } else if (salary > 8500) {
    factors.push({ factor: `Competitive Compensation (${currSymbol}${rawSalary.toLocaleString()})`, impact: 'High Switching Cost', type: 'positive', weight: '-16%' });
  }

  if (yearsSinceLastPromotion >= 3) {
    factors.push({ factor: `No Promotion in ${yearsSinceLastPromotion} Years`, impact: 'Career Stagnation', type: 'negative', weight: '+15%' });
  }

  if (workLifeBalance <= 2) {
    factors.push({ factor: 'Poor Work-Life Balance', impact: 'Burnout Indicator', type: 'negative', weight: '+16%' });
  }

  if (distanceFromHome > 15) {
    factors.push({ factor: `Long Commute (${distanceFromHome} km)`, impact: 'Commute Fatigue', type: 'negative', weight: '+10%' });
  }

  // Recommendations
  const recommendations = [];
  if (overtime && workLifeBalance <= 2) {
    recommendations.push('Immediate Workload Re-balancing: Cap weekly overtime hours and distribute tasks across team.');
  }
  if (salary < 5000) {
    recommendations.push(`Compensation Review: Benchmark salary against market level (${currSymbol}) and evaluate retention bonus.`);
  }
  if (yearsSinceLastPromotion >= 3) {
    recommendations.push('Career Pathing: Schedule immediate promotion review or assign high-impact project ownership.');
  }
  if (jobSatisfaction <= 2) {
    recommendations.push('Stay Interview: HR 1-on-1 confidential meeting to address workplace satisfaction blockers.');
  }
  if (distanceFromHome > 15) {
    recommendations.push('Hybrid Schedule: Offer 2-3 days work-from-home or commuter transit allowance.');
  }
  if (recommendations.length === 0) {
    recommendations.push('Maintain Continuous Engagement: Employee retention score is healthy. Continue regular 1-on-1 check-ins.');
  }

  return {
    employeeName: emp.employeeName || emp.name || 'Assessed Employee',
    currency,
    rawSalary,
    churnProbability,
    churnPercentage,
    riskLevel,
    predictionLabel,
    riskBadgeClass,
    contributingFactors: factors,
    recommendations
  };
}

// Single Employee Prediction
function runSinglePrediction() {
  const employeeData = getFormData();
  if (!employeeData) return;

  const result = calculateMLPrediction(employeeData);
  lastCalculatedPrediction = { ...employeeData, ...result };
  displayPredictionResult(result);
  showToast('Churn prediction calculated from your input!');
}

function updateSalaryPlaceholder() {
  const curr = document.getElementById('currency').value;
  const salInput = document.getElementById('salary');
  if (curr === 'INR') {
    salInput.placeholder = 'Enter monthly salary (e.g. 45000)';
  } else {
    salInput.placeholder = 'Enter monthly salary (e.g. 5500)';
  }
}

function handleDeptChange() {
  const select = document.getElementById('department');
  const customInput = document.getElementById('customDept');
  if (select.value === 'CUSTOM') {
    customInput.style.display = 'block';
    customInput.focus();
  } else {
    customInput.style.display = 'none';
  }
}

function handleRoleChange() {
  const select = document.getElementById('jobRole');
  const customInput = document.getElementById('customRole');
  if (select.value === 'CUSTOM') {
    customInput.style.display = 'block';
    customInput.focus();
  } else {
    customInput.style.display = 'none';
  }
}

function resetForm() {
  document.getElementById('churnForm').reset();
  document.getElementById('customDept').style.display = 'none';
  document.getElementById('customRole').style.display = 'none';
  document.getElementById('currency').value = 'INR';
  updateSalaryPlaceholder();
  
  document.getElementById('resultPlaceholder').style.display = 'flex';
  document.getElementById('resultDetails').style.display = 'none';
  lastCalculatedPrediction = null;
  showToast('Form cleared. Ready for your fresh data input!');
}

function getFormData() {
  const empName = document.getElementById('empName').value.trim();
  const ageVal = document.getElementById('age').value;
  const salVal = document.getElementById('salary').value;
  const deptSelect = document.getElementById('department').value;
  const roleSelect = document.getElementById('jobRole').value;
  const totalExpVal = document.getElementById('totalExp').value;
  const yearsCompanyVal = document.getElementById('yearsCompany').value;
  const overtimeVal = document.getElementById('overtime').value;
  const jobSatVal = document.getElementById('jobSatisfaction').value;
  const perfVal = document.getElementById('performanceRating').value;
  const wlbVal = document.getElementById('workLifeBalance').value;
  const promoVal = document.getElementById('yearsLastPromotion').value;
  const distVal = document.getElementById('distanceHome').value;

  if (!empName || !ageVal || !salVal || !deptSelect || !roleSelect || !totalExpVal || !yearsCompanyVal || !overtimeVal || !jobSatVal || !perfVal || !wlbVal || !promoVal || !distVal) {
    alert('Please fill out all required fields marked with * before predicting.');
    return null;
  }

  const department = deptSelect === 'CUSTOM' ? (document.getElementById('customDept').value.trim() || 'General Department') : deptSelect;
  const jobRole = roleSelect === 'CUSTOM' ? (document.getElementById('customRole').value.trim() || 'Specialist') : roleSelect;

  return {
    employeeName: empName,
    employeeId: document.getElementById('empId').value.trim() || `EMP-${Math.floor(1000 + Math.random() * 9000)}`,
    age: parseInt(ageVal),
    salary: parseFloat(salVal),
    currency: document.getElementById('currency').value || 'INR',
    department: department,
    jobRole: jobRole,
    totalWorkingYears: parseInt(totalExpVal),
    yearsAtCompany: parseInt(yearsCompanyVal),
    overtime: overtimeVal,
    jobSatisfaction: parseInt(jobSatVal),
    performanceRating: parseInt(perfVal),
    workLifeBalance: parseInt(wlbVal),
    yearsSinceLastPromotion: parseInt(promoVal),
    distanceFromHome: parseInt(distVal)
  };
}

function displayPredictionResult(res) {
  document.getElementById('resultPlaceholder').style.display = 'none';
  document.getElementById('resultDetails').style.display = 'block';

  document.getElementById('resEmpName').textContent = res.employeeName;
  const badge = document.getElementById('resRiskBadge');
  badge.textContent = res.riskLevel.toUpperCase() + ' RISK';
  badge.className = `risk-badge ${res.riskBadgeClass}`;

  document.getElementById('resPercentage').textContent = `${res.churnPercentage}%`;
  document.getElementById('resStatusText').textContent = res.predictionLabel;

  // Gauge gradient
  const color = res.riskLevel === 'High' ? '#ef4444' : (res.riskLevel === 'Moderate' ? '#f59e0b' : '#10b981');
  const circle = document.getElementById('gaugeCircle');
  circle.style.background = `conic-gradient(${color} 0% ${res.churnPercentage}%, #374151 ${res.churnPercentage}% 100%)`;
  circle.style.boxShadow = `0 0 25px ${color}33`;

  // Factors List
  const factorUl = document.getElementById('resFactorsList');
  factorUl.innerHTML = res.contributingFactors.map(f => `
    <li class="factor-item ${f.type}">
      <span><strong>${f.factor}</strong> - ${f.impact}</span>
      <span class="factor-weight">${f.weight}</span>
    </li>
  `).join('');

  // Recommendations List
  const recUl = document.getElementById('resRecList');
  recUl.innerHTML = res.recommendations.map(r => `
    <li class="rec-item"><i class="fa-solid fa-arrow-right"></i> ${r}</li>
  `).join('');
}

// Preset Scenario Buttons
function loadPreset(type) {
  if (type === 'highRisk') {
    document.getElementById('empName').value = 'Karthik Raja';
    document.getElementById('empId').value = 'EMP-1021';
    document.getElementById('age').value = 27;
    document.getElementById('currency').value = 'INR';
    document.getElementById('salary').value = 32000;
    document.getElementById('department').value = 'Sales';
    document.getElementById('jobRole').value = 'Sales Executive';
    document.getElementById('totalExp').value = 3;
    document.getElementById('yearsCompany').value = 1;
    document.getElementById('overtime').value = 'Yes';
    document.getElementById('jobSatisfaction').value = '1';
    document.getElementById('performanceRating').value = '3';
    document.getElementById('workLifeBalance').value = '1';
    document.getElementById('yearsLastPromotion').value = 1;
    document.getElementById('distanceHome').value = 25;
  } else if (type === 'loyal') {
    document.getElementById('empName').value = 'Ananya Sharma';
    document.getElementById('empId').value = 'EMP-1015';
    document.getElementById('age').value = 40;
    document.getElementById('currency').value = 'INR';
    document.getElementById('salary').value = 125000;
    document.getElementById('department').value = 'Research & Development';
    document.getElementById('jobRole').value = 'Manager';
    document.getElementById('totalExp').value = 16;
    document.getElementById('yearsCompany').value = 9;
    document.getElementById('overtime').value = 'No';
    document.getElementById('jobSatisfaction').value = '4';
    document.getElementById('performanceRating').value = '4';
    document.getElementById('workLifeBalance').value = '3';
    document.getElementById('yearsLastPromotion').value = 1;
    document.getElementById('distanceHome').value = 4;
  }
  handleDeptChange();
  handleRoleChange();
  runSinglePrediction();
}

// Save Current Prediction to DB
async function saveCurrentPrediction() {
  if (!lastCalculatedPrediction) {
    runSinglePrediction();
  }

  if (isServerOnline) {
    try {
      const res = await fetch('/api/employees', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(lastCalculatedPrediction)
      });
      const data = await res.json();
      if (data.success) {
        showToast('Saved to database successfully!');
        await loadEmployees();
        renderDashboard();
        return;
      }
    } catch (e) {
      console.warn('Server save failed, saving to localStorage:', e);
    }
  }

  // Fallback to local storage
  const newId = employeesDatabase.length > 0 ? Math.max(...employeesDatabase.map(e => e.id || 0)) + 1 : 1;
  const record = {
    id: newId,
    ...lastCalculatedPrediction,
    createdAt: new Date().toISOString()
  };
  employeesDatabase.unshift(record);
  localStorage.setItem('retainai_employees', JSON.stringify(employeesDatabase));
  showToast('Record saved to local store!');
  renderDashboard();
}

// Load Employees from Server or Local
async function loadEmployees() {
  if (isServerOnline) {
    try {
      const res = await fetch('/api/employees');
      const data = await res.json();
      if (data.success && data.data) {
        employeesDatabase = data.data;
        return;
      }
    } catch (e) {
      console.warn('Failed loading from server, using local fallback:', e);
    }
  }

  // Local storage fallback
  const local = localStorage.getItem('retainai_employees');
  if (local) {
    try {
      employeesDatabase = JSON.parse(local);
      return;
    } catch (err) {}
  }

  // Default seed if empty
  employeesDatabase = [
    {
      id: 1,
      employeeId: "EMP-1001",
      employeeName: "Karthik Raja",
      age: 28,
      department: "Sales",
      jobRole: "Sales Executive",
      salary: 3200,
      totalWorkingYears: 3,
      yearsAtCompany: 1,
      overtime: "Yes",
      jobSatisfaction: 2,
      performanceRating: 3,
      workLifeBalance: 1,
      yearsSinceLastPromotion: 1,
      distanceFromHome: 22,
      churnPercentage: 81.4,
      riskLevel: "High",
      predictionLabel: "High Risk of Leaving (Churn)"
    },
    {
      id: 2,
      employeeId: "EMP-1002",
      employeeName: "Ananya Sharma",
      age: 38,
      department: "Research & Development",
      jobRole: "Manager",
      salary: 11500,
      totalWorkingYears: 14,
      yearsAtCompany: 8,
      overtime: "No",
      jobSatisfaction: 4,
      performanceRating: 4,
      workLifeBalance: 3,
      yearsSinceLastPromotion: 1,
      distanceFromHome: 4,
      churnPercentage: 11.2,
      riskLevel: "Low",
      predictionLabel: "Low Risk (Likely to Stay)"
    },
    {
      id: 3,
      employeeId: "EMP-1003",
      employeeName: "Praveen Kumar",
      age: 32,
      department: "Research & Development",
      jobRole: "Software Engineer",
      salary: 6800,
      totalWorkingYears: 7,
      yearsAtCompany: 4,
      overtime: "Yes",
      jobSatisfaction: 3,
      performanceRating: 3,
      workLifeBalance: 2,
      yearsSinceLastPromotion: 3,
      distanceFromHome: 12,
      churnPercentage: 48.7,
      riskLevel: "Moderate",
      predictionLabel: "Moderate Risk (Monitor Closely)"
    },
    {
      id: 4,
      employeeId: "EMP-1004",
      employeeName: "Divya Lakshmi",
      age: 26,
      department: "Human Resources",
      jobRole: "Human Resources",
      salary: 3900,
      totalWorkingYears: 4,
      yearsAtCompany: 2,
      overtime: "No",
      jobSatisfaction: 3,
      performanceRating: 3,
      workLifeBalance: 3,
      yearsSinceLastPromotion: 2,
      distanceFromHome: 7,
      churnPercentage: 27.5,
      riskLevel: "Low",
      predictionLabel: "Low Risk (Likely to Stay)"
    }
  ];
  localStorage.setItem('retainai_employees', JSON.stringify(employeesDatabase));
}

// Render Dashboard KPI Cards & Charts
function renderDashboard() {
  const total = employeesDatabase.length;
  const highRisk = employeesDatabase.filter(e => e.riskLevel === 'High').length;
  const modRisk = employeesDatabase.filter(e => e.riskLevel === 'Moderate').length;
  const lowRisk = employeesDatabase.filter(e => e.riskLevel === 'Low').length;

  const churnRate = total > 0 ? ((highRisk / total) * 100).toFixed(1) : 0;
  const avgSat = total > 0 ? (employeesDatabase.reduce((acc, curr) => acc + (Number(curr.jobSatisfaction) || 0), 0) / total).toFixed(1) : 0;

  document.getElementById('kpiTotal').textContent = total;
  document.getElementById('kpiChurnRate').textContent = `${churnRate}%`;
  document.getElementById('kpiHighRisk').textContent = highRisk;
  document.getElementById('kpiSatisfaction').textContent = `${avgSat} / 4`;

  renderCharts(highRisk, modRisk, lowRisk);
}

function refreshDashboard() {
  loadEmployees().then(() => {
    renderDashboard();
    showToast('Dashboard refreshed with latest data!');
  });
}

// Render Chart.js
function renderCharts(highRisk, modRisk, lowRisk) {
  // 1. Department Breakdown
  const deptData = { 'R&D': { total: 0, high: 0 }, 'Sales': { total: 0, high: 0 }, 'HR': { total: 0, high: 0 } };
  employeesDatabase.forEach(e => {
    const d = e.department || '';
    if (d.includes('Sales')) {
      deptData['Sales'].total++;
      if (e.riskLevel === 'High') deptData['Sales'].high++;
    } else if (d.includes('Human') || d === 'HR') {
      deptData['HR'].total++;
      if (e.riskLevel === 'High') deptData['HR'].high++;
    } else {
      deptData['R&D'].total++;
      if (e.riskLevel === 'High') deptData['R&D'].high++;
    }
  });

  const ctxDept = document.getElementById('deptChart');
  if (ctxDept) {
    if (deptChartInstance) deptChartInstance.destroy();
    deptChartInstance = new Chart(ctxDept, {
      type: 'bar',
      data: {
        labels: ['Research & Dev', 'Sales', 'Human Resources'],
        datasets: [
          {
            label: 'Total Staff',
            data: [deptData['R&D'].total, deptData['Sales'].total, deptData['HR'].total],
            backgroundColor: '#8b5cf6'
          },
          {
            label: 'High Churn Risk',
            data: [deptData['R&D'].high, deptData['Sales'].high, deptData['HR'].high],
            backgroundColor: '#ef4444'
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: '#d1c4f7' } }
        },
        scales: {
          x: { ticks: { color: '#d1c4f7' }, grid: { color: '#3e227e' } },
          y: { ticks: { color: '#d1c4f7' }, grid: { color: '#3e227e' } }
        }
      }
    });
  }

  // 2. Risk Distribution Donut
  const ctxRisk = document.getElementById('riskDistChart');
  if (ctxRisk) {
    if (riskDistChartInstance) riskDistChartInstance.destroy();
    riskDistChartInstance = new Chart(ctxRisk, {
      type: 'doughnut',
      data: {
        labels: ['High Risk', 'Moderate Risk', 'Low Risk'],
        datasets: [{
          data: [highRisk, modRisk, lowRisk],
          backgroundColor: ['#ef4444', '#f59e0b', '#10b981'],
          borderWidth: 0
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: 'bottom', labels: { color: '#d1c4f7' } }
        }
      }
    });
  }

  // 3. Overtime Impact
  const otYes = employeesDatabase.filter(e => (e.overtime || '').toLowerCase() === 'yes');
  const otNo = employeesDatabase.filter(e => (e.overtime || '').toLowerCase() === 'no');

  const otYesHighPct = otYes.length ? Math.round((otYes.filter(e => e.riskLevel === 'High').length / otYes.length) * 100) : 0;
  const otNoHighPct = otNo.length ? Math.round((otNo.filter(e => e.riskLevel === 'High').length / otNo.length) * 100) : 0;

  const ctxOt = document.getElementById('overtimeChart');
  if (ctxOt) {
    if (overtimeChartInstance) overtimeChartInstance.destroy();
    overtimeChartInstance = new Chart(ctxOt, {
      type: 'bar',
      data: {
        labels: ['Employees Working Regular Overtime', 'Employees with No Overtime'],
        datasets: [{
          label: 'Attrition Risk Rate (%)',
          data: [otYesHighPct, otNoHighPct],
          backgroundColor: ['#ef4444', '#10b981'],
          borderRadius: 6
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false }
        },
        scales: {
          x: { ticks: { color: '#d1c4f7' }, grid: { display: false } },
          y: {
            max: 100,
            ticks: { color: '#d1c4f7', callback: v => v + '%' },
            grid: { color: '#3e227e' }
          }
        }
      }
    });
  }
}

// Directory Table Rendering
function renderDirectoryTable() {
  const tbody = document.getElementById('directoryTableBody');
  if (!tbody) return;

  const search = (document.getElementById('dirSearch')?.value || '').toLowerCase();
  const filter = document.getElementById('dirRiskFilter')?.value || 'all';

  const filtered = employeesDatabase.filter(emp => {
    const matchSearch = (emp.employeeName || '').toLowerCase().includes(search) || (emp.jobRole || '').toLowerCase().includes(search);
    const matchFilter = filter === 'all' || emp.riskLevel === filter;
    return matchSearch && matchFilter;
  });

  if (filtered.length === 0) {
    tbody.innerHTML = `<tr><td colspan="10" style="text-align:center; padding:30px; color:#9ca3af;">No matching employee records found.</td></tr>`;
    return;
  }

  tbody.innerHTML = filtered.map(emp => {
    const badgeClass = emp.riskLevel === 'High' ? 'risk-danger' : (emp.riskLevel === 'Moderate' ? 'risk-warning' : 'risk-success');
    const currSymbol = (emp.currency || 'INR') === 'INR' ? '₹' : '$';
    return `
      <tr>
        <td><strong>${emp.employeeId || 'EMP-' + emp.id}</strong></td>
        <td><strong>${emp.employeeName}</strong></td>
        <td>${emp.department || 'N/A'}</td>
        <td>${emp.jobRole || 'N/A'}</td>
        <td>${currSymbol}${Number(emp.salary || emp.rawSalary || 0).toLocaleString()}</td>
        <td><span class="badge ${emp.overtime === 'Yes' ? 'chip-danger' : 'chip-success'}">${emp.overtime || 'No'}</span></td>
        <td>${emp.jobSatisfaction || 3} / 4</td>
        <td><strong>${emp.churnPercentage || 0}%</strong></td>
        <td><span class="risk-badge ${badgeClass}">${emp.riskLevel || 'Low'}</span></td>
        <td>
          <button class="btn-icon-primary" title="Edit employee record" onclick="openEditModal('${emp.id}')">
            <i class="fa-solid fa-pen-to-square"></i>
          </button>
          <button class="btn-icon-danger" title="Delete record" onclick="deleteEmployeeRecord('${emp.id}')">
            <i class="fa-solid fa-trash-can"></i>
          </button>
        </td>
      </tr>
    `;
  }).join('');
}

// Open Edit Employee Modal and prefill data
function openEditModal(id) {
  const emp = employeesDatabase.find(e => String(e.id) === String(id));
  if (!emp) {
    alert('Employee record not found.');
    return;
  }

  document.getElementById('editEmpDbId').value = emp.id;
  document.getElementById('editEmpName').value = emp.employeeName || '';
  document.getElementById('editEmpId').value = emp.employeeId || '';
  document.getElementById('editAge').value = emp.age || 30;
  document.getElementById('editCurrency').value = emp.currency || 'INR';
  document.getElementById('editSalary').value = emp.salary || emp.rawSalary || 45000;
  
  const deptSelect = document.getElementById('editDepartment');
  deptSelect.value = emp.department || 'Research & Development';
  if (!deptSelect.value) {
    deptSelect.value = 'Research & Development';
  }

  const roleSelect = document.getElementById('editJobRole');
  roleSelect.value = emp.jobRole || 'Software Engineer';
  if (!roleSelect.value) {
    roleSelect.value = 'Software Engineer';
  }

  document.getElementById('editTotalExp').value = emp.totalWorkingYears || 5;
  document.getElementById('editYearsCompany').value = emp.yearsAtCompany || 2;
  document.getElementById('editOvertime').value = emp.overtime || 'No';
  document.getElementById('editJobSatisfaction').value = emp.jobSatisfaction || 3;
  document.getElementById('editPerformanceRating').value = emp.performanceRating || 3;
  document.getElementById('editWorkLifeBalance').value = emp.workLifeBalance || 3;
  document.getElementById('editYearsLastPromotion').value = emp.yearsSinceLastPromotion || 1;
  document.getElementById('editDistanceHome').value = emp.distanceFromHome || 10;

  document.getElementById('editModal').style.display = 'flex';
}

function closeEditModal() {
  document.getElementById('editModal').style.display = 'none';
}

// Handle Edit Form Submission
async function handleEditSubmit(e) {
  e.preventDefault();
  const id = document.getElementById('editEmpDbId').value;
  if (!id) return;

  const updatedData = {
    employeeName: document.getElementById('editEmpName').value.trim(),
    employeeId: document.getElementById('editEmpId').value.trim(),
    age: parseInt(document.getElementById('editAge').value),
    currency: document.getElementById('editCurrency').value,
    salary: parseFloat(document.getElementById('editSalary').value),
    department: document.getElementById('editDepartment').value,
    jobRole: document.getElementById('editJobRole').value,
    totalWorkingYears: parseInt(document.getElementById('editTotalExp').value),
    yearsAtCompany: parseInt(document.getElementById('editYearsCompany').value),
    overtime: document.getElementById('editOvertime').value,
    jobSatisfaction: parseInt(document.getElementById('editJobSatisfaction').value),
    performanceRating: parseInt(document.getElementById('editPerformanceRating').value),
    workLifeBalance: parseInt(document.getElementById('editWorkLifeBalance').value),
    yearsSinceLastPromotion: parseInt(document.getElementById('editYearsLastPromotion').value),
    distanceFromHome: parseInt(document.getElementById('editDistanceHome').value)
  };

  // Recalculate ML Prediction
  const pred = calculateMLPrediction(updatedData);
  const completeRecord = {
    ...updatedData,
    churnPercentage: pred.churnPercentage,
    riskLevel: pred.riskLevel,
    predictionLabel: pred.predictionLabel,
    contributingFactors: pred.contributingFactors,
    recommendations: pred.recommendations
  };

  if (isServerOnline) {
    try {
      const res = await fetch(`/api/employees/${id}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(completeRecord)
      });
      const data = await res.json();
      if (data.success) {
        showToast('Employee updated & Churn Risk recalculated in database!');
        closeEditModal();
        await loadEmployees();
        renderDirectoryTable();
        renderDashboard();
        return;
      }
    } catch (err) {
      console.warn('Server update failed, falling back to local:', err);
    }
  }

  // Fallback to local storage update
  const idx = employeesDatabase.findIndex(emp => String(emp.id) === String(id));
  if (idx !== -1) {
    employeesDatabase[idx] = {
      ...employeesDatabase[idx],
      ...completeRecord,
      updatedAt: new Date().toISOString()
    };
    localStorage.setItem('retainai_employees', JSON.stringify(employeesDatabase));
    showToast('Employee record updated successfully!');
    closeEditModal();
    renderDirectoryTable();
    renderDashboard();
  }
}

function filterDirectory() {
  renderDirectoryTable();
}

async function deleteEmployeeRecord(id) {
  if (!confirm('Are you sure you want to delete this employee record?')) return;

  if (isServerOnline) {
    try {
      const res = await fetch(`/api/employees/${id}`, { method: 'DELETE' });
      if (res.ok) {
        showToast('Record deleted from database.');
        await loadEmployees();
        renderDirectoryTable();
        renderDashboard();
        return;
      }
    } catch (e) {
      console.warn('Server delete failed, fallback to local:', e);
    }
  }

  employeesDatabase = employeesDatabase.filter(e => String(e.id) !== String(id));
  localStorage.setItem('retainai_employees', JSON.stringify(employeesDatabase));
  showToast('Record removed.');
  renderDirectoryTable();
  renderDashboard();
}

// Drag & Drop CSV Handling
function initDragAndDrop() {
  const dropZone = document.getElementById('dropZone');
  const fileInput = document.getElementById('csvFileInput');

  if (!dropZone || !fileInput) return;

  ['dragenter', 'dragover'].forEach(name => {
    dropZone.addEventListener(name, (e) => {
      e.preventDefault();
      dropZone.style.borderColor = '#4f46e5';
    });
  });

  ['dragleave', 'drop'].forEach(name => {
    dropZone.addEventListener(name, (e) => {
      e.preventDefault();
      dropZone.style.borderColor = '#374151';
    });
  });

  dropZone.addEventListener('drop', (e) => {
    const files = e.dataTransfer.files;
    if (files.length > 0) processCsvFile(files[0]);
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) processCsvFile(e.target.files[0]);
  });
}

function processCsvFile(file) {
  if (!file.name.endsWith('.csv')) {
    alert('Please upload a valid .csv file.');
    return;
  }

  const reader = new FileReader();
  reader.onload = (e) => {
    const text = e.target.result;
    parseAndPredictCsv(text);
  };
  reader.readAsText(file);
}

function parseAndPredictCsv(csvText) {
  const lines = csvText.trim().split('\n');
  if (lines.length <= 1) {
    alert('CSV file is empty or missing headers.');
    return;
  }

  const headers = lines[0].split(',').map(h => h.trim());
  const rows = lines.slice(1);

  currentBatchData = [];
  rows.forEach(line => {
    if (!line.trim()) return;
    const values = line.split(',').map(v => v.trim());
    const obj = {};
    headers.forEach((h, idx) => {
      obj[h] = values[idx];
    });

    const pred = calculateMLPrediction(obj);
    currentBatchData.push({
      ...obj,
      churnPercentage: pred.churnPercentage,
      riskLevel: pred.riskLevel,
      predictionLabel: pred.predictionLabel,
      recommendation: pred.recommendations[0] || 'Regular engagement'
    });
  });

  renderBatchResults();
}

async function loadSampleCsvBatch() {
  try {
    const res = await fetch('sample_employees.csv');
    const text = await res.text();
    parseAndPredictCsv(text);
    showToast('Loaded demo CSV with 8 employees!');
  } catch (err) {
    alert('Error loading sample CSV.');
  }
}

function renderBatchResults() {
  const container = document.getElementById('batchResultContainer');
  const tbody = document.getElementById('batchTableBody');
  const countSpan = document.getElementById('batchCount');

  container.style.display = 'block';
  countSpan.textContent = currentBatchData.length;

  tbody.innerHTML = currentBatchData.map(emp => {
    const badgeClass = emp.riskLevel === 'High' ? 'risk-danger' : (emp.riskLevel === 'Moderate' ? 'risk-warning' : 'risk-success');
    return `
      <tr>
        <td><strong>${emp.employeeName}</strong></td>
        <td>${emp.department} <br><small style="color:#9ca3af;">${emp.jobRole}</small></td>
        <td>$${Number(emp.salary || 0).toLocaleString()}</td>
        <td><span class="badge ${emp.overtime === 'Yes' ? 'chip-danger' : 'chip-success'}">${emp.overtime}</span></td>
        <td>${emp.jobSatisfaction} / 4</td>
        <td><strong>${emp.churnPercentage}%</strong></td>
        <td><span class="risk-badge ${badgeClass}">${emp.riskLevel}</span></td>
        <td style="max-width:280px; font-size:12px; color:#c7d2fe;">${emp.recommendation}</td>
      </tr>
    `;
  }).join('');
}

function exportBatchResults() {
  if (currentBatchData.length === 0) return;

  const headers = ['employeeName', 'department', 'jobRole', 'salary', 'overtime', 'jobSatisfaction', 'churnPercentage', 'riskLevel', 'recommendation'];
  let csv = headers.join(',') + '\n';

  currentBatchData.forEach(row => {
    const line = headers.map(h => `"${(row[h] || '').toString().replace(/"/g, '""')}"`).join(',');
    csv += line + '\n';
  });

  const blob = new Blob([csv], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `churn_predictions_${Date.now()}.csv`;
  a.click();
  URL.revokeObjectURL(url);
  showToast('Exported predictions CSV successfully!');
}

// Copy Abstract to Clipboard
function copyAbstract() {
  const text = document.getElementById('abstractText').innerText;
  navigator.clipboard.writeText(text).then(() => {
    showToast('Updated Abstract copied to clipboard!');
  });
}

// Notification Toast
function showToast(message) {
  const toast = document.getElementById('toast');
  toast.textContent = message;
  toast.style.display = 'block';
  setTimeout(() => {
    toast.style.display = 'none';
  }, 3500);
}
