/**
 * Database storage module for Employee Churn Prediction System
 * Supports both JSON persistent store and MySQL connection.
 */

const fs = require('fs');
const path = require('path');

const DATA_DIR = path.join(__dirname, 'data');
const DATA_FILE = path.join(DATA_DIR, 'employees.json');

// Ensure data folder exists
if (!fs.existsSync(DATA_DIR)) {
  fs.mkdirSync(DATA_DIR, { recursive: true });
}

// Initial seed data if file doesn't exist
const SEED_DATA = [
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
    predictionLabel: "High Risk of Leaving (Churn)",
    createdAt: new Date(Date.now() - 3600000 * 24 * 3).toISOString()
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
    predictionLabel: "Low Risk (Likely to Stay)",
    createdAt: new Date(Date.now() - 3600000 * 24 * 2).toISOString()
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
    predictionLabel: "Moderate Risk (Monitor Closely)",
    createdAt: new Date(Date.now() - 3600000 * 24 * 1).toISOString()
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
    predictionLabel: "Low Risk (Likely to Stay)",
    createdAt: new Date().toISOString()
  }
];

if (!fs.existsSync(DATA_FILE)) {
  fs.writeFileSync(DATA_FILE, JSON.stringify(SEED_DATA, null, 2), 'utf-8');
}

/**
 * Read all employees
 */
function getAllEmployees() {
  try {
    const raw = fs.readFileSync(DATA_FILE, 'utf-8');
    return JSON.parse(raw);
  } catch (err) {
    console.error('Error reading employee database:', err);
    return [];
  }
}

/**
 * Save new employee assessment
 */
function addEmployee(employeeData) {
  const list = getAllEmployees();
  const newId = list.length > 0 ? Math.max(...list.map(e => e.id || 0)) + 1 : 1;
  const newRecord = {
    id: newId,
    employeeId: employeeData.employeeId || `EMP-${1000 + newId}`,
    ...employeeData,
    createdAt: new Date().toISOString()
  };
  list.unshift(newRecord);
  fs.writeFileSync(DATA_FILE, JSON.stringify(list, null, 2), 'utf-8');
  return newRecord;
}

/**
 * Delete employee assessment by ID
 */
function deleteEmployee(id) {
  const list = getAllEmployees();
  const filtered = list.filter(e => String(e.id) !== String(id));
  fs.writeFileSync(DATA_FILE, JSON.stringify(filtered, null, 2), 'utf-8');
  return filtered.length !== list.length;
}

/**
 * Get summary stats for dashboard
 */
function getAnalytics() {
  const list = getAllEmployees();
  const total = list.length;
  if (total === 0) {
    return {
      total: 0,
      churnRate: 0,
      highRiskCount: 0,
      moderateRiskCount: 0,
      lowRiskCount: 0,
      averageSatisfaction: 0,
      departmentStats: {},
      overtimeImpact: { yesChurn: 0, noChurn: 0 }
    };
  }

  const highRisk = list.filter(e => e.riskLevel === 'High');
  const modRisk = list.filter(e => e.riskLevel === 'Moderate');
  const lowRisk = list.filter(e => e.riskLevel === 'Low');

  const avgSat = (list.reduce((acc, curr) => acc + (Number(curr.jobSatisfaction) || 0), 0) / total).toFixed(1);
  const churnRate = ((highRisk.length / total) * 100).toFixed(1);

  // Department distribution
  const deptStats = {};
  list.forEach(e => {
    const d = e.department || 'Other';
    if (!deptStats[d]) deptStats[d] = { total: 0, highRisk: 0 };
    deptStats[d].total += 1;
    if (e.riskLevel === 'High') deptStats[d].highRisk += 1;
  });

  // Overtime comparison
  const otYes = list.filter(e => (e.overtime || '').toLowerCase() === 'yes');
  const otNo = list.filter(e => (e.overtime || '').toLowerCase() === 'no');

  const otYesHigh = otYes.filter(e => e.riskLevel === 'High').length;
  const otNoHigh = otNo.filter(e => e.riskLevel === 'High').length;

  return {
    total,
    churnRate: parseFloat(churnRate),
    highRiskCount: highRisk.length,
    moderateRiskCount: modRisk.length,
    lowRiskCount: lowRisk.length,
    averageSatisfaction: parseFloat(avgSat),
    departmentStats: deptStats,
    overtimeImpact: {
      yesTotal: otYes.length,
      yesChurnRate: otYes.length ? Math.round((otYesHigh / otYes.length) * 100) : 0,
      noTotal: otNo.length,
      noChurnRate: otNo.length ? Math.round((otNoHigh / otNo.length) * 100) : 0
    }
  };
}

/**
 * Update employee assessment by ID
 */
function updateEmployee(id, updatedData) {
  const list = getAllEmployees();
  const index = list.findIndex(e => String(e.id) === String(id));
  if (index === -1) return null;

  list[index] = {
    ...list[index],
    ...updatedData,
    id: list[index].id, // preserve ID
    updatedAt: new Date().toISOString()
  };
  fs.writeFileSync(DATA_FILE, JSON.stringify(list, null, 2), 'utf-8');
  return list[index];
}

module.exports = {
  getAllEmployees,
  addEmployee,
  updateEmployee,
  deleteEmployee,
  getAnalytics
};

