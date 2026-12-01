/**
 * Express Backend Server for Employee Churn Prediction
 * Powered by Node.js & pure JavaScript Machine Learning
 */

const express = require('express');
const cors = require('cors');
const path = require('path');
const { predictChurn } = require('./ml-model');
const db = require('./database');

const app = express();
const PORT = process.env.PORT || 3050;

// Middleware
app.use(cors());
app.use(express.json());
app.use(express.urlencoded({ extended: true }));
app.use(express.static(path.join(__dirname, 'public')));

// 1. Single Employee Prediction API
app.post('/api/predict', (req, res) => {
  try {
    const employeeData = req.body;
    if (!employeeData) {
      return res.status(400).json({ success: false, error: 'Employee data required' });
    }

    const prediction = predictChurn(employeeData);
    res.json({
      success: true,
      data: prediction
    });
  } catch (error) {
    console.error('Prediction Error:', error);
    res.status(500).json({ success: false, error: 'Prediction calculation failed' });
  }
});

// 2. Save Employee Assessment to DB
app.post('/api/employees', (req, res) => {
  try {
    const employeeData = req.body;
    // Calculate prediction if not already computed
    const prediction = predictChurn(employeeData);

    const savedRecord = db.addEmployee({
      ...employeeData,
      churnPercentage: prediction.churnPercentage,
      riskLevel: prediction.riskLevel,
      predictionLabel: prediction.predictionLabel,
      contributingFactors: prediction.contributingFactors,
      recommendations: prediction.recommendations
    });

    res.json({
      success: true,
      message: 'Employee record saved successfully',
      data: savedRecord
    });
  } catch (error) {
    console.error('Save Error:', error);
    res.status(500).json({ success: false, error: 'Failed to save employee' });
  }
});

// 3. Batch Churn Prediction
app.post('/api/batch-predict', (req, res) => {
  try {
    const { employees } = req.body;
    if (!Array.isArray(employees)) {
      return res.status(400).json({ success: false, error: 'Array of employees required' });
    }

    const results = employees.map(emp => {
      const pred = predictChurn(emp);
      return {
        ...emp,
        churnPercentage: pred.churnPercentage,
        riskLevel: pred.riskLevel,
        predictionLabel: pred.predictionLabel,
        recommendation: pred.recommendations[0] || 'Maintain current policy'
      };
    });

    res.json({
      success: true,
      count: results.length,
      data: results
    });
  } catch (error) {
    console.error('Batch Prediction Error:', error);
    res.status(500).json({ success: false, error: 'Batch prediction failed' });
  }
});

// 4. Get All Stored Employees
app.get('/api/employees', (req, res) => {
  try {
    const employees = db.getAllEmployees();
    res.json({
      success: true,
      count: employees.length,
      data: employees
    });
  } catch (error) {
    console.error('Get Employees Error:', error);
    res.status(500).json({ success: false, error: 'Failed to retrieve employees' });
  }
});

// 5. Update Employee Record
app.put('/api/employees/:id', (req, res) => {
  try {
    const { id } = req.params;
    const employeeData = req.body;

    // Recalculate machine learning prediction with updated metrics
    const prediction = predictChurn(employeeData);

    const updated = db.updateEmployee(id, {
      ...employeeData,
      churnPercentage: prediction.churnPercentage,
      riskLevel: prediction.riskLevel,
      predictionLabel: prediction.predictionLabel,
      contributingFactors: prediction.contributingFactors,
      recommendations: prediction.recommendations
    });

    if (updated) {
      res.json({
        success: true,
        message: 'Employee record updated successfully',
        data: updated
      });
    } else {
      res.status(404).json({ success: false, error: 'Employee not found' });
    }
  } catch (error) {
    console.error('Update Error:', error);
    res.status(500).json({ success: false, error: 'Failed to update employee' });
  }
});

// 6. Delete Employee Record
app.delete('/api/employees/:id', (req, res) => {
  try {
    const { id } = req.params;
    const deleted = db.deleteEmployee(id);
    if (deleted) {
      res.json({ success: true, message: 'Employee record deleted' });
    } else {
      res.status(404).json({ success: false, error: 'Employee not found' });
    }
  } catch (error) {
    console.error('Delete Error:', error);
    res.status(500).json({ success: false, error: 'Failed to delete record' });
  }
});

// 6. Analytics Dashboard Metrics
app.get('/api/analytics', (req, res) => {
  try {
    const stats = db.getAnalytics();
    res.json({
      success: true,
      data: stats
    });
  } catch (error) {
    console.error('Analytics Error:', error);
    res.status(500).json({ success: false, error: 'Failed to generate analytics' });
  }
});

// Start Server
app.listen(PORT, () => {
  console.log('======================================================');
  console.log('  EMPLOYEE CHURN PREDICTION SYSTEM (NO PYTHON)');
  console.log(`  Server running at: http://localhost:${PORT}`);
  console.log('======================================================');
});
