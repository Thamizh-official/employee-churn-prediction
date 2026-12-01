-- MySQL Database Schema for Employee Churn Prediction System
-- Run this script in MySQL Workbench or phpMyAdmin if needed

CREATE DATABASE IF NOT EXISTS employee_churn_db;
USE employee_churn_db;

CREATE TABLE IF NOT EXISTS employees (
    id INT AUTO_INCREMENT PRIMARY KEY,
    employee_id VARCHAR(50) NOT NULL UNIQUE,
    employee_name VARCHAR(150) NOT NULL,
    age INT NOT NULL,
    department VARCHAR(100) NOT NULL,
    job_role VARCHAR(100) NOT NULL,
    salary DECIMAL(10,2) NOT NULL,
    total_working_years INT NOT NULL,
    years_at_company INT NOT NULL,
    overtime ENUM('Yes', 'No') NOT NULL,
    job_satisfaction INT NOT NULL,
    performance_rating INT NOT NULL,
    work_life_balance INT NOT NULL,
    years_since_last_promotion INT NOT NULL,
    distance_from_home INT NOT NULL,
    churn_probability DECIMAL(5,4) NOT NULL,
    churn_percentage DECIMAL(5,2) NOT NULL,
    risk_level ENUM('Low', 'Moderate', 'High') NOT NULL,
    prediction_label VARCHAR(100) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Sample Data Insertion
INSERT INTO employees (employee_id, employee_name, age, department, job_role, salary, total_working_years, years_at_company, overtime, job_satisfaction, performance_rating, work_life_balance, years_since_last_promotion, distance_from_home, churn_probability, churn_percentage, risk_level, prediction_label)
VALUES 
('EMP-1001', 'Karthik Raja', 28, 'Sales', 'Sales Executive', 3200.00, 3, 1, 'Yes', 2, 3, 1, 1, 22, 0.8140, 81.40, 'High', 'High Risk of Leaving (Churn)'),
('EMP-1002', 'Ananya Sharma', 38, 'Research & Development', 'Manager', 11500.00, 14, 8, 'No', 4, 4, 3, 1, 4, 0.1120, 11.20, 'Low', 'Low Risk (Likely to Stay)'),
('EMP-1003', 'Praveen Kumar', 32, 'Research & Development', 'Software Engineer', 6800.00, 7, 4, 'Yes', 3, 3, 2, 3, 12, 0.4870, 48.70, 'Moderate', 'Moderate Risk (Monitor Closely)');
