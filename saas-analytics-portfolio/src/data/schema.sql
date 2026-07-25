-- Create tables for SaaS Analytics

-- Customers table
CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR(20) PRIMARY KEY,
    signup_date DATE NOT NULL,
    plan VARCHAR(20) NOT NULL,
    industry VARCHAR(50),
    country VARCHAR(50),
    company_size VARCHAR(20)
);

-- Subscriptions table (fact table)
CREATE TABLE IF NOT EXISTS subscriptions (
    subscription_id VARCHAR(50) PRIMARY KEY,
    customer_id VARCHAR(20),
    month DATE NOT NULL,
    plan VARCHAR(20) NOT NULL,
    mrr DECIMAL(10,2) NOT NULL,
    logins INTEGER,
    features_used INTEGER,
    feature_list TEXT,
    support_tickets INTEGER,
    avg_session_time DECIMAL(8,2),
    churned INTEGER DEFAULT 0,
    churn_date DATE,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

-- Create indexes for performance
CREATE INDEX IF NOT EXISTS idx_subscriptions_customer ON subscriptions(customer_id);
CREATE INDEX IF NOT EXISTS idx_subscriptions_month ON subscriptions(month);
CREATE INDEX IF NOT EXISTS idx_customers_plan ON customers(plan);

-- View for churn analysis with features
CREATE VIEW IF NOT EXISTS v_churn_features AS
WITH customer_metrics AS (
    SELECT 
        c.customer_id,
        c.signup_date,
        c.plan,
        c.industry,
        c.country,
        c.company_size,
        COUNT(s.month) as months_active,
        AVG(s.mrr) as avg_mrr,
        SUM(s.mrr) as total_revenue,
        AVG(s.logins) as avg_logins,
        AVG(s.features_used) as avg_features_used,
        AVG(s.support_tickets) as avg_support_tickets,
        MAX(s.churned) as churned,
        MIN(s.churn_date) as churn_date,
        -- Calculate tenure in days
        julianday('now') - julianday(c.signup_date) as tenure_days
    FROM customers c
    LEFT JOIN subscriptions s ON c.customer_id = s.customer_id
    GROUP BY c.customer_id, c.signup_date, c.plan, c.industry, c.country, c.company_size
)
SELECT * FROM customer_metrics;