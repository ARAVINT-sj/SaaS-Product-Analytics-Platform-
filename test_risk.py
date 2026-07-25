import requests
import json

print("="*60)
print("🔮 TESTING CHURN PREDICTION - LOW, MEDIUM, HIGH")
print("="*60)

# Test 1: Low Risk
print("\n🟢 TEST 1: LOW RISK")
print("-"*40)
low_data = {
    'customer_id': 'CUST_LOW',
    'plan': 'Enterprise',
    'industry': 'Technology',
    'country': 'USA',
    'company_size': 'Large',
    'months_active': 24,
    'avg_mrr': 299.00,
    'total_revenue': 299.00 * 24,
    'avg_logins': 150,
    'avg_features_used': 4,
    'avg_support_tickets': 0.1
}
try:
    response = requests.post('http://localhost:5000/predict', json=low_data)
    result = response.json()
    print(f"Customer: {result['customer_id']}")
    print(f"Churn Probability: {result['churn_probability']*100:.1f}%")
    print(f"Risk Level: {result['risk_level']}")
except Exception as e:
    print(f"Error: {e}")

# Test 2: Medium Risk (Adjusted)
print("\n🟡 TEST 2: MEDIUM RISK")
print("-"*40)
medium_data = {
    'customer_id': 'CUST_MEDIUM',
    'plan': 'Pro',           # Pro = Medium risk
    'industry': 'Finance',   # Finance = Medium risk  
    'country': 'UK',         # UK = Medium risk
    'company_size': 'Medium', # Medium = Medium risk
    'months_active': 6,      # 6 months = Medium risk
    'avg_mrr': 99.00,
    'total_revenue': 99.00 * 6,
    'avg_logins': 20,        # Medium logins
    'avg_features_used': 2,  # 2 features = Medium risk
    'avg_support_tickets': 3.0  # 3 tickets = Medium risk
}
try:
    response = requests.post('http://localhost:5000/predict', json=medium_data)
    result = response.json()
    print(f"Customer: {result['customer_id']}")
    print(f"Churn Probability: {result['churn_probability']*100:.1f}%")
    print(f"Risk Level: {result['risk_level']}")
except Exception as e:
    print(f"Error: {e}")

# Test 3: High Risk
print("\n🔴 TEST 3: HIGH RISK")
print("-"*40)
high_data = {
    'customer_id': 'CUST_HIGH',
    'plan': 'Basic',
    'industry': 'Retail',
    'country': 'India',
    'company_size': 'Small',
    'months_active': 1,
    'avg_mrr': 29.00,
    'total_revenue': 29.00,
    'avg_logins': 0,
    'avg_features_used': 0,
    'avg_support_tickets': 15.0
}
try:
    response = requests.post('http://localhost:5000/predict', json=high_data)
    result = response.json()
    print(f"Customer: {result['customer_id']}")
    print(f"Churn Probability: {result['churn_probability']*100:.1f}%")
    print(f"Risk Level: {result['risk_level']}")
except Exception as e:
    print(f"Error: {e}")

print("\n" + "="*60)
print("✅ Testing Complete!")
print("="*60)