import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)

class SaaSDataGenerator:
    def __init__(self, n_customers=5000):
        self.n_customers = n_customers
        self.start_date = datetime(2023, 1, 1)
        self.end_date = datetime(2024, 12, 31)
        
        # Define possible values
        self.plans = ['Basic', 'Pro', 'Enterprise']
        self.plan_prices = {'Basic': 29, 'Pro': 99, 'Enterprise': 299}
        self.industries = ['Technology', 'Finance', 'Healthcare', 'Retail', 'Education', 'Manufacturing']
        self.countries = ['USA', 'UK', 'Canada', 'Germany', 'France', 'Australia', 'India', 'Brazil']
        
    def generate_customers(self):
        """Generate customer account data"""
        print("Generating customer data...")
        
        customer_ids = [f'CUST_{i:05d}' for i in range(1, self.n_customers + 1)]
        
        # Random signup dates over 2 years (skewed towards recent)
        signup_dates = []
        for _ in range(self.n_customers):
            days_ago = np.random.exponential(scale=180)  # More recent signups
            days_ago = min(days_ago, 730)  # Max 2 years
            signup_date = self.end_date - timedelta(days=int(days_ago))
            signup_dates.append(signup_date)
        
        # Random plan assignment with bias (50% Basic, 35% Pro, 15% Enterprise)
        plan_weights = [0.5, 0.35, 0.15]
        plans = np.random.choice(self.plans, self.n_customers, p=plan_weights)
        
        # Company sizes
        company_sizes = np.random.choice(['Small', 'Medium', 'Large'], self.n_customers, p=[0.4, 0.4, 0.2])
        
        df = pd.DataFrame({
            'customer_id': customer_ids,
            'signup_date': signup_dates,
            'plan': plans,
            'industry': np.random.choice(self.industries, self.n_customers),
            'country': np.random.choice(self.countries, self.n_customers, 
                                       p=[0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05]),
            'company_size': company_sizes
        })
        
        print(f"Generated {len(df)} customers")
        return df
    
    def generate_subscriptions(self, customers_df):
        """Generate subscription and usage data with churn patterns"""
        print("Generating subscription and usage data...")
        
        data = []
        
        for idx, customer in customers_df.iterrows():
            if idx % 500 == 0:
                print(f"Processing customer {idx}/{len(customers_df)}")
            
            customer_id = customer['customer_id']
            plan = customer['plan']
            signup_date = customer['signup_date']
            
            # Generate monthly records from signup to end_date or churn
            current_date = signup_date.replace(day=1)
            churned = False
            churn_date = None
            
            # Determine if customer will churn (30% overall churn rate)
            will_churn = np.random.random() < 0.30
            
            # Calculate MRR with slight monthly variations
            base_mrr = self.plan_prices[plan]
            monthly_records = []
            
            while current_date <= self.end_date:
                # Check if we should churn this customer
                if will_churn and not churned:
                    # Churn probability increases with time
                    months_active = (current_date.year - signup_date.year) * 12 + (current_date.month - signup_date.month)
                    churn_prob = min(0.15 * (months_active / 12), 0.4)  # Max 40% monthly churn risk
                    
                    if np.random.random() < churn_prob and months_active > 1:
                        churned = True
                        churn_date = current_date
                        # Don't include this month's record (they churned before paying)
                        break
                
                if churned:
                    break
                
                # Create monthly record
                mrr = base_mrr * (1 + np.random.normal(0, 0.05))  # 5% noise
                mrr = round(mrr, 2)
                
                # Calculate usage metrics
                logins = max(0, int(np.random.exponential(30) + 5))
                features_used = np.random.choice(['Feature_A', 'Feature_B', 'Feature_C', 'Feature_D'], 
                                                size=np.random.randint(1, 5), replace=False)
                
                record = {
                    'customer_id': customer_id,
                    'subscription_id': f'SUB_{customer_id}_{current_date.strftime("%Y%m")}',
                    'month': current_date.strftime('%Y-%m'),
                    'plan': plan,
                    'mrr': mrr,
                    'logins': logins,
                    'features_used': len(features_used),
                    'feature_list': ','.join(features_used),
                    'support_tickets': np.random.poisson(0.5),
                    'avg_session_time': round(np.random.gamma(2, 15), 2)  # minutes
                }
                monthly_records.append(record)
                
                # Move to next month
                if current_date.month == 12:
                    current_date = current_date.replace(year=current_date.year + 1, month=1)
                else:
                    current_date = current_date.replace(month=current_date.month + 1)
            
            # Add churn flag
            for record in monthly_records:
                record['churned'] = 1 if churned else 0
                record['churn_date'] = churn_date.strftime('%Y-%m-%d') if churned else None
            
            data.extend(monthly_records)
        
        print(f"Generated {len(data)} monthly records")
        return pd.DataFrame(data)
    
    def generate_all(self):
        """Generate all datasets"""
        print("="*50)
        print("Starting SaaS Data Generation")
        print("="*50)
        
        # Create directories if they don't exist
        os.makedirs('data/raw', exist_ok=True)
        
        # Generate data
        customers = self.generate_customers()
        subscriptions = self.generate_subscriptions(customers)
        
        # Save data
        print("\nSaving data...")
        customers.to_csv('data/raw/customers.csv', index=False)
        subscriptions.to_csv('data/raw/subscriptions.csv', index=False)
        
        print("\n" + "="*50)
        print("Data Generation Complete!")
        print("="*50)
        print(f"✅ Customers: {len(customers)} records saved to data/raw/customers.csv")
        print(f"✅ Subscriptions: {len(subscriptions)} records saved to data/raw/subscriptions.csv")
        
        # Show sample data
        print("\n📊 Sample Customer Data:")
        print(customers.head())
        print("\n📊 Sample Subscription Data:")
        print(subscriptions.head())
        
        return customers, subscriptions

if __name__ == "__main__":
    generator = SaaSDataGenerator(n_customers=5000)
    customers, subscriptions = generator.generate_all()