import pandas as pd
import sqlite3
import os
from datetime import datetime

def create_connection():
    """Create a connection to SQLite database"""
    # Create data/processed folder if it doesn't exist
    os.makedirs('data/processed', exist_ok=True)
    
    # Connect to SQLite database (creates it if it doesn't exist)
    conn = sqlite3.connect('data/processed/saas_analytics.db')
    return conn

def load_data():
    """Load CSV data into SQLite database"""
    print("="*50)
    print("Loading Data into SQLite Database")
    print("="*50)
    
    # Read CSV files
    print("\n📂 Reading CSV files...")
    customers = pd.read_csv('data/raw/customers.csv')
    subscriptions = pd.read_csv('data/raw/subscriptions.csv')
    
    print(f"   - Customers: {len(customers)} records")
    print(f"   - Subscriptions: {len(subscriptions)} records")
    
    # Convert date columns
    print("\n🔄 Converting date formats...")
    customers['signup_date'] = pd.to_datetime(customers['signup_date']).dt.date
    subscriptions['month'] = pd.to_datetime(subscriptions['month']).dt.date
    subscriptions['churn_date'] = pd.to_datetime(subscriptions['churn_date']).dt.date if 'churn_date' in subscriptions.columns else None
    
    # Create database connection
    conn = create_connection()
    
    # Load schema
    print("\n📋 Creating database schema...")
    with open('src/data/schema.sql', 'r') as f:
        schema_sql = f.read()
        conn.executescript(schema_sql)
    
    # Load data into tables
    print("\n💾 Loading data into tables...")
    customers.to_sql('customers', conn, if_exists='replace', index=False)
    subscriptions.to_sql('subscriptions', conn, if_exists='replace', index=False)
    
    # Verify data was loaded
    print("\n✅ Data loaded successfully!")
    
    # Show some statistics
    cursor = conn.cursor()
    
    # Count records
    cursor.execute("SELECT COUNT(*) FROM customers")
    customer_count = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM subscriptions")
    subscription_count = cursor.fetchone()[0]
    
    # Check churn rate
    cursor.execute("SELECT AVG(churned) FROM subscriptions")
    churn_rate = cursor.fetchone()[0] * 100
    
    print("\n" + "="*50)
    print("📊 Database Statistics")
    print("="*50)
    print(f"✅ Customers table: {customer_count} records")
    print(f"✅ Subscriptions table: {subscription_count} records")
    print(f"📈 Overall churn rate: {churn_rate:.2f}%")
    
    # Show sample data from view
    print("\n📊 Sample from Churn Features View:")
    sample_df = pd.read_sql_query("SELECT * FROM v_churn_features LIMIT 5", conn)
    print(sample_df[['customer_id', 'plan', 'months_active', 'avg_mrr', 'churned']])
    
    # Close connection
    conn.close()
    
    print("\n✅ Database created at: data/processed/saas_analytics.db")
    print("="*50)

def test_connection():
    """Test the database connection"""
    try:
        conn = create_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT sqlite_version()")
        version = cursor.fetchone()[0]
        print(f"✅ SQLite version: {version}")
        conn.close()
        return True
    except Exception as e:
        print(f"❌ Error connecting to database: {e}")
        return False

if __name__ == "__main__":
    # Test connection first
    print("Testing database connection...")
    if test_connection():
        # Load data
        load_data()
    else:
        print("Please fix the connection issue and try again.")