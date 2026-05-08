from database import get_db_connection, init_database
from pymongo import MongoClient
import os

def check_database():
    print("=== Database Check ===\n")
    
    # Check connection
    print("1. Testing database connection...")
    db = get_db_connection()
    if db is None:
        print("❌ Could not connect to MongoDB")
        return
    
    try:
        # Test the connection by listing collections
        db.list_collection_names()
        print("✅ Connected to MongoDB")
    except Exception as e:
        print(f"❌ Error connecting to MongoDB: {str(e)}")
        return
    
    # List all collections
    print("\n2. Checking collections...")
    collections = db.list_collection_names()
    print(f"Found collections: {collections}")
    
    if 'users' in collections:
        print("\n3. Checking users collection...")
        users_count = db.users.count_documents({})
        print(f"Total users: {users_count}")
        
        if users_count > 0:
            print("\nSample user:")
            user = db.users.find_one()
            print(f"Username: {user.get('username')}")
            print(f"Email: {user.get('email')}")
            print(f"Role: {user.get('role')}")
    else:
        print("❌ 'users' collection not found")
        print("\nInitializing database...")
        if init_database():
            print("✅ Database initialized successfully")
        else:
            print("❌ Failed to initialize database")

if __name__ == "__main__":
    check_database()
