# reset_db.py
from pymongo import MongoClient
import os
import hashlib
from datetime import datetime

def reset_database():
    try:
        # Connect to MongoDB
        mongo_uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
        db_name = os.getenv("MONGODB_DB", "lung_cancer_db")
        
        client = MongoClient(mongo_uri)
        db = client[db_name]
        
        # Drop all collections to start fresh
        for collection in ['users', 'medical_images', 'analysis_results']:
            if collection in db.list_collection_names():
                db[collection].drop()
                print(f"Dropped collection: {collection}")
        
        # Recreate collections
        db.create_collection('users')
        db.create_collection('medical_images')
        db.create_collection('analysis_results')
        print("Created fresh collections")
        
        # Create indexes
        db.users.create_index([('username', 1)], unique=True)
        db.users.create_index([('email', 1)], unique=True)
        db.medical_images.create_index([('user_id', 1)])
        db.analysis_results.create_index([('image_id', 1)])
        db.analysis_results.create_index([('user_id', 1)])
        print("Created indexes")
        
        print("\nDatabase has been reset successfully!")
        print("Please register a new user to get started.")
        
    except Exception as e:
        print(f"Error resetting database: {e}")
        return False
    return True

if __name__ == "__main__":
    reset_database()