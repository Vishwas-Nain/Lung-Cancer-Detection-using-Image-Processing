from database import get_db_connection

def list_users():
    print("=== List of Users ===\n")
    db = get_db_connection()
    if db is None:
        print("❌ Could not connect to database")
        return
    
    users = db.users.find()
    count = 0
    
    for user in users:
        count += 1
        print(f"User #{count}")
        print(f"ID: {user.get('_id')}")
        print(f"Username: {user.get('username')}")
        print(f"Email: {user.get('email')}")
        print(f"Role: {user.get('role')}")
        print(f"Created At: {user.get('created_at')}")
        print("-" * 50)
    
    if count == 0:
        print("No users found in the database.")
    else:
        print(f"\nTotal users: {count}")

if __name__ == "__main__":
    list_users()
