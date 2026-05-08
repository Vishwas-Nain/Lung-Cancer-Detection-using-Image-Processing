import sys
from auth import create_user

def test_register(username, email, password, role='user'):
    print(f"Attempting to register user: {username} ({email})")
    success, message = create_user(username, email, password, role)
    if success:
        print(f"✅ Success: {message}")
    else:
        print(f"❌ Error: {message}")
    return success

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python test_register.py <username> <email> <password> [role]")
        sys.exit(1)
        
    username = sys.argv[1]
    email = sys.argv[2]
    password = sys.argv[3]
    role = sys.argv[4] if len(sys.argv) > 4 else 'user'
    
    test_register(username, email, password, role)
