from database import get_db_connection, init_database
from auth import create_user
import logging

# Set up logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

def test_connection():
    print("Testing database connection...")
    try:
        db = get_db_connection()
        if db is not None:
            print("✅ Successfully connected to MongoDB!")
            return True
        else:
            print("❌ Failed to connect to MongoDB")
            return False
    except Exception as e:
        print(f"❌ Error connecting to MongoDB: {str(e)}")
        return False

def test_user_creation():
    print("\nTesting user creation...")
    success, message = create_user(
        username="testuser",
        email="test@example.com",
        password="test123",
        role="user"
    )
    if success:
        print(f"✅ {message}")
    else:
        print(f"❌ {message}")
    return success

if __name__ == "__main__":
    print("=== Testing Database Connection ===")
    if test_connection():
        print("\n=== Initializing Database ===")
        if init_database():
            print("✅ Database initialized successfully")
            test_user_creation()
        else:
            print("❌ Failed to initialize database")
