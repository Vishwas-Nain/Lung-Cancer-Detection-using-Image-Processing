import hashlib
import logging
import re
from bson.objectid import ObjectId
from datetime import datetime
from database import get_db_connection

# Set up logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('app.log')
    ]
)
logger = logging.getLogger(__name__)

def hash_password(password):
    """Hash password using SHA256"""
    return hashlib.sha256(password.encode()).hexdigest()

def is_valid_email(email):
    """Basic email validation"""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

def create_user(username, email, password, role='user'):
    """
    Create a new user with enhanced validation and error handling
    Returns: (success: bool, message: str)
    """
    try:
        logger.info(f"Registration attempt - Username: {username}, Email: {email}")
        
        # Input validation
        if not all([username, email, password]):
            error_msg = "All fields are required"
            logger.error(error_msg)
            return False, error_msg
            
        # Validate email format
        if not is_valid_email(email):
            error_msg = "Please enter a valid email address"
            logger.error(error_msg)
            return False, error_msg
            
        db = get_db_connection()
        if db is None:
            error_msg = "Database connection failed. Please try again later."
            logger.error(error_msg)
            return False, error_msg
        
        # Check for existing username (case-insensitive)
        existing_username = db.users.find_one({
            'username': {'$regex': f'^{re.escape(username)}$', '$options': 'i'}
        })
        if existing_username:
            error_msg = f"Username '{username}' is already taken"
            logger.warning(error_msg)
            return False, error_msg
            
        # Check for existing email (case-insensitive)
        existing_email = db.users.find_one({
            'email': {'$regex': f'^{re.escape(email)}$', '$options': 'i'}
        })
        if existing_email:
            error_msg = f"Email '{email}' is already registered"
            logger.warning(error_msg)
            return False, error_msg
        
        # Create new user
        password_hash = hash_password(password)
        user_data = {
            'username': username,
            'email': email.lower(),  # Store email in lowercase
            'password_hash': password_hash,
            'role': role,
            'created_at': datetime.utcnow()
        }
        
        logger.debug(f"Attempting to insert user: {user_data}")
        
        try:
            result = db.users.insert_one(user_data)
            logger.debug(f"Insert result: {result.acknowledged}, Inserted ID: {result.inserted_id}")
            
            if not result.inserted_id:
                error_msg = "Failed to create user account. No document ID returned."
                logger.error(error_msg)
                return False, error_msg
                
            # Verify the user was actually inserted
            inserted_user = db.users.find_one({'_id': result.inserted_id})
            if not inserted_user:
                error_msg = "User account was not created. Please try again."
                logger.error(error_msg)
                return False, error_msg
                
            success_msg = f"Successfully registered user: {username} with ID: {result.inserted_id}"
            logger.info(success_msg)
            return True, "Registration successful! You can now log in."
            
        except Exception as e:
            error_msg = f"Database error during user creation: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return False, "An error occurred during registration. Please try again."
        
    except Exception as e:
        error_msg = "An unexpected error occurred during registration"
        logger.error(f"{error_msg}: {str(e)}", exc_info=True)
        return False, error_msg

def authenticate_user(username, password):
    """Authenticate user and return user data"""
    try:
        logger.info(f"Authentication attempt for user: {username}")
        
        if not username or not password:
            logger.warning("Missing username or password")
            return None
            
        db = get_db_connection()
        if db is None:
            logger.error("Database connection failed")
            return None
            
        # First, find the user by username (case-sensitive)
        user = db.users.find_one({'username': username})
        
        if not user:
            logger.warning(f"User not found: {username}")
            return None
            
        # Log the stored password hash for debugging
        logger.debug(f"Stored password hash for {username}: {user.get('password_hash')}")
        
        # Hash the provided password with the same method used during registration
        password_hash = hash_password(password)
        logger.debug(f"Computed password hash: {password_hash}")
        
        # Verify the password
        if user.get('password_hash') == password_hash:
            user_data = {
                'id': str(user['_id']),  # Convert ObjectId to string
                'username': user['username'],
                'email': user['email'],
                'role': user.get('role', 'user')
            }
            logger.info(f"Authentication successful for user: {username}")
            return user_data
        else:
            logger.warning(f"Invalid password for user: {username}")
            return None
        
    except Exception as e:
        logger.error(f"Authentication error: {str(e)}", exc_info=True)
        return None

def get_user_role(user_id):
    """Get user role by ID"""
    try:
        db = get_db_connection()
        if not db:
            return None
            
        user = db.users.find_one(
            {'_id': ObjectId(user_id)},
            {'role': 1}  # Only fetch the role field
        )
        
        return user.get('role') if user else None
        
    except Exception as e:
        print(f"Error getting user role: {e}")
        return None
