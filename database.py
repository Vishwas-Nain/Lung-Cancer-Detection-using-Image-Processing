from pymongo import MongoClient, errors
import os
import logging
import hashlib
from datetime import datetime
import json
from bson.binary import Binary
from bson.objectid import ObjectId

# Set up logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

def get_db_connection():
    """Get MongoDB database connection with error handling"""
    try:
        mongo_uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
        db_name = os.getenv("MONGODB_DB", "lung_cancer_db")
        
        # Set connection parameters
        client = MongoClient(
            mongo_uri,
            serverSelectionTimeoutMS=5000,  # 5 second timeout for server selection
            socketTimeoutMS=30000,         # 30 second socket timeout
            connectTimeoutMS=10000,        # 10 second connection timeout
            connect=False,                 # Don't connect on init
            maxPoolSize=100,               # Maximum number of connections
            minPoolSize=1,                 # Minimum number of connections
            retryWrites=True,              # Enable retryable writes
            retryReads=True,              # Enable retryable reads
            w='majority'                  # Write concern
        )
        
        # Test the connection with a simple command
        client.admin.command('ping')
        
        # Get the database
        db = client[db_name]
        
        logger.info(f"Successfully connected to MongoDB: {db_name}")
        return db
        
    except errors.ServerSelectionTimeoutError as err:
        logger.error(f"MongoDB connection timeout: {err}")
        return None
    except errors.ConnectionFailure as err:
        logger.error(f"MongoDB connection failed: {err}")
        return None
    except errors.PyMongoError as err:
        logger.error(f"MongoDB error: {err}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error connecting to MongoDB: {e}")
        return None

def init_database():
    """Initialize MongoDB collections with validation if they don't exist"""
    try:
        db = get_db_connection()
        if db is None:
            logger.error("Failed to connect to database")
            return False

        # Create collections if they don't exist
        collections = ['users', 'medical_images', 'analysis_results']
        existing_collections = db.list_collection_names()
        
        for collection in collections:
            if collection not in existing_collections:
                logger.info(f"Creating collection: {collection}")
                db.create_collection(collection)

        # Create indexes with error handling
        try:
            # Create indexes if they don't exist
            users_indexes = [index['key'].keys()[0] for index in db.users.list_indexes()]
            
            if 'username_1' not in users_indexes:
                db.users.create_index([('username', 1)], unique=True, name='username_1')
            if 'email_1' not in users_indexes:
                db.users.create_index([('email', 1)], unique=True, name='email_1')
                
            medical_images_indexes = [index['key'].keys()[0] for index in db.medical_images.list_indexes()]
            if 'user_id_1' not in medical_images_indexes:
                db.medical_images.create_index([('user_id', 1)], name='user_id_1')
                
            analysis_results_indexes = [index['key'].keys()[0] for index in db.analysis_results.list_indexes()]
            if 'image_id_1' not in analysis_results_indexes:
                db.analysis_results.create_index([('image_id', 1)], name='image_id_1')
            if 'user_id_1' not in analysis_results_indexes:
                db.analysis_results.create_index([('user_id', 1)], name='user_id_1')
            
            # Create a default admin user if no users exist
            if db.users.count_documents({}) == 0:
                password_hash = hashlib.sha256('admin123'.encode()).hexdigest()
                db.users.insert_one({
                    'username': 'admin',
                    'email': 'admin@lungscanai.com',
                    'password_hash': password_hash,
                    'role': 'admin',
                    'created_at': datetime.utcnow()
                })
                logger.info("Created default admin user: admin / admin123")
                
        except Exception as e:
            logger.error(f"Error creating indexes: {e}", exc_info=True)
            return False
            
        return True
        
    except Exception as e:
        logger.error(f"Error initializing database: {e}", exc_info=True)
        return False

def store_image(user_id, filename, image_data, image_type, file_size):
    """Store medical image in database"""
    try:
        db = get_db_connection()
        if db is None:
            logger.error("Failed to connect to database")
            return None
        
        # Convert image data to bytes if it's not already
        if not isinstance(image_data, bytes):
            if hasattr(image_data, 'read'):
                # If it's a file-like object, read its content
                image_data = image_data.read()
            elif isinstance(image_data, str):
                # If it's a base64 string, decode it
                import base64
                if ';base64,' in image_data:
                    image_data = image_data.split(';base64,')[-1]
                image_data = base64.b64decode(image_data)
        
        # Convert to Binary for MongoDB
        binary_data = Binary(image_data)
        
        image_doc = {
            'user_id': user_id,
            'filename': filename,
            'image_data': binary_data,
            'image_type': image_type,
            'file_size': file_size,
            'upload_date': datetime.utcnow()
        }
        
        result = db.medical_images.insert_one(image_doc)
        logger.info(f"Successfully stored image {filename} for user {user_id}")
        return str(result.inserted_id)
        
    except Exception as e:
        logger.error(f"Error storing image: {str(e)}", exc_info=True)
        return None

def store_analysis_result(image_id, user_id, prediction, confidence_score, detailed_results, processing_time):
    """Store analysis result in database"""
    try:
        db = get_db_connection()
        if db is None:
            logger.error("Failed to connect to database")
            return None
        
        result_doc = {
            'image_id': image_id,
            'user_id': user_id,
            'prediction': prediction,
            'confidence_score': confidence_score,
            'detailed_results': detailed_results,
            'processing_time': processing_time,
            'analysis_date': datetime.utcnow()
        }
        
        result = db.analysis_results.insert_one(result_doc)
        return str(result.inserted_id)
        
    except Exception as e:
        print(f"Error storing analysis result: {e}")
        return None

def get_user_images(user_id):
    """Get all images for a specific user"""
    try:
        db = get_db_connection()
        if db is None:
            logger.error("Failed to connect to database")
            return []
        
        # Aggregate to join medical_images with analysis_results
        pipeline = [
            {
                '$match': {'user_id': user_id}
            },
            {
                '$lookup': {
                    'from': 'analysis_results',
                    'localField': '_id',
                    'foreignField': 'image_id',
                    'as': 'analysis'
                }
            },
            {
                '$unwind': {'path': '$analysis', 'preserveNullAndEmptyArrays': True}
            },
            {
                '$project': {
                    '_id': {'$toString': '$_id'},
                    'filename': 1,
                    'upload_date': 1,
                    'image_type': 1,
                    'file_size': 1,
                    'prediction': '$analysis.prediction',
                    'confidence_score': '$analysis.confidence_score',
                    'analysis_date': '$analysis.analysis_date'
                }
            },
            {
                '$sort': {'upload_date': -1}
            }
        ]
        
        results = list(db.medical_images.aggregate(pipeline))
        return results
        
    except Exception as e:
        print(f"Error getting user images: {e}")
        return []

def get_all_users():
    """Get all users (admin function)"""
    try:
        db = get_db_connection()
        if db is None:
            logger.error("Failed to connect to database")
            return []
        
        users = db.users.find(
            {},
            {'password_hash': 0}  # Exclude password hash from results
        ).sort('created_at', -1)
        
        # Convert ObjectId to string for JSON serialization
        result = []
        for user in users:
            user['_id'] = str(user['_id'])
            result.append(user)
            
        return result
        
    except Exception as e:
        print(f"Error getting users: {e}")
        return []

def get_all_images():
    """Get all images across all users (admin function)"""
    try:
        db = get_db_connection()
        if db is None:
            logger.error("Failed to connect to database")
            return []
        
        # Aggregate to join medical_images with users and analysis_results
        pipeline = [
            {
                '$lookup': {
                    'from': 'users',
                    'localField': 'user_id',
                    'foreignField': '_id',
                    'as': 'user'
                }
            },
            {'$unwind': '$user'},
            {
                '$lookup': {
                    'from': 'analysis_results',
                    'localField': '_id',
                    'foreignField': 'image_id',
                    'as': 'analysis'
                }
            },
            {'$unwind': {'path': '$analysis', 'preserveNullAndEmptyArrays': True}},
            {
                '$project': {
                    '_id': {'$toString': '$_id'},
                    'username': '$user.username',
                    'filename': 1,
                    'upload_date': 1,
                    'image_type': 1,
                    'prediction': '$analysis.prediction',
                    'confidence_score': '$analysis.confidence_score',
                    'analysis_date': '$analysis.analysis_date'
                }
            },
            {'$sort': {'upload_date': -1}}
        ]
        
        results = list(db.medical_images.aggregate(pipeline))
        return results
        
    except Exception as e:
        print(f"Error getting all images: {e}")
        return []

def get_image_data(image_id):
    """Get image data by ID"""
    try:
        db = get_db_connection()
        if not db:
            return None
        
        # Convert string ID to ObjectId
        from bson.objectid import ObjectId
        
        result = db.medical_images.find_one(
            {'_id': ObjectId(image_id)},
            {'image_data': 1, 'filename': 1, 'image_type': 1}
        )
        
        if result:
            # Convert ObjectId to string for the ID
            result['_id'] = str(result['_id'])
            return (
                result.get('image_data'),
                result.get('filename'),
                result.get('image_type')
            )
        return None
        
    except Exception as e:
        print(f"Error getting image data: {e}")
        return None
