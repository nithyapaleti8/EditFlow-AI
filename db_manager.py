import logging
import os
import json
from typing import Dict, Optional, List
import pymongo
from pymongo import MongoClient

# Setup logger
logger = logging.getLogger("DBManager")

class DBManager:
    def __init__(self, uri=None):
        self.db = None
        self.client = None
        try:
            # Use Environment Variable or fallback
            mongo_uri = uri or os.environ.get("MONGO_URI")
            
            if not mongo_uri:
                # Try loading from a local config if available (dev mode)
                if os.path.exists("secrets.json"):
                    with open("secrets.json", 'r') as f:
                        secrets = json.load(f)
                        mongo_uri = secrets.get("MONGO_URI")
            
            if mongo_uri:
                # Connect to MongoDB Atlas
                self.client = MongoClient(mongo_uri)
                # Database name (can be anything, e.g., 'ai_video_studio')
                self.db = self.client.get_database("ai_video_studio")
                
                # Test connection
                self.client.admin.command('ping')
                logger.info("Connected to MongoDB successfully.")
            else:
                logger.error("MONGO_URI environment variable is missing. Database disabled.")
                
        except Exception as e:
            logger.error(f"Failed to initialize MongoDB: {e}")
            self.db = None
            self.client = None

    # --- USER MANAGEMENT ---
    
    def get_user(self, email: str) -> Optional[Dict]:
        if self.db is None: return None
        try:
            user = self.db.users.find_one({"email": email})
            if user:
                user.pop('_id', None)
            return user
        except Exception as e:
            logger.error(f"Failed to get user {email}: {e}")
            return None

    def create_user(self, email: str, data: Dict) -> bool:
        if self.db is None: return False
        try:
            if self.get_user(email):
                logger.warning(f"User {email} already exists.")
                return False
                
            self.db.users.insert_one(data)
            logger.info(f"Created user: {email}")
            return True
        except Exception as e:
            logger.error(f"Failed to create user {email}: {e}")
            return False

    def update_user(self, email: str, updates: Dict) -> bool:
        if self.db is None: return False
        try:
            result = self.db.users.update_one(
                {"email": email},
                {"$set": updates}
            )
            if result.modified_count > 0:
                logger.info(f"Updated user: {email}")
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to update user {email}: {e}")
            return False

    # --- PROJECT MANAGEMENT ---

    def save_project(self, project_id: str, data: Dict) -> bool:
        if self.db is None: return False
        try:
            self.db.projects.replace_one(
                {"id": project_id},
                data,
                upsert=True
            )
            logger.info(f"Saved project: {project_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to save project {project_id}: {e}")
            return False

    def get_project(self, project_id: str) -> Optional[Dict]:
        if self.db is None: return None
        try:
            project = self.db.projects.find_one({"id": project_id})
            if project:
                project.pop('_id', None)
            return project
        except Exception as e:
            logger.error(f"Failed to get project {project_id}: {e}")
            return None

    def delete_project(self, project_id: str) -> bool:
        if self.db is None: return False
        try:
            result = self.db.projects.delete_one({"id": project_id})
            if result.deleted_count > 0:
                logger.info(f"Deleted project: {project_id}")
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to delete project {project_id}: {e}")
            return False

    def get_user_projects(self, email: str) -> List[Dict]:
        if self.db is None: return []
        try:
            cursor = self.db.projects.find({"owner": email}).sort("last_modified", pymongo.DESCENDING)
            projects = []
            for doc in cursor:
                doc.pop('_id', None)
                projects.append(doc)
            return projects
        except Exception as e:
            logger.error(f"Failed to list projects for {email}: {e}")
            return []
