"""
New Database Manager - Handles database connections and basic operations
Works with 2-table design: users and daily_exercise_tracking
"""
import psycopg2
from psycopg2 import pool
from datetime import datetime, date
from config import Config

class ConnectionWrapper:
    """Wrapper to ensure connections are returned to pool"""
    def __init__(self, connection, pool):
        self.connection = connection
        self.pool = pool
    
    def __enter__(self):
        return self.connection
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            try:
                self.connection.rollback()
            except:
                pass
        # Return connection to pool
        self.pool.putconn(self.connection)
        return False
    
    def cursor(self):
        return self.connection.cursor()
    
    def commit(self):
        return self.connection.commit()
    
    def rollback(self):
        return self.connection.rollback()
    
class DatabaseManager:
    """Manages database connections and basic operations"""
    
    def __init__(self):
        """Initialize database connection pool"""
        self.connection_pool = None
        self.init_connection_pool()
    
    def init_connection_pool(self):
        """Initialize connection pool"""
        try:
            # Increase pool size from 10 to 20
            self.connection_pool = psycopg2.pool.SimpleConnectionPool(
                1, 20,  # ← Increased from 10 to 20
                **Config.DATABASE_CONFIG
            )
            if self.connection_pool:
                print("✅ Database connection pool initialized (20 connections)")
        except Exception as e:
            print(f"❌ Error initializing connection pool: {e}")
            self.connection_pool = None

    def test_connection(self):
        """Test if database connection is available"""
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute("SELECT 1")
                    result = cursor.fetchone()
                    return result is not None
        except Exception as e:
            print(f"[DB-TEST] Connection test failed: {e}")
            return False
        
    def get_connection(self):
        """Get connection from pool with auto-return context manager"""
        if self.connection_pool:
            conn = self.connection_pool.getconn()
            return ConnectionWrapper(conn, self.connection_pool)  # ← Returns wrapper
        return None
    
    def return_connection(self, conn):
        """Return connection to pool (for manual management)"""
        if self.connection_pool and conn:
            self.connection_pool.putconn(conn)
    
    def close_all_connections(self):
        """Close all connections in pool"""
        if self.connection_pool:
            self.connection_pool.closeall()
            print("🔌 Database connections closed")
    
    # ============ USER OPERATIONS ============
    
    def upsert_user(self, global_id, **user_data):
        """Insert or update user information"""
        conn = None
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            # Check if user exists
            cursor.execute("SELECT id FROM users WHERE global_id = %s", (global_id,))
            exists = cursor.fetchone()
            
            if exists:
                # Update existing user
                update_fields = []
                values = []
                
                field_mapping = {
                    'first_name': 'first_name',
                    'last_name': 'last_name',
                    'email': 'email',
                    'phone': 'phone',
                    'date_of_birth': 'date_of_birth',
                    'gender': 'gender',
                    'fitness_goal': 'fitness_goal',
                    'fitness_stage': 'fitness_stage',
                    'medical_conditions': 'medical_conditions',
                    'gym_id': 'gym_id',
                    'face_images_directory': 'face_images_directory'
                }
                
                for key, db_field in field_mapping.items():
                    if key in user_data:
                        update_fields.append(f"{db_field} = %s")
                        values.append(user_data[key])
                
                if update_fields:
                    update_fields.append("updated_at = NOW()")
                    values.append(global_id)
                    
                    query = f"UPDATE users SET {', '.join(update_fields)} WHERE global_id = %s"
                    cursor.execute(query, values)
            else:
                # Insert new user
                cursor.execute("""
                    INSERT INTO users (
                        global_id, first_name, last_name, email, phone, date_of_birth,
                        gender, fitness_goal, fitness_stage, medical_conditions, 
                        gym_id, face_images_directory
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """, (
                    global_id,
                    user_data.get('first_name'),
                    user_data.get('last_name'),
                    user_data.get('email'),
                    user_data.get('phone'),
                    user_data.get('date_of_birth'),
                    user_data.get('gender'),
                    user_data.get('fitness_goal'),
                    user_data.get('fitness_stage'),
                    user_data.get('medical_conditions'),
                    user_data.get('gym_id'),
                    user_data.get('face_images_directory')
                ))
            
            conn.commit()
            cursor.close()
            
        except Exception as e:
            print(f"❌ Error upserting user {global_id}: {e}")
            if conn:
                conn.rollback()
        finally:
            if conn:
                self.return_connection(conn)
    
    def get_user(self, global_id):
        """Get user information"""
        conn = None
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT global_id, first_name, last_name, email, phone, date_of_birth,
                       gender, fitness_goal, fitness_stage, medical_conditions,
                       gym_id, face_images_directory, created_at
                FROM users WHERE global_id = %s
            """, (global_id,))
            
            result = cursor.fetchone()
            cursor.close()
            
            if result:
                return {
                    'global_id': result[0],
                    'first_name': result[1],
                    'last_name': result[2],
                    'email': result[3],
                    'phone': result[4],
                    'date_of_birth': result[5],
                    'gender': result[6],
                    'fitness_goal': result[7],
                    'fitness_stage': result[8],
                    'medical_conditions': result[9],
                    'gym_id': result[10],
                    'face_images_directory': result[11],
                    'created_at': result[12]
                }
            return None
            
        except Exception as e:
            print(f"❌ Error getting user {global_id}: {e}")
            return None
        finally:
            if conn:
                self.return_connection(conn)
    
    # ============ EXERCISE TRACKING OPERATIONS ============
    
    def upsert_daily_exercise(self, global_id, camera_id, exercise_date, exercise_data):
        """
        Insert or update daily exercise tracking
        
        Args:
            global_id: User's global ID
            camera_id: Camera identifier
            exercise_date: Date of exercise (date object)
            exercise_data: Dict with exercise columns and values
        """
        conn = None
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            # Check if record exists
            cursor.execute("""
                SELECT id FROM daily_exercise_tracking 
                WHERE global_id = %s AND camera_id = %s AND exercise_date = %s
            """, (global_id, camera_id, exercise_date))
            exists = cursor.fetchone()
            
            # All possible exercise columns
            exercise_columns = [
                'total_steps', 'step_calories',
                'biceps_reps', 'triceps_reps', 'shoulders_reps', 'chest_reps', 'back_reps', 'arm_calories',
                'quadriceps_reps', 'hip_flexors_reps', 'calves_reps', 'adductors_reps', 'leg_calories',
                'pushup_chest_reps', 'pushup_calories',
                'total_exercise_reps', 'total_calories'
            ]
            
            if exists:
                # Update existing record
                update_fields = []
                values = []
                
                for col in exercise_columns:
                    if col in exercise_data:
                        update_fields.append(f"{col} = %s")
                        values.append(exercise_data[col])
                
                if update_fields:
                    update_fields.append("updated_at = NOW()")
                    values.extend([global_id, camera_id, exercise_date])
                    
                    query = f"""
                        UPDATE daily_exercise_tracking 
                        SET {', '.join(update_fields)}
                        WHERE global_id = %s AND camera_id = %s AND exercise_date = %s
                    """
                    cursor.execute(query, values)
            else:
                # Insert new record
                columns = ['global_id', 'camera_id', 'exercise_date']
                values = [global_id, camera_id, exercise_date]
                placeholders = ['%s', '%s', '%s']
                
                for col in exercise_columns:
                    if col in exercise_data:
                        columns.append(col)
                        values.append(exercise_data[col])
                        placeholders.append('%s')
                
                query = f"""
                    INSERT INTO daily_exercise_tracking ({', '.join(columns)})
                    VALUES ({', '.join(placeholders)})
                """
                cursor.execute(query, values)
            
            conn.commit()
            cursor.close()
            
        except Exception as e:
            print(f"❌ Error upserting exercise data for {global_id}-{camera_id}: {e}")
            if conn:
                conn.rollback()
        finally:
            if conn:
                self.return_connection(conn)
    
    def get_daily_exercise(self, global_id, camera_id, exercise_date):
        """Get daily exercise data for a user"""
        conn = None
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT * FROM daily_exercise_tracking 
                WHERE global_id = %s AND camera_id = %s AND exercise_date = %s
            """, (global_id, camera_id, exercise_date))
            
            result = cursor.fetchone()
            cursor.close()
            
            if result:
                column_names = [desc[0] for desc in cursor.description]
                return dict(zip(column_names, result))
            return None
            
        except Exception as e:
            print(f"❌ Error getting exercise data: {e}")
            return None
        finally:
            if conn:
                self.return_connection(conn)
    
    def get_user_exercise_summary(self, global_id, start_date=None, end_date=None):
        """Get exercise summary for a user"""
        conn = None
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            query = """
                SELECT 
                    exercise_date,
                    SUM(total_steps) as total_steps,
                    SUM(total_exercise_reps) as total_reps,
                    SUM(total_calories) as total_calories,
                    SUM(biceps_reps + triceps_reps + shoulders_reps + chest_reps + back_reps) as arm_reps,
                    SUM(quadriceps_reps + hip_flexors_reps + calves_reps + adductors_reps) as leg_reps,
                    SUM(pushup_chest_reps) as pushup_reps
                FROM daily_exercise_tracking
                WHERE global_id = %s
            """
            
            params = [global_id]
            
            if start_date:
                query += " AND exercise_date >= %s"
                params.append(start_date)
            if end_date:
                query += " AND exercise_date <= %s"
                params.append(end_date)
            
            query += " GROUP BY exercise_date ORDER BY exercise_date DESC"
            
            cursor.execute(query, params)
            results = cursor.fetchall()
            cursor.close()
            
            summary = []
            for row in results:
                summary.append({
                    'date': row[0],
                    'steps': row[1],
                    'total_reps': row[2],
                    'calories': row[3],
                    'arm_reps': row[4],
                    'leg_reps': row[5],
                    'pushup_reps': row[6]
                })
            
            return summary
            
        except Exception as e:
            print(f"❌ Error getting exercise summary: {e}")
            return []
        finally:
            if conn:
                self.return_connection(conn)
    
    # ============ UTILITY OPERATIONS ============
    
    def get_all_users(self):
        """Get all users"""
        conn = None
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT global_id, first_name, last_name, email 
                FROM users 
                WHERE is_active = TRUE
                ORDER BY global_id
            """)
            
            results = cursor.fetchall()
            cursor.close()
            
            users = []
            for row in results:
                users.append({
                    'global_id': row[0],
                    'first_name': row[1],
                    'last_name': row[2],
                    'email': row[3]
                })
            
            return users
            
        except Exception as e:
            print(f"❌ Error getting all users: {e}")
            return []
        finally:
            if conn:
                self.return_connection(conn)
    
    def get_leaderboard(self, exercise_date=None):
        """Get leaderboard for a specific date"""
        conn = None
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            if exercise_date is None:
                exercise_date = date.today()
            
            cursor.execute("""
                SELECT * FROM daily_leaderboard 
                WHERE exercise_date = %s
                ORDER BY daily_rank
                LIMIT 50
            """, (exercise_date,))
            
            results = cursor.fetchall()
            cursor.close()
            
            leaderboard = []
            for row in results:
                leaderboard.append({
                    'global_id': row[0],
                    'name': row[1],
                    'date': row[2],
                    'steps': row[3],
                    'reps': row[4],
                    'calories': row[5],
                    'cameras': row[6],
                    'rank': row[7]
                })
            
            return leaderboard
            
        except Exception as e:
            print(f"❌ Error getting leaderboard: {e}")
            return []
        finally:
            if conn:
                self.return_connection(conn)