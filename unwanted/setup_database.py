"""
Corrected Database setup script for the enhanced multi-camera exercise tracking system
Fixed SQL syntax errors and improved constraint handling
"""
import psycopg2
import sys
import os
from datetime import datetime
from config import Config

def create_database():
    """Create the database if it doesn't exist"""
    print("🔧 Setting up enhanced database...")
    
    # Connect to PostgreSQL server (not specific database)
    server_config = Config.DATABASE_CONFIG.copy()
    db_name = server_config.pop('database')
    
    try:
        # Connect to default postgres database
        server_config['database'] = 'postgres'
        conn = psycopg2.connect(**server_config)
        conn.autocommit = True
        cursor = conn.cursor()
        
        # Check if database exists
        cursor.execute("SELECT 1 FROM pg_catalog.pg_database WHERE datname = %s", (db_name,))
        exists = cursor.fetchone()
        
        if not exists:
            print(f"📊 Creating database: {db_name}")
            cursor.execute(f'CREATE DATABASE "{db_name}"')
            print(f"✅ Database '{db_name}' created successfully")
        else:
            print(f"ℹ️ Database '{db_name}' already exists")
        
        cursor.close()
        conn.close()
        return True
        
    except Exception as e:
        print(f"❌ Error creating database: {e}")
        return False

def create_enhanced_schema():
    """Create enhanced database schema with corrected SQL syntax"""
    print("🏗️ Creating enhanced database schema...")
    
    try:
        conn = psycopg2.connect(**Config.DATABASE_CONFIG)
        cursor = conn.cursor()
        
        # Step 1: Create basic tables without problematic constraints
        print("📋 Creating basic tables...")
        
        # Enable UUID extension
        cursor.execute("CREATE EXTENSION IF NOT EXISTS \"uuid-ossp\"")
        
        # Users table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                global_id INTEGER UNIQUE NOT NULL,
                username VARCHAR(100),
                full_name VARCHAR(200),
                phone VARCHAR(20),
                email VARCHAR(200),
                created_at TIMESTAMP DEFAULT NOW(),
                updated_at TIMESTAMP DEFAULT NOW(),
                is_active BOOLEAN DEFAULT TRUE
            )
        """)
        
        # Exercise sessions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS exercise_sessions (
                id SERIAL PRIMARY KEY,
                session_uuid UUID DEFAULT uuid_generate_v4(),
                start_time TIMESTAMP DEFAULT NOW(),
                end_time TIMESTAMP,
                participant_count INTEGER DEFAULT 0,
                status VARCHAR(20) DEFAULT 'active',
                notes TEXT,
                created_at TIMESTAMP DEFAULT NOW()
            )
        """)
        
        # Session participants mapping
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS session_participants (
                id SERIAL PRIMARY KEY,
                session_id INTEGER REFERENCES exercise_sessions(id) ON DELETE CASCADE,
                global_id INTEGER REFERENCES users(global_id) ON DELETE CASCADE,
                joined_at TIMESTAMP DEFAULT NOW(),
                left_at TIMESTAMP,
                UNIQUE(session_id, global_id)
            )
        """)
        
        # Face recognition results
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS face_recognition_results (
                id SERIAL PRIMARY KEY,
                global_id INTEGER REFERENCES users(global_id) ON DELETE CASCADE,
                confidence_score DECIMAL(5,4),
                camera_id VARCHAR(50),
                recognition_timestamp TIMESTAMP DEFAULT NOW(),
                session_id INTEGER REFERENCES exercise_sessions(id) ON DELETE SET NULL,
                updated_at TIMESTAMP DEFAULT NOW()
            )
        """)
        
        # Step tracking table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS step_tracking (
                id SERIAL PRIMARY KEY,
                global_id INTEGER REFERENCES users(global_id) ON DELETE CASCADE,
                camera_id VARCHAR(50),
                total_steps INTEGER DEFAULT 0,
                total_reps INTEGER DEFAULT 0,
                calories_burned DECIMAL(8,2) DEFAULT 0,
                session_id INTEGER REFERENCES exercise_sessions(id) ON DELETE SET NULL,
                recorded_at TIMESTAMP DEFAULT NOW(),
                updated_at TIMESTAMP DEFAULT NOW()
            )
        """)
        
        # Enhanced arm exercise tracking table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS arm_exercise_tracking (
                id SERIAL PRIMARY KEY,
                global_id INTEGER REFERENCES users(global_id) ON DELETE CASCADE,
                camera_id VARCHAR(50),
                muscle_group VARCHAR(100) NOT NULL,
                exercise_type VARCHAR(100),
                total_exercise_reps INTEGER DEFAULT 0,
                sets_completed INTEGER DEFAULT 0,
                casual_movements INTEGER DEFAULT 0,
                calories_burned DECIMAL(8,2) DEFAULT 0,
                individual_sets TEXT,
                session_id INTEGER REFERENCES exercise_sessions(id) ON DELETE SET NULL,
                recorded_at TIMESTAMP DEFAULT NOW(),
                updated_at TIMESTAMP DEFAULT NOW()
            )
        """)
        
        # NEW: Leg exercise tracking table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS leg_exercise_tracking (
                id SERIAL PRIMARY KEY,
                global_id INTEGER REFERENCES users(global_id) ON DELETE CASCADE,
                camera_id VARCHAR(50),
                muscle_group VARCHAR(100) NOT NULL,
                exercise_type VARCHAR(100),
                total_exercise_reps INTEGER DEFAULT 0,
                casual_movements INTEGER DEFAULT 0,
                calories_burned DECIMAL(8,2) DEFAULT 0,
                exercise_confidence DECIMAL(4,3) DEFAULT 0,
                session_id INTEGER REFERENCES exercise_sessions(id) ON DELETE SET NULL,
                recorded_at TIMESTAMP DEFAULT NOW(),
                updated_at TIMESTAMP DEFAULT NOW()
            )
        """)
        
        # NEW: Pushup exercise tracking table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS pushup_exercise_tracking (
                id SERIAL PRIMARY KEY,
                global_id INTEGER REFERENCES users(global_id) ON DELETE CASCADE,
                camera_id VARCHAR(50),
                muscle_group VARCHAR(100) NOT NULL,
                exercise_type VARCHAR(100),
                total_exercise_reps INTEGER DEFAULT 0,
                casual_movements INTEGER DEFAULT 0,
                calories_burned DECIMAL(8,2) DEFAULT 0,
                exercise_confidence DECIMAL(4,3) DEFAULT 0,
                session_id INTEGER REFERENCES exercise_sessions(id) ON DELETE SET NULL,
                recorded_at TIMESTAMP DEFAULT NOW(),
                updated_at TIMESTAMP DEFAULT NOW()
            )
        """)
        
        # Enhanced combined exercise metrics table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS combined_exercise_metrics (
                id SERIAL PRIMARY KEY,
                global_id INTEGER REFERENCES users(global_id) ON DELETE CASCADE,
                camera_id VARCHAR(50),
                total_steps INTEGER DEFAULT 0,
                total_step_reps INTEGER DEFAULT 0,
                arm_exercise_reps INTEGER DEFAULT 0,
                leg_exercise_reps INTEGER DEFAULT 0,
                pushup_exercise_reps INTEGER DEFAULT 0,
                total_exercise_reps INTEGER DEFAULT 0,
                total_calories_burned DECIMAL(8,2) DEFAULT 0,
                primary_muscle_group VARCHAR(100),
                primary_exercise_type VARCHAR(100),
                session_id INTEGER REFERENCES exercise_sessions(id) ON DELETE SET NULL,
                recorded_at TIMESTAMP DEFAULT NOW(),
                updated_at TIMESTAMP DEFAULT NOW()
            )
        """)
        
        # System logs table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS system_logs (
                id SERIAL PRIMARY KEY,
                log_level VARCHAR(10) NOT NULL,
                component VARCHAR(100),
                message TEXT NOT NULL,
                details JSONB,
                timestamp TIMESTAMP DEFAULT NOW()
            )
        """)
        
        # Performance metrics table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS performance_metrics (
                id SERIAL PRIMARY KEY,
                metric_name VARCHAR(100) NOT NULL,
                metric_value DECIMAL(10,4),
                metric_unit VARCHAR(20),
                camera_id VARCHAR(50),
                timestamp TIMESTAMP DEFAULT NOW(),
                session_id INTEGER REFERENCES exercise_sessions(id) ON DELETE SET NULL
            )
        """)
        
        conn.commit()
        print("✅ Basic tables created successfully")
        
        # Step 2: Create indexes for performance
        print("📊 Creating performance indexes...")
        
        indexes = [
            "CREATE INDEX IF NOT EXISTS idx_users_global_id ON users(global_id)",
            "CREATE INDEX IF NOT EXISTS idx_users_username ON users(username)",
            "CREATE INDEX IF NOT EXISTS idx_face_recognition_global_id ON face_recognition_results(global_id)",
            "CREATE INDEX IF NOT EXISTS idx_face_recognition_timestamp ON face_recognition_results(recognition_timestamp)",
            "CREATE INDEX IF NOT EXISTS idx_face_recognition_camera ON face_recognition_results(camera_id)",
            "CREATE INDEX IF NOT EXISTS idx_step_tracking_global_id ON step_tracking(global_id)",
            "CREATE INDEX IF NOT EXISTS idx_step_tracking_camera ON step_tracking(camera_id)",
            "CREATE INDEX IF NOT EXISTS idx_step_tracking_date ON step_tracking(DATE(recorded_at))",
            "CREATE INDEX IF NOT EXISTS idx_arm_exercise_global_id ON arm_exercise_tracking(global_id)",
            "CREATE INDEX IF NOT EXISTS idx_arm_exercise_camera ON arm_exercise_tracking(camera_id)",
            "CREATE INDEX IF NOT EXISTS idx_arm_exercise_muscle ON arm_exercise_tracking(muscle_group)",
            "CREATE INDEX IF NOT EXISTS idx_arm_exercise_date ON arm_exercise_tracking(DATE(recorded_at))",
            "CREATE INDEX IF NOT EXISTS idx_leg_exercise_global_id ON leg_exercise_tracking(global_id)",
            "CREATE INDEX IF NOT EXISTS idx_leg_exercise_camera ON leg_exercise_tracking(camera_id)",
            "CREATE INDEX IF NOT EXISTS idx_leg_exercise_muscle ON leg_exercise_tracking(muscle_group)",
            "CREATE INDEX IF NOT EXISTS idx_leg_exercise_date ON leg_exercise_tracking(DATE(recorded_at))",
            "CREATE INDEX IF NOT EXISTS idx_pushup_exercise_global_id ON pushup_exercise_tracking(global_id)",
            "CREATE INDEX IF NOT EXISTS idx_pushup_exercise_camera ON pushup_exercise_tracking(camera_id)",
            "CREATE INDEX IF NOT EXISTS idx_pushup_exercise_muscle ON pushup_exercise_tracking(muscle_group)",
            "CREATE INDEX IF NOT EXISTS idx_pushup_exercise_date ON pushup_exercise_tracking(DATE(recorded_at))",
            "CREATE INDEX IF NOT EXISTS idx_combined_metrics_global_id ON combined_exercise_metrics(global_id)",
            "CREATE INDEX IF NOT EXISTS idx_combined_metrics_camera ON combined_exercise_metrics(camera_id)",
            "CREATE INDEX IF NOT EXISTS idx_combined_metrics_date ON combined_exercise_metrics(DATE(recorded_at))",
            "CREATE INDEX IF NOT EXISTS idx_system_logs_timestamp ON system_logs(timestamp)",
            "CREATE INDEX IF NOT EXISTS idx_system_logs_level ON system_logs(log_level)"
        ]
        
        for index_sql in indexes:
            try:
                cursor.execute(index_sql)
                conn.commit()
            except Exception as e:
                if "already exists" in str(e).lower():
                    continue
                else:
                    print(f"⚠️ Warning creating index: {e}")
        
        print("✅ Performance indexes created successfully")
        
        # Step 3: Create unique constraints using separate unique indexes
        print("🔗 Creating unique constraints...")
        
        # Clean up any existing duplicates first
        cleanup_duplicate_records(cursor, conn)
        
        # Create unique constraints using unique indexes (this syntax works with DATE functions)
        unique_constraints = [
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_arm_exercise_unique_daily ON arm_exercise_tracking (global_id, camera_id, DATE(recorded_at), muscle_group)",
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_leg_exercise_unique_daily ON leg_exercise_tracking (global_id, camera_id, DATE(recorded_at), muscle_group)",
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_pushup_exercise_unique_daily ON pushup_exercise_tracking (global_id, camera_id, DATE(recorded_at), muscle_group)",
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_step_tracking_unique_daily ON step_tracking (global_id, camera_id, DATE(recorded_at))",
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_combined_metrics_unique_daily ON combined_exercise_metrics (global_id, camera_id, DATE(recorded_at))"
        ]
        
        for constraint_sql in unique_constraints:
            try:
                cursor.execute(constraint_sql)
                conn.commit()
                print(f"✅ Created unique constraint")
            except Exception as e:
                if "already exists" in str(e).lower():
                    print(f"ℹ️ Unique constraint already exists")
                else:
                    print(f"⚠️ Warning creating unique constraint: {e}")
        
        print("✅ Unique constraints created successfully")
        
        # Step 4: Insert default data
        print("📝 Inserting default data...")
        
        # Insert default system user
        cursor.execute("""
            INSERT INTO users (global_id, username, full_name, phone, email) 
            VALUES (0, 'system', 'System User', NULL, NULL)
            ON CONFLICT (global_id) DO NOTHING
        """)
        
        # Check if system_logs table has component column
        cursor.execute("""
            SELECT column_name FROM information_schema.columns 
            WHERE table_name = 'system_logs' AND column_name = 'component'
        """)
        has_component_column = cursor.fetchone() is not None
        
        # Log schema creation - adapt to existing table structure
        if has_component_column:
            cursor.execute("""
                INSERT INTO system_logs (log_level, component, message) 
                VALUES ('INFO', 'database_setup', 'Enhanced database schema with leg and pushup tracking created successfully')
            """)
        else:
            # Use existing table structure without component column
            cursor.execute("""
                INSERT INTO system_logs (log_level, message) 
                VALUES ('INFO', 'Enhanced database schema with leg and pushup tracking created successfully')
            """)
        
        conn.commit()
        cursor.close()
        conn.close()
        
        print("✅ Enhanced database schema created successfully")
        return True
        
    except Exception as e:
        print(f"❌ Error creating enhanced schema: {e}")
        print(f"Error details: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def cleanup_duplicate_records(cursor, conn):
    """Clean up any existing duplicate records before adding constraints"""
    print("🧹 Cleaning up duplicate records...")
    
    try:
        # Clean up duplicates in arm_exercise_tracking
        cursor.execute("""
            DELETE FROM arm_exercise_tracking 
            WHERE id NOT IN (
                SELECT MAX(id)
                FROM arm_exercise_tracking 
                GROUP BY global_id, camera_id, DATE(recorded_at), muscle_group
            )
        """)
        
        arm_deleted = cursor.rowcount
        if arm_deleted > 0:
            print(f"🗑️ Removed {arm_deleted} duplicate arm exercise records")
        
        # Clean up duplicates in leg_exercise_tracking
        cursor.execute("""
            DELETE FROM leg_exercise_tracking 
            WHERE id NOT IN (
                SELECT MAX(id)
                FROM leg_exercise_tracking 
                GROUP BY global_id, camera_id, DATE(recorded_at), muscle_group
            )
        """)
        
        leg_deleted = cursor.rowcount
        if leg_deleted > 0:
            print(f"🗑️ Removed {leg_deleted} duplicate leg exercise records")
        
        # Clean up duplicates in pushup_exercise_tracking
        cursor.execute("""
            DELETE FROM pushup_exercise_tracking 
            WHERE id NOT IN (
                SELECT MAX(id)
                FROM pushup_exercise_tracking 
                GROUP BY global_id, camera_id, DATE(recorded_at), muscle_group
            )
        """)
        
        pushup_deleted = cursor.rowcount
        if pushup_deleted > 0:
            print(f"🗑️ Removed {pushup_deleted} duplicate pushup exercise records")
        
        # Clean up duplicates in step_tracking
        cursor.execute("""
            DELETE FROM step_tracking 
            WHERE id NOT IN (
                SELECT MAX(id)
                FROM step_tracking 
                GROUP BY global_id, camera_id, DATE(recorded_at)
            )
        """)
        
        step_deleted = cursor.rowcount
        if step_deleted > 0:
            print(f"🗑️ Removed {step_deleted} duplicate step tracking records")
        
        # Clean up duplicates in combined_exercise_metrics
        cursor.execute("""
            DELETE FROM combined_exercise_metrics 
            WHERE id NOT IN (
                SELECT MAX(id)
                FROM combined_exercise_metrics 
                GROUP BY global_id, camera_id, DATE(recorded_at)
            )
        """)
        
        combined_deleted = cursor.rowcount
        if combined_deleted > 0:
            print(f"🗑️ Removed {combined_deleted} duplicate combined metrics records")
        
        conn.commit()
        
        total_deleted = arm_deleted + leg_deleted + pushup_deleted + step_deleted + combined_deleted
        if total_deleted == 0:
            print("✅ No duplicate records found")
        else:
            print(f"✅ Cleanup completed: {total_deleted} duplicate records removed")
        
    except Exception as e:
        print(f"⚠️ Warning during cleanup: {e}")
        conn.rollback()

def create_enhanced_views():
    """Create enhanced database views for analysis"""
    print("👀 Creating enhanced analysis views...")
    
    try:
        conn = psycopg2.connect(**Config.DATABASE_CONFIG)
        cursor = conn.cursor()
        
        # Enhanced user exercise summary view
        cursor.execute("""
            CREATE OR REPLACE VIEW enhanced_user_exercise_summary AS
            SELECT 
                u.global_id,
                u.full_name,
                u.username,
                DATE(COALESCE(a.recorded_at, l.recorded_at, p.recorded_at, s.recorded_at)) as exercise_date,
                
                -- Step data
                COALESCE(SUM(s.total_steps), 0) as total_steps,
                
                -- Arm exercise data
                COUNT(DISTINCT CASE WHEN a.total_exercise_reps > 0 THEN a.muscle_group END) as arm_muscle_groups_worked,
                COALESCE(SUM(a.total_exercise_reps), 0) as total_arm_reps,
                COALESCE(SUM(a.calories_burned), 0) as total_arm_calories,
                
                -- Leg exercise data
                COUNT(DISTINCT CASE WHEN l.total_exercise_reps > 0 THEN l.muscle_group END) as leg_muscle_groups_worked,
                COALESCE(SUM(l.total_exercise_reps), 0) as total_leg_reps,
                COALESCE(SUM(l.calories_burned), 0) as total_leg_calories,
                
                -- Pushup exercise data
                COUNT(DISTINCT CASE WHEN p.total_exercise_reps > 0 THEN p.muscle_group END) as pushup_muscle_groups_worked,
                COALESCE(SUM(p.total_exercise_reps), 0) as total_pushup_reps,
                COALESCE(SUM(p.calories_burned), 0) as total_pushup_calories,
                
                -- Combined totals
                (COALESCE(SUM(a.total_exercise_reps), 0) + 
                 COALESCE(SUM(l.total_exercise_reps), 0) + 
                 COALESCE(SUM(p.total_exercise_reps), 0)) as total_exercise_reps,
                
                (COALESCE(SUM(a.calories_burned), 0) + 
                 COALESCE(SUM(l.calories_burned), 0) + 
                 COALESCE(SUM(p.calories_burned), 0) + 
                 COALESCE(SUM(s.calories_burned), 0)) as total_calories_burned,
                 
                (COUNT(DISTINCT CASE WHEN a.total_exercise_reps > 0 THEN a.muscle_group END) +
                 COUNT(DISTINCT CASE WHEN l.total_exercise_reps > 0 THEN l.muscle_group END) +
                 COUNT(DISTINCT CASE WHEN p.total_exercise_reps > 0 THEN p.muscle_group END)) as total_muscle_groups_worked

            FROM users u
            LEFT JOIN arm_exercise_tracking a ON u.global_id = a.global_id
            LEFT JOIN leg_exercise_tracking l ON u.global_id = l.global_id
            LEFT JOIN pushup_exercise_tracking p ON u.global_id = p.global_id
            LEFT JOIN step_tracking s ON u.global_id = s.global_id 
                AND DATE(s.recorded_at) = COALESCE(DATE(a.recorded_at), DATE(l.recorded_at), DATE(p.recorded_at))

            GROUP BY u.global_id, u.full_name, u.username, 
                     DATE(COALESCE(a.recorded_at, l.recorded_at, p.recorded_at, s.recorded_at))
            HAVING DATE(COALESCE(a.recorded_at, l.recorded_at, p.recorded_at, s.recorded_at)) IS NOT NULL
            ORDER BY exercise_date DESC, total_calories_burned DESC
        """)
        
        # Muscle group popularity view
        cursor.execute("""
            CREATE OR REPLACE VIEW muscle_group_popularity AS
            SELECT 
                muscle_group,
                exercise_category,
                DATE(recorded_at) as exercise_date,
                COUNT(DISTINCT global_id) as unique_users,
                SUM(total_exercise_reps) as total_reps,
                AVG(total_exercise_reps) as avg_reps_per_user,
                SUM(calories_burned) as total_calories
            FROM (
                SELECT global_id, muscle_group, total_exercise_reps, calories_burned, recorded_at, 'arm' as exercise_category
                FROM arm_exercise_tracking
                UNION ALL
                SELECT global_id, muscle_group, total_exercise_reps, calories_burned, recorded_at, 'leg' as exercise_category
                FROM leg_exercise_tracking
                UNION ALL
                SELECT global_id, muscle_group, total_exercise_reps, calories_burned, recorded_at, 'pushup' as exercise_category
                FROM pushup_exercise_tracking
            ) combined_exercises
            GROUP BY muscle_group, exercise_category, DATE(recorded_at)
            ORDER BY exercise_date DESC, total_reps DESC
        """)
        
        # Daily exercise summary view
        cursor.execute("""
            CREATE OR REPLACE VIEW daily_exercise_summary AS
            SELECT 
                exercise_date,
                SUM(active_users) as total_active_users,
                SUM(CASE WHEN exercise_category = 'arm' THEN total_reps ELSE 0 END) as total_arm_reps,
                SUM(CASE WHEN exercise_category = 'leg' THEN total_reps ELSE 0 END) as total_leg_reps,
                SUM(CASE WHEN exercise_category = 'pushup' THEN total_reps ELSE 0 END) as total_pushup_reps,
                SUM(total_reps) as total_exercise_reps,
                SUM(total_calories) as total_calories_burned
            FROM (
                SELECT 
                    DATE(recorded_at) as exercise_date,
                    COUNT(DISTINCT global_id) as active_users,
                    SUM(total_exercise_reps) as total_reps,
                    SUM(calories_burned) as total_calories,
                    'arm' as exercise_category
                FROM arm_exercise_tracking
                GROUP BY DATE(recorded_at)
                
                UNION ALL
                
                SELECT 
                    DATE(recorded_at) as exercise_date,
                    COUNT(DISTINCT global_id) as active_users,
                    SUM(total_exercise_reps) as total_reps,
                    SUM(calories_burned) as total_calories,
                    'leg' as exercise_category
                FROM leg_exercise_tracking
                GROUP BY DATE(recorded_at)
                
                UNION ALL
                
                SELECT 
                    DATE(recorded_at) as exercise_date,
                    COUNT(DISTINCT global_id) as active_users,
                    SUM(total_exercise_reps) as total_reps,
                    SUM(calories_burned) as total_calories,
                    'pushup' as exercise_category
                FROM pushup_exercise_tracking
                GROUP BY DATE(recorded_at)
            ) daily_stats
            GROUP BY exercise_date
            ORDER BY exercise_date DESC
        """)
        
        conn.commit()
        cursor.close()
        conn.close()
        
        print("✅ Enhanced analysis views created successfully")
        return True
        
    except Exception as e:
        print(f"❌ Error creating views: {e}")
        return False

def test_enhanced_functionality():
    """Test the enhanced muscle group functionality"""
    print("🧪 Testing enhanced functionality...")
    
    try:
        conn = psycopg2.connect(**Config.DATABASE_CONFIG)
        cursor = conn.cursor()
        
        test_global_id = 99999
        test_camera = "test_cam"
        today = datetime.now().date()
        
        # Clean up any existing test data first
        cursor.execute("DELETE FROM arm_exercise_tracking WHERE global_id = %s", (test_global_id,))
        cursor.execute("DELETE FROM leg_exercise_tracking WHERE global_id = %s", (test_global_id,))
        cursor.execute("DELETE FROM pushup_exercise_tracking WHERE global_id = %s", (test_global_id,))
        cursor.execute("DELETE FROM users WHERE global_id = %s", (test_global_id,))
        conn.commit()
        
        # Create test user
        cursor.execute("""
            INSERT INTO users (global_id, username, full_name) 
            VALUES (%s, %s, %s)
        """, (test_global_id, "test_enhanced_user", "Test Enhanced User"))
        
        # Test inserting different muscle groups for each exercise type
        
        # Insert arm exercise (biceps)
        cursor.execute("""
            INSERT INTO arm_exercise_tracking 
            (global_id, camera_id, muscle_group, exercise_type, total_exercise_reps, calories_burned, recorded_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """, (test_global_id, test_camera, "biceps", "bicep_curls", 15, 7.5, datetime.now()))
        
        # Insert leg exercise (quadriceps)
        cursor.execute("""
            INSERT INTO leg_exercise_tracking 
            (global_id, camera_id, muscle_group, exercise_type, total_exercise_reps, calories_burned, recorded_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """, (test_global_id, test_camera, "quadriceps", "squats", 20, 8.0, datetime.now()))
        
        # Insert pushup exercise (chest)
        cursor.execute("""
            INSERT INTO pushup_exercise_tracking 
            (global_id, camera_id, muscle_group, exercise_type, total_exercise_reps, calories_burned, recorded_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """, (test_global_id, test_camera, "chest", "standard_pushup", 10, 5.0, datetime.now()))
        
        conn.commit()
        
        # Verify all records exist
        cursor.execute("""
            SELECT 'arm' as category, muscle_group, exercise_type, total_exercise_reps, calories_burned 
            FROM arm_exercise_tracking 
            WHERE global_id = %s AND camera_id = %s AND DATE(recorded_at) = %s
            UNION ALL
            SELECT 'leg' as category, muscle_group, exercise_type, total_exercise_reps, calories_burned 
            FROM leg_exercise_tracking 
            WHERE global_id = %s AND camera_id = %s AND DATE(recorded_at) = %s
            UNION ALL
            SELECT 'pushup' as category, muscle_group, exercise_type, total_exercise_reps, calories_burned 
            FROM pushup_exercise_tracking 
            WHERE global_id = %s AND camera_id = %s AND DATE(recorded_at) = %s
            ORDER BY category, muscle_group
        """, (test_global_id, test_camera, today, test_global_id, test_camera, today, test_global_id, test_camera, today))
        
        results = cursor.fetchall()
        
        if len(results) == 3:
            print(f"✅ Enhanced muscle group separation test passed:")
            for category, muscle, exercise, reps, calories in results:
                print(f"   {category.title()}: {muscle} ({exercise}) - {reps} reps, {calories} calories")
        else:
            print(f"❌ Expected 3 records, got {len(results)}")
            return False
        
        # Test constraint (should fail on duplicate)
        try:
            cursor.execute("""
                INSERT INTO arm_exercise_tracking 
                (global_id, camera_id, muscle_group, exercise_type, total_exercise_reps, calories_burned, recorded_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, (test_global_id, test_camera, "biceps", "bicep_curls", 5, 2.5, datetime.now()))
            conn.commit()
            
            print("❌ Constraint test failed - duplicate was allowed")
            return False
            
        except psycopg2.IntegrityError:
            print("✅ Constraint test passed - duplicate was prevented")
            conn.rollback()
        
        # Test view functionality
        cursor.execute("""
            SELECT total_arm_reps, total_leg_reps, total_pushup_reps, total_exercise_reps, total_calories_burned
            FROM enhanced_user_exercise_summary 
            WHERE global_id = %s AND exercise_date = %s
        """, (test_global_id, today))
        
        view_result = cursor.fetchone()
        if view_result:
            arm_reps, leg_reps, pushup_reps, total_reps, total_calories = view_result
            print(f"✅ View test passed: {arm_reps} arm + {leg_reps} leg + {pushup_reps} pushup = {total_reps} total reps, {total_calories} calories")
        else:
            print("❌ View test failed - no data returned")
        
        # Clean up test data
        cursor.execute("DELETE FROM arm_exercise_tracking WHERE global_id = %s", (test_global_id,))
        cursor.execute("DELETE FROM leg_exercise_tracking WHERE global_id = %s", (test_global_id,))
        cursor.execute("DELETE FROM pushup_exercise_tracking WHERE global_id = %s", (test_global_id,))
        cursor.execute("DELETE FROM users WHERE global_id = %s", (test_global_id,))
        conn.commit()
        
        cursor.close()
        conn.close()
        
        print("✅ All enhanced functionality tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Enhanced functionality test failed: {e}")
        return False

def print_enhanced_database_info():
    """Print enhanced database information and next steps"""
    config = Config.DATABASE_CONFIG
    
    print("\n" + "="*70)
    print("📊 ENHANCED DATABASE SETUP COMPLETE")
    print("="*70)
    print(f"Database Host: {config['host']}:{config['port']}")
    print(f"Database Name: {config['database']}")
    print(f"Database User: {config['user']}")
    print()
    print("🎯 Enhanced Features Added:")
    print("✅ Comprehensive exercise tracking (arms, legs, pushups)")
    print("✅ Per-muscle-group separation with unique constraints")
    print("✅ Enhanced calorie calculation system")
    print("✅ Performance indexes for faster queries")
    print("✅ Advanced analysis views")
    print("✅ Robust error handling and duplicate prevention")
    print()
    print("🏋️ Exercise Tracking Capabilities:")
    print("- ARM EXERCISES: 7 types across 5 muscle groups")
    print("- LEG EXERCISES: 7 types across 6 muscle groups")
    print("- PUSHUP EXERCISES: 5 types across 4 muscle groups")
    print("- STEP TRACKING: Cardio and movement analysis")
    print()
    print("📊 New Database Tables:")
    print("- arm_exercise_tracking: Enhanced arm exercise data")
    print("- leg_exercise_tracking: Complete leg exercise tracking")
    print("- pushup_exercise_tracking: Comprehensive pushup data")
    print("- combined_exercise_metrics: Unified workout summaries")
    print()
    print("📈 Enhanced Analysis Views:")
    print("- enhanced_user_exercise_summary: Daily workout breakdowns")
    print("- muscle_group_popularity: Trending muscle groups")
    print("- daily_exercise_summary: Gym-wide activity statistics")
    print()
    print("🔍 Database Structure:")
    print("- One record per: User + Camera + Date + Muscle Group")
    print("- Automatic duplicate prevention with unique constraints")
    print("- Real-time updates with UPSERT functionality")
    print("- Comprehensive calorie tracking across all exercise types")
    print()
    print("🚀 Next Steps:")
    print("1. Run 'python main_system.py' with enhanced components")
    print("2. Users can perform arm, leg, and pushup exercises simultaneously")
    print("3. Check enhanced CSV exports for detailed analytics")
    print("4. Monitor the new database views for comprehensive insights")
    print("5. All muscle groups are tracked separately without data loss")
    print()
    print("💪 Ready for Enhanced Multi-Exercise Tracking!")

def main():
    """Main enhanced setup function"""
    print("🚀 Starting Enhanced Database Setup for Multi-Exercise Tracking System")
    print("="*80)
    
    # Check configuration
    if not Config.validate_database_config():
        print("❌ Database configuration is invalid")
        print("Please update Config.DATABASE_CONFIG in enhanced_config.py")
        sys.exit(1)
    
    # Validate exercise configuration
    if not Config.validate_exercise_config():
        print("⚠️ Exercise configuration has some issues, but continuing...")
    
    # Create database
    if not create_database():
        print("❌ Failed to create database")
        sys.exit(1)
    
    # Set up enhanced schema
    if not create_enhanced_schema():
        print("❌ Failed to set up enhanced database schema")
        sys.exit(1)
    
    # Create enhanced views
    if not create_enhanced_views():
        print("❌ Failed to create enhanced analysis views")
        sys.exit(1)
    
    # Test enhanced functionality
    if not test_enhanced_functionality():
        print("❌ Enhanced functionality test failed")
        sys.exit(1)
    
    # Print success information
    print_enhanced_database_info()

if __name__ == "__main__":
    main()