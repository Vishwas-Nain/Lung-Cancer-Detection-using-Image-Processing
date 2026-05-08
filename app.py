import streamlit as st
import os
from auth import authenticate_user, create_user, get_user_role
from admin_dashboard import show_admin_dashboard
from user_interface import show_user_interface
from database import init_database

# Custom CSS
def load_css():
    with open("static/style.css") as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
    
    # Additional inline styles
    st.markdown("""
        <style>
            /* Custom scrollbar for the entire app */
            html {
                scroll-behavior: smooth;
            }
            
            /* Main content area */
            .main .block-container {
                padding-top: 2rem;
                padding-bottom: 2rem;
            }
            
            /* Custom styling for file uploader */
            .stFileUploader > div > div > div {
                border: 2px dashed #1a73e8;
                border-radius: 12px;
                padding: 2rem;
                text-align: center;
                transition: all 0.3s ease;
            }
            
            .stFileUploader > div > div > div:hover {
                border-color: #1557b0;
                background-color: rgba(26, 115, 232, 0.05);
            }
            
            /* Custom styling for tabs */
            .stTabs [data-baseweb="tab-list"] {
                gap: 8px;
            }
            
            .stTabs [data-baseweb="tab"] {
                height: 50px;
                padding: 0 25px;
                border-radius: 8px 8px 0 0;
                background-color: #f0f2f6;
                transition: all 0.3s ease;
            }
            
            .stTabs [data-baseweb="tab"]:hover {
                background-color: #e0e3e9;
            }
            
            .stTabs [aria-selected="true"] {
                background-color: white;
                color: var(--primary-color);
                font-weight: 600;
                border-bottom: 3px solid var(--primary-color);
            }
            
            /* Custom styling for metrics */
            .stMetric {
                background-color: white;
                border-radius: 12px;
                padding: 1.5rem;
                box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
                transition: all 0.3s ease;
            }
            
            .stMetric:hover {
                transform: translateY(-5px);
                box-shadow: 0 8px 15px rgba(0, 0, 0, 0.1);
            }
            
            /* Custom styling for buttons */
            .stButton > button {
                transition: all 0.2s ease-in-out;
            }
            
            .stButton > button:hover {
                transform: translateY(-2px);
            }
            
            /* Custom styling for success messages */
            .stAlert [data-testid="stMarkdownContainer"] {
                font-size: 1rem;
            }
        </style>
    """, unsafe_allow_html=True)

# Page configuration
st.set_page_config(
    page_title="LungScanAI - Advanced Lung Cancer Detection System",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/yourusername/lungscanai',
        'Report a bug': 'https://github.com/yourusername/lungscanai/issues',
        'About': "# LungScanAI\nAn advanced AI-powered system for early detection of lung cancer from medical imaging."
    }
)

# Load custom CSS
load_css()

def main():
    # Initialize database only if not already initialized
    if 'db_initialized' not in st.session_state:
        init_database()
        st.session_state.db_initialized = True
    
    # Initialize session state
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    if 'user_id' not in st.session_state:
        st.session_state.user_id = None
    if 'user_role' not in st.session_state:
        st.session_state.user_role = None
    if 'username' not in st.session_state:
        st.session_state.username = None

    # Authentication check
    if not st.session_state.authenticated:
        def show_login_page():
            # Add custom HTML for the login page background and styling
            st.markdown("""
            <style>
                /* Custom background for the login page */
                [data-testid="stAppViewContainer"] > .main {
                    background: linear-gradient(135deg, #f5f7fa 0%, #e4e8f0 100%);
                    background-size: cover;
                    background-position: center;
                }
                
                /* Login card styling */
                .login-card {
                    background: white;
                    border-radius: 16px;
                    padding: 2.5rem;
                    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.08);
                    border: 1px solid rgba(0, 0, 0, 0.05);
                }
                
                /* Logo and header */
                .login-header {
                    text-align: center;
                    margin-bottom: 2rem;
                }
                
                .login-header h1 {
                    color: #1a73e8;
                    font-size: 2rem;
                    font-weight: 700;
                    margin-bottom: 0.5rem;
                }
                
                .login-header p {
                    color: #5f6368;
                    font-size: 1rem;
                }
                
                /* Form styling */
                .stForm {
                    margin-top: 1.5rem;
                }
                
                /* Tab styling */
                .stTabs [data-baseweb="tab"] {
                    font-size: 1rem;
                    font-weight: 500;
                }
                
                /* Custom button styling */
                .stButton > button {
                    width: 100%;
                    margin-top: 1rem;
                    padding: 0.75rem;
                    border-radius: 8px;
                    font-weight: 500;
                }
            </style>
            """, unsafe_allow_html=True)
            
            # Main container with centered login form
            col1, col2, col3 = st.columns([1, 2, 1])
            
            with col2:
                st.markdown('<div class="login-card">', unsafe_allow_html=True)
                
                # Login header with logo and title
                st.markdown('''
                <div class="login-header">
                    <h1>🫁 LungScanAI</h1>
                    <p>Advanced Lung Cancer Detection System</p>
                </div>
                ''', unsafe_allow_html=True)
                
                # Check if any users exist
                from database import get_db_connection
                db = None
                user_count = 0
                try:
                    db = get_db_connection()
                    if db is not None:
                        user_count = db.users.count_documents({})
                except Exception as e:
                    st.error(f"Error connecting to database: {str(e)}")
                    user_count = 0
                
                # Create tabs for login and registration
                tab1, tab2 = st.tabs(["🔐 Login", "📝 Register"])
                
                with tab1:
                    with st.form("login_form"):
                        st.markdown("### Welcome Back")
                        st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
                        
                        username = st.text_input("Username", key="login_username", 
                                              placeholder="Enter your username")
                        password = st.text_input("Password", type="password", key="login_password",
                                              placeholder="Enter your password")
                        
                        login_button = st.form_submit_button("Sign In", type="primary", use_container_width=True)
                        
                        if login_button:
                            if not username or not password:
                                st.error("Please enter both username and password")
                            else:
                                user_data = authenticate_user(username, password)
                                if user_data:
                                    st.session_state.authenticated = True
                                    st.session_state.user_id = user_data['id']
                                    st.session_state.user_role = user_data['role']
                                    st.session_state.username = user_data['username']
                                    st.success("✅ Login successful!")
                                    st.experimental_rerun()
                                else:
                                    st.error("❌ Invalid username or password")
                
                with tab2:
                    if 'form_key' not in st.session_state:
                        st.session_state.form_key = 0
                        
                    is_first_user = user_count == 0
                    
                    with st.form(f"register_form_{st.session_state.form_key}"):
                        st.markdown("### Create an Account")
                        st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
                        
                        if is_first_user:
                            st.success("👋 Welcome! You're the first user. You'll be registered as an admin.")
                            role = "admin"
                        
                        new_username = st.text_input("Username", value="", key="reg_username",
                                                  placeholder="Choose a username (3-20 chars)",
                                                  help="Letters and numbers only, 3-20 characters")
                        
                        new_email = st.text_input("Email", value="", key="reg_email",
                                               placeholder="your.email@example.com",
                                               help="We'll never share your email")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            new_password = st.text_input("Password", type="password", value="", 
                                                      key="reg_password",
                                                      placeholder="Create a password",
                                                      help="At least 6 characters")
                        with col2:
                            confirm_password = st.text_input("Confirm Password", type="password", 
                                                          value="", key="reg_confirm",
                                                          placeholder="Confirm your password")
                        
                        # Role selection with better visibility
                        st.markdown("---")
                        st.markdown("#### Account Type")
                        
                        if is_first_user:
                            st.success("👑 You're the first user. You'll be registered as an admin.")
                            role = "admin"
                        else:
                            # Show role options in a more visible way
                            role_options = ["user", "admin"]
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.markdown("Select account type:")
                                role = st.radio(
                                    "",
                                    role_options,
                                    format_func=lambda x: f"👤 {x.capitalize()}" if x == "user" else f"👑 {x.capitalize()}",
                                    horizontal=True,
                                    label_visibility="collapsed"
                                )
                            
                            with col2:
                                st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
                                if role == "admin":
                                    st.warning("⚠️ Admin accounts have full system access")
                                else:
                                    st.info("ℹ️ User accounts have standard access")
                        
                        st.markdown("---")
                        
                        register_button = st.form_submit_button("Create Account", type="primary", use_container_width=True)
                        
                        if register_button:
                            if not all([new_username, new_email, new_password, confirm_password]):
                                st.error("All fields are required")
                            elif not new_username.isalnum() or len(new_username) < 3 or len(new_username) > 20:
                                st.error("Username must be 3-20 alphanumeric characters")
                            elif '@' not in new_email or '.' not in new_email:
                                st.error("Please enter a valid email address")
                            elif new_password != confirm_password:
                                st.error("Passwords do not match")
                            elif len(new_password) < 6:
                                st.error("Password must be at least 6 characters long")
                            else:
                                success, message = create_user(new_username, new_email, new_password, role)
                                if success:
                                    st.success(f"✅ {message}")
                                    st.session_state.form_key += 1
                                    st.experimental_rerun()
                                else:
                                    st.error(f"❌ {message}")
                
                st.markdown('</div>', unsafe_allow_html=True)  # Close login-card div
                
                # Add footer
                st.markdown("""
                <div style='text-align: center; margin-top: 2rem; color: #5f6368; font-size: 0.9rem;'>
                    <p> 2023 LungScanAI | Secure Medical Imaging System</p>
                </div>
                """, unsafe_allow_html=True)

        show_login_page()
    else:
        # Show appropriate interface based on user role
        if st.session_state.user_role == 'admin':
            show_admin_dashboard()
        else:
            show_user_interface()

    # Logout button in sidebar if authenticated
    if st.session_state.authenticated:
        with st.sidebar:
            st.write(f"Welcome, {st.session_state.username}!")
            st.write(f"Role: {st.session_state.user_role}")
            if st.button("Logout"):
                st.session_state.authenticated = False
                st.session_state.user_id = None
                st.session_state.user_role = None
                st.session_state.username = None
                st.experimental_rerun()

if __name__ == "__main__":
    main()
