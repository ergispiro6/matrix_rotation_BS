import streamlit as st
import pandas as pd
import numpy as np
import io

# --- 1. CORE MATH LOGIC ---

def generate_z_rotation_matrix(degrees):
    """Creates a 4x4 rotation matrix for a rotation around the Z-axis."""
    radians = np.radians(degrees)
    cos_theta = np.cos(radians)
    sin_theta = np.sin(radians)
    
    return np.array([
        [cos_theta, -sin_theta, 0, 0],
        [sin_theta,  cos_theta, 0, 0],
        [0,          0,         1, 0],
        [0,          0,         0, 1]
    ])

def align_and_twist_matrix(M_test_old, M_ref, angle_degrees):
    """
    Constructs a new test matrix that:
    1. Keeps the Position of M_test_old.
    2. Keeps the Z-axis (pointing direction) of M_test_old.
    3. Has a Twist (rotation around Z) that is 'angle_degrees' 
       relative to the Reference Matrix.
    """
    # 1. Extract Vectors
    z_test = M_test_old[:3, 2]
    norm_z = np.linalg.norm(z_test)
    if norm_z == 0: return M_test_old
    z_test = z_test / norm_z
    
    x_ref = M_ref[:3, 0]
    pos_test = M_test_old[:3, 3]
    
    # 2. Project Ref X onto the plane perpendicular to Test Z
    dot_product = np.dot(x_ref, z_test)
    x_proj = x_ref - dot_product * z_test
    
    if np.linalg.norm(x_proj) < 1e-6:
        y_ref = M_ref[:3, 1]
        x_proj = y_ref - np.dot(y_ref, z_test) * z_test
        
    x_new = x_proj / np.linalg.norm(x_proj)
    
    # 3. Calculate the new Y axis using Cross Product
    y_new = np.cross(z_test, x_new)
    
    # 4. Construct the "Aligned" Rotation Matrix
    M_aligned = np.eye(4)
    M_aligned[:3, 0] = x_new
    M_aligned[:3, 1] = y_new
    M_aligned[:3, 2] = z_test
    M_aligned[:3, 3] = pos_test 
    
    # 5. Apply the specific Twist rotation
    R_twist = generate_z_rotation_matrix(angle_degrees)
    M_final = M_aligned @ R_twist
    
    return M_final

def row_to_matrix(row):
    """Parses a pandas Series into a 4x4 numpy transformation matrix."""
    try:
        m00, m01, m02 = row['m0n0'], row['m0n1'], row['m0n2']
        m10, m11, m12 = row['m1n0'], row['m1n1'], row['m1n2']
        m20, m21, m22 = row['m2n0'], row['m2n1'], row['m2n2']
        lx, ly, lz = row['Loc. X'], row['Loc. Y'], row['Loc. Z']
        
        return np.array([
            [m00, m01, m02, lx],
            [m10, m11, m12, ly],
            [m20, m21, m22, lz],
            [0.0, 0.0, 0.0, 1.0]
        ])
    except KeyError as e:
        raise KeyError(f"Missing column: {e}")

def matrix_to_row_update(matrix):
    """Converts a 4x4 matrix back into a dictionary of column updates."""
    return {
        'm0n0': matrix[0, 0], 'm0n1': matrix[0, 1], 'm0n2': matrix[0, 2], 'Loc. X': matrix[0, 3],
        'm1n0': matrix[1, 0], 'm1n1': matrix[1, 1], 'm1n2': matrix[1, 2], 'Loc. Y': matrix[1, 3],
        'm2n0': matrix[2, 0], 'm2n1': matrix[2, 1], 'm2n2': matrix[2, 2], 'Loc. Z': matrix[2, 3]
    }

# --- 2. STREAMLIT UI ---

st.set_page_config(page_title="Brainsight Matrix Rotator", layout="wide")

st.title("🧠 Brainsight Matrix Rotator")
st.markdown("""
This tool aligns TMS coil transformation matrices based on a **VERTEX** reference row.
1. It identifies the row named **"VERTEX"** (case-insensitive).
2. It keeps the **Position** and **Z-Axis (Direction)** of all other samples.
3. It twists the coil orientation to match the VERTEX reference, plus your specified offset.
""")

# --- Sidebar Controls ---
st.sidebar.header("Configuration")
angle_degrees = st.sidebar.slider("Rotation Magnitude (Degrees)", min_value=0, max_value=180, value=45, step=1)
st.sidebar.info(f"Applying **{angle_degrees}°** twist.\n\n*Direction is automatic based on Sample Name (Left=CW, Right=CCW).*")

# --- File Uploader ---
uploaded_file = st.file_uploader("Upload Brainsight Export (CSV or Excel)", type=['csv', 'xlsx', 'xls'])

if uploaded_file is not None:
    try:
        # Load Data
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        
        st.subheader("1. Original Data Preview")
        st.dataframe(df.head())

        # --- Processing ---
        with st.spinner("Processing matrices..."):
            # Identify Reference
            df['temp_name_lower'] = df['# Sample Name'].astype(str).str.lower()
            vertex_rows = df[df['temp_name_lower'].str.contains('vertex')]
            
            if vertex_rows.empty:
                st.error("❌ Error: Could not find a row containing 'VERTEX' in the '# Sample Name' column.")
                st.stop()
            
            ref_row = vertex_rows.iloc[0]
            ref_index = ref_row.name
            M_ref = row_to_matrix(ref_row)
            
            # Clean up temp
            df.drop(columns=['temp_name_lower'], inplace=True)
            
            st.success(f"✅ Reference Found: **{ref_row['# Sample Name']}** (Index {ref_index})")

            # Create Result
            df_result = df.copy()
            count = 0
            
            for idx, row in df.iterrows():
                # Skip Reference
                if idx == ref_index:
                    continue
                
                try:
                    # Determine Angle based on 'Left'/'Right' in name
                    name_lower = str(row['# Sample Name']).lower()
                    mag = abs(angle_degrees)
                    
                    if 'left' in name_lower:
                         # Clockwise (7-8 o'clock from 6) -> Negative Angle
                         effective_angle = -mag
                    elif 'right' in name_lower:
                         # Counter-Clockwise (4-5 o'clock from 6) -> Positive Angle
                         effective_angle = mag
                    else:
                         # Default to slider value if neither (treat as Right/Positive by default)
                         effective_angle = mag

                    M_test_old = row_to_matrix(row)
                    M_new = align_and_twist_matrix(M_test_old, M_ref, effective_angle)
                    updates = matrix_to_row_update(M_new)
                    
                    for col, val in updates.items():
                        df_result.at[idx, col] = val
                    count += 1
                except KeyError:
                    # Skip rows that don't look like matrix rows (e.g. metadata headers)
                    continue

        st.subheader(f"2. Processed Data ({count} rows rotated)")
        st.dataframe(df_result.head())
        
        # --- Validation Check ---
        vertex_new = df_result.loc[ref_index]
        M_orig = row_to_matrix(ref_row)
        M_new = row_to_matrix(vertex_new)
        if np.allclose(M_orig, M_new):
            st.info("🔒 validation Check: VERTEX row remained unchanged (Correct).")
        else:
            st.warning("⚠️ Warning: VERTEX row was modified! Check logic.")

        # --- Download Button ---
        csv_buffer = io.BytesIO()
        df_result.to_csv(csv_buffer, index=False)
        csv_bytes = csv_buffer.getvalue()
        
        st.download_button(
            label="📥 Download Processed CSV",
            data=csv_bytes,
            file_name=f"rotated_brainsight_data_{angle_degrees}deg.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"An error occurred: {e}")