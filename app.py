import streamlit as st
import plotly.graph_objects as go
import numpy as np
import ezdxf
import ezdxf.path
from svgpathtools import svg2paths
import io
import math
from shapely.geometry import LineString, LinearRing, Polygon

def calculate_angle(v1, v2):
    unit_v1 = v1 / np.linalg.norm(v1)
    unit_v2 = v2 / np.linalg.norm(v2)
    dot_product = np.dot(unit_v1, unit_v2)
    angle = np.arccos(np.clip(dot_product, -1.0, 1.0))
    return math.degrees(angle)

def generate_xy_toolpath(points, tolerance, corner_angle_threshold, base_feedrate, enable_extrusion_sync):
    """Calculates the main machine movements and smooths out the corners."""
    gcode = []
    plot_points = [] 
    
    # arrays for time estimation tracking
    time_x_pos = []
    time_y_pos = []
    time_z_pos = []
    time_speed = []
    
    # clean up the data so we only have valid x,y or x,y,z coordinates
    cleaned_points = []
    for p in points:
        if p and len(p) >= 2:
            try:
                if len(p) >= 3:
                    cleaned_points.append([float(p[0]), float(p[1]), float(p[2])])
                else:
                    cleaned_points.append([float(p[0]), float(p[1])])
            except (ValueError, TypeError):
                continue
    points = cleaned_points

    if len(points) < 3:
        return gcode, plot_points, 0.0

    # fix for closed loops - shift the start point to the middle of the first line
    is_closed = math.dist(points[0][:2], points[-1][:2]) < 0.001
    if is_closed and len(points) >= 4:
        mid_x = (points[0][0] + points[1][0]) / 2.0
        mid_y = (points[0][1] + points[1][1]) / 2.0
        midpoint = [mid_x, mid_y]
        if len(points[0]) > 2: midpoint.append(points[0][2])
        points = [midpoint] + points[1:] + [midpoint]

    def get_z(p): return p[2] if len(p) > 2 else 0.0

    # setup the first movement to get the tool into position
    z0 = get_z(points[0])
    z_str = f" Z{z0:.3f}" if len(points[0]) > 2 else ""
    gcode.append(f"G0 X{points[0][0]:.3f} Y{points[0][1]:.3f}{z_str}")
    gcode.append(f"G1 X{points[0][0]:.3f} Y{points[0][1]:.3f} F{base_feedrate}")
    plot_points.append([points[0][0], points[0][1], z0] if len(points[0]) > 2 else [points[0][0], points[0][1]])
    
    # track initial points for time estimate
    time_x_pos.append(points[0][0])
    time_y_pos.append(points[0][1])
    time_z_pos.append(z0)

    # loop through the points to check the angles between them
    for i in range(1, len(points) - 1):
        p_prev = np.array(points[i-1])
        p_curr = np.array(points[i])
        p_next = np.array(points[i+1])
        z_curr = get_z(p_curr)

        v1 = p_curr[:2] - p_prev[:2]
        v2 = p_next[:2] - p_curr[:2]

        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)

        if norm_v1 < 0.001 or norm_v2 < 0.001:
            continue

        angle = calculate_angle(v1, v2)

        # if the corner is too sharp, we need to slow down and round it out
        if angle > corner_angle_threshold:
            reduced_f = max(base_feedrate * 0.3, base_feedrate - (angle * 2))
            
            if enable_extrusion_sync:
                flow_percent = int((reduced_f / base_feedrate) * 100)
                gcode.append(f"M221 S{flow_percent} ; Sync flow")

            setback = min(tolerance, norm_v1 / 2.1, norm_v2 / 2.1)
            p_start = p_curr[:2] - (v1 / norm_v1) * setback
            p_end = p_curr[:2] + (v2 / norm_v2) * setback
            
            cross_z = v1[0] * v2[1] - v1[1] * v2[0]
            is_cw = cross_z < 0
            g_cmd = "G2" if is_cw else "G3"
            
            half_angle_rad = math.radians(180 - angle) / 2
            if math.tan(half_angle_rad) != 0:
                radius = setback * math.tan(half_angle_rad)
            else:
                radius = 0.001
                
            if is_cw:
                n1 = np.array([v1[1], -v1[0]]) / norm_v1 
            else:
                n1 = np.array([-v1[1], v1[0]]) / norm_v1 
                
            center = p_start + n1 * radius
            i_offset = center[0] - p_start[0]
            j_offset = center[1] - p_start[1]

            gcode.append(f"; Smoothed corner ({angle:.1f} deg)")
            gcode.append(f"G1 X{p_start[0]:.3f} Y{p_start[1]:.3f} F{reduced_f:.1f}")
            gcode.append(f"{g_cmd} X{p_end[0]:.3f} Y{p_end[1]:.3f} I{i_offset:.3f} J{j_offset:.3f} F{reduced_f:.1f}")
            
            # move to start of arc (base speed)
            time_x_pos.append(p_start[0])
            time_y_pos.append(p_start[1])
            time_z_pos.append(z_curr)
            time_speed.append(base_feedrate) 
            
            start_pt = [p_start[0], p_start[1]]
            if len(p_curr) > 2: start_pt.append(z_curr)
            plot_points.append(start_pt)
            
            theta_start = math.atan2(p_start[1] - center[1], p_start[0] - center[0])
            theta_end = math.atan2(p_end[1] - center[1], p_end[0] - center[0])
            
            if is_cw:
                if theta_start < theta_end: theta_start += 2 * math.pi
                thetas = np.linspace(theta_start, theta_end, 15)
            else:
                if theta_start > theta_end: theta_start -= 2 * math.pi
                thetas = np.linspace(theta_start, theta_end, 15)
                
            # map out the arc curve (reduced speed)
            for t in thetas[1:-1]:
                arc_x = center[0] + radius * math.cos(t)
                arc_y = center[1] + radius * math.sin(t)
                
                time_x_pos.append(arc_x)
                time_y_pos.append(arc_y)
                time_z_pos.append(z_curr)
                time_speed.append(reduced_f)
                
                arc_pt = [arc_x, arc_y]
                if len(p_curr) > 2: arc_pt.append(z_curr)
                plot_points.append(arc_pt)
                
            # map out end of arc
            time_x_pos.append(p_end[0])
            time_y_pos.append(p_end[1])
            time_z_pos.append(z_curr)
            time_speed.append(reduced_f)
                
            end_pt = [p_end[0], p_end[1]]
            if len(p_curr) > 2: end_pt.append(z_curr)
            plot_points.append(end_pt)
            
            if enable_extrusion_sync:
                gcode.append("M221 S100 ; Restore flow")
                
        else:
            # the corner is safe, just move normally
            gcode.append(f"G1 X{p_curr[0]:.3f} Y{p_curr[1]:.3f} F{base_feedrate}")
            
            time_x_pos.append(p_curr[0])
            time_y_pos.append(p_curr[1])
            time_z_pos.append(z_curr)
            time_speed.append(base_feedrate)
            
            curr_pt = [p_curr[0], p_curr[1]]
            if len(p_curr) > 2: curr_pt.append(z_curr)
            plot_points.append(curr_pt)

    gcode.append(f"G1 X{points[-1][0]:.3f} Y{points[-1][1]:.3f} F{base_feedrate}")
    
    z_last = get_z(points[-1])
    time_x_pos.append(points[-1][0])
    time_y_pos.append(points[-1][1])
    time_z_pos.append(z_last)
    time_speed.append(base_feedrate)
    
    last_pt = [points[-1][0], points[-1][1]]
    if len(points[-1]) > 2: last_pt.append(z_last)
    plot_points.append(last_pt)

    # ----------------------------------------
    # James' time estimate function
    # ----------------------------------------
    num_coordinates = len(time_x_pos) - 1
    cutting_distance = []
    
    for i in range(num_coordinates):
        x_difference = abs(time_x_pos[i] - time_x_pos[i+1])
        y_difference = abs(time_y_pos[i] - time_y_pos[i+1])
        z_difference = abs(time_z_pos[i] - time_z_pos[i+1]) 
        
        # calculate 3d hypotenuse distance for every movement segment
        hypotenuse = math.sqrt(x_difference**2 + y_difference**2 + z_difference**2)
        cutting_distance.append(hypotenuse)

    new_time = 0.0
    for i in range(len(cutting_distance)):
        if cutting_distance[i] == 0:
            continue
        new_time += cutting_distance[i] / time_speed[i]

    return gcode, plot_points, new_time


# file parsers
def parse_gcode(file_bytes):
    """Reads coordinates from gcode and ncc files, splitting them up when the machine lifts the tool."""
    lines = file_bytes.decode('utf-8', errors='ignore').splitlines()
    shapes = []
    current_shape = []
    current_x, current_y, current_z = None, None, None
    
    for line in lines:
        line = line.split(';')[0].strip()
        
        # start a new line segment if the machine does a rapid travel move
        if line.startswith('G0'):
            if len(current_shape) > 1:
                shapes.append(current_shape)
            current_shape = []
            
        if line.startswith('G1') or line.startswith('G0') or line.startswith('G2') or line.startswith('G3'):
            parts = line.split()
            has_coords = False
            for part in parts:
                if part.startswith('X'): 
                    current_x = float(part[1:])
                    has_coords = True
                elif part.startswith('Y'): 
                    current_y = float(part[1:])
                    has_coords = True
                elif part.startswith('Z'): 
                    current_z = float(part[1:])
                    has_coords = True
            
            # only save the point if we actually got real coordinates from the line
            if has_coords and current_x is not None and current_y is not None:
                z_val = current_z if current_z is not None else 0.0
                pt = [current_x, current_y, z_val]
                if not current_shape or current_shape[-1] != pt:
                    current_shape.append(pt)
                    
    if len(current_shape) > 1:
        shapes.append(current_shape)
        
    return shapes

def parse_dxf(file_bytes):
    """Reads ANY geometry from a DXF (Lines, Arcs, Splines) and stitches them into continuous shapes."""
    string_io = io.StringIO(file_bytes.decode('utf-8', errors='ignore'))
    doc = ezdxf.read(string_io)
    msp = doc.modelspace()
    
    raw_shapes = []
    for entity in msp:
        try:
            # Safely force any complex curved entity into a mathematical path
            p = ezdxf.path.make_path(entity)
            # Flatten curves into tiny straight lines for our optimizer to process
            verts = list(p.flattening(distance=0.1))
            if len(verts) >= 2:
                shape = [[v.x, v.y] for v in verts]
                raw_shapes.append(shape)
        except Exception:
            pass
            
    if not raw_shapes:
        return []

    # Fast stitching: connect all the disjointed path pieces together
    shapes = []
    while raw_shapes:
        current = raw_shapes.pop(0)
        closed = False
        
        while not closed:
            matched = False
            for i, other in enumerate(raw_shapes):
                # Check if it connects to the end of our current shape
                if math.dist(current[-1], other[0]) < 0.1:
                    current.extend(other[1:])
                    raw_shapes.pop(i)
                    matched = True
                    break
                elif math.dist(current[-1], other[-1]) < 0.1:
                    current.extend(reversed(other[:-1]))
                    raw_shapes.pop(i)
                    matched = True
                    break
                # Check if it connects to the start of our current shape
                elif math.dist(current[0], other[-1]) < 0.1:
                    current = other + current[1:]
                    raw_shapes.pop(i)
                    matched = True
                    break
                elif math.dist(current[0], other[0]) < 0.1:
                    other.reverse()
                    current = other + current[1:]
                    raw_shapes.pop(i)
                    matched = True
                    break
                    
            if not matched:
                closed = True
                
        shapes.append(current)
        
    return shapes

def parse_svg(file_bytes):
    """Breaks down svg images into continuous paths to prevent messy random cuts."""
    all_shapes = []
    try:
        with open("temp_upload.svg", "wb") as f:
            f.write(file_bytes)
            
        paths, attributes = svg2paths("temp_upload.svg")
        
        for path in paths:
            for subpath in path.continuous_subpaths():
                shape_points = []
                num_samples = max(10, int(subpath.length()))
                for i in range(num_samples + 1):
                    t = i / num_samples
                    pt = subpath.point(t)
                    x, y = float(pt.real), float(pt.imag)
                    if not shape_points or math.dist([x, y], shape_points[-1]) > 0.1:
                        shape_points.append([x, y])
                if len(shape_points) >= 3:
                    all_shapes.append(shape_points)
                
        if not all_shapes:
            return [[[0,0], [50,0], [50,50], [0,50], [0,0]]]
            
        return all_shapes
    except Exception as e:
        st.error(f"Error parsing SVG: {e}")
        return [[[0,0], [50,0], [50,50], [0,50], [0,0]]]


# web interface setup
st.set_page_config(page_title="CAM Toolpath Optimizer", layout="wide")
st.title("G-Code & Vector Toolpath Optimizer")
st.markdown("Applies corner feedrates, tool radius compensation, and multi-pass depth generation.")

# side panel options
st.sidebar.header("1. Feed & Speeds")
base_feedrate = st.sidebar.number_input("Base Feedrate (mm/min)", value=1200)

st.sidebar.markdown("---")
st.sidebar.header("2. Tool Radius Comp (G41/G42)")
st.sidebar.caption("Offsets the path mathematically so the EDGE of the endmill cuts the line, not the center.")
tool_dia = st.sidebar.number_input("Endmill Diameter (mm)", 0.0, 25.0, 6.35, help="Standard 1/4 inch bit is 6.35mm")
comp_side = st.sidebar.selectbox("Compensation Side", ["Off", "Left (Climb Milling)", "Right (Conventional)"])

st.sidebar.markdown("---")
st.sidebar.header("3. Arc Fitting")
tolerance = st.sidebar.slider(
    "Arc Fitting Tolerance (mm)", 0.01, 20.00, 15.00,
    help="Checks the file for jagged line segments so they can be rounded out."
)
corner_angle_threshold = st.sidebar.slider(
    "Corner Angle Threshold (deg)", 10, 150, 45,
    help="Replaces sharp corners with smooth arcs so the machine doesn't shake."
)

st.sidebar.markdown("---")
st.sidebar.header("4. Z-Axis Multi-Pass Generator (SVG/DXF Only)")
st.sidebar.caption("Turns a flat 2D file into a 3D part by looping the path layer-by-layer.")
target_z = st.sidebar.number_input(
    "Target Z Depth (mm)", -100.0, 0.0, -10.0,
    help="The final depth the tool will reach at the very bottom of the cut. Negative numbers mean cutting into the material."
)
stepdown = st.sidebar.number_input(
    "Max Stepdown Per Pass (mm)", 0.1, 50.0, 2.0,
    help="How deep the tool pushes down for each layer. The app will automatically slice the total depth evenly based on this max limit."
)

st.sidebar.markdown("---")
st.sidebar.subheader("3D Printing Linear Advance")
enable_extrusion_sync = st.sidebar.checkbox(
    "Sync Extrusion Flow",
    help="Lowers the plastic flow rate when the nozzle slows down for corners, which stops plastic from pooling into blobs."
)


# main file uploader
uploaded_file = st.file_uploader("Upload GCODE, NCC, DXF, or SVG", type=["gcode", "ncc", "dxf", "svg"])

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_ext = uploaded_file.name.split('.')[-1].lower()
    
    with st.spinner("Extracting geometry shapes..."):
        if file_ext in ["gcode", "ncc"]: 
            shape_list = parse_gcode(file_bytes)
        elif file_ext == "dxf": 
            shape_list = parse_dxf(file_bytes)
        elif file_ext == "svg": 
            shape_list = parse_svg(file_bytes)
            if shape_list:
                shape_list.sort(key=lambda s: (round(s[0][0] / 10), round(s[0][1] / 10)))
        else:
            shape_list = []
            
    if not shape_list or not shape_list[0]:
        st.error("No valid toolpath data found in file.")
    else:
        cutting_plot_points = []
        travel_plot_points = []
        final_gcode_list = [
            "G21 ; Millimeters",
            "G90 ; Absolute positioning",
            "G17 ; XY plane selection"
        ]
        
        last_x, last_y, last_z = None, None, None
        total_job_time_minutes = 0.0

        # generate the final movements based on the file type
        if file_ext in ["gcode", "ncc"]:
            # skip the multi-pass layering if the file already has 3D depth built in
            for shape_idx, raw_points in enumerate(shape_list):
                working_points = raw_points.copy()
                
                xy_gcode, base_plot_points, shape_time = generate_xy_toolpath(
                    working_points, tolerance, corner_angle_threshold, base_feedrate, enable_extrusion_sync
                )
                final_gcode_list.extend(xy_gcode)
                total_job_time_minutes += shape_time
                
                for pt in base_plot_points:
                    z_val = pt[2] if len(pt) > 2 else 0.0
                    cutting_plot_points.append([pt[0], pt[1], z_val])
                cutting_plot_points.append([None, None, None])
        else:
            # slice flat 2D files into multiple passes until we hit the target depth
            z_levels = []
            curr_z = 0.0
            while curr_z > target_z:
                curr_z = max(curr_z - stepdown, target_z)
                z_levels.append(curr_z)
                
            pass_num = 1
            for z_val in z_levels:
                final_gcode_list.append(f"\n; Z-PASS LEVEL: {z_val:.2f} mm")
                
                for shape_idx, raw_points in enumerate(shape_list):
                    working_points = raw_points.copy()
                    
                    # apply tool radius compensation
                    if comp_side != "Off" and tool_dia > 0:
                        try:
                            is_closed = math.dist(working_points[0], working_points[-1]) < 0.001
                            if is_closed and len(working_points) >= 4:
                                ring = LinearRing(working_points)
                                poly = Polygon(ring)
                                dist = -(tool_dia / 2.0) if ('Left' in comp_side) == ring.is_ccw else (tool_dia / 2.0)
                                offset_poly = poly.buffer(dist, join_style=2)
                                if not offset_poly.is_empty and offset_poly.geom_type == 'Polygon':
                                    working_points = list(offset_poly.exterior.coords)
                            else:
                                dist = (tool_dia / 2.0) if 'Left' in comp_side else -(tool_dia / 2.0)
                                geom = LineString(working_points)
                                offset_line = geom.offset_curve(dist, join_style=2)
                                if offset_line.geom_type in ['LineString', 'LinearRing']:
                                    working_points = list(offset_line.coords)
                        except:
                            pass

                    xy_gcode, base_plot_points, shape_time = generate_xy_toolpath(
                        working_points, tolerance, corner_angle_threshold, base_feedrate, enable_extrusion_sync
                    )
                    
                    if not base_plot_points:
                        continue
                        
                    total_job_time_minutes += shape_time
                        
                    final_gcode_list.append(f"G0 Z10.0 ; Safe retract height")
                    start_pt = base_plot_points[0]
                    
                    # build safe, square travel moves through the air between cuts
                    if last_x is not None:
                        travel_plot_points.append([last_x, last_y, last_z])
                        travel_plot_points.append([last_x, last_y, 10.0])
                        travel_plot_points.append([start_pt[0], start_pt[1], 10.0])
                        travel_plot_points.append([start_pt[0], start_pt[1], z_val])
                        travel_plot_points.append([None, None, None])
                        
                        # Add rapid travel time (Assume standard 3000 mm/min rapid speed)
                        travel_distance_up = abs(10.0 - last_z)
                        travel_distance_across = math.dist([last_x, last_y], [start_pt[0], start_pt[1]])
                        total_job_time_minutes += (travel_distance_up + travel_distance_across) / 3000.0
                        
                    # Add downward plunge time (at F300)
                    total_job_time_minutes += abs(10.0 - z_val) / 300.0
                    
                    final_gcode_list.append(f"G0 X{start_pt[0]:.3f} Y{start_pt[1]:.3f} ; Rapid traverse")
                    final_gcode_list.append(f"G1 Z{z_val:.2f} F300 ; Plunge to depth")
                    
                    final_gcode_list.extend(xy_gcode)
                    
                    for pt in base_plot_points:
                        cutting_plot_points.append([pt[0], pt[1], z_val])
                    cutting_plot_points.append([None, None, None])
                    
                    last_x, last_y, last_z = base_plot_points[-1][0], base_plot_points[-1][1], z_val
                
                pass_num += 1

        final_gcode_list.append("\nG0 Z25.0 ; Final Retract")
        final_retract_dist = abs(25.0 - (last_z if last_z is not None else 0.0))
        total_job_time_minutes += (final_retract_dist / 3000.0)
        
        final_gcode_string = "\n".join(final_gcode_list)
        
        # display the estimated time
        # display the estimated time
        total_mins = int(total_job_time_minutes)
        total_secs = int((total_job_time_minutes - total_mins) * 60)
        st.success(f"**Estimated Machining Time:** {total_mins} minutes {total_secs} seconds")
        
        # draw the interactive 3d graph on screen
        st.subheader("Interactive 3D Toolpath")
        
        fig = go.Figure()
        
        if cutting_plot_points:
            cut_x = [pt[0] if pt[0] is not None else None for pt in cutting_plot_points]
            cut_y = [pt[1] if pt[1] is not None else None for pt in cutting_plot_points]
            cut_z = [pt[2] if pt[2] is not None else None for pt in cutting_plot_points]
            
            fig.add_trace(go.Scatter3d(
                x=cut_x, y=cut_y, z=cut_z,
                mode='lines', name='Cutting Passes (Z-Depth)',
                line=dict(color='blue', width=4)
            ))
            
        if travel_plot_points:
            travel_x = [pt[0] if pt[0] is not None else None for pt in travel_plot_points]
            travel_y = [pt[1] if pt[1] is not None else None for pt in travel_plot_points]
            travel_z = [pt[2] if pt[2] is not None else None for pt in travel_plot_points]
            
            fig.add_trace(go.Scatter3d(
                x=travel_x, y=travel_y, z=travel_z,
                mode='lines', name='Rapid Air Travel (Z-Lift)',
                line=dict(color='darkorange', width=3, dash='dash')
            ))
        
        fig.update_layout(
            scene=dict(
                xaxis_title="X Axis", yaxis_title="Y Axis", zaxis_title="Z Axis",
                aspectmode='data',
                camera=dict(eye=dict(x=1.2, y=1.2, z=0.8))
            ),
            height=600,
            margin=dict(l=0, r=0, b=0, t=0)
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # save button
        st.download_button(
            label="Download Complete Toolpath(GCode)", data=final_gcode_string,
            file_name=f"optimized_{uploaded_file.name.split('.')[0]}.gcode", mime="text/plain"
        )