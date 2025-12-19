import bpy
import os
import json
import math
from mathutils import Vector
import time

def setup_scene():
    """Setup basic Blender scene"""
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    
    # Create smooth sphere with more geometry
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=64, 
        ring_count=32,
        radius=1, 
        location=(0, 0, 0)
    )
    sphere = bpy.context.active_object
    sphere.name = "RenderSphere"
    
    # Add subdivision modifier for smooth surface
    subdiv = sphere.modifiers.new(name="Subdivision", type='SUBSURF')
    subdiv.levels = 2
    subdiv.render_levels = 2
    
    # Smooth shading
    bpy.ops.object.shade_smooth()
    
    # Add material
    mat = bpy.data.materials.new(name="SphereMaterial")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    
    # Create PBR material
    node_bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
    node_bsdf.inputs['Metallic'].default_value = 0.8
    node_bsdf.inputs['Roughness'].default_value = 0.2
    
    node_output = nodes.new(type='ShaderNodeOutputMaterial')
    mat.node_tree.links.new(node_bsdf.outputs['BSDF'], node_output.inputs['Surface'])
    
    sphere.data.materials.append(mat)
    
    # Setup camera - further back to show full sphere with margin
    bpy.ops.object.camera_add(location=(0, -4.5, 0))
    camera = bpy.context.active_object
    camera.rotation_euler = (math.radians(90), 0, 0)
    camera.data.lens = 50
    bpy.context.scene.camera = camera
    
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 64  # Було 32, тепер 64 для RTX 3080
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.image_settings.file_format = 'JPEG'
    scene.render.image_settings.quality = 95  # Було 90
    
    # GPU settings for RTX 3080
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'CUDA'
        scene.cycles.device = 'GPU'
        
        # Enable OptiX for RTX cards (faster)
        prefs.get_devices()
        for device in prefs.devices:
            if device.type == 'OPTIX':
                device.use = True
                print(f"Using OptiX on {device.name}")
        
        # Tile size optimization for GPU
        scene.render.tile_x = 256
        scene.render.tile_y = 256
        
        print("Using GPU rendering with OptiX")
    except:
        print("Using CPU rendering")
    
    return sphere, camera

def load_hdr_as_environment(hdr_path):
    """Load HDR file as environment texture"""
    world = bpy.context.scene.world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    nodes.clear()
    
    # Create nodes
    node_env = nodes.new(type='ShaderNodeTexEnvironment')
    node_background = nodes.new(type='ShaderNodeBackground')
    node_output = nodes.new(type='ShaderNodeOutputWorld')
    
    # Load HDR
    try:
        node_env.image = bpy.data.images.load(hdr_path)
    except Exception as e:
        print(f"Error loading {hdr_path}: {e}")
        return False
    
    # Connect nodes
    links = world.node_tree.links
    links.new(node_env.outputs['Color'], node_background.inputs['Color'])
    links.new(node_background.outputs['Background'], node_output.inputs['Surface'])
    
    return True

def render_from_angles(sphere, camera, output_dir, hdr_name, category):
    """Render sphere from 8 different angles"""
    angles = [0, 45, 90, 135, 180, 225, 270, 315]
    
    for angle in angles:
        # Rotate camera around sphere
        rad = math.radians(angle)
        camera.location.x = -3 * math.sin(rad)
        camera.location.y = -3 * math.cos(rad)
        camera.location.z = 0
        
        # Point camera at sphere
        direction = Vector((0, 0, 0)) - camera.location
        camera.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
        
        # Output filename
        output_file = os.path.join(output_dir, f"{hdr_name}_angle{angle}.jpg")
        bpy.context.scene.render.filepath = output_file
        
        # Render
        bpy.ops.render.render(write_still=True)

def main():
    if not os.path.exists('hdr_categorization_results.json'):
        print("Error: hdr_categorization_results.json not found")
        return
    
    with open('hdr_categorization_results.json', 'r') as f:
        results = json.load(f)
    
    categories = results['categories']
    categorized = results['categorized']
    
    # Convert to absolute paths
    base_dir = os.getcwd()
    for cat_name in categorized:
        categorized[cat_name] = [os.path.join(base_dir, p) for p in categorized[cat_name]]
    
    output_dir = os.path.join(base_dir, 'data/generated/images')
    labels_dir = os.path.join(base_dir, 'data/generated/labels')
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    
    print(f"Working directory: {base_dir}")
    print("Setting up Blender scene...")
    sphere, camera = setup_scene()
    
    labels_list = []
    total_rendered = 0
    start_time = time.time()
    
    angles = [0, 45, 90, 135, 180, 225, 270, 315]
    
    for cat_name, hdr_files in categorized.items():
        print(f"\nProcessing category: {cat_name} ({len(hdr_files)} files)")
        
        cat_id = [k for k, v in categories.items() if v == cat_name][0]
        
        for idx, hdr_path in enumerate(hdr_files):
            if not os.path.exists(hdr_path):
                print(f"  Skipping missing file: {hdr_path}")
                continue
            
            hdr_name = os.path.splitext(os.path.basename(hdr_path))[0]
            
            if not load_hdr_as_environment(hdr_path):
                continue
            
            for angle in angles:
                rad = math.radians(angle)
                camera.location.x = -4.5 * math.sin(rad)
                camera.location.y = -4.5 * math.cos(rad)
                camera.location.z = 0
                
                direction = Vector((0, 0, 0)) - camera.location
                camera.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
                
                img_filename = f"{hdr_name}_angle{angle}.jpg"
                img_path = os.path.join(output_dir, img_filename)
                
                bpy.context.scene.render.filepath = img_path
                bpy.ops.render.render(write_still=True)
                
                label = {
                    'image': img_filename,
                    'hdr_source': os.path.basename(hdr_path),
                    'category': int(cat_id),
                    'category_name': cat_name,
                    'angle': angle
                }
                labels_list.append(label)
                total_rendered += 1
            
            if (idx + 1) % 10 == 0:
                elapsed = time.time() - start_time
                avg_time = elapsed / total_rendered if total_rendered > 0 else 0
                remaining = (len(hdr_files) * 8 - total_rendered) * avg_time
                print(f"  Progress: {idx+1}/{len(hdr_files)} HDRs, {total_rendered} images")
                print(f"  Elapsed: {elapsed/3600:.1f}h, Remaining: ~{remaining/3600:.1f}h")
    
    labels_path = os.path.join(labels_dir, 'dataset.json')
    with open(labels_path, 'w') as f:
        json.dump(labels_list, f, indent=2)
    
    total_time = time.time() - start_time
    print(f"\nComplete! Rendered {total_rendered} images in {total_time/3600:.1f} hours")
    print(f"Output: {output_dir}")
    print(f"Labels: {labels_path}")

if __name__ == "__main__":
    main()