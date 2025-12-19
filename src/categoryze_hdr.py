import os
import json
import numpy as np
from tqdm import tqdm

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import OpenEXR
    import Imath
    HAS_OPENEXR = True
except ImportError:
    HAS_OPENEXR = False

def read_exr_file(exr_path):
    """Read EXR file using OpenEXR"""
    if not HAS_OPENEXR:
        return None
    
    try:
        exr_file = OpenEXR.InputFile(exr_path)
        header = exr_file.header()
        
        dw = header['dataWindow']
        size = (dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1)
        
        channels = header['channels'].keys()
        if 'R' in channels and 'G' in channels and 'B' in channels:
            FLOAT = Imath.PixelType(Imath.PixelType.FLOAT)
            
            r_str = exr_file.channel('R', FLOAT)
            g_str = exr_file.channel('G', FLOAT)
            b_str = exr_file.channel('B', FLOAT)
            
            r = np.frombuffer(r_str, dtype=np.float32).reshape(size[1], size[0])
            g = np.frombuffer(g_str, dtype=np.float32).reshape(size[1], size[0])
            b = np.frombuffer(b_str, dtype=np.float32).reshape(size[1], size[0])
            
            img = np.stack([r, g, b], axis=2)
            return img
    except Exception as e:
        return None
    return None

def read_hdr_file(hdr_path):
    """Read HDR or EXR file"""
    ext = os.path.splitext(hdr_path)[1].lower()
    
    if ext == '.exr':
        return read_exr_file(hdr_path)
    
    if HAS_CV2:
        try:
            img = cv2.imread(hdr_path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
            if img is not None and img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                return img
        except Exception:
            pass
    
    return None

def analyze_hdr_lighting(hdr_path):
    img = read_hdr_file(hdr_path)
    if img is None:
        return None
    
    # Convert to luminance
    luminance = 0.299 * img[:,:,0] + 0.587 * img[:,:,1] + 0.114 * img[:,:,2]
    
    mean_lum = np.mean(luminance)
    max_lum = np.max(luminance)
    min_lum = np.min(luminance[luminance > 0.01])
    
    contrast = max_lum / (min_lum + 1e-6)
    
    # Color temperature (R/B ratio)
    mean_r = np.mean(img[:,:,0])
    mean_b = np.mean(img[:,:,2])
    color_temp_ratio = mean_r / (mean_b + 1e-6)
    
    # Bright pixels percentage
    bright_threshold = np.percentile(luminance, 98)
    bright_pixels = np.sum(luminance > bright_threshold) / luminance.size
    
    return {
        'mean_luminance': float(mean_lum),
        'max_luminance': float(max_lum),
        'contrast_ratio': float(contrast),
        'color_temp_ratio': float(color_temp_ratio),
        'bright_pixels_pct': float(bright_pixels)
    }

def classify_lighting_type(features, filename):
    # 0: bright_outdoor, 1: soft_indoor, 2: dramatic_sunset, 3: low_night
    
    if features is None:
        filename_lower = filename.lower()
        if any(kw in filename_lower for kw in ['night', 'evening', 'moonlit']):
            return 3
        elif any(kw in filename_lower for kw in ['sunset', 'sunrise', 'golden', 'dusk', 'dawn']):
            return 2
        elif any(kw in filename_lower for kw in ['indoor', 'interior', 'studio', 'room']):
            return 1
        else:
            return 0
    
    mean_lum = features['mean_luminance']
    contrast = features['contrast_ratio']
    color_temp = features['color_temp_ratio']
    bright_pct = features['bright_pixels_pct']
    
    if mean_lum < 0.1:
        return 3
    
    if color_temp > 1.3 and mean_lum > 0.15 and contrast > 100:
        return 2
    
    if mean_lum > 0.5 and contrast > 200 and bright_pct > 0.01:
        return 0
    
    if mean_lum < 0.5 and contrast < 150:
        return 1
    
    return 0 if mean_lum > 0.3 else 1

def categorize_all_hdrs(hdr_files, max_analyze=None):
    category_names = {
        0: "bright_outdoor",
        1: "soft_indoor", 
        2: "dramatic_sunset",
        3: "low_night"
    }
    
    categorized = {cat: [] for cat in range(4)}
    features_db = {}
    
    files_to_process = hdr_files[:max_analyze] if max_analyze else hdr_files
    
    print(f"Analyzing {len(files_to_process)} HDR files...")
    
    for hdr_path in tqdm(files_to_process):
        try:
            features = analyze_hdr_lighting(hdr_path)
            filename = os.path.basename(hdr_path)
            category = classify_lighting_type(features, filename)
            
            categorized[category].append(hdr_path)
            if features:
                features_db[hdr_path] = features
        except Exception as e:
            pass
    
    print("\nCategorization results:")
    for cat_id, cat_name in category_names.items():
        count = len(categorized[cat_id])
        pct = count / len(files_to_process) * 100
        print(f"  {cat_name:20s}: {count:4d} ({pct:5.1f}%)")
    
    return categorized, features_db, category_names

def save_results(categorized, features_db, category_names, output_file):
    results = {
        'categories': category_names,
        'categorized': {
            category_names[cat_id]: files 
            for cat_id, files in categorized.items()
        },
        'statistics': {
            cat_name: len(files)
            for cat_name, files in categorized.items()
        }
    }
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nSaved to {output_file}")

def main():
    if not os.path.exists('hdr_analysis_results.json'):
        print("Error: hdr_analysis_results.json not found")
        print("Run step1_analyze_hdrs_fixed.py first")
        return
    
    with open('hdr_analysis_results.json', 'r') as f:
        analysis = json.load(f)
    
    hdr_files = analysis['hdr_files']
    print(f"Found {len(hdr_files)} HDR files")
    
    if not HAS_OPENEXR:
        print("\nWarning: OpenEXR library not found")
        print("Install: pip install OpenEXR --break-system-packages")
        print("This is needed to read .exr files")
        return
    
    if not HAS_CV2:
        print("\nWarning: OpenCV not found")
        print("Install: pip install opencv-python --break-system-packages")
        return
    
    print(f"Libraries: OpenCV={HAS_CV2}, OpenEXR={HAS_OPENEXR}")
    
    print("\nOptions:")
    print("  1. Test on 100 files (fast)")
    print("  2. Process all files (slow)")
    
    choice = input("Choice (1 or 2): ").strip()
    max_files = 100 if choice == "1" else None
    
    categorized, features_db, category_names = categorize_all_hdrs(hdr_files, max_files)
    save_results(categorized, features_db, category_names, 'hdr_categorization_results.json')
    
    print(f"\nDataset size: {len(hdr_files)} HDR × 8 views = {len(hdr_files) * 8} images")
    print("Next: python step3_generate_training_data.py")

if __name__ == "__main__":
    main()